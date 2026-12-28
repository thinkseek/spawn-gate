//! CLI entrypoint for `spawn-gate` (`#386`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use spawn_check::{Severity, audit_crate_lint_attrs, audit_rust_tests};
use spawn_gate::{
    BaseCacheKey, BaseCacheKeyInputs, ProtectedRules, StaticCheckInput, StaticCheckStage,
    audit_touched_entries, check_protected_and_build, discover_crate_targets,
    explicit_file_is_crate_root, parse_touched_diff, parse_touched_tsv, run_static_checks,
};
use spawn_sandbox::{BwrapBackend, SandboxBackend, SandboxProfile};

const USAGE: &str = "Usage:
  spawn-gate static-check [--stage all|paths|build-keys|lints-and-tests] [--changed-nul <file>] [--protected <file>] [--base-dir <dir>] [--candidate-dir <dir>] [--touched-rust <tsv>] [--touched-diff <raw-git-diff-U0-file>] [--reason-file <path>]
  spawn-gate check-protected <protected-file> <changed-path>...
  spawn-gate check-protected-stdin <protected-file>
  spawn-gate audit-rust [--crate-root <dir>] <file.rs>...
  spawn-gate audit-touched [--format diff|tsv] <touched-diff-or-tsv-file> <candidate-dir>
  spawn-gate cache-key --base <sha> --scenario-name <name> --scenario-file <path> [--gate-key <s>] [--toolchain-key <s>] [--scenarios-key <s>] [--binds-key <s>] [--runs-alone] [--depends-on <name>:<path>]...
  spawn-gate cache-key --shell objective --base <s> --scenario-blob <s> --gate-key <s> --toolchain-key <s> --scenarios-key <s> --binds-key <s> [--runs-alone] --deps-file <path>
  spawn-gate cache-key --shell listing --base <s> --tree <s> --lock <s> --cargo-args <s> --libtest-args <s> --gate-key <s> --probe-file <path>
  spawn-gate emit-verdict <accepted|rejected|host-fault|main-red|cannot-judge|no-room> [flags]
  spawn-gate classify-failures <new <main-red> <out>... | crashed <out>... | names <out> | shared <first> <second> <dest>>
  spawn-gate load-sensitive-record --scenario <n> --runs <s> --base <s> --solo-ms <n> --base-ms <comma-list>
  spawn-gate run --spec <file|-> [--verdict-out <path>]
  spawn-gate plan-sandbox <gate-build|gate-scenario> <workdir> <host-home> [approved-toolchain-path...]
  spawn-gate pipeline-plan --ir <pipeline.json|gate.toml> | --manifest <gate.toml> [--trust-floor <platform-floor.json>] [--workspace <dir>] [--changed-nul <changed.nul>] [--changed <changed.txt>]
  spawn-gate pipeline-run --ir <pipeline.json|gate.toml> | --manifest <gate.toml> [--trust-floor <platform-floor.json>] [--plugin-dir <dir>] [--workspace <dir>] [--changed-nul <changed.nul>] [--changed <changed.txt>] [--baseline-metrics <baseline.json>] [--verdict-out <file>]
  spawn-gate verify [--manifest <gate.toml>] [--profile <name>] [--git-base <ref> | --changed <file> | --changed-nul <file> | --all] [--workspace <dir>] [--plugin-dir <dir>] [--only <id1,id2>] [--trust-floor <file>] [--baseline-metrics <file>] [--verdict-out <file>] [--md-out <file>] [--prev-verdict <file>] [--ab-policy <auto|direct|paired|meta>] [--allow-large-pr] [--reconcile-e2e] [--dry-run] [--json]

Run `spawn-gate --help` for this text. Unknown subcommands exit 2.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("static-check") => cmd_static_check(&args[1..]),
        Some("check-protected") => cmd_check_protected(&args[1..]),
        Some("check-protected-stdin") => cmd_check_protected_stdin(&args[1..]),
        Some("audit-rust") => cmd_audit_rust(&args[1..]),
        Some("audit-touched") => cmd_audit_touched(&args[1..]),
        Some("cache-key") => cmd_cache_key(&args[1..]),
        Some("emit-verdict") => spawn_gate::emit::cmd_emit_verdict(&args[1..]),
        Some("classify-failures") => spawn_gate::failures::cmd_classify_failures(&args[1..]),
        Some("load-sensitive-record") => spawn_gate::emit::cmd_load_sensitive_record(&args[1..]),
        Some("run") => spawn_gate::run_spec::cmd_run(&args[1..]),
        Some("plan-sandbox") => cmd_plan_sandbox(&args[1..]),
        Some("pipeline-plan") => spawn_gate::framework::cmd_pipeline_plan(&args[1..]),
        Some("pipeline-run") => spawn_gate::framework::cmd_pipeline_run(&args[1..]),
        Some("verify") => spawn_gate::framework::cmd_verify(&args[1..]),
        Some("--version" | "-V") => {
            println!("spawn-gate {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("--help" | "-h") => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("spawn-gate: unknown subcommand `{other}`");
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        None => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

struct StaticCheckCliOpts {
    stage: StaticCheckStage,
    changed_nul: Option<PathBuf>,
    protected: Option<PathBuf>,
    base_dir: Option<PathBuf>,
    candidate_dir: Option<PathBuf>,
    touched_rust: Option<PathBuf>,
    touched_diff: Option<PathBuf>,
    reason_file: Option<PathBuf>,
}

fn parse_static_check_args(args: &[String]) -> Result<StaticCheckCliOpts, String> {
    let mut stage = StaticCheckStage::All;
    let mut changed_nul = None;
    let mut protected = None;
    let mut base_dir = None;
    let mut candidate_dir = None;
    let mut touched_rust = None;
    let mut touched_diff = None;
    let mut reason_file = None;
    let mut idx = 0usize;
    while idx < args.len() {
        let flag = args[idx].as_str();
        let val = args
            .get(idx + 1)
            .ok_or_else(|| format!("{flag} requires a value"))?;
        match flag {
            "--stage" => stage = StaticCheckStage::parse(val)?,
            "--changed-nul" => changed_nul = Some(PathBuf::from(val)),
            "--protected" => protected = Some(PathBuf::from(val)),
            "--base-dir" => base_dir = Some(PathBuf::from(val)),
            "--candidate-dir" => candidate_dir = Some(PathBuf::from(val)),
            "--touched-rust" => touched_rust = Some(PathBuf::from(val)),
            "--touched-diff" => touched_diff = Some(PathBuf::from(val)),
            "--reason-file" => reason_file = Some(PathBuf::from(val)),
            other => return Err(format!("unknown static-check flag `{other}`")),
        }
        idx += 2;
    }
    Ok(StaticCheckCliOpts {
        stage,
        changed_nul,
        protected,
        base_dir,
        candidate_dir,
        touched_rust,
        touched_diff,
        reason_file,
    })
}

fn cmd_static_check(args: &[String]) -> ExitCode {
    let opts = match parse_static_check_args(args) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("static-check: {err}");
            return ExitCode::from(2);
        }
    };
    let input = StaticCheckInput {
        changed_nul_path: opts.changed_nul.as_deref(),
        protected_path: opts.protected.as_deref(),
        base_dir: opts.base_dir.as_deref(),
        candidate_dir: opts.candidate_dir.as_deref(),
        touched_rust_path: opts.touched_rust.as_deref(),
        touched_diff_path: opts.touched_diff.as_deref(),
    };
    match run_static_checks(opts.stage, &input) {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(rej)) => {
            for line in &rej.stdout_lines {
                println!("{line}");
            }
            if let Some(rf) = &opts.reason_file {
                if let Err(err) = fs::write(rf, &rej.reason) {
                    eprintln!("static-check: cannot write reason file: {err}");
                    return ExitCode::from(2);
                }
            } else {
                eprintln!("{}", rej.reason);
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("static-check: {err}");
            ExitCode::from(2)
        }
    }
}

fn cmd_check_protected(args: &[String]) -> ExitCode {
    let Some((rules_path, changed)) = args.split_first() else {
        eprintln!("missing <protected-file>");
        return ExitCode::from(2);
    };
    let Ok(rules_text) = fs::read_to_string(rules_path) else {
        eprintln!("cannot read protected rules: {rules_path}");
        return ExitCode::from(1);
    };
    let rules = ProtectedRules::parse(&rules_text);
    let refs: Vec<&str> = changed.iter().map(String::as_str).collect();
    match check_protected_and_build(&rules, &refs) {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(violation)) => {
            eprintln!("{}: {}", violation.reason, violation.paths.join(" "));
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

/// Parse `audit-rust` arguments: optional `--crate-root <dir>` discovery
/// mode plus any number of explicit `.rs` file paths.
struct AuditRustOpts {
    crate_root: Option<PathBuf>,
    files: Vec<String>,
}

fn parse_audit_rust_args(args: &[String]) -> Result<AuditRustOpts, String> {
    let mut crate_root = None;
    let mut files = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--crate-root" => {
                let val = args
                    .get(idx + 1)
                    .ok_or_else(|| "--crate-root requires a directory".to_string())?;
                crate_root = Some(PathBuf::from(val));
                idx += 2;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown audit-rust flag `{other}`"));
            }
            file => {
                files.push(file.to_string());
                idx += 1;
            }
        }
    }
    Ok(AuditRustOpts { crate_root, files })
}

fn cmd_audit_rust(args: &[String]) -> ExitCode {
    let opts = match parse_audit_rust_args(args) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("audit-rust: {err}");
            return ExitCode::from(2);
        }
    };

    // `(display path, source, is_crate_root)` audit targets.
    let mut targets: Vec<(String, String, bool)> = Vec::new();

    if let Some(root) = &opts.crate_root {
        if !root.is_dir() {
            eprintln!(
                "audit-rust: --crate-root is not a directory: {}",
                root.display()
            );
            return ExitCode::from(2);
        }
        let crate_targets = match discover_crate_targets(root) {
            Ok(targets) => targets,
            Err(err) => {
                eprintln!("audit-rust: {err}");
                return ExitCode::from(2);
            }
        };
        for target in crate_targets {
            let path = target.path.display().to_string();
            match fs::read_to_string(&target.path) {
                Ok(src) => targets.push((path, src, true)),
                Err(err) => {
                    eprintln!("cannot read {}: {err}", target.path.display());
                    return ExitCode::from(2);
                }
            }
        }
    }

    for path in &opts.files {
        let Ok(src) = fs::read_to_string(path) else {
            eprintln!("cannot read {path}");
            return ExitCode::from(2);
        };
        // Crate-root status comes from Cargo target-set membership against
        // the nearest Cargo.toml (so src/bin/tool.rs and
        // src/bin/tool/main.rs are roots while src/module.rs is not).
        let is_root = match explicit_file_is_crate_root(Path::new(path)) {
            Ok(is_root) => is_root,
            Err(err) => {
                eprintln!("audit-rust: {err}");
                return ExitCode::from(2);
            }
        };
        targets.push((path.clone(), src, is_root));
    }

    if targets.is_empty() {
        eprintln!(
            "usage: spawn-gate audit-rust [--crate-root <dir>] <file.rs>... (no Rust targets)"
        );
        return ExitCode::from(2);
    }

    let mut any_error = false;
    for (path, src, is_root) in &targets {
        for diag in audit_rust_tests(path, src)
            .into_iter()
            .chain(audit_crate_lint_attrs(path, src, *is_root))
        {
            eprintln!(
                "{path}:{}:{}: {:?}: {}",
                diag.line, diag.column, diag.kind, diag.message
            );
            if diag.severity == Severity::Error {
                any_error = true;
            }
        }
    }
    if any_error {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

/// Parsed `cache-key` flag bundle.
struct CacheKeyCliOpts {
    base_commit: String,
    scenario_name: String,
    scenario_file: PathBuf,
    gate_key: String,
    toolchain_key: String,
    scenarios_key: String,
    binds_key: String,
    runs_alone: bool,
    depends_on: Vec<(String, PathBuf)>,
}

fn parse_cache_key_args(args: &[String]) -> Result<CacheKeyCliOpts, String> {
    let mut base_commit = None;
    let mut scenario_name = None;
    let mut scenario_file = None;
    let mut gate_key = String::new();
    let mut toolchain_key = String::new();
    let mut scenarios_key = String::new();
    let mut binds_key = String::new();
    let mut runs_alone = false;
    let mut depends_on = Vec::new();

    let mut idx = 0usize;
    while idx < args.len() {
        let flag = args[idx].as_str();
        match flag {
            "--runs-alone" => {
                runs_alone = true;
                idx += 1;
            }
            "--depends-on" => {
                let spec = args
                    .get(idx + 1)
                    .ok_or_else(|| "--depends-on requires `<name>:<path>`".to_string())?;
                let (name, path) = spec.split_once(':').ok_or_else(|| {
                    format!("--depends-on value must be `<name>:<path>`, got `{spec}`")
                })?;
                if name.is_empty() || path.is_empty() {
                    return Err(format!(
                        "--depends-on value must be `<name>:<path>` with both parts non-empty, got `{spec}`"
                    ));
                }
                depends_on.push((name.to_string(), PathBuf::from(path)));
                idx += 2;
            }
            other => {
                let value = args
                    .get(idx + 1)
                    .ok_or_else(|| format!("{other} requires a value"))?;
                match other {
                    "--base" => base_commit = Some(value.clone()),
                    "--scenario-name" => scenario_name = Some(value.clone()),
                    "--scenario-file" => scenario_file = Some(PathBuf::from(value)),
                    "--gate-key" => gate_key.clone_from(value),
                    "--toolchain-key" => toolchain_key.clone_from(value),
                    "--scenarios-key" => scenarios_key.clone_from(value),
                    "--binds-key" => binds_key.clone_from(value),
                    _ => return Err(format!("unknown cache-key flag `{other}`")),
                }
                idx += 2;
            }
        }
    }

    Ok(CacheKeyCliOpts {
        base_commit: base_commit.ok_or("cache-key requires --base <sha>")?,
        scenario_name: scenario_name.ok_or("cache-key requires --scenario-name <name>")?,
        scenario_file: scenario_file.ok_or("cache-key requires --scenario-file <path>")?,
        gate_key,
        toolchain_key,
        scenarios_key,
        binds_key,
        runs_alone,
        depends_on,
    })
}

fn cmd_cache_key(args: &[String]) -> ExitCode {
    // Phase 2 shell-cutover mode: reproduce the legacy length-free
    // `objective_key`/`listing_key` envelopes byte-exactly. The v2 typed
    // key path below is unchanged.
    if args.first().map(String::as_str) == Some("--shell") {
        return spawn_gate::cache::cmd_shell_cache_key(&args[1..]);
    }
    let opts = match parse_cache_key_args(args) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("cache-key: {err}");
            eprintln!(
                "usage: spawn-gate cache-key --base <sha> --scenario-name <name> --scenario-file <path> [--gate-key <s>] [--toolchain-key <s>] [--scenarios-key <s>] [--binds-key <s>] [--runs-alone] [--depends-on <name>:<path>]..."
            );
            return ExitCode::from(2);
        }
    };

    // Codex R2 finding 12: the v2 base-cache identity binds four environment
    // fingerprints. An empty fingerprint would silently collapse distinct
    // gate/toolchain/scenario/bind environments onto one key, so reject it as
    // a usage error (exit 2) rather than minting a misleading cache key.
    for (flag, value) in [
        ("--gate-key", &opts.gate_key),
        ("--toolchain-key", &opts.toolchain_key),
        ("--scenarios-key", &opts.scenarios_key),
        ("--binds-key", &opts.binds_key),
    ] {
        if value.is_empty() {
            eprintln!("cache-key: {flag} must be a non-empty fingerprint");
            return ExitCode::from(2);
        }
    }

    let scenario_bytes = match fs::read(&opts.scenario_file) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!(
                "cache-key: read scenario file {}: {err}",
                opts.scenario_file.display()
            );
            return ExitCode::from(2);
        }
    };

    // Read every declared dependency before hashing; an unreadable explicit
    // dependency is a usage/environment error (exit 2), never a silent key.
    let mut dep_bytes: Vec<(String, Vec<u8>)> = Vec::with_capacity(opts.depends_on.len());
    for (name, path) in &opts.depends_on {
        match fs::read(path) {
            Ok(bytes) => dep_bytes.push((name.clone(), bytes)),
            Err(err) => {
                eprintln!(
                    "cache-key: cannot read --depends-on `{name}` at {}: {err}",
                    path.display()
                );
                return ExitCode::from(2);
            }
        }
    }
    let dep_refs: Vec<(&str, &[u8])> = dep_bytes
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();

    let inputs = BaseCacheKeyInputs {
        base_commit: &opts.base_commit,
        scenario_name: &opts.scenario_name,
        scenario_bytes: &scenario_bytes,
        gate_key: &opts.gate_key,
        toolchain_key: &opts.toolchain_key,
        scenarios_key: &opts.scenarios_key,
        binds_key: &opts.binds_key,
        runs_alone: opts.runs_alone,
        depends_on: &dep_refs,
    };
    let key = BaseCacheKey::compute_v2(&inputs);
    println!("{}", key.as_str());
    ExitCode::SUCCESS
}

fn cmd_plan_sandbox(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!(
            "usage: spawn-gate plan-sandbox <gate-build|gate-scenario> <workdir> <host-home> [approved-toolchain-path...]"
        );
        return ExitCode::from(2);
    }
    let workdir = PathBuf::from(&args[1]);
    let host_home = PathBuf::from(&args[2]);
    let approved_toolchain_paths: Vec<PathBuf> = args[3..].iter().map(PathBuf::from).collect();
    let profile = match args[0].as_str() {
        "gate-build" => SandboxProfile::gate_build(
            &workdir,
            &host_home,
            &approved_toolchain_paths,
            Path::new("/tmp/cargo-registry"),
            Path::new("/tmp/rustup"),
            vec![
                "cargo".to_string(),
                "test".to_string(),
                "--workspace".to_string(),
            ],
        ),
        "gate-scenario" => SandboxProfile::gate_scenario(
            &workdir,
            &host_home,
            &approved_toolchain_paths,
            None,
            None,
            vec!["sh".to_string(), "rsi/scenarios/001.sh".to_string()],
        ),
        other => {
            eprintln!("unknown profile `{other}`");
            return ExitCode::from(2);
        }
    };
    let profile = match profile {
        Ok(profile) => profile,
        Err(err) => {
            eprintln!("sandbox profile error: {err}");
            return ExitCode::from(1);
        }
    };
    match BwrapBackend::default().plan(&profile) {
        Ok(plan) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&plan).unwrap_or_default()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("sandbox plan error: {err}");
            ExitCode::from(1)
        }
    }
}

fn cmd_check_protected_stdin(args: &[String]) -> ExitCode {
    let Some(rules_path) = args.first() else {
        eprintln!("missing <protected-file>");
        return ExitCode::from(2);
    };
    let Ok(rules_text) = fs::read_to_string(rules_path) else {
        eprintln!("cannot read protected rules: {rules_path}");
        return ExitCode::from(1);
    };
    let mut stdin_buf = String::new();
    if let Err(err) = std::io::stdin().read_to_string(&mut stdin_buf) {
        eprintln!("stdin read failed: {err}");
        return ExitCode::from(2);
    }
    let rules = ProtectedRules::parse(&rules_text);
    let paths: Vec<&str> = stdin_buf.lines().filter(|l| !l.is_empty()).collect();
    match check_protected_and_build(&rules, &paths) {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(violation)) => {
            eprintln!("{}: {}", violation.reason, violation.paths.join(" "));
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}

/// Explicit input format for `audit-touched`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TouchedInputFormat {
    Diff,
    Tsv,
}

fn parse_touched_input_format(value: &str) -> Result<TouchedInputFormat, String> {
    match value {
        "diff" => Ok(TouchedInputFormat::Diff),
        "tsv" => Ok(TouchedInputFormat::Tsv),
        other => Err(format!("--format must be `diff` or `tsv` (got `{other}`)")),
    }
}

/// Backward-compatible format sniffing: only treat input as unified diff when
/// its first non-empty line genuinely starts with a diff header marker and is
/// not a tab-separated TSV row (a TSV entry path may literally begin with
/// `diff --git `). Never match the marker as an arbitrary substring.
fn looks_like_unified_diff(bytes: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if line.contains('\t') {
            return false;
        }
        return line.starts_with("diff --git ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ");
    }
    false
}

struct AuditTouchedArgs {
    touched_path: PathBuf,
    candidate_root: PathBuf,
    format: Option<TouchedInputFormat>,
}

fn parse_audit_touched_args(args: &[String]) -> Result<AuditTouchedArgs, String> {
    let mut format = None;
    let mut positional: Vec<&str> = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        let raw = args[idx].as_str();
        if raw == "--format" {
            let value = args
                .get(idx + 1)
                .ok_or_else(|| "--format requires `diff` or `tsv`".to_string())?;
            format = Some(parse_touched_input_format(value)?);
            idx += 2;
        } else if let Some(value) = raw.strip_prefix("--format=") {
            format = Some(parse_touched_input_format(value)?);
            idx += 1;
        } else if raw.starts_with("--") {
            return Err(format!("unknown audit-touched flag `{raw}`"));
        } else {
            positional.push(raw);
            idx += 1;
        }
    }
    if positional.len() != 2 {
        return Err(
            "usage: spawn-gate audit-touched [--format diff|tsv] <touched-diff-or-tsv-file> <candidate-dir>"
                .to_string(),
        );
    }
    Ok(AuditTouchedArgs {
        touched_path: PathBuf::from(positional[0]),
        candidate_root: PathBuf::from(positional[1]),
        format,
    })
}

/// `audit-touched` accepts either a raw `git diff -U0` file or the legacy TSV
/// protocol file (`<rel-path>\t<start>-<end> ...`). The explicit
/// `--format diff|tsv` flag selects the parser; when omitted, only line-start
/// diff headers without a TSV tab are auto-detected as unified diff. Both go
/// through the same confined entry audit so escape/missing/non-regular/
/// malformed inputs fail closed with exit 2.
fn cmd_audit_touched(args: &[String]) -> ExitCode {
    let parsed = match parse_audit_touched_args(args) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let touched_path = parsed.touched_path.as_path();
    let candidate_root = parsed.candidate_root.as_path();
    let bytes =
        match spawn_gate::static_checks::read_protocol_file_bounded(touched_path, "touched file") {
            Ok(bytes) => bytes,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(2);
            }
        };
    let format = parsed.format.unwrap_or_else(|| {
        if looks_like_unified_diff(&bytes) {
            TouchedInputFormat::Diff
        } else {
            TouchedInputFormat::Tsv
        }
    });

    let entries = match format {
        TouchedInputFormat::Diff => match parse_touched_diff(&bytes) {
            Ok(entries) => entries,
            Err(err) => {
                eprintln!("audit-touched: malformed diff: {err}");
                return ExitCode::from(2);
            }
        },
        TouchedInputFormat::Tsv => {
            let text = match std::str::from_utf8(&bytes) {
                Ok(text) => text,
                Err(err) => {
                    eprintln!("audit-touched: TSV is not valid UTF-8: {err}");
                    return ExitCode::from(2);
                }
            };
            match parse_touched_tsv(text) {
                Ok(entries) => entries,
                Err(err) => {
                    eprintln!("audit-touched: malformed TSV: {err}");
                    return ExitCode::from(2);
                }
            }
        }
    };

    match audit_touched_entries(candidate_root, &entries) {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(rej)) => {
            for line in &rej.stdout_lines {
                println!("{line}");
            }
            eprintln!("{}", rej.reason);
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("audit-touched: {err}");
            ExitCode::from(2)
        }
    }
}
