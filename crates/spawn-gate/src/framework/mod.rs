//! Dynamic Gate Runtime Kernel (Wave 4 Track 4B).
//!
//! This module is the self-contained home of the dynamic pipeline framework:
//!
//! * [`ir`] — the versioned canonical Pipeline IR v1 and strict parser;
//! * [`manifest`] — the declarative `gate.toml` compiler targeting Pipeline IR;
//! * [`trust`] — the monotonic platform/project two-layer trust overlay;
//! * [`policy`] — the five composable policy combinators and verdicts;
//! * [`plugin`] — the hot-reload plugin registry and stage executor seam;
//! * [`dag`] — glob matching, topological waves, cache keys, aggregation.
//!
//! The CLI entry points [`cmd_pipeline_plan`], [`cmd_pipeline_run`], and
//! [`cmd_verify`] are wired into `src/main.rs` as `spawn-gate pipeline-plan`,
//! `spawn-gate pipeline-run`, and `spawn-gate verify`. All framework logic is
//! library code; only this facade touches the process environment and the
//! filesystem boundary.

pub mod ab;
pub mod dag;
pub mod ir;
pub mod manifest;
pub mod plugin;
pub mod policy;
pub mod trust;

pub use ab::{
    AbBenchVerdict, AbPolicy, AbPolicyConfig, AbReason, AbReport, AbViolation, AmdahlProjection,
    AmdahlSummary, DiffStats, GateStage, GateStageProgress, PairedAbConfig, PairedAbRequest,
    PairedAbResult, ProgressDelta, StageLine, build_amdahl_summary, check_commit_hygiene,
    classify_ab_policy, collect_commit_subjects, compute_diff_stats, gain_per_100_prod_loc,
    iso_now, load_prev_progress, median_ms, merge_ab_policy_configs, merge_report_into_json,
    rejected_scaffold, render_markdown_scorecard, resolve_ref_sha, run_paired_ab_stage,
    validate_git_ref, write_text_atomic,
};

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

pub use dag::{
    AttemptRecord, PipelineOverall, PipelinePlan, PipelineRunOutcome, PlanPlugin, PlanStage,
    PreflightError, StageCounts, StageMetric, StageRecord, StageStatus, build_plan, compute_waves,
    glob_match, load_changed_lines, load_changed_nul, parse_changed_lines_bytes,
    parse_changed_nul_bytes, preflight_pipeline, protected_rule_matches, rule_matches_path,
    run_pipeline, run_pipeline_with_trusted_quorum_owners,
};
pub use ir::{
    Concurrency, GatePipelineIr, IrError, MetricOp, PluginDefIr, PluginKind, PolicyCombinatorIr,
    SandboxLevel, StageActionIr, StageDefIr, StageKind, TrustFloorIr, parse_pipeline_ir,
    parse_pipeline_ir_file, validate_http_judge_url, validate_identifier,
};
pub use manifest::{
    DEFAULT_STAGE_TIMEOUT_S, MANIFEST_SCHEMA_V1, ManifestCompileOptions, ManifestError,
    ManifestPolicySnapshot, ManifestStageContract, ManifestTrustMode, compile_manifest,
    compile_manifest_file, parse_manifest_policy_snapshot,
    validate_base_anchored_manifest_snapshot, validate_base_anchored_stage_contracts,
};
pub use plugin::{
    LoadedPlugin, PluginError, PluginRegistry, RoBind, ScenarioSnapshotVault, SealedRef,
    SealedScript, StageExecError, StageExecRequest, StageExecResult, StageExecutor,
    SubprocessStageExecutor, resolve_program, sha256_file, sha256_hex,
    validate_http_judge_endpoint, verify_sealed_ref,
};
pub use policy::{
    AttemptPlan, MetricExtract, MetricObservation, PolicyDecision, PolicyReason, StageVerdict,
    attempt_plan, evaluate_stage_policies, extract_metric, load_baseline_metrics,
};
pub use trust::{
    EffectivePipeline, EffectiveTrustFloor, PlatformTrustFloor, TrustViolation,
    is_required_static_audit_stage, merge_trust_floor_strongest, merge_trust_overlay, path_covers,
    qualifying_static_audit_stages, validate_floor_contract, verification_stage_ids,
};

use ab::git_raw_output;

use crate::emit::write_verdict_atomic;

/// Parsed CLI options shared by `pipeline-plan` and `pipeline-run`.
#[derive(Debug, Default)]
struct PipelineCliOpts {
    ir: Option<PathBuf>,
    manifest: Option<PathBuf>,
    trust_floor: Option<PathBuf>,
    plugin_dir: Option<PathBuf>,
    workspace: Option<PathBuf>,
    changed_nul: Option<PathBuf>,
    changed: Option<PathBuf>,
    baseline_metrics: Option<PathBuf>,
    verdict_out: Option<PathBuf>,
}

/// Hand-rolled flag parser matching the rest of the `spawn-gate` CLI.
/// Supports both `--flag value` and `--flag=value`.
fn parse_pipeline_args(args: &[String]) -> Result<PipelineCliOpts, String> {
    const VALUE_FLAGS: &[&str] = &[
        "--ir",
        "--manifest",
        "--trust-floor",
        "--plugin-dir",
        "--workspace",
        "--changed-nul",
        "--changed",
        "--baseline-metrics",
        "--verdict-out",
    ];

    let mut opts = PipelineCliOpts::default();
    let mut idx = 0usize;
    while idx < args.len() {
        let raw = args[idx].clone();
        let (flag, inline) = match raw.split_once('=') {
            Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
            None => (raw.clone(), None),
        };
        // Help is a valueless flag and must be intercepted before value
        // consumption.
        if flag == "--help" || flag == "-h" {
            return Err("__help__".to_string());
        }
        // Validate the flag name first: an unknown trailing flag must report
        // "unknown pipeline flag" rather than "requires a value".
        if !VALUE_FLAGS.contains(&flag.as_str()) {
            return Err(format!("unknown pipeline flag `{flag}`"));
        }
        let value = if let Some(value) = inline {
            value
        } else {
            idx += 1;
            args.get(idx)
                .cloned()
                .ok_or_else(|| format!("{flag} requires a value"))?
        };
        match flag.as_str() {
            "--ir" => opts.ir = Some(PathBuf::from(value)),
            "--manifest" => opts.manifest = Some(PathBuf::from(value)),
            "--trust-floor" => opts.trust_floor = Some(PathBuf::from(value)),
            "--plugin-dir" => opts.plugin_dir = Some(PathBuf::from(value)),
            "--workspace" => opts.workspace = Some(PathBuf::from(value)),
            "--changed-nul" => opts.changed_nul = Some(PathBuf::from(value)),
            "--changed" => opts.changed = Some(PathBuf::from(value)),
            "--baseline-metrics" => opts.baseline_metrics = Some(PathBuf::from(value)),
            "--verdict-out" => opts.verdict_out = Some(PathBuf::from(value)),
            _ => unreachable!("VALUE_FLAGS gate above"),
        }
        idx += 1;
    }
    Ok(opts)
}

const PIPELINE_HELP: &str = "Usage:
  spawn-gate pipeline-plan --ir <pipeline.json|gate.toml> | --manifest <gate.toml> [--trust-floor <platform-floor.json>] \
[--workspace <dir>] [--changed-nul <changed.nul>] [--changed <changed.txt>]
  spawn-gate pipeline-run --ir <pipeline.json|gate.toml> | --manifest <gate.toml> [--trust-floor <platform-floor.json>] \
[--plugin-dir <dir>] [--workspace <dir>] [--changed-nul <changed.nul>] \
[--changed <changed.txt>] [--baseline-metrics <baseline.json>] [--verdict-out <file>]

  --workspace <dir>  canonical repo root for scenario/cache paths and stage cwd
                     (default: current working directory, NOT the IR directory)
  --changed-nul      strict NUL-delimited changed paths (git -z; exact bytes)
  --changed          line-delimited changed paths (CRLF tolerated)

  Both plan and run enforce the identical pre-flight boundary: every stage
  sandbox/timeout check, the structural trust-floor contract, and — when the
  effective floor requires static audit — an explicit --changed/--changed-nul
  input (an empty file counts as supplied).

Exit codes: 0 passed; 1 trust/policy rejection; 2 usage/parse/setup error;
3 verdict write failure; 6 cannot-judge/host fault (including the missing
change-list pre-flight rejection under require_static_audit).";

/// Load the platform trust floor: operator file or provided default.
fn load_platform_floor_or(
    path: Option<&Path>,
    default_floor: PlatformTrustFloor,
) -> Result<PlatformTrustFloor, String> {
    match path {
        None => Ok(default_floor),
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|err| format!("read trust-floor {}: {err}", path.display()))?;
            let floor: PlatformTrustFloor = serde_json::from_str(&text)
                .map_err(|err| format!("invalid trust-floor JSON {}: {err}", path.display()))?;
            floor
                .validate()
                .map_err(|v| format!("invalid platform trust floor: {v}"))?;
            Ok(floor)
        }
    }
}

/// Load the platform trust floor: operator file or secure built-in defaults.
fn load_platform_floor(path: Option<&Path>) -> Result<PlatformTrustFloor, String> {
    load_platform_floor_or(path, PlatformTrustFloor::secure_default())
}

fn is_toml_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
}

/// Resolve the IR or TOML manifest file to an absolute path and parse/compile it.
fn load_ir(opts: &PipelineCliOpts) -> Result<(GatePipelineIr, PathBuf), String> {
    let (path, use_manifest) = match (opts.ir.as_ref(), opts.manifest.as_ref()) {
        (Some(ir_path), Some(manifest_path)) => {
            return Err(format!(
                "only one of --ir ({}) and --manifest ({}) may be supplied",
                ir_path.display(),
                manifest_path.display()
            ));
        }
        (None, Some(manifest_path)) => (manifest_path, true),
        (Some(ir_path), None) => (ir_path, is_toml_path(ir_path)),
        (None, None) => {
            return Err(
                "missing required --ir <pipeline.json> or --manifest <gate.toml>".to_string(),
            );
        }
    };
    let ir = if use_manifest {
        compile_manifest_file(path, &ManifestCompileOptions::strict())?
    } else {
        parse_pipeline_ir_file(path)?
    };
    let absolute = std::fs::canonicalize(path)
        .map_err(|err| format!("canonicalize IR {}: {err}", path.display()))?;
    Ok((ir, absolute))
}

/// Resolve the canonical workspace root from an optional CLI flag.
fn resolve_workspace_dir(workspace: Option<&Path>) -> Result<PathBuf, String> {
    let raw = match workspace {
        Some(dir) => dir.to_path_buf(),
        None => std::env::current_dir()
            .map_err(|err| format!("resolve current working directory: {err}"))?,
    };
    let canonical = std::fs::canonicalize(&raw)
        .map_err(|err| format!("canonicalize workspace {}: {err}", raw.display()))?;
    if !canonical.is_dir() {
        return Err(format!(
            "workspace {} is not a directory",
            canonical.display()
        ));
    }
    Ok(canonical)
}

/// Resolve the canonical workspace root.
///
/// Defaults to the process current working directory (never the IR file's
/// parent). An explicit `--workspace` must exist and be a directory; it is
/// canonicalized so confinement checks and sandbox binds use one spelling.
fn resolve_workspace(opts: &PipelineCliOpts) -> Result<PathBuf, String> {
    resolve_workspace_dir(opts.workspace.as_deref())
}

/// Load changed paths from exactly one of `--changed-nul` (strict NUL) or
/// `--changed` (line mode). Returns the paths plus whether any changed-input
/// flag was explicitly supplied (an empty file still counts as supplied).
fn load_changed_inputs(opts: &PipelineCliOpts) -> Result<(Vec<String>, bool), String> {
    match (opts.changed_nul.as_deref(), opts.changed.as_deref()) {
        (Some(nul), Some(line)) => Err(format!(
            "only one of --changed-nul ({}) and --changed ({}) may be supplied",
            nul.display(),
            line.display()
        )),
        (Some(path), None) => Ok((load_changed_nul(Some(path))?, true)),
        (None, Some(path)) => Ok((load_changed_lines(Some(path))?, true)),
        (None, None) => Ok((Vec::new(), false)),
    }
}

/// Resolve the bwrap program for sandboxed stages: `SPAWN_GATE_BWRAP`
/// override, then the known probe locations, then bare `bwrap`.
#[allow(clippy::disallowed_methods)]
fn resolve_bwrap_program() -> PathBuf {
    if let Ok(custom) = std::env::var("SPAWN_GATE_BWRAP")
        && !custom.is_empty()
    {
        return PathBuf::from(custom);
    }
    for candidate in [
        "/home/tiger/.local/bin/bwrap",
        "/usr/local/bin/bwrap",
        "/usr/bin/bwrap",
        "/bin/bwrap",
    ] {
        let path = PathBuf::from(candidate);
        if path.is_file() {
            return path;
        }
    }
    PathBuf::from("bwrap")
}

/// Resolve the operator home for sandbox path validation.
#[allow(clippy::disallowed_methods)]
fn resolve_host_home() -> PathBuf {
    std::env::var("HOME").map_or_else(|_| PathBuf::from("/tmp"), PathBuf::from)
}

/// `spawn-gate pipeline-plan`: validate the IR, merge the trust overlay, and
/// emit the deterministic execution plan as pretty JSON.
pub fn cmd_pipeline_plan(args: &[String]) -> ExitCode {
    let opts = match parse_pipeline_args(args) {
        Ok(opts) => opts,
        Err(message) if message == "__help__" => {
            println!("{PIPELINE_HELP}");
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("pipeline-plan: {message}");
            eprintln!("{PIPELINE_HELP}");
            return ExitCode::from(2);
        }
    };

    let (ir, _ir_absolute) = match load_ir(&opts) {
        Ok(loaded) => loaded,
        Err(message) => {
            eprintln!("pipeline-plan: {message}");
            return ExitCode::from(2);
        }
    };

    let workspace = match resolve_workspace(&opts) {
        Ok(workspace) => workspace,
        Err(message) => {
            eprintln!("pipeline-plan: {message}");
            return ExitCode::from(2);
        }
    };
    let _ = workspace; // plan output is path-independent; the flag is validated identically to run

    let platform = match load_platform_floor(opts.trust_floor.as_deref()) {
        Ok(floor) => floor,
        Err(message) => {
            eprintln!("pipeline-plan: {message}");
            return ExitCode::from(2);
        }
    };
    let effective = match merge_trust_overlay(&platform, &ir.trust_floor) {
        Ok(effective) => effective,
        Err(violation) => {
            eprintln!(
                "pipeline-plan: trust overlay rejected [{}]: {violation}",
                violation.code()
            );
            return ExitCode::from(1);
        }
    };

    let (changed, changed_provided) = match load_changed_inputs(&opts) {
        Ok(loaded) => loaded,
        Err(message) => {
            eprintln!("pipeline-plan: {message}");
            return ExitCode::from(2);
        }
    };

    let plan = match build_plan(&ir, &effective.floor, &changed, changed_provided) {
        Ok(plan) => plan,
        Err(PreflightError::Trust(violation)) => {
            eprintln!(
                "pipeline-plan: trust floor rejected pipeline [{}]: {violation}",
                violation.code()
            );
            return ExitCode::from(1);
        }
        Err(err @ PreflightError::MissingChangedInput) => {
            eprintln!("pipeline-plan: {err}");
            return ExitCode::from(6);
        }
    };

    match serde_json::to_string_pretty(&plan) {
        Ok(json) => println!("{json}"),
        Err(err) => {
            eprintln!("pipeline-plan: failed to serialize plan: {err}");
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}

/// Map a plugin registry load error to the CLI exit code class.
fn registry_exit_code(error: &PluginError) -> u8 {
    match error {
        // Missing/unreadable plugin directory is a setup/usage error.
        PluginError::DirectoryUnreadable { .. } => 2,
        // Confinement, execute-bit, SHA pin, identity/tamper, and endpoint
        // failures are fail-closed trust/security rejections.
        PluginError::Escape { .. }
        | PluginError::NotFile { .. }
        | PluginError::NotExecutable { .. }
        | PluginError::ShaMismatch { .. }
        | PluginError::HttpEndpoint { .. }
        | PluginError::NotFound { .. }
        | PluginError::SnapshotWrite { .. }
        | PluginError::SourceIdentity { .. }
        | PluginError::SnapshotVerify { .. } => 1,
    }
}

/// Clear a pre-existing output artifact file (`--verdict-out` / `--md-out`)
/// before running verification so no early exit-2/3/6 failure or `--dry-run`
/// can leave a stale `ACCEPTED` artifact behind.
fn clear_stale_output_artifact(path: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() => Ok(()),
        Ok(_) => match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(format!(
                "failed to clear stale artifact {}: {err}",
                path.display()
            )),
        },
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(())
        }
        Err(err) => Err(format!(
            "failed to inspect stale artifact {}: {err}",
            path.display()
        )),
    }
}

/// `spawn-gate pipeline-run`: load everything, execute the DAG, print the v1
/// outcome summary, optionally atomically write the verdict JSON.
#[allow(clippy::too_many_lines)] // load → trust → registry → execute → verdict → exit mapping
pub fn cmd_pipeline_run(args: &[String]) -> ExitCode {
    let opts = match parse_pipeline_args(args) {
        Ok(opts) => opts,
        Err(message) if message == "__help__" => {
            println!("{PIPELINE_HELP}");
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("pipeline-run: {message}");
            eprintln!("{PIPELINE_HELP}");
            return ExitCode::from(2);
        }
    };

    if let Some(verdict_path) = &opts.verdict_out
        && let Err(message) = clear_stale_output_artifact(verdict_path)
    {
        eprintln!("pipeline-run: {message}");
        return ExitCode::from(3);
    }

    let (ir, _ir_absolute) = match load_ir(&opts) {
        Ok(loaded) => loaded,
        Err(message) => {
            eprintln!("pipeline-run: {message}");
            return ExitCode::from(2);
        }
    };

    let workspace = match resolve_workspace(&opts) {
        Ok(workspace) => workspace,
        Err(message) => {
            eprintln!("pipeline-run: {message}");
            return ExitCode::from(2);
        }
    };

    if let Err(message) = ab::reject_hidden_index_flags_if_git_worktree(&workspace) {
        eprintln!("pipeline-run: {message}");
        return ExitCode::from(2);
    }

    let platform = match load_platform_floor(opts.trust_floor.as_deref()) {
        Ok(floor) => floor,
        Err(message) => {
            eprintln!("pipeline-run: {message}");
            return ExitCode::from(2);
        }
    };
    let effective = match merge_trust_overlay(&platform, &ir.trust_floor) {
        Ok(effective) => effective,
        Err(violation) => {
            eprintln!(
                "pipeline-run: trust overlay rejected [{}]: {violation}",
                violation.code()
            );
            return ExitCode::from(1);
        }
    };

    let (changed, changed_provided) = match load_changed_inputs(&opts) {
        Ok(loaded) => loaded,
        Err(message) => {
            eprintln!("pipeline-run: {message}");
            return ExitCode::from(2);
        }
    };

    // Identical shared pre-flight boundary to pipeline-plan: all per-stage
    // floor checks + structural contract + explicit changed-input requirement
    // run up front, before any skip or execution.
    if let Err(preflight) = preflight_pipeline(&ir, &effective.floor, changed_provided) {
        match preflight {
            PreflightError::Trust(violation) => {
                eprintln!(
                    "pipeline-run: trust floor rejected pipeline [{}]: {violation}",
                    violation.code()
                );
                return ExitCode::from(1);
            }
            PreflightError::MissingChangedInput => {
                eprintln!("pipeline-run: {preflight}");
                return ExitCode::from(6);
            }
        }
    }

    let baseline = match load_baseline_metrics(opts.baseline_metrics.as_deref()) {
        Ok(baseline) => baseline,
        Err(message) => {
            eprintln!("pipeline-run: {message}");
            return ExitCode::from(2);
        }
    };

    let registry = match &opts.plugin_dir {
        Some(dir) => match PluginRegistry::load_from_dir(dir, &ir.plugins) {
            Ok(registry) => registry,
            Err(error) => {
                eprintln!("pipeline-run: plugin registry rejected: {error}");
                return ExitCode::from(registry_exit_code(&error));
            }
        },
        None if ir.plugins.is_empty() => PluginRegistry::empty(),
        None => {
            eprintln!("pipeline-run: --plugin-dir <dir> is required when the IR declares plugins");
            return ExitCode::from(2);
        }
    };

    let executor = SubprocessStageExecutor::new(resolve_bwrap_program(), resolve_host_home());
    let outcome = run_pipeline(
        &ir,
        &effective.floor,
        &registry,
        &executor,
        &changed,
        changed_provided,
        &baseline,
        &workspace,
    );

    for finding in &outcome.floor_enforcement {
        eprintln!("pipeline-run: floor enforcement: {finding}");
    }

    let json = match serde_json::to_string_pretty(&outcome) {
        Ok(json) => json,
        Err(err) => {
            eprintln!("pipeline-run: failed to serialize outcome: {err}");
            return ExitCode::from(2);
        }
    };
    println!("{json}");

    if let Some(verdict_path) = &opts.verdict_out
        && let Err(err) = write_verdict_atomic(verdict_path, &json)
    {
        eprintln!(
            "pipeline-run: failed to write verdict-out {}: {err}",
            verdict_path.display()
        );
        return ExitCode::from(3);
    }

    let code = match outcome.overall {
        PipelineOverall::Passed => 0,
        PipelineOverall::Rejected => 1,
        PipelineOverall::CannotJudge => 6,
    };
    ExitCode::from(code)
}

// ---------------------------------------------------------------------------
// Ergonomic `spawn-gate verify` subcommand
// ---------------------------------------------------------------------------

const VERIFY_HELP: &str = "Usage:
  spawn-gate verify [--manifest <gate.toml>] [--profile <name>] \
[--git-base <ref> | --changed <file> | --changed-nul <file> | --all] \
[--workspace <dir>] [--plugin-dir <dir>] [--only <id1,id2>] \
[--trust-floor <file>] [--baseline-metrics <file>] \
[--verdict-out <file>] [--md-out <file>] [--prev-verdict <file>] \
[--ab-policy <auto|direct|paired|meta>] [--allow-large-pr] \
[--reconcile-e2e] [--dry-run] [--json]

  --manifest <file>  declarative TOML manifest (default: <workspace>/gate.toml)
  --profile <name>   select a profile (default: manifest default_profile, or all)
  --git-base <ref>   compute changed paths from git diff/untracked vs <ref>
  --changed <file>   line-delimited changed paths
  --changed-nul <f>  NUL-delimited changed paths (git -z)
  --all              ignore when_changed globs and run all selected stages
  --only <id1,id2>   run specific stage ids plus their transitive dependencies
  --dry-run          print wave-by-wave execution plan without running stages
  --json             emit structured JSON plan/outcome on stdout
  --md-out <file>    write the GitHub Markdown A/B scorecard atomically (even on reject)
  --prev-verdict <f> prior verify/scorecard JSON for the progress delta
  --ab-policy <m>    override auto classification (auto|direct|paired|meta)
  --allow-large-pr   bypass the hard prod-LOC bloat ceiling
  --reconcile-e2e    use each benchmark's `anchor` ref as Base A for E2E reconcile

Exit codes: 0 passed; 1 rejected/failed; 2 usage/manifest/parse error;
3 verdict write failure; 6 cannot-judge.";

/// Mutually exclusive change-source selection for `spawn-gate verify`.
#[derive(Debug, Default)]
enum VerifyChangedSource {
    #[default]
    None,
    GitBase(String),
    ChangedFile(PathBuf),
    ChangedNulFile(PathBuf),
    All,
}

#[derive(Debug, Default)]
#[allow(clippy::struct_excessive_bools)]
struct VerifyCliOpts {
    manifest: Option<PathBuf>,
    profile: Option<String>,
    changed_source: VerifyChangedSource,
    workspace: Option<PathBuf>,
    plugin_dir: Option<PathBuf>,
    only: Vec<String>,
    trust_floor: Option<PathBuf>,
    baseline_metrics: Option<PathBuf>,
    verdict_out: Option<PathBuf>,
    md_out: Option<PathBuf>,
    prev_verdict: Option<PathBuf>,
    ab_policy: Option<String>,
    allow_large_pr: bool,
    reconcile_e2e: bool,
    dry_run: bool,
    json: bool,
}

fn set_changed_source(
    slot: &mut VerifyChangedSource,
    next: VerifyChangedSource,
) -> Result<(), String> {
    if !matches!(slot, VerifyChangedSource::None) {
        return Err(
            "only one of --git-base, --changed, --changed-nul, or --all may be supplied"
                .to_string(),
        );
    }
    *slot = next;
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn parse_verify_args(args: &[String]) -> Result<VerifyCliOpts, String> {
    const VALUE_FLAGS: &[&str] = &[
        "--manifest",
        "--profile",
        "--git-base",
        "--changed",
        "--changed-nul",
        "--workspace",
        "--plugin-dir",
        "--only",
        "--trust-floor",
        "--baseline-metrics",
        "--verdict-out",
        "--md-out",
        "--prev-verdict",
        "--ab-policy",
    ];

    let mut opts = VerifyCliOpts::default();
    let mut idx = 0usize;
    while idx < args.len() {
        let raw = args[idx].as_str();
        let (flag, inline) = match raw.split_once('=') {
            Some((f, v)) => (f, Some(v)),
            None => (raw, None),
        };
        match flag {
            "--help" | "-h" => return Err("__help__".to_string()),
            "--all" | "--dry-run" | "--json" | "--allow-large-pr" | "--reconcile-e2e" => {
                if inline.is_some() {
                    return Err(format!("{flag} does not take a value"));
                }
                match flag {
                    "--all" => {
                        set_changed_source(&mut opts.changed_source, VerifyChangedSource::All)?;
                    }
                    "--dry-run" => opts.dry_run = true,
                    "--json" => opts.json = true,
                    "--allow-large-pr" => opts.allow_large_pr = true,
                    "--reconcile-e2e" => opts.reconcile_e2e = true,
                    _ => unreachable!(),
                }
                idx += 1;
                continue;
            }
            _ => {}
        }
        if !VALUE_FLAGS.contains(&flag) {
            return Err(format!("unknown verify flag `{flag}`"));
        }
        let value = if let Some(v) = inline {
            v.to_string()
        } else {
            idx += 1;
            args.get(idx)
                .cloned()
                .ok_or_else(|| format!("{flag} requires a value"))?
        };
        match flag {
            "--manifest" => opts.manifest = Some(PathBuf::from(value)),
            "--profile" => opts.profile = Some(value),
            "--git-base" => {
                set_changed_source(
                    &mut opts.changed_source,
                    VerifyChangedSource::GitBase(value),
                )?;
            }
            "--changed" => {
                set_changed_source(
                    &mut opts.changed_source,
                    VerifyChangedSource::ChangedFile(PathBuf::from(value)),
                )?;
            }
            "--changed-nul" => {
                set_changed_source(
                    &mut opts.changed_source,
                    VerifyChangedSource::ChangedNulFile(PathBuf::from(value)),
                )?;
            }
            "--workspace" => opts.workspace = Some(PathBuf::from(value)),
            "--plugin-dir" => opts.plugin_dir = Some(PathBuf::from(value)),
            "--only" => {
                if value.is_empty() {
                    return Err("--only requires at least one stage id".to_string());
                }
                for item in value.split(',') {
                    if item.is_empty() {
                        return Err(format!("--only contains an empty stage id in `{value}`"));
                    }
                    opts.only.push(item.to_string());
                }
            }
            "--trust-floor" => opts.trust_floor = Some(PathBuf::from(value)),
            "--baseline-metrics" => opts.baseline_metrics = Some(PathBuf::from(value)),
            "--verdict-out" => opts.verdict_out = Some(PathBuf::from(value)),
            "--md-out" => opts.md_out = Some(PathBuf::from(value)),
            "--prev-verdict" => opts.prev_verdict = Some(PathBuf::from(value)),
            "--ab-policy" => {
                if !matches!(value.as_str(), "auto" | "direct" | "paired" | "meta") {
                    return Err(format!(
                        "--ab-policy must be one of auto|direct|paired|meta (got `{value}`)"
                    ));
                }
                opts.ab_policy = Some(value);
            }
            _ => unreachable!("VALUE_FLAGS gate above"),
        }
        idx += 1;
    }
    Ok(opts)
}

/// Collect sorted unique changed paths inside `workspace` relative to
/// `git_base` (committed diff `<ref>...HEAD`, unstaged, staged, and untracked
/// non-ignored files), also returning `(merge_base, visible_untracked)` so
/// `verify` computes visible untracked files only once per run.
fn collect_git_changed_paths(
    workspace: &Path,
    git_base: &str,
) -> Result<(Vec<String>, String, Vec<String>), String> {
    validate_git_ref(git_base).map_err(|_| format!("invalid --git-base ref `{git_base}`"))?;
    ab::reject_hidden_index_flags(workspace)?;

    let verify = git_raw_output(workspace, &["rev-parse", "--verify", "--quiet", git_base])?;
    if !verify.status.success() {
        return Err(format!(
            "invalid --git-base ref `{git_base}` in {}",
            workspace.display()
        ));
    }

    let merge_base = ab::resolve_merge_base(workspace, git_base)?;
    ab::reject_hazardous_candidate_gitattributes(workspace, &merge_base)?;

    let fresh_index = ab::ZeroStatIndexGuard::create(workspace)?;
    let mut diff_envs: Vec<(&str, &std::ffi::OsStr)> =
        vec![("GIT_INDEX_FILE", fresh_index.index_path().as_os_str())];
    if ab::git_supports_attr_source_in(workspace)? {
        diff_envs.push(("GIT_ATTR_SOURCE", std::ffi::OsStr::new(merge_base.as_str())));
    }

    let range = format!("{git_base}...HEAD");
    let commands: [&[&str]; 3] = [
        &["diff", "--no-renames", "--name-only", "-z", &range, "--"],
        &["diff", "--no-renames", "--name-only", "-z", "--"],
        &[
            "diff",
            "--cached",
            "--no-renames",
            "--name-only",
            "-z",
            "--",
        ],
    ];

    let mut paths: BTreeSet<String> = BTreeSet::new();
    for argv in commands {
        let output = ab::git_raw_output_with_env(workspace, argv, &diff_envs)?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "git {} failed ({}): {}",
                argv.join(" "),
                output.status,
                stderr.trim()
            ));
        }
        for path in parse_changed_nul_bytes(&output.stdout)? {
            paths.insert(path);
        }
    }
    // Untracked paths include candidate-`.gitignore`-hidden files and expand
    // embedded nested repository directories into their contained files so a
    // candidate cannot hide production or protected paths in either.
    let visible_untracked = ab::list_visible_untracked(workspace, &merge_base)?;
    for path in &visible_untracked {
        paths.insert(path.clone());
    }
    Ok((paths.into_iter().collect(), merge_base, visible_untracked))
}

type CachedUntracked = Option<(String, Vec<String>)>;

fn load_verify_changed(
    source: &VerifyChangedSource,
    workspace: &Path,
    pinned_git_base: Option<&str>,
) -> Result<(Vec<String>, bool, CachedUntracked), String> {
    match source {
        VerifyChangedSource::None | VerifyChangedSource::All => Ok((Vec::new(), false, None)),
        VerifyChangedSource::GitBase(_) => {
            let git_base = pinned_git_base
                .ok_or_else(|| "internal error: --git-base ref was not pinned".to_string())?;
            let (paths, merge_base, untracked) = collect_git_changed_paths(workspace, git_base)?;
            Ok((paths, true, Some((merge_base, untracked))))
        }
        VerifyChangedSource::ChangedFile(path) => Ok((load_changed_lines(Some(path))?, true, None)),
        VerifyChangedSource::ChangedNulFile(path) => {
            Ok((load_changed_nul(Some(path))?, true, None))
        }
    }
}

/// Lexically normalize an absolute path by collapsing `.` and `..`
/// components without touching the filesystem, so `sub/../gate.toml` maps
/// cleanly into the workspace even when the intermediate directory is absent.
fn normalize_manifest_absolute(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(Path::new("/")),
            Component::CurDir => {}
            Component::ParentDir => {
                let _ = normalized.pop();
            }
            Component::Normal(value) => normalized.push(value),
        }
    }
    normalized
}

/// Canonicalize the longest existing prefix of `path` and re-append the
/// non-existent tail components lexically, so a missing manifest still maps
/// while existing symlinked parents (including across `..`) resolve exactly
/// like the kernel would.
fn canonicalize_manifest_lenient(path: &Path) -> Option<PathBuf> {
    let mut existing = path.to_path_buf();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match std::fs::canonicalize(&existing) {
            Ok(canonical) => {
                let mut resolved = canonical;
                for part in tail.into_iter().rev() {
                    resolved.push(part);
                }
                return Some(resolved);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let name = existing.file_name()?;
                tail.push(name.to_owned());
                existing = existing.parent()?.to_path_buf();
            }
            Err(_) => return None,
        }
    }
}

fn relative_normal_components(rel: &Path) -> Option<Vec<String>> {
    let mut components = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(value) => components.push(value.to_string_lossy().into_owned()),
            Component::CurDir => {}
            _ => return None,
        }
    }
    if components.is_empty() {
        None
    } else {
        Some(components)
    }
}

/// Compute every repo-relative spelling of the manifest file for base-ref
/// lookup (the lexical path first, then the kernel-resolved canonical path
/// when they differ). Requires BOTH the lexically normalized path AND the
/// canonicalized parent chain to stay inside the canonicalized workspace
/// root, so `repo/escape/../notbase.toml` cannot traverse a symlink out of
/// the workspace while appearing normalized inside it.
fn manifest_workspace_rel_paths(workspace: &Path, manifest: &Path) -> Option<Vec<String>> {
    let workspace_canonical =
        std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let absolute = if manifest.is_absolute() {
        manifest.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(manifest)
    };
    let lexical = normalize_manifest_absolute(&absolute);
    let lexical_rel = lexical
        .strip_prefix(&workspace_canonical)
        .ok()
        .or_else(|| lexical.strip_prefix(workspace).ok())?;
    let canonical = canonicalize_manifest_lenient(&absolute)?;
    let canonical_rel = canonical.strip_prefix(&workspace_canonical).ok()?;
    let lexical_components = relative_normal_components(lexical_rel)?;
    let canonical_components = relative_normal_components(canonical_rel)?;
    let lexical_path = lexical_components.join("/");
    let canonical_path = canonical_components.join("/");
    let mut paths = vec![lexical_path];
    if canonical_path != paths[0] {
        paths.push(canonical_path);
    }
    Some(paths)
}

/// Directly evaluate the effective floor's protected rules plus the
/// unconditional built-in build-time (`build.rs`, `.cargo/`) and planted
/// cache-dir (`node_modules/`, `target/`) guards against the supplied change
/// list, independent of the candidate stage graph. The built-in guards run
/// even when `protected_paths` is empty. Returns `Ok(None)` when no change
/// list was supplied or every changed path is clear; `Ok(Some(message))` on a
/// violation and `Err(message)` on an unsafe changed path.
fn check_direct_protected_paths(
    floor: &EffectiveTrustFloor,
    changed: &[String],
    changed_provided: bool,
) -> Result<Option<String>, String> {
    if !changed_provided {
        return Ok(None);
    }
    match dag::audit_changed_paths(&floor.protected_paths, changed)? {
        Some(violation) => Ok(Some(format!(
            "{}: {}",
            violation.reason,
            violation.paths.join(" ")
        ))),
        None => Ok(None),
    }
}

/// Ensure the built-in secure-default protected paths are always part of the
/// effective verify floor. `local_verify()` relaxes sandbox/audit defaults for
/// ergonomic local runs, but the gate kernel and workspace manifests/lockfiles
/// must never become silently writable just because the candidate omitted
/// `[trust_floor] protected_paths` or --git-base was not supplied.
fn enforce_builtin_protected_paths(floor: &mut EffectiveTrustFloor) {
    for path in trust::DEFAULT_PROTECTED_PATHS {
        if !floor
            .protected_paths
            .iter()
            .any(|existing| existing == path)
        {
            floor.protected_paths.push((*path).to_string());
            floor.protected_path_sources.insert((*path).to_string());
        }
    }
    floor.protected_paths.sort();
}

/// Force a passed/cannot-judge outcome to `Rejected` when the direct
/// protected-path audit found a violation that the stage graph failed to
/// surface (for example, the candidate bypassed its own audit stage).
fn enforce_direct_rejection(outcome: &mut PipelineRunOutcome, message: &str) {
    if outcome.overall == PipelineOverall::Rejected {
        return;
    }
    outcome.overall = PipelineOverall::Rejected;
    outcome
        .floor_enforcement
        .push(format!("direct_protected_audit: {message}"));
    outcome.counts.total += 1;
    outcome.counts.rejected += 1;
    let detail = format!("static_audit: {message}");
    outcome.stages.push(StageRecord {
        id: "protected_paths".to_string(),
        kind: "static_audit".to_string(),
        status: StageStatus::Rejected,
        verdict: Some(StageStatus::Rejected.code().to_string()),
        reason: Some(message.to_string()),
        reasons: Vec::new(),
        attempts: Vec::new(),
        exit_code: Some(1),
        duration_ms: 0,
        cache_key: String::new(),
        matched_changed: Vec::new(),
        stdout_preview: detail,
        stderr_preview: String::new(),
        timed_out: false,
        metrics: Vec::new(),
        trust_floor_violation: true,
    });
}

/// Load the base ref's `[ab_policy]` and `[trust_floor]` projection from
/// `<base_sha>:<rel_path>` when that manifest exists on the base ref.
fn load_base_manifest_snapshot(
    workspace: &Path,
    base_sha: &str,
    rel_path: &str,
) -> Result<Option<ManifestPolicySnapshot>, String> {
    let spec = format!("{base_sha}:{rel_path}");
    let probe = git_raw_output(workspace, &["cat-file", "-e", &spec])?;
    if !probe.status.success() {
        return Ok(None);
    }
    let out = git_raw_output(workspace, &["cat-file", "-p", &spec])?;
    if !out.status.success() {
        return Err(format!(
            "git cat-file -p {spec} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let text = String::from_utf8(out.stdout)
        .map_err(|err| format!("base manifest `{rel_path}` at {base_sha} is not UTF-8: {err}"))?;
    parse_manifest_policy_snapshot(&text, ManifestTrustMode::LocalVerify)
        .map(Some)
        .map_err(|err| format!("invalid base manifest `{rel_path}` at {base_sha}: {err}"))
}

fn print_verify_dry_run(plan: &PipelinePlan) {
    let stage_by_id: BTreeMap<&str, &PlanStage> =
        plan.stages.iter().map(|s| (s.id.as_str(), s)).collect();
    let run_count = plan.stages.iter().filter(|s| s.would_run).count();
    let skip_count = plan.stages.len().saturating_sub(run_count);
    eprintln!(
        "spawn-gate verify [dry-run]: pipeline `{}` ({} stages: {} run, {} skip; {} waves)",
        plan.name,
        plan.stages.len(),
        run_count,
        skip_count,
        plan.waves.len()
    );
    for (wave_idx, wave) in plan.waves.iter().enumerate() {
        eprintln!("wave {}:", wave_idx + 1);
        for id in wave {
            if let Some(stage) = stage_by_id.get(id.as_str()) {
                let marker = if stage.would_run {
                    "RUN             "
                } else {
                    "SKIP (unchanged)"
                };
                eprintln!(
                    "  {marker}  {id}  [{}, {}s]  {}",
                    stage.concurrency, stage.timeout_s, stage.action
                );
            }
        }
    }
}

fn tail_lines(text: &str, max_lines: usize) -> Vec<&str> {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].to_vec()
}

fn stage_detail(record: &StageRecord) -> String {
    if let Some(reason) = &record.reason
        && !reason.is_empty()
    {
        return reason.clone();
    }
    match record.exit_code {
        Some(code) => format!("exit {code}"),
        None => record.status.code().to_string(),
    }
}

fn print_verify_ledger(ir: &GatePipelineIr, outcome: &PipelineRunOutcome) {
    const FAILURE_TAIL_LINES: usize = 40;

    let waves = compute_waves(ir);
    let mut wave_of: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, wave) in waves.iter().enumerate() {
        for id in wave {
            wave_of.insert(id.as_str(), idx + 1);
        }
    }

    let status_w = outcome
        .stages
        .iter()
        .map(|s| s.status.code().len())
        .max()
        .unwrap_or(6)
        .max("status".len());
    let stage_w = outcome
        .stages
        .iter()
        .map(|s| s.id.len())
        .max()
        .unwrap_or(5)
        .max("stage".len());

    eprintln!(
        "{:<status_w$} | {:<stage_w$} | {:>7} | {:>4} | detail",
        "status", "stage", "wall_ms", "wave"
    );
    eprintln!(
        "{:-<status_w$}-+-{:-<stage_w$}-+---------+------+----------------------------------------",
        "", ""
    );

    for record in &outcome.stages {
        let wave = wave_of.get(record.id.as_str()).copied().unwrap_or(0);
        eprintln!(
            "{:<status_w$} | {:<stage_w$} | {:>7} | {:>4} | {}",
            record.status.code(),
            record.id,
            record.duration_ms,
            wave,
            stage_detail(record)
        );
    }

    eprintln!(
        "{:-<status_w$}-+-{:-<stage_w$}-+---------+------+----------------------------------------",
        "", ""
    );
    eprintln!(
        "overall: {} | accepted={} flaked={} rejected={} cannot_judge={} skipped={} | total wall_ms={}",
        outcome.overall.code(),
        outcome.counts.accepted,
        outcome.counts.flaked,
        outcome.counts.rejected + outcome.counts.main_red + outcome.counts.metric_regression,
        outcome.counts.cannot_judge,
        outcome.counts.skipped_unchanged + outcome.counts.skipped_dependency,
        outcome.duration_ms
    );

    for record in &outcome.stages {
        if !matches!(
            record.status,
            StageStatus::Rejected
                | StageStatus::MainRed
                | StageStatus::MetricRegression
                | StageStatus::CannotJudge
        ) {
            continue;
        }
        eprintln!("\n--- {} ({}) ---", record.id, record.status.code());
        if !record.stderr_preview.trim().is_empty() {
            eprintln!("[stderr (last {FAILURE_TAIL_LINES} lines)]");
            for line in tail_lines(&record.stderr_preview, FAILURE_TAIL_LINES) {
                eprintln!("  {line}");
            }
        }
        if !record.stdout_preview.trim().is_empty() {
            eprintln!("[stdout (last {FAILURE_TAIL_LINES} lines)]");
            for line in tail_lines(&record.stdout_preview, FAILURE_TAIL_LINES) {
                eprintln!("  {line}");
            }
        }
    }
}

/// Emit the A/B Markdown scorecard (always, even on rejection) plus the
/// merged JSON / verdict-out when requested.
fn emit_ab_outputs(
    opts: &VerifyCliOpts,
    report: &AbReport,
    outcome: Option<&PipelineRunOutcome>,
    name: &str,
) -> Result<(), String> {
    if let Some(md_path) = &opts.md_out {
        let markdown = render_markdown_scorecard(report);
        write_text_atomic(md_path, &markdown)
            .map_err(|err| format!("write --md-out {}: {err}", md_path.display()))?;
    }
    if opts.json || opts.verdict_out.is_some() {
        let mut value = match outcome {
            Some(outcome) => {
                serde_json::to_value(outcome).map_err(|err| format!("serialize outcome: {err}"))?
            }
            None => rejected_scaffold(name),
        };
        merge_report_into_json(&mut value, report);
        let json = serde_json::to_string_pretty(&value)
            .map_err(|err| format!("serialize A/B report: {err}"))?;
        if opts.json {
            println!("{json}");
        }
        if let Some(verdict_path) = &opts.verdict_out
            && let Err(err) = write_verdict_atomic(verdict_path, &json)
        {
            return Err(format!(
                "write --verdict-out {}: {err}",
                verdict_path.display()
            ));
        }
    }
    Ok(())
}

/// Emit a schema-complete rejected JSON verdict/verdict-out and Markdown
/// scorecard for an early fail-closed rejection (for example a base-anchored
/// manifest contract violation) that happens before the pipeline/A-B report is
/// built.
fn emit_early_rejection(
    opts: &VerifyCliOpts,
    name: &str,
    stage: &str,
    rule: &str,
    detail: &str,
) -> Result<(), String> {
    if !opts.json && opts.verdict_out.is_none() && opts.md_out.is_none() {
        return Ok(());
    }
    let violation = AbViolation::new(stage, rule, "gate.toml", detail, None);
    let report = AbReport {
        tool: "spawn-gate-ab",
        ab_version: 1,
        generated_at: iso_now(),
        base_ref: String::new(),
        base_sha: String::new(),
        head_sha: String::new(),
        ab_verdict: "rejected".to_string(),
        ab_policy: AbPolicy::DirectVerify {},
        override_mode: opts.ab_policy.clone(),
        diff_stats: DiffStats {
            files_changed: 0,
            insertions: 0,
            deletions: 0,
            net_loc: 0,
            prod_net_loc: 0,
            test_net_loc: 0,
            max_prod_net_loc: None,
            bloat_ok: true,
        },
        violations: vec![violation],
        stage_progress: GateStageProgress::new(GateStage::StaticAudit {}, 1),
        progress_delta: None,
        amdahl_summary: None,
        benchmarks: Vec::new(),
        skipped_benchmarks: Vec::new(),
        executed_stages: Vec::new(),
        allow_large_pr: opts.allow_large_pr,
    };
    emit_ab_outputs(opts, &report, None, name)
}

/// Build the canonical [`AbReport`] from the gathered A/B state.
#[allow(clippy::too_many_arguments)]
fn build_ab_report(
    opts: &VerifyCliOpts,
    prev_progress: Option<GateStageProgress>,
    base_ref: &str,
    base_sha: &str,
    head_sha: &str,
    policy: AbPolicy,
    stats: DiffStats,
    violations: Vec<AbViolation>,
    progress: GateStageProgress,
    benchmarks: Vec<PairedAbResult>,
    skipped_benchmarks: Vec<String>,
    executed_stages: Vec<StageLine>,
) -> AbReport {
    let delta = prev_progress.map(|prev| progress.compare(prev));
    let amdahl_summary = build_amdahl_summary(&benchmarks);
    let rejected = progress.rank < GateStage::Accepted {}.rank();
    AbReport {
        tool: "spawn-gate-ab",
        ab_version: 1,
        generated_at: iso_now(),
        base_ref: base_ref.to_string(),
        base_sha: base_sha.to_string(),
        head_sha: head_sha.to_string(),
        ab_verdict: if rejected { "rejected" } else { "accepted" }.to_string(),
        ab_policy: policy,
        override_mode: opts.ab_policy.clone(),
        diff_stats: stats,
        violations,
        stage_progress: progress,
        progress_delta: delta,
        amdahl_summary,
        benchmarks,
        skipped_benchmarks,
        executed_stages,
        allow_large_pr: opts.allow_large_pr,
    }
}

/// State gathered by the A/B preflight and consumed after the DAG run.
struct AbCtx {
    base: String,
    base_sha: String,
    head_sha: String,
    policy: AbPolicy,
    stats: DiffStats,
    prev_progress: Option<GateStageProgress>,
    /// Manifest-declared `paired_ab` stages excluded from the compiled IR by
    /// `--profile`/`--only` selection.
    excluded_paired: Vec<String>,
    /// Base-anchored `paired_ab` stage ids from the base manifest. Only these
    /// stages can satisfy policy-required paired A/B evidence.
    base_paired_ids: BTreeSet<String>,
}

/// Whether a stage record represents a hard verification failure.
fn is_failed_stage(record: &StageRecord) -> bool {
    matches!(
        record.status,
        StageStatus::Rejected
            | StageStatus::MainRed
            | StageStatus::MetricRegression
            | StageStatus::CannotJudge
    )
}

/// Map the first failed pipeline stage to its gradient rung and count the bad
/// stage records (rejected / main-red / metric-regression / cannot-judge).
fn pipeline_failure_progress(outcome: &PipelineRunOutcome) -> GateStageProgress {
    let failed = outcome.stages.iter().filter(|s| is_failed_stage(s)).count();
    let stage = outcome
        .stages
        .iter()
        .find(|s| is_failed_stage(s))
        .map_or(GateStage::Scenario {}, |s| {
            GateStage::from_stage_kind(&s.kind)
        });
    GateStageProgress::new(stage, failed.max(1))
}

/// Convert failed pipeline stage records into structured A/B violations.
fn pipeline_violations(outcome: &PipelineRunOutcome) -> Vec<AbViolation> {
    outcome
        .stages
        .iter()
        .filter(|s| is_failed_stage(s))
        .map(|s| {
            let detail = s
                .reason
                .clone()
                .filter(|r| !r.is_empty())
                .unwrap_or_else(|| format!("stage status {}", s.status.code()));
            AbViolation::new(
                GateStage::from_stage_kind(&s.kind).as_wire(),
                "pipeline-stage-failed",
                s.id.clone(),
                detail,
                None,
            )
        })
        .collect()
}

/// Run the interleaved paired benchmarks, merge pipeline + A/B failures into
/// the scorecard/JSON, and map the final exit code.
#[allow(clippy::too_many_lines)]
fn run_ab_phase(
    opts: &VerifyCliOpts,
    workspace: &Path,
    full_ir: &GatePipelineIr,
    ctx: &AbCtx,
    outcome: &PipelineRunOutcome,
    managed_ids: &BTreeSet<String>,
) -> ExitCode {
    // Explicit user intent (`--only`, `--reconcile-e2e`, or `--all`) forces the
    // paired benchmark even on the DirectVerify fast path. `--all` is mutually
    // exclusive with `--git-base` at parse time but is honored for completeness.
    let force_bench = !opts.only.is_empty()
        || opts.reconcile_e2e
        || matches!(opts.changed_source, VerifyChangedSource::All);

    let mut benchmarks: Vec<PairedAbResult> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut bench_violations: Vec<AbViolation> = Vec::new();
    let mut base_anchored_benchmarks = 0usize;

    for stage in &full_ir.stages {
        let Some(paired) = &stage.paired_ab else {
            continue;
        };
        if !managed_ids.contains(&stage.id) {
            // Kept in the ordinary DAG because an external stage depends on it.
            skipped.push(stage.id.clone());
            continue;
        }
        let should_run = ctx.policy.requires_paired() || force_bench;
        if !should_run {
            skipped.push(stage.id.clone());
            eprintln!(
                "verify: A/B DirectVerify fast path: skipping paired benchmark `{}`",
                stage.id
            );
            continue;
        }
        let StageActionIr::Command { argv } = &stage.action else {
            bench_violations.push(AbViolation::new(
                "benchmark",
                "bench-action-invalid",
                stage.id.clone(),
                "paired_ab requires a cmd action",
                None,
            ));
            continue;
        };

        let (base_ref, base_label) = if opts.reconcile_e2e {
            match paired.anchor.as_deref() {
                Some(anchor) => match resolve_ref_sha(workspace, anchor) {
                    Ok(sha) => (sha, anchor.to_string()),
                    Err(message) => {
                        bench_violations.push(AbViolation::new(
                            "benchmark",
                            "bench-infra-error",
                            stage.id.clone(),
                            message,
                            None,
                        ));
                        continue;
                    }
                },
                None => (ctx.base_sha.clone(), ctx.base.clone()),
            }
        } else {
            // Base A is the pinned base SHA (worktree add also re-resolves to
            // a SHA, defense in depth).
            (ctx.base_sha.clone(), ctx.base.clone())
        };
        let host_home = resolve_host_home();
        let request = PairedAbRequest {
            workspace,
            stage_id: &stage.id,
            cmd: argv,
            cfg: paired,
            base_ref: &base_ref,
            base_ref_label: &base_label,
            head_sha: &ctx.head_sha,
            prod_net_loc: ctx.stats.prod_net_loc,
            policy: ctx.policy,
            sandbox: stage.sandbox,
            timeout_s: stage.timeout_s,
            host_home: &host_home,
        };
        match run_paired_ab_stage(&request) {
            Ok(result) => {
                if result.command_failed {
                    bench_violations.push(AbViolation::new(
                        "benchmark",
                        "bench-command-failed",
                        stage.id.clone(),
                        result
                            .command_detail
                            .clone()
                            .unwrap_or_else(|| "benchmark command failed".to_string()),
                        None,
                    ));
                }
                if result.verdict.is_none() {
                    bench_violations.push(AbViolation::new(
                        "benchmark",
                        "bench-unclassifiable",
                        stage.id.clone(),
                        format!(
                            "paired benchmark timing was unclassifiable (base {:.3}ms vs candidate \
                             {:.3}ms); zero-duration/no-op or failed timings cannot satisfy A/B evidence",
                            result.base_median_ms, result.cand_median_ms
                        ),
                        None,
                    ));
                }
                if let Some(AbBenchVerdict::Regressed { speedup_bps }) = result.verdict {
                    bench_violations.push(AbViolation::new(
                        "benchmark",
                        "bench-regression",
                        stage.id.clone(),
                        format!(
                            "speedup {:.3}x ({speedup_bps} bps) below regress ratio {:.2}",
                            result.speedup, paired.regress_ratio
                        ),
                        None,
                    ));
                }
                if result.low_roi_bloat {
                    bench_violations.push(AbViolation::new(
                        "benchmark",
                        "low-roi-bloat",
                        stage.id.clone(),
                        format!(
                            "paired policy with {} net prod LOC > {} and verdict not improved",
                            result.prod_net_loc,
                            result
                                .max_unproven_prod_loc
                                .map_or_else(|| "?".to_string(), |cap| cap.to_string())
                        ),
                        None,
                    ));
                }
                eprintln!(
                    "verify: paired A/B `{}`: base {:.1}ms vs cand {:.1}ms -> {:.3}x {:?}",
                    stage.id,
                    result.base_median_ms,
                    result.cand_median_ms,
                    result.speedup,
                    result.verdict
                );
                if ctx.base_paired_ids.contains(&stage.id) {
                    base_anchored_benchmarks += 1;
                }
                benchmarks.push(result);
            }
            Err(message) => {
                eprintln!("verify: paired A/B `{}` failed: {message}", stage.id);
                bench_violations.push(AbViolation::new(
                    "benchmark",
                    "bench-infra-error",
                    stage.id.clone(),
                    message,
                    None,
                ));
            }
        }
    }

    if !ctx.excluded_paired.is_empty() {
        bench_violations.push(AbViolation::new(
            "benchmark",
            "bench-missing",
            String::new(),
            format!(
                "manifest declares paired_ab benchmark stage(s) skipped by --profile/--only \
                 selection: {}",
                ctx.excluded_paired.join(", ")
            ),
            None,
        ));
    } else if ctx.policy.requires_paired() && base_anchored_benchmarks == 0 {
        let detail = if skipped.is_empty() {
            format!(
                "policy `{}` requires paired A/B evidence, but no base-anchored paired_ab \
                 benchmark stage ran (candidate-added paired stages cannot self-certify; declare \
                 a paired benchmark in the base manifest, or check --profile/--only selection)",
                ctx.policy.as_wire()
            )
        } else {
            format!(
                "policy `{}` requires paired A/B evidence, but base-anchored paired benchmark \
                 stage(s) were skipped: {}",
                ctx.policy.as_wire(),
                skipped.join(", ")
            )
        };
        bench_violations.push(AbViolation::new(
            "benchmark",
            "bench-missing",
            String::new(),
            detail,
            None,
        ));
    }

    let mut violations = pipeline_violations(outcome);
    violations.extend(bench_violations);
    let bench_rejected = violations.iter().any(|v| v.stage == "benchmark");

    let pipeline_progress = pipeline_failure_progress(outcome);
    let progress = if outcome.overall == PipelineOverall::Rejected {
        let mut progress = pipeline_progress;
        if bench_rejected {
            let bench_count = violations.iter().filter(|v| v.stage == "benchmark").count();
            let bench_progress = GateStageProgress::new(GateStage::Benchmark {}, bench_count);
            if bench_progress.rank < progress.rank {
                progress = bench_progress;
            }
        }
        progress
    } else if bench_rejected {
        let bench_count = violations.iter().filter(|v| v.stage == "benchmark").count();
        GateStageProgress::new(GateStage::Benchmark {}, bench_count)
    } else if outcome.overall == PipelineOverall::CannotJudge {
        pipeline_progress
    } else {
        GateStageProgress::accepted()
    };

    let executed_stages: Vec<StageLine> = outcome
        .stages
        .iter()
        .map(|record| StageLine {
            id: record.id.clone(),
            kind: record.kind.clone(),
            status: record.status.code().to_string(),
            duration_ms: record.duration_ms,
        })
        .collect();

    let report = build_ab_report(
        opts,
        ctx.prev_progress,
        &ctx.base,
        &ctx.base_sha,
        &ctx.head_sha,
        ctx.policy,
        ctx.stats.clone(),
        violations,
        progress,
        benchmarks,
        skipped,
        executed_stages,
    );

    if let Err(message) = emit_ab_outputs(opts, &report, Some(outcome), &full_ir.name) {
        eprintln!("verify: {message}");
        return ExitCode::from(3);
    }

    eprintln!(
        "verify: A/B {} reached={} rank={} failed_checks={} delta={:?}",
        report.ab_verdict,
        report.stage_progress.reached.as_wire(),
        report.stage_progress.rank,
        report.stage_progress.failed_checks,
        report.progress_delta.map(ProgressDelta::as_wire)
    );

    if outcome.overall == PipelineOverall::Rejected || bench_rejected {
        ExitCode::from(1)
    } else if outcome.overall == PipelineOverall::CannotJudge {
        ExitCode::from(6)
    } else {
        ExitCode::SUCCESS
    }
}

/// `spawn-gate verify`: compile `gate.toml`, optionally compute changed paths
/// from `--git-base`, and print a dry-run plan or execute the DAG with a crisp
/// human-readable ledger on `stderr` (and optional `--json` on `stdout`).
#[allow(clippy::too_many_lines)]
pub fn cmd_verify(args: &[String]) -> ExitCode {
    let opts = match parse_verify_args(args) {
        Ok(opts) => opts,
        Err(message) if message == "__help__" => {
            println!("{VERIFY_HELP}");
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("verify: {message}");
            eprintln!("{VERIFY_HELP}");
            return ExitCode::from(2);
        }
    };

    // Read --prev-verdict before clearing stale output paths so callers that
    // reuse one path for both --prev-verdict and --verdict-out keep their
    // progress delta while still guaranteeing stale ACCEPTED artifacts never
    // survive an early exit-2/3/6 or --dry-run.
    let prev_progress = opts.prev_verdict.as_deref().and_then(load_prev_progress);
    for stale_path in [opts.verdict_out.as_deref(), opts.md_out.as_deref()]
        .into_iter()
        .flatten()
    {
        if let Err(message) = clear_stale_output_artifact(stale_path) {
            eprintln!("verify: {message}");
            return ExitCode::from(3);
        }
    }

    let workspace = match resolve_workspace_dir(opts.workspace.as_deref()) {
        Ok(workspace) => workspace,
        Err(message) => {
            eprintln!("verify: {message}");
            return ExitCode::from(2);
        }
    };

    if let Err(message) = ab::reject_hidden_index_flags_if_git_worktree(&workspace) {
        eprintln!("verify: {message}");
        return ExitCode::from(2);
    }

    // Pin --git-base to a resolved SHA once up front so every git diff/log/
    // rev-list/worktree call sees the same base commit.
    let pinned_git_base: Option<String> = match &opts.changed_source {
        VerifyChangedSource::GitBase(base) => match resolve_ref_sha(&workspace, base) {
            Ok(sha) => Some(sha),
            Err(message) => {
                eprintln!("verify: {message}");
                return ExitCode::from(2);
            }
        },
        _ => None,
    };

    let manifest_path = opts
        .manifest
        .clone()
        .unwrap_or_else(|| workspace.join("gate.toml"));
    let manifest_rel_paths = manifest_workspace_rel_paths(&workspace, &manifest_path);
    let Some(manifest_rel_paths) = manifest_rel_paths else {
        eprintln!(
            "verify: --manifest `{}` cannot be mapped inside workspace `{}`; \
             refusing to silently skip base-ref manifest anchoring",
            manifest_path.display(),
            workspace.display()
        );
        return ExitCode::from(2);
    };
    let manifest_text =
        match crate::static_checks::read_protocol_utf8_bounded(&manifest_path, "manifest") {
            Ok(text) => text,
            Err(err) => {
                eprintln!("verify: {err}");
                return ExitCode::from(2);
            }
        };
    let run_all = matches!(&opts.changed_source, VerifyChangedSource::All);
    let compile_opts =
        ManifestCompileOptions::local_verify(opts.profile.as_deref(), &opts.only, run_all);
    let (ir, candidate_snapshot) =
        match manifest::compile_manifest_with_snapshot(&manifest_text, &compile_opts) {
            Ok(compiled) => compiled,
            Err(err) => {
                eprintln!("verify: {err}");
                return ExitCode::from(2);
            }
        };
    let declared_paired_ids: Vec<String> = candidate_snapshot
        .stages
        .iter()
        .filter(|contract| contract.stage.paired_ab.is_some())
        .map(|contract| contract.id.clone())
        .collect();

    // Never trust a candidate-authored gate.toml alone: when --git-base is
    // given and the manifest exists on the base ref under EITHER its lexical
    // or canonical spelling, load its [ab_policy], [trust_floor], and stage
    // contracts and enforce the monotonic union / base-anchored stage
    // contract against the candidate. When --git-base is absent but the
    // workspace is a git worktree, still implicitly anchor against HEAD so an
    // uncommitted candidate manifest cannot silently strip or weaken the
    // committed trust floor, protected paths, [ab_policy], plugins, or stage
    // contracts. Non-git local workspaces remain supported for documented
    // local CLI verification.
    let mut base_manifests: Vec<ManifestPolicySnapshot> = Vec::new();
    let implicit_head_base: Option<String> = if pinned_git_base.is_none() {
        resolve_ref_sha(&workspace, "HEAD").ok()
    } else {
        None
    };
    let anchor_sha = pinned_git_base.as_deref().or(implicit_head_base.as_deref());
    if let Some(base_sha) = anchor_sha {
        for rel_path in &manifest_rel_paths {
            match load_base_manifest_snapshot(&workspace, base_sha, rel_path) {
                Ok(Some(snapshot)) => base_manifests.push(snapshot),
                Ok(None) => {}
                Err(message) => {
                    eprintln!("verify: {message}");
                    return ExitCode::from(2);
                }
            }
        }
    }
    let trusted_quorum_owners: Option<BTreeSet<String>> = if base_manifests.is_empty() {
        None
    } else {
        Some(
            base_manifests
                .iter()
                .flat_map(|snapshot| snapshot.stages.iter().map(|contract| contract.id.clone()))
                .collect(),
        )
    };
    let explicit_selection = opts.profile.is_some() || !opts.only.is_empty();
    let mut base_violations: Vec<String> = Vec::new();
    for base in &base_manifests {
        if let Err(violations) =
            validate_base_anchored_manifest_snapshot(base, &candidate_snapshot, explicit_selection)
        {
            for violation in violations {
                if !base_violations.contains(&violation) {
                    base_violations.push(violation);
                }
            }
        }
    }
    if !base_violations.is_empty() {
        for violation in &base_violations {
            eprintln!("verify: base-anchored stage contract violation: {violation}");
        }
        if let Err(message) = emit_early_rejection(
            &opts,
            &ir.name,
            "static_audit",
            "manifest-stage-contract",
            &base_violations.join("; "),
        ) {
            eprintln!("verify: {message}");
            return ExitCode::from(3);
        }
        return ExitCode::from(1);
    }

    // Inside a git worktree, a live non-git-base verification cannot reliably
    // distinguish base history from candidate commits, so candidate-authored
    // manifest trust floors/protected paths could be stripped silently. Fail
    // closed unless the operator either supplies --git-base or explicitly
    // pins an operator trust floor (or asks for a dry-run plan).
    if pinned_git_base.is_none()
        && !opts.dry_run
        && opts.trust_floor.is_none()
        && implicit_head_base.is_some()
    {
        eprintln!(
            "verify: git worktree detected without --git-base; pass --git-base <ref> \
             (or --trust-floor <file>) so base-anchored trust floor and protected-path \
             checks cannot be skipped silently (use --dry-run for planning)"
        );
        return ExitCode::from(2);
    }

    let platform = match load_platform_floor_or(
        opts.trust_floor.as_deref(),
        PlatformTrustFloor::local_verify(),
    ) {
        Ok(floor) => floor,
        Err(message) => {
            eprintln!("verify: {message}");
            return ExitCode::from(2);
        }
    };
    let mut project_floor = ir.trust_floor.clone();
    for base in &base_manifests {
        project_floor = merge_trust_floor_strongest(&project_floor, &base.trust_floor);
    }
    let mut effective = match merge_trust_overlay(&platform, &project_floor) {
        Ok(effective) => effective,
        Err(violation) => {
            eprintln!(
                "verify: trust overlay rejected [{}]: {violation}",
                violation.code()
            );
            if let Err(err) = emit_early_rejection(
                &opts,
                &ir.name,
                "static_audit",
                "trust-overlay-rejected",
                &format!("[{}] {violation}", violation.code()),
            ) {
                eprintln!("verify: {err}");
                return ExitCode::from(3);
            }
            return ExitCode::from(1);
        }
    };
    enforce_builtin_protected_paths(&mut effective.floor);

    let (changed, changed_provided, cached_untracked) =
        match load_verify_changed(&opts.changed_source, &workspace, pinned_git_base.as_deref()) {
            Ok(loaded) => loaded,
            Err(message) => {
                eprintln!("verify: {message}");
                return ExitCode::from(2);
            }
        };
    if opts.trust_floor.is_some() && !platform.protected_paths.is_empty() && !changed_provided {
        eprintln!(
            "verify: --trust-floor declares protected_paths but no change list was supplied; \
             pass --changed, --changed-nul, or --git-base so protected-path checks can run"
        );
        return ExitCode::from(2);
    }

    // Enforce the effective floor's protected paths directly against the
    // change list, independent of whatever stage graph the candidate declared.
    let direct_protected_violation =
        check_direct_protected_paths(&effective.floor, &changed, changed_provided);
    let direct_protected_violation = match direct_protected_violation {
        Ok(violation) => violation,
        Err(message) => {
            eprintln!("verify: static_audit rejected: {message}");
            if let Err(err) = emit_early_rejection(
                &opts,
                &ir.name,
                "static_audit",
                "protected-path-unsafe",
                &message,
            ) {
                eprintln!("verify: {err}");
                return ExitCode::from(3);
            }
            return ExitCode::from(1);
        }
    };

    if opts.dry_run {
        if let Some(message) = &direct_protected_violation {
            eprintln!("verify: static_audit rejected: {message}");
            if let Err(err) = emit_early_rejection(
                &opts,
                &ir.name,
                "static_audit",
                "protected-path-unsafe",
                message,
            ) {
                eprintln!("verify: {err}");
                return ExitCode::from(3);
            }
            return ExitCode::from(1);
        }
        let plan = match build_plan(&ir, &effective.floor, &changed, changed_provided) {
            Ok(plan) => plan,
            Err(PreflightError::Trust(violation)) => {
                eprintln!(
                    "verify: trust floor rejected pipeline [{}]: {violation}",
                    violation.code()
                );
                if let Err(err) = emit_early_rejection(
                    &opts,
                    &ir.name,
                    "static_audit",
                    "trust-floor-preflight",
                    &format!("[{}] {violation}", violation.code()),
                ) {
                    eprintln!("verify: {err}");
                    return ExitCode::from(3);
                }
                return ExitCode::from(1);
            }
            Err(err @ PreflightError::MissingChangedInput) => {
                eprintln!("verify: {err}");
                return ExitCode::from(6);
            }
        };
        if opts.json {
            match serde_json::to_string_pretty(&plan) {
                Ok(json) => println!("{json}"),
                Err(err) => {
                    eprintln!("verify: failed to serialize plan: {err}");
                    return ExitCode::from(2);
                }
            }
        } else {
            print_verify_dry_run(&plan);
        }
        return ExitCode::SUCCESS;
    }

    // A live `--all` run supplies no change list, so protected-path checks
    // cannot be audited. Fail closed rather than silently skipping them;
    // planning dry-runs remain allowed above.
    if matches!(opts.changed_source, VerifyChangedSource::All) {
        eprintln!(
            "verify: --all cannot audit protected paths without a change list; \
             use --git-base <ref> for a live run (or --dry-run for planning)"
        );
        return ExitCode::from(2);
    }

    // --- Native A/B verification (requires [ab_policy] + --git-base) ---
    let mut merged_base_ab_policy: Option<AbPolicyConfig> = None;
    for base in &base_manifests {
        let Some(base_cfg) = base.ab_policy.as_ref() else {
            continue;
        };
        merged_base_ab_policy = Some(match merged_base_ab_policy {
            Some(existing) => {
                merge_ab_policy_configs(Some(base_cfg), Some(&existing), None).unwrap_or(existing)
            }
            None => base_cfg.clone(),
        });
    }
    let primary_manifest_rel_path = manifest_rel_paths.first().map(String::as_str);
    let mut effective_ab_policy = merge_ab_policy_configs(
        ir.ab_policy.as_ref(),
        merged_base_ab_policy.as_ref(),
        primary_manifest_rel_path,
    );
    if let Some(cfg) = &mut effective_ab_policy
        && let Some(primary) = primary_manifest_rel_path
        && cfg.meta_paths.iter().any(|path| path == primary)
    {
        for rel_path in &manifest_rel_paths {
            if !cfg.meta_paths.contains(rel_path) {
                cfg.meta_paths.push(rel_path.clone());
            }
        }
    }
    if effective_ab_policy.is_some()
        && !matches!(&opts.changed_source, VerifyChangedSource::GitBase(_))
    {
        eprintln!(
            "verify: manifest [ab_policy] requires --git-base <ref>; \
             --changed/--changed-nul/--all cannot enforce A/B policy \
             (use --dry-run for planning only)"
        );
        return ExitCode::from(2);
    }
    let ab_base = match &opts.changed_source {
        VerifyChangedSource::GitBase(base) => Some(base.clone()),
        _ => None,
    };
    let ab_active = effective_ab_policy.is_some() && ab_base.is_some();
    let mut ab_ctx: Option<AbCtx> = None;
    // Paired-benchmark stages removed from the ordinary DAG (driven by the
    // interleaved paired runner instead).
    let mut ab_managed_ids: BTreeSet<String> = BTreeSet::new();

    if ab_active {
        let cfg = effective_ab_policy.clone().expect("ab_active implies Some");
        let base = ab_base.as_deref().expect("ab_active implies a base ref");
        let override_mode = opts.ab_policy.as_deref().filter(|mode| *mode != "auto");
        let base_sha = pinned_git_base
            .clone()
            .expect("--git-base was pinned up front");
        let head_sha = match resolve_ref_sha(&workspace, "HEAD") {
            Ok(sha) => sha,
            Err(message) => {
                eprintln!("verify: {message}");
                return ExitCode::from(2);
            }
        };
        let (subjects, hygiene) =
            match ab::inspect_commits(&workspace, &base_sha, cfg.check_commit_hygiene) {
                Ok(inspected) => inspected,
                Err(message) => {
                    eprintln!("verify: {message}");
                    return ExitCode::from(2);
                }
            };
        let policy = match classify_ab_policy(&cfg, &subjects, &changed, override_mode) {
            Ok(policy) => policy,
            Err(message) => {
                eprintln!("verify: {message}");
                return ExitCode::from(2);
            }
        };
        let cached_untracked_ref = cached_untracked
            .as_ref()
            .map(|(mb, paths)| (mb.as_str(), paths.as_slice()));
        let stats = match ab::compute_diff_stats_with_untracked(
            &workspace,
            &base_sha,
            &cfg,
            cached_untracked_ref,
        ) {
            Ok(stats) => stats,
            Err(message) => {
                eprintln!("verify: {message}");
                return ExitCode::from(2);
            }
        };

        // L1 commit hygiene (rank 10) hard stop.
        if !hygiene.is_empty() {
            let progress = GateStageProgress::new(GateStage::ContractHygiene {}, hygiene.len());
            let report = build_ab_report(
                &opts,
                prev_progress,
                base,
                &base_sha,
                &head_sha,
                policy,
                stats,
                hygiene,
                progress,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            if let Err(message) = emit_ab_outputs(&opts, &report, None, &ir.name) {
                eprintln!("verify: {message}");
                return ExitCode::from(3);
            }
            eprintln!(
                "verify: A/B rejected at contract_hygiene ({} violation(s))",
                progress.failed_checks
            );
            return ExitCode::from(1);
        }

        // L1.5 hard production-LOC bloat guard (rank 20).
        if let Some(cap) = cfg.max_prod_net_loc
            && !opts.allow_large_pr
            && stats.prod_net_loc > cap
        {
            let violation = AbViolation::new(
                "static_audit",
                "prod-bloat-exceeded",
                String::new(),
                format!(
                    "prod_net_loc={} exceeds max_prod_net_loc={cap} (non-prod globs excluded; \
                     --allow-large-pr authorizes a large PR)",
                    stats.prod_net_loc
                ),
                None,
            );
            let progress = GateStageProgress::new(GateStage::StaticAudit {}, 1);
            let report = build_ab_report(
                &opts,
                prev_progress,
                base,
                &base_sha,
                &head_sha,
                policy,
                stats,
                vec![violation],
                progress,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            if let Err(message) = emit_ab_outputs(&opts, &report, None, &ir.name) {
                eprintln!("verify: {message}");
                return ExitCode::from(3);
            }
            eprintln!("verify: A/B rejected at static_audit (prod LOC bloat)");
            return ExitCode::from(1);
        }

        // A paired-benchmark stage is safe to move off the ordinary DAG only
        // when no retained (non-managed) stage depends on it.
        for stage in &ir.stages {
            if stage.paired_ab.is_none() {
                continue;
            }
            let has_external_dependent = ir
                .stages
                .iter()
                .any(|other| other.paired_ab.is_none() && other.depends_on.contains(&stage.id));
            if !has_external_dependent {
                ab_managed_ids.insert(stage.id.clone());
            }
        }

        let selected_ids: BTreeSet<&str> =
            ir.stages.iter().map(|stage| stage.id.as_str()).collect();
        let base_paired_ids: BTreeSet<String> = base_manifests
            .iter()
            .flat_map(|snapshot| {
                snapshot
                    .stages
                    .iter()
                    .filter(|contract| contract.stage.paired_ab.is_some())
                    .map(|contract| contract.id.clone())
            })
            .collect();
        let excluded_paired: Vec<String> = declared_paired_ids
            .iter()
            .filter(|id| {
                !selected_ids.contains(id.as_str()) && base_paired_ids.contains(id.as_str())
            })
            .cloned()
            .collect();
        ab_ctx = Some(AbCtx {
            base: base.to_string(),
            base_sha,
            head_sha,
            policy,
            stats,
            prev_progress,
            excluded_paired,
            base_paired_ids,
        });
    }

    // Ordinary DAG IR with A/B-managed benchmark stages removed.
    let pipeline_ir = if ab_active && !ab_managed_ids.is_empty() {
        let mut filtered = ir.clone();
        filtered
            .stages
            .retain(|stage| !ab_managed_ids.contains(&stage.id));
        filtered
            .topo_order
            .retain(|id| !ab_managed_ids.contains(id));
        filtered
    } else {
        ir.clone()
    };

    if let Err(preflight) = preflight_pipeline(&pipeline_ir, &effective.floor, changed_provided) {
        match preflight {
            PreflightError::Trust(violation) => {
                eprintln!(
                    "verify: trust floor rejected pipeline [{}]: {violation}",
                    violation.code()
                );
                if let Err(err) = emit_early_rejection(
                    &opts,
                    &ir.name,
                    "static_audit",
                    "trust-floor-preflight",
                    &format!("[{}] {violation}", violation.code()),
                ) {
                    eprintln!("verify: {err}");
                    return ExitCode::from(3);
                }
                return ExitCode::from(1);
            }
            PreflightError::MissingChangedInput => {
                eprintln!("verify: {preflight}");
                return ExitCode::from(6);
            }
        }
    }

    let baseline = match load_baseline_metrics(opts.baseline_metrics.as_deref()) {
        Ok(baseline) => baseline,
        Err(message) => {
            eprintln!("verify: {message}");
            return ExitCode::from(2);
        }
    };

    let registry = match &opts.plugin_dir {
        Some(dir) => match PluginRegistry::load_from_dir(dir, &ir.plugins) {
            Ok(registry) => registry,
            Err(error) => {
                eprintln!("verify: plugin registry rejected: {error}");
                return ExitCode::from(registry_exit_code(&error));
            }
        },
        None if ir.plugins.is_empty() => PluginRegistry::empty(),
        None => {
            eprintln!("verify: --plugin-dir <dir> is required when the manifest declares plugins");
            return ExitCode::from(2);
        }
    };

    let executor = SubprocessStageExecutor::new(resolve_bwrap_program(), resolve_host_home());
    let mut outcome = dag::run_pipeline_with_trusted_quorum_owners(
        &pipeline_ir,
        &effective.floor,
        &registry,
        &executor,
        &changed,
        changed_provided,
        &baseline,
        &workspace,
        trusted_quorum_owners.as_ref(),
    );
    if let Some(message) = &direct_protected_violation {
        enforce_direct_rejection(&mut outcome, message);
    }

    for finding in &outcome.floor_enforcement {
        eprintln!("verify: floor enforcement: {finding}");
    }
    print_verify_ledger(&pipeline_ir, &outcome);

    if let Some(ctx) = ab_ctx {
        return run_ab_phase(&opts, &workspace, &ir, &ctx, &outcome, &ab_managed_ids);
    }

    if opts.json || opts.verdict_out.is_some() {
        let json = match serde_json::to_string_pretty(&outcome) {
            Ok(json) => json,
            Err(err) => {
                eprintln!("verify: failed to serialize outcome: {err}");
                return ExitCode::from(2);
            }
        };
        if opts.json {
            println!("{json}");
        }
        if let Some(verdict_path) = &opts.verdict_out
            && let Err(err) = write_verdict_atomic(verdict_path, &json)
        {
            eprintln!(
                "verify: failed to write verdict-out {}: {err}",
                verdict_path.display()
            );
            return ExitCode::from(3);
        }
    }

    let code = match outcome.overall {
        PipelineOverall::Passed => 0,
        PipelineOverall::Rejected => 1,
        PipelineOverall::CannotJudge => 6,
    };
    ExitCode::from(code)
}

#[cfg(all(test, unix))]
mod manifest_anchor_tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::{Command, ExitCode};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{cmd_verify, manifest_workspace_rel_paths};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct Repo {
        root: PathBuf,
        repo: PathBuf,
    }

    impl Repo {
        fn new(label: &str) -> Self {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "sg-a88-manifest-{label}-{}-{id}",
                std::process::id()
            ));
            let repo = root.join("repo");
            fs::create_dir_all(&repo).expect("create fixture repo");
            let fx = Self { root, repo };
            fx.git(&["init", "-q"]);
            fx.git(&["symbolic-ref", "HEAD", "refs/heads/main"]);
            fx.git(&["config", "user.email", "gate-test@example.com"]);
            fx.git(&["config", "user.name", "Gate Test"]);
            fx
        }

        fn path(&self, rel: &str) -> PathBuf {
            self.repo.join(rel)
        }

        fn write(&self, rel: &str, content: &str) {
            let path = self.repo.join(rel);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create parent");
            }
            fs::write(path, content).expect("write fixture");
        }

        fn git(&self, args: &[&str]) {
            let out = Command::new("git")
                .current_dir(&self.repo)
                .args(args)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {args:?} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        fn commit(&self, message: &str) {
            self.git(&["add", "-A"]);
            self.git(&["commit", "-q", "-m", message]);
        }
    }

    impl Drop for Repo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn verify_args(repo: &Path, base: &str, manifest: &Path) -> Vec<String> {
        vec![
            "--workspace".to_string(),
            repo.to_string_lossy().into_owned(),
            "--git-base".to_string(),
            base.to_string(),
            "--manifest".to_string(),
            manifest.to_string_lossy().into_owned(),
        ]
    }

    #[test]
    fn audit88_manifest_lexical_spelling_is_checked_against_base_after_symlink_swap() {
        let fx = Repo::new("symlink-swap");
        let base_manifest = r#"schema = "spawn.gate.v1"
pipeline = "profile"
default_profile = "quick"
[[stage]]
id = "quick"
profiles = ["quick"]
cmd = ["/bin/true"]
[[stage]]
id = "full"
profiles = ["full"]
cmd = ["/bin/true"]
"#;
        let weaker_manifest =
            base_manifest.replace("default_profile = \"quick\"", "default_profile = \"full\"");
        fx.write("alias/gate.toml", base_manifest);
        fx.commit("base");

        fs::remove_dir_all(fx.path("alias")).expect("remove base directory");
        fx.write("real/gate.toml", &weaker_manifest);
        std::os::unix::fs::symlink("real", fx.path("alias")).expect("create alias symlink");
        fx.commit("replace base-tracked dir with symlink");

        let manifest = fx.path("alias/gate.toml");
        let paths = manifest_workspace_rel_paths(&fx.repo, &manifest)
            .expect("both manifest spellings map inside workspace");
        assert_eq!(
            paths,
            vec!["alias/gate.toml".to_string(), "real/gate.toml".to_string()],
            "lexical and canonical spellings must both be returned"
        );

        let code = cmd_verify(&verify_args(&fx.repo, "HEAD~1", &manifest));
        assert_eq!(
            code,
            ExitCode::from(1),
            "replacing a base-tracked manifest directory with a symlink must not skip base anchoring"
        );
    }

    #[test]
    fn audit150_p1_3_skip_worktree_rejected_for_changed_pipeline_run_and_static_check() {
        let fx = Repo::new("p1-3-skip-wt");
        let manifest = r#"schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "ok"
cmd = ["/bin/true"]
"#;
        fx.write("gate.toml", manifest);
        fx.write("src/lib.rs", "pub fn ok() {}\n");
        fx.commit("base");

        // Mark a tracked file skip-worktree in the git index.
        fx.git(&["update-index", "--skip-worktree", "src/lib.rs"]);

        let changed = fx.root.join("changed.txt");
        fs::write(&changed, "src/lib.rs\n").unwrap();
        let changed_nul = fx.root.join("changed.nul");
        fs::write(&changed_nul, b"src/lib.rs\0").unwrap();
        let floor = fx.root.join("floor.json");
        fs::write(
            &floor,
            r#"{"protected_paths":[],"min_sandbox":"none","require_static_audit":false,"forbid_empty_tests":false,"max_timeout_s":3600}"#,
        )
        .unwrap();

        let verify_changed = cmd_verify(&[
            "--workspace".to_string(),
            fx.repo.to_string_lossy().into_owned(),
            "--manifest".to_string(),
            fx.path("gate.toml").to_string_lossy().into_owned(),
            "--trust-floor".to_string(),
            floor.to_string_lossy().into_owned(),
            "--changed".to_string(),
            changed.to_string_lossy().into_owned(),
        ]);
        assert_eq!(
            verify_changed,
            ExitCode::from(2),
            "verify --changed must fail closed on skip-worktree"
        );

        let verify_changed_nul = cmd_verify(&[
            "--workspace".to_string(),
            fx.repo.to_string_lossy().into_owned(),
            "--manifest".to_string(),
            fx.path("gate.toml").to_string_lossy().into_owned(),
            "--trust-floor".to_string(),
            floor.to_string_lossy().into_owned(),
            "--changed-nul".to_string(),
            changed_nul.to_string_lossy().into_owned(),
        ]);
        assert_eq!(
            verify_changed_nul,
            ExitCode::from(2),
            "verify --changed-nul must fail closed on skip-worktree"
        );

        let pipe_code = super::cmd_pipeline_run(&[
            "--manifest".to_string(),
            fx.path("gate.toml").to_string_lossy().into_owned(),
            "--workspace".to_string(),
            fx.repo.to_string_lossy().into_owned(),
            "--trust-floor".to_string(),
            floor.to_string_lossy().into_owned(),
            "--changed".to_string(),
            changed.to_string_lossy().into_owned(),
        ]);
        assert_eq!(
            pipe_code,
            ExitCode::from(2),
            "pipeline-run must fail closed on skip-worktree"
        );

        let static_err = crate::static_checks::run_static_checks(
            crate::static_checks::StaticCheckStage::BuildKeys,
            &crate::static_checks::StaticCheckInput {
                candidate_dir: Some(&fx.repo),
                ..crate::static_checks::StaticCheckInput::default()
            },
        )
        .expect_err("static-check must fail closed on skip-worktree");
        assert!(
            static_err.contains("skip-worktree"),
            "unexpected static-check error: {static_err}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn audit150_p2_2_stale_accepted_artifacts_do_not_survive_early_exits() {
        let fx = Repo::new("p2-2-stale-artifacts");
        let stale_verdict = r#"{"ab_verdict":"accepted","overall":"passed"}"#;
        let stale_md = "# Spawn A/B PR Gate — ✅ **ACCEPTED**\n";
        let verdict = fx.root.join("verdict.json");
        let md = fx.root.join("scorecard.md");

        // 1. Invalid manifest (exit 2) must clear pre-existing ACCEPTED files.
        fx.write("gate.toml", "not valid toml = = =\n");
        fx.commit("bad manifest");
        fs::write(&verdict, stale_verdict).unwrap();
        fs::write(&md, stale_md).unwrap();
        let code = cmd_verify(&[
            "--workspace".to_string(),
            fx.repo.to_string_lossy().into_owned(),
            "--manifest".to_string(),
            fx.path("gate.toml").to_string_lossy().into_owned(),
            "--verdict-out".to_string(),
            verdict.to_string_lossy().into_owned(),
            "--md-out".to_string(),
            md.to_string_lossy().into_owned(),
        ]);
        assert_eq!(code, ExitCode::from(2));
        assert!(
            !verdict.exists(),
            "stale ACCEPTED verdict must not survive invalid-manifest exit 2"
        );
        assert!(
            !md.exists(),
            "stale ACCEPTED md must not survive invalid-manifest exit 2"
        );

        // 2. Missing --changed file (`load_verify_changed` exit 2) must clear
        // pre-existing ACCEPTED files.
        let valid_manifest = r#"schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "ok"
cmd = ["/bin/true"]
"#;
        fx.write("gate.toml", valid_manifest);
        fx.commit("valid manifest");
        let floor = fx.root.join("floor.json");
        fs::write(
            &floor,
            r#"{"protected_paths":[],"min_sandbox":"none","require_static_audit":false,"forbid_empty_tests":false,"max_timeout_s":3600}"#,
        )
        .unwrap();
        fs::write(&verdict, stale_verdict).unwrap();
        fs::write(&md, stale_md).unwrap();
        let missing_changed = fx.root.join("does-not-exist.txt");
        let code = cmd_verify(&[
            "--workspace".to_string(),
            fx.repo.to_string_lossy().into_owned(),
            "--manifest".to_string(),
            fx.path("gate.toml").to_string_lossy().into_owned(),
            "--trust-floor".to_string(),
            floor.to_string_lossy().into_owned(),
            "--changed".to_string(),
            missing_changed.to_string_lossy().into_owned(),
            "--verdict-out".to_string(),
            verdict.to_string_lossy().into_owned(),
            "--md-out".to_string(),
            md.to_string_lossy().into_owned(),
        ]);
        assert_eq!(code, ExitCode::from(2));
        assert!(
            !verdict.exists(),
            "stale ACCEPTED verdict must not survive load_verify_changed exit 2"
        );
        assert!(
            !md.exists(),
            "stale ACCEPTED md must not survive load_verify_changed exit 2"
        );

        // 3. `--dry-run` must also clear pre-existing ACCEPTED files.
        fs::write(&verdict, stale_verdict).unwrap();
        fs::write(&md, stale_md).unwrap();
        let code = cmd_verify(&[
            "--workspace".to_string(),
            fx.repo.to_string_lossy().into_owned(),
            "--manifest".to_string(),
            fx.path("gate.toml").to_string_lossy().into_owned(),
            "--dry-run".to_string(),
            "--verdict-out".to_string(),
            verdict.to_string_lossy().into_owned(),
            "--md-out".to_string(),
            md.to_string_lossy().into_owned(),
        ]);
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(
            !verdict.exists(),
            "stale ACCEPTED verdict must not survive --dry-run"
        );
        assert!(!md.exists(), "stale ACCEPTED md must not survive --dry-run");

        // 4. Early exit-1 rejection (`emit_early_rejection`) writes
        // schema-complete AbReport fields into --verdict-out.
        let strict_floor = fx.root.join("strict-floor.json");
        fs::write(
            &strict_floor,
            r#"{"protected_paths":[],"min_sandbox":"strict","require_static_audit":false,"forbid_empty_tests":false,"max_timeout_s":3600}"#,
        )
        .unwrap();
        fs::write(&verdict, stale_verdict).unwrap();
        fs::write(&md, stale_md).unwrap();
        let code = cmd_verify(&[
            "--workspace".to_string(),
            fx.repo.to_string_lossy().into_owned(),
            "--manifest".to_string(),
            fx.path("gate.toml").to_string_lossy().into_owned(),
            "--trust-floor".to_string(),
            strict_floor.to_string_lossy().into_owned(),
            "--verdict-out".to_string(),
            verdict.to_string_lossy().into_owned(),
            "--md-out".to_string(),
            md.to_string_lossy().into_owned(),
        ]);
        assert_eq!(code, ExitCode::from(1));
        let json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&verdict).expect("read verdict"))
                .expect("valid json");
        assert_eq!(json["overall"], "rejected");
        assert_eq!(json["ab_verdict"], "rejected");
        assert!(json["ab_policy"].is_object());
        assert!(json["stage_progress"].is_object());
        assert!(json["diff_stats"].is_object());
        assert!(json["benchmarks"].is_array());
        assert!(
            json["violations"]
                .as_array()
                .is_some_and(|rows| !rows.is_empty())
        );
    }

    #[cfg(unix)]
    #[test]
    fn audit158_p0_3_p2_1_collect_git_changed_paths_beats_stat_spoof_and_ignore_case() {
        let fx = Repo::new("audit158-changed-paths");
        fx.write("src/Foo.rs", "pub fn orig_fn() -> u32 { 111 }\n");
        fx.commit("base");

        // Same-size edit + restore mtime + future `.git/index` mtime.
        let target = fx.path("src/Foo.rs");
        let orig_meta = fs::metadata(&target).unwrap();
        let access_ts = rustix::fs::Timespec {
            tv_sec: std::os::unix::fs::MetadataExt::atime(&orig_meta),
            tv_nsec: std::os::unix::fs::MetadataExt::atime_nsec(&orig_meta),
        };
        let mod_ts = rustix::fs::Timespec {
            tv_sec: std::os::unix::fs::MetadataExt::mtime(&orig_meta),
            tv_nsec: std::os::unix::fs::MetadataExt::mtime_nsec(&orig_meta),
        };
        fs::write(&target, "pub fn evil_fn() -> u32 { 999 }\n").unwrap();
        rustix::fs::utimensat(
            rustix::fs::CWD,
            &target,
            &rustix::fs::Timestamps {
                last_access: access_ts,
                last_modification: mod_ts,
            },
            rustix::fs::AtFlags::empty(),
        )
        .expect("restore mtime");
        let future_sec = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .cast_signed()
            + 3600;
        let future_ts = rustix::fs::Timespec {
            tv_sec: future_sec,
            tv_nsec: 0,
        };
        rustix::fs::utimensat(
            rustix::fs::CWD,
            fx.repo.join(".git/index"),
            &rustix::fs::Timestamps {
                last_access: future_ts,
                last_modification: future_ts,
            },
            rustix::fs::AtFlags::empty(),
        )
        .expect("set future index mtime");

        // Also enable core.ignoreCase=true and add differently-cased untracked file.
        fx.git(&["config", "core.ignoreCase", "true"]);
        fx.write("src/foo.rs", "pub fn untracked_case() {}\n");

        let (paths, _, _) =
            super::collect_git_changed_paths(&fx.repo, "HEAD").expect("collect_git_changed_paths");
        assert!(
            paths.iter().any(|p| p == "src/Foo.rs"),
            "stat-cache-spoofed edit to src/Foo.rs must appear in changed paths: {paths:?}"
        );
        assert!(
            paths.iter().any(|p| p == "src/foo.rs"),
            "core.ignoreCase=true must not hide src/foo.rs: {paths:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn audit167_p1_4_info_attributes_and_worktree_ident_cannot_hide_protected_edits() {
        let fx = Repo::new("audit167-p1-4-ident");
        fx.write("src/protected.rs", "// $Id$\npub fn safe() -> i32 { 1 }\n");
        fx.commit("base");

        // Comments-only `.git/info/attributes` must still be accepted cleanly.
        fs::create_dir_all(fx.repo.join(".git/info")).unwrap();
        fs::write(
            fx.repo.join(".git/info/attributes"),
            "# default comments only\n\n   # another comment\n",
        )
        .unwrap();
        let (clean_paths, _, _) = super::collect_git_changed_paths(&fx.repo, "HEAD")
            .expect("comments-only info/attributes must be accepted");
        assert!(clean_paths.is_empty());

        // Modify protected file with `$Id: <40-hex>$` that `*.rs ident` would
        // normally clean back to `$Id$` and hide from `git diff`.
        fx.write(
            "src/protected.rs",
            "// $Id: 0123456789abcdef0123456789abcdef01234567$\npub fn safe() -> i32 { 1 }\n",
        );

        // 1. Active `*.rs ident` in `.git/info/attributes` must fail closed.
        fs::write(fx.repo.join(".git/info/attributes"), "*.rs ident\n").unwrap();
        let err_info = super::collect_git_changed_paths(&fx.repo, "HEAD")
            .expect_err("*.rs ident in .git/info/attributes must fail closed");
        assert!(err_info.contains("info/attributes"), "err: {err_info}");
        let err_stats =
            super::ab::compute_diff_stats(&fx.repo, "HEAD", &super::ab::AbPolicyConfig::default())
                .expect_err("compute_diff_stats must also reject active .git/info/attributes");
        assert!(err_stats.contains("info/attributes"), "err: {err_stats}");

        // Clear `.git/info/attributes` and test candidate-added `.gitattributes`
        // with `*.rs ident` (covers Git < 2.42 where GIT_ATTR_SOURCE is ignored).
        fs::remove_file(fx.repo.join(".git/info/attributes")).unwrap();
        fx.write(".gitattributes", "*.rs ident\n");
        let err_wt = super::collect_git_changed_paths(&fx.repo, "HEAD")
            .expect_err("candidate-added .gitattributes with ident must fail closed");
        assert!(err_wt.contains("transform attributes"), "err: {err_wt}");

        // Removing the malicious `.gitattributes` reveals `src/protected.rs`.
        fs::remove_file(fx.repo.join(".gitattributes")).unwrap();
        let (paths, _, _) = super::collect_git_changed_paths(&fx.repo, "HEAD")
            .expect("clean collect_git_changed_paths");
        assert!(
            paths.iter().any(|p| p == "src/protected.rs"),
            "modified src/protected.rs must be reported: {paths:?}"
        );
    }
}
