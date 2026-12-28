//! Byte-exact v1 verdict/fact emission for the `gate.sh` cut-over.
//!
//! `spawn-gate emit-verdict <kind> [flags]` builds the same JSON line the
//! shell `verdict`/`host_fault`/`main_red`/`cannot_judge`/`slot_no_room`
//! helpers wrote (exact key order via the struct declaration order in
//! [`crate::verdict`], RFC 8259 escaping via serde after the legacy
//! control-character deletion rule), writes it atomically to `--out` (or
//! `$SPAWN_GATE_VERDICT`) with one trailing LF, prints it to stdout, and
//! exits with the fact's code (`0` accepted/rejected, `5` no-room, `6`
//! host-fault/main-red/cannot-judge).
//!
//! Name-list flags point at one-name-per-line files that replace the shell's
//! comma-joined JSON fragment variables; `--load-sensitive-file` is JSONL of
//! [`LoadSensitiveEntry`] objects produced by
//! [`cmd_load_sensitive_record`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::failures::parse_failed_line;
use crate::verdict::{
    CannotJudgeFact, GateFact, GateVerdict, HostFaultFact, LoadSensitiveEntry, NoRoomFact,
    RedFailure, VerdictKind, shell_json_safe,
};

/// All `emit-verdict` flags. Every optional string flag is passed by the
/// cut-over `gate.sh` even when empty (the shell used `${2-}` expansions);
/// empty values normalize to `None`.
#[derive(Debug, Default)]
struct EmitFlags {
    base: Option<String>,
    candidate: Option<String>,
    reason: Option<String>,
    metric: Option<String>,
    scenario: Option<String>,
    on: Option<String>,
    runs: Option<String>,
    evidence: Option<String>,
    tree: Option<String>,
    prerequisite: Option<String>,
    check: Option<String>,
    tmpdir: Option<String>,
    base_check: Option<String>,
    waited_ms: Option<u64>,
    budget: Option<u64>,
    free_kb: Option<u64>,
    min_gb: Option<u64>,
    failures_file: Option<PathBuf>,
    flakes_file: Option<PathBuf>,
    passed_file: Option<PathBuf>,
    reused_file: Option<PathBuf>,
    validator_defects_file: Option<PathBuf>,
    quarantined_file: Option<PathBuf>,
    main_red_file: Option<PathBuf>,
    load_sensitive_file: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn parse_u64_flag(flag: &str, value: &str) -> Result<u64, String> {
    value
        .parse::<u64>()
        .map_err(|_| format!("{flag} must be a non-negative integer, got `{value}`"))
}

/// Parse `emit-verdict` arguments: positional kind first, then `--flag value`
/// pairs and boolean-free flags (all flags here take a value).
fn parse_emit_args(args: &[String]) -> Result<(String, EmitFlags), String> {
    let kind = args
        .first()
        .ok_or_else(|| "emit-verdict requires a kind (accepted|rejected|host-fault|main-red|cannot-judge|no-room)".to_string())?
        .clone();
    let mut f = EmitFlags::default();
    let mut idx = 1usize;
    while idx < args.len() {
        let flag = args[idx].as_str();
        let value = args
            .get(idx + 1)
            .ok_or_else(|| format!("{flag} requires a value"))?;
        match flag {
            "--base" => f.base = Some(value.clone()),
            "--candidate" => f.candidate = Some(value.clone()),
            "--reason" => f.reason = Some(value.clone()),
            "--metric" => f.metric = Some(value.clone()),
            "--scenario" => f.scenario = Some(value.clone()),
            "--on" => f.on = Some(value.clone()),
            "--runs" => f.runs = Some(value.clone()),
            "--evidence" => f.evidence = Some(value.clone()),
            "--tree" => f.tree = Some(value.clone()),
            "--prerequisite" => f.prerequisite = Some(value.clone()),
            "--check" => f.check = Some(value.clone()),
            "--tmpdir" => f.tmpdir = Some(value.clone()),
            "--base-check" => f.base_check = Some(value.clone()),
            "--waited-ms" => f.waited_ms = Some(parse_u64_flag(flag, value)?),
            "--budget" => f.budget = Some(parse_u64_flag(flag, value)?),
            "--free-kb" => f.free_kb = Some(parse_u64_flag(flag, value)?),
            "--min-gb" => f.min_gb = Some(parse_u64_flag(flag, value)?),
            "--failures-file" => f.failures_file = Some(PathBuf::from(value)),
            "--flakes-file" => f.flakes_file = Some(PathBuf::from(value)),
            "--passed-file" => f.passed_file = Some(PathBuf::from(value)),
            "--reused-file" => f.reused_file = Some(PathBuf::from(value)),
            "--validator-defects-file" => {
                f.validator_defects_file = Some(PathBuf::from(value));
            }
            "--quarantined-file" => f.quarantined_file = Some(PathBuf::from(value)),
            "--main-red-file" => f.main_red_file = Some(PathBuf::from(value)),
            "--load-sensitive-file" => f.load_sensitive_file = Some(PathBuf::from(value)),
            "--out" => f.out = Some(PathBuf::from(value)),
            other => return Err(format!("unknown emit-verdict flag `{other}`")),
        }
        idx += 2;
    }
    Ok((kind, f))
}

/// Non-empty raw string value (empty `--flag ""` means absent, matching the
/// shell's `[ -n "${var-}" ]` tests).
fn raw_opt(value: Option<&String>) -> Option<&str> {
    value.map(String::as_str).filter(|s| !s.is_empty())
}

/// Non-empty value run through the legacy `json_string` character rule.
fn safe_opt(value: Option<&String>) -> Option<String> {
    raw_opt(value).map(shell_json_safe)
}

/// The slot-shape `--check` marker `gate.sh`'s `slot_no_room` passes.
const NO_ROOM_SLOT_CHECK: &str = "host scenario slot";

/// Validate that a `no-room` invocation carries one of the two evidence
/// shapes [`NoRoomFact`] documents and `spawn-cli`'s `gate::facts::no_room`
/// parses (issue #475):
///
/// - the disk shortfall trio `--free-kb`, `--min-gb`, `--tmpdir` (all
///   together);
/// - the host scenario slot shape `--check "host scenario slot"` with
///   `--waited-ms` and `--budget`.
///
/// An evidence-less or half-populated exit-5 line would parse as no fact on
/// the consumer side and lose the no-room signal, so the direct CLI
/// boundary rejects it with a usage error (exit 2) before any verdict is
/// written or the fact's exit 5 is returned.
fn validate_no_room_shape(f: &EmitFlags) -> Result<(), String> {
    let check = raw_opt(f.check.as_ref());
    let tmpdir = raw_opt(f.tmpdir.as_ref());
    let disk_present = [f.free_kb.is_some(), f.min_gb.is_some(), tmpdir.is_some()]
        .into_iter()
        .filter(|present| *present)
        .count();

    if check == Some(NO_ROOM_SLOT_CHECK) {
        if f.waited_ms.is_none() || f.budget.is_none() {
            return Err(format!(
                "emit-verdict no-room: the `{NO_ROOM_SLOT_CHECK}` shape requires \
                 --waited-ms and --budget"
            ));
        }
        if disk_present != 0 {
            return Err(format!(
                "emit-verdict no-room: the `{NO_ROOM_SLOT_CHECK}` shape must not \
                 carry disk shortfall fields (--free-kb/--min-gb/--tmpdir)"
            ));
        }
        return Ok(());
    }
    if let Some(other) = check {
        return Err(format!(
            "emit-verdict no-room: unsupported --check `{other}`; expected \
             `{NO_ROOM_SLOT_CHECK}` or omit --check for the disk shortfall shape"
        ));
    }
    if disk_present == 0 {
        return Err(
            "emit-verdict no-room: provide either the disk shortfall fields \
             (--free-kb --min-gb --tmpdir) or the host scenario slot fields \
             (--check \"host scenario slot\" --waited-ms --budget)"
                .to_string(),
        );
    }
    if disk_present != 3 {
        return Err(
            "emit-verdict no-room: the disk shortfall shape requires all of \
             --free-kb, --min-gb and --tmpdir together"
                .to_string(),
        );
    }
    Ok(())
}

/// Read a one-name-per-line list file into sanitized JSON string entries.
fn read_name_list(path: Option<&Path>) -> Result<Vec<String>, String> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    let text = fs::read_to_string(path)
        .map_err(|err| format!("cannot read list file {}: {err}", path.display()))?;
    Ok(text
        .lines()
        .map(shell_json_safe)
        .filter(|name| !name.is_empty())
        .collect())
}

/// Read a main-red failures file: at most the first 20 lines (the shell
/// `head -n 20 "$3"`), parsed as `FAILED <test>: <message>` records with
/// the legacy control-character deletion applied to both fields.
fn read_failures(path: Option<&Path>) -> Result<Vec<RedFailure>, String> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    let text = fs::read_to_string(path)
        .map_err(|err| format!("cannot read failures file {}: {err}", path.display()))?;
    Ok(text
        .lines()
        .take(20)
        .filter_map(parse_failed_line)
        .map(|f| RedFailure {
            test: shell_json_safe(&f.test),
            message: shell_json_safe(&f.message),
        })
        .collect())
}

/// Read the JSONL load-sensitive file into ordered entries, re-applying the
/// shell character rule to the string fields after JSON decoding.
fn read_load_sensitive(path: Option<&Path>) -> Result<Vec<LoadSensitiveEntry>, String> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    let text = fs::read_to_string(path)
        .map_err(|err| format!("cannot read load-sensitive file {}: {err}", path.display()))?;
    let mut entries = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mut entry: LoadSensitiveEntry = serde_json::from_str(line).map_err(|err| {
            format!(
                "invalid load-sensitive JSON on line {} of {}: {err}",
                idx + 1,
                path.display()
            )
        })?;
        entry.scenario = shell_json_safe(&entry.scenario);
        entry.runs = shell_json_safe(&entry.runs);
        entry.base = shell_json_safe(&entry.base);
        entries.push(entry);
    }
    Ok(entries)
}

/// Atomically write `content` to `path` via a same-directory temp file,
/// optional trailing LF, fsync, and rename. Readers never observe a
/// half-written file.
pub(crate) fn write_atomic(
    path: &Path,
    content: &str,
    trailing_newline: bool,
) -> std::io::Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("atomic");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp = dir.join(format!(".{file_name}.tmp-{}-{nanos}", std::process::id()));
    {
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp)?;
        file.write_all(content.as_bytes())?;
        if trailing_newline {
            file.write_all(b"\n")?;
        }
        file.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Atomically write `line` plus one LF to `path` via a same-directory temp
/// file and rename. The verdict file is the integrator's input, so a reader
/// must never observe a half-written line.
pub fn write_verdict_atomic(path: &Path, line: &str) -> std::io::Result<()> {
    write_atomic(path, line, true)
}

/// Resolve the `--out` destination: explicit flag first, then the
/// `SPAWN_GATE_VERDICT` environment variable (the shell wrote to either).
///
/// `spawn-gate`'s own CLI is the top-level process boundary for this
/// contract (the shell exports `SPAWN_GATE_VERDICT`), so the workspace
/// `clippy::disallowed_methods` env-read policy is explicitly allowed here;
/// library code never reads the environment.
#[allow(clippy::disallowed_methods)]
fn resolve_out(flags: &EmitFlags) -> Option<PathBuf> {
    if let Some(path) = &flags.out
        && !path.as_os_str().is_empty()
    {
        return Some(path.clone());
    }
    std::env::var("SPAWN_GATE_VERDICT")
        .ok()
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn require<'a>(value: Option<&'a String>, flag: &str) -> Result<&'a str, String> {
    raw_opt(value).ok_or_else(|| format!("emit-verdict requires {flag}"))
}

/// Build the typed fact for one kind from the parsed flags and list files.
#[allow(clippy::too_many_lines)]
fn build_fact(kind: &str, f: &EmitFlags) -> Result<GateFact, String> {
    let base = require(f.base.as_ref(), "--base")?;
    let candidate = require(f.candidate.as_ref(), "--candidate")?;
    let base_check = raw_opt(f.base_check.as_ref()).map(str::to_string);
    let main_red_scenarios = read_name_list(f.main_red_file.as_deref())?;
    let quarantined = read_name_list(f.quarantined_file.as_deref())?;

    match kind {
        "accepted" | "rejected" => {
            let verdict = if kind == "accepted" {
                VerdictKind::Accepted
            } else {
                VerdictKind::Rejected
            };
            Ok(GateFact::Verdict(GateVerdict {
                v: 1,
                verdict,
                reason: safe_opt(f.reason.as_ref()),
                metric: safe_opt(f.metric.as_ref()),
                flakes: read_name_list(f.flakes_file.as_deref())?,
                passed: read_name_list(f.passed_file.as_deref())?,
                reused: read_name_list(f.reused_file.as_deref())?,
                validator_defects: read_name_list(f.validator_defects_file.as_deref())?,
                quarantined,
                base_check,
                main_red_scenarios,
                base: base.to_string(),
                candidate: candidate.to_string(),
            }))
        }
        "host-fault" => {
            let scenario = require(f.scenario.as_ref(), "--scenario")?;
            let on = require(f.on.as_ref(), "--on")?;
            let runs = require(f.runs.as_ref(), "--runs")?;
            let reason = require(f.reason.as_ref(), "--reason")?;
            Ok(GateFact::HostFault(HostFaultFact {
                v: 1,
                host_fault: true,
                scenario: shell_json_safe(scenario),
                on: on.to_string(),
                runs: shell_json_safe(runs),
                reason: shell_json_safe(reason),
                failures: read_failures(f.failures_file.as_deref())?,
                evidence: raw_opt(f.evidence.as_ref()).map(str::to_string),
                tree: raw_opt(f.tree.as_ref()).map(str::to_string),
                validator_defects: read_name_list(f.validator_defects_file.as_deref())?,
                base_check,
                main_red_scenarios,
                base: base.to_string(),
                candidate: candidate.to_string(),
            }))
        }
        "main-red" => {
            let scenario_raw = require(f.scenario.as_ref(), "--scenario")?;
            let runs_raw = require(f.runs.as_ref(), "--runs")?;
            // The shell interpolates scenario/runs into the reason template
            // and then runs the whole string through json_string; an
            // explicit --reason (the cut-over wrapper passes the identical
            // template) wins.
            let reason = match safe_opt(f.reason.as_ref()) {
                Some(reason) => reason,
                None => shell_json_safe(&format!(
                    "{scenario_raw} fails on the base twice ({runs_raw}), with the same failing tests: main is red on it, not a verdict on the candidate"
                )),
            };
            Ok(GateFact::HostFault(HostFaultFact {
                v: 1,
                host_fault: true,
                scenario: shell_json_safe(scenario_raw),
                on: "main".to_string(),
                runs: shell_json_safe(runs_raw),
                reason,
                failures: read_failures(f.failures_file.as_deref())?,
                evidence: None,
                tree: None,
                validator_defects: Vec::new(),
                base_check,
                main_red_scenarios,
                base: base.to_string(),
                candidate: candidate.to_string(),
            }))
        }
        "cannot-judge" => {
            let scenario = require(f.scenario.as_ref(), "--scenario")?;
            let runs = require(f.runs.as_ref(), "--runs")?;
            Ok(GateFact::CannotJudge(CannotJudgeFact {
                v: 1,
                cannot_judge: true,
                scenario: shell_json_safe(scenario),
                runs: shell_json_safe(runs),
                prerequisite: safe_opt(f.prerequisite.as_ref()),
                reason: safe_opt(f.reason.as_ref()),
                load_sensitive: read_load_sensitive(f.load_sensitive_file.as_deref())?,
                base_check,
                main_red_scenarios,
                base: base.to_string(),
                candidate: candidate.to_string(),
            }))
        }
        "no-room" => {
            validate_no_room_shape(f)?;
            Ok(GateFact::NoRoom(NoRoomFact {
                v: 1,
                no_room: true,
                free_kb: f.free_kb,
                min_gb: f.min_gb,
                tmpdir: raw_opt(f.tmpdir.as_ref()).map(str::to_string),
                check: raw_opt(f.check.as_ref()).map(str::to_string),
                waited_ms: f.waited_ms,
                budget: f.budget,
                scenario: safe_opt(f.scenario.as_ref()),
                base_check,
                main_red_scenarios,
                base: Some(base.to_string()),
                candidate: Some(candidate.to_string()),
            }))
        }
        other => Err(format!(
            "emit-verdict: unknown kind `{other}` (expected accepted|rejected|host-fault|main-red|cannot-judge|no-room)"
        )),
    }
}

/// `spawn-gate emit-verdict …` entrypoint.
pub fn cmd_emit_verdict(args: &[String]) -> ExitCode {
    let (kind, flags) = match parse_emit_args(args) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("emit-verdict: {err}");
            return ExitCode::from(2);
        }
    };
    let fact = match build_fact(&kind, &flags) {
        Ok(fact) => fact,
        Err(err) => {
            eprintln!("emit-verdict: {err}");
            return ExitCode::from(2);
        }
    };
    let line = fact.to_json_line();

    // P1-2: a failed verdict-file write is an infrastructure failure, not a
    // warning. The integrator (spawn-cli gate decision) reads the verdict
    // file at $SPAWN_GATE_VERDICT and would otherwise see a stale accepted
    // file; the gate shell's `verdict()` propagates this exit 3 and aborts.
    // The fact line is still written to stdout (the CLI's normal framing and
    // the R1 contract), but the process exits 3.
    if let Some(out) = resolve_out(&flags)
        && let Err(err) = write_verdict_atomic(&out, &line)
    {
        eprintln!(
            "emit-verdict: cannot write verdict to {}: {err}",
            out.display()
        );
        println!("{line}");
        return ExitCode::from(3);
    }
    println!("{line}");
    ExitCode::from(exit_code_byte(fact.exit_code()))
}

/// Map a fact exit code (`0`, `5`, `6`) to the process `ExitCode` byte;
/// any unexpected code degrades to the generic usage-style `2`.
fn exit_code_byte(code: i32) -> u8 {
    u8::try_from(code).unwrap_or(2)
}

/// Parse a comma-separated `u64` list (the shell `base_ms_list`, e.g.
/// `"1234"` or `"1234,5678"`); an empty string yields an empty list.
fn parse_ms_list(value: &str) -> Result<Vec<u64>, String> {
    if value.is_empty() {
        return Ok(Vec::new());
    }
    value
        .split(',')
        .map(|part| {
            part.trim().parse::<u64>().map_err(|_| {
                format!("--base-ms must be a comma-separated list of ms integers, got `{value}`")
            })
        })
        .collect()
}

/// `spawn-gate load-sensitive-record --scenario <n> --runs <s> --base <s>
/// --solo-ms <n> --base-ms <comma-list>`: print one
/// `LoadSensitiveEntry` JSON object (with trailing LF) matching the shell
/// `solo_run` printf exactly. `gate.sh` redirects stdout to
/// `$job/load-sensitive`.
pub fn cmd_load_sensitive_record(args: &[String]) -> ExitCode {
    let mut scenario = None;
    let mut runs = None;
    let mut base = None;
    let mut solo_ms = None;
    let mut base_ms_raw = None;
    let mut idx = 0usize;
    while idx < args.len() {
        let flag = args[idx].as_str();
        let Some(value) = args.get(idx + 1).cloned() else {
            eprintln!("load-sensitive-record: {flag} requires a value");
            return ExitCode::from(2);
        };
        match flag {
            "--scenario" => scenario = Some(value),
            "--runs" => runs = Some(value),
            "--base" => base = Some(value),
            "--solo-ms" => match parse_u64_flag(flag, &value) {
                Ok(v) => solo_ms = Some(v),
                Err(err) => {
                    eprintln!("load-sensitive-record: {err}");
                    return ExitCode::from(2);
                }
            },
            "--base-ms" => base_ms_raw = Some(value),
            other => {
                eprintln!("load-sensitive-record: unknown flag `{other}`");
                return ExitCode::from(2);
            }
        }
        idx += 2;
    }
    let (Some(scenario), Some(runs), Some(base), Some(solo_ms)) = (scenario, runs, base, solo_ms)
    else {
        eprintln!(
            "usage: spawn-gate load-sensitive-record --scenario <name> --runs <s> --base <s> --solo-ms <n> --base-ms <comma-list>"
        );
        return ExitCode::from(2);
    };
    let base_ms = match parse_ms_list(base_ms_raw.as_deref().unwrap_or("")) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("load-sensitive-record: {err}");
            return ExitCode::from(2);
        }
    };
    let entry = LoadSensitiveEntry {
        scenario: shell_json_safe(&scenario),
        runs: shell_json_safe(&runs),
        base: shell_json_safe(&base),
        solo_ms,
        base_ms,
    };
    match serde_json::to_string(&entry) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("load-sensitive-record: serialize failed: {err}");
            ExitCode::from(2)
        }
    }
}
