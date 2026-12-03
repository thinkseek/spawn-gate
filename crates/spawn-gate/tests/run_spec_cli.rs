//! End-to-end CLI tests for `spawn-gate run --spec <file|-> [--verdict-out]`.
//!
//! Fast tests (always run): argument/IO/JSON errors and invalid scenario
//! basenames exit `2`; a spec fed on stdin (`--spec -`) drives the real
//! `run_gate` state machine and the static-check rejection path end-to-end
//! with no sandbox execution, including atomic `--verdict-out` writing and
//! the P1-2 contract that a verdict-write failure exits `3` (not `0`).
//!
//! Live tests (self-skip with a loud `RUN_SPEC_CLI_LIVE_SKIP` marker on hosts
//! whose fail-closed FHS audit blocks bwrap planning — the N252 host's
//! unreadable `/usr/local/tao/agent` tree (permission-denied shape) and
//! GitHub ubuntu-24.04 runners carrying `/etc/alternatives/php-fpm.sock`
//! inside the generic mounted `/etc` tree (host-socket masking shape; CI run
//! 47149956141) — and execute for real under the r4 hide-overlay cargo
//! runner or on a clean host):
//!
//! - accepted task: base exits 1 twice (agreement), candidate exits 0 three
//!   times with exactly one `METRIC` line on the first candidate stdout ->
//!   exit `0`, accepted fact carrying the metric, verdict file byte-identical
//!   to the last stdout line;
//! - candidate-red task: base agrees red, first candidate exits 1 -> rejected
//!   fact with reason `scenario fails on the candidate`, exit `0` (the gate
//!   process itself is clean; the verdict carries the rejection);
//! - base self-disagreement: a counter marker in the base tree makes base run
//!   1 exit 1 and run 2 exit 0 -> exit `4` with NO fact and no verdict file.

#![allow(missing_docs)]

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use spawn_sandbox::{BwrapBackend, SandboxBackend, SandboxError, SandboxProfile};

static SEQ: AtomicU64 = AtomicU64::new(0);

const BASE: &str = "1111111111111111111111111111111111111111";
const CAND: &str = "2222222222222222222222222222222222222222";
const PROTECTED: &str = "rsi/\nscripts/\nweb/\n!web/src/\n!web/test/\nrust-toolchain.toml\n";

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spawn-gate-runspec-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.path.join(rel)
    }

    fn mkdir(&self, rel: &str) -> PathBuf {
        let p = self.path.join(rel);
        fs::create_dir_all(&p).expect("create dir");
        p
    }

    fn write(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&p, bytes).expect("write file");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_spawn-gate"))
}

fn run(args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .env_remove("SPAWN_GATE_VERDICT")
        .output()
        .expect("run spawn-gate binary")
}

fn run_stdin(args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(bin())
        .args(args)
        .env_remove("SPAWN_GATE_VERDICT")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spawn-gate");
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(input).expect("write spec to stdin");
    }
    child.wait_with_output().expect("wait spawn-gate")
}

fn last_json_line(out: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let last = stdout
        .lines()
        .map(str::trim)
        .rfind(|line| !line.is_empty())
        .expect("command must print at least one line");
    serde_json::from_str(last).expect("last stdout line must be a JSON fact")
}

fn find_bwrap() -> Option<PathBuf> {
    for candidate in [
        "/home/tiger/.local/bin/bwrap",
        "/usr/local/bin/bwrap",
        "/usr/bin/bwrap",
        "/bin/bwrap",
    ] {
        let p = Path::new(candidate);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    None
}

/// Recognize the two fail-closed FHS-audit block shapes that pollute known
/// CI/dev hosts and make the real bwrap plan impossible:
///
/// - unreadable canonical-root directory (N252): the socket walk hits
///   `"while auditing a mounted tree for Unix sockets"` together with
///   `"permission denied"` (e.g. `/usr/local/tao/agent`);
/// - unmasked host socket in a generic FHS root (GitHub ubuntu-24.04): the
///   audit returns `"found inside generic mounted tree"` together with
///   `"host-socket masking is enabled"` (e.g. `/etc/alternatives/php-fpm.sock`
///   under the generic mounted `/etc` tree, CI run 47149956141).
///
/// Both are correct fail-closed audit results for a polluted host, not gate
/// regressions; the live tests loud-skip on them. Any other planning error
/// must still reach the `Err(other) => panic!` arm.
fn is_known_host_fhs_pollution_block(detail: &str) -> bool {
    let permission_shape = detail.contains("while auditing a mounted tree for Unix sockets")
        && detail.contains("permission denied");
    let socket_shape = detail.contains("found inside generic mounted tree")
        && detail.contains("host-socket masking is enabled");
    permission_shape || socket_shape
}

/// Preflight the exact bwrap plan the CLI will use. Returns `None` when real
/// sandbox execution is possible; `Some(reason)` when the known host FHS
/// pollution blocks planning (the test self-skips). Any other planning error
/// is a real regression and panics.
fn live_sandbox_block_reason() -> Option<String> {
    let Some(bwrap) = find_bwrap() else {
        return Some("no absolute bwrap executable in standard locations".to_string());
    };
    let tmp = TempDir::new("preflight");
    let tree = tmp.mkdir("tree");
    let home = tmp.mkdir("home");
    let profile = SandboxProfile::gate_scenario(
        &tree,
        &home,
        &[],
        None,
        None,
        vec!["sh".to_string(), "probe.sh".to_string()],
    )
    .expect("preflight profile validates");
    let backend = BwrapBackend {
        bwrap_program: bwrap,
        systemd_scope: false,
        ..BwrapBackend::default()
    };
    match backend.plan(&profile) {
        Ok(_) => None,
        Err(SandboxError::BackendValidation(detail))
            if is_known_host_fhs_pollution_block(&detail) =>
        {
            Some(detail)
        }
        Err(other) => panic!("unexpected preflight bwrap plan error: {other}"),
    }
}

/// Returns the absolute bwrap path when real sandbox E2E can run; prints the
/// loud `RUN_SPEC_CLI_LIVE_SKIP` marker and returns `None` when the known
/// host FHS pollution blocks planning (the calling test then returns).
fn live_bwrap_or_skip(tag: &str) -> Option<PathBuf> {
    if let Some(reason) = live_sandbox_block_reason() {
        eprintln!("RUN_SPEC_CLI_LIVE_SKIP {tag}: {reason}");
        return None;
    }
    Some(find_bwrap().expect("bwrap after preflight"))
}

/// Pins the generalized FHS-pollution predicate against the EXACT production
/// `BackendValidation` messages from `spawn-sandbox::bwrap`: the CI
/// ubuntu-24.04 php-fpm socket shape and the N252 permission-denied shape
/// must both be recognized so the live tests loud-skip instead of hitting
/// the `Err(other)` panic arm; an unrelated planning error must NOT be
/// recognized and therefore still panics as a real regression.
#[test]
fn fhs_pollution_predicate_recognizes_both_known_host_shapes() {
    let ci_socket_message = "Unix socket `/etc/alternatives/php-fpm.sock` found inside generic mounted tree `/etc` (sandbox path `/etc/alternatives/php-fpm.sock`); host-socket masking is enabled. Mount the socket via MountSpec::UnixSocketBind with an allow-list entry, add a later Tmpfs over its parent directory, or add a MaskFile over the socket destination";
    assert!(
        is_known_host_fhs_pollution_block(ci_socket_message),
        "CI php-fpm socket shape must be recognized as a known host block"
    );

    let n252_permission_message = "cannot read directory `/usr/local/tao/agent` while auditing a mounted tree for Unix sockets: permission denied; make the tree readable or bind a narrower sub-path";
    assert!(
        is_known_host_fhs_pollution_block(n252_permission_message),
        "N252 permission-denied shape must be recognized as a known host block"
    );

    let unrelated_error =
        "bwrap: Can't find source path /nonexistent/gate-tree: No such file or directory";
    assert!(
        !is_known_host_fhs_pollution_block(unrelated_error),
        "unrelated preflight errors must not be classified as host FHS pollution"
    );
}

/// Scratch layout shared by the three real-bwrap live scenarios: one temp
/// root holding the scenarios dir and the `w3g-base`/`w3g-cand` trees plus
/// the dedicated host home. The `TempDir` guard removes the whole root.
struct LiveLayout {
    tmp: TempDir,
    scenarios: PathBuf,
    base_dir: PathBuf,
    candidate_dir: PathBuf,
    home: PathBuf,
}

impl LiveLayout {
    fn new(label: &str) -> Self {
        let tmp = TempDir::new(label);
        let scenarios = tmp.mkdir("scenarios");
        let base_dir = tmp.mkdir("w3g-base");
        let candidate_dir = tmp.mkdir("w3g-cand");
        let home = tmp.mkdir("home");
        Self {
            tmp,
            scenarios,
            base_dir,
            candidate_dir,
            home,
        }
    }
}

/// Full empty `CacheFingerprints` DTO (the struct has no `#[serde(default)]`
/// on its fields, so every key must be present in the spec document).
fn empty_fingerprints() -> Value {
    json!({
        "gate_key": "",
        "toolchain_key": "",
        "scenarios_key": "",
        "binds_key": "",
        "scenario_bytes": {},
        "runs_alone": {},
        "depends_on": {}
    })
}

/// Build the static-protection rejection spec (no sandbox execution): a
/// changed path under `scripts/` yields a clean rejected verdict fact.
fn static_rejection_spec() -> Value {
    json!({
        "request": {
            "base_commit": BASE,
            "candidate_commit": CAND,
            "protected_rules_text": PROTECTED,
            "changed_paths": ["scripts/rsi/gate.sh"],
            "cargo_manifests": [],
            "rust_sources": [],
            "task_scenario": null,
            "regression_scenarios": [],
            "base_cache": {},
            "cache_fingerprints": empty_fingerprints(),
            "base_check": null
        },
        "executor": {
            "base_dir": "/nonexistent/w3g/base",
            "candidate_dir": "/nonexistent/w3g/cand",
            "scenarios_dir": "/nonexistent/w3g/scenarios",
            "host_home": "/nonexistent/w3g/home",
            "bwrap_program": "/usr/bin/bwrap",
            "systemd_scope": false
        }
    })
}

/// The shared scenario header block every task/regression spec row carries.
fn scenario_header() -> Value {
    json!({"ratchet": false, "task_only": false})
}

/// A `task_scenario` descriptor with the given basename.
fn task_scenario_json(name: &str) -> Value {
    json!({
        "name": name,
        "kind": "task",
        "header": scenario_header(),
        "quarantined": false
    })
}

/// A one-entry `regression_scenarios` array with the given scenario path.
fn regression_scenario_json(name: &str) -> Value {
    json!([{
        "name": name,
        "kind": "objective",
        "header": scenario_header(),
        "quarantined": false
    }])
}

/// Run `run --spec - --verdict-out <path>` with a spec document on stdin.
fn run_stdin_verdict(spec_bytes: &[u8], verdict_out: &Path) -> Output {
    run_stdin(
        &[
            "run",
            "--spec",
            "-",
            "--verdict-out",
            verdict_out.to_str().expect("utf8 verdict path"),
        ],
        spec_bytes,
    )
}

/// The atomic verdict file must carry exactly the terminal stdout fact line
/// followed by one LF (the last non-empty stdout line is the JSON fact).
fn assert_verdict_file_matches_last_line(out: &Output, verdict_out: &Path) {
    let file_bytes = fs::read(verdict_out).expect("verdict-out written");
    // split yields a trailing empty element after the final LF; the fact line
    // is the last non-empty element.
    let fact_line = out
        .stdout
        .split(|b| *b == b'\n')
        .rev()
        .find(|line| !line.is_empty())
        .unwrap();
    assert_eq!(file_bytes, [fact_line, b"\n"].concat());
}

/// Build a spec document for a task-only gate over the given layout.
#[allow(clippy::too_many_arguments)]
fn write_task_spec(
    tmp: &TempDir,
    spec_name: &str,
    scenario_name: &str,
    base_dir: &Path,
    candidate_dir: &Path,
    scenarios_dir: &Path,
    host_home: &Path,
    bwrap: &Path,
    changed_paths: &[&str],
) -> PathBuf {
    let spec = json!({
        "request": {
            "base_commit": BASE,
            "candidate_commit": CAND,
            "protected_rules_text": PROTECTED,
            "changed_paths": changed_paths,
            "cargo_manifests": [],
            "rust_sources": [],
            "task_scenario": {
                "name": scenario_name,
                "kind": "task",
                "header": {"ratchet": false, "task_only": false},
                "quarantined": false
            },
            "regression_scenarios": [],
            "base_cache": {},
            "cache_fingerprints": empty_fingerprints(),
            "base_check": null
        },
        "executor": {
            "base_dir": base_dir,
            "candidate_dir": candidate_dir,
            "scenarios_dir": scenarios_dir,
            "pg_socket": null,
            "host_home": host_home,
            "approved_toolchain_paths": [],
            "bwrap_program": bwrap,
            "systemd_run_program": "/usr/bin/systemd-run",
            "systemd_scope": false
        }
    });
    tmp.write(
        spec_name,
        serde_json::to_vec_pretty(&spec).unwrap().as_slice(),
    )
}

// ---------------------------------------------------------------------------
// Fast CLI contract tests (no sandbox)
// ---------------------------------------------------------------------------

#[test]
fn run_requires_spec_and_rejects_unknown_flags_exit_2() {
    // Each row is one argv shape that must fail usage validation with rc 2;
    // the first row additionally pins the `--spec` usage diagnostic.
    let cases: &[(&[&str], Option<&str>)] = &[
        (&["run"], Some("--spec")),
        (&["run", "--spec"], None),
        (&["run", "--spec", "/tmp/whatever.json", "--bogus"], None),
    ];
    for &(args, needle) in cases {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2));
        if let Some(needle) = needle {
            assert!(
                String::from_utf8_lossy(&out.stderr).contains(needle),
                "expected `{needle}` in stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

#[test]
fn run_missing_spec_file_and_invalid_json_exit_2() {
    let tmp = TempDir::new("errors");
    let missing = tmp.join("does-not-exist.json");
    let out = run(&["run", "--spec", missing.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("read spec"));

    let bad = tmp.write("bad.json", b"{ this is not json\n");
    let out = run(&["run", "--spec", bad.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid spec JSON"));

    // Empty stdin with `--spec -` is an invalid (empty) document.
    let out = run_stdin(&["run", "--spec", "-"], b"");
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn run_stdin_spec_drives_static_rejection_and_writes_verdict() {
    let tmp = TempDir::new("stdin-reject");
    let verdict_out = tmp.join("verdict.json");

    // A changed path under `scripts/` touches a protected prefix; static
    // checks run before any sandbox phase and produce a clean rejected fact
    // with exit code 0 (the integrator reads the verdict, not a gate failure).
    // The document is the shared `static_rejection_spec` (same layout used by
    // the verdict-write-failure contract below).
    let spec_bytes = serde_json::to_vec(&static_rejection_spec()).unwrap();
    let out = run_stdin_verdict(&spec_bytes, &verdict_out);

    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let fact = last_json_line(&out);
    assert_eq!(fact["verdict"], "rejected");
    assert_eq!(fact["reason"], "candidate touches protected paths");
    assert_eq!(fact["base"], BASE);
    assert_eq!(fact["candidate"], CAND);

    // The atomic verdict file carries exactly the terminal fact line + LF.
    assert_verdict_file_matches_last_line(&out, &verdict_out);
}

#[test]
fn run_spec_verdict_out_write_failure_exits_3_but_prints_fact() {
    // P1-2: a failed `--verdict-out` write must be an infrastructure exit 3,
    // never the gate's own exit 0 (which would let spawn-cli read a stale
    // verdict file). The fact line is still printed to stdout first.
    let tmp = TempDir::new("runspec-out-io");
    let spec_bytes = serde_json::to_vec(&static_rejection_spec()).unwrap();

    // Destination parent does not exist -> atomic create fails ENOENT.
    let bad_out = tmp.join("no-such-parent").join("verdict.json");
    let out = run_stdin_verdict(&spec_bytes, &bad_out);
    assert_eq!(
        out.status.code(),
        Some(3),
        "write failure must exit 3; stdout: {} stderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("cannot write verdict"), "{stderr}");
    assert!(!bad_out.exists());
    // The terminal fact was still emitted on stdout and is a valid verdict.
    let fact = last_json_line(&out);
    assert_eq!(fact["verdict"], "rejected");

    // Destination is an existing directory -> File::create fails EISDIR.
    let dir_out = tmp.mkdir("verdict-dir");
    let out = run_stdin_verdict(&spec_bytes, &dir_out);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot write verdict"));
}

#[test]
fn run_spec_invalid_scenario_basename_exits_2_before_execution() {
    // P1-4: an invalid/empty scenario basename in the spec is a usage error
    // (rc 2) validated up front, before any executor build/run; dummy
    // executor paths therefore never matter.
    let tmp = TempDir::new("runspec-bad-name");

    for (label, mut spec) in [
        ("task traversal", static_rejection_spec()),
        ("regression separator", static_rejection_spec()),
        ("empty task name", static_rejection_spec()),
    ] {
        if label == "task traversal" {
            spec["request"]["task_scenario"] = task_scenario_json("../escape.sh");
        } else if label == "regression separator" {
            spec["request"]["regression_scenarios"] = regression_scenario_json("subdir/001.sh");
        } else {
            spec["request"]["task_scenario"] = task_scenario_json("");
        }
        let file_name = format!("spec-{label}.json").replace(' ', "-");
        let spec_path = tmp.write(&file_name, &serde_json::to_vec(&spec).unwrap());
        let out = run(&["run", "--spec", spec_path.to_str().unwrap()]);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{label}: invalid name must exit 2; stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("invalid scenario name"),
            "{label}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

// ---------------------------------------------------------------------------
// Real-bwrap live E2E (self-skips on the polluted plain host)
// ---------------------------------------------------------------------------

const OK_SCENARIO: &str = r#"#!/bin/sh
# Wave 3B run --spec live fixture: red on the base tree, green with metric
# on the candidate tree. The engine runs this same file against both trees
# with --chdir set to the tree root and the scenarios dir bound read-only at
# its absolute path.
wd=$(pwd)
case "$wd" in
  */w3g-base)
    echo "w3-task-ok: base red at $wd"
    exit 1
    ;;
  *)
    echo "w3-task-ok: candidate green at $wd"
    echo "METRIC w3_task ms=42"
    exit 0
    ;;
esac
"#;

const BAD_SCENARIO: &str = r#"#!/bin/sh
echo "w3-task-bad: failing on every tree"
exit 1
"#;

const DISAGREE_SCENARIO: &str = r#"#!/bin/sh
# Base self-disagreement fixture: the first base invocation writes count 1
# and exits 1; the second (same rw-bound base tree) reads count 1, writes 2
# and exits 0 -> the engine aborts with exit 4 and no fact.
marker="./.w3-disagree-count"
n=0
if [ -f "$marker" ]; then
  n=$(cat "$marker" 2>/dev/null || echo 0)
fi
n=$((n + 1))
echo "$n" > "$marker"
echo "w3-task-disagree: base run count=$n"
if [ "$n" = "1" ]; then
  exit 1
fi
exit 0
"#;

#[test]
fn live_run_spec_accepted_task_through_real_bwrap() {
    let Some(bwrap) = live_bwrap_or_skip("accepted") else {
        return;
    };
    let layout = LiveLayout::new("live-accepted");
    layout
        .tmp
        .write("scenarios/w3-task-ok.sh", OK_SCENARIO.as_bytes());
    let spec = write_task_spec(
        &layout.tmp,
        "spec.json",
        "w3-task-ok.sh",
        &layout.base_dir,
        &layout.candidate_dir,
        &layout.scenarios,
        &layout.home,
        &bwrap,
        &["crates/spawn-gate/src/run_spec.rs"],
    );
    let verdict_out = layout.tmp.join("verdict.json");

    let out = run(&[
        "run",
        "--spec",
        spec.to_str().unwrap(),
        "--verdict-out",
        verdict_out.to_str().unwrap(),
    ]);

    assert_eq!(
        out.status.code(),
        Some(0),
        "run --spec accepted must exit 0; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let fact = last_json_line(&out);
    assert_eq!(fact["v"], 1);
    assert_eq!(fact["verdict"], "accepted");
    assert_eq!(fact["metric"], "METRIC w3_task ms=42");
    assert_eq!(fact["base"], BASE);
    assert_eq!(fact["candidate"], CAND);
    assert!(fact.get("reason").is_none());

    // The atomic verdict file carries exactly the terminal fact line + LF.
    let file_bytes = fs::read(&verdict_out).expect("verdict-out written");
    assert_eq!(file_bytes, out.stdout);

    // A clean task-only run pushes no per-run log lines on the success path:
    // the CLI stdout is exactly the terminal fact line + LF. The metric in
    // the fact is proof that the first candidate's REAL bwrap stdout reached
    // the engine (a scripted/missing run could not produce it).
    let stdout = String::from_utf8_lossy(&out.stdout);
    let non_empty: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        non_empty.len(),
        1,
        "clean task-only run must emit exactly the fact line: {stdout}"
    );
    assert!(non_empty[0].starts_with("{\"v\":1,\"verdict\":\"accepted\""));
}

#[test]
fn live_run_spec_candidate_red_emits_rejected_fact() {
    let Some(bwrap) = live_bwrap_or_skip("candidate-red") else {
        return;
    };
    let layout = LiveLayout::new("live-cand-red");
    layout
        .tmp
        .write("scenarios/w3-task-bad.sh", BAD_SCENARIO.as_bytes());
    let spec = write_task_spec(
        &layout.tmp,
        "spec.json",
        "w3-task-bad.sh",
        &layout.base_dir,
        &layout.candidate_dir,
        &layout.scenarios,
        &layout.home,
        &bwrap,
        &["crates/spawn-gate/src/failures.rs"],
    );

    let out = run(&["run", "--spec", spec.to_str().unwrap()]);

    // A rejected candidate is a clean gate exit 0 with a rejected fact.
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let fact = last_json_line(&out);
    assert_eq!(fact["verdict"], "rejected");
    assert_eq!(fact["reason"], "scenario fails on the candidate");
}

#[test]
fn live_run_spec_base_disagreement_exits_4_without_fact_or_file() {
    let Some(bwrap) = live_bwrap_or_skip("disagree") else {
        return;
    };
    let layout = LiveLayout::new("live-disagree");
    // Candidate tree is never reached, but the DTO requires the path.
    layout.tmp.write(
        "scenarios/w3-task-disagree.sh",
        DISAGREE_SCENARIO.as_bytes(),
    );
    let spec = write_task_spec(
        &layout.tmp,
        "spec.json",
        "w3-task-disagree.sh",
        &layout.base_dir,
        &layout.candidate_dir,
        &layout.scenarios,
        &layout.home,
        &bwrap,
        &["crates/spawn-gate/src/emit.rs"],
    );
    let verdict_out = layout.tmp.join("verdict-should-not-exist.json");

    let out = run(&[
        "run",
        "--spec",
        spec.to_str().unwrap(),
        "--verdict-out",
        verdict_out.to_str().unwrap(),
    ]);

    assert_eq!(
        out.status.code(),
        Some(4),
        "base self-disagreement must exit 4; stdout: {} stderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("exited 1, then 0 on the base"),
        "missing disagreement phrase: {stdout}"
    );
    // Exit 4 carries no fact: the last stdout line is a stage log, not JSON.
    let last = stdout
        .lines()
        .map(str::trim)
        .rfind(|l| !l.is_empty())
        .unwrap();
    assert!(
        !last.starts_with('{'),
        "exit-4 run must not print a verdict fact, last line was: {last}"
    );
    assert!(
        !verdict_out.exists(),
        "--verdict-out must not be written when outcome.fact is None"
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("without a verdict fact"),
        "stderr should note the missing fact: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
