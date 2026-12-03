//! Wiring tests for the `ProcessExecutor` → `SandboxProfile::gate_scenario`
//! → `BwrapBackend::plan` → `ExecutionPlan::prepare_launch` →
//! `PreparedLaunch::output` path (`#386`).
//!
//! The plan-shape test runs everywhere planning is possible. On shared hosts
//! whose FHS trees contain root-owned directories that are searchable but not
//! readable (the N252 build host has `/usr/local/tao/agent` mode `0711`),
//! spawn-sandbox's fail-closed socket audit refuses to plan until those paths
//! are hidden by an empty overlay; the team's cargo target-runner shim
//! (`tmp/r4-test-runner.sh` recipe) provides exactly that namespace. In a
//! plain run on such a polluted host the test emits a loud `SANDBOX_WIRING_
//! PLAN_SKIP` marker and returns; under the hide runner (or on a clean host)
//! every assertion below executes and `SANDBOX_WIRING_PLAN_SHAPE_OK` prints.
//! The real bwrap execution tests are `#[ignore]` and are exercised manually
//! with `cargo test -p spawn-gate --test sandbox_wiring -- --ignored` under
//! the r4 hide-overlay runner.
//!
//! Startup readiness is carried by a dedicated FIFO ack channel
//! (`StartupAck`), never by a stderr marker: the wrapper acknowledges only
//! after opening the scenario on FD 3.

#![allow(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use spawn_gate::{
    ProcessExecutor, RunTree, ScenarioExecutor, StartupAck, build_scenario_profile,
    run_acked_prepared_launch, validate_scenario_basename,
};
use spawn_sandbox::{BwrapBackend, MountSpec, SandboxBackend, SandboxError, SandboxProfile};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spawn-gate-sandbox-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_file(root: &Path, rel: &str, content: &[u8]) {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(&full, content).expect("write file");
}

/// True only for the host-pollution class where the FHS socket walk cannot
/// read a restrictive monitoring-agent directory. Any other planning error
/// (profile shape, argv construction, pin validation) must still fail the
/// test.
fn is_unreadable_fhs_audit_block(detail: &str) -> bool {
    detail.contains("while auditing a mounted tree for Unix sockets")
        && detail.contains("permission denied")
}

/// Resolve an absolute `bwrap` executable for the real-launch probe.
///
/// `PreparedLaunch::output` spawns the plan program through a Command with a
/// cleared environment carrying only the gate profile vars (HOME/TMPDIR/
/// LC_ALL), so a bare relative `bwrap` word cannot be PATH-resolved at spawn
/// (ENOENT). Production callers inject a [`BwrapBackend`] whose
/// `bwrap_program` is absolute; this manual `--ignored` probe mirrors that by
/// checking the standard install locations (the workspace
/// `clippy::disallowed_methods` policy keeps `std::env::var*` out of all
/// targets, so the probe does not read `PATH` itself).
fn absolute_bwrap() -> PathBuf {
    for candidate in [
        // N252 shared build host: Codex-vendored bubblewrap on the user PATH.
        "/home/tiger/.local/bin/bwrap",
        "/usr/local/bin/bwrap",
        "/usr/bin/bwrap",
        "/bin/bwrap",
    ] {
        let path = Path::new(candidate);
        if path.is_file() {
            return path.to_path_buf();
        }
    }
    panic!("no absolute bwrap executable found in the standard locations")
}

/// Build a real-bwrap [`ProcessExecutor`] over fresh temp tree/home/scenarios
/// directories, mirroring production injection of an absolute bwrap path.
fn live_executor(tmp: &TempDir) -> (ProcessExecutor, PathBuf, PathBuf) {
    let tree = tmp.path().join("tree");
    let home = tmp.path().join("home");
    let scenarios = tmp.path().join("scenarios");
    fs::create_dir_all(&tree).expect("tree dir");
    fs::create_dir_all(&home).expect("home dir");
    fs::create_dir_all(&scenarios).expect("scenarios dir");
    let backend = BwrapBackend {
        bwrap_program: absolute_bwrap(),
        ..BwrapBackend::default()
    };
    let executor = ProcessExecutor {
        base_dir: tree.clone(),
        candidate_dir: tree.clone(),
        scenarios_dir: scenarios.clone(),
        pg_socket: None,
        host_home: home,
        approved_toolchain_paths: Vec::new(),
        backend,
    };
    (executor, tree, scenarios)
}

#[test]
fn gate_scenario_plan_carries_chdir_and_command_tail() {
    let tmp = TempDir::new("plan");
    let tree = tmp.path().join("tree");
    let home = tmp.path().join("home");
    fs::create_dir_all(&tree).expect("tree dir");
    fs::create_dir_all(&home).expect("home dir");

    let profile = SandboxProfile::gate_scenario(
        &tree,
        &home,
        &[],
        None,
        None,
        vec!["sh".to_string(), "probe.sh".to_string()],
    )
    .expect("gate_scenario profile validates");

    let backend = BwrapBackend::default();
    let plan = match backend.plan(&profile) {
        Ok(plan) => plan,
        Err(SandboxError::BackendValidation(detail)) if is_unreadable_fhs_audit_block(&detail) => {
            eprintln!(
                "SANDBOX_WIRING_PLAN_SKIP: host FHS socket audit blocked by an \
                 unreadable mounted tree (use the r4 hide-overlay cargo runner \
                 to execute these assertions): {detail}"
            );
            return;
        }
        Err(err) => panic!("bwrap plan: {err}"),
    };

    assert!(
        plan.program.to_string_lossy().contains("bwrap"),
        "launcher should be bwrap: {}",
        plan.program.display()
    );
    assert_eq!(plan.workdir.as_deref(), Some(tree.as_path()));

    let chdir_pos = plan
        .argv
        .iter()
        .position(|arg| arg == std::ffi::OsStr::new("--chdir"))
        .expect("argv carries --chdir");
    assert_eq!(
        plan.argv[chdir_pos + 1],
        tree.as_os_str(),
        "--chdir target must be the tree (no Command::current_dir drift)"
    );

    // The bwrap command separator is the last `--`; the profile command
    // follows verbatim as `sh probe.sh`.
    let dash_pos = plan
        .argv
        .iter()
        .rposition(|arg| arg == std::ffi::OsStr::new("--"))
        .expect("argv carries the `--` separator");
    let tail: Vec<String> = plan.argv[dash_pos + 1..]
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert_eq!(tail, vec!["sh".to_string(), "probe.sh".to_string()]);

    // Preparing the launch must succeed (pin-free gate scenario has no
    // mask trampoline; this builds the std::process::Command).
    let prepared = plan.prepare_launch().expect("prepare_launch");
    drop(prepared);

    eprintln!(
        "SANDBOX_WIRING_PLAN_SHAPE_OK program={} chdir={} tail=[sh, probe.sh]",
        plan.program.display(),
        tree.display()
    );
}

#[test]
#[ignore = "runs a real nested bwrap; run with -- --ignored under the r4 runner"]
fn process_executor_runs_controller_scenario_through_bwrap() {
    let tmp = TempDir::new("live");
    let (mut executor, tree, scenarios) = live_executor(&tmp);

    // The controller-owned scenario lives in the read-only scenarios dir and
    // prints its own stdout marker plus exits 0.
    write_file(
        &scenarios,
        "probe.sh",
        b"#!/bin/sh\n\
          echo spawn-gate-scenario-stdout-marker-7f3a9c\n\
          exit 0\n",
    );
    // A spoof scenario inside the candidate tree must never be executed: the
    // launcher invokes the absolute controller path. If the wrapper regressed
    // to a relative `sh probe.sh` with --chdir=tree, this spoof runs and the
    // assertion below sees exit 99 / SPOOF.
    write_file(
        &tree,
        "probe.sh",
        b"#!/bin/sh\n\
          echo SPOOF-CANDIDATE-TREE-SCENARIO\n\
          exit 99\n",
    );

    let outcome = executor
        .run(RunTree::Candidate, "probe.sh")
        .expect("scenario execution infrastructure works (ack must arrive)");
    assert_eq!(
        outcome.exit_code, 0,
        "controller probe must exit 0 (tree spoof must not run); stderr: {}",
        outcome.stderr
    );
    assert!(
        outcome
            .stdout
            .contains("spawn-gate-scenario-stdout-marker-7f3a9c"),
        "controller scenario stdout marker missing: {}",
        outcome.stdout
    );
    assert!(
        !outcome.stdout.contains("SPOOF-CANDIDATE-TREE-SCENARIO"),
        "candidate-tree spoof scenario was executed: {}",
        outcome.stdout
    );
    // Finding 10: readiness is the FIFO ack, not a stderr marker. The captured
    // stderr must carry no legacy marker noise and (for this quiet scenario)
    // be empty.
    assert!(
        !outcome
            .stderr
            .contains("spawn-gate-scenario-started-7f3a9c"),
        "stderr must not carry the legacy start marker: {}",
        outcome.stderr
    );
    assert!(
        outcome.stderr.trim().is_empty(),
        "successful acked run must have clean stderr, got: {}",
        outcome.stderr
    );
    eprintln!(
        "SANDBOX_WIRING_LIVE_OK exit={} stdout_marker=present ack=ok stderr_len={} duration_ms={}",
        outcome.exit_code,
        outcome.stderr.len(),
        outcome.duration_ms
    );
}

#[test]
#[ignore = "runs a real nested bwrap; run with -- --ignored under the r4 runner"]
fn process_executor_missing_scenario_returns_sandbox_never_started() {
    let tmp = TempDir::new("live-missing");
    let (mut executor, _tree, _scenarios) = live_executor(&tmp);
    // Deliberately do not create `missing.sh` in the scenarios dir.

    let err = executor
        .run(RunTree::Candidate, "missing.sh")
        .expect_err("a missing scenario must be an infrastructure Err, not an outcome");
    assert!(
        err.contains("sandbox_never_started"),
        "missing scenario must surface as sandbox_never_started: {err}"
    );
    assert!(
        err.contains("missing.sh"),
        "launch error must name the scenario: {err}"
    );
    eprintln!("SANDBOX_WIRING_MISSING_OK err={err}");
}

#[test]
#[ignore = "runs a real nested bwrap; run with -- --ignored under the r4 runner"]
fn process_executor_unreadable_scenario_returns_sandbox_never_started() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("live-unreadable");
    let (mut executor, _tree, scenarios) = live_executor(&tmp);
    let probe = scenarios.join("unreadable.sh");
    write_file(&scenarios, "unreadable.sh", b"#!/bin/sh\nexit 0\n");
    fs::set_permissions(&probe, fs::Permissions::from_mode(0o000)).expect("chmod 000");
    // Restore the mode even if the assertions panic; TempDir cleanup can
    // unlink via the writable parent regardless, but leave the host tidy.
    let restore = PermRestore {
        path: probe.clone(),
    };

    let err = executor
        .run(RunTree::Candidate, "unreadable.sh")
        .expect_err("a mode-000 scenario must be an infrastructure Err, not an outcome");
    assert!(
        err.contains("sandbox_never_started"),
        "unreadable scenario must surface as sandbox_never_started: {err}"
    );
    assert!(
        err.contains("unreadable.sh"),
        "launch error must name the scenario: {err}"
    );
    drop(restore);
    eprintln!("SANDBOX_WIRING_UNREADABLE_OK err={err}");
}

/// Restores `0o644` permissions on a path when dropped.
struct PermRestore {
    path: PathBuf,
}

impl Drop for PermRestore {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(0o644));
    }
}

#[test]
#[ignore = "runs a real nested bwrap; run with -- --ignored under the r4 runner"]
fn process_executor_wrapper_preserves_zero_propagates_exit_and_streams() {
    let tmp = TempDir::new("live-zero");
    let (mut executor, _tree, scenarios) = live_executor(&tmp);
    let scenario_path = scenarios.join("zero-probe.sh");
    // The scenario is SOURCED from FD 3 by the wrapper's inner
    // `sh -c '. /proc/self/fd/3' "$0" ...`; it must observe `$0` as the
    // absolute scenario path, zero forwarded args in the executor path, the
    // exact exit code 7, and uncorrupted separated stdout/stderr.
    write_file(
        &scenarios,
        "zero-probe.sh",
        b"#!/bin/sh\n\
          printf 'P8_ZERO=%s\\n' \"$0\"\n\
          printf 'P8_ARGC=%s\\n' \"$#\"\n\
          printf 'P8_MARKER=fd3-exec-ok\\n'\n\
          printf 'P8_STDERR_LINE=stream-separation-ok\\n' >&2\n\
          exit 7\n",
    );

    let outcome = executor
        .run(RunTree::Candidate, "zero-probe.sh")
        .expect("acked FD-3 scenario run returns an outcome even with exit 7");
    assert_eq!(outcome.exit_code, 7, "scenario exit N must propagate");
    assert!(
        outcome
            .stdout
            .contains(&format!("P8_ZERO={}", scenario_path.display())),
        "the sourced scenario must see $0 == the absolute scenario path; stdout: {}",
        outcome.stdout
    );
    assert!(
        outcome.stdout.contains("P8_ARGC=0"),
        "executor path forwards no extra scenario args; stdout: {}",
        outcome.stdout
    );
    assert!(
        outcome.stdout.contains("P8_MARKER=fd3-exec-ok"),
        "FD-3 sourced scenario stdout missing: {}",
        outcome.stdout
    );
    assert!(
        outcome
            .stderr
            .contains("P8_STDERR_LINE=stream-separation-ok"),
        "stderr must be captured separately and uncorrupted: {}",
        outcome.stderr
    );
    assert!(
        !outcome.stdout.contains("P8_STDERR_LINE"),
        "stderr bytes must not leak into stdout: {}",
        outcome.stdout
    );
    eprintln!(
        "SANDBOX_WIRING_ZERO_OK exit={} zero={} stdout_len={} stderr_len={}",
        outcome.exit_code,
        scenario_path.display(),
        outcome.stdout.len(),
        outcome.stderr.len()
    );
}

#[test]
#[ignore = "runs a real nested bwrap; run with -- --ignored under the r4 runner"]
fn run_acked_launch_non_acking_wrapper_is_killed_at_inflight_deadline() {
    let tmp = TempDir::new("live-deadline");
    let (executor, tree, _scenarios) = live_executor(&tmp);

    // A wrapper that performs the coordinate capture but NEVER opens the
    // scenario FD / writes the ack and instead sleeps. Under the old
    // post-output ack wait this hung the whole gate for the child's lifetime;
    // the in-flight deadline must kill the direct child and return promptly.
    let ack = StartupAck::start().expect("ack channel starts");
    let hang_wrapper = "set -u\n\
                        spawn_gate_scenario=$1\n\
                        spawn_gate_ack_fifo=$2\n\
                        spawn_gate_ack_token=$3\n\
                        shift 3\n\
                        sleep 5\n";
    let profile = SandboxProfile::gate_scenario(
        &tree,
        &executor.host_home,
        &executor.approved_toolchain_paths,
        executor.pg_socket.as_deref(),
        None,
        vec![
            "sh".to_string(),
            "-c".to_string(),
            hang_wrapper.to_string(),
            "spawn-gate-start".to_string(),
            tmp.path().join("hang.sh").to_string_lossy().into_owned(),
            ack.fifo_path().to_string_lossy().into_owned(),
            ack.token().to_string(),
        ],
    )
    .expect("custom hang profile builds");
    let plan = executor
        .backend
        .plan(&profile)
        .expect("hang profile plans under the hide-overlay runner");
    let prepared = plan.prepare_launch().expect("hang launch prepares");

    let started = std::time::Instant::now();
    let err = run_acked_prepared_launch(prepared, &ack, Duration::from_secs(1), "hang.sh")
        .expect_err("a non-acking wrapper must fail with sandbox_never_started");
    let elapsed = started.elapsed();
    assert!(
        err.contains("sandbox_never_started"),
        "deadline failure must carry the sentinel: {err}"
    );
    assert!(
        err.contains("deadline"),
        "error must name the in-flight deadline: {err}"
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "deadline kill must be prompt (deadline 1s), took {elapsed:?}: {err}"
    );
    eprintln!("SANDBOX_WIRING_DEADLINE_OK elapsed={elapsed:?} err={err}");
}

#[test]
fn scenario_basename_validator_accepts_plain_names() {
    for name in ["001.sh", "check-tests.sh", "probe", "a-b_c.1.sh"] {
        validate_scenario_basename(name)
            .unwrap_or_else(|err| panic!("`{name}` must be accepted: {err}"));
    }
}

#[test]
fn scenario_basename_validator_rejects_unsafe_names() {
    for name in [
        "",
        "/etc/passwd",
        "../escape.sh",
        "a/b.sh",
        ".",
        "..",
        "a\0b.sh",
        "subdir/../probe.sh",
        "./probe.sh",
    ] {
        assert!(
            validate_scenario_basename(name).is_err(),
            "unsafe scenario name must be rejected: {name:?}"
        );
    }
}

#[test]
#[cfg(unix)]
fn startup_ack_round_trips_exact_token_over_fifo() {
    use std::io::Write;

    let ack = StartupAck::start().expect("StartupAck starts and creates a FIFO");
    assert_eq!(ack.token().len(), 64, "token is a 64-hex SHA-256 digest");
    assert!(
        ack.token().chars().all(|c| c.is_ascii_hexdigit()),
        "token must be lowercase hex: {}",
        ack.token()
    );
    assert!(ack.fifo_path().exists(), "fifo path exists");

    // Simulate the trusted wrapper: open the FIFO write end and emit the
    // exact token followed by newline.
    let mut writer = fs::OpenOptions::new()
        .write(true)
        .open(ack.fifo_path())
        .expect("open ack fifo for writing");
    writeln!(writer, "{}", ack.token()).expect("write token");
    drop(writer);

    let received = ack
        .wait_for_token(Duration::from_secs(5))
        .expect("reader forwards the token");
    assert_eq!(received, ack.token(), "exact token must round-trip");
}

#[test]
fn build_scenario_profile_without_ack_uses_plain_exec_wrapper() {
    let tmp = TempDir::new("profile");
    let tree = tmp.path().join("tree");
    let home = tmp.path().join("home");
    let scenarios = tmp.path().join("scenarios");
    fs::create_dir_all(&tree).expect("tree dir");
    fs::create_dir_all(&home).expect("home dir");
    fs::create_dir_all(&scenarios).expect("scenarios dir");
    write_file(&scenarios, "probe.sh", b"#!/bin/sh\nexit 0\n");

    let profile = build_scenario_profile(&tree, &scenarios, &home, &[], None, "probe.sh", None)
        .expect("profile builds for a safe basename");

    // Without an ack the scenarios RoBind is the LAST mount and binds
    // src==dst at the controller scenarios absolute path (stacked over the
    // profile's tmpfs layout when scenarios live under /tmp).
    match profile.mounts.last() {
        Some(MountSpec::RoBind { src, dst }) => {
            assert_eq!(src, &scenarios);
            assert_eq!(dst, &scenarios);
        }
        other => panic!("last mount must be RoBind(scenarios, scenarios), got {other:?}"),
    }

    // The command tail is the plain wrapper with the scenario path as $1.
    assert_eq!(profile.command[0], "sh");
    assert_eq!(profile.command[1], "-c");
    let wrapper = &profile.command[2];
    assert_eq!(wrapper, "exec sh \"$1\"");
    assert_eq!(profile.command[3], "spawn-gate-start");
    assert_eq!(
        profile.command[4],
        scenarios.join("probe.sh").to_string_lossy(),
        "scenario must be passed as an absolute path argv element"
    );
    assert_eq!(profile.command.len(), 5);
    assert_eq!(profile.workdir.as_deref(), Some(tree.as_path()));

    // Unsafe names fail at profile construction before any mount planning.
    assert!(build_scenario_profile(&tree, &scenarios, &home, &[], None, "../x.sh", None).is_err());
    assert!(build_scenario_profile(&tree, &scenarios, &home, &[], None, "a/b.sh", None).is_err());
}

#[test]
#[cfg(unix)]
fn build_scenario_profile_with_ack_carries_fifo_token_and_last_rwbind() {
    let tmp = TempDir::new("ack-profile");
    let tree = tmp.path().join("tree");
    let home = tmp.path().join("home");
    let scenarios = tmp.path().join("scenarios");
    fs::create_dir_all(&tree).expect("tree dir");
    fs::create_dir_all(&home).expect("home dir");
    fs::create_dir_all(&scenarios).expect("scenarios dir");
    write_file(&scenarios, "probe.sh", b"#!/bin/sh\nexit 0\n");

    let ack = StartupAck::start().expect("ack starts");
    let ack_dir = ack
        .fifo_path()
        .parent()
        .expect("fifo lives in its private dir")
        .to_path_buf();

    let profile =
        build_scenario_profile(&tree, &scenarios, &home, &[], None, "probe.sh", Some(&ack))
            .expect("profile with ack builds");

    // The ack private directory is appended LAST as a read-write bind at its
    // absolute path, stacking over the gate profile's private /tmp tmpfs.
    match profile.mounts.last() {
        Some(MountSpec::RwBind { src, dst }) => {
            assert_eq!(src, &ack_dir, "ack dir src");
            assert_eq!(dst, &ack_dir, "ack dir dst");
        }
        other => panic!("last mount must be RwBind(ack_dir, ack_dir), got {other:?}"),
    }
    // The scenarios RoBind precedes the ack RwBind.
    match profile.mounts[profile.mounts.len() - 2] {
        MountSpec::RoBind { ref src, ref dst } => {
            assert_eq!(src, &scenarios);
            assert_eq!(dst, &scenarios);
        }
        ref other => panic!("penultimate mount must be RoBind(scenarios), got {other:?}"),
    }

    // argv: sh -c <ack-wrapper> spawn-gate-start <scenario> <fifo> <token>.
    assert_eq!(profile.command.len(), 7, "ack command carries $1/$2/$3");
    assert_eq!(profile.command[0], "sh");
    assert_eq!(profile.command[1], "-c");
    let wrapper = &profile.command[2];
    // Codex R3 P1 #8: the three handshake coordinates are shifted off so any
    // trailing argv words forward to the scenario as its "$@".
    assert!(
        wrapper.contains("spawn_gate_ack_token=$3\nshift 3"),
        "wrapper must capture $1/$2/$3 and shift the handshake coordinates: {wrapper}"
    );
    assert!(
        wrapper.contains("exec 3<\"$spawn_gate_scenario\" || exit 126"),
        "wrapper must open the scenario on FD 3 (fail 126) before the ack: {wrapper}"
    );
    assert!(
        wrapper.contains(
            "printf '%s\\n' \"$spawn_gate_ack_token\" >\"$spawn_gate_ack_fifo\" || exit 126"
        ),
        "wrapper must write the exact token to the FIFO (no FD 4 reopen): {wrapper}"
    );
    assert!(
        wrapper.contains("exec sh -c '. /proc/self/fd/3' \"$spawn_gate_scenario\" \"$@\""),
        "wrapper must execute the already-open FD 3 with the scenario as $0 and forwarded args: {wrapper}"
    );
    // The old pathname-reopen / FD-4 forms must be gone.
    assert!(
        !wrapper.contains("exec 4>"),
        "wrapper must not open a separate ack FD 4: {wrapper}"
    );
    assert!(
        !wrapper.contains("exec sh \"$spawn_gate_scenario\""),
        "wrapper must not re-exec the scenario by pathname after the handshake: {wrapper}"
    );
    assert_eq!(profile.command[3], "spawn-gate-start");
    assert_eq!(
        profile.command[4],
        scenarios.join("probe.sh").to_string_lossy(),
        "$1 is the absolute scenario path"
    );
    assert_eq!(
        profile.command[5],
        ack.fifo_path().to_string_lossy(),
        "$2 is the ack FIFO path"
    );
    assert_eq!(profile.command[6], ack.token(), "$3 is the exact ack token");
    assert_eq!(profile.workdir.as_deref(), Some(tree.as_path()));
}

#[test]
fn scenario_profile_plan_argv_carries_plain_wrapper_tail() {
    let tmp = TempDir::new("argv");
    let tree = tmp.path().join("tree");
    let home = tmp.path().join("home");
    let scenarios = tmp.path().join("scenarios");
    fs::create_dir_all(&tree).expect("tree dir");
    fs::create_dir_all(&home).expect("home dir");
    fs::create_dir_all(&scenarios).expect("scenarios dir");
    write_file(&scenarios, "001.sh", b"exit 1\n");

    let profile = build_scenario_profile(&tree, &scenarios, &home, &[], None, "001.sh", None)
        .expect("profile builds");
    let backend = BwrapBackend::default();
    let plan = match backend.plan(&profile) {
        Ok(plan) => plan,
        Err(SandboxError::BackendValidation(detail)) if is_unreadable_fhs_audit_block(&detail) => {
            eprintln!("SANDBOX_WIRING_PLAN_SKIP: host FHS socket audit blocked: {detail}");
            return;
        }
        Err(err) => panic!("bwrap plan: {err}"),
    };

    let dash_pos = plan
        .argv
        .iter()
        .rposition(|arg| arg == std::ffi::OsStr::new("--"))
        .expect("argv carries the `--` separator");
    let tail: Vec<String> = plan.argv[dash_pos + 1..]
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        tail.len(),
        5,
        "plain wrapper command is exactly sh -c <w> <name> <path>"
    );
    assert_eq!(tail[0], "sh");
    assert_eq!(tail[1], "-c");
    assert_eq!(tail[2], "exec sh \"$1\"");
    assert_eq!(tail[3], "spawn-gate-start");
    assert_eq!(tail[4], scenarios.join("001.sh").to_string_lossy());
    assert_eq!(plan.workdir.as_deref(), Some(tree.as_path()));

    let prepared = plan.prepare_launch().expect("prepare_launch");
    drop(prepared);
    eprintln!("SANDBOX_WIRING_PROFILE_ARGV_OK tail_len=5 plain_wrapper");
}
