//! Gate evaluation state machine: strict binary trust lives in the
//! `gate.sh` launcher; this module owns the typed transition matrix —
//! red-before-green task validation with 3-of-3 candidate stability,
//! uncached/cached objective base classification, check flake/confirm
//! rules, numbered-objective third-run voting, and exit-code routing to
//! v1 facts (`CannotJudge` / `HostFault` exit 6). A bare scenario exit 5
//! inside `run --spec` has no measured slot/disk evidence, so it routes to
//! a schema-valid `CannotJudge`; the measured `NoRoom` exit-5 fact is
//! emitted only by the shell's `emit-verdict no-room` path.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spawn_check::{Severity, audit_cargo_manifest, audit_crate_lint_attrs, audit_rust_tests};
use spawn_sandbox::{BwrapBackend, MountSpec, PreparedLaunch, SandboxBackend, SandboxProfile};

use crate::cache::{BaseCacheKey, BaseCacheKeyInputs};
use crate::failures::{
    failed_names_preview, has_crashed_marker, has_failed_marker, shared_failed_lines,
};
use crate::protected::{ProtectedRules, check_protected_and_build};
use crate::verdict::{
    CannotJudgeFact, EXIT_BASE_DISAGREES, EXIT_HOST_FAULT, GateFact, GateVerdict, HostFaultFact,
    RedFailure, VerdictKind, extract_metric_line,
};

/// Linux `O_NONBLOCK` is `0o4000` on every Linux architecture (the
/// asm-generic value shared by x86_64 and aarch64).
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0o4_000;
/// macOS/BSD `O_NONBLOCK` is `0x0004`.
#[cfg(not(target_os = "linux"))]
const O_NONBLOCK: i32 = 0o4;

/// Global sequence for unique ack directory names within one process.
static ACK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Per-run dedicated startup acknowledgement channel.
///
/// A private `0700` directory holds a FIFO; its absolute path and a unique
/// 64-hex token are passed to the dash wrapper as argv elements `$2`/`$3`
/// (the scenario path is `$1`). The wrapper opens the scenario on FD 3 and
/// then writes the token to the FIFO, so an ack proves the trusted wrapper
/// reached and opened the verified scenario FD. The token never travels over
/// stdout/stderr. The FIFO read end is opened `O_RDONLY | O_NONBLOCK`
/// synchronously on the main thread BEFORE the child is spawned (so the
/// wrapper's blocking write-open can never race a missing reader), and the
/// already-open [`File`] is moved into a reader thread that forwards the exact
/// token over an mpsc channel. Dropping the ack signals the reader to stop,
/// joins it, and removes the private directory (FIFO included).
pub struct StartupAck {
    /// Private `0700` directory bind-mounted into the sandbox at the same path.
    dir: PathBuf,
    /// FIFO inside [`Self::dir`].
    fifo: PathBuf,
    /// Unique token the wrapper must write.
    token: String,
    /// Receiver for the reader thread's decoded message.
    rx: mpsc::Receiver<Result<String, String>>,
    /// Stop flag polled by the reader loop.
    stop: Arc<AtomicBool>,
    /// Reader thread handle joined on drop.
    reader: Option<JoinHandle<()>>,
}

/// Resolve the fixed trusted absolute `mkfifo` binary (Audit 86 P2-3).
///
/// The inherited process `PATH` is never consulted: only the fixed system
/// locations `/usr/bin/mkfifo` and `/bin/mkfifo` qualify, and the candidate
/// must be a regular file with an execute bit.
#[cfg(unix)]
fn resolve_trusted_mkfifo() -> Result<PathBuf, String> {
    use std::os::unix::fs::PermissionsExt;
    for candidate in ["/usr/bin/mkfifo", "/bin/mkfifo"] {
        let path = PathBuf::from(candidate);
        if let Ok(metadata) = std::fs::metadata(&path)
            && metadata.is_file()
            && metadata.permissions().mode() & 0o111 != 0
        {
            return Ok(path);
        }
    }
    Err("trusted mkfifo binary not found at /usr/bin/mkfifo or /bin/mkfifo".to_string())
}

impl StartupAck {
    /// Create the private ack directory, FIFO, token and reader thread.
    ///
    /// # Errors
    ///
    /// Returns a human-readable infrastructure error when the private
    /// directory or FIFO cannot be created/verified or the reader thread
    /// cannot be spawned.
    pub fn start() -> Result<Self, String> {
        #[cfg(unix)]
        {
            Self::start_unix()
        }
        #[cfg(not(unix))]
        {
            Err("startup acknowledgement FIFO requires a Unix platform".to_string())
        }
    }

    /// The unique token the wrapper must write to the FIFO.
    #[must_use]
    pub fn token(&self) -> &str {
        &self.token
    }

    /// Absolute path of the ack FIFO passed as wrapper `$2`.
    #[must_use]
    pub fn fifo_path(&self) -> &Path {
        &self.fifo
    }

    /// Wait for the reader thread's ack message with `timeout`.
    ///
    /// # Errors
    ///
    /// Returns the reader's decode error, a timeout, or channel disconnect.
    pub fn wait_for_token(&self, timeout: Duration) -> Result<String, String> {
        match self.rx.recv_timeout(timeout) {
            Ok(message) => message,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                Err("timed out waiting for the startup ack token".to_string())
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err("startup ack reader channel closed before a token arrived".to_string())
            }
        }
    }

    /// Poll the reader channel once for the terminal ack with `timeout`.
    ///
    /// Unlike [`Self::wait_for_token`], a timeout is reported as
    /// `Ok(None)` so the caller can interleave child-exit and deadline
    /// checks while the child is still in flight (Codex R3 P1 #8).
    ///
    /// # Errors
    ///
    /// Returns the reader's decode error or channel disconnect.
    pub fn poll_token(&self, timeout: Duration) -> Result<Option<String>, String> {
        match self.rx.recv_timeout(timeout) {
            Ok(message) => message.map(Some),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err("startup ack reader channel closed before a token arrived".to_string())
            }
        }
    }

    #[cfg(unix)]
    fn start_unix() -> Result<Self, String> {
        use std::os::unix::fs::{DirBuilderExt, FileTypeExt, OpenOptionsExt};

        /// Removes the private ack directory on every failure path (including
        /// an early `?`, e.g. reader-thread spawn failure) until disarmed once
        /// the `StartupAck` succeeds and takes ownership of the cleanup.
        struct AckDirCleanup {
            dir: PathBuf,
            armed: bool,
        }

        impl Drop for AckDirCleanup {
            fn drop(&mut self) {
                if self.armed {
                    let _ = std::fs::remove_dir_all(&self.dir);
                }
            }
        }

        let seq = ACK_SEQ.fetch_add(1, Ordering::Relaxed);
        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let material = format!("spawn-gate-ack-v1|{now_ns}|{}|{seq}", std::process::id());
        let mut hasher = Sha256::new();
        hasher.update(material.as_bytes());
        let token = crate::cache::encode_hex(&hasher.finalize());

        let dir = std::env::temp_dir().join(format!(
            "spawn-gate-ack-{}-{seq}-{}",
            std::process::id(),
            &token[..16]
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(|err| format!("create startup ack dir {}: {err}", dir.display()))?;
        let mut cleanup = AckDirCleanup {
            dir: dir.clone(),
            armed: true,
        };
        let fifo = dir.join("ack.fifo");
        let mkfifo_program = resolve_trusted_mkfifo()?;
        let mkfifo = Command::new(&mkfifo_program)
            .arg(&fifo)
            .status()
            .map_err(|err| format!("run mkfifo for {}: {err}", fifo.display()))?;
        if !mkfifo.success() {
            return Err(format!(
                "mkfifo failed for {}: status {mkfifo}",
                fifo.display()
            ));
        }
        let metadata = std::fs::symlink_metadata(&fifo)
            .map_err(|err| format!("stat ack fifo {}: {err}", fifo.display()))?;
        if !metadata.file_type().is_fifo() {
            return Err(format!("ack path {} is not a FIFO", fifo.display()));
        }

        // Open the read end synchronously on the main thread BEFORE the
        // child is spawned. O_RDONLY|O_NONBLOCK succeeds even with no writer
        // yet and guarantees the wrapper's later blocking write-open finds a
        // reader; a failure here aborts the run instead of letting the
        // wrapper block forever on the FIFO (Codex R3 P1 #8).
        let read_file = OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK)
            .open(&fifo)
            .map_err(|err| format!("open startup ack fifo read end {}: {err}", fifo.display()))?;

        let (tx, rx) = mpsc::channel::<Result<String, String>>();
        let stop = Arc::new(AtomicBool::new(false));
        let reader_stop = Arc::clone(&stop);
        let reader = thread::Builder::new()
            .name("spawn-gate-ack-reader".to_string())
            .spawn(move || ack_reader_loop(read_file, tx, reader_stop))
            .map_err(|err| format!("spawn startup ack reader thread: {err}"))?;

        cleanup.armed = false;
        Ok(Self {
            dir,
            fifo,
            token,
            rx,
            stop,
            reader: Some(reader),
        })
    }
}

impl Drop for StartupAck {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Reader loop for the ack FIFO: reads one byte at a time until `\n` or EOF,
/// enforces a 128-byte cap, and forwards exactly one terminal message.
///
/// The read end is opened `O_RDONLY | O_NONBLOCK` by [`StartupAck::start_unix`]
/// on the main thread before the child spawns; this loop owns that [`File`].
/// The handles are owned because the loop runs on a detached `'static`
/// thread; taking references would require scoped threads and would change
/// the join/timeout ownership in [`StartupAck::drop`].
#[cfg(unix)]
// The sender and stop flag are moved into the detached `'static` reader
// thread; the loop only borrows them through `send`/`load`, but a reference
// would require a scoped thread and break the join-on-drop ownership.
#[allow(clippy::needless_pass_by_value)]
fn ack_reader_loop(
    mut file: File,
    tx: mpsc::Sender<Result<String, String>>,
    stop: Arc<AtomicBool>,
) {
    let mut token = Vec::with_capacity(64);
    let mut byte = [0u8; 1];
    loop {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        match file.read(&mut byte) {
            Ok(0) => {
                if token.is_empty() {
                    // On some kernels (observed on the N252 5.4 BSK kernel) a
                    // FIFO opened O_RDONLY|O_NONBLOCK with no writer yet
                    // returns EOF (0) instead of EAGAIN. The read end stays
                    // usable once the wrapper opens the write end later (the
                    // nested bwrap startup can take hundreds of milliseconds),
                    // so an empty EOF is a transient "no writer yet" condition:
                    // keep polling until the stop flag or a real token.
                    thread::sleep(Duration::from_millis(5));
                } else {
                    // Bytes (without a trailing newline) followed by writer
                    // closure: deliver what was accumulated.
                    let _ = tx.send(Ok(String::from_utf8_lossy(&token).into_owned()));
                    return;
                }
            }
            Ok(_n) => {
                // The buffer is exactly one byte, so `_n` is 1 whenever a
                // byte was read.
                if byte[0] == b'\n' {
                    let _ = tx.send(Ok(String::from_utf8_lossy(&token).into_owned()));
                    return;
                }
                token.push(byte[0]);
                if token.len() > 128 {
                    let _ = tx.send(Err("startup ack token exceeds 128 bytes".to_string()));
                    return;
                }
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(err) => {
                let _ = tx.send(Err(format!("read ack fifo: {err}")));
                return;
            }
        }
    }
}

/// Dash/POSIX wrapper used when a [`StartupAck`] is attached.
///
/// argv coordinates (after `sh -c <wrapper> spawn-gate-start`): `$1` =
/// absolute scenario path, `$2` = ack FIFO path, `$3` = per-run token;
/// any further words are forwarded to the scenario as its `"$@"` (the
/// `shift 3` drops only the three handshake coordinates). The scenario is
/// opened on FD 3 FIRST (`exec 3<"$scenario"`, failing with 126 when the
/// path is missing/unreadable), then the exact token is written to the FIFO
/// (the parent already holds the non-blocking read end, so this open never
/// blocks), and finally the already-open FD 3 is executed via
/// `. /proc/self/fd/3` — the scenario is never reopened by pathname after
/// the handshake. The inner `sh -c` receives the scenario path as `$0`, so
/// the sourced scenario observes `$0 == "$scenario"` and the forwarded
/// `"$@"`.
const ACK_WRAPPER: &str = r#"set -u
spawn_gate_scenario=$1
spawn_gate_ack_fifo=$2
spawn_gate_ack_token=$3
shift 3
exec 3<"$spawn_gate_scenario" || exit 126
printf '%s\n' "$spawn_gate_ack_token" >"$spawn_gate_ack_fifo" || exit 126
exec sh -c '. /proc/self/fd/3' "$spawn_gate_scenario" "$@"
"#;

/// Tree being evaluated by a scenario invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunTree {
    /// Baseline landed commit.
    Base,
    /// Candidate commit under test.
    Candidate,
}

/// Scenario classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioKind {
    /// Target objective scenario being landed (must fail on base, pass 3/3 on candidate).
    Task,
    /// Invariant `check-*.sh` scenario (candidate-first, flake retry, base confirm).
    Check,
    /// Previously landed objective regression (base-first classification,
    /// two candidate runs, base confirmation, optional third candidate run).
    Objective,
}

/// Header pragmas parsed from scenario comments (`# rsi: ratchet`, `# rsi: task-only`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ScenarioHeader {
    /// Marked `# rsi: ratchet`.
    pub ratchet: bool,
    /// Marked `# rsi: task-only`.
    pub task_only: bool,
}

/// Cached baseline classification for an objective scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaseCacheResult {
    /// Baseline passed (solved objective or passing check).
    Solved,
    /// Baseline failed with exit 1 twice (unsolved objective — skipped during regression).
    Unsolved,
}

/// Scenario registered for regression or task validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioSpec {
    /// File basename (e.g., `001.sh`, `check-tests.sh`).
    pub name: String,
    /// Role in this gate run.
    pub kind: ScenarioKind,
    /// Header directives.
    pub header: ScenarioHeader,
    /// Whether the scenario is currently owner-quarantined.
    pub quarantined: bool,
}

/// Single execution result returned by a [`ScenarioExecutor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOutcome {
    /// Process exit code.
    pub exit_code: i32,
    /// Standard output captured.
    pub stdout: String,
    /// Standard error captured.
    pub stderr: String,
    /// Elapsed milliseconds.
    pub duration_ms: u64,
}

/// Pluggable executor running a named scenario against [`RunTree::Base`] or [`RunTree::Candidate`].
pub trait ScenarioExecutor {
    /// Execute `scenario` on `tree`, returning `Err` only for executor infrastructure errors.
    fn run(&mut self, tree: RunTree, scenario: &str) -> Result<RunOutcome, String>;
}

/// Validate that `name` is a single safe scenario basename: non-empty, no
/// NUL byte, no `/` separator, and not `.` or `..`. The name is joined onto
/// the read-only controller scenarios directory and passed to the launcher
/// as a separate argv element, so no shell interpolation of the name occurs.
pub fn validate_scenario_basename(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("scenario name is empty".to_string());
    }
    if name.contains('\0') {
        return Err("scenario name contains a NUL byte".to_string());
    }
    if name.contains('/') || name == "." || name == ".." {
        return Err(format!(
            "scenario name must be a single basename without path separators: `{name}`"
        ));
    }
    Ok(())
}

/// Build the sandbox profile for one scenario invocation.
///
/// The tree (`base_dir` or `candidate_dir`) is the read-write bind and
/// `--chdir` target, exactly as in [`SandboxProfile::gate_scenario`]. The
/// controller `scenarios_dir` is additionally bound read-only at the same
/// absolute path (appended after the profile's private `/tmp` tmpfs and the
/// tree bind, so the RoBind stacks over the tmpfs when the scenarios dir
/// lives under `/tmp`). The command is a `sh -c` wrapper that execs the
/// scenario by its absolute path under `scenarios_dir`; the candidate tree
/// therefore cannot spoof or replace the scenario script.
///
/// When `ack` is `Some`, the wrapper additionally receives the ack FIFO path
/// and token as `$2`/`$3` (any later argv words are forwarded to the
/// scenario), opens the scenario on FD 3, acknowledges over the FIFO, and
/// executes the already-open FD 3 via `. /proc/self/fd/3` with the scenario
/// path as `$0`; the private ack directory is appended as a read-write bind
/// at its absolute path (last mount, so it stacks over any `/tmp` tmpfs).
/// When `ack` is `None` the wrapper is the plain `exec sh "$1"` form used by
/// profile-level unit tests.
///
/// # Errors
///
/// Returns an error when `name` is not a safe basename or the underlying
/// [`SandboxProfile::gate_scenario`] validation rejects a host path.
pub fn build_scenario_profile(
    tree: &Path,
    scenarios_dir: &Path,
    host_home: &Path,
    approved_toolchain_paths: &[PathBuf],
    pg_socket: Option<&Path>,
    name: &str,
    ack: Option<&StartupAck>,
) -> Result<SandboxProfile, String> {
    // Empty root list selects the production eight FHS roots inside
    // `SandboxProfile::gate_scenario_with_fhs`.
    build_scenario_profile_with_fhs(
        tree,
        scenarios_dir,
        host_home,
        approved_toolchain_paths,
        pg_socket,
        name,
        ack,
        &[],
    )
}

/// Like [`build_scenario_profile`] but with an explicit FHS root set.
///
/// Tests pass controlled synthetic root trees (one directory per FHS root)
/// so the planner's recursive socket audit is independent of the host's real
/// `/usr`/`/etc` permissions and contents. An empty slice means the built-in
/// production [`spawn_sandbox::DEFAULT_FHS_ROOTS`] set.
///
/// # Errors
///
/// Returns an error when `name` is not a safe basename or the underlying
/// [`SandboxProfile::gate_scenario_with_fhs`] validation rejects a host path.
#[allow(clippy::too_many_arguments)]
pub fn build_scenario_profile_with_fhs(
    tree: &Path,
    scenarios_dir: &Path,
    host_home: &Path,
    approved_toolchain_paths: &[PathBuf],
    pg_socket: Option<&Path>,
    name: &str,
    ack: Option<&StartupAck>,
    fhs_roots: &[PathBuf],
) -> Result<SandboxProfile, String> {
    validate_scenario_basename(name)?;
    let scenario_path = scenarios_dir.join(name);
    // The scenario path travels as `$1` (a distinct argv element), never
    // interpolated into the script; the ack coordinates are `$2`/`$3`.
    let (wrapper, ack_args): (String, Vec<String>) = match ack {
        Some(ack) => (
            ACK_WRAPPER.to_string(),
            vec![
                ack.fifo_path().to_string_lossy().into_owned(),
                ack.token().to_string(),
            ],
        ),
        None => ("exec sh \"$1\"".to_string(), Vec::new()),
    };
    let mut command = vec![
        "sh".to_string(),
        "-c".to_string(),
        wrapper,
        "spawn-gate-start".to_string(),
        scenario_path.to_string_lossy().into_owned(),
    ];
    command.extend(ack_args);
    // Empty means "production defaults"; the sandbox constructor itself treats
    // an explicit empty slice as an empty FHS mount set.
    let resolved_fhs: Vec<PathBuf> = if fhs_roots.is_empty() {
        spawn_sandbox::default_fhs_roots()
    } else {
        fhs_roots.to_vec()
    };
    let mut profile = SandboxProfile::gate_scenario_with_fhs(
        &resolved_fhs,
        tree,
        host_home,
        approved_toolchain_paths,
        pg_socket,
        None,
        command,
    )
    .map_err(|err| format!("sandbox profile for scenario `{name}`: {err}"))?;
    profile.mounts.push(MountSpec::RoBind {
        src: scenarios_dir.to_path_buf(),
        dst: scenarios_dir.to_path_buf(),
    });
    if let Some(ack) = ack {
        profile.mounts.push(MountSpec::RwBind {
            src: ack.dir.clone(),
            dst: ack.dir.clone(),
        });
    }
    Ok(profile)
}

/// Host process executor using `spawn-sandbox` [`BwrapBackend`] plans.
#[derive(Debug, Clone)]
pub struct ProcessExecutor {
    /// Baseline tree directory (the sandbox read-write bind root).
    pub base_dir: PathBuf,
    /// Candidate tree directory (the sandbox read-write bind root).
    pub candidate_dir: PathBuf,
    /// Read-only controller scenarios directory; scenario scripts run from
    /// here by absolute path and are bound read-only at the same path.
    pub scenarios_dir: PathBuf,
    /// Optional test Postgres socket path exposed to scenarios.
    pub pg_socket: Option<PathBuf>,
    /// Host home root shielded by a private tmpfs inside the profile.
    pub host_home: PathBuf,
    /// Approved read-only toolchain paths bind-mounted into the sandbox.
    pub approved_toolchain_paths: Vec<PathBuf>,
    /// Explicit FHS root trees for the read-only system mounts.
    ///
    /// Empty selects the production eight roots (`/usr`, `/bin`, …, `/etc`).
    /// Tests inject controlled synthetic root trees so plan-time recursive
    /// socket audits never touch the host's real `/usr`/`/etc`.
    pub fhs_roots: Vec<PathBuf>,
    /// Backend planner.
    pub backend: BwrapBackend,
}

/// Maximum time the trusted wrapper may take to open the scenario FD and
/// write the startup ack while the child is already running. This bounds a
/// hung wrapper / sandbox startup failure IN FLIGHT (Codex R3 P1 #8).
pub const STARTUP_ACK_DEADLINE: Duration = Duration::from_secs(5);

/// Maximum time a scenario may run after the startup ack succeeded. GT-8:
/// bounds a hanging scenario so the gate can never wait forever.
pub const SCENARIO_POST_ACK_TIMEOUT: Duration = Duration::from_hours(1);

/// Bounded grace for draining stdout/stderr reader threads after the child
/// exits. GT-8: a pipe-holding descendant can keep a stream open, so joins
/// must be bounded instead of blocking the gate forever.
pub const SCENARIO_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// Poll interval for the ack channel while interleaving child-exit checks.
const ACK_POLL_SLICE: Duration = Duration::from_millis(100);

/// Poll interval for the bounded post-ack child wait / drain joins.
const POST_ACK_POLL_SLICE: Duration = Duration::from_millis(10);

impl ScenarioExecutor for ProcessExecutor {
    fn run(&mut self, tree: RunTree, scenario: &str) -> Result<RunOutcome, String> {
        validate_scenario_basename(scenario)?;
        let root = match tree {
            RunTree::Base => &self.base_dir,
            RunTree::Candidate => &self.candidate_dir,
        };
        // The dedicated ack channel is created before the profile so its FIFO
        // path/token can be passed to the wrapper and its directory bound in.
        // `StartupAck::start` opens the FIFO read end synchronously, before
        // any child exists.
        let ack = StartupAck::start()?;
        // The profile carries the workdir as the bwrap `--chdir` target and
        // the tree as the read-write bind; the launcher never calls
        // `Command::current_dir`, so the sandbox and the parent cannot drift.
        let profile = build_scenario_profile_with_fhs(
            root,
            &self.scenarios_dir,
            &self.host_home,
            &self.approved_toolchain_paths,
            self.pg_socket.as_deref(),
            scenario,
            Some(&ack),
            &self.fhs_roots,
        )?;
        let plan = self
            .backend
            .plan(&profile)
            .map_err(|err| format!("sandbox plan for scenario `{scenario}`: {err}"))?;
        let prepared = plan
            .prepare_launch()
            .map_err(|err| format!("sandbox launch preparation for `{scenario}`: {err}"))?;
        run_acked_prepared_launch(prepared, &ack, STARTUP_ACK_DEADLINE, scenario)
    }
}

/// Spawn a prepared sandbox launch and drive the FD-3 startup-ack handshake
/// with an in-flight deadline, then wait (bounded) for completion and drain
/// the child's stdout/stderr on helper threads (bounded).
///
/// The ack is raced against [`Child::try_wait`] and `deadline` WHILE the
/// child runs: if the child exits before a valid ack, or the deadline
/// expires, the child is killed and reaped and the call returns an
/// `Err` carrying the `sandbox_never_started` sentinel (so
/// [`scenario_run`] maps it to the `sandbox_never_started` HostFault
/// evidence). On a matching ack the child is waited with
/// [`SCENARIO_POST_ACK_TIMEOUT`] and captured streams are drained with
/// [`SCENARIO_DRAIN_GRACE`], so neither a hanging scenario nor a pipe-holding
/// descendant can block the gate forever.
///
/// This helper is public so live wiring tests can drive a custom prepared
/// launch (for example a wrapper that never acknowledges) with a short
/// deadline and prove the kill path is prompt.
///
/// # Errors
///
/// Returns a human-readable infrastructure error for spawn/wait failures,
/// post-ack timeouts, and every failed startup handshake.
pub fn run_acked_prepared_launch(
    prepared: PreparedLaunch,
    ack: &StartupAck,
    deadline: Duration,
    scenario: &str,
) -> Result<RunOutcome, String> {
    run_acked_prepared_launch_with_timeouts(
        prepared,
        ack,
        deadline,
        SCENARIO_POST_ACK_TIMEOUT,
        SCENARIO_DRAIN_GRACE,
        scenario,
    )
}

/// Like [`run_acked_prepared_launch`] with explicit post-ack wait timeout and
/// drain-join grace (GT-8). Tests use short timeouts here to prove a hanging
/// scenario or pipe-holding descendant returns promptly.
///
/// # Errors
///
/// Returns a human-readable infrastructure error for spawn/wait failures,
/// post-ack timeouts, and every failed startup handshake.
#[allow(clippy::too_many_lines)]
pub fn run_acked_prepared_launch_with_timeouts(
    mut prepared: PreparedLaunch,
    ack: &StartupAck,
    startup_deadline: Duration,
    post_ack_timeout: Duration,
    drain_grace: Duration,
    scenario: &str,
) -> Result<RunOutcome, String> {
    prepared.stdin(Stdio::null());
    prepared.stdout(Stdio::piped());
    prepared.stderr(Stdio::piped());
    let spawn_start = Instant::now();
    let mut child = prepared
        .spawn()
        .map_err(|err| format!("spawn scenario `{scenario}`: {err}"))?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_buf = Arc::new(Mutex::new(Vec::new()));
    let stderr_buf = Arc::new(Mutex::new(Vec::new()));
    let mut out_drain = spawn_output_drain(stdout_pipe, Arc::clone(&stdout_buf));
    let mut err_drain = spawn_output_drain(stderr_pipe, Arc::clone(&stderr_buf));

    // Race the exact ack token against early child exit and the deadline.
    let token = loop {
        match ack.poll_token(ACK_POLL_SLICE) {
            Ok(Some(received)) => break received,
            Ok(None) => match child.try_wait() {
                Ok(Some(status)) => {
                    let stderr = drain_buffer(&stderr_buf);
                    terminate_child_detached(child, out_drain, err_drain);
                    return Err(format!(
                        "sandbox_never_started: scenario `{scenario}` exited {} before the startup ack \
                             (the trusted wrapper did not complete the FD-3/FIFO handshake); stderr tail: {}",
                        status
                            .code()
                            .map_or_else(|| "signal".to_string(), |c| c.to_string()),
                        stderr_tail(&String::from_utf8_lossy(&stderr))
                    ));
                }
                Ok(None) => {
                    if spawn_start.elapsed() >= startup_deadline {
                        let stderr = drain_buffer(&stderr_buf);
                        terminate_child_detached(child, out_drain, err_drain);
                        return Err(format!(
                            "sandbox_never_started: startup ack deadline ({startup_deadline:?}) expired for scenario \
                                 `{scenario}` while the child was still running; terminated it; stderr tail: {}",
                            stderr_tail(&String::from_utf8_lossy(&stderr))
                        ));
                    }
                }
                Err(err) => {
                    terminate_child_detached(child, out_drain, err_drain);
                    return Err(format!("wait on scenario `{scenario}` child: {err}"));
                }
            },
            Err(reason) => {
                let stderr = drain_buffer(&stderr_buf);
                terminate_child_detached(child, out_drain, err_drain);
                return Err(format!(
                    "sandbox_never_started: startup ack channel failed for scenario `{scenario}` \
                     ({reason}); stderr tail: {}",
                    stderr_tail(&String::from_utf8_lossy(&stderr))
                ));
            }
        }
    };

    if token != ack.token() {
        let stderr = drain_buffer(&stderr_buf);
        terminate_child_detached(child, out_drain, err_drain);
        return Err(format!(
            "sandbox_never_started: startup ack token mismatch for scenario `{scenario}` \
             (expected {} hex chars, received {} bytes); stderr tail: {}",
            ack.token().len(),
            token.len(),
            stderr_tail(&String::from_utf8_lossy(&stderr))
        ));
    }

    // Ack verified: the wrapper opened the scenario FD and the handshake is
    // done. Wait for the scenario itself to finish with a bounded post-ack
    // deadline so a hanging scenario cannot block the gate forever.
    let post_ack_deadline = Instant::now() + post_ack_timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= post_ack_deadline {
                    let stderr = drain_buffer(&stderr_buf);
                    let _ = child.kill();
                    let _ = child.wait();
                    drop(out_drain);
                    drop(err_drain);
                    return Err(format!(
                        "scenario_timeout: scenario `{scenario}` exceeded the post-ack timeout \
                         ({post_ack_timeout:?}); terminated it; stderr tail: {}",
                        stderr_tail(&String::from_utf8_lossy(&stderr))
                    ));
                }
                thread::sleep(POST_ACK_POLL_SLICE);
            }
            Err(err) => {
                terminate_child_detached(child, out_drain, err_drain);
                return Err(format!("wait for scenario `{scenario}`: {err}"));
            }
        }
    };
    // Bound the reader-thread drains too: a descendant that inherited the
    // pipe write ends can keep them open after the leader exits, so detach
    // the readers once the grace elapses instead of joining forever.
    let drain_deadline = Instant::now() + drain_grace;
    join_output_drain_bounded(out_drain.take(), drain_deadline);
    join_output_drain_bounded(err_drain.take(), drain_deadline);
    let duration_ms = u64::try_from(spawn_start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let stdout = String::from_utf8_lossy(&drain_buffer(&stdout_buf)).into_owned();
    let stderr = String::from_utf8_lossy(&drain_buffer(&stderr_buf)).into_owned();
    Ok(RunOutcome {
        exit_code: status.code().unwrap_or(128),
        stdout,
        stderr,
        duration_ms,
    })
}

/// Join an optional output-drain reader thread with a shared deadline. If the
/// thread is still blocked at the deadline (a pipe-holding descendant escaped
/// the leader), the handle is detached on drop.
fn join_output_drain_bounded(handle: Option<JoinHandle<()>>, deadline: Instant) {
    let Some(handle) = handle else {
        return;
    };
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            return;
        }
        thread::sleep(POST_ACK_POLL_SLICE);
    }
    let _ = handle.join();
}

/// Per-stream cap for scenario-runner output drains (256 KiB). Output beyond
/// the cap is drained and discarded so a chatty scenario can never block on a
/// full pipe or grow the capture buffer without bound.
const OUTPUT_DRAIN_CAP_BYTES: usize = 256 * 1024;

/// Spawn a helper thread that reads a piped child stream to EOF and appends
/// the bytes to the shared buffer (capped at [`OUTPUT_DRAIN_CAP_BYTES`]).
/// Returns `None` when the stream was not piped.
fn spawn_output_drain<R>(pipe: Option<R>, buffer: Arc<Mutex<Vec<u8>>>) -> Option<JoinHandle<()>>
where
    R: Read + Send + 'static,
{
    let mut pipe = pipe?;
    Some(
        thread::Builder::new()
            .name("spawn-gate-output-drain".to_string())
            .spawn(move || {
                let mut chunk = [0u8; 16 * 1024];
                loop {
                    match pipe.read(&mut chunk) {
                        // EOF (writer closed) or a read error both end drain.
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if let Ok(mut guard) = buffer.lock() {
                                let remaining = OUTPUT_DRAIN_CAP_BYTES.saturating_sub(guard.len());
                                if remaining > 0 {
                                    let take = n.min(remaining);
                                    guard.extend_from_slice(&chunk[..take]);
                                }
                            }
                        }
                    }
                }
            })
            .expect("spawn spawn-gate output drain thread"),
    )
}

/// Snapshot the bytes collected so far in a drain buffer (poison-tolerant).
fn drain_buffer(buffer: &Arc<Mutex<Vec<u8>>>) -> Vec<u8> {
    match buffer.lock() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// Kill and reap a child on a failed startup handshake, then drop the drain
/// join handles so their threads are detached rather than joined: orphaned
/// descendants inside the sandbox may keep the pipe write ends open, and a
/// join here could hang the gate on the failure path.
fn terminate_child_detached(
    mut child: Child,
    out_drain: Option<JoinHandle<()>>,
    err_drain: Option<JoinHandle<()>>,
) {
    let _ = child.kill();
    let _ = child.wait();
    drop(out_drain);
    drop(err_drain);
}

/// Return the last at most 400 characters of `stderr` for launch-fault
/// diagnostics without embedding an unbounded scenario log in the error.
fn stderr_tail(stderr: &str) -> String {
    let mut chars = stderr.chars().collect::<Vec<_>>();
    if chars.len() > 400 {
        chars.drain(0..chars.len() - 400);
    }
    chars.into_iter().collect()
}

/// The evaluation dimensions that decide a scenario's full v2 base-cache
/// key, supplied by the caller (the CLI load layer fingerprints the gate
/// script, toolchain, scenarios tree and bind spec and reads scenario and
/// dependency bytes). The gate engine never accepts a caller-computed key
/// string: [`gate_base_cache_key`] derives the typed [`BaseCacheKey`] from
/// these inputs together with [`GateRequest::base_commit`] and the scenario
/// name (Codex R3 P1 #10).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CacheFingerprints {
    /// Fingerprint of the gate script and the URL parser it sources.
    pub gate_key: String,
    /// Toolchain fingerprint (for example the pinned Rust toolchain id).
    pub toolchain_key: String,
    /// Fingerprint of the scenarios directory contents.
    pub scenarios_key: String,
    /// Fingerprint of the sandbox bind specification.
    pub binds_key: String,
    /// Scenario file name -> raw scenario script bytes.
    pub scenario_bytes: BTreeMap<String, Vec<u8>>,
    /// Scenario file name -> whether the scenario declares it must run alone.
    pub runs_alone: BTreeMap<String, bool>,
    /// Scenario file name -> declared controller dependencies as
    /// `(dependency name, raw file bytes)` pairs.
    pub depends_on: BTreeMap<String, Vec<(String, Vec<u8>)>>,
}

/// Complete input bundle for [`run_gate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateRequest {
    /// Baseline commit SHA.
    pub base_commit: String,
    /// Candidate commit SHA.
    pub candidate_commit: String,
    /// Contents of `rsi/scenarios/protected` (None means missing file -> fail closed).
    pub protected_rules_text: Option<String>,
    /// Changed repository paths between base and candidate.
    pub changed_paths: Vec<String>,
    /// Candidate Cargo manifests `(path, toml_text, is_new_crate)` to validate.
    pub cargo_manifests: Vec<(String, String, bool)>,
    /// Candidate Rust source diffs `(path, rust_text, is_crate_root)` for `spawn-check`.
    pub rust_sources: Vec<(String, String, bool)>,
    /// Optional task scenario being evaluated (red-before-green + 3-of-3).
    pub task_scenario: Option<ScenarioSpec>,
    /// Ordered regression scenarios (`check-*` and objectives).
    pub regression_scenarios: Vec<ScenarioSpec>,
    /// Typed identity-bound baseline cache store: a full v2
    /// [`BaseCacheKey`] (derived internally by [`gate_base_cache_key`] from
    /// the current evaluation inputs — base commit, scenario name/bytes, the
    /// [`CacheFingerprints`] dimensions and dependency digests) maps to the
    /// cached objective disposition. Callers never supply lookup key
    /// strings, so a stale entry under an old input set can never be matched
    /// by a request whose inputs changed (Codex R3 P1 #10).
    pub base_cache: BTreeMap<BaseCacheKey, BaseCacheResult>,
    /// Current evaluation fingerprints used to derive every cache key.
    pub cache_fingerprints: CacheFingerprints,
    /// Optional recovered `SPAWN_GATE_BASE_CHECK` name carried on every fact.
    pub base_check: Option<String>,
}

/// Outcome of [`run_gate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateOutcome {
    /// Optional typed v1 fact (`None` on `EXIT_BASE_DISAGREES`, matching `gate.sh`).
    pub fact: Option<GateFact>,
    /// Gate process exit status (`0`, `4`, `5`, or `6`).
    pub exit_code: i32,
    /// Formatted `| ...` gate log lines.
    pub log_lines: Vec<String>,
}

/// Run the full deterministic gate state machine on `req`.
///
/// Phase ordering mirrors `scripts/rsi/gate.sh` (`phase_start base` followed
/// by `phase_start candidate`): every uncached baseline job — the task's
/// pinned base matrix and each objective's base classification — executes
/// BEFORE any candidate execution. Check scenarios have no baseline-phase
/// run in the typed model; their single base confirmation stays inside the
/// candidate pair flow (the shell runs that base job as candidate run 3/4).
pub fn run_gate(req: &GateRequest, exec: &mut dyn ScenarioExecutor) -> GateOutcome {
    let mut log_lines = Vec::new();
    if let Err(outcome) = run_static_checks(req, &mut log_lines) {
        return *outcome;
    }

    let baseline = match run_baseline_phase(req, exec, &mut log_lines) {
        Ok(plan) => plan,
        Err(outcome) => return *outcome,
    };

    // The task's candidate 3-of-3 is the first candidate-phase work, exactly
    // as gate.sh runs the task job before the check/objective candidate jobs.
    let metric = if let Some(task) = &req.task_scenario {
        match verify_task_candidate_3_of_3(req, &task.name, exec, &mut log_lines) {
            Ok(metric) => metric,
            Err(outcome) => return *outcome,
        }
    } else {
        None
    };

    let summary = match run_candidate_phase(req, &baseline, exec, &mut log_lines) {
        Ok(summary) => summary,
        Err(outcome) => return *outcome,
    };

    let verdict = GateVerdict {
        v: 1,
        verdict: VerdictKind::Accepted,
        reason: None,
        metric,
        flakes: summary.flakes,
        passed: summary.passed,
        reused: summary.reused,
        validator_defects: Vec::new(),
        quarantined: baseline.quarantined,
        base_check: req.base_check.clone(),
        main_red_scenarios: Vec::new(),
        base: req.base_commit.clone(),
        candidate: req.candidate_commit.clone(),
    };
    let fact = GateFact::Verdict(verdict);
    log_lines.push(fact.to_json_line());
    GateOutcome {
        fact: Some(fact),
        exit_code: 0,
        log_lines,
    }
}

fn reject_outcome(
    req: &GateRequest,
    reason: String,
    mut log_lines: Vec<String>,
) -> Box<GateOutcome> {
    log_lines.push(format!("| verdict rejected {reason}"));
    let verdict = GateVerdict {
        v: 1,
        verdict: VerdictKind::Rejected,
        reason: Some(reason),
        metric: None,
        flakes: Vec::new(),
        passed: Vec::new(),
        reused: Vec::new(),
        validator_defects: Vec::new(),
        quarantined: Vec::new(),
        base_check: req.base_check.clone(),
        main_red_scenarios: Vec::new(),
        base: req.base_commit.clone(),
        candidate: req.candidate_commit.clone(),
    };
    let fact = GateFact::Verdict(verdict);
    log_lines.push(fact.to_json_line());
    Box::new(GateOutcome {
        fact: Some(fact),
        exit_code: 0,
        log_lines,
    })
}

fn run_static_checks(
    req: &GateRequest,
    log_lines: &mut Vec<String>,
) -> Result<(), Box<GateOutcome>> {
    let Some(protected_text) = &req.protected_rules_text else {
        return Err(reject_outcome(
            req,
            "the scenarios directory has no protected list".to_string(),
            std::mem::take(log_lines),
        ));
    };

    let rules = ProtectedRules::parse(protected_text);
    let path_refs: Vec<&str> = req.changed_paths.iter().map(String::as_str).collect();
    match check_protected_and_build(&rules, &path_refs) {
        Ok(Some(violation)) => {
            log_lines.push(format!(
                "| {}: {}",
                violation.reason,
                violation.paths.join(" ")
            ));
            return Err(reject_outcome(
                req,
                violation.reason,
                std::mem::take(log_lines),
            ));
        }
        Ok(None) => {}
        Err(err) => {
            log_lines.push(format!("| {err}"));
            return Err(reject_outcome(
                req,
                "a changed path holds a newline".to_string(),
                std::mem::take(log_lines),
            ));
        }
    }

    for (path, toml_src, is_new) in &req.cargo_manifests {
        let diags = audit_cargo_manifest(path, toml_src, *is_new);
        if let Some(first) = diags.iter().find(|d| d.severity == Severity::Error) {
            log_lines.push(format!(
                "| spawn-check {path}:{}: {}",
                first.line, first.message
            ));
            return Err(reject_outcome(
                req,
                format!("static check failed ({path}): {}", first.message),
                std::mem::take(log_lines),
            ));
        }
    }

    for (path, rust_src, is_root) in &req.rust_sources {
        for diag in audit_rust_tests(path, rust_src)
            .into_iter()
            .chain(audit_crate_lint_attrs(path, rust_src, *is_root))
        {
            if diag.severity == Severity::Error {
                log_lines.push(format!(
                    "| spawn-check {path}:{}: {}",
                    diag.line, diag.message
                ));
                return Err(reject_outcome(
                    req,
                    format!(
                        "static check failed ({path}:{}): {}",
                        diag.line, diag.message
                    ),
                    std::mem::take(log_lines),
                ));
            }
        }
    }

    Ok(())
}

/// One regression scenario's baseline-phase disposition.
struct RegressionBaseline {
    /// The scenario spec in plan order.
    spec: ScenarioSpec,
    /// Objective baseline disposition resolved during the baseline phase.
    /// `None` for Check/Task-kind scenarios, whose base confirmation runs
    /// inside the candidate pair flow.
    objective_base: Option<BaseCacheResult>,
}

/// Ordered baseline-phase plan consumed by the candidate phase.
struct BaselinePlan {
    /// Regression entries that survived the ratchet/task-only/quarantine
    /// filters and carry their objective base disposition.
    regressions: Vec<RegressionBaseline>,
    /// Quarantined scenario names collected during the baseline phase.
    quarantined: Vec<String>,
}

/// Derive the typed full v2 base-cache key for one regression scenario from
/// the request's CURRENT evaluation inputs (Codex R3 P1 #10): the base
/// commit, the scenario name and raw bytes, the four environment
/// fingerprints, the solo-run flag and the dependency name/bytes pairs.
/// The caller never supplies a key string; [`BaseCacheKey::compute_v2`]
/// length-prefixes every field and normalizes dependency ordering, so any
/// changed input yields a different key and a stale store entry misses.
///
/// GT-11: fail closed instead of minting a key from missing/empty inputs.
/// A missing or empty scenario body, or any empty environment/toolchain
/// fingerprint, is rejected with an error (mirroring the CLI `cache-key`
/// strictness in `main.rs`). This prevents distinct broken inputs from
/// collapsing onto the same empty-bytes/empty-fingerprint key and matching a
/// stale `base_cache` entry.
pub fn gate_base_cache_key(req: &GateRequest, name: &str) -> Result<BaseCacheKey, String> {
    for (label, value) in [
        ("gate_key", req.cache_fingerprints.gate_key.as_str()),
        (
            "toolchain_key",
            req.cache_fingerprints.toolchain_key.as_str(),
        ),
        (
            "scenarios_key",
            req.cache_fingerprints.scenarios_key.as_str(),
        ),
        ("binds_key", req.cache_fingerprints.binds_key.as_str()),
    ] {
        if value.is_empty() {
            return Err(format!(
                "base cache fingerprint `{label}` is empty for scenario `{name}`"
            ));
        }
    }
    let scenario_bytes: &[u8] = req
        .cache_fingerprints
        .scenario_bytes
        .get(name)
        .filter(|bytes| !bytes.is_empty())
        .map(Vec::as_slice)
        .ok_or_else(|| format!("base cache scenario bytes are missing or empty for `{name}`"))?;
    let runs_alone = req
        .cache_fingerprints
        .runs_alone
        .get(name)
        .copied()
        .unwrap_or(false);
    let deps_owned = req
        .cache_fingerprints
        .depends_on
        .get(name)
        .cloned()
        .unwrap_or_default();
    let depends_on: Vec<(&str, &[u8])> = deps_owned
        .iter()
        .map(|(dep_name, dep_bytes)| (dep_name.as_str(), dep_bytes.as_slice()))
        .collect();
    let inputs = BaseCacheKeyInputs {
        base_commit: req.base_commit.as_str(),
        scenario_name: name,
        scenario_bytes,
        gate_key: req.cache_fingerprints.gate_key.as_str(),
        toolchain_key: req.cache_fingerprints.toolchain_key.as_str(),
        scenarios_key: req.cache_fingerprints.scenarios_key.as_str(),
        binds_key: req.cache_fingerprints.binds_key.as_str(),
        runs_alone,
        depends_on: &depends_on,
    };
    Ok(BaseCacheKey::compute_v2(&inputs))
}

/// Baseline phase (`gate.sh` base jobs, all before the candidate phase):
/// the task's pinned base matrix first, then each non-ratchet,
/// non-task-only, non-quarantined regression in declaration order.
/// Objectives resolve their full-key cached disposition or run
/// [`classify_objective_base`]; Check scenarios defer their base
/// confirmation to the candidate flow.
fn run_baseline_phase(
    req: &GateRequest,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
) -> Result<BaselinePlan, Box<GateOutcome>> {
    if let Some(task) = &req.task_scenario {
        verify_task_base(req, &task.name, exec, log_lines)?;
    }

    let mut plan = BaselinePlan {
        regressions: Vec::with_capacity(req.regression_scenarios.len()),
        quarantined: Vec::new(),
    };
    for spec in &req.regression_scenarios {
        if spec.header.ratchet || spec.header.task_only {
            continue;
        }
        if spec.quarantined {
            plan.quarantined.push(spec.name.clone());
            continue;
        }

        let objective_base = if spec.kind == ScenarioKind::Objective {
            let cache_key = match gate_base_cache_key(req, &spec.name) {
                Ok(key) => Some(key),
                Err(reason) => {
                    log_lines.push(format!(
                        "| {}: base cache key unavailable ({reason}); classifying the base without cache reuse",
                        spec.name
                    ));
                    None
                }
            };
            let disposition = if let Some(cache_key) = cache_key
                && let Some(result) = req.base_cache.get(&cache_key).copied()
            {
                let key = cache_key.as_str();
                match result {
                    BaseCacheResult::Unsolved => log_lines.push(format!(
                        "| {}: base cache key {key} records it unsolved (red on main): reused, no candidate run",
                        spec.name
                    )),
                    BaseCacheResult::Solved => log_lines.push(format!(
                        "| {}: base cache key {key} records it solved: candidate regression flow",
                        spec.name
                    )),
                }
                result
            } else {
                match classify_objective_base(req, &spec.name, exec, log_lines)? {
                    BaseClassification::Unsolved => {
                        log_lines.push(format!(
                            "| {}: the base exited 1 on two runs that agree: unsolved on the base; not a regression",
                            spec.name
                        ));
                        BaseCacheResult::Unsolved
                    }
                    BaseClassification::Solved => BaseCacheResult::Solved,
                }
            };
            Some(disposition)
        } else {
            None
        };

        plan.regressions.push(RegressionBaseline {
            spec: spec.clone(),
            objective_base,
        });
    }
    Ok(plan)
}

/// Task base matrix (`gate.sh` task flow + exit-code contract):
///
/// - exit `0` on the base: the task's scenario already passes on main — an
///   exact `Rejected` verdict with reason `scenario already passes on the
///   base` (the spawn-cli `SOLVED_ON_BASE` exact-equality consumer), not a
///   host fault;
/// - exit `6`: the scenario says the host cannot judge it -> `CannotJudge`
///   fact, exit 6;
/// - exit `5`: a bare scenario code 5 carries NO measured disk/slot
///   shortfall evidence in `run --spec` (the measured no-room path is the
///   shell's `emit-verdict no-room`), so it routes to a schema-valid
///   `CannotJudge` fact (exit 6, runs `"5"`) — an evidence-less `NoRoom`
///   line is rejected by spawn-cli's `facts::no_room`;
/// - exit `1`: the expected base failure; a second base run must agree with
///   exit 1 before the candidate 3-of-3;
/// - `1` then `0`: base self-disagreement -> exit 4 with no fact and the
///   preserved `exited 1, then 0 on the base` log phrase;
/// - `1` then `5`/`6`/other: route the second code to CannotJudge (5 is
///   bare, see above; 6 is the scenario's own cannot-judge; other base codes
///   are valid `on:"base"` host faults);
/// - any other first code (`2`, `127`, ...): a valid `on:"base"` HostFault.
fn verify_task_base(
    req: &GateRequest,
    name: &str,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
) -> Result<(), Box<GateOutcome>> {
    let base_1 = scenario_run(exec, RunTree::Base, name, "1", req, log_lines)?;
    match base_1.exit_code {
        0 => {
            return Err(reject_outcome(
                req,
                "scenario already passes on the base".to_string(),
                std::mem::take(log_lines),
            ));
        }
        6 => {
            return Err(cannot_judge_outcome(
                req,
                name,
                "6",
                "the task scenario reported it cannot be judged on the base",
                std::mem::take(log_lines),
            ));
        }
        5 => {
            return Err(cannot_judge_outcome(
                req,
                name,
                "5",
                "exit 5 on the first base run without measured disk/slot shortfall evidence; the host cannot judge the task",
                std::mem::take(log_lines),
            ));
        }
        1 => {}
        other => {
            return Err(host_fault_outcome(
                req,
                name,
                "base",
                Some("base"),
                &other.to_string(),
                format!("{name} exited {other} on the base (expected 1): a host or harness fault"),
                None,
                Vec::new(),
                std::mem::take(log_lines),
            ));
        }
    }

    let base_2 = scenario_run(exec, RunTree::Base, name, "1,1", req, log_lines)?;
    match base_2.exit_code {
        1 => Ok(()),
        0 => Err(base_disagrees_outcome(
            name,
            base_2.duration_ms,
            std::mem::take(log_lines),
        )),
        5 => Err(cannot_judge_outcome(
            req,
            name,
            "1,5",
            "exit 5 on the second base run without measured disk/slot shortfall evidence; the host cannot judge the task",
            std::mem::take(log_lines),
        )),
        6 => Err(cannot_judge_outcome(
            req,
            name,
            "1,6",
            "the second base run reported it cannot be judged",
            std::mem::take(log_lines),
        )),
        other => Err(host_fault_outcome(
            req,
            name,
            "base",
            Some("base"),
            &format!("1,{other}"),
            format!("{name} exited 1, then {other} on the base: a host or harness fault"),
            None,
            Vec::new(),
            std::mem::take(log_lines),
        )),
    }
}

/// Run the task scenario's candidate acceptance: three runs must all exit
/// `0` (P25). The first run's stdout supplies the `METRIC` line.
///
/// Exit convention (issue #475 evaluation, mirrored in `scripts/rsi/gate.sh`
/// header): the task scenario is the task's own acceptance test and the base
/// phase has already settled `1,1`, proving the controller-owned scenario
/// and the host harness (sandbox, tools, test server) are healthy on this
/// host. Therefore every non-zero candidate code other than the scenario's
/// explicit `6` (cannot-judge) is a candidate rejection — including
/// harness-shaped `2`/`127` on the first attempt or after a pass (the
/// latter is the "unstable … 3 of 3" rejection). Objective/check
/// regressions instead route exit `2+` to `CannotJudge` ("harness on the
/// candidate"); the task path deliberately does not, because its required
/// result is three passes and the base `1,1` bounds harness health. The raw
/// codes are preserved in the rejection reason's run list for diagnosis.
fn verify_task_candidate_3_of_3(
    req: &GateRequest,
    name: &str,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
) -> Result<Option<String>, Box<GateOutcome>> {
    let mut metric = None;
    let mut codes = Vec::with_capacity(3);
    for attempt in 1..=3 {
        let runs_label = attempt.to_string();
        let cand = scenario_run(exec, RunTree::Candidate, name, &runs_label, req, log_lines)?;
        codes.push(cand.exit_code);
        if attempt == 1 {
            metric = extract_metric_line(&cand.stdout);
        }
        if cand.exit_code == 6 {
            // gate.sh's candidate printer answers `cannot_judge <task>
            // "$printed_status"` with the result file's literal status, so
            // the runs label is exactly "6" on whichever attempt produced
            // it; the 3-of-3 loop stops at the first non-pass (Codex R2
            // finding 11).
            return Err(cannot_judge_outcome(
                req,
                name,
                "6",
                "the task scenario reported it cannot be judged on a candidate run",
                std::mem::take(log_lines),
            ));
        }
        if cand.exit_code != 0 {
            let runs_str = codes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let reason = if attempt > 1 {
                format!(
                    "scenario is unstable on the candidate ({runs_str}): it must pass 3 of 3 runs before it lands"
                )
            } else {
                "scenario fails on the candidate".to_string()
            };
            return Err(reject_outcome(req, reason, std::mem::take(log_lines)));
        }
    }
    Ok(metric)
}

struct RegressionSummary {
    passed: Vec<String>,
    reused: Vec<String>,
    flakes: Vec<String>,
}

/// Classification of an uncached objective's base-first runs.
enum BaseClassification {
    /// Base passed (exit 0): the objective is solved and the candidate flow runs.
    Solved,
    /// Base failed exit 1 twice: the objective is unsolved on main -> reuse/skip.
    Unsolved,
}

/// Candidate phase (`gate.sh` candidate jobs after the whole base phase):
/// walk the baseline plan in order. Objective entries carry their base
/// disposition — `Unsolved` is reused with zero candidate calls; `Solved`
/// enters the objective candidate matrix. Check/Task entries run the
/// check-style candidate flow with its own single base confirmation.
fn run_candidate_phase(
    req: &GateRequest,
    plan: &BaselinePlan,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
) -> Result<RegressionSummary, Box<GateOutcome>> {
    let mut passed = Vec::new();
    let mut reused = Vec::new();
    let mut flakes = Vec::new();

    for entry in &plan.regressions {
        let spec = &entry.spec;
        match spec.kind {
            ScenarioKind::Check | ScenarioKind::Task => {
                run_check_candidate(req, spec, exec, log_lines, &mut passed, &mut flakes)?;
            }
            ScenarioKind::Objective => match entry.objective_base {
                Some(BaseCacheResult::Unsolved) => {
                    reused.push(spec.name.clone());
                }
                Some(BaseCacheResult::Solved) => {
                    run_objective_candidate(req, spec, exec, log_lines, &mut passed)?;
                }
                None => {
                    return Err(host_fault_outcome(
                        req,
                        &spec.name,
                        "base",
                        Some("base"),
                        "missing",
                        format!(
                            "internal gate state error: objective {} reached the candidate phase without a baseline disposition",
                            spec.name
                        ),
                        None,
                        Vec::new(),
                        std::mem::take(log_lines),
                    ));
                }
            },
        }
    }

    Ok(RegressionSummary {
        passed,
        reused,
        flakes,
    })
}

/// Base-first classification for an uncached numbered objective
/// (`gate.sh` `base_job`): one exit 0 means solved; exit 1 triggers a
/// confirming second run; exit 6 routes to `CannotJudge`; a bare exit 5
/// (no measured shortfall in this seam) also routes to `CannotJudge`;
/// other codes on the base route to the valid `on:"base"` HostFault.
fn classify_objective_base(
    req: &GateRequest,
    name: &str,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
) -> Result<BaseClassification, Box<GateOutcome>> {
    let first = scenario_run(exec, RunTree::Base, name, "1", req, log_lines)?;
    match first.exit_code {
        0 => Ok(BaseClassification::Solved),
        1 => {
            let second = scenario_run(exec, RunTree::Base, name, "1,1", req, log_lines)?;
            match second.exit_code {
                1 => Ok(BaseClassification::Unsolved),
                0 => Err(base_disagrees_outcome(
                    name,
                    second.duration_ms,
                    std::mem::take(log_lines),
                )),
                5 => Err(cannot_judge_outcome(
                    req,
                    name,
                    "1,5",
                    "exit 5 on the confirming base run without measured disk/slot shortfall evidence; the host cannot judge the task",
                    std::mem::take(log_lines),
                )),
                6 => Err(cannot_judge_outcome(
                    req,
                    name,
                    "1,6",
                    "the confirming base run reported it cannot be judged",
                    std::mem::take(log_lines),
                )),
                other => Err(host_fault_outcome(
                    req,
                    name,
                    "base",
                    Some("base"),
                    &format!("1,{other}"),
                    format!(
                        "{name} exited 1, then {other} on the base before any candidate code ran: a host or harness fault, not a verdict on the candidate"
                    ),
                    None,
                    Vec::new(),
                    std::mem::take(log_lines),
                )),
            }
        }
        5 => Err(cannot_judge_outcome(
            req,
            name,
            "5",
            "exit 5 on the first base run without measured disk/slot shortfall evidence; the host cannot judge the task",
            std::mem::take(log_lines),
        )),
        6 => Err(cannot_judge_outcome(
            req,
            name,
            "6",
            "the base run reported it cannot be judged",
            std::mem::take(log_lines),
        )),
        other => Err(host_fault_outcome(
            req,
            name,
            "base",
            Some("base"),
            &other.to_string(),
            format!(
                "{name} exited {other} on the base before any candidate code ran: a host or harness fault, not a verdict on the candidate"
            ),
            None,
            Vec::new(),
            std::mem::take(log_lines),
        )),
    }
}

// ---------------------------------------------------------------------------
// Check failure-evidence extraction (Codex R3 P1 #9; R4 P1 #7 corrected to
// stdout-only): faithful Rust ports of the awk/grep helpers in
// scripts/rsi/gate.sh — `failed_names` (:980) and `shared_failed` (:970),
// plus the `^FAILED `/`^CRASHED ` presence gates at :4197-4199 and the
// `main_red` line parsing at :919-924.
//
// Stream parity (Codex R4 P1 #7): gate.sh `job_run` captures a scenario as
// `{ { sandbox ... & wait; echo status; } | tee "$1/out.$2"; } >"$1/log.$2"
// 2>&1`. The scenario's STDOUT therefore lands in BOTH `out.N` (via tee) and
// `log.N`, while its stderr lands ONLY in `log.N`. Every evidence decision
// reads the tee file `out.N`: the disjoint-failure matrix at gate.sh:
// 4186-4206 greps `$job/out.1`/`out.2` (and the base runs `out.3`/`out.4`
// via `shared_failed`), and the `FAILED`/`CRASHED` presence gates at
// :4197-4203 grep the same `out.N` files. Markers emitted only on stderr
// must consequently be INVISIBLE to failure identity and the disjoint-flake
// decision; `RunOutcome.stderr` is still captured for diagnostics and the
// verdict logs but is never joined into the evidence text.
// ---------------------------------------------------------------------------

/// The scenario stdout text the shell evidence helpers scan — the Rust
/// equivalent of `$job/out.<n>` written by `tee`. The captured stderr
/// (`$job/log.<n>`) is deliberately excluded (Codex R4 P1 #7): a
/// `FAILED <test>` line on stderr alone must not create a disjoint-flake
/// pair or drive the base-red matrix.
fn evidence_text(outcome: &RunOutcome) -> &str {
    &outcome.stdout
}

// The line classifiers below live in [`crate::failures`] so the shell cutover
// (`spawn-gate classify-failures`) shares one tested implementation with the
// in-process engine. Their call sites keep the same signatures and the same
// `(first, second)` baseline convention.

/// Check scenario candidate flow: one pass -> passed; `1,0` -> flake and
/// passed (the preserved check flake rule, no base confirmation); `1,1` with
/// disjoint named failures -> the test-by-test flake rule (gate.sh:4196-4206,
/// no base run); `1,1` otherwise -> base confirmation matrix: base `0` is the
/// regression rejection; base `1` triggers the second base confirmation whose
/// shared failures make `main_red` (exit 6, `on:"main"`) or an unstable base
/// is a `CannotJudge`; base `5/6/other` route to NoRoom/CannotJudge/HostFault.
#[allow(clippy::too_many_lines)]
fn run_check_candidate(
    req: &GateRequest,
    spec: &ScenarioSpec,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
    passed: &mut Vec<String>,
    flakes: &mut Vec<String>,
) -> Result<(), Box<GateOutcome>> {
    let name = spec.name.as_str();
    let first = scenario_run(exec, RunTree::Candidate, name, "1", req, log_lines)?;
    match first.exit_code {
        0 => {
            passed.push(spec.name.clone());
            return Ok(());
        }
        5 => {
            return Err(cannot_judge_outcome(
                req,
                name,
                "5",
                "exit 5 on the first candidate run without measured disk/slot shortfall evidence; the host cannot judge the check",
                std::mem::take(log_lines),
            ));
        }
        6 => {
            return Err(cannot_judge_outcome(
                req,
                name,
                "6",
                "the first candidate run reported it cannot be judged",
                std::mem::take(log_lines),
            ));
        }
        1 => {}
        other => {
            return Err(route_non_vote_code(
                req,
                name,
                &other.to_string(),
                other,
                "on the candidate (first run)",
                std::mem::take(log_lines),
            ));
        }
    }

    let second = scenario_run(exec, RunTree::Candidate, name, "1,1", req, log_lines)?;
    match second.exit_code {
        0 => {
            log_lines.push(format!(
                "| {name} failed once (1) and passed again on the candidate: a flake, not a regression"
            ));
            flakes.push(spec.name.clone());
            passed.push(spec.name.clone());
            return Ok(());
        }
        5 => {
            return Err(cannot_judge_outcome(
                req,
                name,
                "1,5",
                "exit 5 on the second candidate run without measured disk/slot shortfall evidence; the host cannot judge the check",
                std::mem::take(log_lines),
            ));
        }
        6 => {
            return Err(cannot_judge_outcome(
                req,
                name,
                "1,6",
                "the second candidate run reported it cannot be judged",
                std::mem::take(log_lines),
            ));
        }
        1 => {}
        other => {
            return Err(route_non_vote_code(
                req,
                name,
                &format!("1,{other}"),
                other,
                "on the candidate (second run)",
                std::mem::take(log_lines),
            ));
        }
    }

    // Candidate pair 1,1 with evidence: port of gate.sh:4196-4207. When
    // both runs exited 1, both name failing tests (`FAILED `), neither
    // crashed (`CRASHED `), and no test failed in both runs, the check's
    // test-by-test flake rule classifies the pair as a flake: the scenario
    // joins `flakes`/`passed` and NO base run is made (exactly two candidate
    // calls, matching the shell's `apart` branch).
    let first_text = evidence_text(&first);
    let second_text = evidence_text(&second);
    let apart = has_failed_marker(first_text)
        && has_failed_marker(second_text)
        && !has_crashed_marker(first_text)
        && !has_crashed_marker(second_text)
        && shared_failed_lines(first_text, second_text).is_empty();
    if apart {
        log_lines.push(format!(
            "| {name} failed twice on the candidate (1, then 1) but no test failed in both runs ({}; then {}): each failing test passed in the other run, a flake, not a regression",
            failed_names_preview(first_text, 5),
            failed_names_preview(second_text, 5),
        ));
        flakes.push(spec.name.clone());
        passed.push(spec.name.clone());
        return Ok(());
    }

    // Not the disjoint flake: the first base confirmation (candidate run 3
    // in gate.sh's numbering). Base `0` with the candidate pair failing is
    // the exact regression rejection; `5/6/other` keep the existing router
    // labels `1,1,<code>` with no second base run. Base `1` enters the
    // two-base `main_red` vs unstable-base matrix (gate.sh:4243-4276).
    let base3 = scenario_run(exec, RunTree::Base, name, "1,1,3", req, log_lines)?;
    match base3.exit_code {
        0 => confirm_base_after_pair(req, name, "1,1", 0, log_lines),
        1 => confirm_check_base_red_or_unstable(req, name, &base3, exec, log_lines),
        code => confirm_base_after_pair(req, name, "1,1", code, log_lines),
    }
}

/// Check `1,1` candidate pair whose first base confirmation (run 3) also
/// exited `1`: run the second base confirmation (run 4), exactly as
/// gate.sh:4247-4276. When both base runs exit `1` and share at least one
/// failing test name, the base itself is red on the check ->
/// [`main_red_outcome`] (HostFault exit 6, `on:"main"`, the shared lines as
/// `failures`, at most 20). Any other combination — base run 4 exits `0`
/// (`1,0` disagreement) or another code, or the two base runs name disjoint
/// failures — is an unstable/host base -> [`cannot_judge_outcome`] with the
/// pinned chronological row `1,1,1,<b4 code>`, never a candidate verdict.
fn confirm_check_base_red_or_unstable(
    req: &GateRequest,
    name: &str,
    base3: &RunOutcome,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
) -> Result<(), Box<GateOutcome>> {
    let base4 = scenario_run(exec, RunTree::Base, name, "1,1,1,4", req, log_lines)?;
    let text3 = evidence_text(base3);
    let text4 = evidence_text(&base4);
    let shared = shared_failed_lines(text3, text4);
    if base4.exit_code == 1 && !shared.is_empty() {
        let failures: Vec<RedFailure> = shared.into_iter().take(20).collect();
        log_lines.push(format!(
            "| {name} fails on the base twice with the same failing tests: main is red on it, no verdict on the candidate"
        ));
        return Err(main_red_outcome(
            req,
            name,
            "1,1,1,1",
            failures,
            std::mem::take(log_lines),
        ));
    }

    let runs = format!("1,1,1,{}", base4.exit_code);
    log_lines.push(format!(
        "| {name} fails on the base too (1, then {}); the two base runs do not share the same failing tests: a host or harness fault, no verdict on the candidate",
        base4.exit_code
    ));
    Err(cannot_judge_outcome(
        req,
        name,
        &runs,
        "the check is unstable on the base across two confirmation runs",
        std::mem::take(log_lines),
    ))
}

/// Numbered objective candidate flow after the base was classified solved
/// (uncached base-first `0`, or a cached full-key `Solved` entry).
///
/// - first run `0` -> passed;
/// - first run non-1 code -> exit-code router (never a quiet rejection);
/// - pair `1,0` -> the late double-base matrix ([`objective_late_base`]):
///   b3 runs the base once; b3 `1` is a validator defect labelled `1,0,1`;
///   b3 `0` triggers the confirming b4; b4 `1` is the late `0,1` defect
///   labelled `1,0,0,1` with NO third candidate run; b4 `5/6/other` route
///   with labels `1,0,0,X`; two base passes unlock the decisive third
///   candidate run: `0` -> unstable `CannotJudge` runs `1,0,0`; `1` ->
///   two-of-three `Rejected` `(1,0,1)`; `5/6/other` -> routed facts;
/// - pair `1,1` -> the same double-base matrix with prefix `1,1`; a final
///   base pass is the exact two-vote regression rejection, a late base
///   `0,1` is the defect labelled `1,1,0,1`.
#[allow(clippy::too_many_lines)]
fn run_objective_candidate(
    req: &GateRequest,
    spec: &ScenarioSpec,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
    passed: &mut Vec<String>,
) -> Result<(), Box<GateOutcome>> {
    let name = spec.name.as_str();
    let first = scenario_run(exec, RunTree::Candidate, name, "1", req, log_lines)?;
    match first.exit_code {
        0 => {
            passed.push(spec.name.clone());
            return Ok(());
        }
        5 => {
            return Err(cannot_judge_outcome(
                req,
                name,
                "5",
                "exit 5 on the first candidate run without measured disk/slot shortfall evidence; the host cannot judge the objective",
                std::mem::take(log_lines),
            ));
        }
        6 => {
            return Err(cannot_judge_outcome(
                req,
                name,
                "6",
                "the first candidate run reported it cannot be judged",
                std::mem::take(log_lines),
            ));
        }
        1 => {}
        other => {
            return Err(route_non_vote_code(
                req,
                name,
                &other.to_string(),
                other,
                "on the candidate (first run)",
                std::mem::take(log_lines),
            ));
        }
    }

    let second = scenario_run(exec, RunTree::Candidate, name, "1,1", req, log_lines)?;
    match second.exit_code {
        0 => {
            // Candidate codes so far: 1,0 (`failed == 1` in gate.sh). The
            // late base matrix runs b3 and, on a pass, the confirming b4;
            // only two agreeing base passes unlock the decisive third
            // candidate run. A late base `0,1` is a validator defect with
            // the full chronological label and NO third candidate run.
            confirm_objective_10_late_base(req, spec, exec, log_lines)
        }
        1 => {
            // Candidate pair 1,1 (`failed == 2`): the same late double-base
            // matrix, but no third candidate run is ever unlocked; a final
            // base pass is the two-vote regression rejection.
            confirm_objective_11_late_base(req, spec, exec, log_lines)
        }
        5 => Err(cannot_judge_outcome(
            req,
            name,
            "1,5",
            "exit 5 on the second candidate run without measured disk/slot shortfall evidence; the host cannot judge the objective",
            std::mem::take(log_lines),
        )),
        6 => Err(cannot_judge_outcome(
            req,
            name,
            "1,6",
            "the second candidate run reported it cannot be judged",
            std::mem::take(log_lines),
        )),
        other => Err(route_non_vote_code(
            req,
            name,
            &format!("1,{other}"),
            other,
            "on the candidate (second run)",
            std::mem::take(log_lines),
        )),
    }
}

/// Late base confirmation matrix shared by numbered-objective candidate
/// pairs (`gate.sh` `candidate_job` objective block, base runs 3 and 4).
///
/// `candidate_prefix` is the compact candidate code sequence already seen
/// (`"1,0"` or `"1,1"`). The base runs once (`b3`): a non-zero code is
/// terminal with the full chronological label `<prefix>,<code>` (for
/// example `1,0,1` or `1,1,5`). A first base pass is confirmed by a second
/// base run (`b4`); its code extends the label (`<prefix>,0,<b4>`), so a
/// late `0,1` is the validator defect `1,0,0,1` / `1,1,0,1`. Returns
/// `Ok(())` only when BOTH late base runs exit 0; every other outcome is
/// already a terminal `GateOutcome` error.
fn objective_late_base(
    req: &GateRequest,
    name: &str,
    candidate_prefix: &str,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
) -> Result<(), Box<GateOutcome>> {
    let b3 = scenario_run(
        exec,
        RunTree::Base,
        name,
        &format!("{candidate_prefix},1"),
        req,
        log_lines,
    )?;
    match b3.exit_code {
        0 => {
            let b4 = scenario_run(
                exec,
                RunTree::Base,
                name,
                &format!("{candidate_prefix},0,1"),
                req,
                log_lines,
            )?;
            match b4.exit_code {
                0 => Ok(()),
                1 => Err(validator_defect_outcome(
                    req,
                    name,
                    &format!("{candidate_prefix},0,1"),
                    std::mem::take(log_lines),
                )),
                5 => Err(cannot_judge_outcome(
                    req,
                    name,
                    &format!("{candidate_prefix},0,5"),
                    "exit 5 on the second late base confirmation run without measured disk/slot shortfall evidence; the host cannot judge the objective",
                    std::mem::take(log_lines),
                )),
                6 => Err(cannot_judge_outcome(
                    req,
                    name,
                    &format!("{candidate_prefix},0,6"),
                    "the second late base confirmation run reported it cannot be judged",
                    std::mem::take(log_lines),
                )),
                other => Err(host_fault_outcome(
                    req,
                    name,
                    "candidate and base",
                    None,
                    &format!("{candidate_prefix},0,{other}"),
                    format!(
                        "{name} candidate codes {candidate_prefix} and its late base runs exited 0 then {other}: a host or harness fault, not a verdict on the candidate"
                    ),
                    None,
                    Vec::new(),
                    std::mem::take(log_lines),
                )),
            }
        }
        1 => Err(validator_defect_outcome(
            req,
            name,
            &format!("{candidate_prefix},1"),
            std::mem::take(log_lines),
        )),
        5 => Err(cannot_judge_outcome(
            req,
            name,
            &format!("{candidate_prefix},5"),
            "exit 5 on the late base confirmation run without measured disk/slot shortfall evidence; the host cannot judge the objective",
            std::mem::take(log_lines),
        )),
        6 => Err(cannot_judge_outcome(
            req,
            name,
            &format!("{candidate_prefix},6"),
            "the late base confirmation run reported it cannot be judged",
            std::mem::take(log_lines),
        )),
        other => Err(host_fault_outcome(
            req,
            name,
            "candidate and base",
            None,
            &format!("{candidate_prefix},{other}"),
            format!(
                "{name} candidate codes {candidate_prefix} and its late base confirmation exited {other}: a host or harness fault, not a verdict on the candidate"
            ),
            None,
            Vec::new(),
            std::mem::take(log_lines),
        )),
    }
}

/// Objective candidate pair `1,0`: after both late base runs pass, run the
/// decisive third candidate run (the second candidate run was a pass, so
/// gate.sh's `failed == 1` unlocks run 5). Its terminal arms preserve the
/// established compact labels `1,0,0` / `1,0,1` / `1,0,5` / `1,0,6` /
/// `1,0,<other>`.
fn confirm_objective_10_late_base(
    req: &GateRequest,
    spec: &ScenarioSpec,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
) -> Result<(), Box<GateOutcome>> {
    let name = spec.name.as_str();
    objective_late_base(req, name, "1,0", exec, log_lines)?;

    let third = scenario_run(exec, RunTree::Candidate, name, "1,0,0,1", req, log_lines)?;
    match third.exit_code {
        0 => Err(cannot_judge_outcome(
            req,
            name,
            "1,0,0",
            "unstable on the candidate: it failed one of three runs there and the base passes it (1,0,0)",
            std::mem::take(log_lines),
        )),
        1 => Err(reject_outcome(
            req,
            format!(
                "regression: {name} fails on the candidate: two of three candidate runs failed (1,0,1)"
            ),
            std::mem::take(log_lines),
        )),
        5 => Err(cannot_judge_outcome(
            req,
            name,
            "1,0,5",
            "exit 5 on the third candidate run without measured disk/slot shortfall evidence; the host cannot judge the objective",
            std::mem::take(log_lines),
        )),
        6 => Err(cannot_judge_outcome(
            req,
            name,
            "1,0,6",
            "the third candidate run reported it cannot be judged",
            std::mem::take(log_lines),
        )),
        other => Err(cannot_judge_outcome(
            req,
            name,
            &format!("1,0,{other}"),
            &format!(
                "{name} third candidate run exited {other} after codes 1,0: a harness/host code, not a verdict on the candidate"
            ),
            std::mem::take(log_lines),
        )),
    }
}

/// Objective candidate pair `1,1`: after the late double-base matrix passes
/// (b3 and b4 both 0), the two exit-1 candidate votes are a regression with
/// the exact `regression: <name> fails on the candidate` sentinel; no third
/// candidate run exists for this pair (`failed == 2`).
fn confirm_objective_11_late_base(
    req: &GateRequest,
    spec: &ScenarioSpec,
    exec: &mut dyn ScenarioExecutor,
    log_lines: &mut Vec<String>,
) -> Result<(), Box<GateOutcome>> {
    let name = spec.name.as_str();
    objective_late_base(req, name, "1,1", exec, log_lines)?;
    Err(reject_outcome(
        req,
        format!("regression: {name} fails on the candidate"),
        std::mem::take(log_lines),
    ))
}

/// Route a Check candidate pair `1,1` first base confirmation whose code is
/// NOT `1` (base `1` is handled by [`confirm_check_base_red_or_unstable`]'s
/// two-base `main_red` matrix): base `0` is the regression rejection with
/// the exact `regression: <name> fails on the candidate` sentinel shape;
/// `5/6` route to `CannotJudge` (bare exit 5 has no measured shortfall
/// evidence) and other codes to the valid `candidate and base` HostFault
/// with the full chronological code sequence. Numbered objectives use
/// [`objective_late_base`]'s separate double-base matrix.
fn confirm_base_after_pair(
    req: &GateRequest,
    name: &str,
    candidate_runs: &str,
    base_code: i32,
    log_lines: &mut Vec<String>,
) -> Result<(), Box<GateOutcome>> {
    let all_runs = format!("{candidate_runs},{base_code}");
    match base_code {
        0 => Err(reject_outcome(
            req,
            format!("regression: {name} fails on the candidate"),
            std::mem::take(log_lines),
        )),
        5 => Err(cannot_judge_outcome(
            req,
            name,
            &all_runs,
            "exit 5 on the base confirmation run without measured disk/slot shortfall evidence; the host cannot judge the check",
            std::mem::take(log_lines),
        )),
        6 => Err(cannot_judge_outcome(
            req,
            name,
            &all_runs,
            "the base confirmation run reported it cannot be judged",
            std::mem::take(log_lines),
        )),
        other => Err(host_fault_outcome(
            req,
            name,
            "candidate and base",
            None,
            &all_runs,
            format!(
                "{name} failed twice on the candidate ({candidate_runs}) and its base confirmation exited {other}: a host or harness fault, not a verdict on the candidate"
            ),
            None,
            Vec::new(),
            std::mem::take(log_lines),
        )),
    }
}

/// Map a candidate-side non-`1` scenario exit code (a harness vote, never a
/// candidate failure verdict) to the reader-valid `CannotJudge` contract
/// fact (exit 6).
///
/// All three code classes route to [`cannot_judge_outcome`]:
/// - `6` is the scenario's own "cannot be judged here";
/// - a bare `5` in `run --spec` carries NO measured disk/slot shortfall
///   evidence (the measured no-room path is the shell's
///   `emit-verdict no-room` with `waited_ms`/`budget` or `free_kb`/
///   `min_gb`/`tmpdir`), so an evidence-less `NoRoom` line would be
///   rejected by spawn-cli's `facts::no_room` and silently degrade to
///   `Aborted`;
/// - anything else (`2`, `127`, signal-mapped `128`, ...) is a harness code.
///   The v1 `host_fault` contract does NOT accept `on:"candidate"` (only
///   `base`, `candidate and base`, `sandbox` with its sentinel+tree, and
///   `test server`), so the old `on:"candidate"` HostFault was an invalid
///   fact that spawn-cli also degraded to `Aborted`.
fn route_non_vote_code(
    req: &GateRequest,
    name: &str,
    runs: &str,
    code: i32,
    phase: &str,
    log_lines: Vec<String>,
) -> Box<GateOutcome> {
    let detail = match code {
        5 => format!(
            "exit 5 {phase}: the scenario exited 5 without measured disk/slot shortfall evidence; the host cannot judge it"
        ),
        6 => format!("exit 6 {phase}: the scenario reported it cannot be judged"),
        other => format!(
            "{name} exited {other} {phase}: a harness/host code, not the scenario's exit-1 failure vote; no verdict on the candidate"
        ),
    };
    cannot_judge_outcome(req, name, runs, &detail, log_lines)
}

/// Run one scenario through the pluggable executor, mapping every executor
/// infrastructure error to a schema-valid `HostFault` with
/// `on:"sandbox"`, `evidence:"sandbox_never_started"` and the tree the run
/// was asked for (`base`/`candidate`).
///
/// `ScenarioExecutor::run` returns `Err` only for infrastructure failures
/// (basename/profile validation, bwrap plan/launch, the ack handshake or
/// spawn failure) — i.e. the sandbox command never ran, which is exactly the
/// `sandbox_never_started` evidence the v1 reader requires for `on:"sandbox"`
/// (P1-4). The error text (including any sentinel the production executor
/// embeds) is preserved in the reason; the mapping no longer depends on the
/// error string carrying the sentinel and never emits the invalid
/// `on:"candidate"` shape. `runs_label` is the chronological position label
/// carried in the fact's `runs` field.
#[allow(clippy::too_many_arguments)]
fn scenario_run(
    exec: &mut dyn ScenarioExecutor,
    tree: RunTree,
    name: &str,
    runs_label: &str,
    req: &GateRequest,
    log_lines: &mut Vec<String>,
) -> Result<RunOutcome, Box<GateOutcome>> {
    let tree_str = match tree {
        RunTree::Base => "base",
        RunTree::Candidate => "candidate",
    };
    exec.run(tree, name).map_err(|err| {
        host_fault_outcome(
            req,
            name,
            "sandbox",
            Some(tree_str),
            runs_label,
            format!("sandbox never started for `{name}` in the {tree_str} tree: {err}"),
            Some("sandbox_never_started"),
            Vec::new(),
            std::mem::take(log_lines),
        )
    })
}

/// Build the exit-4 base self-disagreement outcome (no fact), preserving
/// the exact log phrase the spawn-cli integrator and existing tests pin.
fn base_disagrees_outcome(
    name: &str,
    second_duration_ms: u64,
    mut log_lines: Vec<String>,
) -> Box<GateOutcome> {
    log_lines.push(format!(
        "| {name} exited 1, then 0 on the base: a harness error, not a verdict; the gate aborts"
    ));
    log_lines.push(format!(
        "| stage gate aborted {second_duration_ms}ms base: {name} again (unsolved needs two runs that agree)"
    ));
    Box::new(GateOutcome {
        fact: None,
        exit_code: EXIT_BASE_DISAGREES,
        log_lines,
    })
}

/// Terminal `CannotJudge` fact (exit 6) carrying the recovered
/// `base_check` name when the gate ran with `SPAWN_GATE_BASE_CHECK`.
fn cannot_judge_outcome(
    req: &GateRequest,
    scenario: &str,
    runs: &str,
    detail: &str,
    mut log_lines: Vec<String>,
) -> Box<GateOutcome> {
    log_lines.push(format!(
        "| {scenario} cannot be judged here (runs {runs}): {detail}"
    ));
    let fact = GateFact::CannotJudge(CannotJudgeFact {
        v: 1,
        cannot_judge: true,
        scenario: scenario.to_string(),
        runs: runs.to_string(),
        prerequisite: None,
        reason: Some(detail.to_string()),
        load_sensitive: Vec::new(),
        base_check: req.base_check.clone(),
        main_red_scenarios: Vec::new(),
        base: req.base_commit.clone(),
        candidate: req.candidate_commit.clone(),
    });
    log_lines.push(fact.to_json_line());
    Box::new(GateOutcome {
        fact: Some(fact.clone()),
        exit_code: EXIT_HOST_FAULT,
        log_lines,
    })
}

/// Terminal validator-defect HostFault (exit 6): the scenario fails on the
/// candidate and on the base under the same conditions; the scenario is
/// named in `validator_defects`.
fn validator_defect_outcome(
    req: &GateRequest,
    scenario: &str,
    runs: &str,
    log_lines: Vec<String>,
) -> Box<GateOutcome> {
    host_fault_outcome(
        req,
        scenario,
        "candidate and base",
        None,
        runs,
        format!(
            "validator defect: {scenario} fails on the candidate and on the base, run now ({runs}): not a verdict on the candidate"
        ),
        Some("validator_defect"),
        vec![scenario.to_string()],
        log_lines,
    )
}

/// Terminal `main_red` HostFault (exit 6, `on:"main"`): the Check failed on
/// both base confirmation runs with shared failing test names — the base
/// itself is red on the check (gate.sh `main_red` at :910-944 and the
/// :4258-4261 branch). The shared `FAILED` lines (at most 20) are carried
/// as structured [`RedFailure`]s; the spawn-cli integrator distinguishes
/// this from a generic host fault by `on == "main"` plus non-empty
/// `failures` (`crates/spawn-cli/src/gate/facts.rs::main_red`).
fn main_red_outcome(
    req: &GateRequest,
    scenario: &str,
    runs: &str,
    failures: Vec<RedFailure>,
    mut log_lines: Vec<String>,
) -> Box<GateOutcome> {
    let reason = format!(
        "{scenario} fails on the base twice ({runs}), with the same failing tests: main is red on it, not a verdict on the candidate"
    );
    log_lines.push(format!("| {reason}"));
    let fact = GateFact::HostFault(HostFaultFact {
        v: 1,
        host_fault: true,
        scenario: scenario.to_string(),
        on: "main".to_string(),
        runs: runs.to_string(),
        reason,
        evidence: None,
        tree: None,
        validator_defects: Vec::new(),
        base_check: req.base_check.clone(),
        main_red_scenarios: Vec::new(),
        failures,
        base: req.base_commit.clone(),
        candidate: req.candidate_commit.clone(),
    });
    log_lines.push(fact.to_json_line());
    Box::new(GateOutcome {
        fact: Some(fact),
        exit_code: EXIT_HOST_FAULT,
        log_lines,
    })
}

#[allow(clippy::too_many_arguments)]
fn host_fault_outcome(
    req: &GateRequest,
    scenario: &str,
    on: &str,
    tree: Option<&str>,
    runs: &str,
    reason: String,
    evidence: Option<&str>,
    validator_defects: Vec<String>,
    mut log_lines: Vec<String>,
) -> Box<GateOutcome> {
    log_lines.push(format!("| {reason}"));
    let fact = GateFact::HostFault(HostFaultFact {
        v: 1,
        host_fault: true,
        scenario: scenario.to_string(),
        on: on.to_string(),
        runs: runs.to_string(),
        reason,
        evidence: evidence.map(str::to_string),
        tree: tree.map(str::to_string),
        validator_defects,
        base_check: req.base_check.clone(),
        main_red_scenarios: Vec::new(),
        failures: Vec::new(),
        base: req.base_commit.clone(),
        candidate: req.candidate_commit.clone(),
    });
    log_lines.push(fact.to_json_line());
    Box::new(GateOutcome {
        fact: Some(fact),
        exit_code: EXIT_HOST_FAULT,
        log_lines,
    })
}

#[cfg(test)]
mod audit86_runner_tests {
    use super::*;

    #[test]
    fn audit86_p2_3_mkfifo_ignores_decoy_path() {
        if std::env::var_os("SPAWN_GATE_MKFIFO_CHILD").is_some() {
            #[cfg(unix)]
            use std::os::unix::fs::FileTypeExt;
            let ack = StartupAck::start().expect("StartupAck uses trusted mkfifo");
            let metadata = std::fs::symlink_metadata(ack.fifo_path()).expect("ack fifo stat");
            assert!(metadata.file_type().is_fifo(), "ack path must be a FIFO");
            let marker = std::env::var_os("SPAWN_GATE_MKFIFO_MARKER").expect("marker env");
            assert!(
                !Path::new(&marker).exists(),
                "decoy mkfifo on PATH must never be executed"
            );
            return;
        }
        let trusted = resolve_trusted_mkfifo().expect("host provides trusted mkfifo");
        assert!(trusted.is_absolute(), "mkfifo path must be absolute");
        assert!(
            trusted == Path::new("/usr/bin/mkfifo") || trusted == Path::new("/bin/mkfifo"),
            "unexpected mkfifo candidate {}",
            trusted.display()
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir = std::env::temp_dir().join(format!(
                "sg-a86-mkfifo-decoy-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            std::fs::create_dir_all(&dir).expect("create decoy dir");
            let marker = dir.join("decoy-ran");
            let decoy = dir.join("mkfifo");
            std::fs::write(
                &decoy,
                format!("#!/bin/sh\n: > '{}'\nexit 99\n", marker.display()),
            )
            .expect("write decoy");
            std::fs::set_permissions(&decoy, std::fs::Permissions::from_mode(0o755))
                .expect("chmod decoy");
            let exe = std::env::current_exe().expect("current test binary");
            let output = Command::new(&exe)
                .args([
                    "--exact",
                    "audit86_runner_tests::audit86_p2_3_mkfifo_ignores_decoy_path",
                    "--nocapture",
                ])
                .env("SPAWN_GATE_MKFIFO_CHILD", "1")
                .env("SPAWN_GATE_MKFIFO_MARKER", &marker)
                .env("PATH", format!("{}:/usr/bin:/bin", dir.display()))
                .output()
                .expect("spawn child test");
            assert!(
                output.status.success(),
                "child ack with decoy PATH failed: stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                !marker.exists(),
                "decoy mkfifo at the head of PATH must not be executed"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
