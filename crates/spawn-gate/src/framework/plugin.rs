//! Multi-project plugin registry and the stage execution seam.
//!
//! Plugins are loaded **at run time from a directory** — no recompilation and
//! no new crate dependencies. Three plugin kinds are supported:
//!
//! * [`PluginKind::Executable`] — a regular file with the Unix execute bit;
//!   its resolved path must stay inside the plugin directory (symlink escapes
//!   are resolved via `canonicalize` and rejected);
//! * [`PluginKind::GateSpec`] — a regular shell script interpreted by `sh`;
//! * [`PluginKind::HttpJudge`] — a typed HTTP(S) endpoint declaration,
//!   validated against scheme/SSRF rules at load time. The local kernel
//!   records such stages as [`super::policy::StageVerdict::CannotJudge`]
//!   rather than performing network judging itself.
//!
//! Optional SHA-256 pins are verified by streaming the entrypoint through
//! the workspace `sha2` crate. The CLI constructs a fresh registry per
//! `pipeline-run` invocation, so swapping a plugin file between runs is
//! reflected immediately.
//!
//! Execution goes through the clean [`StageExecutor`] trait.
//! [`SubprocessStageExecutor`] runs `sandbox: none` stages as a direct
//! confined `Command` in the per-stage temp work directory and routes
//! `build`/`strict` stages through the trusted `spawn-sandbox`
//! [`BwrapBackend`] profile planner.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use sha2::{Digest, Sha256};
use spawn_sandbox::{BwrapBackend, MountSpec, SandboxBackend, SandboxProfile};
use thiserror::Error;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use super::ir::{PluginDefIr, PluginKind, SandboxLevel, validate_http_judge_url};

/// Default per-stream captured-output cap (256 KiB). Output beyond the cap
/// is drained and discarded so a chatty process can never block on a pipe.
pub const DEFAULT_CAPTURE_LIMIT_BYTES: usize = 256 * 1024;

/// Maximum time to wait for pipe-drain reader threads after the child has
/// been reaped and its process group killed. Bounds total capture wall time
/// even if an unkilled descendant holds a pipe fd open.
const DRAIN_JOIN_GRACE: Duration = Duration::from_millis(800);

/// Bounded settle window after a leader exits normally while inherited pipe
/// write ends are still open. Gives a just-spawned descendant that is calling
/// `setsid(2)` time to leave the leader's process group before post-exit group
/// cleanup runs (so escaping descendants still surface as drain stalls), while
/// stages with no lingering pipe holder finish immediately.
const LEADER_EXIT_SETTLE_GRACE: Duration = Duration::from_millis(500);

/// Trusted pre-exec marker line prefix printed by the host-controlled wrapper
/// immediately before it `exec`s the stage command inside the sandbox.
///
/// GT-12: wrapper startup failure is never inferred from guest-controlled
/// stderr text (`bwrap:`, `SPAWN_GATE_BWRAP:`, ...) because a sandboxed
/// candidate can print those exact prefixes to turn its own failure vote into
/// a `CannotJudge` host fault. Instead the host injects a fresh per-attempt
/// unguessable token into a tiny pre-exec shim; the shim emits the marker on
/// stderr and then `exec`s the original stage argv. The marker is written
/// before any candidate code can run, so its presence proves the guest
/// actually started; its absence on a non-zero exit proves the wrapper exited
/// before guest exec. The marker line is stripped from the captured stderr
/// before the result is returned.
const STAGE_START_MARKER_PREFIX: &str = "SPAWN_GATE_STAGE_STARTED=";

/// Sequence mix-in for per-attempt stage-start tokens.
static STAGE_START_TOKEN_SEQ: AtomicU64 = AtomicU64::new(0);

/// POSIX sh pre-exec shim run inside the sandbox before the stage command.
/// argv: `$0 = spawn-gate-preexec`, `$1 = token`, `$2.. = original stage argv`.
///
/// Audit 67 P2-3 (GT-12): verify the target executable exists/is executable
/// BEFORE emitting the trusted stage-start marker. If the host binary is
/// missing, exit 127 without the marker so the failure is classified as a
/// host fault (`CannotJudge`) rather than a guest rejection.
const STAGE_START_PREEXEC_SHIM: &str = r#"set -u
spawn_gate_token=$1
shift 1
if [ "$#" -eq 0 ]; then
    exit 127
fi
case "$1" in
    */*)
        if [ ! -f "$1" ] || [ ! -x "$1" ]; then
            exit 127
        fi
        ;;
    *)
        if ! command -v -- "$1" >/dev/null 2>&1; then
            exit 127
        fi
        ;;
esac
printf 'SPAWN_GATE_STAGE_STARTED=%s\n' "$spawn_gate_token" >&2
exec "$@"
"#;

/// Pre-exec shim variant for workspace-relative or writable-workspace targets
/// (Audit 86 P2-4). The trusted marker is emitted BEFORE checking/exec'ing the
/// target, so candidate deletion or chmod of a workspace script stays an
/// ordinary guest failure instead of a `CannotJudge` host fault.
const STAGE_START_PREEXEC_SHIM_UNTRUSTED: &str = r#"set -u
spawn_gate_token=$1
shift 1
if [ "$#" -eq 0 ]; then
    exit 127
fi
printf 'SPAWN_GATE_STAGE_STARTED=%s\n' "$spawn_gate_token" >&2
exec "$@"
"#;

/// Generate a fresh unguessable token for one sandboxed stage attempt.
fn generate_stage_start_token() -> String {
    let seq = STAGE_START_TOKEN_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let material = format!(
        "spawn-gate-stage-start-v1|{nanos}|{}|{seq}",
        std::process::id()
    );
    sha256_hex(material.as_bytes())
}

/// Wrap the stage argv in the trusted pre-exec marker shim.
#[cfg(test)]
fn prepend_stage_start_shim(argv: &[String], token: &str) -> Vec<String> {
    prepend_stage_start_shim_with_trust(argv, token, true)
}

/// Wrap `argv` in the pre-exec marker shim with an explicit target trust mode.
/// Trusted host paths use the pre-marker executable check (so a missing host
/// binary classifies as `host_fault`); untrusted workspace-relative/writable
/// paths emit the marker first so candidate tampering remains a guest fail.
fn prepend_stage_start_shim_with_trust(
    argv: &[String],
    token: &str,
    trusted_target: bool,
) -> Vec<String> {
    if argv.is_empty() {
        return Vec::new();
    }
    let script = if trusted_target {
        STAGE_START_PREEXEC_SHIM
    } else {
        STAGE_START_PREEXEC_SHIM_UNTRUSTED
    };
    let mut wrapped = Vec::with_capacity(argv.len() + 5);
    wrapped.push("sh".to_string());
    wrapped.push("-c".to_string());
    wrapped.push(script.to_string());
    wrapped.push("spawn-gate-preexec".to_string());
    wrapped.push(token.to_string());
    wrapped.extend(argv.iter().cloned());
    wrapped
}

/// Lexically normalize a path (drop `.`, pop `..`) without filesystem IO.
fn lexical_normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// Whether `argv0` is a host-trusted absolute path outside the writable
/// workspace bind rooted at `work_dir` (Audit 86 P2-4). Relative and
/// workspace-internal paths are candidate-writable and therefore untrusted.
fn stage_target_is_host_trusted(argv0: &str, work_dir: &Path) -> bool {
    let target = Path::new(argv0);
    if !target.is_absolute() {
        return false;
    }
    let target_norm = lexical_normalize_path(target);
    let work_norm = lexical_normalize_path(work_dir);
    if target_norm.starts_with(&work_norm) {
        return false;
    }
    if let (Ok(target_canon), Ok(work_canon)) =
        (fs::canonicalize(target), fs::canonicalize(work_dir))
        && target_canon.starts_with(&work_canon)
    {
        return false;
    }
    true
}

/// Whether captured stderr carries the exact per-attempt start marker line.
fn stderr_has_stage_start_marker(stderr: &str, token: &str) -> bool {
    let marker = format!("{STAGE_START_MARKER_PREFIX}{token}");
    stderr
        .split_inclusive('\n')
        .any(|segment| segment.trim_end_matches(['\n', '\r']) == marker)
}

/// Remove the exact stage-start marker line from captured stderr, preserving
/// every other byte (including trailing-newline state) verbatim.
fn strip_stage_start_marker(stderr: &str, token: &str) -> String {
    let marker = format!("{STAGE_START_MARKER_PREFIX}{token}");
    let mut filtered = String::with_capacity(stderr.len());
    for segment in stderr.split_inclusive('\n') {
        let line = segment.trim_end_matches(['\n', '\r']);
        if line == marker {
            continue;
        }
        filtered.push_str(segment);
    }
    filtered
}

/// Apply the trusted start-marker classification to one captured sandbox
/// result: a missing marker on a non-zero non-timeout exit means the wrapper
/// exited before the guest started -> host fault; a present marker means the
/// guest started (and the marker is stripped from stderr).
fn apply_sandbox_wrapper_classification(result: &mut StageExecResult, token: &str) {
    if stderr_has_stage_start_marker(&result.stderr, token) {
        result.stderr = strip_stage_start_marker(&result.stderr, token);
        return;
    }
    if result.timed_out || result.host_fault || result.exit_code == 0 {
        return;
    }
    result.host_fault = true;
}

/// Authenticated fd-guard trampoline failure class (Audit 116 P1-7/P2-4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrampolineFailure {
    /// `SPAWN_TRAMPOLINE_EXEC_ERR=<token>:<errno>` on exit 127 with errno > 0.
    ExecErrno(i32),
    /// `SPAWN_TRAMPOLINE_FD_ERR=<token>:no_fd_source` on exit 126.
    FdPrepare,
}

/// Parse the authenticated fd-guard trampoline sentinels from captured stderr.
/// Audit 116 P1-7/P2-4: a sentinel is recognized ONLY for a matching
/// per-launch token, the exact exit code that pairs with it (`127` for an
/// `EXEC_ERR` with `errno > 0`, `126` for `FD_ERR`), and only the matching
/// line is stripped; unmatched guest stderr is returned byte-for-byte.
fn parse_and_strip_trampoline_sentinel(
    stderr: &str,
    token: &str,
    exit_code: i32,
) -> (String, Option<TrampolineFailure>) {
    if exit_code != 127 && exit_code != 126 {
        return (stderr.to_string(), None);
    }
    let exec_prefix = format!("SPAWN_TRAMPOLINE_EXEC_ERR={token}:");
    let fd_needle = format!("SPAWN_TRAMPOLINE_FD_ERR={token}:no_fd_source");
    let mut filtered = String::with_capacity(stderr.len());
    let mut failure = None;
    let mut stripped_any = false;
    for segment in stderr.split_inclusive('\n') {
        let line = segment.trim_end_matches(['\n', '\r']);
        if exit_code == 127
            && let Some(value) = line.strip_prefix(&exec_prefix)
            && let Ok(parsed) = value.trim().parse::<i32>()
            && parsed > 0
        {
            failure.get_or_insert(TrampolineFailure::ExecErrno(parsed));
            stripped_any = true;
            continue;
        }
        if exit_code == 126 && line == fd_needle {
            failure.get_or_insert(TrampolineFailure::FdPrepare);
            stripped_any = true;
            continue;
        }
        filtered.push_str(segment);
    }
    if stripped_any {
        (filtered, failure)
    } else {
        (stderr.to_string(), None)
    }
}

/// Errors raised while loading or reloading the plugin registry.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PluginError {
    /// The plugin directory could not be read.
    #[error("plugin directory `{dir}` is not readable: {detail}")]
    DirectoryUnreadable {
        /// The requested plugin directory.
        dir: PathBuf,
        /// Underlying IO error text.
        detail: String,
    },
    /// A plugin entrypoint escapes the plugin directory via `..` or a
    /// symlink.
    #[error("plugin `{name}` entrypoint `{entrypoint}` escapes plugin directory `{dir}`")]
    Escape {
        /// Plugin name.
        name: String,
        /// Declared entrypoint.
        entrypoint: String,
        /// Canonical plugin directory.
        dir: PathBuf,
    },
    /// The entrypoint does not resolve to a regular file.
    #[error("plugin `{name}` entrypoint `{entrypoint}` is not a regular file")]
    NotFile {
        /// Plugin name.
        name: String,
        /// Declared entrypoint.
        entrypoint: String,
    },
    /// An `executable` plugin lacks any execute permission bit.
    #[error("plugin `{name}` entrypoint `{entrypoint}` is not executable (set an execute bit)")]
    NotExecutable {
        /// Plugin name.
        name: String,
        /// Declared entrypoint.
        entrypoint: String,
    },
    /// A pinned SHA-256 did not match the entrypoint contents.
    #[error(
        "plugin `{name}` sha256 mismatch for `{entrypoint}`: pinned {expected}, actual {actual}"
    )]
    ShaMismatch {
        /// Plugin name.
        name: String,
        /// Entrypoint display path.
        entrypoint: String,
        /// Pinned digest (lowercase hex).
        expected: String,
        /// Observed digest (lowercase hex).
        actual: String,
    },
    /// An `http_judge` endpoint failed scheme/SSRF validation.
    #[error("http_judge plugin `{name}` endpoint `{endpoint}` rejected: {reason}")]
    HttpEndpoint {
        /// Plugin name.
        name: String,
        /// Declared endpoint.
        endpoint: String,
        /// Rejection reason.
        reason: String,
    },
    /// A plugin name referenced by an action is not in the registry.
    #[error("plugin `{name}` is not loaded in registry `{dir}`")]
    NotFound {
        /// Missing plugin name.
        name: String,
        /// Registry directory.
        dir: PathBuf,
    },
    /// Writing/chmodding an immutable sealed snapshot failed.
    #[error("plugin `{name}` snapshot sealing failed: {detail}")]
    SnapshotWrite {
        /// Plugin name (or `<registry>` for the snapshot root).
        name: String,
        /// Underlying IO error text.
        detail: String,
    },
    /// The opened source handle's `(dev, ino)` identity did not match a
    /// fresh `stat` of the canonical path (an open-vs-confinement race).
    #[error(
        "plugin `{name}` entrypoint `{entrypoint}` source identity changed during confinement: {detail}"
    )]
    SourceIdentity {
        /// Plugin name.
        name: String,
        /// Declared entrypoint.
        entrypoint: String,
        /// Why the identity check failed.
        detail: String,
    },
    /// A sealed snapshot failed its pre-launch `(dev, ino)`/SHA-256
    /// re-verification (same-UID tamper or IO corruption).
    #[error("snapshot integrity verification failed for `{name}`: {detail}")]
    SnapshotVerify {
        /// Snapshot path or plugin name.
        name: String,
        /// Verification failure detail.
        detail: String,
    },
}

/// A plugin successfully loaded and verified from the registry directory.
#[derive(Debug, Clone)]
pub struct LoadedPlugin {
    /// The original IR declaration.
    pub def: PluginDefIr,
    /// Plugin name (mirrors `def.name` for convenient access).
    pub name: String,
    /// Plugin kind.
    pub kind: PluginKind,
    /// Immutable sealed snapshot path that MUST be executed/bound for file
    /// plugins; `None` for `http_judge`. The mutable source path in
    /// `--plugin-dir` is never reopened after loading.
    pub path: Option<PathBuf>,
    /// Observed content SHA-256 for file plugins.
    pub sha256: Option<String>,
    /// Source file device id from the single opened handle's `fstat`
    /// (`0` for HTTP judges / non-Unix).
    pub dev: u64,
    /// Source file inode from the single opened handle's `fstat`.
    pub ino: u64,
    /// Parsed POSIX `#!/bin/sh` shebang flags (`None` when the sealed bytes
    /// are not a supported POSIX-sh script). Used by the direct executor to
    /// preserve the logical `$0` through the dot-trampoline.
    pub sh_flags: Option<Vec<String>>,
}

/// A read-only bind specification for the sandbox launcher: mount host file
/// or directory `src` at the child-visible `dst` (the two may differ so a
/// sealed snapshot inode can shadow the mutable logical script path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoBind {
    /// Host source path (the immutable sealed snapshot file/dir).
    pub src: PathBuf,
    /// Inside-sandbox destination (the logical workload path).
    pub dst: PathBuf,
}

/// Identity + digest of a sealed artifact re-verified immediately before a
/// direct (`sandbox: none`) launch, defeating same-UID modification of a
/// snapshot between stages or attempts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedRef {
    /// Sealed snapshot path to reopen.
    pub path: PathBuf,
    /// Sealed content SHA-256 lowercase hex.
    pub sha256: String,
    /// Expected device id of the sealed file.
    pub dev: u64,
    /// Expected inode of the sealed file.
    pub ino: u64,
}

/// A workspace `scenario` script sealed with the same confined-open /
/// `(dev, ino)` / SHA-256 flow as executable plugins.
#[derive(Debug, Clone)]
pub struct SealedScript {
    /// Immutable sealed snapshot path executed/bound.
    pub snapshot_path: PathBuf,
    /// Canonical workspace-relative logical path exposed as `$0`/bind target
    /// (e.g. `<workspace>/rsi/scenarios/check-web.sh`).
    pub logical_path: PathBuf,
    /// Sealed content SHA-256 lowercase hex.
    pub sha256: String,
    /// Sealed file device id.
    pub dev: u64,
    /// Sealed file inode.
    pub ino: u64,
    /// Parsed POSIX-sh shebang flags when applicable.
    pub sh_flags: Option<Vec<String>>,
}

/// Private `0700` root holding sealed workspace scenario scripts.
///
/// Scenarios are sealed eagerly by the DAG before the wave loop; the root is
/// then tightened to `0500`. On [`Drop`] the directory is temporarily restored
/// to `0700` so the recursive removal can unlink the read-only sealed files.
///
/// Identical scenario sources (same canonical path and content SHA-256) are
/// sealed ONCE and the resulting [`SealedScript`] is reused by every stage
/// referencing them — this avoids a second `create_new` on the same vault
/// filename (which would fail with `AlreadyExists`) when two stages run the
/// exact same scenario script.
#[derive(Debug)]
pub struct ScenarioSnapshotVault {
    root: PathBuf,
    /// Dedup cache keyed by `(canonical source path, content SHA-256)`.
    sealed: Mutex<BTreeMap<(PathBuf, String), SealedScript>>,
}

impl ScenarioSnapshotVault {
    /// Allocate a fresh unique `0700` snapshot root.
    pub fn new() -> Result<Self, PluginError> {
        Ok(Self {
            root: allocate_snapshot_root("spawn-w4-scenario-snap")?,
            sealed: Mutex::new(BTreeMap::new()),
        })
    }

    /// The private snapshot root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Tighten the root directory to `0500` after every scenario is sealed.
    ///
    /// # Errors
    ///
    /// Propagates the `chmod` failure so callers can fail closed (Round 4
    /// Fix 4: a vault that cannot be locked must not silently run).
    pub fn lock_root(&self) -> Result<(), PluginError> {
        lock_root_readonly(&self.root)
    }

    /// Confine-open `workspace/rel_path` once, verify handle-vs-path identity,
    /// hash the bytes, and seal an exclusive `0500` copy in this vault.
    /// Repeated calls for the same canonical source + SHA-256 return the
    /// cached sealed descriptor instead of creating a duplicate snapshot.
    ///
    /// Round 5 Fix 2: the dedup key is `(canonical source path, SHA-256)`, so
    /// two confined aliases (symlinks in different logical directories pointing
    /// at one shared target) share the sealed inode. The returned descriptor's
    /// `logical_path` is nevertheless rewritten to THIS caller's
    /// `workspace/rel_path` coordinate, so `$0`/`$(dirname "$0")` sibling
    /// resolution follows the alias directory of the stage that invoked the
    /// seal rather than the first caller's directory.
    pub fn seal_scenario(
        &self,
        workspace: &Path,
        rel_path: &str,
    ) -> Result<SealedScript, PluginError> {
        let ws_canon =
            fs::canonicalize(workspace).map_err(|err| PluginError::DirectoryUnreadable {
                dir: workspace.to_path_buf(),
                detail: format!("canonicalize workspace: {err}"),
            })?;
        // The caller-specific logical coordinate (the alias path as declared
        // in the IR, NOT canonicalized — symlink components must survive so
        // `dirname "$0"` resolves the alias's own sibling directory).
        let caller_logical = ws_canon.join(rel_path);
        let source = open_confined_source(&ws_canon, rel_path, rel_path)?;
        let cache_key = (source.canonical.clone(), source.sha256.clone());
        {
            let cache = self
                .sealed
                .lock()
                .expect("scenario vault cache lock poisoned");
            if let Some(existing) = cache.get(&cache_key) {
                return Ok(with_caller_logical(existing.clone(), caller_logical));
            }
        }
        let file_name = format!(
            "scenario-{}-{}",
            sanitize_snapshot_component(&rel_path.replace('/', "_")),
            &source.sha256[..16]
        );
        let (snapshot_path, dev, ino) =
            match try_seal_file_exclusive(&self.root, &file_name, &source.bytes, 0o500)? {
                ExclusiveSeal::Created(sealed) => sealed,
                ExclusiveSeal::AlreadyExists => {
                    reuse_racing_sealed_snapshot(&self.root, &file_name, &source.bytes, 0o500)?
                }
            };
        let sh_flags = parse_posix_sh_shebang(&source.bytes);
        let sealed = SealedScript {
            snapshot_path,
            logical_path: caller_logical.clone(),
            sha256: source.sha256,
            dev,
            ino,
            sh_flags,
        };
        let mut cache = self
            .sealed
            .lock()
            .expect("scenario vault cache lock poisoned");
        // Re-check under the lock: a concurrent seal for the same key may have
        // won the race (the eager loop is sequential today, but keep the
        // cache sound for parallel callers).
        if let Some(existing) = cache.get(&cache_key) {
            return Ok(with_caller_logical(existing.clone(), caller_logical));
        }
        cache.insert(cache_key, sealed.clone());
        Ok(sealed)
    }
}

/// Clone a cached sealed descriptor and replace its logical path with the
/// current caller's coordinate. The shared `snapshot_path`/`SealedRef`
/// identity (`dev`/`ino`/`sha256`) and parsed flags are reused unchanged.
fn with_caller_logical(mut sealed: SealedScript, caller_logical: PathBuf) -> SealedScript {
    sealed.logical_path = caller_logical;
    sealed
}

impl Drop for ScenarioSnapshotVault {
    fn drop(&mut self) {
        if self.root.as_os_str().is_empty() {
            return;
        }
        restore_root_writable(&self.root);
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Runtime plugin registry: owns the resolved plugin source directory and a
/// private `0700` directory of immutable sealed plugin snapshots.
///
/// Every file plugin is read once from an opened handle (`fstat` on that
/// handle for type/execute bits), SHA-verified against the bytes read, and
/// copied into the snapshot directory with mode `0500` (executable) or
/// `0400` (`gate_spec`). Execution and sandbox binds reference only the
/// snapshot path, so a concurrent swap of the mutable source file cannot
/// change what runs (TOCTOU-free). The snapshot root is removed on [`Drop`].
#[derive(Debug)]
pub struct PluginRegistry {
    /// Canonical operator-supplied plugin source directory.
    plugin_dir: PathBuf,
    /// Private immutable snapshot root (mode `0700`).
    snapshot_dir: PathBuf,
    plugins: BTreeMap<String, LoadedPlugin>,
}

impl Drop for PluginRegistry {
    fn drop(&mut self) {
        if self.snapshot_dir.as_os_str().is_empty() {
            return;
        }
        // The root is sealed to 0500 after loading; restore owner write so
        // recursive removal can unlink the read-only snapshot files. This is
        // Rust-side removal of the registry's OWN private snapshot root only
        // (never a shell `rm -rf`, never the operator plugin directory).
        restore_root_writable(&self.snapshot_dir);
        let _ = fs::remove_dir_all(&self.snapshot_dir);
    }
}

impl PluginRegistry {
    /// Load every declared plugin from `plugin_dir`, verifying confinement,
    /// execute bits, and SHA pins, and sealing immutable snapshots.
    ///
    /// The snapshot root is allocated atomically with mode `0700`; an RAII
    /// guard removes the partially created root if any plugin fails to load
    /// before the registry owns it. After every file is sealed the root is
    /// tightened to `0500`.
    ///
    /// # Errors
    ///
    /// Returns the first [`PluginError`] encountered; loading is all-or-nothing
    /// so a tampered or escaping plugin never yields a partial registry.
    pub fn load_from_dir(plugin_dir: &Path, defs: &[PluginDefIr]) -> Result<Self, PluginError> {
        let canonical_dir =
            fs::canonicalize(plugin_dir).map_err(|err| PluginError::DirectoryUnreadable {
                dir: plugin_dir.to_path_buf(),
                detail: err.to_string(),
            })?;
        if !canonical_dir.is_dir() {
            return Err(PluginError::DirectoryUnreadable {
                dir: plugin_dir.to_path_buf(),
                detail: "path is not a directory".to_string(),
            });
        }
        let guard = SnapshotRootGuard::create("spawn-w4-plugin-snap")?;
        let snapshot_dir = guard.path().to_path_buf();
        let mut plugins = BTreeMap::new();
        for def in defs {
            let loaded = load_one(&canonical_dir, &snapshot_dir, def)?;
            plugins.insert(def.name.clone(), loaded);
        }
        // All snapshots are sealed: lock the root itself read-only. The guard
        // is released (disarmed) only after the registry owns the path; on
        // any earlier `?` the guard's Drop removes the partial root.
        lock_root_readonly(&snapshot_dir)?;
        let snapshot_dir = guard.release();
        Ok(Self {
            plugin_dir: canonical_dir,
            snapshot_dir,
            plugins,
        })
    }

    /// An empty registry for pipelines that declare no plugins.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            plugin_dir: PathBuf::from("."),
            // No snapshot root is created; Drop's remove_dir_all on an empty
            // path is a harmless no-op error.
            snapshot_dir: PathBuf::new(),
            plugins: BTreeMap::new(),
        }
    }

    /// The canonical plugin source directory.
    #[must_use]
    pub fn plugin_dir(&self) -> &Path {
        &self.plugin_dir
    }

    /// The private immutable snapshot root that execution/binds must use.
    #[must_use]
    pub fn snapshot_dir(&self) -> &Path {
        &self.snapshot_dir
    }

    /// Look up a loaded plugin by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&LoadedPlugin> {
        self.plugins.get(name)
    }
}

/// Process-wide sequence for unique snapshot root names.
static SNAPSHOT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Allocate a unique snapshot root under the system temp directory with an
/// atomic `mkdir` of mode `0700` (via [`fs::DirBuilder`], never
/// `create_dir_all` + later `chmod`). On `AlreadyExists` a fresh suffix is
/// retried with a new sequence component.
fn allocate_snapshot_root(prefix: &str) -> Result<PathBuf, PluginError> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = SNAPSHOT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let base =
        std::env::temp_dir().join(format!("{prefix}-{}-{}-{seq}", std::process::id(), nanos));
    for suffix in 0..32u32 {
        let root = if suffix == 0 {
            base.clone()
        } else {
            let name = match base.file_name() {
                Some(name) => name.to_string_lossy().into_owned(),
                None => "snap".to_string(),
            };
            base.with_file_name(format!("{name}-r{suffix}"))
        };
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&root) {
            Ok(()) => return Ok(root),
            // Unique-name collision: loop retries with the next suffix.
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => {
                return Err(PluginError::SnapshotWrite {
                    name: "<registry>".to_string(),
                    detail: format!("create snapshot root {}: {err}", root.display()),
                });
            }
        }
    }
    Err(PluginError::SnapshotWrite {
        name: "<registry>".to_string(),
        detail: "could not allocate a unique 0700 snapshot root after 32 retries".to_string(),
    })
}

/// RAII guard for a freshly allocated snapshot root: removes the directory
/// (and any partially sealed files) when loading fails before the owning
/// registry/vault takes the path via [`Self::release`].
struct SnapshotRootGuard {
    path: PathBuf,
    active: bool,
}

impl SnapshotRootGuard {
    fn create(prefix: &str) -> Result<Self, PluginError> {
        Ok(Self {
            path: allocate_snapshot_root(prefix)?,
            active: true,
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }

    /// Disarm the guard and transfer ownership of the root path to the
    /// registry/vault (whose own Drop performs locked-root cleanup).
    fn release(mut self) -> PathBuf {
        self.active = false;
        std::mem::take(&mut self.path)
    }
}

impl Drop for SnapshotRootGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Tighten a snapshot root directory to `0500` after all files are sealed.
fn lock_root_readonly(root: &Path) -> Result<(), PluginError> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(root, fs::Permissions::from_mode(0o500)).map_err(|err| {
        PluginError::SnapshotWrite {
            name: "<registry>".to_string(),
            detail: format!("chmod 0500 snapshot root {}: {err}", root.display()),
        }
    })
}

/// Restore owner write on a locked snapshot root immediately before removal.
fn restore_root_writable(root: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(root, fs::Permissions::from_mode(0o700));
}

/// Sanitize a plugin/scenario name for use as a snapshot file component.
fn sanitize_snapshot_component(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Parse a POSIX `#!/bin/sh` shebang with optional standard single-letter
/// shell option flags. Returns the validated flag tokens (possibly empty) for
/// a supported trampoline launch, or `None` when the bytes are not a
/// supported POSIX-sh script.
///
/// Round 4 Fix 9 accepted the POSIX sh single-letter flags `a` (allexport),
/// `C` (noclobber), `e` (errexit), `f` (noglob), `h` (hashall), `n`
/// (noexec), `u` (nounset), `v` (verbose), `x` (xtrace). Round 5 Fix 1
/// REMOVED `n` from the trampoline allowlist: forwarding `-n` to the outer
/// trampoline shell puts that shell in no-exec mode, so the dot-sourced
/// sealed scenario's body is parsed but never executed and the stage exits 0
/// — a false green that silently skips every test in the script. A
/// `#!/bin/sh -n` script now yields `None` and falls through to direct
/// sealed-snapshot execution, where the kernel honors the script's OWN `-n`
/// (`/bin/sh -n <snapshot>`): a syntax-valid script is a deliberate syntax
/// check (exit 0, body intentionally not run), while a syntax-invalid script
/// still exits `2` and fails the stage.
///
/// The accepted flags are `a C e f h u v x`. Flags may be combined in one
/// token (`-eux`, `-eu`) or supplied as separate tokens (`-e -u -x`); every
/// flag is forwarded verbatim to the trampoline's `/bin/sh` so e.g.
/// `#!/bin/sh -x` traces the sourced script while `$0` remains the logical
/// path.
pub fn parse_posix_sh_shebang(bytes: &[u8]) -> Option<Vec<String>> {
    let first_line = bytes.split(|b| *b == b'\n').next()?;
    let line = first_line.strip_suffix(b"\r").unwrap_or(first_line);
    let rest = line.strip_prefix(b"#!")?;
    let text = std::str::from_utf8(rest).ok()?;
    let mut tokens = text.split_whitespace();
    let interpreter = tokens.next()?;
    if interpreter != "/bin/sh" {
        return None;
    }
    let mut flags = Vec::new();
    for token in tokens {
        if !is_supported_posix_sh_flag_token(token) {
            return None;
        }
        flags.push(token.to_string());
    }
    Some(flags)
}

/// Whether a single shebang flag token is a `-`-prefixed run of supported
/// POSIX-sh option letters (combined flags allowed, e.g. `-eux`).
///
/// Round 5 Fix 1: `n` (noexec) is deliberately NOT accepted here. Forwarding
/// `-n` to the outer dot-trampoline shell would make it parse-but-not-execute
/// the sourced sealed script (false-green exit 0 with the scenario body
/// skipped); `-n` shebangs instead take the direct-snapshot path where the
/// kernel applies `-n` to the script itself and syntax errors still fail.
fn is_supported_posix_sh_flag_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'-' {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|b| matches!(b, b'a' | b'C' | b'e' | b'f' | b'h' | b'u' | b'v' | b'x'))
}

/// A source file opened once through a confined path with identity verified
/// against a fresh path stat.
struct ConfinedSource {
    /// Canonical source path.
    canonical: PathBuf,
    /// `fstat` metadata from the single open handle.
    metadata: fs::Metadata,
    /// All bytes read from that handle.
    bytes: Vec<u8>,
    /// SHA-256 of the read bytes.
    sha256: String,
}

/// Re-stat `canonical` after a full read and confirm the path still names a
/// regular file with the same `(dev, ino)` as the opened handle's `fstat`.
///
/// Round 5 Fix 4: the pre-open `symlink_metadata`-vs-`fstat` check closes
/// the swap-before-open window; this post-read check closes the
/// atomic-replacement-during-read window — a `rename(2)` over the canonical
/// path after the handle was opened leaves the read bytes tied to the old
/// inode while the path now names a different inode. Any stat error,
/// non-regular type, or identity mismatch returns `false` so callers fail
/// closed.
fn post_read_path_identity_matches(canonical: &Path, fd_meta: &fs::Metadata) -> bool {
    let Ok(post) = fs::symlink_metadata(canonical) else {
        return false;
    };
    if !post.file_type().is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if post.dev() != fd_meta.dev() || post.ino() != fd_meta.ino() {
            return false;
        }
    }
    true
}

/// Open `path` atomically without following a final symlink or blocking on a
/// special file, then `fstat` the returned descriptor and require a regular
/// file. On Unix this is
/// `openat(..., O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` + `fstat`:
/// `O_NOFOLLOW` rejects a symlink swapped in at `path`, `O_NONBLOCK` makes a
/// FIFO swapped in at `path` open immediately instead of waiting for a writer
/// (and `fstat` then rejects it as non-regular before any bytes are read), and
/// `O_CLOEXEC` keeps the descriptor from leaking to any child. All type,
/// identity, and content checks operate on this one opened descriptor, so
/// there is no `lstat`/blocking-open race in which one inode is inspected and
/// a different one is read or hashed.
fn open_regular_file_atomic(path: &Path) -> std::io::Result<(fs::File, fs::Metadata)> {
    #[cfg(unix)]
    let file = {
        use rustix::fs::{Mode, OFlags};
        let owned = rustix::fs::openat(
            rustix::fs::CWD,
            path,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(std::io::Error::from)?;
        fs::File::from(owned)
    };
    #[cfg(not(unix))]
    let file = fs::File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("not a regular file (file type {:?})", metadata.file_type()),
        ));
    }
    Ok((file, metadata))
}

/// Canonicalize `base/entrypoint`, verify containment inside `base`, lstat the
/// canonical path and require a regular file BEFORE opening (so a FIFO/socket/
/// device/directory can never block the open), open the file ONCE through the
/// atomic no-follow non-blocking helper, `fstat` the handle and verify
/// `(dev, ino)` matches the pre-open lstat, read all bytes from that handle,
/// hash them, re-verify the path identity after the read, and re-verify
/// canonical containment after the read.
fn open_confined_source(
    base: &Path,
    entrypoint: &str,
    name: &str,
) -> Result<ConfinedSource, PluginError> {
    let not_file = || PluginError::NotFile {
        name: name.to_string(),
        entrypoint: entrypoint.to_string(),
    };
    let joined = base.join(entrypoint);
    let canonical = fs::canonicalize(&joined).map_err(|_| not_file())?;
    if !canonical.starts_with(base) {
        return Err(PluginError::Escape {
            name: name.to_string(),
            entrypoint: entrypoint.to_string(),
            dir: base.to_path_buf(),
        });
    }
    // Round 4 Fix 3: lstat (no symlink follow) the canonical path BEFORE the
    // open and require a regular file. The atomic no-follow non-blocking open
    // below guarantees a FIFO swapped in after this lstat still returns
    // immediately and fails closed on the descriptor `fstat` instead of
    // hanging `File::open`.
    let lstat = fs::symlink_metadata(&canonical).map_err(|_| not_file())?;
    if !lstat.file_type().is_file() {
        return Err(not_file());
    }
    let (file, metadata) = open_regular_file_atomic(&canonical).map_err(|_| not_file())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.dev() != lstat.dev() || metadata.ino() != lstat.ino() {
            return Err(PluginError::SourceIdentity {
                name: name.to_string(),
                entrypoint: entrypoint.to_string(),
                detail: "opened handle (dev,ino) does not match the pre-open lstat; \
                         possible swap during confinement"
                    .to_string(),
            });
        }
    }
    let mut bytes = Vec::new();
    let mut handle = &file;
    handle
        .read_to_end(&mut bytes)
        .map_err(|err| PluginError::DirectoryUnreadable {
            dir: canonical.clone(),
            detail: err.to_string(),
        })?;
    let sha256 = sha256_hex(&bytes);

    // Round 5 Fix 4: re-stat the canonical path AFTER the full read and
    // require the same regular-file `(dev, ino)` as the verified open
    // handle, so an atomic replacement during the read fails closed instead
    // of being sealed/hashed as the verified source.
    if !post_read_path_identity_matches(&canonical, &metadata) {
        return Err(PluginError::SourceIdentity {
            name: name.to_string(),
            entrypoint: entrypoint.to_string(),
            detail: "post-read path identity changed: the canonical path no longer \
                     names the opened regular file (dev,ino mismatch or a special \
                     file); possible atomic replacement during read"
                .to_string(),
        });
    }

    // Re-verify canonical containment after reading so a path swap/rename
    // cannot leave the confinement boundary unchecked (the bytes themselves
    // came from the verified single handle).
    let re_canonical = fs::canonicalize(&canonical).map_err(|_| not_file())?;
    if !re_canonical.starts_with(base) {
        return Err(PluginError::Escape {
            name: name.to_string(),
            entrypoint: entrypoint.to_string(),
            dir: base.to_path_buf(),
        });
    }

    Ok(ConfinedSource {
        canonical,
        metadata,
        bytes,
        sha256,
    })
}

/// Stream-hash a reader to lowercase SHA-256 hex.
pub fn sha256_reader<R: Read>(reader: &mut R) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(crate::cache::encode_hex(&hasher.finalize()))
}

/// Hash a file through the same confined, lstat-first, identity-checked open
/// discipline as [`open_confined_source`], but return only the hex digest.
/// Used by the DAG cache-input expansion so cache hashing can never open a
/// FIFO/special file or follow a path outside the workspace root.
///
/// `root` must be the canonical workspace root and `rel` a workspace-relative
/// component string produced by the lstat-first walk.
pub fn sha256_confined_rel(root: &Path, rel: &str) -> Result<String, String> {
    let full = root.join(rel);
    let canonical = fs::canonicalize(&full)
        .map_err(|err| format!("canonicalize cache input `{rel}`: {err}"))?;
    if !canonical.starts_with(root) {
        return Err(format!(
            "cache input `{rel}` resolves outside the workspace root"
        ));
    }
    let lstat = fs::symlink_metadata(&canonical)
        .map_err(|err| format!("lstat cache input `{rel}`: {err}"))?;
    if !lstat.file_type().is_file() {
        return Err(format!("cache input `{rel}` is not a regular file"));
    }
    let (file, metadata) = open_regular_file_atomic(&canonical)
        .map_err(|err| format!("open cache input `{rel}`: {err}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.dev() != lstat.dev() || metadata.ino() != lstat.ino() {
            return Err(format!(
                "cache input `{rel}` identity changed between lstat and open"
            ));
        }
    }
    let mut handle = &file;
    let digest =
        sha256_reader(&mut handle).map_err(|err| format!("hash cache input `{rel}`: {err}"))?;
    // Round 5 Fix 4: post-read `(dev, ino)` re-check against the open
    // handle's fstat so an atomic replacement while hashing cannot feed the
    // cache key bytes from a swapped-in inode.
    if !post_read_path_identity_matches(&canonical, &metadata) {
        return Err(format!(
            "cache input `{rel}` identity changed after read (dev,ino mismatch \
             or non-regular path); possible atomic replacement during hash"
        ));
    }
    Ok(digest)
}

/// Outcome of an exclusive `create_new` snapshot seal attempt.
enum ExclusiveSeal {
    /// This caller created and locked the snapshot.
    Created((PathBuf, u64, u64)),
    /// Another caller won the `create_new` race; the caller should verify
    /// and reuse the existing sealed snapshot.
    AlreadyExists,
}

/// Attempt to write sealed bytes exclusively (`create_new`, initial mode
/// `0600`) inside the `0700` snapshot root, then `fchmod` the open handle to
/// the locked mode (`0o500` executable / `0o400` read-only script).
fn try_seal_file_exclusive(
    dir: &Path,
    file_name: &str,
    bytes: &[u8],
    locked_mode: u32,
) -> Result<ExclusiveSeal, PluginError> {
    let dst = dir.join(file_name);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = match options.open(&dst) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            return Ok(ExclusiveSeal::AlreadyExists);
        }
        Err(err) => {
            return Err(PluginError::SnapshotWrite {
                name: file_name.to_string(),
                detail: format!("exclusive create sealed snapshot {}: {err}", dst.display()),
            });
        }
    };
    file.write_all(bytes)
        .map_err(|err| PluginError::SnapshotWrite {
            name: file_name.to_string(),
            detail: format!("write sealed snapshot {}: {err}", dst.display()),
        })?;
    file.set_permissions(fs::Permissions::from_mode(locked_mode))
        .map_err(|err| PluginError::SnapshotWrite {
            name: file_name.to_string(),
            detail: format!(
                "fchmod {locked_mode:o} sealed snapshot {}: {err}",
                dst.display()
            ),
        })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let sealed_meta = file.metadata().map_err(|err| PluginError::SnapshotWrite {
            name: file_name.to_string(),
            detail: format!("fstat sealed snapshot {}: {err}", dst.display()),
        })?;
        Ok(ExclusiveSeal::Created((
            dst,
            sealed_meta.dev(),
            sealed_meta.ino(),
        )))
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        Ok(ExclusiveSeal::Created((dst, 0, 0)))
    }
}

/// Write sealed bytes exclusively, returning an error if the snapshot already
/// exists (plugin registry path).
fn seal_file_exclusive(
    dir: &Path,
    file_name: &str,
    bytes: &[u8],
    locked_mode: u32,
) -> Result<(PathBuf, u64, u64), PluginError> {
    match try_seal_file_exclusive(dir, file_name, bytes, locked_mode)? {
        ExclusiveSeal::Created(result) => Ok(result),
        ExclusiveSeal::AlreadyExists => Err(PluginError::SnapshotWrite {
            name: file_name.to_string(),
            detail: format!(
                "exclusive create sealed snapshot {}: file already exists",
                dir.join(file_name).display()
            ),
        }),
    }
}

/// Verify and reuse a sealed snapshot created concurrently by another caller
/// after an `AlreadyExists` race. Waits briefly for a winner that has created
/// the file but not yet finished writing/chmod'ing it, then confirms the
/// bytes, locked mode, and `(dev, ino)` identity before returning them.
fn reuse_racing_sealed_snapshot(
    dir: &Path,
    file_name: &str,
    expected_bytes: &[u8],
    locked_mode: u32,
) -> Result<(PathBuf, u64, u64), PluginError> {
    let dst = dir.join(file_name);
    for _ in 0..200u32 {
        match verify_existing_sealed_snapshot(&dst, expected_bytes, locked_mode)? {
            Some(ready) => return Ok(ready),
            None => std::thread::sleep(Duration::from_millis(2)),
        }
    }
    Err(PluginError::SnapshotWrite {
        name: file_name.to_string(),
        detail: format!(
            "existing sealed snapshot {} did not become complete within the retry window",
            dst.display()
        ),
    })
}

/// Inspect an existing sealed snapshot. Returns `Ok(None)` while another
/// writer is still populating it, `Ok(Some(...))` once it matches the
/// expected bytes/mode, and an error for any non-regular path or content
/// mismatch (fail closed).
fn verify_existing_sealed_snapshot(
    path: &Path,
    expected_bytes: &[u8],
    locked_mode: u32,
) -> Result<Option<(PathBuf, u64, u64)>, PluginError> {
    let name = path.display().to_string();
    let (mut file, meta) = match open_regular_file_atomic(path) {
        Ok(opened) => opened,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(PluginError::SnapshotWrite {
                name: name.clone(),
                detail: format!(
                    "open existing sealed snapshot with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC: {err}"
                ),
            });
        }
    };
    let expected_len = expected_bytes.len() as u64;
    if meta.len() < expected_len {
        // Winner is still writing (or a truncated file); retry briefly.
        return Ok(None);
    }
    if meta.len() > expected_len {
        return Err(PluginError::SnapshotWrite {
            name: name.clone(),
            detail: format!(
                "existing sealed snapshot length {} does not match expected {expected_len}",
                meta.len()
            ),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o777 != locked_mode {
            // Winner may not have fchmod'ed yet.
            return Ok(None);
        }
    }
    let mut bytes = Vec::with_capacity(expected_bytes.len());
    (&mut file)
        .take(expected_len + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| PluginError::SnapshotWrite {
            name: name.clone(),
            detail: format!("read existing sealed snapshot: {err}"),
        })?;
    if bytes != expected_bytes {
        return Err(PluginError::SnapshotWrite {
            name: name.clone(),
            detail: "existing sealed snapshot content does not match expected bytes".to_string(),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(Some((path.to_path_buf(), meta.dev(), meta.ino())))
    }
    #[cfg(not(unix))]
    {
        Ok(Some((path.to_path_buf(), 0, 0)))
    }
}

/// Reopen a sealed snapshot right before a launch and verify its
/// `(dev, ino)` identity and SHA-256 against the sealed digest.
///
/// Audit 179 P1-5: the open is atomic and never blocks on a swapped special
/// file. On Unix the path is opened with
/// `openat(..., O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` and the
/// returned descriptor is `fstat`ed before hashing:
///
/// * `O_NOFOLLOW` rejects a symlink swapped in at the sealed path;
/// * `O_NONBLOCK` means a FIFO swapped in at the sealed path opens immediately
///   instead of waiting for a writer (which would hang the stage far beyond
///   its timeout), and the descriptor `fstat` then rejects it as non-regular
///   before any bytes are read;
/// * `O_CLOEXEC` keeps the verification descriptor from leaking to any child.
///
/// The type check, `(dev, ino)` identity check, and streamed SHA-256 all
/// operate on that one opened descriptor, so there is no `lstat`/`open` race
/// in which one inode is inspected and a different one is hashed.
///
/// Pre-spawn verification stays strictly bound to the verified sealed
/// `(dev, ino)` identity: direct launches pass the snapshot path to `sh`/the
/// kernel and bwrap binds source paths by name, and the direct-launch fd-guard
/// trampoline closes inherited non-stdio descriptors above 2, so the verified
/// descriptor cannot be kept open across spawn without weakening those
/// invariants. The executor re-runs this verification immediately before
/// `spawn` (and again after direct execution).
///
/// # Errors
///
/// Returns [`PluginError::SnapshotVerify`] when the file cannot be reopened,
/// its type/identity changed, or its bytes no longer match the sealed digest.
pub fn verify_sealed_ref(reference: &SealedRef) -> Result<(), PluginError> {
    let display = reference.path.display().to_string();
    let (file, metadata) =
        open_regular_file_atomic(&reference.path).map_err(|err| PluginError::SnapshotVerify {
            name: display.clone(),
            detail: format!("open sealed snapshot with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC: {err}"),
        })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.dev() != reference.dev || metadata.ino() != reference.ino {
            return Err(PluginError::SnapshotVerify {
                name: display.clone(),
                detail: format!(
                    "identity mismatch: sealed (dev={},ino={}) now (dev={},ino={}); \
                     snapshot was replaced or modified",
                    reference.dev,
                    reference.ino,
                    metadata.dev(),
                    metadata.ino()
                ),
            });
        }
    }
    let mut handle = &file;
    let actual = sha256_reader(&mut handle).map_err(|err| PluginError::SnapshotVerify {
        name: reference.path.display().to_string(),
        detail: format!("hash sealed snapshot: {err}"),
    })?;
    if actual != reference.sha256 {
        return Err(PluginError::SnapshotVerify {
            name: reference.path.display().to_string(),
            detail: format!(
                "sha256 mismatch: sealed {} but reopened bytes hash {actual}; \
                 same-UID tampering detected",
                reference.sha256
            ),
        });
    }
    Ok(())
}

/// Load and verify a single plugin declaration against the canonical source
/// dir, then seal an immutable copy inside `snapshot_dir`.
#[allow(clippy::too_many_lines)] // one ordered load/seal arm per plugin kind
fn load_one(
    plugin_dir: &Path,
    snapshot_dir: &Path,
    def: &PluginDefIr,
) -> Result<LoadedPlugin, PluginError> {
    match def.kind {
        PluginKind::HttpJudge => {
            // Shared IR-layer validator; the registry re-checks so library
            // callers that bypass `parse_pipeline_ir` are still defended.
            validate_http_judge_url(&def.entrypoint).map_err(|reason| {
                PluginError::HttpEndpoint {
                    name: def.name.clone(),
                    endpoint: def.entrypoint.clone(),
                    reason,
                }
            })?;
            if def.sha256.is_some() {
                // A SHA pin for a remote endpoint cannot be verified from the
                // local directory; fail closed rather than silently ignoring.
                return Err(PluginError::HttpEndpoint {
                    name: def.name.clone(),
                    endpoint: def.entrypoint.clone(),
                    reason: "http_judge plugins cannot carry a local sha256 pin".to_string(),
                });
            }
            Ok(LoadedPlugin {
                def: def.clone(),
                name: def.name.clone(),
                kind: def.kind,
                path: None,
                sha256: None,
                dev: 0,
                ino: 0,
                sh_flags: None,
            })
        }
        PluginKind::Executable | PluginKind::GateSpec => {
            // Confined single-handle open with handle-vs-path identity check.
            let source = open_confined_source(plugin_dir, &def.entrypoint, &def.name)?;
            let source_mode = source.metadata.permissions().mode();
            if def.kind == PluginKind::Executable && source_mode & 0o111 == 0 {
                return Err(PluginError::NotExecutable {
                    name: def.name.clone(),
                    entrypoint: def.entrypoint.clone(),
                });
            }
            let actual_sha = source.sha256.clone();
            if let Some(pinned) = &def.sha256 {
                let expected = pinned.to_ascii_lowercase();
                if expected != actual_sha {
                    return Err(PluginError::ShaMismatch {
                        name: def.name.clone(),
                        entrypoint: def.entrypoint.clone(),
                        expected,
                        actual: actual_sha,
                    });
                }
            }

            // Seal the verified bytes exclusively with the locked mode:
            // 0500 for executables (owner r-x), 0400 for gate_spec scripts
            // (owner r--, interpreted by `sh` via the dot trampoline).
            let sealed_mode = if def.kind == PluginKind::Executable {
                0o500u32
            } else {
                0o400
            };
            let snapshot_file_name = format!(
                "plugin-{}-{}",
                sanitize_snapshot_component(&def.name),
                &actual_sha[..16]
            );
            let (snapshot_path, snap_dev, snap_ino) = seal_file_exclusive(
                snapshot_dir,
                &snapshot_file_name,
                &source.bytes,
                sealed_mode,
            )?;
            let sh_flags = parse_posix_sh_shebang(&source.bytes);

            Ok(LoadedPlugin {
                def: def.clone(),
                name: def.name.clone(),
                kind: def.kind,
                path: Some(snapshot_path),
                sha256: Some(actual_sha),
                dev: snap_dev,
                ino: snap_ino,
                sh_flags,
            })
        }
    }
}

/// Compute the lowercase hex SHA-256 of a byte slice.
pub use crate::cache::sha256_hex;

/// Stream a file through SHA-256 and return the lowercase hex digest.
///
/// # Errors
///
/// Propagates filesystem read errors.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    sha256_reader(&mut file)
}

/// Validate an `http_judge` endpoint at the registry boundary.
///
/// The authoritative strict rules live in [`super::ir::validate_http_judge_url`]
/// and run during IR parsing (so `pipeline-plan` and `pipeline-run` share the
/// exact boundary). This wrapper preserves the registry-layer
/// [`PluginError::HttpEndpoint`] shape for library callers and the CLI exit
/// mapping.
///
/// # Errors
///
/// Returns a [`PluginError::HttpEndpoint`] with the human-readable reason.
pub fn validate_http_judge_endpoint(name: &str, endpoint: &str) -> Result<(), PluginError> {
    validate_http_judge_url(endpoint).map_err(|reason| PluginError::HttpEndpoint {
        name: name.to_string(),
        endpoint: endpoint.to_string(),
        reason,
    })
}

/// One stage attempt execution request.
#[derive(Debug, Clone)]
pub struct StageExecRequest {
    /// Fully resolved argv for the selected launch mode (the DAG builds the
    /// direct vs sandbox argv from the resolved launch descriptor).
    pub argv: Vec<String>,
    /// Per-stage working directory (created by the scheduler).
    pub work_dir: PathBuf,
    /// Explicit environment overrides (stage `env` plus attempt markers).
    pub env: BTreeMap<String, String>,
    /// Timeout in seconds (positive).
    pub timeout_s: u64,
    /// Required sandbox level.
    pub sandbox: SandboxLevel,
    /// Extra read-only binds required inside the sandbox (sealed snapshot
    /// files mapped over logical paths, plus any directory binds).
    pub ro_binds: Vec<RoBind>,
    /// When `Some`, the direct executor reopens this sealed snapshot and
    /// verifies `(dev, ino)` + SHA-256 immediately before spawning.
    pub pre_spawn_verify: Option<SealedRef>,
}

/// Captured result of one stage attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StageExecResult {
    /// Process exit code; `124`-style sentinel is not used for timeouts —
    /// [`Self::timed_out`] carries that signal and `exit_code` is `137`
    /// after the timeout kill.
    pub exit_code: i32,
    /// Bounded stdout (lossy UTF-8).
    pub stdout: String,
    /// Bounded stderr (lossy UTF-8).
    pub stderr: String,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Whether the timeout fired (or the bounded drain stalled after the
    /// process-group kill) and the attempt must be classed CannotJudge.
    pub timed_out: bool,
    /// Whether either stream exceeded the capture cap and was truncated.
    pub truncated: bool,
    /// Executor-detected host/wrapper fault (sandbox startup diagnostic or
    /// pipe-drain stall with surviving descendants). Set independently of
    /// the guest exit code so the policy chain classifies the attempt as
    /// [`super::policy::StageVerdict::CannotJudge`] before combinators.
    pub host_fault: bool,
}

/// Executor setup/host faults (distinct from a non-zero stage exit).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StageExecError {
    /// Spawning the direct child failed.
    #[error("failed to spawn stage process: {0}")]
    Spawn(String),
    /// The sandbox profile could not be planned/compiled.
    #[error("sandbox plan failed: {0}")]
    SandboxPlan(String),
    /// The sandboxed launch could not be spawned.
    #[error("sandbox launch failed: {0}")]
    SandboxLaunch(String),
    /// The sealed snapshot failed pre-launch integrity verification.
    #[error("snapshot integrity fault: {0}")]
    Integrity(String),
    /// The action kind cannot be executed by this runtime.
    #[error("{0}")]
    Unsupported(String),
}

/// Seam for executing stage attempts. Implementations must be `Send + Sync`
/// so the DAG scheduler can run parallel waves on scoped threads.
pub trait StageExecutor: Send + Sync {
    /// Execute one attempt and capture its bounded output.
    ///
    /// A non-zero exit is an [`Ok`] result with the exit code; only
    /// setup/host failures return [`Err`].
    fn execute(&self, request: &StageExecRequest) -> Result<StageExecResult, StageExecError>;
}

/// Resolve a bare program name against `PATH` (and the fixed system
/// fallbacks) to an absolute path. Already-absolute names are returned
/// unchanged when they exist; otherwise the original name is returned so the
/// OS can produce the natural spawn error.
#[must_use]
pub fn resolve_program(program: &str, path_env: Option<&str>) -> String {
    let candidate = Path::new(program);
    if candidate.is_absolute() {
        return program.to_string();
    }
    let search = path_env.unwrap_or("");
    let mut dirs: Vec<&str> = search.split(':').filter(|d| !d.is_empty()).collect();
    for fallback in ["/usr/local/bin", "/usr/bin", "/bin"] {
        if !dirs.contains(&fallback) {
            dirs.push(fallback);
        }
    }
    for dir in dirs {
        let joined = Path::new(dir).join(program);
        if joined.is_file() {
            return joined.display().to_string();
        }
    }
    program.to_string()
}

/// Default subprocess executor: direct confined `Command` for
/// `sandbox: none`, `spawn-sandbox` bwrap profiles otherwise.
#[derive(Debug, Clone)]
pub struct SubprocessStageExecutor {
    /// bwrap program path (absolute preferred; `"bwrap"` uses PATH).
    pub bwrap_program: PathBuf,
    /// Per-stream capture cap in bytes.
    pub capture_limit_bytes: usize,
    /// Operator home used for sandbox path validation/shielding.
    pub host_home: PathBuf,
}

impl Default for SubprocessStageExecutor {
    fn default() -> Self {
        Self {
            bwrap_program: PathBuf::from("bwrap"),
            capture_limit_bytes: DEFAULT_CAPTURE_LIMIT_BYTES,
            host_home: PathBuf::from("/home/tiger"),
        }
    }
}

impl SubprocessStageExecutor {
    /// Construct with an explicit bwrap path and host home.
    #[must_use]
    pub fn new(bwrap_program: PathBuf, host_home: PathBuf) -> Self {
        Self {
            bwrap_program,
            capture_limit_bytes: DEFAULT_CAPTURE_LIMIT_BYTES,
            host_home,
        }
    }

    /// Run a child with piped bounded drains and a wall-clock timeout.
    ///
    /// On timeout the child's ENTIRE process group is killed with
    /// `rustix::process::kill_process_group` (`kill(-pgid, SIGKILL)`; the
    /// direct executor spawns with `process_group(0)`, so the child is a
    /// group leader and descendants that inherited the group — e.g. a
    /// backgrounded `sleep` grandchild — are reaped too), with `Child::kill`
    /// as fallback. Pipe-drain joins are bounded so a descendant that still
    /// holds a pipe fd can never block the wait past the drain grace; such a
    /// drain timeout marks the result `truncated`.
    #[allow(clippy::too_many_lines)]
    fn capture_child(
        &self,
        mut child: Child,
        timeout: Duration,
    ) -> Result<StageExecResult, StageExecError> {
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let stdout_buf = Arc::new(Mutex::new(Vec::new()));
        let stderr_buf = Arc::new(Mutex::new(Vec::new()));
        let out_drain = spawn_capped_drain(
            stdout_pipe,
            Arc::clone(&stdout_buf),
            self.capture_limit_bytes,
        );
        let err_drain = spawn_capped_drain(
            stderr_pipe,
            Arc::clone(&stderr_buf),
            self.capture_limit_bytes,
        );

        let started = Instant::now();
        let mut wait_timed_out = false;
        // GT-7: never signal `child.id()` / its process group AFTER the leader
        // has been reaped — the kernel may have recycled the PID, so a stale
        // `kill(-pgid, SIGKILL)` could hit an unrelated host process group.
        // On Unix we poll exit with `waitid(..., WNOWAIT)`, which observes the
        // leader's exit while leaving it a zombie: its PID (and therefore the
        // process-group id) stays allocated and safe to signal until we reap
        // it with `Child::wait()` AFTER the group cleanup.
        #[cfg(unix)]
        let mut exit_status: Option<std::process::ExitStatus> = loop {
            match poll_child_exited_without_reaping(&child) {
                Ok(true) => break None,
                Ok(false) => {
                    if started.elapsed() >= timeout {
                        wait_timed_out = true;
                        // Leader is still unreaped: kill the whole group first.
                        kill_child_process_group(&mut child);
                        let status = child.wait().ok();
                        break status;
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                Err(err) => {
                    kill_child_process_group(&mut child);
                    let _ = child.wait();
                    return Err(StageExecError::Spawn(format!("wait failed: {err}")));
                }
            }
        };
        #[cfg(not(unix))]
        let exit_status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => {
                    if started.elapsed() >= timeout {
                        wait_timed_out = true;
                        let _ = child.kill();
                        let status = child.wait().ok();
                        break status;
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                Err(err) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(StageExecError::Spawn(format!("wait failed: {err}")));
                }
            }
        };

        // P1-9: whenever the leader has exited (even exit 0) the group is
        // signalled KILL so surviving descendants that inherited the process
        // group and the pipe fds (e.g. a backgrounded grandchild) are reaped
        // before drain finalize. The timeout path already killed the group.
        // Before signalling, wait briefly only while inherited pipes are
        // still open: stages with no lingering pipe holder finish immediately,
        // while a just-spawned `setsid` descendant gets bounded time to leave
        // the process group so this cleanup cannot race its detach and mask a
        // genuine drain stall (CannotJudge).
        if !wait_timed_out {
            let drains_finished =
                |out: &JoinHandle<Result<(), String>>, err: &JoinHandle<Result<(), String>>| {
                    out.is_finished() && err.is_finished()
                };
            let settle_deadline = Instant::now() + LEADER_EXIT_SETTLE_GRACE;
            while !drains_finished(&out_drain, &err_drain) && Instant::now() < settle_deadline {
                thread::sleep(Duration::from_millis(1));
            }
            #[cfg(unix)]
            {
                // Leader is still an unreaped zombie here, so its PID/pgid
                // cannot have been recycled: safe to signal the group, then
                // reap the leader exactly once.
                kill_child_process_group(&mut child);
                exit_status = Some(
                    child
                        .wait()
                        .map_err(|err| StageExecError::Spawn(format!("wait failed: {err}")))?,
                );
            }
        }
        // On non-Unix the leader was already reaped by `try_wait`; do not
        // signal its (possibly recycled) PID/pgid again.

        // Bound the drain joins: reader threads end on pipe EOF, which the
        // process-group kill normally guarantees. If a pipe stays open
        // (a descendant escaped the group via setsid, or an external
        // descendant), detach the readers after the grace and flag a drain
        // stall: the stage cannot be judged from complete evidence.
        let drain_deadline = Instant::now() + DRAIN_JOIN_GRACE;
        let out_join = join_drain_bounded(out_drain, drain_deadline);
        let err_join = join_drain_bounded(err_drain, drain_deadline);
        let stdout_bytes = lock_buffer(&stdout_buf);
        let stderr_bytes = lock_buffer(&stderr_buf);
        let drain_stalled =
            matches!(out_join, DrainJoin::TimedOut) || matches!(err_join, DrainJoin::TimedOut);
        // Round 4 Fix 8: a reader `read()` error or a reader panic means the
        // captured stream is incomplete/untrustworthy; aggregate the messages
        // and force a host fault (CannotJudge) instead of accepting exit 0
        // with a broken capture.
        let mut drain_errors: Vec<String> = Vec::new();
        for (stream, join) in [("stdout", &out_join), ("stderr", &err_join)] {
            if let DrainJoin::Finished(Err(message)) = join {
                drain_errors.push(format!("{stream} {message}"));
            }
        }
        let drain_fault = !drain_errors.is_empty();
        let truncated = stdout_bytes.len() >= self.capture_limit_bytes
            || stderr_bytes.len() >= self.capture_limit_bytes
            || drain_stalled;
        // A pipe-holding descendant that survived the group kill past the
        // drain deadline forces the host-fault/CannotJudge class even when
        // the leader itself exited 0; so does a propagated pipe read/panic.
        let host_fault = drain_stalled || drain_fault;
        let timed_out = wait_timed_out || drain_stalled;
        let exit_code = match exit_status {
            Some(status) => status.code().unwrap_or_else(|| {
                #[cfg(unix)]
                {
                    use std::os::unix::process::ExitStatusExt;
                    status.signal().map_or(1, |sig| 128 + sig)
                }
                #[cfg(not(unix))]
                {
                    1
                }
            }),
            None => 137,
        };
        let mut stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
        if drain_fault {
            let _ = write!(
                stderr,
                "\n[spawn-gate] pipe capture fault: {}\n",
                drain_errors.join("; ")
            );
        }
        Ok(StageExecResult {
            exit_code: if wait_timed_out { 137 } else { exit_code },
            stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            stderr,
            duration_ms: started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
            timed_out,
            truncated,
            host_fault,
        })
    }

    fn run_direct(&self, request: &StageExecRequest) -> Result<StageExecResult, StageExecError> {
        // P1-3: immediately before launch, reopen the sealed snapshot and
        // verify identity + SHA-256 against the sealed digest so a same-UID
        // workload cannot modify a snapshot between stages/attempts.
        if let Some(reference) = &request.pre_spawn_verify {
            verify_sealed_ref(reference)
                .map_err(|err| StageExecError::Integrity(err.to_string()))?;
        }
        // GT-6: scrub inherited operator environment. Only a minimal
        // non-secret allowlist (PATH/HOME/TMPDIR/LC_ALL) is forwarded, then
        // the stage's explicit request.env overrides/attempt markers win.
        // Audit 86 P2-5: route the direct child through the trusted fd-guard
        // trampoline so inherited non-stdio FDs > 2 are closed before exec.
        let mut env_map: BTreeMap<String, OsString> = BTreeMap::new();
        let path_value = std::env::var_os("PATH")
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| OsString::from("/usr/local/bin:/usr/bin:/bin"));
        env_map.insert("PATH".to_string(), path_value);
        let home = std::env::var_os("HOME")
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| request.work_dir.clone().into_os_string());
        env_map.insert("HOME".to_string(), home);
        let tmpdir = std::env::var_os("TMPDIR")
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| std::env::temp_dir().into_os_string());
        env_map.insert("TMPDIR".to_string(), tmpdir);
        let lc_all = std::env::var_os("LC_ALL")
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| OsString::from("C"));
        env_map.insert("LC_ALL".to_string(), lc_all);
        for (key, value) in &request.env {
            env_map.insert(key.clone(), OsString::from(value));
        }
        let argv_tail: Vec<OsString> = request.argv[1..].iter().map(OsString::from).collect();
        let guarded = spawn_sandbox::build_fd_guarded_command(
            Path::new(&request.argv[0]),
            &argv_tail,
            &env_map,
        )
        .map_err(|err| StageExecError::Spawn(err.to_string()))?;
        let trampoline_token = guarded.trampoline_token().map(str::to_owned);
        let mut command = guarded.into_command();
        command.current_dir(&request.work_dir);
        command.stdin(Stdio::null());
        command.stdout(Stdio::piped());
        command.stderr(Stdio::piped());
        // Put the child in its own process group (pgid == child pid) so a
        // timeout or leader-exit cleanup can kill the whole descendant tree
        // with one kill(-pgid, SIGKILL); the safe std API requires no unsafe.
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        // Audit 167 P2-6: re-verify sealed snapshot immediately before spawn
        // to tighten the TOCTOU window after fd-guard trampoline preparation.
        if let Some(reference) = &request.pre_spawn_verify {
            verify_sealed_ref(reference)
                .map_err(|err| StageExecError::Integrity(err.to_string()))?;
        }
        let child = command
            .spawn()
            .map_err(|err| StageExecError::Spawn(err.to_string()))?;
        let mut result =
            self.capture_child(child, Duration::from_secs(request.timeout_s.max(1)))?;
        // Audit 101 P1-10 + Audit 116 P1-7/P2-4: an fd-guard trampoline
        // exec/FD failure exits 127/126 with a token-authenticated sentinel.
        // Map it to a host Spawn error ONLY when the trampoline was actually
        // used, the token matches, and the exit code pairs with the sentinel;
        // unmatched guest stderr is never stripped or reclassified.
        if let Some(token) = trampoline_token.as_deref()
            && (result.exit_code == 127 || result.exit_code == 126)
        {
            let (stripped_stderr, failure) =
                parse_and_strip_trampoline_sentinel(&result.stderr, token, result.exit_code);
            if let Some(failure) = failure {
                result.stderr = stripped_stderr;
                let message = match failure {
                    TrampolineFailure::ExecErrno(errno) => format!(
                        "fd-guard trampoline failed to exec stage program (errno {errno}): {}",
                        result.stderr.trim()
                    ),
                    TrampolineFailure::FdPrepare => format!(
                        "fd-guard trampoline failed to prepare descriptors: {}",
                        result.stderr.trim()
                    ),
                };
                return Err(StageExecError::Spawn(message));
            }
        }
        // Round 4 Fix 4: in direct (`sandbox: none`) mode there is no bind
        // protecting the snapshot inode, so re-verify `(dev,ino)` + SHA-256
        // AFTER execution too. If the sealed artifact was altered during the
        // run, the captured result is not trustworthy: mark a host fault so
        // the attempt is classed CannotJudge (fail closed).
        if let Some(reference) = &request.pre_spawn_verify
            && let Err(err) = verify_sealed_ref(reference)
        {
            result.host_fault = true;
            let _ = write!(
                result.stderr,
                "\n[spawn-gate] post-execution sealed snapshot re-verification failed: {err}\n"
            );
        }
        Ok(result)
    }

    fn run_sandboxed(&self, request: &StageExecRequest) -> Result<StageExecResult, StageExecError> {
        // Round 4 Fix 4: re-verify the sealed snapshot `(dev,ino)` + SHA-256
        // immediately before the sandbox launch in BOTH modes (the DAG now
        // passes `pre_spawn_verify` for sandbox stages too).
        if let Some(reference) = &request.pre_spawn_verify {
            verify_sealed_ref(reference)
                .map_err(|err| StageExecError::Integrity(err.to_string()))?;
        }
        // GT-12: inject a host-controlled pre-exec start marker before the
        // guest command runs. Wrapper startup failure is then detected from
        // the marker's absence (a host-side fact), never from guest stderr
        // text that the candidate could forge.
        let stage_start_token = generate_stage_start_token();
        let trusted_target = request
            .argv
            .first()
            .is_some_and(|argv0| stage_target_is_host_trusted(argv0, &request.work_dir));
        let wrapped_argv =
            prepend_stage_start_shim_with_trust(&request.argv, &stage_start_token, trusted_target);
        // The scenario profile supplies the FHS read-only binds, runtime
        // shields, home shield, and the work-tree read/write bind. We use the
        // per-stage work directory as the profile tree and append the sealed
        // snapshot file binds (mapped over the logical script paths)
        // afterwards.
        let mut profile = SandboxProfile::gate_scenario(
            &request.work_dir,
            &self.host_home,
            &[],
            None,
            None,
            wrapped_argv,
        )
        .map_err(|err| StageExecError::SandboxPlan(err.to_string()))?;

        // Deterministic PATH inside the cleared sandbox so absolute shebang
        // scripts that call bare tools still resolve against the FHS binds.
        profile.env.vars.insert(
            "PATH".to_string(),
            std::ffi::OsString::from("/usr/local/bin:/usr/bin:/bin"),
        );
        for (key, value) in &request.env {
            profile
                .env
                .vars
                .insert(key.clone(), std::ffi::OsString::from(value.clone()));
        }
        // Round 4 Fix 4: every required read-only bind must have an absolute,
        // existing source. A missing/relative bind must be a hard launch
        // error (host_fault/CannotJudge) — NEVER silently skipped, which could
        // leave the mutable workspace script exposed at the logical path and
        // let the guest run un-sealed bytes.
        for bind in &request.ro_binds {
            if !bind.src.is_absolute() {
                return Err(StageExecError::SandboxLaunch(format!(
                    "read-only bind source `{}` must be an absolute path",
                    bind.src.display()
                )));
            }
            if !bind.src.exists() {
                return Err(StageExecError::SandboxLaunch(format!(
                    "required read-only bind source `{}` does not exist; refusing to launch \
                     with an incomplete bind set",
                    bind.src.display()
                )));
            }
            profile.mounts.push(MountSpec::RoBind {
                src: bind.src.clone(),
                dst: bind.dst.clone(),
            });
        }

        let backend = BwrapBackend {
            bwrap_program: self.bwrap_program.clone(),
            systemd_run_program: PathBuf::from("systemd-run"),
            systemd_scope: false,
            systemd_user_env: BTreeMap::new(),
            keyctl_program: None,
        };
        let plan = backend
            .plan(&profile)
            .map_err(|err| StageExecError::SandboxPlan(err.to_string()))?;
        // Audit 86 P2-5: prepare_launch routes the bwrap leader through the
        // trusted Perl/Python fd-guard trampoline (closing inherited non-stdio
        // FDs > 2 before bwrap exec) while still applying pin verification and
        // cleaned env. Apply stdio and process_group(0) to the prepared
        // command before spawning (P1-9).
        let mut prepared = plan
            .prepare_launch()
            .map_err(|err| StageExecError::SandboxPlan(err.to_string()))?;
        let command = prepared.command_mut();
        command.stdin(Stdio::null());
        command.stdout(Stdio::piped());
        command.stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        // Audit 167 P2-6: re-verify sealed snapshot after `prepare_launch`
        // immediately before `spawn` to tighten the mount-verification window.
        if let Some(reference) = &request.pre_spawn_verify {
            verify_sealed_ref(reference)
                .map_err(|err| StageExecError::Integrity(err.to_string()))?;
        }
        let child = command
            .spawn()
            .map_err(|err| StageExecError::SandboxLaunch(err.to_string()))?;
        let mut result =
            self.capture_child(child, Duration::from_secs(request.timeout_s.max(1)))?;
        // A wrapper startup failure before guest exec is a host fault
        // (CannotJudge); a guest that started and merely printed a `bwrap:`
        // line on stderr is an ordinary guest failure (Rejected). The
        // decision uses ONLY the host-injected pre-exec marker, never guest
        // stderr text.
        apply_sandbox_wrapper_classification(&mut result, &stage_start_token);
        Ok(result)
    }
}

impl StageExecutor for SubprocessStageExecutor {
    fn execute(&self, request: &StageExecRequest) -> Result<StageExecResult, StageExecError> {
        match request.sandbox {
            SandboxLevel::None => self.run_direct(request),
            SandboxLevel::Build | SandboxLevel::Strict => self.run_sandboxed(request),
        }
    }
}

/// Outcome of a bounded pipe-drain join.
enum DrainJoin {
    /// Reader thread finished. `Ok(())` means clean EOF; `Err(message)` means
    /// a `read()` failure or the reader thread panicked (capture is
    /// compromised and the attempt must be a host fault).
    Finished(Result<(), String>),
    /// Reader was still blocked after the grace deadline (a pipe-holding
    /// descendant survived the group kill); the handle is detached on drop.
    TimedOut,
}

/// Spawn a reader thread that drains a pipe into a capped shared buffer.
///
/// The thread returns `Err` when the underlying `read()` fails (rather than
/// silently treating an IO error as EOF) so the caller can fail closed.
fn spawn_capped_drain<R: Read + Send + 'static>(
    pipe: Option<R>,
    buffer: Arc<Mutex<Vec<u8>>>,
    cap: usize,
) -> JoinHandle<Result<(), String>> {
    thread::spawn(move || {
        let Some(mut pipe) = pipe else {
            return Ok(());
        };
        let mut chunk = [0u8; 8192];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => return Ok(()),
                Err(err) => return Err(format!("pipe read failed: {err}")),
                Ok(read) => {
                    let mut guard = buffer
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let remaining = cap.saturating_sub(guard.len());
                    if remaining > 0 {
                        let take = read.min(remaining);
                        guard.extend_from_slice(&chunk[..take]);
                    }
                    // Beyond the cap we keep reading (and discarding) so the
                    // child never blocks on a full pipe.
                }
            }
        }
    })
}

/// Lock a capture buffer tolerating a poisoned mutex.
fn lock_buffer(buffer: &Arc<Mutex<Vec<u8>>>) -> Vec<u8> {
    buffer
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Poll whether `child` has exited WITHOUT reaping it (Linux/POSIX
/// `waitid(P_PID, pid, WEXITED | WNOHANG | WNOWAIT)`).
///
/// GT-7: a reaped PID may be recycled immediately, so signalling a process
/// group derived from a reaped leader is unsafe. `WNOWAIT` leaves the exited
/// leader as a zombie until [`Child::wait`] reaps it, keeping its PID and
/// process-group id reserved for the group-kill that follows.
#[cfg(unix)]
fn poll_child_exited_without_reaping(child: &Child) -> std::io::Result<bool> {
    use rustix::process::{Pid, WaitId, WaitIdOptions};

    let pid = i32::try_from(child.id())
        .ok()
        .and_then(Pid::from_raw)
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("child pid {} out of range", child.id()),
            )
        })?;
    let options = WaitIdOptions::NOHANG | WaitIdOptions::EXITED | WaitIdOptions::NOWAIT;
    loop {
        match rustix::process::waitid(WaitId::Pid(pid), options) {
            Ok(None) => return Ok(false),
            Ok(Some(_status)) => return Ok(true),
            Err(rustix::io::Errno::INTR) => {}
            Err(err) => return Err(std::io::Error::from(err)),
        }
    }
}

/// Kill the entire process group of `child` (the direct executor spawns with
/// `process_group(0)`, so `child.id()` is the group id) using the safe
/// `rustix::process::kill_process_group` syscall wrapper, then fall back to
/// killing the direct child handle.
///
/// Callers MUST invoke this BEFORE reaping the leader (on timeout, or after
/// `poll_child_exited_without_reaping` observes exit with `WNOWAIT`), while
/// the leader PID is still a zombie and cannot be recycled. The caller reaps
/// with `child.wait()` afterwards.
///
/// Never shells out to `kill(1)`: procps-ng 4.x mis-parses `-KILL -<pgid>`
/// as a short option cluster and signals the wrong pid (or fails), leaving
/// background descendants alive.
fn kill_child_process_group(child: &mut Child) {
    #[cfg(unix)]
    {
        let pgid = child.id();
        // The direct executor spawns with `process_group(0)`, so `child.id()`
        // is the group id and this kills the whole descendant tree (including
        // backgrounded grandchildren that inherited the group).
        if let Some(pid) = i32::try_from(pgid)
            .ok()
            .and_then(rustix::process::Pid::from_raw)
        {
            let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
        }
    }
    // Always signal the direct child as a fallback (group id does not exist
    // for an already-reaped leader, or the group kill was unavailable);
    // `kill` on an already-dead pid is ignored by the OS. The caller reaps
    // with `child.wait()`.
    let _ = child.kill();
}

/// Join a pipe-drain reader with a bounded deadline.
///
/// Returns [`DrainJoin::Finished`] with the reader's own `Result` (including
/// a propagated read error or a captured panic) when the thread ends, or
/// [`DrainJoin::TimedOut`] when it is still blocked after the deadline (the
/// handle is detached on drop and the stream is marked truncated by the
/// caller).
fn join_drain_bounded(handle: JoinHandle<Result<(), String>>, deadline: Instant) -> DrainJoin {
    loop {
        if handle.is_finished() {
            return match handle.join() {
                Ok(reader_result) => DrainJoin::Finished(reader_result),
                Err(panic_payload) => {
                    let message = panic_payload
                        .downcast_ref::<&'static str>()
                        .map(ToString::to_string)
                        .or_else(|| panic_payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unknown reader panic".to_string());
                    DrainJoin::Finished(Err(format!("drain reader panicked: {message}")))
                }
            };
        }
        if Instant::now() >= deadline {
            return DrainJoin::TimedOut;
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes the tests that allocate the shared `spawn-w4-plugin-snap-*`
    /// temp prefix. The partial-root leak test diffs `std::env::temp_dir()`
    /// by that prefix; without this lock a parallel sibling test's live
    /// registry snapshot could be observed as a leaked root (CI runner race).
    static PLUGIN_SNAP_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Lock the plugin-snapshot test section, recovering a poisoned lock if a
    /// previous test panicked while holding it.
    fn plugin_snap_lock() -> std::sync::MutexGuard<'static, ()> {
        PLUGIN_SNAP_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether a temp entry is a `spawn-w4-plugin-snap-<pid>-...` root owned
    /// by THIS test process. The pid segment keeps the leak assertion blind
    /// to snapshot roots allocated by other test binaries running concurrently.
    fn is_own_plugin_snap_root(path: &Path) -> bool {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return false;
        };
        let Some(rest) = name.strip_prefix("spawn-w4-plugin-snap-") else {
            return false;
        };
        let pid = std::process::id().to_string();
        rest.split('-').next() == Some(pid.as_str())
    }

    #[test]
    fn http_endpoint_ssrf_rules() {
        assert!(validate_http_judge_endpoint("j", "https://judge.example.com/hook").is_ok());
        assert!(validate_http_judge_endpoint("j", "http://10.0.0.5:9000/j").is_ok());
        assert!(validate_http_judge_endpoint("j", "http://192.168.1.10/j").is_ok());
        assert!(validate_http_judge_endpoint("j", "http://172.16.0.1/j").is_ok());
        assert!(validate_http_judge_endpoint("j", "http://[2606:4700::1]/j").is_ok());
        // Strict RFC1123 DNS names used by the R3 goldens pass.
        assert!(
            validate_http_judge_endpoint("j", "https://judge.spawn.internal/v1/bundle-size")
                .is_ok()
        );
        for bad in [
            "ftp://example.com/",
            "file:///etc/passwd",
            "HTTP://127.0.0.1:8080/j",
            "http://127.0.0.1:8080/j",
            "http://localhost:8080/j",
            "http://localhost./j",
            "http://foo.localhost/j",
            "http://[::1]/j",
            "http://[::]/j",
            "http://[fe80::1]/j",
            "http://[fc00::1]/j",
            "http://[ff02::1]/j",
            "http://169.254.169.254/latest/meta-data",
            "http://0.0.0.0:80/j",
            "http://224.0.0.1/j",
            // Obfuscated IPv4 literals are rejected UNCONDITIONALLY (even when
            // the decoded address is public/documentation).
            "http://2130706433/j",
            "http://3221225994/j",
            "http://0177.0.0.1/j",
            "http://0300.0.0.10/j",
            "http://0x7f000001/j",
            "http://0xc000020a/j",
            "http://127.1/j",
            "http://192.0.522/j",
            // IPv4-mapped/compatible IPv6 rejected regardless of embedded IP.
            "http://[::ffff:127.0.0.1]/j",
            "http://[::ffff:7f00:1]/j",
            "http://[::ffff:192.0.2.10]/j",
            "http://[::127.0.0.1]/j",
            "http://[::192.0.2.10]/j",
            // Malformed bracket suffixes.
            "http://[::1]foo/j",
            "http://[::1]:8080extra/j",
            "http://[::1/j",
            // Strict RFC1123 DNS violations.
            "http://-bad.example/j",
            "http://bad-.example/j",
            "http://exa_mple.com/j",
            "http://example.com:0/j",
            "http://example.com:99999/j",
            "not-a-url",
        ] {
            assert!(
                validate_http_judge_endpoint("j", bad).is_err(),
                "expected SSRF/authority rejection for {bad}"
            );
        }
    }

    #[test]
    fn strict_http_validator_canonical_and_dns_bounds() {
        use crate::framework::ir::validate_http_judge_url;
        // Canonical dotted-quad public/documentation literals follow the
        // range classifier (TEST-NET is not in the kernel denylist).
        assert!(validate_http_judge_url("http://192.0.2.10/j").is_ok());
        // A 63-byte label and 253-byte total name are the RFC1123 bounds.
        let label63 = "a".repeat(63);
        assert!(validate_http_judge_url(&format!("http://{label63}.example/")).is_ok());
        let label64 = "a".repeat(64);
        assert!(validate_http_judge_url(&format!("http://{label64}.example/")).is_err());
        let long_name = format!("{}.example.com", "a".repeat(250));
        assert!(validate_http_judge_url(&format!("http://{long_name}/")).is_err());
        // Leading-zero canonical-looking octets are non-canonical -> reject.
        assert!(validate_http_judge_url("http://192.00.2.10/").is_err());
    }

    #[test]
    fn posix_sh_shebang_parsing() {
        assert_eq!(
            parse_posix_sh_shebang(b"#!/bin/sh\necho hi\n"),
            Some(Vec::new())
        );
        assert_eq!(
            parse_posix_sh_shebang(b"#!/bin/sh -eu\nset -eu\n"),
            Some(vec!["-eu".to_string()])
        );
        assert_eq!(
            parse_posix_sh_shebang(b"#!/bin/sh -e -u\n"),
            Some(vec!["-e".to_string(), "-u".to_string()])
        );
        // Round 4 Fix 9: the POSIX single-letter option set is accepted,
        // combined or separate, including `-x` (xtrace) used by the E2E.
        assert_eq!(
            parse_posix_sh_shebang(b"#!/bin/sh -x\n"),
            Some(vec!["-x".to_string()])
        );
        assert_eq!(
            parse_posix_sh_shebang(b"#!/bin/sh -eux\n"),
            Some(vec!["-eux".to_string()])
        );
        assert_eq!(
            parse_posix_sh_shebang(b"#!/bin/sh -e -u -x\n"),
            Some(vec!["-e".to_string(), "-u".to_string(), "-x".to_string()])
        );
        // Round 5 Fix 1: `n` (noexec) is removed from the trampoline
        // allowlist. A token containing `-n` (combined or separate) must
        // reject the trampoline shape so the script falls through to direct
        // sealed-snapshot execution (the kernel honors the script's own
        // `-n`; syntax errors still exit non-zero).
        assert_eq!(
            parse_posix_sh_shebang(b"#!/bin/sh -aCefhuvx\n"),
            Some(vec!["-aCefhuvx".to_string()])
        );
        assert_eq!(
            parse_posix_sh_shebang(b"#!/bin/sh -C -f -h -v\n"),
            Some(vec![
                "-C".to_string(),
                "-f".to_string(),
                "-h".to_string(),
                "-v".to_string()
            ])
        );
        assert_eq!(parse_posix_sh_shebang(b"#!/bin/sh -n\n"), None);
        assert_eq!(parse_posix_sh_shebang(b"#!/bin/sh -en\n"), None);
        assert_eq!(parse_posix_sh_shebang(b"#!/bin/sh -e -n -x\n"), None);
        assert_eq!(parse_posix_sh_shebang(b"#!/bin/sh -aCefhnuvx\n"), None);
        assert_eq!(parse_posix_sh_shebang(b"#!/bin/sh -C -f -h -n -v\n"), None);
        // Non-/bin/sh interpreters and unsupported flags are not the trampoline shape.
        assert_eq!(
            parse_posix_sh_shebang(b"#!/usr/bin/python3\nprint(1)\n"),
            None
        );
        assert_eq!(parse_posix_sh_shebang(b"#!/usr/bin/env bash\n"), None);
        // Unsupported / long / malformed flag tokens reject the trampoline.
        assert_eq!(parse_posix_sh_shebang(b"#!/bin/sh -z\n"), None);
        assert_eq!(parse_posix_sh_shebang(b"#!/bin/sh --xtrace\n"), None);
        assert_eq!(parse_posix_sh_shebang(b"#!/bin/sh -exz\n"), None);
        assert_eq!(parse_posix_sh_shebang(b"#!/bin/sh -\n"), None);
        assert_eq!(parse_posix_sh_shebang(b"echo no shebang\n"), None);
    }

    fn stage_result(exit_code: i32, stderr: &str) -> StageExecResult {
        StageExecResult {
            exit_code,
            stdout: String::new(),
            stderr: stderr.to_string(),
            duration_ms: 5,
            timed_out: false,
            truncated: false,
            host_fault: false,
        }
    }

    #[test]
    fn gt12_guest_bwrap_stderr_is_rejected_not_host_fault() {
        let token = generate_stage_start_token();
        let marker = format!("{STAGE_START_MARKER_PREFIX}{token}\n");
        // Guest actually started (trusted pre-exec marker present) and then
        // prints a fake bwrap diagnostic and exits 1: this must stay a normal
        // guest rejection, never CannotJudge/host_fault.
        let mut spoof = stage_result(1, &format!("{marker}bwrap: fake\n"));
        apply_sandbox_wrapper_classification(&mut spoof, &token);
        assert!(!spoof.host_fault, "guest spoof must not become host_fault");
        assert_eq!(
            spoof.stderr, "bwrap: fake\n",
            "marker line must be stripped"
        );

        // A guest printing SPAWN_GATE_BWRAP markers is likewise rejected.
        let mut spoof2 = stage_result(
            1,
            &format!("{marker}SPAWN_GATE_BWRAP: SPAWN_GATE_BWRAP_STARTUP_FAILED fake\n"),
        );
        apply_sandbox_wrapper_classification(&mut spoof2, &token);
        assert!(!spoof2.host_fault);

        // Wrapper startup failure: no pre-exec marker was ever emitted, so a
        // non-zero exit is a host fault regardless of the stderr text.
        let mut wrapper_fail = stage_result(
            1,
            "bwrap: Can't mount proc on /newroot/proc: Operation not permitted\n",
        );
        apply_sandbox_wrapper_classification(&mut wrapper_fail, &token);
        assert!(wrapper_fail.host_fault);

        // Even empty stderr with no marker is a pre-guest wrapper fault.
        let mut silent_fail = stage_result(1, "");
        apply_sandbox_wrapper_classification(&mut silent_fail, &token);
        assert!(silent_fail.host_fault);

        // Exit 0 without a marker preserves the legacy exit-0 contract (used
        // by fake-launcher fixtures) and does not set host_fault.
        let mut exit0 = stage_result(0, "note: bubblewrap available\n");
        apply_sandbox_wrapper_classification(&mut exit0, &token);
        assert!(!exit0.host_fault);

        // Timeouts are classified by their own flag, not re-detected here.
        let mut timed = stage_result(1, "bwrap: timed out\n");
        timed.timed_out = true;
        apply_sandbox_wrapper_classification(&mut timed, &token);
        assert!(!timed.host_fault);

        // A marker from a different attempt token does not count.
        let mut wrong_token = stage_result(1, &format!("{marker}bwrap: fake\n"));
        let other = generate_stage_start_token();
        assert_ne!(token, other);
        apply_sandbox_wrapper_classification(&mut wrong_token, &other);
        assert!(wrong_token.host_fault);
    }

    #[test]
    fn gt12_stage_start_shim_preserves_original_argv() {
        let token = generate_stage_start_token();
        assert_eq!(token.len(), 64);
        let argv = vec![
            "/bin/sh".to_string(),
            "-c".to_string(),
            "echo hi".to_string(),
        ];
        let wrapped = prepend_stage_start_shim(&argv, &token);
        assert_eq!(
            wrapped,
            vec![
                "sh".to_string(),
                "-c".to_string(),
                STAGE_START_PREEXEC_SHIM.to_string(),
                "spawn-gate-preexec".to_string(),
                token.clone(),
                "/bin/sh".to_string(),
                "-c".to_string(),
                "echo hi".to_string(),
            ]
        );
        assert!(prepend_stage_start_shim(&[], &token).is_empty());
    }

    #[test]
    fn gt12_shim_checks_executable_before_printing_start_marker() {
        let token = generate_stage_start_token();
        let run = |argv: &[&str]| {
            std::process::Command::new("sh")
                .arg("-c")
                .arg(STAGE_START_PREEXEC_SHIM)
                .arg("spawn-gate-preexec")
                .arg(&token)
                .args(argv)
                .output()
                .expect("run preexec shim")
        };

        // A missing slash-path binary exits 127 WITHOUT the stage-start marker.
        let missing_abs = run(&["/definitely/not/a/real/binary-audit67"]);
        assert_eq!(missing_abs.status.code(), Some(127));
        let stderr = String::from_utf8_lossy(&missing_abs.stderr);
        assert!(
            !stderr.contains(STAGE_START_MARKER_PREFIX),
            "missing binary must not print marker: {stderr:?}"
        );
        let mut result = stage_result(127, &stderr);
        apply_sandbox_wrapper_classification(&mut result, &token);
        assert!(
            result.host_fault,
            "missing host binary must classify as host_fault"
        );

        // A missing bare command name likewise exits 127 without the marker.
        let missing_bare = run(&["spawn-gate-audit67-no-such-command"]);
        assert_eq!(missing_bare.status.code(), Some(127));
        let stderr = String::from_utf8_lossy(&missing_bare.stderr);
        assert!(!stderr.contains(STAGE_START_MARKER_PREFIX), "{stderr:?}");

        // An existing executable path prints the marker and execs normally.
        let ok = run(&["/bin/echo", "hello"]);
        assert_eq!(ok.status.code(), Some(0));
        let stderr = String::from_utf8_lossy(&ok.stderr);
        assert!(
            stderr.contains(&format!("{STAGE_START_MARKER_PREFIX}{token}")),
            "existing binary must print marker: {stderr:?}"
        );
        assert_eq!(String::from_utf8_lossy(&ok.stdout), "hello\n");
    }

    #[test]
    fn plugin_load_seals_immutable_snapshot_with_locked_modes() {
        use std::os::unix::fs::PermissionsExt;
        let _snap_lock = plugin_snap_lock();
        let dir = std::env::temp_dir().join(format!(
            "w4-plugin-snap-unit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let exec_src = dir.join("tool.sh");
        fs::write(&exec_src, b"#!/bin/sh\necho sealed-exec\n").unwrap();
        fs::set_permissions(&exec_src, fs::Permissions::from_mode(0o755)).unwrap();
        let spec_src = dir.join("gate.gate");
        fs::write(&spec_src, b"#!/bin/sh\necho sealed-spec\n").unwrap();
        fs::set_permissions(&spec_src, fs::Permissions::from_mode(0o644)).unwrap();

        let defs = vec![
            PluginDefIr {
                name: "tool".to_string(),
                kind: PluginKind::Executable,
                entrypoint: "tool.sh".to_string(),
                capabilities: vec![],
                sha256: None,
            },
            PluginDefIr {
                name: "gate".to_string(),
                kind: PluginKind::GateSpec,
                entrypoint: "gate.gate".to_string(),
                capabilities: vec![],
                sha256: None,
            },
        ];
        let registry = PluginRegistry::load_from_dir(&dir, &defs).expect("registry loads");
        let snap_root = registry.snapshot_dir().to_path_buf();
        assert!(snap_root.starts_with(std::env::temp_dir()));
        // After every file is sealed the root itself is tightened to 0500.
        let root_mode = fs::metadata(&snap_root).unwrap().permissions().mode() & 0o777;
        assert_eq!(root_mode, 0o500);

        let tool = registry.get("tool").expect("tool loaded");
        let tool_snap = tool.path.clone().expect("exec has snapshot");
        assert!(tool_snap.starts_with(&snap_root));
        assert_ne!(tool_snap, exec_src);
        let tool_mode = fs::metadata(&tool_snap).unwrap().permissions().mode() & 0o777;
        assert_eq!(tool_mode, 0o500);
        assert_eq!(
            fs::read(&tool_snap).unwrap(),
            b"#!/bin/sh\necho sealed-exec\n"
        );

        let gate = registry.get("gate").expect("gate loaded");
        let gate_snap = gate.path.clone().expect("spec has snapshot");
        assert!(gate_snap.starts_with(&snap_root));
        let gate_mode = fs::metadata(&gate_snap).unwrap().permissions().mode() & 0o777;
        assert_eq!(gate_mode, 0o400);

        // Dropping the registry removes the private snapshot root only.
        drop(registry);
        assert!(!snap_root.exists(), "snapshot root cleaned on Drop");
        // The operator source directory and files are untouched.
        assert!(exec_src.exists());
        assert!(spec_src.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sha_hex_known_vector() {
        // SHA-256 of empty string.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn resolve_program_absolute_and_path() {
        assert_eq!(resolve_program("/bin/sh", Some("/usr/bin")), "/bin/sh");
        let resolved = resolve_program("sh", Some(""));
        assert!(
            resolved.starts_with('/'),
            "expected absolute sh, got {resolved}"
        );
    }

    /// Short canonical root for fixture trees that host Unix-domain sockets.
    ///
    /// The locked ADR-012 CI contract runs the suite under `umask 0077` with
    /// a `TMPDIR` of at least 90 bytes. A socket bound at
    /// `<deep TMPDIR>/w4-r3-plugin-<label>-<pid>-<nanos>/sock.sock` then
    /// exceeds the 108-byte Linux `sockaddr_un.sun_path` budget and
    /// `UnixListener::bind` panics with the SUN_LEN path-length error.
    /// Prefer the canonical system `/tmp` (falling back to the ambient temp
    /// directory where `/tmp` is absent) so every `unique_temp_dir` socket
    /// path stays short; canonical spelling also keeps the
    /// `open_confined_source` `canonicalize(...).starts_with(base)`
    /// containment check aligned.
    fn short_test_temp_root() -> PathBuf {
        let candidate = if Path::new("/tmp").is_dir() {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        std::fs::canonicalize(&candidate).unwrap_or(candidate)
    }

    /// RAII cleanup for a unique fixture directory: removes the whole tree on
    /// drop so a panicked assertion (for example a socket-bind expect) cannot
    /// leak scratch directories. The guard is returned by
    /// [`unique_temp_dir`] immediately after the atomic exclusive `0o700`
    /// creation, before any fixture write or `UnixListener::bind`.
    struct TempDirGuard(PathBuf);

    impl AsRef<Path> for TempDirGuard {
        fn as_ref(&self) -> &Path {
            &self.0
        }
    }

    impl std::ops::Deref for TempDirGuard {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl std::fmt::Debug for TempDirGuard {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_tuple("TempDirGuard").field(&self.0).finish()
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Compact unpredictable entropy for exclusive scratch names: mixes
    /// monotonic time, pid, retry attempt and a stack address. The security
    /// boundary is the atomic exclusive `mkdir` in
    /// [`exclusive_test_dir`]; the suffix only defeats name squatting and
    /// makes collisions rare.
    #[allow(clippy::cast_possible_truncation)] // only the low 32 entropy bits are needed
    fn exclusive_test_entropy(attempt: u64) -> u32 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let stack_marker = 0u8;
        let mut hasher = DefaultHasher::new();
        nanos.hash(&mut hasher);
        std::process::id().hash(&mut hasher);
        attempt.hash(&mut hasher);
        (std::ptr::addr_of!(stack_marker) as usize).hash(&mut hasher);
        hasher.finish() as u32
    }

    /// Atomically create a fresh `0o700` test directory under
    /// [`short_test_temp_root`] at `<prefix>-<entropy8>`. Uses exclusive
    /// `DirBuilder::create` (`mkdir(2)` with `O_EXCL`): a predictable name
    /// can never be reused or hijacked by a pre-existing directory or
    /// symlink in shared `/tmp`. `AlreadyExists` retries with fresh entropy
    /// (bounded); every other error panics fail-closed. The mode is
    /// requested as `0o700` and verified via `symlink_metadata` with an
    /// explicit `set_permissions(0o700)` if needed; the [`TempDirGuard`] is
    /// constructed immediately upon `mkdir` success so even panics during
    /// permission verification/repair clean up the directory. `create_dir_all`
    /// is never used for shared-`/tmp` scratch.
    fn exclusive_test_dir(prefix: &str) -> TempDirGuard {
        let root = short_test_temp_root();
        let mut attempt = 0u64;
        loop {
            let dir = root.join(format!("{prefix}-{:08x}", exclusive_test_entropy(attempt)));
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => {
                    // Construct RAII cleanup owner immediately before any fallible checks.
                    let guard = TempDirGuard(dir);
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let metadata = std::fs::symlink_metadata(&guard.0)
                            .expect("symlink_metadata on the freshly created test dir");
                        assert!(
                            metadata.file_type().is_dir(),
                            "exclusive test path is not a directory: {}",
                            guard.0.display()
                        );
                        if metadata.permissions().mode() & 0o777 != 0o700 {
                            fs::set_permissions(&guard.0, fs::Permissions::from_mode(0o700))
                                .expect("force mode 0o700 on exclusive test dir");
                        }
                    }
                    return guard;
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    attempt += 1;
                    assert!(
                        attempt < 64,
                        "exclusive test dir name kept colliding under {} after 64 retries",
                        root.display()
                    );
                }
                Err(error) => panic!(
                    "exclusive 0o700 test dir create failed at {}: {error}",
                    dir.display()
                ),
            }
        }
    }

    /// Create an RAII-owned unique fixture directory. The directory is
    /// created atomically and exclusively with mode `0o700`; the returned
    /// [`TempDirGuard`] removes the whole tree on normal scope exit and on
    /// panic. The existing `w4-r3-plugin-<label>-<pid>-<nanos>` name
    /// components are retained (plus an entropy suffix) so logs and the
    /// plugin-snap leak assertions stay recognizable; the short canonical
    /// root keeps socket paths under `sun_path`.
    fn unique_temp_dir(label: &str) -> TempDirGuard {
        let prefix = format!(
            "w4-r3-plugin-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        exclusive_test_dir(&prefix)
    }

    #[test]
    fn sealed_ref_verification_detects_same_uid_tamper() {
        use std::os::unix::fs::PermissionsExt;
        let _snap_lock = plugin_snap_lock();
        let dir = unique_temp_dir("verify-tamper");
        let src = dir.join("tool.sh");
        fs::write(&src, b"#!/bin/sh\necho sealed\n").unwrap();
        fs::set_permissions(&src, fs::Permissions::from_mode(0o755)).unwrap();
        let defs = vec![PluginDefIr {
            name: "tool".to_string(),
            kind: PluginKind::Executable,
            entrypoint: "tool.sh".to_string(),
            capabilities: vec![],
            sha256: None,
        }];
        let registry = PluginRegistry::load_from_dir(&dir, &defs).expect("registry loads");
        let tool = registry.get("tool").expect("tool");
        let snap = tool.path.clone().expect("snapshot path");
        let reference = SealedRef {
            path: snap.clone(),
            sha256: tool.sha256.clone().expect("sha"),
            dev: tool.dev,
            ino: tool.ino,
        };
        // Freshly sealed snapshot verifies.
        verify_sealed_ref(&reference).expect("sealed ref verifies");

        // A same-UID workload tampers the sealed file (owner can chmod the
        // 0500 file and rewrite it): re-verification must fail closed.
        fs::set_permissions(&snap, fs::Permissions::from_mode(0o600)).unwrap();
        fs::write(&snap, b"#!/bin/sh\necho TAMPERED\n").unwrap();
        let err = verify_sealed_ref(&reference).expect_err("tampered snapshot must fail");
        assert!(
            matches!(err, PluginError::SnapshotVerify { .. }),
            "got {err:?}"
        );

        drop(registry);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_registry_load_removes_partial_snapshot_root() {
        // Hold the section lock so parallel sibling plugin tests cannot
        // contribute live snapshot roots to the before/after diff.
        let _snap_lock = plugin_snap_lock();
        let temp = std::env::temp_dir();
        let before: std::collections::BTreeSet<PathBuf> = fs::read_dir(&temp)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| is_own_plugin_snap_root(p))
            .collect();

        let dir = unique_temp_dir("failed-load");
        let good = dir.join("good.sh");
        fs::write(&good, b"#!/bin/sh\necho good\n").unwrap();
        fs::set_permissions(&good, fs::Permissions::from_mode(0o755)).unwrap();
        let escape_dir = dir.join("escape-dir");
        fs::create_dir_all(&escape_dir).unwrap();
        std::os::unix::fs::symlink("/etc/hostname", escape_dir.join("evil.sh")).unwrap();
        let defs = vec![
            PluginDefIr {
                name: "good".to_string(),
                kind: PluginKind::Executable,
                entrypoint: "good.sh".to_string(),
                capabilities: vec![],
                sha256: None,
            },
            PluginDefIr {
                name: "evil".to_string(),
                kind: PluginKind::Executable,
                entrypoint: "escape-dir/evil.sh".to_string(),
                capabilities: vec![],
                sha256: None,
            },
        ];
        let err = PluginRegistry::load_from_dir(&dir, &defs).expect_err("symlink escape rejected");
        assert!(matches!(err, PluginError::Escape { .. }));

        // The RAII guard removed the partially created snapshot root.
        let after: std::collections::BTreeSet<PathBuf> = fs::read_dir(&temp)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| is_own_plugin_snap_root(p))
            .collect();
        let leftovers: Vec<_> = after.difference(&before).collect();
        assert!(
            leftovers.is_empty(),
            "partial snapshot roots leaked: {leftovers:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scenario_vault_seals_confined_script_with_logical_path() {
        use std::os::unix::fs::PermissionsExt;
        let ws = unique_temp_dir("scenario-vault");
        let scenario_dir = ws.join("rsi/scenarios");
        fs::create_dir_all(&scenario_dir).unwrap();
        let script = scenario_dir.join("check-web.sh");
        fs::write(
            &script,
            b"#!/bin/sh\nmarker=\"$(dirname \"$0\")/web-dependencies-reviewed\"\ncat \"$marker\"\n",
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(
            scenario_dir.join("web-dependencies-reviewed"),
            b"REVIEWED_SHA\n",
        )
        .unwrap();

        let vault = ScenarioSnapshotVault::new().expect("vault root");
        let vault_root = vault.root().to_path_buf();
        let sealed = vault
            .seal_scenario(&ws, "rsi/scenarios/check-web.sh")
            .expect("scenario sealed");
        assert_ne!(sealed.snapshot_path, script);
        assert!(sealed.snapshot_path.starts_with(&vault_root));
        assert_eq!(
            sealed.logical_path,
            fs::canonicalize(&ws)
                .unwrap()
                .join("rsi/scenarios/check-web.sh")
        );
        assert_eq!(sealed.sh_flags, Some(Vec::new()));
        let mode = fs::metadata(&sealed.snapshot_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o500);
        verify_sealed_ref(&SealedRef {
            path: sealed.snapshot_path.clone(),
            sha256: sealed.sha256.clone(),
            dev: sealed.dev,
            ino: sealed.ino,
        })
        .expect("scenario snapshot verifies");
        vault.lock_root().expect("root locks 0500");
        drop(vault);
        assert!(!vault_root.exists(), "scenario vault root cleaned on Drop");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn r4_confined_open_rejects_non_regular_before_open() {
        use std::os::unix::net::UnixListener;
        let dir = unique_temp_dir("r4-confined-special");
        // `dir` is itself the `TempDirGuard` returned immediately after the
        // atomic exclusive 0o700 creation; it removes the tree on scope exit
        // and on panic (the explicit remove_dir_all at the end stays as the
        // normal path).
        // A directory and a Unix socket are rejected by the lstat pre-check.
        fs::create_dir_all(dir.join("adir")).unwrap();
        let _sock = UnixListener::bind(dir.join("sock.sock")).expect("bind unix socket");
        assert!(open_confined_source(&dir, "adir", "adir").is_err());
        assert!(open_confined_source(&dir, "sock.sock", "sock").is_err());

        // A FIFO with no writer must be rejected BEFORE `File::open` (which
        // would block forever). Run the call behind a 5s timeout so a
        // regression that opens the FIFO first fails the test instead of
        // hanging the serial gate.
        let mkfifo = std::process::Command::new("mkfifo")
            .arg(dir.join("pipe.fifo"))
            .status();
        if matches!(mkfifo, Ok(status) if status.success()) {
            let (tx, rx) = std::sync::mpsc::channel();
            let fifo_dir = dir.to_path_buf();
            std::thread::spawn(move || {
                let result = open_confined_source(&fifo_dir, "pipe.fifo", "fifo");
                let _ = tx.send(result.is_err());
            });
            let rejected = rx
                .recv_timeout(Duration::from_secs(5))
                .expect("confined FIFO check returned within 5s (did File::open block?)");
            assert!(rejected, "FIFO must be rejected as NotFile before open");
        }

        // A regular file still opens, verifies, and hashes.
        fs::write(dir.join("ok.sh"), b"#!/bin/sh\necho ok\n").unwrap();
        let src = open_confined_source(&dir, "ok.sh", "ok").expect("regular file confined open");
        assert_eq!(src.bytes, b"#!/bin/sh\necho ok\n");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn r4_vault_reuses_sealed_descriptor_for_identical_scenario() {
        use std::os::unix::fs::PermissionsExt;
        let ws = unique_temp_dir("r4-vault-dedup");
        let scripts = ws.join("scripts");
        fs::create_dir_all(&scripts).unwrap();
        let shared = scripts.join("shared.sh");
        fs::write(&shared, b"#!/bin/sh\necho shared\n").unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o755)).unwrap();

        let vault = ScenarioSnapshotVault::new().expect("vault root");
        let first = vault
            .seal_scenario(&ws, "scripts/shared.sh")
            .expect("first seal");
        let second = vault
            .seal_scenario(&ws, "scripts/shared.sh")
            .expect("second identical seal reuses cache");
        assert_eq!(first.snapshot_path, second.snapshot_path);
        assert_eq!(first.dev, second.dev);
        assert_eq!(first.ino, second.ino);
        assert_eq!(first.sha256, second.sha256);
        assert_eq!(first.sh_flags, second.sh_flags);
        {
            let cache = vault.sealed.lock().expect("cache lock");
            assert_eq!(cache.len(), 1, "identical source sealed exactly once");
        }
        vault.lock_root().expect("root locks 0500");
        let root = vault.root().to_path_buf();
        drop(vault);
        assert!(!root.exists(), "vault root cleaned on Drop");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn r4_drain_reader_propagates_read_error() {
        struct FailingReader;
        impl Read for FailingReader {
            fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("injected pipe read failure"))
            }
        }
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let handle = spawn_capped_drain(Some(FailingReader), Arc::clone(&buffer), 1024);
        let join = join_drain_bounded(handle, Instant::now() + Duration::from_secs(5));
        if let DrainJoin::Finished(Err(message)) = join {
            assert!(
                message.contains("pipe read failed")
                    && message.contains("injected pipe read failure"),
                "unexpected drain error: {message}"
            );
        } else {
            panic!("expected DrainJoin::Finished(Err) for a failing reader");
        }
    }

    #[test]
    fn r4_drain_join_reports_reader_panic() {
        let handle = thread::spawn(|| -> Result<(), String> {
            panic!("injected reader panic");
        });
        let join = join_drain_bounded(handle, Instant::now() + Duration::from_secs(5));
        if let DrainJoin::Finished(Err(message)) = join {
            assert!(
                message.contains("drain reader panicked"),
                "message={message}"
            );
            assert!(
                message.contains("injected reader panic"),
                "message={message}"
            );
        } else {
            panic!("expected DrainJoin::Finished(Err) when the reader thread panics");
        }
    }

    #[test]
    fn r5_verify_sealed_ref_rejects_fifo_at_path_without_blocking() {
        let dir = unique_temp_dir("r5-verify-fifo");
        let fifo = dir.join("sealed-fifo");
        let mkfifo = std::process::Command::new("mkfifo").arg(&fifo).status();
        if !matches!(mkfifo, Ok(status) if status.success()) {
            // mkfifo unavailable (or not permitted): nothing to exercise here.
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let reference = SealedRef {
            path: fifo.clone(),
            sha256: "0".repeat(64),
            dev: 0,
            ino: 0,
        };
        // Run verification behind a 5s timeout: a regression that opens the
        // FIFO before the lstat type check would block in File::open and the
        // channel recv would time out, failing the test instead of hanging
        // the serial gate.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = verify_sealed_ref(&reference);
            let _ = tx.send(result.is_err());
        });
        let rejected = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("verify_sealed_ref on a FIFO returned within 5s (did File::open block?)");
        assert!(
            rejected,
            "a FIFO swapped at sealed.path must fail verify_sealed_ref promptly"
        );

        // The direct call also returns a SnapshotVerify error immediately.
        let err = verify_sealed_ref(&SealedRef {
            path: fifo,
            sha256: "0".repeat(64),
            dev: 0,
            ino: 0,
        })
        .expect_err("FIFO sealed ref must fail verification");
        assert!(
            matches!(err, PluginError::SnapshotVerify { .. }),
            "expected SnapshotVerify, got {err:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn audit179_p1_5_verify_sealed_ref_atomic_open_rejects_swapped_fifo_and_symlink() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let dir = unique_temp_dir("audit179-p1-5-sealed-swap");
        let sealed_bytes = b"#!/bin/sh\necho sealed\n";
        let sealed_path = dir.join("sealed.sh");
        fs::write(&sealed_path, sealed_bytes).unwrap();
        fs::set_permissions(&sealed_path, fs::Permissions::from_mode(0o500)).unwrap();
        let meta = fs::symlink_metadata(&sealed_path).unwrap();
        let reference = SealedRef {
            path: sealed_path.clone(),
            sha256: crate::cache::sha256_hex(sealed_bytes),
            dev: meta.dev(),
            ino: meta.ino(),
        };
        verify_sealed_ref(&reference).expect("fresh sealed ref verifies");

        // A symlink swapped in at the sealed path, pointing at a byte-identical
        // inode whose (dev, ino) matches the sealed reference, must still be
        // rejected atomically by O_NOFOLLOW (never followed).
        let symlink_target = dir.join("target.sh");
        fs::write(&symlink_target, sealed_bytes).unwrap();
        let target_meta = fs::symlink_metadata(&symlink_target).unwrap();
        let symlink_path = dir.join("symlink.sh");
        std::os::unix::fs::symlink(&symlink_target, &symlink_path).unwrap();
        let symlink_ref = SealedRef {
            path: symlink_path,
            sha256: crate::cache::sha256_hex(sealed_bytes),
            dev: target_meta.dev(),
            ino: target_meta.ino(),
        };
        let err =
            verify_sealed_ref(&symlink_ref).expect_err("symlink at sealed path must fail closed");
        assert!(
            matches!(err, PluginError::SnapshotVerify { .. }),
            "expected SnapshotVerify, got {err:?}"
        );

        // Replace the sealed path with a writerless FIFO. The atomic
        // O_NONBLOCK open returns immediately, and the opened descriptor's
        // fstat rejects the non-regular type before any bytes are read.
        fs::remove_file(&sealed_path).unwrap();
        let mkfifo = std::process::Command::new("mkfifo")
            .arg(&sealed_path)
            .status();
        if !matches!(mkfifo, Ok(status) if status.success()) {
            // mkfifo unavailable (or not permitted): nothing more to exercise.
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let swapped_ref = SealedRef {
            path: sealed_path.clone(),
            sha256: reference.sha256.clone(),
            dev: reference.dev,
            ino: reference.ino,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = verify_sealed_ref(&swapped_ref);
            let _ = tx.send(matches!(result, Err(PluginError::SnapshotVerify { .. })));
        });
        let rejected = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("verify_sealed_ref on swapped FIFO returned within 5s (did open block?)");
        assert!(
            rejected,
            "a FIFO swapped at the sealed snapshot path must fail closed with SnapshotVerify"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn audit185_p2_4_sibling_helpers_reject_fifo_and_symlink_without_blocking() {
        fn assert_prompt_reject(label: &str, call: impl FnOnce() -> bool + Send + 'static) {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(call());
            });
            let rejected = rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("{label} returned within 5s (did open block?)"));
            assert!(rejected, "{label} must fail closed");
        }

        let dir = unique_temp_dir("audit185-p2-4-sibling-special");
        let root = fs::canonicalize(&*dir).unwrap();
        let outside = unique_temp_dir("audit185-p2-4-outside");
        let outside_file = outside.join("outside.sh");
        fs::write(&outside_file, b"#!/bin/sh\necho outside\n").unwrap();
        let mkfifo = std::process::Command::new("mkfifo")
            .arg(dir.join("pipe.fifo"))
            .status();
        if !matches!(mkfifo, Ok(status) if status.success()) {
            return;
        }
        std::os::unix::fs::symlink(&outside_file, dir.join("escape.sh")).unwrap();
        std::os::unix::fs::symlink(dir.join("pipe.fifo"), dir.join("fifo-link.sh")).unwrap();
        fs::write(dir.join("ok.sh"), b"#!/bin/sh\necho ok\n").unwrap();

        // 1. open_confined_source
        assert_prompt_reject("open_confined_source FIFO", {
            let base = root.clone();
            move || open_confined_source(&base, "pipe.fifo", "fifo").is_err()
        });
        assert_prompt_reject("open_confined_source symlink escape", {
            let base = root.clone();
            move || {
                matches!(
                    open_confined_source(&base, "escape.sh", "escape"),
                    Err(PluginError::Escape { .. })
                )
            }
        });
        assert_prompt_reject("open_confined_source symlink-to-FIFO", {
            let base = root.clone();
            move || open_confined_source(&base, "fifo-link.sh", "fifo-link").is_err()
        });

        // 2. sha256_confined_rel
        assert_prompt_reject("sha256_confined_rel FIFO", {
            let root = root.clone();
            move || sha256_confined_rel(&root, "pipe.fifo").is_err()
        });
        assert_prompt_reject("sha256_confined_rel symlink escape", {
            let root = root.clone();
            move || sha256_confined_rel(&root, "escape.sh").is_err()
        });
        assert_prompt_reject("sha256_confined_rel symlink-to-FIFO", {
            let root = root.clone();
            move || sha256_confined_rel(&root, "fifo-link.sh").is_err()
        });

        // 3. verify_existing_sealed_snapshot
        let sealed_bytes = b"#!/bin/sh\necho sealed\n";
        let target = dir.join("sealed-target.sh");
        fs::write(&target, sealed_bytes).unwrap();
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&target, fs::Permissions::from_mode(0o500)).unwrap();
        }
        let symlink_path = dir.join("sealed-link.sh");
        std::os::unix::fs::symlink(&target, &symlink_path).unwrap();
        assert_prompt_reject("verify_existing_sealed_snapshot FIFO", {
            let path = dir.join("pipe.fifo");
            move || verify_existing_sealed_snapshot(&path, sealed_bytes, 0o500).is_err()
        });
        assert_prompt_reject("verify_existing_sealed_snapshot symlink", {
            let path = symlink_path.clone();
            move || verify_existing_sealed_snapshot(&path, sealed_bytes, 0o500).is_err()
        });
        assert_prompt_reject("verify_existing_sealed_snapshot symlink-to-FIFO", {
            let path = dir.join("fifo-link.sh");
            move || verify_existing_sealed_snapshot(&path, sealed_bytes, 0o500).is_err()
        });

        // Sanity: regular files still succeed through all three helpers.
        let src = open_confined_source(&root, "ok.sh", "ok").expect("regular file opens");
        assert_eq!(src.bytes, b"#!/bin/sh\necho ok\n");
        assert_eq!(
            sha256_confined_rel(&root, "ok.sh").expect("regular file hashes"),
            crate::cache::sha256_hex(b"#!/bin/sh\necho ok\n")
        );
        assert!(
            verify_existing_sealed_snapshot(&target, sealed_bytes, 0o500)
                .expect("regular sealed snapshot verifies")
                .is_some()
        );
    }

    #[test]
    fn r5_post_read_identity_helper_matches_and_detects_swap() {
        let dir = unique_temp_dir("r5-post-read-ident");
        let target = dir.join("source.sh");
        fs::write(&target, b"#!/bin/sh\necho v1\n").unwrap();
        let handle = fs::File::open(&target).unwrap();
        let fd_meta = handle.metadata().unwrap();
        assert!(
            post_read_path_identity_matches(&target, &fd_meta),
            "unchanged canonical path must match the open handle identity"
        );

        // Atomically replace the canonical path with a different inode
        // (rename-over), exactly the during-read swap Fix 4 guards against.
        let replacement = dir.join("replacement.sh");
        fs::write(&replacement, b"#!/bin/sh\necho v2\n").unwrap();
        fs::rename(&replacement, &target).unwrap();
        assert!(
            !post_read_path_identity_matches(&target, &fd_meta),
            "post-read re-check must detect the atomic replacement (dev,ino mismatch)"
        );
        drop(handle);

        // A directory at the canonical path is also not a matching regular file.
        let adir = dir.join("adir");
        fs::create_dir_all(&adir).unwrap();
        if let Ok(dir_handle) = fs::File::open(&adir) {
            let dir_meta = dir_handle.metadata().unwrap();
            assert!(!post_read_path_identity_matches(&adir, &dir_meta));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn r5_vault_alias_dedup_rewrites_each_caller_logical_path() {
        use std::os::unix::fs::PermissionsExt;
        let ws = unique_temp_dir("r5-vault-alias-logical");
        let shared = ws.join("shared");
        let dir_a = ws.join("dir_a");
        let dir_b = ws.join("dir_b");
        fs::create_dir_all(&shared).unwrap();
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        let target = shared.join("target.sh");
        fs::write(
            &target,
            b"#!/bin/sh\nsib=\"$(dirname \"$0\")/sibling.txt\"\ncat \"$sib\"\n",
        )
        .unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(dir_a.join("sibling.txt"), b"SIBLING_A\n").unwrap();
        fs::write(dir_b.join("sibling.txt"), b"SIBLING_B\n").unwrap();
        // Two confined aliases in distinct logical directories point at the
        // one shared canonical target.
        std::os::unix::fs::symlink("../shared/target.sh", dir_a.join("run.sh")).unwrap();
        std::os::unix::fs::symlink("../shared/target.sh", dir_b.join("run.sh")).unwrap();

        let vault = ScenarioSnapshotVault::new().expect("vault root");
        let alias_a = vault
            .seal_scenario(&ws, "dir_a/run.sh")
            .expect("seal alias A");
        let alias_b = vault
            .seal_scenario(&ws, "dir_b/run.sh")
            .expect("seal alias B via dedup cache");

        // The shared sealed inode/bytes are reused (one snapshot).
        assert_eq!(alias_a.snapshot_path, alias_b.snapshot_path);
        assert_eq!(alias_a.dev, alias_b.dev);
        assert_eq!(alias_a.ino, alias_b.ino);
        assert_eq!(alias_a.sha256, alias_b.sha256);
        assert_eq!(alias_a.sh_flags, alias_b.sh_flags);
        // Round 5 Fix 2: each caller keeps its OWN logical coordinate.
        let ws_canon = fs::canonicalize(&ws).unwrap();
        assert_eq!(alias_a.logical_path, ws_canon.join("dir_a/run.sh"));
        assert_eq!(alias_b.logical_path, ws_canon.join("dir_b/run.sh"));
        assert_ne!(alias_a.logical_path, alias_b.logical_path);
        {
            let cache = vault.sealed.lock().expect("cache lock");
            assert_eq!(cache.len(), 1, "both aliases share one dedup entry");
        }
        vault.lock_root().expect("root locks 0500");
        let root = vault.root().to_path_buf();
        drop(vault);
        assert!(!root.exists(), "vault root cleaned on Drop");
        let _ = fs::remove_dir_all(&ws);
    }
}

#[cfg(test)]
mod audit47_plugin_tests {
    use super::*;

    fn audit47_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "spawn-gate-audit47-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn gt6_run_direct_scrubs_operator_env_to_minimal_allowlist() {
        let dir = audit47_temp_dir("gt6-env");
        let executor =
            SubprocessStageExecutor::new(PathBuf::from("bwrap"), PathBuf::from("/home/tiger"));
        let mut env = BTreeMap::new();
        env.insert("SPAWN_AUDIT47_TEST".to_string(), "yes".to_string());
        let request = StageExecRequest {
            argv: vec!["/usr/bin/env".to_string()],
            work_dir: dir.clone(),
            env,
            timeout_s: 5,
            sandbox: SandboxLevel::None,
            ro_binds: Vec::new(),
            pre_spawn_verify: None,
        };
        let result = executor.execute(&request).expect("direct stage executes");
        assert_eq!(result.exit_code, 0, "stderr={}", result.stderr);
        let allowed = ["PATH", "HOME", "TMPDIR", "LC_ALL", "SPAWN_AUDIT47_TEST"];
        for line in result.stdout.lines() {
            let key = line.split_once('=').map_or("", |(k, _)| k);
            assert!(
                allowed.contains(&key),
                "unexpected inherited env key `{key}` leaked to direct stage: {}",
                result.stdout
            );
        }
        assert!(
            result.stdout.contains("SPAWN_AUDIT47_TEST=yes"),
            "request.env must be applied: {}",
            result.stdout
        );
        assert!(
            result.stdout.lines().any(|l| l.starts_with("PATH=")),
            "minimal PATH must be present: {}",
            result.stdout
        );
        assert!(
            result.stdout.lines().any(|l| l.starts_with("TMPDIR=")),
            "minimal TMPDIR must be present: {}",
            result.stdout
        );
        assert!(
            result.stdout.lines().any(|l| l.starts_with("LC_ALL=")),
            "minimal LC_ALL must be present: {}",
            result.stdout
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn gt9_scenario_vault_handles_concurrent_already_exists_race() {
        use std::os::unix::fs::PermissionsExt;
        let ws = audit47_temp_dir("gt9-race");
        let scripts = ws.join("scripts");
        fs::create_dir_all(&scripts).expect("scripts dir");
        let script = scripts.join("race.sh");
        fs::write(&script, b"#!/bin/sh\necho race\n").expect("write script");
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).expect("chmod script");

        let vault = Arc::new(ScenarioSnapshotVault::new().expect("vault root"));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let vault = Arc::clone(&vault);
            let ws = ws.clone();
            handles.push(thread::spawn(move || {
                vault
                    .seal_scenario(&ws, "scripts/race.sh")
                    .expect("concurrent seal succeeds")
            }));
        }
        let sealed: Vec<SealedScript> = handles
            .into_iter()
            .map(|h| h.join().expect("thread joins"))
            .collect();
        for item in &sealed {
            assert_eq!(item.snapshot_path, sealed[0].snapshot_path);
            assert_eq!(item.dev, sealed[0].dev);
            assert_eq!(item.ino, sealed[0].ino);
            assert_eq!(item.sha256, sealed[0].sha256);
        }
        {
            let cache = vault.sealed.lock().expect("cache lock");
            assert_eq!(cache.len(), 1, "one dedup entry for the raced seal");
        }
        drop(vault);
        let _ = fs::remove_dir_all(&ws);
    }
}

#[cfg(test)]
mod audit86_plugin_tests {
    use super::*;

    fn result_with(exit_code: i32, stderr: &str) -> StageExecResult {
        StageExecResult {
            exit_code,
            stdout: String::new(),
            stderr: stderr.to_string(),
            duration_ms: 1,
            timed_out: false,
            truncated: false,
            host_fault: false,
        }
    }

    #[test]
    fn p2_4_workspace_target_missing_is_guest_failure_not_host_fault() {
        let token = generate_stage_start_token();
        let dir = std::env::temp_dir().join(format!(
            "sg-a86-p24-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        let script = dir.join("stage.sh");
        fs::write(&script, b"#!/bin/sh\nexit 0\n").expect("write script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).expect("chmod script");
        }
        let argv = vec![script.display().to_string()];

        assert!(
            !stage_target_is_host_trusted(&argv[0], &dir),
            "workspace-internal absolute target must be untrusted"
        );
        assert!(
            !stage_target_is_host_trusted("scripts/run.sh", &dir),
            "relative target must be untrusted"
        );
        assert!(
            stage_target_is_host_trusted("/bin/echo", &dir),
            "host absolute path outside workspace is trusted"
        );

        // Candidate deletes the script before execution: the untrusted shim
        // emits the marker and the exec fails as a normal guest failure.
        fs::remove_file(&script).expect("delete script");
        let wrapped = prepend_stage_start_shim_with_trust(&argv, &token, false);
        let output = std::process::Command::new("sh")
            .arg("-c")
            .arg(&wrapped[2])
            .args(&wrapped[3..])
            .output()
            .expect("run untrusted shim");
        assert_eq!(output.status.code(), Some(127));
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let mut result = result_with(127, &stderr);
        apply_sandbox_wrapper_classification(&mut result, &token);
        assert!(
            !result.host_fault,
            "deleted workspace target must be a guest failure, not host_fault: {stderr:?}"
        );
        assert!(
            !result.stderr.contains(STAGE_START_MARKER_PREFIX),
            "marker must be stripped from captured stderr: {:?}",
            result.stderr
        );

        // Trusted missing host executable still fails closed as host_fault.
        let missing = vec!["/definitely/not/a/real/host-binary-a86".to_string()];
        let wrapped_trusted = prepend_stage_start_shim_with_trust(&missing, &token, true);
        let output = std::process::Command::new("sh")
            .arg("-c")
            .arg(&wrapped_trusted[2])
            .args(&wrapped_trusted[3..])
            .output()
            .expect("run trusted shim");
        assert_eq!(output.status.code(), Some(127));
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let mut result = result_with(127, &stderr);
        apply_sandbox_wrapper_classification(&mut result, &token);
        assert!(
            result.host_fault,
            "missing trusted host path stays host_fault"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(all(test, unix))]
mod audit101_plugin_tests {
    use super::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn p1_10_trampoline_sentinel_is_parsed_and_stripped() {
        let (stripped, failure) = parse_and_strip_trampoline_sentinel(
            "before\nSPAWN_TRAMPOLINE_EXEC_ERR=tok:2\nafter\n",
            "tok",
            127,
        );
        assert_eq!(failure, Some(TrampolineFailure::ExecErrno(2)));
        assert!(!stripped.contains("SPAWN_TRAMPOLINE_EXEC_ERR"));
        assert!(stripped.contains("before"));
        assert!(stripped.contains("after"));
        assert_eq!(
            parse_and_strip_trampoline_sentinel("plain stderr\n", "tok", 127),
            ("plain stderr\n".to_string(), None)
        );
    }

    #[test]
    fn p1_7_forged_and_wrong_exit_sentinels_are_never_stripped() {
        let forged = "plain\nSPAWN_TRAMPOLINE_EXEC_ERR=2\nafter\n";
        for (exit_code, token) in [(0, "tok"), (127, "tok"), (127, "other")] {
            let (stripped, failure) = parse_and_strip_trampoline_sentinel(forged, token, exit_code);
            assert_eq!(failure, None, "forged sentinel must not authenticate");
            assert_eq!(stripped, forged, "unmatched stderr must not be stripped");
        }
        let fd_err = "SPAWN_TRAMPOLINE_FD_ERR=tok:no_fd_source\n";
        let (stripped, failure) = parse_and_strip_trampoline_sentinel(fd_err, "tok", 126);
        assert_eq!(failure, Some(TrampolineFailure::FdPrepare));
        assert_eq!(stripped, "");
        let (stripped, failure) = parse_and_strip_trampoline_sentinel(fd_err, "tok", 127);
        assert_eq!(failure, None);
        assert_eq!(stripped, fd_err);
    }

    #[test]
    fn p1_7_forged_guest_sentinel_exit_zero_is_not_spawn_error_or_stripped() {
        // Force the fd-guard trampoline so the authenticated path is active.
        let file = fs::File::open("/etc/hostname").expect("open fixture file");
        let inherited = rustix::io::dup(&file).expect("dup inherited fd");
        assert!(inherited.as_raw_fd() > 2);
        let dir = std::env::temp_dir();
        let executor = SubprocessStageExecutor::new(PathBuf::from("bwrap"), dir.clone());
        for (exit, script) in [
            (0, "printf 'SPAWN_TRAMPOLINE_EXEC_ERR=2\\n' >&2; exit 0"),
            (127, "printf 'SPAWN_TRAMPOLINE_EXEC_ERR=2\\n' >&2; exit 127"),
        ] {
            let request = StageExecRequest {
                argv: vec!["/bin/sh".to_string(), "-c".to_string(), script.to_string()],
                work_dir: dir.clone(),
                env: BTreeMap::new(),
                timeout_s: 5,
                sandbox: SandboxLevel::None,
                ro_binds: Vec::new(),
                pre_spawn_verify: None,
            };
            let result = executor
                .execute(&request)
                .expect("forged guest sentinel must not become StageExecError::Spawn");
            assert_eq!(result.exit_code, exit);
            assert!(
                result.stderr.contains("SPAWN_TRAMPOLINE_EXEC_ERR=2"),
                "unmatched guest stderr must not be stripped: {:?}",
                result.stderr
            );
        }
        drop(inherited);
    }

    #[test]
    fn p1_10_run_direct_maps_trampoline_exec_sentinel_to_spawn_error() {
        // Force the fd-guard trampoline by holding a non-CLOEXEC descriptor
        // above 2 in this test process.
        let file = fs::File::open("/etc/hostname").expect("open fixture file");
        let inherited = rustix::io::dup(&file).expect("dup inherited fd");
        assert!(inherited.as_raw_fd() > 2);
        let missing = PathBuf::from("/definitely/no/such/spawn-stage-binary-a101");
        let dir = std::env::temp_dir();
        let executor = SubprocessStageExecutor::new(PathBuf::from("bwrap"), dir.clone());
        let request = StageExecRequest {
            argv: vec![missing.to_string_lossy().into_owned()],
            work_dir: dir,
            env: BTreeMap::new(),
            timeout_s: 5,
            sandbox: SandboxLevel::None,
            ro_binds: Vec::new(),
            pre_spawn_verify: None,
        };
        let err = executor
            .execute(&request)
            .expect_err("missing program through trampoline must be a host Spawn error");
        match err {
            StageExecError::Spawn(message) => {
                assert!(
                    !message.contains("SPAWN_TRAMPOLINE_EXEC_ERR"),
                    "sentinel must be stripped from the error text: {message}"
                );
                assert!(
                    message.contains("errno 2") || message.contains("No such file"),
                    "spawn error should carry the exec errno: {message}"
                );
            }
            other => panic!("expected StageExecError::Spawn, got {other:?}"),
        }
        drop(inherited);
    }
}
