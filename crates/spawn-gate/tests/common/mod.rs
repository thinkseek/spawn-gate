//! Shared CLI-process test harness for the `spawn-gate` integration suites
//! under `tests/`.
//!
//! Each CLI-style test target includes this module via `mod common;`; it is
//! not a cargo test target itself (it lives in the `tests/common/`
//! subdirectory). It centralizes the scratch-directory RAII guard, the
//! compiled-binary resolver, the plain process runner and the small output
//! assertions that were duplicated across the CLI suites.
//!
//! The helpers preserve the conventions of the original per-file harnesses:
//! unique scratch trees under `std::env::temp_dir` (label + pid + atomic
//! sequence), recursive removal when the guard drops, the
//! `CARGO_BIN_EXE_spawn-gate` binary path supplied by cargo, and panic
//! messages that carry the captured child output. Suites with special
//! environment or stdin conventions keep their own thin runners built on
//! [`spawn_gate_command`].

// Each integration target includes this module independently and uses only
// the subset of the harness its suite needs; dead-code analysis is per test
// crate, so the shared API would otherwise look unused in the smaller
// targets. This is the standard `tests/common/mod.rs` harness pattern.
#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

/// Process-wide sequence so parallel tests never collide on a scratch path.
static SEQ: AtomicU64 = AtomicU64::new(0);

/// A unique per-test scratch directory removed recursively on [`Drop`].
///
/// The directory is created with the default umask permissions (the original
/// per-suite guards did the same); tests that need a specific mode chmod the
/// files they create themselves.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Create `spawn-gate-test-<label>-<pid>-<seq>` under the system temp
    /// directory. `label` is a short kebab-case scenario tag used only for
    /// readable `/tmp` paths.
    pub fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spawn-gate-test-{label}-{}-{id}",
            std::process::id()
        ));
        // Defensive sweep for a leftover tree from an earlier killed run
        // whose pid/sequence could be reused; the normal path is already
        // unique via pid + the process-global atomic sequence.
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create shared TempDir");
        Self { path }
    }

    /// Root of the scratch tree.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Join a relative path onto the scratch root.
    pub fn join(&self, rel: &str) -> PathBuf {
        self.path.join(rel)
    }

    /// Create a subdirectory (and any missing parents) under the scratch root.
    pub fn mkdir(&self, rel: &str) -> PathBuf {
        let p = self.path.join(rel);
        fs::create_dir_all(&p).expect("create fixture directory");
        p
    }

    /// Write `bytes` to `rel`, creating parent directories as needed; returns
    /// the written path. Accepts byte slices, byte-string literals and
    /// `&str` (all implement `AsRef<[u8]>`), matching the varied fixture
    /// write styles in the migrated suites.
    pub fn write<B: AsRef<[u8]>>(&self, rel: &str, bytes: B) -> PathBuf {
        let p = self.path.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create fixture parent dirs");
        }
        fs::write(&p, bytes.as_ref()).expect("write fixture file");
        p
    }

    /// Write a UTF-8 string to `rel`; returns the written path.
    pub fn write_str(&self, rel: &str, content: &str) -> PathBuf {
        self.write(rel, content.as_bytes())
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Path to the `spawn-gate` binary built for the current integration target.
pub fn spawn_gate_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_spawn-gate"))
}

/// A [`Command`] targeting the integration-built `spawn-gate` binary.
///
/// Suites that need env isolation, a working directory or piped stdin start
/// from this command and customize it with the same calls their local
/// harnesses used.
pub fn spawn_gate_command() -> Command {
    Command::new(spawn_gate_bin())
}

/// Run `spawn-gate` with plain UTF-8 arguments and capture all output.
pub fn run_gate(args: &[&str]) -> Output {
    spawn_gate_command()
        .args(args)
        .output()
        .expect("run spawn-gate binary")
}

/// Lossy UTF-8 decode of captured stdout (invalid bytes become replacement
/// characters, matching the CLI's own lossy diagnostic decoding).
pub fn stdout_lossy(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Lossy UTF-8 decode of captured stderr.
pub fn stderr_lossy(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Pin the process exit code, including the captured stderr in the panic
/// message so a mismatch is diagnosable from the test log.
pub fn assert_exit_code(out: &Output, code: i32) {
    assert_eq!(
        out.status.code(),
        Some(code),
        "exit code mismatch; stderr: {}",
        stderr_lossy(out)
    );
}

/// Assert `needle` appears in the captured stderr.
pub fn assert_stderr_contains(out: &Output, needle: &str) {
    let stderr = stderr_lossy(out);
    assert!(
        stderr.contains(needle),
        "expected `{needle}` in stderr: {stderr}"
    );
}

/// Assert `needle` appears in the captured stdout.
pub fn assert_stdout_contains(out: &Output, needle: &str) {
    let stdout = stdout_lossy(out);
    assert!(
        stdout.contains(needle),
        "stdout must contain {needle:?}: {stdout}"
    );
}

/// Write `content` to `root/rel`, creating parent directories as needed.
///
/// This is the shared form of the `write_file(root, rel, bytes)` fixture
/// helper repeated by the contract/wiring/upgrades suites.
pub fn write_file(root: &Path, rel: &str, content: &[u8]) {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(&full, content).expect("write file");
}

/// Parse the single stdout JSON line (the trailing LF is stripped) into a
/// [`Value`], panicking with the parse error otherwise.
pub fn json_stdout(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout[..out.stdout.len() - 1]).expect("parse stdout JSON")
}
