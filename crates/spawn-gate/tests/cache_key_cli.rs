//! CLI contract tests for the `spawn-gate` binary (Codex R2 P2 + finding 12):
//! unknown top-level subcommands fail with exit 2 and usage on stderr;
//! `--help`/`-h` print usage to stdout with exit 0; `--version` stays 0;
//! `cache-key` rejects empty environment fingerprints with exit 2 and mints a
//! 64-hex v2 key when all fingerprints are present.

#![allow(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spawn-gate-cli-{prefix}-{}-{id}",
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

fn gate_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_spawn-gate"))
}

#[test]
fn unknown_subcommand_exits_2_and_prints_usage_to_stderr() {
    let output = Command::new(gate_bin())
        .args(["frobnicate"])
        .output()
        .expect("run spawn-gate unknown");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("unknown subcommand `frobnicate`"),
        "stderr must name the unknown subcommand: {stderr}"
    );
    assert!(
        stderr.contains("Usage:"),
        "stderr must carry the usage text: {stderr}"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !stdout.contains("Usage:"),
        "usage must go to stderr for unknown commands, got stdout: {stdout}"
    );
}

#[test]
fn no_arguments_exits_2_with_stderr_usage() {
    let output = Command::new(gate_bin())
        .output()
        .expect("run spawn-gate no args");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Usage:"), "stderr: {stderr}");
}

#[test]
fn help_flags_print_usage_to_stdout_and_exit_zero() {
    for flag in ["--help", "-h"] {
        let output = Command::new(gate_bin())
            .args([flag])
            .output()
            .expect("run spawn-gate help");
        assert_eq!(output.status.code(), Some(0), "flag {flag}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("Usage:"),
            "{flag} stdout must contain usage: {stdout}"
        );
        assert!(
            stdout.contains("cache-key"),
            "help must list subcommands: {stdout}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.is_empty(), "help must be quiet on stderr: {stderr}");
    }
}

#[test]
fn version_flag_exits_zero() {
    for flag in ["--version", "-V"] {
        let output = Command::new(gate_bin())
            .args([flag])
            .output()
            .expect("run spawn-gate version");
        assert_eq!(output.status.code(), Some(0), "flag {flag}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("spawn-gate"), "version output: {stdout}");
    }
}

fn cache_key_args<'a>(scenario: &'a Path, extra: &'a [&'a str]) -> Vec<&'a str> {
    let mut args = vec![
        "cache-key",
        "--base",
        "0123456789abcdef0123456789abcdef01234567",
        "--scenario-name",
        "001.sh",
        "--scenario-file",
        scenario.to_str().expect("utf8 scenario path"),
    ];
    args.extend_from_slice(extra);
    args
}

#[test]
fn cache_key_rejects_each_empty_fingerprint_with_exit_2() {
    let tmp = TempDir::new("empty-fp");
    let scenario = tmp.path().join("001.sh");
    fs::write(&scenario, b"#!/bin/sh\nexit 0\n").expect("scenario");

    // No fingerprint flags at all: the first required fingerprint is empty.
    let output = Command::new(gate_bin())
        .args(cache_key_args(&scenario, &[]))
        .output()
        .expect("run cache-key no fingerprints");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--gate-key must be a non-empty fingerprint"),
        "stderr: {stderr}"
    );

    // Supplying three of four still rejects the missing one.
    let output = Command::new(gate_bin())
        .args(cache_key_args(
            &scenario,
            &[
                "--gate-key",
                "gate",
                "--toolchain-key",
                "tc",
                "--scenarios-key",
                "sc",
                // --binds-key omitted
            ],
        ))
        .output()
        .expect("run cache-key missing binds");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--binds-key must be a non-empty fingerprint"),
        "stderr: {stderr}"
    );

    // An explicitly empty value (`--gate-key ""`) is rejected too.
    let output = Command::new(gate_bin())
        .args(cache_key_args(
            &scenario,
            &[
                "--gate-key",
                "",
                "--toolchain-key",
                "tc",
                "--scenarios-key",
                "sc",
                "--binds-key",
                "binds",
            ],
        ))
        .output()
        .expect("run cache-key empty gate");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--gate-key must be a non-empty fingerprint"),
        "stderr: {stderr}"
    );
}

#[test]
fn cache_key_complete_fingerprints_mints_64_hex() {
    let tmp = TempDir::new("complete-fp");
    let scenario = tmp.path().join("001.sh");
    fs::write(&scenario, b"#!/bin/sh\nexit 0\n").expect("scenario");

    let output = Command::new(gate_bin())
        .args(cache_key_args(
            &scenario,
            &[
                "--gate-key",
                "gate-blob-v2",
                "--toolchain-key",
                "rustc-1.95.0",
                "--scenarios-key",
                "scenarios-sha",
                "--binds-key",
                "binds-sha",
                "--runs-alone",
            ],
        ))
        .output()
        .expect("run cache-key complete");
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let key = String::from_utf8_lossy(&output.stdout).trim().to_string();
    assert_eq!(key.len(), 64, "key must be 64 hex chars: {key}");
    assert!(key.chars().all(|c| c.is_ascii_hexdigit()));

    // Changing one fingerprint changes the key (identity binding).
    let output2 = Command::new(gate_bin())
        .args(cache_key_args(
            &scenario,
            &[
                "--gate-key",
                "gate-blob-v3",
                "--toolchain-key",
                "rustc-1.95.0",
                "--scenarios-key",
                "scenarios-sha",
                "--binds-key",
                "binds-sha",
            ],
        ))
        .output()
        .expect("run cache-key changed gate");
    assert!(output2.status.success());
    let key2 = String::from_utf8_lossy(&output2.stdout).trim().to_string();
    assert_ne!(key, key2);
}
