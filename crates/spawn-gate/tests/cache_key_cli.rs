//! CLI contract tests for the `spawn-gate` binary (Codex R2 P2 + finding 12):
//! unknown top-level subcommands fail with exit 2 and usage on stderr;
//! `--help`/`-h` print usage to stdout with exit 0; `--version` stays 0;
//! `cache-key` rejects empty environment fingerprints with exit 2 and mints a
//! 64-hex v2 key when all fingerprints are present.

#![allow(missing_docs)]

mod common;

use std::fs;
use std::path::Path;

use common::{TempDir, assert_exit_code, run_gate, stderr_lossy, stdout_lossy};

#[test]
fn unknown_subcommand_exits_2_and_prints_usage_to_stderr() {
    let output = run_gate(&["frobnicate"]);
    assert_exit_code(&output, 2);
    let stderr = stderr_lossy(&output);
    assert!(
        stderr.contains("unknown subcommand `frobnicate`"),
        "stderr must name the unknown subcommand: {stderr}"
    );
    assert!(
        stderr.contains("Usage:"),
        "stderr must carry the usage text: {stderr}"
    );
    let stdout = stdout_lossy(&output);
    assert!(
        !stdout.contains("Usage:"),
        "usage must go to stderr for unknown commands, got stdout: {stdout}"
    );
}

#[test]
fn no_arguments_exits_2_with_stderr_usage() {
    let output = run_gate(&[]);
    assert_exit_code(&output, 2);
    let stderr = stderr_lossy(&output);
    assert!(stderr.contains("Usage:"), "stderr: {stderr}");
}

#[test]
fn help_flags_print_usage_to_stdout_and_exit_zero() {
    for flag in ["--help", "-h"] {
        let output = run_gate(&[flag]);
        assert_eq!(output.status.code(), Some(0), "flag {flag}");
        let stdout = stdout_lossy(&output);
        assert!(
            stdout.contains("Usage:"),
            "{flag} stdout must contain usage: {stdout}"
        );
        assert!(
            stdout.contains("cache-key"),
            "help must list subcommands: {stdout}"
        );
        let stderr = stderr_lossy(&output);
        assert!(stderr.is_empty(), "help must be quiet on stderr: {stderr}");
    }
}

#[test]
fn version_flag_exits_zero() {
    for flag in ["--version", "-V"] {
        let output = run_gate(&[flag]);
        assert_eq!(output.status.code(), Some(0), "flag {flag}");
        let stdout = stdout_lossy(&output);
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

    // Each row is one empty-fingerprint shape: the extra argv after the common
    // cache-key prefix and the exact diagnostic the CLI must emit.
    let cases: &[(&[&str], &str)] = &[
        // No fingerprint flags at all: the first required fingerprint is empty.
        (&[], "--gate-key must be a non-empty fingerprint"),
        // Supplying three of four still rejects the missing one
        // (`--binds-key` omitted).
        (
            &[
                "--gate-key",
                "gate",
                "--toolchain-key",
                "tc",
                "--scenarios-key",
                "sc",
            ],
            "--binds-key must be a non-empty fingerprint",
        ),
        // An explicitly empty value (`--gate-key ""`) is rejected too.
        (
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
            "--gate-key must be a non-empty fingerprint",
        ),
    ];

    for &(extra, want) in cases {
        let output = run_gate(&cache_key_args(&scenario, extra));
        assert_exit_code(&output, 2);
        let stderr = stderr_lossy(&output);
        assert!(
            stderr.contains(want),
            "expected `{want}` in stderr: {stderr}"
        );
    }
}

#[test]
fn cache_key_complete_fingerprints_mints_64_hex() {
    let tmp = TempDir::new("complete-fp");
    let scenario = tmp.path().join("001.sh");
    fs::write(&scenario, b"#!/bin/sh\nexit 0\n").expect("scenario");

    let output = run_gate(&cache_key_args(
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
    ));
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr={}",
        stderr_lossy(&output)
    );
    let key = stdout_lossy(&output).trim().to_string();
    assert_eq!(key.len(), 64, "key must be 64 hex chars: {key}");
    assert!(key.chars().all(|c| c.is_ascii_hexdigit()));

    // Changing one fingerprint changes the key (identity binding).
    let output2 = run_gate(&cache_key_args(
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
    ));
    assert!(output2.status.success());
    let key2 = stdout_lossy(&output2).trim().to_string();
    assert_ne!(key, key2);
}
