//! End-to-end CLI tests for `spawn-gate cache-key --shell objective|listing`.
//!
//! These drive the compiled binary (`CARGO_BIN_EXE_spawn-gate`) and pin the
//! five authoritative legacy golden hashes captured from the live shell
//! reference generator
//! (`/data01/spawn-w3-gate-p2-work/parity/gen-key-vectors.sh`). The same
//! vectors are asserted at the library level in `src/cache.rs`; here they
//! prove the argv parsing, file ingestion and stdout framing that
//! `scripts/rsi/gate.sh` relies on after the Phase-2 cut-over.

mod common;

use std::process::Output;

use common::{TempDir, assert_exit_code, assert_stderr_contains, run_gate as run};

fn assert_hash_stdout(out: &Output, expected: &str) {
    assert!(
        out.status.success(),
        "expected rc0, got {:?}; stderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    // The CLI prints exactly `<sha256hex>\n` via println!.
    assert_eq!(
        out.stdout,
        format!("{expected}\n").into_bytes(),
        "stdout framing mismatch"
    );
}

fn assert_64_hex_stdout(out: &Output) {
    assert!(
        out.status.success(),
        "expected rc0; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let hash = stdout.trim_end_matches('\n');
    assert_eq!(hash.len(), 64, "hash must be 64 hex chars: {hash}");
    assert!(
        hash.chars().all(|c| c.is_ascii_hexdigit()),
        "hash must be hex: {hash}"
    );
}

fn rep(ch: char, n: usize) -> String {
    std::iter::repeat_n(ch, n).collect()
}

/// Common `cache-key --shell objective` argv in the legacy flag order.
#[allow(clippy::too_many_arguments)]
fn objective_argv<'a>(
    base: &'a str,
    scenario_blob: &'a str,
    gate_key: &'a str,
    toolchain_key: &'a str,
    scenarios_key: &'a str,
    binds_key: &'a str,
    deps_file: Option<&'a str>,
    runs_alone: bool,
) -> Vec<&'a str> {
    let mut args = vec![
        "cache-key",
        "--shell",
        "objective",
        "--base",
        base,
        "--scenario-blob",
        scenario_blob,
        "--gate-key",
        gate_key,
        "--toolchain-key",
        toolchain_key,
        "--scenarios-key",
        scenarios_key,
        "--binds-key",
        binds_key,
    ];
    if runs_alone {
        args.push("--runs-alone");
    }
    if let Some(deps) = deps_file {
        args.extend(["--deps-file", deps]);
    }
    args
}

/// Common `cache-key --shell listing` argv with the shared cargo/libtest
/// selector words used by the golden vectors.
fn listing_argv<'a>(
    base: &'a str,
    tree: &'a str,
    lock: &'a str,
    gate_key: &'a str,
    probe_file: &'a str,
) -> Vec<&'a str> {
    vec![
        "cache-key",
        "--shell",
        "listing",
        "--base",
        base,
        "--tree",
        tree,
        "--lock",
        lock,
        "--cargo-args",
        "test --quiet --workspace",
        "--libtest-args",
        "--list --format terse",
        "--gate-key",
        gate_key,
        "--probe-file",
        probe_file,
    ]
}

const PROBE: &str = "rustc 1.95.0 (abcdef0 2026-11-01)\n\
                     rustc: 0\n\
                     cargo 1.95.0 (xyz)\n\
                     cargo: 0\n\
                     PATH=/usr/bin:/bin\n\
                     HOME=/home/tiger\n\
                     LANG=C.UTF-8\n";

#[test]
fn objective_basic_matches_live_shell_hash() {
    let tmp = TempDir::new("obj-basic");
    let deps = tmp.write("deps.empty", b"");

    let ones = rep('1', 40);
    let aas = rep('a', 40);
    let b36 = rep('b', 36);
    let c36 = rep('c', 36);
    let d40 = rep('d', 40);
    let ees = rep('e', 40);
    let gate_key = format!("gate {b36} gate-bin-lib {c36} gate-bin-sha256 {d40}");

    let out = run(&objective_argv(
        &ones,
        &aas,
        &gate_key,
        "rustc-1.95.0-x86_64-unknown-linux-gnu",
        &ees,
        "none",
        Some(deps.to_str().unwrap()),
        false,
    ));

    assert_hash_stdout(
        &out,
        "ec15f34fc3442518079ec334a8f5fe709679493cb29a65982ec4299da3e577ae",
    );
}

#[test]
fn objective_alone_with_deps_matches_live_shell_hash() {
    let tmp = TempDir::new("obj-alone");
    let ones = rep('1', 40);
    let twos = rep('2', 40);
    let cc40 = rep('c', 40);
    let d36 = rep('d', 36);
    let ffs = rep('f', 40);
    let a_bind = rep('a', 40);
    let deps_content =
        format!("{ones} controller/helper.sh\n{twos} rsi/pg-url.sh\nmissing controller/gone.sh\n");
    let deps = tmp.write("deps.key.lines", deps_content.as_bytes());

    let out = run(&objective_argv(
        &twos,
        &cc40,
        &format!("gate {d36}"),
        "toolchain-fingerprint-xyz",
        &ffs,
        &a_bind,
        Some(deps.to_str().unwrap()),
        true,
    ));

    assert_hash_stdout(
        &out,
        "8711964eac0f9d52713476b4ca3af2b8f7f8dd8dd7599bb8c21b010e2ca7bcb9",
    );
}

#[test]
fn objective_dash_base_commit_matches_live_shell_hash() {
    let tmp = TempDir::new("obj-dash");
    let ones = rep('1', 40);
    let twos = rep('2', 40);
    let cc40 = rep('c', 40);
    let d36 = rep('d', 36);
    let ffs = rep('f', 40);
    let a_bind = rep('a', 40);
    let deps_content =
        format!("{ones} controller/helper.sh\n{twos} rsi/pg-url.sh\nmissing controller/gone.sh\n");
    let deps = tmp.write("deps.key.lines", deps_content.as_bytes());

    let out = run(&objective_argv(
        "-",
        &cc40,
        &format!("gate {d36}"),
        "toolchain-fingerprint-xyz",
        &ffs,
        &a_bind,
        Some(deps.to_str().unwrap()),
        false,
    ));

    assert_hash_stdout(
        &out,
        "440ba2dd06ac569d3071c5753ec949c08bdbb6f2690bdbbc8d1aacce7f3edc1f",
    );
}

#[test]
fn listing_basic_matches_live_shell_hash() {
    let tmp = TempDir::new("list-basic");
    let probe = tmp.write("listing-probe", PROBE.as_bytes());

    let ones = rep('1', 40);
    let threes = rep('3', 40);
    let fours = rep('4', 40);
    let b36 = rep('b', 36);
    let d36 = rep('d', 36);

    let out = run(&listing_argv(
        &ones,
        &threes,
        &fours,
        &format!("gate {b36} gate-bin-sha256 {d36}"),
        probe.to_str().unwrap(),
    ));

    assert_hash_stdout(
        &out,
        "cc1331f8106f90986fa33dd4e1f02fb151c468f0ebe5e2b8511ca46feec2ad5a",
    );
}

#[test]
fn listing_no_lock_matches_live_shell_hash() {
    let tmp = TempDir::new("list-no-lock");
    let probe = tmp.write("listing-probe", PROBE.as_bytes());

    let twos = rep('2', 40);
    let fives = rep('5', 40);

    let out = run(&listing_argv(
        &twos,
        &fives,
        "none",
        "gate z",
        probe.to_str().unwrap(),
    ));

    assert_hash_stdout(
        &out,
        "13a638640d8e65b489d6a125767f2b027d80e897ada2b3d547b9caabb0512f27",
    );
}

#[test]
fn shell_key_usage_and_io_errors_exit_2() {
    // Pure argv contract cases: no mode at all; unknown mode; objective
    // missing required flags (the diagnostic names the flag); unknown flag;
    // and a flag without its value.
    let cases: &[(&[&str], Option<&str>)] = &[
        (&["cache-key", "--shell"], None),
        (&["cache-key", "--shell", "v3"], None),
        (
            &["cache-key", "--shell", "objective", "--base", "abc"],
            Some("--scenario-blob"),
        ),
        (
            &[
                "cache-key",
                "--shell",
                "listing",
                "--base",
                "x",
                "--bogus",
                "y",
            ],
            None,
        ),
        (&["cache-key", "--shell", "listing", "--base"], None),
    ];
    for &(args, needle) in cases {
        let out = run(args);
        assert_exit_code(&out, 2);
        if let Some(needle) = needle {
            assert_stderr_contains(&out, needle);
        }
    }

    // Unreadable deps file is a usage-class error (exit 2), not a panic.
    // The scenario blob uses the validated git blob-id shape so the new
    // boundary validation passes and the run reaches the deps-file read.
    let tmp = TempDir::new("missing-deps");
    let missing = tmp.path().join("does-not-exist.deps");
    let blob40 = rep('a', 40);
    let out = run(&objective_argv(
        "1",
        &blob40,
        "g",
        "t",
        "s",
        "none",
        Some(missing.to_str().unwrap()),
        false,
    ));
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "read deps file");

    // Unreadable probe file likewise exits 2. This case keeps the short
    // cargo/libtest selector words from the original acceptance vector.
    let missing_probe = tmp.path().join("no-probe");
    let out = run(&[
        "cache-key",
        "--shell",
        "listing",
        "--base",
        "1",
        "--tree",
        "2",
        "--lock",
        "none",
        "--cargo-args",
        "test",
        "--libtest-args",
        "--list",
        "--gate-key",
        "g",
        "--probe-file",
        missing_probe.to_str().unwrap(),
    ]);
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "read probe file");
}

#[test]
fn shell_key_empty_optional_files_still_hashes() {
    // No --deps-file / --probe-file at all: empty streams are legal and the
    // command still emits a 64-hex hash on stdout. The scenario blob carries
    // the validated git blob-id shape (40 hex); the other key strings may be
    // empty at the direct CLI boundary.
    let blob = rep('a', 40);
    let out = run(&objective_argv("-", &blob, "", "", "", "", None, false));
    assert_64_hex_stdout(&out);
}

#[test]
fn shell_key_rejects_line_breaks_in_string_arguments() {
    // A newline in any interpolated key/value would forge extra envelope
    // lines; the direct CLI boundary rejects it with usage exit 2.
    let blob40 = rep('a', 40);
    let forged_base = "1111111111111111111111111111111111111111\nscenario forged";
    let out = run(&[
        "cache-key",
        "--shell",
        "objective",
        "--base",
        forged_base,
        "--scenario-blob",
        &blob40,
        "--gate-key",
        "g",
        "--toolchain-key",
        "t",
        "--scenarios-key",
        "s",
        "--binds-key",
        "none",
    ]);
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "must not contain a line break");

    // CR is rejected too, on the listing path's cargo selector.
    let base40 = rep('1', 40);
    let tree40 = rep('2', 40);
    let cr_cargo = "test --quiet\r--forged";
    let out = run(&[
        "cache-key",
        "--shell",
        "listing",
        "--base",
        &base40,
        "--tree",
        &tree40,
        "--lock",
        "none",
        "--cargo-args",
        cr_cargo,
        "--libtest-args",
        "--list",
        "--gate-key",
        "g",
    ]);
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "must not contain a line break");
}

#[test]
fn shell_key_validates_scenario_blob_hex() {
    // Malformed or wrong-length blob ids are usage errors at the boundary.
    let g40 = "g".repeat(40);
    let zero39 = "0".repeat(39);
    for bad_blob in ["not-hex!", "abc", &g40, &zero39] {
        let out = run(&[
            "cache-key",
            "--shell",
            "objective",
            "--scenario-blob",
            bad_blob,
        ]);
        assert_exit_code(&out, 2);
        assert_stderr_contains(&out, "--scenario-blob");
    }

    // A 64-hex SHA-256 blob id is accepted and the full envelope hashes.
    let blob64 = rep('b', 64);
    let base40 = rep('1', 40);
    let out = run(&objective_argv(
        &base40,
        &blob64,
        "gate-key",
        "toolchain",
        "scenarios",
        "none",
        None,
        false,
    ));
    assert_64_hex_stdout(&out);
}
