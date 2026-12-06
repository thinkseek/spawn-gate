//! End-to-end CLI tests for `spawn-gate emit-verdict` and
//! `spawn-gate load-sensitive-record`.
//!
//! These pin the byte-exact v1 JSON lines, field order, RFC 8259 escaping
//! after the legacy control-character deletion, atomic `--out` writing,
//! `SPAWN_GATE_VERDICT` precedence and the fact exit codes (`0` accepted /
//! rejected, `5` no-room, `6` host-fault / main-red / cannot-judge; `2` for
//! usage errors; `3` when the verdict file cannot be written). The expected
//! literals are the same shell-shaped lines
//! `scripts/rsi/gate.sh` wrote and `crates/spawn-cli/src/gate/decision.rs`
//! / `facts.rs` read.

use std::fmt::Write as _;
use std::fs;
mod common;

use std::process::Output;

use serde_json::Value;

use common::{TempDir, assert_exit_code, assert_stderr_contains, json_stdout, spawn_gate_command};

const BASE: &str = "1111111111111111111111111111111111111111";
const CAND: &str = "2222222222222222222222222222222222222222";
const SENTINEL: &str = "regression: check-tests.sh fails on the candidate";

fn run(args: &[&str]) -> Output {
    spawn_gate_command()
        .args(args)
        // The harness environment must never leak a verdict destination.
        .env_remove("SPAWN_GATE_VERDICT")
        .output()
        .expect("run spawn-gate binary")
}

fn run_env(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = spawn_gate_command();
    cmd.args(args).env_remove("SPAWN_GATE_VERDICT");
    for (key, value) in envs {
        cmd.env(key, value);
    }
    cmd.output().expect("run spawn-gate binary")
}

/// Append `(flag, value)` pairs in CLI argv order to `args`.
fn push_pairs<'a>(args: &mut Vec<&'a str>, pairs: &[(&'a str, &'a str)]) {
    for &(flag, value) in pairs {
        args.push(flag);
        args.push(value);
    }
}

/// Run any `spawn-gate <subcommand>` with `(flag, value)` pairs flattened
/// into the interleaved argv shape the CLI parses.
fn run_cli_pairs(subcommand: &str, pairs: &[(&str, &str)]) -> Output {
    let mut args: Vec<&str> = vec![subcommand];
    push_pairs(&mut args, pairs);
    run(&args)
}

/// Run `emit-verdict <kind>` with the pinned `--base BASE --candidate CAND`
/// prefix plus the kind-specific `(flag, value)` pairs.
fn run_emit_pairs(kind: &str, pairs: &[(&str, &str)]) -> Output {
    let mut args: Vec<&str> = vec!["emit-verdict", kind, "--base", BASE, "--candidate", CAND];
    push_pairs(&mut args, pairs);
    run(&args)
}

/// Same as [`run_emit_pairs`] but with explicit environment variables
/// (used for the `SPAWN_GATE_VERDICT` destination precedence tests).
fn run_emit_pairs_env(kind: &str, pairs: &[(&str, &str)], envs: &[(&str, &str)]) -> Output {
    let mut args: Vec<&str> = vec!["emit-verdict", kind, "--base", BASE, "--candidate", CAND];
    push_pairs(&mut args, pairs);
    run_env(&args, envs)
}

fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => panic!("invalid hex nibble {b:#x}"),
    }
}

fn hex_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    (0..b.len())
        .step_by(2)
        .map(|i| hex_nibble(b[i]) * 16 + hex_nibble(b[i + 1]))
        .collect()
}

/// Full stdout bytes for a minimal rejected verdict whose reason token is
/// already the serialized JSON string-body bytes (escapes included).
fn rejected_stdout_with_token(token: &[u8]) -> Vec<u8> {
    let mut line = Vec::from("{\"v\":1,\"verdict\":\"rejected\",\"reason\":\"");
    line.extend_from_slice(token);
    line.extend_from_slice(
        format!("\",\"base\":\"{BASE}\",\"candidate\":\"{CAND}\"}}\n").as_bytes(),
    );
    line
}

fn assert_json_line(out: &Output, expected_line_without_lf: &str) {
    // Callers assert the fact exit code (0/5/6) themselves; this helper only
    // pins the exact stdout framing and bytes.
    assert_eq!(
        out.stdout,
        format!("{expected_line_without_lf}\n").into_bytes(),
        "stdout JSON line mismatch; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Assert an exact raw JSON line (no `v`:1 wrapper) plus its trailing LF.
fn assert_raw_json_line(out: &Output, line: &[u8]) {
    let mut expected = line.to_vec();
    expected.push(b'\n');
    assert_eq!(
        out.stdout,
        expected,
        "raw JSON line mismatch; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Wrap the verdict-specific field sequence (the fields before `base`) with
/// the pinned v1 framing and the common base/candidate tail, which are always
/// the final two fields in the byte-exact lines.
fn v1_line(fields: &str) -> String {
    format!(r#"{{"v":1,{fields},"base":"{BASE}","candidate":"{CAND}"}}"#)
}

// Minimal exact-byte cases shared by the accepted / host-fault /
// cannot-judge / no-room sections. One parenthesized row per original named
// test; the macro emits the exact inventory `#[test] fn <name>` with the
// shared body.
macro_rules! exact_verdict_line_case {
    (
        $(
            (
                $name:ident,
                $kind:literal,
                $exit:literal,
                [ $( ($flag:expr, $value:expr) ),* $(,)? ],
                $fields:literal
            )
        )*
    ) => {
        $(
            #[test]
            fn $name() {
                let out = run_emit_pairs($kind, &[ $( ($flag, $value) ),* ]);
                assert_exit_code(&out, $exit);
                assert_json_line(&out, &v1_line($fields));
            }
        )*
    };
}

exact_verdict_line_case! {
    (
        accepted_minimal_exact_line_and_exit_0,
        "accepted",
        0,
        [],
        r#""verdict":"accepted""#
    )
    (
        host_fault_minimal_exact_bytes_exit_6,
        "host-fault",
        6,
        [
            ("--scenario", "001.sh"),
            ("--on", "base"),
            ("--runs", "2"),
            ("--reason", "base run aborted"),
        ],
        r#""host_fault":true,"scenario":"001.sh","on":"base","runs":"2","reason":"base run aborted""#
    )
    (
        cannot_judge_minimal_exact_bytes_exit_6,
        "cannot-judge",
        6,
        [
            ("--scenario", "001.sh"),
            ("--runs", "2"),
        ],
        r#""cannot_judge":true,"scenario":"001.sh","runs":"2""#
    )
    (
        no_room_slot_shape_exact_bytes_exit_5,
        "no-room",
        5,
        [
            ("--check", "host scenario slot"),
            ("--waited-ms", "30000"),
            ("--budget", "60000"),
            ("--scenario", "007-slot.sh"),
        ],
        r#""no_room":true,"check":"host scenario slot","waited_ms":30000,"budget":60000,"scenario":"007-slot.sh""#
    )
}

/// Run each raw argv row and pin the usage-error exit code 2. Rows are
/// compact data cases (one malformed invocation per row, comments kept); the
/// shared expansion owns the identical exit assertion and diagnostic.
macro_rules! assert_usage_error_rows {
    (
        $(
            ( $args:expr )
        )*
    ) => {{
        let cases: &[&[&str]] = &[ $( $args ),* ];
        for args in cases {
            assert_eq!(
                run(args).status.code(),
                Some(2),
                "usage error expected for args {args:?}"
            );
        }
    }};
}

// ---------------------------------------------------------------------------
// accepted / rejected
// ---------------------------------------------------------------------------

#[test]
fn rejected_full_lists_exact_field_order_and_sentinel_parity() {
    let tmp = TempDir::new("rejected-full");
    let flakes = tmp.write_str("list-flakes", "flaky-001.sh\nflaky-002.sh\n");
    let passed = tmp.write_str("list-passed", "check-tests.sh\n");
    let reused = tmp.write_str("list-reused", "cached-001.sh\n");
    let validator = tmp.write_str("list-validator", "bad-validator.sh\n");
    let quarantined = tmp.write_str("list-quar", "quar-001.sh\n");
    let main_red = tmp.write_str("list-red-scenarios", "main-red-scenario.sh\n");

    let out = run_emit_pairs(
        "rejected",
        &[
            ("--reason", SENTINEL),
            ("--metric", "METRIC w3_task ms=42"),
            ("--flakes-file", flakes.to_str().unwrap()),
            ("--passed-file", passed.to_str().unwrap()),
            ("--reused-file", reused.to_str().unwrap()),
            ("--validator-defects-file", validator.to_str().unwrap()),
            ("--quarantined-file", quarantined.to_str().unwrap()),
            ("--main-red-file", main_red.to_str().unwrap()),
            ("--base-check", "check-tests.sh"),
        ],
    );
    assert_exit_code(&out, 0);

    let expected = format!(
        r#"{{"v":1,"verdict":"rejected","reason":"{SENTINEL}","metric":"METRIC w3_task ms=42","flakes":["flaky-001.sh","flaky-002.sh"],"passed":["check-tests.sh"],"reused":["cached-001.sh"],"validator_defects":["bad-validator.sh"],"quarantined":["quar-001.sh"],"base_check":"check-tests.sh","main_red_scenarios":["main-red-scenario.sh"],"base":"{BASE}","candidate":"{CAND}"}}"#
    );
    assert_json_line(&out, &expected);

    // decision.rs parity: the reason decodes to the exact sentinel that
    // crates/spawn-cli/src/gate/decision.rs compares with `reason.trim()`.
    let value = json_stdout(&out);
    assert_eq!(value["verdict"], "rejected");
    assert_eq!(value["reason"].as_str(), Some(SENTINEL));
    assert_eq!(value["base"].as_str(), Some(BASE));
    assert_eq!(value["candidate"].as_str(), Some(CAND));
}

#[test]
fn reason_escaping_matches_legacy_json_string_vectors() {
    // Authoritative vector from gen-json-controls.sh:
    // input bytes 61 01 62 07 63 08 64 09 65 0a 66 0b 67 0d 68 1f 69 7f 6a
    // -> JSON body token hex 616263645c74655c6e666768697f6a.
    let controls_input = hex_decode("6101620763086409650a660b670d681f697f6a");
    let controls_token = hex_decode("616263645c74655c6e666768697f6a");
    let reason = String::from_utf8(controls_input).unwrap();
    let out = run_emit_pairs("rejected", &[("--reason", &reason)]);
    assert_exit_code(&out, 0);
    assert_eq!(out.stdout, rejected_stdout_with_token(&controls_token));

    // The remaining legacy escaping vectors. Each row is (reason bytes
    // delivered through `--reason`, expected serialized JSON string-body
    // token bytes); the shared body runs the binary and pins exact bytes.
    let vectors: Vec<(Vec<u8>, Vec<u8>)> = vec![
        // Quote escaping: check-"q".sh -> check-\"q\".sh
        (b"check-\"q\".sh".to_vec(), b"check-\\\"q\\\".sh".to_vec()),
        // Backslash escaping: a\b -> a\\b
        (b"a\\b".to_vec(), b"a\\\\b".to_vec()),
        // TAB -> backslash-t (two bytes).
        (b"tab\there".to_vec(), b"tab\\there".to_vec()),
        // LF -> backslash-n.
        (b"line1\nline2".to_vec(), b"line1\\nline2".to_vec()),
        // Mixed authoritative vector:
        // input  6d697820227122205c20780920790a7a
        // output 6d6978205c22715c22205c5c20785c7420795c6e7a
        (
            hex_decode("6d697820227122205c20780920790a7a"),
            hex_decode("6d6978205c22715c22205c5c20785c7420795c6e7a"),
        ),
        // UTF-8 and DEL pass through unchanged (serde does not escape U+007F).
        (
            "unicode-café-☃".as_bytes().to_vec(),
            "unicode-café-☃".as_bytes().to_vec(),
        ),
    ];
    for (reason_bytes, token) in &vectors {
        let reason = std::str::from_utf8(reason_bytes).unwrap();
        let out = run_emit_pairs("rejected", &[("--reason", reason)]);
        assert_eq!(out.stdout, rejected_stdout_with_token(token));
    }
}

#[test]
fn control_chars_in_list_files_nul_and_vt_are_deleted() {
    let tmp = TempDir::new("list-controls");
    // Authoritative nul-pipe vector: 78 00 79 0b 7a -> xyz. NUL cannot ride
    // argv, so it arrives through a one-name list file read as bytes.
    let passed = tmp.write("passed-nul", [0x78, 0x00, 0x79, 0x0b, 0x7a]);
    let out = run_emit_pairs("accepted", &[("--passed-file", passed.to_str().unwrap())]);
    assert_exit_code(&out, 0);
    assert_json_line(&out, &v1_line(r#""verdict":"accepted","passed":["xyz"]"#));

    // Blank lines are dropped; a line with controls is sanitized.
    let flakes = tmp.write(
        "flakes-controls",
        b"\nflaky\x01-one.sh\n\nflaky-two.sh\x0d\n",
    );
    let out = run_emit_pairs("accepted", &[("--flakes-file", flakes.to_str().unwrap())]);
    assert_exit_code(&out, 0);
    let value = json_stdout(&out);
    assert_eq!(
        value["flakes"],
        Value::Array(vec![
            Value::String("flaky-one.sh".into()),
            Value::String("flaky-two.sh".into())
        ])
    );
}

// ---------------------------------------------------------------------------
// host-fault / main-red
// ---------------------------------------------------------------------------

#[test]
fn host_fault_full_exact_field_order_exit_6() {
    let tmp = TempDir::new("host-full");
    let failures = tmp.write_str(
        "failures.txt",
        "FAILED test_alpha: assertion failed\nFAILED test_beta: segfault at 0x0\n",
    );
    let validator = tmp.write_str("validator.list", "check-tests.sh\n");
    let main_red = tmp.write_str("red-scenarios.list", "009-red.sh\n");

    let out = run_emit_pairs(
        "host-fault",
        &[
            ("--scenario", "002-task.sh"),
            ("--on", "candidate and base"),
            ("--runs", "1,1"),
            ("--reason", "both runs failed identically"),
            ("--failures-file", failures.to_str().unwrap()),
            ("--evidence", "validator_defect"),
            ("--tree", "candidate"),
            ("--validator-defects-file", validator.to_str().unwrap()),
            ("--base-check", "check-tests.sh"),
            ("--main-red-file", main_red.to_str().unwrap()),
        ],
    );
    assert_exit_code(&out, 6);

    let expected = format!(
        r#"{{"v":1,"host_fault":true,"scenario":"002-task.sh","on":"candidate and base","runs":"1,1","reason":"both runs failed identically","failures":[{{"test":"test_alpha","message":"assertion failed"}},{{"test":"test_beta","message":"segfault at 0x0"}}],"evidence":"validator_defect","tree":"candidate","validator_defects":["check-tests.sh"],"base_check":"check-tests.sh","main_red_scenarios":["009-red.sh"],"base":"{BASE}","candidate":"{CAND}"}}"#
    );
    assert_json_line(&out, &expected);
}

#[test]
fn main_red_default_template_explicit_reason_and_failures() {
    let tmp = TempDir::new("main-red");
    let failures = tmp.write_str(
        "main-red.fail",
        "FAILED test_schema_roundtrip: assertion failed at schema.sql:42\n",
    );

    // Default reason template is built by the CLI when --reason is absent.
    let out = run_emit_pairs(
        "main-red",
        &[
            ("--scenario", "check-schema-upgrade.sh"),
            ("--runs", "1"),
            ("--failures-file", failures.to_str().unwrap()),
        ],
    );
    assert_exit_code(&out, 6);
    let expected_default = format!(
        r#"{{"v":1,"host_fault":true,"scenario":"check-schema-upgrade.sh","on":"main","runs":"1","reason":"check-schema-upgrade.sh fails on the base twice (1), with the same failing tests: main is red on it, not a verdict on the candidate","failures":[{{"test":"test_schema_roundtrip","message":"assertion failed at schema.sql:42"}}],"base":"{BASE}","candidate":"{CAND}"}}"#
    );
    assert_json_line(&out, &expected_default);

    // Explicit --reason (the cut-over wrapper passes the identical template)
    // wins and is still JSON-escaped.
    let out = run_emit_pairs(
        "main-red",
        &[
            ("--scenario", "check-schema-upgrade.sh"),
            ("--runs", "1"),
            ("--reason", "main is already red"),
            ("--failures-file", failures.to_str().unwrap()),
        ],
    );
    assert_exit_code(&out, 6);
    let value = json_stdout(&out);
    assert_eq!(value["on"], "main");
    assert_eq!(value["reason"], "main is already red");
    assert!(value.get("evidence").is_none());
    assert!(value.get("tree").is_none());
    assert!(value.get("validator_defects").is_none());
    assert_eq!(value["failures"][0]["test"], "test_schema_roundtrip");
}

#[test]
fn main_red_failures_capped_at_20_and_non_failed_lines_filtered() {
    let tmp = TempDir::new("main-red-cap");
    let mut content = String::new();
    for i in 0..25 {
        let _ = writeln!(content, "FAILED test_{i:02}: message {i}");
    }
    content.push_str("some build noise\n");
    content.push_str("FAILED test_after_noise: kept\n");
    let failures = tmp.write_str("many.fail", &content);

    let out = run_emit_pairs(
        "main-red",
        &[
            ("--scenario", "s.sh"),
            ("--runs", "1"),
            ("--reason", "r"),
            ("--failures-file", failures.to_str().unwrap()),
        ],
    );
    assert_exit_code(&out, 6);
    let value = json_stdout(&out);
    let arr = value["failures"].as_array().unwrap();
    // `head -n 20` semantics: only the first 20 parsed FAILED records.
    assert_eq!(arr.len(), 20);
    assert_eq!(arr[0]["test"], "test_00");
    assert_eq!(arr[19]["test"], "test_19");
}

// ---------------------------------------------------------------------------
// cannot-judge / no-room
// ---------------------------------------------------------------------------

#[test]
fn cannot_judge_full_with_jsonl_exact_bytes_exit_6() {
    let tmp = TempDir::new("cannot-full");
    let jsonl = tmp.write_str(
        "load-sensitive.jsonl",
        "{\"scenario\":\"002-load.sh\",\"runs\":\"loaded at 2 jobs at a time; 1 solo alone\",\"base\":\"base runs 2\",\"solo_ms\":1234,\"base_ms\":[1000,1100]}\n\
         {\"scenario\":\"003-load.sh\",\"runs\":\"1\",\"base\":\"1\",\"solo_ms\":900,\"base_ms\":[800]}\n",
    );
    let main_red = tmp.write_str("red.list", "009-red.sh\n");

    let out = run_emit_pairs(
        "cannot-judge",
        &[
            ("--scenario", "001-task.sh"),
            ("--runs", "2"),
            ("--prerequisite", "bwrap"),
            ("--reason", "host slot timeout"),
            ("--load-sensitive-file", jsonl.to_str().unwrap()),
            ("--base-check", "check-tests.sh"),
            ("--main-red-file", main_red.to_str().unwrap()),
        ],
    );
    assert_exit_code(&out, 6);

    let expected = format!(
        r#"{{"v":1,"cannot_judge":true,"scenario":"001-task.sh","runs":"2","prerequisite":"bwrap","reason":"host slot timeout","load_sensitive":[{{"scenario":"002-load.sh","runs":"loaded at 2 jobs at a time; 1 solo alone","base":"base runs 2","solo_ms":1234,"base_ms":[1000,1100]}},{{"scenario":"003-load.sh","runs":"1","base":"1","solo_ms":900,"base_ms":[800]}}],"base_check":"check-tests.sh","main_red_scenarios":["009-red.sh"],"base":"{BASE}","candidate":"{CAND}"}}"#
    );
    assert_json_line(&out, &expected);
}

#[test]
fn cannot_judge_bad_jsonl_and_missing_file_exit_2() {
    let tmp = TempDir::new("cannot-bad");
    let bad = tmp.write_str("bad.jsonl", "{not json}\n");
    let out = run_emit_pairs(
        "cannot-judge",
        &[
            ("--scenario", "s.sh"),
            ("--runs", "2"),
            ("--load-sensitive-file", bad.to_str().unwrap()),
        ],
    );
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "invalid load-sensitive JSON");

    let missing = tmp.join("missing.jsonl");
    let out = run_emit_pairs(
        "cannot-judge",
        &[
            ("--scenario", "s.sh"),
            ("--runs", "2"),
            ("--load-sensitive-file", missing.to_str().unwrap()),
        ],
    );
    assert_exit_code(&out, 2);
}

#[test]
fn no_room_disk_fields_order_and_usage_errors() {
    let out = run_emit_pairs(
        "no-room",
        &[
            ("--free-kb", "1024"),
            ("--min-gb", "20"),
            ("--tmpdir", "/var/tmp/spawn"),
        ],
    );
    assert_exit_code(&out, 5);
    assert_json_line(
        &out,
        &v1_line(r#""no_room":true,"free_kb":1024,"min_gb":20,"tmpdir":"/var/tmp/spawn""#),
    );

    // Every kind requires base+candidate at the CLI boundary (the disk-only
    // preflight line stays shell-produced in gate.sh). This invocation
    // deliberately omits them and must fail at the boundary with rc2.
    assert_exit_code(&run(&["emit-verdict", "no-room", "--free-kb", "1"]), 2);

    // Non-numeric u64 flags.
    let out = run_emit_pairs("no-room", &[("--waited-ms", "soon")]);
    assert_exit_code(&out, 2);
}

#[test]
fn no_room_rejects_incomplete_or_ambiguous_shapes_at_cli_boundary() {
    // No evidence fields at all: neither the disk trio nor the slot shape.
    let out = run(&[
        "emit-verdict",
        "no-room",
        "--base",
        BASE,
        "--candidate",
        CAND,
    ]);
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "provide either the disk shortfall fields");

    // A partial disk trio is rejected (all three must travel together).
    let out = run_emit_pairs("no-room", &[("--free-kb", "1024"), ("--min-gb", "20")]);
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "requires all of");

    // The slot marker without its measured waited/budget fields.
    let out = run_emit_pairs(
        "no-room",
        &[("--check", "host scenario slot"), ("--scenario", "007.sh")],
    );
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "shape requires --waited-ms and --budget");

    // The slot shape must not mix in disk shortfall fields.
    let out = run_emit_pairs(
        "no-room",
        &[
            ("--check", "host scenario slot"),
            ("--waited-ms", "1000"),
            ("--budget", "60000"),
            ("--free-kb", "1"),
        ],
    );
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "must not carry disk shortfall fields");

    // An unknown check name is not a recognized no-room shape.
    let out = run_emit_pairs("no-room", &[("--check", "some other check")]);
    assert_exit_code(&out, 2);
    assert_stderr_contains(&out, "unsupported --check");

    // A complete disk shape still exits 5 and a complete slot shape still
    // exits 5 (the two production call shapes).
    let disk = run_emit_pairs(
        "no-room",
        &[
            ("--free-kb", "2048"),
            ("--min-gb", "10"),
            ("--tmpdir", "/data01/tmp"),
        ],
    );
    assert_exit_code(&disk, 5);
    let slot = run_emit_pairs(
        "no-room",
        &[
            ("--check", "host scenario slot"),
            ("--waited-ms", "1234"),
            ("--budget", "60000"),
            ("--scenario", "009-slot.sh"),
        ],
    );
    assert_exit_code(&slot, 5);
}

// ---------------------------------------------------------------------------
// output destination / env / errors
// ---------------------------------------------------------------------------

#[test]
fn out_flag_writes_atomic_file_byte_identical_to_stdout() {
    let tmp = TempDir::new("out-flag");
    let verdict_path = tmp.join("verdict.json");

    let out = run_emit_pairs("accepted", &[("--out", verdict_path.to_str().unwrap())]);
    assert_exit_code(&out, 0);

    let file_bytes = fs::read(&verdict_path).expect("verdict file written");
    assert_eq!(
        file_bytes, out.stdout,
        "file and stdout must be the same line+LF"
    );

    // Atomic rename leaves no temp siblings.
    let entries: Vec<String> = fs::read_dir(tmp.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["verdict.json".to_string()]);
}

#[test]
fn spawn_gate_verdict_env_is_destination_and_out_flag_wins() {
    let tmp = TempDir::new("out-env");
    let env_path = tmp.join("env-verdict.json");
    let flag_path = tmp.join("flag-verdict.json");

    // No --out: SPAWN_GATE_VERDICT receives the line.
    let out = run_emit_pairs_env(
        "rejected",
        &[("--reason", SENTINEL)],
        &[("SPAWN_GATE_VERDICT", env_path.to_str().unwrap())],
    );
    assert_exit_code(&out, 0);
    assert!(env_path.exists(), "env destination must be written");
    assert_eq!(fs::read(&env_path).unwrap(), out.stdout);

    // Explicit --out overrides the environment.
    let out = run_emit_pairs_env(
        "accepted",
        &[("--out", flag_path.to_str().unwrap())],
        &[("SPAWN_GATE_VERDICT", env_path.to_str().unwrap())],
    );
    assert_exit_code(&out, 0);
    assert!(flag_path.exists());
    assert_eq!(fs::read(&flag_path).unwrap(), out.stdout);
    // The env path keeps the previous rejected line untouched.
    let env_bytes = fs::read(&env_path).unwrap();
    let env_value: Value = serde_json::from_slice(&env_bytes[..env_bytes.len() - 1]).unwrap();
    assert_eq!(env_value["verdict"], "rejected");
}

#[test]
fn out_write_failure_exits_3_but_still_prints_fact_line() {
    let tmp = TempDir::new("out-bad");
    let bad_out = tmp.join("no-such-dir").join("verdict.json");

    let out = run_emit_pairs(
        "host-fault",
        &[
            ("--scenario", "s.sh"),
            ("--on", "base"),
            ("--runs", "1"),
            ("--reason", "fault"),
            ("--out", bad_out.to_str().unwrap()),
        ],
    );
    // P1-2: a failed verdict write is infrastructure rc3, never the fact's
    // own exit 6 (and never 0, which would let spawn-cli read a stale file).
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot write verdict");
    // The fact line is still framed on stdout for diagnostics.
    assert!(out.stdout.starts_with(b"{\"v\":1,\"host_fault\":true"));
    // Nothing was written at the bad destination.
    assert!(!bad_out.exists());
}

#[test]
fn verdict_env_destination_write_failure_exits_3() {
    let tmp = TempDir::new("env-out-bad");
    let bad_env = tmp.join("no-such-dir").join("verdict.json");

    // `SPAWN_GATE_VERDICT` is the destination the shell exports and
    // spawn-cli reads; an unwritable parent must fail closed with rc3.
    let out = run_emit_pairs_env(
        "accepted",
        &[],
        &[("SPAWN_GATE_VERDICT", bad_env.to_str().unwrap())],
    );
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot write verdict");
    assert!(out.stdout.starts_with(b"{\"v\":1,\"verdict\":\"accepted\""));
    assert!(!bad_env.exists());
}

#[test]
fn verdict_out_is_an_existing_directory_exits_3() {
    let tmp = TempDir::new("out-dir");
    let dir_dest = tmp.join("is-a-dir");
    fs::create_dir_all(&dir_dest).unwrap();

    let out = run_emit_pairs("accepted", &[("--out", dir_dest.to_str().unwrap())]);
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot write verdict");
}

#[test]
fn emit_argument_errors_exit_2() {
    let tmp = TempDir::new("emit-missing-list");
    let absent_path = tmp.join("absent.list");
    let absent_list = absent_path.to_str().unwrap();

    // Every row is one CLI boundary violation; each invocation must fail
    // with the usage-error exit code 2 before any verdict is emitted. The
    // argv is kept raw here because several rows omit required values.
    assert_usage_error_rows! {
        // No kind.
        ( &["emit-verdict"] )
        // Unknown kind.
        ( &["emit-verdict", "bogus", "--base", BASE, "--candidate", CAND] )
        // Unknown flag.
        ( &["emit-verdict", "accepted", "--base", BASE, "--candidate", CAND, "--nope", "x"] )
        // Flag without value.
        ( &["emit-verdict", "accepted", "--base"] )
        // Accepted missing --candidate.
        ( &["emit-verdict", "accepted", "--base", BASE] )
        // Host-fault missing required --reason.
        ( &["emit-verdict", "host-fault", "--base", BASE, "--candidate", CAND, "--scenario", "s", "--on", "base", "--runs", "1"] )
        // Missing list file.
        ( &["emit-verdict", "accepted", "--base", BASE, "--candidate", CAND, "--passed-file", absent_list] )
    }
}

// ---------------------------------------------------------------------------
// load-sensitive-record
// ---------------------------------------------------------------------------

#[test]
fn load_sensitive_record_exact_line_and_escaping() {
    let out = run_cli_pairs(
        "load-sensitive-record",
        &[
            ("--scenario", "002-load.sh"),
            ("--runs", "loaded at 2 jobs at a time; 1 solo alone"),
            ("--base", "base runs 2"),
            ("--solo-ms", "1234"),
            ("--base-ms", "1000,1100"),
        ],
    );
    assert_exit_code(&out, 0);
    assert_raw_json_line(
        &out,
        br#"{"scenario":"002-load.sh","runs":"loaded at 2 jobs at a time; 1 solo alone","base":"base runs 2","solo_ms":1234,"base_ms":[1000,1100]}"#,
    );

    // Empty --base-ms yields an empty array; a quoted scenario is escaped.
    let out = run_cli_pairs(
        "load-sensitive-record",
        &[
            ("--scenario", "a\"b"),
            ("--runs", "1"),
            ("--base", ""),
            ("--solo-ms", "0"),
            ("--base-ms", ""),
        ],
    );
    assert_exit_code(&out, 0);
    assert_eq!(
        out.stdout,
        b"{\"scenario\":\"a\\\"b\",\"runs\":\"1\",\"base\":\"\",\"solo_ms\":0,\"base_ms\":[]}\n"
    );
}

#[test]
fn load_sensitive_record_argument_errors_exit_2() {
    // Raw argv rows: each is one malformed `load-sensitive-record` invocation
    // that must hit the usage-error exit code 2.
    assert_usage_error_rows! {
        ( &["load-sensitive-record"] )
        // Non-numeric --solo-ms.
        ( &["load-sensitive-record", "--scenario", "s.sh", "--runs", "1", "--base", "1", "--solo-ms", "fast"] )
        // Non-numeric entry in --base-ms.
        ( &["load-sensitive-record", "--scenario", "s.sh", "--runs", "1", "--base", "1", "--solo-ms", "10", "--base-ms", "1,x"] )
        // Unknown flag.
        ( &["load-sensitive-record", "--scenario", "s.sh", "--runs", "1", "--base", "1", "--solo-ms", "10", "--unknown", "x"] )
        // Missing required --solo-ms.
        ( &["load-sensitive-record", "--scenario", "s.sh", "--runs", "1", "--base", "1"] )
    }
}
