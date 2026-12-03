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
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

static SEQ: AtomicU64 = AtomicU64::new(0);

const BASE: &str = "1111111111111111111111111111111111111111";
const CAND: &str = "2222222222222222222222222222222222222222";
const SENTINEL: &str = "regression: check-tests.sh fails on the candidate";

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spawn-gate-emit-cli-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        fs::write(&p, bytes).expect("write fixture");
        p
    }

    fn write_str(&self, name: &str, content: &str) -> PathBuf {
        self.write(name, content.as_bytes())
    }

    fn path(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn dir(&self) -> &std::path::Path {
        &self.path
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
        // The harness environment must never leak a verdict destination.
        .env_remove("SPAWN_GATE_VERDICT")
        .output()
        .expect("run spawn-gate binary")
}

fn run_env(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(bin());
    cmd.args(args).env_remove("SPAWN_GATE_VERDICT");
    for (key, value) in envs {
        cmd.env(key, value);
    }
    cmd.output().expect("run spawn-gate binary")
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

// ---------------------------------------------------------------------------
// accepted / rejected
// ---------------------------------------------------------------------------

#[test]
fn accepted_minimal_exact_line_and_exit_0() {
    let out = run(&[
        "emit-verdict",
        "accepted",
        "--base",
        BASE,
        "--candidate",
        CAND,
    ]);
    assert_eq!(out.status.code(), Some(0));
    assert_json_line(
        &out,
        &format!(r#"{{"v":1,"verdict":"accepted","base":"{BASE}","candidate":"{CAND}"}}"#),
    );
}

#[test]
fn rejected_full_lists_exact_field_order_and_sentinel_parity() {
    let tmp = TempDir::new("rejected-full");
    let flakes = tmp.write_str("list-flakes", "flaky-001.sh\nflaky-002.sh\n");
    let passed = tmp.write_str("list-passed", "check-tests.sh\n");
    let reused = tmp.write_str("list-reused", "cached-001.sh\n");
    let validator = tmp.write_str("list-validator", "bad-validator.sh\n");
    let quarantined = tmp.write_str("list-quar", "quar-001.sh\n");
    let main_red = tmp.write_str("list-red-scenarios", "main-red-scenario.sh\n");

    let out = run(&[
        "emit-verdict",
        "rejected",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--reason",
        SENTINEL,
        "--metric",
        "METRIC w3_task ms=42",
        "--flakes-file",
        flakes.to_str().unwrap(),
        "--passed-file",
        passed.to_str().unwrap(),
        "--reused-file",
        reused.to_str().unwrap(),
        "--validator-defects-file",
        validator.to_str().unwrap(),
        "--quarantined-file",
        quarantined.to_str().unwrap(),
        "--main-red-file",
        main_red.to_str().unwrap(),
        "--base-check",
        "check-tests.sh",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let expected = format!(
        r#"{{"v":1,"verdict":"rejected","reason":"{SENTINEL}","metric":"METRIC w3_task ms=42","flakes":["flaky-001.sh","flaky-002.sh"],"passed":["check-tests.sh"],"reused":["cached-001.sh"],"validator_defects":["bad-validator.sh"],"quarantined":["quar-001.sh"],"base_check":"check-tests.sh","main_red_scenarios":["main-red-scenario.sh"],"base":"{BASE}","candidate":"{CAND}"}}"#
    );
    assert_json_line(&out, &expected);

    // decision.rs parity: the reason decodes to the exact sentinel that
    // crates/spawn-cli/src/gate/decision.rs compares with `reason.trim()`.
    let value: Value = serde_json::from_slice(&out.stdout[..out.stdout.len() - 1]).unwrap();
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
    let out = run(&[
        "emit-verdict",
        "rejected",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--reason",
        &reason,
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, rejected_stdout_with_token(&controls_token));

    // Quote escaping: check-"q".sh -> check-\"q\".sh
    let out = run(&[
        "emit-verdict",
        "rejected",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--reason",
        "check-\"q\".sh",
    ]);
    assert_eq!(
        out.stdout,
        rejected_stdout_with_token(b"check-\\\"q\\\".sh")
    );

    // Backslash escaping: a\b -> a\\b
    let out = run(&[
        "emit-verdict",
        "rejected",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--reason",
        "a\\b",
    ]);
    assert_eq!(out.stdout, rejected_stdout_with_token(b"a\\\\b"));

    // TAB -> backslash-t (two bytes).
    let out = run(&[
        "emit-verdict",
        "rejected",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--reason",
        "tab\there",
    ]);
    assert_eq!(out.stdout, rejected_stdout_with_token(b"tab\\there"));

    // LF -> backslash-n.
    let out = run(&[
        "emit-verdict",
        "rejected",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--reason",
        "line1\nline2",
    ]);
    assert_eq!(out.stdout, rejected_stdout_with_token(b"line1\\nline2"));

    // Mixed authoritative vector:
    // input  6d697820227122205c20780920790a7a
    // output 6d6978205c22715c22205c5c20785c7420795c6e7a
    let mixed_input = hex_decode("6d697820227122205c20780920790a7a");
    let mixed_token = hex_decode("6d6978205c22715c22205c5c20785c7420795c6e7a");
    let reason = String::from_utf8(mixed_input).unwrap();
    let out = run(&[
        "emit-verdict",
        "rejected",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--reason",
        &reason,
    ]);
    assert_eq!(out.stdout, rejected_stdout_with_token(&mixed_token));

    // UTF-8 and DEL pass through unchanged (serde does not escape U+007F).
    let out = run(&[
        "emit-verdict",
        "rejected",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--reason",
        "unicode-café-☃",
    ]);
    assert_eq!(
        out.stdout,
        rejected_stdout_with_token("unicode-café-☃".as_bytes())
    );
}

#[test]
fn control_chars_in_list_files_nul_and_vt_are_deleted() {
    let tmp = TempDir::new("list-controls");
    // Authoritative nul-pipe vector: 78 00 79 0b 7a -> xyz. NUL cannot ride
    // argv, so it arrives through a one-name list file read as bytes.
    let passed = tmp.write("passed-nul", &[0x78, 0x00, 0x79, 0x0b, 0x7a]);
    let out = run(&[
        "emit-verdict",
        "accepted",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--passed-file",
        passed.to_str().unwrap(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_json_line(
        &out,
        &format!(
            r#"{{"v":1,"verdict":"accepted","passed":["xyz"],"base":"{BASE}","candidate":"{CAND}"}}"#
        ),
    );

    // Blank lines are dropped; a line with controls is sanitized.
    let flakes = tmp.write(
        "flakes-controls",
        b"\nflaky\x01-one.sh\n\nflaky-two.sh\x0d\n",
    );
    let out = run(&[
        "emit-verdict",
        "accepted",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--flakes-file",
        flakes.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0));
    let value: Value = serde_json::from_slice(&out.stdout[..out.stdout.len() - 1]).unwrap();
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
fn host_fault_minimal_exact_bytes_exit_6() {
    let out = run(&[
        "emit-verdict",
        "host-fault",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "001.sh",
        "--on",
        "base",
        "--runs",
        "2",
        "--reason",
        "base run aborted",
    ]);
    assert_eq!(
        out.status.code(),
        Some(6),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_json_line(
        &out,
        &format!(
            r#"{{"v":1,"host_fault":true,"scenario":"001.sh","on":"base","runs":"2","reason":"base run aborted","base":"{BASE}","candidate":"{CAND}"}}"#
        ),
    );
}

#[test]
fn host_fault_full_exact_field_order_exit_6() {
    let tmp = TempDir::new("host-full");
    let failures = tmp.write_str(
        "failures.txt",
        "FAILED test_alpha: assertion failed\nFAILED test_beta: segfault at 0x0\n",
    );
    let validator = tmp.write_str("validator.list", "check-tests.sh\n");
    let main_red = tmp.write_str("red-scenarios.list", "009-red.sh\n");

    let out = run(&[
        "emit-verdict",
        "host-fault",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "002-task.sh",
        "--on",
        "candidate and base",
        "--runs",
        "1,1",
        "--reason",
        "both runs failed identically",
        "--failures-file",
        failures.to_str().unwrap(),
        "--evidence",
        "validator_defect",
        "--tree",
        "candidate",
        "--validator-defects-file",
        validator.to_str().unwrap(),
        "--base-check",
        "check-tests.sh",
        "--main-red-file",
        main_red.to_str().unwrap(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(6),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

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
    let out = run(&[
        "emit-verdict",
        "main-red",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "check-schema-upgrade.sh",
        "--runs",
        "1",
        "--failures-file",
        failures.to_str().unwrap(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(6),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let expected_default = format!(
        r#"{{"v":1,"host_fault":true,"scenario":"check-schema-upgrade.sh","on":"main","runs":"1","reason":"check-schema-upgrade.sh fails on the base twice (1), with the same failing tests: main is red on it, not a verdict on the candidate","failures":[{{"test":"test_schema_roundtrip","message":"assertion failed at schema.sql:42"}}],"base":"{BASE}","candidate":"{CAND}"}}"#
    );
    assert_json_line(&out, &expected_default);

    // Explicit --reason (the cut-over wrapper passes the identical template)
    // wins and is still JSON-escaped.
    let out = run(&[
        "emit-verdict",
        "main-red",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "check-schema-upgrade.sh",
        "--runs",
        "1",
        "--reason",
        "main is already red",
        "--failures-file",
        failures.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(6));
    let value: Value = serde_json::from_slice(&out.stdout[..out.stdout.len() - 1]).unwrap();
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

    let out = run(&[
        "emit-verdict",
        "main-red",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "s.sh",
        "--runs",
        "1",
        "--reason",
        "r",
        "--failures-file",
        failures.to_str().unwrap(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(6),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value: Value = serde_json::from_slice(&out.stdout[..out.stdout.len() - 1]).unwrap();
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
fn cannot_judge_minimal_exact_bytes_exit_6() {
    let out = run(&[
        "emit-verdict",
        "cannot-judge",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "001.sh",
        "--runs",
        "2",
    ]);
    assert_eq!(out.status.code(), Some(6));
    assert_json_line(
        &out,
        &format!(
            r#"{{"v":1,"cannot_judge":true,"scenario":"001.sh","runs":"2","base":"{BASE}","candidate":"{CAND}"}}"#
        ),
    );
}

#[test]
fn cannot_judge_full_with_jsonl_exact_bytes_exit_6() {
    let tmp = TempDir::new("cannot-full");
    let jsonl = tmp.write_str(
        "load-sensitive.jsonl",
        "{\"scenario\":\"002-load.sh\",\"runs\":\"loaded at 2 jobs at a time; 1 solo alone\",\"base\":\"base runs 2\",\"solo_ms\":1234,\"base_ms\":[1000,1100]}\n\
         {\"scenario\":\"003-load.sh\",\"runs\":\"1\",\"base\":\"1\",\"solo_ms\":900,\"base_ms\":[800]}\n",
    );
    let main_red = tmp.write_str("red.list", "009-red.sh\n");

    let out = run(&[
        "emit-verdict",
        "cannot-judge",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "001-task.sh",
        "--runs",
        "2",
        "--prerequisite",
        "bwrap",
        "--reason",
        "host slot timeout",
        "--load-sensitive-file",
        jsonl.to_str().unwrap(),
        "--base-check",
        "check-tests.sh",
        "--main-red-file",
        main_red.to_str().unwrap(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(6),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let expected = format!(
        r#"{{"v":1,"cannot_judge":true,"scenario":"001-task.sh","runs":"2","prerequisite":"bwrap","reason":"host slot timeout","load_sensitive":[{{"scenario":"002-load.sh","runs":"loaded at 2 jobs at a time; 1 solo alone","base":"base runs 2","solo_ms":1234,"base_ms":[1000,1100]}},{{"scenario":"003-load.sh","runs":"1","base":"1","solo_ms":900,"base_ms":[800]}}],"base_check":"check-tests.sh","main_red_scenarios":["009-red.sh"],"base":"{BASE}","candidate":"{CAND}"}}"#
    );
    assert_json_line(&out, &expected);
}

#[test]
fn cannot_judge_bad_jsonl_and_missing_file_exit_2() {
    let tmp = TempDir::new("cannot-bad");
    let bad = tmp.write_str("bad.jsonl", "{not json}\n");
    let out = run(&[
        "emit-verdict",
        "cannot-judge",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "s.sh",
        "--runs",
        "2",
        "--load-sensitive-file",
        bad.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid load-sensitive JSON"));

    let missing = tmp.path("missing.jsonl");
    let out = run(&[
        "emit-verdict",
        "cannot-judge",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "s.sh",
        "--runs",
        "2",
        "--load-sensitive-file",
        missing.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn no_room_slot_shape_exact_bytes_exit_5() {
    let out = run(&[
        "emit-verdict",
        "no-room",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--check",
        "host scenario slot",
        "--waited-ms",
        "30000",
        "--budget",
        "60000",
        "--scenario",
        "007-slot.sh",
    ]);
    assert_eq!(
        out.status.code(),
        Some(5),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_json_line(
        &out,
        &format!(
            r#"{{"v":1,"no_room":true,"check":"host scenario slot","waited_ms":30000,"budget":60000,"scenario":"007-slot.sh","base":"{BASE}","candidate":"{CAND}"}}"#
        ),
    );
}

#[test]
fn no_room_disk_fields_order_and_usage_errors() {
    let out = run(&[
        "emit-verdict",
        "no-room",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--free-kb",
        "1024",
        "--min-gb",
        "20",
        "--tmpdir",
        "/var/tmp/spawn",
    ]);
    assert_eq!(out.status.code(), Some(5));
    assert_json_line(
        &out,
        &format!(
            r#"{{"v":1,"no_room":true,"free_kb":1024,"min_gb":20,"tmpdir":"/var/tmp/spawn","base":"{BASE}","candidate":"{CAND}"}}"#
        ),
    );

    // Every kind requires base+candidate at the CLI boundary (the disk-only
    // preflight line stays shell-produced in gate.sh).
    let out = run(&["emit-verdict", "no-room", "--free-kb", "1"]);
    assert_eq!(out.status.code(), Some(2));

    // Non-numeric u64 flags.
    let out = run(&[
        "emit-verdict",
        "no-room",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--waited-ms",
        "soon",
    ]);
    assert_eq!(out.status.code(), Some(2));
}

// ---------------------------------------------------------------------------
// output destination / env / errors
// ---------------------------------------------------------------------------

#[test]
fn out_flag_writes_atomic_file_byte_identical_to_stdout() {
    let tmp = TempDir::new("out-flag");
    let verdict_path = tmp.path("verdict.json");

    let out = run(&[
        "emit-verdict",
        "accepted",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--out",
        verdict_path.to_str().unwrap(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let file_bytes = fs::read(&verdict_path).expect("verdict file written");
    assert_eq!(
        file_bytes, out.stdout,
        "file and stdout must be the same line+LF"
    );

    // Atomic rename leaves no temp siblings.
    let entries: Vec<String> = fs::read_dir(tmp.dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["verdict.json".to_string()]);
}

#[test]
fn spawn_gate_verdict_env_is_destination_and_out_flag_wins() {
    let tmp = TempDir::new("out-env");
    let env_path = tmp.path("env-verdict.json");
    let flag_path = tmp.path("flag-verdict.json");

    // No --out: SPAWN_GATE_VERDICT receives the line.
    let out = run_env(
        &[
            "emit-verdict",
            "rejected",
            "--base",
            BASE,
            "--candidate",
            CAND,
            "--reason",
            SENTINEL,
        ],
        &[("SPAWN_GATE_VERDICT", env_path.to_str().unwrap())],
    );
    assert_eq!(out.status.code(), Some(0));
    assert!(env_path.exists(), "env destination must be written");
    assert_eq!(fs::read(&env_path).unwrap(), out.stdout);

    // Explicit --out overrides the environment.
    let out = run_env(
        &[
            "emit-verdict",
            "accepted",
            "--base",
            BASE,
            "--candidate",
            CAND,
            "--out",
            flag_path.to_str().unwrap(),
        ],
        &[("SPAWN_GATE_VERDICT", env_path.to_str().unwrap())],
    );
    assert_eq!(out.status.code(), Some(0));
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
    let bad_out = tmp.path("no-such-dir").join("verdict.json");

    let out = run(&[
        "emit-verdict",
        "host-fault",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "s.sh",
        "--on",
        "base",
        "--runs",
        "1",
        "--reason",
        "fault",
        "--out",
        bad_out.to_str().unwrap(),
    ]);
    // P1-2: a failed verdict write is infrastructure rc3, never the fact's
    // own exit 6 (and never 0, which would let spawn-cli read a stale file).
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot write verdict"));
    // The fact line is still framed on stdout for diagnostics.
    assert!(out.stdout.starts_with(b"{\"v\":1,\"host_fault\":true"));
    // Nothing was written at the bad destination.
    assert!(!bad_out.exists());
}

#[test]
fn verdict_env_destination_write_failure_exits_3() {
    let tmp = TempDir::new("env-out-bad");
    let bad_env = tmp.path("no-such-dir").join("verdict.json");

    // `SPAWN_GATE_VERDICT` is the destination the shell exports and
    // spawn-cli reads; an unwritable parent must fail closed with rc3.
    let out = run_env(
        &[
            "emit-verdict",
            "accepted",
            "--base",
            BASE,
            "--candidate",
            CAND,
        ],
        &[("SPAWN_GATE_VERDICT", bad_env.to_str().unwrap())],
    );
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot write verdict"));
    assert!(out.stdout.starts_with(b"{\"v\":1,\"verdict\":\"accepted\""));
    assert!(!bad_env.exists());
}

#[test]
fn verdict_out_is_an_existing_directory_exits_3() {
    let tmp = TempDir::new("out-dir");
    let dir_dest = tmp.path("is-a-dir");
    fs::create_dir_all(&dir_dest).unwrap();

    let out = run(&[
        "emit-verdict",
        "accepted",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--out",
        dir_dest.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot write verdict"));
}

#[test]
fn emit_argument_errors_exit_2() {
    // No kind.
    let out = run(&["emit-verdict"]);
    assert_eq!(out.status.code(), Some(2));

    // Unknown kind.
    let out = run(&["emit-verdict", "bogus", "--base", BASE, "--candidate", CAND]);
    assert_eq!(out.status.code(), Some(2));

    // Unknown flag.
    let out = run(&[
        "emit-verdict",
        "accepted",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--nope",
        "x",
    ]);
    assert_eq!(out.status.code(), Some(2));

    // Flag without value.
    let out = run(&["emit-verdict", "accepted", "--base"]);
    assert_eq!(out.status.code(), Some(2));

    // Accepted missing --candidate.
    let out = run(&["emit-verdict", "accepted", "--base", BASE]);
    assert_eq!(out.status.code(), Some(2));

    // Host-fault missing required --reason.
    let out = run(&[
        "emit-verdict",
        "host-fault",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--scenario",
        "s",
        "--on",
        "base",
        "--runs",
        "1",
    ]);
    assert_eq!(out.status.code(), Some(2));

    // Missing list file.
    let tmp = TempDir::new("emit-missing-list");
    let out = run(&[
        "emit-verdict",
        "accepted",
        "--base",
        BASE,
        "--candidate",
        CAND,
        "--passed-file",
        tmp.path("absent.list").to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2));
}

// ---------------------------------------------------------------------------
// load-sensitive-record
// ---------------------------------------------------------------------------

#[test]
fn load_sensitive_record_exact_line_and_escaping() {
    let out = run(&[
        "load-sensitive-record",
        "--scenario",
        "002-load.sh",
        "--runs",
        "loaded at 2 jobs at a time; 1 solo alone",
        "--base",
        "base runs 2",
        "--solo-ms",
        "1234",
        "--base-ms",
        "1000,1100",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        out.stdout,
        br#"{"scenario":"002-load.sh","runs":"loaded at 2 jobs at a time; 1 solo alone","base":"base runs 2","solo_ms":1234,"base_ms":[1000,1100]}"#
            .iter()
            .chain(std::iter::once(&b'\n'))
            .copied()
            .collect::<Vec<u8>>()
    );

    // Empty --base-ms yields an empty array; a quoted scenario is escaped.
    let out = run(&[
        "load-sensitive-record",
        "--scenario",
        "a\"b",
        "--runs",
        "1",
        "--base",
        "",
        "--solo-ms",
        "0",
        "--base-ms",
        "",
    ]);
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        out.stdout,
        b"{\"scenario\":\"a\\\"b\",\"runs\":\"1\",\"base\":\"\",\"solo_ms\":0,\"base_ms\":[]}\n"
    );
}

#[test]
fn load_sensitive_record_argument_errors_exit_2() {
    let out = run(&["load-sensitive-record"]);
    assert_eq!(out.status.code(), Some(2));

    let out = run(&[
        "load-sensitive-record",
        "--scenario",
        "s.sh",
        "--runs",
        "1",
        "--base",
        "1",
        "--solo-ms",
        "fast",
    ]);
    assert_eq!(out.status.code(), Some(2));

    let out = run(&[
        "load-sensitive-record",
        "--scenario",
        "s.sh",
        "--runs",
        "1",
        "--base",
        "1",
        "--solo-ms",
        "10",
        "--base-ms",
        "1,x",
    ]);
    assert_eq!(out.status.code(), Some(2));

    let out = run(&[
        "load-sensitive-record",
        "--scenario",
        "s.sh",
        "--runs",
        "1",
        "--base",
        "1",
        "--solo-ms",
        "10",
        "--unknown",
        "x",
    ]);
    assert_eq!(out.status.code(), Some(2));

    // Missing required --solo-ms.
    let out = run(&[
        "load-sensitive-record",
        "--scenario",
        "s.sh",
        "--runs",
        "1",
        "--base",
        "1",
    ]);
    assert_eq!(out.status.code(), Some(2));
}
