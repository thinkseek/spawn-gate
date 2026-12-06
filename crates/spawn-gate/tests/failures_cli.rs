//! End-to-end CLI tests for `spawn-gate classify-failures`.
//!
//! Pins the exact byte framing and exit-code contract that the cut-over
//! `scripts/rsi/gate.sh` helpers (`new_failures`, `crashed_lines`,
//! `failed_names`, `shared_failed`) rely on:
//!
//! - `new` / `crashed` emit LF-framed, first-seen-deduped lines;
//! - `names` emits the first five test names space-joined with **no trailing
//!   newline** (the shell `printf` framing);
//! - `shared` writes verbatim first-run `FAILED` lines to the destination and
//!   exits `0` iff that file is non-empty (shell `[ -s "$3" ]`); an empty
//!   but valid intersection exits `1` and still creates the empty dest.
//! - usage errors exit `2`; infrastructure I/O errors (unreadable inputs,
//!   unwritable destination) exit `3` and logs are decoded lossily so
//!   non-UTF-8 bytes never cause an I/O failure.

mod common;

use std::fs;
use std::path::Path;
use std::process::Output;

use common::{TempDir, assert_exit_code, assert_stderr_contains, run_gate as run};

/// Run `classify-failures <mode>` with the given input/destination paths.
/// Paths are rendered as lossy strings exactly like the CLI's argv intake.
fn classify(mode: &str, paths: &[&Path]) -> Output {
    let rendered: Vec<String> = paths
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let mut args: Vec<&str> = vec!["classify-failures", mode];
    args.extend(rendered.iter().map(String::as_str));
    run(&args)
}

#[test]
fn new_classifier_frames_dedupes_and_marks_missing_marker() {
    let tmp = TempDir::new("new");
    let red = tmp.write("main-red.txt", "FAILED main_only: x\nFAILED shared_t: y\n");
    let out1 = tmp.write(
        "cand1.log",
        "FAILED shared_t: candidate\nFAILED new_one: z\nFAILED new_one: dup\n",
    );
    let out2 = tmp.write("cand2.log", "no markers here\n");
    let out3 = tmp.write("cand3.log", "FAILED new_one: z\n");

    let out = classify("new", &[&red, &out1, &out2, &out3]);

    assert_exit_code(&out, 0);
    assert_eq!(out.stdout, b"new_one\n(no FAILED line)\n");
}

#[test]
fn new_classifier_empty_stream_when_all_failures_are_main_own() {
    let tmp = TempDir::new("new-empty");
    let red = tmp.write("red.txt", "FAILED shared_t: y\nFAILED main_only: x\n");
    let cand = tmp.write(
        "cand.log",
        "FAILED shared_t: candidate\nFAILED main_only: other\n",
    );

    let out = classify("new", &[&red, &cand]);
    assert_exit_code(&out, 0);
    assert!(
        out.stdout.is_empty(),
        "expected zero bytes, got {:?}",
        out.stdout
    );
}

#[test]
fn new_classifier_missing_files_exit_3() {
    let tmp = TempDir::new("new-io");
    let missing_red = tmp.join("no-red.txt");
    let cand = tmp.write("cand.log", "FAILED a: b\n");

    let out = classify("new", &[&missing_red, &cand]);
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot read");

    let red = tmp.write("red.txt", "FAILED a: b\n");
    let missing_out = tmp.join("no-out.log");
    let out = classify("new", &[&red, &missing_out]);
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot read");
}

#[test]
fn crashed_classifier_dedupes_full_lines_with_lf_framing() {
    let tmp = TempDir::new("crashed");
    let out1 = tmp.write(
        "run1.log",
        "CRASHED /tmp/t1: signal 6\nCRASHED /tmp/t2: abort\n",
    );
    let out2 = tmp.write(
        "run2.log",
        "CRASHED /tmp/t1: signal 6\nother\nCRASHED /tmp/t3: segv\n",
    );

    let out = classify("crashed", &[&out1, &out2]);
    assert_exit_code(&out, 0);
    assert_eq!(
        out.stdout,
        b"CRASHED /tmp/t1: signal 6\nCRASHED /tmp/t2: abort\nCRASHED /tmp/t3: segv\n"
    );
}

#[test]
fn crashed_requires_at_least_one_output() {
    let out = run(&["classify-failures", "crashed"]);
    assert_exit_code(&out, 2);
}

#[test]
fn names_preview_is_first_five_space_joined_without_trailing_newline() {
    let tmp = TempDir::new("names");
    let log = tmp.write(
        "cand.log",
        "noise\n\
         FAILED a: m1\n\
         FAILED weird:name: x\n\
         FAILED b: m2\n\
         FAILED c: m3\n\
         FAILED d: m4\n\
         FAILED e: m5\n\
         FAILED f: m6\n",
    );

    let out = classify("names", &[&log]);
    assert_exit_code(&out, 0);
    // Exactly five names; the `weird:name:` awk token loses one trailing
    // colon; no trailing LF (shell printf framing).
    assert_eq!(out.stdout, b"a weird:name b c d");
}

#[test]
fn names_argument_contract() {
    let tmp = TempDir::new("names-args");
    let log = tmp.write("one.log", "FAILED a: x\n");

    // No path.
    let out = run(&["classify-failures", "names"]);
    assert_exit_code(&out, 2);

    // Two paths (names takes exactly one).
    let two = tmp.write("two.log", "FAILED b: y\n");
    let out = classify("names", &[&log, &two]);
    assert_exit_code(&out, 2);

    // Unreadable file -> infrastructure exit 3 (fail closed).
    let out = classify("names", &[&tmp.join("missing.log")]);
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot read");
}

#[test]
fn shared_writes_verbatim_first_lines_and_exit_reflects_nonempty() {
    let tmp = TempDir::new("shared");
    let first = tmp.write(
        "first.log",
        "FAILED alpha: first message\nFAILED beta: b1\nFAILED alpha: duplicate\n",
    );
    let second = tmp.write("second.log", "FAILED alpha: base msg\nFAILED gamma: g\n");
    let dest = tmp.join("main-red");

    let out = classify("shared", &[&first, &second, &dest]);
    assert_exit_code(&out, 0);
    assert!(out.stdout.is_empty());
    // One selected line per shared test name, first-run verbatim, LF-framed.
    assert_eq!(fs::read(&dest).unwrap(), b"FAILED alpha: first message\n");
}

#[test]
fn shared_preserves_cr_in_verbatim_crlf_lines() {
    // Issue #475: the legacy awk `print $0` keeps the CR of a CRLF record;
    // the Rust port must write the same bytes to the destination.
    let tmp = TempDir::new("shared-crlf");
    let first = tmp.write(
        "first.log",
        b"FAILED alpha: first message\r\nFAILED beta: b1\r\n",
    );
    let second = tmp.write("second.log", b"FAILED alpha: base msg\r\n");
    let dest = tmp.join("main-red");

    let out = classify("shared", &[&first, &second, &dest]);
    assert_exit_code(&out, 0);
    assert_eq!(fs::read(&dest).unwrap(), b"FAILED alpha: first message\r\n");

    // `crashed` frames verbatim CRLF lines with the CR retained.
    let crashed = tmp.write("crashed.log", b"CRASHED /tmp/t1: signal 6\r\n");
    let out = classify("crashed", &[&crashed]);
    assert_exit_code(&out, 0);
    assert_eq!(out.stdout, b"CRASHED /tmp/t1: signal 6\r\n");

    // `names` uses awk space/tab field splitting: the test token of a
    // normal `FAILED name: msg\r` line is clean (CR is in the message).
    let names_log = tmp.write("names.log", b"FAILED crlf_test: boom\r\n");
    let out = classify("names", &[&names_log]);
    assert_exit_code(&out, 0);
    assert_eq!(out.stdout, b"crlf_test");
}

#[test]
fn shared_no_common_failure_creates_empty_dest_and_exits_1() {
    let tmp = TempDir::new("shared-empty");
    let first = tmp.write("first.log", "FAILED alpha: x\n");
    let second = tmp.write("second.log", "FAILED gamma: y\n");
    let dest = tmp.join("main-red");

    let out = classify("shared", &[&first, &second, &dest]);
    assert_exit_code(&out, 1);
    assert!(
        dest.exists(),
        "destination must still be created (shell redirect)"
    );
    assert_eq!(fs::read(&dest).unwrap(), b"");
}

#[test]
fn shared_argument_and_io_contracts() {
    let tmp = TempDir::new("shared-args");
    let first = tmp.write("first.log", "FAILED a: x\n");
    let second = tmp.write("second.log", "FAILED a: y\n");

    // Wrong arg counts -> 2 (missing destination; one extra path).
    let out = classify("shared", &[&first, &second]);
    assert_exit_code(&out, 2);
    let out = classify(
        "shared",
        &[&first, &second, &tmp.join("d1"), &tmp.join("extra")],
    );
    assert_exit_code(&out, 2);

    // Unreadable second input -> infrastructure exit 3 (never a silent empty
    // intersection that the shell could mistake for a disjoint flake).
    let out = classify(
        "shared",
        &[
            &tmp.write("f.log", "FAILED a: x\n"),
            &tmp.join("missing-second.log"),
            &tmp.join("d2"),
        ],
    );
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot read");

    // Destination parent missing -> create failure is infrastructure exit 3.
    let out = classify(
        "shared",
        &[
            &tmp.write("f2.log", "FAILED a: x\n"),
            &tmp.write("s2.log", "FAILED a: y\n"),
            &tmp.join("no-such-dir").join("dest"),
        ],
    );
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot create");

    // Destination is an existing directory -> File::create fails EISDIR -> 3.
    let dir_dest = tmp.mkdir("dest-is-dir");
    let out = classify(
        "shared",
        &[
            &tmp.write("f3.log", "FAILED a: x\n"),
            &tmp.write("s3.log", "FAILED a: y\n"),
            &dir_dest,
        ],
    );
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot create");
}

#[test]
fn crashed_classifier_missing_input_exits_3() {
    let tmp = TempDir::new("crashed-io");
    let out = classify("crashed", &[&tmp.join("missing-run.log")]);
    assert_exit_code(&out, 3);
    assert_stderr_contains(&out, "cannot read");
}

#[test]
fn classifiers_decode_non_utf8_logs_lossily_instead_of_failing() {
    let tmp = TempDir::new("non-utf8");
    // Invalid UTF-8 bytes ride along inside message text; the ASCII marker
    // and test token are intact and must still classify.
    let cand = tmp.write("cand.log", b"FAILED a: \xff\xfe bad bytes\n");

    // `names` extracts the token `a` with rc 0 and no trailing newline.
    let out = classify("names", &[&cand]);
    assert_exit_code(&out, 0);
    assert_eq!(out.stdout, b"a");

    // `new` against a red baseline that does not name `a` prints `a`.
    let red = tmp.write("red.txt", "FAILED other: baseline\n");
    let out = classify("new", &[&red, &cand]);
    assert_exit_code(&out, 0);
    assert_eq!(out.stdout, b"a\n");

    // `shared` intersects on `a` and writes the lossy first-run line verbatim
    // in framing (invalid bytes replaced by U+FFFD, not dropped or errored).
    let second = tmp.write("second.log", b"FAILED a: base \xc3\x28\n");
    let dest = tmp.join("shared-dest");
    let out = classify("shared", &[&cand, &second, &dest]);
    assert_exit_code(&out, 0);
    let written = fs::read(&dest).expect("dest written");
    let text = String::from_utf8_lossy(&written);
    assert!(
        text.starts_with("FAILED a: "),
        "unexpected dest bytes: {written:?}"
    );
    assert!(
        text.contains('\u{FFFD}'),
        "expected replacement char in {text:?}"
    );
}

#[test]
fn classify_unknown_and_missing_subcommand_exit_2() {
    // Missing mode, unknown mode (with the dispatcher naming it), and a bare
    // `new` with no inputs: the parent dispatcher must not treat the
    // classifier invocation as a gate run.
    let cases: &[(&[&str], Option<&str>)] = &[
        (&["classify-failures"], None),
        (&["classify-failures", "bogus"], Some("unknown subcommand")),
        (&["classify-failures", "new"], None),
    ];
    for &(args, needle) in cases {
        let out = run(args);
        assert_exit_code(&out, 2);
        if let Some(needle) = needle {
            assert_stderr_contains(&out, needle);
        }
    }
}
