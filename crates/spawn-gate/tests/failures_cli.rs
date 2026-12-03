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

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spawn-gate-fail-cli-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, name: &str, content: &str) -> PathBuf {
        let p = self.path.join(name);
        fs::write(&p, content.as_bytes()).expect("write fixture");
        p
    }

    fn write_bytes(&self, name: &str, content: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        fs::write(&p, content).expect("write byte fixture");
        p
    }

    fn mkdir(&self, name: &str) -> PathBuf {
        let p = self.path.join(name);
        fs::create_dir_all(&p).expect("create fixture dir");
        p
    }

    fn path(&self, name: &str) -> PathBuf {
        self.path.join(name)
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
        .output()
        .expect("run spawn-gate binary")
}

fn run_paths(args: &[PathBuf]) -> Output {
    let strs: Vec<String> = args
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let refs: Vec<&str> = strs.iter().map(String::as_str).collect();
    run(&refs)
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

    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("new"),
        red,
        out1,
        out2,
        out3,
    ]);

    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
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

    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("new"),
        red,
        cand,
    ]);
    assert_eq!(out.status.code(), Some(0));
    assert!(
        out.stdout.is_empty(),
        "expected zero bytes, got {:?}",
        out.stdout
    );
}

#[test]
fn new_classifier_missing_files_exit_3() {
    let tmp = TempDir::new("new-io");
    let missing_red = tmp.path("no-red.txt");
    let cand = tmp.write("cand.log", "FAILED a: b\n");

    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("new"),
        missing_red,
        cand.clone(),
    ]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read"));

    let red = tmp.write("red.txt", "FAILED a: b\n");
    let missing_out = tmp.path("no-out.log");
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("new"),
        red,
        missing_out,
    ]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read"));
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

    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("crashed"),
        out1,
        out2,
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        out.stdout,
        b"CRASHED /tmp/t1: signal 6\nCRASHED /tmp/t2: abort\nCRASHED /tmp/t3: segv\n"
    );
}

#[test]
fn crashed_requires_at_least_one_output() {
    let out = run(&["classify-failures", "crashed"]);
    assert_eq!(out.status.code(), Some(2));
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

    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("names"),
        log,
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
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
    assert_eq!(out.status.code(), Some(2));

    // Two paths (names takes exactly one).
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("names"),
        log.clone(),
        tmp.write("two.log", "FAILED b: y\n"),
    ]);
    assert_eq!(out.status.code(), Some(2));

    // Unreadable file -> infrastructure exit 3 (fail closed).
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("names"),
        tmp.path("missing.log"),
    ]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read"));
}

#[test]
fn shared_writes_verbatim_first_lines_and_exit_reflects_nonempty() {
    let tmp = TempDir::new("shared");
    let first = tmp.write(
        "first.log",
        "FAILED alpha: first message\nFAILED beta: b1\nFAILED alpha: duplicate\n",
    );
    let second = tmp.write("second.log", "FAILED alpha: base msg\nFAILED gamma: g\n");
    let dest = tmp.path("main-red");

    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("shared"),
        first,
        second,
        dest.clone(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stdout.is_empty());
    // One selected line per shared test name, first-run verbatim, LF-framed.
    assert_eq!(fs::read(&dest).unwrap(), b"FAILED alpha: first message\n");
}

#[test]
fn shared_no_common_failure_creates_empty_dest_and_exits_1() {
    let tmp = TempDir::new("shared-empty");
    let first = tmp.write("first.log", "FAILED alpha: x\n");
    let second = tmp.write("second.log", "FAILED gamma: y\n");
    let dest = tmp.path("main-red");

    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("shared"),
        first,
        second,
        dest.clone(),
    ]);
    assert_eq!(out.status.code(), Some(1));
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

    // Wrong arg counts -> 2.
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("shared"),
        first.clone(),
        second.clone(),
    ]);
    assert_eq!(out.status.code(), Some(2));
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("shared"),
        first,
        second,
        tmp.path("d1"),
        tmp.path("extra"),
    ]);
    assert_eq!(out.status.code(), Some(2));

    // Unreadable second input -> infrastructure exit 3 (never a silent empty
    // intersection that the shell could mistake for a disjoint flake).
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("shared"),
        tmp.write("f.log", "FAILED a: x\n"),
        tmp.path("missing-second.log"),
        tmp.path("d2"),
    ]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read"));

    // Destination parent missing -> create failure is infrastructure exit 3.
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("shared"),
        tmp.write("f2.log", "FAILED a: x\n"),
        tmp.write("s2.log", "FAILED a: y\n"),
        tmp.path("no-such-dir").join("dest"),
    ]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot create"));

    // Destination is an existing directory -> File::create fails EISDIR -> 3.
    let dir_dest = tmp.mkdir("dest-is-dir");
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("shared"),
        tmp.write("f3.log", "FAILED a: x\n"),
        tmp.write("s3.log", "FAILED a: y\n"),
        dir_dest,
    ]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot create"));
}

#[test]
fn crashed_classifier_missing_input_exits_3() {
    let tmp = TempDir::new("crashed-io");
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("crashed"),
        tmp.path("missing-run.log"),
    ]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read"));
}

#[test]
fn classifiers_decode_non_utf8_logs_lossily_instead_of_failing() {
    let tmp = TempDir::new("non-utf8");
    // Invalid UTF-8 bytes ride along inside message text; the ASCII marker
    // and test token are intact and must still classify.
    let cand = tmp.write_bytes("cand.log", b"FAILED a: \xff\xfe bad bytes\n");

    // `names` extracts the token `a` with rc 0 and no trailing newline.
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("names"),
        cand.clone(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"a");

    // `new` against a red baseline that does not name `a` prints `a`.
    let red = tmp.write("red.txt", "FAILED other: baseline\n");
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("new"),
        red,
        cand.clone(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"a\n");

    // `shared` intersects on `a` and writes the lossy first-run line verbatim
    // in framing (invalid bytes replaced by U+FFFD, not dropped or errored).
    let second = tmp.write_bytes("second.log", b"FAILED a: base \xc3\x28\n");
    let dest = tmp.path("shared-dest");
    let out = run_paths(&[
        PathBuf::from("classify-failures"),
        PathBuf::from("shared"),
        cand,
        second,
        dest.clone(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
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
    let out = run(&["classify-failures"]);
    assert_eq!(out.status.code(), Some(2));

    let out = run(&["classify-failures", "bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown subcommand"));

    // The parent dispatcher must not treat the classifier as a gate run.
    let out = run(&["classify-failures", "new"]);
    assert_eq!(out.status.code(), Some(2));
}
