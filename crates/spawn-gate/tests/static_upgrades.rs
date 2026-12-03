//! Integration coverage for the P0/P1 static-check upgrades (`#386`):
//! CR/LF path rejection, symlink-aware watched-input audit, structural TOML
//! build-key detection with fail-closed malformed manifests, and
//! lexer-safe crate-lint extraction.

#![allow(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use spawn_gate::{StaticCheckInput, StaticCheckStage, StaticRejection, run_static_checks};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spawn-gate-upgrades-{prefix}-{}-{id}",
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

fn write_file(root: &Path, rel: &str, content: &[u8]) {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(&full, content).expect("write file");
}

fn run_gate(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spawn-gate"))
        .args(args)
        .output()
        .expect("run spawn-gate binary")
}

/// Run the build-keys stage over a candidate tree; `None` means the stage
/// found no build-key rejection.
fn build_keys(candidate: &Path) -> Option<StaticRejection> {
    run_static_checks(
        StaticCheckStage::BuildKeys,
        &StaticCheckInput {
            candidate_dir: Some(candidate),
            ..Default::default()
        },
    )
    .expect("build-keys runs")
}

fn run_build_keys(candidate: &Path) -> StaticRejection {
    build_keys(candidate).expect("expected a rejection")
}

/// Run the lints-and-tests stage with explicit base/candidate trees.
fn run_lints(base: &Path, candidate: &Path) -> Option<StaticRejection> {
    run_static_checks(
        StaticCheckStage::LintsAndTests,
        &StaticCheckInput {
            base_dir: Some(base),
            candidate_dir: Some(candidate),
            ..Default::default()
        },
    )
    .expect("lints stage runs")
}

#[test]
fn cr_carried_in_changed_path_is_rejected_with_newline_reason() {
    let tmp = TempDir::new("cr-path");
    let changed_nul = tmp.path().join("changed.nul");
    let protected = tmp.path().join("protected");
    fs::write(&changed_nul, b"src/ok.rs\0src/bad\rname.rs\0").unwrap();
    fs::write(&protected, b"").unwrap();

    let rej = run_static_checks(
        StaticCheckStage::Paths,
        &StaticCheckInput {
            changed_nul_path: Some(&changed_nul),
            protected_path: Some(&protected),
            ..Default::default()
        },
    )
    .expect("paths runs")
    .expect("CR path must reject");

    assert_eq!(rej.reason, "a changed path holds a newline");
    assert_eq!(
        rej.stdout_lines,
        vec!["| a changed path holds a newline: src/bad?name.rs ".to_string()]
    );
}

#[cfg(unix)]
#[test]
fn watched_symlink_manifest_is_rejected_but_unwatched_symlink_is_not() {
    use std::os::unix::fs::symlink;

    let tmp = TempDir::new("symlink");
    let candidate = tmp.path().join("candidate");
    write_file(
        &candidate,
        "crates/real/Cargo.toml",
        b"[package]\nname = \"real\"\nversion = \"0.1.0\"\n",
    );
    // Watched name reached through a symlink: deterministic rejection.
    fs::create_dir_all(candidate.join("crates/x")).unwrap();
    symlink(
        candidate.join("crates/real/Cargo.toml"),
        candidate.join("crates/x/Cargo.toml"),
    )
    .expect("create watched symlink");

    let rej = run_build_keys(&candidate);
    assert!(
        rej.reason.contains("symlinked"),
        "reason should name the symlink condition: {}",
        rej.reason
    );
    assert!(
        rej.stdout_lines[0].contains("crates/x/Cargo.toml"),
        "stdout should name the symlinked manifest: {:?}",
        rej.stdout_lines
    );

    // An unwatched symlink name is not itself a gate input and the real
    // manifest it points at is audited normally (clean here).
    let tmp2 = TempDir::new("symlink-unwatched");
    let candidate2 = tmp2.path().join("candidate");
    write_file(
        &candidate2,
        "Cargo.toml",
        b"[package]\nname = \"root\"\nversion = \"0.1.0\"\n",
    );
    symlink(candidate2.join("Cargo.toml"), candidate2.join("notes.txt"))
        .expect("create unwatched symlink");
    let result = build_keys(&candidate2);
    assert_eq!(
        result, None,
        "unwatched symlink must not reject: {result:?}"
    );
}

#[test]
fn malformed_and_non_utf8_manifests_fail_closed_as_rejection() {
    let tmp = TempDir::new("malformed");
    let candidate = tmp.path().join("candidate");
    write_file(
        &candidate,
        "Cargo.toml",
        b"[package]\nname = \"broken\"\nthis = = not valid toml\n",
    );
    let rej = run_build_keys(&candidate);
    assert!(
        rej.reason.contains("does not parse"),
        "reason: {}",
        rej.reason
    );
    assert!(rej.reason.contains("Cargo.toml"));
    assert!(
        rej.stdout_lines[0].contains("malformed and cannot be audited"),
        "stdout: {:?}",
        rej.stdout_lines
    );

    // Non-UTF8 manifest is the same deterministic rejection class.
    let tmp2 = TempDir::new("non-utf8");
    let candidate2 = tmp2.path().join("candidate");
    write_file(&candidate2, "Cargo.toml", &[0xff, 0xfe, 0x00, 0x5b]);
    let rej2 = run_build_keys(&candidate2);
    assert!(rej2.reason.contains("does not parse"));
}

#[test]
fn malformed_manifest_cli_exits_1_and_writes_reason_file() {
    let tmp = TempDir::new("malformed-cli");
    let candidate = tmp.path().join("candidate");
    write_file(
        &candidate,
        "Cargo.toml",
        b"[package]\nname = \"broken\"\n@@@ not toml\n",
    );
    let reason_file = tmp.path().join("static.reason");
    let output = run_gate(&[
        "static-check",
        "--stage",
        "build-keys",
        "--candidate-dir",
        candidate.to_str().unwrap(),
        "--reason-file",
        reason_file.to_str().unwrap(),
    ]);

    assert_eq!(
        output.status.code(),
        Some(1),
        "malformed TOML must be exit 1"
    );
    let reason = fs::read_to_string(&reason_file).expect("reason file written");
    assert!(reason.contains("does not parse"), "reason file: {reason}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("malformed and cannot be audited"),
        "stdout: {stdout}"
    );
}

#[test]
fn structural_build_key_detection_forms_and_negatives() {
    // Each row pins one TOML shape and the exact detection expectation for
    // the structural build-key rule (`#386`).
    enum Expect {
        Clean,
        RootBuild,
        DottedBuild,
        InlineBuild,
    }

    let cases: &[(&str, &[u8], Expect)] = &[
        // Commented-out key is not a build key.
        (
            "build-comment",
            b"# build = \"gen.rs\"\n[package]\nname = \"x\"\nversion = \"0.1.0\"\n",
            Expect::Clean,
        ),
        // Root [package] build = ... hits and names the root manifest as Cargo.toml.
        (
            "build-root",
            b"[package]\nname = \"x\"\nversion = \"0.1.0\"\nbuild = \"tools/gen.rs\"\n",
            Expect::RootBuild,
        ),
        // Dotted package.build = ... is the same key at a nested table.
        (
            "build-dotted",
            b"package.name = \"x\"\npackage.build = \"gen.rs\"\n",
            Expect::DottedBuild,
        ),
        // Inline table with a quoted key.
        (
            "build-inline",
            b"package = { name = \"x\", \"build\" = \"gen.rs\" }\n",
            Expect::InlineBuild,
        ),
        // build-dependencies and profile.dev.build-override are NOT the build key.
        (
            "build-negative",
            b"[package]\nname = \"x\"\nversion = \"0.1.0\"\n\n\
              [build-dependencies]\ncc = \"1\"\n\n\
              [profile.dev.build-override]\nopt-level = 1\n",
            Expect::Clean,
        ),
    ];

    for (prefix, toml, expect) in cases {
        let tmp = TempDir::new(prefix);
        let cand = tmp.path().join("candidate");
        write_file(&cand, "Cargo.toml", toml);
        match expect {
            Expect::Clean => {
                assert_eq!(build_keys(&cand), None, "{prefix} must stay clean");
            }
            Expect::RootBuild => {
                let rej = run_build_keys(&cand);
                assert_eq!(
                    rej.reason,
                    "candidate adds build-time code (a build key in Cargo.toml)"
                );
                assert!(
                    rej.stdout_lines[0]
                        .contains("| candidate names a build script in: Cargo.toml "),
                    "stdout: {:?}",
                    rej.stdout_lines
                );
            }
            Expect::DottedBuild => {
                let rej = run_build_keys(&cand);
                assert!(rej.stdout_lines[0].contains("Cargo.toml"));
            }
            Expect::InlineBuild => {
                let rej = run_build_keys(&cand);
                assert!(rej.reason.contains("build key"));
            }
        }
    }
}

fn lint_pair(root: &Path, lib_rs: &[u8]) {
    write_file(
        root,
        "Cargo.toml",
        b"[workspace]\nmembers = [\"crates/lib\"]\n",
    );
    write_file(
        root,
        "crates/lib/Cargo.toml",
        b"[package]\nname = \"lib\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n",
    );
    write_file(root, "crates/lib/src/lib.rs", lib_rs);
}

#[test]
fn commented_and_stringified_allow_attrs_are_not_lint_relaxation() {
    let tmp = TempDir::new("lexer-safe");
    let base = tmp.path().join("base");
    let candidate = tmp.path().join("candidate");
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&candidate).unwrap();

    let base_lib = b"#![deny(missing_docs)]\n//! The library.\n\npub fn answer() -> u32 { 42 }\n";
    lint_pair(&base, base_lib);

    let cand_lib = b"#![deny(missing_docs)]\n\
                     // #![allow(dead_code)]\n\
                     /* #![allow(unused_variables)] */\n\
                     /* nested /* deeper */ #![allow(nested)] */\n\
                     let note = \"#![allow(clippy::all)]\";\n\
                     let raw = r#\"#![allow(raw_string)]\"#;\n\
                     let raw_hash = r##\"#![allow(raw_hash)]\"##;\n\
                     let byte = b\"#![allow(byte_string)]\";\n\
                     let byte_raw = br#\"#![allow(byte_raw)]\"#;\n\
                     let hash = '#';\n\
                     //! The library.\n\npub fn answer() -> u32 { 42 }\n";
    lint_pair(&candidate, cand_lib);

    let result = run_lints(&base, &candidate);
    assert_eq!(
        result, None,
        "commented/stringified allows must not count as relaxation: {result:?}"
    );
}

#[test]
fn real_new_allow_attr_is_flagged_with_crate_path() {
    let tmp = TempDir::new("lexer-real");
    let base = tmp.path().join("base");
    let candidate = tmp.path().join("candidate");
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&candidate).unwrap();

    lint_pair(
        &base,
        b"#![deny(missing_docs)]\n//! The library.\n\npub fn answer() -> u32 { 42 }\n",
    );
    lint_pair(
        &candidate,
        b"#![deny(missing_docs)]\n\
          #![allow(\n              dead_code,\n              unused_variables,\n          )]\n\
          // A comment mentioning #![allow(comment_only)] must be ignored.\n\
          //! The library.\n\npub fn answer() -> u32 { 42 }\n",
    );

    let rej = run_lints(&base, &candidate).expect("real allow must reject");

    assert_eq!(rej.reason, "candidate relaxes crate-level lints");
    assert!(
        rej.stdout_lines[0].contains("candidate relaxes crate-level lints"),
        "stdout: {:?}",
        rej.stdout_lines
    );
    assert!(
        rej.stdout_lines[0].contains("crates/lib/src/lib.rs"),
        "relaxation must name the crate file: {:?}",
        rej.stdout_lines
    );
    assert!(
        rej.stdout_lines[0].contains("#![allow(dead_code,unused_variables,)]"),
        "multiline attr must be compacted into the diff entry: {:?}",
        rej.stdout_lines
    );
    assert!(
        !rej.stdout_lines[0].contains("comment_only"),
        "commented attr must not appear: {:?}",
        rej.stdout_lines
    );
}
