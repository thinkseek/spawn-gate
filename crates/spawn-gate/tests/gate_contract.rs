#![allow(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use spawn_gate::{StaticCheckInput, StaticCheckStage, run_static_checks};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spawn-gate-contract-{prefix}-{}-{id}",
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

fn setup_base_pair(tmp: &Path) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let changed_nul = tmp.join("changed.nul");
    let protected = tmp.join("protected");
    let base_dir = tmp.join("base");
    let cand_dir = tmp.join("candidate");
    fs::create_dir_all(&base_dir).expect("create base");
    fs::create_dir_all(&cand_dir).expect("create cand");

    fs::write(&changed_nul, b"src/lib.rs\0").expect("write changed.nul");
    fs::write(
        &protected,
        b"# comment\nrsi/\nweb/\n!web/src/\n!web/index.html\n",
    )
    .expect("write protected");

    let base_cargo =
        b"[workspace]\nmembers = [\"crates/lib\"]\n\n[workspace.lints.clippy]\nall = \"deny\"\n";
    let lib_cargo =
        b"[package]\nname = \"lib\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n";
    let lib_rs = b"#![deny(missing_docs)]\n//! A library.\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn a() {\n        assert_eq!(1, 1);\n    }\n}\n";

    write_file(&base_dir, "Cargo.toml", base_cargo);
    write_file(&base_dir, "crates/lib/Cargo.toml", lib_cargo);
    write_file(&base_dir, "crates/lib/src/lib.rs", lib_rs);

    write_file(&cand_dir, "Cargo.toml", base_cargo);
    write_file(&cand_dir, "crates/lib/Cargo.toml", lib_cargo);
    write_file(&cand_dir, "crates/lib/src/lib.rs", lib_rs);

    (changed_nul, protected, base_dir, cand_dir)
}

#[test]
fn paths_stage_enforces_newline_missing_protected_and_exceptions() {
    let tmp = TempDir::new("paths-a");
    let (changed_nul, protected, base_dir, cand_dir) = setup_base_pair(tmp.path());

    let ok = run_static_checks(
        StaticCheckStage::All,
        &StaticCheckInput {
            changed_nul_path: Some(&changed_nul),
            protected_path: Some(&protected),
            base_dir: Some(&base_dir),
            candidate_dir: Some(&cand_dir),
            touched_rust_path: None,
            touched_diff_path: None,
        },
    )
    .expect("run ok");
    assert_eq!(ok, None);

    fs::write(&changed_nul, b"new\nline\0value\0").expect("write newline path");
    let rej = run_static_checks(
        StaticCheckStage::Paths,
        &StaticCheckInput {
            changed_nul_path: Some(&changed_nul),
            protected_path: Some(&protected),
            ..Default::default()
        },
    )
    .expect("newline check")
    .expect("must reject");
    assert_eq!(rej.reason, "a changed path holds a newline");
    assert!(rej.stdout_lines[0].starts_with("| a changed path holds a newline: "));

    fs::write(&changed_nul, b"value\0").expect("write clean changed");
    let missing_protected = tmp.path().join("no-such-protected");
    let rej = run_static_checks(
        StaticCheckStage::Paths,
        &StaticCheckInput {
            changed_nul_path: Some(&changed_nul),
            protected_path: Some(&missing_protected),
            ..Default::default()
        },
    )
    .expect("missing protected")
    .expect("must reject");
    assert_eq!(rej.reason, "the scenarios directory has no protected list");
    assert!(rej.stdout_lines.is_empty());

    fs::write(&changed_nul, b"web/src/app.ts\0web/index.html\0").expect("allowed web paths");
    assert_eq!(
        run_static_checks(
            StaticCheckStage::Paths,
            &StaticCheckInput {
                changed_nul_path: Some(&changed_nul),
                protected_path: Some(&protected),
                ..Default::default()
            },
        )
        .expect("allowed web check"),
        None
    );

    fs::write(&changed_nul, b"web/vite.config.js\0").expect("blocked web path");
    let rej = run_static_checks(
        StaticCheckStage::Paths,
        &StaticCheckInput {
            changed_nul_path: Some(&changed_nul),
            protected_path: Some(&protected),
            ..Default::default()
        },
    )
    .expect("blocked web check")
    .expect("must reject");
    assert_eq!(rej.reason, "candidate touches protected paths");
    assert!(rej.stdout_lines[0].contains("| candidate touches protected paths:"));
}

#[test]
fn paths_stage_enforces_build_scripts_and_planted_dirs() {
    let tmp = TempDir::new("paths-b");
    let (changed_nul, protected, _base_dir, _cand_dir) = setup_base_pair(tmp.path());

    fs::write(&changed_nul, b"crates/x/build.rs\0.cargo/config.toml\0").expect("build-time paths");
    let rej = run_static_checks(
        StaticCheckStage::Paths,
        &StaticCheckInput {
            changed_nul_path: Some(&changed_nul),
            protected_path: Some(&protected),
            ..Default::default()
        },
    )
    .expect("build-time path check")
    .expect("must reject");
    assert_eq!(
        rej.reason,
        "candidate adds build-time code (build.rs or .cargo/)"
    );

    fs::write(
        &changed_nul,
        b"crates/lib/node_modules/.bin/tsc\0target/debug/spawn\0",
    )
    .expect("planted paths");
    let rej = run_static_checks(
        StaticCheckStage::Paths,
        &StaticCheckInput {
            changed_nul_path: Some(&changed_nul),
            protected_path: Some(&protected),
            ..Default::default()
        },
    )
    .expect("planted dir check")
    .expect("must reject");
    assert_eq!(
        rej.reason,
        "candidate changes a path under node_modules/ or target/"
    );
}

#[test]
fn build_keys_and_workspace_lint_inheritance_contracts() {
    let tmp = TempDir::new("lints-a");
    let (changed_nul, protected, base_dir, cand_dir) = setup_base_pair(tmp.path());

    write_file(
        &cand_dir,
        "crates/x/Cargo.toml",
        b"[package]\nname = \"x\"\n[build-dependencies]\ncc = \"1\"\n[profile.dev.build-override]\nopt-level = 1\n[lints]\nworkspace = true\n",
    );
    assert_eq!(
        run_static_checks(
            StaticCheckStage::BuildKeys,
            &StaticCheckInput {
                candidate_dir: Some(&cand_dir),
                ..Default::default()
            },
        )
        .expect("build-deps allowed"),
        None
    );

    write_file(
        &cand_dir,
        "crates/x/Cargo.toml",
        b"package = { name = \"x\", \"build\" = \"gen.rs\" }\n[lints]\nworkspace = true\n",
    );
    let rej = run_static_checks(
        StaticCheckStage::BuildKeys,
        &StaticCheckInput {
            candidate_dir: Some(&cand_dir),
            ..Default::default()
        },
    )
    .expect("quoted build key")
    .expect("must reject");
    assert_eq!(
        rej.reason,
        "candidate adds build-time code (a build key in Cargo.toml)"
    );
    assert!(rej.stdout_lines[0].contains("crates/x/Cargo.toml"));

    // Codex R2 finding 5: positive inheritance spellings must project to the
    // ROOT `lints` table. A `[lints]` table header is root-absolute anywhere;
    // dotted/inline `lints.*` keys only stay at the root when written BEFORE
    // the `[package]` header — after it, TOML nests them under `package` and
    // Cargo does not treat them as lint configuration.
    let valid_root_spellings: &[&[u8]] = &[
        b"[package]\nname = \"kdf\"\n\n[lints]\nworkspace = true # strict\n",
        b"lints.workspace=true\n\n[package]\nname = \"kdf\"\n",
        b"lints = {  workspace =true }\n\n[package]\nname = \"kdf\"\n",
    ];
    for valid in valid_root_spellings {
        write_file(&cand_dir, "crates/x/Cargo.toml", valid);
        assert_eq!(
            run_static_checks(
                StaticCheckStage::All,
                &StaticCheckInput {
                    changed_nul_path: Some(&changed_nul),
                    protected_path: Some(&protected),
                    base_dir: Some(&base_dir),
                    candidate_dir: Some(&cand_dir),
                    touched_rust_path: None,
                    touched_diff_path: None,
                },
            )
            .expect("valid root inheritance spelling"),
            None
        );
    }

    // Package-scoped spellings (dotted/inline keys after `[package]`) are not
    // root lint configuration: the new crate fails the inheritance duty.
    let package_scoped_spellings: &[&[u8]] = &[
        b"[package]\nname = \"kdf\"\n\nlints.workspace=true\n",
        b"[package]\nname = \"kdf\"\n\nlints = {  workspace =true }\n",
    ];
    for bad in package_scoped_spellings {
        write_file(&cand_dir, "crates/x/Cargo.toml", bad);
        let rej = run_static_checks(
            StaticCheckStage::LintsAndTests,
            &StaticCheckInput {
                base_dir: Some(&base_dir),
                candidate_dir: Some(&cand_dir),
                ..Default::default()
            },
        )
        .expect("package-scoped spelling is audited")
        .expect("package-scoped lints must be rejected as missing inheritance");
        assert_eq!(
            rej.reason,
            "crate crates/x is new and lacks `[lints] workspace = true` in its Cargo.toml; add it (a crate new in the candidate must inherit the workspace's lints)"
        );
        assert!(
            rej.stdout_lines[0].contains("./crates/x/Cargo.toml"),
            "stdout must name the manifest: {:?}",
            rej.stdout_lines
        );
    }
}

#[test]
fn lint_overrides_missing_inheritance_and_crate_attrs() {
    let tmp = TempDir::new("lints-b");
    let (_changed_nul, _protected, base_dir, cand_dir) = setup_base_pair(tmp.path());

    write_file(
        &cand_dir,
        "crates/x/Cargo.toml",
        b"[package]\nname = \"x\"\n\n[lints]\nworkspace = true\n\n[lints.clippy]\nall = \"allow\"\n",
    );
    let rej = run_static_checks(
        StaticCheckStage::LintsAndTests,
        &StaticCheckInput {
            base_dir: Some(&base_dir),
            candidate_dir: Some(&cand_dir),
            ..Default::default()
        },
    )
    .expect("extra lint table")
    .expect("must reject");
    assert_eq!(rej.reason, "candidate changes lint configuration");

    write_file(
        &cand_dir,
        "crates/x/Cargo.toml",
        b"[package]\nname = \"x\"\n",
    );
    let rej = run_static_checks(
        StaticCheckStage::LintsAndTests,
        &StaticCheckInput {
            base_dir: Some(&base_dir),
            candidate_dir: Some(&cand_dir),
            ..Default::default()
        },
    )
    .expect("lint-free new crate")
    .expect("must reject");
    assert_eq!(
        rej.reason,
        "crate crates/x is new and lacks `[lints] workspace = true` in its Cargo.toml; add it (a crate new in the candidate must inherit the workspace's lints)"
    );
    assert!(rej.stdout_lines[0].contains("./crates/x/Cargo.toml"));

    // Codex R2 finding 5: the dotted inheritance key must sit at the manifest
    // root, i.e. BEFORE the `[package]` header (after it TOML nests it under
    // `package.lints` and the new-crate duty fails). With correct root
    // inheritance the stricter crate-level `#![forbid]`/`#![deny]` attrs are
    // allowed (they only tighten the baseline).
    write_file(
        &cand_dir,
        "crates/x/Cargo.toml",
        b"lints.workspace = true\n\n[package]\nname = \"x\"\n",
    );
    write_file(
        &cand_dir,
        "crates/lib/src/lib.rs",
        b"#![forbid(unsafe_code)]\n#![deny(missing_docs)]\n//! A library.\n",
    );
    assert_eq!(
        run_static_checks(
            StaticCheckStage::LintsAndTests,
            &StaticCheckInput {
                base_dir: Some(&base_dir),
                candidate_dir: Some(&cand_dir),
                ..Default::default()
            },
        )
        .expect("root inheritance + stricter crate attrs allowed"),
        None
    );

    // The same dotted key written AFTER `[package]` is package-scoped and must
    // fail the new-crate inheritance obligation (finding 5 negative).
    write_file(
        &cand_dir,
        "crates/x/Cargo.toml",
        b"[package]\nname = \"x\"\nlints.workspace = true\n",
    );
    let misplaced = run_static_checks(
        StaticCheckStage::LintsAndTests,
        &StaticCheckInput {
            base_dir: Some(&base_dir),
            candidate_dir: Some(&cand_dir),
            ..Default::default()
        },
    )
    .expect("misplaced dotted spelling audited")
    .expect("package-scoped dotted lints must be rejected");
    assert_eq!(
        misplaced.reason,
        "crate crates/x is new and lacks `[lints] workspace = true` in its Cargo.toml; add it (a crate new in the candidate must inherit the workspace's lints)"
    );

    // Restore the valid root-inheritance manifest for the relaxed-attr block.
    write_file(
        &cand_dir,
        "crates/x/Cargo.toml",
        b"lints.workspace = true\n\n[package]\nname = \"x\"\n",
    );
    write_file(
        &cand_dir,
        "crates/lib/src/lib.rs",
        b"#![allow(\n    clippy::all,\n)]\n//! A library.\n",
    );
    let rej = run_static_checks(
        StaticCheckStage::LintsAndTests,
        &StaticCheckInput {
            base_dir: Some(&base_dir),
            candidate_dir: Some(&cand_dir),
            ..Default::default()
        },
    )
    .expect("relaxed crate lint")
    .expect("must reject");
    assert_eq!(rej.reason, "candidate relaxes crate-level lints");
}

#[test]
fn touched_rust_tests_enforce_empty_body_and_ast_tautologies_and_cli_reason_file() {
    let tmp = TempDir::new("tests");
    let (changed_nul, protected, base_dir, cand_dir) = setup_base_pair(tmp.path());
    let touched = tmp.path().join("touched-rust");

    // 1. Empty test body reports the #[test] attribute line for test-gate.sh parity.
    let rs_empty = "\
pub fn one() -> u32 { 1 }

#[cfg(test)]
mod tests {
    #[tokio::test(flavor = \"current_thread\")]
    async fn d() {}
}
";
    write_file(&cand_dir, "tests/extra.rs", rs_empty.as_bytes());
    fs::write(&touched, "tests/extra.rs\t5-6\n").expect("write touched");
    let rej = run_static_checks(
        StaticCheckStage::LintsAndTests,
        &StaticCheckInput {
            base_dir: Some(&base_dir),
            candidate_dir: Some(&cand_dir),
            touched_rust_path: Some(&touched),
            ..Default::default()
        },
    )
    .expect("empty test check")
    .expect("must reject");
    assert_eq!(
        rej.reason,
        "candidate adds or edits a test with an empty body (tests/extra.rs:5 d)"
    );

    // 2. Tautological assertion (`assert!(true)`) and swallowed result rejected by AST audit.
    let rs_assert_true = "\
#[test]
fn b() {
    assert!(true);
}
";
    write_file(&cand_dir, "tests/extra.rs", rs_assert_true.as_bytes());
    fs::write(&touched, "tests/extra.rs\t1-4\n").expect("write touched");
    let rej = run_static_checks(
        StaticCheckStage::LintsAndTests,
        &StaticCheckInput {
            base_dir: Some(&base_dir),
            candidate_dir: Some(&cand_dir),
            touched_rust_path: Some(&touched),
            ..Default::default()
        },
    )
    .expect("assert!(true) check")
    .expect("must reject");
    assert!(rej.reason.contains("assert!(true)"), "{}", rej.reason);

    // 3. Uncompilable body without assertions passes pre-build static check so cargo reports build failure.
    let rs_broken_type = "\
#[test]
fn broken() {
    let x: u32 = \"no\";
}
";
    write_file(&cand_dir, "tests/extra.rs", rs_broken_type.as_bytes());
    assert_eq!(
        run_static_checks(
            StaticCheckStage::All,
            &StaticCheckInput {
                changed_nul_path: Some(&changed_nul),
                protected_path: Some(&protected),
                base_dir: Some(&base_dir),
                candidate_dir: Some(&cand_dir),
                touched_rust_path: Some(&touched),
                touched_diff_path: None,
            },
        )
        .expect("broken type test passes pre-build static check"),
        None
    );

    // 4. End-to-end CLI invocation writes --reason-file and exits 1 on violation.
    write_file(&cand_dir, "tests/extra.rs", rs_assert_true.as_bytes());
    let reason_file = tmp.path().join("static.reason");
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let output = Command::new(bin)
        .args([
            "static-check",
            "--stage",
            "lints-and-tests",
            "--base-dir",
            base_dir.to_str().expect("utf8"),
            "--candidate-dir",
            cand_dir.to_str().expect("utf8"),
            "--touched-rust",
            touched.to_str().expect("utf8"),
            "--reason-file",
            reason_file.to_str().expect("utf8"),
        ])
        .output()
        .expect("run spawn-gate binary");
    assert_eq!(output.status.code(), Some(1));
    let reason = fs::read_to_string(&reason_file).expect("read reason file");
    assert!(reason.contains("assert!(true)"), "{reason}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("spawn-check AST audit"), "{stdout}");
}

#[test]
fn touched_src_lib_rs_comment_and_bare_semicolon_is_empty_body_at_attr_line() {
    // Parity with scripts/rsi/test-gate.sh's `rust-emptied-comment` case
    // (lines ~1800-1804): the seed `src/lib.rs` has `#[test]` for `b` at
    // line 19; the sed-rewritten body occupies lines 20-23 (`fn b() {`, a
    // comment, a bare `;`, `}`), and touched-rust records `src/lib.rs\t20-23`.
    // The rejection must anchor the `#[test]` attribute at line 19.
    let tmp = TempDir::new("emptied-comment");
    let (_changed_nul, _protected, base_dir, cand_dir) = setup_base_pair(tmp.path());
    let touched = tmp.path().join("touched-rust");

    let rs_emptied_comment = r"//! A crate with tests.

/// One.
///
/// ```
/// assert_eq!(t::one(), 1);
/// ```
pub fn one() -> u32 {
    1
}

#[cfg(test)]
mod tests {
    #[test]
    fn a() {
        assert_eq!(super::one(), 1);
    }

    #[test]
    fn b() {
        // kept for later
        ;
    }

    #[test]
    #[ignore]
    fn c() { assert_eq!(super::one(), 1); }
}
";
    // Guard the exact line layout the shell scenario relies on.
    let lines: Vec<&str> = rs_emptied_comment.lines().collect();
    assert_eq!(lines.len(), 28, "post-sed seed is 28 lines");
    assert_eq!(lines[18], "    #[test]");
    assert_eq!(lines[19], "    fn b() {");
    assert_eq!(lines[20], "        // kept for later");
    assert_eq!(lines[21], "        ;");
    assert_eq!(lines[22], "    }");

    write_file(&cand_dir, "src/lib.rs", rs_emptied_comment.as_bytes());
    fs::write(&touched, "src/lib.rs\t20-23\n").expect("write touched");

    let rej = run_static_checks(
        StaticCheckStage::LintsAndTests,
        &StaticCheckInput {
            base_dir: Some(&base_dir),
            candidate_dir: Some(&cand_dir),
            touched_rust_path: Some(&touched),
            ..Default::default()
        },
    )
    .expect("emptied-comment static check")
    .expect("must reject");
    assert_eq!(
        rej.reason,
        "candidate adds or edits a test with an empty body (src/lib.rs:19 b)"
    );
}

#[test]
fn cli_touched_diff_decodes_c_quoted_tab_path_and_rejects_empty_body() {
    // Seed F2 / Codex P1 #5: Git C-quotes a path containing a real TAB even
    // with core.quotePath=false. The raw diff carries `\t` (backslash-t)
    // inside double-quoted headers; the Rust parser must decode it to the
    // tab-containing candidate path and anchor the empty-body diagnostic.
    let tmp = TempDir::new("diff-tab");
    let (_changed_nul, _protected, base_dir, cand_dir) = setup_base_pair(tmp.path());

    let tab_rel = "src/ta\tb.rs";
    write_file(&cand_dir, tab_rel, b"#[test]\nfn d() {}\n");

    // Raw `git diff -U0` bytes with C-quoted tab in every path header.
    // The `+++` target header is what anchors the entry path; without it the
    // hunk is correctly ignored (no target path).
    let diff_path = tmp.path().join("touched-rust.diff");
    let diff_bytes: &[u8] = b"diff --git \"a/src/ta\\tb.rs\" \"b/src/ta\\tb.rs\"\n\
+++ \"b/src/ta\\tb.rs\"\n\
@@ -0,0 +1,2 @@\n\
+#[test]\n\
+fn d() {}\n";
    fs::write(&diff_path, diff_bytes).expect("write raw diff");

    let reason_file = tmp.path().join("diff-tab.reason");
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let output = Command::new(bin)
        .args([
            "static-check",
            "--stage",
            "lints-and-tests",
            "--base-dir",
            base_dir.to_str().expect("utf8"),
            "--candidate-dir",
            cand_dir.to_str().expect("utf8"),
            "--touched-diff",
            diff_path.to_str().expect("utf8"),
            "--reason-file",
            reason_file.to_str().expect("utf8"),
        ])
        .output()
        .expect("run spawn-gate static-check");
    assert_eq!(
        output.status.code(),
        Some(1),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let reason = fs::read_to_string(&reason_file).expect("read reason file");
    let expected_entry = "src/ta\tb.rs:1 d";
    assert!(
        reason.contains(expected_entry),
        "reason {reason:?} must anchor the decoded tab path at the attr line"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("empty body"), "{stdout}");
}

#[test]
fn cli_audit_touched_fails_closed_on_out_of_tree_diff_path() {
    // A C-quoted or plain `+++ b/../escape.rs` target must be confined under
    // the candidate root; escape attempts are CLI exit 2 (harness error),
    // never a silent skip or a rejection with a wrong path.
    let tmp = TempDir::new("diff-escape");
    let cand_dir = tmp.path().join("candidate");
    fs::create_dir_all(&cand_dir).expect("candidate dir");
    let diff_path = tmp.path().join("escape.diff");
    let diff_bytes: &[u8] = b"diff --git a/../escape.rs b/../escape.rs\n\
+++ b/../escape.rs\n\
@@ -0,0 +1,1 @@\n\
+fn x() {}\n";
    fs::write(&diff_path, diff_bytes).expect("write escape diff");

    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let output = Command::new(bin)
        .args([
            "audit-touched",
            diff_path.to_str().expect("utf8"),
            cand_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("run spawn-gate audit-touched");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("escapes the candidate root"),
        "stderr must name the confinement failure: {stderr}"
    );
}

#[test]
fn cli_cache_key_v2_flags_change_with_dep_bytes_and_reject_unreadable_dep() {
    let tmp = TempDir::new("cache-cli");
    let scenario = tmp.path().join("001.sh");
    fs::write(&scenario, b"#!/bin/sh\nexit 1\n").expect("scenario");
    let dep = tmp.path().join("helper.sh");
    fs::write(&dep, b"echo helper v1\n").expect("dep v1");

    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let run_key = || {
        Command::new(bin)
            .args([
                "cache-key",
                "--base",
                "1111111111111111111111111111111111111111",
                "--scenario-name",
                "001.sh",
                "--scenario-file",
                scenario.to_str().expect("utf8"),
                "--gate-key",
                "gate-blob",
                "--toolchain-key",
                "rustc-1.95.0",
                "--scenarios-key",
                "scenarios-sha",
                "--binds-key",
                "binds-sha",
                "--depends-on",
                &format!("helper.sh:{}", dep.display()),
            ])
            .output()
            .expect("run cache-key")
    };

    let first = run_key();
    assert!(
        first.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&first.stderr)
    );
    let key1 = String::from_utf8_lossy(&first.stdout).trim().to_string();
    assert_eq!(key1.len(), 64, "key must be 64 hex chars: {key1}");
    assert!(key1.chars().all(|c| c.is_ascii_hexdigit()));

    // Changed dependency bytes must change the v2 key.
    fs::write(&dep, b"echo helper v2 with different bytes\n").expect("dep v2");
    let second = run_key();
    assert!(second.status.success());
    let key2 = String::from_utf8_lossy(&second.stdout).trim().to_string();
    assert_ne!(key1, key2);

    // An unreadable explicit dependency is exit 2 with a stderr message.
    // The four environment fingerprints are complete here so the run reaches
    // dependency reading (empty fingerprints are rejected separately).
    let missing_dep = "/no/such/spawn-gate-dep-helper-7f3a9c.sh";
    let bad = Command::new(bin)
        .args([
            "cache-key",
            "--base",
            "aaa",
            "--scenario-name",
            "001.sh",
            "--scenario-file",
            scenario.to_str().expect("utf8"),
            "--gate-key",
            "gate-blob",
            "--toolchain-key",
            "rustc-1.95.0",
            "--scenarios-key",
            "scenarios-sha",
            "--binds-key",
            "binds-sha",
            "--depends-on",
            &format!("missing:{missing_dep}"),
        ])
        .output()
        .expect("run cache-key bad dep");
    assert_eq!(bad.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("cannot read --depends-on"),
        "stderr must explain the unreadable dependency: {stderr}"
    );

    // Missing required flags are usage errors (exit 2), not a panic.
    let missing = Command::new(bin)
        .args(["cache-key", "--base", "aaa"])
        .output()
        .expect("run cache-key missing flags");
    assert_eq!(missing.status.code(), Some(2));
}

#[test]
fn cli_audit_rust_crate_root_discovers_lib_bin_and_custom_targets() {
    let tmp = TempDir::new("crate-root");
    let crate_dir = tmp.path().join("demo");
    write_file(
        &crate_dir,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n\
          [lib]\npath = \"src/custom_lib.rs\"\n\n\
          [[bin]]\nname = \"tool\"\npath = \"src/bin/tool.rs\"\n",
    );
    // Default src/lib.rs is discovered too (and is a clean root).
    write_file(
        &crate_dir,
        "src/lib.rs",
        b"#![forbid(unsafe_code)]\n//! demo lib\n\npub fn answer() -> u32 { 42 }\n",
    );
    // Custom [lib] target, clean root.
    write_file(
        &crate_dir,
        "src/custom_lib.rs",
        b"#![forbid(unsafe_code)]\n//! custom lib root\n\npub fn custom() -> u32 { 1 }\n",
    );
    // src/bin/*.rs discovered as a crate root; its unconditional allow is a
    // root-level relaxation error (and it lacks the forbid-unsafe root).
    write_file(
        &crate_dir,
        "src/bin/tool.rs",
        b"#![allow(clippy::all)]\n\nfn main() {}\n",
    );

    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let bad = Command::new(bin)
        .args([
            "audit-rust",
            "--crate-root",
            crate_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("run audit-rust --crate-root");
    assert_eq!(bad.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("src/bin/tool.rs"),
        "discovered src/bin target must be audited with its path: {stderr}"
    );
    assert!(
        stderr.contains("forbid(unsafe_code)") || stderr.contains("relax"),
        "root audit must report the root lint policy: {stderr}"
    );

    // A fully clean discovered crate exits 0.
    let clean = TempDir::new("crate-root-clean");
    let clean_crate = clean.path().join("clean");
    write_file(
        &clean_crate,
        "Cargo.toml",
        b"[package]\nname = \"clean\"\nversion = \"0.1.0\"\n",
    );
    write_file(
        &clean_crate,
        "src/main.rs",
        b"#![forbid(unsafe_code)]\n\nfn main() {}\n",
    );
    let ok = Command::new(bin)
        .args([
            "audit-rust",
            "--crate-root",
            clean_crate.to_str().expect("utf8"),
        ])
        .output()
        .expect("run clean audit-rust");
    assert_eq!(
        ok.status.code(),
        Some(0),
        "clean crate must pass: stdout={} stderr={}",
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );
}

#[test]
fn cli_audit_rust_pathless_package_named_bin_autobins_false_modes() {
    // Codex R3 P1 #7 CLI matrix: `autobins = false` plus a path-less
    // `[[bin]] name = "<pkg>"` must resolve `src/main.rs` in BOTH the
    // `--crate-root` directory mode and the positional explicit-file mode,
    // with and without `src/lib.rs`. The violating main root makes a
    // successful root audit observable on stderr (the MissingForbidUnsafe
    // diagnostic names the file and the `forbid(unsafe_code)` policy).
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let manifest = b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\
                     autobins = false\n\n[[bin]]\nname = \"demo\"\n";
    let violating_main = b"#![allow(clippy::all)]\n\nfn main() {}\n";
    let clean_lib = b"#![forbid(unsafe_code)]\n//! demo lib\n\npub fn x() {}\n";

    for with_lib in [true, false] {
        let tmp = TempDir::new(if with_lib {
            "p7-cli-with-lib"
        } else {
            "p7-cli-no-lib"
        });
        let crate_dir = tmp.path().join("demo");
        write_file(&crate_dir, "Cargo.toml", manifest);
        write_file(&crate_dir, "src/main.rs", violating_main);
        if with_lib {
            write_file(&crate_dir, "src/lib.rs", clean_lib);
        }
        let main_path = crate_dir.join("src/main.rs");

        // Directory mode: --crate-root discovery must include the pathless
        // package-named bin's src/main.rs.
        let dir_run = Command::new(bin)
            .args([
                "audit-rust",
                "--crate-root",
                crate_dir.to_str().expect("utf8"),
            ])
            .output()
            .expect("run audit-rust --crate-root");
        assert_eq!(
            dir_run.status.code(),
            Some(1),
            "with_lib={with_lib} directory mode must audit the violating src/main.rs: {}",
            String::from_utf8_lossy(&dir_run.stderr)
        );
        let dir_err = String::from_utf8_lossy(&dir_run.stderr);
        assert!(
            dir_err.contains("src/main.rs"),
            "directory stderr must name src/main.rs: {dir_err}"
        );
        assert!(
            dir_err.contains("forbid(unsafe_code)"),
            "directory mode must audit src/main.rs as a crate root: {dir_err}"
        );

        // Explicit-file mode: the positional src/main.rs is classified as a
        // crate root through the same fallible resolver against the nearest
        // Cargo.toml (the P1#7 propagation path).
        let file_run = Command::new(bin)
            .args(["audit-rust", main_path.to_str().expect("utf8")])
            .output()
            .expect("run audit-rust positional file");
        assert_eq!(
            file_run.status.code(),
            Some(1),
            "with_lib={with_lib} file mode must audit src/main.rs as root: {}",
            String::from_utf8_lossy(&file_run.stderr)
        );
        let file_err = String::from_utf8_lossy(&file_run.stderr);
        assert!(
            file_err.contains("src/main.rs"),
            "file stderr must name src/main.rs: {file_err}"
        );
        assert!(
            file_err.contains("forbid(unsafe_code)"),
            "file mode must classify src/main.rs as a crate root: {file_err}"
        );
    }

    // A fully clean main root exits 0 in both modes, proving the resolved
    // root is audited (and passes) rather than silently skipped.
    let clean = TempDir::new("p7-cli-clean");
    let clean_dir = clean.path().join("demo");
    write_file(&clean_dir, "Cargo.toml", manifest);
    write_file(
        &clean_dir,
        "src/main.rs",
        b"#![forbid(unsafe_code)]\n\nfn main() {}\n",
    );
    let ok_dir = Command::new(bin)
        .args([
            "audit-rust",
            "--crate-root",
            clean_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("run clean directory audit");
    assert_eq!(
        ok_dir.status.code(),
        Some(0),
        "clean directory mode must pass: {}",
        String::from_utf8_lossy(&ok_dir.stderr)
    );
    let ok_file = Command::new(bin)
        .args([
            "audit-rust",
            clean_dir.join("src/main.rs").to_str().expect("utf8"),
        ])
        .output()
        .expect("run clean file audit");
    assert_eq!(
        ok_file.status.code(),
        Some(0),
        "clean file mode must pass: {}",
        String::from_utf8_lossy(&ok_file.stderr)
    );
}

/// Run `spawn-gate audit-rust --crate-root <root_arg>`, optionally with the
/// child process working directory set to `cwd` (the gate invokes the CLI as
/// `audit-rust --crate-root .` from inside the crate).
fn run_audit_rust_crate_root(
    bin: &str,
    cwd: Option<&Path>,
    root_arg: &str,
) -> std::process::Output {
    let mut cmd = Command::new(bin);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    cmd.args(["audit-rust", "--crate-root", root_arg])
        .output()
        .expect("run spawn-gate audit-rust")
}

/// Assert an `audit-rust` invocation failed at target resolution with CLI
/// exit 2 and that stderr contains every expected fragment.
fn assert_audit_resolver_exit2(out: &std::process::Output, fragments: &[&str], scenario: &str) {
    assert_eq!(
        out.status.code(),
        Some(2),
        "{scenario} must exit 2: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let err = String::from_utf8_lossy(&out.stderr);
    for fragment in fragments.iter().copied() {
        assert!(
            err.contains(fragment),
            "{scenario} stderr must contain {fragment:?}: {err}"
        );
    }
}

/// The Cargo-style MF ambiguity fragment for a package-named path-less bin
/// with both `src/main.rs` and `src/bin/demo.rs` present.
const R5_MF_AMBIGUITY: &str = "`src/main.rs` and `src/bin/demo.rs`";

#[test]
fn cli_audit_rust_workspace_member_inherits_ancestor_edition_2024() {
    // Codex R5 P1 #5 scenario (a): `audit-rust --crate-root .` run from
    // inside a 2024 workspace MEMBER must convert `.` to an absolute path
    // before the ancestor edition walk (a lexical `parent()` of `.` is
    // empty and used to re-read the member manifest, silently falling back
    // to edition 2015). The inherited 2024 edition makes the MF path-less
    // bin layout the Cargo-exact ambiguity -> exit 2. An absolute root
    // must behave identically.
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let bare_rs = b"fn main() {}\n";

    let ws = TempDir::new("r5-cli-ws-member-2024");
    let ws_root = ws.path().join("ws");
    write_file(
        &ws_root,
        "Cargo.toml",
        b"[workspace]\nmembers = [\"crates/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n",
    );
    let member = ws_root.join("crates/demo");
    write_file(
        &member,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition.workspace = true\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
    );
    write_file(&member, "src/main.rs", bare_rs);
    write_file(&member, "src/bin/demo.rs", bare_rs);

    let dot_run = run_audit_rust_crate_root(bin, Some(&member), ".");
    assert_audit_resolver_exit2(
        &dot_run,
        &["cannot infer path for `demo` bin", R5_MF_AMBIGUITY],
        "scenario (a) --crate-root .",
    );

    let abs_run = run_audit_rust_crate_root(bin, None, member.to_str().expect("utf8"));
    assert_audit_resolver_exit2(
        &abs_run,
        &[R5_MF_AMBIGUITY],
        "scenario (a) absolute --crate-root",
    );
}

#[test]
fn cli_audit_rust_package_workspace_pointer_inherits_edition_2024() {
    // Codex R5 P1 #5 scenario (b): an explicit non-standard-appearing
    // `[package] workspace = "../custom-ws"` pointer is resolved relative to
    // the crate's absolute directory and honored FIRST; the pointed
    // workspace's `[workspace.package].edition = "2024"` drives the MF
    // layout to the modern ambiguity -> exit 2.
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let bare_rs = b"fn main() {}\n";

    let pointer = TempDir::new("r5-cli-package-workspace-pointer");
    let root = pointer.path();
    write_file(
        root,
        "custom-ws/Cargo.toml",
        b"[workspace]\nmembers = []\n\n[workspace.package]\nedition = \"2024\"\n",
    );
    let member = root.join("pkg");
    write_file(
        &member,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition.workspace = true\nworkspace = \"../custom-ws\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
    );
    write_file(&member, "src/main.rs", bare_rs);
    write_file(&member, "src/bin/demo.rs", bare_rs);

    let run = run_audit_rust_crate_root(bin, Some(&member), ".");
    assert_audit_resolver_exit2(
        &run,
        &["cannot infer path for `demo` bin", R5_MF_AMBIGUITY],
        "scenario (b) package.workspace pointer",
    );
}

#[test]
fn cli_audit_rust_orphan_edition_workspace_fails_closed() {
    // Codex R5 P1 #5 scenario (c): an orphan crate with
    // `edition.workspace = true` and no readable `[workspace.package].edition`
    // in its own manifest or any ancestor Cargo.toml must fail with CLI
    // exit 2 and an explicit error. It must NOT silently default to edition
    // 2015, which would resolve the MF layout to src/main.rs and audit it.
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let bare_rs = b"fn main() {}\n";

    let orphan = TempDir::new("r5-cli-orphan-edition-workspace");
    let orphan_dir = orphan.path().join("orphan");
    write_file(
        &orphan_dir,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition.workspace = true\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
    );
    write_file(&orphan_dir, "src/main.rs", bare_rs);
    write_file(&orphan_dir, "src/bin/demo.rs", bare_rs);

    let run = run_audit_rust_crate_root(bin, Some(&orphan_dir), ".");
    assert_audit_resolver_exit2(
        &run,
        &["edition.workspace = true but no readable [workspace.package].edition"],
        "scenario (c) orphan edition.workspace",
    );
}

#[test]
fn cli_audit_rust_r6_nearest_workspace_missing_edition_exits_2() {
    // Codex R6 P1 #4 CLI closure: an OUTER workspace declares edition 2015,
    // but the NEAREST ancestor workspace (inner/) declares `[workspace]`
    // without `[workspace.package].edition`; the member inherits
    // `edition.workspace = true`. The resolver must fail against the nearest
    // manifest only and audit-rust must exit 2. Real Cargo 1.95 metadata
    // exits 101 with "`workspace.package.edition` was not defined" and never
    // falls back to the outer workspace's 2015.
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let bare_rs = b"fn main() {}\n";

    let nested = TempDir::new("r6-cli-nearest-workspace-no-edition");
    let outer = nested.path().join("outer");
    write_file(
        &outer,
        "Cargo.toml",
        b"[workspace]\nmembers = [\"inner\"]\n\n[workspace.package]\nedition = \"2015\"\n",
    );
    let inner = outer.join("inner");
    write_file(&inner, "Cargo.toml", b"[workspace]\nmembers = [\"demo\"]\n");
    let member = inner.join("demo");
    write_file(
        &member,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition.workspace = true\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
    );
    write_file(&member, "src/main.rs", bare_rs);

    let run = run_audit_rust_crate_root(bin, Some(&member), ".");
    assert_audit_resolver_exit2(
        &run,
        &[
            "nearest workspace manifest",
            "inner/Cargo.toml",
            "[workspace.package].edition",
        ],
        "R6 P1 #4 nested nearest workspace missing edition",
    );
}

#[test]
fn cli_audit_rust_r6_literal_edition_2015_beats_workspace_2024() {
    // Codex R6 P1 #3 CLI closure: a member with a LITERAL
    // `edition = "2015"` and `workspace = ".."` pointing at a workspace that
    // declares edition 2024 must classify as 2015. The legacy top-level
    // src/demo.rs is the resolved clean root and audit-rust exits 0; the old
    // pointer-first ordering inherited 2024, found no modern candidate, and
    // exited 2 (or mis-resolved).
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    // A clean audited crate root: the gate's lint contract requires the
    // unconditional `#![forbid(unsafe_code)]` inner attribute.
    let clean_bin = b"#![forbid(unsafe_code)]\n\nfn main() {}\n";

    let lit = TempDir::new("r6-cli-literal-2015-beats-pointer");
    let ws_root = lit.path().join("ws");
    write_file(
        &ws_root,
        "Cargo.toml",
        b"[workspace]\nmembers = [\"demo\"]\n\n[workspace.package]\nedition = \"2024\"\n",
    );
    let member = ws_root.join("demo");
    write_file(
        &member,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2015\"\nworkspace = \"..\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
    );
    write_file(&member, "src/demo.rs", clean_bin);

    let run = run_audit_rust_crate_root(bin, Some(&member), ".");
    assert_eq!(
        run.status.code(),
        Some(0),
        "literal 2015 must resolve src/demo.rs and audit cleanly: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Member manifest shared by every R7 workspace-precedence matrix case:
/// edition inherited from the selected workspace, implicit targets disabled,
/// and one path-less package-named bin whose resolution exposes the edition
/// (modern -> M/F ambiguity; 2015 -> top-level `src/demo.rs`).
const R7_MATRIX_MEMBER_TOML: &[u8] =
    b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition.workspace = true\n\
      autobins = false\n\n[[bin]]\nname = \"demo\"\n";
const R7_CLEAN_FORBID_RS: &[u8] = b"#![forbid(unsafe_code)]\n\nfn main() {}\n";
const R7_BARE_RS: &[u8] = b"fn main() {}\n";

/// Build one R7 nested workspace `exclude`/`members` case and run the real
/// `spawn-gate audit-rust --crate-root <member>` binary. When
/// `clean_legacy_root` is set the legacy-resolved `src/demo.rs` carries the
/// required unconditional forbid so a successfully selected inner 2015
/// workspace audits to exit 0.
fn run_r7_exclude_matrix_case(
    tmp: &TempDir,
    outer_toml: &[u8],
    inner_rel: &str,
    inner_toml: Option<&[u8]>,
    member_rel: &str,
    clean_legacy_root: bool,
) -> std::process::Output {
    let root = tmp.path();
    write_file(root, "Cargo.toml", outer_toml);
    if let Some(inner) = inner_toml {
        write_file(root, &format!("{inner_rel}/Cargo.toml"), inner);
    }
    let member = root.join(member_rel);
    write_file(&member, "Cargo.toml", R7_MATRIX_MEMBER_TOML);
    write_file(&member, "src/main.rs", R7_BARE_RS);
    write_file(&member, "src/bin/demo.rs", R7_BARE_RS);
    write_file(
        &member,
        "src/demo.rs",
        if clean_legacy_root {
            R7_CLEAN_FORBID_RS
        } else {
            R7_BARE_RS
        },
    );
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    Command::new(bin)
        .args([
            "audit-rust",
            "--crate-root",
            member.to_str().expect("member path is utf8"),
        ])
        .output()
        .expect("run spawn-gate audit-rust for R7 matrix case")
}

#[test]
fn cli_audit_rust_r7_workspace_exclude_members_precedence() {
    // Codex R7 P1 #1 real-binary closure for prescribed cases (a)-(d).
    let outer_2024_demo =
        b"[workspace]\nmembers = [\"inner/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n";
    let outer_2015_demo =
        b"[workspace]\nmembers = [\"inner/demo\"]\n\n[workspace.package]\nedition = \"2015\"\n";
    let outer_2024_sub =
        b"[workspace]\nmembers = [\"inner/sub/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n";
    let outer_2024_crates =
        b"[workspace]\nmembers = [\"inner/crates/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n";

    // (a) Outer `members = ["inner/demo"]` @2024; inner excludes plain
    // `demo` with no edition. The excluding inner workspace is skipped and
    // the outer 2024 edition produces the modern M/F ambiguity -> exit 2.
    let a = TempDir::new("r7-cli-a-plain-exclude");
    let out_a = run_r7_exclude_matrix_case(
        &a,
        outer_2024_demo,
        "inner",
        Some(b"[workspace]\nexclude = [\"demo\"]\n"),
        "inner/demo",
        false,
    );
    assert_audit_resolver_exit2(
        &out_a,
        &["cannot infer path for `demo` bin", R5_MF_AMBIGUITY],
        "R7 (a) plain exclude skipped, outer 2024 wins",
    );

    // (b) Inner lists `members = ["demo"]` together with
    // `exclude = ["demo"]` and declares no edition; `members` wins, the
    // inner workspace is selected, and its missing edition is exit 2 naming
    // the inner manifest (the outer 2015 must not be consulted).
    let b = TempDir::new("r7-cli-b-members-beats-exclude");
    let out_b = run_r7_exclude_matrix_case(
        &b,
        outer_2015_demo,
        "inner",
        Some(b"[workspace]\nmembers = [\"demo\"]\nexclude = [\"demo\"]\n"),
        "inner/demo",
        false,
    );
    assert_audit_resolver_exit2(
        &out_b,
        &[
            "nearest workspace manifest",
            "inner/Cargo.toml",
            "[workspace.package].edition",
        ],
        "R7 (b) members precedence selects edition-less inner",
    );

    // (c) Inner `exclude = ["sub"]` covers the descendant package at
    // `inner/sub/demo` by directory prefix; skip to the outer @2024.
    let c = TempDir::new("r7-cli-c-dir-prefix-exclude");
    let out_c = run_r7_exclude_matrix_case(
        &c,
        outer_2024_sub,
        "inner",
        Some(b"[workspace]\nexclude = [\"sub\"]\n"),
        "inner/sub/demo",
        false,
    );
    assert_audit_resolver_exit2(
        &out_c,
        &[R5_MF_AMBIGUITY],
        "R7 (c) directory-prefix exclude skips inner",
    );

    // (d1) A GLOB in `exclude = ["crates/*"]` is NOT expanded during
    // Cargo 1.95's nearest-root `is_excluded` literal prefix walk: the
    // literal component `*` does not prefix-match `crates/demo`, so the
    // edition-less inner workspace is selected and the CLI exits 2 naming
    // inner/Cargo.toml + the missing edition (real `cargo metadata` 1.95
    // rc101 "`workspace.package.edition` was not defined"). The outer 2024
    // M/F ambiguity is never reached (Codex R8 P1 #1; reverses the R8
    // glob-expansion expectation).
    let d1 = TempDir::new("r8-cli-d1-glob-exclude-literal");
    let out_d1 = run_r7_exclude_matrix_case(
        &d1,
        outer_2024_crates,
        "inner",
        Some(b"[workspace]\nexclude = [\"crates/*\"]\n"),
        "inner/crates/demo",
        false,
    );
    assert_audit_resolver_exit2(
        &out_d1,
        &["inner/Cargo.toml", "[workspace.package].edition"],
        "R8 (d1) literal glob exclude selects the edition-less inner ws",
    );

    // (d2) `members = ["crates/demo"]` overrides `exclude = ["crates/*"]`;
    // the inner workspace declares edition 2015, so the legacy chain
    // resolves the clean `src/demo.rs` root and audit-rust exits 0. This
    // proves the inner workspace (not the outer 2024) was selected.
    let d2 = TempDir::new("r7-cli-d2-members-overrides-glob");
    let out_d2 = run_r7_exclude_matrix_case(
        &d2,
        outer_2024_crates,
        "inner",
        Some(
            b"[workspace]\nmembers = [\"crates/demo\"]\nexclude = [\"crates/*\"]\n\n\
              [workspace.package]\nedition = \"2015\"\n",
        ),
        "inner/crates/demo",
        true,
    );
    assert_eq!(
        out_d2.status.code(),
        Some(0),
        "R7 (d2) members override + inner 2015 must audit cleanly: stdout={} stderr={}",
        String::from_utf8_lossy(&out_d2.stdout),
        String::from_utf8_lossy(&out_d2.stderr)
    );

    // (d3) Same members-over-glob precedence but the inner workspace has no
    // edition: fail closed against the inner manifest with exit 2.
    let d3 = TempDir::new("r7-cli-d3-members-overrides-glob-no-ed");
    let out_d3 = run_r7_exclude_matrix_case(
        &d3,
        outer_2024_crates,
        "inner",
        Some(b"[workspace]\nmembers = [\"crates/demo\"]\nexclude = [\"crates/*\"]\n"),
        "inner/crates/demo",
        false,
    );
    assert_audit_resolver_exit2(
        &out_d3,
        &["inner/Cargo.toml", "[workspace.package].edition"],
        "R7 (d3) members precedence selects edition-less inner",
    );
}

#[cfg(unix)]
#[test]
fn cli_audit_rust_r7_symlinked_bin_outside_package_forbid_enforced() {
    // Codex R7 P1 #2 real-binary closure. A flat `src/bin/tool.rs` symlink
    // points at an implementation file OUTSIDE the package tree
    // (`demo/src/bin/tool.rs -> ../../../shared/tool_impl.rs`). Explicit-file
    // mode must start its Cargo.toml walk from the supplied (lexical) path,
    // find `demo/Cargo.toml`, and confirm target identity through
    // canonicalization; both `--crate-root demo` and the positional file mode
    // must then enforce the root `#![forbid(unsafe_code)]` policy identically.
    use std::os::unix::fs::symlink;

    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let tmp = TempDir::new("r7-cli-symlink-outside");
    let root = tmp.path();
    let demo = root.join("demo");
    write_file(
        &demo,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
    );
    // Start with a root file that LACKS the unconditional forbid attribute.
    write_file(root, "shared/tool_impl.rs", R7_BARE_RS);
    fs::create_dir_all(demo.join("src/bin")).expect("create demo/src/bin");
    let link = demo.join("src/bin/tool.rs");
    symlink("../../../shared/tool_impl.rs", &link).expect("create outside-tree symlink");
    assert!(
        link.symlink_metadata()
            .expect("lstat symlink")
            .file_type()
            .is_symlink(),
        "fixture link must be a symlink"
    );

    let positional = "demo/src/bin/tool.rs";

    // Violating content: root-mode gate rejects via --crate-root ...
    let root_violating = run_audit_rust_crate_root(bin, Some(root), "demo");
    assert_eq!(
        root_violating.status.code(),
        Some(1),
        "--crate-root mode must reject the symlinked root missing forbid: stdout={} stderr={}",
        String::from_utf8_lossy(&root_violating.stdout),
        String::from_utf8_lossy(&root_violating.stderr)
    );
    let root_err = String::from_utf8_lossy(&root_violating.stderr);
    assert!(
        root_err.contains("forbid(unsafe_code)"),
        "--crate-root stderr must name the missing forbid: {root_err}"
    );

    // ... and via the positional symlink path (the R7 P1 #2 regression).
    let file_violating = Command::new(bin)
        .current_dir(root)
        .args(["audit-rust", positional])
        .output()
        .expect("run positional audit-rust on symlink");
    assert_eq!(
        file_violating.status.code(),
        Some(1),
        "positional symlink mode must reject the symlinked root missing forbid: stdout={} stderr={}",
        String::from_utf8_lossy(&file_violating.stdout),
        String::from_utf8_lossy(&file_violating.stderr)
    );
    let file_err = String::from_utf8_lossy(&file_violating.stderr);
    assert!(
        file_err.contains("forbid(unsafe_code)"),
        "positional stderr must name the missing forbid: {file_err}"
    );

    // Replace the out-of-tree target with a clean root (the symlink itself is
    // untouched); both entry modes must now pass with exit 0.
    write_file(root, "shared/tool_impl.rs", R7_CLEAN_FORBID_RS);

    let root_clean = run_audit_rust_crate_root(bin, Some(root), "demo");
    assert_eq!(
        root_clean.status.code(),
        Some(0),
        "--crate-root mode must pass the forbid-bearing symlinked root: stdout={} stderr={}",
        String::from_utf8_lossy(&root_clean.stdout),
        String::from_utf8_lossy(&root_clean.stderr)
    );

    let file_clean = Command::new(bin)
        .current_dir(root)
        .args(["audit-rust", positional])
        .output()
        .expect("run positional audit-rust on clean symlink");
    assert_eq!(
        file_clean.status.code(),
        Some(0),
        "positional symlink mode must pass the forbid-bearing root: stdout={} stderr={}",
        String::from_utf8_lossy(&file_clean.stdout),
        String::from_utf8_lossy(&file_clean.stderr)
    );
}

#[test]
fn cli_audit_rust_r8_headline_glob_members_literal_exclude() {
    // Codex R8 P1 #1 real-binary closure for the headline nested workspace
    // shape, cross-checked against real Cargo 1.95 `cargo metadata`
    // (/tmp/r8p1-truth/E*): the outer workspace literally lists
    // `inner/crates/demo` with edition 2024; the inner workspace has a GLOB
    // `members = ["crates/*"]` and a LITERAL `exclude = ["crates/demo"]` and
    // no edition. Cargo's literal `is_excluded` skips the inner workspace
    // (the glob member is a literal `*` component that does not match; the
    // literal exclude does), so the member inherits the outer 2024 edition.
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let outer_2024_crates =
        b"[workspace]\nmembers = [\"inner/crates/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n";
    let inner_e = b"[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/demo\"]\n";

    // Ambiguity variant (M + F bare files via the shared matrix builder):
    // inherited 2024 -> modern M/F ambiguity -> CLI exit 2.
    let amb = TempDir::new("r8-cli-e-headline-amb");
    let out_amb = run_r7_exclude_matrix_case(
        &amb,
        outer_2024_crates,
        "inner",
        Some(inner_e),
        "inner/crates/demo",
        false,
    );
    assert_audit_resolver_exit2(
        &out_amb,
        &["cannot infer path for `demo` bin", R5_MF_AMBIGUITY],
        "R8 headline E ambiguity must inherit outer 2024",
    );

    // Clean variant: only src/main.rs carrying the unconditional
    // `#![forbid(unsafe_code)]` -> the single inherited-2024 root audits
    // cleanly with exit 0.
    let clean = TempDir::new("r8-cli-e-headline-clean");
    let root = clean.path();
    write_file(root, "Cargo.toml", outer_2024_crates);
    write_file(root, "inner/Cargo.toml", inner_e);
    let member = root.join("inner/crates/demo");
    write_file(&member, "Cargo.toml", R7_MATRIX_MEMBER_TOML);
    write_file(&member, "src/main.rs", R7_CLEAN_FORBID_RS);
    let out_clean = Command::new(bin)
        .args([
            "audit-rust",
            "--crate-root",
            member.to_str().expect("member path is utf8"),
        ])
        .output()
        .expect("run spawn-gate audit-rust for R8 headline E clean");
    assert_eq!(
        out_clean.status.code(),
        Some(0),
        "R8 headline E clean inherited-2024 main must audit cleanly: stdout={} stderr={}",
        String::from_utf8_lossy(&out_clean.stdout),
        String::from_utf8_lossy(&out_clean.stderr)
    );
}

#[cfg(unix)]
#[test]
fn cli_audit_rust_r8_alias_directory_symlink_canonical_fallback() {
    // Codex R8 P1 #2 real-binary closure. A directory symlink
    // `alias -> demo/src/bin` lives OUTSIDE demo with no Cargo.toml above
    // `alias` on the lexical ancestry. `audit-rust alias/tool.rs` must fall
    // back to canonical ancestry, find `demo/Cargo.toml`, match the resolved
    // flat `tool` bin, and enforce the crate-root
    // `#![forbid(unsafe_code)]` policy. Pre-fix the lexical-only walk found
    // no manifest and the non-conventional file name made the legacy
    // heuristic return false, so the violating root exited 0.
    use std::os::unix::fs::symlink;

    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let tmp = TempDir::new("r8-cli-alias-dir-symlink");
    let root = tmp.path();
    let demo = root.join("demo");
    write_file(
        &demo,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
    );
    write_file(&demo, "src/bin/tool.rs", R7_BARE_RS);
    symlink(demo.join("src/bin"), root.join("alias")).expect("alias -> demo/src/bin");
    assert!(
        root.join("alias")
            .symlink_metadata()
            .expect("lstat alias")
            .file_type()
            .is_symlink(),
        "fixture alias must be a directory symlink"
    );

    let run_alias = |content: &[u8]| {
        write_file(&demo, "src/bin/tool.rs", content);
        Command::new(bin)
            .current_dir(root)
            .args(["audit-rust", "alias/tool.rs"])
            .output()
            .expect("run positional audit-rust on alias/tool.rs")
    };

    // Violating root (no forbid): relative alias path -> exit 1 naming the
    // missing unconditional forbid.
    let violating = run_alias(R7_BARE_RS);
    assert_eq!(
        violating.status.code(),
        Some(1),
        "alias/tool.rs missing forbid must exit 1: stdout={} stderr={}",
        String::from_utf8_lossy(&violating.stdout),
        String::from_utf8_lossy(&violating.stderr)
    );
    let violating_err = String::from_utf8_lossy(&violating.stderr);
    assert!(
        violating_err.contains("forbid(unsafe_code)"),
        "alias/tool.rs stderr must name the missing forbid: {violating_err}"
    );

    // The absolute alias spelling must classify identically.
    let abs = Command::new(bin)
        .args(["audit-rust", &root.join("alias/tool.rs").to_string_lossy()])
        .output()
        .expect("run absolute alias audit-rust");
    assert_eq!(
        abs.status.code(),
        Some(1),
        "absolute alias/tool.rs missing forbid must exit 1: stdout={} stderr={}",
        String::from_utf8_lossy(&abs.stdout),
        String::from_utf8_lossy(&abs.stderr)
    );
    assert!(
        String::from_utf8_lossy(&abs.stderr).contains("forbid(unsafe_code)"),
        "absolute alias stderr must name the missing forbid"
    );

    // Replacing the real root with a forbid-bearing file (the alias link is
    // untouched) must make both the relative invocation pass with exit 0.
    let clean = run_alias(R7_CLEAN_FORBID_RS);
    assert_eq!(
        clean.status.code(),
        Some(0),
        "alias/tool.rs carrying forbid must exit 0: stdout={} stderr={}",
        String::from_utf8_lossy(&clean.stdout),
        String::from_utf8_lossy(&clean.stderr)
    );
}

#[cfg(unix)]
#[test]
fn cli_audit_rust_r9_p1_1_autobins_false_symlinked_main_not_heuristic_root() {
    // Codex R9 P1 #1 real-binary closure. `demo/Cargo.toml` sets
    // `autobins = false` and the only real target is the forbid-bearing
    // `src/lib.rs`; `src/main.rs` is a symlink to `../../shared/main.rs`
    // (bare content, and `shared/` has no Cargo.toml). The lexical walk finds
    // `demo/Cargo.toml` and reports the symlinked main is NOT a resolved
    // target; the new `saw_manifest` gate must suppress the legacy
    // `src/main.rs` heuristic, so positional `audit-rust demo/src/main.rs`
    // classifies the file as a non-root module and exits 0 instead of
    // enforcing the root forbid (pre-fix it exited 1 with MissingForbid).
    use std::os::unix::fs::symlink;

    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let tmp = TempDir::new("r9-cli-p1-1-heuristic-gate");
    let root = tmp.path();
    let demo = root.join("demo");
    write_file(
        &demo,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nautobins = false\n",
    );
    write_file(
        &demo,
        "src/lib.rs",
        b"#![forbid(unsafe_code)]\n\npub fn add(a: u32, b: u32) -> u32 { a + b }\n",
    );
    write_file(root, "shared/main.rs", R7_BARE_RS);
    symlink("../../shared/main.rs", demo.join("src/main.rs"))
        .expect("demo/src/main.rs -> ../../shared/main.rs");

    let run = Command::new(bin)
        .current_dir(root)
        .args(["audit-rust", "demo/src/main.rs"])
        .output()
        .expect("run positional audit-rust on the symlinked main");
    assert_eq!(
        run.status.code(),
        Some(0),
        "the manifest-listed-target set must gate the heuristic; the unlisted \
         symlinked main is a submodule, not a root: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let err = String::from_utf8_lossy(&run.stderr);
    assert!(
        !err.contains("forbid(unsafe_code)"),
        "a non-root file must not receive the root forbid diagnostic: {err}"
    );

    // Control: the genuine library root carries forbid and audits cleanly.
    let lib_run = Command::new(bin)
        .current_dir(root)
        .args(["audit-rust", "demo/src/lib.rs"])
        .output()
        .expect("run positional audit-rust on lib.rs");
    assert_eq!(
        lib_run.status.code(),
        Some(0),
        "the real forbid-bearing lib root must pass: stdout={} stderr={}",
        String::from_utf8_lossy(&lib_run.stdout),
        String::from_utf8_lossy(&lib_run.stderr)
    );
}

#[test]
fn cli_audit_rust_r9_p1_2_dotdot_exclude_inherits_inner_2015() {
    // Codex R9 P1 #2 real-binary closure for the exact shape cross-checked
    // against real Cargo 1.95 (`cargo metadata --no-deps` on
    // /tmp/r9p1-truth/F-dotdot): the outer workspace lists
    // `inner/crates/demo` with edition 2024; the inner workspace has
    // `members = ["crates/*"]` and `exclude = ["crates/../crates/demo"]`
    // with edition 2015. Cargo's RAW `starts_with(root.join(entry))` keeps
    // the literal `..`, so the exclude does NOT match and the inner 2015
    // workspace is selected; the path-less package-named bin (M + F + T
    // layout, autobins=false) is rescued by the 2015 legacy chain to
    // `src/demo.rs`, which carries the required forbid -> exit 0. Pre-fix
    // spawn-gate folded the `..`, skipped inner to outer 2024, and exited 2
    // with the modern M/F ambiguity.
    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let tmp = TempDir::new("r9-cli-p1-2-dotdot-exclude");
    let root = tmp.path();
    write_file(
        root,
        "Cargo.toml",
        b"[workspace]\nmembers = [\"inner/crates/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n",
    );
    write_file(
        root,
        "inner/Cargo.toml",
        b"[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/../crates/demo\"]\n\n\
          [workspace.package]\nedition = \"2015\"\n",
    );
    let member = root.join("inner/crates/demo");
    write_file(&member, "Cargo.toml", R7_MATRIX_MEMBER_TOML);
    write_file(&member, "src/main.rs", R7_BARE_RS);
    write_file(&member, "src/bin/demo.rs", R7_BARE_RS);
    write_file(&member, "src/demo.rs", R7_CLEAN_FORBID_RS);

    let out = Command::new(bin)
        .args([
            "audit-rust",
            "--crate-root",
            member.to_str().expect("member path is utf8"),
        ])
        .output()
        .expect("run spawn-gate audit-rust for R9 P1 #2 dotdot exclude");
    assert_eq!(
        out.status.code(),
        Some(0),
        "the literal `..` exclude must leave inner 2015 selected and resolve \
         forbid-bearing src/demo.rs cleanly: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !err.contains("cannot infer path") && !err.contains("multiple target files"),
        "must not hit the outer-2024 M/F ambiguity: {err}"
    );

    // Positional mode on the resolved legacy root classifies it as a root and
    // enforces the same forbid policy (already satisfied by the fixture).
    let file_out = Command::new(bin)
        .args(["audit-rust", &member.join("src/demo.rs").to_string_lossy()])
        .output()
        .expect("run positional audit-rust on resolved src/demo.rs");
    assert_eq!(
        file_out.status.code(),
        Some(0),
        "positional src/demo.rs is the inner-2015 resolved root and is clean: \
         stdout={} stderr={}",
        String::from_utf8_lossy(&file_out.stdout),
        String::from_utf8_lossy(&file_out.stderr)
    );
}

#[cfg(unix)]
#[test]
fn cli_audit_rust_r9_p1_3_combined_alias_directory_and_file_symlink() {
    // Codex R9 P1 #3 real-binary closure. TWO symlinks compose: a directory
    // alias `alias -> demo/src/bin` ABOVE the package (no Cargo.toml on the
    // lexical `alias/` ancestry) AND the flat bin
    // `demo/src/bin/tool.rs -> ../../../shared/tool_impl.rs` (the real file
    // lives outside every manifest). The new canonical-parent stage must
    // re-enter `demo/src/bin`, find `demo/Cargo.toml`, and match the
    // symlinked flat bin, so the root forbid policy is enforced through
    // `alias/tool.rs`. Pre-fix the full-canonical walk landed in manifest-less
    // shared/ and the non-conventional name failed the heuristic -> a
    // violating root exited 0.
    use std::os::unix::fs::symlink;

    let bin = env!("CARGO_BIN_EXE_spawn-gate");
    let tmp = TempDir::new("r9-cli-p1-3-combined-alias");
    let root = tmp.path();
    let demo = root.join("demo");
    write_file(
        &demo,
        "Cargo.toml",
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
    );
    write_file(root, "shared/tool_impl.rs", R7_BARE_RS);
    fs::create_dir_all(demo.join("src/bin")).expect("create demo/src/bin");
    symlink("../../../shared/tool_impl.rs", demo.join("src/bin/tool.rs"))
        .expect("demo/src/bin/tool.rs -> ../../../shared/tool_impl.rs");
    symlink("demo/src/bin", root.join("alias")).expect("alias -> demo/src/bin");
    assert!(
        root.join("alias")
            .symlink_metadata()
            .expect("lstat alias")
            .file_type()
            .is_symlink(),
        "fixture alias must be a directory symlink"
    );

    let run_alias = || {
        Command::new(bin)
            .current_dir(root)
            .args(["audit-rust", "alias/tool.rs"])
            .output()
            .expect("run positional audit-rust on combined alias/tool.rs")
    };

    // Violating target (no forbid): combined walk classifies the file as a
    // demo crate root -> exit 1 naming the missing forbid.
    let violating = run_alias();
    assert_eq!(
        violating.status.code(),
        Some(1),
        "combined alias+file-symlink missing forbid must exit 1: stdout={} stderr={}",
        String::from_utf8_lossy(&violating.stdout),
        String::from_utf8_lossy(&violating.stderr)
    );
    let violating_err = String::from_utf8_lossy(&violating.stderr);
    assert!(
        violating_err.contains("forbid(unsafe_code)"),
        "combined alias stderr must name the missing forbid: {violating_err}"
    );

    // Replace the out-of-tree implementation with a forbid-bearing root (both
    // symlinks untouched) -> the same invocation must now exit 0.
    write_file(root, "shared/tool_impl.rs", R7_CLEAN_FORBID_RS);
    let clean = run_alias();
    assert_eq!(
        clean.status.code(),
        Some(0),
        "combined alias+file-symlink carrying forbid must exit 0: stdout={} stderr={}",
        String::from_utf8_lossy(&clean.stdout),
        String::from_utf8_lossy(&clean.stderr)
    );
}
