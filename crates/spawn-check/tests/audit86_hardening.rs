//! Regression tests for verified Audit 86 findings in `spawn-check`.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use spawn_check::{CheckKind, audit_core_purity, audit_rust_tests};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("sg-a86-{label}-{}-{id}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_spawn_check(label: &str, cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spawn-check"))
        .current_dir(cwd)
        .args(args)
        .env("SPAWN_CHECK_TEST_LABEL", label)
        .output()
        .expect("run spawn-check")
}

/// Audit a fixture root with `audit-core` and require exit 1 + impure finding.
fn assert_impure_target(label: &str, lib_rs: &str, target_rel: &str, target_src: &str) {
    let dir = temp_dir(label);
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("lib.rs"), lib_rs).expect("write lib.rs");
    let target = src.join(target_rel);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).expect("create target parent");
    }
    fs::write(&target, target_src).expect("write target");
    let out = run_spawn_check(label, &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "{label}: target {target_rel} must be audited and fail purity: {stderr}"
    );
    assert!(stderr.contains(target_rel), "{label}: {stderr}");
    assert!(stderr.contains("std::fs"), "{label}: {stderr}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_3_production_include_keeps_file_with_test_mod_edge_audited() {
    assert_impure_target(
        "include-test-mod",
        "#[cfg(test)]\nmod evil;\n\ninclude!(\"evil.rs\");\n",
        "evil.rs",
        "pub fn evil() { let _ = std::fs::read(\"x\"); }\n",
    );
}

#[test]
fn p1_3_cfg_attr_path_branch_is_production_reachable() {
    assert_impure_target(
        "cfg-attr-path",
        "#[cfg_attr(not(test), path = \"evil.rs\")]\nmod evil;\n",
        "evil.rs",
        "pub fn evil() { let _ = std::fs::read(\"x\"); }\n",
    );
}

#[test]
fn p1_3_nested_inline_and_local_mod_includes_are_modeled() {
    // include! inside an inline module and inside a local mod in a function
    // body must both be modeled as production edges to evil.rs.
    assert_impure_target(
        "nested-inline-include",
        "mod outer { include!(\"evil.rs\"); }\n",
        "evil.rs",
        "pub fn evil() { let _ = std::fs::read(\"x\"); }\n",
    );
    assert_impure_target(
        "local-mod-include",
        "fn f() { mod local { include!(\"evil.rs\"); } }\n",
        "evil.rs",
        "pub fn evil() { let _ = std::fs::read(\"x\"); }\n",
    );
}

#[test]
fn p1_4_non_rs_path_target_inside_root_is_audited() {
    assert_impure_target(
        "non-rs-path",
        "#[path = \"evil.txt\"]\nmod evil;\n",
        "evil.txt",
        "pub fn evil() { let _ = std::fs::read(\"x\"); }\n",
    );
}

#[test]
fn p1_4_out_of_root_path_and_include_fail_closed_exit_2() {
    for (label, loader) in [
        (
            "outside-path",
            "#[path = \"../outside.rs\"]\nmod outside;\n",
        ),
        ("outside-include", "include!(\"../outside.rs\");\n"),
    ] {
        let dir = temp_dir(label);
        let src = dir.join("src");
        fs::create_dir_all(&src).expect("create src");
        fs::write(src.join("lib.rs"), loader).expect("write lib.rs");
        fs::write(
            dir.join("outside.rs"),
            "pub fn outside() { let _ = std::fs::read(\"x\"); }\n",
        )
        .expect("write outside.rs");
        let out = run_spawn_check(label, &dir, &["audit-core", "src"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{label}: out-of-root target must fail closed with exit 2: {stderr}"
        );
        assert!(stderr.contains("outside.rs"), "{label}: {stderr}");
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn p1_5_deep_generic_unary_and_else_if_return_parse_error() {
    let generic = format!(
        "type T = {}u8{};\n",
        "Vec<".repeat(1_000),
        ">".repeat(1_000)
    );
    let diags = audit_core_purity("crates/spawn-core/src/deep_generic.rs", &generic);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::ParseError && d.message.contains("angle-bracket")),
        "1000 nested Vec<...> must return ParseError: {diags:?}"
    );

    let unary = format!("fn f() {{\n    let _ = {}true;\n}}\n", "!".repeat(5_000));
    let diags = audit_rust_tests("tests/deep_unary.rs", &unary);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::ParseError && d.message.contains("unary prefix")),
        "5000 leading ! must return ParseError: {diags:?}"
    );

    let mut else_if = String::from("fn f(x: u32) -> u32 {\n    if x == 0 { 0 }");
    for i in 1..=300 {
        let _ = write!(else_if, " else if x == {i} {{ {i} }}");
    }
    else_if.push_str(" else { 0 }\n}\n");
    let diags = audit_core_purity("crates/spawn-core/src/deep_else_if.rs", &else_if);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::ParseError && d.message.contains("else-if")),
        "deep else-if chain must return ParseError: {diags:?}"
    );
}

#[test]
fn p1_7_audit_lints_resolves_manifest_custom_lib_and_bin_paths() {
    let dir = temp_dir("lints-manifest-roots");
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"x\"\nversion = \"0.1.0\"\n\n\
         [lib]\npath = \"src/root.rs\"\n\n\
         [[bin]]\nname = \"tool\"\npath = \"src/tool/entry.rs\"\n",
    )
    .expect("write manifest");
    fs::create_dir_all(dir.join("src/tool")).expect("create tool dir");
    fs::write(dir.join("src/root.rs"), "pub fn root() {}\n").expect("write root.rs");
    fs::write(dir.join("src/tool/entry.rs"), "fn main() {}\n").expect("write entry.rs");

    let out = run_spawn_check("custom-lib", &dir, &["audit-lints", "src/root.rs"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "custom [lib].path root must require forbid(unsafe_code): {stderr}"
    );
    assert!(stderr.contains("forbid(unsafe_code)"), "{stderr}");

    let out = run_spawn_check("custom-bin", &dir, &["audit-lints", "src/tool/entry.rs"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "custom [[bin]].path root must require forbid(unsafe_code): {stderr}"
    );
    assert!(stderr.contains("forbid(unsafe_code)"), "{stderr}");

    fs::write(
        dir.join("src/root.rs"),
        "#![forbid(unsafe_code)]\npub fn root() {}\n",
    )
    .expect("rewrite root.rs");
    fs::write(
        dir.join("src/tool/entry.rs"),
        "#![forbid(unsafe_code)]\nfn main() {}\n",
    )
    .expect("rewrite entry.rs");
    for path in ["src/root.rs", "src/tool/entry.rs"] {
        let out = run_spawn_check("custom-ok", &dir, &["audit-lints", path]);
        assert!(
            out.status.success(),
            "{path} with forbid(unsafe_code) must pass: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
