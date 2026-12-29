//! Regression tests for verified Audit 101 findings in `spawn-check`.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use spawn_check::{CheckKind, Diagnostic, audit_core_purity, parse_rust_source};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("sg-a101-{label}-{}-{id}", std::process::id()));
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

fn purity_diags(source: &str) -> Vec<Diagnostic> {
    audit_core_purity("crates/spawn-core/src/audit101.rs", source)
        .into_iter()
        .filter(|diag| diag.kind == CheckKind::ImpureCoreIo)
        .collect()
}

fn assert_parse_rejected(label: &str, source: &str, reason: &str) {
    let Err(err) = parse_rust_source("src/audit101.rs", source) else {
        panic!("{label}: adversarial source must be rejected before syn::parse_file");
    };
    assert_eq!(err.kind, CheckKind::ParseError, "{label}: {err:?}");
    assert!(
        err.message.contains(reason),
        "{label}: expected `{reason}` in {:?}",
        err.message
    );
}

// Audit 101 P1-1: every recursion-amplifying shape that SIGABRTs syn must be
// rejected by the linear pre-parse guard.
#[test]
fn p1_1_parse_guard_rejects_all_five_sigabrt_shapes() {
    let const_chain = format!("type T = {}u8;\n", "*const ".repeat(300));
    assert_parse_rejected("const-chain", &const_chain, "unary prefix");

    let lifetime_refs = format!("type T<'a> = {}u8;\n", "&'a ".repeat(300));
    assert_parse_rejected("lifetime-refs", &lifetime_refs, "unary prefix");

    let mut_refs = format!("type T<'a> = {}u8;\n", "&'a mut ".repeat(300));
    assert_parse_rejected("mut-refs", &mut_refs, "unary prefix");

    let closures = format!("fn f() {{ let _c = {}1; }}\n", "|| ".repeat(300));
    assert_parse_rejected("closures", &closures, "closure chain");

    let postfix = format!("fn f(x: S) {{ let _ = x{}; }}\n", ".a()".repeat(300));
    assert_parse_rejected("postfix", &postfix, "postfix call chain");

    let binary = format!("fn f() {{ let _ = {}1; }}\n", "1 + ".repeat(300));
    assert_parse_rejected("binary", &binary, "binary operator chain");
}

#[test]
fn p2_3_lt_comparisons_shifts_and_le_are_not_rejected() {
    let comparisons = format!("fn f() {{ foo({}x < 1); }}\n", "x < 1, ".repeat(300));
    parse_rust_source("src/lt.rs", &comparisons).expect("comma-separated `<` comparisons parse");
    for source in [
        format!("fn f() {{ foo({}x << 1); }}\n", "x << 1, ".repeat(300)),
        format!("fn f() {{ foo({}x <= 1); }}\n", "x <= 1, ".repeat(300)),
        "fn f() { let _ = 1 << 2 << 3; }\n".to_string(),
    ] {
        parse_rust_source("src/shift.rs", &source)
            .unwrap_or_else(|err| panic!("shift/`<=` must not be rejected: {err:?}\n{source}"));
    }
}

// Audit 101 P1-2 / P2-8: module exports are keyed by full resolved path and
// non-std module aliases resolve through canonicalize and glob keys.
#[test]
fn p1_2_full_path_module_exports_avoid_cross_module_false_positive() {
    let source = r#"
mod a { mod m { pub use std as s; } }
mod b { mod m { } }
use crate::b::m::s;
fn f() { let _ = s::fs::read("x"); }
"#;
    let found = purity_diags(source);
    assert!(
        !found.iter().any(|d| d.message.contains("std::fs")),
        "b::m has no export; a::m's export must not leak across modules: {found:?}"
    );
}

#[test]
fn p1_2_full_path_module_exports_fix_poison_overwrite() {
    // Same bare module name `m` under two parents: b::m is clean, a::m
    // exports the `std` root (poison for a wildcard import). Because a is
    // declared AFTER b, the old bare-name key let a::m overwrite b::m.
    let clean = r"
mod b { mod m { pub use std::cmp::Ordering as Ord; } }
mod a { mod m { pub use std as s; } }
use crate::b::m::*;
";
    let found = purity_diags(clean);
    assert!(
        !found.iter().any(|d| d.message.contains("glob import")),
        "a::m's poisoned exports must not overwrite clean b::m: {found:?}"
    );

    // Reverse declaration order: b is declared AFTER a, so the old bare-name
    // key let clean b::m overwrite a::m's poison and drop the fail-closed glob.
    let poisoned = r"
mod a { mod m { pub use std as s; } }
mod b { mod m { pub use std::cmp::Ordering as Ord; } }
use crate::a::m::*;
";
    let found = purity_diags(poisoned);
    assert!(
        found.iter().any(|d| d.message.contains("glob import")),
        "a::m's poisoned glob must still fail closed: {found:?}"
    );
}

#[test]
fn p1_2_module_alias_resolves_in_paths_and_globs() {
    for source in [
        r#"
mod a { mod m { pub use std as s; } }
use crate::a::m as n;
use n::*;
fn f() { let _ = s::fs::read("x"); }
"#,
        r#"
mod a { mod m { pub use std as s; } }
use crate::a::m as n;
fn f() { let _ = n::s::fs::read("x"); }
"#,
        r#"
mod a {
    mod m { pub use std as s; }
    mod inner {
        use super::m::s;
        pub fn f() { let _ = s::fs::read("x"); }
    }
}
"#,
        r#"
mod a {
    mod m { pub use std as s; }
    use self::m as n;
    fn f() { let _ = n::s::fs::read("x"); }
}
"#,
    ] {
        let found = purity_diags(source);
        assert!(
            found.iter().any(|d| d.message.contains("std::fs")),
            "module alias / full-path re-export must resolve: {found:?}\nsource:\n{source}"
        );
    }
}

// Audit 101 P1-3: `use ...::*` inside macro token streams is audited.
#[test]
fn p1_3_macro_token_use_glob_is_audited() {
    for source in [
        "macro_rules! m { () => { use std::*; }; }\n",
        "macro_rules! m { () => { use std as s; use s::*; }; }\n",
        "use std as s;\nmacro_rules! m { () => { use s::*; }; }\n",
    ] {
        let found = purity_diags(source);
        assert!(
            found
                .iter()
                .any(|d| d.message.contains("glob import") && d.message.contains("std")),
            "macro glob import must be flagged: {found:?}\nsource:\n{source}"
        );
    }
}

// Audit 101 P1-4: block-local inline module glob expansion is order-independent.
#[test]
fn p1_4_block_local_inline_module_glob_is_order_independent() {
    for source in [
        r#"fn f() {
    use m::*;
    mod m { pub use std as s; }
    let _ = s::fs::read("x");
}
"#,
        r#"fn f() {
    mod m { pub use std as s; }
    use m::*;
    let _ = s::fs::read("x");
}
"#,
    ] {
        let found = purity_diags(source);
        assert!(
            found.iter().any(|d| d.message.contains("std::fs")),
            "block-local mod glob must expand in both orders: {found:?}\nsource:\n{source}"
        );
    }
}

// Audit 101 P2-1: raw identifiers normalize across method/macro comparisons.
#[test]
fn p2_1_raw_identifiers_normalize_in_invariants() {
    let found = purity_diags("fn f(t: std::time::Instant) { let _ = t.r#elapsed(); }\n");
    assert!(
        found.iter().any(|d| d.message.contains("Instant::elapsed")),
        "raw r#elapsed must be flagged: {found:?}"
    );

    let macro_found = purity_diags(
        r"fn f() { let _ = vec![std::time::Instant::UNIX_EPOCH.r#elapsed()]; }
",
    );
    assert!(
        macro_found
            .iter()
            .any(|d| d.message.contains("SystemTime::elapsed")),
        "raw r#elapsed in macro tokens must be flagged: {macro_found:?}"
    );
}

// Audit 101 P2-2: clock-return prescan skips inactive cfg items, unwraps
// Option/Result clocks, tracks struct field clocks, and does not misclassify
// unrelated-type methods.
#[test]
fn p2_2_clock_elapsed_handles_cfg_wrappers_fields_and_method_types() {
    let source = r#"
use std::time::{Instant, SystemTime};

#[cfg(test)]
fn hidden_clock() -> Instant { unreachable!() }

#[cfg(any())]
fn hidden_any_clock() -> Instant { unreachable!() }

fn maybe_instant() -> Option<Instant> { None }
fn result_wall() -> Result<SystemTime, ()> { Err(()) }

struct Holder { at: Instant, wall: SystemTime }

fn f(h: &Holder) -> Result<(), ()> {
    let _ = hidden_clock().elapsed();
    let _ = hidden_any_clock().elapsed();
    let local: Option<Instant> = None;
    let _ = local.unwrap().elapsed();
    let _ = maybe_instant().expect("x").elapsed();
    let _ = result_wall()?.elapsed();
    let _ = h.at.elapsed();
    let _ = h.wall.elapsed();
    Ok(())
}
"#;
    let found = purity_diags(source);
    let instant = found
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    let system = found
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    assert_eq!(instant, 3, "unwrap/expect/field Instant clocks: {found:?}");
    assert_eq!(system, 2, "?/field SystemTime clocks: {found:?}");
    assert!(
        !found.iter().any(|d| d.message.contains("hidden_clock")),
        "cfg(test) helper must not be tracked: {found:?}"
    );

    let method_source = r"
use std::time::Instant;
struct Clock;
impl Clock {
    fn stamp(&self) -> Instant { unreachable!() }
}
struct Unrelated;
impl Unrelated {
    fn stamp(&self) -> u64 { 0 }
}
fn f(c: &Clock, u: &Unrelated) {
    let _ = c.stamp().elapsed();
    let _ = u.stamp().elapsed();
}
";
    let found = purity_diags(method_source);
    let instant = found
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    assert_eq!(
        instant, 1,
        "unrelated type method named stamp must not be classified as clock: {found:?}"
    );
}

// Audit 101 P1-5: unresolved include! targets fail closed with exit 2.
#[test]
fn p1_5_unresolved_include_targets_fail_closed() {
    let cases = [
        (
            "concat-env",
            "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/evil.rs\"));\n",
        ),
        (
            "macro-metavar",
            "macro_rules! m { ($p:literal) => { include!($p); }; }\n",
        ),
        ("direct-metavar", "fn f() { include!($p); }\n"),
    ];
    for (label, lib_rs) in cases {
        let dir = temp_dir(label);
        let src = dir.join("src");
        fs::create_dir_all(&src).expect("create src");
        fs::write(src.join("lib.rs"), lib_rs).expect("write lib.rs");
        let out = run_spawn_check(label, &dir, &["audit-core", "src"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{label}: unresolved include must exit 2: {stderr}"
        );
        assert!(
            stderr.contains("unresolved") && stderr.contains("include"),
            "{label}: stderr must describe unresolved include: {stderr}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

// Audit 101 P1-6: `path = "..."` inside opaque macro token streams is modeled.
#[test]
fn p1_6_macro_token_path_attributes_are_audited() {
    for (label, lib_rs) in [
        (
            "macro-path",
            "macro_rules! m { () => { #[path = \"evil.rs\"] mod evil; }; }\n",
        ),
        (
            "macro-cfg-attr-path",
            "macro_rules! m { () => { #[cfg_attr(not(test), path = \"evil.rs\")] mod evil; }; }\n",
        ),
    ] {
        let dir = temp_dir(label);
        let src = dir.join("src");
        fs::create_dir_all(&src).expect("create src");
        fs::write(src.join("lib.rs"), lib_rs).expect("write lib.rs");
        fs::write(
            src.join("evil.rs"),
            "pub fn evil() { let _ = std::fs::read(\"x\"); }\n",
        )
        .expect("write evil.rs");
        let out = run_spawn_check(label, &dir, &["audit-core", "src"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{label}: macro path target must be audited: {stderr}"
        );
        assert!(
            stderr.contains("evil.rs") && stderr.contains("std::fs"),
            "{label}: {stderr}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

// Audit 101 P2-6: intermediate symlinked directory under a file root exits 2.
#[test]
fn p2_6_intermediate_symlink_target_fails_closed() {
    let dir = temp_dir("intermediate-symlink");
    let src = dir.join("src");
    let outd = dir.join("outd");
    fs::create_dir_all(&src).expect("create src");
    fs::create_dir_all(&outd).expect("create outd");
    fs::write(src.join("lib.rs"), "mod linkdir;\n").expect("write lib.rs");
    fs::write(
        outd.join("mod.rs"),
        "pub fn evil() { let _ = std::fs::read(\"x\"); }\n",
    )
    .expect("write outd/mod.rs");
    std::os::unix::fs::symlink("../outd", src.join("linkdir")).expect("create symlink dir");
    let out = run_spawn_check("intermediate-symlink", &dir, &["audit-core", "src/lib.rs"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "intermediate symlink under file root must fail closed: {stderr}"
    );
    assert!(
        stderr.contains("symlink") || stderr.contains("linkdir"),
        "stderr must identify the symlink: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

// Audit 101 P1-7: audit-lints manifest resolution skips decoy manifests and
// fails closed on symlinked or unparseable manifests.
#[test]
fn p1_7_audit_lints_skips_decoy_manifest_and_resolves_package() {
    for (label, decoy) in [
        ("decoy-empty", ""),
        ("decoy-workspace", "[workspace]\nmembers = []\n"),
    ] {
        let dir = temp_dir(label);
        let src = dir.join("src");
        fs::create_dir_all(&src).expect("create src");
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"x\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"src/real.rs\"\n",
        )
        .expect("write root manifest");
        fs::write(
            src.join("real.rs"),
            "#![forbid(unsafe_code)]\npub fn r() {}\n",
        )
        .expect("write real.rs");
        fs::write(src.join("lib.rs"), "pub fn l() {}\n").expect("write lib.rs");
        fs::write(src.join("Cargo.toml"), decoy).expect("write decoy manifest");
        let out = run_spawn_check(label, &dir, &["audit-lints", "src/lib.rs"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "{label}: explicit [lib].path makes src/lib.rs a submodule, not a root: {stderr}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn p1_7_audit_lints_symlink_and_parse_error_manifest_fail_closed() {
    let dir = temp_dir("lints-symlink");
    let src = dir.join("pkg").join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        src.join("lib.rs"),
        "#![forbid(unsafe_code)]\npub fn l() {}\n",
    )
    .expect("write lib.rs");
    fs::write(
        dir.join("target.toml"),
        "[package]\nname = \"target\"\nversion = \"0.1.0\"\n",
    )
    .expect("write target manifest");
    std::os::unix::fs::symlink("../target.toml", dir.join("pkg/Cargo.toml"))
        .expect("symlink manifest");
    let out = run_spawn_check("lints-symlink", &dir, &["audit-lints", "pkg/src/lib.rs"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "symlinked manifest must fail closed with exit 2: {stderr}"
    );
    assert!(
        stderr.contains("symlink") || stderr.contains("manifest"),
        "{stderr}"
    );
    let _ = fs::remove_dir_all(&dir);

    let dir = temp_dir("lints-bad-toml");
    let src = dir.join("pkg").join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        src.join("lib.rs"),
        "#![forbid(unsafe_code)]\npub fn l() {}\n",
    )
    .expect("write lib.rs");
    fs::write(dir.join("pkg/Cargo.toml"), "not = [valid toml\n").expect("write bad manifest");
    let out = run_spawn_check("lints-bad-toml", &dir, &["audit-lints", "pkg/src/lib.rs"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "unparseable manifest must fail closed with exit 2: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}
