//! Regression tests for verified Audit 67 findings in `spawn-check`.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use spawn_check::invariants::audit_core_purity_ratcheted;
use spawn_check::{
    CheckKind, Diagnostic, LintAuditMode, audit_commit_map_usage, audit_core_purity,
    audit_rust_lints, audit_rust_tests, audit_rust_tests_in_ranges,
};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("sg-a67-{label}-{}-{id}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn purity_diags(src: &str) -> Vec<Diagnostic> {
    audit_core_purity("crates/spawn-core/src/audit67.rs", src)
}

fn has_message(diags: &[Diagnostic], needle: &str) -> bool {
    diags.iter().any(|d| d.message.contains(needle))
}

fn run_spawn_check(label: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spawn-check"))
        .current_dir(std::env::current_dir().expect("cwd"))
        .args(args)
        .env("SPAWN_CHECK_TEST_LABEL", label)
        .output()
        .expect("run spawn-check")
}

// Audit 67 P1-1: aliases declared inside macro token streams are bound and
// audited; metavariable binding positions fail closed.
#[test]
fn p1_1_macro_declared_use_alias_is_registered() {
    let src = r#"
macro_rules! hide { () => { use std as s; }; }
fn f() { let _ = s::fs::read("x"); }
"#;
    let diags = purity_diags(src);
    assert!(has_message(&diags, "`std::fs`"), "{diags:?}");
    assert!(diags.iter().any(|d| d.kind == CheckKind::ImpureCoreIo));
}

#[test]
fn p1_1_macro_invocation_use_alias_is_registered() {
    let src = r#"
hide! { use std as s; }
fn f() { let _ = s::fs::metadata("x"); }
"#;
    let diags = purity_diags(src);
    assert!(has_message(&diags, "`std::fs`"), "{diags:?}");
}

#[test]
fn p1_1_macro_declared_type_alias_is_registered() {
    let src = r"
macro_rules! t { () => { type S = std::time::SystemTime; }; }
fn f() { let _ = S::now(); }
";
    let diags = purity_diags(src);
    assert!(has_message(&diags, "SystemTime::now"), "{diags:?}");
}

#[test]
fn p1_1_macro_declared_extern_crate_alias_is_registered() {
    let src = r#"
macro_rules! e { () => { extern crate std as ext; }; }
fn f() { let _ = ext::fs::read("x"); }
"#;
    let diags = purity_diags(src);
    assert!(has_message(&diags, "`std::fs`"), "{diags:?}");
}

#[test]
fn p1_1_macro_metavariable_binding_fails_closed() {
    let use_src = r"
macro_rules! m { ($x:ident) => { use std as $x; }; }
";
    let diags = purity_diags(use_src);
    assert!(
        diags.iter().any(|d| d.message.contains("metavariable")),
        "metavariable use binding must fail closed: {diags:?}"
    );

    let type_src = r"
macro_rules! m { ($x:ident) => { type $x = std::time::SystemTime; }; }
";
    let diags = purity_diags(type_src);
    assert!(
        diags.iter().any(|d| d.message.contains("metavariable")),
        "metavariable type binding must fail closed: {diags:?}"
    );

    let extern_src = r"
macro_rules! m { ($x:ident) => { extern crate std as $x; }; }
";
    let diags = purity_diags(extern_src);
    assert!(
        diags.iter().any(|d| d.message.contains("metavariable")),
        "metavariable extern binding must fail closed: {diags:?}"
    );
}

// Audit 67 P1-2: nesting deeper than the old 32-level macro scan limit is
// still audited (no silent drop).
#[test]
fn p1_2_macro_scan_handles_40_nested_parens() {
    let inner = format!("{}std::fs::read(\"x\"){}", "(".repeat(40), ")".repeat(40));
    let src = format!("fn f() {{ assert!({inner}); }}\n");
    let diags = purity_diags(&src);
    assert!(
        has_message(&diags, "`std::fs`"),
        "deep macro nesting must not be dropped: {diags:?}"
    );
}

// Audit 67 P1-3: qualified-self paths `<S>::now()` / `<std::time::SystemTime>::now()`
// are resolved through the alias map and audited in both AST and macros.
#[test]
fn p1_3_qualified_self_paths_are_audited() {
    let src = r"
type S = std::time::SystemTime;
fn a() { let _ = <S>::now(); }
fn b() { let _ = <std::time::SystemTime>::now(); }
fn c() { let _ = <std::time::Instant>::now(); }
";
    let diags = purity_diags(src);
    let system = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::now"))
        .count();
    assert!(system >= 2, "both SystemTime forms must flag: {diags:?}");
    assert!(has_message(&diags, "Instant::now"), "{diags:?}");
}

#[test]
fn p1_3_macro_qualified_self_path_is_audited() {
    let src = r#"
type S = std::time::SystemTime;
fn f() { let _ = format!("{:?}", <S>::now()); }
fn g() { let _ = format!("{:?}", <std::time::Instant>::now()); }
"#;
    let diags = purity_diags(src);
    assert!(has_message(&diags, "SystemTime::now"), "{diags:?}");
    assert!(has_message(&diags, "Instant::now"), "{diags:?}");
}

// Audit 67 P1-4: raw `#[r#path]` / `#[r#cfg]` attributes are normalized by
// the audit-core module walker so a production raw-path module cannot hide
// under a `#[cfg(test)]` decoy edge.
#[test]
fn p1_4_raw_path_and_raw_cfg_module_edges_are_flagged() {
    let dir = temp_dir("raw-path");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        src.join("lib.rs"),
        "#[r#path = \"evil.rs\"]\nmod m;\n\n#[cfg(test)]\n#[path = \"evil.rs\"]\nmod tests;\n",
    )
    .expect("write lib.rs");
    fs::write(
        src.join("evil.rs"),
        "pub fn evil() { let _ = std::fs::read(\"x\"); }\n",
    )
    .expect("write evil.rs");
    let out = run_spawn_check("p1-4", &["audit-core", src.to_str().expect("utf8")]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "raw #[r#path] production edge must be audited: {stderr}"
    );
    assert!(stderr.contains("evil.rs"), "{stderr}");
    assert!(stderr.contains("std::fs"), "{stderr}");

    // Raw `#[r#cfg(test)]` must still be recognized as a test gate.
    let dir2 = temp_dir("raw-cfg");
    let src2 = dir2.join("src");
    fs::create_dir_all(&src2).expect("create src2");
    fs::write(
        src2.join("lib.rs"),
        "#[r#path = \"test_only.rs\"]\n#[r#cfg(test)]\nmod m;\n",
    )
    .expect("write lib.rs");
    fs::write(
        src2.join("test_only.rs"),
        "pub fn t() { let _ = std::fs::read(\"x\"); }\n",
    )
    .expect("write test_only.rs");
    let out2 = run_spawn_check("p1-4-cfg", &["audit-core", src2.to_str().expect("utf8")]);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert_eq!(
        out2.status.code(),
        Some(0),
        "raw cfg(test) edge must stay excluded: {stderr2}"
    );

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&dir2);
}

// Audit 67 P1-6: 20k nested delimiters return a clean ParseError diagnostic
// across every `syn::parse_file` entry point instead of aborting.
#[test]
fn p1_6_deep_delimiter_nesting_returns_parse_error_everywhere() {
    let depth = 20_000usize;
    let src = format!(
        "fn f() {{\n    {}{}\n}}\n",
        "(".repeat(depth),
        ")".repeat(depth)
    );
    let expect_parse_error = |diags: Vec<Diagnostic>, label: &str| {
        assert!(
            diags.iter().any(|d| d.kind == CheckKind::ParseError
                && d.message.contains("delimiter nesting")),
            "{label} must return a clean ParseError: {diags:?}"
        );
    };
    expect_parse_error(
        audit_core_purity("crates/spawn-core/src/deep.rs", &src),
        "audit-core",
    );
    expect_parse_error(audit_rust_tests("tests/deep.rs", &src), "audit-tests");
    expect_parse_error(
        audit_rust_tests_in_ranges("tests/deep.rs", &src, &[(1, 1)]),
        "audit-tests-in-ranges",
    );
    expect_parse_error(
        audit_rust_lints("src/deep.rs", &src, LintAuditMode::Root),
        "audit-lints",
    );
    expect_parse_error(
        audit_commit_map_usage("src/deep.rs", &src),
        "audit-commit-map",
    );
    expect_parse_error(
        audit_core_purity_ratcheted("crates/spawn-core/src/deep.rs", &src).0,
        "audit-core-ratcheted",
    );
}

#[test]
fn p1_6_delimiters_inside_strings_comments_and_chars_are_ignored() {
    let many = "(".repeat(500);
    let src = format!(
        "// {many}\n/* {many} /* nested {many} */ */\n\
         const S: &str = \"{many}\";\n\
         const R: &str = r#\"{many}\"#;\n\
         const C: char = '(';\n\
         fn f() {{ let _ = S; let _ = R; let _ = C; }}\n"
    );
    let diags = audit_core_purity("crates/spawn-core/src/strings.rs", &src);
    assert!(
        !diags.iter().any(|d| d.kind == CheckKind::ParseError),
        "delimiters inside strings/comments must not trip the guard: {diags:?}"
    );
}

// Audit 67 P2-1: a 35-element reversed alias chain converges (no fixed
// 32-round cap) and still resolves to the canonical std path.
#[test]
fn p2_1_35_element_reversed_alias_chain_converges() {
    let mut src = String::new();
    for i in 1..=35 {
        let _ = writeln!(src, "use s{i} as s{};", i - 1);
    }
    src.push_str("use std as s35;\n");
    src.push_str("fn f() { let _ = s0::fs::read(\"x\"); }\n");
    let diags = purity_diags(&src);
    assert!(
        has_message(&diags, "`std::fs`"),
        "35-element chain must converge and flag std::fs: {diags:?}"
    );
    assert!(
        !diags.iter().any(|d| d.message.contains("did not converge")),
        "chain within the dynamic cap must converge: {diags:?}"
    );
}

// Audit 67 P2-2: cross-module `pub use` / `pub type` aliases are tracked and
// `.elapsed()` on clock receivers (including UNIX_EPOCH) is flagged.
#[test]
fn p2_2_cross_module_pub_use_std_alias_is_flagged() {
    let src = r#"
mod m { pub use std as s; }
use m::s;
fn f() { let _ = s::fs::read("x"); }
"#;
    let diags = purity_diags(src);
    assert!(has_message(&diags, "`std::fs`"), "{diags:?}");

    let direct = r#"
mod m { pub use std as s; }
fn f() { let _ = crate::m::s::fs::read("x"); }
"#;
    let diags = purity_diags(direct);
    assert!(has_message(&diags, "`std::fs`"), "{diags:?}");

    let nested = r#"
mod m { pub use std as s; }
mod n {
    use crate::m::s;
    fn f() { let _ = s::fs::read("x"); }
}
"#;
    let diags = purity_diags(nested);
    assert!(has_message(&diags, "`std::fs`"), "{diags:?}");
}

#[test]
fn p2_2_cross_module_pub_type_clock_alias_is_flagged() {
    let src = r"
mod m { pub type S = std::time::SystemTime; }
use m::S;
fn f() { let _ = S::now(); }
";
    let diags = purity_diags(src);
    assert!(has_message(&diags, "SystemTime::now"), "{diags:?}");

    let imported = r"
mod m {
    use std::time::SystemTime;
    pub type S = SystemTime;
}
use m::S;
fn f() { let _ = S::now(); }
";
    let diags = purity_diags(imported);
    assert!(has_message(&diags, "SystemTime::now"), "{diags:?}");
}

#[test]
fn p2_2_file_scope_pub_reexport_of_std_root_and_clock_is_diagnosed() {
    let root = "pub use std as s;\n";
    let diags = purity_diags(root);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::ImpureCoreIo && d.message.contains("re-export")),
        "file-scope pub use std as s must be diagnosed: {diags:?}"
    );

    let clock = "pub type S = std::time::SystemTime;\n";
    let diags = purity_diags(clock);
    assert!(
        diags.iter().any(|d| d.kind == CheckKind::ImpureCoreIo
            && d.message.contains("re-export")
            && d.message.contains("SystemTime")),
        "file-scope pub type clock alias must be diagnosed: {diags:?}"
    );
}

#[test]
fn p2_2_elapsed_on_clock_receivers_is_flagged() {
    let src = r"
fn a() { let _ = std::time::SystemTime::UNIX_EPOCH.elapsed(); }
type S = std::time::SystemTime;
fn b() { let _ = S::UNIX_EPOCH.elapsed(); }
fn c() { use std::time::UNIX_EPOCH; let _ = UNIX_EPOCH.elapsed(); }
fn d() { let _ = std::time::Instant::now().elapsed(); }
fn e() {
    let t = std::time::SystemTime::UNIX_EPOCH;
    let _ = t.elapsed();
}
fn g(t: std::time::Instant) { let _ = t.elapsed(); }
";
    let diags = purity_diags(src);
    let system = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    assert!(system >= 4, "UNIX_EPOCH elapsed forms must flag: {diags:?}");
    assert!(
        diags
            .iter()
            .filter(|d| d.message.contains("Instant::elapsed"))
            .count()
            >= 2,
        "Instant elapsed forms must flag: {diags:?}"
    );
    assert!(
        has_message(&diags, "Instant::elapsed"),
        "Instant elapsed must flag: {diags:?}"
    );

    let clean = "fn f(d: std::time::Duration) { let _ = d.as_secs(); }\n";
    let diags = purity_diags(clean);
    assert!(
        !has_message(&diags, "elapsed"),
        "non-clock method must stay clean: {diags:?}"
    );
}

// Audit 67 P2-7: audit-core reads files through the bounded regular-file
// reader (oversized inputs are refused with exit 2, not read unbounded).
#[test]
fn p2_7_audit_core_rejects_oversized_file() {
    let dir = temp_dir("oversized");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    let oversized = src.join("lib.rs");
    let mut payload = String::with_capacity(16 * 1024 * 1024 + 16);
    payload.push_str("// ");
    while payload.len() <= 16 * 1024 * 1024 + 1 {
        payload.push('x');
    }
    payload.push('\n');
    fs::write(&oversized, payload).expect("write oversized lib.rs");
    let out = run_spawn_check("p2-7", &["audit-core", src.to_str().expect("utf8")]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "oversized audited file must be refused: {stderr}"
    );
    assert!(stderr.contains("exceeds limit"), "{stderr}");
    let _ = fs::remove_dir_all(&dir);
}
