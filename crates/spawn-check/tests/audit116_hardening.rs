//! Regression tests for verified Audit 116 findings in `spawn-check`.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use spawn_check::{CheckKind, Diagnostic, audit_core_purity, audit_rust_tests, parse_rust_source};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("sg-a116-{label}-{}-{id}", std::process::id()));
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
    audit_core_purity("crates/spawn-core/src/audit116.rs", source)
}

fn assert_parse_rejected(label: &str, source: &str, reason: &str) {
    let Err(err) = parse_rust_source("src/audit116.rs", source) else {
        panic!("{label}: adversarial source must be rejected before syn::parse_file");
    };
    assert_eq!(err.kind, CheckKind::ParseError, "{label}: {err:?}");
    assert!(
        err.message.contains(reason),
        "{label}: expected `{reason}` in {:?}",
        err.message
    );
}

// ---------------------------------------------------------------------------
// P0-1 .. P0-4 / P2-1: pre-parse SIGABRT defense without false positives
// ---------------------------------------------------------------------------

#[test]
fn p0_1_prefix_and_control_keyword_nesting_is_bounded() {
    let returns = format!("fn f() {{ {}1; }}\n", "return ".repeat(300));
    assert_parse_rejected("returns", &returns, "prefix/control");

    let yields = format!("fn f() {{ {}1; }}\n", "yield ".repeat(300));
    assert_parse_rejected("yields", &yields, "prefix/control");

    let becomes = format!("fn f() {{ {}1; }}\n", "become ".repeat(300));
    assert_parse_rejected("becomes", &becomes, "prefix/control");

    let breaks = format!("fn f() {{ loop {{ {}1; }} }}\n", "break ".repeat(300));
    assert_parse_rejected("breaks", &breaks, "prefix/control");

    let ifs = format!(
        "fn f() {{ let _ = {}true {{ true }} else {{ false }}; }}\n",
        "if ".repeat(300)
    );
    assert_parse_rejected("ifs", &ifs, "prefix/control");

    let matches = format!(
        "fn f(x: u8) {{ let _ = {}x {{ _ => 1 }} {{ _ => 2 }}; }}\n",
        "match ".repeat(300)
    );
    assert_parse_rejected("matches", &matches, "prefix/control");

    let arrows = format!("type T = fn() {}fn();\n", "-> ".repeat(300));
    assert_parse_rejected("arrows", &arrows, "prefix/control");

    let for_binders = format!("type T = {}u8;\n", "for<'a> ".repeat(300));
    assert_parse_rejected("for-binders", &for_binders, "prefix/control");

    let multi_lifetime_binders = format!("type T = {}u8;\n", "for<'a, 'b> ".repeat(300));
    assert_parse_rejected(
        "multi-lifetime-binders",
        &multi_lifetime_binders,
        "prefix/control",
    );

    // Expression-introducing keywords must NOT reset active chains: a binary
    // chain containing `if`/`else`/`let`/`fn` still accumulates.
    let mixed = format!(
        "fn f() {{ let _ = 1 {}; }}\n",
        "+ if true {{ 1 }} else {{ 0 }} ".repeat(300)
    );
    assert_parse_rejected("mixed-keyword-chain", &mixed, "binary operator chain");

    // Multi-parameter single-`|` closure binders (`|a, b|`) must not reset
    // their own closure/control chain at the parameter comma.
    let multi_param_closures = format!("fn f() {{ let _ = {}1; }}\n", "|a, b| ".repeat(300));
    assert_parse_rejected(
        "multi-param-closures",
        &multi_param_closures,
        "chain nesting",
    );
}

#[test]
fn p0_2_bare_assignment_never_resets_and_ge_clears_weak_angles() {
    let assignments = format!("fn f() {{ let _ = {}", "x = ".repeat(300) + "1; }\n");
    assert_parse_rejected("assignments", &assignments, "binary operator chain");

    let ge_chain = format!(
        "fn f() {{ let _ = {}",
        "a<b && b>=a && ".repeat(300) + "true; }\n"
    );
    assert_parse_rejected("weak-angle-ge", &ge_chain, "binary operator chain");

    // Weak comparison openers must be cleared by `&&`, so a long valid
    // `a<b&&...` expression is not mistaken for nested angle brackets.
    let valid = format!("fn f() {{ foo({}true); }}\n", "a<b&&".repeat(150));
    parse_rust_source("src/valid_lt.rs", &valid)
        .expect("long `a<b&&...` expression must not trip the angle-bracket guard");

    // Comma-separated `a<b && b>=a` fragments reset at commas and parse.
    let fragmented = format!("fn f() {{ foo({}0); }}\n", "a<b && b>=a, ".repeat(150));
    parse_rust_source("src/valid_ge.rs", &fragmented)
        .expect("comma-separated weak comparisons must parse");
}

#[test]
fn p0_3_ranges_casts_postfix_and_for_binders_are_bounded() {
    let ranges = format!("fn f() {{ let _ = {}1; }}\n", ".. ".repeat(300));
    assert_parse_rejected("ranges", &ranges, "binary operator chain");

    let range_inclusive = format!("fn f() {{ let _ = {}1; }}\n", "..= ".repeat(300));
    assert_parse_rejected(
        "ranges-inclusive",
        &range_inclusive,
        "binary operator chain",
    );

    let casts = format!("fn f() {{ let _ = {}0; }}\n", "0 as u8 as ".repeat(300));
    assert_parse_rejected("casts", &casts, "binary operator chain");

    let calls = format!(
        "fn f() {{ let _ = {}; }}\n",
        "f".to_string() + &"()".repeat(300)
    );
    assert_parse_rejected("postfix-calls", &calls, "postfix call chain");

    let indexing = format!("fn f(a: [u8; 1]) {{ let _ = a{}; }}\n", "[0]".repeat(300));
    assert_parse_rejected("postfix-index", &indexing, "postfix call chain");
}

#[test]
fn p0_4_raw_identifiers_and_raw_strings_are_scanned_correctly() {
    // Raw identifiers must be ONE non-keyword identifier token: `r#let` must
    // not trigger the keyword `let` chain reset and hide a long binary chain.
    let raw_ident_chain = format!("fn f() {{ let _ = {}0; }}\n", "1 + r#let + ".repeat(300));
    assert_parse_rejected("raw-ident-chain", &raw_ident_chain, "binary operator chain");

    // Leading `r`/`br`/`cr` bytes must never be dropped by raw-string probing.
    let valid_idents = r####"
fn bravo(crate_name: u32) -> u32 { crate_name + 1 }
fn crates(rate: u32) -> u32 { rate }
fn raw(r#let: u32, r#type: u32) -> u32 { r#let + r#type }
const RAW: &str = r###"not code (((((((((( ))))))))))"###;
"####;
    parse_rust_source("src/raw_idents.rs", valid_idents)
        .expect("raw identifiers and raw strings must parse");

    // Delimiters inside raw strings with hashes are ignored by the guard.
    let raw_string = r####"const S: &str = r###"((((((((((((((((((((((((((((((("###;
"####;
    parse_rust_source("src/raw_string.rs", raw_string)
        .expect("delimiters inside raw strings must be ignored");
}

#[test]
fn p2_1_trait_bounds_and_opaque_macro_groups_do_not_false_positive() {
    // Trait-bound `+` lists are parsed iteratively by syn.
    let mut bound_list = String::from("A");
    for _ in 0..300 {
        bound_list.push_str(" + B");
    }
    let bounds = format!("fn f<T: {bound_list}>() {{}}\n");
    parse_rust_source("src/trait_bounds.rs", &bounds)
        .expect("long trait-bound `+` list must parse");

    let where_bounds = format!("fn f<T>() where T: {bound_list} {{}}\n");
    parse_rust_source("src/where_bounds.rs", &where_bounds)
        .expect("long where-clause bound list must parse");

    let multi_param_bounds = format!("fn f<T: {bound_list}, U: {bound_list}>() {{}}\n");
    parse_rust_source("src/multi_param_bounds.rs", &multi_param_bounds)
        .expect("multi-parameter trait-bound `+` lists must parse");

    // Opaque macro invocation token streams are not Rust expressions.
    let macro_tokens = format!(
        "fn f() {{ some_macro! {{ {} }}; }}\n",
        "A + B + ".repeat(300)
    );
    parse_rust_source("src/macro_tokens.rs", &macro_tokens)
        .expect("opaque macro token group must not trip chain counters");
}

// ---------------------------------------------------------------------------
// P1-1: associated fn and trait default method clock resolution
// ---------------------------------------------------------------------------

#[test]
fn p1_1_associated_fn_and_trait_default_clock_methods_resolve() {
    let source = r"
use std::time::Instant;
struct Clock;
impl Clock {
    fn new() -> Self { Clock }
    fn epoch() -> Instant { Instant::now() }
    fn stamp(&self) -> Instant { Instant::now() }
}
fn f() {
    let _ = Clock::new().stamp().elapsed();
    let _ = Clock::epoch().elapsed();
    let _ = Clock::new().epoch().elapsed();
}

trait Stamps {
    fn stamp(&self) -> Instant { Instant::now() }
}
struct Real;
impl Stamps for Real {}
fn g(c: &Real) {
    let _ = c.stamp().elapsed();
}
";
    let found = purity_diags(source);
    let instant = found
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    assert_eq!(
        instant, 4,
        "associated fn and trait default clock methods must resolve: {found:?}"
    );
}

#[test]
fn p1_1_trait_default_method_resolves_regardless_of_declaration_order() {
    let source = r"
use std::time::SystemTime;
struct Real;
impl Stamps for Real {}
trait Stamps {
    fn stamp(&self) -> SystemTime { SystemTime::now() }
}
fn g(c: &Real) {
    let _ = c.stamp().elapsed();
}
";
    let found = purity_diags(source);
    assert!(
        found
            .iter()
            .any(|d| d.message.contains("SystemTime::elapsed")),
        "trait declared after impl must still propagate: {found:?}"
    );
}

// ---------------------------------------------------------------------------
// P1-2: fixed-point order-independent module exports
// ---------------------------------------------------------------------------

#[test]
fn p1_2_reverse_order_module_reexport_resolves() {
    let source = r#"
mod b { pub use crate::a::s as t; }
mod a { pub use std as s; }
use crate::b::t;
fn f() { let _ = t::fs::read("x"); }
"#;
    let found = purity_diags(source);
    assert!(
        found.iter().any(|d| d.message.contains("std::fs")),
        "reverse-order cross-module re-export must resolve: {found:?}"
    );
}

#[test]
fn p1_2_nested_outer_inner_reexports_resolve() {
    for source in [
        r#"
mod outer {
    mod inner { pub use std as s; }
    pub use self::inner::s as t;
}
use crate::outer::t;
fn f() { let _ = t::fs::read("x"); }
"#,
        r#"
mod outer {
    pub use self::inner::s as t;
    mod inner { pub use std as s; }
}
use crate::outer::t;
fn f() { let _ = t::fs::read("x"); }
"#,
    ] {
        let found = purity_diags(source);
        assert!(
            found.iter().any(|d| d.message.contains("std::fs")),
            "nested outer/inner re-export must resolve: {found:?}\nsource:\n{source}"
        );
    }
}

// ---------------------------------------------------------------------------
// P1-3: root-group `use { ... }` / `use ::{ ... }` inside macro tokens
// ---------------------------------------------------------------------------

#[test]
fn p1_3_root_group_use_tree_in_macro_tokens_is_audited() {
    for source in [
        "macro_rules! m { () => { use {std as s}; use s::*; fn f() { let _ = fs::read(\"x\"); } }; }\n",
        "macro_rules! m { () => { use ::{std as s}; use s::*; fn f() { let _ = fs::read(\"x\"); } }; }\n",
    ] {
        let found = purity_diags(source);
        assert!(
            found
                .iter()
                .any(|d| d.message.contains("glob import") && d.message.contains("std")),
            "root-group macro use alias must authenticate the glob: {found:?}\nsource:\n{source}"
        );
    }
}

// ---------------------------------------------------------------------------
// P1-4: attribute-context macro path detection, RHS-only macro_rules, gated skip
// ---------------------------------------------------------------------------

#[test]
fn p1_4_non_attribute_macro_path_payload_is_not_a_module_edge() {
    let dir = temp_dir("macro-path-payload");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        src.join("lib.rs"),
        "some_macro! { path = \"../evil.rs\" }\nfn f() {}\n",
    )
    .expect("write lib.rs");
    let out = run_spawn_check("macro-path-payload", &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "non-attribute `path =` macro payload must not become a module edge (an escaping edge would exit 2): {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_4_attribute_context_non_literal_macro_path_fails_closed() {
    for (label, lib_rs) in [
        (
            "ast-path-metavar",
            "macro_rules! m { () => { #[path = $p] mod evil; }; }\n",
        ),
        (
            "cfg-attr-path-metavar",
            "macro_rules! m { () => { #[cfg_attr(not(test), path = $p)] mod evil; }; }\n",
        ),
    ] {
        let dir = temp_dir(label);
        let src = dir.join("src");
        fs::create_dir_all(&src).expect("create src");
        fs::write(src.join("lib.rs"), lib_rs).expect("write lib.rs");
        let out = run_spawn_check(label, &dir, &["audit-core", "src"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{label}: non-literal attribute-context path must fail closed: {stderr}"
        );
        assert!(
            stderr.contains("unresolved") && stderr.contains("path"),
            "{label}: {stderr}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn p1_4_macro_rules_lhs_matcher_path_is_not_modeled() {
    let dir = temp_dir("macro-rules-lhs");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        src.join("lib.rs"),
        "macro_rules! m { (#[path = \"../evil.rs\"] $x:item) => { $x }; }\nfn f() {}\n",
    )
    .expect("write lib.rs");
    let out = run_spawn_check("macro-rules-lhs", &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "macro_rules LHS matcher must not create a module edge (an escaping edge would exit 2): {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_4_cfg_test_gated_unresolved_include_is_skipped() {
    for (label, lib_rs) in [
        (
            "cfg-test-mod-include",
            "#[cfg(test)]\nmod hidden { include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/nope.rs\")); }\nfn f() {}\n",
        ),
        (
            "cfg-test-macro-include",
            "#[cfg(test)]\nmacro_rules! m { ($p:literal) => { include!($p); }; }\nfn f() {}\n",
        ),
    ] {
        let dir = temp_dir(label);
        let src = dir.join("src");
        fs::create_dir_all(&src).expect("create src");
        fs::write(src.join("lib.rs"), lib_rs).expect("write lib.rs");
        let out = run_spawn_check(label, &dir, &["audit-core", "src"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "{label}: cfg(test)-gated unresolved include must not fail the production audit: {stderr}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------------------
// P1-5: nested fake [package] manifests under src/
// ---------------------------------------------------------------------------

#[test]
fn p1_5_nested_fake_manifest_under_src_cannot_bypass_forbid_unsafe() {
    let dir = temp_dir("nested-fake-manifest");
    let src = dir.join("pkg").join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("lib.rs"), "pub fn l() {}\n").expect("write lib.rs");
    fs::write(
        src.join("Cargo.toml"),
        "[package]\nname = \"fake\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"other.rs\"\n",
    )
    .expect("write fake nested manifest");
    let out = run_spawn_check(
        "nested-fake-manifest",
        &dir,
        &["audit-lints", "pkg/src/lib.rs"],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "nested fake manifest under src must not hide MissingForbidUnsafe: {stderr}"
    );
    assert!(
        stderr.contains("forbid(unsafe_code)"),
        "expected MissingForbidUnsafe diagnostic: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_5_explicit_lib_path_escaping_package_root_fails_closed() {
    let dir = temp_dir("escape-lib-path");
    let src = dir.join("pkg").join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("lib.rs"), "pub fn l() {}\n").expect("write lib.rs");
    fs::write(
        dir.join("pkg/Cargo.toml"),
        "[package]\nname = \"pkg\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"../../escape.rs\"\n",
    )
    .expect("write manifest");
    let out = run_spawn_check("escape-lib-path", &dir, &["audit-lints", "pkg/src/lib.rs"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "explicit [lib].path escaping package root must fail closed: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// P1-6: integration-test cfg(test) model
// ---------------------------------------------------------------------------

#[test]
fn p1_6_integration_tests_model_cfg_test_as_active() {
    let src = r"
#[test]
fn cfg_test_assert_is_credited() {
    #[cfg(test)]
    assert_eq!(compute(), 1);
}
#[test]
fn cfg_test_tautology_is_caught() {
    #[cfg(test)]
    assert!(true);
}
";
    for path in ["tests/it.rs", "/tmp/tests/workspace/crates/demo/src/lib.rs"] {
        let diags = audit_rust_tests(path, src);
        assert!(
            !diags.iter().any(|d| {
                d.kind == CheckKind::NoAssertions
                    && d.message.contains("cfg_test_assert_is_credited")
            }),
            "{path}: cfg(test) assert must be credited: {diags:?}"
        );
        assert!(
            diags.iter().any(|d| {
                d.kind == CheckKind::TautologicalAssertion
                    && d.message.contains("cfg_test_tautology_is_caught")
            }),
            "{path}: live cfg(test) assert!(true) must be caught: {diags:?}"
        );
    }
}
