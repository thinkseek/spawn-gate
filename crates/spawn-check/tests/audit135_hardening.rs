//! Regression tests for Audit 135 (6 P0 + 7 P1 + 4 P2) and Audit 141
//! (`spawn-check` AST helper deduplication & parsed-file reuse).

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use spawn_check::{
    CheckKind, Diagnostic, audit_core_purity, audit_crate_lint_attrs, audit_rust_tests,
    guard_token_stream, parse_meta_entries, parse_rust_source, verify_pure_move,
};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("sg-a135-{label}-{}-{id}", std::process::id()));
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
    audit_core_purity("crates/spawn-core/src/audit135.rs", source)
}

fn assert_parse_rejected(label: &str, source: &str, reason: &str) {
    let Err(err) = parse_rust_source("src/audit135.rs", source) else {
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
// P0-1: attribute brackets are scanned with full bounds (never skipped opaquely)
// ---------------------------------------------------------------------------

#[test]
fn p0_1_attribute_bracket_expressions_are_bounded() {
    let outer_unary = format!("#[a = {}x]\nfn f() {{}}\n", "!".repeat(300));
    assert_parse_rejected("outer-attr-unary", &outer_unary, "unary prefix");

    let inner_unary = format!("#![a = {}x]\nfn f() {{}}\n", "!".repeat(300));
    assert_parse_rejected("inner-attr-unary", &inner_unary, "unary prefix");

    let outer_binary = format!("#[a = {}1]\nfn f() {{}}\n", "1 + ".repeat(300));
    assert_parse_rejected("outer-attr-binary", &outer_binary, "binary operator chain");

    // Control: many sequential sibling attributes (`#[doc = "..."]`) must NOT
    // accumulate binary-chain counts across independent attributes.
    let mut many_docs = String::new();
    for i in 0..300 {
        let _ = writeln!(many_docs, "#[doc = \"line {i}\"]");
    }
    many_docs.push_str("pub fn f() {}\n");
    parse_rust_source("src/many_docs.rs", &many_docs)
        .expect("300 sequential #[doc = ...] attributes must parse");
}

// ---------------------------------------------------------------------------
// P0-2: token-stream pre-guard before every secondary `syn::parse2`
// ---------------------------------------------------------------------------

#[test]
fn p0_2_secondary_syn_parse2_calls_are_guarded() {
    // Deep `!` / `+` inside `assert!` and `assert_eq!` (macro bodies are
    // opaque during `syn::parse_file` and parsed via secondary `syn::parse2`).
    let deep_assert_unary = format!("#[test]\nfn t() {{ assert!({}true); }}\n", "!".repeat(300));
    let diags = audit_rust_tests("tests/p0_2.rs", &deep_assert_unary);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::ParseError && d.message.contains("unary prefix")),
        "deep `!` inside assert! must emit ParseError without overflowing: {diags:?}"
    );

    let deep_assert_eq_plus = format!(
        "#[test]\nfn t() {{ assert_eq!({}1, 1); }}\n",
        "1 + ".repeat(300)
    );
    let diags = audit_rust_tests("tests/p0_2.rs", &deep_assert_eq_plus);
    assert!(
        diags.iter().any(|d| d.kind == CheckKind::ParseError
            && d.message.contains("binary operator chain")),
        "deep `+` inside assert_eq! must emit ParseError without overflowing: {diags:?}"
    );

    // Deep `!` / `+` inside `#[cfg(...)]` and `#[cfg_attr(...)]` (both
    // rejected at pre-parse via P0-1 and guarded at secondary `syn::parse2`).
    let deep_cfg = format!("#[cfg({}test)]\nfn f() {{}}\n", "!".repeat(300));
    let diags = audit_core_purity("crates/spawn-core/src/p0_2_cfg.rs", &deep_cfg);
    assert!(
        diags.iter().any(|d| d.kind == CheckKind::ParseError),
        "deep `!` in #[cfg] must return ParseError: {diags:?}"
    );

    let deep_cfg_attr = format!(
        "#![forbid(unsafe_code)]\n#[cfg_attr({}1, allow(dead_code))]\nfn f() {{}}\n",
        "1 + ".repeat(300)
    );
    let diags = audit_crate_lint_attrs("crates/x/src/lib.rs", &deep_cfg_attr, true);
    assert!(
        diags.iter().any(|d| d.kind == CheckKind::ParseError),
        "deep `+` in #[cfg_attr] must return ParseError: {diags:?}"
    );

    // Macro invocation with deep `+` in move_check's secondary macro-arg parser
    // must not stack-overflow.
    let macro_src = format!("pub fn f() {{ custom_macro!({}1); }}\n", "1 + ".repeat(400));
    let report = verify_pure_move("src/lib.rs", &macro_src, &macro_src, &[]);
    assert!(
        report.ok,
        "identical file with deep macro args must verify without stack overflow: {report:?}"
    );

    // Direct `guard_token_stream` and `parse_meta_entries` checks.
    let unary_tokens: proc_macro2::TokenStream = format!("{}true", "!".repeat(200))
        .parse()
        .expect("tokenizes");
    assert_eq!(
        guard_token_stream(&unary_tokens),
        Err("unary prefix operator nesting")
    );
    assert!(parse_meta_entries(&unary_tokens).is_err());

    // Iteratively nested TokenTree::Group must fail closed without recursing.
    let mut nested = proc_macro2::TokenStream::new();
    for _ in 0..200 {
        let g = proc_macro2::Group::new(proc_macro2::Delimiter::Parenthesis, nested);
        nested = proc_macro2::TokenStream::from(proc_macro2::TokenTree::Group(g));
    }
    assert_eq!(guard_token_stream(&nested), Err("delimiter nesting"));
}

// ---------------------------------------------------------------------------
// P0-3: bound-context `+` never clears weak angle openers
// ---------------------------------------------------------------------------

#[test]
fn p0_3_bound_plus_does_not_clear_weak_angles() {
    let payload = format!(
        "type T = {}u8{};\n",
        "dyn Send + a<".repeat(160),
        ">".repeat(160)
    );
    assert_parse_rejected("dyn-send-weak-angle", &payload, "angle-bracket");

    // Control: long valid trait-bound `+` list still parses.
    let valid_bounds = format!("fn f<T: A{}>() {{}}\n", " + B".repeat(200));
    parse_rust_source("src/valid_bounds.rs", &valid_bounds)
        .expect("valid trait-bound `+` list must still parse");
}

// ---------------------------------------------------------------------------
// P0-4: Unicode / UTF-8-aware identifier lexing and angle detection
// ---------------------------------------------------------------------------

#[test]
fn p0_4_unicode_identifiers_are_lexed_as_single_identifiers() {
    let unicode_angles = format!("type T = {}u8{};\n", "é<".repeat(160), ">".repeat(160));
    assert_parse_rejected("unicode-angles", &unicode_angles, "angle-bracket");

    let unicode_postfix = format!("fn f(s: S) {{ let _ = s{}; }}\n", ".é".repeat(300));
    assert_parse_rejected("unicode-postfix", &unicode_postfix, "postfix call chain");

    let unicode_binary = format!("fn f() {{ let _ = {}é; }}\n", "é+".repeat(300));
    assert_parse_rejected("unicode-binary", &unicode_binary, "binary operator chain");

    // `aéimpl` is ONE identifier, NOT `a` + `é` + keyword `impl` (which would
    // flip `in_bound_context = true` and hide the following `+` chain).
    let unicode_nonkeyword = format!("fn f() {{ let _ = aéimpl{}; }}\n", "+1".repeat(300));
    assert_parse_rejected(
        "unicode-nonkeyword-impl",
        &unicode_nonkeyword,
        "binary operator chain",
    );

    // Control: valid Unicode identifiers parse cleanly.
    let valid = "fn café(é: u32, r#über: u32) -> u32 { let aéimpl = é + r#über; aéimpl }\n";
    parse_rust_source("src/valid_unicode.rs", valid).expect("valid Unicode identifiers must parse");
}

// ---------------------------------------------------------------------------
// P0-5: `@` pattern-binding nesting guard
// ---------------------------------------------------------------------------

#[test]
fn p0_5_pattern_at_binding_depth_is_bounded() {
    let deep_at = format!("fn f() {{ let {}x = 1; }}\n", "a @ ".repeat(160));
    assert_parse_rejected("deep-at-pattern", &deep_at, "pattern binding");

    // Control: many independent `@` bindings across `|` arms and `,` tuple
    // elements reset at pattern boundaries and parse cleanly.
    let mut many_arms = String::from("fn f(x: u32) -> u32 { match x { ");
    for i in 0..200 {
        let _ = write!(many_arms, "a @ {i} | ");
    }
    many_arms.push_str("a @ _ => a } }\n");
    parse_rust_source("src/valid_at_arms.rs", &many_arms)
        .expect("200 `|`-separated `@` pattern arms must parse");
}

// ---------------------------------------------------------------------------
// P0-6: single-`|` closure binder close resets `in_bound_context`
// ---------------------------------------------------------------------------

#[test]
fn p0_6_closure_binder_close_resets_bound_context() {
    let closure_dyn = format!(
        "fn f() {{ let _ = |_x: &dyn Fn()| {}1; }}\n",
        "1+".repeat(300)
    );
    assert_parse_rejected(
        "closure-dyn-bound-bypass",
        &closure_dyn,
        "binary operator chain",
    );

    // Also when the parameter type ends with `!` (which leaves `prev_expr_end`
    // false before the closing `|`).
    let closure_never = format!(
        "fn f() {{ let _ = |_x: &dyn Fn() -> !| {}1; }}\n",
        "1+".repeat(300)
    );
    assert_parse_rejected(
        "closure-never-bound-bypass",
        &closure_never,
        "binary operator chain",
    );

    // Control: valid closure with `+`-separated trait bounds in its parameter
    // type parses cleanly.
    let valid = "fn f() { let _ = |_x: &(dyn Fn() + Send + Sync)| 1 + 2; }\n";
    parse_rust_source("src/valid_closure_dyn.rs", valid)
        .expect("valid closure with trait-bound param must parse");
}

// ---------------------------------------------------------------------------
// P1-1 & P1-2: debug-safe prefix/arrow depth & combined recursion budget
// ---------------------------------------------------------------------------

#[test]
fn p1_1_and_p1_2_arrow_depth_and_combined_recursion_budget() {
    // 228 `fn() ->` arrows crashed debug `syn` (and ~58 overflow a 2 MiB debug
    // test thread); must reject cleanly well below the debug threshold.
    let arrows_228 = format!("type T = {}fn();\n", "fn() -> ".repeat(228));
    assert_parse_rejected("arrows-228", &arrows_228, "prefix/control");

    let arrows_40 = format!("type T = {}u8;\n", "fn() -> ".repeat(40));
    assert_parse_rejected("arrows-40", &arrows_40, "prefix/control");

    // Combined nesting where EVERY individual construct stays well below its
    // own limit (50 `(` + 50 `return ` + 50 `!` = 150 > 144 combined budget).
    let combined = format!(
        "fn f() {{ let _ = {}{}{}true{}; }}\n",
        "(".repeat(50),
        "return ".repeat(50),
        "!".repeat(50),
        ")".repeat(50)
    );
    assert_parse_rejected("combined-recursion", &combined, "combined recursion");

    // Control: nested fn() -> return types under the bound parse cleanly
    // in debug builds without stack overflow.
    let valid = format!("type T = {}u8;\n", "fn() -> ".repeat(24));
    parse_rust_source("src/valid_arrows.rs", &valid)
        .expect("24 nested fn() -> return types must parse");
}

// ---------------------------------------------------------------------------
// P2-1: `.method()` is not double-counted as two postfix nodes
// ---------------------------------------------------------------------------

#[test]
fn p2_1_method_call_chain_is_not_double_counted() {
    let valid_180 = format!("fn f(x: S) {{ let _ = x{}; }}\n", ".m()".repeat(180));
    parse_rust_source("src/valid_methods_180.rs", &valid_180)
        .expect("180 chained `.m()` calls must not be double-counted past 256");

    let valid_turbofish = format!("fn f(x: S) {{ let _ = x{}; }}\n", ".m::<u8>()".repeat(180));
    parse_rust_source("src/valid_methods_turbofish.rs", &valid_turbofish)
        .expect("180 chained `.m::<u8>()` calls must not be double-counted");

    let too_long = format!("fn f(x: S) {{ let _ = x{}; }}\n", ".m()".repeat(260));
    assert_parse_rejected("methods-260", &too_long, "postfix call chain");
}

// ---------------------------------------------------------------------------
// P1-3: `crate::`/`self::`/`super::` through private `use`/`extern crate` aliases
// ---------------------------------------------------------------------------

#[test]
fn p1_3_anchored_private_aliases_resolve_same_file_and_cross_file() {
    let same_file = r#"
use std as s;
extern crate std as ext_std;

fn f() {
    let _ = crate::s::fs::metadata(".");
    let _ = self::s::fs::metadata(".");
    let _ = crate::ext_std::process::Command::new("sh");
}

mod a {
    use std as local_s;
    mod b {
        fn g() {
            let _ = super::super::s::net::TcpListener::bind("127.0.0.1:0");
            let _ = super::local_s::fs::metadata(".");
        }
    }
}
"#;
    let diags = purity_diags(same_file);
    let fs_count = diags
        .iter()
        .filter(|d| d.message.contains("`std::fs`"))
        .count();
    let proc_count = diags
        .iter()
        .filter(|d| d.message.contains("`std::process`"))
        .count();
    let net_count = diags
        .iter()
        .filter(|d| d.message.contains("`std::net`"))
        .count();
    assert_eq!(fs_count, 3, "crate::s, self::s, super::local_s: {diags:?}");
    assert_eq!(proc_count, 1, "crate::ext_std::process: {diags:?}");
    assert_eq!(net_count, 1, "super::super::s::net: {diags:?}");

    // Cross-file `crate::s` and `super::s` via CLI `audit-core`.
    let dir = temp_dir("p1-3-cross-file");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("lib.rs"), "use std as s;\nmod child;\n").expect("write lib.rs");
    fs::write(
        src.join("child.rs"),
        "pub fn evil() {\n    let _ = crate::s::fs::metadata(\".\");\n    let _ = super::s::net::TcpListener::bind(\"127.0.0.1:0\");\n}\n",
    )
    .expect("write child.rs");
    let out = run_spawn_check("p1-3-cross-file", &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "cross-file crate::s / super::s must fail audit-core: {stderr}"
    );
    assert!(stderr.contains("std::fs"), "{stderr}");
    assert!(stderr.contains("std::net"), "{stderr}");
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// P1-4: `self` receiver (`impl`/`trait`/`Drop`), `const`/`static` clocks,
// and destructured pattern bindings
// ---------------------------------------------------------------------------

#[test]
fn p1_4_self_receiver_const_static_and_destructured_patterns() {
    let source = r"
use std::time::{Instant, SystemTime};

const E: SystemTime = SystemTime::UNIX_EPOCH;
static S: SystemTime = SystemTime::UNIX_EPOCH;

struct Holder {
    t: SystemTime,
}
struct Wrap(Instant);

impl Holder {
    fn check(&self) {
        let _ = self.t.elapsed();
    }
}

impl Drop for Holder {
    fn drop(&mut self) {
        let _ = self.t.elapsed();
    }
}

trait ClockTrait {
    fn stamp(&self) -> Instant;
    fn check_default(&self) {
        let _ = self.stamp().elapsed();
    }
}

fn destructured((t,): (SystemTime,), w: Wrap, h: Holder) {
    let (u,) = (t,);
    let _ = u.elapsed();
    let Wrap(i) = w;
    let _ = i.elapsed();
    let Holder { t: ht } = h;
    let _ = ht.elapsed();
    let _ = E.elapsed();
    let _ = S.elapsed();
}
";
    let diags = purity_diags(source);
    let sys_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    let inst_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    assert_eq!(
        sys_elapsed, 6,
        "Holder::check, Drop::drop, (u,), Holder{{t}}, const E, static S: {diags:?}"
    );
    assert_eq!(
        inst_elapsed, 2,
        "ClockTrait::check_default self.stamp(), Wrap(i): {diags:?}"
    );
}

// ---------------------------------------------------------------------------
// P1-5: `impl Deref for T { type Target = ... }` autoderef chains
// ---------------------------------------------------------------------------

#[test]
fn p1_5_deref_target_chains_catch_autoderef_elapsed() {
    let source = r"
use std::ops::Deref;
use std::time::SystemTime;

struct Inner(SystemTime);
impl Deref for Inner {
    type Target = SystemTime;
    fn deref(&self) -> &Self::Target { &self.0 }
}

struct Outer(Inner);
impl Deref for Outer {
    type Target = Inner;
    fn deref(&self) -> &Self::Target { &self.0 }
}

struct SelfCycle;
impl Deref for SelfCycle {
    type Target = SelfCycle;
    fn deref(&self) -> &Self::Target { self }
}

fn f(inner: &Inner, outer: &Outer, c: &SelfCycle) {
    let _ = inner.elapsed();
    let _ = outer.elapsed();
    let owned = Outer(Inner(SystemTime::UNIX_EPOCH));
    let _ = owned.elapsed();
    let _ = c;
}
";
    let diags = purity_diags(source);
    let count = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    assert_eq!(
        count, 3,
        "single-hop, multi-hop, and constructor-inferred Deref wrappers must flag: {diags:?}"
    );
}

// ---------------------------------------------------------------------------
// P1-6 & P2-2: generic trait bounds (`<T: Clock>`) & no `&dyn D` false positive
// ---------------------------------------------------------------------------

#[test]
fn p1_6_and_p2_2_generic_trait_bounds_and_no_unrelated_dyn_false_positive() {
    let source = r"
use std::time::{Instant, SystemTime};

trait Clock {
    fn now(&self) -> SystemTime;
}
trait Stamp {
    fn stamp() -> Instant;
}
struct PureDuration;
impl PureDuration {
    fn elapsed(&self) -> u64 { 0 }
}
trait Unrelated {
    fn now(&self) -> PureDuration;
}

fn generic_method<T: Clock>(t: &T) {
    let _ = t.now().elapsed();
}
fn generic_assoc<T: Stamp>() {
    let _ = T::stamp().elapsed();
}
fn where_bound<T>(t: &T) where T: Clock {
    let _ = t.now().elapsed();
}
fn dyn_clock(c: &dyn Clock) {
    let _ = c.now().elapsed();
}
fn dyn_unrelated(d: &dyn Unrelated) {
    let _ = d.now().elapsed();
}
";
    let diags = purity_diags(source);
    let sys_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    let inst_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    assert_eq!(
        sys_elapsed, 3,
        "generic_method, where_bound, and dyn_clock must flag; dyn_unrelated must NOT: {diags:?}"
    );
    assert_eq!(
        inst_elapsed, 1,
        "generic_assoc T::stamp() must flag: {diags:?}"
    );
}

// ---------------------------------------------------------------------------
// P1-7: `use std::include as inc;` / `use core::include as inc;` discovery
// ---------------------------------------------------------------------------

#[test]
fn p1_7_include_macro_aliases_are_discovered_and_audited() {
    for (label, import) in [
        ("std-include-alias", "use std::include as inc;"),
        ("core-include-alias", "use core::include as inc;"),
    ] {
        let dir = temp_dir(label);
        let src = dir.join("src");
        fs::create_dir_all(&src).expect("create src");
        fs::write(
            src.join("lib.rs"),
            format!("{import}\ninc!(\"evil.inc\");\n"),
        )
        .expect("write lib.rs");
        fs::write(
            src.join("evil.inc"),
            "pub fn leak() { let _ = std::fs::read(\"x\"); }\n",
        )
        .expect("write evil.inc");

        let out = run_spawn_check(label, &dir, &["audit-core", "src"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{label}: aliased include! target must be discovered and audited: {stderr}"
        );
        assert!(stderr.contains("std::fs"), "{label}: {stderr}");
        let _ = fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------------------
// P2-3: nested target-root markers in `path_is_example_or_bench`
// ---------------------------------------------------------------------------

#[test]
fn p2_3_nested_marker_directories_preserve_outer_target_root() {
    let src = r"
#[test]
fn cfg_test_check() {
    #[cfg(test)]
    assert_eq!(compute(), 1);
}
";
    // `tests/benches/helper.rs` and `src/a/examples/b.rs` have an outer
    // `tests`/`src` root -> `cfg(test)` IS active -> no NoAssertions!
    for path in [
        "tests/benches/helper.rs",
        "src/a/examples/b.rs",
        "crates/demo/tests/benches/helper.rs",
        "crates/demo/src/a/examples/b.rs",
    ] {
        let diags = audit_rust_tests(path, src);
        assert!(
            !diags.iter().any(|d| d.kind == CheckKind::NoAssertions),
            "{path}: outer tests/src root must keep cfg(test) active: {diags:?}"
        );
    }

    // `examples/foo/src/bar.rs` and `benches/foo/src/bar.rs` have an outer
    // `examples`/`benches` root -> `cfg(test)` is OFF -> NoAssertions!
    for path in [
        "examples/foo/src/bar.rs",
        "benches/foo/src/bar.rs",
        "crates/demo/examples/foo/src/bar.rs",
    ] {
        let diags = audit_rust_tests(path, src);
        assert!(
            diags.iter().any(|d| d.kind == CheckKind::NoAssertions),
            "{path}: outer examples/benches root must keep cfg(test) off: {diags:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// P2-4: expression/statement `include!` fragments audit cleanly under depth guard
// ---------------------------------------------------------------------------

#[test]
fn p2_4_expr_stmt_include_fragments_audit_without_false_parse_error() {
    // Pure expression/statement include succeeds cleanly (exit 0).
    let dir_pure = temp_dir("p2-4-pure-inc");
    let src_pure = dir_pure.join("src");
    fs::create_dir_all(&src_pure).expect("create src");
    fs::write(
        src_pure.join("lib.rs"),
        "pub fn f() {\n    include!(\"pure.inc\");\n}\npub fn g() -> u32 {\n    include!(\"expr.inc\")\n}\n",
    )
    .expect("write lib.rs");
    fs::write(src_pure.join("pure.inc"), "let x = 1 + 2;\nlet _ = x;\n").expect("write pure.inc");
    fs::write(src_pure.join("expr.inc"), "1 + 2\n").expect("write expr.inc");
    let out_pure = run_spawn_check("p2-4-pure", &dir_pure, &["audit-core", "src"]);
    let stderr_pure = String::from_utf8_lossy(&out_pure.stderr);
    assert!(
        out_pure.status.success(),
        "valid pure expr/stmt include! fragments must not false-error: {stderr_pure}"
    );
    let _ = fs::remove_dir_all(&dir_pure);

    // Impure statement include is caught with ImpureCoreIo (exit 1).
    let dir_evil = temp_dir("p2-4-evil-inc");
    let src_evil = dir_evil.join("src");
    fs::create_dir_all(&src_evil).expect("create src");
    fs::write(
        src_evil.join("lib.rs"),
        "pub fn f() {\n    include!(\"evil.inc\");\n}\n",
    )
    .expect("write lib.rs");
    fs::write(
        src_evil.join("evil.inc"),
        "let _ = std::fs::read_to_string(\"x\");\n",
    )
    .expect("write evil.inc");
    let out_evil = run_spawn_check("p2-4-evil", &dir_evil, &["audit-core", "src"]);
    let stderr_evil = String::from_utf8_lossy(&out_evil.stderr);
    assert_eq!(
        out_evil.status.code(),
        Some(1),
        "impure stmt include! fragment must fail with ImpureCoreIo: {stderr_evil}"
    );
    assert!(stderr_evil.contains("std::fs"), "{stderr_evil}");
    let _ = fs::remove_dir_all(&dir_evil);

    // Adversarial deeply nested fragment is rejected by the pre-parse guard.
    let dir_deep = temp_dir("p2-4-deep-inc");
    let src_deep = dir_deep.join("src");
    fs::create_dir_all(&src_deep).expect("create src");
    fs::write(
        src_deep.join("lib.rs"),
        "pub fn f() -> bool {\n    include!(\"deep.inc\")\n}\n",
    )
    .expect("write lib.rs");
    fs::write(
        src_deep.join("deep.inc"),
        format!("{}true\n", "!".repeat(300)),
    )
    .expect("write deep.inc");
    let out_deep = run_spawn_check("p2-4-deep", &dir_deep, &["audit-core", "src"]);
    let stderr_deep = String::from_utf8_lossy(&out_deep.stderr);
    assert_eq!(
        out_deep.status.code(),
        Some(1),
        "adversarial include! fragment must be rejected with ParseError: {stderr_deep}"
    );
    assert!(stderr_deep.contains("ParseError"), "{stderr_deep}");
    let _ = fs::remove_dir_all(&dir_deep);
}
