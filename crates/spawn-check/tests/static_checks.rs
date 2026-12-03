#![allow(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use spawn_check::{
    CORE_PURITY_BASELINE, CheckKind, ExplicitPathRole, LintAuditMode, Severity,
    audit_cargo_manifest, audit_commit_map_usage, audit_core_purity, audit_core_purity_ratcheted,
    audit_crate_lint_attrs, audit_crate_lint_attrs_allowing, audit_rust_lints, audit_rust_tests,
    check_explicit_path_endpoint, extract_cargo_target_roots, file_inner_attr_signature,
    is_regular_diff_mode, module_directory, module_directory_with_roots, parse_ls_tree_modes,
    parse_ls_tree_name_only_z, parse_raw_diff_z, resolve_mod_candidates,
    resolve_mod_candidates_with_roots, tree_mode_map, verify_pure_move,
    verify_pure_move_with_context, verify_pure_move_with_head_tree,
};

#[test]
fn catches_empty_tautological_no_assert_and_swallowed_tests() {
    let src = r"
        #[test]
        fn empty_one() {}

        #[test]
        fn noop_unit() {
            ();
        }

        #[test]
        fn assert_true_only() {
            assert!(true);
        }

        #[test]
        fn assert_eq_same() {
            let value = 42;
            assert_eq!(value, value);
        }

        #[test]
        fn assert_inline_eq_same() {
            let x = 7;
            assert!(x == x);
        }

        #[test]
        fn no_assertion_body() {
            let x = 1 + 2;
            let _y = x * 3;
        }

        #[test]
        fn swallowed_check() {
            let _ = verify_something();
        }

        #[test]
        fn valid_test_with_cleanup() {
            let got = 2 + 2;
            assert_eq!(got, 4);
            let _ = std::option::Option::Some(got);
        }

        #[test]
        #[should_panic]
        fn panic_test_needs_no_assert() {
            let v: Vec<i32> = Vec::new();
            let _ = v[0];
        }
    ";

    let diags = audit_rust_tests("crates/demo/src/lib.rs", src);
    let kinds: Vec<CheckKind> = diags.iter().map(|d| d.kind).collect();
    assert!(kinds.contains(&CheckKind::EmptyTestBody), "{diags:?}");
    // Codex High R3 P2-8: only `assert!(true)` is a provably deterministic
    // tautology here. `assert_eq!(value, value)` compares a variable and
    // `assert!(x == x)` is a binary comparison with potentially overloaded
    // `PartialEq`; both are meaningful checks and no longer flagged.
    assert_eq!(
        kinds
            .iter()
            .filter(|&&k| k == CheckKind::TautologicalAssertion)
            .count(),
        1,
        "{diags:?}"
    );
    assert!(kinds.contains(&CheckKind::NoAssertions), "{diags:?}");
    assert!(kinds.contains(&CheckKind::SwallowedResult), "{diags:?}");
    // Valid tests must not produce any diagnostics.
    assert!(
        !diags
            .iter()
            .any(|d| d.message.contains("valid_test_with_cleanup")),
        "{diags:?}"
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.message.contains("panic_test_needs_no_assert")),
        "{diags:?}"
    );
}

#[test]
fn cargo_manifest_and_crate_lint_guards() {
    let missing_lints = r#"
        [package]
        name = "rogue"
        version = "0.1.0"
    "#;
    let diags = audit_cargo_manifest("crates/rogue/Cargo.toml", missing_lints, true);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::MissingWorkspaceLints)
    );

    let override_lints = r#"
        [package]
        name = "rogue"
        build = "hack.rs"
        [lib]
        proc-macro = true
        [lints.clippy]
        all = "allow"
    "#;
    let diags = audit_cargo_manifest("crates/rogue/Cargo.toml", override_lints, true);
    assert!(diags.iter().any(|d| d.kind == CheckKind::BuildTimeConfig));
    assert!(diags.iter().any(|d| d.kind == CheckKind::LintOverride));

    let valid_toml = r#"
        [package]
        name = "good"
        version.workspace = true

        [lints]
        workspace = true
    "#;
    let clean = audit_cargo_manifest("crates/good/Cargo.toml", valid_toml, true);
    assert!(clean.is_empty(), "unexpected diagnostics: {clean:?}");

    let smuggled_rust = r"
        #![allow(clippy::all)]
        pub fn f() {}
    ";
    let rust_diags = audit_crate_lint_attrs("crates/good/src/lib.rs", smuggled_rust, true);
    assert!(
        rust_diags
            .iter()
            .any(|d| d.kind == CheckKind::DisallowedCrateAllow)
    );
    assert!(
        rust_diags
            .iter()
            .any(|d| d.kind == CheckKind::MissingForbidUnsafe)
    );

    let clean_rust = r"
        #![forbid(unsafe_code)]
        #![warn(missing_docs)]
        pub fn f() {}
    ";
    assert!(audit_crate_lint_attrs("crates/good/src/lib.rs", clean_rust, true).is_empty());
    assert!(
        audit_crate_lint_attrs_allowing(
            "crates/good/src/lib.rs",
            "#![forbid(unsafe_code)]\n#![allow(missing_docs)]\n",
            true,
            &["missing_docs"]
        )
        .is_empty()
    );
}

#[test]
fn pure_move_verifier_accepts_visibility_promotion_and_rejects_edits() {
    let base = r"
        use std::fmt::Write;

        fn helper(x: i32) -> i32 {
            let v = pair(x, x + 1,);
            v[0] + v[1]
        }

        pub fn top() -> i32 {
            helper(3)
        }
    ";
    let head = r"
        mod helper;
        use helper::helper;

        pub fn top() -> i32 {
            helper(3)
        }
    ";
    let added = r"
        pub(super) fn helper(x: i32) -> i32 {
            let v = pair(x, x + 1);
            v[0] + v[1]
        }
    ";
    let report = verify_pure_move(
        "crates/demo/src/lib.rs",
        base,
        head,
        &[("crates/demo/src/helper.rs", added)],
    );
    assert!(report.ok, "expected valid pure move, got: {report:?}");
    assert_eq!(report.moved_items, 1);

    // Mutating `+ 1` -> `+ 2` must fail pure move.
    let altered = added.replace("x + 1", "x + 2");
    let bad = verify_pure_move(
        "crates/demo/src/lib.rs",
        base,
        head,
        &[("crates/demo/src/helper.rs", &altered)],
    );
    assert!(!bad.ok);
    assert!(!bad.violations.is_empty());
}

#[test]
fn core_purity_and_commit_map_invariants() {
    let impure = r#"
        use std::fs::read_to_string;
        pub fn now() -> std::time::SystemTime {
            std::time::SystemTime::now()
        }
        #[cfg(test)]
        mod tests {
            #[test]
            fn ok_in_test() {
                let _ = std::fs::metadata(".");
            }
        }
    "#;
    let diags = audit_core_purity("crates/spawn-core/src/demo.rs", impure);
    assert_eq!(diags.len(), 2, "{diags:?}");
    assert!(diags.iter().all(|d| d.severity == Severity::Error));

    let raw_cmp = r"
        pub fn check_head(stored_commit: &str, live_sha: &str) -> bool {
            stored_commit == live_sha
        }
        pub fn check_mapped(map: &CommitMap, stored_commit: &str, live_sha: &str) -> bool {
            map.resolve_commit(stored_commit) == live_sha
        }
    ";
    let warnings = audit_commit_map_usage("crates/spawn-cli/src/verify.rs", raw_cmp);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(warnings[0].kind, CheckKind::UnmappedCommitCompare);
    assert!(warnings[0].message.contains("check_head"));
}

#[test]
fn bare_semicolon_after_comment_is_an_empty_test_body_at_attr_line() {
    // Mirrors scripts/rsi/test-gate.sh's `rust-emptied-comment` case: a body
    // containing only a comment and a bare `;` is an empty test body. syn 3
    // parses the bare `;` as `Stmt::Expr(Expr::Verbatim(empty), Some(_))`
    // (there is no `Stmt::Empty`), and the diagnostic anchors the
    // `#[test]` attribute at line 1.
    let src = r"#[test]
fn b() {
    // kept for later
    ;
}
";
    let diags = audit_rust_tests("crates/demo/src/lib.rs", src);
    let empty_bodies: Vec<_> = diags
        .iter()
        .filter(|d| d.kind == CheckKind::EmptyTestBody)
        .collect();
    assert_eq!(
        empty_bodies.len(),
        1,
        "expected one EmptyTestBody: {diags:?}"
    );
    assert_eq!(
        empty_bodies[0].line, 1,
        "attribute line must be reported: {diags:?}"
    );
    assert_eq!(empty_bodies[0].message, "test `b` has an empty body");
}

// ---------------------------------------------------------------------------
// Codex High R1 regression suite (P1-2 / P1-3 / P1-4 / P1-5 / P1-6 /
// P2-2 / P2-3 / P2-4 / P2-5).
// ---------------------------------------------------------------------------

#[test]
fn raw_diff_z_modes_and_symlink_rejection() {
    // Crafted `git diff --raw -z --no-renames` output: a regular added file
    // followed by an added symlink (mode 120000).
    let raw = b":100644 100644 abcdef0 1234567 A\0crates/demo/src/ok.rs\0\
                 :120000 120000 1111111 2222222 A\0crates/demo/src/link.rs\0";
    let records = parse_raw_diff_z(raw).expect("valid NUL records parse");
    assert_eq!(records.len(), 2, "{records:?}");
    assert_eq!(records[0].path, "crates/demo/src/ok.rs");
    assert_eq!(records[0].status, "A");
    assert!(is_regular_diff_mode(&records[0].src_mode));
    assert!(is_regular_diff_mode(&records[0].dst_mode));
    assert_eq!(records[1].src_mode, "120000");
    assert_eq!(records[1].dst_mode, "120000");
    assert!(!is_regular_diff_mode(&records[1].src_mode));
    assert!(!is_regular_diff_mode(&records[1].dst_mode));

    // Absent side (000000) and executable regular files are allowed.
    assert!(is_regular_diff_mode("000000"));
    assert!(is_regular_diff_mode("100644"));
    assert!(is_regular_diff_mode("100755"));
    // Gitlinks/submodules (160000) are never regular source.
    assert!(!is_regular_diff_mode("160000"));

    // A header with fewer than five whitespace fields is a parse error.
    let malformed = b":100644 100644 only-three\0x.rs\0";
    assert!(parse_raw_diff_z(malformed).is_err());
    // A header with no following NUL path is a parse error.
    let missing_path = b":100644 100644 a b M";
    assert!(parse_raw_diff_z(missing_path).is_err());
}

#[test]
fn manifest_structural_dotted_inline_and_malformed() {
    // P2-2: real TOML parsing must see through dotted keys.
    let dotted = r#"
        package.build = "hack.rs"
        lib.proc-macro = true
        lints.clippy.all = "allow"
    "#;
    let diags = audit_cargo_manifest("crates/rogue/Cargo.toml", dotted, true);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::BuildTimeConfig && d.message.contains("package.build")),
        "{diags:?}"
    );
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::BuildTimeConfig && d.message.contains("proc-macro")),
        "{diags:?}"
    );
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::LintOverride && d.message.contains("clippy")),
        "{diags:?}"
    );

    // Inline tables parse to the same structure as section headers.
    let inline = r#"
        package = { build = "inline-hack.rs" }
        lib = { proc-macro = true }
        lints = { clippy = { all = "allow" } }
    "#;
    let diags = audit_cargo_manifest("crates/rogue/Cargo.toml", inline, true);
    assert_eq!(
        diags
            .iter()
            .filter(|d| d.kind == CheckKind::BuildTimeConfig)
            .count(),
        2,
        "{diags:?}"
    );
    assert!(
        diags.iter().any(|d| d.kind == CheckKind::LintOverride),
        "{diags:?}"
    );

    // Inline `lints = { workspace = true }` is the allowed inheritance form.
    let inherited = r#"
        package = { name = "good" }
        lints = { workspace = true }
    "#;
    assert!(audit_cargo_manifest("crates/good/Cargo.toml", inherited, true).is_empty());

    // `build = false` explicitly disables build-script discovery and is clean.
    let build_false = r#"
        [package]
        name = "good"
        build = false

        [lints]
        workspace = true
    "#;
    assert!(audit_cargo_manifest("crates/good/Cargo.toml", build_false, true).is_empty());

    // Malformed TOML yields a ParseError diagnostic rather than a panic.
    let bad_toml = "package = [\n";
    let diags = audit_cargo_manifest("crates/rogue/Cargo.toml", bad_toml, true);
    assert!(
        diags.iter().any(|d| d.kind == CheckKind::ParseError),
        "{diags:?}"
    );
}

#[test]
fn lint_attrs_cfg_attr_and_exact_unsafe_code() {
    // P2-3: a decoy `forbid(dead_code, reason = "unsafe_code")` must NOT
    // satisfy the exact `["unsafe_code"]` marker.
    let decoy = r#"
        #![forbid(dead_code, reason = "do not allow unsafe_code here")]
        pub fn f() {}
    "#;
    let diags = audit_crate_lint_attrs("crates/rogue/src/lib.rs", decoy, true);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::MissingForbidUnsafe),
        "decoy reason string must not count as the exact unsafe_code forbid: {diags:?}"
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.kind == CheckKind::DisallowedCrateAllow),
        "forbid lists never emit allow diagnostics: {diags:?}"
    );

    // The exact marker is accepted and the crate is clean.
    let exact = "#![forbid(unsafe_code)]\npub fn f() {}\n";
    assert!(audit_crate_lint_attrs("crates/good/src/lib.rs", exact, true).is_empty());

    // A lint allow hidden behind `#[cfg_attr(not(test), ...)]` on a module is
    // recursed into and reported.
    let cfg_smuggle = r"
        #![forbid(unsafe_code)]
        #[cfg_attr(not(test), allow(clippy::all))]
        mod hidden {
            pub fn g() {}
        }
    ";
    let diags = audit_crate_lint_attrs("crates/rogue/src/lib.rs", cfg_smuggle, true);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::DisallowedCrateAllow
                && d.message.contains("allow(clippy::all)")),
        "cfg_attr payload must be audited: {diags:?}"
    );

    // An inner `#![allow(dead_code)]` inside an inline mod is found recursively.
    let inline_mod = r"
        #![forbid(unsafe_code)]
        mod hidden {
            #![allow(dead_code)]
            pub fn g() {}
        }
    ";
    let diags = audit_crate_lint_attrs("crates/rogue/src/lib.rs", inline_mod, true);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::DisallowedCrateAllow
                && d.message.contains("allow(dead_code)")),
        "nested inner allow must be reported: {diags:?}"
    );

    // The explicit exemption list still suppresses reviewed lint names.
    let exempt = r"
        #![forbid(unsafe_code)]
        mod hidden {
            #![allow(dead_code)]
        }
    ";
    assert!(
        audit_crate_lint_attrs_allowing("crates/good/src/lib.rs", exempt, true, &["dead_code"])
            .is_empty()
    );
}

#[test]
fn unchanged_existing_mod_decl_survives_split() {
    // P1-6: an unchanged `mod existing;` declaration in head must keep matching
    // the base declaration while another item is split into `mod moved;`.
    let base = "mod existing;\n\nfn moved() -> u32 {\n    1\n}\n";
    let head_ok = "mod existing;\nmod moved;\n";
    let added = "fn moved() -> u32 {\n    1\n}\n";
    let report = verify_pure_move(
        "crates/demo/src/lib.rs",
        base,
        head_ok,
        &[("crates/demo/src/moved.rs", added)],
    );
    assert!(report.ok, "unchanged existing mod must survive: {report:?}");
    assert_eq!(report.moved_items, 1);

    // Dropping `mod existing;` is a hard violation.
    let head_dropped = "mod moved;\n";
    let bad = verify_pure_move(
        "crates/demo/src/lib.rs",
        base,
        head_dropped,
        &[("crates/demo/src/moved.rs", added)],
    );
    assert!(!bad.ok);
    assert!(
        bad.violations.iter().any(|v| v
            .message
            .contains("existing `mod existing;` declaration disappeared")),
        "{bad:?}"
    );

    // Changing the declaration tokens (adding an attribute) breaks the exact
    // raw-token match and is reported as a disappeared declaration.
    let head_changed = "#[cfg(feature = \"x\")]\nmod existing;\nmod moved;\n";
    let changed = verify_pure_move(
        "crates/demo/src/lib.rs",
        base,
        head_changed,
        &[("crates/demo/src/moved.rs", added)],
    );
    assert!(!changed.ok);
    assert!(
        changed.violations.iter().any(|v| v
            .message
            .contains("existing `mod existing;` declaration disappeared")),
        "{changed:?}"
    );
}

#[test]
fn exact_mod_candidate_resolution() {
    // P1-3: layout rules for the declaring file kind.
    assert_eq!(module_directory("src/big.rs"), "src/big");
    assert_eq!(module_directory("src/lib.rs"), "src");
    assert_eq!(module_directory("src/main.rs"), "src");
    assert_eq!(module_directory("src/foo/mod.rs"), "src/foo");

    assert_eq!(
        resolve_mod_candidates("src/big.rs", "foo", None).unwrap(),
        vec![
            "src/big/foo.rs".to_string(),
            "src/big/foo/mod.rs".to_string()
        ]
    );
    assert_eq!(
        resolve_mod_candidates("src/lib.rs", "foo", None).unwrap(),
        vec!["src/foo.rs".to_string(), "src/foo/mod.rs".to_string()]
    );
    assert_eq!(
        resolve_mod_candidates("src/foo/mod.rs", "bar", None).unwrap(),
        vec![
            "src/foo/bar.rs".to_string(),
            "src/foo/bar/mod.rs".to_string()
        ]
    );
    assert_eq!(
        resolve_mod_candidates("crates/demo/src/big.rs", "foo", Some("custom/foo.rs")).unwrap(),
        // An explicit `#[path]` is relative to the declaring file's parent
        // directory (`crates/demo/src`), not the implicit module directory
        // (`crates/demo/src/big`).
        vec!["crates/demo/src/custom/foo.rs".to_string()]
    );
    // A `#[path]` that lexically escapes the repository root is rejected.
    assert!(resolve_mod_candidates("src/lib.rs", "foo", Some("../../../etc/passwd")).is_err());

    let base = "mod foo {\n    pub fn hello() -> u32 { 1 }\n}\n";
    let head = "mod foo;\n";
    let body = "pub fn hello() -> u32 { 1 }\n";

    // Suffix attack: `notfoo.rs` / `xfoo.rs` must never satisfy `mod foo;`.
    let attack = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/notfoo.rs", body)],
    );
    assert!(!attack.ok);
    assert!(
        attack.violations.iter().any(
            |v| v.message.contains("missing added module file") && v.message.contains("foo.rs")
        ),
        "{attack:?}"
    );
    let decoy = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/xfoo.rs", body)],
    );
    assert!(
        !decoy.ok,
        "suffix-similar path must not resolve mod foo: {decoy:?}"
    );

    // Exact default candidate `<dir>/foo.rs` accepts.
    let ok_flat = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/foo.rs", body)],
    );
    assert!(ok_flat.ok, "{ok_flat:?}");
    assert_eq!(ok_flat.moved_items, 1);

    // Exact default candidate `<dir>/foo/mod.rs` accepts.
    let ok_mod = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/foo/mod.rs", body)],
    );
    assert!(ok_mod.ok, "{ok_mod:?}");

    // Explicit `#[path = "custom/foo.rs"]` resolves relative to the declaring
    // file's parent (`crates/demo/src`), so the added file must sit there.
    let head_path = "#[path = \"custom/foo.rs\"]\nmod foo;\n";
    let ok_path = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head_path,
        &[("crates/demo/src/custom/foo.rs", body)],
    );
    assert!(ok_path.ok, "{ok_path:?}");
}

#[test]
fn closure_brace_normalization_ast_driven() {
    // P1-4 positive: a closure whose body is a single bare expression block
    // (`|| { "hello".len() }`) normalizes identically to the unbraced spelling
    // (`|| "hello".len()`) after the move.
    let base = "pub fn moved() -> usize {\n    let f = || { \"hello\".len() };\n    f()\n}\n";
    let head = "mod moved;\n";
    let added = "pub fn moved() -> usize {\n    let f = || \"hello\".len();\n    f()\n}\n";
    let report = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/moved.rs", added)],
    );
    assert!(
        report.ok,
        "AST closure-brace elision should accept the symmetric spelling: {report:?}"
    );
    assert_eq!(report.moved_items, 1);

    // Attack: braces inside an opaque macro argument (`m!(| { 1 })`) are not
    // parsed as an `ExprClosure` block and must NOT be elided; the token
    // difference against `m!(| 1)` is a real violation.
    let attack_base = "fn attack() {\n    let _ = m!(| { 1 });\n}\n";
    let attack_head = "mod attack;\n";
    let attack_added = "pub(super) fn attack() {\n    let _ = m!(| 1);\n}\n";
    let bad = verify_pure_move(
        "crates/demo/src/big.rs",
        attack_base,
        attack_head,
        &[("crates/demo/src/big/attack.rs", attack_added)],
    );
    assert!(!bad.ok);
    assert!(
        bad.violations
            .iter()
            .any(|v| v.message.contains("not found verbatim")),
        "macro-opaque braces must not be normalized away: {bad:?}"
    );
}

#[test]
fn file_inner_attr_policy() {
    // P1-5: changing the declared file's non-doc inner attributes fails.
    let base = "//! demo module\n\npub fn hello() -> u32 { 1 }\n";
    let head_with_attr = "#![cfg(any())]\n//! demo module\n\npub fn hello() -> u32 { 1 }\n";
    let changed = verify_pure_move("crates/demo/src/lib.rs", base, head_with_attr, &[]);
    assert!(!changed.ok);
    assert!(
        changed
            .violations
            .iter()
            .any(|v| v.message.contains("file-level inner attributes changed")),
        "{changed:?}"
    );

    // A newly added file carrying a non-doc inner attribute is rejected.
    let base_split = "pub fn moved() -> u32 { 1 }\n";
    let head_split = "mod moved;\n";
    let added_with_allow = "#![allow(dead_code)]\npub fn moved() -> u32 { 1 }\n";
    let smuggled = verify_pure_move(
        "crates/demo/src/lib.rs",
        base_split,
        head_split,
        &[("crates/demo/src/moved.rs", added_with_allow)],
    );
    assert!(!smuggled.ok);
    assert!(
        smuggled.violations.iter().any(|v| v
            .message
            .contains("added file carries file-level inner attribute")),
        "{smuggled:?}"
    );

    // Doc-only inner comments on the added file are ignored and the split is
    // accepted.
    let added_docs = "//! moved module documentation\n\npub fn moved() -> u32 { 1 }\n";
    let clean = verify_pure_move(
        "crates/demo/src/lib.rs",
        base_split,
        head_split,
        &[("crates/demo/src/moved.rs", added_docs)],
    );
    assert!(clean.ok, "doc-only inner attrs must be ignored: {clean:?}");
    assert_eq!(clean.moved_items, 1);

    // Direct signature semantics: non-doc attrs are captured, doc attrs skipped.
    let sig = file_inner_attr_signature("#![cfg(any())]\n//! doc\npub fn x() {}\n").unwrap();
    assert_eq!(sig.len(), 1, "{sig:?}");
    assert!(sig[0].contains("cfg"));
    let doc_only =
        file_inner_attr_signature("//! only inner docs\n/// outer doc on item\npub fn x() {}\n")
            .unwrap();
    assert!(doc_only.is_empty(), "{doc_only:?}");
}

#[test]
fn core_purity_alias_map_catches_aliased_std_modules() {
    // P2-4: single-level `use std::<sub>` aliases (including `as` renames and
    // brace groups) must resolve qualified calls to their canonical std path.
    let src = r#"
        use std::fs;
        use std::fs as sfs;
        use std::{net, process};

        pub fn io() {
            let _ = fs::read_to_string("a");
            let _ = sfs::write("b", b"x");
            let _ = net::TcpStream::connect("127.0.0.1:80");
            let _ = process::exit(0);
        }
    "#;
    let diags = audit_core_purity("crates/spawn-core/src/alias_demo.rs", src);
    assert_eq!(
        diags.len(),
        8,
        "four import + four call diagnostics expected: {diags:?}"
    );
    assert!(
        diags.iter().any(|d| d.message.contains("import `std::fs`")),
        "{diags:?}"
    );
    assert!(
        diags.iter().any(|d| d.message.contains("path `std::fs`")),
        "both `fs::` and `sfs::` calls canonicalize to std::fs: {diags:?}"
    );
    assert!(
        diags.iter().any(|d| d.message.contains("path `std::net`")),
        "{diags:?}"
    );
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("path `std::process`")),
        "{diags:?}"
    );
    assert!(diags.iter().all(|d| d.kind == CheckKind::ImpureCoreIo));
}

#[test]
fn typed_wild_swallowed_and_side_effecting_assert_ne() {
    // P2-5: `let _: Result<(), Error> = verify();` must be recognized as a
    // swallowed result through the type-ascribed wildcard pattern.
    let swallowed = r"
        #[test]
        fn discards_typed_result() {
            let _: Result<(), Error> = verify();
        }
    ";
    let diags = audit_rust_tests("crates/spawn-check/tests/regression.rs", swallowed);
    assert!(
        diags.iter().any(|d| d.kind == CheckKind::SwallowedResult),
        "typed wild binding must be unwrapped to Pat::Wild: {diags:?}"
    );
    assert!(
        !diags.iter().any(|d| d.kind == CheckKind::NoAssertions),
        "the swallowed call is reported as SwallowedResult: {diags:?}"
    );

    // `assert_ne!(iter.next(), iter.next())` compares two side-effecting
    // values and is a meaningful assertion, never a tautology.
    let side_effects = r"
        #[test]
        fn iterators_may_differ() {
            let mut iter = vec![1, 2].into_iter();
            assert_ne!(iter.next(), iter.next());
        }
    ";
    let diags = audit_rust_tests("crates/spawn-check/tests/regression.rs", side_effects);
    assert!(
        !diags
            .iter()
            .any(|d| d.kind == CheckKind::TautologicalAssertion),
        "side-effecting operands must pass the purity gate: {diags:?}"
    );
    assert!(
        diags.is_empty(),
        "meaningful assert_ne should be clean: {diags:?}"
    );

    // Codex High R3 P2-8: identical VARIABLE operands are not provably
    // deterministic/reflexive (`x` could be a non-reflexive or overloaded
    // value), so `assert_ne!(x, x)` / `assert_eq!(x, x)` are meaningful
    // assertions and produce no diagnostics at all. The strict literal table
    // is covered by `r3_tautological_assertion_strict_determinism_table`.
    let taut_ne = r"
        #[test]
        fn same_value_ne() {
            let x = 5;
            assert_ne!(x, x);
        }
    ";
    let diags = audit_rust_tests("crates/spawn-check/tests/regression.rs", taut_ne);
    assert!(
        !diags
            .iter()
            .any(|d| d.kind == CheckKind::TautologicalAssertion),
        "variable operands must not be tautological: {diags:?}"
    );
    assert!(
        diags.is_empty(),
        "meaningful assert_ne on a variable is clean: {diags:?}"
    );

    let taut_eq = r"
        #[test]
        fn same_value_eq() {
            let x = 5;
            assert_eq!(x, x);
        }
    ";
    let diags = audit_rust_tests("crates/spawn-check/tests/regression.rs", taut_eq);
    assert!(
        !diags
            .iter()
            .any(|d| d.kind == CheckKind::TautologicalAssertion),
        "variable operands must not be tautological: {diags:?}"
    );
    assert!(
        diags.is_empty(),
        "meaningful assert_eq on a variable is clean: {diags:?}"
    );
}

// ---------------------------------------------------------------------------
// Codex High R2 regression suite (P1-1..P1-7 / P2-1..P2-6).
// ---------------------------------------------------------------------------

#[test]
fn r2_root_forbid_only_unconditional_and_submodule_mode() {
    // P2-2: the unconditional root marker is enforced only in Root mode and
    // only as a direct, exact `#![forbid(unsafe_code)]` on the file root.
    let exact_root = "#![forbid(unsafe_code)]\npub fn f() {}\n";
    assert!(audit_rust_lints("crates/demo/src/lib.rs", exact_root, LintAuditMode::Root).is_empty());

    let missing = "pub fn f() {}\n";
    let diags = audit_rust_lints("crates/demo/src/lib.rs", missing, LintAuditMode::Root);
    assert_eq!(diags.len(), 1, "{diags:?}");
    assert_eq!(diags[0].kind, CheckKind::MissingForbidUnsafe);
    assert!(
        diags[0]
            .message
            .contains("crate root must declare an unconditional top-level"),
        "{diags:?}"
    );

    // A cfg_attr-wrapped forbid is conditional and does not satisfy the marker.
    let cfg_wrapped = "#![cfg_attr(unix, forbid(unsafe_code))]\npub fn f() {}\n";
    let diags = audit_rust_lints("crates/demo/src/lib.rs", cfg_wrapped, LintAuditMode::Root);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::MissingForbidUnsafe),
        "conditional root forbid must not count: {diags:?}"
    );

    // A forbid nested inside an inline module is not a crate-root marker.
    let nested = "pub mod inner {\n    #![forbid(unsafe_code)]\n    pub fn g() {}\n}\n";
    let diags = audit_rust_lints("crates/demo/src/lib.rs", nested, LintAuditMode::Root);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::MissingForbidUnsafe),
        "nested forbid must not satisfy the root marker: {diags:?}"
    );

    // Submodule mode never demands the root marker ...
    let sub_clean = "pub fn f() {}\n";
    assert!(
        audit_rust_lints(
            "crates/demo/src/sub.rs",
            sub_clean,
            LintAuditMode::Submodule
        )
        .is_empty()
    );
    // ... but still enforces the disallowed-allow relaxation policy.
    let sub_allow = "#![allow(dead_code)]\npub fn f() {}\n";
    let diags = audit_rust_lints(
        "crates/demo/src/sub.rs",
        sub_allow,
        LintAuditMode::Submodule,
    );
    assert_eq!(diags.len(), 1, "{diags:?}");
    assert_eq!(diags[0].kind, CheckKind::DisallowedCrateAllow);

    // A root carrying both the exact marker and a disallowed allow reports
    // only the relaxation (the marker itself is satisfied).
    let root_allow = "#![forbid(unsafe_code)]\n#![allow(dead_code)]\npub fn f() {}\n";
    let diags = audit_rust_lints("crates/demo/src/lib.rs", root_allow, LintAuditMode::Root);
    assert_eq!(diags.len(), 1, "{diags:?}");
    assert_eq!(diags[0].kind, CheckKind::DisallowedCrateAllow);
}

#[test]
fn r2_underscore_proc_macro_manifest_flagged() {
    // P2-3: the legacy underscore spelling `lib.proc_macro = true` is the
    // same build-time target switch as the canonical hyphenated key.
    let underscore = "[package]\nname = \"pm\"\n\n[lib]\nproc_macro = true\n";
    let diags = audit_cargo_manifest("crates/pm/Cargo.toml", underscore, true);
    assert!(
        diags.iter().any(|d| d.kind == CheckKind::BuildTimeConfig
            && d.message.contains("`[lib] proc_macro = true`")),
        "underscore proc_macro key must be flagged: {diags:?}"
    );

    // Both spellings set simultaneously produce two distinct findings.
    let both = "[package]\nname = \"pm\"\n\n[lib]\nproc-macro = true\nproc_macro = true\n";
    let diags = audit_cargo_manifest("crates/pm/Cargo.toml", both, true);
    let build_diags: Vec<_> = diags
        .iter()
        .filter(|d| d.kind == CheckKind::BuildTimeConfig)
        .collect();
    assert_eq!(build_diags.len(), 2, "{diags:?}");
    assert!(
        build_diags
            .iter()
            .any(|d| d.message.contains("`[lib] proc-macro = true`")),
        "{build_diags:?}"
    );
    assert!(
        build_diags
            .iter()
            .any(|d| d.message.contains("`[lib] proc_macro = true`")),
        "{build_diags:?}"
    );

    // An explicit `= false` is not a proc-macro target switch.
    let disabled =
        "[package]\nname = \"pm\"\n\n[lib]\nproc_macro = false\n\n[lints]\nworkspace = true\n";
    let diags = audit_cargo_manifest("crates/pm/Cargo.toml", disabled, true);
    assert!(
        !diags
            .iter()
            .any(|d| d.kind == CheckKind::BuildTimeConfig && d.message.contains("proc_macro")),
        "proc_macro = false must not be flagged: {diags:?}"
    );
}

#[test]
fn r2_raw_diff_rejects_non_utf8_paths() {
    // P1-3: a non-UTF-8 path in the NUL wire stream is a fail-closed error;
    // lossy replacement could alias a different repository path.
    let bad_path = b":100644 100644 abcdef0 1234567 A\0crates/demo/src/\xff.rs\0";
    assert!(parse_raw_diff_z(bad_path).is_err());

    // Invalid UTF-8 inside the header bytes is rejected as well.
    let bad_header = b":100644 \xff 100644 a b A\0x.rs\0";
    assert!(parse_raw_diff_z(bad_header).is_err());

    // Well-formed records still parse with the strict decoder.
    let ok = b":100644 100644 a b A\0crates/demo/src/ok.rs\0";
    let records = parse_raw_diff_z(ok).expect("ascii record parses");
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].path, "crates/demo/src/ok.rs");
}

#[test]
fn r2_ls_tree_mode_parser_gates_symlinks_and_gitlinks() {
    // P1-3: `git ls-tree -z` records use `<mode> <type> <oid>\t<path>\0`.
    let wire = b"100644 blob aaa\tcrates/demo/src/lib.rs\0\
                 120000 blob bbb\tcrates/demo/src/link.rs\0\
                 160000 commit ccc\tcrates/demo/submodule\0\
                 100755 blob ddd\tcrates/demo/bin/tool.rs\0";
    let entries = parse_ls_tree_modes(wire).expect("ls-tree records parse");
    assert_eq!(entries.len(), 4, "{entries:?}");
    assert_eq!(entries[0].mode, "100644");
    assert_eq!(entries[0].path, "crates/demo/src/lib.rs");
    assert_eq!(entries[1].mode, "120000");
    assert_eq!(entries[2].mode, "160000");
    assert_eq!(entries[3].mode, "100755");
    // The CLI mode gate accepts only regular/absent modes.
    assert!(is_regular_diff_mode(&entries[0].mode));
    assert!(is_regular_diff_mode(&entries[3].mode));
    assert!(!is_regular_diff_mode(&entries[1].mode));
    assert!(!is_regular_diff_mode(&entries[2].mode));

    // A record without the TAB separator is malformed.
    assert!(parse_ls_tree_modes(b"100644 blob aaa crates/demo/src/lib.rs\0").is_err());
    // Non-UTF-8 output is a hard parse error.
    assert!(parse_ls_tree_modes(b"100644 blob aaa\tcrates/\xff.rs\0").is_err());
}

#[test]
fn r2_module_directory_covers_every_cargo_target_root() {
    // P1-4 / Codex High R3 P1-5: rustc module roots for lib/main/bin/test/
    // example/bench targets. Only the EXACT target-root spellings are roots;
    // a nested `main.rs`/`lib.rs` is an ordinary module file named `main`/`lib`.
    assert_eq!(module_directory("lib.rs"), "");
    assert_eq!(module_directory("main.rs"), "");
    assert_eq!(module_directory("src/lib.rs"), "src");
    assert_eq!(module_directory("src/main.rs"), "src");
    assert_eq!(module_directory("src/bin/tool.rs"), "src/bin");
    // R4 P1-3 correction: `src/bin/tool/main.rs` is the autodetected bin
    // target root for the binary named `tool` (Cargo's `src/bin/<name>/main.rs`
    // layout), so its child modules live under `src/bin/tool`.
    assert_eq!(module_directory("src/bin/main.rs"), "src/bin");
    assert_eq!(module_directory("src/bin/tool/main.rs"), "src/bin/tool");
    assert_eq!(module_directory("src/sub/main.rs"), "src/sub/main");
    assert_eq!(module_directory("src/sub/lib.rs"), "src/sub/lib");
    assert_eq!(module_directory("tests/common.rs"), "tests");
    assert_eq!(module_directory("examples/demo.rs"), "examples");
    assert_eq!(module_directory("benches/bench.rs"), "benches");
    assert_eq!(module_directory("src/foo/mod.rs"), "src/foo");
    assert_eq!(module_directory("src/big.rs"), "src/big");

    // A binary target file resolves child modules inside `src/bin`.
    assert_eq!(
        resolve_mod_candidates("src/bin/tool.rs", "helper", None).unwrap(),
        vec![
            "src/bin/helper.rs".to_string(),
            "src/bin/helper/mod.rs".to_string()
        ]
    );
    // Integration-test roots resolve sibling test-support modules.
    assert_eq!(
        resolve_mod_candidates("tests/alpha.rs", "common", None).unwrap(),
        vec![
            "tests/common.rs".to_string(),
            "tests/common/mod.rs".to_string()
        ]
    );
}

#[test]
fn r2_path_attr_rejects_unsafe_values_and_cfg_attr_redirect() {
    // P1-4: explicit `#[path]` values must be safe relative paths.
    assert!(resolve_mod_candidates("src/lib.rs", "foo", Some("/etc/passwd")).is_err());
    assert!(resolve_mod_candidates("src/lib.rs", "foo", Some("C:\\Windows\\x.rs")).is_err());
    assert!(resolve_mod_candidates("src/lib.rs", "foo", Some("")).is_err());
    assert!(resolve_mod_candidates("src/lib.rs", "foo", Some("a//b.rs")).is_err());
    assert!(resolve_mod_candidates("src/lib.rs", "foo", Some("../x.rs")).is_err());
    // Backslashes are normalized as separators and safe relative paths join
    // to the declaring file's parent directory.
    assert_eq!(
        resolve_mod_candidates("crates/demo/src/big.rs", "foo", Some("custom\\foo.rs")).unwrap(),
        vec!["crates/demo/src/custom/foo.rs".to_string()]
    );

    // A conditional `#[cfg_attr(..., path = ...)]` module redirect is rejected
    // on the head endpoint even when the eventual file exists.
    let base = "mod foo {\n    pub fn hello() -> u32 { 1 }\n}\n";
    let head_cfg = "#[cfg_attr(unix, path = \"custom/foo.rs\")]\nmod foo;\n";
    let body = "pub fn hello() -> u32 { 1 }\n";
    let report = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head_cfg,
        &[("crates/demo/src/custom/foo.rs", body)],
    );
    assert!(!report.ok, "{report:?}");
    assert!(
        report.violations.iter().any(|v| v
            .message
            .contains("conditional module-path hijacks are rejected")),
        "cfg_attr path redirect must be a violation: {report:?}"
    );
}

#[test]
fn r2_macro_token_trailing_comma_and_spacing_preserved() {
    // P1-5: opaque macro TokenStreams get an injective raw encoding so token
    // edits inside macro arguments cannot be normalized away.
    let head = "mod moved;\n";

    // (a) A trailing comma inside macro args is significant: `m!(x,)` != `m!(x)`.
    let base_comma = r"fn moved() {
    let _ = m!(x,);
}
";
    let added_no_comma = r"pub(super) fn moved() {
    let _ = m!(x);
}
";
    let bad_comma = verify_pure_move(
        "crates/demo/src/big.rs",
        base_comma,
        head,
        &[("crates/demo/src/big/moved.rs", added_no_comma)],
    );
    assert!(
        !bad_comma.ok,
        "macro trailing comma must be preserved: {bad_comma:?}"
    );
    assert!(
        bad_comma
            .violations
            .iter()
            .any(|v| v.message.contains("not found verbatim")),
        "{bad_comma:?}"
    );

    // Identical macro text (trailing comma included) is a valid visibility
    // promotion move.
    let added_comma = r"pub(super) fn moved() {
    let _ = m!(x,);
}
";
    let ok_comma = verify_pure_move(
        "crates/demo/src/big.rs",
        base_comma,
        head,
        &[("crates/demo/src/big/moved.rs", added_comma)],
    );
    assert!(
        ok_comma.ok,
        "identical macro tokens must match: {ok_comma:?}"
    );

    // (b) Punct spacing is significant: `m!(+ +)` (two Alone puncts) differs
    // from `m!(++)` (a Joint/Alone pair).
    let base_spaced = r"fn moved() {
    let _ = m!(+ +);
}
";
    let added_joint = r"pub(super) fn moved() {
    let _ = m!(++);
}
";
    let bad_spacing = verify_pure_move(
        "crates/demo/src/big.rs",
        base_spaced,
        head,
        &[("crates/demo/src/big/moved.rs", added_joint)],
    );
    assert!(
        !bad_spacing.ok,
        "punct spacing must be preserved: {bad_spacing:?}"
    );
    assert!(
        bad_spacing
            .violations
            .iter()
            .any(|v| v.message.contains("not found verbatim")),
        "{bad_spacing:?}"
    );

    // The same spaced spelling on both sides is accepted.
    let added_spaced = r"pub(super) fn moved() {
    let _ = m!(+ +);
}
";
    let ok_spacing = verify_pure_move(
        "crates/demo/src/big.rs",
        base_spaced,
        head,
        &[("crates/demo/src/big/moved.rs", added_spaced)],
    );
    assert!(
        ok_spacing.ok,
        "identical spacing must match: {ok_spacing:?}"
    );
}

#[test]
fn r2_inner_attr_literal_spaces_preserved() {
    // P1-6: inter-token whitespace is normalized but whitespace INSIDE string
    // literals is preserved, so `"a b"` and `"a  b"` are distinct signatures.
    let one =
        file_inner_attr_signature("#![cfg(foo = \"a b\")]\npub fn x() {}\n").expect("valid source");
    let two = file_inner_attr_signature("#![cfg(foo = \"a  b\")]\npub fn x() {}\n")
        .expect("valid source");
    assert_eq!(one.len(), 1, "{one:?}");
    assert_eq!(two.len(), 1, "{two:?}");
    assert_ne!(one, two, "literal internal spaces must not be collapsed");
    assert!(two[0].contains("a  b"), "literal text preserved: {two:?}");
}

const R2_INLINE_BASE: &str = r"
#[cfg(test)]
mod tests {
    #![allow(dead_code)]

    mod child;

    pub fn answer() -> u32 {
        child::value()
    }
}
";

const R2_INLINE_HEAD: &str = "#[cfg(test)]\nmod tests;\n";

const R2_INLINE_TARGET: &str = r"
#![allow(dead_code)]

mod child;

pub fn answer() -> u32 {
    child::value()
}
";

#[test]
fn r2_externalized_inline_mod_matches_header_inner_and_children() {
    // P1-6 positive: an inline module carrying an outer `#[cfg(test)]`, a
    // non-doc inner attribute, and an out-of-line child declaration is
    // externalized to the exact rustc-resolved file with all three preserved.
    let report = verify_pure_move(
        "crates/demo/src/big.rs",
        R2_INLINE_BASE,
        R2_INLINE_HEAD,
        &[("crates/demo/src/big/tests.rs", R2_INLINE_TARGET)],
    );
    assert!(
        report.ok,
        "full inline-module externalization must pass: {report:?}"
    );
    assert_eq!(report.moved_items, 1);
    assert!(
        report.flags.is_empty(),
        "unexpected advisory flags: {report:?}"
    );
}

#[test]
fn r2_externalized_inline_mod_rejects_header_inner_child_drift() {
    // P1-6 negatives: each preserved layer is independently enforced.
    // (a) Outer header drift: an extra outer attribute on the head decl.
    let head_header_drift = "#[cfg(feature = \"x\")]\n#[cfg(test)]\nmod tests;\n";
    let report = verify_pure_move(
        "crates/demo/src/big.rs",
        R2_INLINE_BASE,
        head_header_drift,
        &[("crates/demo/src/big/tests.rs", R2_INLINE_TARGET)],
    );
    assert!(!report.ok);
    assert!(
        report
            .violations
            .iter()
            .any(|v| v.message.contains("outer header changed")),
        "outer header drift must be reported: {report:?}"
    );

    // (b) Inner attribute drift: the target file relaxes a different lint.
    let target_inner_drift = r"
#![allow(unused)]

mod child;

pub fn answer() -> u32 {
    child::value()
}
";
    let report = verify_pure_move(
        "crates/demo/src/big.rs",
        R2_INLINE_BASE,
        R2_INLINE_HEAD,
        &[("crates/demo/src/big/tests.rs", target_inner_drift)],
    );
    assert!(!report.ok);
    assert!(
        report
            .violations
            .iter()
            .any(|v| v.message.contains("inner attributes of externalized")),
        "inner attr drift must be reported: {report:?}"
    );

    // (c) Child declaration drift: the out-of-line `mod child;` is dropped.
    let target_child_drift = r"
#![allow(dead_code)]

pub fn answer() -> u32 {
    child::value()
}
";
    let report = verify_pure_move(
        "crates/demo/src/big.rs",
        R2_INLINE_BASE,
        R2_INLINE_HEAD,
        &[("crates/demo/src/big/tests.rs", target_child_drift)],
    );
    assert!(!report.ok);
    assert!(
        report
            .violations
            .iter()
            .any(|v| v.message.contains("out-of-line child module declaration")),
        "child mod drift must be reported: {report:?}"
    );
}

#[test]
fn r2_duplicate_cfg_mod_decls_multiset_survive_split() {
    // P2-1: same-named `mod platform;` declarations under mutually exclusive
    // cfg predicates are an ordered multiset, not a name-keyed map.
    let base = r"
#[cfg(unix)]
mod platform;
#[cfg(not(unix))]
mod platform;

fn moved() -> u32 {
    1
}
";
    let head_ok = r"
#[cfg(unix)]
mod platform;
#[cfg(not(unix))]
mod platform;
mod moved;
";
    let added = "fn moved() -> u32 {\n    1\n}\n";
    let report = verify_pure_move(
        "crates/demo/src/lib.rs",
        base,
        head_ok,
        &[("crates/demo/src/moved.rs", added)],
    );
    assert!(
        report.ok,
        "duplicate cfg mod decls must survive: {report:?}"
    );
    assert_eq!(report.moved_items, 1);

    // Dropping one cfg-gated duplicate is a disappeared-declaration violation.
    let head_dropped = r"
#[cfg(unix)]
mod platform;
mod moved;
";
    let bad = verify_pure_move(
        "crates/demo/src/lib.rs",
        base,
        head_dropped,
        &[("crates/demo/src/moved.rs", added)],
    );
    assert!(!bad.ok);
    assert!(
        bad.violations.iter().any(|v| v
            .message
            .contains("existing `mod platform;` declaration disappeared")),
        "{bad:?}"
    );
}

#[test]
fn r2_macro_rules_boundary_order_enforced() {
    // P1-7: a kept item moved across a `macro_rules!` definition changes its
    // textual-scoping rank and must be rejected.
    let base = r"
macro_rules! first {
    () => { 1 };
}

fn kept() -> u32 {
    first!()
}

macro_rules! second {
    () => { 2 };
}
";
    let head_reordered = r"
macro_rules! first {
    () => { 1 };
}

macro_rules! second {
    () => { 2 };
}

fn kept() -> u32 {
    first!()
}
";
    let bad = verify_pure_move("crates/demo/src/lib.rs", base, head_reordered, &[]);
    assert!(!bad.ok);
    assert!(
        bad.violations
            .iter()
            .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
        "rank crossing must be flagged: {bad:?}"
    );

    // Preserving the original order keeps every rank equal and is clean.
    let ok = verify_pure_move("crates/demo/src/lib.rs", base, base, &[]);
    assert!(
        !ok.violations
            .iter()
            .any(|v| v.message.contains("macro_rules! boundary")),
        "unchanged order must not trip the boundary rule: {ok:?}"
    );
}

#[test]
fn r2_glob_io_imports_flagged_and_alias_scoped_per_module() {
    // P2-4: glob imports under forbidden IO submodules are themselves
    // violations, for all four canonical std submodules.
    let globs = r"
use std::fs::*;
use std::net::*;
use std::process::*;
use std::env::*;
";
    let diags = audit_core_purity("crates/spawn-core/src/glob_demo.rs", globs);
    assert_eq!(diags.len(), 4, "{diags:?}");
    assert!(diags.iter().all(|d| d.kind == CheckKind::ImpureCoreIo));
    for canonical in ["std::fs", "std::net", "std::process", "std::env"] {
        assert!(
            diags
                .iter()
                .any(|d| d.message.contains("glob import") && d.message.contains(canonical)),
            "glob import {canonical} must be flagged: {diags:?}"
        );
    }

    // Alias bindings are scoped to the module that declares the `use`: the
    // `fs` alias inside `mod a` must not resolve the bare `fs::write` in
    // sibling `mod b`. Exactly the import and the in-scope call are flagged.
    let scoped = r#"
mod a {
    use std::fs;
    pub fn write_a() {
        let _ = fs::write("a", b"x");
    }
}
mod b {
    pub fn write_b() {
        let _ = fs::write("b", b"x");
    }
}
"#;
    let diags = audit_core_purity("crates/spawn-core/src/scope_demo.rs", scoped);
    assert_eq!(diags.len(), 2, "per-module alias scoping: {diags:?}");
    assert!(
        diags.iter().any(|d| d.message.contains("import `std::fs`")),
        "{diags:?}"
    );
    let path_diags: Vec<_> = diags
        .iter()
        .filter(|d| d.message.contains("path `std::fs`"))
        .collect();
    assert_eq!(path_diags.len(), 1, "only mod a's call resolves: {diags:?}");
    // The flagged call is on the `write_a` line (line 5 of the raw string).
    assert_eq!(path_diags[0].line, 5, "{path_diags:?}");
}

#[test]
fn r2_assertion_macro_in_typed_wild_visited_and_index_not_pure() {
    // P2-5: an assertion macro inside a type-ascribed wildcard initializer is
    // a real checked assertion (not a swallowed result), and indexing is not
    // a pure operand, so `assert_ne!(a[0], a[0])` is meaningful and clean.
    let typed_index = r"
        #[test]
        fn typed_wild_assert_ne_index() {
            let _: () = assert_ne!(a[0], a[0]);
        }
    ";
    let diags = audit_rust_tests("crates/spawn-check/tests/regression.rs", typed_index);
    assert!(
        diags.is_empty(),
        "assert_ne on indexes must be clean: {diags:?}"
    );

    // An untyped wildcard wrapping a plain `assert!` is likewise visited.
    let wild_assert = r"
        #[test]
        fn wild_assert_call() {
            let _ = assert!(check_value());
        }
    ";
    let diags = audit_rust_tests("crates/spawn-check/tests/regression.rs", wild_assert);
    assert!(
        diags.is_empty(),
        "wildcard-wrapped assert must count: {diags:?}"
    );

    // The same indexed operands outside an assertion remain impure for the
    // tautology gate: identical indexing is never a provable tautology.
    let taut_index = r"
        #[test]
        fn same_index_ne() {
            let mut a = vec![1, 2];
            assert_ne!(a[0], a[0]);
        }
    ";
    let diags = audit_rust_tests("crates/spawn-check/tests/regression.rs", taut_index);
    assert!(
        !diags
            .iter()
            .any(|d| d.kind == CheckKind::TautologicalAssertion),
        "indexing must not be treated as a pure tautology: {diags:?}"
    );
    assert!(
        diags.iter().all(|d| d.kind != CheckKind::NoAssertions),
        "the assert_ne still counts as a check: {diags:?}"
    );
}

// ---------------------------------------------------------------------------
// Codex High R3 regression suite (9 P1 + 8 P2 findings on PR #409).
// ---------------------------------------------------------------------------

/// Parse an `git ls-tree -z` mode wire and index it as `path -> mode`.
fn r3_mode_map(wire: &[u8]) -> BTreeMap<String, String> {
    tree_mode_map(&parse_ls_tree_modes(wire).expect("ls-tree mode wire parses"))
}

/// Build a `git ls-tree -z` mode wire (`<mode> blob <oid>\t<path>\0`) from
/// `(mode, path)` records using a fixed object-id placeholder.
fn r3_ls_wire(records: &[(&str, &str)], oid: &str) -> String {
    let mut wire = String::new();
    for (mode, path) in records {
        let _ = write!(wire, "{mode} blob {oid}\t{path}\0");
    }
    wire
}

/// Assert that an explicit-path endpoint check returns no violation message.
fn r3_endpoint_ok(
    base: &BTreeMap<String, String>,
    head: &BTreeMap<String, String>,
    path: &str,
    role: ExplicitPathRole,
) {
    assert!(
        check_explicit_path_endpoint(path, role, base, head).is_none(),
        "endpoint `{path}` with role {role:?} must pass"
    );
}

/// Assert that an explicit-path endpoint check fails and its message contains
/// every expected fragment.
fn r3_endpoint_message(
    base: &BTreeMap<String, String>,
    head: &BTreeMap<String, String>,
    path: &str,
    role: ExplicitPathRole,
    expected: &[&str],
) {
    let message = check_explicit_path_endpoint(path, role, base, head)
        .expect("endpoint must produce a violation");
    for fragment in expected {
        assert!(
            message.contains(fragment),
            "endpoint `{path}` message {message:?} missing fragment `{fragment}`"
        );
    }
}

/// Run the test-audit tautology gate over a single assertion fragment wrapped
/// in a minimal `#[test]` function, returning only tautology messages.
fn r3_taut_messages(fragment: &str) -> Vec<String> {
    let source = format!("#[test]\nfn r3_taut_case() {{\n    {fragment}\n}}\n");
    audit_rust_tests("crates/spawn-check/tests/r3_taut.rs", &source)
        .into_iter()
        .filter(|d| d.kind == CheckKind::TautologicalAssertion)
        .map(|d| d.message)
        .collect()
}

#[test]
fn r3_module_table_whitespace_path_and_ambiguous_layout() {
    // P1-5: the exact Cargo-target-root table, including the R3 correction
    // that nested `main.rs`/`lib.rs` are ordinary module files.
    assert_eq!(module_directory("lib.rs"), "");
    assert_eq!(module_directory("main.rs"), "");
    assert_eq!(module_directory("src/lib.rs"), "src");
    assert_eq!(module_directory("src/main.rs"), "src");
    assert_eq!(module_directory("src/bin/tool.rs"), "src/bin");
    assert_eq!(module_directory("tests/alpha.rs"), "tests");
    assert_eq!(module_directory("examples/demo.rs"), "examples");
    assert_eq!(module_directory("benches/bench.rs"), "benches");
    assert_eq!(module_directory("src/foo/mod.rs"), "src/foo");
    assert_eq!(module_directory("src/sub/main.rs"), "src/sub/main");
    assert_eq!(module_directory("src/sub/lib.rs"), "src/sub/lib");
    assert_eq!(module_directory("src/sub/big.rs"), "src/sub/big");
    // R4 P1-3: `src/bin/<tool>/main.rs` is a bin target root, not an ordinary
    // module file `src/bin/tool/main`.
    assert_eq!(module_directory("src/bin/tool/main.rs"), "src/bin/tool");
    assert_eq!(module_directory("src/bin/main.rs"), "src/bin");

    // A raw `#[path = " foo.rs "]` value keeps its spaces verbatim; it must
    // never be trimmed/canonicalized into `foo.rs`.
    let spaced = resolve_mod_candidates("crates/demo/src/big.rs", "foo", Some(" foo.rs "))
        .expect("whitespace path is a valid relative path");
    assert_eq!(spaced, vec!["crates/demo/src/ foo.rs ".to_string()]);
    let plain = resolve_mod_candidates("crates/demo/src/big.rs", "foo", Some("foo.rs"))
        .expect("plain path is valid");
    assert_eq!(plain, vec!["crates/demo/src/foo.rs".to_string()]);

    // Fail-closed explicit-path values.
    assert!(resolve_mod_candidates("crates/demo/src/big.rs", "foo", Some("\0.rs")).is_err());
    assert!(resolve_mod_candidates("crates/demo/src/big.rs", "foo", Some("C:\\x.rs")).is_err());
    assert!(resolve_mod_candidates("crates/demo/src/big.rs", "foo", Some("/etc/passwd")).is_err());
    assert!(resolve_mod_candidates("crates/demo/src/big.rs", "foo", Some("../x.rs")).is_err());
    assert!(resolve_mod_candidates("crates/demo/src/big.rs", "foo", Some("a//b.rs")).is_err());

    // R4 P2-1: ambiguous layout is declaration-scoped. A pathless
    // `mod foo;` declared in `crates/demo/src/demo.rs` is ambiguous only when
    // BOTH of its exact resolution candidates exist in the head tree. The old
    // whole-repository scan falsely flagged unrelated sibling pairs.
    let tree: Vec<String> = vec![
        "crates/demo/src/demo.rs".to_string(),
        "crates/demo/src/demo/foo.rs".to_string(),
        "crates/demo/src/demo/foo/mod.rs".to_string(),
    ];
    let mod_src = "mod foo;\n";
    let report = verify_pure_move_with_head_tree(
        "crates/demo/src/demo.rs",
        mod_src,
        mod_src,
        &[],
        Some(&tree),
    );
    assert!(!report.ok, "scoped ambiguous layout must fail: {report:?}");
    let amb = report
        .violations
        .iter()
        .find(|v| v.message.contains("ambiguous module layout"))
        .expect("an ambiguous-layout violation must be emitted");
    assert_eq!(amb.location, "crates/demo/src/demo/foo.rs");
    assert!(
        amb.message.contains("crates/demo/src/demo/foo/mod.rs"),
        "violation must name the mod.rs sibling: {amb:?}"
    );

    // The same pair elsewhere in the tree, unrelated to the declaring
    // source's `mod` declaration, must NOT be flagged under scoped semantics.
    let unrelated_tree: Vec<String> = vec![
        "crates/demo/src/lib.rs".to_string(),
        "crates/demo/src/demo/foo.rs".to_string(),
        "crates/demo/src/demo/foo/mod.rs".to_string(),
    ];
    let kept = "pub fn kept() -> u32 { 1 }\n";
    let unrelated = verify_pure_move_with_head_tree(
        "crates/demo/src/lib.rs",
        kept,
        kept,
        &[],
        Some(&unrelated_tree),
    );
    assert!(
        unrelated
            .violations
            .iter()
            .all(|v| !v.message.contains("ambiguous module layout")),
        "unrelated sibling pair must not be ambiguous for lib.rs: {unrelated:?}"
    );
}

#[test]
fn r3_single_element_tuple_trailing_comma_is_significant() {
    // P1-3: `return (x,)` is a 1-element ExprTuple whose trailing comma is
    // significant; `return (x)` is an Expr::Paren and must not match.
    let head = "mod moved;\n";
    let base_return = r"fn moved() {
    let x = 1;
    return (x,);
}
";
    let added_return_no_comma = r"pub(super) fn moved() {
    let x = 1;
    return (x);
}
";
    let bad_return = verify_pure_move(
        "crates/demo/src/big.rs",
        base_return,
        head,
        &[("crates/demo/src/big/moved.rs", added_return_no_comma)],
    );
    assert!(
        !bad_return.ok,
        "tuple comma must be significant: {bad_return:?}"
    );
    assert!(
        bad_return
            .violations
            .iter()
            .any(|v| v.message.contains("not found verbatim")),
        "{bad_return:?}"
    );

    // The same distinction holds for `break` inside a loop.
    let base_break = r"fn moved() {
    let a = 1;
    let _ = loop {
        break (a,);
    };
}
";
    let added_break_no_comma = r"pub(super) fn moved() {
    let a = 1;
    let _ = loop {
        break (a);
    };
}
";
    let bad_break = verify_pure_move(
        "crates/demo/src/big.rs",
        base_break,
        head,
        &[("crates/demo/src/big/moved.rs", added_break_no_comma)],
    );
    assert!(
        !bad_break.ok,
        "break tuple comma must be significant: {bad_break:?}"
    );
    assert!(
        bad_break
            .violations
            .iter()
            .any(|v| v.message.contains("not found verbatim")),
        "{bad_break:?}"
    );

    // Identical 1-element tuple spelling (comma preserved) plus the allowed
    // `pub(super)` promotion is a clean move.
    let added_return_comma = r"pub(super) fn moved() {
    let x = 1;
    return (x,);
}
";
    let ok_one = verify_pure_move(
        "crates/demo/src/big.rs",
        base_return,
        head,
        &[("crates/demo/src/big/moved.rs", added_return_comma)],
    );
    assert!(ok_one.ok, "identical tuple comma must match: {ok_one:?}");
    assert_eq!(ok_one.moved_items, 1);

    // For MULTI-element tuples the optional trailing comma is normalized away
    // on both sides, so `(x, y)` and `(x, y,)` compare equal.
    let base_multi = r"fn moved() {
    let x = 1;
    let y = 2;
    return (x, y);
}
";
    let added_multi_trailing = r"pub(super) fn moved() {
    let x = 1;
    let y = 2;
    return (x, y,);
}
";
    let ok_multi = verify_pure_move(
        "crates/demo/src/big.rs",
        base_multi,
        head,
        &[("crates/demo/src/big/moved.rs", added_multi_trailing)],
    );
    assert!(
        ok_multi.ok,
        "multi-element trailing comma is optional: {ok_multi:?}"
    );
    assert_eq!(ok_multi.moved_items, 1);
}

#[test]
fn r3_macro_rules_matcher_trailing_comma_is_injective() {
    // P1-3: the comma inside a `macro_rules!` matcher is part of the opaque
    // macro stream and must survive normalization injectively.
    let head = "mod m;\n";
    let base_rules = "macro_rules! m { ($x:expr,) => { $x }; }\n";
    let target_no_comma = "macro_rules! m { ($x:expr) => { $x }; }\n";
    let bad = verify_pure_move(
        "crates/demo/src/big.rs",
        base_rules,
        head,
        &[("crates/demo/src/big/m.rs", target_no_comma)],
    );
    assert!(!bad.ok, "macro matcher comma must be preserved: {bad:?}");
    assert!(
        bad.violations
            .iter()
            .any(|v| v.message.contains("not found verbatim")),
        "{bad:?}"
    );

    let target_same = "macro_rules! m { ($x:expr,) => { $x }; }\n";
    let ok = verify_pure_move(
        "crates/demo/src/big.rs",
        base_rules,
        head,
        &[("crates/demo/src/big/m.rs", target_same)],
    );
    assert!(ok.ok, "identical macro_rules text must match: {ok:?}");
    assert_eq!(ok.moved_items, 1);
}

#[test]
fn r3_inline_mod_extraction_preserves_inline_use() {
    // P1-6: every non-child item inside an extracted inline module — including
    // `use super::*;` — is part of the verbatim body token stream.
    let base = r"mod tests {
    use super::*;

    #[test]
    fn answer_works() {
        assert_eq!(answer(), 42);
    }
}
";
    let head = "mod tests;\n";
    let target = r"use super::*;

#[test]
fn answer_works() {
    assert_eq!(answer(), 42);
}
";
    let ok = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/tests.rs", target)],
    );
    assert!(ok.ok, "inline `use super::*;` must be preserved: {ok:?}");
    assert_eq!(ok.moved_items, 1);

    // Mutating the inline use (different glob target) is a hard token mismatch.
    let mutated_target = r"use super::inner::*;

#[test]
fn answer_works() {
    assert_eq!(answer(), 42);
}
";
    let bad = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/tests.rs", mutated_target)],
    );
    assert!(!bad.ok, "mutated inline use must fail: {bad:?}");
    assert!(
        bad.violations.iter().any(|v| v
            .message
            .contains("tokens of moved `mod tests` do not match")),
        "{bad:?}"
    );
}

#[test]
fn r3_inline_child_mods_strict_multiset_and_resolution() {
    // P1-6: the target's out-of-line child `mod` declarations must be an
    // exact 1-to-1 multiset (no extra children), and each child's resolved
    // candidate paths must not change when the extraction target is redirected
    // via `#[path]`.
    let base_tests = r"mod tests {
    use super::*;

    #[test]
    fn answer_works() {
        assert_eq!(answer(), 42);
    }
}
";
    let head_tests = "mod tests;\n";
    let target_extra_child = r"use super::*;

mod extra;

#[test]
fn answer_works() {
    assert_eq!(answer(), 42);
}
";
    let extra = verify_pure_move(
        "crates/demo/src/big.rs",
        base_tests,
        head_tests,
        &[("crates/demo/src/big/tests.rs", target_extra_child)],
    );
    assert!(!extra.ok, "an extra child mod must be rejected: {extra:?}");
    assert!(
        extra.violations.iter().any(|v| v
            .message
            .contains("extra out-of-line child module declaration `mod extra;`")),
        "{extra:?}"
    );

    // Redirecting the extracted `mod foo` to `src/other/qux.rs` via an exact
    // `#[path]` changes where its child `mod bar;` resolves. R5 P1-4: the
    // target file `other/qux.rs` was itself loaded through an explicit
    // `#[path]` spelling a non-`mod.rs` file, so its pathless child resolves
    // against the explicit file's PARENT directory (`other/bar.rs`), verified
    // against rustc 1.95 — not the old stem directory `other/qux/bar.rs`.
    let base_foo = r"mod foo {
    mod bar;

    pub fn inside() -> u32 {
        bar::value()
    }
}
";
    let head_foo_redirect = "#[path = \"other/qux.rs\"]\nmod foo;\n";
    let target_qux = r"mod bar;

pub fn inside() -> u32 {
    bar::value()
}
";
    let drifted = verify_pure_move(
        "crates/demo/src/big.rs",
        base_foo,
        head_foo_redirect,
        &[("crates/demo/src/other/qux.rs", target_qux)],
    );
    assert!(!drifted.ok, "child resolution drift must fail: {drifted:?}");
    let drift_msg = drifted
        .violations
        .iter()
        .find(|v| {
            v.message
                .contains("resolution changed when inline `mod foo` moved")
        })
        .expect("child-resolution violation");
    assert!(
        drift_msg.message.contains("crates/demo/src/big/foo/bar.rs"),
        "base child candidates must be shown: {drift_msg:?}"
    );
    assert!(
        drift_msg.message.contains("crates/demo/src/other/bar.rs"),
        "target child candidates must use the R5 P1-4 parent-dir rule: {drift_msg:?}"
    );
    assert!(
        !drift_msg
            .message
            .contains("crates/demo/src/other/qux/bar.rs"),
        "the stale stem-directory candidate must no longer be reported: {drift_msg:?}"
    );
}

#[test]
fn r3_two_base_removals_cannot_double_consume_one_added_file() {
    // P1-7: a top-level `fn dup` and an inline `mod sub { fn dup }` are two
    // base removals; the single added `sub.rs` may be claimed by the Phase-1
    // inline module only, leaving the top-level dup unmatched.
    let base = r"fn dup() -> u32 {
    1
}

mod sub {
    fn dup() -> u32 {
        1
    }
}
";
    let head = "mod sub;\n";
    let target = "fn dup() -> u32 {\n    1\n}\n";
    let report = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/sub.rs", target)],
    );
    assert!(
        !report.ok,
        "double consumption must be impossible: {report:?}"
    );
    assert!(
        report.violations.iter().any(|v| v
            .message
            .contains("removed item `fn dup` not found verbatim")),
        "the unclaimed top-level dup must be reported: {report:?}"
    );
    assert_eq!(
        report.moved_items, 1,
        "only the Phase-1 inline mod may consume the added file: {report:?}"
    );
}

#[test]
fn r3_added_file_must_be_reachable_from_head_module_tree() {
    // P1-8: a matched added file must be reachable from the head's `mod`
    // declarations through the exact module-layout candidates.
    let base = "fn orphaned() -> u32 { 42 }\n";
    let orphan_src = "pub(super) fn orphaned() -> u32 { 42 }\n";

    // Orphan variant: head declares only `connected`; `src/orphan.rs` holds the
    // moved code but no `mod orphan;` reaches it.
    let orphan_tree: Vec<String> = vec![
        "src/lib.rs".to_string(),
        "src/connected.rs".to_string(),
        "src/orphan.rs".to_string(),
    ];
    let orphan = verify_pure_move_with_head_tree(
        "src/lib.rs",
        base,
        "mod connected;\n",
        &[("src/orphan.rs", orphan_src)],
        Some(&orphan_tree),
    );
    assert!(
        !orphan.ok,
        "orphan added file must fail reachability: {orphan:?}"
    );
    let reach = orphan
        .violations
        .iter()
        .find(|v| {
            v.message
                .contains("not reachable from the head module tree")
        })
        .expect("a reachability violation must be emitted");
    assert_eq!(reach.location, "src/orphan.rs");

    // Connected variant: `mod orphan;` resolves exactly to `src/orphan.rs`.
    let connected_tree: Vec<String> = vec!["src/lib.rs".to_string(), "src/orphan.rs".to_string()];
    let connected = verify_pure_move_with_head_tree(
        "src/lib.rs",
        base,
        "mod orphan;\n",
        &[("src/orphan.rs", orphan_src)],
        Some(&connected_tree),
    );
    assert!(
        connected.ok,
        "connected added file must pass: {connected:?}"
    );
    assert_eq!(connected.moved_items, 1);
}

#[test]
fn r3_inline_module_crossing_macro_rules_boundary_fails() {
    // P1-9 Phase 2: pairing an extracted inline `mod foo` with the head
    // `mod foo;` stub checks the macro_rules rank on both endpoints.
    let base = r"macro_rules! bar {
    () => { 1 };
}

mod foo {
    pub fn inside() -> u32 {
        1
    }
}
";
    let target = "pub fn inside() -> u32 {\n    1\n}\n";

    // Crossed head: the `mod foo;` stub sits BEFORE the `macro_rules! bar`.
    let head_crossed = r"mod foo;

macro_rules! bar {
    () => { 1 };
}
";
    let crossed = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head_crossed,
        &[("crates/demo/src/big/foo.rs", target)],
    );
    assert!(
        !crossed.ok,
        "crossing a macro boundary must fail: {crossed:?}"
    );
    assert!(
        crossed.violations.iter().any(|v| v
            .message
            .contains("inline module `foo` crossed a `macro_rules!` boundary")),
        "inline-module boundary crossing must name foo: {crossed:?}"
    );

    // Ordered head: macro first, then the `mod foo;` stub keeps rank equal.
    let head_ordered = r"macro_rules! bar {
    () => { 1 };
}

mod foo;
";
    let ordered = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head_ordered,
        &[("crates/demo/src/big/foo.rs", target)],
    );
    assert!(ordered.ok, "same-order extraction must pass: {ordered:?}");
    assert_eq!(ordered.moved_items, 1);
}

#[test]
fn r3_duplicate_kept_items_consume_distinct_boundary_slots() {
    // P1-9 Phase 1: two identical `fn dup` items consume two distinct head
    // slots via the used-head bitmap; the second pair's rank crossing is
    // reported with the item label.
    let base = r"macro_rules! first {
    () => { 1 };
}

fn dup() -> u32 {
    1
}

macro_rules! second {
    () => { 2 };
}

fn dup() -> u32 {
    1
}
";
    let head_reordered = r"macro_rules! first {
    () => { 1 };
}

fn dup() -> u32 {
    1
}

fn dup() -> u32 {
    1
}

macro_rules! second {
    () => { 2 };
}
";
    let bad = verify_pure_move("crates/demo/src/lib.rs", base, head_reordered, &[]);
    assert!(
        !bad.ok,
        "duplicate reorder across a boundary must fail: {bad:?}"
    );
    assert!(
        bad.violations.iter().any(|v| v
            .message
            .contains("item `fn dup` crossed a `macro_rules!` boundary")),
        "the duplicate item crossing must be labeled: {bad:?}"
    );

    // Unchanged order pairs every slot at the same rank and is clean.
    let ok = verify_pure_move("crates/demo/src/lib.rs", base, base, &[]);
    assert!(
        !ok.violations
            .iter()
            .any(|v| v.message.contains("macro_rules! boundary")),
        "unchanged duplicate order must not trip the rule: {ok:?}"
    );
}

#[test]
fn r3_explicit_path_endpoint_roles_and_modes() {
    // P2-3: endpoint presence/mode enforcement per ExplicitPathRole, indexed
    // from parsed `git ls-tree -z` mode wires.
    let base_wire = r3_ls_wire(
        &[
            ("100644", "crates/demo/src/lib.rs"),
            ("100644", "crates/demo/src/existing.rs"),
            ("100644", "crates/demo/src/downgraded.rs"),
            ("100644", "crates/demo/src/already_added.rs"),
        ],
        "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
    );
    let head_wire = r3_ls_wire(
        &[
            ("100644", "crates/demo/src/lib.rs"),
            ("100644", "crates/demo/src/existing.rs"),
            ("120000", "crates/demo/src/downgraded.rs"),
            ("100644", "crates/demo/src/new.rs"),
            ("100644", "crates/demo/src/added_ok.rs"),
            ("120000", "crates/demo/src/added_symlink.rs"),
        ],
        "cafecafecafecafecafecafecafecafecafe",
    );
    let base = r3_mode_map(base_wire.as_bytes());
    let head = r3_mode_map(head_wire.as_bytes());

    assert!(is_regular_diff_mode("100644"));
    assert!(is_regular_diff_mode("100755"));
    assert!(is_regular_diff_mode("000000"));
    assert!(!is_regular_diff_mode("120000"));
    assert!(!is_regular_diff_mode("160000"));

    // Happy paths for all three roles.
    r3_endpoint_ok(
        &base,
        &head,
        "crates/demo/src/lib.rs",
        ExplicitPathRole::Source,
    );
    r3_endpoint_ok(
        &base,
        &head,
        "crates/demo/src/existing.rs",
        ExplicitPathRole::ExistingAllow,
    );
    r3_endpoint_ok(
        &base,
        &head,
        "crates/demo/src/new.rs",
        ExplicitPathRole::AddedAllow,
    );
    r3_endpoint_ok(
        &base,
        &head,
        "crates/demo/src/added_ok.rs",
        ExplicitPathRole::AddedAllow,
    );

    // An ExistingAllow downgraded to a symlink at head is rejected.
    r3_endpoint_message(
        &base,
        &head,
        "crates/demo/src/downgraded.rs",
        ExplicitPathRole::ExistingAllow,
        &["non-regular git mode `120000`", "head"],
    );

    // A diff-AddedAllow that already exists at base is rejected.
    r3_endpoint_message(
        &base,
        &head,
        "crates/demo/src/already_added.rs",
        ExplicitPathRole::AddedAllow,
        &["already present at base"],
    );

    // An AddedAllow that is a symlink at head is rejected.
    r3_endpoint_message(
        &base,
        &head,
        "crates/demo/src/added_symlink.rs",
        ExplicitPathRole::AddedAllow,
        &["non-regular git mode `120000`", "head"],
    );

    // A nonexistent --allow path is never silently ignored (ExistingAllow and
    // Source both require the base endpoint).
    r3_endpoint_message(
        &base,
        &head,
        "crates/demo/src/ghost.rs",
        ExplicitPathRole::ExistingAllow,
        &["missing at the base endpoint"],
    );

    // `already_added.rs` exists at base but is absent at head -> Source fails
    // at the head endpoint.
    r3_endpoint_message(
        &base,
        &head,
        "crates/demo/src/already_added.rs",
        ExplicitPathRole::Source,
        &["missing at the head endpoint"],
    );
}

#[test]
fn r3_ls_tree_name_only_z_is_strict_nul_and_utf8() {
    // P1-8 helper wire: NUL-separated names with a trailing NUL parse exactly,
    // and non-UTF-8 path bytes are rejected rather than lossily decoded.
    let names = parse_ls_tree_name_only_z(b"crates/demo/src/lib.rs\0crates/demo/src/moved.rs\0\0")
        .expect("name-only wire parses");
    assert_eq!(
        names,
        vec![
            "crates/demo/src/lib.rs".to_string(),
            "crates/demo/src/moved.rs".to_string()
        ]
    );
    assert!(parse_ls_tree_name_only_z(b"crates/demo/src/\xff.rs\0").is_err());
    assert!(parse_ls_tree_name_only_z(b"").is_ok_and(|names| names.is_empty()));
}

#[test]
fn r3_duplicate_identical_cfg_mod_decls_consume_slots_once() {
    // P2-4: two IDENTICAL `#[cfg(test)] mod m;` base declarations must not
    // both consume the single head slot; the multiplicity drop is reported.
    let base_two = r"#[cfg(test)]
mod m;

#[cfg(test)]
mod m;

fn moved() -> u32 {
    1
}
";
    let added = "fn moved() -> u32 {\n    1\n}\n";

    let head_one = "#[cfg(test)]\nmod m;\nmod moved;\n";
    let bad = verify_pure_move(
        "crates/demo/src/lib.rs",
        base_two,
        head_one,
        &[("crates/demo/src/moved.rs", added)],
    );
    assert!(
        !bad.ok,
        "duplicate mod decl against one slot must fail: {bad:?}"
    );
    assert!(
        bad.violations.iter().any(|v| v
            .message
            .contains("existing `mod m;` declaration disappeared")),
        "{bad:?}"
    );
    assert_eq!(bad.moved_items, 1, "the fn move still matches: {bad:?}");

    // Two head slots for the two identical declarations plus the moved stub
    // is a clean split.
    let head_two = "#[cfg(test)]\nmod m;\n\n#[cfg(test)]\nmod m;\n\nmod moved;\n";
    let ok = verify_pure_move(
        "crates/demo/src/lib.rs",
        base_two,
        head_two,
        &[("crates/demo/src/moved.rs", added)],
    );
    assert!(ok.ok, "matching mod-decl multiset must pass: {ok:?}");
    assert_eq!(ok.moved_items, 1);
}

#[test]
fn r3_forbid_unsafe_code_requires_exact_unqualified_paths() {
    // P2-5: only the exact unqualified `#![forbid(unsafe_code)]` satisfies
    // the root marker. Qualified directive/payload spellings are decoys that
    // leave exactly one MissingForbidUnsafe and never emit an allow finding.
    let decoys = [
        "#![tool::forbid(unsafe_code)]\npub fn f() {}\n",
        "#![::forbid(unsafe_code)]\npub fn f() {}\n",
        "#![forbid(::unsafe_code)]\npub fn f() {}\n",
        "#![forbid(crate::unsafe_code)]\npub fn f() {}\n",
    ];
    for decoy in decoys {
        let diags = audit_rust_lints("crates/demo/src/lib.rs", decoy, LintAuditMode::Root);
        let missing: Vec<_> = diags
            .iter()
            .filter(|d| d.kind == CheckKind::MissingForbidUnsafe)
            .collect();
        assert_eq!(
            missing.len(),
            1,
            "decoy must not satisfy the marker: {decoy:?} -> {diags:?}"
        );
        assert!(
            diags
                .iter()
                .all(|d| d.kind != CheckKind::DisallowedCrateAllow),
            "a `forbid` decoy is not an allow relaxation: {diags:?}"
        );
    }

    let exact = "#![forbid(unsafe_code)]\npub fn f() {}\n";
    assert!(
        audit_rust_lints("crates/demo/src/lib.rs", exact, LintAuditMode::Root).is_empty(),
        "the exact marker must be accepted"
    );
}

#[test]
fn r3_std_alias_canonicalization_chained_and_clock() {
    // P2-6: alias maps track full canonical segments and resolve chained
    // `use std as s; use s::fs as myfs;` plus clock-type renames.

    // (a) Chained alias: the second import is itself a forbidden `std::fs`
    // import and the later `myfs::read_to_string` call resolves to `std::fs`.
    let chained = r#"use std as s;
use s::fs as myfs;

pub fn read_it() {
    let _ = myfs::read_to_string("x");
}
"#;
    let diags = audit_core_purity("crates/spawn-core/src/alias_chained.rs", chained);
    assert_eq!(diags.len(), 2, "chained alias import + call: {diags:?}");
    assert!(
        diags.iter().all(|d| d.kind == CheckKind::ImpureCoreIo),
        "{diags:?}"
    );
    assert!(
        diags[0].message.contains("import `std::fs`"),
        "import diag first: {diags:?}"
    );
    assert!(
        diags[1].message.contains("path `std::fs`"),
        "call diag second: {diags:?}"
    );

    // (b) `use std as s;` then a fully alias-rooted SystemTime call.
    let std_root_clock = r"use std as s;

pub fn wall() -> u128 {
    s::time::SystemTime::now()
        .duration_since(s::time::UNIX_EPOCH)
        .as_nanos()
}
";
    let diags = audit_core_purity(
        "crates/spawn-core/src/alias_std_root_clock.rs",
        std_root_clock,
    );
    assert_eq!(diags.len(), 1, "alias-rooted SystemTime::now: {diags:?}");
    assert!(diags[0].message.contains("SystemTime::now"), "{diags:?}");

    // (c) Brace renames bind full canonical clock paths.
    let brace_clocks = r"use std::time::{Instant as Clock, SystemTime as Wall};

pub fn clocks() {
    let _ = Clock::now();
    let _ = Wall::now();
}
";
    let diags = audit_core_purity("crates/spawn-core/src/alias_brace_clocks.rs", brace_clocks);
    assert_eq!(diags.len(), 2, "two renamed clock calls: {diags:?}");
    assert!(diags[0].message.contains("Instant::now"), "{diags:?}");
    assert!(diags[1].message.contains("SystemTime::now"), "{diags:?}");

    // (d) Direct submodule rename still flags both import and call.
    let direct_rename = r#"use std::fs as sfs;

pub fn write_it() {
    let _ = sfs::write("a", b"x");
}
"#;
    let diags = audit_core_purity(
        "crates/spawn-core/src/alias_direct_rename.rs",
        direct_rename,
    );
    assert_eq!(diags.len(), 2, "renamed fs import + call: {diags:?}");
    assert!(
        diags.iter().any(|d| d.message.contains("import `std::fs`")),
        "{diags:?}"
    );
    assert!(
        diags.iter().any(|d| d.message.contains("path `std::fs`")),
        "{diags:?}"
    );
}

#[test]
fn r3_cfg_attr_test_discovery_and_uncalled_closure_exclusion() {
    // P2-7: `#[cfg_attr(cond, test)]` and qualified payloads discover tests.
    let cfg_attrs = r"
#[cfg_attr(unix, test)]
fn r3_cfg_unix_empty() {}

#[cfg_attr(all(unix, not(miri)), core::prelude::v1::test)]
fn r3_cfg_qualified_empty() {}
";
    let diags = audit_rust_tests("crates/spawn-check/tests/r3_cfg_attr.rs", cfg_attrs);
    let empty_bodies: Vec<_> = diags
        .iter()
        .filter(|d| d.kind == CheckKind::EmptyTestBody)
        .collect();
    assert_eq!(
        empty_bodies.len(),
        2,
        "both cfg_attr tests must be discovered: {diags:?}"
    );
    assert!(
        empty_bodies
            .iter()
            .any(|d| d.message.contains("r3_cfg_unix_empty")),
        "{diags:?}"
    );
    assert!(
        empty_bodies
            .iter()
            .any(|d| d.message.contains("r3_cfg_qualified_empty")),
        "{diags:?}"
    );
    assert!(
        diags.iter().all(|d| d.kind != CheckKind::ParseError),
        "cfg_attr payloads must parse: {diags:?}"
    );

    // Uncalled closures (expression and block body) never execute their
    // assertions in the enclosing test.
    let uncalled = r"
#[test]
fn r3_uncalled_expr_closure() {
    let _c = || assert!(1 == 2);
}

#[test]
fn r3_uncalled_block_closure() {
    let _c = || { assert!(1 == 2); };
}
";
    let diags = audit_rust_tests("crates/spawn-check/tests/r3_closure.rs", uncalled);
    assert_eq!(
        diags
            .iter()
            .filter(|d| d.kind == CheckKind::NoAssertions)
            .count(),
        2,
        "uncalled closures contribute zero checks: {diags:?}"
    );
    assert!(
        diags
            .iter()
            .all(|d| d.kind != CheckKind::TautologicalAssertion),
        "asserts inside uncalled closures are not live checks: {diags:?}"
    );
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("r3_uncalled_expr_closure")),
        "NoAssertions must name the expression-closure test: {diags:?}"
    );
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("r3_uncalled_block_closure")),
        "NoAssertions must name the block-closure test: {diags:?}"
    );

    // An immediately-invoked parenthesized closure DOES execute its body.
    let iife = r"
#[test]
fn r3_iife_closure_runs() {
    (|| { assert!(1 == 2); })();
}
";
    let diags = audit_rust_tests("crates/spawn-check/tests/r3_iife.rs", iife);
    assert!(
        diags.is_empty(),
        "IIFE closure body is a live check: {diags:?}"
    );
}

#[test]
fn r3_tautological_assertion_strict_determinism_table() {
    // P2-8: only bool literals / bool-not and identical deterministic literal
    // operands are hard tautologies.
    let positives: &[(&str, &str)] = &[
        ("assert!(true);", "assert!(true)"),
        ("assert!(false);", "assert!(false)"),
        ("assert!(!true);", "assert!(!true)"),
        ("assert!(!false);", "assert!(!false)"),
        ("assert_eq!(1, 1);", "assert_eq!(1 == 1)"),
        (
            "assert_eq!((42, \"a\"), (42, \"a\"));",
            "(42,\"a\") == (42,\"a\")",
        ),
        ("assert_eq!(-1, -1);", "- 1 == - 1"),
        ("assert_ne!(1, 1);", "assert_ne!(1 != 1)"),
    ];
    for (fragment, expected) in positives {
        let msgs = r3_taut_messages(fragment);
        assert_eq!(
            msgs.len(),
            1,
            "one tautology expected for {fragment}: {msgs:?}"
        );
        assert!(
            msgs[0].contains(expected),
            "fragment {fragment}: message {:?} missing {expected:?}",
            msgs[0]
        );
    }

    // Variables, negated variables, arithmetic, fields, calls, floats, and
    // variable self-comparisons are never provably deterministic tautologies.
    let negatives: &[&str] = &[
        "let x = 5; assert!(-x);",
        "let x = 5; assert_eq!(-x, -x);",
        "let a = 1; let b = 2; assert_eq!(a + b, a + b);",
        "let x = 5; assert_eq!(x, x);",
        "let s = S { x: 1 }; assert_eq!(s.x, s.x);",
        "assert_eq!(foo(), foo());",
        "assert_eq!(1.0, 1.0);",
        "let x = 7; assert!(x == x);",
    ];
    for fragment in negatives {
        let msgs = r3_taut_messages(fragment);
        assert!(
            msgs.is_empty(),
            "fragment {fragment} must not be a tautology: {msgs:?}"
        );
    }
}

// ===========================================================================
// Codex High R4 regression tests (PR #409 / issue #385): all 16 findings.
// ===========================================================================

/// True when any violation message contains `fragment`.
fn r4_has_message(report: &spawn_check::MoveCheckReport, fragment: &str) -> bool {
    report
        .violations
        .iter()
        .any(|v| v.message.contains(fragment))
}

#[test]
fn r4_p1_3_extract_cargo_target_roots_workspace_and_custom_bins() {
    // P1-3: manifest-declared custom targets plus standard autodiscovered
    // roots across a workspace crate prefix; ordinary module files named
    // `main.rs`/`helper.rs` are NOT target roots.
    let manifests: [(&str, &str); 2] = [
        (
            "Cargo.toml",
            "[package]\nname = \"root\"\nversion = \"0.1.0\"\n\n\
             [[bin]]\nname = \"cli\"\npath = \"tools/cli.rs\"\n",
        ),
        (
            "crates/demo/Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[lib]\n",
        ),
    ];
    let paths: Vec<String> = [
        "tools/cli.rs",
        "tools/helper.rs",
        "crates/demo/src/lib.rs",
        "crates/demo/src/bin/tool/main.rs",
        "crates/demo/src/sub/main.rs",
        "src/bin/tool/main.rs",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let roots = extract_cargo_target_roots(&manifests, &paths);

    assert!(roots.contains("tools/cli.rs"), "custom bin root: {roots:?}");
    assert!(
        roots.contains("crates/demo/src/lib.rs"),
        "workspace lib root: {roots:?}"
    );
    assert!(
        roots.contains("crates/demo/src/bin/tool/main.rs"),
        "workspace bin-tool root: {roots:?}"
    );
    assert!(
        roots.contains("src/bin/tool/main.rs"),
        "repo-root bin-tool root: {roots:?}"
    );
    assert!(
        !roots.contains("tools/helper.rs"),
        "sibling helper is an ordinary module: {roots:?}"
    );
    assert!(
        !roots.contains("crates/demo/src/sub/main.rs"),
        "src/sub/main.rs is an ordinary module: {roots:?}"
    );

    let some_roots = Some(&roots);
    assert_eq!(
        module_directory_with_roots("tools/cli.rs", some_roots),
        "tools"
    );
    assert_eq!(
        module_directory_with_roots("tools/helper.rs", some_roots),
        "tools/helper"
    );
    assert_eq!(
        module_directory_with_roots("crates/demo/src/lib.rs", some_roots),
        "crates/demo/src"
    );
    assert_eq!(
        module_directory_with_roots("crates/demo/src/bin/tool/main.rs", some_roots),
        "crates/demo/src/bin/tool"
    );
    assert_eq!(
        module_directory_with_roots("crates/demo/src/sub/main.rs", some_roots),
        "crates/demo/src/sub/main"
    );

    // Without manifest roots the legacy stem spelling applies to custom paths.
    assert_eq!(module_directory("tools/cli.rs"), "tools/cli");
    // R5 P1-3: with an explicit (even empty) root set the standard Cargo
    // spelling fallback is NOT applied; a non-root path uses the stem rule.
    let empty = BTreeSet::new();
    assert_eq!(
        module_directory_with_roots("src/bin/tool/main.rs", Some(&empty)),
        "src/bin/tool/main"
    );
    // With `None` the standard Cargo fallback still applies.
    assert_eq!(
        module_directory_with_roots("src/bin/tool/main.rs", None),
        "src/bin/tool"
    );
}

#[test]
fn r4_p1_3_custom_bin_root_resolves_child_modules_like_a_root() {
    // P1-3: a custom `[[bin]] path = "tools/main.rs"` makes `tools/main.rs`
    // a target root, so `mod helper;` resolves to `tools/helper.rs` rather
    // than the stem-dir spelling `tools/main/helper.rs`.
    let manifests: [(&str, &str); 1] = [(
        "Cargo.toml",
        "[package]\nname = \"root\"\nversion = \"0.1.0\"\n\n\
         [[bin]]\nname = \"tool\"\npath = \"tools/main.rs\"\n",
    )];
    let paths: Vec<String> = vec!["tools/main.rs".to_string(), "tools/helper.rs".to_string()];
    let roots = extract_cargo_target_roots(&manifests, &paths);
    assert!(roots.contains("tools/main.rs"), "{roots:?}");

    let with_roots =
        resolve_mod_candidates_with_roots("tools/main.rs", "helper", None, Some(&roots))
            .expect("plain mod candidates");
    assert_eq!(
        with_roots,
        vec![
            "tools/helper.rs".to_string(),
            "tools/helper/mod.rs".to_string()
        ]
    );

    let legacy = resolve_mod_candidates_with_roots("tools/main.rs", "helper", None, None)
        .expect("plain mod candidates");
    assert_eq!(
        legacy,
        vec![
            "tools/main/helper.rs".to_string(),
            "tools/main/helper/mod.rs".to_string()
        ]
    );
}

#[test]
fn r4_p1_4_inline_path_child_resolution_shift_fails() {
    // P1-4: a `#[path = "bar.rs"]` child of an inline `mod foo` is resolved
    // from the virtual declaring file `crates/demo/src/big/foo/mod.rs` on the
    // base side, but from the physical extracted `crates/demo/src/big/foo.rs`
    // on the target side; the parent shift must be caught.
    let base = r#"mod foo {
    #[path = "bar.rs"]
    mod bar;

    pub fn inside() -> u32 {
        bar::value()
    }
}
"#;
    let target = r#"#[path = "bar.rs"]
mod bar;

pub fn inside() -> u32 {
    bar::value()
}
"#;
    let report = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        "mod foo;\n",
        &[("crates/demo/src/big/foo.rs", target)],
    );
    assert!(
        !report.ok,
        "inline #[path] child shift must fail: {report:?}"
    );
    let drift = report
        .violations
        .iter()
        .find(|v| {
            v.message
                .contains("child module `bar` resolution changed when inline `mod foo` moved")
        })
        .expect("inline child resolution drift violation");
    assert!(
        drift.message.contains("crates/demo/src/big/foo/bar.rs"),
        "base virtual candidate must be shown: {drift:?}"
    );
    assert!(
        drift.message.contains("crates/demo/src/big/bar.rs"),
        "target physical candidate must be shown: {drift:?}"
    );
}

#[test]
fn r4_p1_4_nested_inline_tree_recursion_drift_and_positive() {
    // P1-4: nested inline modules are recursed with virtual declaring paths.
    let nested_base = r"mod foo {
    mod inner {
        mod leaf;

        pub fn deep() -> u32 {
            leaf::value()
        }
    }
}
";
    let nested_target = r"mod inner {
    mod leaf;

    pub fn deep() -> u32 {
        leaf::value()
    }
}
";

    // Positive: plain `mod foo;` extraction to the conventional `big/foo.rs`
    // keeps every nested virtual path identical.
    let ok = verify_pure_move(
        "crates/demo/src/big.rs",
        nested_base,
        "mod foo;\n",
        &[("crates/demo/src/big/foo.rs", nested_target)],
    );
    assert!(ok.ok, "nested inline tree must match: {ok:?}");
    assert_eq!(ok.moved_items, 1);

    // Negative: redirecting the extracted foo to `big/foo_extracted.rs`
    // shifts the nested `leaf` child resolution.
    let head_redirect = "#[path = \"big/foo_extracted.rs\"]\nmod foo;\n";
    let drifted = verify_pure_move(
        "crates/demo/src/big.rs",
        nested_base,
        head_redirect,
        &[("crates/demo/src/big/foo_extracted.rs", nested_target)],
    );
    assert!(!drifted.ok, "nested redirect drift must fail: {drifted:?}");
    let drift = drifted
        .violations
        .iter()
        .find(|v| {
            v.message.contains(
                "child module `leaf` resolution changed when inline \
                 `mod inner (nested in mod foo)` moved",
            )
        })
        .expect("nested child resolution drift violation");
    assert!(
        drift
            .message
            .contains("crates/demo/src/big/foo/inner/leaf.rs"),
        "base nested candidate: {drift:?}"
    );
    // R5 P1-4 (rustc 1.95 verified): `foo_extracted.rs` was loaded via an
    // explicit `#[path = "big/foo_extracted.rs"]`, so its inline `mod inner`
    // resolves `leaf` relative to the explicit file's PARENT directory
    // (`big/inner/leaf.rs`), not the stem directory `big/foo_extracted/`.
    assert!(
        drift.message.contains("crates/demo/src/big/inner/leaf.rs"),
        "target nested candidate: {drift:?}"
    );
}

#[test]
fn r4_p1_5_cfg_false_predicates_break_live_reachability() {
    // P1-5: a `#[cfg(false)]` (or `#[cfg(all(not(true)))]`) head mod is
    // skipped by the live BFS, so the matched added file is unreachable and
    // the moved unconditional item is flagged as cfg-gated.
    let base = "fn moved() -> u32 { 7 }\n";
    let target = "fn moved() -> u32 {\n    7\n}\n";
    let tree: Vec<String> = vec!["src/lib.rs".to_string(), "src/moved.rs".to_string()];
    let added = [("src/moved.rs", target)];

    for gated_head in [
        "#[cfg(false)]\nmod moved;\n",
        "#[cfg(all(not(true)))]\nmod moved;\n",
    ] {
        let report = verify_pure_move_with_context(
            "src/lib.rs",
            base,
            gated_head,
            &added,
            Some(&tree),
            None,
        );
        assert!(!report.ok, "provably-false cfg mod must fail: {report:?}");
        assert!(
            r4_has_message(&report, "not reachable from the head module tree"),
            "live reachability violation for {gated_head:?}: {report:?}"
        );
        assert!(
            r4_has_message(
                &report,
                "reachable only through a `#[cfg(...)]`-gated `mod`"
            ),
            "unconditional reachability violation for {gated_head:?}: {report:?}"
        );
    }

    // A plain cfg-free declaration reaches the added file and passes.
    let connected = verify_pure_move_with_context(
        "src/lib.rs",
        base,
        "mod moved;\n",
        &added,
        Some(&tree),
        None,
    );
    assert!(connected.ok, "plain mod move must pass: {connected:?}");
    assert_eq!(connected.moved_items, 1);
}

#[test]
fn r4_p1_5_new_mod_activation_gate() {
    // P1-5: a new head `mod surprise;` whose candidate is a pre-existing tree
    // file NOT under review must fail instead of silently activating it.
    let base = "fn moved() -> u32 { 7 }\n";
    let target = "fn moved() -> u32 {\n    7\n}\n";
    let tree: Vec<String> = vec![
        "src/lib.rs".to_string(),
        "src/moved.rs".to_string(),
        "src/surprise.rs".to_string(),
    ];
    let report = verify_pure_move_with_context(
        "src/lib.rs",
        base,
        "mod moved;\n\nmod surprise;\n",
        &[("src/moved.rs", target)],
        Some(&tree),
        None,
    );
    assert!(
        !report.ok,
        "activation of an unreviewed file must fail: {report:?}"
    );
    let activation = report
        .violations
        .iter()
        .find(|v| v.message.contains("activates pre-existing unreviewed file"))
        .expect("activation violation");
    assert!(
        activation.message.contains("src/surprise.rs"),
        "the activated file must be named: {activation:?}"
    );
}

#[test]
fn r4_p1_5_cfg_test_gated_move_breaks_unconditional_reachability() {
    // P1-5: `#[cfg(test)]` is not provably false (unknown key) so live
    // reachability includes the file, but the unconditional BFS skips any
    // cfg-bearing edge and the base-unconditional item is rejected.
    let base = "fn moved() -> u32 { 7 }\n";
    let target = "fn moved() -> u32 {\n    7\n}\n";
    let tree: Vec<String> = vec!["src/lib.rs".to_string(), "src/gated.rs".to_string()];
    let report = verify_pure_move_with_context(
        "src/lib.rs",
        base,
        "#[cfg(test)]\nmod gated;\n",
        &[("src/gated.rs", target)],
        Some(&tree),
        None,
    );
    assert!(!report.ok, "cfg(test)-gated move must fail: {report:?}");
    assert!(
        r4_has_message(&report, "unconditionally compiled moved item `fn moved`"),
        "unconditional gate must name the item: {report:?}"
    );
}

#[test]
fn r4_p1_6_root_rank_gate_for_ordinary_moved_body() {
    // P1-6: an ordinary moved body at base rank 1 (one preceding
    // macro_rules) must land behind a head `mod` root at rank 1. A crossed
    // head where the mod stub precedes the macro (root rank 0) fails; the
    // ordered head passes.
    let rule = "macro_rules! boundary {\n    () => { 1 };\n}\n";
    let base = format!("{rule}\nfn moved() -> u32 {{\n    7\n}}\n");
    let target = "fn moved() -> u32 {\n    7\n}\n";
    let tree: Vec<String> = vec![
        "crates/demo/src/lib.rs".to_string(),
        "crates/demo/src/moved.rs".to_string(),
    ];
    let added = [("crates/demo/src/moved.rs", target)];

    let crossed_head = format!("mod moved;\n\n{rule}");
    let crossed = verify_pure_move_with_context(
        "crates/demo/src/lib.rs",
        &base,
        &crossed_head,
        &added,
        Some(&tree),
        None,
    );
    assert!(!crossed.ok, "crossed root rank must fail: {crossed:?}");
    // Codex High R7 P1-5: the no-co-moved branch now compares the head root
    // rank set against the item's RETAINED rank (macros that stayed in the
    // base source) rather than the full base rank. Here `boundary` stays in
    // the root source (retained rank 1) while the crossed head places
    // `mod moved;` at root rank [0], so the retained-containment violation
    // fires; the cumulative chain equation fires as well.
    let rank_violation = crossed
        .violations
        .iter()
        .find(|v| {
            v.message.contains("retained rank 1")
                && v.message
                    .contains("head `mod` root rank(s) reaching `crates/demo/src/moved.rs` are [0]")
        })
        .expect("retained-rank root containment violation");
    assert!(
        rank_violation.message.contains("fn moved"),
        "the moved item must be labeled: {rank_violation:?}"
    );
    assert!(
        crossed.violations.iter().any(|v| v
            .message
            .contains("macro-scope chain across intermediate modules")),
        "the cumulative rank equation must also reject the crossed order: {crossed:?}"
    );

    let ordered_head = format!("{rule}\nmod moved;\n");
    let ordered = verify_pure_move_with_context(
        "crates/demo/src/lib.rs",
        &base,
        &ordered_head,
        &added,
        Some(&tree),
        None,
    );
    assert!(ordered.ok, "same-order root rank must pass: {ordered:?}");
    assert_eq!(ordered.moved_items, 1);
}

#[test]
fn r4_p1_6_co_moved_rules_constant_delta() {
    // P1-6: when macro_rules definitions move together with ordinary bodies,
    // the cand_rank - base_rank delta must be constant across the whole group.
    let base = r"macro_rules! keep_rule {
    () => { 0 };
}

macro_rules! moved_rule {
    () => { 1 };
}

fn first() -> u32 {
    1
}

macro_rules! moved_rule2 {
    () => { 2 };
}

fn second() -> u32 {
    2
}
";
    let head = r"macro_rules! keep_rule {
    () => { 0 };
}

mod moved;
";
    let tree: Vec<String> = vec![
        "crates/demo/src/lib.rs".to_string(),
        "crates/demo/src/moved.rs".to_string(),
    ];

    // Positive: target preserves the base group order; every pair shifts by -1
    // because `keep_rule` stayed in the head.
    let ordered_target = r"macro_rules! moved_rule {
    () => { 1 };
}

fn first() -> u32 {
    1
}

macro_rules! moved_rule2 {
    () => { 2 };
}

fn second() -> u32 {
    2
}
";
    let ok = verify_pure_move_with_context(
        "crates/demo/src/lib.rs",
        base,
        head,
        &[("crates/demo/src/moved.rs", ordered_target)],
        Some(&tree),
        None,
    );
    assert!(ok.ok, "constant-delta co-moved group must pass: {ok:?}");
    assert_eq!(ok.moved_items, 4);

    // Negative: interleaving the ordinary fns ahead of the rules changes the
    // per-item delta; group[0] (moved_rule) fixes the reference delta -1.
    let reordered_target = r"fn first() -> u32 {
    1
}

macro_rules! moved_rule {
    () => { 1 };
}

fn second() -> u32 {
    2
}

macro_rules! moved_rule2 {
    () => { 2 };
}
";
    let bad = verify_pure_move_with_context(
        "crates/demo/src/lib.rs",
        base,
        head,
        &[("crates/demo/src/moved.rs", reordered_target)],
        Some(&tree),
        None,
    );
    assert!(!bad.ok, "interleaved co-moved group must fail: {bad:?}");
    let delta_violations: Vec<_> = bad
        .violations
        .iter()
        .filter(|v| v.message.contains("co-moved group preserves delta -1"))
        .collect();
    assert_eq!(
        delta_violations.len(),
        2,
        "fn first and fn second both break the constant delta: {bad:?}"
    );
    assert!(
        delta_violations
            .iter()
            .any(|v| v.message.contains("`fn first`")),
        "first must be named: {bad:?}"
    );
    assert!(
        delta_violations
            .iter()
            .any(|v| v.message.contains("`fn second`")),
        "second must be named: {bad:?}"
    );
}

#[test]
fn r4_p1_6_nested_inline_child_rank_gate() {
    // P1-6: a child `mod bar;` inside an extracted inline `mod foo` must keep
    // its macro_rules rank within the enclosing body.
    let base = r"mod foo {
    macro_rules! inner_rule {
        () => { 1 };
    }

    mod bar;

    pub fn inside() -> u32 {
        bar::value()
    }
}
";
    let head = "mod foo;\n";

    // Negative: `mod bar;` moves ahead of the macro (base rank 1 -> target 0).
    let crossed_target = r"mod bar;

macro_rules! inner_rule {
    () => { 1 };
}

pub fn inside() -> u32 {
    bar::value()
}
";
    let crossed = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/foo.rs", crossed_target)],
    );
    assert!(!crossed.ok, "child rank crossing must fail: {crossed:?}");
    assert!(
        r4_has_message(
            &crossed,
            "child module `bar` crossed a `macro_rules!` boundary while extracting \
             mod foo (base rank 1, target rank 0)"
        ),
        "child rank violation must name both ranks: {crossed:?}"
    );

    // Positive: macro first, then the child decl preserves rank 1.
    let ordered_target = r"macro_rules! inner_rule {
    () => { 1 };
}

mod bar;

pub fn inside() -> u32 {
    bar::value()
}
";
    let ordered = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/foo.rs", ordered_target)],
    );
    assert!(ordered.ok, "same child rank order must pass: {ordered:?}");
}

#[test]
fn r4_p1_7_joint_punct_spacing_in_macro_args() {
    // P1-7: the Joint `=>` operator inside opaque macro arguments keeps its
    // spacing encoding; the spaced spelling `= >` is a different token vector.
    let head = "mod moved;\n";
    let base = r"fn moved() {
    let _ = m!(arm => 1);
}
";
    let spaced_target = r"pub(super) fn moved() {
    let _ = m!(arm = > 1);
}
";
    let bad = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/moved.rs", spaced_target)],
    );
    assert!(!bad.ok, "spaced `= >` must not match joint `=>`: {bad:?}");
    assert!(
        r4_has_message(&bad, "not found verbatim"),
        "the moved body must be reported missing: {bad:?}"
    );

    let joint_target = r"pub(super) fn moved() {
    let _ = m!(arm => 1);
}
";
    let ok = verify_pure_move(
        "crates/demo/src/big.rs",
        base,
        head,
        &[("crates/demo/src/big/moved.rs", joint_target)],
    );
    assert!(ok.ok, "identical joint spacing must match: {ok:?}");
    assert_eq!(ok.moved_items, 1);
}

#[test]
fn r4_p1_8_include_str_parent_shift() {
    // P1-8: `include_str!` resolves relative to the containing source file's
    // parent directory; moving the item across parent directories is a hard
    // violation even when the macro text is unchanged.
    let base = "fn load_data() -> &'static str {\n    include_str!(\"data.txt\")\n}\n";
    let head = "mod load;\n";
    let moved_body =
        "pub(super) fn load_data() -> &'static str {\n    include_str!(\"data.txt\")\n}\n";

    let shifted = verify_pure_move(
        "crates/demo/src/lib.rs",
        base,
        head,
        &[("crates/demo/src/sub/load.rs", moved_body)],
    );
    assert!(!shifted.ok, "include parent shift must fail: {shifted:?}");
    let include_violation = shifted
        .violations
        .iter()
        .find(|v| v.message.contains("source-relative `include_str!`"))
        .expect("include parent-shift violation");
    assert!(
        include_violation
            .message
            .contains("(`crates/demo/src` -> `crates/demo/src/sub`)"),
        "parent transition must be shown: {include_violation:?}"
    );

    let same_parent = verify_pure_move(
        "crates/demo/src/lib.rs",
        base,
        head,
        &[("crates/demo/src/load.rs", moved_body)],
    );
    assert!(
        same_parent.ok,
        "same-parent include must pass: {same_parent:?}"
    );
}

#[test]
fn r4_p2_1_added_file_mod_decl_ambiguity_scoped() {
    // P2-1: ambiguity is declaration-scoped. A `mod helper;` declared inside
    // the ADDED `src/moved.rs` is ambiguous only when both
    // `src/moved/helper.rs` and `src/moved/helper/mod.rs` exist; an unrelated
    // ambiguous pair elsewhere in the tree is irrelevant.
    let base = "fn moved() -> u32 { 7 }\n";
    let moved_with_helper = "fn moved() -> u32 { 7 }\n\nmod helper;\n";

    // Negative: both candidate layouts for the added-file declaration exist.
    let ambiguous_tree: Vec<String> = vec![
        "src/lib.rs".to_string(),
        "src/moved.rs".to_string(),
        "src/moved/helper.rs".to_string(),
        "src/moved/helper/mod.rs".to_string(),
    ];
    let bad = verify_pure_move_with_context(
        "src/lib.rs",
        base,
        "mod moved;\n",
        &[("src/moved.rs", moved_with_helper)],
        Some(&ambiguous_tree),
        None,
    );
    assert!(!bad.ok, "scoped ambiguity must fail: {bad:?}");
    let ambiguity = bad
        .violations
        .iter()
        .find(|v| {
            v.message
                .contains("ambiguous module layout for `mod helper;` declared in `src/moved.rs`")
        })
        .expect("declaration-scoped ambiguity violation");
    assert_eq!(ambiguity.location, "src/moved/helper.rs", "{ambiguity:?}");
    assert!(
        ambiguity.message.contains("src/moved/helper.rs"),
        "{ambiguity:?}"
    );
    assert!(
        ambiguity.message.contains("src/moved/helper/mod.rs"),
        "{ambiguity:?}"
    );

    // Positive: only the flat added helper exists and its item is part of the
    // same pure move; an unrelated ambiguous pair under `src/other/` is never
    // declared from any inspected file, so declaration scoping keeps the gate
    // quiet.
    let base_with_helper = "fn moved() -> u32 { 7 }\n\nfn helper() -> u32 { 1 }\n";
    let helper_file = "fn helper() -> u32 { 1 }\n";
    let scoped_tree: Vec<String> = vec![
        "src/lib.rs".to_string(),
        "src/moved.rs".to_string(),
        "src/moved/helper.rs".to_string(),
        "src/other/helper.rs".to_string(),
        "src/other/helper/mod.rs".to_string(),
    ];
    let ok = verify_pure_move_with_context(
        "src/lib.rs",
        base_with_helper,
        "mod moved;\n",
        &[
            ("src/moved.rs", moved_with_helper),
            ("src/moved/helper.rs", helper_file),
        ],
        Some(&scoped_tree),
        None,
    );
    assert!(
        ok.ok,
        "scoped layout with reviewed helper must pass: {ok:?}"
    );
    assert_eq!(ok.moved_items, 2);
}

#[test]
fn r4_p2_2_visibility_strict_matrix() {
    // P2-2: the ONLY permitted visibility delta is private (inherited) ->
    // restricted (`pub(crate)`/`pub(super)`) with identical stripped tokens.
    let cases: &[(&str, &str, bool)] = &[
        ("", "pub(crate) ", true),
        ("", "pub(super) ", true),
        ("pub(crate) ", "pub(super) ", false),
        ("pub(super) ", "pub(crate) ", false),
        ("pub ", "pub(crate) ", false),
        ("", "pub ", false),
        ("pub(crate) ", "pub(crate) ", true),
        ("pub(super) ", "pub(super) ", true),
    ];
    for (base_vis, cand_vis, expect_ok) in cases {
        let base = format!("{base_vis}fn moved() -> u32 {{ 1 }}\n");
        let target = format!("{cand_vis}fn moved() -> u32 {{ 1 }}\n");
        let report = verify_pure_move(
            "crates/demo/src/lib.rs",
            &base,
            "mod moved;\n",
            &[("crates/demo/src/moved.rs", &target)],
        );
        if *expect_ok {
            assert!(
                report.ok,
                "visibility {base_vis:?} -> {cand_vis:?} must be allowed: {report:?}"
            );
        } else {
            assert!(
                !report.ok,
                "visibility {base_vis:?} -> {cand_vis:?} must be rejected: {report:?}"
            );
            assert!(
                r4_has_message(&report, "not found verbatim"),
                "strict visibility match must fail verbatim for {base_vis:?} -> {cand_vis:?}: {report:?}"
            );
        }
    }
}

#[test]
fn r4_p2_3_package_build_bool_flag() {
    // P2-3/P1-2: `package.build = true` is flagged exactly like a script
    // string; `build = false` is the explicit opt-out and stays clean.
    let build_true = "[package]\nname = \"rogue\"\nversion = \"0.1.0\"\nbuild = true\n";
    let diags = audit_cargo_manifest("crates/rogue/Cargo.toml", build_true, false);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::BuildTimeConfig
                && d.message.contains("package.build = true")),
        "build = true must be flagged: {diags:?}"
    );

    let build_false = "[package]\nname = \"rogue\"\nversion = \"0.1.0\"\nbuild = false\n";
    let diags = audit_cargo_manifest("crates/rogue/Cargo.toml", build_false, false);
    assert!(
        !diags.iter().any(|d| d.kind == CheckKind::BuildTimeConfig),
        "build = false must be permitted: {diags:?}"
    );

    let build_script = "[package]\nname = \"rogue\"\nversion = \"0.1.0\"\nbuild = \"build.rs\"\n";
    let diags = audit_cargo_manifest("crates/rogue/Cargo.toml", build_script, false);
    assert!(
        diags.iter().any(|d| d.kind == CheckKind::BuildTimeConfig
            && d.message.contains("package.build = \"build.rs\"")),
        "build script string must be flagged: {diags:?}"
    );
}

#[test]
fn r4_p2_4_alias_fixed_point_reversed_chain_and_block_scoping() {
    // P2-4: the alias prescan converges to a fixed point independent of use
    // order, and block-local `use` bindings never leak to later statements.
    let reversed = "use s::fs as myfs;\nuse std as s;\npub fn do_it() {\n    let _ = myfs::read_to_string(\"x\");\n}\n";
    let diags = audit_core_purity("crates/spawn-core/src/r4_reversed_chain.rs", reversed);
    let io: Vec<_> = diags
        .iter()
        .filter(|d| d.kind == CheckKind::ImpureCoreIo)
        .collect();
    assert_eq!(io.len(), 2, "reversed chain import + call: {diags:?}");
    let mut lines: Vec<usize> = io.iter().map(|d| d.line).collect();
    lines.sort_unstable();
    assert_eq!(lines, vec![1, 4], "diagnostic lines: {diags:?}");
    assert!(
        io.iter().any(|d| d.message.contains("import `std::fs`")),
        "reversed-chain import must canonicalize: {diags:?}"
    );
    assert!(
        io.iter().any(|d| d.message.contains("path `std::fs`")),
        "reversed-chain call must canonicalize: {diags:?}"
    );

    let block_scoped = "pub fn outer() {\n    {\n        use std::fs as localfs;\n        let _ = localfs::read_to_string(\"a\");\n    }\n    let _ = localfs::read_to_string(\"b\");\n}\n";
    let diags = audit_core_purity("crates/spawn-core/src/r4_block_scope.rs", block_scoped);
    let io: Vec<_> = diags
        .iter()
        .filter(|d| d.kind == CheckKind::ImpureCoreIo)
        .collect();
    assert_eq!(io.len(), 2, "block import + inner call only: {diags:?}");
    let mut lines: Vec<usize> = io.iter().map(|d| d.line).collect();
    lines.sort_unstable();
    assert_eq!(
        lines,
        vec![3, 4],
        "block alias must not leak to line 6: {diags:?}"
    );
}

#[test]
fn r4_p2_6_async_closure_dataflow() {
    // P2-6: awaited inline async blocks and awaited closure shapes execute
    // their assertion bodies and count as live checks.
    let live_sources: &[&str] = &[
        r"#[test]
fn r4_async_inline_awaited() {
    async { assert_eq!(a(), 1); }.await;
}
",
        r"#[test]
fn r4_stored_async_closure() {
    let f = async || { assert_eq!(a(), 1); };
    f().await;
}
",
        r"#[test]
fn r4_inline_async_closure_iife_awaited() {
    (|| async { assert_eq!(a(), 1); })().await;
}
",
        r"#[test]
fn r4_stored_sync_closure_called() {
    let f = || { assert_eq!(a(), 1); };
    f();
}
",
    ];
    for source in live_sources {
        let diags = audit_rust_tests("crates/spawn-check/tests/r4_async.rs", source);
        assert!(
            diags.is_empty(),
            "awaited/called closure body is live: {diags:?}"
        );
    }

    // A merely-bound closure that is never invoked contributes zero checks.
    let uncalled = r"#[test]
fn r4_uncalled_named_closure() {
    let _f = || { assert_eq!(a(), 1); };
}
";
    let diags = audit_rust_tests("crates/spawn-check/tests/r4_uncalled.rs", uncalled);
    let no_assertions: Vec<_> = diags
        .iter()
        .filter(|d| d.kind == CheckKind::NoAssertions)
        .collect();
    assert_eq!(no_assertions.len(), 1, "one NoAssertions: {diags:?}");
    assert!(
        no_assertions[0]
            .message
            .contains("r4_uncalled_named_closure"),
        "the test name must be reported: {diags:?}"
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.kind == CheckKind::TautologicalAssertion),
        "closure body is not walked while uninvoked: {diags:?}"
    );
}

#[test]
fn r4_p2_6_list_cfg_attr_tokio_test_discovered() {
    // P2-6: a `Meta::List` test attribute inside cfg_attr payload
    // (`tokio::test(flavor = "current_thread")`) is discovered as a test.
    let source = "#[cfg_attr(feature = \"runtime\", tokio::test(flavor = \"current_thread\"))]\n\
                  fn r4_cfg_attr_tokio_empty() {}\n";
    let diags = audit_rust_tests("crates/spawn-check/tests/r4_cfg_list.rs", source);
    let empty: Vec<_> = diags
        .iter()
        .filter(|d| d.kind == CheckKind::EmptyTestBody)
        .collect();
    assert_eq!(
        empty.len(),
        1,
        "tokio::test in cfg_attr must be found: {diags:?}"
    );
    assert!(
        empty[0].message.contains("r4_cfg_attr_tokio_empty"),
        "empty-body diagnostic must name the fn: {diags:?}"
    );
    assert!(
        !diags.iter().any(|d| d.kind == CheckKind::ParseError),
        "the cfg_attr payload must parse: {diags:?}"
    );
}

#[test]
fn r4_p2_7_paren_group_bool_peeling_table() {
    // P2-7: transparent Paren/Group wrappers are peeled for both the single
    // bool-assert path and the binary literal equality path.
    let positives: &[(&str, &str)] = &[
        ("assert!((true));", "assert!(true)"),
        ("assert!((false));", "assert!(false)"),
        ("assert!(!(false));", "assert!(!false)"),
        ("assert!(((true)));", "assert!(true)"),
        ("assert_eq!((1), 1);", "1 == 1"),
        ("assert_eq!(((1)), (1));", "1 == 1"),
    ];
    for (fragment, expected) in positives {
        let msgs = r3_taut_messages(fragment);
        assert_eq!(msgs.len(), 1, "one tautology for {fragment}: {msgs:?}");
        assert!(
            msgs[0].contains(expected),
            "fragment {fragment}: {:?} missing {expected:?}",
            msgs[0]
        );
    }

    let negatives: &[&str] = &["assert!((x));", "assert_eq!((x), x);", "assert!((foo()));"];
    for fragment in negatives {
        let msgs = r3_taut_messages(fragment);
        assert!(
            msgs.is_empty(),
            "wrapped variables/calls are not deterministic tautologies: {msgs:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)] // five pinned boundary files plus three ratchet-tightness arms
fn r4_p2_5_core_purity_baseline_pins_existing_spawn_core_boundary_sites() {
    // P2-5 acceptance reconciliation: the strict symlink-fail-closed walker plus
    // AST-driven `#[cfg(test)]` exclusion leaves exactly the eight pre-existing,
    // sanctioned host-boundary/clock sites in the spawn-core tree (the
    // `bridge` network/process boundary and the clock ports). They are pinned by
    // the exact CORE_PURITY_BASELINE ratchet; this test pins the per-file and
    // per-token counts so a removed site or a newly introduced impurity forces
    // an explicit baseline update.
    //
    // The standalone `thinkseek/spawn-gate` repository ships spawn-check
    // WITHOUT the downstream `spawn-core` tree, so the eight sites are
    // reproduced as minimal sources with exactly the pinned token counts,
    // written into a throwaway ON-DISK verified Spawn workspace (root
    // `[workspace].members` naming both crates plus both member manifests with
    // the exact package names). This exercises the real workspace-attestation
    // and runtime-capped ratchet path — not a loose in-memory suffix match —
    // while staying 100% host-independent.
    let ws = R5TempDir::new("r4p25-core-baseline");
    ws.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\", \"crates/spawn-check\"]\n",
    );
    ws.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    ws.write(
        "crates/spawn-check/Cargo.toml",
        "[package]\nname = \"spawn-check\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );

    // (repo-relative file under crates/spawn-core/src, rendered forbidden token,
    // exact raw diagnostic count at the R4 head f4278e8f, minimal source
    // containing exactly that many pinned sites and no other impurity)
    let pinned: &[(&str, &str, usize, &str)] = &[
        (
            "bridge/config.rs",
            "std::net",
            2,
            "pub fn bind_a() { let _ = std::net::TcpListener::bind(\"127.0.0.1:0\"); }\n\
             pub fn bind_b() { let _ = std::net::UdpSocket::bind(\"127.0.0.1:0\"); }\n",
        ),
        (
            "bridge/killing.rs",
            "Instant::now",
            2,
            "pub fn kill_a() { let _ = std::time::Instant::now(); }\n\
             pub fn kill_b() { let _ = std::time::Instant::now(); }\n",
        ),
        (
            "bridge/state.rs",
            "Instant::now",
            2,
            "pub fn state_a() { let _ = std::time::Instant::now(); }\n\
             pub fn state_b() { let _ = std::time::Instant::now(); }\n",
        ),
        (
            "observe/observer.rs",
            "Instant::now",
            1,
            "pub fn observe_tick() { let _ = std::time::Instant::now(); }\n",
        ),
        (
            "time.rs",
            "SystemTime::now",
            1,
            "pub fn wall_clock() { let _ = std::time::SystemTime::now(); }\n",
        ),
    ];
    assert_eq!(CORE_PURITY_BASELINE.len(), pinned.len());

    let mut total_raw = 0usize;
    let mut total_suppressed = 0usize;
    for (rel, token, expected, source) in pinned {
        let path = ws.write(&format!("crates/spawn-core/src/{rel}"), source);
        let path_str = path.to_string_lossy().replace('\\', "/");

        let raw = audit_core_purity(&path_str, source);
        let matching: Vec<&spawn_check::Diagnostic> = raw
            .iter()
            .filter(|diag| {
                diag.kind == CheckKind::ImpureCoreIo && diag.message.contains(&format!("`{token}`"))
            })
            .collect();
        assert_eq!(
            matching.len(),
            *expected,
            "{rel}: expected {expected} pinned `{token}` findings, got raw={raw:?}"
        );
        assert!(
            raw.iter().all(|diag| diag.kind == CheckKind::ImpureCoreIo),
            "{rel}: unexpected non-purity diagnostics: {raw:?}"
        );

        let (live, suppressed) = audit_core_purity_ratcheted(&path_str, source);
        assert!(
            live.is_empty(),
            "{rel}: baseline must suppress every pinned site: {live:?}"
        );
        assert_eq!(suppressed, *expected, "{rel}: suppressed count mismatch");
        for diag in &raw {
            assert!(
                spawn_check::is_accepted_core_boundary_diagnostic(&path_str, diag),
                "{rel}: raw diagnostic not covered by the baseline: {diag:?}"
            );
        }
        total_raw += raw.len();
        total_suppressed += suppressed;
    }
    assert_eq!(
        total_raw, 8,
        "the pinned synthetic spawn-core boundary tree has exactly 8 sites"
    );
    assert_eq!(total_suppressed, 8);

    // Ratchet tightness (1): a NEW forbidden kind inside a baselined file is
    // not suppressed — the baseline keys on path suffix AND exact token.
    let (live, suppressed) = audit_core_purity_ratcheted(
        "crates/spawn-core/src/bridge/config.rs",
        "fn f() { let _ = std::fs::read_to_string(\"x\"); }",
    );
    assert_eq!(suppressed, 0);
    assert_eq!(live.len(), 1);
    assert!(
        live[0].message.contains("`std::fs`"),
        "new kind in baselined file must stay live: {:?}",
        live[0].message
    );

    // Ratchet tightness (2): a new impurity in an unbaselined spawn-core file
    // stays live and fails the command.
    let (live, suppressed) = audit_core_purity_ratcheted(
        "crates/spawn-core/src/bridge/new_adapter.rs",
        "fn f() { let _ = std::time::Instant::now(); }",
    );
    assert_eq!(suppressed, 0);
    assert_eq!(live.len(), 1);
    assert!(live[0].message.contains("`Instant::now`"));

    // Ratchet tightness (3): scratch/CLI paths outside the repository never
    // match the baseline, so the item-14 probes still exit 1.
    let (live, suppressed) = audit_core_purity_ratcheted(
        "/tmp/r4-p2-5-scratch/tests.rs",
        "fn f() { let _ = std::process::exit(0); }",
    );
    assert_eq!(suppressed, 0);
    assert_eq!(live.len(), 1);
    assert!(live[0].message.contains("`std::process`"));
}

// ===========================================================================
// Codex High R5 regression tests (PR #409 / issue #385): close all 17 R5
// findings with positive AND negative coverage.
//
// P1-1/P1-2 (trusted git resolution / controller binary validation) and
// P2-2/P2-3/P2-4 (cfg(test) subtree exclusion, strict symlink-fail-closed
// walker) are covered by the `r5_main_tests` unit module in src/main.rs and
// by scripts/move-check-test.py / move-check-wrapper-test.py plus the
// check-static-ast.sh probes. The block below pins the analyzer semantics:
// P1-3 target roots/autodiscovery, P1-4 explicit-loaded parent resolution,
// P1-5 cumulative cfg subsetting, P1-7 dual routes, P1-8 retained-rank
// containment, P1-9 nested include scanning, P2-1 capped baseline ratchet
// and CLI exit codes, P2-5 reachability-scoped ambiguity, P2-6 block-scope
// alias shadowing, P2-7 closure/async dataflow, and P2-8 nested-paren
// tautology stripping.
// ===========================================================================

use std::sync::atomic::{AtomicU64, Ordering};

static R5_INT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Minimal std-only temporary tree for on-disk R5 ratchet/CLI tests. Every
/// instance removes its directory on drop; no `tempfile` dependency is used.
struct R5TempDir {
    path: std::path::PathBuf,
}

impl R5TempDir {
    fn new(label: &str) -> Self {
        let seq = R5_INT_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("pr409-r6-int-{label}-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create r5 temp dir");
        Self { path }
    }

    fn write(&self, rel: &str, content: &str) -> std::path::PathBuf {
        let target = self.path.join(rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).expect("create r5 fixture parent");
        }
        std::fs::write(&target, content).expect("write r5 fixture file");
        target
    }
}

impl Drop for R5TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Run the context-aware pure-move verifier with a `&[&str]` head-tree list
/// and no explicit target roots (standard-layout fallback).
fn r5_ctx(
    source: &str,
    base: &str,
    head: &str,
    added: &[(&str, &str)],
    tree: &[&str],
) -> spawn_check::MoveCheckReport {
    let tree_paths: Vec<String> = tree.iter().map(std::string::ToString::to_string).collect();
    verify_pure_move_with_context(source, base, head, added, Some(&tree_paths), None)
}

/// Wrap a body fragment in a minimal `#[test] fn r5_case` and run the
/// test-quality audit over it.
fn r5_test_diags(body: &str) -> Vec<spawn_check::Diagnostic> {
    let source = format!("#[test]\nfn r5_case() {{\n    {body}\n}}\n");
    audit_rust_tests("crates/spawn-check/tests/r5_dataflow.rs", &source)
}

/// Filter audit diagnostics down to `NoAssertions` findings.
fn r5_no_assertions(diags: &[spawn_check::Diagnostic]) -> Vec<&spawn_check::Diagnostic> {
    diags
        .iter()
        .filter(|d| d.kind == CheckKind::NoAssertions)
        .collect()
}

#[test]
fn r5_p1_3_standard_root_matcher_covers_member_kind_layouts() {
    use spawn_check::move_check::is_standard_cargo_target_root as is_root;

    let roots = [
        "lib.rs",
        "main.rs",
        "src/lib.rs",
        "src/main.rs",
        "src/bin/tool.rs",
        "src/bin/tool/main.rs",
        "crates/demo/src/lib.rs",
        "crates/demo/src/main.rs",
        "crates/demo/src/bin/tool.rs",
        "crates/demo/src/bin/tool/main.rs",
        "crates/demo/tests/it.rs",
        "crates/demo/tests/it/main.rs",
        "crates/demo/examples/e.rs",
        "crates/demo/benches/b.rs",
        "tests/it.rs",
        "tests/it/main.rs",
        "examples/e.rs",
        "benches/b.rs",
    ];
    for path in roots {
        assert!(is_root(path), "expected standard cargo target root: {path}");
    }

    let non_roots = [
        "crates/demo/src/sub/main.rs",
        "crates/demo/tests/it/helper.rs",
        "crates/demo/src/foo.rs",
        "tests/foo/bar.rs",
        "crates/demo/other.rs",
        "crates/demo/src/bin/tool/helper.rs",
        "src/extra/main.rs",
        "tests",
    ];
    for path in non_roots {
        assert!(
            !is_root(path),
            "expected ordinary module path, not a cargo target root: {path}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn r5_p1_3_autodiscovery_switches_and_explicit_targets() {
    let root_manifest = r#"[package]
name = "root"
autobins = false
autotests = false
autoexamples = false
autobenches = false

[[bin]]
name = "cli"
path = "tools/cli.rs"

[[test]]
name = "it_custom"
path = "tests/it_custom.rs"
"#;
    let demo_manifest = "[package]\nname = \"demo\"\n";
    let tree: Vec<String> = [
        "Cargo.toml",
        "src/lib.rs",
        "src/main.rs",
        "src/bin/auto.rs",
        "src/bin/auto/main.rs",
        "tests/auto.rs",
        "tests/it_custom.rs",
        "examples/auto.rs",
        "benches/auto.rs",
        "tools/cli.rs",
        "tools/helper.rs",
        "crates/demo/Cargo.toml",
        "crates/demo/src/lib.rs",
        "crates/demo/src/main.rs",
        "crates/demo/src/bin/tool/main.rs",
        "crates/demo/tests/t.rs",
        "crates/demo/examples/e.rs",
        "crates/demo/benches/b.rs",
        "crates/demo/src/sub/main.rs",
    ]
    .iter()
    .map(std::string::ToString::to_string)
    .collect();

    let roots = extract_cargo_target_roots(
        &[
            ("Cargo.toml", root_manifest),
            ("crates/demo/Cargo.toml", demo_manifest),
        ],
        &tree,
    );

    for expected in [
        "src/lib.rs",
        "tools/cli.rs",
        "tests/it_custom.rs",
        "crates/demo/src/lib.rs",
        "crates/demo/src/main.rs",
        "crates/demo/src/bin/tool/main.rs",
        "crates/demo/tests/t.rs",
        "crates/demo/examples/e.rs",
        "crates/demo/benches/b.rs",
    ] {
        assert!(
            roots.contains(expected),
            "root missing {expected}: {roots:?}"
        );
    }
    for excluded in [
        "src/main.rs",
        "src/bin/auto.rs",
        "src/bin/auto/main.rs",
        "tests/auto.rs",
        "examples/auto.rs",
        "benches/auto.rs",
        "tools/helper.rs",
        "crates/demo/src/sub/main.rs",
    ] {
        assert!(
            !roots.contains(excluded),
            "suppressed/non-root path must not be a target root: {excluded}: {roots:?}"
        );
    }

    // A disabled default `src/main.rs` is not a roots member, so pathless
    // children use the stem directory (`src/main/helper.rs`); the None-roots
    // standard fallback still treats `src/main.rs` as a crate root.
    let rooted = resolve_mod_candidates_with_roots("src/main.rs", "helper", None, Some(&roots))
        .expect("rooted candidates");
    assert_eq!(
        rooted,
        vec![
            "src/main/helper.rs".to_string(),
            "src/main/helper/mod.rs".to_string(),
        ]
    );
    assert_eq!(module_directory_with_roots("src/main.rs", None), "src");
    let standard = resolve_mod_candidates_with_roots("src/main.rs", "helper", None, None)
        .expect("standard candidates");
    assert_eq!(
        standard,
        vec!["src/helper.rs".to_string(), "src/helper/mod.rs".to_string()]
    );

    // An explicit `[[bin]] path` stays a roots member even with
    // `autobins = false`, so its pathless children resolve against the bin's
    // parent directory.
    let cli = resolve_mod_candidates_with_roots("tools/cli.rs", "helper", None, Some(&roots))
        .expect("cli candidates");
    assert_eq!(
        cli,
        vec![
            "tools/helper.rs".to_string(),
            "tools/helper/mod.rs".to_string()
        ]
    );
}

#[test]
fn r5_p1_4_explicit_loaded_child_uses_parent_dir() {
    use spawn_check::move_check::resolve_mod_candidates_explicit_loaded as explicit_loaded;

    let declaring = "crates/demo/src/r5/custom.rs";

    // R5 P1-4: a pathless child of an explicitly-loaded non-`mod.rs` file
    // resolves against that file's PARENT (rustc-verified semantics).
    let forced = explicit_loaded(declaring, "child", None, None).expect("forced candidates");
    assert_eq!(
        forced,
        vec![
            "crates/demo/src/r5/child.rs".to_string(),
            "crates/demo/src/r5/child/mod.rs".to_string(),
        ]
    );

    // Ordinary (non-explicit-loaded) resolution keeps the stem directory.
    let stem =
        resolve_mod_candidates_with_roots(declaring, "child", None, None).expect("stem candidates");
    assert_eq!(
        stem,
        vec![
            "crates/demo/src/r5/custom/child.rs".to_string(),
            "crates/demo/src/r5/custom/child/mod.rs".to_string(),
        ]
    );

    // An explicit child `#[path]` joins against the declaring file's parent
    // under both resolution modes.
    let explicit_child = resolve_mod_candidates_with_roots(declaring, "child", Some("p.rs"), None)
        .expect("explicit child candidates");
    assert_eq!(explicit_child, vec!["crates/demo/src/r5/p.rs".to_string()]);
    let explicit_child_forced =
        explicit_loaded(declaring, "child", Some("p.rs"), None).expect("forced explicit");
    assert_eq!(
        explicit_child_forced,
        vec!["crates/demo/src/r5/p.rs".to_string()]
    );

    // A `mod.rs` declaring file already sits in its module directory.
    let mod_rs = explicit_loaded("crates/demo/src/r5/mod.rs", "child", None, None).expect("mod.rs");
    assert_eq!(
        mod_rs,
        vec![
            "crates/demo/src/r5/child.rs".to_string(),
            "crates/demo/src/r5/child/mod.rs".to_string(),
        ]
    );
}

#[test]
fn r5_p1_5_cfg_subset_route_matrix() {
    // (item cfg attr on the moved fn, head edge cfg attr, expected report ok)
    let cases: &[(&str, &str, bool)] = &[
        ("", "", true),
        ("#[cfg(unix)]", "", true),
        ("#[cfg(unix)]", "#[cfg(unix)]", true),
        ("#[cfg(unix)]", "#[cfg(windows)]", false),
        ("#[cfg(unix)]", "#[cfg(all(unix, feature = \"x\"))]", false),
        (
            "#[cfg(all(unix, feature = \"x\"))]",
            "#[cfg(all(unix, feature = \"x\"))]",
            true,
        ),
    ];

    for (item_attr, edge_attr, expected_ok) in cases {
        let item_src = format!("{item_attr}\nfn r5_cfg_item() -> u32 {{ 1 }}\n");
        let head = format!("{edge_attr}\nmod r5cfg;\n");
        let added = [("crates/demo/src/r5cfg.rs", item_src.as_str())];
        let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r5cfg.rs"];
        let report = r5_ctx("crates/demo/src/lib.rs", &item_src, &head, &added, &tree);
        assert_eq!(
            report.ok, *expected_ok,
            "item_attr={item_attr:?} edge_attr={edge_attr:?} report={report:?}"
        );
        if *expected_ok {
            assert_eq!(
                report.moved_items, 1,
                "cfg-matched move must count one item: {report:?}"
            );
        } else {
            assert!(
                r4_has_message(&report, "no live module route"),
                "expected cfg subset violation for {item_attr:?} / {edge_attr:?}: {report:?}"
            );
        }
    }
}

#[test]
fn r5_p1_5_nested_inline_cfg_stack_accumulates() {
    // The nested inline wrapper is a VERBATIM-KEPT head item (the same token
    // vector appears in base and head), exactly as in a pure move that
    // relocates the leaf item into the file named by the stack's child
    // `mod r5cfg;`. The route to `crates/demo/src/r5outer/r5cfg.rs`
    // accumulates the outer block atom `unix` and the inner edge atom
    // `feature = "x"` -> cumulative set {unix, feature = "x"}.
    let wrapper = "#[cfg(unix)]\nmod r5outer {\n    #[cfg(feature = \"x\")]\n    mod r5cfg;\n}\n";
    let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r5outer/r5cfg.rs"];

    // Positive: the moved item itself requires the full accumulated set
    // (`all(unix, feature = "x")` splits to the same atoms), so the route is
    // a subset of the item cfg set and the move is accepted.
    let item_src = "#[cfg(all(unix, feature = \"x\"))]\nfn r5_cfg_nested() -> u32 { 1 }\n";
    let base = format!("{item_src}\n{wrapper}");
    let added = [("crates/demo/src/r5outer/r5cfg.rs", item_src)];
    let ok_report = r5_ctx("crates/demo/src/lib.rs", &base, wrapper, &added, &tree);
    assert!(
        ok_report.ok,
        "cumulative route atoms must be a subset of the item set: {ok_report:?}"
    );
    assert_eq!(ok_report.moved_items, 1);

    // Negative: same accumulated route, but the moved item only requires
    // `unix`; the route's extra `feature = "x"` atom is not a subset of the
    // item set -> R5 P1-5 cfg compatibility violation.
    let weak_item = "#[cfg(unix)]\nfn r5_cfg_nested() -> u32 { 1 }\n";
    let weak_base = format!("{weak_item}\n{wrapper}");
    let bad_added = [("crates/demo/src/r5outer/r5cfg.rs", weak_item)];
    let bad = r5_ctx(
        "crates/demo/src/lib.rs",
        &weak_base,
        wrapper,
        &bad_added,
        &tree,
    );
    assert!(
        !bad.ok,
        "over-constrained cumulative route must fail: {bad:?}"
    );
    assert!(
        r4_has_message(&bad, "no live module route"),
        "expected cumulative cfg subset violation: {bad:?}"
    );
    assert!(
        bad.violations
            .iter()
            .any(|v| v.message.contains("observed route cfg sets")
                && v.message.contains("feature = ")),
        "the observed cumulative route set must name the extra feature atom: {bad:?}"
    );
}

#[test]
fn r5_p1_7_dual_distinct_routes_same_added_file_fails() {
    let item = "fn r5_dual_item() -> u32 { 9 }\n";
    let dual_head = "mod r5dual;\n\n#[path = \"r5dual.rs\"]\nmod r5dual_alias;\n";
    let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r5dual.rs"];
    let added = [("crates/demo/src/r5dual.rs", item)];

    let report = r5_ctx("crates/demo/src/lib.rs", item, dual_head, &added, &tree);
    assert!(
        !report.ok,
        "two routes to one added file must fail: {report:?}"
    );
    let dual = report
        .violations
        .iter()
        .find(|v| v.message.contains("distinct mod declaration routes"))
        .expect("P1-7 dual-route violation");
    assert!(dual.message.contains("2 distinct mod declaration routes"));
    assert!(dual.message.contains("`mod r5dual`"), "{}", dual.message);
    assert!(
        dual.message
            .contains("`mod r5dual_alias #[path = \"r5dual.rs\"]`"),
        "{}",
        dual.message
    );
    assert!(
        dual.message
            .contains("declared in `crates/demo/src/lib.rs`"),
        "{}",
        dual.message
    );

    // Control: a single pathless route is the legitimate pure-move wiring.
    let single_head = "mod r5dual;\n";
    let control = r5_ctx("crates/demo/src/lib.rs", item, single_head, &added, &tree);
    assert!(control.ok, "single route must pass: {control:?}");
    assert_eq!(control.moved_items, 1);
}

#[test]
#[allow(clippy::too_many_lines)]
fn r5_p1_8_co_moved_group_retained_rank_containment() {
    let base = r"macro_rules! keep_rule {
    () => { 0 };
}

macro_rules! moved_rule {
    () => { 1 };
}

fn first() -> u32 {
    1
}

macro_rules! moved_rule2 {
    () => { 2 };
}

fn second() -> u32 {
    2
}
";
    let ordered_target = r"macro_rules! moved_rule {
    () => { 1 };
}

fn first() -> u32 {
    1
}

macro_rules! moved_rule2 {
    () => { 2 };
}

fn second() -> u32 {
    2
}
";
    let tree: Vec<String> = vec![
        "crates/demo/src/lib.rs".to_string(),
        "crates/demo/src/moved.rs".to_string(),
    ];
    let added = [("crates/demo/src/moved.rs", ordered_target)];

    // Crossed head: `mod moved;` precedes the retained `keep_rule`, so the
    // head root rank is 0 while every moved pair counts one retained macro
    // before it (retained rank 1).
    let crossed_head = "mod moved;\n\nmacro_rules! keep_rule {\n    () => { 0 };\n}\n";
    let crossed = verify_pure_move_with_context(
        "crates/demo/src/lib.rs",
        base,
        crossed_head,
        &added,
        Some(&tree),
        None,
    );
    assert!(
        !crossed.ok,
        "crossed retained-rank placement must fail: {crossed:?}"
    );
    let rank_violations: Vec<_> = crossed
        .violations
        .iter()
        .filter(|v| v.message.contains("co-moved group containing"))
        .collect();
    assert_eq!(
        rank_violations.len(),
        4,
        "one retained-rank containment violation per moved pair: {crossed:?}"
    );
    let joined = rank_violations
        .iter()
        .map(|v| v.message.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("root rank(s) [0]"), "{joined}");
    assert!(joined.contains("retained rank 1"), "{joined}");
    for label in [
        "`macro moved_rule`",
        "`macro moved_rule2`",
        "`fn first`",
        "`fn second`",
    ] {
        assert!(
            joined.contains(label),
            "missing moved label {label}: {joined}"
        );
    }
    assert!(
        !crossed
            .violations
            .iter()
            .any(|v| v.message.contains("co-moved group preserves delta")),
        "the ordered target keeps a constant delta -1, so the delta gate stays quiet: {crossed:?}"
    );

    // Ordered head: the retained keep_rule precedes `mod moved;` -> root rank 1
    // contains every pair's retained rank 1 and the R5 containment gate passes.
    let ordered_head = r"macro_rules! keep_rule {
    () => { 0 };
}

mod moved;
";
    let ordered = verify_pure_move_with_context(
        "crates/demo/src/lib.rs",
        base,
        ordered_head,
        &added,
        Some(&tree),
        None,
    );
    assert!(
        ordered.ok,
        "ordered retained-rank placement must pass: {ordered:?}"
    );
    assert_eq!(ordered.moved_items, 4);
    assert!(
        !ordered
            .violations
            .iter()
            .any(|v| v.message.contains("co-moved group containing")),
        "no containment violations when head rank contains retained rank: {ordered:?}"
    );
}

#[test]
fn r5_p1_9_nested_include_scanner_catches_opaque_macro_args() {
    let cases: &[(&str, &str)] = &[
        ("wrapper!(include_bytes!(\"policy.bin\"));", "include_bytes"),
        (
            "cfg_if! { if #[cfg(unix)] { include_str!(\"a.txt\"); } }",
            "include_str",
        ),
        ("outer!(inner!(include!(\"p.inc\")));", "include"),
        (
            "wrapper!(crate::include_bytes!(\"p.bin\"));",
            "include_bytes",
        ),
    ];

    for (body, family) in cases {
        let item_src = format!("fn r5_inc_case() {{ {body} }}\n");
        let head = "#[path = \"r5inc/load.rs\"]\nmod r5inc_load;\n";
        let added = [("crates/demo/src/r5inc/load.rs", item_src.as_str())];
        let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r5inc/load.rs"];
        let report = r5_ctx("crates/demo/src/lib.rs", &item_src, head, &added, &tree);
        assert!(
            !report.ok,
            "nested include move must fail for {body}: {report:?}"
        );
        let inc = report
            .violations
            .iter()
            .find(|v| v.message.contains("source-relative"))
            .unwrap_or_else(|| panic!("expected include-shift violation for {body}: {report:?}"));
        assert!(
            inc.message.contains(&format!("`{family}!`")),
            "{}",
            inc.message
        );
        assert!(
            inc.message
                .contains("`crates/demo/src` -> `crates/demo/src/r5inc`"),
            "{}",
            inc.message
        );
    }

    // Same-parent control: the target stays in `crates/demo/src`, so the
    // source-relative include parent directory does not shift.
    let same_item = "fn r5_inc_same() { wrapper!(include_bytes!(\"policy.bin\")); }\n";
    let same_head = "#[path = \"r5inc_load.rs\"]\nmod r5inc_load;\n";
    let same_added = [("crates/demo/src/r5inc_load.rs", same_item)];
    let same_tree = ["crates/demo/src/lib.rs", "crates/demo/src/r5inc_load.rs"];
    let same = r5_ctx(
        "crates/demo/src/lib.rs",
        same_item,
        same_head,
        &same_added,
        &same_tree,
    );
    assert!(same.ok, "same-parent include move must pass: {same:?}");
    assert!(
        !same
            .violations
            .iter()
            .any(|v| v.message.contains("source-relative")),
        "no include shift when parent directories match: {same:?}"
    );

    // False-positive control: a `macro_rules! include { ... }` DEFINITION has
    // the family name as a rule identifier followed by a body group with no
    // `!`; the scanner must not treat it as an include invocation.
    let rule_src = "macro_rules! include {\n    () => { 1 };\n}\n";
    let rule_head = "#[path = \"r5inc/rule.rs\"]\nmod r5inc_rule;\n";
    let rule_added = [("crates/demo/src/r5inc/rule.rs", rule_src)];
    let rule_tree = ["crates/demo/src/lib.rs", "crates/demo/src/r5inc/rule.rs"];
    let rule_report = r5_ctx(
        "crates/demo/src/lib.rs",
        rule_src,
        rule_head,
        &rule_added,
        &rule_tree,
    );
    assert!(
        rule_report.ok,
        "macro_rules! include definition must not be scanned as an include call: {rule_report:?}"
    );
}

#[test]
fn r5_p2_1_baseline_caps_and_verified_workspace_on_disk() {
    let ws = R5TempDir::new("caps");
    ws.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\", \"crates/spawn-check\"]\n",
    );
    ws.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\nversion = \"0.1.0\"\n",
    );
    // Codex High R6 P2-3: the strict workspace attestation also requires the
    // spawn-check member manifest with the exact package name.
    ws.write(
        "crates/spawn-check/Cargo.toml",
        "[package]\nname = \"spawn-check\"\nversion = \"0.1.0\"\n",
    );
    let net = spawn_check::CoreBoundaryToken::StdNet.as_str();

    // time.rs pins one SystemTime site (cap 1); the second site stays live.
    let time_path = ws.write(
        "crates/spawn-core/src/time.rs",
        "fn t_a() { let _ = std::time::SystemTime::now(); }\n\
         fn t_b() { let _ = std::time::SystemTime::now(); }\n",
    );
    let time_src = std::fs::read_to_string(&time_path).expect("read time fixture");
    let (live, suppressed) =
        audit_core_purity_ratcheted(&time_path.to_string_lossy().replace('\\', "/"), &time_src);
    assert_eq!(suppressed, 1, "one SystemTime site suppressed: {live:?}");
    assert_eq!(
        live.len(),
        1,
        "the excess SystemTime site stays live: {live:?}"
    );
    assert!(
        live[0].message.contains("SystemTime::now"),
        "{:?}",
        live[0].message
    );

    // bridge/config.rs pins two exact `std::net` sites; three sites -> one live.
    let config_src = format!(
        "fn c0() {{ let _ = {net}::TcpListener::bind(\"127.0.0.1:0\"); }}\n\
         fn c1() {{ let _ = {net}::TcpListener::bind(\"127.0.0.1:0\"); }}\n\
         fn c2() {{ let _ = {net}::TcpListener::bind(\"127.0.0.1:0\"); }}\n"
    );
    let config_path = ws.write("crates/spawn-core/src/bridge/config.rs", &config_src);
    let config_on_disk = std::fs::read_to_string(&config_path).expect("read config fixture");
    let (live, suppressed) = audit_core_purity_ratcheted(
        &config_path.to_string_lossy().replace('\\', "/"),
        &config_on_disk,
    );
    assert_eq!(suppressed, 2, "two net sites suppressed: {live:?}");
    assert_eq!(live.len(), 1, "the excess net site stays live: {live:?}");
    let needle = format!("`{net}`");
    assert!(live[0].message.contains(&needle), "{:?}", live[0].message);

    // observe/observer.rs pins one Instant site exactly -> all suppressed.
    let obs_path = ws.write(
        "crates/spawn-core/src/observe/observer.rs",
        "fn o() { let _ = std::time::Instant::now(); }\n",
    );
    let obs_src = std::fs::read_to_string(&obs_path).expect("read observer fixture");
    let (live, suppressed) =
        audit_core_purity_ratcheted(&obs_path.to_string_lossy().replace('\\', "/"), &obs_src);
    assert_eq!(suppressed, 1);
    assert!(
        live.is_empty(),
        "the single pinned observer site is suppressed: {live:?}"
    );
}

#[test]
fn r5_p2_1_unverified_and_suffix_collision_trees_never_ratchet() {
    // A workspace-like tree whose members omit spawn-check is not the attested
    // Spawn workspace -> the baseline never applies.
    let fake = R5TempDir::new("fakews");
    fake.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\"]\n",
    );
    fake.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\n",
    );
    let time = fake.write(
        "crates/spawn-core/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let src = std::fs::read_to_string(&time).expect("read fake time");
    let (live, suppressed) =
        audit_core_purity_ratcheted(&time.to_string_lossy().replace('\\', "/"), &src);
    assert_eq!(suppressed, 0);
    assert_eq!(live.len(), 1);

    // A bare source tree with no manifests fails closed.
    let bare = R5TempDir::new("bare");
    let bare_time = bare.write(
        "crates/spawn-core/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let bare_src = std::fs::read_to_string(&bare_time).expect("read bare time");
    let (live, suppressed) =
        audit_core_purity_ratcheted(&bare_time.to_string_lossy().replace('\\', "/"), &bare_src);
    assert_eq!(suppressed, 0);
    assert_eq!(live.len(), 1);

    // A verified workspace, but the file shares the `time.rs` suffix under
    // crates/spawn-check rather than the pinned crates/spawn-core path ->
    // exact path matching refuses the baseline.
    let collide = R5TempDir::new("collide");
    collide.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\", \"crates/spawn-check\"]\n",
    );
    collide.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\n",
    );
    collide.write(
        "crates/spawn-check/Cargo.toml",
        "[package]\nname = \"spawn-check\"\n",
    );
    let wrong = collide.write(
        "crates/spawn-check/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let wrong_src = std::fs::read_to_string(&wrong).expect("read collision time");
    let (live, suppressed) =
        audit_core_purity_ratcheted(&wrong.to_string_lossy().replace('\\', "/"), &wrong_src);
    assert_eq!(suppressed, 0);
    assert_eq!(live.len(), 1);
}

#[test]
#[allow(clippy::too_many_lines)]
fn r5_p2_1_audit_core_cli_exit_codes() {
    let bin = env!("CARGO_BIN_EXE_spawn-check");
    let ws = R5TempDir::new("cli-cap");
    ws.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\", \"crates/spawn-check\"]\n",
    );
    ws.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\n",
    );
    // Codex High R6 P2-3: strict attestation requires the spawn-check member
    // manifest; without it the cap-exact tree would no longer ratchet.
    ws.write(
        "crates/spawn-check/Cargo.toml",
        "[package]\nname = \"spawn-check\"\n",
    );
    let net = spawn_check::CoreBoundaryToken::StdNet.as_str();

    // Exactly the pinned cap counts across all five files (8 sites total).
    ws.write(
        "crates/spawn-core/src/bridge/config.rs",
        &format!(
            "fn c0() {{ let _ = {net}::TcpListener::bind(\"127.0.0.1:0\"); }}\n\
             fn c1() {{ let _ = {net}::TcpListener::bind(\"127.0.0.1:0\"); }}\n"
        ),
    );
    ws.write(
        "crates/spawn-core/src/bridge/killing.rs",
        "fn k0() { let _ = std::time::Instant::now(); }\n\
         fn k1() { let _ = std::time::Instant::now(); }\n",
    );
    ws.write(
        "crates/spawn-core/src/bridge/state.rs",
        "fn s0() { let _ = std::time::Instant::now(); }\n\
         fn s1() { let _ = std::time::Instant::now(); }\n",
    );
    ws.write(
        "crates/spawn-core/src/observe/observer.rs",
        "fn o() { let _ = std::time::Instant::now(); }\n",
    );
    let time_file = ws.write(
        "crates/spawn-core/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let src_dir = ws.path.join("crates/spawn-core/src");

    let ok = std::process::Command::new(bin)
        .arg("audit-core")
        .arg(&src_dir)
        .output()
        .expect("run spawn-check audit-core cap-exact");
    assert!(
        ok.status.success(),
        "cap-exact baseline tree must exit 0: stdout={} stderr={}",
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );
    let stderr = String::from_utf8_lossy(&ok.stderr);
    assert!(
        stderr.contains("8 pre-existing accepted core-boundary"),
        "baseline summary expected on stderr: {stderr}"
    );

    // One extra SystemTime site beyond the cap -> a live diagnostic -> rc1.
    std::fs::write(
        &time_file,
        "fn t0() { let _ = std::time::SystemTime::now(); }\n\
         fn t1() { let _ = std::time::SystemTime::now(); }\n",
    )
    .expect("rewrite time fixture over cap");
    let over = std::process::Command::new(bin)
        .arg("audit-core")
        .arg(&src_dir)
        .output()
        .expect("run spawn-check audit-core over cap");
    assert_eq!(
        over.status.code(),
        Some(1),
        "over-cap tree must exit 1: {}",
        String::from_utf8_lossy(&over.stderr)
    );

    // An unrelated tree with a bare impurity never attests the baseline -> rc1.
    let unrelated = R5TempDir::new("cli-unrelated");
    let u_time = unrelated.write(
        "crates/spawn-core/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let u_dir = u_time.parent().expect("time parent").to_path_buf();
    let raw = std::process::Command::new(bin)
        .arg("audit-core")
        .arg(&u_dir)
        .output()
        .expect("run audit-core on unrelated tree");
    assert_eq!(
        raw.status.code(),
        Some(1),
        "unverified tree must exit 1: {}",
        String::from_utf8_lossy(&raw.stderr)
    );

    // A symlinked ancestor of the audit root is rejected fail-closed -> rc2.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let link_root = R5TempDir::new("cli-symlink");
        let real = link_root.path.join("real");
        std::fs::create_dir_all(real.join("src")).expect("create real src");
        std::fs::write(real.join("src/time.rs"), "fn t() {}\n").expect("write real time");
        let link = link_root.path.join("link");
        symlink(&real, &link).expect("create symlink ancestor");
        let linked_src = link.join("src");
        let sym = std::process::Command::new(bin)
            .arg("audit-core")
            .arg(&linked_src)
            .output()
            .expect("run audit-core through symlink ancestor");
        assert_eq!(
            sym.status.code(),
            Some(2),
            "symlinked ancestor must exit 2: {}",
            String::from_utf8_lossy(&sym.stderr)
        );
    }
}

#[test]
fn r5_p2_5_ambiguity_scoped_to_reachable_files() {
    // An ADDED but unreachable file (`orphan.rs`) declares a pathless
    // `mod dup;` whose two candidate layouts both exist in the tree (and are
    // themselves added, so the activation gate exempts them). The orphan
    // subtree is not reachable from the head source, so the R5 ambiguity
    // scan must ignore it and the whole report stays clean.
    let moved = "fn r5_amb_live() -> u32 { 5 }\n";
    let head = "mod r5amb;\n";
    let added = [
        ("crates/demo/src/r5amb.rs", moved),
        ("crates/demo/src/orphan.rs", "mod dup;\n"),
        ("crates/demo/src/orphan/dup.rs", "\n"),
        ("crates/demo/src/orphan/dup/mod.rs", "\n"),
    ];
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r5amb.rs",
        "crates/demo/src/orphan.rs",
        "crates/demo/src/orphan/dup.rs",
        "crates/demo/src/orphan/dup/mod.rs",
    ];
    let report = r5_ctx("crates/demo/src/lib.rs", moved, head, &added, &tree);
    assert!(
        report.ok,
        "unreachable ambiguous orphan must be out of ambiguity scope: {report:?}"
    );
    assert!(
        !report
            .violations
            .iter()
            .any(|v| v.message.contains("ambiguous module layout")),
        "no ambiguity diagnostic for an unreachable subtree: {report:?}"
    );
}

#[test]
fn r5_p2_5_reachable_added_and_nested_inline_ambiguity() {
    // (a) A reachable added file loaded through an explicit #[path] is itself
    //     the declaring file for a pathless child; the R5 P1-4 parent rule
    //     makes the child's two layouts ambiguous.
    let parent_item = "fn r5_amb_parent() -> u32 { 3 }\n\nmod dup;\n";
    let head_a = "#[path = \"r5/r5custom.rs\"]\nmod r5custom;\n";
    let added_a = [
        ("crates/demo/src/r5/r5custom.rs", parent_item),
        ("crates/demo/src/r5/dup.rs", "\n"),
        ("crates/demo/src/r5/dup/mod.rs", "\n"),
    ];
    let tree_a = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r5/r5custom.rs",
        "crates/demo/src/r5/dup.rs",
        "crates/demo/src/r5/dup/mod.rs",
    ];
    let report_a = r5_ctx(
        "crates/demo/src/lib.rs",
        "fn r5_amb_parent() -> u32 { 3 }\n",
        head_a,
        &added_a,
        &tree_a,
    );
    assert!(
        !report_a.ok,
        "explicit-loaded parent ambiguity must fail: {report_a:?}"
    );
    let amb_a = report_a
        .violations
        .iter()
        .find(|v| v.message.contains("ambiguous module layout"))
        .expect("ambiguity violation for explicit-loaded child");
    assert!(
        amb_a
            .message
            .contains("`mod dup;` declared in `crates/demo/src/r5/r5custom.rs`"),
        "{}",
        amb_a.message
    );
    assert!(
        amb_a.message.contains("`crates/demo/src/r5/dup.rs`"),
        "{}",
        amb_a.message
    );
    assert!(
        amb_a.message.contains("`crates/demo/src/r5/dup/mod.rs`"),
        "{}",
        amb_a.message
    );

    // (b) A nested inline `mod inner { mod dup; }` in the head source uses the
    //     virtual declaring path `crates/demo/src/inner/mod.rs` for the child.
    let nested_item = "fn r5_nested_amb() -> u32 { 3 }\n";
    let head_b = "mod r5amb;\n\nmod inner {\n    mod dup;\n}\n";
    let added_b = [("crates/demo/src/r5amb.rs", nested_item)];
    let tree_b = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r5amb.rs",
        "crates/demo/src/inner/dup.rs",
        "crates/demo/src/inner/dup/mod.rs",
    ];
    let report_b = r5_ctx(
        "crates/demo/src/lib.rs",
        nested_item,
        head_b,
        &added_b,
        &tree_b,
    );
    assert!(
        !report_b.ok,
        "nested inline ambiguity must fail: {report_b:?}"
    );
    let amb_b = report_b
        .violations
        .iter()
        .find(|v| v.message.contains("ambiguous module layout"))
        .expect("ambiguity violation for nested inline child");
    assert!(
        amb_b
            .message
            .contains("`mod dup;` declared in `crates/demo/src/inner/mod.rs`"),
        "{}",
        amb_b.message
    );
    assert!(
        amb_b.message.contains("`crates/demo/src/inner/dup.rs`"),
        "{}",
        amb_b.message
    );
    assert!(
        amb_b.message.contains("`crates/demo/src/inner/dup/mod.rs`"),
        "{}",
        amb_b.message
    );
}

#[test]
fn r5_p2_6_block_local_alias_shadow_removes_stale_std_binding() {
    // (A) A block-local `mod fs` shadows the file-level `use std::fs;` alias
    //     for the whole function body. The only remaining diagnostic is the
    //     unavoidable import-site finding; the call must not be attributed to
    //     the host `std::fs` path.
    let shadow_mod = "use std::fs;\n\nfn r5_shadow_mod() {\n    mod fs {\n        pub fn read_to_string(_path: &str) -> std::io::Result<String> {\n            Ok(String::new())\n        }\n    }\n    let _ = fs::read_to_string(\"x\");\n}\n";
    let diags_a = audit_core_purity("crates/spawn-core/src/r5_shadow.rs", shadow_mod);
    let import_a: Vec<_> = diags_a
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock import"))
        .collect();
    let path_a: Vec<_> = diags_a
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock path"))
        .collect();
    assert_eq!(
        import_a.len(),
        1,
        "the file-level use is still reported: {diags_a:?}"
    );
    assert!(
        path_a.is_empty(),
        "block-local `mod fs` must shadow the stale std alias: {path_a:?}"
    );

    // (B) A nested block's `use crate::storage::fs;` removes the inherited
    //     std alias for that block only; after the block closes the outer
    //     `fs` resolves to `std::fs` again and is flagged at the outer line.
    let shadow_use = "use std::fs;\n\nfn r5_shadow_use() {\n    {\n        use crate::storage::fs;\n        let _ = fs::read_to_string(\"inner\");\n    }\n    let _ = fs::read_to_string(\"outer\");\n}\n";
    let diags_b = audit_core_purity("crates/spawn-core/src/r5_shadow_use.rs", shadow_use);
    let path_b: Vec<_> = diags_b
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock path"))
        .collect();
    assert_eq!(
        path_b.len(),
        1,
        "only the restored outer call flags: {diags_b:?}"
    );
    let outer_line = shadow_use
        .lines()
        .enumerate()
        .find(|(_, line)| line.contains("read_to_string(\"outer\")"))
        .map(|(idx, _)| idx + 1)
        .expect("outer call line");
    assert_eq!(path_b[0].line, outer_line, "{}", path_b[0].message);
    let inner_line = shadow_use
        .lines()
        .enumerate()
        .find(|(_, line)| line.contains("read_to_string(\"inner\")"))
        .map(|(idx, _)| idx + 1)
        .expect("inner call line");
    assert_ne!(path_b[0].line, inner_line);

    // (C) Control: without a shadow, the `use std::fs` import and the call
    //     path are both diagnosed and the call renders the canonical std path.
    let plain = "use std::fs;\n\nfn r5_plain_fs() {\n    let _ = fs::read_to_string(\"x\");\n}\n";
    let diags_c = audit_core_purity("crates/spawn-core/src/r5_plain.rs", plain);
    let path_c: Vec<_> = diags_c
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock path"))
        .collect();
    let import_c: Vec<_> = diags_c
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock import"))
        .collect();
    assert_eq!(import_c.len(), 1);
    assert_eq!(
        path_c.len(),
        1,
        "the unshadowed call must flag: {diags_c:?}"
    );
    assert!(
        path_c[0].message.contains("`std::fs`"),
        "alias rewrite must render the canonical std path: {}",
        path_c[0].message
    );
}

#[test]
fn r5_p2_7_async_closure_dataflow_credits_live_bodies() {
    // Positive shapes: the assertion inside a live async/closure body is
    // credited through the R5 dataflow traversal. The call operand
    // `r5_marker()` keeps every assert non-tautological.
    let positives = [
        "let fut = async { assert_eq!(r5_marker(), 1); };\n    fut.await;",
        "let f = || { assert_eq!(r5_marker(), 1); };\n    f();",
        "let f = || async { assert_eq!(r5_marker(), 1); };\n    f().await;",
        "(async || { assert_eq!(r5_marker(), 1); })().await;",
        "{ let f = || { assert_eq!(r5_marker(), 1); }; f(); }",
    ];
    for body in positives {
        let diags = r5_test_diags(body);
        let no_assert = r5_no_assertions(&diags);
        assert!(
            no_assert.is_empty(),
            "a live closure/async body must credit its assertion for {body:?}: {diags:?}"
        );
    }

    // Negative shapes: a stale closure binding removed by a later rebind, and
    // a closure that is merely aliased but never called, must not credit the
    // deferred body -> exactly one NoAssertions naming the wrapped test.
    let negatives = [
        "let f = || { assert_eq!(r5_marker(), 1); };\n    let f = 42;\n    f();",
        "let f = || { assert_eq!(r5_marker(), 1); };\n    let g = f;",
    ];
    for body in negatives {
        let diags = r5_test_diags(body);
        let no_assert = r5_no_assertions(&diags);
        assert_eq!(
            no_assert.len(),
            1,
            "uncalled/rebound closure must yield one NoAssertions for {body:?}: {diags:?}"
        );
        assert!(
            no_assert[0].message.contains("r5_case"),
            "diagnostic must name the wrapped test: {:?}",
            no_assert[0].message
        );
        assert!(
            !diags
                .iter()
                .any(|d| d.kind == CheckKind::TautologicalAssertion),
            "call-operand asserts are never tautological: {diags:?}"
        );
    }
}

#[test]
fn r5_p2_8_nested_paren_composites_are_tautological() {
    // R5 StripParens bottom-up unwrapping makes parenthesis-wrapped composite
    // literals compare structurally equal to their unwrapped spellings.
    let positives = [
        "assert_eq!((2, (3)), (2, 3));",
        "assert_eq!([(1), (2)], [1, 2]);",
        "assert_eq!([(1)], [1]);",
        "assert_eq!(((1)), (1));",
    ];
    for fragment in positives {
        let msgs = r3_taut_messages(fragment);
        assert!(
            !msgs.is_empty(),
            "nested-paren composite must be flagged tautological: {fragment}"
        );
    }

    // Unequal composites, arithmetic, variables and length mismatches stay
    // non-tautological and the assertion still counts as a real check.
    let negatives = [
        "assert_eq!([(1)], [2]);",
        "assert_eq!((1 + 1), 2);",
        "let x = 1; assert_eq!([(x)], [x]);",
        "assert_eq!([(1)], [1, 2]);",
    ];
    for fragment in negatives {
        let msgs = r3_taut_messages(fragment);
        assert!(
            msgs.is_empty(),
            "non-equal nested composites are not tautologies: {fragment}: {msgs:?}"
        );
        let diags = r5_test_diags(fragment);
        assert!(
            r5_no_assertions(&diags).is_empty(),
            "a non-tautological assert still counts: {fragment}: {diags:?}"
        );
    }
}

// ───────────────────────────────────────────────────────────────────────────
// Codex High R6 round (PR #409 / issue #385) regression tests.
// ───────────────────────────────────────────────────────────────────────────

#[test]
fn r6_p1_2_package_relative_root_matcher_grammar() {
    use spawn_check::move_check::is_package_relative_standard_target_root as pkg_root;

    // Every standard package-relative target spelling, including the exact
    // P1-2 shape `tests/check/main.rs` relative to a package directory whose
    // own path contains a `src` component.
    let roots = [
        "lib.rs",
        "main.rs",
        "src/lib.rs",
        "src/main.rs",
        "src/bin/tool.rs",
        "src/bin/tool/main.rs",
        "tests/it.rs",
        "tests/it/main.rs",
        "tests/check/main.rs",
        "examples/e.rs",
        "examples/tool/main.rs",
        "benches/b.rs",
        "benches/tool/main.rs",
    ];
    for rel in roots {
        assert!(
            pkg_root(rel),
            "expected package-relative target root: {rel}"
        );
    }

    // Non-root spellings: repo-global paths (the helper is always applied
    // after prefix stripping), ordinary module trees, look-alike names and
    // malformed component lists.
    let non_roots = [
        "src/member/tests/check/main.rs",
        "src/sub/main.rs",
        "src/tests/foo.rs",
        "tests/it/helper.rs",
        "src/bin/tool/helper.rs",
        "foo.rs",
        "tests",
        "src/bin",
        "",
        "tests//x.rs",
        "tests/x.txt",
        "src/bin/tool.txt",
        "tests/check/mod.rs",
    ];
    for rel in non_roots {
        assert!(
            !pkg_root(rel),
            "expected ordinary package-relative module path, not a target root: {rel}"
        );
    }
}

#[test]
fn r6_p1_2_extract_roots_for_package_dir_whose_prefix_contains_src() {
    // Exact R6 P1-2 planting: a workspace member whose manifest directory is
    // `src/member` (the package prefix itself contains a `src` component).
    // Its integration target `src/member/tests/check/main.rs` was rejected by
    // the repo-global matcher because an earlier `src` segment precedes the
    // `tests` kind directory.
    let manifests: [(&str, &str); 2] = [
        ("Cargo.toml", "[workspace]\nmembers = [\"src/member\"]\n"),
        (
            "src/member/Cargo.toml",
            "[package]\nname = \"member\"\nversion = \"0.1.0\"\n",
        ),
    ];
    let paths: Vec<String> = [
        "Cargo.toml",
        "src/member/Cargo.toml",
        "src/member/src/lib.rs",
        "src/member/src/main.rs",
        "src/member/tests/check/main.rs",
        "src/member/tests/check/helper.rs",
        "src/member/examples/demo.rs",
    ]
    .iter()
    .map(std::string::ToString::to_string)
    .collect();

    let roots = extract_cargo_target_roots(&manifests, &paths);
    assert!(
        roots.contains("src/member/tests/check/main.rs"),
        "P1-2 integration target must be discovered: {roots:?}"
    );
    assert!(
        roots.contains("src/member/src/lib.rs"),
        "package lib root must be discovered: {roots:?}"
    );
    assert!(
        roots.contains("src/member/src/main.rs"),
        "package bin root must be discovered: {roots:?}"
    );
    assert!(
        roots.contains("src/member/examples/demo.rs"),
        "package example root must be discovered: {roots:?}"
    );
    assert!(
        !roots.contains("src/member/tests/check/helper.rs"),
        "sibling helper is an ordinary module, not a target root: {roots:?}"
    );

    // The discovered root must make pathless child modules resolve against
    // the target directory `src/member/tests/check/` (Cargo semantics), not
    // the stem-directory spelling `src/member/tests/check/main/`.
    assert_eq!(
        module_directory_with_roots("src/member/tests/check/main.rs", Some(&roots)),
        "src/member/tests/check"
    );
    let candidates = resolve_mod_candidates_with_roots(
        "src/member/tests/check/main.rs",
        "helper",
        None,
        Some(&roots),
    )
    .expect("plain mod candidates resolve");
    assert!(
        candidates.contains(&"src/member/tests/check/helper.rs".to_string()),
        "child module must resolve beside the target root: {candidates:?}"
    );
    assert!(
        candidates.contains(&"src/member/tests/check/helper/mod.rs".to_string()),
        "dual-layout child candidate must be offered: {candidates:?}"
    );
}

#[test]
fn r6_p1_2_nested_src_prefix_honors_autotests_false() {
    // The package-relative scan must apply the owning package's auto
    // discovery switches: `autotests = false` suppresses the discovered
    // `tests/check/main.rs` root even though the spelling now classifies.
    let manifests: [(&str, &str); 1] = [(
        "src/member/Cargo.toml",
        "[package]\nname = \"member\"\nautotests = false\n",
    )];
    let paths: Vec<String> = vec!["src/member/tests/check/main.rs".to_string()];
    let roots = extract_cargo_target_roots(&manifests, &paths);
    assert!(
        !roots.contains("src/member/tests/check/main.rs"),
        "autotests=false must suppress the integration root: {roots:?}"
    );

    // With the switch defaulting to true the same tree yields the root.
    let manifests_on: [(&str, &str); 1] =
        [("src/member/Cargo.toml", "[package]\nname = \"member\"\n")];
    let roots_on = extract_cargo_target_roots(&manifests_on, &paths);
    assert!(
        roots_on.contains("src/member/tests/check/main.rs"),
        "default autotests must discover the root: {roots_on:?}"
    );
}

#[test]
fn r6_p1_2_global_matcher_still_rejects_in_crate_src_tests() {
    // The pinned repo-global matcher is unchanged: a `tests` segment inside a
    // real `src/` crate tree remains an ordinary module path. The new
    // package-relative scan only reclassifies paths after stripping the owning
    // manifest prefix, so this repo-global shape (with the member manifest at
    // `crates/demo/Cargo.toml`) stays a non-root.
    use spawn_check::move_check::is_standard_cargo_target_root as is_root;
    assert!(!is_root("crates/demo/src/tests/foo.rs"));

    let manifests: [(&str, &str); 1] = [("crates/demo/Cargo.toml", "[package]\nname = \"demo\"\n")];
    let paths: Vec<String> = vec!["crates/demo/src/tests/foo.rs".to_string()];
    let roots = extract_cargo_target_roots(&manifests, &paths);
    assert!(
        !roots.contains("crates/demo/src/tests/foo.rs"),
        "in-crate src/tests module must not become a target root: {roots:?}"
    );
}

#[test]
fn r6_p1_4_cfg_attr_nested_cfg_atom_blocks_contradictory_route() {
    // Codex High R6 P1-4: a head module edge carrying
    // `#[cfg_attr(unix, cfg(windows))]` composes two contradictory cfg
    // layers. The route atom must be the opaque canonical
    // `cfg_attr(unix,cfg(windows))`, which is NOT a subset of the moved
    // item's plain `{unix}` set -> hard cfg-route violation. Flattening the
    // cfg_attr predicate to `unix` would wrongly accept this move.
    let item_src = "#[cfg(unix)]\nfn r6_cfg_attr_item() -> u32 { 1 }\n";
    let head = "#[cfg_attr(unix, cfg(windows))]\nmod r6cfgattr;\n";
    let added = [("crates/demo/src/r6cfgattr.rs", item_src)];
    let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r6cfgattr.rs"];

    let report = r5_ctx("crates/demo/src/lib.rs", item_src, head, &added, &tree);
    assert!(
        !report.ok,
        "contradictory cfg_attr-nested-cfg route must fail: {report:?}"
    );
    let cfg_violation = report
        .violations
        .iter()
        .find(|v| v.message.contains("no live module route"))
        .unwrap_or_else(|| panic!("expected cfg route compatibility violation: {report:?}"));
    assert!(
        cfg_violation
            .message
            .contains("cfg_attr(unix,cfg(windows))"),
        "observed route sets must carry the opaque cfg_attr atom: {}",
        cfg_violation.message
    );
    assert!(
        cfg_violation.message.contains("\"unix\""),
        "the item cfg set {{unix}} must be named: {}",
        cfg_violation.message
    );

    // Control 1: the same cfg_attr applying an ORDINARY attribute
    // (`allow(...)`) contributes no cfg atom, so the cfg-subset check finds
    // the route compatible with the unconditional item (empty atom sets).
    // The separate activation gate still conservatively treats any
    // `#[cfg_attr]`-gated edge as conditional reachability (existing R4/R5
    // behavior), so the full report may still fail for that reason; the P1-4
    // assertion is that no cfg-subset violation naming an opaque atom is
    // emitted. The exact empty-atom behavior is pinned by the move_check unit
    // test `r6_p1_4_cfg_attr_ordinary_payloads_yield_no_atoms`.
    let ordinary_head = "#[cfg_attr(unix, allow(dead_code))]\nmod r6cfgattr_ok;\n";
    let ordinary_item = "fn r6_cfg_attr_ordinary() -> u32 { 1 }\n";
    let ordinary_added = [("crates/demo/src/r6cfgattr_ok.rs", ordinary_item)];
    let ordinary_tree = ["crates/demo/src/lib.rs", "crates/demo/src/r6cfgattr_ok.rs"];
    let ordinary_report = r5_ctx(
        "crates/demo/src/lib.rs",
        ordinary_item,
        ordinary_head,
        &ordinary_added,
        &ordinary_tree,
    );
    assert!(
        !ordinary_report
            .violations
            .iter()
            .any(|v| v.message.contains("carries cfg atom set")),
        "ordinary cfg_attr payload must not produce a cfg-subset violation: {ordinary_report:?}"
    );

    // Control 2: the plain direct-cfg matrix shape still behaves (matching
    // cfg sets accept; mismatched direct cfgs reject).
    let match_head = "#[cfg(unix)]\nmod r6cfgattr_match;\n";
    let match_added = [("crates/demo/src/r6cfgattr_match.rs", item_src)];
    let match_tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r6cfgattr_match.rs",
    ];
    let match_report = r5_ctx(
        "crates/demo/src/lib.rs",
        item_src,
        match_head,
        &match_added,
        &match_tree,
    );
    assert!(
        match_report.ok,
        "matching direct cfg sets must pass: {match_report:?}"
    );
}

#[test]
fn r6_p1_4_nested_cfg_attr_chain_records_atoms() {
    // A chain `#[cfg_attr(a, cfg_attr(b, cfg(c)))]` must yield the outer
    // composition atom and the inner cfg_attr atom; neither flattens to the
    // plain predicates. Driven through the verifier with the innermost target
    // layout and an item whose cfg set cannot contain the opaque atoms.
    let item_src = "fn r6_cfg_chain_item() -> u32 { 1 }\n";
    let head = "#[cfg_attr(unix, cfg_attr(feature = \"x\", cfg(windows)))]\nmod r6cfgchain;\n";
    let added = [("crates/demo/src/r6cfgchain.rs", item_src)];
    let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r6cfgchain.rs"];
    let report = r5_ctx("crates/demo/src/lib.rs", item_src, head, &added, &tree);
    assert!(
        !report.ok,
        "nested cfg_attr-cfg chain must fail: {report:?}"
    );
    let msg = report
        .violations
        .iter()
        .map(|v| v.message.as_str())
        .find(|m| m.contains("no live module route"))
        .expect("cfg route violation");
    // The violation renders the route-set debug structure, so string-valued
    // predicate atoms appear with Rust Debug escaping; match the stable
    // structural fragments instead of the escaped full atom. Exact atom
    // strings are asserted in the move_check unit tests.
    assert!(
        msg.contains("cfg_attr(unix,cfg_attr("),
        "outer nested composition atom expected: {msg}"
    );
    assert!(
        msg.contains("cfg_attr(feature ="),
        "inner cfg_attr predicate atom expected: {msg}"
    );
    assert!(
        msg.contains("cfg(windows)"),
        "nested cfg(windows) must be preserved: {msg}"
    );
}

#[test]
fn r6_p1_7_raw_ident_include_family_recognized() {
    // Codex High R6 P1-7: the raw-identifier spelling `r#include_str!`
    // renders the path segment as `r#include_str`; the family mapper strips
    // the `r#` prefix so the source-relative include shift gate fires.
    let item_src = "fn r6_raw_inc() { r#include_str!(\"data.txt\"); }\n";
    let head = "#[path = \"r6inc/load.rs\"]\nmod r6inc_load;\n";
    let added = [("crates/demo/src/r6inc/load.rs", item_src)];
    let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r6inc/load.rs"];
    let report = r5_ctx("crates/demo/src/lib.rs", item_src, head, &added, &tree);
    assert!(
        !report.ok,
        "raw-ident include move must be caught by the include gate: {report:?}"
    );
    let inc = report
        .violations
        .iter()
        .find(|v| v.message.contains("source-relative"))
        .unwrap_or_else(|| panic!("expected include-shift violation for raw ident: {report:?}"));
    assert!(
        inc.message.contains("`include_str!`"),
        "raw `r#include_str!` must map to the include_str family: {}",
        inc.message
    );
    assert!(
        inc.message
            .contains("`crates/demo/src` -> `crates/demo/src/r6inc`"),
        "{}",
        inc.message
    );
}

#[test]
fn r6_p2_7_async_closure_2024_chain_counts_inner_assertions() {
    // Codex High R6 P2-7: the Rust 2024 `async || { ... }` async closure was
    // not recognized as future-producing by the binding map. The chain
    // `let f = async || { ... }; let g = f(); g.await;` dropped the block,
    // so its assertions were never counted (false NoAssertions) and its
    // tautologies were missed.
    let body = r"
    let f = async || {
        assert_eq!(1 + 1, 2);
        assert!(true);
    };
    let g = f();
    g.await;
";
    let diags = r5_test_diags(body);
    assert!(
        r5_no_assertions(&diags).is_empty(),
        "assertions inside an awaited 2024 async closure must count as live checks: {diags:?}"
    );
    let taut: Vec<&spawn_check::Diagnostic> = diags
        .iter()
        .filter(|d| d.kind == CheckKind::TautologicalAssertion)
        .collect();
    assert!(
        taut.iter().any(|d| d.message.contains("assert!(true)")),
        "the tautological `assert!(true)` inside the async closure body must be \
         detected through `g.await`: {diags:?}"
    );
}

#[test]
fn r6_p2_7_async_closure_direct_awaited_call_and_deferred_control() {
    // Direct parenthesized invocation of an async closure with a block body,
    // awaited inline: `(async || { assert!(true); })().await`.
    let direct = r"
    (async || {
        assert!(true);
    })().await;
";
    let diags = r5_test_diags(direct);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::TautologicalAssertion),
        "direct awaited async-closure block must be audited: {diags:?}"
    );

    // A non-invoked / non-awaited async closure is merely a bound deferred
    // body: its assertions must NOT be credited to the enclosing test. This
    // pins the deferral semantics so the P2-7 fix cannot over-walk.
    let deferred = r"
    let f = async || {
        assert_eq!(1, 2);
    };
";
    let diags = r5_test_diags(deferred);
    assert!(
        !r5_no_assertions(&diags).is_empty(),
        "an un-invoked async closure body stays deferred and yields NoAssertions: {diags:?}"
    );

    // The expression-body spelling `async || assert!(true)` reached through an
    // awaited call is walked via the AsyncBodyRef::Expr arm.
    let expr_body = "(async || assert!(true))().await;";
    let msgs = r3_taut_messages(expr_body);
    assert!(
        !msgs.is_empty(),
        "expression-body async closure assertion must be audited on await: {msgs:?}"
    );

    // The legacy shape `let f = || async { ... }; let g = f(); g.await;`
    // keeps working after the refactor.
    let legacy = r"
    let f = || async {
        assert!(true);
    };
    let g = f();
    g.await;
";
    let diags = r5_test_diags(legacy);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == CheckKind::TautologicalAssertion),
        "legacy `|| async {{ ... }}` chain must still be audited: {diags:?}"
    );
}

#[test]
fn r6_p2_8_unary_wrapped_literal_operands_are_tautological() {
    // Codex High R6 P2-8: the determinism gate ran before StripParens and the
    // Unary arms did not peel wrappers around the inner literal, so
    // `assert_eq!([-(1)], [-1])` and `assert_eq!(!(true), !true)` escaped the
    // tautology gate even though stripping transparent parens makes the
    // operands structurally identical deterministic literals.
    let positives = [
        "assert_eq!([-(1)], [-1]);",
        "assert_eq!(!(true), !true);",
        "assert_eq!(-(1), -1);",
        "assert_eq!(!((true)), !true);",
        "assert_eq!([-(1)], [-(1)]);",
        "assert_eq!((!(true)), !(true));",
    ];
    for fragment in positives {
        let msgs = r3_taut_messages(fragment);
        assert!(
            !msgs.is_empty(),
            "unary-wrapped deterministic operands must be flagged tautological: \
             {fragment} (msgs={msgs:?})"
        );
        assert!(
            msgs.iter().any(|m| m.contains("==")),
            "tautology message must carry the normalized equality: {fragment}: {msgs:?}"
        );
    }

    // Negated VARIABLES stay non-deterministic: no tautology, but the
    // assertion is still counted as a real check (no NoAssertions).
    let negatives = [
        "assert_eq!([-x], [-x]);",
        "assert_eq!(!x, !x);",
        "let x = 1; assert_eq!([-(x)], [-x]);",
        "assert_eq!(-x, -x);",
        "assert_eq!(!(flag), !flag);",
    ];
    for fragment in negatives {
        let msgs = r3_taut_messages(fragment);
        assert!(
            msgs.is_empty(),
            "unary-wrapped variables are not provable tautologies: {fragment}: {msgs:?}"
        );
        let diags = r5_test_diags(fragment);
        assert!(
            r5_no_assertions(&diags).is_empty(),
            "a non-tautological unary-variable assert still counts: {fragment}: {diags:?}"
        );
    }
}

#[test]
fn r6_p2_3_strict_workspace_attestation_requires_spawn_check_manifest() {
    // Codex High R6 P2-3: the purity ratchet must only activate for a
    // workspace whose root members all have regular manifests and whose
    // spawn-check member declares the exact `spawn-check` package name.

    // (a) Root declares both required members and the spawn-core manifest is
    //     correct, but the spawn-check manifest is missing -> unverified ->
    //     zero suppression and the pinned-suffix site stays live.
    let missing = R5TempDir::new("r6-p23-missing");
    missing.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\", \"crates/spawn-check\"]\n",
    );
    missing.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\n",
    );
    let time = missing.write(
        "crates/spawn-core/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let src = std::fs::read_to_string(&time).expect("read time fixture");
    let (live, suppressed) =
        audit_core_purity_ratcheted(&time.to_string_lossy().replace('\\', "/"), &src);
    assert_eq!(
        suppressed, 0,
        "a missing spawn-check manifest must disable the baseline ratchet: {live:?}"
    );
    assert_eq!(
        live.len(),
        1,
        "the impurity remains a live diagnostic: {live:?}"
    );
    assert!(
        live[0].message.contains("SystemTime"),
        "{}",
        live[0].message
    );

    // (b) The spawn-check manifest exists but declares the wrong package name.
    let wrong_name = R5TempDir::new("r6-p23-wrongname");
    wrong_name.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\", \"crates/spawn-check\"]\n",
    );
    wrong_name.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\n",
    );
    wrong_name.write(
        "crates/spawn-check/Cargo.toml",
        "[package]\nname = \"not-spawn-check\"\n",
    );
    let time = wrong_name.write(
        "crates/spawn-core/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let src = std::fs::read_to_string(&time).expect("read time fixture");
    let (live, suppressed) =
        audit_core_purity_ratcheted(&time.to_string_lossy().replace('\\', "/"), &src);
    assert_eq!(
        suppressed, 0,
        "wrong spawn-check package name fails attestation"
    );
    assert_eq!(live.len(), 1);

    // (c) A concrete extra member without a manifest fails the all-members
    //     check even though both required members are complete.
    let broken_member = R5TempDir::new("r6-p23-brokenmember");
    broken_member.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\", \"crates/spawn-check\", \
         \"crates/ghost\"]\n",
    );
    broken_member.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\n",
    );
    broken_member.write(
        "crates/spawn-check/Cargo.toml",
        "[package]\nname = \"spawn-check\"\n",
    );
    let time = broken_member.write(
        "crates/spawn-core/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let src = std::fs::read_to_string(&time).expect("read time fixture");
    let (live, suppressed) =
        audit_core_purity_ratcheted(&time.to_string_lossy().replace('\\', "/"), &src);
    assert_eq!(
        suppressed, 0,
        "a concrete member missing its Cargo.toml fails attestation: {live:?}"
    );
    assert_eq!(live.len(), 1);

    // (d) A glob member is skipped by the manifest walk; all concrete
    //     manifests are present and correctly named -> the single pinned
    //     SystemTime site is suppressed under its cap of one.
    let glob = R5TempDir::new("r6-p23-glob");
    glob.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\", \"crates/spawn-check\", \
         \"crates/*\"]\n",
    );
    glob.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\n",
    );
    glob.write(
        "crates/spawn-check/Cargo.toml",
        "[package]\nname = \"spawn-check\"\n",
    );
    let time = glob.write(
        "crates/spawn-core/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let src = std::fs::read_to_string(&time).expect("read time fixture");
    let (live, suppressed) =
        audit_core_purity_ratcheted(&time.to_string_lossy().replace('\\', "/"), &src);
    assert_eq!(
        suppressed, 1,
        "glob members are skipped and the ratchet still applies: {live:?}"
    );
    assert!(
        live.is_empty(),
        "the single pinned site is suppressed: {live:?}"
    );
}

#[test]
fn r6_p2_3_cli_missing_spawn_check_manifest_exits_1_with_live_diag() {
    let bin = env!("CARGO_BIN_EXE_spawn-check");
    let ws = R5TempDir::new("r6-p23-cli");
    ws.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/spawn-core\", \"crates/spawn-check\"]\n",
    );
    ws.write(
        "crates/spawn-core/Cargo.toml",
        "[package]\nname = \"spawn-core\"\n",
    );
    // Deliberately do NOT write crates/spawn-check/Cargo.toml.
    let time_file = ws.write(
        "crates/spawn-core/src/time.rs",
        "fn t() { let _ = std::time::SystemTime::now(); }\n",
    );
    let src_dir = time_file
        .parent()
        .expect("time.rs has a parent")
        .to_path_buf();
    let out = std::process::Command::new(bin)
        .arg("audit-core")
        .arg(&src_dir)
        .output()
        .expect("run spawn-check audit-core on the unverified r6 workspace");
    assert_eq!(
        out.status.code(),
        Some(1),
        "missing spawn-check manifest must leave the pinned site live -> rc1: \
         stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("SystemTime"),
        "the live SystemTime diagnostic must be printed to stderr: {stderr}"
    );
    assert!(
        !stderr.contains("pre-existing accepted core-boundary"),
        "no baseline summary may be printed for an unverified workspace: {stderr}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn r6_p2_5_provably_false_cfg_mods_skip_ambiguity_scan() {
    // Codex High R6 P2-5: a declaration behind a provably-false cfg gate
    // (direct `cfg(any())` or the R6 P1-4 `cfg_attr(<true>, cfg(dead))`
    // composition) is never compiled. The ambiguity scan must skip the whole
    // item / child / nested node instead of flagging dual layouts that can
    // never be resolved by rustc. Live gates are kept as positive controls so
    // the fixtures are proven to exercise the ambiguous-pair path.
    let moved = "fn r6_p25_live() -> u32 { 9 }\n";

    // (a) Dead pathless head decl with both `dup.rs` and `dup/mod.rs`.
    let head_dead = "#[cfg(any())]\nmod dup;\nmod r6p25live;\n";
    let added_dup = [
        ("crates/demo/src/r6p25live.rs", moved),
        ("crates/demo/src/dup.rs", "\n"),
        ("crates/demo/src/dup/mod.rs", "\n"),
    ];
    let tree_dup = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r6p25live.rs",
        "crates/demo/src/dup.rs",
        "crates/demo/src/dup/mod.rs",
    ];
    let report = r5_ctx(
        "crates/demo/src/lib.rs",
        moved,
        head_dead,
        &added_dup,
        &tree_dup,
    );
    assert!(
        !report
            .violations
            .iter()
            .any(|v| v.message.contains("ambiguous module layout")),
        "dead `#[cfg(any())] mod dup;` must be skipped by the ambiguity scan: {report:?}"
    );

    // (a-control) The same dual layouts behind a live unknown cfg (`test`)
    // still produce the ambiguity violation.
    let head_live = "#[cfg(test)]\nmod dup;\nmod r6p25live;\n";
    let report_ctrl = r5_ctx(
        "crates/demo/src/lib.rs",
        moved,
        head_live,
        &added_dup,
        &tree_dup,
    );
    assert!(
        report_ctrl.violations.iter().any(
            |v| v.message.contains("ambiguous module layout") && v.message.contains("mod dup;")
        ),
        "a live cfg-gated dual-layout decl must still be ambiguous: {report_ctrl:?}"
    );

    // (b) A dead inline block whose direct child `mod dup;` has dual layouts
    //     under the inline block's virtual directory `inner/`.
    let head_inline_dead = "#[cfg(any())]\nmod inner {\n    mod dup;\n}\nmod r6p25live;\n";
    let added_inline = [
        ("crates/demo/src/r6p25live.rs", moved),
        ("crates/demo/src/inner/dup.rs", "\n"),
        ("crates/demo/src/inner/dup/mod.rs", "\n"),
    ];
    let tree_inline = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r6p25live.rs",
        "crates/demo/src/inner/dup.rs",
        "crates/demo/src/inner/dup/mod.rs",
    ];
    let report = r5_ctx(
        "crates/demo/src/lib.rs",
        moved,
        head_inline_dead,
        &added_inline,
        &tree_inline,
    );
    assert!(
        !report
            .violations
            .iter()
            .any(|v| v.message.contains("ambiguous module layout")),
        "descent into a dead inline block must be skipped: {report:?}"
    );

    // (b-control) Removing the dead gate makes the inline child ambiguous.
    let head_inline_live = "mod inner {\n    mod dup;\n}\nmod r6p25live;\n";
    let report_ctrl = r5_ctx(
        "crates/demo/src/lib.rs",
        moved,
        head_inline_live,
        &added_inline,
        &tree_inline,
    );
    assert!(
        report_ctrl.violations.iter().any(
            |v| v.message.contains("ambiguous module layout") && v.message.contains("mod dup;")
        ),
        "a live inline child dual layout must be flagged: {report_ctrl:?}"
    );

    // (c) A live outer inline contains a DEAD nested inline node whose child
    //     has dual layouts; the nested node is skipped without descending.
    let head_nested_dead = "mod live_inner {\n    #[cfg(any())]\n    mod dead_deep {\n        mod dup;\n    }\n}\nmod r6p25live;\n";
    let added_nested = [
        ("crates/demo/src/r6p25live.rs", moved),
        ("crates/demo/src/live_inner/dead_deep/dup.rs", "\n"),
        ("crates/demo/src/live_inner/dead_deep/dup/mod.rs", "\n"),
    ];
    let tree_nested = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r6p25live.rs",
        "crates/demo/src/live_inner/dead_deep/dup.rs",
        "crates/demo/src/live_inner/dead_deep/dup/mod.rs",
    ];
    let report = r5_ctx(
        "crates/demo/src/lib.rs",
        moved,
        head_nested_dead,
        &added_nested,
        &tree_nested,
    );
    assert!(
        !report
            .violations
            .iter()
            .any(|v| v.message.contains("ambiguous module layout")),
        "a dead nested inline node must not be descended: {report:?}"
    );

    // (d) The R6 P1-4 cfg_attr dead composition is skipped as well.
    let head_cfg_attr_dead = "#[cfg_attr(all(), cfg(any()))]\nmod dup;\nmod r6p25live;\n";
    let report = r5_ctx(
        "crates/demo/src/lib.rs",
        moved,
        head_cfg_attr_dead,
        &added_dup,
        &tree_dup,
    );
    assert!(
        !report
            .violations
            .iter()
            .any(|v| v.message.contains("ambiguous module layout")),
        "`cfg_attr(all(), cfg(any()))` dead composition must skip ambiguity: {report:?}"
    );
}

#[test]
fn r6_p2_6_cfg_gated_shadow_and_use_do_not_rebind_production_alias() {
    // Codex High R6 P2-6: a cfg-gated shadow (`#[cfg(test)] mod host {}` in a
    // fn body) or a cfg-gated rebinding import (`#[cfg(test)] use crate::x as
    // host;`) is absent from the production configuration the purity audit
    // models. Neither may remove/rebind the unconditional file-scope
    // `use std as host;` alias, so `host::fs::metadata(..)` must still be
    // diagnosed as the canonical `std::fs` host path. Ungated controls pin
    // the R5 P2-6 shadow semantics.

    // (A) cfg-gated local module shadow.
    let gated_mod = "use std as host;\n\nfn r6_gated_mod_shadow() {\n    #[cfg(test)]\n    mod host {}\n    let _ = host::fs::metadata(\"x\");\n}\n";
    let diags_a = audit_core_purity("crates/spawn-core/src/r6_gated_shadow.rs", gated_mod);
    let path_a: Vec<&spawn_check::Diagnostic> = diags_a
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock path"))
        .collect();
    assert_eq!(
        path_a.len(),
        1,
        "the production std alias must survive the cfg-gated mod shadow: {diags_a:?}"
    );
    assert!(
        path_a[0].message.contains("`std::fs`"),
        "alias rewrite must render the canonical std path: {}",
        path_a[0].message
    );

    // (A-control) The same local module WITHOUT the cfg gate shadows the
    // alias (R5 P2-6) -> no host-path diagnostic.
    let ungated_mod = "use std as host;\n\nfn r6_ungated_mod_shadow() {\n    mod host {}\n    let _ = host::fs::metadata(\"x\");\n}\n";
    let diags_ctrl = audit_core_purity("crates/spawn-core/src/r6_ungated_shadow.rs", ungated_mod);
    let path_ctrl: Vec<_> = diags_ctrl
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock path"))
        .collect();
    assert!(
        path_ctrl.is_empty(),
        "an ungated local mod still shadows the outer alias: {diags_ctrl:?}"
    );

    // (B) A cfg-gated `use crate::x as host;` must not rebind the alias.
    let gated_use = "use std as host;\n\n#[cfg(test)]\nuse crate::x as host;\n\nfn r6_gated_use_rebind() {\n    let _ = host::fs::metadata(\"x\");\n}\n";
    let diags_gated_use = audit_core_purity("crates/spawn-core/src/r6_gated_use.rs", gated_use);
    let paths_gated_use: Vec<&spawn_check::Diagnostic> = diags_gated_use
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock path"))
        .collect();
    assert_eq!(
        paths_gated_use.len(),
        1,
        "the cfg-gated crate use must not rebind `host` away from std: {diags_gated_use:?}"
    );
    assert!(
        paths_gated_use[0].message.contains("`std::fs`"),
        "{}",
        paths_gated_use[0].message
    );

    // (B-control) The same crate import WITHOUT the cfg gate rebinds the name
    // to a pure crate path -> no std path diagnostic.
    let ungated_use = "use std as host;\n\nuse crate::x as host;\n\nfn r6_ungated_use_rebind() {\n    let _ = host::fs::metadata(\"x\");\n}\n";
    let diags_ungated_use =
        audit_core_purity("crates/spawn-core/src/r6_ungated_use.rs", ungated_use);
    let paths_ungated_use: Vec<_> = diags_ungated_use
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock path"))
        .collect();
    assert!(
        paths_ungated_use.is_empty(),
        "an ungated crate use still rebinds the alias: {diags_ungated_use:?}"
    );

    // (C) A cfg-gated forbidden import is still audited in diagnostics-only
    //     mode even though it contributes no alias binding.
    let gated_import = "fn r6_gated_import() {\n    #[cfg(test)]\n    use std::fs;\n    let _ = fs::read_to_string(\"x\");\n}\n";
    let diags_gated_import =
        audit_core_purity("crates/spawn-core/src/r6_gated_import.rs", gated_import);
    let imports_gated: Vec<_> = diags_gated_import
        .iter()
        .filter(|d| d.message.contains("disallowed host IO/clock import"))
        .collect();
    assert_eq!(
        imports_gated.len(),
        1,
        "cfg-gated forbidden imports still emit import diagnostics: {diags_gated_import:?}"
    );
}

#[test]
fn r6_p1_3_explicit_path_file_force_parent_activation_caught() {
    // Codex High R6 P1-3 (exact finding layout): `lib.rs` loads
    // `nodes/a.rs` through an explicit `#[path]`; `nodes/a.rs` declares
    // `mod helper;`. rustc resolves the pathless child against the explicit
    // file's PARENT directory (`nodes/helper.rs`, force_parent=true). The old
    // activation scan used force=false and only looked under `nodes/a/`,
    // missing the pre-existing unreviewed `nodes/helper.rs`.
    let base = "fn r6_p1_3_moved() -> u32 {\n    13\n}\n";
    let head = "#[path = \"nodes/a.rs\"]\nmod r6p13_a;\n";
    let a_src = "fn r6_p1_3_moved() -> u32 {\n    13\n}\n\nmod r6p13_helper;\n";
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/nodes/a.rs",
        "crates/demo/src/nodes/r6p13_helper.rs",
    ];
    let added = [("crates/demo/src/nodes/a.rs", a_src)];
    let report = r5_ctx("crates/demo/src/lib.rs", base, head, &added, &tree);
    assert!(!report.ok, "force-parent activation must fail: {report:?}");
    let act = report
        .violations
        .iter()
        .find(|v| {
            v.message.contains("activates pre-existing unreviewed file")
                && v.message.contains("crates/demo/src/nodes/r6p13_helper.rs")
        })
        .expect("P1-3 force-parent activation violation naming nodes/r6p13_helper.rs");
    assert!(
        act.message.contains("`mod r6p13_helper;`"),
        "the child declaration must be named: {}",
        act.message
    );
    assert!(
        act.message
            .contains("parent-directory `#[path]` resolution"),
        "the diagnostic must record the force-parent resolution mode: {}",
        act.message
    );
    assert!(
        !report
            .violations
            .iter()
            .any(|v| v.message.contains("not found verbatim")),
        "the planted helper is a tree-only file, not an unmatched added body: {report:?}"
    );
}

#[test]
fn r6_p1_3_force_parent_reviewed_helper_wiring_passes() {
    // Control for P1-3: the same explicit-`#[path]` force-parent layout, but
    // `nodes/r6p13_helper.rs` is itself one of the added files under review
    // (its item moved from the base alongside the root item). Force-aware
    // resolution must recognize it as an added candidate and stay quiet.
    let base = "fn r6_p1_3_moved() -> u32 {\n    13\n}\n\n\
                pub fn r6_p1_3_helper() -> u32 {\n    7\n}\n";
    let head = "#[path = \"nodes/a.rs\"]\nmod r6p13_a;\n";
    let a_src = "fn r6_p1_3_moved() -> u32 {\n    13\n}\n\nmod r6p13_helper;\n";
    let helper_src = "pub fn r6_p1_3_helper() -> u32 {\n    7\n}\n";
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/nodes/a.rs",
        "crates/demo/src/nodes/r6p13_helper.rs",
    ];
    let added = [
        ("crates/demo/src/nodes/a.rs", a_src),
        ("crates/demo/src/nodes/r6p13_helper.rs", helper_src),
    ];
    let report = r5_ctx("crates/demo/src/lib.rs", base, head, &added, &tree);
    assert!(
        report.ok,
        "force-parent wiring to reviewed added files must pass: {report:?}"
    );
    assert_eq!(report.moved_items, 2);
}

#[test]
fn r6_p1_3_nested_inline_child_activation_recursed() {
    // P1-3 recursion: a non-claimed added file reached with force_parent=true
    // contains an inline `mod inner { mod helper; }` stack. The activation
    // scan must descend through the inline level and resolve the grandchild
    // against the inline virtual declaring directory.
    let base = "fn r6_p1_3_nested() -> u32 {\n    11\n}\n";
    let head = "#[path = \"nodes/a.rs\"]\nmod r6p13_a;\n";
    let a_src = "fn r6_p1_3_nested() -> u32 {\n    11\n}\n\n\
                 mod r6p13_inner {\n    mod r6p13_helper;\n}\n";
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/nodes/a.rs",
        "crates/demo/src/nodes/r6p13_inner/r6p13_helper.rs",
    ];
    let added = [("crates/demo/src/nodes/a.rs", a_src)];
    let report = r5_ctx("crates/demo/src/lib.rs", base, head, &added, &tree);
    assert!(
        !report.ok,
        "nested inline child activation must fail: {report:?}"
    );
    let act = report
        .violations
        .iter()
        .find(|v| {
            v.message.contains("activates pre-existing unreviewed file")
                && v.message
                    .contains("crates/demo/src/nodes/r6p13_inner/r6p13_helper.rs")
        })
        .expect("nested inline grandchild activation violation");
    assert!(
        act.message.contains("`mod r6p13_helper;`"),
        "the nested child declaration must be named: {}",
        act.message
    );
}

#[test]
fn r6_p1_5_dual_cfg_decl_sites_create_two_distinct_routes() {
    // Codex High R6 P1-5: two declarations of the same `mod` name with
    // different cfg predicates must keep distinct declaration-site identity
    // (decl_site + edge cfg key) and produce the duplicate-route violation
    // instead of collapsing into one ModRoute. Both predicates are not
    // provably false under the restricted evaluator, so both routes are live.
    let item = "fn r6_p1_5_item() -> u32 { 5 }\n";
    let dual_head = "#[cfg(unix)]\nmod r6p15;\n\n\
                     #[cfg(all(unix, target_pointer_width = \"64\"))]\nmod r6p15;\n";
    let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r6p15.rs"];
    let added = [("crates/demo/src/r6p15.rs", item)];
    let report = r5_ctx("crates/demo/src/lib.rs", item, dual_head, &added, &tree);
    let dual = report
        .violations
        .iter()
        .find(|v| v.message.contains("distinct mod declaration routes"))
        .expect("dual cfg declarations must create two distinct routes");
    assert!(
        dual.message.contains("2 distinct mod declaration routes"),
        "{}",
        dual.message
    );
    assert_eq!(
        dual.message.matches("`mod r6p15`").count(),
        2,
        "both declaration sites must be listed: {}",
        dual.message
    );
    assert!(
        dual.message
            .contains("declared in `crates/demo/src/lib.rs`"),
        "{}",
        dual.message
    );

    // Control: a single cfg-gated declaration is exactly one route; the
    // duplicate-route gate stays quiet (other cfg-reachability gates may
    // still speak because the moved item itself is unconditional).
    let single_head = "#[cfg(unix)]\nmod r6p15;\n";
    let control = r5_ctx("crates/demo/src/lib.rs", item, single_head, &added, &tree);
    assert!(
        !control
            .violations
            .iter()
            .any(|v| v.message.contains("distinct mod declaration routes")),
        "a single cfg route must not trip the duplicate-route gate: {control:?}"
    );
}

#[test]
fn r6_p1_6_cumulative_macro_rank_ordering_across_intermediate_module() {
    // Codex High R6 P1-6 flagship (brief p12-raw lines 88-96).
    //
    // Base `lib.rs` order and ranks:
    //   m1 `macro_rules!`            -> base_rank 0
    //   m2 `macro_rules!`            -> base_rank 1
    //   fn use_m1 (sees m1 and m2)   -> base_rank 2
    //
    // Move m1 into `r6p16_outer.rs` and m2 + use_m1 into
    // `r6p16_outer/r6p16_child.rs`. The `mod r6p16_child;` edge in
    // outer.rs accumulates the local macro rank of the m1 rule preceding it:
    //   PASS order (m1 before `mod child;`): cum=1
    //     m2:      root 0 + cum 1 + cand 0 = 1 == base 1
    //     use_m1:  root 0 + cum 1 + cand 1 = 2 == base 2
    //   FAIL order (`mod child;` before m1): cum=0
    //     m2:      0 + 0 + 0 = 0 != 1
    //     use_m1:  0 + 0 + 1 = 1 != 2  -> rejected.
    let base = r"macro_rules! r6p16_m1 {
    () => { 1 };
}

macro_rules! r6p16_m2 {
    () => { 2 };
}

fn r6p16_use_m1() -> u32 {
    r6p16_m1!();
    r6p16_m2!();
    3
}
";
    let head = "mod r6p16_outer;\n";
    let child_src = r"macro_rules! r6p16_m2 {
    () => { 2 };
}

fn r6p16_use_m1() -> u32 {
    r6p16_m1!();
    r6p16_m2!();
    3
}
";
    let pass_outer = r"macro_rules! r6p16_m1 {
    () => { 1 };
}

mod r6p16_child;
";
    let fail_outer = r"mod r6p16_child;

macro_rules! r6p16_m1 {
    () => { 1 };
}
";
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r6p16_outer.rs",
        "crates/demo/src/r6p16_outer/r6p16_child.rs",
    ];

    let pass_added = [
        ("crates/demo/src/r6p16_outer.rs", pass_outer),
        ("crates/demo/src/r6p16_outer/r6p16_child.rs", child_src),
    ];
    let pass = r5_ctx("crates/demo/src/lib.rs", base, head, &pass_added, &tree);
    assert!(
        pass.ok,
        "m1 before the child edge preserves the cumulative macro chain: {pass:?}"
    );
    assert_eq!(
        pass.moved_items, 3,
        "m1, m2 and use_m1 are the three moved items: {pass:?}"
    );

    let fail_added = [
        ("crates/demo/src/r6p16_outer.rs", fail_outer),
        ("crates/demo/src/r6p16_outer/r6p16_child.rs", child_src),
    ];
    let fail = r5_ctx("crates/demo/src/lib.rs", base, head, &fail_added, &tree);
    assert!(
        !fail.ok,
        "the child edge before m1 breaks the cumulative rank chain: {fail:?}"
    );
    let chain: Vec<_> = fail
        .violations
        .iter()
        .filter(|v| {
            v.message
                .contains("macro-scope chain across intermediate modules")
        })
        .collect();
    assert_eq!(
        chain.len(),
        2,
        "m2 and use_m1 each break the cumulative equation: {fail:?}"
    );
    let joined = chain
        .iter()
        .map(|v| v.message.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("`macro r6p16_m2`"), "{joined}");
    assert!(joined.contains("`fn r6p16_use_m1`"), "{joined}");
    assert!(joined.contains("base rank 1"), "{joined}");
    assert!(joined.contains("base rank 2"), "{joined}");
    assert!(joined.contains("observed chain offsets [0]"), "{joined}");
    assert!(
        !joined.contains("`macro r6p16_m1`"),
        "m1's own pair satisfies 0+0+0==0 at the outer root and must not be flagged: {joined}"
    );
}

// ===========================================================================
// Codex High R7 regression tests (PR #409 round R8), findings P1-2..P2-4.
// P1-1 (canonical utility resolution) is covered by
// `src/trusted_git.rs::r7_trusted_git_tests` and
// `scripts/move-check-wrapper-test.py`; P2-2 (audit-core force-mode seeding)
// by `src/main.rs::r7_main_tests` and the R8 scratch probe group 3.
// ===========================================================================

#[test]
fn r7_p1_2_custom_lib_path_misc_tests_subtree_is_ordinary_module() {
    // R7 P1-2 exact planting: a repository-root package declares
    // `[lib] path = "misc/lib.rs"` (empty package prefix). The old repo-global
    // scan classified `misc/tests/demo.rs` as an integration-test target root
    // because the `tests` segment had no preceding `src`; the nearest-owning
    // package grammar instead treats `misc/tests/demo.rs` as an ordinary
    // submodule reached via `misc/tests.rs`.
    let manifests: [(&str, &str); 1] = [(
        "Cargo.toml",
        "[package]\nname = \"misc-demo\"\nversion = \"0.1.0\"\n\n\
         [lib]\npath = \"misc/lib.rs\"\n",
    )];
    let paths: Vec<String> = [
        "Cargo.toml",
        "misc/lib.rs",
        "misc/tests.rs",
        "misc/tests/demo.rs",
        "misc/tests/demo/helper.rs",
    ]
    .iter()
    .map(std::string::ToString::to_string)
    .collect();
    let roots = extract_cargo_target_roots(&manifests, &paths);
    assert!(
        roots.contains("misc/lib.rs"),
        "the explicit [lib] path is always a root: {roots:?}"
    );
    assert!(
        !roots.contains("misc/tests/demo.rs"),
        "misc/tests/demo.rs is an ordinary module, not a Cargo target root: {roots:?}"
    );
    assert!(
        !roots.contains("misc/tests.rs"),
        "misc/tests.rs is a module declaration file: {roots:?}"
    );

    // Downstream resolution contract: the non-root file's children use the
    // stem directory `misc/tests/demo/`, while the custom lib root itself
    // resolves `mod tests;` beside `misc/lib.rs` -> `misc/tests.rs`.
    assert_eq!(
        module_directory_with_roots("misc/tests/demo.rs", Some(&roots)),
        "misc/tests/demo"
    );
    let demo_candidates =
        resolve_mod_candidates_with_roots("misc/tests/demo.rs", "helper", None, Some(&roots))
            .expect("ordinary submodule candidates resolve");
    assert!(
        demo_candidates.contains(&"misc/tests/demo/helper.rs".to_string()),
        "pathless child resolves under the stem directory: {demo_candidates:?}"
    );
    assert_eq!(
        module_directory_with_roots("misc/lib.rs", Some(&roots)),
        "misc"
    );
    let tests_candidates =
        resolve_mod_candidates_with_roots("misc/lib.rs", "tests", None, Some(&roots))
            .expect("custom lib `mod tests;` candidates resolve");
    assert!(
        tests_candidates.contains(&"misc/tests.rs".to_string()),
        "`mod tests;` from the custom lib root resolves to misc/tests.rs: {tests_candidates:?}"
    );

    // End-to-end roots-aware pure move through the ordinary misc/tests tree:
    // the moved fn lands in misc/tests/demo.rs behind `mod tests;` (lib) and
    // `mod demo;` (misc/tests.rs). With the corrected roots this is a clean
    // one-item move; the old global classification made demo.rs a target root
    // and changed its child-resolution semantics.
    let base = "mod tests;\n\nfn r7_p1_2_moved() -> u32 { 42 }\n";
    let head = "mod tests;\n";
    let added = [
        ("misc/tests.rs", "mod demo;\n"),
        ("misc/tests/demo.rs", "fn r7_p1_2_moved() -> u32 { 42 }\n"),
    ];
    let report = verify_pure_move_with_context(
        "misc/lib.rs",
        base,
        head,
        &added,
        Some(&paths),
        Some(&roots),
    );
    assert!(
        report.ok,
        "pure move through the ordinary custom-lib test subtree must pass: {report:?}"
    );
    assert_eq!(
        report.moved_items, 1,
        "only the relocated fn is a moved item: {report:?}"
    );
}

#[test]
fn r7_p1_3_ordinary_nested_cfg_attr_chain_does_not_poison_route() {
    // R7 P1-3 positive: `#[cfg_attr(unix, cfg_attr(debug_assertions,
    // allow(dead_code)))]` applies only ordinary payloads at every nesting
    // level, so the edge contributes ZERO cfg atoms. Moving a
    // `#[cfg(unix)]` item behind that edge must therefore be accepted (the
    // route set is empty and the item's own cfg is the only constraint).
    let item_src = "#[cfg(unix)]\nfn r7_p1_3_moved() -> u32 { 1 }\n";
    let head = "#[cfg_attr(unix, cfg_attr(debug_assertions, allow(dead_code)))]\n\
                mod r7p13_edge;\n";
    let added = [("crates/demo/src/r7p13_edge.rs", item_src)];
    let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r7p13_edge.rs"];

    let report = r5_ctx("crates/demo/src/lib.rs", item_src, head, &added, &tree);
    assert!(
        report.ok,
        "ordinary nested cfg_attr payloads must not emit a route atom and \
         must not block the #[cfg(unix)] move: {report:?}"
    );
    assert_eq!(report.moved_items, 1);
    assert!(
        !r4_has_message(&report, "no live module route"),
        "no cfg route incompatibility expected: {report:?}"
    );
}

#[test]
fn r7_p1_3_double_nested_cfg_chain_still_records_composition() {
    // R7 P1-3 control (R9 P1-3 atom semantics): when the inner cfg_attr
    // really applies a nested `cfg(windows)`, the chain is recorded as the
    // single fully-wrapped composition atom (the standalone inner atom no
    // longer leaks), and the contradictory route still rejects a
    // `#[cfg(unix)]` move.
    let item_src = "#[cfg(unix)]\nfn r7_p1_3_bad() -> u32 { 1 }\n";
    let head = "#[cfg_attr(unix, cfg_attr(debug_assertions, cfg(windows)))]\n\
                mod r7p13_bad;\n";
    let added = [("crates/demo/src/r7p13_bad.rs", item_src)];
    let tree = ["crates/demo/src/lib.rs", "crates/demo/src/r7p13_bad.rs"];

    let report = r5_ctx("crates/demo/src/lib.rs", item_src, head, &added, &tree);
    assert!(
        !report.ok,
        "the double-nested contradictory cfg chain must still fail: {report:?}"
    );
    let cfg_violation = report
        .violations
        .iter()
        .find(|v| v.message.contains("no live module route"))
        .expect("expected cfg route compatibility violation");
    assert!(
        cfg_violation
            .message
            .contains("cfg_attr(unix,cfg_attr(debug_assertions"),
        "the outer composition atom must be observed: {}",
        cfg_violation.message
    );
    assert!(
        cfg_violation.message.contains("cfg(windows)"),
        "the nested cfg(windows) atom must be observed: {}",
        cfg_violation.message
    );
}

#[test]
fn r7_p1_4_header_only_router_reached_by_two_routes_fails() {
    // R7 P1-4 exact layout: two head declarations load the SAME header-only
    // added intermediate `router.rs` via explicit #[path]; router.rs contains
    // `mod r7p14_body;` and carries no moved body itself, so the old
    // consumed-paths-only duplicate check never inspected its route count.
    let item = "fn r7_p1_4_body() -> u32 { 9 }\n";
    let dual_head = "#[path = \"router.rs\"]\nmod r7p14_left;\n\n\
                     #[path = \"router.rs\"]\nmod r7p14_right;\n";
    let router_src = "mod r7p14_body;\n";
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/router.rs",
        "crates/demo/src/r7p14_body.rs",
    ];
    let added = [
        ("crates/demo/src/router.rs", router_src),
        ("crates/demo/src/r7p14_body.rs", item),
    ];

    let report = r5_ctx("crates/demo/src/lib.rs", item, dual_head, &added, &tree);
    assert!(
        !report.ok,
        "a header-only router under two routes must fail: {report:?}"
    );
    let dup = report
        .violations
        .iter()
        .find(|v| v.message.contains("distinct mod declaration routes"))
        .expect("P1-4 duplicate-route violation over the live router file");
    assert_eq!(
        dup.location, "crates/demo/src/router.rs",
        "the violation must anchor on the header-only router: {dup:?}"
    );
    assert!(
        dup.message
            .contains("same added file `crates/demo/src/router.rs` is compiled under 2 distinct"),
        "{}",
        dup.message
    );
    assert!(
        dup.message
            .contains("`mod r7p14_left #[path = \"router.rs\"]`"),
        "{}",
        dup.message
    );
    assert!(
        dup.message
            .contains("`mod r7p14_right #[path = \"router.rs\"]`"),
        "{}",
        dup.message
    );
    assert!(
        dup.message.contains("declared in `crates/demo/src/lib.rs`"),
        "{}",
        dup.message
    );

    // Control: exactly one route through the same reviewed router wiring is a
    // legitimate pure move and passes.
    let single_head = "#[path = \"router.rs\"]\nmod r7p14_left;\n";
    let control = r5_ctx("crates/demo/src/lib.rs", item, single_head, &added, &tree);
    assert!(
        control.ok,
        "single-route header router wiring must pass: {control:?}"
    );
    assert_eq!(control.moved_items, 1);
}

#[test]
fn r7_p1_5_no_co_moved_child_uses_retained_rank_and_equation() {
    // R7 P1-5 exact chain: `macro_rules! r7p15_m` stays in the base sequence
    // before `fn r7_p1_5_f`; the move co-locates m into the intermediate
    // added `r7p15_outer.rs` and moves f ALONE into
    // `r7p15_outer/r7p15_child.rs` (no co-moved macro in the child).
    //   f: base_rank = 1 (m precedes it), base_retained_rank = 0 (m moved).
    // PASS order (m before `mod child;`): root 0 + cum offset 1 + cand 0 == 1.
    // FAIL order (`mod child;` before m): offset 0 -> equation 0 != 1.
    let base = r"macro_rules! r7p15_m {
    () => { 1 };
}

fn r7_p1_5_f() -> u32 {
    r7p15_m!();
    2
}
";
    let head = "mod r7p15_outer;\n";
    let child_src = r"fn r7_p1_5_f() -> u32 {
    r7p15_m!();
    2
}
";
    let pass_outer = r"macro_rules! r7p15_m {
    () => { 1 };
}

mod r7p15_child;
";
    let fail_outer = r"mod r7p15_child;

macro_rules! r7p15_m {
    () => { 1 };
}
";
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r7p15_outer.rs",
        "crates/demo/src/r7p15_outer/r7p15_child.rs",
    ];

    let pass_added = [
        ("crates/demo/src/r7p15_outer.rs", pass_outer),
        ("crates/demo/src/r7p15_outer/r7p15_child.rs", child_src),
    ];
    let pass = r5_ctx("crates/demo/src/lib.rs", base, head, &pass_added, &tree);
    assert!(
        pass.ok,
        "m before the child edge with f moved alone must pass (R7 P1-5): {pass:?}"
    );
    assert_eq!(
        pass.moved_items, 2,
        "m and f are the two moved items: {pass:?}"
    );
    assert!(
        !pass
            .violations
            .iter()
            .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
        "retained-rank containment must accept retained rank 0: {pass:?}"
    );

    let fail_added = [
        ("crates/demo/src/r7p15_outer.rs", fail_outer),
        ("crates/demo/src/r7p15_outer/r7p15_child.rs", child_src),
    ];
    let fail = r5_ctx("crates/demo/src/lib.rs", base, head, &fail_added, &tree);
    assert!(
        !fail.ok,
        "the child edge before the co-moved m breaks the cumulative equation: {fail:?}"
    );
    let chain: Vec<_> = fail
        .violations
        .iter()
        .filter(|v| {
            v.message
                .contains("macro-scope chain across intermediate modules")
        })
        .collect();
    assert_eq!(
        chain.len(),
        1,
        "only f's no-co-moved pair breaks the equation: {fail:?}"
    );
    let msg = chain[0].message.as_str();
    assert!(msg.contains("`fn r7_p1_5_f`"), "{msg}");
    assert!(msg.contains("base rank 1"), "{msg}");
    assert!(msg.contains("observed chain offsets [0]"), "{msg}");
    assert!(
        !fail
            .violations
            .iter()
            .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
        "the retained-rank containment (retained rank 0 in root ranks [0]) \
         must stay quiet even in FAIL order: {fail:?}"
    );
}

#[test]
fn r7_p2_1_provably_false_dead_mod_decl_skipped_in_activation() {
    // R7 P2-1: a `#[cfg(any())]` (and the now-decidable compound
    // `#[cfg(all(unix, any()))]`) `mod` declaration names a tree file that is
    // never compiled; the activation scans must skip provably-false decls so
    // they do not falsely report the unreviewed file as activated. A live
    // unknown cfg on the same shape still activates.
    let moved = "fn r7_p2_1_moved() -> u32 { 1 }\n";
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r7p21_live.rs",
        "crates/demo/src/r7p21_dead.rs",
    ];
    let added = [("crates/demo/src/r7p21_live.rs", moved)];

    let dead_head = "mod r7p21_live;\n\n#[cfg(any())]\nmod r7p21_dead;\n";
    let dead = r5_ctx("crates/demo/src/lib.rs", moved, dead_head, &added, &tree);
    assert!(
        dead.ok,
        "a provably-false dead mod must not activate the unreviewed file: {dead:?}"
    );
    assert!(
        !r4_has_message(&dead, "r7p21_dead.rs"),
        "the dead edge must produce no activation diagnostic: {dead:?}"
    );

    let compound_head = "mod r7p21_live;\n\n#[cfg(all(unix, any()))]\nmod r7p21_dead;\n";
    let compound = r5_ctx(
        "crates/demo/src/lib.rs",
        moved,
        compound_head,
        &added,
        &tree,
    );
    assert!(
        compound.ok,
        "`all(unix, any())` is provably false after the all/any evaluator fix: {compound:?}"
    );
    assert!(
        !r4_has_message(&compound, "r7p21_dead.rs"),
        "the compound dead edge must be skipped: {compound:?}"
    );

    let live_head = "mod r7p21_live;\n\n#[cfg(unix)]\nmod r7p21_dead;\n";
    let live = r5_ctx("crates/demo/src/lib.rs", moved, live_head, &added, &tree);
    assert!(
        !live.ok,
        "a live cfg edge to an unreviewed tree file must still fail: {live:?}"
    );
    let act = live
        .violations
        .iter()
        .find(|v| {
            v.message.contains("activates pre-existing unreviewed file")
                && v.message.contains("crates/demo/src/r7p21_dead.rs")
        })
        .expect("live cfg edge must emit the activation violation");
    assert!(
        act.message.contains("`mod r7p21_dead;`"),
        "the dead-looking but live declaration must be named: {}",
        act.message
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn r7_p2_3_production_active_conditional_std_aliases_are_bound() {
    // R7 P2-3: the production purity model must bind `std` aliases carried by
    // `#[cfg(not(test))]` and by `#[cfg_attr(...)]` (which never gates the
    // use itself), while test-required / provably-false direct cfg gates stay
    // inactive and a test-only rebind cannot erase the production alias.
    let host_io = "fn r7_p2_3_use_host() {\n    let _ = host::fs::metadata(\"x\");\n}\n";
    let host_path_diags = |src: &str| -> Vec<spawn_check::Diagnostic> {
        audit_core_purity("crates/spawn-core/src/r7_p23_alias.rs", src)
            .into_iter()
            .filter(|d| d.message.contains("disallowed host IO/clock path"))
            .collect()
    };

    // (1) `#[cfg(not(test))]` IS the production configuration.
    let not_test = format!("#[cfg(not(test))]\nuse std as host;\n\n{host_io}");
    let d1 = host_path_diags(&not_test);
    assert_eq!(d1.len(), 1, "cfg(not(test)) std alias must bind: {d1:?}");
    assert!(d1[0].message.contains("`std::fs`"), "{}", d1[0].message);

    // (2) cfg_attr only conditionally applies its payload (allow lint); the
    // `use` itself is unconditional in production.
    let cfg_attr =
        format!("#[cfg_attr(test, allow(unused_imports))]\nuse std as host;\n\n{host_io}");
    let d2 = host_path_diags(&cfg_attr);
    assert_eq!(
        d2.len(),
        1,
        "cfg_attr-gated use std alias must bind: {d2:?}"
    );
    assert!(d2[0].message.contains("`std::fs`"), "{}", d2[0].message);

    // (3) a `#[cfg(test)] use crate::mock as host;` must not erase the
    // unconditional production `use std as host;`.
    let both = "use std as host;\n\n#[cfg(test)]\nuse crate::mock as host;\n\n\
                fn r7_p2_3_both() {\n    let _ = host::fs::metadata(\"x\");\n}\n";
    let d3 = host_path_diags(both);
    assert_eq!(
        d3.len(),
        1,
        "the test-only crate rebind must not remove the std alias: {d3:?}"
    );
    assert!(d3[0].message.contains("`std::fs`"), "{}", d3[0].message);

    // (4) compound test-required predicate is inactive.
    let test_all = format!("#[cfg(all(test, unix))]\nuse std as host;\n\n{host_io}");
    let d4 = host_path_diags(&test_all);
    assert!(
        d4.is_empty(),
        "cfg(all(test, unix)) alias is test-only and must not bind: {d4:?}"
    );

    // (5) provably-false predicate is inactive.
    let dead = format!("#[cfg(any())]\nuse std as host;\n\n{host_io}");
    let d5 = host_path_diags(&dead);
    assert!(
        d5.is_empty(),
        "cfg(any()) alias is dead and must not bind: {d5:?}"
    );

    // (6) unknown predicate stays conservative-active (bind + audit).
    let unknown = format!("#[cfg(some_custom_flag)]\nuse std as host;\n\n{host_io}");
    let d6 = host_path_diags(&unknown);
    assert_eq!(
        d6.len(),
        1,
        "unknown cfg predicate is conservatively active: {d6:?}"
    );
    assert!(d6[0].message.contains("`std::fs`"), "{}", d6[0].message);
}

#[test]
fn r7_p2_4_expression_bodied_async_closure_chain_tautology_detected() {
    // R7 P2-4 exact Codex shape: an expression-bodied async closure
    // (`async || assert!(true)` — body is an Expr::Macro, not a Block) is
    // bound to `f`, invoked into `future`, and polled by `.await`. The stored
    // AsyncBodyRef::Expr must be walked so the tautology is diagnosed.
    let src = r"
#[test]
fn r7_p2_4_async_expr_body() {
    let f = async || assert!(true);
    let future = f();
    future.await;
}
";
    let diags = audit_rust_tests("crates/spawn-check/tests/r7_async_expr.rs", src);
    let taut: Vec<&spawn_check::Diagnostic> = diags
        .iter()
        .filter(|d| d.kind == CheckKind::TautologicalAssertion)
        .collect();
    assert_eq!(
        taut.len(),
        1,
        "the expression-bodied async closure tautology must be detected: {diags:?}"
    );
    assert!(
        taut[0].message.contains("r7_p2_4_async_expr_body"),
        "diagnostic must name the enclosing test: {}",
        taut[0].message
    );

    // Regression controls for the previously-supported block-body shapes.
    let block_src = r"
#[test]
fn r7_p2_4_async_block_body() {
    let f = async || { assert!(true); };
    let future = f();
    future.await;
}
";
    let block_diags = audit_rust_tests("crates/spawn-check/tests/r7_async_block.rs", block_src);
    assert_eq!(
        block_diags
            .iter()
            .filter(|d| d.kind == CheckKind::TautologicalAssertion)
            .count(),
        1,
        "block-bodied async closure chain still detected: {block_diags:?}"
    );

    let nested_src = r"
#[test]
fn r7_p2_4_sync_closure_returning_async_block() {
    let f = || async { assert!(true); };
    let future = f();
    future.await;
}
";
    let nested_diags = audit_rust_tests("crates/spawn-check/tests/r7_async_nested.rs", nested_src);
    assert_eq!(
        nested_diags
            .iter()
            .filter(|d| d.kind == CheckKind::TautologicalAssertion)
            .count(),
        1,
        "synchronous closure returning an async block still detected: {nested_diags:?}"
    );
}

#[test]
fn r9_p1_4_duplicate_routes_scoped_to_added_files_accepts_preexisting_shared() {
    // Codex High R9 P1-4 (accept half): two PRE-EXISTING unchanged
    // `#[path = "shared.rs"] mod left;` / `mod right;` declarations share one
    // pre-existing `crates/demo/src/shared.rs` in both base and head. Moving an
    // unrelated function into a NEW singly-wired `r9p14_helper.rs` must be
    // accepted: the duplicate-route gate is scoped to live ADDED files, and the
    // two shared routes are matched base->head slots (not new activations).
    let base = "#[path = \"shared.rs\"]\nmod r9p14_left;\n\n\
                #[path = \"shared.rs\"]\nmod r9p14_right;\n\n\
                fn r9_p1_4_moved() -> u32 {\n    4\n}\n";
    let head = "#[path = \"shared.rs\"]\nmod r9p14_left;\n\n\
                #[path = \"shared.rs\"]\nmod r9p14_right;\n\n\
                mod r9p14_helper;\n";
    let helper_src = "fn r9_p1_4_moved() -> u32 {\n    4\n}\n";
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/shared.rs",
        "crates/demo/src/r9p14_helper.rs",
    ];
    let added = [("crates/demo/src/r9p14_helper.rs", helper_src)];

    let report = r5_ctx("crates/demo/src/lib.rs", base, head, &added, &tree);
    assert!(
        report.ok,
        "pre-existing dual routes to an unchanged shared.rs must not block an \
         unrelated singly-wired move: {report:?}"
    );
    assert_eq!(
        report.moved_items, 1,
        "only r9_p1_4_moved is moved into the new helper: {report:?}"
    );
    assert!(
        !report
            .violations
            .iter()
            .any(|v| v.message.contains("distinct mod declaration routes")),
        "the pre-existing shared.rs is not an added file and must be skipped by \
         the duplicate-route gate: {report:?}"
    );

    // Reject half: a NEW third declaration `#[path = "shared.rs"] mod extra;`
    // in the head source activates the pre-existing unreviewed shared.rs via
    // the new-mod-activation gate (the duplicate-route gate still skips it
    // because shared.rs is not added).
    let reject_head = "#[path = \"shared.rs\"]\nmod r9p14_left;\n\n\
                       #[path = \"shared.rs\"]\nmod r9p14_right;\n\n\
                       #[path = \"shared.rs\"]\nmod r9p14_extra;\n\n\
                       mod r9p14_helper;\n";
    let reject = r5_ctx("crates/demo/src/lib.rs", base, reject_head, &added, &tree);
    assert!(
        !reject.ok,
        "a newly added route activating a pre-existing unreviewed shared.rs \
         must be rejected: {reject:?}"
    );
    let activation = reject
        .violations
        .iter()
        .find(|v| v.message.contains("activates pre-existing unreviewed file"))
        .expect("the new extra route must raise an activation violation");
    assert!(
        activation.message.contains("crates/demo/src/shared.rs"),
        "the activation violation must name shared.rs: {}",
        activation.message
    );
    assert!(
        activation.message.contains("`mod r9p14_extra;`"),
        "the new declaration must be named: {}",
        activation.message
    );
}

#[test]
fn r9_p1_5_duplicate_identical_macros_multiset_chain_accepted() {
    // Codex High R9 P1-5 exact scenario: two token-identical
    // `macro_rules! r9p15_m` definitions followed by `fn r9_p1_5_f`.
    // Base `lib.rs` top indices: 0 = first m, 1 = second m, 2 = f.
    // Head keeps the FIRST m in lib.rs; the SECOND m moves into
    // `r9p15_outer.rs` BEFORE `mod r9p15_child;`; `f` moves into
    // `r9p15_outer/r9p15_child.rs`.
    //
    // Exact 1:1 matching retains base top_index 0 (the head kept slot pairs
    // with the first identical macro in source order); `base_remaining` is
    // {top_index 1 (second m), top_index 2 (f)}. The retained-macro rank map
    // gives f base_retained_rank = 1 (only the first m precedes it as
    // retained). Chain for f in child.rs: root retained rank contribution
    // 1 (the kept m in lib before `mod outer`) + cumulative outer macro
    // rank 1 (the moved second m before `mod child`) + candidate rank 0
    // (f is first item in child) == base macro rank 2 -> `1 + 1 + 0 = 2`.
    let base = r"macro_rules! r9p15_m {
    () => { 1 };
}

macro_rules! r9p15_m {
    () => { 1 };
}

fn r9_p1_5_f() -> u32 {
    r9p15_m!();
    2
}
";
    let head = "macro_rules! r9p15_m {\n    () => { 1 };\n}\n\nmod r9p15_outer;\n";
    let outer_src = r"macro_rules! r9p15_m {
    () => { 1 };
}

mod r9p15_child;
";
    let child_src = r"fn r9_p1_5_f() -> u32 {
    r9p15_m!();
    2
}
";
    let tree = [
        "crates/demo/src/lib.rs",
        "crates/demo/src/r9p15_outer.rs",
        "crates/demo/src/r9p15_outer/r9p15_child.rs",
    ];
    let added = [
        ("crates/demo/src/r9p15_outer.rs", outer_src),
        ("crates/demo/src/r9p15_outer/r9p15_child.rs", child_src),
    ];

    let report = r5_ctx("crates/demo/src/lib.rs", base, head, &added, &tree);
    assert!(
        report.ok,
        "duplicate token-identical macros must preserve 1:1 multiplicity and \
         accept the 1+1+0=2 chain: {report:?}"
    );
    assert_eq!(
        report.moved_items, 2,
        "the second macro and f are the two moved items (the first m stays \
         in lib.rs): {report:?}"
    );
    assert!(
        !report
            .violations
            .iter()
            .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
        "no macro-boundary rank violation may fire for the multiset chain: {report:?}"
    );
}
