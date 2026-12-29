//! Regression tests for Audit 185 spawn-check findings:
//! - P1-1: private ancestor `use std::include as go;` visibility from
//!   descendant modules (`crate::go!`, `super::go!`, `super::super::go!`) and
//!   glob imports (`use super::*; go!(...)`).
//! - P1-2: `macro_rules!` metavariable macro path `$m!($p)` fails closed.
//! - P1-3: macro_rules-generated include aliases fail closed (including
//!   cross-file `#[macro_use]`).
//! - P1-4: clock `.elapsed()` inference for `for` loops and tuple/array
//!   variable destructuring.
//! - P1-5: Option/Result/Iterator closure-element clock combinators.
//! - P2-1: M=300/G=100 glob fan-in completes quickly without budget exhaustion.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use spawn_check::{Diagnostic, audit_core_purity};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("sg-a185-{label}-{}-{id}", std::process::id()));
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
    audit_core_purity("crates/spawn-core/src/audit185.rs", source)
}

fn write_crate(label: &str, lib_rs: &str, extra_files: &[(&str, &str)]) -> PathBuf {
    let dir = temp_dir(label);
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("lib.rs"), lib_rs).expect("write lib.rs");
    for (rel, content) in extra_files {
        let path = src.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create extra parent");
        }
        fs::write(path, content).expect("write extra module");
    }
    fs::write(
        src.join("evil.inc"),
        "pub fn leak() { let _ = std::fs::read(\"x\"); }\n",
    )
    .expect("write evil.inc");
    dir
}

fn assert_include_audited(label: &str, lib_rs: &str, extra_files: &[(&str, &str)]) {
    let dir = write_crate(label, lib_rs, extra_files);
    let out = run_spawn_check(label, &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "{label}: expected exit 1 catching std::fs in evil.inc, got {:?}: {stderr}",
        out.status.code()
    );
    assert!(stderr.contains("std::fs"), "{label}: {stderr}");
    let _ = fs::remove_dir_all(&dir);
}

fn assert_unresolved(label: &str, lib_rs: &str, extra_files: &[(&str, &str)], needle: &str) {
    let dir = write_crate(label, lib_rs, extra_files);
    let out = run_spawn_check(label, &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "{label}: expected fail-closed exit 2, got {:?}: {stderr}",
        out.status.code()
    );
    assert!(
        stderr.contains("unresolved") && stderr.contains(needle),
        "{label}: stderr must describe unresolved `{needle}`: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// P1-1: private ancestor include alias visibility & globs
// ---------------------------------------------------------------------------

#[test]
fn p1_1_private_ancestor_include_alias_visible_to_descendants() {
    assert_include_audited(
        "p1-1-crate-qualified",
        "use std::include as go;\n\
         mod inner {\n\
             pub fn f() { crate::go!(\"evil.inc\"); }\n\
         }\n",
        &[],
    );
    assert_include_audited(
        "p1-1-super-qualified",
        "use std::include as go;\n\
         mod inner {\n\
             pub fn f() { super::go!(\"evil.inc\"); }\n\
         }\n",
        &[],
    );
    assert_include_audited(
        "p1-1-super-super-qualified",
        "use std::include as go;\n\
         mod inner {\n\
             mod deep {\n\
                 pub fn f() { super::super::go!(\"evil.inc\"); }\n\
             }\n\
         }\n",
        &[],
    );
}

#[test]
fn p1_1_glob_import_sees_private_ancestor_include_alias() {
    assert_include_audited(
        "p1-1-inline-glob",
        "mod outer {\n\
             use std::include as go;\n\
             pub mod inner {\n\
                 use super::*;\n\
                 pub fn f() { go!(\"evil.inc\"); }\n\
             }\n\
         }\n",
        &[],
    );
    assert_include_audited(
        "p1-1-cross-file-glob",
        "mod outer {\n\
             use std::include as go;\n\
             mod inner;\n\
         }\n",
        &[(
            "outer/inner.rs",
            "use super::*;\npub fn f() { go!(\"../evil.inc\"); }\n",
        )],
    );
    assert_include_audited(
        "p1-1-block-glob",
        "mod outer {\n\
             use std::include as go;\n\
             pub fn f() {\n\
                 use self::*;\n\
                 go!(\"evil.inc\");\n\
             }\n\
         }\n",
        &[],
    );
}

// ---------------------------------------------------------------------------
// P1-2: macro_rules metavariable macro paths fail closed
// ---------------------------------------------------------------------------

#[test]
fn p1_2_macro_rules_metavariable_macro_path_fails_closed() {
    assert_unresolved(
        "p1-2-metavar-bang",
        "macro_rules! mk {\n\
             ($m:ident, $p:literal) => { $m!($p); };\n\
         }\n\
         mk!(include, \"evil.inc\");\n",
        &[],
        "metavariable",
    );
    assert_unresolved(
        "p1-2-metavar-qualified",
        "macro_rules! mk {\n\
             ($p:path) => { $p::include!(\"evil.inc\"); };\n\
         }\n\
         fn f() {}\n",
        &[],
        "metavariable",
    );
}

// ---------------------------------------------------------------------------
// P1-3: macro_rules-generated include aliases fail closed
// ---------------------------------------------------------------------------

#[test]
fn p1_3_macro_rules_generated_include_alias_fails_closed() {
    assert_unresolved(
        "p1-3-same-file",
        "macro_rules! mk {\n\
             () => { use std::include as go; };\n\
         }\n\
         mod m {\n\
             pub fn f() { mk!(); go!(\"evil.inc\"); }\n\
         }\n",
        &[],
        "macro_rules",
    );
    assert_unresolved(
        "p1-3-cross-file-macro-use",
        "#[macro_use]\nmod defs;\nmod user;\n",
        &[
            (
                "defs.rs",
                "macro_rules! mk {\n    () => { use std::include as go; };\n}\n",
            ),
            ("user.rs", "pub fn f() { mk!(); go!(\"evil.inc\"); }\n"),
        ],
        "macro_rules",
    );
    assert_unresolved(
        "p1-3-extern-crate-chain",
        "macro_rules! mk {\n\
             () => { extern crate std as s; use s::include as inc; };\n\
         }\n\
         fn f() {}\n",
        &[],
        "macro_rules",
    );
}

#[test]
fn p1_3_harmless_macro_rules_use_and_cfg_test_alias_do_not_fail() {
    let dir = write_crate(
        "p1-3-harmless",
        "macro_rules! mk {\n\
             () => { use std::marker::PhantomData as P; };\n\
         }\n\
         pub fn f() {}\n",
        &[],
    );
    let out = run_spawn_check("p1-3-harmless", &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "harmless macro_rules use of non-std clock type must not fail: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);

    let dir = write_crate(
        "p1-3-cfg-test",
        "#[cfg(test)]\nmacro_rules! mk {\n\
             () => { use std::include as go; };\n\
         }\n\
         pub fn f() {}\n",
        &[],
    );
    let out = run_spawn_check("p1-3-cfg-test", &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "cfg(test)-gated macro-generated alias must be skipped in production audit: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// P1-4: clock inference for for loops and tuple/array destructuring
// ---------------------------------------------------------------------------

#[test]
fn p1_4_for_loops_and_tuple_array_destructuring_propagate_clock() {
    let source = r"
use std::time::{Instant, SystemTime};

struct Other;
impl Other {
    fn elapsed(&self) -> u32 { 0 }
}

fn check(
    start: Instant,
    o: Option<Instant>,
    v: Vec<Instant>,
    other: Other,
) {
    for t in [start] { let _ = t.elapsed(); }
    for t in o { let _ = t.elapsed(); }
    for t in v { let _ = t.elapsed(); }

    let (t,) = (start,);
    let _ = t.elapsed();
    let [t] = [start];
    let _ = t.elapsed();

    let p = (start,);
    let (t,) = p;
    let _ = t.elapsed();
    let a = [start];
    let [t] = a;
    let _ = t.elapsed();

    let _ = (start,).0.elapsed();
    let _ = p.0.elapsed();
    let _ = a[0].elapsed();
    let _ = match p { (t,) => t.elapsed() };
    let t = (start,).0;
    let _ = t.elapsed();

    // Negative controls: non-clock tuple/array elements stay unclassified.
    let pair = (start, other);
    let (_, t) = pair;
    let _ = t.elapsed();
    let q = (other,);
    let (t,) = q;
    let _ = t.elapsed();
    let _ = (start, other).1.elapsed();
    let arr = [other];
    let [t] = arr;
    let _ = t.elapsed();
}
";
    let diags = purity_diags(source);
    let inst_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    assert_eq!(
        inst_elapsed, 12,
        "expected exactly 12 Instant::elapsed diagnostics for for-loop/container witnesses \
         and 0 for non-clock element controls: {diags:?}"
    );
    let sys_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    assert_eq!(sys_elapsed, 0, "no SystemTime witnesses: {diags:?}");
}

// ---------------------------------------------------------------------------
// P1-5: complete Option/Result/Iterator closure-element clock combinators
// ---------------------------------------------------------------------------

#[test]
fn p1_5_closure_element_clock_combinators_flag_elapsed() {
    let source = r"
use std::time::Instant;

struct Other;
impl Other {
    fn elapsed(&self) -> u32 { 0 }
}

fn witnesses(
    o: Option<Instant>,
    v: Vec<Instant>,
    start: Instant,
    other: Other,
) {
    let _ = o.inspect(|t| { let _ = t.elapsed(); }).unwrap().elapsed();
    let _ = o.map_or(start, |t| t.elapsed());
    let _ = o.map_or(start, |t| t).elapsed();
    let _ = o.map_or_else(|| start, |t| t.elapsed());
    let _ = o.map_or_else(|| start, |t| t).elapsed();
    let _ = o.is_some_and(|t| t.elapsed() > 0);
    let _ = v.iter().for_each(|t| { let _ = t.elapsed(); });
    let _ = v.iter().any(|t| t.elapsed() > 0);
    let _ = v.iter().all(|t| t.elapsed() > 0);
    let _ = v.iter().find(|t| t.elapsed() > 0).unwrap().elapsed();
    let _ = v.iter().position(|t| t.elapsed() > 0);
    let _ = v.iter().fold(0u32, |acc, t| { let _ = t.elapsed(); acc });
    let _ = v.iter().fold(start, |acc, _| acc).elapsed();
    let _ = v.iter().fold(start, |acc, _| acc.elapsed());
    let _ = v.iter().reduce(|a, b| { let _ = a.elapsed(); b.elapsed() });
    let _ = v.iter().flat_map(|t| { let _ = t.elapsed(); Some(t) }).next().unwrap().elapsed();
    let _ = v.iter().map_while(|t| { let _ = t.elapsed(); Some(t) }).next().unwrap().elapsed();
    let _ = v.iter().try_for_each(|t| { let _ = t.elapsed(); Ok::<(), ()>(()) });
    let _ = v.iter().find_map(|t| { let _ = t.elapsed(); Some(t) }).unwrap().elapsed();

    let _ = Option::inspect(o, |t| { let _ = t.elapsed(); }).unwrap().elapsed();
    let _ = Option::map_or(o, start, |t| t.elapsed());
    let _ = Option::map_or(o, start, |t| t).elapsed();
    let _ = Option::map_or_else(o, || start, |t| t.elapsed());
    let _ = Iterator::filter_map(v.iter(), |t| t.elapsed());
    let _ = Iterator::fold(v.iter(), start, |acc, t| { let _ = acc.elapsed(); t.elapsed() });
    let _ = Iterator::reduce(v.iter(), |a, b| { let _ = a.elapsed(); b.elapsed() });
    let _ = Iterator::for_each(v.iter(), |t| { let _ = t.elapsed(); });
    let _ = Option::is_some_and(o, |t| t.elapsed() > 0);

    // Negative controls.
    let _ = v.iter().for_each(|t| { let _ = t; });
    let _ = v.iter().any(|_| other.elapsed() > 0);
    let _ = o.map_or_else(|| other, |_| other);
    let _ = v.iter().fold(0u32, |acc, t| { let _ = t; acc });
}
";
    let diags = purity_diags(source);
    let inst_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    assert_eq!(
        inst_elapsed, 37,
        "expected exactly 37 Instant::elapsed diagnostics across all closure combinators \
         and 0 for non-clock negative controls: {diags:?}"
    );
}

// ---------------------------------------------------------------------------
// P2-1: M=300/G=100 glob fan-in performance via CLI
// ---------------------------------------------------------------------------

#[test]
fn p2_1_m300_g100_glob_fan_in_fast_and_no_budget_exhaustion() {
    let dir = temp_dir("p2-1-m300-g100");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    let mut lib = String::new();
    lib.push_str("mod m {\n");
    for i in 0..300 {
        // Private aliases are still glob-visible under the fail-closed
        // privacy over-approximation (P1-1) and keep the purity pass out of
        // the timing budget for this include-solver regression.
        let _ = writeln!(lib, "    use std::include as a{i};");
    }
    lib.push_str("}\n");
    for g in 0..100 {
        if g == 0 {
            lib.push_str(
                "mod g0 {\n    use crate::m::*;\n    pub fn f() { a0!(\"evil.inc\"); }\n}\n",
            );
        } else {
            let _ = writeln!(lib, "mod g{g} {{ use crate::m::*; }}");
        }
    }
    fs::write(src.join("lib.rs"), lib).expect("write lib.rs");
    fs::write(
        src.join("evil.inc"),
        "pub fn leak() { let _ = std::fs::read(\"x\"); }\n",
    )
    .expect("write evil.inc");

    let start = Instant::now();
    let out = run_spawn_check("p2-1-m300-g100", &dir, &["audit-core", "src"]);
    let elapsed = start.elapsed();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "glob import must resolve a0 and audit evil.inc (not exit 2 budget exhaustion): {stderr}"
    );
    assert!(stderr.contains("std::fs"), "{stderr}");
    assert!(
        elapsed < Duration::from_secs(5),
        "M=300 G=100 glob fan-in must finish quickly with no budget exhaustion, took {elapsed:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}
