//! Regression tests for Audit 158 (Deep-20) spawn-check findings:
//! P1-5 include alias fixed point / opaque macro use groups, P1-6 clock
//! adapter and control-flow receiver inference, and P2-9 scaled/fail-closed
//! module export expansion.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use spawn_check::{Diagnostic, audit_core_purity};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("sg-a158-{label}-{}-{id}", std::process::id()));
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
    audit_core_purity("crates/spawn-core/src/audit158.rs", source)
}

// ---------------------------------------------------------------------------
// P1-5: include alias fixed point and opaque macro `use` / `extern crate`
// ---------------------------------------------------------------------------

fn assert_include_alias_discovered(label: &str, lib_rs: &str) {
    let dir = temp_dir(label);
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("lib.rs"), lib_rs).expect("write lib.rs");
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

#[test]
fn p1_5_six_hop_reverse_include_alias_chain_resolves() {
    assert_include_alias_discovered(
        "six-hop-reverse-file",
        "use a5::include as inc;\n\
         use a4 as a5;\n\
         use a3 as a4;\n\
         use a2 as a3;\n\
         use a1 as a2;\n\
         use std as a1;\n\
         inc!(\"evil.inc\");\n",
    );
}

#[test]
fn p1_5_macro_grouped_use_and_extern_crate_aliases_resolve() {
    assert_include_alias_discovered(
        "macro-grouped-use",
        "pass! { use std::{include as inc}; inc!(\"evil.inc\"); }\n",
    );
    assert_include_alias_discovered(
        "macro-self-alias",
        "pass! { use std::{self as s}; use s::include as inc; inc!(\"evil.inc\"); }\n",
    );
    assert_include_alias_discovered(
        "macro-extern-crate",
        "pass! { extern crate std as s; use s::include as inc; inc!(\"evil.inc\"); }\n",
    );
    assert_include_alias_discovered(
        "macro-six-hop-reverse",
        "pass! {\n\
         inc!(\"evil.inc\");\n\
         use a5::include as inc;\n\
         use a4 as a5;\n\
         use a3 as a4;\n\
         use a2 as a3;\n\
         use a1 as a2;\n\
         use std as a1;\n\
         }\n",
    );
}

// ---------------------------------------------------------------------------
// P1-6: clock inference through Option/Result adapters and control flow
// ---------------------------------------------------------------------------

#[test]
fn p1_6_clock_adapters_and_control_flow_receivers_flag_elapsed() {
    let source = r"
use std::time::{Instant, SystemTime};

fn adapters(
    wall: Option<SystemTime>,
    mono: Result<Instant, ()>,
    wall_ref: Option<&SystemTime>,
) {
    let _ = wall.unwrap_or(SystemTime::UNIX_EPOCH).elapsed();
    let _ = wall.unwrap_or_else(|| SystemTime::UNIX_EPOCH).elapsed();
    let _ = wall.or(Some(SystemTime::UNIX_EPOCH)).unwrap().elapsed();
    let _ = wall.or_else(|| Some(SystemTime::UNIX_EPOCH)).unwrap().elapsed();
    let _ = wall.as_ref().unwrap().elapsed();
    let _ = wall.as_mut().unwrap().elapsed();
    let _ = wall_ref.cloned().unwrap().elapsed();
    let _ = wall_ref.copied().unwrap().elapsed();
    let _ = wall.unwrap_or_default().elapsed();
    let _ = mono.ok().unwrap().elapsed();
    let _ = mono.err().unwrap().elapsed();
    let _ = mono.as_ref().unwrap().elapsed();
    let _ = mono.ok_or(()).unwrap().elapsed();
    let _ = mono.ok_or_else(|| ()).unwrap().elapsed();
    let _ = None::<SystemTime>.unwrap_or(SystemTime::UNIX_EPOCH).elapsed();
    let _ = None::<Instant>.unwrap_or_else(|| Instant::now()).elapsed();
}

fn control(flag: bool, wall: SystemTime, mono: Instant) {
    let _ = if flag { wall } else { SystemTime::UNIX_EPOCH }.elapsed();
    let _ = match flag { true => mono, false => mono }.elapsed();
    let _ = { wall }.elapsed();
    let _ = [SystemTime::UNIX_EPOCH][0].elapsed();
    let _ = loop { break wall; }.elapsed();
}

async fn delayed() -> SystemTime { SystemTime::UNIX_EPOCH }

fn awaited() {
    let _ = delayed().await.elapsed();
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
        sys_elapsed, 15,
        "all SystemTime adapters/control-flow receivers must flag: {diags:?}"
    );
    assert_eq!(
        inst_elapsed, 7,
        "all Instant adapters/control-flow receivers must flag: {diags:?}"
    );
}

#[test]
fn p1_6_expr_type_name_propagates_clock_through_control_flow_and_adapters() {
    let source = r"
use std::time::SystemTime;

fn bound(flag: bool, wall: SystemTime, opt: Option<SystemTime>) {
    let picked = if flag { wall } else { SystemTime::UNIX_EPOCH };
    let _ = picked.elapsed();
    let adapted = opt.unwrap_or_else(|| SystemTime::UNIX_EPOCH);
    let _ = adapted.elapsed();
    let matched = match flag { true => wall, false => wall };
    let _ = matched.elapsed();
    let indexed = [wall][0];
    let _ = indexed.elapsed();
}
";
    let diags = purity_diags(source);
    let sys_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    assert_eq!(
        sys_elapsed, 4,
        "expr_type_name must propagate clock through if/match/adapter/index: {diags:?}"
    );
}

// ---------------------------------------------------------------------------
// P2-9: long module export expansion beyond the old 8-hop cap
// ---------------------------------------------------------------------------

#[test]
fn p2_9_long_pub_use_chain_beyond_eight_hops_resolves() {
    // Nested modules each re-export the next nested module through a `pub use`
    // module alias: resolving the deepest path requires expanding one `pub use`
    // hop per level (11 hops total), well beyond the previous hardcoded 8-hop
    // cap in `expand_module_exports_for_path`.
    let depth = 10usize;
    let mut source = String::new();
    let mut final_path = String::from("crate::l0::b0");
    for step in 1..=depth {
        let _ = write!(final_path, "::b{step}");
    }
    for level in 0..=depth {
        let indent = "    ".repeat(level);
        let _ = writeln!(source, "{indent}mod l{level} {{");
        if level < depth {
            let next = level + 1;
            let full_prefix = (0..=next)
                .map(|i| format!("l{i}"))
                .collect::<Vec<_>>()
                .join("::");
            let _ = writeln!(source, "{indent}    use crate::{full_prefix} as a{level};");
            let _ = writeln!(source, "{indent}    pub use a{level} as b{level};");
        } else {
            let _ = writeln!(source, "{indent}    pub use std as b{depth};");
            let _ = writeln!(
                source,
                "{indent}    fn f() {{ let _ = {final_path}::fs::read(\"x\"); }}"
            );
        }
    }
    for level in (0..=depth).rev() {
        let indent = "    ".repeat(level);
        let _ = writeln!(source, "{indent}}}");
    }
    let diags = purity_diags(&source);
    assert!(
        diags.iter().any(|d| d.message.contains("std::fs")),
        "11-hop pub use chain must resolve beyond the old 8-hop cap: {diags:?}"
    );
    assert!(
        !diags.iter().any(|d| d.message.contains("did not converge")),
        "11-hop chain within the scaled cap must converge: {diags:?}"
    );
}

#[test]
fn p2_9_cross_file_module_alias_chain_beyond_sixteen_rounds_resolves() {
    // Nested `mod.rs` files sort deepest-first by path, so cross-file
    // `super::s` alias propagation advances one module level per fixed-point
    // round. 20 levels exceed the old `min(16)` round cap and require the
    // member-scaled cap in `build_cross_file_module_context`.
    let depth = 20usize;
    let dir = temp_dir("p2-9-cross-file");
    let src = dir.join("src");
    let mut module_dir = src.clone();
    fs::create_dir_all(&module_dir).expect("create src");
    fs::write(src.join("lib.rs"), "use std as s;\nmod l0;\n").expect("write lib.rs");
    for level in 0..depth {
        module_dir.push(format!("l{level}"));
        fs::create_dir_all(&module_dir).expect("create module dir");
        let mut body = String::from("use super::s as s;\n");
        if level + 1 < depth {
            let _ = writeln!(body, "mod l{};", level + 1);
        } else {
            body.push_str("pub fn evil() { let _ = s::fs::read(\"x\"); }\n");
        }
        fs::write(module_dir.join("mod.rs"), body).expect("write mod.rs");
    }
    let out = run_spawn_check("p2-9-cross-file", &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "20-level cross-file alias chain must resolve beyond the old 16-round cap: {stderr}"
    );
    assert!(stderr.contains("std::fs"), "{stderr}");
    let _ = fs::remove_dir_all(&dir);
}
