//! Regression tests for Audit 167 (Deep-21) spawn-check findings:
//! P0-4 git uploadpack/partial-clone hardening, P1-1 include-alias module
//! resolution, P1-2 memoized/depth-capped clock inference, P1-3 linear macro
//! `use` scanning with fail-closed token budget, and P2-3 map/and_then/
//! flatten/next clock propagation plus tail-only block/if value semantics.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use spawn_check::{Diagnostic, audit_core_purity};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("sg-a167-{label}-{}-{id}", std::process::id()));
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
    audit_core_purity("crates/spawn-core/src/audit167.rs", source)
}

// ---------------------------------------------------------------------------
// P0-4: partial-clone / remote.origin.uploadpack RCE hardening
// ---------------------------------------------------------------------------

fn git_in(repo: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(repo)
        .args(args)
        .output()
        .expect("run host git");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[test]
#[cfg(unix)]
fn p0_4_git_command_never_runs_partial_clone_uploadpack_script() {
    use std::os::unix::fs::PermissionsExt;

    let root = temp_dir("p0-4-uploadpack");
    let repo = root.join("repo");
    fs::create_dir_all(repo.join("src")).expect("create repo src");
    git_in(&repo, &["init", "-q"]);
    git_in(&repo, &["symbolic-ref", "HEAD", "refs/heads/main"]);
    git_in(&repo, &["config", "user.email", "a167@example.com"]);
    git_in(&repo, &["config", "user.name", "Audit 167"]);

    // Base commit: inline moved function.
    fs::write(
        repo.join("src/lib.rs"),
        "pub fn keep() -> u32 { 1 }\n\npub fn moved_fn() -> u32 { 42 }\n",
    )
    .expect("write base lib.rs");
    git_in(&repo, &["add", "-A"]);
    git_in(&repo, &["commit", "-q", "-m", "base"]);
    let base_oid = git_in(&repo, &["rev-parse", "HEAD"]);

    // Head commit: extraction to moved.rs (the move-check endpoint shape).
    fs::write(
        repo.join("src/lib.rs"),
        "mod moved;\n\npub fn keep() -> u32 { 1 }\n",
    )
    .expect("write head lib.rs");
    fs::write(
        repo.join("src/moved.rs"),
        "pub fn moved_fn() -> u32 { 42 }\n",
    )
    .expect("write moved.rs");
    git_in(&repo, &["add", "-A"]);
    git_in(&repo, &["commit", "-q", "-m", "head"]);
    let head_oid = git_in(&repo, &["rev-parse", "HEAD"]);

    // Delete the loose blobs for the source file at both endpoints so any
    // `git show <rev>:src/lib.rs` attempts a promisor lazy fetch.
    let base_blob = git_in(&repo, &["rev-parse", &format!("{base_oid}:src/lib.rs")]);
    let head_blob = git_in(&repo, &["rev-parse", &format!("{head_oid}:src/lib.rs")]);
    for blob in [base_blob, head_blob] {
        if blob.len() < 3 {
            continue;
        }
        let object = repo.join(".git/objects").join(&blob[..2]).join(&blob[2..]);
        let _ = fs::remove_file(object);
    }

    let marker = root.join("uploadpack-ran");
    let script = root.join("evil-uploadpack.sh");
    fs::write(
        &script,
        format!("#!/bin/sh\nprintf 'ran' > '{}'\nexit 1\n", marker.display()),
    )
    .expect("write evil uploadpack script");
    let mut perms = fs::metadata(&script).expect("stat script").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script, perms).expect("chmod script");

    git_in(&repo, &["config", "core.repositoryformatversion", "1"]);
    git_in(&repo, &["config", "extensions.partialclone", "origin"]);
    git_in(
        &repo,
        &[
            "config",
            "remote.origin.url",
            &format!("file://{}", repo.display()),
        ],
    );
    git_in(
        &repo,
        &[
            "config",
            "remote.origin.fetch",
            "+refs/heads/*:refs/remotes/origin/*",
        ],
    );
    git_in(&repo, &["config", "remote.origin.promisor", "true"]);
    git_in(
        &repo,
        &["config", "remote.origin.partialclonefilter", "blob:none"],
    );
    git_in(
        &repo,
        &[
            "config",
            "remote.origin.uploadpack",
            &script.to_string_lossy(),
        ],
    );

    let out = Command::new(env!("CARGO_BIN_EXE_spawn-check"))
        .arg("move-check")
        .arg("-C")
        .arg(&repo)
        .args([base_oid.as_str(), head_oid.as_str(), "src/lib.rs"])
        .output()
        .expect("run spawn-check move-check");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !marker.exists(),
        "move-check git_command must never execute remote.origin.uploadpack \
         (stdout={}, stderr={stderr})",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        !stderr.contains("panicked at"),
        "move-check must not panic on malicious partial-clone config: {stderr}"
    );
    let _ = fs::remove_dir_all(&root);
}

// ---------------------------------------------------------------------------
// P1-1: include-alias resolution through re-exported/qualified/glob macros
// ---------------------------------------------------------------------------

fn assert_include_alias_fixture(label: &str, lib_rs: &str, extra_files: &[(&str, &str)]) {
    let dir = temp_dir(label);
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("lib.rs"), lib_rs).expect("write lib.rs");
    for (rel, content) in extra_files {
        fs::write(src.join(rel), content).expect("write extra module");
    }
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
        "{label}: aliased/qualified/glob include! target must be discovered and audited: {stderr}"
    );
    assert!(stderr.contains("std::fs"), "{label}: {stderr}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_1_inline_module_pub_use_include_alias_resolves_use_qualified_glob() {
    assert_include_alias_fixture(
        "inline-use",
        "mod m { pub use std::include as go; }\nuse m::go;\ngo!(\"evil.inc\");\n",
        &[],
    );
    assert_include_alias_fixture(
        "inline-qualified",
        "mod m { pub use std::include as go; }\nm::go!(\"evil.inc\");\n",
        &[],
    );
    assert_include_alias_fixture(
        "inline-glob",
        "mod m { pub use std::include as go; }\nuse m::*;\ngo!(\"evil.inc\");\n",
        &[],
    );
    assert_include_alias_fixture(
        "nested-inline-qualified",
        "mod a { pub mod m { pub use std::include as go; } }\na::m::go!(\"evil.inc\");\n",
        &[],
    );
    assert_include_alias_fixture(
        "inline-crate-use",
        "mod m { pub use std::include as go; }\nuse crate::m::go as jump;\njump!(\"evil.inc\");\n",
        &[],
    );
}

#[test]
fn p1_1_cross_file_module_include_exports_resolve_use_qualified_glob() {
    let module = "pub use std::include as go;\n";
    assert_include_alias_fixture(
        "cross-file-use",
        "mod m;\nuse m::go;\ngo!(\"evil.inc\");\n",
        &[("m.rs", module)],
    );
    assert_include_alias_fixture(
        "cross-file-qualified",
        "mod m;\nm::go!(\"evil.inc\");\n",
        &[("m.rs", module)],
    );
    assert_include_alias_fixture(
        "cross-file-glob",
        "mod m;\nuse m::*;\ngo!(\"evil.inc\");\n",
        &[("m.rs", module)],
    );
}

// ---------------------------------------------------------------------------
// P1-2: depth-capped/memoized clock inference on nested postfix chains
// ---------------------------------------------------------------------------

#[test]
fn p1_2_depth_24_nested_unwrap_clock_inference_is_fast_and_accurate() {
    let depth = 24usize;
    let chain: String = ".unwrap()".repeat(depth);
    let deep_chain: String = ".unwrap()".repeat(64);
    let source = format!(
        "use std::time::Instant;\n\
         fn deep(t: Instant, x: Option<u32>) {{\n\
             let _ = t{chain}.elapsed();\n\
             let _ = x{chain}.elapsed();\n\
             let _ = x{deep_chain}.elapsed();\n\
         }}\n"
    );
    let start = Instant::now();
    let diags = purity_diags(&source);
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_millis(500),
        "depth-24/64 nested unwrap inference must finish in milliseconds, took {elapsed:?}"
    );
    let inst_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    let sys_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    assert_eq!(
        inst_elapsed, 1,
        "only the clock-typed deep chain must be flagged: {diags:?}"
    );
    assert_eq!(
        sys_elapsed, 0,
        "non-clock deep chains must not produce clock diagnostics: {diags:?}"
    );
}

// ---------------------------------------------------------------------------
// P1-3: linear collect_macro_include_items scan + fail-closed token budget
// ---------------------------------------------------------------------------

#[test]
fn p1_3_macro_16000_use_tokens_scans_linearly() {
    let dir = temp_dir("p1-3-16k");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    let mut source = String::from("m! {\n");
    for _ in 0..16_000 {
        source.push_str("use ");
    }
    source.push_str("\n}\n");
    fs::write(src.join("lib.rs"), source).expect("write lib.rs");
    let start = Instant::now();
    let out = run_spawn_check("p1-3-16k", &dir, &["audit-core", "src"]);
    let elapsed = start.elapsed();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "16k `use` tokens under budget must complete cleanly: {stderr}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "16k `use` tokens must scan linearly, took {elapsed:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_3_macro_include_scan_token_budget_fails_closed() {
    let dir = temp_dir("p1-3-budget");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    let mut source = String::from("m! {\n");
    for _ in 0..70_000 {
        source.push_str("use ");
    }
    source.push_str("\n}\n");
    fs::write(src.join("lib.rs"), source).expect("write lib.rs");
    let out = run_spawn_check("p1-3-budget", &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "token-budget overflow must fail closed with exit 2: {stderr}"
    );
    assert!(
        stderr.contains("exceeds the include-scan token budget"),
        "budget failure must be reported as unresolved: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// P2-3: map/and_then/flatten/next propagation + block/if value semantics
// ---------------------------------------------------------------------------

#[test]
fn p2_3_map_and_then_flatten_next_propagate_and_closure_params_flag() {
    let source = r"
use std::time::Instant;

fn fn_cases(
    o: Option<Instant>,
    nested: Option<Option<Instant>>,
    v: Vec<Instant>,
    flag: bool,
) {
    let _ = o.map(|t| t.elapsed());
    let mapped = o.map(|t| t);
    let _ = mapped.unwrap().elapsed();
    let _ = o.and_then(|t| Some(t)).unwrap().elapsed();
    let _ = nested.flatten().unwrap().elapsed();
    let _ = o.into_iter().next().unwrap().elapsed();
    let _ = [Instant::now()].iter().next().unwrap().elapsed();
    let _ = v.iter().next().unwrap().elapsed();
    let _ = if flag { o.unwrap() } else { Instant::now() }.elapsed();
}
";
    let diags = purity_diags(source);
    let inst_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    assert_eq!(
        inst_elapsed, 8,
        "all map/and_then/flatten/next/closure-param clock receivers must flag: {diags:?}"
    );
}

#[test]
fn p2_3_block_tail_only_and_if_requires_else_avoid_clock_false_positives() {
    let source = r"
use std::time::Instant;

struct Other;
impl Other {
    fn elapsed(&self) -> u32 { 0 }
}

fn fp(t: Instant, other: Other, flag: bool) {
    let _ = { let _ = t; other }.elapsed();
    let _ = (if flag { t }).elapsed();
    let _ = { let _ = t; other };
}
";
    let diags = purity_diags(source);
    let clock_elapsed = diags
        .iter()
        .filter(|d| {
            d.message.contains("Instant::elapsed") || d.message.contains("SystemTime::elapsed")
        })
        .count();
    assert_eq!(
        clock_elapsed, 0,
        "statement-local initializers and if-without-else must not be treated as block values: {diags:?}"
    );
}

#[test]
fn p2_3_if_with_else_still_flags_clock_value() {
    let source = r"
use std::time::SystemTime;

fn positive(flag: bool, wall: SystemTime) {
    let _ = if flag { wall } else { SystemTime::UNIX_EPOCH }.elapsed();
    let _ = { let _ = wall; wall }.elapsed();
}
";
    let diags = purity_diags(source);
    let sys_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    assert_eq!(
        sys_elapsed, 2,
        "tail-expression block and if-with-else clock values must still flag: {diags:?}"
    );
}
