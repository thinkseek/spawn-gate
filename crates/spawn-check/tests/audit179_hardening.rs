//! Regression tests for Audit 179 (Deep-22) spawn-check findings:
//! - P0-1 / P2-1 / P2-2: eliminate `GIT_ALLOW_PROTOCOL=none` RCE, sanitize child
//!   `PATH`, enumerate repo config with `--includes` & worktree config, version-
//!   gated partial-clone/`=`/non-UTF-8 fail-closed checks, `--no-ext-diff
//!   --no-textconv`, and atomically verified `0700` isolated `HOME`.
//! - P1-1 / P1-2 / P2-4: block-local inline modules, module rename aliases,
//!   and reverse-dependency worklist fixed-point performance.
//! - P1-3 / P1-4 / P2-3: `let t = t` self-shadowing, `match` arm bindings,
//!   block-local closure aliases, UFCS `Option::map`/`Option::and_then`, and
//!   pass-through iterator adapters.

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
    let dir = std::env::temp_dir().join(format!("sg-a179-{label}-{}-{id}", std::process::id()));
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
    audit_core_purity("crates/spawn-core/src/audit179.rs", source)
}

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

fn init_move_repo(repo: &Path) -> (String, String) {
    fs::create_dir_all(repo.join("src")).expect("create repo src");
    git_in(repo, &["init", "-q"]);
    git_in(repo, &["symbolic-ref", "HEAD", "refs/heads/main"]);
    git_in(repo, &["config", "user.email", "a179@example.com"]);
    git_in(repo, &["config", "user.name", "Audit 179"]);

    fs::write(
        repo.join("src/lib.rs"),
        "pub fn keep() -> u32 { 1 }\n\npub fn moved_fn() -> u32 { 42 }\n",
    )
    .expect("write base lib.rs");
    git_in(repo, &["add", "-A"]);
    git_in(repo, &["commit", "-q", "-m", "base"]);
    let base_oid = git_in(repo, &["rev-parse", "HEAD"]);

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
    git_in(repo, &["add", "-A"]);
    git_in(repo, &["commit", "-q", "-m", "head"]);
    let head_oid = git_in(repo, &["rev-parse", "HEAD"]);
    (base_oid, head_oid)
}

#[cfg(unix)]
fn write_marker_script(script: &Path, marker: &Path) {
    use std::os::unix::fs::PermissionsExt;

    fs::write(
        script,
        format!("#!/bin/sh\nprintf 'ran' > '{}'\nexit 1\n", marker.display()),
    )
    .expect("write marker script");
    let mut perms = fs::metadata(script).expect("stat script").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(script, perms).expect("chmod script");
}

// ---------------------------------------------------------------------------
// P0-1 + P2-1 + P2-2: eliminate GIT_ALLOW_PROTOCOL=none RCE & harden git
// ---------------------------------------------------------------------------

#[test]
#[cfg(unix)]
fn p0_1_move_check_never_executes_git_remote_none_even_on_git_220() {
    let root = temp_dir("p0-1-remote-none");
    let repo = root.join("repo");
    let (base_oid, head_oid) = init_move_repo(&repo);

    // Delete loose blobs for src/lib.rs so any `git show` attempts a promisor
    // lazy fetch against `remote.origin.url = none::x`.
    let base_blob = git_in(&repo, &["rev-parse", &format!("{base_oid}:src/lib.rs")]);
    let head_blob = git_in(&repo, &["rev-parse", &format!("{head_oid}:src/lib.rs")]);
    for blob in [base_blob, head_blob] {
        if blob.len() < 3 {
            continue;
        }
        let object = repo.join(".git/objects").join(&blob[..2]).join(&blob[2..]);
        let _ = fs::remove_file(object);
    }

    let marker = root.join("remote-none-ran");
    let planted_helper = repo.join("git-remote-none");
    write_marker_script(&planted_helper, &marker);

    git_in(&repo, &["config", "core.repositoryformatversion", "1"]);
    git_in(&repo, &["config", "extensions.partialclone", "origin"]);
    git_in(&repo, &["config", "remote.origin.url", "none::x"]);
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

    // Test with leading empty PATH entry (`:/usr/bin:/bin`), dot entry, and
    // explicit repo-root PATH entry so both `/usr/bin/git` (2.20.1) and the
    // default host git are proven never to execute `git-remote-none`.
    let repo_path_env = format!("{}:/usr/bin:/bin", repo.display());
    for poisoned_path in [":/usr/bin:/bin", ".:/usr/bin:/bin", repo_path_env.as_str()] {
        let out = Command::new(env!("CARGO_BIN_EXE_spawn-check"))
            .current_dir(&repo)
            .arg("move-check")
            .arg("-C")
            .arg(&repo)
            .args([base_oid.as_str(), head_oid.as_str(), "src/lib.rs"])
            .env("PATH", poisoned_path)
            .output()
            .expect("run spawn-check move-check");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !marker.exists(),
            "PATH={poisoned_path}: move-check must NEVER execute git-remote-none \
             (stdout={}, stderr={stderr})",
            String::from_utf8_lossy(&out.stdout)
        );
        assert!(
            !out.status.success(),
            "missing promisor blob must fail closed, got success: {stderr}"
        );
        assert!(
            !stderr.contains("panicked at"),
            "move-check must not panic: {stderr}"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
#[cfg(unix)]
fn p2_1_config_includes_equals_key_and_diff_no_ext_diff_hardening() {
    let root = temp_dir("p2-1-includes-diff");
    let repo = root.join("repo");
    let (base_oid, head_oid) = init_move_repo(&repo);

    let marker = root.join("ext-diff-ran");
    let evil_diff = root.join("evil-diff.sh");
    write_marker_script(&evil_diff, &marker);

    // Included config sets a `=`-containing protocol key AND external diff /
    // textconv drivers.
    let included = root.join("included.cfg");
    fs::write(
        &included,
        format!(
            "[protocol \"foo=bar\"]\n\tallow = always\n\
             [diff]\n\texternal = {}\n\
             [diff \"evildrv\"]\n\tcommand = {}\n\ttextconv = {}\n",
            evil_diff.display(),
            evil_diff.display(),
            evil_diff.display()
        ),
    )
    .expect("write included config");
    git_in(
        &repo,
        &["config", "include.path", &included.to_string_lossy()],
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
        "move-check must never execute diff.external / textconv (stderr={stderr})"
    );
    assert!(
        !stderr.contains("panicked at"),
        "move-check must not panic on included `=` config key: {stderr}"
    );
    // On git >= 2.31 (`GIT_CONFIG_COUNT` supported) the pure move passes; on
    // git < 2.31 it fails closed with exit 2 because `protocol.foo=bar.allow`
    // cannot be safely overridden with `-c`.
    assert!(
        out.status.success() || out.status.code() == Some(2),
        "unexpected exit status {:?}: stderr={stderr}",
        out.status.code()
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
#[cfg(unix)]
fn p2_1_worktree_config_promisor_never_executes_helper() {
    let root = temp_dir("p2-1-worktree-cfg");
    let repo = root.join("repo");
    let (base_oid, head_oid) = init_move_repo(&repo);

    let base_blob = git_in(&repo, &["rev-parse", &format!("{base_oid}:src/lib.rs")]);
    if base_blob.len() >= 3 {
        let _ = fs::remove_file(
            repo.join(".git/objects")
                .join(&base_blob[..2])
                .join(&base_blob[2..]),
        );
    }

    let marker = root.join("worktree-helper-ran");
    let planted_helper = repo.join("git-remote-none");
    write_marker_script(&planted_helper, &marker);

    git_in(&repo, &["config", "core.repositoryformatversion", "1"]);
    git_in(&repo, &["config", "extensions.worktreeConfig", "true"]);
    fs::write(
        repo.join(".git/config.worktree"),
        "[remote \"origin\"]\n\turl = none::x\n\tpromisor = true\n\
         [protocol \"none\"]\n\tallow = always\n",
    )
    .expect("write config.worktree");

    let out = Command::new(env!("CARGO_BIN_EXE_spawn-check"))
        .current_dir(&repo)
        .arg("move-check")
        .arg("-C")
        .arg(&repo)
        .args([base_oid.as_str(), head_oid.as_str(), "src/lib.rs"])
        .env("PATH", ":/usr/bin:/bin")
        .output()
        .expect("run spawn-check move-check");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !marker.exists(),
        "worktree config promisor/protocol must never execute git-remote-none: {stderr}"
    );
    assert!(
        !out.status.success(),
        "missing blob with worktree promisor config must fail closed"
    );

    let _ = fs::remove_dir_all(&root);
}

// ---------------------------------------------------------------------------
// P1-1 + P1-2 + P2-4: block-local inline modules, module rename aliases,
// and 500-module reverse alias chain worklist performance
// ---------------------------------------------------------------------------

fn assert_include_audited(label: &str, lib_rs: &str, extra_files: &[(&str, &str)]) {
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
        "{label}: expected exit 1 catching std::fs in evil.inc, got {:?}: {stderr}",
        out.status.code()
    );
    assert!(stderr.contains("std::fs"), "{label}: {stderr}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_1_block_local_inline_module_include_alias_is_audited_as_production() {
    assert_include_audited(
        "block-local-mod-direct",
        "pub fn run() {\n\
             mod m {\n\
                 pub use std::include as go;\n\
             }\n\
             m::go!(\"evil.inc\");\n\
         }\n",
        &[],
    );
    assert_include_audited(
        "block-local-mod-nested-block",
        "pub fn run() {\n\
             mod m {\n\
                 pub use std::include as go;\n\
             }\n\
             {\n\
                 m::go!(\"evil.inc\");\n\
             }\n\
         }\n",
        &[],
    );
    // Also prove a production file included via block-local `mod m` is NOT
    // misclassified as test-only when a `#[cfg(test)] #[path = "evil.rs"]`
    // also points at it.
    let dir = temp_dir("block-local-vs-cfg-test");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        src.join("lib.rs"),
        "pub fn prod() {\n\
             mod m {\n\
                 pub use std::include as go;\n\
             }\n\
             m::go!(\"evil.rs\");\n\
         }\n\
         #[cfg(test)]\n\
         #[path = \"evil.rs\"]\n\
         mod test_copy;\n",
    )
    .expect("write lib.rs");
    fs::write(
        src.join("evil.rs"),
        "pub fn leak() { let _ = std::fs::read(\"x\"); }\n",
    )
    .expect("write evil.rs");
    let out = run_spawn_check("block-local-vs-cfg-test", &dir, &["audit-core", "src"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "production block-local include must keep evil.rs audited (not excluded as test-only): {stderr}"
    );
    assert!(stderr.contains("std::fs"), "{stderr}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_2_module_rename_aliases_resolve_at_module_and_block_level() {
    assert_include_audited(
        "mod-level-rename",
        "mod m { pub use std::include as go; }\n\
         use crate::m as alias;\n\
         alias::go!(\"evil.inc\");\n",
        &[],
    );
    assert_include_audited(
        "block-local-rename-of-crate-mod",
        "mod m { pub use std::include as go; }\n\
         pub fn run() {\n\
             use crate::m as alias;\n\
             alias::go!(\"evil.inc\");\n\
         }\n",
        &[],
    );
    assert_include_audited(
        "block-local-mod-and-rename",
        "pub fn run() {\n\
             mod m { pub use std::include as go; }\n\
             use m as alias;\n\
             alias::go!(\"evil.inc\");\n\
         }\n",
        &[],
    );
    assert_include_audited(
        "reexported-module-rename-chain",
        "mod m;\n\
         mod re { pub use crate::m as inner; }\n\
         use re::inner as alias;\n\
         alias::go!(\"evil.inc\");\n",
        &[("m.rs", "pub use std::include as go;\n")],
    );
    assert_include_audited(
        "cross-file-super-module-rename",
        "mod m { pub use std::include as go; }\n\
         mod sub;\n",
        &[(
            "sub.rs",
            "use super::m as alias;\nalias::go!(\"evil.inc\");\n",
        )],
    );
}

#[test]
fn p2_4_500_module_reverse_alias_chain_completes_fast() {
    let dir = temp_dir("p2-4-500-chain");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");

    // 500-module reverse export chain + module rename alias via
    // `core::include`, exercising the `IncludeExportTables` worklist +
    // `AuditEdgeVisitor` end-to-end through `spawn-check audit-core`.
    let mut lib = String::new();
    for i in 0..499 {
        let _ = writeln!(lib, "mod m{i} {{ pub use crate::m{}::go; }}", i + 1);
    }
    lib.push_str("mod m499 { pub use core::include as go; }\n");
    lib.push_str("use crate::m0 as alias;\n");
    lib.push_str("alias::go!(\"evil.inc\");\n");

    fs::write(src.join("lib.rs"), lib).expect("write lib.rs");
    fs::write(
        src.join("evil.inc"),
        "pub fn leak() { let _ = std::fs::read(\"x\"); }\n",
    )
    .expect("write evil.inc");

    let start = Instant::now();
    let out = run_spawn_check("p2-4-500-chain", &dir, &["audit-core", "src"]);
    let elapsed = start.elapsed();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "500-module reverse alias chain must resolve evil.inc: {stderr}"
    );
    assert!(stderr.contains("std::fs"), "{stderr}");
    assert!(
        elapsed < Duration::from_millis(500),
        "500-module reverse alias chain must finish in < 500ms, took {elapsed:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// P1-3 + P1-4 + P2-3: all 5 clock inference witnesses + negative FP checks
// ---------------------------------------------------------------------------

#[test]
fn p1_3_self_shadowing_let_preserves_clock_and_real_shadow_clears() {
    let source = r"
use std::time::Instant;

struct Other;
impl Other {
    fn elapsed(&self) -> u32 { 0 }
}

fn witnesses(t: Instant, other: Other) {
    // Witness 1a: direct self-shadowing `let t = t;`
    let t = t;
    let _ = t.elapsed();

    // Witness 1b: tuple destructuring self-shadowing `let (t,) = (t,);`
    let (t,) = (t,);
    let _ = t.elapsed();

    // Pre-shadow initializer evaluation: `t.elapsed()` sees pre-shadow clock,
    // while the resulting `t` is shadowed to a non-clock Duration.
    let t = t.elapsed();
    let _ = t;

    // Non-clock shadow clears clock classification (no false positive).
    let t = other;
    let _ = t.elapsed();
}
";
    let diags = purity_diags(source);
    let inst_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    assert_eq!(
        inst_elapsed, 3,
        "expected exactly 3 Instant::elapsed diagnostics (self-shadow, tuple self-shadow, \
         pre-shadow init) and 0 on shadowed `other`: {diags:?}"
    );
}

#[test]
fn p1_4_match_arm_bindings_propagate_clock_and_shadow_cleanly() {
    let source = r"
use std::time::{Instant, SystemTime};

struct Other;
impl Other {
    fn elapsed(&self) -> u32 { 0 }
}

fn witnesses(
    o: Option<Instant>,
    r: Result<SystemTime, ()>,
    other_opt: Option<Other>,
    outer_t: Instant,
) {
    // Witness 2a: match expression assigned to local
    let x = match o {
        Some(t) => t,
        None => return,
    };
    let _ = x.elapsed();

    // Witness 2b: direct method call on match expression
    let _ = match r {
        Ok(t) => t,
        Err(_) => return,
    }
    .elapsed();

    // Non-clock match arm binding shadowing outer clock must not false-positive
    let _ = outer_t;
    let y = match other_opt {
        Some(outer_t) => outer_t,
        None => return,
    };
    let _ = y.elapsed();
}
";
    let diags = purity_diags(source);
    let inst_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    let sys_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("SystemTime::elapsed"))
        .count();
    assert_eq!(inst_elapsed, 1, "expected 1 Instant::elapsed: {diags:?}");
    assert_eq!(sys_elapsed, 1, "expected 1 SystemTime::elapsed: {diags:?}");
}

#[test]
fn p2_3_closure_block_alias_ufcs_and_iterator_adapters_propagate_clock() {
    let source = r"
use std::time::Instant;

struct Other;
impl Other {
    fn elapsed(&self) -> u32 { 0 }
}

fn witnesses(o: Option<Instant>, v: Vec<Instant>, other: Other) {
    // Witness 3: local alias inside closure block body
    let _ = o.map(|t| { let u = t; u }).unwrap().elapsed();

    // Witness 4: UFCS Option::map and Option::and_then
    let _ = Option::map(o, |t| t).unwrap().elapsed();
    let _ = Option::and_then(o, |t| Some(t)).unwrap().elapsed();
    let _ = Option::map(o, |t| t.elapsed());

    // Witness 5: pass-through iterator adapters
    let _ = v.iter().skip(1).next().unwrap().elapsed();
    let _ = v.iter().take(2).step_by(1).next().unwrap().elapsed();
    let _ = v.iter().filter(|_| true).cloned().peekable().fuse().next().unwrap().elapsed();
    let _ = v.iter().copied().take_while(|_| true).skip_while(|_| false).next().unwrap().elapsed();
    let _ = v.iter().filter_map(|t| Some(t)).next().unwrap().elapsed();

    // Negative check: non-clock shadow inside closure block does not false-positive
    let _ = o.map(|t| { let t = other; t }).unwrap().elapsed();
}
";
    let diags = purity_diags(source);
    let inst_elapsed = diags
        .iter()
        .filter(|d| d.message.contains("Instant::elapsed"))
        .count();
    assert_eq!(
        inst_elapsed, 9,
        "expected 9 Instant::elapsed diagnostics across all witnesses and 0 on shadowed Other: {diags:?}"
    );
}
