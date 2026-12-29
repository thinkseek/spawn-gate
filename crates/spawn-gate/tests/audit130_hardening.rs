//! Regression tests for Audit 130 findings:
//! candidate-added quorum over base stages, repo-local git config/hook RCE,
//! skip-worktree/assume-unchanged index flags, tracked non-prod move
//! laundering, stale artifact overwrite on early rejections, non-git-base
//! verify trust hardening, and non-UTF-8 path fail-closed parsing.

#![forbid(unsafe_code)]
#![allow(clippy::format_collect)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
    repo: PathBuf,
    out: PathBuf,
}

impl Fixture {
    fn new(label: &str, init_git: bool) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("sg-a130-{label}-{}-{id}", std::process::id()));
        let repo = root.join("repo");
        let out = root.join("out");
        fs::create_dir_all(&repo).expect("create repo");
        fs::create_dir_all(&out).expect("create out");
        let fx = Self { root, repo, out };
        if init_git {
            fx.git(&["init", "-q"]);
            fx.git(&["symbolic-ref", "HEAD", "refs/heads/main"]);
            fx.git(&["config", "user.email", "gate-test@example.com"]);
            fx.git(&["config", "user.name", "Gate Test"]);
        }
        fx
    }

    fn write(&self, rel: &str, content: &str) {
        let path = self.repo.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, content).expect("write fixture");
    }

    fn write_out(&self, rel: &str, content: &str) -> PathBuf {
        let path = self.out.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create out parent");
        }
        fs::write(&path, content).expect("write out fixture");
        path
    }

    fn git(&self, args: &[&str]) {
        let out = Command::new("git")
            .current_dir(&self.repo)
            .args(args)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn commit(&self, message: &str) {
        self.git(&["add", "-A"]);
        self.git(&["commit", "-q", "-m", message]);
    }

    fn verify(&self, extra: &[&str]) -> Output {
        let bin = env!("CARGO_BIN_EXE_spawn-gate");
        let workspace = self.repo.to_string_lossy().into_owned();
        let manifest = self.repo.join("gate.toml");
        let manifest = manifest.to_string_lossy().into_owned();
        let mut args: Vec<&str> = vec![
            "verify",
            "--workspace",
            &workspace,
            "--manifest",
            &manifest,
            "--json",
        ];
        args.extend(extra);
        Command::new(bin)
            .current_dir(&self.repo)
            .args(&args)
            .output()
            .expect("run spawn-gate verify")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn exit_code(out: &Output) -> i32 {
    out.status.code().unwrap_or(-1)
}

fn stdout_json(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|err| {
        panic!(
            "parse verify JSON: {err}; stdout={}; stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

// P0-1: candidate-added quorum referencing base stages is rejected.
#[test]
fn audit130_candidate_added_quorum_over_base_stages_rejected() {
    let fx = Fixture::new("quorum", true);
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "q"
[[stage]]
id = "bad1"
cmd = ["/bin/false"]
[[stage]]
id = "fake_ok"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "q"
[[stage]]
id = "bad1"
cmd = ["/bin/false"]
[[stage]]
id = "fake_ok"
cmd = ["/bin/true"]
[[stage]]
id = "agg"
kind = "judge"
depends_on = ["bad1", "fake_ok"]
builtin = "pass"
[stage.quorum]
required = 1
stages = ["bad1", "fake_ok"]
"#,
    );
    fx.commit("feat: add quorum aggregator");

    let out = fx.verify(&["--git-base", "HEAD~1"]);
    assert_eq!(exit_code(&out), 1, "must reject fail-closed");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("candidate-added stage `agg`") && stderr.contains("bad1"),
        "stderr: {stderr}"
    );
    let json = stdout_json(&out);
    assert!(
        json["violations"]
            .as_array()
            .is_some_and(|v| v.iter().any(|row| row["rule"] == "manifest-stage-contract")),
        "json: {json}"
    );
}

// P1-2: skip-worktree index flag hides a modified tracked/protected file.
#[test]
fn audit130_skip_worktree_tracked_file_rejected_by_verify() {
    let fx = Fixture::new("skip-worktree", true);
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.write("src/protected.rs", "pub fn original() {}\n");
    fx.commit("base");

    fx.write("src/protected.rs", "pub fn tampered() {}\n");
    fx.git(&["update-index", "--skip-worktree", "src/protected.rs"]);
    let out = fx.verify(&["--git-base", "HEAD"]);
    assert_ne!(exit_code(&out), 0, "skip-worktree must be rejected");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("hidden index flag") && stderr.contains("skip-worktree"),
        "stderr: {stderr}"
    );
}

// P2-2: non-UTF-8 untracked path and static-check paths stage fail closed.
#[cfg(unix)]
#[test]
fn audit130_non_utf8_paths_fail_closed_in_verify_and_static_check() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let fx = Fixture::new("non-utf8", true);
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");
    fs::create_dir_all(fx.repo.join("src")).unwrap();
    let bad_name = OsString::from_vec(b"evil\xff.rs".to_vec());
    fs::write(fx.repo.join("src").join(&bad_name), b"pub fn evil() {}\n").unwrap();

    let out = fx.verify(&["--git-base", "HEAD"]);
    assert_ne!(exit_code(&out), 0, "non-UTF-8 path must fail closed");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("non-UTF-8"), "stderr: {stderr}");

    let changed_nul = fx.out.join("changed.nul");
    fs::write(&changed_nul, b"src/ok.rs\0src/\xffevil.rs\0").unwrap();
    let protected = fx.out.join("protected");
    fs::write(&protected, b"").unwrap();
    let err = spawn_gate::run_static_checks(
        spawn_gate::StaticCheckStage::Paths,
        &spawn_gate::StaticCheckInput {
            changed_nul_path: Some(&changed_nul),
            protected_path: Some(&protected),
            ..Default::default()
        },
    )
    .expect_err("non-UTF-8 changed-nul record must fail closed");
    assert!(err.contains("not valid UTF-8"), "err: {err}");
}

// P1-4: early exit-1 trust/preflight/dry-run rejections overwrite stale
// ACCEPTED artifacts.
#[test]
fn audit130_early_rejections_overwrite_stale_accepted_artifacts() {
    let stale_md = "<!-- spawn-ab-pr-gate -->\n# Spawn A/B PR Gate — ✅ **ACCEPTED**\n";
    let stale_verdict = r#"{"ab_verdict":"accepted","overall":"passed"}"#;

    let assert_overwritten = |out: Output, label: &str, md_path: &Path, verdict_path: &Path| {
        assert_eq!(
            exit_code(&out),
            1,
            "{label}: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let md = fs::read_to_string(md_path).expect("read md");
        assert!(
            !md.contains("ACCEPTED"),
            "{label}: stale ACCEPTED survived:\n{md}"
        );
        assert!(md.contains("REJECTED"), "{label}: md:\n{md}");
        let verdict_raw = fs::read_to_string(verdict_path).expect("read verdict");
        let verdict: Value = serde_json::from_str(&verdict_raw).expect("valid verdict json");
        assert!(
            verdict["violations"]
                .as_array()
                .is_some_and(|rows| !rows.is_empty()),
            "{label}: stale verdict survived: {verdict_raw}"
        );
    };

    // 1. Trust overlay rejection.
    let fx = Fixture::new("early-overlay", false);
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "build"
cmd = ["/bin/true"]
"#,
    );
    let floor = fx.write_out(
        "floor.json",
        r#"{"protected_paths":[],"min_sandbox":"strict","require_static_audit":false,"forbid_empty_tests":false,"max_timeout_s":3600}"#,
    );
    let md = fx.write_out("overlay.md", stale_md);
    let verdict = fx.write_out("overlay.json", stale_verdict);
    let out = fx.verify(&[
        "--trust-floor",
        floor.to_str().unwrap(),
        "--md-out",
        md.to_str().unwrap(),
        "--verdict-out",
        verdict.to_str().unwrap(),
    ]);
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("trust overlay rejected"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_overwritten(out, "overlay", &md, &verdict);

    // 2. Pre-flight trust rejection (protected_paths requires an audit anchor).
    let fx = Fixture::new("early-preflight", false);
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[trust_floor]
protected_paths = ["protected/**"]
[[stage]]
id = "build"
cmd = ["/bin/true"]
"#,
    );
    let changed = fx.write_out("changed.txt", "src/a.rs\n");
    let md = fx.write_out("preflight.md", stale_md);
    let verdict = fx.write_out("preflight.json", stale_verdict);
    let out = fx.verify(&[
        "--changed",
        changed.to_str().unwrap(),
        "--md-out",
        md.to_str().unwrap(),
        "--verdict-out",
        verdict.to_str().unwrap(),
    ]);
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("trust floor rejected pipeline"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_overwritten(out, "preflight", &md, &verdict);

    // 3. Dry-run protected-path rejection.
    let fx = Fixture::new("early-dryrun", false);
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[trust_floor]
protected_paths = ["protected/**"]
[[stage]]
id = "audit"
kind = "static_audit"
builtin = "static_audit"
"#,
    );
    let changed = fx.write_out("changed.txt", "protected/x.rs\n");
    let md = fx.write_out("dryrun.md", stale_md);
    let verdict = fx.write_out("dryrun.json", stale_verdict);
    let out = fx.verify(&[
        "--changed",
        changed.to_str().unwrap(),
        "--dry-run",
        "--md-out",
        md.to_str().unwrap(),
        "--verdict-out",
        verdict.to_str().unwrap(),
    ]);
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("static_audit rejected"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_overwritten(out, "dryrun", &md, &verdict);
}

// P1-5: non-git-base verify trust hardening.
#[test]
fn audit130_non_git_base_verify_trust_boundary_hardened() {
    // 1. Implicit HEAD anchoring preserves the committed trust floor when the
    // candidate strips [trust_floor] in the working tree.
    let fx = Fixture::new("implicit-head", true);
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[trust_floor]
protected_paths = ["secret/**"]
[[stage]]
id = "audit"
kind = "static_audit"
builtin = "static_audit"
"#,
    );
    fx.commit("base");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "audit"
kind = "static_audit"
builtin = "static_audit"
"#,
    );
    let changed = fx.write_out("changed.txt", "secret/token.txt\n");
    let floor = fx.write_out(
        "floor.json",
        r#"{"protected_paths":[],"min_sandbox":"none","require_static_audit":false,"forbid_empty_tests":false,"max_timeout_s":3600}"#,
    );
    let out = fx.verify(&[
        "--trust-floor",
        floor.to_str().unwrap(),
        "--changed",
        changed.to_str().unwrap(),
    ]);
    assert_eq!(
        exit_code(&out),
        1,
        "base trust floor must remain enforced without --git-base; stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = stdout_json(&out);
    assert_eq!(json["overall"], "rejected", "json: {json}");
    let serialized = json.to_string();
    assert!(
        serialized.contains("protected_paths")
            || serialized.contains("candidate touches protected paths"),
        "json: {json}; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Built-in secure-default protected paths cannot be bypassed locally.
    let local = Fixture::new("local-builtin-protected", false);
    local.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "build"
cmd = ["/bin/true"]
"#,
    );
    let changed = local.write_out("changed.txt", "Cargo.toml\n");
    let out = local.verify(&["--changed", changed.to_str().unwrap()]);
    assert_eq!(
        exit_code(&out),
        1,
        "built-in protected path must reject local verify; stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("candidate touches protected paths") && stderr.contains("Cargo.toml"),
        "stderr: {stderr}"
    );

    // 3. Live --all without --git-base cannot silently skip protected-path
    // auditing.
    let local = Fixture::new("local-all-live", false);
    local.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "build"
cmd = ["/bin/true"]
"#,
    );
    let out = local.verify(&["--all"]);
    assert_eq!(
        exit_code(&out),
        2,
        "live --all without --git-base must fail closed"
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("--git-base"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 4. Explicit --trust-floor protected paths cannot be bypassed when no
    // change list is supplied.
    let local = Fixture::new("local-floor-no-list", false);
    local.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "build"
cmd = ["/bin/true"]
"#,
    );
    let floor = local.write_out(
        "floor.json",
        r#"{"protected_paths":["protected/**"],"min_sandbox":"none","require_static_audit":false,"forbid_empty_tests":false,"max_timeout_s":3600}"#,
    );
    let out = local.verify(&["--trust-floor", floor.to_str().unwrap(), "--all"]);
    assert_eq!(
        exit_code(&out),
        2,
        "explicit protected floor without change list must fail closed"
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("protected_paths"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
