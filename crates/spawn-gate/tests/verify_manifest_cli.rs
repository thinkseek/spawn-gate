//! End-to-end CLI tests for `gate.toml` compilation, `spawn-gate verify`, and
//! TOML manifest support in `pipeline-plan` / `pipeline-run`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("sg-verify-{label}-{}-{seq}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn spawn_gate_bin() -> &'static str {
    env!("CARGO_BIN_EXE_spawn-gate")
}

fn run_gate(args: &[&str], cwd: &Path) -> Output {
    Command::new(spawn_gate_bin())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("run spawn-gate binary")
}

fn run_git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .expect("run git");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn verify_dry_run_profiles_only_and_json() {
    let tmp = TempDir::new("dryrun");
    let manifest = r#"
schema = "spawn.gate.v1"
pipeline = "local-dev"
default_profile = "quick"

[[stage]]
id = "fmt"
kind = "static_audit"
cmd = ["/bin/sh", "-c", "echo fmt-ok"]

[[stage]]
id = "web"
deps = ["fmt"]
when_changed = ["web/**"]
cmd = ["/bin/sh", "-c", "echo web-ok"]

[[stage]]
id = "slow"
depends_on = ["web"]
profiles = ["full"]
cmd = ["/bin/sh", "-c", "echo slow-ok"]
"#;
    fs::write(tmp.path().join("gate.toml"), manifest).unwrap();
    let changed_file = tmp.path().join("changed.txt");
    fs::write(&changed_file, "crates/a.rs\n").unwrap();

    // Default profile (`quick`) dry-run: fmt RUN, web SKIP (unchanged), slow excluded.
    let out = run_gate(
        &[
            "verify",
            "--workspace",
            tmp.path().to_str().unwrap(),
            "--changed",
            changed_file.to_str().unwrap(),
            "--dry-run",
        ],
        tmp.path(),
    );
    assert_eq!(out.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("RUN"));
    assert!(stderr.contains("fmt"));
    assert!(stderr.contains("SKIP (unchanged)"));
    assert!(stderr.contains("web"));
    assert!(!stderr.contains("slow"));

    // `--profile full --only slow --all --dry-run --json` pulls transitive deps and clears when_changed.
    let out_json = run_gate(
        &[
            "verify",
            "--workspace",
            tmp.path().to_str().unwrap(),
            "--profile",
            "full",
            "--only",
            "slow",
            "--all",
            "--dry-run",
            "--json",
        ],
        tmp.path(),
    );
    assert_eq!(out_json.status.code(), Some(0));
    let plan: serde_json::Value =
        serde_json::from_slice(&out_json.stdout).expect("valid dry-run JSON plan");
    assert_eq!(plan["name"], "local-dev");
    assert_eq!(
        plan["topo_order"],
        serde_json::json!(["fmt", "web", "slow"])
    );
    let stages = plan["stages"].as_array().unwrap();
    assert!(stages.iter().all(|s| s["would_run"] == true));
}

#[test]
fn verify_live_execution_ledger_failure_tail_and_verdict_out() {
    let tmp = TempDir::new("live");
    let manifest = r#"
schema = "spawn.gate.v1"
pipeline = "live-demo"

[[stage]]
id = "ok_one"
cmd = ["/bin/sh", "-c", "echo hello-from-ok_one"]

[[stage]]
id = "skipped_web"
when_changed = ["web/**"]
cmd = ["/bin/sh", "-c", "echo should-skip"]

[[stage]]
id = "failing_stage"
depends_on = ["ok_one"]
cmd = ["/bin/sh", "-c", "echo boom-line-1 >&2; echo boom-line-2 >&2; exit 1"]
"#;
    fs::write(tmp.path().join("gate.toml"), manifest).unwrap();
    let verdict_path = tmp.path().join("verdict.json");

    let out = run_gate(
        &[
            "verify",
            "--workspace",
            tmp.path().to_str().unwrap(),
            "--verdict-out",
            verdict_path.to_str().unwrap(),
            "--json",
        ],
        tmp.path(),
    );
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("ok_one"));
    assert!(stderr.contains("skipped_unchanged"));
    assert!(stderr.contains("failing_stage"));
    assert!(stderr.contains("boom-line-2"));
    assert!(stderr.contains("overall: rejected"));

    let outcome: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("valid verify --json stdout");
    assert_eq!(outcome["overall"], "rejected");
    let persisted: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&verdict_path).unwrap()).unwrap();
    assert_eq!(persisted["overall"], "rejected");
}

#[test]
fn verify_git_base_collects_committed_staged_unstaged_untracked_and_rejects_bad_ref() {
    let tmp = TempDir::new("gitbase");
    run_git(tmp.path(), &["init"]);
    run_git(tmp.path(), &["config", "user.email", "test@example.com"]);
    run_git(tmp.path(), &["config", "user.name", "Test"]);
    fs::write(tmp.path().join("README.md"), "base\n").unwrap();
    let manifest = r#"
schema = "spawn.gate.v1"
pipeline = "git-diff-test"

[[stage]]
id = "always"
cmd = ["/bin/sh", "-c", "echo always"]

[[stage]]
id = "rust"
when_changed = ["crates/**"]
cmd = ["/bin/sh", "-c", "echo rust"]

[[stage]]
id = "web"
when_changed = ["web/**"]
cmd = ["/bin/sh", "-c", "echo web"]

[[stage]]
id = "docs"
when_changed = ["docs/**"]
cmd = ["/bin/sh", "-c", "echo docs"]
"#;
    fs::write(tmp.path().join("gate.toml"), manifest).unwrap();
    run_git(tmp.path(), &["add", "."]);
    run_git(tmp.path(), &["commit", "-m", "base"]);
    run_git(tmp.path(), &["tag", "base-ref"]);

    // Clean tree against base-ref: `always` runs, all `when_changed` stages skip.
    let clean = run_gate(
        &[
            "verify",
            "--workspace",
            tmp.path().to_str().unwrap(),
            "--git-base",
            "base-ref",
            "--dry-run",
            "--json",
        ],
        tmp.path(),
    );
    assert_eq!(clean.status.code(), Some(0));
    let clean_plan: serde_json::Value = serde_json::from_slice(&clean.stdout).unwrap();
    let by_id = |plan: &serde_json::Value, id: &str| {
        plan["stages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["id"] == id)
            .unwrap()["would_run"]
            .as_bool()
            .unwrap()
    };
    assert!(by_id(&clean_plan, "always"));
    assert!(!by_id(&clean_plan, "rust"));
    assert!(!by_id(&clean_plan, "web"));
    assert!(!by_id(&clean_plan, "docs"));

    // Add committed change in crates/, staged change in web/, untracked file in docs/.
    fs::create_dir_all(tmp.path().join("crates")).unwrap();
    fs::write(tmp.path().join("crates/lib.rs"), "pub fn f() {}\n").unwrap();
    run_git(tmp.path(), &["add", "crates/lib.rs"]);
    run_git(tmp.path(), &["commit", "-m", "rust change"]);

    fs::create_dir_all(tmp.path().join("web")).unwrap();
    fs::write(tmp.path().join("web/app.ts"), "export const x = 1;\n").unwrap();
    run_git(tmp.path(), &["add", "web/app.ts"]);

    fs::create_dir_all(tmp.path().join("docs")).unwrap();
    fs::write(tmp.path().join("docs/guide.md"), "# hi\n").unwrap();

    let dirty = run_gate(
        &[
            "verify",
            "--workspace",
            tmp.path().to_str().unwrap(),
            "--git-base",
            "base-ref",
            "--dry-run",
            "--json",
        ],
        tmp.path(),
    );
    assert_eq!(dirty.status.code(), Some(0));
    let dirty_plan: serde_json::Value = serde_json::from_slice(&dirty.stdout).unwrap();
    assert!(by_id(&dirty_plan, "always"));
    assert!(by_id(&dirty_plan, "rust"));
    assert!(by_id(&dirty_plan, "web"));
    assert!(by_id(&dirty_plan, "docs"));

    // Invalid ref fails closed with exit 2.
    let bad = run_gate(
        &[
            "verify",
            "--workspace",
            tmp.path().to_str().unwrap(),
            "--git-base",
            "nonexistent-ref-xyz",
            "--dry-run",
        ],
        tmp.path(),
    );
    assert_eq!(bad.status.code(), Some(2));
}

#[test]
fn pipeline_plan_and_run_accept_manifest_flag_and_toml_autodetect() {
    let tmp = TempDir::new("pipeline-toml");
    let manifest_path = tmp.path().join("gate.toml");
    let manifest = r#"
schema = "spawn.gate.v1"
pipeline = "strict-toml"

[trust_floor]
min_sandbox = "none"
require_static_audit = false
forbid_empty_tests = false

[[stage]]
id = "check"
cmd = ["/bin/sh", "-c", "echo ok"]
"#;
    fs::write(&manifest_path, manifest).unwrap();

    // Without --trust-floor, strict platform floor rejects min_sandbox = "none" (exit 1).
    let rejected = run_gate(
        &[
            "pipeline-plan",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--workspace",
            tmp.path().to_str().unwrap(),
        ],
        tmp.path(),
    );
    assert_eq!(rejected.status.code(), Some(1));

    // With matching relaxed platform floor, both --manifest and --ir <file.toml> succeed.
    let floor_path = tmp.path().join("floor.json");
    fs::write(
        &floor_path,
        r#"{"protected_paths":[],"min_sandbox":"none","require_static_audit":false,"forbid_empty_tests":false,"max_timeout_s":3600}"#,
    )
    .unwrap();

    let planned = run_gate(
        &[
            "pipeline-plan",
            "--ir",
            manifest_path.to_str().unwrap(),
            "--trust-floor",
            floor_path.to_str().unwrap(),
            "--workspace",
            tmp.path().to_str().unwrap(),
        ],
        tmp.path(),
    );
    assert_eq!(planned.status.code(), Some(0));

    let ran = run_gate(
        &[
            "pipeline-run",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--trust-floor",
            floor_path.to_str().unwrap(),
            "--workspace",
            tmp.path().to_str().unwrap(),
        ],
        tmp.path(),
    );
    assert_eq!(ran.status.code(), Some(0));
    let out: serde_json::Value = serde_json::from_slice(&ran.stdout).unwrap();
    assert_eq!(out["overall"], "passed");
}

#[test]
fn verify_rejects_conflicting_change_flags() {
    let tmp = TempDir::new("conflict");
    let out = run_gate(&["verify", "--all", "--git-base", "HEAD"], tmp.path());
    assert_eq!(out.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("only one of --git-base"),
        "expected mutual exclusion error"
    );
}
