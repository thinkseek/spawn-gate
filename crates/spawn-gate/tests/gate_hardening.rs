//! Regression tests for the P0/P1 gate-bypass and soundness hardening:
//! rename detection, base-manifest policy/trust floors, missing/unclassifiable
//! paired benchmarks, merge-base diff accounting, untracked production files,
//! `--git-base` requirement for `[ab_policy]`, and builtin empty-test bypass.

#![forbid(unsafe_code)]
#![allow(clippy::format_collect)]
#![allow(clippy::struct_field_names)]

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Repo {
    root: PathBuf,
    repo: PathBuf,
    out: PathBuf,
}

impl Repo {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("sg-hard-{label}-{}-{id}", std::process::id()));
        let repo = root.join("repo");
        let out = root.join("out");
        fs::create_dir_all(&repo).expect("create repo");
        fs::create_dir_all(&out).expect("create out");
        let fx = Self { root, repo, out };
        fx.git(&["init", "-q"]);
        fx.git(&["symbolic-ref", "HEAD", "refs/heads/main"]);
        fx.git(&["config", "user.email", "gate-test@example.com"]);
        fx.git(&["config", "user.name", "Gate Test"]);
        fx
    }

    fn write(&self, rel: &str, content: &str) {
        let path = self.repo.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, content).expect("write fixture file");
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

    fn run_verify(&self, base: &str, extra: &[&str]) -> Output {
        let bin = env!("CARGO_BIN_EXE_spawn-gate");
        let mut args: Vec<&str> = vec![
            "verify",
            "--workspace",
            self.repo.to_str().unwrap(),
            "--git-base",
            base,
            "--json",
        ];
        args.extend(extra);
        Command::new(bin)
            .current_dir(&self.repo)
            .args(args)
            .output()
            .expect("run spawn-gate verify")
    }

    fn json(out: &Output) -> Value {
        serde_json::from_slice(&out.stdout).expect("parse verify JSON")
    }
}

impl Drop for Repo {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn exit_code(out: &Output) -> i32 {
    out.status.code().unwrap_or(-1)
}

fn rules(json: &Value) -> Vec<&str> {
    json["violations"]
        .as_array()
        .map(|rows| rows.iter().filter_map(|v| v["rule"].as_str()).collect())
        .unwrap_or_default()
}

fn wide_neutral_paired_toml() -> &'static str {
    "[stage.paired_ab]\nruns = 1\nwarmup = 0\nimproved_ratio = 100.0\nregress_ratio = 0.01\n"
}

// ---------------------------------------------------------------------------
// P0-1: rename detection must not hide the old path.
// ---------------------------------------------------------------------------

#[test]
fn rename_out_of_meta_still_locks_meta_and_runs_when_changed_audit() {
    let fx = Repo::new("meta-rename");
    fx.write("bench.sh", "#!/bin/sh\nsleep 0.05\n");
    fx.write(
        "gate.toml",
        &format!(
            r#"schema = "spawn.gate.v1"
pipeline = "meta-rename"
[ab_policy]
meta_paths = ["meta/**"]
[[stage]]
id = "audit"
kind = "static_audit"
when_changed = ["meta/**"]
cmd = ["/bin/sh", "-c", "echo AUDIT_RAN > audit_marker"]
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/bin/sh", "bench.sh"]
{}"#,
            wide_neutral_paired_toml()
        ),
    );
    fx.write("meta/surface.rs", "pub fn gate_surface() {}\n");
    fx.commit("base");

    fs::create_dir_all(fx.repo.join("src")).unwrap();
    fx.git(&["mv", "meta/surface.rs", "src/surface.rs"]);
    fx.commit("feat: relocate verification surface");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["ab_policy"]["policy"], "meta_ab_locked");
    assert!(
        fx.repo.join("audit_marker").is_file(),
        "old meta path must still trigger the when_changed static_audit stage"
    );
    assert_eq!(json["benchmarks"].as_array().unwrap().len(), 1);

    // P1-8: --ab-policy direct cannot downgrade an automatically meta-locked PR.
    let _ = fs::remove_file(fx.repo.join("audit_marker"));
    let out_direct = fx.run_verify("HEAD~1", &["--ab-policy", "direct"]);
    assert_eq!(
        exit_code(&out_direct),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out_direct.stderr)
    );
    let json_direct = Repo::json(&out_direct);
    assert_eq!(json_direct["ab_policy"]["policy"], "meta_ab_locked");
    assert!(fx.repo.join("audit_marker").is_file());
}

#[test]
fn rename_from_non_prod_to_prod_counts_added_lines_as_prod_loc() {
    let fx = Repo::new("rename-prod");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "rename-prod"
[ab_policy]
non_prod_globs = ["docs/**"]
max_prod_net_loc = 1000
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    let notes: String = (0..30).map(|i| format!("note line {i}\n")).collect();
    fx.write("docs/notes.md", &notes);
    fx.commit("base");

    fs::create_dir_all(fx.repo.join("src")).unwrap();
    fx.git(&["mv", "docs/notes.md", "src/evil.rs"]);
    fx.commit("chore: move notes into production source");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["diff_stats"]["prod_net_loc"], 30);
    assert!(
        json["diff_stats"]["test_net_loc"].as_i64().unwrap() <= 0,
        "renamed production lines must not be counted as test/non-prod LOC: {}",
        json["diff_stats"]
    );
}

// ---------------------------------------------------------------------------
// P0-2: candidate gate.toml cannot strip ab_policy or trust_floor.
// ---------------------------------------------------------------------------

fn policy_manifest(meta_paths: &str) -> String {
    format!(
        r#"schema = "spawn.gate.v1"
pipeline = "strip-policy"
[ab_policy]
meta_paths = {meta_paths}
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/bin/sh", "bench.sh"]
{}"#,
        wide_neutral_paired_toml()
    )
}

#[test]
fn candidate_cannot_strip_meta_paths_from_gate_toml() {
    let fx = Repo::new("strip-meta");
    fx.write("bench.sh", "#!/bin/sh\nsleep 0.05\n");
    fx.write("gate.toml", &policy_manifest(r#"["gate.toml", "meta/**"]"#));
    fx.write("meta/surface.rs", "pub fn gate_surface() {}\n");
    fx.commit("base");

    // Candidate rewrites gate.toml to remove meta_paths and edits meta/.
    fx.write("gate.toml", &policy_manifest("[]"));
    fx.write("meta/surface.rs", "pub fn gate_surface() { let _ = 1; }\n");
    fx.commit("feat: edit meta surface and strip meta_paths");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["ab_policy"]["policy"], "meta_ab_locked");
    assert_eq!(
        json["ab_policy"]["reason"]["reason"],
        "meta_verification_surface"
    );
}

#[test]
fn candidate_cannot_remove_entire_ab_policy_from_gate_toml() {
    let fx = Repo::new("strip-policy-table");
    fx.write("bench.sh", "#!/bin/sh\nsleep 0.05\n");
    fx.write("gate.toml", &policy_manifest(r#"["gate.toml", "meta/**"]"#));
    fx.commit("base");

    // Candidate removes [ab_policy] entirely and changes an ordinary file.
    fx.write(
        "gate.toml",
        &format!(
            r#"schema = "spawn.gate.v1"
pipeline = "strip-policy"
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/bin/sh", "bench.sh"]
{}"#,
            wide_neutral_paired_toml()
        ),
    );
    fx.commit("feat: remove ab policy from manifest");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["ab_policy"]["policy"], "meta_ab_locked");
}

#[test]
fn candidate_cannot_relax_base_trust_floor_from_gate_toml() {
    let fx = Repo::new("strip-trust");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "trust-lock"
[trust_floor]
protected_paths = ["meta/**"]
[[stage]]
id = "audit"
kind = "static_audit"
builtin = "static_audit"
"#,
    );
    fx.commit("base");

    // Candidate omits [trust_floor] (local_verify default = no protected paths).
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "trust-lock"
[[stage]]
id = "audit"
kind = "static_audit"
builtin = "static_audit"
"#,
    );
    fx.write("meta/surface.rs", "pub fn gate_surface() {}\n");
    fx.commit("feat: drop trust floor and touch protected meta path");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "base protected_paths must remain enforced; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["overall"], "rejected");
    assert_eq!(json["stages"][0]["status"], "rejected");
    assert!(
        json["stages"][0]["stdout_preview"]
            .as_str()
            .unwrap_or("")
            .contains("candidate touches protected paths")
    );
}

// ---------------------------------------------------------------------------
// P1-1 / P1-2: paired evidence must exist and be classifiable.
// ---------------------------------------------------------------------------

#[test]
fn meta_ab_locked_without_paired_benchmark_rejects_bench_missing() {
    let fx = Repo::new("bench-missing-meta");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "meta-no-bench"
[ab_policy]
meta_paths = ["meta/**"]
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");
    fx.write("meta/surface.rs", "pub fn gate_surface() {}\n");
    fx.commit("feat: touch meta surface without benchmark");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(exit_code(&out), 1);
    let json = Repo::json(&out);
    assert_eq!(json["ab_policy"]["policy"], "meta_ab_locked");
    assert_eq!(json["benchmarks"].as_array().unwrap().len(), 0);
    assert!(
        rules(&json).contains(&"bench-missing"),
        "rules={:?}",
        rules(&json)
    );
}

#[test]
fn paired_policy_with_benchmark_excluded_by_only_rejects_bench_missing() {
    let fx = Repo::new("bench-missing-only");
    fx.write("bench.sh", "#!/bin/sh\nsleep 0.05\n");
    fx.write(
        "gate.toml",
        &format!(
            r#"schema = "spawn.gate.v1"
pipeline = "paired-only"
[ab_policy]
paired_paths = ["hot/**"]
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/bin/sh", "bench.sh"]
{}"#,
            wide_neutral_paired_toml()
        ),
    );
    fx.commit("base");
    fx.write("hot/engine.rs", "pub fn hot() {}\n");
    fx.commit("perf: hot path change");

    let out = fx.run_verify("HEAD~1", &["--only", "build"]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["ab_policy"]["policy"], "paired_ab_required");
    assert!(
        rules(&json).contains(&"bench-missing"),
        "rules={:?}",
        rules(&json)
    );
}

#[test]
fn paired_ab_stage_with_non_paired_dependent_is_rejected_at_validation() {
    let fx = Repo::new("paired-dependent");
    fx.write(
        "gate.toml",
        &format!(
            r#"schema = "spawn.gate.v1"
pipeline = "bad-dep"
[[stage]]
id = "bench"
kind = "benchmark"
cmd = ["/bin/sh", "bench.sh"]
{}
[[stage]]
id = "after"
kind = "build"
depends_on = ["bench"]
cmd = ["/bin/true"]
"#,
            wide_neutral_paired_toml()
        ),
    );
    fx.commit("base");

    let out = fx.run_verify("HEAD", &[]);
    assert_eq!(exit_code(&out), 2);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("paired_ab") && stderr.contains("non-paired stage"),
        "stderr: {stderr}"
    );
}

#[test]
fn unclassifiable_paired_benchmark_rejects_bench_unclassifiable() {
    let fx = Repo::new("bench-unclassifiable");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "unclassifiable"
[ab_policy]
paired_paths = ["hot/**"]
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/nonexistent-spawn-gate-bench-binary-xyz"]
[stage.paired_ab]
runs = 1
warmup = 0
"#,
    );
    fx.commit("base");
    fx.write("hot/engine.rs", "pub fn hot() {}\n");
    fx.commit("perf: hot path change");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(exit_code(&out), 1);
    let json = Repo::json(&out);
    assert_eq!(json["ab_policy"]["policy"], "paired_ab_required");
    assert!(json["benchmarks"][0]["verdict"].is_null());
    assert!(
        rules(&json).contains(&"bench-unclassifiable"),
        "rules={:?}",
        rules(&json)
    );
}

// ---------------------------------------------------------------------------
// P1-3 / P1-5: merge-base diff accounting + untracked production files.
// ---------------------------------------------------------------------------

#[test]
fn prod_loc_uses_merge_base_not_drifted_base_branch() {
    let fx = Repo::new("base-drift");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "drift"
[ab_policy]
max_prod_net_loc = 10
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base c1");
    fx.git(&["checkout", "-q", "-b", "feature"]);

    let candidate: String = (0..20)
        .map(|i| format!("pub fn cand_{i}() {{}}\n"))
        .collect();
    fx.write("src/candidate.rs", &candidate);
    fx.commit("feat: 20-line candidate change");

    fx.git(&["checkout", "-q", "main"]);
    let drift: String = (0..500)
        .map(|i| format!("pub fn drift_{i}() {{}}\n"))
        .collect();
    fx.write("src/drift.rs", &drift);
    fx.commit("base drift: 500 lines on main");

    fx.git(&["checkout", "-q", "feature"]);

    let out = fx.run_verify("main", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "20 prod LOC must exceed the cap of 10 regardless of base drift; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["diff_stats"]["prod_net_loc"], 20);
    assert_eq!(json["stage_progress"]["rank"], 20);
    assert!(
        rules(&json).contains(&"prod-bloat-exceeded"),
        "rules={:?}",
        rules(&json)
    );
}

#[test]
fn untracked_production_file_counts_toward_prod_loc_cap() {
    let fx = Repo::new("untracked-prod");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "untracked"
[ab_policy]
non_prod_globs = ["tests/**"]
max_prod_net_loc = 10
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");

    let untracked: String = (0..40).map(|i| format!("pub fn u_{i}() {{}}\n")).collect();
    fx.write("src/untracked.rs", &untracked);

    let out = fx.run_verify("HEAD", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "untracked production file must trip the bloat guard; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["diff_stats"]["prod_net_loc"], 40);
    assert!(
        rules(&json).contains(&"prod-bloat-exceeded"),
        "rules={:?}",
        rules(&json)
    );

    // An untracked file under `tests/**` is non-production.
    let fx2 = Repo::new("untracked-test");
    fx2.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "untracked-test"
[ab_policy]
non_prod_globs = ["tests/**"]
max_prod_net_loc = 10
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx2.commit("base");
    let tests: String = (0..40)
        .map(|i| format!("#[test] fn t_{i}() {{}}\n"))
        .collect();
    fx2.write("tests/untracked.rs", &tests);
    let out2 = fx2.run_verify("HEAD", &[]);
    assert_eq!(
        exit_code(&out2),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let json2 = Repo::json(&out2);
    assert_eq!(json2["diff_stats"]["prod_net_loc"], 0);
    assert!(json2["diff_stats"]["test_net_loc"].as_i64().unwrap() >= 40);
}

// ---------------------------------------------------------------------------
// P1-6: verify with [ab_policy] requires --git-base.
// ---------------------------------------------------------------------------

#[test]
fn ab_policy_requires_git_base_for_changed_changed_nul_and_all() {
    let fx = Repo::new("ab-needs-base");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "needs-base"
[ab_policy]
paired_paths = ["hot/**"]
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");
    fx.write("changed.txt", "hot/engine.rs\n");
    let changed_txt = fx.repo.join("changed.txt");
    let changed_nul = fx.out.join("changed.nul");
    fs::write(&changed_nul, b"hot/engine.rs\0").unwrap();
    let bin = env!("CARGO_BIN_EXE_spawn-gate");

    for args in [
        vec![
            "verify",
            "--workspace",
            fx.repo.to_str().unwrap(),
            "--changed",
            changed_txt.to_str().unwrap(),
        ],
        vec![
            "verify",
            "--workspace",
            fx.repo.to_str().unwrap(),
            "--changed-nul",
            changed_nul.to_str().unwrap(),
        ],
        vec!["verify", "--workspace", fx.repo.to_str().unwrap(), "--all"],
    ] {
        let out = Command::new(bin)
            .current_dir(&fx.repo)
            .args(&args)
            .output()
            .expect("run verify");
        assert_eq!(exit_code(&out), 2, "args={args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--git-base"),
            "stderr must require --git-base: {stderr}"
        );
    }

    // --dry-run remains allowed for planning.
    let dry = Command::new(bin)
        .current_dir(&fx.repo)
        .args([
            "verify",
            "--workspace",
            fx.repo.to_str().unwrap(),
            "--changed",
            changed_txt.to_str().unwrap(),
            "--dry-run",
            "--json",
        ])
        .output()
        .expect("run dry-run");
    assert_eq!(
        exit_code(&dry),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&dry.stderr)
    );
}

// ---------------------------------------------------------------------------
// P1-9: builtin `pass` cannot satisfy `forbid_empty_tests`.
// ---------------------------------------------------------------------------

#[test]
fn builtin_pass_cannot_satisfy_forbid_empty_tests() {
    let fx = Repo::new("builtin-empty-tests");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "builtin-floor"
[trust_floor]
forbid_empty_tests = true
[[stage]]
id = "judge"
kind = "judge"
builtin = "pass"
"#,
    );
    fx.commit("base");
    fx.write("src/x.rs", "pub fn x() {}\n");
    fx.commit("feat: x");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "builtin pass must not satisfy forbid_empty_tests; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["overall"], "rejected");
    let findings = json["floor_enforcement"].as_array().unwrap();
    assert!(
        findings.iter().any(|f| f
            .as_str()
            .is_some_and(|s| s.contains("empty_tests_forbidden"))),
        "floor_enforcement={findings:?}"
    );
    assert_eq!(json["stages"][0]["attempts"][0]["guest_launched"], false);
}
