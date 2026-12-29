//! Immutable black-box calibration suite for native declarative A/B
//! verification (`spawn-gate` v0.3.0).
//!
//! Every case builds a throwaway git repository under `TMPDIR` and drives the
//! real compiled `spawn-gate` binary, so the tests exercise the full manifest
//! compile → L1/L1.5 preflight → DAG → paired worktree runner → JSON +
//! Markdown contract. Sleep-based benchmarks use wide classification margins
//! and median-of-runs so the suite stays deterministic on a loaded shared
//! host.

#![forbid(unsafe_code)]
#![allow(clippy::format_collect)]

use std::fs;
use std::path::PathBuf;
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
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("sg-ab-cal-{label}-{}-{id}", std::process::id()));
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

    fn path(&self, rel: &str) -> PathBuf {
        self.repo.join(rel)
    }

    fn write(&self, rel: &str, content: &str) {
        let p = self.repo.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("parent dir");
        }
        fs::write(p, content).expect("write fixture file");
    }

    fn git(&self, args: &[&str]) {
        let out = Command::new("git")
            .current_dir(&self.repo)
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

    fn git_env(&self, args: &[&str], envs: &[(&str, &str)]) {
        let mut cmd = Command::new("git");
        cmd.current_dir(&self.repo).args(args);
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let out = cmd.output().expect("run git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn commit(&self, message: &str) {
        self.git(&["add", "-A"]);
        self.git(&["commit", "-q", "-m", message]);
    }

    fn head_sha(&self) -> String {
        String::from_utf8(
            Command::new("git")
                .current_dir(&self.repo)
                .args(["rev-parse", "HEAD"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_string()
    }

    fn run_verify(&self, extra: &[&str]) -> Output {
        let bin = env!("CARGO_BIN_EXE_spawn-gate");
        let mut args: Vec<&str> = vec![
            "verify",
            "--workspace",
            self.repo.to_str().unwrap(),
            "--git-base",
            "HEAD~1",
            "--json",
        ];
        args.extend(extra);
        Command::new(bin)
            .current_dir(&self.repo)
            .args(args)
            .output()
            .expect("run spawn-gate")
    }

    fn run_verify_with_base(&self, base: &str, extra: &[&str]) -> Output {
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
            .expect("run spawn-gate")
    }

    fn json_stdout(out: &Output) -> Value {
        serde_json::from_slice(&out.stdout).expect("parse verify JSON stdout")
    }

    fn md(&self, name: &str) -> PathBuf {
        self.out.join(name)
    }

    fn read_md(&self, name: &str) -> String {
        fs::read_to_string(self.md(name)).expect("read markdown")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Manifest with a trivial build stage plus an optional paired benchmark.
fn manifest_with_bench(paired_toml: &str, ab_policy_toml: &str) -> String {
    format!(
        r#"schema = "spawn.gate.v1"
pipeline = "cal"
{ab_policy_toml}
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]

[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/bin/sh", "bench.sh"]
{paired_toml}
"#
    )
}

fn bench_script(seconds: &str) -> String {
    format!("#!/bin/sh\ntouch RAN_MARKER\nsleep {seconds}\n")
}

fn exit_code(out: &Output) -> i32 {
    out.status.code().unwrap_or(-1)
}

// ---------------------------------------------------------------------------
// 1. DirectVerify clean PR: passes, auto-skips paired bench, writes scorecard.
// ---------------------------------------------------------------------------

#[test]
fn direct_verify_clean_pr_passes_skips_paired_and_writes_markdown() {
    let fx = Fixture::new("direct");
    fx.write("bench.sh", &bench_script("0.05"));
    fx.write(
        "gate.toml",
        &manifest_with_bench(
            "[stage.paired_ab]\nruns = 1\nwarmup = 0\n",
            "[ab_policy]\npaired_paths = [\"hot/**\"]\nmax_prod_net_loc = 100\n",
        ),
    );
    fx.commit("base");

    // Candidate: an ordinary feature file, non-perf subject -> DirectVerify.
    fx.write("src/widget.rs", "pub fn widget() -> u8 { 1 }\n");
    fx.write("bench.sh", &bench_script("0.05"));
    fx.commit("feat: add a widget");
    let marker = fx.path("RAN_MARKER");

    let md_path = fx.md("direct.md");
    let out = fx.run_verify(&["--md-out", md_path.to_str().unwrap()]);
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Fixture::json_stdout(&out);
    assert_eq!(json["overall"], "passed");
    assert_eq!(json["ab_policy"]["policy"], "direct_verify");
    assert_eq!(json["stage_progress"]["rank"], 100);
    assert_eq!(json["stage_progress"]["failed_checks"], 0);
    assert_eq!(json["skipped_benchmarks"], serde_json::json!(["bench"]));
    assert_eq!(json["benchmarks"].as_array().unwrap().len(), 0);
    // The benchmark subprocess must never have run.
    assert!(
        !marker.exists(),
        "DirectVerify fast path must not execute bench"
    );

    let md = fx.read_md("direct.md");
    assert!(
        md.starts_with("<!-- spawn-ab-pr-gate -->"),
        "marker first: {md}"
    );
    assert!(md.contains("Verification Policy"));
    assert!(md.contains("DirectVerify"));
    assert!(md.contains("Stage Gradient Ladder"));
    assert!(md.contains("Production net LOC"));
    assert!(md.contains("| L4 Paired A/B Benchmark | 60 |"));
}

// ---------------------------------------------------------------------------
// 2. Commit hygiene rejects trailer + forbidden identity at L1 rank 10.
// ---------------------------------------------------------------------------

#[test]
fn commit_hygiene_rejects_trailer_and_bytedance_identity_at_rank_10() {
    let fx = Fixture::new("hygiene");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "hyg"
[ab_policy]
check_commit_hygiene = true
[[stage]]
id = "ok"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");
    fx.write("x.rs", "fn x() {}\n");
    fx.git(&["add", "-A"]);
    fx.git_env(
        &[
            "commit",
            "-q",
            "-m",
            "feat: bad",
            "-m",
            "Co-Authored-By: Bot <bot@example.com>",
        ],
        &[
            ("GIT_AUTHOR_NAME", "ByteDance User"),
            ("GIT_COMMITTER_NAME", "ByteDance User"),
            ("GIT_AUTHOR_EMAIL", "bd@example.com"),
            ("GIT_COMMITTER_EMAIL", "bd@example.com"),
        ],
    );

    let md_path = fx.md("hyg.md");
    let out = fx.run_verify(&["--md-out", md_path.to_str().unwrap()]);
    assert_eq!(exit_code(&out), 1);
    let json = Fixture::json_stdout(&out);
    assert_eq!(json["stage_progress"]["rank"], 10);
    let rules: Vec<&str> = json["violations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["rule"].as_str().unwrap())
        .collect();
    assert!(rules.contains(&"commit-trailer"), "rules={rules:?}");
    assert!(rules.contains(&"commit-identity"), "rules={rules:?}");
    assert!(json["stage_progress"]["failed_checks"].as_u64().unwrap() >= 2);

    // Scorecard is still written on rejection.
    let md = fx.read_md("hyg.md");
    assert!(md.contains("spawn-ab-pr-gate"));
    assert!(md.contains("Structured Violations"));
    assert!(md.contains("commit-trailer"));
}

// ---------------------------------------------------------------------------
// 3. Hard prod-LOC bloat guard; test-only additions matching globs pass.
// ---------------------------------------------------------------------------

#[test]
fn prod_bloat_hard_rejects_but_test_only_globs_allowed() {
    // 3a. Production bloat -> rank 20 reject.
    let prod = Fixture::new("bloat-prod");
    prod.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "bloat"
[ab_policy]
non_prod_globs = ["tests/**", "docs/**"]
max_prod_net_loc = 10
[[stage]]
id = "ok"
cmd = ["/bin/true"]
"#,
    );
    prod.commit("base");
    prod.write(
        "src/big.rs",
        &(0..40)
            .map(|i| format!("pub fn f{i}() {{}}\n"))
            .collect::<String>(),
    );
    prod.commit("feat: large production file");
    let md = prod.md("bloat.md");
    let out = prod.run_verify(&["--md-out", md.to_str().unwrap()]);
    assert_eq!(exit_code(&out), 1);
    let json = Fixture::json_stdout(&out);
    assert_eq!(json["stage_progress"]["rank"], 20);
    assert!(json["diff_stats"]["prod_net_loc"].as_i64().unwrap() > 10);
    assert!(
        json["violations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["rule"] == "prod-bloat-exceeded")
    );

    // --allow-large-pr overrides the hard guard.
    let out_allow = prod.run_verify(&["--allow-large-pr"]);
    assert_eq!(exit_code(&out_allow), 0, "allow-large-pr must pass");
    let json_allow = Fixture::json_stdout(&out_allow);
    assert_eq!(json_allow["stage_progress"]["rank"], 100);

    // 3b. Same-sized addition entirely under tests/** is non-production.
    let test = Fixture::new("bloat-test");
    test.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "bloat-test"
[ab_policy]
non_prod_globs = ["tests/**", "docs/**"]
max_prod_net_loc = 10
[[stage]]
id = "ok"
cmd = ["/bin/true"]
"#,
    );
    test.commit("base");
    test.write(
        "tests/big.rs",
        &(0..40)
            .map(|i| format!("#[test] fn t{i}() {{}}\n"))
            .collect::<String>(),
    );
    test.commit("test: large test-only file");
    let out_t = test.run_verify(&[]);
    assert_eq!(exit_code(&out_t), 0);
    let json_t = Fixture::json_stdout(&out_t);
    assert_eq!(json_t["stage_progress"]["rank"], 100);
    assert_eq!(json_t["diff_stats"]["prod_net_loc"], 0);
    assert!(json_t["diff_stats"]["test_net_loc"].as_i64().unwrap() >= 40);
}

// ---------------------------------------------------------------------------
// 4. Paired interleaved classification: improved / neutral / regressed.
// ---------------------------------------------------------------------------

fn verdict_repo(label: &str, base_sleep: &str, cand_sleep: &str, subject: &str) -> Fixture {
    let fx = Fixture::new(label);
    fx.write("bench.sh", &bench_script(base_sleep));
    fx.write(
        "gate.toml",
        &manifest_with_bench(
            "[stage.paired_ab]\nruns = 3\nwarmup = 1\n",
            "[ab_policy]\npaired_paths = [\"hot/**\"]\n",
        ),
    );
    fx.commit("base");
    fx.write("bench.sh", &bench_script(cand_sleep));
    // Guarantee a non-empty candidate commit even when the two sleeps match.
    fx.write("candidate-note.txt", &format!("{label} candidate\n"));
    fx.commit(subject);
    fx
}

#[test]
fn paired_bench_classifies_improved_neutral_and_regressed() {
    // Improved: base 300ms vs candidate 50ms (~6x; wide classification margin).
    let improved = verdict_repo("improved", "0.30", "0.05", "perf: speed up");
    let out = improved.run_verify(&["--ab-policy", "paired"]);
    assert_eq!(
        exit_code(&out),
        0,
        "improved should pass: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let j = Fixture::json_stdout(&out);
    let b = &j["benchmarks"][0];
    assert_eq!(b["verdict"]["verdict"], "improved");
    assert!(
        b["speedup"].as_f64().unwrap() >= 1.05,
        "speedup={}",
        b["speedup"]
    );
    assert_eq!(j["stage_progress"]["rank"], 100);

    // Neutral plateau: equal 300ms sleeps (overhead negligible); accepted.
    let neutral = verdict_repo("neutral", "0.30", "0.30", "perf: tune");
    let out = neutral.run_verify(&["--ab-policy", "paired"]);
    assert_eq!(
        exit_code(&out),
        0,
        "neutral must be accepted: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let j = Fixture::json_stdout(&out);
    let b = &j["benchmarks"][0];
    assert_eq!(b["verdict"]["verdict"], "neutral_plateau");
    let speed = b["speedup"].as_f64().unwrap();
    assert!((0.95..1.05).contains(&speed), "neutral speedup={speed}");

    // Regressed: base 50ms vs candidate 300ms (~0.17x); exit 1, rank 60.
    let regressed = verdict_repo("regressed", "0.05", "0.30", "perf: regress");
    let md = regressed.md("reg.md");
    let out = regressed.run_verify(&["--ab-policy", "paired", "--md-out", md.to_str().unwrap()]);
    assert_eq!(exit_code(&out), 1);
    let j = Fixture::json_stdout(&out);
    let b = &j["benchmarks"][0];
    assert_eq!(b["verdict"]["verdict"], "regressed");
    assert!(b["speedup"].as_f64().unwrap() < 0.95);
    assert_eq!(j["stage_progress"]["rank"], 60);
    assert!(
        j["violations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["rule"] == "bench-regression")
    );
    // Scorecard still published on regression.
    let md_text = regressed.read_md("reg.md");
    assert!(md_text.contains("Paired A/B Benchmark"));
    assert!(md_text.to_lowercase().contains("regressed"));
}

// ---------------------------------------------------------------------------
// 4b. low_roi_bloat: paired policy + excess prod LOC + non-improved verdict.
// ---------------------------------------------------------------------------

#[test]
fn low_roi_bloat_rejects_paired_non_improved_large_pr() {
    let fx = Fixture::new("low-roi");
    fx.write("bench.sh", &bench_script("0.30"));
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "roi"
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
[stage.paired_ab]
runs = 3
warmup = 1
max_unproven_prod_loc = 10
"#,
    );
    fx.commit("base");
    fx.write("bench.sh", &bench_script("0.30"));
    fx.write(
        "hot/engine.rs",
        &(0..30)
            .map(|i| format!("pub fn hot_{i}() {{}}\n"))
            .collect::<String>(),
    );
    fx.commit("perf: hot path rewrite");

    let out = fx.run_verify(&[]); // perf subject + hot path -> paired auto
    assert_eq!(exit_code(&out), 1, "low-roi must reject");
    let j = Fixture::json_stdout(&out);
    assert_eq!(j["ab_policy"]["policy"], "paired_ab_required");
    let b = &j["benchmarks"][0];
    assert_eq!(b["verdict"]["verdict"], "neutral_plateau");
    assert_eq!(b["low_roi_bloat"], true);
    assert!(
        j["violations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["rule"] == "low-roi-bloat")
    );
    assert_eq!(j["stage_progress"]["rank"], 60);
}

// Audit 130 P2-1: low-ROI unproven-LOC bloat guard must also apply to
// MetaAbLocked (not only PairedAbRequired).
#[test]
fn audit130_low_roi_bloat_rejects_meta_ab_locked_non_improved_large_pr() {
    let fx = Fixture::new("low-roi-meta");
    fx.write("bench.sh", &bench_script("0.30"));
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "roi-meta"
[ab_policy]
meta_paths = ["meta/**"]
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/bin/sh", "bench.sh"]
[stage.paired_ab]
runs = 3
warmup = 1
max_unproven_prod_loc = 10
"#,
    );
    fx.commit("base");
    fx.write(
        "meta/surface.rs",
        &(0..30)
            .map(|i| format!("pub fn surface_{i}() {{}}\n"))
            .collect::<String>(),
    );
    fx.commit("feat: touch verification surface");

    let out = fx.run_verify(&[]);
    assert_eq!(exit_code(&out), 1, "low-roi must reject MetaAbLocked");
    let j = Fixture::json_stdout(&out);
    assert_eq!(j["ab_policy"]["policy"], "meta_ab_locked");
    let b = &j["benchmarks"][0];
    assert_eq!(b["verdict"]["verdict"], "neutral_plateau");
    assert_eq!(
        b["low_roi_bloat"], true,
        "MetaAbLocked must enforce max_unproven_prod_loc"
    );
    assert!(
        j["violations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["rule"] == "low-roi-bloat")
    );
    assert_eq!(j["stage_progress"]["rank"], 60);
}

// ---------------------------------------------------------------------------
// 5. meta_ab_locked classification.
// ---------------------------------------------------------------------------

#[test]
fn meta_ab_locked_classification_and_scorecard() {
    let fx = Fixture::new("meta");
    // MetaAbLocked requires paired evidence like PairedAbRequired; the former
    // vacuous 0-benchmark fixture pinned an acceptance hole (P1-1), so the
    // manifest now declares a real paired benchmark stage (wide neutral band
    // keeps the timing deterministic across hosts).
    fx.write("bench.sh", &bench_script("0.05"));
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "meta"
[ab_policy]
meta_paths = ["meta/**", "gate.toml"]
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/bin/sh", "bench.sh"]
[stage.paired_ab]
runs = 1
warmup = 0
improved_ratio = 100.0
regress_ratio = 0.01
"#,
    );
    fx.commit("base");
    fx.write("meta/surface.rs", "pub fn gate_surface() {}\n");
    fx.commit("feat: touch verification surface");

    let md = fx.md("meta.md");
    let out = fx.run_verify(&["--md-out", md.to_str().unwrap()]);
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let j = Fixture::json_stdout(&out);
    assert_eq!(j["ab_policy"]["policy"], "meta_ab_locked");
    assert_eq!(
        j["ab_policy"]["reason"]["reason"],
        "meta_verification_surface"
    );
    assert_eq!(j["benchmarks"].as_array().unwrap().len(), 1);
    let md_text = fx.read_md("meta.md");
    assert!(md_text.contains("meta_ab_locked"));
    assert!(md_text.contains("MetaAB locked"));
}

// ---------------------------------------------------------------------------
// 5b. progress_delta advanced / stalled / regressed via --prev-verdict.
// ---------------------------------------------------------------------------

#[test]
fn progress_delta_advanced_stalled_regressed() {
    // Clean repo that reaches Accepted (rank 100).
    let clean = Fixture::new("delta-clean");
    clean.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "delta"
[ab_policy]
[[stage]]
id = "ok"
cmd = ["/bin/true"]
"#,
    );
    clean.commit("base");
    clean.write("a.rs", "pub fn a() {}\n");
    clean.commit("feat: a");

    let prev_adv = clean.out.join("prev-adv.json");
    fs::write(
        &prev_adv,
        r#"{"stage_progress":{"reached":{"stage":"static_audit"},"rank":20,"failed_checks":1}}"#,
    )
    .unwrap();
    let out = clean.run_verify(&["--prev-verdict", prev_adv.to_str().unwrap()]);
    assert_eq!(exit_code(&out), 0);
    assert_eq!(Fixture::json_stdout(&out)["progress_delta"], "advanced");

    let prev_ok = clean.out.join("prev-ok.json");
    fs::write(
        &prev_ok,
        r#"{"stage_progress":{"reached":{"stage":"accepted"},"rank":100,"failed_checks":0}}"#,
    )
    .unwrap();
    let out = clean.run_verify(&["--prev-verdict", prev_ok.to_str().unwrap()]);
    assert_eq!(exit_code(&out), 0);
    assert_eq!(Fixture::json_stdout(&out)["progress_delta"], "stalled");

    // A hygiene rejection (rank 10) against an accepted previous round => regressed.
    let bad = Fixture::new("delta-bad");
    bad.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "delta-bad"
[ab_policy]
check_commit_hygiene = true
[[stage]]
id = "ok"
cmd = ["/bin/true"]
"#,
    );
    bad.commit("base");
    bad.write("b.rs", "fn b() {}\n");
    bad.git(&["add", "-A"]);
    bad.git(&[
        "commit",
        "-q",
        "-m",
        "feat: b",
        "-m",
        "Co-Authored-By: X <x@y.z>",
    ]);
    let prev = bad.out.join("prev-ok.json");
    fs::write(
        &prev,
        r#"{"stage_progress":{"rank":100,"failed_checks":0}}"#,
    )
    .unwrap();
    let out = bad.run_verify(&["--prev-verdict", prev.to_str().unwrap()]);
    assert_eq!(exit_code(&out), 1);
    assert_eq!(Fixture::json_stdout(&out)["progress_delta"], "regressed");
}

// ---------------------------------------------------------------------------
// 5c. Amdahl E2E math is attached and internally consistent with the speedup.
// ---------------------------------------------------------------------------

#[test]
fn amdahl_e2e_conversion_math() {
    let fx = Fixture::new("amdahl");
    fx.write("bench.sh", &bench_script("0.24"));
    fx.write(
        "gate.toml",
        &manifest_with_bench(
            "[stage.paired_ab]\nruns = 2\nwarmup = 0\ne2e_weight = 0.5\n",
            "[ab_policy]\n",
        ),
    );
    fx.commit("base");
    fx.write("bench.sh", &bench_script("0.08"));
    fx.commit("perf: 3x");

    let out = fx.run_verify(&["--ab-policy", "paired"]);
    assert_eq!(exit_code(&out), 0);
    let j = Fixture::json_stdout(&out);
    let b = &j["benchmarks"][0];
    let speedup = b["speedup"].as_f64().unwrap();
    let w = b["e2e_weight"].as_f64().unwrap();
    let expected = 1.0 / ((1.0 - w) + w / speedup);
    let got = b["amdahl_e2e_speedup"].as_f64().unwrap();
    assert!(
        (got - expected).abs() < 1e-6,
        "got {got} expected {expected}"
    );
    let summary = &j["amdahl_summary"];
    let proj = &summary["projections"][0];
    assert!((proj["e2e_speedup"].as_f64().unwrap() - expected).abs() < 1e-6);
}

// ---------------------------------------------------------------------------
// 5d. --reconcile-e2e uses the per-stage anchor ref as Base A.
// ---------------------------------------------------------------------------

#[test]
fn reconcile_e2e_uses_anchor_as_base_ref() {
    let fx = Fixture::new("anchor");
    fx.write("bench.sh", &bench_script("0.30"));
    fx.write(
        "gate.toml",
        &manifest_with_bench(
            "[stage.paired_ab]\nruns = 1\nwarmup = 0\nanchor = \"e2e-anchor\"\n",
            "[ab_policy]\n",
        ),
    );
    fx.commit("base"); // c1 = git_base (slow 300ms)
    let base_sha = fx.head_sha();

    // c2: optimized anchor content, tagged.
    fx.write("bench.sh", &bench_script("0.05"));
    fx.commit("perf: anchor");
    fx.git(&["tag", "e2e-anchor"]);

    // c3: candidate keeps the fast bench but adds an unrelated change.
    fx.write("README.md", "# anchor fixture\n");
    fx.commit("chore: readme");

    // Non-reconcile: Base A is git_base c1 (~300ms), base_ref = base sha.
    let out_base = fx.run_verify_with_base(&base_sha, &["--ab-policy", "paired"]);
    assert_eq!(
        exit_code(&out_base),
        0,
        "{}",
        String::from_utf8_lossy(&out_base.stderr)
    );
    let jb = Fixture::json_stdout(&out_base);
    let bb = &jb["benchmarks"][0];
    assert_eq!(bb["base_ref"], base_sha);
    assert!(bb["base_median_ms"].as_f64().unwrap() > 200.0);

    // Reconcile: Base A checks out e2e-anchor (~50ms).
    let out_rec = fx.run_verify_with_base(&base_sha, &["--ab-policy", "paired", "--reconcile-e2e"]);
    assert_eq!(
        exit_code(&out_rec),
        0,
        "{}",
        String::from_utf8_lossy(&out_rec.stderr)
    );
    let jr = Fixture::json_stdout(&out_rec);
    let br = &jr["benchmarks"][0];
    assert_eq!(br["base_ref"], "e2e-anchor");
    assert!(br["base_median_ms"].as_f64().unwrap() < 150.0);
}

// ---------------------------------------------------------------------------
// Manifest contract: paired_ab is only legal on benchmark + cmd.
// ---------------------------------------------------------------------------

#[test]
fn paired_ab_rejected_on_non_benchmark_stage() {
    let fx = Fixture::new("paired-bad-kind");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "bad"
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
[stage.paired_ab]
runs = 3
"#,
    );
    fx.commit("base");
    fx.write("x.rs", "fn x() {}\n");
    fx.commit("feat: x");
    let out = fx.run_verify(&[]);
    assert_eq!(exit_code(&out), 2, "manifest validation must fail closed");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("paired_ab") || stderr.contains("benchmark"));
}
