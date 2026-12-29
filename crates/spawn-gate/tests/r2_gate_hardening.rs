//! Regression tests for ArkPlan Fix PR 2: gitattributes LOC hiding, base
//! anchored stage contracts, direct protected-path enforcement, control-byte
//! fail-closed rules, paired benchmark sandbox/timeout hardening, prod-LOC
//! move laundering, and unconditional paired-path classification.

#![forbid(unsafe_code)]
#![allow(clippy::format_collect)]
#![allow(clippy::struct_field_names)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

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
        let root = std::env::temp_dir().join(format!("sg-r2-{label}-{}-{id}", std::process::id()));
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

    fn run_verify_env(&self, base: &str, extra: &[&str], envs: &[(&str, &str)]) -> Output {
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
        let mut cmd = Command::new(bin);
        cmd.current_dir(&self.repo).args(args);
        for (key, value) in envs {
            cmd.env(key, value);
        }
        cmd.output().expect("run spawn-gate verify")
    }

    fn run_verify(&self, base: &str, extra: &[&str]) -> Output {
        self.run_verify_env(base, extra, &[])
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

fn numbered_files(prefix: &str, count: usize) -> String {
    (0..count).map(|i| format!("{prefix}_{i}()\n")).collect()
}

// ---------------------------------------------------------------------------
// P0-1: `.gitattributes` binary suppression cannot hide production LOC.
// ---------------------------------------------------------------------------

#[test]
fn candidate_gitattributes_cannot_hide_prod_loc() {
    let fx = Repo::new("gitattr-candidate");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "gitattr"
[ab_policy]
max_prod_net_loc = 10
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");

    fx.write(".gitattributes", "*.rs binary\n");
    fx.write("src/big.rs", &numbered_files("pub fn f", 40));
    fx.commit("feat: hide rs loc with gitattributes");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["stage_progress"]["rank"], 20);
    assert!(
        json["diff_stats"]["prod_net_loc"].as_i64().unwrap() > 10,
        "diff_stats={}",
        json["diff_stats"]
    );
    assert!(rules(&json).contains(&"prod-bloat-exceeded"));
}

#[test]
fn base_gitattributes_binary_attr_still_rejects_text_loc_growth() {
    let fx = Repo::new("gitattr-base");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "gitattr-base"
[ab_policy]
max_prod_net_loc = 10
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.write(".gitattributes", "* binary\n");
    fx.write("src/big.rs", "pub fn initial() {}\n");
    fx.commit("base");

    fx.write("src/big.rs", &numbered_files("pub fn grown", 40));
    fx.commit("feat: grow a binary-attributed text file");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["stage_progress"]["rank"], 20);
    assert!(
        json["diff_stats"]["prod_net_loc"].as_i64().unwrap() > 10,
        "diff_stats={}",
        json["diff_stats"]
    );
    assert!(rules(&json).contains(&"prod-bloat-exceeded"));
}

// ---------------------------------------------------------------------------
// P0-2: base-anchored stage contracts reject candidate stage tampering.
// ---------------------------------------------------------------------------

const BASE_CONTRACT_MANIFEST: &str = r#"schema = "spawn.gate.v1"
pipeline = "contract"
[ab_policy]
meta_paths = ["gate.toml", "meta/**"]
[[stage]]
id = "audit"
kind = "static_audit"
when_changed = ["meta/**"]
sandbox = "none"
cmd = ["/bin/true"]
[[stage]]
id = "build"
kind = "build"
sandbox = "strict"
cmd = ["/bin/true"]
[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/bin/sh", "bench.sh"]
[stage.paired_ab]
runs = 3
warmup = 1
improved_ratio = 1.05
regress_ratio = 0.95
"#;

fn contract_repo(label: &str, candidate_manifest: &str, remove_bench: bool) -> Repo {
    let fx = Repo::new(label);
    fx.write("bench.sh", "#!/bin/sh\nsleep 0.05\n");
    fx.write("gate.toml", BASE_CONTRACT_MANIFEST);
    fx.commit("base");
    if remove_bench {
        fx.git(&["rm", "-q", "bench.sh"]);
    }
    fx.write("gate.toml", candidate_manifest);
    fx.commit("feat: tamper with base stage contract");
    fx
}

fn assert_contract_rejected(out: &Output, needle: &str) {
    assert_eq!(
        exit_code(out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("base-anchored stage contract violation"),
        "stderr: {stderr}"
    );
    assert!(stderr.contains(needle), "expected `{needle}` in: {stderr}");
}

#[test]
fn candidate_cannot_weaken_paired_ab_thresholds_or_replace_cmd() {
    let weakened = BASE_CONTRACT_MANIFEST
        .replace("runs = 3", "runs = 1")
        .replace("warmup = 1", "warmup = 0")
        .replace("improved_ratio = 1.05", "improved_ratio = 1.01")
        .replace("regress_ratio = 0.95", "regress_ratio = 0.01");
    let fx = contract_repo("contract-paired", &weakened, false);
    let out = fx.run_verify("HEAD~1", &[]);
    assert_contract_rejected(&out, "paired_ab");

    let cmd_swapped = BASE_CONTRACT_MANIFEST
        .replace("cmd = [\"/bin/sh\", \"bench.sh\"]", "cmd = [\"/bin/true\"]");
    let fx = contract_repo("contract-cmd", &cmd_swapped, false);
    let out = fx.run_verify("HEAD~1", &[]);
    assert_contract_rejected(&out, "action/cmd");
}

#[test]
fn candidate_cannot_weaken_sandbox_narrow_triggers_or_remove_base_stage() {
    let weakened_sandbox =
        BASE_CONTRACT_MANIFEST.replace("sandbox = \"strict\"", "sandbox = \"none\"");
    let fx = contract_repo("contract-sandbox", &weakened_sandbox, false);
    let out = fx.run_verify("HEAD~1", &[]);
    assert_contract_rejected(&out, "sandbox");

    let narrowed_trigger = BASE_CONTRACT_MANIFEST.replace(
        "when_changed = [\"meta/**\"]",
        "when_changed = [\"never/**\"]",
    );
    let fx = contract_repo("contract-trigger", &narrowed_trigger, false);
    let out = fx.run_verify("HEAD~1", &[]);
    assert_contract_rejected(&out, "when_changed");

    let removed_stage = r#"schema = "spawn.gate.v1"
pipeline = "contract"
[ab_policy]
meta_paths = ["gate.toml", "meta/**"]
[[stage]]
id = "build"
kind = "build"
sandbox = "strict"
cmd = ["/bin/true"]
"#;
    let fx = contract_repo("contract-removed", removed_stage, true);
    let out = fx.run_verify("HEAD~1", &[]);
    assert_contract_rejected(&out, "missing");
}

// ---------------------------------------------------------------------------
// P0-3: deleting the audit stage cannot bypass base protected_paths.
// ---------------------------------------------------------------------------

#[test]
fn candidate_deleting_audit_stage_cannot_bypass_protected_paths() {
    let fx = Repo::new("delete-audit");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "protected"
[trust_floor]
protected_paths = ["meta/**"]
[[stage]]
id = "audit"
kind = "static_audit"
builtin = "static_audit"
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.write("meta/surface.rs", "pub fn gate_surface() {}\n");
    fx.commit("base");

    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "protected"
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.write("meta/surface.rs", "pub fn gate_surface() { let _ = 1; }\n");
    fx.commit("feat: delete audit stage and touch protected path");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "candidate must be rejected; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn protected_paths_require_static_audit_anchor_by_default() {
    let fx = Repo::new("protected-no-anchor");
    fx.write("base.txt", "base\n");
    fx.commit("base");

    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "no-anchor"
[trust_floor]
protected_paths = ["meta/**"]
require_static_audit = false
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.write("meta/surface.rs", "pub fn gate_surface() {}\n");
    fx.commit("feat: manifest without audit anchor touches protected path");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "protected_paths must imply require_static_audit; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// ---------------------------------------------------------------------------
// P1-3: moving a production blob into a non-prod glob cannot launder LOC.
// ---------------------------------------------------------------------------

#[test]
fn moving_prod_blob_into_non_prod_glob_cannot_offset_new_prod_bloat() {
    let fx = Repo::new("move-launder");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "move-launder"
[ab_policy]
non_prod_globs = ["docs/**"]
max_prod_net_loc = 10
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.write("src/big.rs", &numbered_files("pub fn old_prod", 100));
    fx.commit("base");

    fs::create_dir_all(fx.repo.join("docs")).unwrap();
    fx.git(&["mv", "src/big.rs", "docs/big.rs"]);
    // Slight modification still detects as a rename by similarity.
    fx.write(
        "docs/big.rs",
        &format!(
            "{}// moved doc line\n",
            numbered_files("pub fn old_prod", 100)
        ),
    );
    fx.write("src/new.rs", &numbered_files("pub fn new_prod", 100));
    fx.commit("feat: move prod to docs and add new prod");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["stage_progress"]["rank"], 20);
    assert!(
        json["diff_stats"]["prod_net_loc"].as_i64().unwrap() > 10,
        "diff_stats={}",
        json["diff_stats"]
    );
    assert!(rules(&json).contains(&"prod-bloat-exceeded"));
}

// ---------------------------------------------------------------------------
// P1-1 / P1-2: paired benchmark timeout/process-group kill + sandbox.
// ---------------------------------------------------------------------------

fn timeout_manifest() -> &'static str {
    r#"schema = "spawn.gate.v1"
pipeline = "bench-timeout"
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
timeout_s = 1
cmd = ["/bin/sh", "bench.sh"]
[stage.paired_ab]
runs = 1
warmup = 0
improved_ratio = 100.0
regress_ratio = 0.01
"#
}

fn pid_still_running(pid: &str) -> bool {
    let stat = format!("/proc/{pid}/stat");
    match fs::read_to_string(stat) {
        Ok(content) => {
            let state = content
                .rsplit_once(')')
                .and_then(|(_, rest)| rest.trim_start().chars().next())
                .unwrap_or('?');
            state != 'Z' && state != 'X'
        }
        Err(_) => false,
    }
}

#[test]
fn paired_benchmark_timeout_kills_process_group() {
    let fx = Repo::new("bench-timeout");
    let script = "#!/bin/sh\nsleep 30 &\necho $! > grandchild.pid\nwait\n";
    fx.write("bench.sh", script);
    fx.write("gate.toml", timeout_manifest());
    fx.commit("base");
    fx.write("hot/engine.rs", "pub fn hot() {}\n");
    fx.commit("perf: timeout bench");

    let started = Instant::now();
    let out = fx.run_verify("HEAD~1", &[]);
    let elapsed = started.elapsed();
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        elapsed < Duration::from_secs(12),
        "timeout kill was not prompt: {elapsed:?}"
    );
    let json = Repo::json(&out);
    let bench = &json["benchmarks"][0];
    assert_eq!(bench["command_failed"], true);
    assert!(bench["verdict"].is_null());
    for key in ["base_samples_ms", "cand_samples_ms"] {
        for sample in bench[key].as_array().unwrap() {
            let ms = sample.as_u64().unwrap();
            assert!((800..5000).contains(&ms), "{key} sample={ms}");
        }
    }
    assert!(rules(&json).contains(&"bench-command-failed"));
    assert!(rules(&json).contains(&"bench-unclassifiable"));

    let pid_path = fx.path("grandchild.pid");
    let pid = fs::read_to_string(&pid_path)
        .expect("candidate bench should have written grandchild.pid")
        .trim()
        .to_string();
    let mut waited = Duration::ZERO;
    while pid_still_running(&pid) && waited < Duration::from_secs(3) {
        std::thread::sleep(Duration::from_millis(25));
        waited += Duration::from_millis(25);
    }
    assert!(
        !pid_still_running(&pid),
        "background grandchild pid {pid} survived the process-group kill"
    );
}

fn sandbox_manifest() -> &'static str {
    r#"schema = "spawn.gate.v1"
pipeline = "bench-sandbox"
[trust_floor]
min_sandbox = "build"
[ab_policy]
paired_paths = ["hot/**"]
[[stage]]
id = "bench"
kind = "benchmark"
cmd = ["/bin/sh", "bench.sh"]
[stage.paired_ab]
runs = 1
warmup = 0
improved_ratio = 100.0
regress_ratio = 0.01
"#
}

#[test]
fn paired_benchmark_honors_stage_sandbox_and_fails_closed_without_bwrap() {
    let fx = Repo::new("bench-sandbox");
    fx.write("bench.sh", "#!/bin/sh\ntouch direct_bench_ran\nexit 0\n");
    fx.write("gate.toml", sandbox_manifest());
    fx.commit("base");
    fx.write("hot/engine.rs", "pub fn hot() {}\n");
    fx.commit("perf: sandbox bench");

    let marker = fx.out.join("bwrap-invocations.txt");
    let fake_bwrap = fx.out.join("fake-bwrap.sh");
    fs::write(
        &fake_bwrap,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" >> \"{}\"\nsleep 0.02\nexit 0\n",
            marker.display()
        ),
    )
    .expect("write fake bwrap");
    fs::set_permissions(&fake_bwrap, fs::Permissions::from_mode(0o755)).expect("chmod fake bwrap");

    let out = fx.run_verify_env(
        "HEAD~1",
        &[],
        &[("SPAWN_GATE_BWRAP", fake_bwrap.to_str().unwrap())],
    );
    let json = Repo::json(&out);
    let marker_text = fs::read_to_string(&marker).unwrap_or_default();
    if marker_text.is_empty() {
        // Host FHS audit pollution can legitimately fail closed before the
        // bwrap launcher spawns; the command must still be rejected and must
        // NEVER fall back to direct execution.
        assert_eq!(
            exit_code(&out),
            1,
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(rules(&json).contains(&"bench-command-failed"));
    } else {
        assert_eq!(
            exit_code(&out),
            0,
            "sandboxed paired benchmark should pass; stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            json["benchmarks"][0]["verdict"]["verdict"],
            "neutral_plateau"
        );
        assert!(
            marker_text.contains(fx.repo.to_str().unwrap()),
            "bwrap args should reference the workspace: {marker_text}"
        );
    }
    assert!(
        !fx.path("direct_bench_ran").exists(),
        "sandboxed benchmark must never fall back to direct execution"
    );

    // Sandbox required but the bwrap launcher is unavailable: fail closed.
    let missing = fx.out.join("no-such-bwrap");
    let out2 = fx.run_verify_env(
        "HEAD~1",
        &[],
        &[("SPAWN_GATE_BWRAP", missing.to_str().unwrap())],
    );
    assert_eq!(
        exit_code(&out2),
        1,
        "missing bwrap must reject; stderr: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let json2 = Repo::json(&out2);
    assert!(
        rules(&json2).contains(&"bench-command-failed"),
        "rules={:?}",
        rules(&json2)
    );
    assert!(
        !fx.path("direct_bench_ran").exists(),
        "missing sandbox must not fall back to direct execution"
    );
}

// ---------------------------------------------------------------------------
// P1-4: fix(...) subject cannot exempt paired_paths.
// ---------------------------------------------------------------------------

#[test]
fn fix_subject_does_not_exempt_paired_paths() {
    let fx = Repo::new("fix-paired");
    fx.write("bench.sh", "#!/bin/sh\nsleep 0.05\n");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "fix-paired"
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
runs = 1
warmup = 0
improved_ratio = 100.0
regress_ratio = 0.01
"#,
    );
    fx.commit("base");
    fx.write("hot/engine.rs", "pub fn hot() {}\n");
    fx.commit("fix(hot): touch paired path");

    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["ab_policy"]["policy"], "paired_ab_required");
    assert_eq!(json["benchmarks"].as_array().unwrap().len(), 1);
}

// ---------------------------------------------------------------------------
// P1-5: scorecard escapes malicious violation detail cells.
// ---------------------------------------------------------------------------

#[test]
fn markdown_scorecard_escapes_untrusted_cells() {
    let fx = Repo::new("md-escape");
    fx.write(
        "bench.sh",
        "#!/bin/sh\nprintf 'boom <script>alert(1)</script> [x](http://evil.example) `c` | pipe\\r\\n' >&2\nexit 1\n",
    );
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "md-escape"
[ab_policy]
[[stage]]
id = "ok"
cmd = ["/bin/true"]
[[stage]]
id = "bench"
kind = "benchmark"
cmd = ["/bin/sh", "bench.sh"]
[stage.paired_ab]
runs = 1
warmup = 0
"#,
    );
    fx.commit("base");
    fx.write("x.rs", "fn x() {}\n");
    fx.commit("feat: x");

    let md_path = fx.out.join("scorecard.md");
    let out = fx.run_verify(
        "HEAD~1",
        &[
            "--ab-policy",
            "paired",
            "--md-out",
            md_path.to_str().unwrap(),
        ],
    );
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let md = fs::read_to_string(&md_path).expect("read scorecard");
    assert!(!md.contains("<script>"), "md:\n{md}");
    assert!(md.contains("&lt;script&gt;"), "md:\n{md}");
    assert!(!md.contains("](http://evil.example)"), "md:\n{md}");
    assert!(!md.chars().any(|c| c == '\r' || c == '\u{7f}'));
    let mode = fs::metadata(&md_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "atomic scorecard must be owner-only 0600");
}

// ---------------------------------------------------------------------------
// P2: inherited git-redirect env cannot corrupt verify git operations.
// ---------------------------------------------------------------------------

#[test]
fn inherited_git_redirect_env_is_scrubbed() {
    let fx = Repo::new("git-env-scrub");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "git-env"
[ab_policy]
max_prod_net_loc = 10
[[stage]]
id = "ok"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");
    fx.write("src/a.rs", "pub fn a() {}\n");
    fx.commit("feat: tiny");

    // A poisoned GIT_DIR pointing at a nonexistent location would break every
    // git subprocess if inherited rather than scrubbed.
    let out = fx.run_verify_env(
        "HEAD~1",
        &[],
        &[
            ("GIT_DIR", "/nonexistent-spawn-gate-git-dir"),
            ("GIT_WORK_TREE", "/nonexistent-spawn-gate-work-tree"),
            ("GIT_INDEX_FILE", "/nonexistent-spawn-gate-index"),
            (
                "GIT_ATTR_SOURCE",
                "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
            ),
        ],
    );
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
