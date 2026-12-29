//! Regression tests for Audit 57 findings:
//! SG-1 nested `target` component in candidate `.gitignore`, SG-2 untracked
//! move laundering via a 1-line modification, SG-3 operator global git
//! excludes in the base-ignore temp repo, SG-4 embedded nested git repo
//! hiding untracked source, SG-6 `audit-touched` format sniffing, and MOD-1
//! non-normalized `--manifest` paths skipping base anchoring.

#![forbid(unsafe_code)]
#![allow(missing_docs)]
#![allow(clippy::format_collect)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Repo {
    root: PathBuf,
    repo: PathBuf,
}

impl Repo {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("sg-a57-{label}-{}-{id}", std::process::id()));
        let repo = root.join("repo");
        fs::create_dir_all(&repo).expect("create repo");
        let fx = Self { root, repo };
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
        self.run_verify_from(&self.repo, base, extra, envs)
    }

    fn run_verify(&self, base: &str, extra: &[&str]) -> Output {
        self.run_verify_env(base, extra, &[])
    }

    fn run_verify_from(
        &self,
        cwd: &Path,
        base: &str,
        extra: &[&str],
        envs: &[(&str, &str)],
    ) -> Output {
        let bin = env!("CARGO_BIN_EXE_spawn-gate");
        let mut args: Vec<String> = vec![
            "verify".to_string(),
            "--workspace".to_string(),
            self.repo.to_str().unwrap().to_string(),
            "--git-base".to_string(),
            base.to_string(),
            "--json".to_string(),
        ];
        args.extend(extra.iter().map(|s| (*s).to_string()));
        let mut cmd = Command::new(bin);
        cmd.current_dir(cwd).args(&args);
        for (key, value) in envs {
            cmd.env(key, value);
        }
        cmd.output().expect("run spawn-gate verify")
    }

    fn run_raw(cwd: &Path, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_spawn-gate"))
            .current_dir(cwd)
            .args(args)
            .output()
            .expect("run spawn-gate")
    }

    fn json(out: &Output) -> Value {
        serde_json::from_slice(&out.stdout).unwrap_or_else(|err| {
            panic!(
                "parse verify JSON: {err}; stdout={}; stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
        })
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

fn cap_manifest() -> &'static str {
    r#"schema = "spawn.gate.v1"
pipeline = "cap"
[ab_policy]
max_prod_net_loc = 10
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#
}

fn protected_manifest() -> &'static str {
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
"#
}

// SG-1: candidate-added .gitignore entries must not hide untracked paths under
// a nested `target` component (only repo-root `target/` is a build output).
#[test]
fn gitignore_nested_target_cannot_hide_untracked_prod_file() {
    let fx = Repo::new("nested-target-prod");
    fx.write("gate.toml", cap_manifest());
    fx.commit("base");
    fx.write(".gitignore", "src/target/\n");
    fx.commit("feat: ignore nested target");
    fx.write("src/target/evil.rs", &numbered_files("pub fn evil", 40));
    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        json["diff_stats"]["prod_net_loc"].as_i64().unwrap() > 10,
        "diff_stats={}",
        json["diff_stats"]
    );
    assert!(rules(&json).contains(&"prod-bloat-exceeded"));
}

#[test]
fn gitignore_nested_target_cannot_hide_untracked_protected_file() {
    let fx = Repo::new("nested-target-protected");
    fx.write("gate.toml", protected_manifest());
    fx.commit("base");
    fx.write(".gitignore", "meta/target/\n");
    fx.commit("feat: ignore protected nested target");
    fx.write("meta/target/evil.rs", "pub fn hidden() {}\n");
    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        json.to_string().contains("meta/target/evil.rs"),
        "hidden protected path must be audited: json={json}"
    );
}

// SG-2: a 1-line-modified untracked non-prod copy of a deleted production
// blob still counts as a move (line similarity >= 50%) and cannot launder the
// deletion into negative prod LOC.
#[test]
fn untracked_move_laundering_with_one_extra_line_is_rejected() {
    let fx = Repo::new("untracked-move-modified");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "move"
[ab_policy]
non_prod_globs = ["docs/**"]
max_prod_net_loc = 10
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    let big = numbered_files("pub fn old_prod", 100);
    fx.write("src/big.rs", &big);
    fx.commit("base");

    fs::remove_file(fx.path("src/big.rs")).unwrap();
    fx.write("docs/big.rs", &format!("{big}pub fn extra_line() {{}}\n"));
    fx.write("src/new.rs", &numbered_files("pub fn new_prod", 100));
    let out = fx.run_verify("HEAD", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        json["diff_stats"]["prod_net_loc"].as_i64().unwrap() > 10,
        "diff_stats={}",
        json["diff_stats"]
    );
    assert!(rules(&json).contains(&"prod-bloat-exceeded"));
}

// SG-3: operator global git excludes (`~/.gitconfig core.excludesFile`) must
// not make the base-ignore temp repo treat an untracked candidate file as
// ignored on the base ref.
#[test]
fn operator_global_git_excludes_cannot_hide_untracked_candidate_file() {
    let fx = Repo::new("global-excludes");
    fx.write("gate.toml", cap_manifest());
    fx.commit("base");

    let home = fx.root.join("home");
    fs::create_dir_all(&home).unwrap();
    let global_ignores = fx.root.join("global-ignores");
    fs::write(&global_ignores, "src/gen.rs\n").unwrap();
    fs::write(
        home.join(".gitconfig"),
        format!("[core]\n\texcludesFile = {}\n", global_ignores.display()),
    )
    .unwrap();

    fx.write("src/gen.rs", &numbered_files("pub fn generated", 40));
    let home_str = home.to_str().unwrap();
    let out = fx.run_verify_env("HEAD", &[], &[("HOME", home_str)]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        json["diff_stats"]["prod_net_loc"].as_i64().unwrap() > 10,
        "diff_stats={}",
        json["diff_stats"]
    );
    assert!(rules(&json).contains(&"prod-bloat-exceeded"));
}

// SG-4: an embedded nested git repository reported by git as a directory entry
// must be walked safely and its contained files counted/protected, not skipped.
#[test]
fn embedded_nested_git_repo_files_are_counted_and_rejected() {
    let fx = Repo::new("nested-repo-prod");
    fx.write("gate.toml", cap_manifest());
    fx.commit("base");
    let nested = fx.path("vendor/repo");
    fs::create_dir_all(&nested).unwrap();
    let init = Command::new("git")
        .current_dir(&nested)
        .args(["init", "-q"])
        .output()
        .expect("init nested repo");
    assert!(init.status.success());
    fx.write(
        "vendor/repo/evil.rs",
        &numbered_files("pub fn nested_evil", 100),
    );

    let out = fx.run_verify("HEAD", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        json["diff_stats"]["prod_net_loc"].as_i64().unwrap() > 10,
        "diff_stats={}",
        json["diff_stats"]
    );
    assert!(rules(&json).contains(&"prod-bloat-exceeded"));
}

#[test]
fn embedded_nested_git_repo_files_are_checked_against_protected_paths() {
    let fx = Repo::new("nested-repo-protected");
    fx.write("gate.toml", protected_manifest());
    fx.commit("base");
    let nested = fx.path("meta/repo");
    fs::create_dir_all(&nested).unwrap();
    let init = Command::new("git")
        .current_dir(&nested)
        .args(["init", "-q"])
        .output()
        .expect("init nested repo");
    assert!(init.status.success());
    fx.write("meta/repo/evil.rs", "pub fn hidden() {}\n");

    let out = fx.run_verify("HEAD", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        json.to_string().contains("meta/repo/evil.rs"),
        "nested repo protected path must be audited: json={json}"
    );
}

// SG-6: a TSV entry whose path literally starts with `diff --git ` must never
// be mistaken for a unified diff header; auto-detection must treat it as TSV.
#[test]
fn audit_touched_tsv_path_starting_with_diff_marker_is_not_sniffed_as_diff() {
    let fx = Repo::new("audit-touched-tsv");
    let candidate = fx.root.join("candidate");
    fs::create_dir_all(&candidate).unwrap();
    fs::write(
        candidate.join("diff --git evil.rs"),
        "#[test]\nfn d() {\n}\n// pad\n",
    )
    .unwrap();
    let tsv = fx.root.join("touched.tsv");
    fs::write(&tsv, "diff --git evil.rs\t1-4\n").unwrap();
    let candidate_str = candidate.to_str().unwrap();
    let tsv_str = tsv.to_str().unwrap();

    let out = Repo::run_raw(&fx.root, &["audit-touched", tsv_str, candidate_str]);
    assert_eq!(
        exit_code(&out),
        1,
        "auto-detected TSV must flag the empty body; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("empty body"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let explicit = Repo::run_raw(
        &fx.root,
        &["audit-touched", "--format", "tsv", tsv_str, candidate_str],
    );
    assert_eq!(exit_code(&explicit), 1);
    assert!(
        String::from_utf8_lossy(&explicit.stderr).contains("empty body"),
        "stderr: {}",
        String::from_utf8_lossy(&explicit.stderr)
    );

    let bad_format = Repo::run_raw(
        &fx.root,
        &["audit-touched", "--format", "bogus", tsv_str, candidate_str],
    );
    assert_eq!(exit_code(&bad_format), 2);
}

// MOD-1: a non-normalized --manifest path such as `repo/sub/../gate.toml`
// must still map into the workspace and enforce base-ref anchoring.
#[test]
fn non_normalized_manifest_path_still_enforces_base_anchoring() {
    let fx = Repo::new("manifest-normalize");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "profile"
default_profile = "quick"
[[stage]]
id = "quick"
profiles = ["quick"]
cmd = ["/bin/true"]
[[stage]]
id = "full"
profiles = ["full"]
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");
    fs::create_dir_all(fx.path("sub")).unwrap();
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "profile"
default_profile = "full"
[[stage]]
id = "quick"
profiles = ["quick"]
cmd = ["/bin/true"]
[[stage]]
id = "full"
profiles = ["full"]
cmd = ["/bin/true"]
"#,
    );
    fx.commit("feat: change default profile");

    let out = fx.run_verify_from(
        &fx.root,
        "HEAD~1",
        &["--manifest", "repo/sub/../gate.toml"],
        &[],
    );
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("base-anchored stage contract violation"),
        "stderr: {stderr}"
    );
    assert!(stderr.contains("default_profile"), "stderr: {stderr}");
}

#[test]
fn manifest_outside_workspace_with_git_base_fails_closed() {
    let fx = Repo::new("manifest-outside");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "noop"
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");
    fx.write("src/a.rs", "pub fn a() {}\n");
    fx.commit("feat: tiny");

    let outside = fx.root.join("outside.toml");
    fs::write(
        &outside,
        r#"schema = "spawn.gate.v1"
pipeline = "noop"
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    )
    .unwrap();
    let out = fx.run_verify_from(
        &fx.root,
        "HEAD~1",
        &["--manifest", outside.to_str().unwrap()],
        &[],
    );
    assert_eq!(
        exit_code(&out),
        2,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("cannot be mapped inside workspace"),
        "stderr: {stderr}"
    );
}
