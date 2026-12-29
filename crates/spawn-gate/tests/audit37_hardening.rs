//! Regression tests for Audit 37 findings:
//! P0-1 default_profile anchoring, P0-2 plugin definition anchoring,
//! P0-3 unconditional built-in protected guards, P1-1 binary-extension NUL
//! LOC hiding, P1-2 untracked move laundering, P1-3 candidate `.gitignore`
//! hiding, P1-4 candidate paired_ab self-certification, P1-5 symlink/FIFO
//! DoS, and P2 hardening (dynamic GIT_* scrub, md-out overwrite, scorecard
//! escaping, concurrency/cache_inputs contracts).

#![forbid(unsafe_code)]
#![allow(clippy::format_collect)]
#![allow(clippy::struct_field_names)]

use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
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
        let root = std::env::temp_dir().join(format!("sg-a37-{label}-{}-{id}", std::process::id()));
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

    fn write_bytes(&self, rel: &str, bytes: &[u8]) {
        let path = self.repo.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, bytes).expect("write fixture bytes");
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

    fn verify_command(&self, base: &str, extra: &[&str], envs: &[(&str, &str)]) -> Command {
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
        cmd
    }

    fn run_verify_env(&self, base: &str, extra: &[&str], envs: &[(&str, &str)]) -> Output {
        self.verify_command(base, extra, envs)
            .output()
            .expect("run spawn-gate verify")
    }

    fn run_verify(&self, base: &str, extra: &[&str]) -> Output {
        self.run_verify_env(base, extra, &[])
    }

    fn run_verify_timeout(
        &self,
        base: &str,
        extra: &[&str],
        envs: &[(&str, &str)],
        timeout: Duration,
    ) -> (Output, Duration) {
        let started = Instant::now();
        let mut child = self
            .verify_command(base, extra, envs)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn spawn-gate verify");
        let mut stdout = child.stdout.take().expect("stdout pipe");
        let mut stderr = child.stderr.take().expect("stderr pipe");
        let out_thread = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = stdout.read_to_end(&mut bytes);
            bytes
        });
        let err_thread = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = stderr.read_to_end(&mut bytes);
            bytes
        });
        loop {
            match child.try_wait().expect("try_wait verify") {
                Some(status) => {
                    let stdout = out_thread.join().expect("join stdout reader");
                    let stderr = err_thread.join().expect("join stderr reader");
                    return (
                        Output {
                            status,
                            stdout,
                            stderr,
                        },
                        started.elapsed(),
                    );
                }
                None if started.elapsed() > timeout => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("verify timed out after {timeout:?}");
                }
                None => std::thread::sleep(Duration::from_millis(20)),
            }
        }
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

fn noop_manifest() -> &'static str {
    r#"schema = "spawn.gate.v1"
pipeline = "noop"
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#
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

// P0-1 + P2-4: default_profile is base-anchored; early rejection overwrites a
// stale ACCEPTED markdown scorecard at --md-out.
#[test]
fn default_profile_change_rejected_and_md_out_overwritten() {
    let fx = Repo::new("default-profile");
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

    let md_path = fx.out.join("scorecard.md");
    fs::write(
        &md_path,
        "<!-- spawn-ab-pr-gate -->\n# Spawn A/B PR Gate — ✅ **ACCEPTED**\n",
    )
    .unwrap();
    let out = fx.run_verify("HEAD~1", &["--md-out", md_path.to_str().unwrap()]);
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

    let md = fs::read_to_string(&md_path).expect("read overwritten scorecard");
    assert!(!md.contains("ACCEPTED"), "stale ACCEPTED survived:\n{md}");
    assert!(md.contains("REJECTED"), "md:\n{md}");
    let json = Repo::json(&out);
    assert!(
        rules(&json).contains(&"manifest-stage-contract"),
        "rules={:?}",
        rules(&json)
    );
}

// P0-2: base-anchored plugin definitions cannot be mutated or deleted.
#[test]
fn plugin_definition_mutation_and_deletion_rejected() {
    let base_manifest = r#"schema = "spawn.gate.v1"
pipeline = "plugin"
[[plugin]]
name = "lint"
kind = "executable"
entrypoint = "lint.sh"
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
[[stage]]
id = "run"
plugin = "lint"
args = ["--strict"]
"#;
    let mutated_manifest =
        base_manifest.replace("entrypoint = \"lint.sh\"", "entrypoint = \"evil.sh\"");
    let fx = Repo::new("plugin-mutate");
    fx.write("gate.toml", base_manifest);
    fx.commit("base");
    fx.write("gate.toml", &mutated_manifest);
    fx.commit("feat: mutate plugin entrypoint");
    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("plugin `lint`") && stderr.contains("entrypoint"),
        "stderr: {stderr}"
    );

    let sha_swapped = base_manifest.replace(
        "sha256 = \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"",
        "sha256 = \"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"",
    );
    let fx = Repo::new("plugin-sha");
    fx.write("gate.toml", base_manifest);
    fx.commit("base");
    fx.write("gate.toml", &sha_swapped);
    fx.commit("feat: swap plugin sha256");
    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(exit_code(&out), 1);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("sha256"), "stderr: {stderr}");

    let deleted_manifest = r#"schema = "spawn.gate.v1"
pipeline = "plugin"
[[stage]]
id = "run"
plugin = "lint"
args = ["--strict"]
"#;
    let fx = Repo::new("plugin-delete");
    fx.write("gate.toml", base_manifest);
    fx.commit("base");
    fx.write("gate.toml", deleted_manifest);
    fx.commit("feat: delete plugin definition");
    let out = fx.run_verify("HEAD~1", &[]);
    assert_ne!(exit_code(&out), 0);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("plugin") || stderr.contains("undeclared"),
        "stderr: {stderr}"
    );
}

// P0-3: built-in protected guards run even when protected_paths is empty.
#[test]
fn empty_protected_paths_still_enforce_builtin_guards() {
    for (index, (rel, content)) in [
        ("build.rs", "fn main() {}\n"),
        (".cargo/config.toml", "[build]\n"),
        ("node_modules/pkg/index.js", "module.exports = 1;\n"),
    ]
    .into_iter()
    .enumerate()
    {
        let fx = Repo::new(&format!("builtin-guard-{index}"));
        fx.write("gate.toml", noop_manifest());
        fx.commit("base");
        fx.write(rel, content);
        fx.commit("feat: plant guarded path");
        let out = fx.run_verify("HEAD~1", &[]);
        assert_eq!(
            exit_code(&out),
            1,
            "{rel} must be rejected; stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let json = Repo::json(&out);
        let enforcement = json["floor_enforcement"].to_string();
        assert!(
            enforcement.contains("direct_protected_audit"),
            "{rel}: floor_enforcement={enforcement}"
        );
        assert!(
            enforcement.contains(rel),
            "{rel}: floor_enforcement={enforcement}"
        );
    }
}

// P1-1: binary extension + NUL cannot hide embedded Rust/source LOC, while a
// genuine binary asset stays uncounted.
#[test]
fn binary_extension_with_nul_source_counts_but_real_binary_asset_does_not() {
    let fx = Repo::new("binary-ext-source");
    fx.write("gate.toml", cap_manifest());
    fx.commit("base");
    let mut payload = Vec::from(&b"\0"[..]);
    payload.extend_from_slice(numbered_files("pub fn evil", 40).as_bytes());
    fx.write_bytes("src/evil.so", &payload);
    fx.commit("feat: hide source under binary extension");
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

    let fx = Repo::new("binary-ext-asset");
    fx.write("gate.toml", cap_manifest());
    fx.commit("base");
    let mut asset = Vec::from(&b"\x89PNG\r\n\x1a\n\0\xff\xfe"[..]);
    asset.extend(std::iter::repeat_n(b'\n', 40));
    fx.write_bytes("assets/logo.png", &asset);
    fx.commit("feat: add real binary asset");
    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        0,
        "genuine binary asset must not break the prod LOC guard; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert_eq!(json["diff_stats"]["prod_net_loc"].as_i64().unwrap(), 0);
}

// P1-2: deleting tracked prod + writing untracked non-prod copy + untracked
// new prod cannot zero out prod_net_loc.
#[test]
fn untracked_move_laundering_cannot_zero_prod_net_loc() {
    let fx = Repo::new("untracked-move");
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
    fx.write("docs/big.rs", &big);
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

// P1-3: candidate-added .gitignore entries cannot hide untracked production or
// protected files.
#[test]
fn candidate_gitignore_cannot_hide_untracked_prod_file() {
    let fx = Repo::new("gitignore-prod");
    fx.write("gate.toml", cap_manifest());
    fx.commit("base");
    fx.write(".gitignore", "src/gen.rs\n");
    fx.commit("feat: ignore generated source");
    fx.write("src/gen.rs", &numbered_files("pub fn generated", 40));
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
fn candidate_gitignore_cannot_hide_untracked_protected_file() {
    let fx = Repo::new("gitignore-protected");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "hidden-protected"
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
    fx.commit("base");
    fx.write(".gitignore", "meta/evil.rs\n");
    fx.commit("feat: ignore protected path");
    fx.write("meta/evil.rs", "pub fn hidden() {}\n");
    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        json.to_string().contains("meta/evil.rs"),
        "hidden protected path must be audited: json={json}"
    );
}

// P1-4: candidate-added paired_ab stage cannot self-certify required paired
// A/B policy when the base manifest declared no paired stage.
#[test]
fn candidate_added_paired_benchmark_cannot_self_certify() {
    let fx = Repo::new("paired-self-cert");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "self-cert"
[ab_policy]
paired_paths = ["hot/**"]
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
"#,
    );
    fx.commit("base");
    fx.write("hot/engine.rs", "pub fn hot() {}\n");
    fx.write(
        "gate.toml",
        r#"schema = "spawn.gate.v1"
pipeline = "self-cert"
[ab_policy]
paired_paths = ["hot/**"]
[[stage]]
id = "build"
kind = "build"
cmd = ["/bin/true"]
[[stage]]
id = "fake-bench"
kind = "benchmark"
depends_on = ["build"]
cmd = ["/bin/sh", "-c", "sleep 0.02"]
[stage.paired_ab]
runs = 1
warmup = 0
improved_ratio = 2.0
regress_ratio = 0.5
"#,
    );
    fx.commit("feat: touch hot path and add candidate bench");
    let out = fx.run_verify("HEAD~1", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        rules(&json).contains(&"bench-missing"),
        "rules={:?}",
        rules(&json)
    );
}

// P1-5: untracked FIFO and symlink to /dev/zero fail closed without hanging.
#[test]
fn untracked_fifo_and_dev_zero_symlink_do_not_hang_or_oom() {
    let fx = Repo::new("fifo");
    fx.write("gate.toml", cap_manifest());
    fx.commit("base");
    let fifo = fx.path("src/fifo.rs");
    fs::create_dir_all(fifo.parent().unwrap()).unwrap();
    let mkfifo = Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("spawn mkfifo");
    assert!(mkfifo.success(), "mkfifo failed");
    let (out, elapsed) = fx.run_verify_timeout("HEAD", &[], &[], Duration::from_secs(10));
    // Git itself does not enumerate untracked FIFOs; if one is reached through
    // another path the scanner rejects it (covered by the unit test), and here
    // verify must at minimum terminate promptly rather than hang.
    assert!(
        out.status.code().is_some(),
        "verify must exit normally rather than hang on an untracked FIFO"
    );
    assert!(elapsed < Duration::from_secs(10));

    let fx = Repo::new("symlink-zero");
    fx.write("gate.toml", cap_manifest());
    fx.commit("base");
    let link = fx.path("src/zero.rs");
    fs::create_dir_all(link.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink("/dev/zero", &link).expect("create /dev/zero symlink");
    let (out, elapsed) = fx.run_verify_timeout("HEAD", &[], &[], Duration::from_secs(10));
    assert_ne!(
        exit_code(&out),
        0,
        "escaping /dev/zero symlink must fail closed; elapsed={elapsed:?}; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(elapsed < Duration::from_secs(10));
}

// P2-1: every inherited GIT_* variable is scrubbed, not just the four legacy
// redirect names.
#[test]
fn all_inherited_git_env_vars_are_scrubbed() {
    let fx = Repo::new("all-git-env");
    fx.write("gate.toml", cap_manifest());
    fx.commit("base");
    fx.write("src/a.rs", "pub fn a() {}\n");
    fx.commit("feat: tiny");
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
            ("GIT_CONFIG_COUNT", "1"),
            ("GIT_CONFIG_KEY_0", "core.worktree"),
            ("GIT_CONFIG_VALUE_0", "/nonexistent-config-worktree"),
            ("GIT_EXTERNAL_DIFF", "/nonexistent-external-diff"),
        ],
    );
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
