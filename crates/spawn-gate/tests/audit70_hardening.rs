//! Regression tests for Audit 70 findings:
//! - P1-4/P1-6 untracked move-similarity laundering variants (CRLF, trailing
//!   spaces, padding, 3-way split, UTF-16) with O(D + U) batch blob loading;
//! - P1-5 nested untracked repository `.git` contents audited/counted;
//! - P2-1 repo-root `target/` ignored only when base `.gitignore` ignores it;
//! - P2-2 manifest lexical `..` cannot cross a symlink outside the workspace;
//! - P2-3 FIFO/symlink protocol readers fail closed without blocking.

#![forbid(unsafe_code)]
#![allow(missing_docs)]
#![allow(clippy::format_collect)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::Value;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Repo {
    root: PathBuf,
    repo: PathBuf,
}

impl Repo {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("sg-a70-{label}-{}-{id}", std::process::id()));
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
        self.write_bytes(rel, content.as_bytes());
    }

    fn write_bytes(&self, rel: &str, content: &[u8]) {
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
        self.run_verify_from(&self.repo, base, extra)
    }

    fn run_verify_from(&self, cwd: &Path, base: &str, extra: &[&str]) -> Output {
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
        Command::new(bin)
            .current_dir(cwd)
            .args(&args)
            .output()
            .expect("run spawn-gate verify")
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

fn cap_manifest(non_prod: bool) -> String {
    let non_prod_line = if non_prod {
        "non_prod_globs = [\"docs/**\"]\n"
    } else {
        ""
    };
    format!(
        "schema = \"spawn.gate.v1\"\npipeline = \"cap\"\n[ab_policy]\n{non_prod_line}max_prod_net_loc = 10\n[[stage]]\nid = \"build\"\nkind = \"build\"\ncmd = [\"/bin/true\"]\n"
    )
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

fn utf16le_with_bom(text: &str) -> Vec<u8> {
    let mut bytes = vec![0xFF, 0xFE];
    for unit in text.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes
}

type MoveVariant<'a> = dyn Fn(&str) -> Vec<(String, Vec<u8>)> + 'a;

fn assert_move_variant_rejected(label: &str, variant: &MoveVariant<'_>) {
    let fx = Repo::new(label);
    fx.write("gate.toml", &cap_manifest(true));
    let big = numbered_files("pub fn old_prod", 100);
    fx.write("src/big.rs", &big);
    fx.commit("base");

    fs::remove_file(fx.path("src/big.rs")).unwrap();
    for (rel, bytes) in variant(&big) {
        fx.write_bytes(&rel, &bytes);
    }
    fx.write("src/new.rs", &numbered_files("pub fn new_prod", 100));
    let out = fx.run_verify("HEAD", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "{label}: stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        json["diff_stats"]["prod_net_loc"].as_i64().unwrap() > 10,
        "{label}: diff_stats={}",
        json["diff_stats"]
    );
    assert!(
        rules(&json).contains(&"prod-bloat-exceeded"),
        "{label}: json={json}"
    );
}

#[test]
fn untracked_move_laundering_variants_are_rejected() {
    assert_move_variant_rejected("move-crlf", &|base| {
        let crlf = base.replace('\n', "\r\n");
        vec![("docs/big.rs".to_string(), crlf.into_bytes())]
    });
    assert_move_variant_rejected("move-trailing-space", &|base| {
        let padded: String = base
            .lines()
            .map(|line| format!("{line}    \t \n"))
            .collect();
        vec![("docs/big.rs".to_string(), padded.into_bytes())]
    });
    assert_move_variant_rejected("move-padding", &|base| {
        let mut padded = String::new();
        padded.push_str("\n\n// padding\n/* block padding */\n   \n");
        for line in base.lines() {
            padded.push_str(line);
            padded.push_str("\n\n// padding\n");
        }
        vec![("docs/big.rs".to_string(), padded.into_bytes())]
    });
    assert_move_variant_rejected("move-3way-split", &|base| {
        let lines: Vec<&str> = base.lines().collect();
        let chunks = [&lines[..34], &lines[34..67], &lines[67..]];
        chunks
            .iter()
            .enumerate()
            .map(|(idx, chunk)| {
                let mut text = String::new();
                for line in *chunk {
                    text.push_str(line);
                    text.push('\n');
                }
                (format!("docs/part{idx}.rs"), text.into_bytes())
            })
            .collect()
    });
    assert_move_variant_rejected("move-utf16", &|base| {
        vec![("docs/big.rs".to_string(), utf16le_with_bom(base))]
    });
    assert_move_variant_rejected("move-block-comment", &|base| {
        let wrapped = format!("/*\n{base}*/\n");
        vec![("docs/big.rs".to_string(), wrapped.into_bytes())]
    });
    assert_move_variant_rejected("move-line-comment", &|base| {
        let wrapped: String = base.lines().map(|line| format!("// {line}\n")).collect();
        vec![("docs/big.rs".to_string(), wrapped.into_bytes())]
    });
}

#[test]
fn manifest_symlinked_parent_alias_keeps_base_anchor() {
    let fx = Repo::new("manifest-symlink-parent");
    let base_manifest = r#"schema = "spawn.gate.v1"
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
"#;
    let weaker_manifest =
        base_manifest.replace("default_profile = \"quick\"", "default_profile = \"full\"");
    fs::create_dir_all(fx.path("real")).unwrap();
    fx.write("real/gate.toml", base_manifest);
    fx.commit("base");
    fx.write("real/gate.toml", &weaker_manifest);
    fx.commit("feat: change default profile");
    std::os::unix::fs::symlink("real", fx.path("alias")).unwrap();

    let out = fx.run_verify("HEAD~1", &["--manifest", "alias/gate.toml"]);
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
fn nested_untracked_git_contents_are_audited_and_protected() {
    let fx = Repo::new("nested-git-dotgit-protected");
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
    fx.write("meta/repo/.git/evil.rs", "pub fn hidden() {}\n");
    let out = fx.run_verify("HEAD", &[]);
    assert_eq!(
        exit_code(&out),
        1,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = Repo::json(&out);
    assert!(
        json.to_string().contains("meta/repo/.git/evil.rs"),
        "nested .git protected file must be audited: json={json}"
    );

    let fx = Repo::new("nested-git-dotgit-prod");
    fx.write("gate.toml", &cap_manifest(false));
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
        "vendor/repo/.git/evil.rs",
        &numbered_files("pub fn nested_git_evil", 100),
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
fn candidate_gitignore_target_cannot_hide_untracked_target_file() {
    let fx = Repo::new("target-ignore");
    fx.write("gate.toml", &cap_manifest(false));
    fx.commit("base");
    fx.write(".gitignore", "target/\n");
    fx.commit("feat: ignore target");
    fx.write("target/evil.rs", &numbered_files("pub fn target_evil", 100));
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
fn base_gitignore_target_still_ignores_target_outputs() {
    let fx = Repo::new("target-base-ignored");
    fx.write("gate.toml", &cap_manifest(false));
    fx.write(".gitignore", "target/\n");
    fx.commit("base");
    fx.write(
        "target/generated.rs",
        &numbered_files("pub fn generated", 100),
    );
    let out = fx.run_verify("HEAD", &[]);
    assert_eq!(
        exit_code(&out),
        0,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn manifest_lexical_dotdot_cannot_cross_symlink_outside_workspace() {
    let fx = Repo::new("manifest-symlink-escape");
    let manifest = cap_manifest(false);
    fx.write("gate.toml", &manifest);
    fx.commit("base");
    let outside_sub = fx.root.join("outside/sub");
    fs::create_dir_all(&outside_sub).unwrap();
    fs::write(fx.root.join("outside/notbase.toml"), &manifest).unwrap();
    std::os::unix::fs::symlink(&outside_sub, fx.path("escape")).unwrap();

    let out = fx.run_verify_from(
        &fx.root,
        "HEAD",
        &["--manifest", "repo/escape/../notbase.toml"],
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

#[test]
fn manifest_symlink_and_fifo_are_rejected() {
    let fx = Repo::new("manifest-special");
    fx.write("gate.toml", &cap_manifest(false));
    fx.commit("base");
    std::os::unix::fs::symlink(fx.path("gate.toml"), fx.path("link.toml")).unwrap();
    let out = fx.run_verify("HEAD", &["--manifest", "link.toml"]);
    assert_eq!(
        exit_code(&out),
        2,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("symlink"), "stderr: {stderr}");

    let fifo = fx.path("fifo.toml");
    let status = Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("spawn mkfifo");
    assert!(status.success(), "mkfifo failed");
    let started = Instant::now();
    let out = fx.run_verify("HEAD", &["--manifest", "fifo.toml"]);
    assert_eq!(
        exit_code(&out),
        2,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("not a regular file"), "stderr: {stderr}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "FIFO manifest must not block"
    );
}

#[test]
fn audit_touched_and_touched_protocol_readers_reject_fifo_and_symlink() {
    let fx = Repo::new("protocol-readers");
    fx.write(
        "Cargo.toml",
        "[package]\nname = \"root\"\nversion = \"0.1.0\"\n",
    );
    fx.write("src/lib.rs", "pub fn ok() {}\n");
    fx.commit("base");

    let cand = fx.path("candidate");
    fs::create_dir_all(cand.join("src")).unwrap();
    fs::write(
        cand.join("Cargo.toml"),
        "[package]\nname = \"root\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(cand.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
    let tsv = fx.root.join("touched.tsv");
    fs::write(&tsv, "src/lib.rs\t1-1\n").unwrap();
    let tsv_link = fx.root.join("touched-link.tsv");
    std::os::unix::fs::symlink(&tsv, &tsv_link).unwrap();
    let diff = fx.root.join("touched.diff");
    fs::write(
        &diff,
        "diff --git a/src/lib.rs b/src/lib.rs\n+++ b/src/lib.rs\n@@ -0,0 +1,1 @@\n+pub fn ok() {}\n",
    )
    .unwrap();
    let diff_link = fx.root.join("touched-link.diff");
    std::os::unix::fs::symlink(&diff, &diff_link).unwrap();
    let fifo_tsv = fx.root.join("touched.fifo");
    let status = Command::new("mkfifo")
        .arg(&fifo_tsv)
        .status()
        .expect("spawn mkfifo");
    assert!(status.success(), "mkfifo failed");

    for (label, arg) in [
        ("symlink", tsv_link.to_str().unwrap()),
        ("fifo", fifo_tsv.to_str().unwrap()),
    ] {
        let started = Instant::now();
        let out = Repo::run_raw(&fx.repo, &["audit-touched", arg, cand.to_str().unwrap()]);
        assert_eq!(
            exit_code(&out),
            2,
            "{label}: stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{label}: audit-touched must not block"
        );
    }

    for (flag, arg, needle) in [
        ("--touched-rust", tsv_link.to_str().unwrap(), "symlink"),
        (
            "--touched-rust",
            fifo_tsv.to_str().unwrap(),
            "not a regular file",
        ),
        ("--touched-diff", diff_link.to_str().unwrap(), "symlink"),
        (
            "--touched-diff",
            fifo_tsv.to_str().unwrap(),
            "not a regular file",
        ),
    ] {
        let started = Instant::now();
        let out = Repo::run_raw(
            &fx.repo,
            &[
                "static-check",
                "--stage",
                "lints-and-tests",
                "--base-dir",
                fx.repo.to_str().unwrap(),
                "--candidate-dir",
                cand.to_str().unwrap(),
                flag,
                arg,
            ],
        );
        assert_eq!(
            exit_code(&out),
            2,
            "{flag} {needle}: stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(needle),
            "{flag}: expected `{needle}` in stderr: {stderr}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{flag}: static-check must not block"
        );
    }
}
