//! Audit 37 P2-1: spawn-check scrubs every inherited `GIT_*` environment
//! variable before invoking its move-check git subprocesses.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
    repo: PathBuf,
}

impl Fixture {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("sc-a37-{label}-{}-{id}", std::process::id()));
        let repo = root.join("repo");
        fs::create_dir_all(&repo).expect("create repo");
        let fx = Self { root, repo };
        fx.git(&["init", "-q"]);
        fx.git(&["symbolic-ref", "HEAD", "refs/heads/main"]);
        fx.git(&["config", "user.email", "gate-test@example.com"]);
        fx.git(&["config", "user.name", "Gate Test"]);
        fx
    }

    fn git(&self, args: &[&str]) -> String {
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
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    fn write(&self, rel: &str, content: &str) {
        let path = self.repo.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, content).expect("write fixture file");
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn move_check_scrubs_all_inherited_git_env_vars() {
    let fx = Fixture::new("scrub");
    fx.write(
        "src/lib.rs",
        "pub fn keep() -> u32 {\n    1\n}\n\npub fn moved_fn() -> u32 {\n    42\n}\n",
    );
    fx.git(&["add", "-A"]);
    fx.git(&["commit", "-q", "-m", "base"]);
    let base_oid = fx.git(&["rev-parse", "HEAD"]);

    fx.write(
        "src/lib.rs",
        "mod moved;\n\npub fn keep() -> u32 {\n    1\n}\n",
    );
    fx.write("src/moved.rs", "pub fn moved_fn() -> u32 {\n    42\n}\n");
    fx.git(&["add", "-A"]);
    fx.git(&["commit", "-q", "-m", "head extraction"]);

    let out: Output = Command::new(env!("CARGO_BIN_EXE_spawn-check"))
        .arg("move-check")
        .arg("-C")
        .arg(&fx.repo)
        .args([base_oid.as_str(), "HEAD", "src/lib.rs"])
        .env("GIT_DIR", "/nonexistent-spawn-check-git-dir")
        .env("GIT_WORK_TREE", "/nonexistent-spawn-check-work-tree")
        .env("GIT_INDEX_FILE", "/nonexistent-spawn-check-index")
        .env(
            "GIT_ATTR_SOURCE",
            "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
        )
        .env("GIT_CONFIG_COUNT", "1")
        .env("GIT_CONFIG_KEY_0", "core.worktree")
        .env("GIT_CONFIG_VALUE_0", "/nonexistent-config-worktree")
        .env("GIT_EXTERNAL_DIFF", "/nonexistent-external-diff")
        .output()
        .expect("run spawn-check move-check");
    assert!(
        out.status.success(),
        "move-check must pass with poisoned GIT_* env; stdout={}; stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("move-check: pass"),
        "stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );
}
