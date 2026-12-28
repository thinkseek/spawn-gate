//! Regression tests for verified Audit 67 findings in `spawn-gate`.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use spawn_gate::explicit_file_is_crate_root;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("sg-a67g-{label}-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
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

fn write(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, content).expect("write fixture file");
}

// Audit 67 P1-5: a decoy `[package]` manifest planted at `src/Cargo.toml`
// cannot downgrade the real crate-root file; the ancestor walk continues to
// the genuine package manifest.
#[test]
fn p1_5_decoy_package_manifest_in_src_does_not_downgrade_lib_root() {
    let tmp = TempDir::new("decoy-package");
    let crate_dir = tmp.path().join("demo");
    write(
        &crate_dir.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write(&crate_dir.join("src/lib.rs"), "pub fn x() {}\n");
    write(&crate_dir.join("src/module.rs"), "pub fn m() {}\n");
    write(
        &crate_dir.join("src/Cargo.toml"),
        "[package]\nname = \"decoy\"\nversion = \"0.1.0\"\n",
    );
    assert!(
        explicit_file_is_crate_root(&crate_dir.join("src/lib.rs"))
            .expect("classification succeeds"),
        "decoy [package] manifest in src/ must not hide the real lib root"
    );
    assert!(
        !explicit_file_is_crate_root(&crate_dir.join("src/module.rs"))
            .expect("classification succeeds"),
        "an ordinary module stays a submodule"
    );

    // Decoy with `[package] + [lib] path = "other.rs"` likewise fails to claim
    // the real `src/lib.rs` and must not stop the ancestor walk.
    write(&crate_dir.join("src/other.rs"), "pub fn other() {}\n");
    write(
        &crate_dir.join("src/Cargo.toml"),
        "[package]\nname = \"decoy\"\nversion = \"0.1.0\"\n\
         [lib]\npath = \"other.rs\"\n",
    );
    assert!(
        explicit_file_is_crate_root(&crate_dir.join("src/lib.rs"))
            .expect("classification succeeds"),
        "decoy [package]+[lib] manifest in src/ must not hide the real lib root"
    );
}

// Audit 67 P2-8: an empty `--scenario-blob` fails closed in objective mode.
#[test]
fn p2_8_cache_key_objective_rejects_empty_scenario_blob() {
    let base = "0".repeat(40);
    let out = Command::new(env!("CARGO_BIN_EXE_spawn-gate"))
        .args([
            "cache-key",
            "--shell",
            "objective",
            "--base",
            &base,
            "--scenario-blob",
            "",
            "--gate-key",
            "g",
            "--toolchain-key",
            "t",
            "--scenarios-key",
            "s",
            "--binds-key",
            "b",
        ])
        .output()
        .expect("run spawn-gate cache-key");
    assert_eq!(
        out.status.code(),
        Some(2),
        "stderr={:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--scenario-blob"), "{stderr}");
}
