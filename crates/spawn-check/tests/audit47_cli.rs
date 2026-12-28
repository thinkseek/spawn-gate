//! Regression tests for Audit 47 spawn-check CLI hardening:
//! SC-11 control-byte path escaping, SC-13 range validation, SC-14 symlink/
//! FIFO/bounded reads, and SC-15 repo-root `[workspace.lints]` allowance.

#![allow(missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_spawn-check")
}

fn run(cwd: &Path, args: &[&str]) -> Output {
    Command::new(bin())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn-check runs")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "spawn-check-audit47-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&full, bytes).expect("write fixture");
        full
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn sc13_touched_rejects_empty_and_inverted_ranges() {
    let tmp = TempDir::new("ranges");
    let file = tmp.write(
        "ok.rs",
        b"#[test]\nfn t() { let x = 1; assert_eq!(x, 1); }\n",
    );
    let file_s = file.to_str().unwrap();

    let out = run(tmp.path(), &["audit-tests", "--touched", "", file_s]);
    assert_eq!(out.status.code(), Some(2), "empty range list must exit 2");
    let out = run(tmp.path(), &["audit-tests", "--touched", "10-5", file_s]);
    assert_eq!(out.status.code(), Some(2), "inverted range must exit 2");
    let out = run(tmp.path(), &["audit-tests", "--touched", ",", file_s]);
    assert_eq!(out.status.code(), Some(2), "comma-only list must exit 2");
    let out = run(tmp.path(), &["audit-tests", "--touched", "1-10", file_s]);
    assert!(out.status.success(), "valid range must succeed: {out:?}");
}

#[cfg(unix)]
#[test]
fn sc14_rejects_symlinks_and_fifos_before_reading() {
    use std::os::unix::fs::symlink;

    let tmp = TempDir::new("special");
    let real = tmp.write(
        "real.rs",
        b"#[test]\nfn t() { let x = 1; assert_eq!(x, 1); }\n",
    );
    let link = tmp.path().join("link.rs");
    symlink(&real, &link).expect("symlink fixture");
    let link_s = link.to_str().unwrap();

    for args in [vec!["audit-tests", link_s], vec!["audit-lints", link_s]] {
        let out = run(tmp.path(), &args);
        assert_eq!(out.status.code(), Some(2), "symlink {args:?} must exit 2");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("symlink"), "stderr: {stderr}");
    }

    let manifest = tmp.write("real-manifest.toml", b"[package]\nname = \"x\"\n");
    let manifest_link = tmp.path().join("Cargo.toml");
    symlink(&manifest, &manifest_link).expect("symlink manifest");
    let out = run(tmp.path(), &["audit-manifests", "Cargo.toml"]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "symlinked manifest must exit 2: {out:?}"
    );

    let fifo = tmp.path().join("pipe.rs");
    let mkfifo = Command::new("mkfifo").arg(&fifo).status();
    if matches!(mkfifo, Ok(status) if status.success()) {
        let fifo_s = fifo.to_str().unwrap();
        let out = run(tmp.path(), &["audit-tests", fifo_s]);
        assert_eq!(out.status.code(), Some(2), "FIFO must be rejected: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("non-regular"), "FIFO diagnostic: {stderr}");
    }

    // Oversized sparse file is rejected before being read.
    let big = tmp.path().join("big.rs");
    let big_file = fs::File::create(&big).expect("create big sparse file");
    big_file.set_len(17 * 1024 * 1024).expect("set_len");
    drop(big_file);
    let big_s = big.to_str().unwrap();
    let out = run(tmp.path(), &["audit-tests", big_s]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "oversized file exits 2: {out:?}"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("exceeds limit"), "stderr: {stderr}");
}

#[test]
fn sc11_control_bytes_in_paths_are_escaped_in_output() {
    let tmp = TempDir::new("ansi-path");
    let evil = tmp.path().join("evil\x1b[31m.rs");
    fs::write(&evil, b"#[test]\nfn t() {}\n").expect("write evil path file");
    let out = run(tmp.path(), &["audit-tests", evil.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1), "empty test must fail: {out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains('\x1b'),
        "raw ANSI ESC must not reach the terminal: {stderr:?}"
    );
    assert!(
        stderr.contains("\\u{1b}"),
        "escaped control byte expected: {stderr:?}"
    );
}

#[test]
fn sc15_repo_root_workspace_lints_allowed_nested_rejected() {
    let tmp = TempDir::new("workspace-lints");
    tmp.write(
        "Cargo.toml",
        b"[workspace]\nmembers = []\n\n[workspace.lints.rust]\nunsafe_code = \"forbid\"\n",
    );
    let out = run(tmp.path(), &["audit-manifests", "Cargo.toml"]);
    assert!(
        out.status.success(),
        "repo-root [workspace.lints] must be accepted: {out:?}"
    );

    tmp.write(
        "crates/new/Cargo.toml",
        b"[package]\nname = \"new\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n\n\
          [workspace]\nmembers = []\n\n[workspace.lints.clippy]\nall = \"deny\"\n",
    );
    let out = run(tmp.path(), &["audit-manifests", "crates/new/Cargo.toml"]);
    assert_eq!(
        out.status.code(),
        Some(1),
        "nested candidate [workspace.lints] must still be rejected: {out:?}"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("[workspace.lints]"), "stderr: {stderr}");
}

#[test]
fn sc12_implicit_audit_lints_recognizes_src_bin_and_bare_crate_roots() {
    let tmp = TempDir::new("sc12-roots");
    let missing_forbid = b"pub fn main() {}\n";
    let has_forbid = b"#![forbid(unsafe_code)]\npub fn main() {}\n";

    // `crates/x/src/bin/tool.rs` is a Cargo target root and must require the
    // crate-root `#![forbid(unsafe_code)]` marker in implicit mode.
    tmp.write("crates/x/src/bin/tool.rs", missing_forbid);
    let out = run(tmp.path(), &["audit-lints", "crates/x/src/bin/tool.rs"]);
    assert_eq!(
        out.status.code(),
        Some(1),
        "bin target root without forbid(unsafe_code) must fail: {out:?}"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("forbid(unsafe_code)"),
        "expected MissingForbidUnsafe diagnostic: {stderr}"
    );

    tmp.write("crates/x/src/bin/ok.rs", has_forbid);
    let out = run(tmp.path(), &["audit-lints", "crates/x/src/bin/ok.rs"]);
    assert!(
        out.status.success(),
        "bin target root with forbid(unsafe_code) must pass: {out:?}"
    );

    // Nested `src/bin/<tool>/main.rs` target root is recognized too.
    tmp.write("crates/x/src/bin/helper/main.rs", missing_forbid);
    let out = run(
        tmp.path(),
        &["audit-lints", "crates/x/src/bin/helper/main.rs"],
    );
    assert_eq!(
        out.status.code(),
        Some(1),
        "nested bin main.rs target root must be audited as root: {out:?}"
    );

    // Bare `lib.rs` / `main.rs` roots are recognized.
    for bare in ["lib.rs", "main.rs"] {
        tmp.write(bare, missing_forbid);
        let out = run(tmp.path(), &["audit-lints", bare]);
        assert_eq!(
            out.status.code(),
            Some(1),
            "bare {bare} root must require forbid(unsafe_code): {out:?}"
        );
    }

    // Ordinary submodules under src/bin/<tool>/ remain submodule mode.
    tmp.write("crates/x/src/bin/helper/module.rs", missing_forbid);
    let out = run(
        tmp.path(),
        &["audit-lints", "crates/x/src/bin/helper/module.rs"],
    );
    assert!(
        out.status.success(),
        "bin helper module is not a crate root and must pass: {out:?}"
    );
}
