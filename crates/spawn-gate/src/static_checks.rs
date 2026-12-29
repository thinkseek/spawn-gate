//! Pre-build and pre-run static gate checks (`#386`).
//!
//! Replaces the shell/AWK static-check block in `scripts/rsi/gate.sh` with
//! typed Rust checks over NUL-delimited `git diff -z` paths, structurally
//! parsed `Cargo.toml` build keys, workspace lint inheritance, lexer-aware
//! crate-level lint attributes, symlink-aware tree walks, and
//! `spawn-check` AST test-quality audits on touched Rust ranges.
//!
//! Fail-closed philosophy: a manifest that cannot be decoded or parsed is a
//! deterministic [`StaticRejection`] (CLI exit 1), never a harness error
//! (exit 2). A watched gate input reached through a symbolic link is likewise
//! rejected deterministically: the walk uses `symlink_metadata` and never
//! follows symlinks.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use spawn_check::{
    CheckKind, Diagnostic, Severity, audit_rust_tests_in_ranges, is_rust_xid_continue,
    is_rust_xid_start,
};

use crate::framework::dag::match_segments;
use crate::protected::{ProtectedRules, check_protected_and_build};

/// Maximum size accepted when reading a touched Rust file or a `#[path]`
/// module target for static auditing (mirrors the spawn-check direct audit
/// reader bound).
const MAX_AUDIT_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Open a protocol/lint input with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` so a
/// symlink, FIFO, or device planted at the path can neither redirect the read
/// nor block it. Returns the verified regular-file handle.
#[cfg(unix)]
fn open_protocol_file_nofollow(path: &Path, label: &str) -> Result<File, String> {
    use rustix::fs::{Mode, OFlags};
    let owned = rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|err| {
        if err == rustix::io::Errno::LOOP {
            format!(
                "cannot read {label} `{}`: is a symlink; symlinks are not followed",
                path.display()
            )
        } else {
            format!(
                "cannot read {label} `{}`: open failed: {err}",
                path.display()
            )
        }
    })?;
    Ok(File::from(owned))
}

#[cfg(not(unix))]
fn open_protocol_file_nofollow(path: &Path, label: &str) -> Result<File, String> {
    OpenOptions::new().read(true).open(path).map_err(|err| {
        format!(
            "cannot read {label} `{}`: open failed: {err}",
            path.display()
        )
    })
}

/// Read one protocol or lint input (`audit-touched`, `--touched-diff`,
/// `--touched-rust`, lint config, and `.rs` lint walk) through the shared
/// bounded no-follow reader: the descriptor is opened with
/// `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, `fstat` must report a regular file
/// (symlinks, FIFOs, devices, sockets, and directories are rejected), and at
/// most `MAX_AUDIT_FILE_BYTES` bytes may be read.
pub fn read_protocol_file_bounded(path: &Path, label: &str) -> Result<Vec<u8>, String> {
    let file = open_protocol_file_nofollow(path, label)?;
    let meta = file.metadata().map_err(|err| {
        format!(
            "cannot read {label} `{}`: cannot fstat opened file: {err}",
            path.display()
        )
    })?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "cannot read {label} `{}`: not a regular file (FIFO/device/socket/directory rejected)",
            path.display()
        ));
    }
    if meta.len() > MAX_AUDIT_FILE_BYTES {
        return Err(format!(
            "cannot read {label} `{}`: {} bytes, exceeding the {MAX_AUDIT_FILE_BYTES} byte audit bound",
            path.display(),
            meta.len()
        ));
    }
    let capacity = usize::try_from(meta.len())
        .unwrap_or(0)
        .min(usize::try_from(MAX_AUDIT_FILE_BYTES).unwrap_or(0));
    let mut bytes = Vec::with_capacity(capacity);
    let mut handle = file.take(MAX_AUDIT_FILE_BYTES + 1);
    handle.read_to_end(&mut bytes).map_err(|err| {
        format!(
            "cannot read {label} `{}`: cannot read bytes: {err}",
            path.display()
        )
    })?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_AUDIT_FILE_BYTES {
        return Err(format!(
            "cannot read {label} `{}`: exceeds the {MAX_AUDIT_FILE_BYTES} byte audit bound",
            path.display()
        ));
    }
    Ok(bytes)
}

/// UTF-8 wrapper over [`read_protocol_file_bounded`].
pub fn read_protocol_utf8_bounded(path: &Path, label: &str) -> Result<String, String> {
    let bytes = read_protocol_file_bounded(path, label)?;
    String::from_utf8(bytes).map_err(|err| {
        format!(
            "cannot read {label} `{}`: not valid UTF-8: {err}",
            path.display()
        )
    })
}

/// Which stage of static checks to execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticCheckStage {
    /// Run path checks, `Cargo.toml` build-key scan, lint config, crate lints,
    /// and touched Rust test AST audits.
    All,
    /// Run pre-extract path checks (`changed.nul` + `protected`).
    Paths,
    /// Scan candidate `Cargo.toml` manifests for disallowed `build =` keys.
    BuildKeys,
    /// Compare lint configs and crate-level lint attributes between base and
    /// candidate, then audit touched Rust test ranges.
    LintsAndTests,
}

impl StaticCheckStage {
    /// Parse a CLI stage name (`all`, `paths`, `build-keys`, `lints-and-tests`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "all" => Ok(Self::All),
            "paths" => Ok(Self::Paths),
            "build-keys" => Ok(Self::BuildKeys),
            "lints-and-tests" => Ok(Self::LintsAndTests),
            _ => Err(format!("unknown static-check stage `{raw}`")),
        }
    }
}

impl fmt::Display for StaticCheckStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::All => f.write_str("all"),
            Self::Paths => f.write_str("paths"),
            Self::BuildKeys => f.write_str("build-keys"),
            Self::LintsAndTests => f.write_str("lints-and-tests"),
        }
    }
}

/// File inputs required by [`run_static_checks`].
#[derive(Debug, Clone, Default)]
pub struct StaticCheckInput<'a> {
    /// Raw NUL-delimited path list emitted by `git diff --name-only -z`.
    pub changed_nul_path: Option<&'a Path>,
    /// Controller's `protected` rules file.
    pub protected_path: Option<&'a Path>,
    /// Extracted baseline tree root.
    pub base_dir: Option<&'a Path>,
    /// Extracted candidate tree root.
    pub candidate_dir: Option<&'a Path>,
    /// TSV file mapping candidate relative `.rs` paths to touched `start-end`
    /// line ranges (the `audit-touched` / `--touched-rust` protocol).
    pub touched_rust_path: Option<&'a Path>,
    /// Raw `git diff -U0` bytes file (`--touched-diff`). The Rust parser
    /// decodes Git C-quoted headers and derives the added line ranges; when
    /// present it takes precedence over [`StaticCheckInput::touched_rust_path`].
    pub touched_diff_path: Option<&'a Path>,
}

/// Deterministic gate rejection produced by static checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticRejection {
    /// Prefixed `| ...` diagnostic lines printed to the gate log.
    pub stdout_lines: Vec<String>,
    /// Exact rejection reason recorded in `SPAWN_GATE_VERDICT`.
    pub reason: String,
}

/// Classification of a directory entry observed by the symlink-aware walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WalkEntryKind {
    /// A regular file (lstat reports a plain file).
    File,
    /// A symbolic link (classified with `symlink_metadata`, never followed).
    Symlink,
}

/// Run the requested [`StaticCheckStage`] and return the first rejection, if
/// any. Returns `Err` only for harness/CLI input errors (missing required
/// arguments or unreadable files).
pub fn run_static_checks(
    stage: StaticCheckStage,
    input: &StaticCheckInput<'_>,
) -> Result<Option<StaticRejection>, String> {
    if let Some(candidate_dir) = input.candidate_dir {
        crate::framework::ab::reject_hidden_index_flags_if_git_worktree(candidate_dir)?;
    }

    if matches!(stage, StaticCheckStage::All | StaticCheckStage::Paths) {
        let changed_nul = input
            .changed_nul_path
            .ok_or_else(|| "--changed-nul <file> is required for paths stage".to_string())?;
        let protected = input
            .protected_path
            .ok_or_else(|| "--protected <file> is required for paths stage".to_string())?;
        if let Some(rej) = check_paths_stage(changed_nul, protected)? {
            return Ok(Some(rej));
        }
    }

    let mut cand_snapshot: Option<TreeSnapshot> = None;

    if matches!(stage, StaticCheckStage::All | StaticCheckStage::BuildKeys) {
        let candidate_dir = input
            .candidate_dir
            .ok_or_else(|| "--candidate-dir <dir> is required for build-keys stage".to_string())?;
        let snap = TreeSnapshot::scan(candidate_dir)?;
        if let Some(rej) = check_build_keys_from_snapshot(&snap) {
            return Ok(Some(rej));
        }
        cand_snapshot = Some(snap);
    }

    if matches!(
        stage,
        StaticCheckStage::All | StaticCheckStage::LintsAndTests
    ) {
        let base_dir = input
            .base_dir
            .ok_or_else(|| "--base-dir <dir> is required for lints-and-tests stage".to_string())?;
        let candidate_dir = input.candidate_dir.ok_or_else(|| {
            "--candidate-dir <dir> is required for lints-and-tests stage".to_string()
        })?;
        if let Some(rej) =
            check_lints_stage_with_snapshot(base_dir, candidate_dir, cand_snapshot.as_ref())?
        {
            return Ok(Some(rej));
        }
        if let Some(diff_path) = input.touched_diff_path {
            let bytes = read_protocol_file_bounded(diff_path, "touched-diff")?;
            let entries = parse_touched_diff(&bytes)?;
            if let Some(rej) = audit_touched_entries(candidate_dir, &entries)? {
                return Ok(Some(rej));
            }
        } else if let Some(touched_path) = input.touched_rust_path
            && let Some(rej) = check_touched_rust_tests(candidate_dir, touched_path)?
        {
            return Ok(Some(rej));
        }
    }

    Ok(None)
}

fn check_paths_stage(
    changed_nul_path: &Path,
    protected_path: &Path,
) -> Result<Option<StaticRejection>, String> {
    let raw = read_protocol_file_bounded(changed_nul_path, "changed-nul")?;
    let mut changed: Vec<String> = Vec::new();
    for (index, seg) in raw.split(|&byte| byte == 0).enumerate() {
        if seg.is_empty() {
            continue;
        }
        let text = std::str::from_utf8(seg).map_err(|err| {
            format!("changed-nul record {index} is not valid UTF-8 (byte fidelity required): {err}")
        })?;
        changed.push(text.to_string());
    }

    // A path containing a control separator can break the NUL-delimited
    // contract and the shell-side line protocol. CR is rejected with the same
    // deterministic reason as LF; the control byte is rendered as `?`.
    let control_paths: Vec<String> = changed
        .iter()
        .filter(|p| p.contains('\n') || p.contains('\r'))
        .take(3)
        .map(|p| p.replace(['\n', '\r'], "?"))
        .collect();
    if !control_paths.is_empty() {
        return Ok(Some(StaticRejection {
            stdout_lines: vec![format!(
                "| a changed path holds a newline: {} ",
                control_paths.join(" ")
            )],
            reason: "a changed path holds a newline".to_string(),
        }));
    }

    let rules_text = match fs::symlink_metadata(protected_path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Some(StaticRejection {
                stdout_lines: Vec::new(),
                reason: "the scenarios directory has no protected list".to_string(),
            }));
        }
        Err(err) => {
            return Err(format!(
                "cannot stat protected list `{}`: {err}",
                protected_path.display()
            ));
        }
        Ok(meta) if meta.file_type().is_symlink() => {
            // Keep the shared no-follow reader's deterministic symlink error.
            read_protocol_utf8_bounded(protected_path, "protected")?
        }
        Ok(meta) if !meta.file_type().is_file() => {
            return Ok(Some(StaticRejection {
                stdout_lines: Vec::new(),
                reason: "the scenarios directory protected list is not a regular file".to_string(),
            }));
        }
        Ok(_) => read_protocol_utf8_bounded(protected_path, "protected")?,
    };
    let rules = ProtectedRules::parse(&rules_text);
    let refs: Vec<&str> = changed.iter().map(String::as_str).collect();
    let Some(violation) = check_protected_and_build(&rules, &refs)
        .map_err(|err| format!("protected path check failed: {err}"))?
    else {
        return Ok(None);
    };

    let stdout_line = match violation.reason.as_str() {
        "candidate touches protected paths" => {
            format!(
                "| candidate touches protected paths:{} ",
                violation.paths.join(" ")
            )
        }
        "candidate adds build-time code (build.rs or .cargo/)" => {
            format!(
                "| candidate adds build-time code: {} ",
                violation.paths.join(" ")
            )
        }
        _ => {
            let preview: Vec<&str> = violation.paths.iter().take(5).map(String::as_str).collect();
            format!(
                "| candidate commits build output or installed packages: {} ",
                preview.join(" ")
            )
        }
    };

    Ok(Some(StaticRejection {
        stdout_lines: vec![stdout_line],
        reason: violation.reason,
    }))
}

/// One parsed `Cargo.toml` collected during a single-pass [`TreeSnapshot`].
struct ParsedManifest {
    rel: String,
    pkg_dir: String,
    table: toml::Table,
}

/// Single-walk snapshot of an audited source tree (`base_dir` or
/// `candidate_dir`), collecting symlink audit hits, parsed `Cargo.toml`
/// tables, `clippy.toml` paths, and `.rs` paths in one `walk_tree` pass so
/// build-key, lint-config, crate-root, and crate-lint checks never re-walk or
/// re-parse manifests.
struct TreeSnapshot {
    symlink_hits: Vec<String>,
    manifests: Vec<ParsedManifest>,
    malformed_manifests: Vec<(String, String)>,
    clippy_files: Vec<String>,
    rs_files: Vec<String>,
}

impl TreeSnapshot {
    fn scan(root: &Path) -> Result<Self, String> {
        let mut symlink_hits = Vec::new();
        let mut cargo_rels = Vec::new();
        let mut clippy_files = Vec::new();
        let mut rs_files = Vec::new();
        if root.exists() {
            walk_tree(root, root, &mut |rel, name, kind| match kind {
                WalkEntryKind::Symlink => {
                    if is_watched_symlink_hit(root, rel, name) {
                        symlink_hits.push(rel.to_string());
                    }
                }
                WalkEntryKind::File => {
                    if name == "Cargo.toml" {
                        cargo_rels.push(rel.to_string());
                    } else if name == "clippy.toml" || name == ".clippy.toml" {
                        clippy_files.push(rel.to_string());
                    } else if Path::new(name).extension().is_some_and(|ext| ext == "rs") {
                        rs_files.push(rel.to_string());
                    }
                }
            })?;
        }
        symlink_hits.sort();
        // Symlink rejections take precedence before reading any file content.
        if !symlink_hits.is_empty() {
            return Ok(Self {
                symlink_hits,
                manifests: Vec::new(),
                malformed_manifests: Vec::new(),
                clippy_files: Vec::new(),
                rs_files: Vec::new(),
            });
        }
        cargo_rels.sort();
        clippy_files.sort();
        rs_files.sort();

        let mut manifests = Vec::with_capacity(cargo_rels.len());
        let mut malformed_manifests = Vec::new();
        for rel in cargo_rels {
            let stripped = rel.strip_prefix("./").unwrap_or(&rel);
            let bytes = read_confined_file_bounded(root, stripped, "Cargo.toml")?;
            let Ok(text) = std::str::from_utf8(&bytes) else {
                malformed_manifests.push((
                    stripped.to_string(),
                    "manifest is not valid UTF-8".to_string(),
                ));
                continue;
            };
            match toml::from_str::<toml::Value>(text) {
                Ok(toml::Value::Table(table)) => {
                    let pkg_dir = stripped
                        .strip_suffix("Cargo.toml")
                        .unwrap_or(stripped)
                        .trim_end_matches('/')
                        .to_string();
                    manifests.push(ParsedManifest {
                        rel,
                        pkg_dir,
                        table,
                    });
                }
                Ok(_) => {
                    malformed_manifests.push((
                        stripped.to_string(),
                        "Cargo.toml is not a table".to_string(),
                    ));
                }
                Err(err) => {
                    malformed_manifests.push((stripped.to_string(), one_line(&err.to_string())));
                }
            }
        }
        Ok(Self {
            symlink_hits,
            manifests,
            malformed_manifests,
            clippy_files,
            rs_files,
        })
    }
}

fn check_build_keys_from_snapshot(snap: &TreeSnapshot) -> Option<StaticRejection> {
    if !snap.symlink_hits.is_empty() {
        return Some(symlink_rejection("candidate", &snap.symlink_hits));
    }
    if !snap.malformed_manifests.is_empty() {
        return Some(malformed_manifest_rejection(
            snap.malformed_manifests.clone(),
        ));
    }

    let mut build_hits: Vec<String> = Vec::new();
    let mut proc_macro_hits: Vec<String> = Vec::new();
    for manifest in &snap.manifests {
        let stripped = manifest.rel.strip_prefix("./").unwrap_or(&manifest.rel);
        if table_contains_build_key(&manifest.table) {
            build_hits.push(stripped.to_string());
        }
        if table_contains_proc_macro(&manifest.table) {
            proc_macro_hits.push(stripped.to_string());
        }
    }

    if !build_hits.is_empty() {
        build_hits.sort();
        return Some(StaticRejection {
            stdout_lines: vec![format!(
                "| candidate names a build script in: {} ",
                build_hits.join(" ")
            )],
            reason: "candidate adds build-time code (a build key in Cargo.toml)".to_string(),
        });
    }
    if !proc_macro_hits.is_empty() {
        proc_macro_hits.sort();
        return Some(StaticRejection {
            stdout_lines: vec![format!(
                "| candidate declares a proc-macro library target in: {} ",
                proc_macro_hits.join(" ")
            )],
            reason: "candidate adds build-time code (a proc-macro target in Cargo.toml)"
                .to_string(),
        });
    }
    None
}

/// Recursively look for a table key exactly named `build` at any depth.
/// This covers `[package] build = "..."`, dotted `package.build = "..."`,
/// inline tables (`package = { build = "..." }`), quoted keys, and arrays of
/// tables, while leaving `[build-dependencies]` and
/// `[profile.dev.build-override]` untouched because their keys differ.
fn table_contains_build_key(table: &toml::Table) -> bool {
    table
        .iter()
        .any(|(key, value)| key == "build" || value_contains_build_key(value))
}

fn value_contains_build_key(value: &toml::Value) -> bool {
    match value {
        toml::Value::Table(inner) => table_contains_build_key(inner),
        toml::Value::Array(items) => items.iter().any(value_contains_build_key),
        _ => false,
    }
}

/// True when a parsed `Cargo.toml` table authorizes build-time proc-macro
/// execution via `[lib] proc-macro = true` / `proc_macro = true` or
/// `[lib] crate-type` / `crate_type` containing `"proc-macro"` /
/// `"proc_macro"` (covers section, dotted, and inline TOML spellings).
fn table_contains_proc_macro(table: &toml::Table) -> bool {
    let Some(lib) = table.get("lib").and_then(toml::Value::as_table) else {
        return false;
    };
    for key in ["proc-macro", "proc_macro"] {
        if lib.get(key).and_then(toml::Value::as_bool) == Some(true) {
            return true;
        }
    }
    for key in ["crate-type", "crate_type"] {
        if let Some(types) = lib.get(key).and_then(toml::Value::as_array)
            && types
                .iter()
                .filter_map(toml::Value::as_str)
                .any(|crate_type| crate_type == "proc-macro" || crate_type == "proc_macro")
        {
            return true;
        }
    }
    false
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Names of gate inputs whose symlink form is never accepted.
fn is_watched_input_name(name: &str) -> bool {
    name == "Cargo.toml"
        || name == "clippy.toml"
        || name == ".clippy.toml"
        || Path::new(name).extension().is_some_and(|ext| ext == "rs")
}

fn dir_contains_watched_input(path: &Path, depth: usize) -> bool {
    if depth == 0 {
        // Fail closed: a directory symlink target nested deeper than the scan
        // bound could still hide a watched input, so treat the bound as a hit.
        return true;
    }
    let Ok(entries) = fs::read_dir(path) else {
        // Fail closed: an unreadable directory could still hide a watched input.
        return true;
    };
    for item in entries {
        let Ok(entry) = item else {
            return true;
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_watched_input_name(&name) {
            return true;
        }
        let Ok(meta) = fs::symlink_metadata(entry.path()) else {
            return true;
        };
        if meta.file_type().is_dir() && dir_contains_watched_input(&entry.path(), depth - 1) {
            return true;
        }
    }
    false
}

/// Decide whether a symlink observed during `walk_tree` must be rejected.
/// Watched input names (`Cargo.toml`, `clippy.toml`, `.clippy.toml`, `*.rs`)
/// and structural source directory names (`src`, `tests`, `examples`,
/// `benches`, `bin`) are rejected unconditionally — even when dangling —
/// before checking whether the target is an existing directory. Non-`NotFound`
/// metadata errors and directory-read errors fail closed.
fn is_watched_symlink_hit(root: &Path, rel: &str, name: &str) -> bool {
    let structural_dir = matches!(name, "src" | "tests" | "examples" | "benches" | "bin");
    if is_watched_input_name(name) || structural_dir {
        return true;
    }
    let stripped = rel.strip_prefix("./").unwrap_or(rel);
    let full = root.join(stripped);
    match fs::metadata(&full) {
        Ok(meta) if meta.is_dir() => dir_contains_watched_input(&full, 32),
        Ok(_) => false,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(_) => true,
    }
}

fn symlink_rejection(side: &str, hits: &[String]) -> StaticRejection {
    StaticRejection {
        stdout_lines: vec![format!(
            "| {side} tree contains a symlinked gate input or directory; symlinks are not followed: {} ",
            hits.join(" ")
        )],
        reason: format!(
            "{side} tree contains a symlinked directory, Cargo.toml, Rust source, or lint configuration"
        ),
    }
}

#[allow(clippy::too_many_lines)]
fn check_lints_stage_with_snapshot(
    base_dir: &Path,
    candidate_dir: &Path,
    prebuilt_cand: Option<&TreeSnapshot>,
) -> Result<Option<StaticRejection>, String> {
    let (base_snap, owned_cand_snap): (TreeSnapshot, Option<TreeSnapshot>) =
        if prebuilt_cand.is_some() {
            (TreeSnapshot::scan(base_dir)?, None)
        } else {
            let (base_res, cand_res) = thread::scope(|s| {
                let base_handle = s.spawn(|| TreeSnapshot::scan(base_dir));
                let cand_res = TreeSnapshot::scan(candidate_dir);
                let base_res = base_handle
                    .join()
                    .unwrap_or_else(|_| Err("base tree scan worker panicked".to_string()));
                (base_res, cand_res)
            });
            (base_res?, Some(cand_res?))
        };
    let cand_snap = prebuilt_cand
        .or(owned_cand_snap.as_ref())
        .expect("cand snap");

    // Symlink audit for both sides before any content comparison.
    if !base_snap.symlink_hits.is_empty() {
        return Ok(Some(symlink_rejection("base", &base_snap.symlink_hits)));
    }
    if !cand_snap.symlink_hits.is_empty() {
        return Ok(Some(symlink_rejection(
            "candidate",
            &cand_snap.symlink_hits,
        )));
    }

    // clippy.toml / .clippy.toml are raw line files: their exact contents
    // (including comments and formatting) are the configuration contract.
    let base_clippy = collect_clippy_lines_from_files(base_dir, &base_snap.clippy_files)?;
    let cand_clippy = collect_clippy_lines_from_files(candidate_dir, &cand_snap.clippy_files)?;
    if base_clippy != cand_clippy {
        return Ok(Some(lint_config_rejection()));
    }

    // Cargo lint configuration is compared as a structural TOML projection.
    // Codex R2 finding 5: only the ROOT-level `[lints]` table is a real Cargo
    // lint configuration. A `lints` key nested under `[package]` (written as
    // `[package]` followed by `lints.workspace = true` or
    // `lints = { workspace = true }`, or as `package.lints = ...`) is ignored
    // by Cargo and must NOT be promoted to the root projection. The accepted
    // inheritance spellings therefore place the dotted/inline root key BEFORE
    // any `[package]` header (or use a top-level `[lints]` table).
    let base_collection = manifest_lint_configs_from_snapshot(&base_snap);
    let cand_collection = manifest_lint_configs_from_snapshot(cand_snap);
    if !cand_collection.malformed.is_empty() {
        return Ok(Some(malformed_manifest_rejection(
            cand_collection.malformed,
        )));
    }
    if !base_collection.malformed.is_empty() {
        // The extracted base is a committed tree; a manifest that does not
        // parse there is still a deterministic audit failure rather than a
        // silent skip of the lint comparison.
        return Ok(Some(malformed_manifest_rejection(
            base_collection.malformed,
        )));
    }
    let base_manifests = base_collection.configs;
    let cand_manifests = cand_collection.configs;

    // Manifests that impose the new-crate inheritance obligation: paths new
    // in the candidate, AND same-path manifests that transition from a
    // virtual/workspace-only manifest (no `[package]` on the base) to a real
    // package in the candidate.
    let mut lint_free: Vec<String> = Vec::new();
    for (rel, cand_cfg) in &cand_manifests {
        let base_cfg = base_manifests.get(rel);
        let transitioned_to_package =
            base_cfg.is_some_and(|base| !base.has_package) && cand_cfg.has_package;
        // Codex R4 P1 #4: a manifest that is brand-new in the candidate
        // (`base_cfg.is_none()`) must not declare its own `[workspace]`
        // table — this includes a bare `[workspace]` and a local
        // `[workspace.lints]` beside a new `[package]` with pure
        // `[lints] workspace = true` inheritance. The shared workspace
        // root already owns `[workspace.lints]`; a nested/new workspace
        // would split the lint contract and the crate boundary. The only
        // allowed `[workspace]` beside a package is a same-path manifest
        // that already existed on the base as a virtual workspace manifest
        // (`base_existed && !base_has_package`): that is the
        // virtual→package transition handled below, whose
        // `workspace_lints` equality is enforced independently.
        if base_cfg.is_none() && cand_cfg.has_workspace {
            return Ok(Some(lint_config_rejection()));
        }
        if let Some(base_cfg) = base_cfg {
            if transitioned_to_package {
                // Codex R3 P1 #5: the `[workspace.lints]` projection is
                // independent of the transitioning package's own root
                // `[lints]` inheritance marker. Adding `[package]` (and
                // `[lints] workspace = true`) must NOT remove, weaken or
                // otherwise change the shared workspace lint table; compare
                // it structurally on its own.
                if base_cfg.workspace_lints != cand_cfg.workspace_lints {
                    return Ok(Some(lint_config_rejection()));
                }
            } else if base_cfg.lints != cand_cfg.lints
                || base_cfg.workspace_lints != cand_cfg.workspace_lints
            {
                return Ok(Some(lint_config_rejection()));
            } else {
                continue;
            }
        }

        // New manifest or virtual→package transition (the transition's
        // workspace_lints equality was enforced above). A package manifest
        // must carry the root `[lints] workspace = true` inheritance (or a
        // complete root lint projection). A virtual/workspace-only manifest
        // (`[workspace]` without `[package]`) carries no crate obligation.
        if !cand_cfg.has_package {
            continue;
        }
        if is_pure_workspace_inheritance(cand_cfg) {
            continue;
        }
        if cand_cfg.lints.is_none() {
            // No root `[lints]` at all: the new/transitioned crate does not
            // inherit the workspace lints even when `[workspace.lints]` is
            // preserved beside the new `[package]` table.
            lint_free.push(rel.clone());
        } else {
            // Any other root lint projection on a new/transitioned package
            // (e.g. a `[lints.clippy]` table without the inheritance marker)
            // is a lint-configuration decision the gate does not accept for
            // a new crate.
            return Ok(Some(lint_config_rejection()));
        }
    }

    // A manifest that existed on the base and disappears with any lint
    // projection is a lint-configuration change too.
    for (rel, base_cfg) in &base_manifests {
        if !cand_manifests.contains_key(rel)
            && (base_cfg.lints.is_some() || base_cfg.workspace_lints.is_some())
        {
            return Ok(Some(lint_config_rejection()));
        }
    }

    if !lint_free.is_empty() {
        lint_free.sort();
        let joined = lint_free.join(" ");
        let reasons: Vec<String> = lint_free
            .iter()
            .map(|manifest| {
                let no_dot = manifest.strip_prefix("./").unwrap_or(manifest);
                let crate_dir = if no_dot == "Cargo.toml" {
                    "."
                } else {
                    no_dot.strip_suffix("/Cargo.toml").unwrap_or(no_dot)
                };
                format!(
                    "crate {crate_dir} is new and lacks `[lints] workspace = true` in its Cargo.toml; add it"
                )
            })
            .collect();
        return Ok(Some(StaticRejection {
            stdout_lines: vec![format!(
                "| crates new in the candidate without [lints] workspace = true: {joined} "
            )],
            reason: format!(
                "{} (a crate new in the candidate must inherit the workspace's lints)",
                reasons.join("; ")
            ),
        }));
    }

    let (base_crate_lints_res, cand_crate_lints_res) = thread::scope(|s| {
        let base_handle = s.spawn(|| collect_crate_lints_from_snapshot(base_dir, &base_snap));
        let cand_res = collect_crate_lints_from_snapshot(candidate_dir, cand_snap);
        let base_res = base_handle
            .join()
            .unwrap_or_else(|_| Err("base crate-lint worker panicked".to_string()));
        (base_res, cand_res)
    });
    let base_crate_lints = base_crate_lints_res?;
    let cand_crate_lints = cand_crate_lints_res?;
    let mut relaxed = Vec::new();
    for entry @ (_, _, attr) in cand_crate_lints.difference(&base_crate_lints) {
        if attr.starts_with("#![allow(")
            || attr.starts_with("#![expect(")
            || attr.starts_with("#![cfg_attr(")
        {
            relaxed.push(format_lint_key(entry));
        }
    }
    for entry @ (_, _, attr) in base_crate_lints.difference(&cand_crate_lints) {
        if attr.starts_with("#![warn(")
            || attr.starts_with("#![deny(")
            || attr.starts_with("#![forbid(")
            || attr.starts_with("#![cfg_attr(")
        {
            relaxed.push(format_lint_key(entry));
        }
    }
    if !relaxed.is_empty() {
        return Ok(Some(StaticRejection {
            stdout_lines: vec![format!(
                "| candidate relaxes crate-level lints: {} ",
                relaxed.join(" ")
            )],
            reason: "candidate relaxes crate-level lints".to_string(),
        }));
    }

    Ok(None)
}

#[cfg(test)]
fn check_lints_stage(
    base_dir: &Path,
    candidate_dir: &Path,
) -> Result<Option<StaticRejection>, String> {
    check_lints_stage_with_snapshot(base_dir, candidate_dir, None)
}

fn lint_config_rejection() -> StaticRejection {
    StaticRejection {
        stdout_lines: vec![
            "| candidate changes lint configuration ([lints] tables or clippy.toml)".to_string(),
        ],
        reason: "candidate changes lint configuration".to_string(),
    }
}

/// Structural lint projection of one `Cargo.toml` manifest.
///
/// Only [`PartialEq`] is derived because [`toml::Value`] can hold floats and
/// therefore does not implement [`Eq`]; the gate only needs equality of the
/// normalized projections.
#[derive(Debug, Clone, PartialEq)]
struct ManifestLintConfig {
    /// Whether the manifest defines a `[package]` table (any spelling,
    /// including the quoted `["package"]` and dotted `package = { ... }`).
    has_package: bool,
    /// Whether the manifest defines a top-level `[workspace]` table (any
    /// spelling, including `[workspace.lints]` which parses under it). A
    /// manifest that is brand-new in the candidate must not declare its own
    /// workspace; only a base-existing virtual workspace manifest may carry
    /// one across a virtual→package transition (Codex R4 P1 #4).
    has_workspace: bool,
    /// The top-level root `[lints]` value (`None` when absent; a
    /// `[package]`-scoped `lints` key is intentionally not projected).
    lints: Option<toml::Value>,
    /// The `[workspace.lints]` value (`None` when absent).
    workspace_lints: Option<toml::Value>,
}

/// Collected lint projections plus any manifests that could not be decoded
/// or parsed (deterministic rejection, not a harness error).
#[derive(Debug, Default)]
struct ManifestLintCollection {
    /// Sorted `./relative` manifest path → structural lint projection.
    configs: BTreeMap<String, ManifestLintConfig>,
    /// `(relative path, one-line parse/detail error)` for malformed manifests.
    malformed: Vec<(String, String)>,
}

/// Project structural lint configurations from an already-parsed
/// [`TreeSnapshot`] (zero additional directory walks or TOML parses).
fn manifest_lint_configs_from_snapshot(snap: &TreeSnapshot) -> ManifestLintCollection {
    let mut collection = ManifestLintCollection {
        configs: BTreeMap::new(),
        malformed: snap.malformed_manifests.clone(),
    };
    for manifest in &snap.manifests {
        let has_package = manifest.table.contains_key("package");
        let has_workspace = manifest.table.contains_key("workspace");
        let lints = normalized_lints_projection(&manifest.table);
        let workspace_lints = manifest
            .table
            .get("workspace")
            .and_then(|w| w.as_table())
            .and_then(|w| w.get("lints"))
            .cloned();
        collection.configs.insert(
            manifest.rel.clone(),
            ManifestLintConfig {
                has_package,
                has_workspace,
                lints,
                workspace_lints,
            },
        );
    }
    collection
}

#[cfg(test)]
fn collect_manifest_lint_configs(root: &Path) -> Result<ManifestLintCollection, String> {
    let snap = TreeSnapshot::scan(root)?;
    Ok(manifest_lint_configs_from_snapshot(&snap))
}

/// Build the exact malformed-manifest rejection shared by the build-key and
/// lint stages (`test-gate.sh` parity for the diagnostic prefix).
fn malformed_manifest_rejection(mut malformed: Vec<(String, String)>) -> StaticRejection {
    malformed.sort_by(|a, b| a.0.cmp(&b.0));
    let detail = malformed
        .iter()
        .map(|(rel, err)| format!("{rel} ({err})"))
        .collect::<Vec<_>>()
        .join(" ");
    let rels = malformed
        .iter()
        .map(|(rel, _)| rel.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    StaticRejection {
        stdout_lines: vec![format!(
            "| candidate Cargo.toml is malformed and cannot be audited: {detail} "
        )],
        reason: format!("candidate Cargo.toml does not parse: {rels}"),
    }
}

/// Collect raw `clippy.toml` / `.clippy.toml` lines as `"<rel>: <raw line>"`
/// in sorted path order from the paths already captured by [`TreeSnapshot`].
fn collect_clippy_lines_from_files(root: &Path, rels: &[String]) -> Result<Vec<String>, String> {
    let mut lines = Vec::new();
    for rel in rels {
        let stripped = rel.strip_prefix("./").unwrap_or(rel);
        let content = read_confined_utf8_bounded(root, stripped, "clippy.toml")?;
        for raw_line in content.lines() {
            lines.push(format!("{rel}: {raw_line}"));
        }
    }
    Ok(lines)
}

/// Project the ROOT-level lint configuration of one parsed manifest.
///
/// Codex R2 finding 5: Cargo only honors a top-level `[lints]` table (and the
/// top-level dotted/inline spellings `lints.workspace = true` /
/// `lints = { workspace = true }` that parse into the root table). A `lints`
/// key nested inside `[package]` — produced by writing those dotted/inline
/// keys AFTER a `[package]` header, or by `package.lints = ...` — is not a
/// Cargo lint configuration and must not be hoisted. The shell parity
/// fixtures therefore place the positive dotted/inline spellings before the
/// `[package]` header; package-scoped spellings are negative cases that must
/// fail the new-crate inheritance obligation.
fn normalized_lints_projection(table: &toml::Table) -> Option<toml::Value> {
    table.get("lints").cloned()
}

/// True when a new package manifest only inherits workspace lints through
/// the canonical single-key projection `lints = { workspace = true }`, in
/// any TOML spelling (`[lints]` table + `workspace = true`, dotted
/// `lints.workspace = true`, or inline table).
///
/// The presence of a `[workspace.lints]` table is intentionally NOT checked
/// here: a virtual-to-package transition (and the canonical workspace-root
/// crate) keeps that shared table beside the new package's inheritance
/// marker. Its preservation/equality is enforced independently by the caller
/// for same-path transitions (Codex R3 P1 #5).
fn is_pure_workspace_inheritance(cfg: &ManifestLintConfig) -> bool {
    let Some(toml::Value::Table(lints)) = &cfg.lints else {
        return false;
    };
    lints.len() == 1 && lints.get("workspace") == Some(&toml::Value::Boolean(true))
}

/// Join a package-relative prefix and target suffix into a normalized
/// `./`-prefixed workspace-relative key.
fn crate_root_key(prefix: &str, suffix: &str) -> String {
    let prefix = prefix.trim_matches('/');
    let suffix = suffix.trim_start_matches('/');
    if prefix.is_empty() {
        format!("./{suffix}")
    } else {
        format!("./{prefix}/{suffix}")
    }
}

/// Normalize a manifest-relative target path against the package directory,
/// returning a `./`-prefixed key. Absolute escapes and empty results yield
/// `None`.
fn manifest_target_key(pkg_dir: &str, target: &str) -> Option<String> {
    if target.starts_with('/') {
        return None;
    }
    let mut parts: Vec<String> = pkg_dir
        .split('/')
        .filter(|part| !part.is_empty())
        .map(str::to_string)
        .collect();
    for segment in target.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other.to_string()),
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("./{}", parts.join("/")))
    }
}

/// Hard bound on distinct package directories allowed to claim the same crate
/// root file. Prevents multi-owner O(M * F) amplification DoS while failing
/// closed so decoy packages cannot evict a real crate's `CARGO_MANIFEST_DIR`.
const MAX_OWNERS_PER_CRATE_ROOT: usize = 16;

/// Crate-root classification inputs: a `crate_root_key -> owning pkg_dirs`
/// multi-owner map plus the set of real package directories (validated Cargo
/// packages / workspace members, and the repository root `""`) used to keep
/// the layout fallback strict and to seed `CARGO_MANIFEST_DIR` ownership.
#[derive(Debug, Default)]
struct CrateLayout {
    crate_roots: BTreeMap<String, BTreeSet<String>>,
    package_dirs: BTreeSet<String>,
}

impl CrateLayout {
    fn add_crate_root(&mut self, key: String, pkg_dir: String) -> Result<(), String> {
        if let Some(owners) = self.crate_roots.get_mut(&key) {
            owners.insert(pkg_dir);
            if owners.len() > MAX_OWNERS_PER_CRATE_ROOT {
                return Err(format!(
                    "crate root `{key}` claimed by more than {MAX_OWNERS_PER_CRATE_ROOT} distinct \
                     packages"
                ));
            }
        } else {
            let mut owners = BTreeSet::new();
            owners.insert(pkg_dir);
            self.crate_roots.insert(key, owners);
        }
        Ok(())
    }

    /// Return every package root directory (relative to the audited repository
    /// root, `""` for the root package) that owns `rel`. Exact manifest target
    /// keys in `crate_roots` keep ALL claiming package directories so a decoy
    /// nested package (`[lib] path = "../../src/lib.rs"`) cannot overwrite the
    /// real enclosing crate's `CARGO_MANIFEST_DIR`. Otherwise use the longest
    /// `package_dirs` entry that is a path-component prefix of `rel`.
    fn manifest_dirs_for(&self, rel: &str) -> Vec<String> {
        if let Some(pkg_dirs) = self.crate_roots.get(rel)
            && !pkg_dirs.is_empty()
        {
            return pkg_dirs.iter().cloned().collect();
        }
        let stripped = rel.strip_prefix("./").unwrap_or(rel);
        let normalized = format!("./{stripped}");
        if let Some(pkg_dirs) = self.crate_roots.get(&normalized)
            && !pkg_dirs.is_empty()
        {
            return pkg_dirs.iter().cloned().collect();
        }
        let mut best = "";
        for dir in &self.package_dirs {
            if dir.is_empty() {
                continue;
            }
            if let Some(rest) = stripped.strip_prefix(dir.as_str())
                && rest.starts_with('/')
                && dir.len() > best.len()
            {
                best = dir.as_str();
            }
        }
        vec![best.to_string()]
    }

    #[cfg(test)]
    fn manifest_dir_for(&self, rel: &str) -> String {
        self.manifest_dirs_for(rel)
            .into_iter()
            .next()
            .unwrap_or_default()
    }
}

/// Fallback crate-root classification by layout for paths not captured by a
/// manifest table: `lib.rs`/`main.rs`/`build.rs` at a package root or its
/// `src/`, `src/bin/*.rs`, and direct package-level `tests/*.rs` /
/// `examples/*.rs` / `benches/*.rs` integration targets. `mod.rs` is a
/// no-stem root anywhere because its own directory is already the module
/// directory.
fn is_crate_root_rel(
    rel: &str,
    crate_roots: &BTreeMap<String, BTreeSet<String>>,
    package_dirs: &BTreeSet<String>,
) -> bool {
    if crate_roots.contains_key(rel) {
        return true;
    }
    let stripped = rel.strip_prefix("./").unwrap_or(rel);
    let comps: Vec<&str> = stripped
        .split('/')
        .filter(|part| !part.is_empty())
        .collect();
    let Some(file) = comps.last().copied() else {
        return false;
    };
    if file == "mod.rs" {
        return true;
    }
    let is_package_dir = |dir: &str| package_dirs.contains(dir);
    let parent_dir = comps[..comps.len().saturating_sub(1)].join("/");
    if matches!(file, "lib.rs" | "main.rs" | "build.rs") {
        if is_package_dir(&parent_dir) {
            return true;
        }
        if parent_dir == "src" {
            if is_package_dir("") {
                return true;
            }
        } else if let Some(pkg_dir) = parent_dir.strip_suffix("/src")
            && is_package_dir(pkg_dir)
        {
            return true;
        }
    }
    if Path::new(file).extension().is_some_and(|ext| ext == "rs") {
        let n = comps.len();
        if n >= 3
            && comps[n - 3] == "src"
            && comps[n - 2] == "bin"
            && is_package_dir(&comps[..n - 3].join("/"))
        {
            return true;
        }
        if n >= 2
            && matches!(comps[n - 2], "tests" | "examples" | "benches")
            && is_package_dir(&comps[..n - 2].join("/"))
        {
            return true;
        }
    }
    false
}

fn normalize_workspace_pattern(pattern: &str) -> String {
    let trimmed = pattern.trim();
    let trimmed = trimmed.strip_prefix("./").unwrap_or(trimmed);
    trimmed.trim_matches('/').to_string()
}

fn glob_matches_path(pattern: &str, text: &str) -> bool {
    let pattern_parts: Vec<&str> = pattern
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    let text_parts: Vec<&str> = text
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    match_segments(&pattern_parts, &text_parts)
}

fn dir_matches_any_pattern(dir: &str, patterns: &[String]) -> bool {
    patterns
        .iter()
        .any(|pattern| glob_matches_path(pattern, dir))
}

fn manifest_is_package(table: &toml::Table) -> bool {
    table.get("package").is_some_and(toml::Value::is_table)
}

fn collect_dep_table_paths(
    deps: &toml::Table,
    pkg_dir: &str,
    workspace_deps: Option<&toml::Table>,
    out: &mut Vec<String>,
) {
    for (name, dep) in deps {
        let Some(dep_table) = dep.as_table() else {
            continue;
        };
        if let Some(path) = dep_table.get("path").and_then(toml::Value::as_str) {
            if let Some(key) = manifest_target_key(pkg_dir, path) {
                out.push(key.strip_prefix("./").unwrap_or(&key).to_string());
            }
            continue;
        }
        let inherited = dep_table.get("workspace") == Some(&toml::Value::Boolean(true));
        if inherited
            && let Some(ws_deps) = workspace_deps
            && let Some(ws_dep) = ws_deps.get(name).and_then(toml::Value::as_table)
            && let Some(path) = ws_dep.get("path").and_then(toml::Value::as_str)
            && let Some(key) = manifest_target_key("", path)
        {
            out.push(key.strip_prefix("./").unwrap_or(&key).to_string());
        }
    }
}

fn dependency_path_targets(
    table: &toml::Table,
    pkg_dir: &str,
    workspace_deps: Option<&toml::Table>,
) -> Vec<String> {
    let mut out = Vec::new();
    for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(deps) = table.get(section).and_then(toml::Value::as_table) {
            collect_dep_table_paths(deps, pkg_dir, workspace_deps, &mut out);
        }
    }
    if let Some(targets) = table.get("target").and_then(toml::Value::as_table) {
        for target in targets.values() {
            let Some(target_table) = target.as_table() else {
                continue;
            };
            for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
                if let Some(deps) = target_table.get(section).and_then(toml::Value::as_table) {
                    collect_dep_table_paths(deps, pkg_dir, workspace_deps, &mut out);
                }
            }
        }
    }
    out
}

/// True when `candidate` lies inside one of the reserved Cargo source
/// directories (`src`, `tests`, `examples`, `benches`) of an accepted ancestor
/// package, rejecting decoy manifests such as `src/Cargo.toml`.
fn lies_in_reserved_source_dir(candidate: &str, accepted_ancestors: &[String]) -> bool {
    accepted_ancestors.iter().any(|ancestor| {
        let rel = if ancestor.is_empty() {
            candidate
        } else {
            let Some(rest) = candidate
                .strip_prefix(ancestor.as_str())
                .and_then(|rest| rest.strip_prefix('/'))
            else {
                return false;
            };
            rest
        };
        matches!(
            rel.split('/').next().unwrap_or(""),
            "src" | "tests" | "examples" | "benches"
        )
    })
}

/// Collect path targets declared by the root workspace's
/// `[workspace.dependencies]` and `[patch.*]` tables; paths are relative to
/// the workspace root manifest.
fn workspace_root_path_targets(root_table: &toml::Table) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(workspace) = root_table.get("workspace").and_then(toml::Value::as_table)
        && let Some(deps) = workspace
            .get("dependencies")
            .and_then(toml::Value::as_table)
    {
        collect_dep_table_paths(deps, "", None, &mut out);
    }
    if let Some(patches) = root_table.get("patch").and_then(toml::Value::as_table) {
        for patch_group in patches.values() {
            if let Some(deps) = patch_group.as_table() {
                collect_dep_table_paths(deps, "", None, &mut out);
            }
        }
    }
    out
}

/// Determine which directories containing a `Cargo.toml` are real Cargo
/// package owners. A root `[workspace]` manifest restricts nested owners to
/// its declared members (including glob patterns and workspace excludes) plus
/// transitive path dependencies (including `{ workspace = true }` resolved
/// through `[workspace.dependencies]`), `[workspace.dependencies]` path
/// targets, and `[patch.*]` path targets; non-root owners must declare
/// `[package]` and must not sit inside an enclosing package's reserved Cargo
/// source directories (`src`, `tests`, `examples`, `benches`). Without a root
/// workspace, nested manifests are accepted only when they declare `[package]`
/// and are not reserved decoys such as `src/Cargo.toml`.
#[allow(clippy::too_many_lines)]
fn resolve_real_package_dirs(manifest_tables: &BTreeMap<String, toml::Table>) -> BTreeSet<String> {
    let mut dirs = BTreeSet::new();
    dirs.insert(String::new());
    let root_table = manifest_tables.get("");
    let root_workspace = root_table
        .and_then(|table| table.get("workspace"))
        .and_then(toml::Value::as_table);
    if let Some(workspace) = root_workspace {
        let excludes: Vec<String> = workspace
            .get("exclude")
            .and_then(toml::Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(toml::Value::as_str)
                    .map(normalize_workspace_pattern)
                    .filter(|pattern| !pattern.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let workspace_deps = workspace
            .get("dependencies")
            .and_then(toml::Value::as_table);
        let mut queue: VecDeque<String> = VecDeque::new();
        if root_table.is_some_and(manifest_is_package) {
            queue.push_back(String::new());
        }
        if let Some(members) = workspace.get("members").and_then(toml::Value::as_array) {
            for raw_pattern in members.iter().filter_map(toml::Value::as_str) {
                let pattern = normalize_workspace_pattern(raw_pattern);
                if pattern.is_empty() {
                    continue;
                }
                if pattern.contains(['*', '?']) {
                    for candidate in manifest_tables.keys() {
                        if !candidate.is_empty()
                            && glob_matches_path(&pattern, candidate)
                            && !dir_matches_any_pattern(candidate, &excludes)
                        {
                            queue.push_back(candidate.clone());
                        }
                    }
                } else if manifest_tables.contains_key(&pattern)
                    && !dir_matches_any_pattern(&pattern, &excludes)
                {
                    queue.push_back(pattern);
                }
            }
        }
        if let Some(root_table) = root_table {
            for target in workspace_root_path_targets(root_table) {
                if target.is_empty()
                    || dir_matches_any_pattern(&target, &excludes)
                    || !manifest_tables.contains_key(&target)
                {
                    continue;
                }
                queue.push_back(target);
            }
        }
        let mut processed: BTreeSet<String> = BTreeSet::new();
        let mut candidates: BTreeSet<String> = BTreeSet::new();
        while let Some(pkg_dir) = queue.pop_front() {
            if !processed.insert(pkg_dir.clone()) {
                continue;
            }
            let Some(table) = manifest_tables.get(&pkg_dir) else {
                continue;
            };
            if pkg_dir.is_empty() {
                if !manifest_is_package(table) {
                    // Virtual workspace roots still own root-relative source
                    // fallbacks through the default `""` entry.
                    continue;
                }
            } else {
                if !manifest_is_package(table) {
                    // Non-root package owners must declare `[package]`.
                    continue;
                }
                candidates.insert(pkg_dir.clone());
            }
            for dep_dir in dependency_path_targets(table, &pkg_dir, workspace_deps) {
                if dep_dir.is_empty()
                    || dir_matches_any_pattern(&dep_dir, &excludes)
                    || !manifest_tables.contains_key(&dep_dir)
                {
                    continue;
                }
                if !processed.contains(&dep_dir) {
                    queue.push_back(dep_dir);
                }
            }
        }
        // Every package reachable from the root workspace graph (members,
        // transitive path deps, `[workspace.dependencies]`, `[patch.*]`) is
        // genuinely built by Cargo — even if its relative directory starts
        // with `src`, `tests`, `examples`, or `benches` (Audit 132 P1-1).
        dirs.extend(candidates);
        return dirs;
    }
    let mut candidates: Vec<String> = manifest_tables
        .iter()
        .filter(|(dir, table)| !dir.is_empty() && manifest_is_package(table))
        .map(|(dir, _)| dir.clone())
        .collect();
    candidates.sort_by(|a, b| {
        a.matches('/')
            .count()
            .cmp(&b.matches('/').count())
            .then_with(|| a.cmp(b))
    });
    // Without a root workspace, guard against unreferenced decoy manifests
    // under an enclosing package's reserved Cargo source dirs; only treat root
    // `""` as an enclosing package when the root manifest actually defines
    // `[package]`.
    let mut accepted: Vec<String> = Vec::new();
    if root_table.is_some_and(manifest_is_package) {
        accepted.push(String::new());
    }
    for candidate in candidates {
        if lies_in_reserved_source_dir(&candidate, &accepted) {
            continue;
        }
        accepted.push(candidate.clone());
        dirs.insert(candidate);
    }
    dirs
}

/// Collect every crate-root `.rs` file under `root` from the already-parsed
/// manifests in [`TreeSnapshot`]: Cargo manifest package targets (`src/lib.rs`,
/// `src/main.rs`, auto-discovered `src/bin/*.rs`, `tests/`, `examples/`,
/// `benches/`, plus explicit `[lib]` / `[[bin]]` / `[[test]]` / `[[example]]` /
/// `[[bench]]` `path` entries) and the layout fallbacks in
/// [`is_crate_root_rel`].
#[allow(clippy::too_many_lines)]
fn collect_crate_roots_from_snapshot(
    root: &Path,
    snap: &TreeSnapshot,
) -> Result<CrateLayout, String> {
    let manifest_tables: BTreeMap<String, toml::Table> = snap
        .manifests
        .iter()
        .map(|m| (m.pkg_dir.clone(), m.table.clone()))
        .collect();
    let mut layout = CrateLayout {
        crate_roots: BTreeMap::new(),
        package_dirs: resolve_real_package_dirs(&manifest_tables),
    };
    let real_dirs: Vec<String> = layout.package_dirs.iter().cloned().collect();
    for pkg_dir in &real_dirs {
        let Some(table) = manifest_tables.get(pkg_dir) else {
            continue;
        };
        for suffix in ["src/lib.rs", "src/main.rs", "build.rs"] {
            layout.add_crate_root(crate_root_key(pkg_dir, suffix), pkg_dir.clone())?;
        }
        for dir in ["src/bin", "tests", "examples", "benches"] {
            let dir_rel = crate_root_key(pkg_dir, dir);
            let dir_full = root.join(dir_rel.strip_prefix("./").unwrap_or(&dir_rel));
            // `symlink_metadata` is an lstat: a symlinked target directory is
            // never traversed by crate-root discovery.
            let Ok(dir_meta) = fs::symlink_metadata(&dir_full) else {
                continue;
            };
            if !dir_meta.file_type().is_dir() {
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir_full) else {
                continue;
            };
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                let Ok(meta) = fs::symlink_metadata(entry.path()) else {
                    continue;
                };
                let ft = meta.file_type();
                if ft.is_dir() {
                    let main_rs = entry.path().join("main.rs");
                    if fs::symlink_metadata(&main_rs).is_ok_and(|m| m.file_type().is_file()) {
                        layout.add_crate_root(
                            crate_root_key(&dir_rel[2..], &format!("{name}/main.rs")),
                            pkg_dir.clone(),
                        )?;
                    }
                } else if ft.is_file()
                    && Path::new(&name).extension().is_some_and(|ext| ext == "rs")
                {
                    layout.add_crate_root(crate_root_key(&dir_rel[2..], &name), pkg_dir.clone())?;
                }
            }
        }
        if let Some(path) = table
            .get("lib")
            .and_then(|lib| lib.get("path"))
            .and_then(toml::Value::as_str)
            && let Some(key) = manifest_target_key(pkg_dir, path)
        {
            layout.add_crate_root(key, pkg_dir.clone())?;
        }
        for target_key in ["bin", "test", "example", "bench"] {
            let Some(entries) = table.get(target_key).and_then(toml::Value::as_array) else {
                continue;
            };
            for entry in entries {
                if let Some(path) = entry.get("path").and_then(toml::Value::as_str)
                    && let Some(key) = manifest_target_key(pkg_dir, path)
                {
                    layout.add_crate_root(key, pkg_dir.clone())?;
                }
            }
        }
    }
    Ok(layout)
}

#[cfg(test)]
fn collect_crate_roots(root: &Path) -> Result<CrateLayout, String> {
    let snap = TreeSnapshot::scan(root)?;
    collect_crate_roots_from_snapshot(root, &snap)
}

/// Record an explicit `#[path]` / `include!` target as path-or-include origin
/// without ever overwriting a default-mod-resolution origin, carrying the
/// declaring package's `manifest_dir` (so `env!("CARGO_MANIFEST_DIR")` inside
/// cross-package `include!` targets resolves against the owning crate), and
/// enqueue the newly discovered / state-changed `(rel, origin, manifest_dir)`
/// state.
type SourceOriginStates = BTreeSet<(SourceOrigin, String)>;

fn mark_explicit_target(
    root: &Path,
    target_rel: &str,
    manifest_dir: &str,
    origins: &mut BTreeMap<String, SourceOriginStates>,
    file_cache: &mut BTreeMap<String, Arc<str>>,
    queue: &mut VecDeque<(String, SourceOrigin, String)>,
) {
    let mut enqueue = origins
        .entry(target_rel.to_string())
        .or_default()
        .insert((SourceOrigin::PathAttrOrInclude, manifest_dir.to_string()));
    if !file_cache.contains_key(target_rel)
        && let Ok(Some(content)) = read_path_module_target(root, target_rel)
    {
        file_cache.insert(target_rel.to_string(), Arc::from(content));
        enqueue = true;
    }
    if enqueue {
        queue.push_back((
            target_rel.to_string(),
            SourceOrigin::PathAttrOrInclude,
            manifest_dir.to_string(),
        ));
    }
}

/// Incremental fixed-point prepass that determines every origin (default
/// module resolution and/or explicit `#[path]`/`include!`) and owning
/// `CARGO_MANIFEST_DIR` package directory through which each source file is
/// reached. Shares `file_cache` (`Arc<str>`) with `collect_crate_lints` so
/// each discovered source file is read from disk at most once without
/// duplicating its bytes.
#[allow(clippy::too_many_lines)]
fn prepass_source_origins(
    root: &Path,
    initial_rels: &[String],
    layout: &CrateLayout,
    file_cache: &mut BTreeMap<String, Arc<str>>,
) -> BTreeMap<String, SourceOriginStates> {
    let mut origins: BTreeMap<String, SourceOriginStates> = BTreeMap::new();
    let mut queue: VecDeque<(String, SourceOrigin, String)> = VecDeque::new();
    for rel in initial_rels {
        for manifest_dir in layout.manifest_dirs_for(rel) {
            if origins
                .entry(rel.clone())
                .or_default()
                .insert((SourceOrigin::DefaultModResolution, manifest_dir.clone()))
            {
                queue.push_back((
                    rel.clone(),
                    SourceOrigin::DefaultModResolution,
                    manifest_dir,
                ));
            }
        }
    }
    for (key, pkg_dirs) in &layout.crate_roots {
        let stripped = key.strip_prefix("./").unwrap_or(key);
        if !file_cache.contains_key(key) && !file_cache.contains_key(stripped) {
            let Ok(Some(content)) = read_path_module_target(root, key) else {
                continue;
            };
            file_cache.insert(key.clone(), Arc::from(content));
        }
        if !file_cache.contains_key(key) {
            continue;
        }
        for pkg_dir in pkg_dirs {
            if origins
                .entry(key.clone())
                .or_default()
                .insert((SourceOrigin::DefaultModResolution, pkg_dir.clone()))
            {
                queue.push_back((
                    key.clone(),
                    SourceOrigin::DefaultModResolution,
                    pkg_dir.clone(),
                ));
            }
        }
    }
    let mut processed: BTreeSet<(String, SourceOrigin, String)> = BTreeSet::new();
    while let Some((rel, origin, manifest_dir)) = queue.pop_front() {
        if !processed.insert((rel.clone(), origin, manifest_dir.clone())) {
            continue;
        }
        let Some(content) = file_cache.get(&rel).cloned() else {
            continue;
        };
        let is_root = is_crate_root_rel(&rel, &layout.crate_roots, &layout.package_dirs);
        if let Ok(targets) = extract_path_module_targets(&content) {
            for target in targets {
                if let Ok(target_rels) =
                    resolve_path_attribute_targets(&rel, &target, origin, is_root)
                {
                    for target_rel in target_rels {
                        mark_explicit_target(
                            root,
                            &target_rel,
                            &manifest_dir,
                            &mut origins,
                            file_cache,
                            &mut queue,
                        );
                    }
                }
            }
        }
        if let Ok(includes) = extract_include_targets(&content, &manifest_dir) {
            for include in includes {
                if let Ok(target_rel) = resolve_include_target(&rel, &include.argument) {
                    mark_explicit_target(
                        root,
                        &target_rel,
                        &manifest_dir,
                        &mut origins,
                        file_cache,
                        &mut queue,
                    );
                }
            }
        }
        if let Ok(plain_targets) = extract_default_mod_targets(&content) {
            for target in plain_targets {
                if let Ok(target_rels) = resolve_default_mod_targets(&rel, &target, origin, is_root)
                {
                    for target_rel in target_rels {
                        let newly_loaded = if file_cache.contains_key(&target_rel) {
                            false
                        } else {
                            match read_path_module_target(root, &target_rel) {
                                Ok(Some(target_content)) => {
                                    file_cache
                                        .insert(target_rel.clone(), Arc::from(target_content));
                                    true
                                }
                                _ => continue,
                            }
                        };
                        let inserted = origins
                            .entry(target_rel.clone())
                            .or_default()
                            .insert((SourceOrigin::DefaultModResolution, manifest_dir.clone()));
                        if inserted || newly_loaded {
                            queue.push_back((
                                target_rel,
                                SourceOrigin::DefaultModResolution,
                                manifest_dir.clone(),
                            ));
                        }
                    }
                }
            }
        }
    }
    origins
}

/// Structured crate-level lint entry `(rel, scope, compact_attr)` so file
/// names containing `|` (for example `evil|file.rs`) cannot shift or collide
/// with delimiter packing.
type LintKey = (String, String, String);

/// Look up `rel_key` in the shared `Arc<str>` file cache before falling back
/// to [`read_path_module_target`]. Missing or errored paths are not cached so
/// every error/missing-target diagnostic behaves identically.
fn load_cached_module_target(
    root: &Path,
    rel_key: &str,
    file_cache: &mut BTreeMap<String, Arc<str>>,
) -> Result<Option<Arc<str>>, String> {
    if let Some(existing) = file_cache.get(rel_key) {
        return Ok(Some(Arc::clone(existing)));
    }
    match read_path_module_target(root, rel_key)? {
        Some(content) => {
            let shared: Arc<str> = Arc::from(content);
            file_cache.insert(rel_key.to_string(), Arc::clone(&shared));
            Ok(Some(shared))
        }
        None => Ok(None),
    }
}

/// Collect every gate-relevant inner lint attribute in `.rs` files AND in
/// non-`.rs` module files reached through `#[path = "..."] mod ...;`
/// declarations or statically resolved `include!(...)` edges, reusing the
/// already-walked [`TreeSnapshot`] and sharing one `Arc<str>` file cache
/// across the prepass and main walk.
#[allow(clippy::too_many_lines)]
fn collect_crate_lints_from_snapshot(
    root: &Path,
    snap: &TreeSnapshot,
) -> Result<BTreeSet<LintKey>, String> {
    let mut set = BTreeSet::new();
    let mut visited: BTreeSet<(String, SourceOrigin, String)> = BTreeSet::new();
    let mut linted: BTreeSet<String> = BTreeSet::new();
    let mut file_cache: BTreeMap<String, Arc<str>> = BTreeMap::new();
    let mut queue: VecDeque<(String, SourceOrigin, String)> = VecDeque::new();
    let layout = collect_crate_roots_from_snapshot(root, snap)?;
    let mut initial_rels: Vec<String> = Vec::with_capacity(snap.rs_files.len());
    let mut seeded_rels: BTreeSet<String> = BTreeSet::new();
    for rel in &snap.rs_files {
        let stripped = rel.strip_prefix("./").unwrap_or(rel);
        let content = read_confined_utf8_bounded(root, stripped, "Rust source")?;
        seeded_rels.insert(rel.clone());
        file_cache.insert(rel.clone(), Arc::from(content));
        initial_rels.push(rel.clone());
    }
    // Seed every existing manifest-declared crate target (including explicit
    // non-`.rs` target paths such as `[lib] path = "src/evil.inc"`), not just
    // `.rs` files found by the directory walk.
    for key in layout.crate_roots.keys() {
        if seeded_rels.contains(key) {
            continue;
        }
        if let Some(content) = read_path_module_target(root, key)? {
            seeded_rels.insert(key.clone());
            file_cache.insert(key.clone(), Arc::from(content));
            initial_rels.push(key.clone());
        }
    }
    let origins = prepass_source_origins(root, &initial_rels, &layout, &mut file_cache);
    for rel in initial_rels {
        let rel_states: Vec<(SourceOrigin, String)> = origins
            .get(&rel)
            .cloned()
            .unwrap_or_else(|| {
                layout
                    .manifest_dirs_for(&rel)
                    .into_iter()
                    .map(|manifest_dir| (SourceOrigin::DefaultModResolution, manifest_dir))
                    .collect()
            })
            .into_iter()
            .collect();
        for (origin, manifest_dir) in rel_states {
            if visited.insert((rel.clone(), origin, manifest_dir.clone())) {
                queue.push_back((rel.clone(), origin, manifest_dir));
            }
        }
    }
    while let Some((rel, origin, manifest_dir)) = queue.pop_front() {
        let Some(content) = file_cache.get(&rel).cloned() else {
            continue;
        };
        if linted.insert(rel.clone()) {
            extract_crate_lints_into(&rel, &content, &mut set);
        }
        let is_root = is_crate_root_rel(&rel, &layout.crate_roots, &layout.package_dirs);
        let declaring_states: Vec<(SourceOrigin, String)> = origins
            .get(&rel)
            .cloned()
            .unwrap_or_else(|| BTreeSet::from([(origin, manifest_dir.clone())]))
            .into_iter()
            .collect();
        for target in extract_path_module_targets(&content)? {
            let resolved = resolve_path_attribute_targets(&rel, &target, origin, is_root)?;
            let mut any_present = false;
            let mut first_resolved: Option<String> = None;
            for target_rel in resolved {
                if first_resolved.is_none() {
                    first_resolved = Some(target_rel.clone());
                }
                if load_cached_module_target(root, &target_rel, &mut file_cache)?.is_some() {
                    any_present = true;
                    if visited.insert((
                        target_rel.clone(),
                        SourceOrigin::PathAttrOrInclude,
                        manifest_dir.clone(),
                    )) {
                        queue.push_back((
                            target_rel,
                            SourceOrigin::PathAttrOrInclude,
                            manifest_dir.clone(),
                        ));
                    }
                }
            }
            if !any_present && !target.cfg_gated {
                // Multiple origins/inline alternatives can legitimately map the
                // same declaration to different paths; tolerate a missing
                // alternative when any other one exists.
                let mut alternate_present = false;
                for (other_origin, other_manifest) in &declaring_states {
                    if *other_origin == origin && *other_manifest == manifest_dir {
                        continue;
                    }
                    if let Ok(rels) =
                        resolve_path_attribute_targets(&rel, &target, *other_origin, is_root)
                    {
                        for candidate in rels {
                            if load_cached_module_target(root, &candidate, &mut file_cache)?
                                .is_some()
                            {
                                alternate_present = true;
                                break;
                            }
                        }
                    }
                    if alternate_present {
                        break;
                    }
                }
                if !alternate_present {
                    let missing = first_resolved.unwrap_or_else(|| target.path.clone());
                    return Err(format!(
                        "#[path] module target `{missing}` declared in `{rel}` is missing"
                    ));
                }
            }
        }
        for (include_idx, include) in extract_include_targets(&content, &manifest_dir)?
            .into_iter()
            .enumerate()
        {
            let target_rel = resolve_include_target(&rel, &include.argument)?;
            match load_cached_module_target(root, &target_rel, &mut file_cache)? {
                Some(_) => {
                    if visited.insert((
                        target_rel.clone(),
                        SourceOrigin::PathAttrOrInclude,
                        manifest_dir.clone(),
                    )) {
                        queue.push_back((
                            target_rel,
                            SourceOrigin::PathAttrOrInclude,
                            manifest_dir.clone(),
                        ));
                    }
                }
                None => {
                    if !include.cfg_gated {
                        // A file reachable from several crates evaluates
                        // CARGO_MANIFEST_DIR once per owning package; tolerate
                        // a missing alternative when another reachability
                        // state resolves the same include declaration.
                        let mut alternate_present = false;
                        for (other_origin, other_manifest) in &declaring_states {
                            if *other_origin == origin && *other_manifest == manifest_dir {
                                continue;
                            }
                            if let Ok(other_includes) =
                                extract_include_targets(&content, other_manifest)
                                && let Some(other_include) = other_includes.get(include_idx)
                                && let Ok(other_rel) =
                                    resolve_include_target(&rel, &other_include.argument)
                                && load_cached_module_target(root, &other_rel, &mut file_cache)?
                                    .is_some()
                            {
                                alternate_present = true;
                                break;
                            }
                        }
                        if !alternate_present {
                            return Err(format!(
                                "include! target `{target_rel}` declared in `{rel}` is missing"
                            ));
                        }
                    }
                }
            }
        }
        for target in extract_default_mod_targets(&content)? {
            for target_rel in resolve_default_mod_targets(&rel, &target, origin, is_root)? {
                if load_cached_module_target(root, &target_rel, &mut file_cache)?.is_some()
                    && visited.insert((
                        target_rel.clone(),
                        SourceOrigin::DefaultModResolution,
                        manifest_dir.clone(),
                    ))
                {
                    queue.push_back((
                        target_rel,
                        SourceOrigin::DefaultModResolution,
                        manifest_dir.clone(),
                    ));
                }
            }
        }
    }
    Ok(set)
}

#[cfg(test)]
fn collect_crate_lints(root: &Path) -> Result<BTreeSet<LintKey>, String> {
    let snap = TreeSnapshot::scan(root)?;
    collect_crate_lints_from_snapshot(root, &snap)
}

/// One `#[path = "..."] mod ...` declaration discovered in a source file,
/// together with every possible inline-`mod` directory component sequence
/// enclosing it and whether the module declaration is `#[cfg(...)]`-gated.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PathModuleTarget {
    path: String,
    inline_modules: Vec<Vec<String>>,
    cfg_gated: bool,
}

/// One pathless `mod name;` declaration together with every possible
/// inline-`mod` directory component sequence enclosing it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PlainModTarget {
    name: String,
    inline_modules: Vec<Vec<String>>,
}

/// Split an attribute meta list (`path = "x", cfg_attr(cond, path = "y")`)
/// at top-level commas, respecting nested delimiters, comments, and literals.
fn split_meta_items(bytes: &[u8]) -> Result<Vec<&[u8]>, String> {
    let mut items = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut pos = 0usize;
    while pos < bytes.len() {
        if let Some(next) = skip_lexed_token(bytes, pos) {
            pos = next;
            continue;
        }
        match bytes[pos] {
            b'(' | b'[' | b'{' => {
                depth += 1;
                pos += 1;
            }
            b')' | b']' | b'}' => {
                if depth == 0 {
                    return Err(format!(
                        "malformed attribute meta (unbalanced delimiter): {}",
                        String::from_utf8_lossy(bytes)
                    ));
                }
                depth -= 1;
                pos += 1;
            }
            b',' if depth == 0 => {
                items.push(&bytes[start..pos]);
                pos += 1;
                start = pos;
            }
            _ => pos += 1,
        }
    }
    if depth != 0 {
        return Err(format!(
            "malformed attribute meta (unbalanced delimiter): {}",
            String::from_utf8_lossy(bytes)
        ));
    }
    items.push(&bytes[start..]);
    Ok(items)
}

/// Scan from `open` (which must hold `open_byte`) to the matching
/// `close_byte`, skipping comments and literals.
fn scan_balanced_delimiter(
    bytes: &[u8],
    open: usize,
    open_byte: u8,
    close_byte: u8,
) -> Option<usize> {
    let mut depth = 1usize;
    let mut pos = open + 1;
    while pos < bytes.len() {
        if let Some(next) = skip_lexed_token(bytes, pos) {
            pos = next;
            continue;
        }
        if bytes[pos] == open_byte {
            depth += 1;
        } else if bytes[pos] == close_byte {
            depth -= 1;
            if depth == 0 {
                return Some(pos);
            }
        }
        pos += 1;
    }
    None
}

/// Parse a single string literal (ordinary or raw) at `pos`, decoding its
/// Rust escapes. Non-literal tokens are rejected fail-closed.
fn parse_module_string_literal(
    bytes: &[u8],
    pos: usize,
    context: &str,
) -> Result<(String, usize), String> {
    if bytes.get(pos) == Some(&b'"') {
        let end = skip_quoted_string(bytes, pos);
        if end <= pos + 1 || bytes.get(end - 1) != Some(&b'"') {
            return Err(format!(
                "malformed {context} attribute (unterminated string literal): {}",
                String::from_utf8_lossy(bytes)
            ));
        }
        let decoded = decode_rust_string_literal(&bytes[pos + 1..end - 1])?;
        return Ok((decoded, end));
    }
    if bytes.get(pos) == Some(&b'r') {
        let Some(end) = raw_string_span(bytes, pos) else {
            return Err(format!(
                "malformed {context} attribute (expected string literal): {}",
                String::from_utf8_lossy(bytes)
            ));
        };
        let mut quote = pos + 1;
        while bytes.get(quote) == Some(&b'#') {
            quote += 1;
        }
        if bytes.get(quote) != Some(&b'"') {
            return Err(format!(
                "malformed {context} attribute (expected string literal): {}",
                String::from_utf8_lossy(bytes)
            ));
        }
        let hash_count = quote - (pos + 1);
        let close_len = hash_count + 1;
        if end < quote + 1 + close_len || bytes.get(end - close_len) != Some(&b'"') {
            return Err(format!(
                "malformed {context} attribute (unterminated raw string literal): {}",
                String::from_utf8_lossy(bytes)
            ));
        }
        let inner = &bytes[quote + 1..end - close_len];
        let decoded = String::from_utf8(inner.to_vec())
            .map_err(|err| format!("{context} literal is not valid UTF-8: {err}"))?;
        return Ok((decoded, end));
    }
    Err(format!(
        "malformed {context} attribute (expected string literal): {}",
        String::from_utf8_lossy(bytes)
    ))
}

/// Maximum `cfg_attr(...)` nesting depth parsed before failing closed with a
/// deterministic malformed-attribute error (protects the recursive meta
/// parser from adversarial nesting).
const MAX_CFG_ATTR_DEPTH: usize = 64;

/// Maximum number of distinct inline-`mod` directory component alternatives
/// tracked for one `#[path]` declaration. Each enclosing inline module may
/// contribute several alternatives (for example a `cfg_attr` path override
/// plus the default module name), and the Cartesian product across owners
/// grows exponentially; exceeding this cap fails closed deterministically.
const MAX_INLINE_PATH_ALTERNATIVES: usize = 64;

/// Maximum nested inline-`mod` declaration depth whose paths are tracked.
/// Deeper adversarial nesting fails closed instead of running the recursive
/// module/path state machine unbounded.
const MAX_INLINE_MODULE_DEPTH: usize = 16;

/// Strip an optional Rust raw-identifier prefix `r#` before keyword matching
/// when it is followed by an identifier-start scalar. `r#path`, `r#cfg`,
/// `r#cfg_attr`, and raw `r#concat` spellings denote the same keywords as
/// their unprefixed forms and must not bypass attribute/include discovery.
fn skip_raw_ident_prefix(bytes: &[u8], pos: usize) -> usize {
    if keyword_matches_at(bytes, pos, b"r#")
        && char_at(bytes, pos + 2).is_some_and(|(ch, _)| is_rust_xid_start(ch))
    {
        pos + 2
    } else {
        pos
    }
}

/// Parse the meta list inside one outer attribute and push every
/// `path = "literal"` target it carries, recursively descending through
/// `cfg_attr(condition, ...)` payloads. Each emitted `(path, conditional)`
/// pair records whether the path came from a `cfg_attr` payload (and is
/// therefore conditionally active). A `path` item with a non-literal value
/// anywhere in a `cfg_attr` fails closed. `depth` bounds `cfg_attr` recursion.
fn parse_path_meta_items(
    bytes: &[u8],
    out: &mut Vec<(String, bool)>,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_CFG_ATTR_DEPTH {
        return Err(format!(
            "malformed cfg_attr attribute (nesting depth exceeds {MAX_CFG_ATTR_DEPTH}): {}",
            String::from_utf8_lossy(bytes)
        ));
    }
    for item in split_meta_items(bytes)? {
        let pos = skip_trivia(item, 0);
        if pos >= item.len() {
            continue;
        }
        let ident_pos = skip_raw_ident_prefix(item, pos);
        if keyword_matches_at(item, ident_pos, b"path")
            && is_ident_start_boundary(item, pos)
            && is_ident_end_boundary(item, ident_pos + 4)
        {
            let after = skip_trivia(item, ident_pos + 4);
            if item.get(after) != Some(&b'=') {
                return Err(format!(
                    "malformed #[path] attribute (missing `=`): {}",
                    String::from_utf8_lossy(bytes)
                ));
            }
            let value_pos = skip_trivia(item, after + 1);
            let (decoded, end) = parse_module_string_literal(item, value_pos, "#[path]")?;
            if skip_trivia(item, end) != item.len() {
                return Err(format!(
                    "malformed #[path] attribute (trailing tokens): {}",
                    String::from_utf8_lossy(bytes)
                ));
            }
            out.push((decoded, depth > 0));
        } else if keyword_matches_at(item, ident_pos, b"cfg_attr")
            && is_ident_start_boundary(item, pos)
            && is_ident_end_boundary(item, ident_pos + 8)
        {
            let after = skip_trivia(item, ident_pos + 8);
            if item.get(after) != Some(&b'(') {
                return Err(format!(
                    "malformed cfg_attr attribute (missing `(`): {}",
                    String::from_utf8_lossy(bytes)
                ));
            }
            let Some(close) = scan_balanced_delimiter(item, after, b'(', b')') else {
                return Err(format!(
                    "malformed cfg_attr attribute (unterminated meta list): {}",
                    String::from_utf8_lossy(bytes)
                ));
            };
            let parts = split_meta_items(&item[after + 1..close])?;
            for nested in parts.into_iter().skip(1) {
                parse_path_meta_items(nested, out, depth + 1)?;
            }
            if skip_trivia(item, close + 1) != item.len() {
                return Err(format!(
                    "malformed cfg_attr attribute (trailing tokens): {}",
                    String::from_utf8_lossy(bytes)
                ));
            }
        }
    }
    Ok(())
}

/// Return every `#[path = "..."]` (including nested `cfg_attr` path payloads)
/// value carried by the outer attribute contents `attr_inner`, paired with
/// whether the path was wrapped in a conditional `cfg_attr`. Other attributes
/// return an empty vector.
fn parse_path_attribute(attr_inner: &str) -> Result<Vec<(String, bool)>, String> {
    let mut paths = Vec::new();
    parse_path_meta_items(attr_inner.as_bytes(), &mut paths, 0)?;
    Ok(paths)
}

/// Three-valued evaluation of a `cfg` predicate for the trivial
/// `all()`/`any()`/`not(...)` fragment. Unknown atoms (features, targets,
/// `unix`, ...) stay `Unknown` so callers fail closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CfgEval {
    True,
    False,
    Unknown,
}

fn cfg_call_arguments<'a>(bytes: &'a [u8], pos: usize, keyword: &[u8]) -> Option<&'a [u8]> {
    let ident_pos = skip_raw_ident_prefix(bytes, pos);
    if !(is_ident_start_boundary(bytes, pos)
        && keyword_matches_at(bytes, ident_pos, keyword)
        && is_ident_end_boundary(bytes, ident_pos + keyword.len()))
    {
        return None;
    }
    let after = skip_trivia(bytes, ident_pos + keyword.len());
    if bytes.get(after) != Some(&b'(') {
        return None;
    }
    let close = scan_balanced_delimiter(bytes, after, b'(', b')')?;
    if skip_trivia(bytes, close + 1) != bytes.len() {
        return None;
    }
    Some(&bytes[after + 1..close])
}

fn eval_cfg_predicate(bytes: &[u8], depth: usize) -> Result<CfgEval, String> {
    if depth > MAX_CFG_ATTR_DEPTH {
        return Err(format!(
            "malformed cfg_attr attribute (nesting depth exceeds {MAX_CFG_ATTR_DEPTH}): {}",
            String::from_utf8_lossy(bytes)
        ));
    }
    let pos = skip_trivia(bytes, 0);
    if pos >= bytes.len() {
        return Ok(CfgEval::Unknown);
    }
    if let Some(inside) = cfg_call_arguments(bytes, pos, b"all") {
        let mut result = CfgEval::True;
        for item in split_meta_items(inside)? {
            if skip_trivia(item, 0) >= item.len() {
                continue;
            }
            match eval_cfg_predicate(item, depth + 1)? {
                CfgEval::False => return Ok(CfgEval::False),
                CfgEval::Unknown => result = CfgEval::Unknown,
                CfgEval::True => {}
            }
        }
        return Ok(result);
    }
    if let Some(inside) = cfg_call_arguments(bytes, pos, b"any") {
        let mut result = CfgEval::False;
        for item in split_meta_items(inside)? {
            if skip_trivia(item, 0) >= item.len() {
                continue;
            }
            match eval_cfg_predicate(item, depth + 1)? {
                CfgEval::True => return Ok(CfgEval::True),
                CfgEval::Unknown => result = CfgEval::Unknown,
                CfgEval::False => {}
            }
        }
        return Ok(result);
    }
    if let Some(inside) = cfg_call_arguments(bytes, pos, b"not") {
        let mut predicate: Option<&[u8]> = None;
        for item in split_meta_items(inside)? {
            if skip_trivia(item, 0) >= item.len() {
                continue;
            }
            if predicate.replace(item).is_some() {
                return Ok(CfgEval::Unknown);
            }
        }
        let Some(predicate) = predicate else {
            return Ok(CfgEval::Unknown);
        };
        return Ok(match eval_cfg_predicate(predicate, depth + 1)? {
            CfgEval::True => CfgEval::False,
            CfgEval::False => CfgEval::True,
            CfgEval::Unknown => CfgEval::Unknown,
        });
    }
    Ok(CfgEval::Unknown)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CfgDisableMode {
    /// True when the attribute CAN disable the annotated item under some target/feature.
    CanDisable,
    /// True only when the attribute PROVABLY disables the item under every target/feature.
    ProvablyDisable,
}

/// Whether an outer attribute is a `#[cfg(...)]` gate, including a `cfg(...)`
/// nested inside a `cfg_attr(...)` attribute payload (raw `r#` spellings
/// included). Trivial always-true predicates such as `cfg(all())`,
/// `cfg(not(any()))`, and `cfg_attr(any(), cfg(...))` are not gates because
/// they never disable the annotated item; unknown predicates remain gates so
/// callers preserve their fail-closed behavior.
fn attribute_is_cfg_gate(attr_inner: &str) -> Result<bool, String> {
    meta_contains_cfg_disable(attr_inner.as_bytes(), 0, CfgDisableMode::CanDisable)
}

/// Whether an outer/inner attribute provably disables the annotated item
/// across every build target/feature combination (`#[cfg(any())]`,
/// `#[cfg(not(all()))]`, `#[cfg(all(unix, any()))]`, or
/// `#[cfg_attr(all(), cfg(any()))]`). Unknown predicates such as `#[cfg(unix)]`
/// or `#[cfg(feature = "never")]` return `false` so opaque/unresolved
/// `include!(...)` invocations fail closed.
fn attribute_is_cfg_provably_false(attr_inner: &str) -> Result<bool, String> {
    meta_contains_cfg_disable(attr_inner.as_bytes(), 0, CfgDisableMode::ProvablyDisable)
}

fn meta_contains_cfg_disable(
    bytes: &[u8],
    depth: usize,
    mode: CfgDisableMode,
) -> Result<bool, String> {
    if depth > MAX_CFG_ATTR_DEPTH {
        return Err(format!(
            "malformed cfg_attr attribute (nesting depth exceeds {MAX_CFG_ATTR_DEPTH}): {}",
            String::from_utf8_lossy(bytes)
        ));
    }
    let items = split_meta_items(bytes)?;
    meta_items_disable(&items, depth, mode)
}

fn meta_items_disable(items: &[&[u8]], depth: usize, mode: CfgDisableMode) -> Result<bool, String> {
    if depth > MAX_CFG_ATTR_DEPTH {
        return Err(format!(
            "malformed cfg_attr attribute (nesting depth exceeds {MAX_CFG_ATTR_DEPTH})"
        ));
    }
    for &item in items {
        let pos = skip_trivia(item, 0);
        if pos >= item.len() {
            continue;
        }
        let ident_pos = skip_raw_ident_prefix(item, pos);
        if keyword_matches_at(item, ident_pos, b"cfg")
            && is_ident_start_boundary(item, pos)
            && is_ident_end_boundary(item, ident_pos + 3)
        {
            let after = skip_trivia(item, ident_pos + 3);
            if item.get(after) == Some(&b'(') {
                let Some(close) = scan_balanced_delimiter(item, after, b'(', b')') else {
                    return Ok(mode == CfgDisableMode::CanDisable);
                };
                let value = eval_cfg_predicate(&item[after + 1..close], depth + 1)?;
                let disables = match mode {
                    CfgDisableMode::CanDisable => value != CfgEval::True,
                    CfgDisableMode::ProvablyDisable => value == CfgEval::False,
                };
                if disables {
                    return Ok(true);
                }
            }
        }
        if keyword_matches_at(item, ident_pos, b"cfg_attr")
            && is_ident_start_boundary(item, pos)
            && is_ident_end_boundary(item, ident_pos + 8)
        {
            let after = skip_trivia(item, ident_pos + 8);
            if item.get(after) != Some(&b'(') {
                return Err(format!(
                    "malformed cfg_attr attribute (missing `(`): {}",
                    String::from_utf8_lossy(item)
                ));
            }
            let Some(close) = scan_balanced_delimiter(item, after, b'(', b')') else {
                return Err(format!(
                    "malformed cfg_attr attribute (unterminated meta list): {}",
                    String::from_utf8_lossy(item)
                ));
            };
            if skip_trivia(item, close + 1) != item.len() {
                return Err(format!(
                    "malformed cfg_attr attribute (trailing tokens): {}",
                    String::from_utf8_lossy(item)
                ));
            }
            let parts = split_meta_items(&item[after + 1..close])?;
            let mut parts_iter = parts.into_iter();
            let condition = parts_iter.next().unwrap_or(&[]);
            let condition_value = if skip_trivia(condition, 0) >= condition.len() {
                CfgEval::Unknown
            } else {
                eval_cfg_predicate(condition, depth + 1)?
            };
            let skip_payload = match mode {
                CfgDisableMode::CanDisable => condition_value == CfgEval::False,
                CfgDisableMode::ProvablyDisable => condition_value != CfgEval::True,
            };
            if skip_payload {
                continue;
            }
            let payloads: Vec<&[u8]> = parts_iter.collect();
            if meta_items_disable(&payloads, depth + 1, mode)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Decode the inside of a Rust string literal used by `#[path = "..."]`.
fn decode_rust_string_literal(inner: &[u8]) -> Result<String, String> {
    let mut out: Vec<u8> = Vec::with_capacity(inner.len());
    let mut i = 0usize;
    while i < inner.len() {
        let byte = inner[i];
        if byte != b'\\' {
            out.push(byte);
            i += 1;
            continue;
        }
        i += 1;
        let Some(&escape) = inner.get(i) else {
            return Err("trailing backslash in #[path] string literal".to_string());
        };
        i += 1;
        match escape {
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'\\' => out.push(b'\\'),
            b'0' => out.push(0),
            b'\'' => out.push(b'\''),
            b'"' => out.push(b'"'),
            b'\n' => {
                // Rust string continuation: `\` + newline skips the newline
                // and all following whitespace.
                while i < inner.len() {
                    let ws_len = rust_whitespace_byte_len(inner, i);
                    if ws_len == 0 {
                        break;
                    }
                    i += ws_len;
                }
            }
            b'\r' => {
                // `\` + CRLF string continuation (a lone CR is also accepted
                // as a line continuation by the Rust lexer).
                if inner.get(i) == Some(&b'\n') {
                    i += 1;
                }
                while i < inner.len() {
                    let ws_len = rust_whitespace_byte_len(inner, i);
                    if ws_len == 0 {
                        break;
                    }
                    i += ws_len;
                }
            }
            b'x' => {
                let hex = inner
                    .get(i..i + 2)
                    .and_then(|slice| std::str::from_utf8(slice).ok())
                    .and_then(|text| u8::from_str_radix(text, 16).ok())
                    .ok_or_else(|| "invalid \\x escape in #[path] string literal".to_string())?;
                out.push(hex);
                i += 2;
            }
            b'u' => {
                if inner.get(i) != Some(&b'{') {
                    return Err("invalid \\u escape in #[path] string literal".to_string());
                }
                i += 1;
                let start = i;
                while i < inner.len() && inner[i] != b'}' {
                    i += 1;
                }
                if i >= inner.len() {
                    return Err("unterminated \\u escape in #[path] string literal".to_string());
                }
                let hex = std::str::from_utf8(&inner[start..i])
                    .map_err(|_| "invalid \\u escape in #[path] string literal".to_string())?;
                let scalar = u32::from_str_radix(hex, 16)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or_else(|| "invalid \\u scalar in #[path] string literal".to_string())?;
                let mut buf = [0u8; 4];
                out.extend_from_slice(scalar.encode_utf8(&mut buf).as_bytes());
                i += 1;
            }
            other => {
                return Err(format!(
                    "unsupported escape `\\{}` in #[path] string literal",
                    other as char
                ));
            }
        }
    }
    String::from_utf8(out).map_err(|err| format!("#[path] literal is not valid UTF-8: {err}"))
}

/// Find every `#[path = "..."] mod ...` target in `content` (including
/// `cfg_attr`-wrapped path attributes), recording the inline-`mod` enclosing
/// module directory components and whether the declaration is `#[cfg(...)]`-
/// gated. Comments and literals are skipped by the shared lexer so a
/// commented/spoofed attribute cannot influence module discovery; other outer
/// attributes and visibility tokens between `#[path]` and `mod` are
/// tolerated.
fn extract_path_module_targets(content: &str) -> Result<Vec<PathModuleTarget>, String> {
    Ok(extract_module_targets(content)?.0)
}

fn extract_default_mod_targets(content: &str) -> Result<Vec<PlainModTarget>, String> {
    Ok(extract_module_targets(content)?.1)
}

#[allow(clippy::too_many_lines)]
fn extract_module_targets(
    content: &str,
) -> Result<(Vec<PathModuleTarget>, Vec<PlainModTarget>), String> {
    struct PendingMod {
        name: String,
        attr_paths: Vec<(String, bool)>,
        cfg_gated: bool,
    }
    struct BraceFrame {
        components: Vec<Vec<String>>,
        cfg_gated: bool,
        module_depth: usize,
    }
    let bytes = content.as_bytes();
    let n = bytes.len();
    let mut targets = Vec::new();
    let mut plain_targets = Vec::new();
    let mut pending_paths: Vec<(String, bool)> = Vec::new();
    let mut pending_cfg_gated: Vec<bool> = vec![false];
    let mut root_cfg_gated = false;
    let mut pending_mod: Option<PendingMod> = None;
    let mut brace_stack: Vec<BraceFrame> = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        if let Some(next) = skip_lexed_token(bytes, pos) {
            pos = next;
            continue;
        }
        let byte = bytes[pos];
        if byte == b'#' {
            let after_hash = skip_trivia(bytes, pos + 1);
            if after_hash < n && bytes[after_hash] == b'!' {
                let after_bang = skip_trivia(bytes, after_hash + 1);
                if after_bang < n
                    && bytes[after_bang] == b'['
                    && let Some(end) = scan_balanced_attr(bytes, after_bang)
                {
                    let inner = &content[after_bang + 1..end];
                    if attribute_is_cfg_gate(inner)? {
                        if let Some(top) = brace_stack.last_mut() {
                            top.cfg_gated = true;
                        } else {
                            root_cfg_gated = true;
                        }
                    }
                    pos = end + 1;
                    continue;
                }
                pos = after_hash + 1;
                continue;
            }
            if after_hash < n
                && bytes[after_hash] == b'['
                && let Some(end) = scan_balanced_attr(bytes, after_hash)
            {
                let inner = &content[after_hash + 1..end];
                let paths = parse_path_attribute(inner)?;
                if !paths.is_empty() {
                    pending_paths = paths;
                }
                if attribute_is_cfg_gate(inner)?
                    && let Some(last) = pending_cfg_gated.last_mut()
                {
                    *last = true;
                }
                pos = end + 1;
                continue;
            }
            pos += 1;
            continue;
        }
        if keyword_matches_at(bytes, pos, b"mod")
            && is_ident_start_boundary(bytes, pos)
            && is_ident_end_boundary(bytes, pos + 3)
            && let Some((path, terminator)) = parse_mod_path(bytes, pos + 3)
            && matches!(bytes.get(terminator), Some(b'{' | b';'))
        {
            let attr_paths = std::mem::take(&mut pending_paths);
            let cfg_gated = pending_cfg_gated.iter().any(|&gated| gated);
            pending_cfg_gated.fill(false);
            pending_mod = Some(PendingMod {
                name: path,
                attr_paths,
                cfg_gated,
            });
            pos = terminator;
            continue;
        }
        match byte {
            b'{' => {
                let parent_cfg_gated =
                    root_cfg_gated || brace_stack.last().is_some_and(|frame| frame.cfg_gated);
                let parent_module_depth = brace_stack.last().map_or(0, |frame| frame.module_depth);
                let pending = pending_mod.take();
                let pending_cfg = pending_cfg_gated.iter().any(|&gated| gated);
                let is_inline_module = pending.is_some();
                let module_depth = if is_inline_module {
                    let next = parent_module_depth + 1;
                    if next > MAX_INLINE_MODULE_DEPTH {
                        return Err(format!(
                            "inline module nesting depth exceeds {MAX_INLINE_MODULE_DEPTH}: {}",
                            String::from_utf8_lossy(bytes)
                        ));
                    }
                    next
                } else {
                    parent_module_depth
                };
                let (components, mod_cfg_gated) = match pending {
                    Some(pending) => {
                        let conditional_path =
                            pending.attr_paths.iter().any(|(_, wrapped)| *wrapped);
                        let mut alternatives: Vec<Vec<String>> = Vec::new();
                        let mut seen: BTreeSet<Vec<String>> = BTreeSet::new();
                        let mut push_alt = |alt: Vec<String>| -> Result<(), String> {
                            if seen.insert(alt.clone()) {
                                if alternatives.len() >= MAX_INLINE_PATH_ALTERNATIVES {
                                    return Err(format!(
                                        "inline module path alternatives exceed {MAX_INLINE_PATH_ALTERNATIVES}: {}",
                                        String::from_utf8_lossy(bytes)
                                    ));
                                }
                                alternatives.push(alt);
                            }
                            Ok(())
                        };
                        if pending.attr_paths.is_empty() {
                            push_alt(mod_path_components(&pending.name))?;
                        } else {
                            // Both the `#[path]` override and the default module
                            // name are possible inline directory components (for
                            // example `cfg_attr(..., path = "decoy") mod a`).
                            for (override_path, _) in &pending.attr_paths {
                                push_alt(inline_override_components(override_path))?;
                            }
                            push_alt(mod_path_components(&pending.name))?;
                        }
                        if alternatives.is_empty() {
                            alternatives.push(Vec::new());
                        }
                        (
                            alternatives,
                            pending.cfg_gated || conditional_path || pending_cfg,
                        )
                    }
                    None => (vec![Vec::new()], pending_cfg),
                };
                brace_stack.push(BraceFrame {
                    components,
                    cfg_gated: parent_cfg_gated || mod_cfg_gated,
                    module_depth,
                });
                pending_paths.clear();
                pending_cfg_gated.fill(false);
                pending_cfg_gated.push(false);
                pos += 1;
            }
            b'}' => {
                if !brace_stack.is_empty() {
                    brace_stack.pop();
                }
                pending_mod = None;
                pending_paths.clear();
                if pending_cfg_gated.len() > 1 {
                    pending_cfg_gated.pop();
                }
                if let Some(last) = pending_cfg_gated.last_mut() {
                    *last = false;
                }
                pos += 1;
            }
            b'(' | b'[' => {
                pending_cfg_gated.push(false);
                pos += 1;
            }
            b')' | b']' => {
                if pending_cfg_gated.len() > 1 {
                    pending_cfg_gated.pop();
                }
                pos += 1;
            }
            b',' | b';' => {
                if let Some(last) = pending_cfg_gated.last_mut() {
                    *last = false;
                }
                if byte == b';' {
                    let frame_cfg_gated =
                        root_cfg_gated || brace_stack.last().is_some_and(|frame| frame.cfg_gated);
                    if let Some(pending) = pending_mod.take() {
                        let mut inline_alternatives: Vec<Vec<String>> = vec![Vec::new()];
                        for frame in &brace_stack {
                            let mut next: Vec<Vec<String>> = Vec::new();
                            let mut seen: BTreeSet<Vec<String>> = BTreeSet::new();
                            for combo in &inline_alternatives {
                                for alt in &frame.components {
                                    let mut merged = combo.clone();
                                    merged.extend(alt.iter().cloned());
                                    if seen.insert(merged.clone()) {
                                        if next.len() >= MAX_INLINE_PATH_ALTERNATIVES {
                                            return Err(format!(
                                                "inline module path alternatives exceed {MAX_INLINE_PATH_ALTERNATIVES}: {}",
                                                String::from_utf8_lossy(bytes)
                                            ));
                                        }
                                        next.push(merged);
                                    }
                                }
                            }
                            inline_alternatives = next;
                        }
                        if inline_alternatives.is_empty() {
                            inline_alternatives.push(Vec::new());
                        }
                        if pending.attr_paths.is_empty() {
                            plain_targets.push(PlainModTarget {
                                name: pending.name,
                                inline_modules: inline_alternatives,
                            });
                        } else {
                            for (target_path, conditional_path) in pending.attr_paths {
                                targets.push(PathModuleTarget {
                                    path: target_path,
                                    inline_modules: inline_alternatives.clone(),
                                    cfg_gated: pending.cfg_gated
                                        || frame_cfg_gated
                                        || conditional_path,
                                });
                            }
                        }
                    }
                    pending_paths.clear();
                }
                pos += 1;
            }
            _ => pos += 1,
        }
    }
    Ok((targets, plain_targets))
}

fn mod_path_components(path: &str) -> Vec<String> {
    path.split("::")
        .map(|segment| segment.strip_prefix("r#").unwrap_or(segment))
        .filter(|segment| !segment.is_empty())
        .map(str::to_string)
        .collect()
}

fn inline_override_components(path: &str) -> Vec<String> {
    path.split('/')
        .filter(|segment| !segment.is_empty() && *segment != ".")
        .map(str::to_string)
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StringifyWordKind {
    Ident { raw: bool },
    Literal,
    Lifetime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StringifyPunctKind {
    Dot,
    Comma,
    Semi,
    Dollar,
    Bang,
    Pound,
    Other,
}

#[derive(Debug, Clone)]
enum StringifyTokenKind {
    Word {
        text: String,
        kind: StringifyWordKind,
    },
    Punct {
        text: String,
        kind: StringifyPunctKind,
    },
    Group {
        delim: u8,
        inner: Vec<StringifyToken>,
        open_alone: bool,
    },
}

#[derive(Debug, Clone)]
struct StringifyToken {
    kind: StringifyTokenKind,
    space_after: bool,
    /// True for synthesized doc-comment attribute tokens: rustc's token
    /// stream always separates a doc attribute from the following token.
    force_space_after: bool,
}

fn stringify_literal_span(bytes: &[u8], pos: usize) -> Option<usize> {
    let n = bytes.len();
    if let Some(end) = literal_span(bytes, pos) {
        return Some(end);
    }
    if bytes[pos] == b'c' && pos + 1 < n && bytes[pos + 1] == b'"' {
        return Some(skip_quoted_string(bytes, pos + 1));
    }
    if bytes[pos] == b'c'
        && pos + 1 < n
        && bytes[pos + 1] == b'r'
        && let Some(end) = raw_string_span(bytes, pos + 1)
    {
        return Some(end);
    }
    if bytes[pos] == b'b'
        && pos + 1 < n
        && bytes[pos + 1] == b'\''
        && let Some(end) = skip_char_literal(bytes, pos + 1)
    {
        return Some(end);
    }
    None
}

fn is_stringify_doc_comment(bytes: &[u8], pos: usize) -> bool {
    let rest = &bytes[pos..];
    if rest.starts_with(b"///") {
        return !rest.starts_with(b"////");
    }
    if rest.starts_with(b"//!") {
        return true;
    }
    if rest.starts_with(b"/*!") {
        return true;
    }
    rest.starts_with(b"/**") && !rest.starts_with(b"/**/") && !rest.starts_with(b"/***")
}

fn skip_stringify_trivia(bytes: &[u8], mut pos: usize) -> usize {
    let n = bytes.len();
    loop {
        while pos < n {
            let ws_len = rust_whitespace_byte_len(bytes, pos);
            if ws_len == 0 {
                break;
            }
            pos += ws_len;
        }
        if pos + 1 < n && bytes[pos] == b'/' && (bytes[pos + 1] == b'/' || bytes[pos + 1] == b'*') {
            if is_stringify_doc_comment(bytes, pos) {
                // Doc comments are tokens (`#[doc = ...]`), not trivia.
                break;
            }
            pos = skip_lexed_token(bytes, pos).unwrap_or(n);
            continue;
        }
        break;
    }
    pos
}

/// Render the raw string literal rustc's doc-comment expansion uses:
/// `r"..."`, with enough `#` delimiters to exclude any `"`/`"#` sequence in
/// the payload.
fn stringify_doc_raw_literal(content: &str) -> String {
    let mut hashes = 0usize;
    if content.contains('"') {
        hashes = 1;
        let bytes = content.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                let mut run = 0usize;
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] == b'#' {
                    run += 1;
                    j += 1;
                }
                if run + 1 > hashes {
                    hashes = run + 1;
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }
    let fence = "#".repeat(hashes);
    format!("r{fence}\"{content}\"{fence}")
}

/// Build the token sequence rustc synthesizes for a doc comment inside
/// `stringify!`: `#[doc = r"..."]` for outer docs and `#![doc = r"..."]` for
/// inner docs.
fn stringify_doc_attr_tokens(content: &str, inner_doc: bool) -> Vec<StringifyToken> {
    let document = StringifyToken {
        kind: StringifyTokenKind::Word {
            text: "doc".to_string(),
            kind: StringifyWordKind::Ident { raw: false },
        },
        space_after: true,
        force_space_after: false,
    };
    let equals = StringifyToken {
        kind: StringifyTokenKind::Punct {
            text: "=".to_string(),
            kind: StringifyPunctKind::Other,
        },
        space_after: true,
        force_space_after: false,
    };
    let literal = StringifyToken {
        kind: StringifyTokenKind::Word {
            text: stringify_doc_raw_literal(content),
            kind: StringifyWordKind::Literal,
        },
        space_after: false,
        force_space_after: false,
    };
    let group = StringifyToken {
        kind: StringifyTokenKind::Group {
            delim: b'[',
            inner: vec![document, equals, literal],
            open_alone: false,
        },
        space_after: false,
        force_space_after: true,
    };
    let mut tokens = vec![StringifyToken {
        kind: StringifyTokenKind::Punct {
            text: "#".to_string(),
            kind: StringifyPunctKind::Pound,
        },
        space_after: false,
        force_space_after: false,
    }];
    if inner_doc {
        tokens.push(StringifyToken {
            kind: StringifyTokenKind::Punct {
                text: "!".to_string(),
                kind: StringifyPunctKind::Bang,
            },
            space_after: false,
            force_space_after: false,
        });
    }
    tokens.push(group);
    tokens
}

fn stringify_doc_comment_tokens(
    bytes: &[u8],
    pos: usize,
) -> Result<(Vec<StringifyToken>, usize), String> {
    let n = bytes.len();
    let rest = &bytes[pos..];
    let (inner_doc, content_start, content_end, end) = if rest.starts_with(b"///") {
        let mut line_end = pos + 3;
        while line_end < n && bytes[line_end] != b'\n' && bytes[line_end] != b'\r' {
            line_end += 1;
        }
        (false, pos + 3, line_end, line_end)
    } else if rest.starts_with(b"//!") {
        let mut line_end = pos + 3;
        while line_end < n && bytes[line_end] != b'\n' && bytes[line_end] != b'\r' {
            line_end += 1;
        }
        (true, pos + 3, line_end, line_end)
    } else {
        let inner_doc = rest.starts_with(b"/*!");
        let mut depth = 1usize;
        let mut cursor = pos + 2;
        let close_start;
        loop {
            if cursor + 1 >= n {
                return Err(format!(
                    "malformed include! stringify! macro (unterminated doc comment): {}",
                    String::from_utf8_lossy(bytes)
                ));
            }
            if bytes[cursor] == b'/' && bytes[cursor + 1] == b'*' {
                depth += 1;
                cursor += 2;
            } else if bytes[cursor] == b'*' && bytes[cursor + 1] == b'/' {
                depth -= 1;
                if depth == 0 {
                    close_start = cursor;
                    break;
                }
                cursor += 2;
            } else {
                cursor += 1;
            }
        }
        (inner_doc, pos + 3, close_start, close_start + 2)
    };
    let content = std::str::from_utf8(&bytes[content_start..content_end])
        .map_err(|err| format!("include! stringify! doc comment is not valid UTF-8: {err}"))?;
    Ok((stringify_doc_attr_tokens(content, inner_doc), end))
}

fn stringify_punct_len(bytes: &[u8], pos: usize) -> usize {
    let rest = &bytes[pos..];
    for op in [b"..=".as_slice(), b"...", b"<<=", b">>="] {
        if rest.starts_with(op) {
            return 3;
        }
    }
    for op in [
        b"..".as_slice(),
        b"::",
        b"->",
        b"<-",
        b"=>",
        b"==",
        b"!=",
        b"<=",
        b">=",
        b"&&",
        b"||",
        b"+=",
        b"-=",
        b"*=",
        b"/=",
        b"%=",
        b"^=",
        b"&=",
        b"|=",
        b"<<",
        b">>",
    ] {
        if rest.starts_with(op) {
            return 2;
        }
    }
    usize::from(matches!(
        bytes[pos],
        b'=' | b'<'
            | b'>'
            | b'!'
            | b'~'
            | b'+'
            | b'-'
            | b'*'
            | b'/'
            | b'%'
            | b'^'
            | b'&'
            | b'|'
            | b'@'
            | b'.'
            | b','
            | b';'
            | b':'
            | b'#'
            | b'$'
            | b'?'
    ))
}

fn stringify_punct_kind(text: &str) -> StringifyPunctKind {
    match text {
        "." => StringifyPunctKind::Dot,
        "," => StringifyPunctKind::Comma,
        ";" => StringifyPunctKind::Semi,
        "$" => StringifyPunctKind::Dollar,
        "!" => StringifyPunctKind::Bang,
        "#" => StringifyPunctKind::Pound,
        _ => StringifyPunctKind::Other,
    }
}

#[allow(clippy::too_many_lines)]
fn parse_stringify_stream(
    bytes: &[u8],
    pos: &mut usize,
    expect_close: Option<u8>,
    depth: usize,
) -> Result<(Vec<StringifyToken>, bool), String> {
    if depth > MAX_CFG_ATTR_DEPTH {
        return Err(format!(
            "malformed include! stringify! macro (delimiter nesting depth exceeds {MAX_CFG_ATTR_DEPTH})"
        ));
    }
    let n = bytes.len();
    let content_start = *pos;
    let mut cursor = skip_stringify_trivia(bytes, *pos);
    let open_alone = cursor > content_start;
    let mut tokens: Vec<StringifyToken> = Vec::new();
    loop {
        let gap_start = cursor;
        cursor = skip_stringify_trivia(bytes, cursor);
        let gap = cursor > gap_start;
        if let Some(last) = tokens.last_mut() {
            last.space_after = gap;
        }
        if let Some(close) = expect_close {
            if cursor < n && bytes[cursor] == close {
                *pos = cursor + 1;
                return Ok((tokens, open_alone));
            }
            if cursor < n && matches!(bytes[cursor], b')' | b']' | b'}') {
                return Err(format!(
                    "malformed include! stringify! macro (mismatched delimiter): {}",
                    String::from_utf8_lossy(bytes)
                ));
            }
        } else if cursor < n && matches!(bytes[cursor], b')' | b']' | b'}') {
            return Err(format!(
                "malformed include! stringify! macro (unbalanced delimiter): {}",
                String::from_utf8_lossy(bytes)
            ));
        }
        if cursor >= n {
            if expect_close.is_some() {
                return Err(format!(
                    "malformed include! stringify! macro (unterminated delimiter): {}",
                    String::from_utf8_lossy(bytes)
                ));
            }
            *pos = cursor;
            return Ok((tokens, open_alone));
        }
        let start = cursor;
        let b = bytes[cursor];
        if is_stringify_doc_comment(bytes, cursor) {
            let (doc_tokens, end) = stringify_doc_comment_tokens(bytes, cursor)?;
            cursor = end;
            tokens.extend(doc_tokens);
            continue;
        }
        if matches!(b, b'(' | b'[' | b'{') {
            let close = match b {
                b'(' => b')',
                b'[' => b']',
                _ => b'}',
            };
            let mut inner_pos = cursor + 1;
            let (inner, inner_open_alone) =
                parse_stringify_stream(bytes, &mut inner_pos, Some(close), depth + 1)?;
            cursor = inner_pos;
            tokens.push(StringifyToken {
                kind: StringifyTokenKind::Group {
                    delim: b,
                    inner,
                    open_alone: inner_open_alone,
                },
                space_after: false,
                force_space_after: false,
            });
            continue;
        }
        if let Some(end) = stringify_literal_span(bytes, cursor) {
            let text = std::str::from_utf8(&bytes[start..end])
                .map_err(|err| format!("include! stringify! literal is not valid UTF-8: {err}"))?
                .to_string();
            cursor = end;
            tokens.push(StringifyToken {
                kind: StringifyTokenKind::Word {
                    text,
                    kind: StringifyWordKind::Literal,
                },
                space_after: false,
                force_space_after: false,
            });
            continue;
        }
        let raw_ident = bytes[cursor] == b'r'
            && bytes.get(cursor + 1) == Some(&b'#')
            && char_at(bytes, cursor + 2).is_some_and(|(ch, _)| ch == '_' || is_rust_xid_start(ch));
        let ident_start = cursor + if raw_ident { 2 } else { 0 };
        let ident_ok = if raw_ident {
            true
        } else {
            char_at(bytes, cursor).is_some_and(|(ch, _)| ch == '_' || is_rust_xid_start(ch))
        };
        if ident_ok {
            let mut end = ident_start;
            let mut first = true;
            while let Some((ch, len)) = char_at(bytes, end) {
                let ok = if first {
                    ch == '_' || is_rust_xid_start(ch)
                } else {
                    ch == '_' || is_rust_xid_continue(ch)
                };
                if ok {
                    end += len;
                    first = false;
                } else {
                    break;
                }
            }
            if end > ident_start {
                let text = std::str::from_utf8(&bytes[start..end])
                    .map_err(|err| {
                        format!("include! stringify! identifier is not valid UTF-8: {err}")
                    })?
                    .to_string();
                cursor = end;
                tokens.push(StringifyToken {
                    kind: StringifyTokenKind::Word {
                        text,
                        kind: StringifyWordKind::Ident { raw: raw_ident },
                    },
                    space_after: false,
                    force_space_after: false,
                });
                continue;
            }
        }
        if b.is_ascii_digit() {
            let mut end = cursor + 1;
            while end < n && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            if bytes.get(end) == Some(&b'.') {
                let after_dot = end + 1;
                let after_byte = bytes.get(after_dot).copied();
                let followed_by_digit_or_underscore =
                    matches!(after_byte, Some(b'0'..=b'9' | b'_'));
                let followed_by_ident_start =
                    char_at(bytes, after_dot).is_some_and(|(ch, _)| is_rust_xid_start(ch));
                let followed_by_dot = after_byte == Some(b'.');
                if followed_by_digit_or_underscore {
                    end = after_dot;
                    while end < n && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                        end += 1;
                    }
                } else if !followed_by_ident_start && !followed_by_dot {
                    // Trailing-dot decimal float (`1.` followed by whitespace,
                    // punctuation, or EOF).
                    end = after_dot;
                }
            }
            let text = std::str::from_utf8(&bytes[start..end])
                .map_err(|err| format!("include! stringify! literal is not valid UTF-8: {err}"))?
                .to_string();
            cursor = end;
            tokens.push(StringifyToken {
                kind: StringifyTokenKind::Word {
                    text,
                    kind: StringifyWordKind::Literal,
                },
                space_after: false,
                force_space_after: false,
            });
            continue;
        }
        if b == b'\'' {
            let mut end = cursor + 1;
            let mut first = true;
            while let Some((ch, len)) = char_at(bytes, end) {
                let ok = if first {
                    ch == '_' || is_rust_xid_start(ch)
                } else {
                    ch == '_' || is_rust_xid_continue(ch)
                };
                if ok {
                    end += len;
                    first = false;
                } else {
                    break;
                }
            }
            let text = std::str::from_utf8(&bytes[start..end])
                .map_err(|err| format!("include! stringify! token is not valid UTF-8: {err}"))?
                .to_string();
            let kind = if end > cursor + 1 {
                StringifyTokenKind::Word {
                    text,
                    kind: StringifyWordKind::Lifetime,
                }
            } else {
                StringifyTokenKind::Punct {
                    text,
                    kind: StringifyPunctKind::Other,
                }
            };
            cursor = end;
            tokens.push(StringifyToken {
                kind,
                space_after: false,
                force_space_after: false,
            });
            continue;
        }
        let punct_len = stringify_punct_len(bytes, cursor);
        if punct_len == 0 {
            return Err(format!(
                "malformed include! stringify! macro (unexpected token): {}",
                String::from_utf8_lossy(bytes)
            ));
        }
        let end = cursor + punct_len;
        let text = std::str::from_utf8(&bytes[start..end])
            .map_err(|err| format!("include! stringify! punctuation is not valid UTF-8: {err}"))?
            .to_string();
        let kind = stringify_punct_kind(&text);
        cursor = end;
        tokens.push(StringifyToken {
            kind: StringifyTokenKind::Punct { text, kind },
            space_after: false,
            force_space_after: false,
        });
    }
}

fn stringify_token_is_punct(token: &StringifyToken) -> bool {
    matches!(token.kind, StringifyTokenKind::Punct { .. })
}

/// Rustc's `Ident::is_reserved` set under edition 2024 (strict, reserved, and
/// edition-gated keywords); weak keywords remain usable identifiers.
fn stringify_ident_is_reserved(text: &str) -> bool {
    matches!(
        text,
        "_" | "as"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "macro"
            | "override"
            | "priv"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
            | "async"
            | "await"
            | "dyn"
            | "try"
            | "gen"
    )
}

/// Rustc's `pprust::space_between` rules for consecutive token trees.
fn stringify_space_between(first: &StringifyToken, second: &StringifyToken) -> bool {
    use StringifyPunctKind::{Bang, Comma, Dollar, Dot, Pound, Semi};
    use StringifyWordKind::Ident;
    match (&first.kind, &second.kind) {
        (StringifyTokenKind::Punct { kind: Dot, .. }, _) if !stringify_token_is_punct(second) => {
            false
        }
        (
            _,
            StringifyTokenKind::Punct {
                kind: Comma | Semi | Dot,
                ..
            },
        ) if !stringify_token_is_punct(first) => false,
        (
            StringifyTokenKind::Word {
                text,
                kind: Ident { .. },
            },
            StringifyTokenKind::Punct { kind: Bang, .. },
        ) if !stringify_ident_is_reserved(text) => false,
        (
            StringifyTokenKind::Word {
                text,
                kind: Ident { raw },
            },
            StringifyTokenKind::Group { delim: b'(', .. },
        ) if *raw
            || !stringify_ident_is_reserved(text)
            || matches!(text.as_str(), "fn" | "Self" | "pub") =>
        {
            false
        }
        (
            StringifyTokenKind::Punct { kind: Dollar, .. },
            StringifyTokenKind::Word {
                kind: Ident { .. }, ..
            },
        )
        | (
            StringifyTokenKind::Punct { kind: Pound, .. },
            StringifyTokenKind::Group { delim: b'[', .. },
        ) => false,
        _ => true,
    }
}

fn render_stringify_tokens(
    tokens: &[StringifyToken],
    out: &mut String,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_CFG_ATTR_DEPTH {
        return Err(format!(
            "malformed include! stringify! macro (render nesting depth exceeds {MAX_CFG_ATTR_DEPTH})"
        ));
    }
    for (idx, token) in tokens.iter().enumerate() {
        match &token.kind {
            StringifyTokenKind::Word { text, .. } | StringifyTokenKind::Punct { text, .. } => {
                out.push_str(text);
            }
            StringifyTokenKind::Group {
                delim,
                inner,
                open_alone,
            } => {
                let (open, close) = match delim {
                    b'(' => ('(', ')'),
                    b'[' => ('[', ']'),
                    _ => ('{', '}'),
                };
                out.push(open);
                let brace_space = *delim == b'{' && *open_alone && !inner.is_empty();
                if brace_space {
                    out.push(' ');
                }
                render_stringify_tokens(inner, out, depth + 1)?;
                if brace_space {
                    out.push(' ');
                }
                out.push(close);
            }
        }
        if (token.space_after || token.force_space_after)
            && let Some(next) = tokens.get(idx + 1)
            && stringify_space_between(token, next)
        {
            out.push(' ');
        }
    }
    Ok(())
}

/// Stringify the token stream inside `stringify!(...)` using rustc's
/// `TokenStream` Display rules: source adjacency controls spacing, comments
/// are trivia, `.`/`,`/`;`/`#` and call-like identifiers attach without
/// spaces, parenthesis/bracket groups are tight inside, and brace groups
/// mirror source spacing around their edges.
fn stringify_include_tokens(bytes: &[u8]) -> Result<String, String> {
    let mut pos = 0usize;
    let (tokens, _open_alone) = parse_stringify_stream(bytes, &mut pos, None, 0)?;
    let mut out = String::with_capacity(bytes.len());
    render_stringify_tokens(&tokens, &mut out, 0)?;
    Ok(out)
}

/// A statically evaluated `include!` / `concat!` argument.
#[derive(Debug, Clone, PartialEq, Eq)]
struct IncludeArgument {
    text: String,
    /// True when `text` is relative to the audited repository root (produced
    /// by expanding `env!("CARGO_MANIFEST_DIR")`), rather than relative to the
    /// declaring file's directory.
    root_relative: bool,
}

/// One statically resolved `include!` target plus whether the invocation is
/// gated by a `#[cfg(...)]`/`cfg_attr` attribute or an enclosing cfg-gated
/// brace scope.
#[derive(Debug, Clone, PartialEq, Eq)]
struct IncludeTarget {
    argument: IncludeArgument,
    cfg_gated: bool,
}

/// Parse a possibly path-qualified macro invocation at `pos`:
/// `(::)? (r#?ident ::)* ident ! <delimiter>`. Returns the normalized final
/// identifier and the index of the opening delimiter. This accepts built-in
/// spellings such as `::core::concat!`, `std::concat!`, `core::stringify!`,
/// and `::std::env!`.
fn parse_macro_invocation(bytes: &[u8], pos: usize) -> Option<(String, usize)> {
    let n = bytes.len();
    let mut cursor = skip_trivia(bytes, pos);
    if cursor + 1 < n && bytes[cursor] == b':' && bytes[cursor + 1] == b':' {
        cursor = skip_trivia(bytes, cursor + 2);
    }
    let mut last: String;
    loop {
        let segment_start = cursor;
        let raw_ident = keyword_matches_at(bytes, cursor, b"r#")
            && char_at(bytes, cursor + 2).is_some_and(|(ch, _)| is_rust_xid_start(ch));
        if raw_ident {
            cursor += 2;
        }
        let ident_start = cursor;
        let mut first = true;
        while let Some((ch, len)) = char_at(bytes, cursor) {
            let ok = if first {
                is_rust_xid_start(ch)
            } else {
                is_rust_xid_continue(ch)
            };
            if ok {
                cursor += len;
                first = false;
            } else {
                break;
            }
        }
        if cursor == ident_start {
            return None;
        }
        let segment = std::str::from_utf8(&bytes[segment_start..cursor]).ok()?;
        last = segment.strip_prefix("r#").unwrap_or(segment).to_string();
        cursor = skip_trivia(bytes, cursor);
        if cursor + 1 < n && bytes[cursor] == b':' && bytes[cursor + 1] == b':' {
            cursor = skip_trivia(bytes, cursor + 2);
            continue;
        }
        break;
    }
    if bytes.get(cursor) != Some(&b'!') {
        return None;
    }
    let delim_pos = skip_trivia(bytes, cursor + 1);
    if matches!(bytes.get(delim_pos), Some(b'(' | b'[' | b'{')) {
        Some((last, delim_pos))
    } else {
        None
    }
}

fn is_rust_int_suffix(suffix: &str) -> bool {
    matches!(
        suffix,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
    )
}

fn strip_underscores(raw: &[u8]) -> String {
    raw.iter()
        .filter(|&&byte| byte != b'_')
        .map(|&byte| byte as char)
        .collect()
}

/// Parse a decimal, hex, octal, or binary integer / float literal the way
/// rustc's `concat!` accepts it and render it as `concat!` does: integers are
/// converted to their decimal value, floats keep their textual form minus
/// underscores and any `f32`/`f64` suffix, and all type suffixes are removed.
fn parse_concat_numeric_literal(bytes: &[u8], start: usize) -> Option<(String, usize)> {
    let n = bytes.len();
    let mut cursor = start;
    let radix = if bytes.get(cursor) == Some(&b'0') {
        match bytes.get(cursor + 1) {
            Some(b'x') => Some(16u32),
            Some(b'o') => Some(8u32),
            Some(b'b') => Some(2u32),
            _ => None,
        }
    } else {
        None
    };
    if let Some(radix) = radix {
        cursor += 2;
        let digits_start = cursor;
        while cursor < n {
            let byte = bytes[cursor];
            let is_digit = match radix {
                16 => byte.is_ascii_hexdigit(),
                8 => (b'0'..=b'7').contains(&byte),
                _ => byte == b'0' || byte == b'1',
            };
            if is_digit || byte == b'_' {
                cursor += 1;
            } else {
                break;
            }
        }
        let digits = strip_underscores(&bytes[digits_start..cursor]);
        if digits.is_empty() {
            return None;
        }
        let suffix_start = cursor;
        while cursor < n && (bytes[cursor].is_ascii_alphanumeric() || bytes[cursor] == b'_') {
            cursor += 1;
        }
        let suffix = std::str::from_utf8(&bytes[suffix_start..cursor]).ok()?;
        if !suffix.is_empty() && !is_rust_int_suffix(suffix) {
            return None;
        }
        let value = u128::from_str_radix(&digits, radix).ok()?;
        return Some((value.to_string(), cursor));
    }
    let digits_start = cursor;
    while cursor < n && (bytes[cursor].is_ascii_digit() || bytes[cursor] == b'_') {
        cursor += 1;
    }
    let int_digits = strip_underscores(&bytes[digits_start..cursor]);
    if int_digits.is_empty() {
        return None;
    }
    let mut is_float = false;
    if bytes.get(cursor) == Some(&b'.') && bytes.get(cursor + 1) != Some(&b'.') {
        is_float = true;
        cursor += 1;
        while cursor < n && (bytes[cursor].is_ascii_digit() || bytes[cursor] == b'_') {
            cursor += 1;
        }
    }
    if matches!(bytes.get(cursor), Some(b'e' | b'E')) {
        let mut exp_cursor = cursor + 1;
        if matches!(bytes.get(exp_cursor), Some(b'+' | b'-')) {
            exp_cursor += 1;
        }
        let exp_start = exp_cursor;
        while exp_cursor < n && (bytes[exp_cursor].is_ascii_digit() || bytes[exp_cursor] == b'_') {
            exp_cursor += 1;
        }
        if bytes[exp_start..exp_cursor].iter().any(u8::is_ascii_digit) {
            is_float = true;
            cursor = exp_cursor;
        }
    }
    let number_end = cursor;
    let suffix_start = cursor;
    while cursor < n && (bytes[cursor].is_ascii_alphanumeric() || bytes[cursor] == b'_') {
        cursor += 1;
    }
    let suffix = std::str::from_utf8(&bytes[suffix_start..cursor]).ok()?;
    let mut float_literal = is_float;
    if !suffix.is_empty() {
        if suffix == "f32" || suffix == "f64" {
            float_literal = true;
        } else if is_float || !is_rust_int_suffix(suffix) {
            return None;
        }
    }
    if float_literal {
        return Some((strip_underscores(&bytes[start..number_end]), cursor));
    }
    let value = int_digits.parse::<u128>().ok()?;
    Some((value.to_string(), cursor))
}

/// Parse the non-string scalar literal forms accepted by rustc's `concat!`
/// (bool, char, integer, signed integer, float) and return their concatenated
/// string representation. Returns `None` for any other token.
fn parse_concat_scalar_literal(bytes: &[u8], pos: usize) -> Option<(String, usize)> {
    if bytes.get(pos) == Some(&b'\'') {
        let end = skip_char_literal(bytes, pos)?;
        let decoded = decode_rust_string_literal(&bytes[pos + 1..end - 1]).ok()?;
        return Some((decoded, end));
    }
    let mut cursor = pos;
    let mut negative = false;
    if bytes.get(cursor) == Some(&b'-') {
        negative = true;
        cursor = skip_trivia(bytes, cursor + 1);
    }
    if !negative && is_ident_start_boundary(bytes, cursor) {
        for keyword in [b"true".as_slice(), b"false".as_slice()] {
            if keyword_matches_at(bytes, cursor, keyword)
                && is_ident_end_boundary(bytes, cursor + keyword.len())
            {
                return Some((
                    String::from_utf8_lossy(keyword).into_owned(),
                    cursor + keyword.len(),
                ));
            }
        }
    }
    let (text, end) = parse_concat_numeric_literal(bytes, cursor)?;
    if negative {
        Some((format!("-{text}"), end))
    } else {
        Some((text, end))
    }
}

/// Static evaluation result for an `include!` / `concat!` expression.
#[derive(Debug, Clone, PartialEq, Eq)]
enum IncludeEval {
    /// Statically resolved to a concrete path string ending at `end`.
    Resolved {
        argument: IncludeArgument,
        end: usize,
    },
    /// Explicitly references `env!("OUT_DIR")` (with all sibling `concat!`
    /// arguments statically valid) ending at `end`; Cargo build-output
    /// includes are tolerated rather than statically resolved.
    OutDir { end: usize },
    /// Opaque / unsupported macro or expression (e.g. `p!()`, unknown
    /// `env!(...)`). Non-`cfg_gated` `include!(...)` invocations fail closed.
    Unresolved {},
}

/// Evaluate one `include!` / `concat!` argument at `pos`: a string/raw-string
/// literal, any scalar literal `concat!` accepts (bool, char, integer, signed
/// integer, float), or a path-qualified or bare `concat!` / `stringify!` /
/// `env!("CARGO_MANIFEST_DIR")` / `env!("OUT_DIR")` macro invocation.
#[allow(clippy::too_many_lines)]
fn eval_include_expr(
    bytes: &[u8],
    pos: usize,
    depth: usize,
    manifest_dir: &str,
) -> Result<IncludeEval, String> {
    if depth > MAX_CFG_ATTR_DEPTH {
        return Err(format!(
            "malformed include! concat! macro (nesting depth exceeds {MAX_CFG_ATTR_DEPTH}): {}",
            String::from_utf8_lossy(bytes)
        ));
    }
    let is_ordinary = bytes.get(pos) == Some(&b'"');
    let is_raw = bytes.get(pos) == Some(&b'r') && raw_string_span(bytes, pos).is_some();
    if is_ordinary || is_raw {
        let (decoded, end) = parse_module_string_literal(bytes, pos, "include!")?;
        return Ok(IncludeEval::Resolved {
            argument: IncludeArgument {
                text: decoded,
                root_relative: false,
            },
            end,
        });
    }
    if let Some((name, delim_pos)) = parse_macro_invocation(bytes, pos) {
        let open = bytes[delim_pos];
        let close = match open {
            b'(' => b')',
            b'[' => b']',
            _ => b'}',
        };
        let Some(close_pos) = scan_balanced_delimiter(bytes, delim_pos, open, close) else {
            return Err(format!(
                "malformed include! {name}! macro (unterminated delimiters): {}",
                String::from_utf8_lossy(bytes)
            ));
        };
        match name.as_str() {
            "concat" => {
                let mut combined = String::new();
                let mut root_relative = false;
                let mut uses_out_dir = false;
                for item in split_meta_items(&bytes[delim_pos + 1..close_pos])? {
                    let item_pos = skip_trivia(item, 0);
                    if item_pos >= item.len() {
                        continue;
                    }
                    match eval_include_expr(item, item_pos, depth + 1, manifest_dir)? {
                        IncludeEval::Resolved { argument, end } => {
                            if skip_trivia(item, end) != item.len() {
                                return Ok(IncludeEval::Unresolved {});
                            }
                            combined.push_str(&argument.text);
                            root_relative |= argument.root_relative;
                        }
                        IncludeEval::OutDir { end } => {
                            if skip_trivia(item, end) != item.len() {
                                return Ok(IncludeEval::Unresolved {});
                            }
                            uses_out_dir = true;
                        }
                        IncludeEval::Unresolved {} => return Ok(IncludeEval::Unresolved {}),
                    }
                }
                if uses_out_dir {
                    return Ok(IncludeEval::OutDir { end: close_pos + 1 });
                }
                return Ok(IncludeEval::Resolved {
                    argument: IncludeArgument {
                        text: combined,
                        root_relative,
                    },
                    end: close_pos + 1,
                });
            }
            "stringify" => {
                let text = stringify_include_tokens(&bytes[delim_pos + 1..close_pos])?;
                return Ok(IncludeEval::Resolved {
                    argument: IncludeArgument {
                        text,
                        root_relative: false,
                    },
                    end: close_pos + 1,
                });
            }
            "env" => {
                let items = split_meta_items(&bytes[delim_pos + 1..close_pos])?;
                let Some(first) = items.first() else {
                    return Ok(IncludeEval::Unresolved {});
                };
                let item_pos = skip_trivia(first, 0);
                if item_pos >= first.len() {
                    return Ok(IncludeEval::Unresolved {});
                }
                let IncludeEval::Resolved {
                    argument: var_arg,
                    end,
                } = eval_include_expr(first, item_pos, depth + 1, manifest_dir)?
                else {
                    return Ok(IncludeEval::Unresolved {});
                };
                if skip_trivia(first, end) != first.len() {
                    return Ok(IncludeEval::Unresolved {});
                }
                if var_arg.text == "CARGO_MANIFEST_DIR" {
                    return Ok(IncludeEval::Resolved {
                        argument: IncludeArgument {
                            text: manifest_dir.to_string(),
                            root_relative: true,
                        },
                        end: close_pos + 1,
                    });
                }
                if var_arg.text == "OUT_DIR" {
                    return Ok(IncludeEval::OutDir { end: close_pos + 1 });
                }
                return Ok(IncludeEval::Unresolved {});
            }
            _ => return Ok(IncludeEval::Unresolved {}),
        }
    }
    if let Some((text, end)) = parse_concat_scalar_literal(bytes, pos) {
        return Ok(IncludeEval::Resolved {
            argument: IncludeArgument {
                text,
                root_relative: false,
            },
            end,
        });
    }
    Ok(IncludeEval::Unresolved {})
}

#[cfg(test)]
fn evaluate_include_argument(
    bytes: &[u8],
    pos: usize,
    depth: usize,
    manifest_dir: &str,
) -> Result<Option<(IncludeArgument, usize)>, String> {
    match eval_include_expr(bytes, pos, depth, manifest_dir)? {
        IncludeEval::Resolved { argument, end } => Ok(Some((argument, end))),
        IncludeEval::OutDir { .. } | IncludeEval::Unresolved {} => Ok(None),
    }
}

/// Find every statically resolvable `include!("...")` target (including
/// `include![...]` / `include!{...}`, raw string literals, all scalar literal
/// forms accepted by `concat!`, path-qualified built-in macros such as
/// `::core::concat!` / `std::stringify!`, and `env!("CARGO_MANIFEST_DIR")`
/// expansions). Outer `#[cfg(...)]`/`cfg_attr` attributes and enclosing
/// cfg-gated braces are tracked so a missing cfg-gated include target is
/// tolerated while an unconditional missing target fails closed. Comments and
/// other literals are skipped by the shared lexer. Non-literal macro arguments
/// (for example `env!("OUT_DIR")`) are ignored.
#[allow(clippy::too_many_lines)]
fn extract_include_targets(
    content: &str,
    manifest_dir: &str,
) -> Result<Vec<IncludeTarget>, String> {
    let bytes = content.as_bytes();
    let n = bytes.len();
    let mut targets = Vec::new();
    // Per-delimiter-scope pending outer `#[cfg]` gate flags:
    // `(can_disable, provably_false)`. `can_disable` controls tolerance of
    // missing statically-resolved include targets, whereas `provably_false`
    // is strictly required to tolerate unresolved/opaque `include!(...)`.
    let mut pending_cfg: Vec<(bool, bool)> = vec![(false, false)];
    let mut brace_stack: Vec<(bool, bool)> = Vec::new();
    let mut root_cfg = (false, false);
    let mut pos = 0usize;
    while pos < n {
        if let Some(next) = skip_lexed_token(bytes, pos) {
            pos = next;
            continue;
        }
        let byte = bytes[pos];
        if byte == b'#' {
            let after_hash = skip_trivia(bytes, pos + 1);
            if after_hash < n && bytes[after_hash] == b'!' {
                let after_bang = skip_trivia(bytes, after_hash + 1);
                if after_bang < n
                    && bytes[after_bang] == b'['
                    && let Some(end) = scan_balanced_attr(bytes, after_bang)
                {
                    let inner = &content[after_bang + 1..end];
                    let can_disable = attribute_is_cfg_gate(inner)?;
                    let provably_false = attribute_is_cfg_provably_false(inner)?;
                    if can_disable || provably_false {
                        if let Some(top) = brace_stack.last_mut() {
                            top.0 |= can_disable;
                            top.1 |= provably_false;
                        } else {
                            root_cfg.0 |= can_disable;
                            root_cfg.1 |= provably_false;
                        }
                    }
                    pos = end + 1;
                    continue;
                }
                pos = after_hash + 1;
                continue;
            }
            if after_hash < n
                && bytes[after_hash] == b'['
                && let Some(end) = scan_balanced_attr(bytes, after_hash)
            {
                let inner = &content[after_hash + 1..end];
                let can_disable = attribute_is_cfg_gate(inner)?;
                let provably_false = attribute_is_cfg_provably_false(inner)?;
                if (can_disable || provably_false)
                    && let Some(last) = pending_cfg.last_mut()
                {
                    last.0 |= can_disable;
                    last.1 |= provably_false;
                }
                pos = end + 1;
                continue;
            }
            pos += 1;
            continue;
        }
        match byte {
            b'(' | b'[' => {
                pending_cfg.push((false, false));
                pos += 1;
                continue;
            }
            b')' | b']' => {
                if pending_cfg.len() > 1 {
                    pending_cfg.pop();
                }
                pos += 1;
                continue;
            }
            b'{' => {
                let parent = brace_stack.last().copied().unwrap_or((false, false));
                let pending_gated = pending_cfg.iter().any(|&(gated, _)| gated);
                let pending_false = pending_cfg.iter().any(|&(_, prov_false)| prov_false);
                brace_stack.push((
                    root_cfg.0 || parent.0 || pending_gated,
                    root_cfg.1 || parent.1 || pending_false,
                ));
                pending_cfg.fill((false, false));
                pending_cfg.push((false, false));
                pos += 1;
                continue;
            }
            b'}' => {
                brace_stack.pop();
                if pending_cfg.len() > 1 {
                    pending_cfg.pop();
                }
                pos += 1;
                continue;
            }
            b';' | b',' => {
                if let Some(last) = pending_cfg.last_mut() {
                    *last = (false, false);
                }
                pos += 1;
                continue;
            }
            _ => {}
        }
        if keyword_matches_at(bytes, pos, b"include")
            && is_ident_start_boundary(bytes, pos)
            && is_ident_end_boundary(bytes, pos + 7)
        {
            let after = skip_trivia(bytes, pos + 7);
            if bytes.get(after) == Some(&b'!') {
                let delim_pos = skip_trivia(bytes, after + 1);
                if matches!(bytes.get(delim_pos), Some(b'(' | b'[' | b'{')) {
                    let open = bytes[delim_pos];
                    let close = match open {
                        b'(' => b')',
                        b'[' => b']',
                        _ => b'}',
                    };
                    let parent = brace_stack.last().copied().unwrap_or((false, false));
                    let cfg_gated =
                        root_cfg.0 || parent.0 || pending_cfg.iter().any(|&(gated, _)| gated);
                    let cfg_provably_false = root_cfg.1
                        || parent.1
                        || pending_cfg.iter().any(|&(_, prov_false)| prov_false);
                    // Outer `#[cfg]` attributes on this `include!` invocation
                    // are consumed by it — especially for brace-delimited
                    // `include! { ... }` which carries no trailing `;` and
                    // would otherwise leak `pending_cfg` to the next item.
                    if let Some(last) = pending_cfg.last_mut() {
                        *last = (false, false);
                    }
                    let Some(close_pos) = scan_balanced_delimiter(bytes, delim_pos, open, close)
                    else {
                        if cfg_provably_false {
                            pos = delim_pos + 1;
                            continue;
                        }
                        return Err(
                            "malformed include! invocation (unterminated delimiters)".to_string()
                        );
                    };
                    let inner = &bytes[delim_pos + 1..close_pos];
                    let value_pos = skip_trivia(inner, 0);
                    match eval_include_expr(inner, value_pos, 0, manifest_dir)? {
                        IncludeEval::Resolved { argument, end }
                            if skip_trivia(inner, end) == inner.len() =>
                        {
                            targets.push(IncludeTarget {
                                argument,
                                cfg_gated,
                            });
                            pos = close_pos + 1;
                            continue;
                        }
                        IncludeEval::OutDir { end } if skip_trivia(inner, end) == inner.len() => {
                            pos = close_pos + 1;
                            continue;
                        }
                        _ => {
                            if !cfg_provably_false {
                                return Err(format!(
                                    "unresolvable include! target `{}` cannot be statically audited",
                                    one_line(&String::from_utf8_lossy(inner))
                                ));
                            }
                            pos = close_pos + 1;
                            continue;
                        }
                    }
                }
            }
        }
        pos += 1;
    }
    Ok(targets)
}

/// How a queued source file was reached: a conventional pathless `mod foo;`
/// resolution (whose non-crate-root `.rs` file owns a `foo/` child directory),
/// or an explicit `#[path = ...]` / `include!` edge (which resolves children
/// relative to the declaring file's parent directory and never adds a stem).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SourceOrigin {
    DefaultModResolution,
    PathAttrOrInclude,
}

/// Directory components contributed by an inline `mod` scope for `#[path]`
/// resolution. Only a non-crate-root `.rs` file reached through a pathless
/// `mod foo;` declaration contributes its file stem before the inline module
/// components; explicit `#[path]`/`include!` files and crate roots contribute
/// only the parent directory. A `..` segment that would escape the crate root
/// fails closed.
fn inline_path_base_components(
    declaring_rel: &str,
    inline_modules: &[String],
    append_file_stem: bool,
) -> Result<Vec<String>, String> {
    let stripped = declaring_rel.strip_prefix("./").unwrap_or(declaring_rel);
    let (parent, file_name) = stripped
        .rsplit_once('/')
        .map_or(("", stripped), |(dir, name)| (dir, name));
    let mut parts: Vec<String> = parent
        .split('/')
        .filter(|part| !part.is_empty())
        .map(str::to_string)
        .collect();
    if !inline_modules.is_empty() {
        if append_file_stem
            && let Some(stem) = file_name.strip_suffix(".rs")
            && !stem.is_empty()
        {
            parts.push(stem.to_string());
        }
        for module in inline_modules {
            for segment in module.split([':', '/']) {
                let segment = segment.strip_prefix("r#").unwrap_or(segment);
                match segment {
                    "" | "." => {}
                    ".." => {
                        if parts.pop().is_none() {
                            return Err(format!(
                                "inline module path for `{declaring_rel}` escapes the crate root"
                            ));
                        }
                    }
                    other => parts.push(other.to_string()),
                }
            }
        }
    }
    Ok(parts)
}

/// Resolve a relative module/include target against `base_parts`, normalizing
/// `.` and internal `..` lexically within the crate root. Paths that are
/// empty, absolute, contain NUL/CR/LF, or escape the crate root are rejected
/// fail-closed.
fn resolve_module_target(
    declaring_rel: &str,
    target: &str,
    base_parts: Vec<String>,
    kind: &str,
) -> Result<String, String> {
    if target.is_empty() {
        return Err(format!("{kind} target is empty in `{declaring_rel}`"));
    }
    if target.contains('\0') || target.contains('\r') || target.contains('\n') {
        return Err(format!(
            "{kind} target in `{declaring_rel}` contains a control byte"
        ));
    }
    if target.starts_with('/') {
        return Err(format!(
            "{kind} target `{target}` in `{declaring_rel}` is absolute; refusing to read outside the crate root"
        ));
    }
    let mut parts = base_parts;
    for segment in target.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(format!(
                        "{kind} target `{target}` in `{declaring_rel}` escapes the crate root"
                    ));
                }
            }
            other => parts.push(other.to_string()),
        }
    }
    if parts.is_empty() {
        return Err(format!(
            "{kind} target `{target}` in `{declaring_rel}` resolves to the crate root"
        ));
    }
    Ok(format!("./{}", parts.join("/")))
}

/// Resolve every alternative `#[path]` target relative to the declaring
/// file's directory plus each possible enclosing inline-`mod` directory
/// component sequence, applying the file's reachability origin and crate-root
/// status to the stem rule. Duplicate resolved paths are removed.
fn resolve_path_attribute_targets(
    declaring_rel: &str,
    target: &PathModuleTarget,
    origin: SourceOrigin,
    is_crate_root: bool,
) -> Result<Vec<String>, String> {
    let append_file_stem = origin == SourceOrigin::DefaultModResolution && !is_crate_root;
    let mut resolved: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for inline_modules in &target.inline_modules {
        let base = inline_path_base_components(declaring_rel, inline_modules, append_file_stem)?;
        let rel = resolve_module_target(declaring_rel, &target.path, base, "#[path]")?;
        if seen.insert(rel.clone()) {
            resolved.push(rel);
        }
    }
    Ok(resolved)
}

/// Directory base for a pathless `mod name;` declaration: a crate root or
/// path-attribute/include file uses its parent directory, while a non-root
/// `.rs` file reached through default module resolution owns a `<stem>/`
/// module directory (except `mod.rs`, whose parent already is that directory).
fn default_mod_base_components(
    declaring_rel: &str,
    inline_modules: &[String],
    origin: SourceOrigin,
    is_crate_root: bool,
) -> Result<Vec<String>, String> {
    let stripped = declaring_rel.strip_prefix("./").unwrap_or(declaring_rel);
    let (parent, file_name) = stripped
        .rsplit_once('/')
        .map_or(("", stripped), |(dir, name)| (dir, name));
    let mut parts: Vec<String> = parent
        .split('/')
        .filter(|part| !part.is_empty())
        .map(str::to_string)
        .collect();
    if origin == SourceOrigin::DefaultModResolution
        && !is_crate_root
        && file_name != "mod.rs"
        && let Some(stem) = file_name.strip_suffix(".rs")
        && !stem.is_empty()
    {
        parts.push(stem.to_string());
    }
    for module in inline_modules {
        for segment in module.split([':', '/']) {
            let segment = segment.strip_prefix("r#").unwrap_or(segment);
            match segment {
                "" | "." => {}
                ".." => {
                    if parts.pop().is_none() {
                        return Err(format!(
                            "inline module path for `{declaring_rel}` escapes the crate root"
                        ));
                    }
                }
                other => parts.push(other.to_string()),
            }
        }
    }
    Ok(parts)
}

/// Resolve a pathless `mod name;` declaration to its candidate `name.rs` /
/// `name/mod.rs` files across every enclosing inline-module alternative.
fn resolve_default_mod_targets(
    declaring_rel: &str,
    target: &PlainModTarget,
    origin: SourceOrigin,
    is_crate_root: bool,
) -> Result<Vec<String>, String> {
    let module_components = mod_path_components(&target.name);
    if module_components.is_empty() {
        return Ok(Vec::new());
    }
    let module_path = module_components.join("/");
    let mut resolved = Vec::new();
    let mut seen = BTreeSet::new();
    for inline_modules in &target.inline_modules {
        let base =
            default_mod_base_components(declaring_rel, inline_modules, origin, is_crate_root)?;
        for candidate_target in [format!("{module_path}.rs"), format!("{module_path}/mod.rs")] {
            let rel = resolve_module_target(declaring_rel, &candidate_target, base.clone(), "mod")?;
            if seen.insert(rel.clone()) {
                resolved.push(rel);
            }
        }
    }
    Ok(resolved)
}

/// Resolve a literal `include!` target relative to the declaring file's
/// parent directory. Included content never adds a file-stem directory.
/// Targets anchored through `env!("CARGO_MANIFEST_DIR")` are already relative
/// to the audited repository root and resolve from there instead.
fn resolve_include_target(declaring_rel: &str, target: &IncludeArgument) -> Result<String, String> {
    if target.root_relative {
        let stripped = target.text.trim_start_matches('/');
        return resolve_module_target(declaring_rel, stripped, Vec::new(), "include!");
    }
    let base = inline_path_base_components(declaring_rel, &[], false)?;
    resolve_module_target(declaring_rel, &target.text, base, "include!")
}

/// Read a `#[path]` / `include!` module target safely: bounded regular file,
/// no symlinks or special files, confined through the same no-follow component
/// walk as touched Rust files. Returns `Ok(None)` when the target is missing
/// (callers enforce fail-closed handling for non-cfg-gated `#[path]`).
fn read_path_module_target(root: &Path, rel_key: &str) -> Result<Option<String>, String> {
    let rel = rel_key.strip_prefix("./").unwrap_or(rel_key);
    let full = root.join(rel);
    let meta = match fs::symlink_metadata(&full) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(format!("cannot stat #[path] module target `{rel}`: {err}"));
        }
    };
    if meta.file_type().is_symlink() {
        return Err(format!(
            "#[path] module target `{rel}` is a symlink; symlinks are not followed"
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!(
            "#[path] module target `{rel}` is not a regular file"
        ));
    }
    if meta.len() > MAX_AUDIT_FILE_BYTES {
        return Err(format!(
            "#[path] module target `{rel}` is {} bytes, exceeding the {MAX_AUDIT_FILE_BYTES} byte audit bound",
            meta.len()
        ));
    }
    let content = read_confined_utf8_bounded(root, rel, "touched file")
        .map_err(|err| format!("#[path] module target `{rel}`: {err}"))?;
    Ok(Some(content))
}

/// Insert every gate-relevant inner attribute of `content` into `out` as a
/// structured `(rel, scope, compact_attr)` tuple. Extraction is lexer-aware so
/// attributes that only appear in comments or literals are never counted, and
/// keeping `rel`, `scope`, and `attr` separate prevents filenames containing
/// `|` (e.g. `evil|file.rs`) from shifting delimiter splitting.
fn extract_crate_lints_into(rel: &str, content: &str, out: &mut BTreeSet<LintKey>) {
    for (scope, compact) in extract_scoped_inner_attrs(content) {
        if is_crate_lint_attr(&compact) {
            out.insert((rel.to_string(), scope, compact));
        }
    }
}

/// Render a structured lint key for rejection output: `"<rel> [<scope>] <attr>"`.
/// The crate-root scope is rendered as `[crate root]` so the message stays
/// readable while module moves remain visible.
fn format_lint_key((rel, scope, attr): &LintKey) -> String {
    let rel = rel.strip_prefix("./").unwrap_or(rel);
    let scope_label = if scope == "<crate>" {
        "crate root"
    } else {
        scope.as_str()
    };
    format!("{rel} [{scope_label}] {attr}")
}

fn is_crate_lint_attr(attr: &str) -> bool {
    let normalized;
    let attr = if attr.contains("r#") {
        normalized = compact_attr_text(attr);
        normalized.as_str()
    } else {
        attr
    };
    attr.starts_with("#![allow(")
        || attr.starts_with("#![expect(")
        || attr.starts_with("#![warn(")
        || attr.starts_with("#![deny(")
        || attr.starts_with("#![forbid(")
        || attr.starts_with("#![cfg_attr(")
}

/// Return every compacted inner attribute (`#![...]`) in `content`, with all
/// whitespace removed. Comment text (line and nested block comments),
/// ordinary strings with escapes, raw strings (`r#"..."#` and `r##"..."##`),
/// byte strings (`b"..."` / `br#"..."#`), and char literals are skipped so
/// that commented or stringified attributes cannot influence the diff.
///
/// Trivia (whitespace and comments) is also accepted between `#` and `!` and
/// between `!` and `[`, so `# ! [allow(dead_code)]` and
/// `#/* c */!\n[allow(dead_code)]` extract exactly like the canonical
/// `#![allow(dead_code)]`.
///
/// Production lint collection uses [`extract_scoped_inner_attrs`] directly so
/// scope keys are available; this flat wrapper is retained for the lexer
/// unit tests and the stable `Vec<String>` extraction contract.
#[cfg(test)]
fn extract_inner_attrs(content: &str) -> Vec<String> {
    extract_scoped_inner_attrs(content)
        .into_iter()
        .map(|(_, compact)| compact)
        .collect()
}

/// One lexical scope frame while scanning a Rust source file.
#[derive(Debug)]
struct AttrScopeFrame {
    /// Full scope label: `<crate>`, `mod foo`, `mod foo::bar`, or
    /// `block#<n>` for a non-module brace.
    label: String,
}

/// Extract inner attributes together with the lexical scope in which they
/// appear. The scope tracker walks braces while ignoring comments and
/// literals; a `mod <path> {` brace pushes a `mod ...` frame (nested module
/// paths compose with `::`), every other brace pushes an anonymous
/// `block#<n>` frame with a per-file ordinal.
fn extract_scoped_inner_attrs(content: &str) -> Vec<(String, String)> {
    let bytes = content.as_bytes();
    let n = bytes.len();
    let mut found = Vec::new();
    let mut stack: Vec<AttrScopeFrame> = vec![AttrScopeFrame {
        label: "<crate>".to_string(),
    }];
    let mut block_seq = 0usize;
    // Path of a `mod` declaration whose opening brace is the next
    // significant token; cancelled by a terminating `;`.
    let mut pending_mod: Option<String> = None;

    let mut pos = 0usize;
    while pos < n {
        // Skip whole comments and literals first so their bytes never move
        // the scope tracker or start a fake attribute.
        if let Some(next) = skip_lexed_token(bytes, pos) {
            pos = next;
            continue;
        }
        let b = bytes[pos];

        if b == b'#' {
            let after_hash = skip_trivia(bytes, pos + 1);
            if after_hash < n && bytes[after_hash] == b'!' {
                // Inner attribute: `#` trivia `!` trivia `[ ... ]`.
                let after_bang = skip_trivia(bytes, after_hash + 1);
                if after_bang < n
                    && bytes[after_bang] == b'['
                    && let Some(end) = scan_balanced_attr(bytes, after_bang)
                    && let Ok(text) = std::str::from_utf8(&bytes[pos..=end])
                {
                    let compact = compact_attr_text(text);
                    let scope = stack
                        .last()
                        .map_or_else(|| "<crate>".to_string(), |frame| frame.label.clone());
                    found.push((scope, compact));
                    pos = end + 1;
                    continue;
                }
            } else if after_hash < n
                && bytes[after_hash] == b'['
                && let Some(end) = scan_balanced_attr(bytes, after_hash)
            {
                // Outer attribute `#[...]`: skip the entire balanced span so
                // braces inside its meta tokens cannot open scope frames.
                pos = end + 1;
                continue;
            }
        }

        // Detect the `mod` keyword at an identifier boundary on both
        // sides (so `module`, `xmod` and the keyword inside `r#mod` do not
        // trigger a module frame). Boundaries decode UTF-8 scalars with the
        // Rust XID tables: U+0085 (NEL) is whitespace and hence a boundary,
        // while a multi-byte XID character such as U+00B7 (middle dot) is
        // part of the following module path (Codex R4 P1 #5).
        if keyword_matches_at(bytes, pos, b"mod")
            && is_ident_start_boundary(bytes, pos)
            && is_ident_end_boundary(bytes, pos + 3)
            && let Some((path, terminator)) = parse_mod_path(bytes, pos + 3)
            && matches!(bytes.get(terminator), Some(b'{' | b';'))
        {
            pending_mod = Some(path);
            pos = terminator;
            continue;
        }

        match b {
            b'{' => {
                let label = if let Some(path) = pending_mod.take() {
                    let parent = stack
                        .last()
                        .map_or_else(|| "<crate>".to_string(), |frame| frame.label.clone());
                    if parent == "<crate>" {
                        format!("mod {path}")
                    } else {
                        format!("{parent}::{path}")
                    }
                } else {
                    block_seq += 1;
                    format!("block#{block_seq}")
                };
                stack.push(AttrScopeFrame { label });
                pos += 1;
            }
            b'}' => {
                if stack.len() > 1 {
                    stack.pop();
                }
                pos += 1;
            }
            b';' => {
                // A path-less `mod foo;` declaration has no body brace.
                pending_mod = None;
                pos += 1;
            }
            _ => pos += 1,
        }
    }
    found
}

/// Byte length of one Rust Reference WHITESPACE character at `pos`, or 0
/// when `pos` does not start whitespace. Covers all 11 Rust whitespace
/// scalars: ASCII `\t \n \u{000B} \u{000C} \r ' '` and the UTF-8 encoded
/// `U+0085` (NEL, `C2 85`), `U+200E`/`U+200F` (marks, `E2 80 8E/8F`) and
/// `U+2028`/`U+2029` (separators, `E2 80 A8/A9`) (Codex R3 P1 #6).
fn rust_whitespace_byte_len(bytes: &[u8], pos: usize) -> usize {
    let Some(&b) = bytes.get(pos) else {
        return 0;
    };
    match b {
        b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | b' ' => 1,
        0xC2 if bytes.get(pos + 1) == Some(&0x85) => 2,
        0xE2 if bytes.get(pos + 1) == Some(&0x80) => match bytes.get(pos + 2).copied() {
            Some(0x8E | 0x8F | 0xA8 | 0xA9) => 3,
            _ => 0,
        },
        _ => 0,
    }
}

/// Decode one UTF-8 scalar at `pos`, returning the char and its encoded byte
/// length. The scanner only ever walks valid UTF-8 source (`read_to_string`
/// and attribute slices of `str`), but the manual lead-byte decode keeps
/// this O(1) instead of validating the whole remaining slice.
fn char_at(bytes: &[u8], pos: usize) -> Option<(char, usize)> {
    let b = *bytes.get(pos)?;
    let len = if b < 0x80 {
        1
    } else if b >> 5 == 0b110 {
        2
    } else if b >> 4 == 0b1110 {
        3
    } else if b >> 3 == 0b11110 {
        4
    } else {
        return None;
    };
    let slice = bytes.get(pos..pos + len)?;
    let ch = std::str::from_utf8(slice).ok()?.chars().next()?;
    Some((ch, len))
}

/// Skip Rust whitespace (all 11 Reference scalars) and Rust comments (line
/// and nested block) starting at `pos`. Returns the first index that is
/// neither trivia nor inside a comment.
fn skip_trivia(bytes: &[u8], mut pos: usize) -> usize {
    let n = bytes.len();
    loop {
        while pos < n {
            let ws_len = rust_whitespace_byte_len(bytes, pos);
            if ws_len == 0 {
                break;
            }
            pos += ws_len;
        }
        if pos + 1 < n && bytes[pos] == b'/' && (bytes[pos + 1] == b'/' || bytes[pos + 1] == b'*') {
            pos = skip_lexed_token(bytes, pos).unwrap_or(n);
            continue;
        }
        break;
    }
    pos
}

/// True when the UTF-8 scalar starting at byte index `pos` is not an
/// identifier-continuation character: an identifier token ends right before
/// `pos` (end of input counts as a boundary).
fn is_ident_end_boundary(bytes: &[u8], pos: usize) -> bool {
    char_at(bytes, pos).is_none_or(|(ch, _)| !is_rust_xid_continue(ch))
}

/// True when the UTF-8 scalar ending at byte index `pos` (i.e. immediately
/// before `pos`) is not an identifier-continuation character: an identifier
/// token does not run into `pos` from the left. Walks back over UTF-8
/// continuation bytes to the scalar's lead byte.
fn is_ident_start_boundary(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 {
        return true;
    }
    let mut start = pos - 1;
    while start > 0 && bytes[start] & 0xC0 == 0x80 {
        start -= 1;
    }
    char_at(bytes, start).is_none_or(|(ch, _)| !is_rust_xid_continue(ch))
}

/// Compare the ASCII keyword `kw` against `bytes[pos..pos+kw.len()]`.
fn keyword_matches_at(bytes: &[u8], pos: usize, kw: &[u8]) -> bool {
    bytes
        .get(pos..pos + kw.len())
        .is_some_and(|slice| slice == kw)
}

/// Parse a `mod` path after the keyword: one or more identifier segments
/// joined by `::`. Returns the joined path and the index of the next
/// significant token (the opening `{` of a module body or the `;` of a
/// declaration). Raw identifiers (`r#type`, `r#match`) keep their `r#`
/// spelling in the joined label so distinct raw-named modules get distinct
/// scope keys; Unicode identifiers are decoded by char and classified with
/// the Rust XID tables (`is_rust_xid_start`/`is_rust_xid_continue`), so
/// U+00B7 (middle dot) is part of a segment while U+0085 (NEL) is skipped
/// as whitespace (Codex R4 P1 #5).
fn parse_mod_path(bytes: &[u8], start: usize) -> Option<(String, usize)> {
    let n = bytes.len();
    let mut pos = skip_trivia(bytes, start);
    let mut segments: Vec<String> = Vec::new();
    loop {
        let seg_start = pos;
        // Raw identifier prefix `r#` followed by an identifier start.
        let is_raw = pos + 2 < n
            && bytes[pos] == b'r'
            && bytes[pos + 1] == b'#'
            && char_at(bytes, pos + 2).is_some_and(|(ch, _)| is_rust_xid_start(ch));
        if is_raw {
            pos += 2;
        }
        // The first scalar of a segment must start an identifier; every
        // later scalar may continue one (XID_Continue includes U+00B7).
        let mut first = true;
        while let Some((ch, len)) = char_at(bytes, pos) {
            let ok = if first {
                is_rust_xid_start(ch)
            } else {
                is_rust_xid_continue(ch)
            };
            if ok {
                pos += len;
                first = false;
            } else {
                break;
            }
        }
        if pos == seg_start {
            return None;
        }
        segments.push(String::from_utf8_lossy(&bytes[seg_start..pos]).into_owned());
        pos = skip_trivia(bytes, pos);
        if pos + 1 < n && bytes[pos] == b':' && bytes[pos + 1] == b':' {
            pos += 2;
            pos = skip_trivia(bytes, pos);
            continue;
        }
        break;
    }
    if segments.is_empty() {
        return None;
    }
    Some((segments.join("::"), pos))
}

/// Compact an inner-attribute source slice (`#![...]`): drop all whitespace
/// and all Rust comments (line `//...` and nested block `/*...*/`), while
/// copying string/raw-string/byte-string/char literals verbatim. This makes
/// `#![allow /* c */ (dead_code)]` classify exactly like
/// `#![allow(dead_code)]` without letting comment or literal contents move
/// the compacted form. The input is valid UTF-8 (the attribute slice came
/// from `str::from_utf8`), so byte-wise copying preserves multi-byte chars.
fn compact_attr_text(text: &str) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut pos = 0usize;
    while pos < n {
        if let Some(end) = literal_span(bytes, pos) {
            // A literal token: copy it exactly (internal spaces matter).
            out.extend_from_slice(&bytes[pos..end]);
            pos = end;
            continue;
        }
        if pos + 1 < n && bytes[pos] == b'/' && (bytes[pos + 1] == b'/' || bytes[pos + 1] == b'*') {
            // A comment: drop the whole span (line or nested block).
            pos = skip_lexed_token(bytes, pos).unwrap_or(n);
            continue;
        }
        let ws_len = rust_whitespace_byte_len(bytes, pos);
        if ws_len > 0 {
            // Drop every Rust Reference whitespace scalar, including the
            // UTF-8 U+0085/U+200E/U+200F/U+2028/U+2029 separators and the
            // ASCII vertical tab/form feed (Codex R3 P1 #6).
            pos += ws_len;
            continue;
        }
        // Normalize raw-identifier prefixes (`r#allow`, `r#cfg_attr`, ...)
        // so raw and plain spellings compact to the same canonical attribute.
        if bytes[pos] == b'r'
            && bytes.get(pos + 1) == Some(&b'#')
            && char_at(bytes, pos + 2).is_some_and(|(ch, _)| is_rust_xid_start(ch))
        {
            pos += 2;
            continue;
        }
        out.push(bytes[pos]);
        pos += 1;
    }
    String::from_utf8(out).expect("attribute slice was valid UTF-8")
}

/// Skip one comment or literal token starting at `pos`. Returns the index
/// just past the token, or `None` when `pos` starts ordinary code.
fn skip_lexed_token(bytes: &[u8], pos: usize) -> Option<usize> {
    let n = bytes.len();
    if pos + 1 < n && bytes[pos] == b'/' {
        if bytes[pos + 1] == b'/' {
            return Some(skip_line_comment(bytes, pos));
        }
        if bytes[pos + 1] == b'*' {
            return Some(skip_block_comment(bytes, pos));
        }
    }
    literal_span(bytes, pos)
}

/// If `pos` starts a Rust literal token (ordinary string, raw string with
/// any number of `#` hashes, byte string `b"..."`, raw byte string
/// `br#"..."#`, or char literal), return the index just past it. Returns
/// `None` for ordinary code, including raw identifiers such as `r#type`
/// (the `r#` is not followed by a quote).
fn literal_span(bytes: &[u8], pos: usize) -> Option<usize> {
    let n = bytes.len();
    if bytes[pos] == b'r'
        && let Some(end) = raw_string_span(bytes, pos)
    {
        return Some(end);
    }
    if bytes[pos] == b'b'
        && pos + 1 < n
        && bytes[pos + 1] == b'r'
        && let Some(end) = raw_string_span(bytes, pos + 1)
    {
        return Some(end);
    }
    if bytes[pos] == b'b' && pos + 1 < n && bytes[pos + 1] == b'"' {
        return Some(skip_quoted_string(bytes, pos + 1));
    }
    if bytes[pos] == b'"' {
        return Some(skip_quoted_string(bytes, pos));
    }
    if bytes[pos] == b'\'' {
        return skip_char_literal(bytes, pos);
    }
    None
}

fn skip_line_comment(bytes: &[u8], start: usize) -> usize {
    let n = bytes.len();
    let mut j = start + 2;
    while j < n && bytes[j] != b'\n' {
        j += 1;
    }
    if j < n {
        j += 1; // consume the line feed
    }
    j
}

/// Skip a Rust block comment, which nests. Returns the index just past `*/`.
fn skip_block_comment(bytes: &[u8], start: usize) -> usize {
    let n = bytes.len();
    let mut depth = 1usize;
    let mut j = start + 2;
    while j < n && depth > 0 {
        if j + 1 < n && bytes[j] == b'/' && bytes[j + 1] == b'*' {
            depth += 1;
            j += 2;
        } else if j + 1 < n && bytes[j] == b'*' && bytes[j + 1] == b'/' {
            depth -= 1;
            j += 2;
        } else {
            j += 1;
        }
    }
    j
}

/// If `bytes[start]` is `r` followed by zero or more `#` and a `"`, return
/// the index just past the matching raw-string closing delimiter. An
/// unterminated raw string spans to end of input.
fn raw_string_span(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    let mut j = start + 1;
    let mut hashes = 0usize;
    while j < n && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j >= n || bytes[j] != b'"' {
        return None;
    }
    j += 1; // consume the opening quote
    while j < n {
        if bytes[j] == b'"' {
            let mut counted = 0usize;
            let mut m = j + 1;
            while m < n && bytes[m] == b'#' && counted < hashes {
                counted += 1;
                m += 1;
            }
            if counted == hashes {
                return Some(m);
            }
            j = m;
        } else {
            j += 1;
        }
    }
    Some(n)
}

/// Skip an ordinary or byte string whose opening quote is at `quote`,
/// honoring backslash escapes.
fn skip_quoted_string(bytes: &[u8], quote: usize) -> usize {
    let n = bytes.len();
    let mut j = quote + 1;
    while j < n {
        match bytes[j] {
            b'\\' => {
                j += 1;
                if j < n {
                    j += 1; // skip the escaped byte (quote, backslash, newline, ...)
                }
            }
            b'"' => return j + 1,
            _ => j += 1,
        }
    }
    j
}

/// Skip a char literal starting at the opening `'`. Returns the index just
/// past the closing quote, or `None` when the apostrophe starts a lifetime
/// or malformed token.
fn skip_char_literal(bytes: &[u8], quote: usize) -> Option<usize> {
    let n = bytes.len();
    let mut j = quote + 1;
    if j >= n {
        return None;
    }
    if bytes[j] == b'\\' {
        j += 1;
        if j >= n {
            return None;
        }
        if bytes[j] == b'u' {
            j += 1;
            if j >= n || bytes[j] != b'{' {
                return None;
            }
            j += 1;
            while j < n && bytes[j] != b'}' {
                j += 1;
            }
            if j >= n {
                return None;
            }
            j += 1; // consume `}`
        } else if bytes[j] == b'x' {
            j += 1;
            for _ in 0..2 {
                if j >= n {
                    return None;
                }
                j += 1;
            }
        } else {
            j += 1; // one escaped character
        }
    } else {
        // One literal character, possibly multi-byte UTF-8.
        j += utf8_lead_len(bytes[j]).min(n - j);
    }
    if j >= n || bytes[j] != b'\'' {
        return None;
    }
    Some(j + 1)
}

/// Byte length of the UTF-8 character whose first byte is `first`.
fn utf8_lead_len(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first >> 5 == 0b110 {
        2
    } else if first >> 4 == 0b1110 {
        3
    } else {
        4
    }
}

/// Scan from the opening `[` at `open` to the matching closing `]`, counting
/// bracket depth while skipping comments and literals so brackets inside
/// them do not affect the balance.
fn scan_balanced_attr(bytes: &[u8], open: usize) -> Option<usize> {
    let n = bytes.len();
    let mut depth = 1usize;
    let mut j = open + 1;
    while j < n {
        if let Some(next) = skip_lexed_token(bytes, j) {
            j = next;
            continue;
        }
        match bytes[j] {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(j);
                }
            }
            _ => {}
        }
        j += 1;
    }
    None
}

/// One touched Rust path and the inclusive 1-based line ranges added or
/// changed on the new side of a diff (or listed in a TSV protocol file).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TouchedEntry {
    /// Candidate-relative POSIX path (always confined under the candidate root
    /// by [`audit_touched_entries`]).
    pub rel_path: String,
    /// Inclusive `(start, end)` line ranges.
    pub ranges: Vec<(usize, usize)>,
}

/// Parse raw `git diff -U0` bytes (the gate invokes Git with the default
/// `a/`/`b/` prefixes and `core.quotePath=false`) into touched entries.
///
/// Git still C-quotes headers whose paths contain tab, backslash, double
/// quote, CR/LF or other control bytes; those escapes are decoded here. A
/// `+++ /dev/null` header (a pure deletion of a file) produces no entry, while
/// a pure-deletion hunk inside a surviving file records a zero-width
/// insertion-point range so removing an assertion still audits the test.
/// Malformed hunk headers or range specs are an [`Err`] so the caller fails
/// closed (CLI exit 2) instead of auditing an incomplete touched set.
///
/// Codex R2 finding 7: the parser is an explicit hunk state machine. The
/// remaining old/new line counts come from each `@@ -old[,n] +new[,n] @@`
/// header (a omitted count defaults to 1; `\ No newline at end of file`
/// consumes nothing; `-`/`+` lines decrement one side and context lines
/// decrement both). `diff --git` / `--- ` / `+++ ` headers are recognized
/// ONLY while no hunk body is active (`old_remaining == 0 &&
/// new_remaining == 0`), so a hunk body line that renders as
/// `+++ b/fake.rs` (an added Rust line `++ b/fake.rs`) can never be
/// mistaken for a file header.
pub fn parse_touched_diff(bytes: &[u8]) -> Result<Vec<TouchedEntry>, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|err| format!("touched diff is not valid UTF-8: {err}"))?;
    let mut entries: Vec<TouchedEntry> = Vec::new();
    let mut path: Option<String> = None;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut counts = HunkCounts::IDLE;

    for line in text.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);

        if line.starts_with("@@") {
            let hunk = parse_hunk_header(line)?;
            // Hunk headers belong to the current `+++` target. With no
            // target (e.g. a `+++ /dev/null` deletion) the counts are still
            // tracked so body lines are classified, but no range is kept.
            counts = HunkCounts {
                old_remaining: hunk.old_count,
                new_remaining: hunk.new_count,
            };
            if path.is_some()
                && let Some(range) = hunk.new_range
            {
                ranges.push(range);
            }
            continue;
        }

        if counts.is_idle() {
            if line.starts_with("diff --git ") {
                push_touched_entry(&mut path, &mut ranges, &mut entries);
                path = None;
                ranges.clear();
                counts = HunkCounts::IDLE;
                continue;
            }
            if let Some(rest) = line.strip_prefix("+++ ") {
                push_touched_entry(&mut path, &mut ranges, &mut entries);
                ranges.clear();
                path = parse_diff_target_path(rest)?;
                counts = HunkCounts::IDLE;
                continue;
            }
            if line.starts_with("--- ") {
                // The old-side header names the pre-image; the candidate
                // target comes from `+++ `. Accepted only between hunks.
                continue;
            }
        }

        // Inside a hunk body (or pre-hunk metadata such as `index ..`):
        // count the line toward the hunk's remaining totals. Counts are
        // saturating so a synthetic/short fixture cannot underflow; real
        // `git diff` bodies always match the header counts exactly.
        if line.starts_with("\\ No newline") {
            continue;
        }
        match line.as_bytes().first() {
            Some(b' ') => {
                counts.consume_old();
                counts.consume_new();
            }
            Some(b'-') => counts.consume_old(),
            Some(b'+') => counts.consume_new(),
            _ => {}
        }
    }
    push_touched_entry(&mut path, &mut ranges, &mut entries);
    Ok(entries)
}

/// Remaining body lines for the hunk currently being parsed.
#[derive(Debug, Clone, Copy)]
struct HunkCounts {
    old_remaining: usize,
    new_remaining: usize,
}

impl HunkCounts {
    const IDLE: Self = Self {
        old_remaining: 0,
        new_remaining: 0,
    };

    fn is_idle(self) -> bool {
        self.old_remaining == 0 && self.new_remaining == 0
    }

    fn consume_old(&mut self) {
        self.old_remaining = self.old_remaining.saturating_sub(1);
    }

    fn consume_new(&mut self) {
        self.new_remaining = self.new_remaining.saturating_sub(1);
    }
}

/// Parsed `@@ -old[,count] +new[,count] @@` header.
struct HunkHeader {
    old_count: usize,
    new_count: usize,
    /// Inclusive 1-based new-side range. A zero-count deletion records a
    /// zero-width insertion point `(new_start.max(1), new_start.max(1))`.
    new_range: Option<(usize, usize)>,
}

/// Parse both range specs of a unified-diff hunk header and the new-side
/// inclusive range. Omitted counts default to 1.
fn parse_hunk_header(line: &str) -> Result<HunkHeader, String> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let at = tokens
        .iter()
        .position(|token| *token == "@@")
        .ok_or_else(|| format!("malformed hunk header (no @@): {line:?}"))?;
    let old_token = tokens
        .get(at + 1)
        .ok_or_else(|| format!("malformed hunk header (missing old range): {line:?}"))?;
    let new_token = tokens
        .get(at + 2)
        .ok_or_else(|| format!("malformed hunk header (missing new range): {line:?}"))?;
    let old_spec = old_token
        .strip_prefix('-')
        .ok_or_else(|| format!("malformed hunk old range `{old_token}` in {line:?}"))?;
    let new_spec = new_token
        .strip_prefix('+')
        .ok_or_else(|| format!("malformed hunk new range `{new_token}` in {line:?}"))?;
    let (_old_start, old_count) = parse_hunk_range_spec(old_spec, line, "old")?;
    let (new_start, new_count) = parse_hunk_range_spec(new_spec, line, "new")?;
    let new_range = if new_count == 0 {
        // Pure-deletion hunk in a surviving file: anchor an insertion point
        // at the deletion site (clamped to line 1) so removing an assertion
        // or emptying a test body still triggers the touched-range audit.
        let point = new_start.max(1);
        Some((point, point))
    } else {
        if new_start == 0 {
            return Err(format!(
                "hunk new range starts at 0 with count {new_count} in {line:?}"
            ));
        }
        let end = new_start.checked_add(new_count - 1).ok_or_else(|| {
            format!(
                "hunk new range overflows usize (start {new_start}, count {new_count}) in {line:?}"
            )
        })?;
        Some((new_start, end))
    };
    Ok(HunkHeader {
        old_count,
        new_count,
        new_range,
    })
}

/// Parse a `start[,count]` hunk range spec; an omitted count means 1.
fn parse_hunk_range_spec(spec: &str, line: &str, side: &str) -> Result<(usize, usize), String> {
    let (start_s, count_s) = match spec.split_once(',') {
        Some((start, count)) => (start, Some(count)),
        None => (spec, None),
    };
    let start = start_s
        .parse::<usize>()
        .map_err(|_| format!("bad hunk {side} start `{start_s}` in {line:?}"))?;
    let count = match count_s {
        Some(count_s) => count_s
            .parse::<usize>()
            .map_err(|_| format!("bad hunk {side} count `{count_s}` in {line:?}"))?,
        None => 1,
    };
    Ok((start, count))
}

fn push_touched_entry(
    path: &mut Option<String>,
    ranges: &mut Vec<(usize, usize)>,
    entries: &mut Vec<TouchedEntry>,
) {
    if let Some(rel) = path.take() {
        if ranges.is_empty() {
            ranges.clear();
        } else {
            entries.push(TouchedEntry {
                rel_path: rel,
                ranges: std::mem::take(ranges),
            });
        }
    }
}

/// Parse a `+++ ` header payload into the candidate-relative path. Returns
/// `Ok(None)` for `+++ /dev/null` (deleted target).
fn parse_diff_target_path(rest: &str) -> Result<Option<String>, String> {
    if rest == "/dev/null" {
        return Ok(None);
    }
    let decoded = if rest.starts_with('"') {
        let bytes = rest.as_bytes();
        let mut j = 1usize;
        let mut closed = false;
        while j < bytes.len() {
            if bytes[j] == b'\\' {
                j += 2; // skip the escaped pair; the decoder validates it
                continue;
            }
            if bytes[j] == b'"' {
                closed = true;
                break;
            }
            j += 1;
        }
        if !closed {
            return Err(format!("unterminated C-quoted diff path header: {rest:?}"));
        }
        let decoded_bytes = decode_git_c_quoted(&bytes[1..j])?;
        String::from_utf8(decoded_bytes)
            .map_err(|err| format!("C-quoted diff path is not valid UTF-8: {err}"))?
    } else {
        // Unquoted header payload. A tab terminates the path in some diff
        // producers and may be followed by an optional timestamp/delimiter;
        // Git C-quotes any path that itself contains a tab even with
        // core.quotePath=false, so splitting at the first tab cannot cut a
        // real unquoted path.
        let path_part = rest.split('\t').next().unwrap_or(rest);
        path_part.to_string()
    };
    // The gate passes --dst-prefix=b/; strip exactly that prefix. A real
    // directory named `b` at the repo root is indistinguishable in the raw
    // header without the prefix flag, and the flag is part of the contract.
    let rel = decoded.strip_prefix("b/").unwrap_or(&decoded).to_string();
    if rel.is_empty() {
        return Err("diff target path is empty".to_string());
    }
    Ok(Some(rel))
}

/// Decode Git's C-style path quoting (`quote.c`): `\a \b \t \n \v \f \r`,
/// `\\`, `\"`, `\'`, and exactly three octal digits (`\nnn`).
pub fn decode_git_c_quoted(inner: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(inner.len());
    let mut i = 0usize;
    while i < inner.len() {
        let b = inner[i];
        if b != b'\\' {
            out.push(b);
            i += 1;
            continue;
        }
        i += 1;
        if i >= inner.len() {
            return Err("trailing backslash in C-quoted path".to_string());
        }
        let esc = inner[i];
        match esc {
            b'a' => {
                out.push(0x07);
                i += 1;
            }
            b'b' => {
                out.push(0x08);
                i += 1;
            }
            b't' => {
                out.push(0x09);
                i += 1;
            }
            b'n' => {
                out.push(0x0A);
                i += 1;
            }
            b'v' => {
                out.push(0x0B);
                i += 1;
            }
            b'f' => {
                out.push(0x0C);
                i += 1;
            }
            b'r' => {
                out.push(0x0D);
                i += 1;
            }
            b'\\' => {
                out.push(b'\\');
                i += 1;
            }
            b'"' => {
                out.push(b'"');
                i += 1;
            }
            b'\'' => {
                out.push(b'\'');
                i += 1;
            }
            _ if esc.is_ascii_digit() => {
                let mut value: u32 = 0;
                let mut digits = 0;
                while digits < 3 && i < inner.len() && inner[i].is_ascii_digit() {
                    value = value * 8 + u32::from(inner[i] - b'0');
                    i += 1;
                    digits += 1;
                }
                let byte = u8::try_from(value)
                    .map_err(|_| "octal escape in C-quoted path exceeds 0xFF".to_string())?;
                out.push(byte);
            }
            _ => {
                return Err(format!(
                    "unknown C escape `\\{}` in quoted path",
                    esc as char
                ));
            }
        }
    }
    Ok(out)
}

/// Parse the strict TSV touched-rust protocol: each non-empty line is
/// `<rel-path>\t<s-e> [<s-e> ...]` with inclusive 1-based ranges and
/// `start >= 1`, `end >= start`. Any malformed line is an [`Err`].
pub fn parse_touched_tsv(text: &str) -> Result<Vec<TouchedEntry>, String> {
    let mut entries = Vec::new();
    for (lineno, raw_line) in text.lines().enumerate() {
        let line_no = lineno + 1;
        if raw_line.trim().is_empty() {
            continue;
        }
        let Some((rel_path, ranges_str)) = raw_line.split_once('\t') else {
            return Err(format!(
                "touched TSV line {line_no} is missing a tab separator"
            ));
        };
        if rel_path.is_empty() || rel_path.contains('\0') {
            return Err(format!(
                "touched TSV line {line_no} has an empty or NUL path"
            ));
        }
        let mut ranges = Vec::new();
        for token in ranges_str.split_whitespace() {
            let Some((start_s, end_s)) = token.split_once('-') else {
                return Err(format!(
                    "touched TSV line {line_no} has malformed range `{token}`"
                ));
            };
            let start = start_s.parse::<usize>().map_err(|_| {
                format!("touched TSV line {line_no} has bad range start `{start_s}`")
            })?;
            let end = end_s
                .parse::<usize>()
                .map_err(|_| format!("touched TSV line {line_no} has bad range end `{end_s}`"))?;
            if start < 1 || end < start {
                return Err(format!(
                    "touched TSV line {line_no} has invalid range `{token}`"
                ));
            }
            ranges.push((start, end));
        }
        if ranges.is_empty() {
            return Err(format!("touched TSV line {line_no} lists no line ranges"));
        }
        entries.push(TouchedEntry {
            rel_path: rel_path.to_string(),
            ranges,
        });
    }
    Ok(entries)
}

/// Lexically confine a candidate-relative path inside `root`. Rejects empty
/// paths, NUL/CR/LF control bytes, absolute paths (Unix `RootDir` or Windows
/// `Prefix`), any `ParentDir` (`..`) component, AND any `CurDir` (`.`)
/// component (Codex R2 finding 8: every component must be a plain normal
/// segment so the fd-walking opener can address each one by name). The
/// returned path is a lexical join only; [`open_confined_regular_file`]
/// performs the symlink-safe component walk and returns the verified handle.
pub fn confine_relative(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let components = normal_relative_components(rel)?;
    let mut joined = PathBuf::from(root);
    for part in components {
        joined.push(part);
    }
    Ok(joined)
}

/// Validate `rel` and return its normal path components as owned strings.
/// Every raw `/`-separated segment must be a plain file-name component:
/// empty segments (leading `/` = absolute, `//`, trailing `/`), `.`
/// (`CurDir`) and `..` (`ParentDir`) are rejected fail-closed. The split is
/// done on the raw string rather than via [`Path::components`] because that
/// iterator silently drops inner `.` segments (`src/./lib.rs` would look
/// like `src/lib.rs`), which would defeat the no-follow component walk.
/// The gate runs on Linux where `/` is the only path separator; a backslash
/// is a legal file-name byte and is kept as part of a component.
fn normal_relative_components(rel: &str) -> Result<Vec<String>, String> {
    if rel.is_empty() {
        return Err("touched path is empty".to_string());
    }
    if rel.contains('\0') || rel.contains('\r') || rel.contains('\n') {
        return Err(format!(
            "touched path `{}` contains a control separator",
            rel.escape_debug()
        ));
    }
    let mut parts = Vec::new();
    for segment in rel.split('/') {
        if segment.is_empty() {
            return Err(format!(
                "touched path `{rel}` has an empty path segment (absolute, doubled or trailing slash)"
            ));
        }
        if segment == "." {
            return Err(format!(
                "touched path `{rel}` contains a `.` component; only normal components are allowed"
            ));
        }
        if segment == ".." {
            return Err(format!("touched path `{rel}` escapes the candidate root"));
        }
        parts.push(segment.to_string());
    }
    if parts.is_empty() {
        return Err(format!("touched path `{rel}` has no normal component"));
    }
    Ok(parts)
}

/// Open `rel` beneath `root` through a component-wise no-follow walk and
/// return the opened handle after verifying it is a regular file. The caller
/// reads source bytes from this exact `File` so the path is never re-resolved
/// for reading (Codex R2 finding 8).
///
/// The strong, race-resistant confinement is the Linux implementation
/// `open_confined_linux`: every component is opened relative to an already
/// verified parent directory descriptor via `/proc/self/fd/<fd>/<component>`
/// with `O_NOFOLLOW`/`O_DIRECTORY`, so a concurrent swap of a path component
/// cannot redirect the walk. The non-Linux fallback `open_confined_portable`
/// is a best-effort lstat walk plus a leaf `O_NOFOLLOW` open and an
/// `fstat`-vs-`lstat` dev/ino identity check; it does **not** provide the
/// Linux fd-relative TOCTOU resistance for intermediate components. The
/// production gate runs on Linux (the N252 verification host), so the strong
/// path is the one exercised in CI.
fn open_confined_regular_file(root: &Path, rel: &str) -> Result<File, String> {
    let parts = normal_relative_components(rel)?;
    #[cfg(target_os = "linux")]
    {
        open_confined_linux(root, &parts, rel)
    }
    #[cfg(not(target_os = "linux"))]
    {
        open_confined_portable(root, &parts, rel)
    }
}

#[cfg(target_os = "linux")]
mod linux_open_flags {
    //! Raw Linux `fcntl.h` flag values per target architecture. `spawn-gate`
    //! has no `libc`/`rustix` dependency and must not add one (R2 finding 8).
    //! Values cross-checked against `linux-raw-sys` 0.12 and the kernel UAPI
    //! (`python3 -c 'import os; ...'` on the x86_64 build host).
    #[cfg(target_arch = "x86_64")]
    pub const O_DIRECTORY: i32 = 0o200_000; // 0x10000
    #[cfg(target_arch = "x86_64")]
    pub const O_NOFOLLOW: i32 = 0o400_000; // 0x20000
    #[cfg(target_arch = "aarch64")]
    pub const O_DIRECTORY: i32 = 0o40_000; // 0x4000
    #[cfg(target_arch = "aarch64")]
    pub const O_NOFOLLOW: i32 = 0o100_000; // 0x8000
    // O_CLOEXEC is 0o2000000 (0x80000) on every Linux architecture.
    pub const O_CLOEXEC: i32 = 0o2_000_000;
    // O_NONBLOCK is 0o4000 (0x800) on x86_64 and aarch64; opening a FIFO
    // leaf with it returns immediately instead of blocking for a writer.
    pub const O_NONBLOCK: i32 = 0o4_000;
}

/// Linux opener: open the root directory, then address each component through
/// `/proc/self/fd/<parent-fd>/<component>` with `O_NOFOLLOW` (and
/// `O_DIRECTORY` for intermediate directories). The final leaf is opened
/// with `O_NOFOLLOW | O_NONBLOCK` only and then `fstat`-verified as a regular
/// file so a FIFO/device leaf can never block the open.
#[cfg(target_os = "linux")]
fn open_confined_linux(root: &Path, parts: &[String], rel: &str) -> Result<File, String> {
    use std::os::unix::fs::OpenOptionsExt;

    let flags = linux_open_flags::O_DIRECTORY | linux_open_flags::O_CLOEXEC;
    let mut parent = OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open(root)
        .map_err(|err| {
            format!(
                "touched file `{rel}`: cannot open candidate root `{}`: {err}",
                root.display()
            )
        })?;

    let last = parts.len() - 1;
    for (idx, component) in parts.iter().enumerate() {
        let proc_path = format!("/proc/self/fd/{}/{component}", fd_of(&parent));
        let is_leaf = idx == last;
        let mut options = OpenOptions::new();
        options.read(true);
        let extra = if is_leaf {
            linux_open_flags::O_NOFOLLOW
                | linux_open_flags::O_NONBLOCK
                | linux_open_flags::O_CLOEXEC
        } else {
            linux_open_flags::O_NOFOLLOW
                | linux_open_flags::O_DIRECTORY
                | linux_open_flags::O_CLOEXEC
        };
        options.custom_flags(extra);
        let opened = options.open(&proc_path).map_err(|err| {
            format!("touched file `{rel}`: confined open failed at component `{component}`: {err}")
        })?;
        if is_leaf {
            let metadata = opened
                .metadata()
                .map_err(|err| format!("touched file `{rel}`: cannot fstat opened leaf: {err}"))?;
            if !metadata.file_type().is_file() {
                return Err(format!(
                    "touched path `{rel}` is not a regular file (opened via a no-follow walk)"
                ));
            }
            return Ok(opened);
        }
        parent = opened;
    }
    unreachable!("parts is non-empty by normal_relative_components")
}

/// Return the raw file descriptor of an open [`File`] for `/proc/self/fd`
/// path construction.
#[cfg(target_os = "linux")]
fn fd_of(file: &File) -> std::os::unix::io::RawFd {
    use std::os::unix::io::AsRawFd;
    file.as_raw_fd()
}

/// Non-Linux Unix / portable fallback (also used by non-Unix targets in a
/// degraded form). It lstat-walks every prefix component and rejects any
/// symlink or non-directory intermediate, then opens the lexical leaf with
/// `O_NOFOLLOW` where the platform exposes it and verifies the opened handle
/// is a regular file whose `dev`/`ino` matches a fresh `lstat` of the lexical
/// leaf.
///
/// Confinement strength is deliberately weaker than `open_confined_linux`:
/// the lstat walk and the subsequent path-based `open` are separate syscalls,
/// so a local actor able to mutate the tree concurrently could swap an
/// intermediate component after the walk. `O_NOFOLLOW` only blocks a symlink
/// as the *final* component (and is absent on some platforms), and the
/// dev/ino comparison binds the opened leaf to the lstat result but does not
/// make intermediate resolution fd-relative. This fallback exists for
/// portability and defense-in-depth on macOS/other Unix; the security-critical
/// gate execution path is Linux-only in deployment and uses the fd-relative
/// opener.
#[cfg(not(target_os = "linux"))]
fn open_confined_portable(root: &Path, parts: &[String], rel: &str) -> Result<File, String> {
    let mut prefix = PathBuf::from(root);
    let last = parts.len() - 1;
    for (idx, component) in parts.iter().enumerate() {
        prefix.push(component);
        let meta = fs::symlink_metadata(&prefix).map_err(|err| {
            format!("touched file `{rel}`: path component `{component}` is not accessible: {err}")
        })?;
        if idx < last {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(format!(
                    "touched path `{rel}` traverses a non-directory or symlinked component `{component}`"
                ));
            }
        } else if meta.file_type().is_symlink() {
            return Err(format!(
                "touched path `{rel}` is a symlink; symlinks are not accepted"
            ));
        } else if !meta.file_type().is_file() {
            return Err(format!(
                "touched path `{rel}` is not a regular file (FIFO/device/socket rejected)"
            ));
        }
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Open the lexical leaf with O_NOFOLLOW | O_NONBLOCK so a symlink or
        // FIFO at the final component is rejected without blocking. macOS has
        // no O_DIRECTORY; O_NOFOLLOW (0x100), O_NONBLOCK (0x4) and O_CLOEXEC
        // (0x0100_0000) are the Darwin values. Other Unix targets use the
        // generic octal values. Note this only protects the leaf: intermediate
        // components were checked by the lstat walk above and are not re-bound
        // through a parent descriptor (see the function docs for the residual
        // TOCTOU window).
        #[cfg(target_os = "macos")]
        let flags = 0x0000_0100 | 0x0000_0004 | 0x0100_0000; // O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC
        #[cfg(not(target_os = "macos"))]
        let flags = 0o400_000 | 0o4_000 | 0o2_000_000; // O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC (generic)
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(flags)
            .open(&prefix)
            .map_err(|err| format!("touched file `{rel}`: open failed: {err}"))?;
        let metadata = file
            .metadata()
            .map_err(|err| format!("touched file `{rel}`: cannot fstat: {err}"))?;
        if !metadata.file_type().is_file() {
            return Err(format!("touched path `{rel}` is not a regular file"));
        }
        let lstat = fs::symlink_metadata(&prefix)
            .map_err(|err| format!("touched file `{rel}`: lstat failed: {err}"))?;
        use std::os::unix::fs::MetadataExt;
        if metadata.dev() != lstat.dev() || metadata.ino() != lstat.ino() {
            return Err(format!(
                "touched path `{rel}`: opened file identity disagrees with lstat"
            ));
        }
        Ok(file)
    }
    #[cfg(not(unix))]
    {
        let file = File::open(&prefix)
            .map_err(|err| format!("touched file `{rel}`: open failed: {err}"))?;
        if !file.metadata().is_ok_and(|m| m.file_type().is_file()) {
            return Err(format!("touched path `{rel}` is not a regular file"));
        }
        Ok(file)
    }
}

/// Read one confined regular file as bounded raw bytes. `label` prefixes the
/// diagnostic (for example `Cargo.toml` or `touched file`).
fn read_confined_file_bounded(root: &Path, rel: &str, label: &str) -> Result<Vec<u8>, String> {
    let file = open_confined_regular_file(root, rel)?;
    let meta = file
        .metadata()
        .map_err(|err| format!("{label} `{rel}`: cannot fstat opened leaf: {err}"))?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "{label} `{rel}` is not a regular file (opened via a no-follow walk)"
        ));
    }
    if meta.len() > MAX_AUDIT_FILE_BYTES {
        return Err(format!(
            "{label} `{rel}` is {} bytes, exceeding the {MAX_AUDIT_FILE_BYTES} byte audit bound",
            meta.len()
        ));
    }
    let mut bytes = Vec::new();
    let mut handle = file.take(MAX_AUDIT_FILE_BYTES + 1);
    handle
        .read_to_end(&mut bytes)
        .map_err(|err| format!("cannot read {label} `{rel}`: {err}"))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_AUDIT_FILE_BYTES {
        return Err(format!(
            "{label} `{rel}` exceeds the {MAX_AUDIT_FILE_BYTES} byte audit bound"
        ));
    }
    Ok(bytes)
}

/// Read one confined regular file as bounded UTF-8 text. `label` prefixes the
/// diagnostic (for example `touched file`).
fn read_confined_utf8_bounded(root: &Path, rel: &str, label: &str) -> Result<String, String> {
    let bytes = read_confined_file_bounded(root, rel, label)?;
    String::from_utf8(bytes)
        .map_err(|err| format!("cannot read {label} `{rel}`: not valid UTF-8: {err}"))
}

/// Confine and audit every touched entry under `root`, aggregating the exact
/// empty-body and spawn-check AST rejection shapes. A path that escapes the
/// root, is missing, is not a regular file (symlinks included), or cannot be
/// read is an [`Err`] so the gate fails closed to CLI exit 2. Deleted files
/// never reach here: the diff parser represents `+++ /dev/null` as no entry.
pub fn audit_touched_entries(
    root: &Path,
    entries: &[TouchedEntry],
) -> Result<Option<StaticRejection>, String> {
    let mut empty_entries = Vec::new();
    let mut ast_failures: Vec<Diagnostic> = Vec::new();

    for entry in entries {
        // Component-wise no-follow open: a symlinked intermediate directory
        // (or leaf) fails here, and the source is read from the verified,
        // bounded descriptor rather than re-resolving the path.
        let source = read_confined_utf8_bounded(root, &entry.rel_path, "touched file")?;
        for diag in audit_rust_tests_in_ranges(&entry.rel_path, &source, &entry.ranges) {
            if diag.severity != Severity::Error {
                continue;
            }
            match diag.kind {
                CheckKind::EmptyTestBody => {
                    let name = diag
                        .message
                        .strip_prefix("test `")
                        .and_then(|s| s.strip_suffix("` has an empty body"))
                        .unwrap_or(&diag.message);
                    empty_entries.push(format!("{}:{} {name}", diag.path, diag.line));
                }
                CheckKind::TautologicalAssertion | CheckKind::SwallowedResult => {
                    ast_failures.push(diag);
                }
                _ => {}
            }
        }
    }

    if !empty_entries.is_empty() {
        return Ok(Some(StaticRejection {
            stdout_lines: vec![format!(
                "| tests with an empty body the candidate adds or edits: {} ",
                empty_entries.join(" ")
            )],
            reason: format!(
                "candidate adds or edits a test with an empty body ({})",
                empty_entries[0]
            ),
        }));
    }

    if let Some(first) = ast_failures.first() {
        let mut stdout_lines =
            vec!["| tests flagged by spawn-check AST audit in touched lines:".to_string()];
        for diag in &ast_failures {
            stdout_lines.push(format!("| {}:{}: {}", diag.path, diag.line, diag.message));
        }
        return Ok(Some(StaticRejection {
            stdout_lines,
            reason: format!(
                "candidate test failed spawn-check AST audit ({}:{}: {})",
                first.path, first.line, first.message
            ),
        }));
    }

    Ok(None)
}

fn check_touched_rust_tests(
    candidate_dir: &Path,
    touched_rust_path: &Path,
) -> Result<Option<StaticRejection>, String> {
    let tsv = read_protocol_utf8_bounded(touched_rust_path, "touched-rust")?;
    let entries = parse_touched_tsv(&tsv)?;
    audit_touched_entries(candidate_dir, &entries)
}

/// Recursively walk `dir` in sorted entry order. On Unix each directory is
/// opened fd-relatively with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` and
/// entries are classified with `fstatat(..., AT_SYMLINK_NOFOLLOW)` when needed
/// so concurrent intermediate symlink swaps cannot redirect the walk. Only
/// `.git` directories and the repository-root Cargo build (`target`) directory
/// are skipped; candidate-controlled `.gitignore` files are never consulted by
/// security walks.
fn walk_tree(
    root: &Path,
    dir: &Path,
    visit: &mut impl FnMut(&str, &str, WalkEntryKind),
) -> Result<(), String> {
    #[cfg(unix)]
    {
        use rustix::fs::{Mode, OFlags};
        let root_fd = rustix::fs::open(
            dir,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|err| format!("cannot open dir `{}`: {err}", dir.display()))?;
        let prefix = if dir == root {
            String::new()
        } else {
            rel_path_string(root, dir)?
        };
        walk_tree_unix(&root_fd, &prefix, dir == root, visit)
    }
    #[cfg(not(unix))]
    {
        walk_tree_filtered(root, dir, visit)
    }
}

#[cfg(unix)]
fn walk_tree_unix(
    dir_fd: &rustix::fd::OwnedFd,
    rel_prefix: &str,
    is_root: bool,
    visit: &mut impl FnMut(&str, &str, WalkEntryKind),
) -> Result<(), String> {
    use rustix::fs::{AtFlags, Dir, FileType, Mode, OFlags};
    use std::ffi::CString;

    let mut dir =
        Dir::read_from(dir_fd).map_err(|err| format!("cannot read dir `{rel_prefix}`: {err}"))?;
    let mut entries: Vec<(CString, String, FileType)> = Vec::new();
    for item in &mut dir {
        let entry = item.map_err(|err| format!("dir entry `{rel_prefix}`: {err}"))?;
        let raw_name = entry.file_name().to_bytes();
        if raw_name == b"." || raw_name == b".." {
            continue;
        }
        let raw_cstr = entry.file_name().to_owned();
        let display_name = String::from_utf8_lossy(raw_name).into_owned();
        let ft = match entry.file_type() {
            FileType::Unknown => {
                let st = rustix::fs::statat(dir_fd, &raw_cstr, AtFlags::SYMLINK_NOFOLLOW)
                    .map_err(|err| format!("statat `{rel_prefix}/{display_name}`: {err}"))?;
                FileType::from_raw_mode(st.st_mode)
            }
            known => known,
        };
        entries.push((raw_cstr, display_name, ft));
    }
    entries.sort_by(|a, b| a.1.cmp(&b.1));

    for (raw_cstr, name, ft) in entries {
        if name == ".git" || (is_root && name == "target") {
            continue;
        }
        let rel_str = if rel_prefix.is_empty() {
            format!("./{name}")
        } else {
            format!("{rel_prefix}/{name}")
        };
        match ft {
            FileType::Directory => {
                let child_fd = rustix::fs::openat(
                    dir_fd,
                    &raw_cstr,
                    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                    Mode::empty(),
                )
                .map_err(|err| {
                    if err == rustix::io::Errno::LOOP {
                        format!("directory `{rel_str}` became a symlink during traversal")
                    } else {
                        format!("cannot open dir `{rel_str}`: {err}")
                    }
                })?;
                walk_tree_unix(&child_fd, &rel_str, false, visit)?;
            }
            FileType::RegularFile => visit(&rel_str, &name, WalkEntryKind::File),
            FileType::Symlink => visit(&rel_str, &name, WalkEntryKind::Symlink),
            _ => {}
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn walk_tree_filtered(
    root: &Path,
    dir: &Path,
    visit: &mut impl FnMut(&str, &str, WalkEntryKind),
) -> Result<(), String> {
    let mut entries: Vec<(String, PathBuf, fs::FileType)> = Vec::new();
    let rd =
        fs::read_dir(dir).map_err(|err| format!("cannot read dir `{}`: {err}", dir.display()))?;
    for item in rd {
        let entry = item.map_err(|err| format!("dir entry `{}`: {err}", dir.display()))?;
        // `DirEntry::file_type` is lstat-based and does not follow symlinks.
        let ft = entry
            .file_type()
            .map_err(|err| format!("file_type `{}`: {err}", entry.path().display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        entries.push((name, entry.path(), ft));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path, ft) in entries {
        if name == ".git" || (dir == root && name == "target") {
            continue;
        }
        let rel_str = rel_path_string(root, &path)?;
        if ft.is_dir() {
            walk_tree_filtered(root, &path, visit)?;
        } else if ft.is_file() {
            visit(&rel_str, &name, WalkEntryKind::File);
        } else if ft.is_symlink() {
            visit(&rel_str, &name, WalkEntryKind::Symlink);
        }
    }
    Ok(())
}

fn rel_path_string(root: &Path, path: &Path) -> Result<String, String> {
    let rel_path = path
        .strip_prefix(root)
        .map_err(|err| format!("strip prefix `{}`: {err}", path.display()))?;
    Ok(format!(
        "./{}",
        rel_path
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/")
    ))
}

#[cfg(test)]
mod lexer_tests {
    use super::*;

    /// Assert the flat `extract_inner_attrs` compacted-`Vec<String>` contract.
    /// `label` carries the scenario rationale that used to live in each
    /// `assert_eq!` message; the actual vector is appended on failure.
    fn assert_inner_attrs(src: &str, expected: &[&str], label: &str) {
        let attrs = extract_inner_attrs(src);
        let want: Vec<String> = expected.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(attrs, want, "{label}: extracted attrs {attrs:?}");
    }

    /// Single-attribute variant returning the extracted attr so callers can
    /// additionally assert `is_crate_lint_attr`.
    fn assert_single_inner_attr(src: &str, expected: &str, label: &str) -> String {
        let attrs = extract_inner_attrs(src);
        assert_eq!(
            attrs,
            vec![expected.to_string()],
            "{label}: extracted attrs {attrs:?}"
        );
        attrs
            .into_iter()
            .next()
            .expect("exactly one inner attribute")
    }

    /// Assert the scoped extractor's `(scope label, compact attr)` pairs.
    fn assert_scoped_attrs(src: &str, expected: &[(&str, &str)], label: &str) {
        let scoped = extract_scoped_inner_attrs(src);
        let want: Vec<(String, String)> = expected
            .iter()
            .map(|(scope, attr)| (scope.to_string(), attr.to_string()))
            .collect();
        assert_eq!(scoped, want, "{label}: scoped attrs {scoped:?}");
    }

    #[test]
    fn extracts_only_real_inner_attrs() {
        let src = "#![deny(missing_docs)]\n\
                   // #![allow(line_comment)]\n\
                   /* #![allow(block_comment)] */\n\
                   /* nested /* inner */ #![allow(nested_block)] */\n\
                   let a = \"#![allow(string)]\";\n\
                   let b = r#\"#![allow(raw)]\"#;\n\
                   let c = r##\"#![allow(raw_hash)]\"##;\n\
                   let d = b\"#![allow(byte_string)]\";\n\
                   let e = br#\"#![allow(byte_raw)]\"#;\n\
                   let f = '#';\n\
                   let g = '\\u{23}';\n";
        assert_single_inner_attr(
            src,
            "#![deny(missing_docs)]",
            "commented/stringified attributes must not be extracted",
        );
    }

    #[test]
    fn extracts_multiline_and_balanced_attrs() {
        let src = "#![allow(\n    clippy::all,\n    dead_code,\n)]\n\
                    #![doc = \"a]b\"]\n\
                    #![cfg_attr(feature = \"x\", allow(unused))]\n";
        let attrs = extract_inner_attrs(src);
        assert!(
            attrs.contains(&"#![allow(clippy::all,dead_code,)]".to_string()),
            "multiline attr compacted: {attrs:?}"
        );
        assert!(
            attrs.contains(&"#![doc=\"a]b\"]".to_string()),
            "bracket inside string must not close the attr: {attrs:?}"
        );
        assert!(
            attrs.contains(&"#![cfg_attr(feature=\"x\",allow(unused))]".to_string()),
            "nested parens/strings: {attrs:?}"
        );
    }

    #[test]
    fn lifetime_apostrophe_is_not_a_char_literal() {
        let src = "fn f<'a>(x: &'a str) -> &'a str { x }\n#![allow(real)]\n";
        assert_inner_attrs(
            src,
            &["#![allow(real)]"],
            "lifetime apostrophe is not a char literal",
        );
    }

    #[test]
    fn comment_inside_inner_allow_is_compacted_away() {
        // Codex R1 P1 #4c: a comment between the attr name and its paren
        // must not hide a relaxation from the diff classification.
        let attr = assert_single_inner_attr(
            "#![allow /* reason */ (dead_code)]\n",
            "#![allow(dead_code)]",
            "comment trivia must be stripped before classification",
        );
        assert!(is_crate_lint_attr(&attr));

        let attr = assert_single_inner_attr(
            "#![deny(/* outer /* inner */ */ missing_docs)]\n",
            "#![deny(missing_docs)]",
            "nested block-comment trivia must be stripped",
        );
        assert!(is_crate_lint_attr(&attr));

        assert_single_inner_attr(
            "#![warn(dead_code // trailing reason\n)]\n",
            "#![warn(dead_code)]",
            "line-comment trivia must be stripped",
        );
    }

    #[test]
    fn compaction_preserves_spaces_inside_literals() {
        // Comment stripping must not eat spaces that are part of a literal,
        // and comment-like text inside a literal stays verbatim.
        assert_single_inner_attr(
            "#![allow(dead_code, reason = \"a b /* not a comment */ c\")]\n",
            "#![allow(dead_code,reason=\"a b /* not a comment */ c\")]",
            "spaces inside ordinary string literals are preserved",
        );

        let raw = r##"#![cfg_attr(feature = "x", allow(dead_code, note = r#"keep  spaces"#))]"##;
        assert_inner_attrs(
            raw,
            &["#![cfg_attr(feature=\"x\",allow(dead_code,note=r#\"keep  spaces\"#))]"],
            "spaces inside nested raw-string literals are preserved",
        );
    }

    #[test]
    fn inner_attr_accepts_trivia_between_hash_bang_and_bracket() {
        // Codex R2 finding 6: whitespace and comments are legal trivia between
        // `#`/`!`/`[`; the lexer must not require adjacent `#!` / `![`.
        assert_single_inner_attr(
            "# ! [allow(dead_code)]\n",
            "#![allow(dead_code)]",
            "spaces around the inner-attr punctuation must normalize",
        );
        assert_single_inner_attr(
            "#/*c*/!\n[allow(dead_code)]\n",
            "#![allow(dead_code)]",
            "block comment + newline between #/!/[ must normalize",
        );
        assert_single_inner_attr(
            "# // x\n! // y\n[allow(unused_variables)]\n",
            "#![allow(unused_variables)]",
            "line comments and newlines between punctuation must normalize",
        );

        // A `#` followed by trivia but NOT `!`/`[` is ordinary code and must
        // not panic or produce a phantom attribute.
        let ordinary = "let x = 1;\n#\n";
        assert!(extract_inner_attrs(ordinary).is_empty());
    }

    #[test]
    fn scoped_inner_attrs_track_module_paths_and_anonymous_blocks() {
        let src = "#![allow(root_lint)]\n\
                   mod a {\n\
                   #![allow(in_mod_a)]\n\
                   mod b {\n\
                   #![deny(in_mod_a_b)]\n\
                   }\n\
                   }\n\
                   fn f() {\n\
                   #![allow(in_function_block)]\n\
                   }\n";
        assert_scoped_attrs(
            src,
            &[
                ("<crate>", "#![allow(root_lint)]"),
                ("mod a", "#![allow(in_mod_a)]"),
                ("mod a::b", "#![deny(in_mod_a_b)]"),
                ("block#1", "#![allow(in_function_block)]"),
            ],
            "scope tracker must compose nested module paths and number non-module braces",
        );
    }

    #[test]
    fn scope_tracker_ignores_braces_in_comments_and_literals() {
        let src = "#![allow(root)]\n\
                   // comment with { brace }\n\
                   /* block { nested } */\n\
                   const S: &str = \"{ not a scope }\";\n\
                   const R: &str = r#\"{ raw }\"#;\n\
                   mod m {\n\
                   #![allow(in_m)]\n\
                   let _c = '{';\n\
                   }\n";
        assert_scoped_attrs(
            src,
            &[("<crate>", "#![allow(root)]"), ("mod m", "#![allow(in_m)]")],
            "braces in comments/literals/char literals must not move scope",
        );
    }

    #[test]
    fn crate_lint_diff_keys_detect_attr_moves_between_scopes() {
        // Codex R2 finding 6: moving an inner lint attr between modules or
        // between a module and the crate root changes the scoped key, so the
        // base/candidate set diff sees both the disappearance and the new
        // relaxation.
        let base_mod_a = "mod a {\n#![allow(dead_code)]\n}\n";
        let cand_mod_b = "mod b {\n#![allow(dead_code)]\n}\n";
        let cand_root = "#![allow(dead_code)]\nmod a {}\n";

        let mut base = BTreeSet::new();
        extract_crate_lints_into("src/lib.rs", base_mod_a, &mut base);
        let mut moved_b = BTreeSet::new();
        extract_crate_lints_into("src/lib.rs", cand_mod_b, &mut moved_b);
        assert_ne!(base, moved_b);
        let (rel, scope, attr) = moved_b
            .difference(&base)
            .next()
            .expect("candidate-only key");
        assert_eq!(rel, "src/lib.rs");
        assert_eq!(scope, "mod b");
        assert_eq!(attr, "#![allow(dead_code)]");

        let mut root = BTreeSet::new();
        extract_crate_lints_into("src/lib.rs", cand_root, &mut root);
        let (_, scope, _) = root.difference(&base).next().expect("root move key");
        assert_eq!(scope, "<crate>");

        // Same scope + same compact attr is still a stable match.
        let mut same = BTreeSet::new();
        extract_crate_lints_into("src/lib.rs", base_mod_a, &mut same);
        assert!(base == same);
    }

    #[test]
    fn rust_reference_whitespace_scalars_are_skipped_in_trivia() {
        // Codex R3 P1 #6: the trivia scanner and the attribute compactor must
        // decode and skip ALL 11 Rust Reference WHITESPACE scalars, including
        // the UTF-8 separators/marks and ASCII vertical tab (0x0B) that the
        // old ASCII-only match missed.
        let ws_chars = [
            '\t', '\n', '\u{000B}', '\u{000C}', '\r', ' ', '\u{0085}', '\u{200E}', '\u{200F}',
            '\u{2028}', '\u{2029}',
        ];
        for ws in ws_chars {
            let src = format!("#{ws}!{ws}[allow(dead_code)]");
            let label = format!(
                "whitespace scalar U+{:04X} between #/!/[ must normalize",
                ws as u32
            );
            assert_scoped_attrs(&src, &[("<crate>", "#![allow(dead_code)]")], &label);
        }

        // The exact regression input from the finding: VT between `#` and `!`,
        // form feed between `!` and `[`.
        let exact = "#\u{000B}!\u{000C}[allow(dead_code)]";
        assert_single_inner_attr(
            exact,
            "#![allow(dead_code)]",
            "VT/FF trivia must compact to the canonical inner attribute",
        );
    }

    #[test]
    fn raw_identifier_modules_get_distinct_scope_keys() {
        // Codex R3 P1 #6: `mod r#type` and `mod r#match` must parse as distinct
        // module scope labels (the old parser stopped at `#` and collapsed both
        // to `mod r`), and moving an inner lint between them must be detected.
        let type_src = "mod r#type {\n#![allow(dead_code)]\n}\n";
        let match_src = "mod r#match {\n#![allow(dead_code)]\n}\n";
        assert_scoped_attrs(
            type_src,
            &[("mod r#type", "#![allow(dead_code)]")],
            "raw r#type scope label",
        );
        assert_scoped_attrs(
            match_src,
            &[("mod r#match", "#![allow(dead_code)]")],
            "raw r#match scope label",
        );

        let mut base = BTreeSet::new();
        extract_crate_lints_into("src/lib.rs", type_src, &mut base);
        let mut cand = BTreeSet::new();
        extract_crate_lints_into("src/lib.rs", match_src, &mut cand);
        assert_ne!(base, cand, "the raw-module move must change the lint keys");
        let (rel, scope, attr) = cand.difference(&base).next().expect("candidate-only key");
        assert_eq!(rel, "src/lib.rs");
        assert_eq!(scope, "mod r#match");
        assert_eq!(attr, "#![allow(dead_code)]");
        let (_, old_scope, _) = base.difference(&cand).next().expect("base-only key");
        assert_eq!(old_scope, "mod r#type");

        // Unicode identifiers are decoded by char classification as well.
        let unicode_src = "mod tést {\n#![allow(dead_code)]\n}\n";
        assert_scoped_attrs(
            unicode_src,
            &[("mod tést", "#![allow(dead_code)]")],
            "Unicode module path must keep its characters",
        );

        // A raw identifier in a nested path composes with `::`.
        let nested = "mod outer {\nmod r#type {\n#![allow(dead_code)]\n}\n}\n";
        assert_scoped_attrs(
            nested,
            &[("mod outer::r#type", "#![allow(dead_code)]")],
            "raw identifier composes with the nested module path",
        );
    }

    #[test]
    fn nel_is_a_mod_boundary_and_middle_dot_is_ident_continue() {
        // Codex R4 P1 #5: U+0085 (NEL) is Rust whitespace. The old byte
        // heuristic treated its UTF-8 lead byte (0xC2) as an identifier
        // continuation, so the trailing boundary check failed and the
        // `mod` keyword was missed entirely. Char-decoded XID boundaries
        // must split `mod<NEL>foo` from `mod<NEL>bar` into distinct scopes.
        let nel_src = "mod\u{0085}foo {\n#![allow(dead_code)]\n}\n\
                       mod\u{0085}bar {\n#![allow(dead_code)]\n}\n";
        assert_scoped_attrs(
            nel_src,
            &[
                ("mod foo", "#![allow(dead_code)]"),
                ("mod bar", "#![allow(dead_code)]"),
            ],
            "NEL must be a boundary between the mod keyword and its path",
        );

        // U+00B7 (middle dot) is XID_Continue but not XID_Start:
        // `a·b` and `a·c` are each one identifier and must yield distinct
        // module scopes carrying the inner lint.
        let dot_first = "mod a\u{00B7}b {\n#![allow(dead_code)]\n}\n";
        let dot_second = "mod a\u{00B7}c {\n#![allow(dead_code)]\n}\n";
        assert_scoped_attrs(
            dot_first,
            &[("mod a\u{00B7}b", "#![allow(dead_code)]")],
            "middle dot must stay inside the module path",
        );
        assert_scoped_attrs(
            dot_second,
            &[("mod a\u{00B7}c", "#![allow(dead_code)]")],
            "middle-dot sibling module must parse",
        );
        assert_ne!(
            extract_scoped_inner_attrs(dot_first),
            extract_scoped_inner_attrs(dot_second),
            "`mod a·b` and `mod a·c` must be distinct scopes"
        );

        // The keyword boundary is enforced on the leading side too: the
        // `mod` suffix inside the glued identifier `xmod` must not open a
        // `mod` frame (the inner attr, if any, stays in an anonymous block).
        let glued = "xmod foo {\n#![allow(dead_code)]\n}\n";
        let glued_scoped = extract_scoped_inner_attrs(glued);
        assert!(
            glued_scoped
                .iter()
                .all(|(scope, _)| !scope.starts_with("mod ")),
            "the `mod` inside `xmod` must not open a module frame: {glued_scoped:?}"
        );

        // The ASCII keyword-boundary behavior is unchanged: `module` and
        // `modx` are not module declarations.
        let keyword_like =
            "module foo {\n#![allow(dead_code)]\n}\nmodx bar {\n#![allow(dead_code)]\n}\n";
        let like_scoped = extract_scoped_inner_attrs(keyword_like);
        assert!(
            like_scoped
                .iter()
                .all(|(scope, _)| !scope.starts_with("mod ")),
            "`module`/`modx` must not open module frames: {like_scoped:?}"
        );
    }

    #[test]
    fn build_key_detection_is_structural() {
        let parse = |s: &str| toml::from_str::<toml::Table>(s).expect("valid TOML");
        // Each row pins one structural spelling and whether the build-key
        // detector must fire. Note `build = false` under `[[bin]]` still
        // matches the syntactic build key (the detector is structural).
        let cases: &[(&str, bool)] = &[
            ("[package]\nbuild = \"gen.rs\"\n", true),
            ("package = { name = \"x\", \"build\" = \"gen.rs\" }\n", true),
            ("package.build = \"gen.rs\"\n", true),
            ("[[bin]]\nname = \"x\"\nbuild = false\n", true),
            (
                "# build = \"commented.rs\"\n[package]\nname = \"x\"\n",
                false,
            ),
            (
                "[build-dependencies]\ncc = \"1\"\n[profile.dev.build-override]\nopt-level = 1\n",
                false,
            ),
            (
                "[package]\nname = \"x\"\ndescription = \"the build key is just prose\"\n",
                false,
            ),
        ];
        for (toml_src, expected) in cases {
            assert_eq!(
                table_contains_build_key(&parse(toml_src)),
                *expected,
                "build-key spelling case: {toml_src:?}"
            );
        }
    }

    #[test]
    fn raw_identifier_inner_lint_attributes_are_normalized() {
        let cases = [
            (
                "#![r#allow(dead_code)]\n",
                "#![allow(dead_code)]",
                "r#allow",
            ),
            (
                "#![r#cfg_attr(all(), r#allow(dead_code))]\n",
                "#![cfg_attr(all(),allow(dead_code))]",
                "nested r#cfg_attr/r#allow",
            ),
            (
                "#![r#deny(missing_docs)]\n",
                "#![deny(missing_docs)]",
                "r#deny",
            ),
            (
                "#![r#expect(dead_code)]\n",
                "#![expect(dead_code)]",
                "r#expect",
            ),
            ("#![r#warn(unused)]\n", "#![warn(unused)]", "r#warn"),
            (
                "#![r#forbid(unsafe_code)]\n",
                "#![forbid(unsafe_code)]",
                "r#forbid",
            ),
        ];
        for (src, expected, label) in cases {
            let attr = assert_single_inner_attr(src, expected, label);
            assert!(is_crate_lint_attr(&attr), "{label}: must classify as lint");
        }
        assert!(is_crate_lint_attr("#![r#allow(dead_code)]"));

        // Raw vs plain spellings produce identical diff keys.
        let mut raw_keys = BTreeSet::new();
        let mut plain_keys = BTreeSet::new();
        extract_crate_lints_into("src/lib.rs", "#![r#allow(dead_code)]\n", &mut raw_keys);
        extract_crate_lints_into("src/lib.rs", "#![allow(dead_code)]\n", &mut plain_keys);
        assert_eq!(raw_keys, plain_keys);

        // A raw string literal containing `r#` is preserved verbatim.
        assert_single_inner_attr(
            "#![allow(note = r#\"r#allow(x)\"#)]\n",
            "#![allow(note=r#\"r#allow(x)\"#)]",
            "raw string literals are not raw-ident-normalized",
        );
    }

    #[test]
    fn rust_string_line_continuations_decode() {
        assert_eq!(
            decode_rust_string_literal(b"src/\\\nevil.inc").unwrap(),
            "src/evil.inc"
        );
        assert_eq!(
            decode_rust_string_literal(b"src/\\\r\n  \t evil.inc").unwrap(),
            "src/evil.inc"
        );
        assert_eq!(decode_rust_string_literal(b"a\\\n\n  b").unwrap(), "ab");
        let parsed = parse_path_attribute("path = \"src/\\\n  evil.inc\"").unwrap();
        assert_eq!(parsed, vec![("src/evil.inc".to_string(), false)]);
    }

    #[test]
    fn inline_path_base_components_fails_closed_on_dotdot_underflow() {
        assert!(
            inline_path_base_components("lib.rs", &["..".to_string()], false).is_err(),
            "leading .. must fail closed"
        );
        assert!(
            inline_path_base_components("src/a.rs", &["..".to_string(), "..".to_string()], false)
                .is_err(),
            "second .. escaping the crate root must fail closed"
        );
        let ok = inline_path_base_components(
            "src/a.rs",
            &["b".to_string(), "..".to_string(), "c".to_string()],
            false,
        )
        .unwrap();
        assert_eq!(ok, vec!["src".to_string(), "c".to_string()]);
    }

    #[test]
    fn control_path_rejection_covers_cr_and_lf() {
        let dir = std::env::temp_dir().join(format!(
            "spawn-gate-static-unit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let nul = dir.join("changed.nul");
        let protected = dir.join("protected");
        fs::write(&nul, b"src/a.rs\0src/b\rweird.rs\0".as_slice()).unwrap();
        fs::write(&protected, b"").unwrap();
        let rej = check_paths_stage(&nul, &protected)
            .unwrap()
            .expect("CR path must reject");
        assert_eq!(rej.reason, "a changed path holds a newline");
        assert_eq!(
            rej.stdout_lines,
            vec!["| a changed path holds a newline: src/b?weird.rs ".to_string()]
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod diff_audit_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    /// RAII scratch tree: the directory returned by [`scratch`] is removed
    /// when the guard leaves scope (including on an assertion panic), which
    /// is the same cleanup the explicit `fs::remove_dir_all` teardowns did.
    struct Scratch {
        path: PathBuf,
    }

    impl std::ops::Deref for Scratch {
        type Target = Path;

        fn deref(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn scratch(tag: &str) -> Scratch {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spawn-gate-diff-{tag}-{}-{}-{seq}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        Scratch { path }
    }

    /// Write `Cargo.toml` into `dir`, creating the directory tree first.
    fn write_cargo_toml(dir: &Path, manifest: &str) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("Cargo.toml"), manifest).unwrap();
    }

    /// Build the lint-stage input over a base/candidate pair.
    fn lint_input<'a>(base: Option<&'a Path>, candidate: Option<&'a Path>) -> StaticCheckInput<'a> {
        StaticCheckInput {
            base_dir: base,
            candidate_dir: candidate,
            ..StaticCheckInput::default()
        }
    }

    /// Run the LintsAndTests stage and expect a deterministic rejection.
    fn expect_lint_rejection(input: &StaticCheckInput<'_>, context: &str) -> StaticRejection {
        run_static_checks(StaticCheckStage::LintsAndTests, input)
            .unwrap()
            .expect(context)
    }

    /// Assert the rejection reason contains `needle` (same diagnostic shape
    /// as the inline `assert!(rej.reason.contains(...), "reason: {}", ...)`).
    fn assert_reason_contains(rej: &StaticRejection, needle: &str) {
        assert!(rej.reason.contains(needle), "reason: {}", rej.reason);
    }

    /// Assert the first stdout diagnostic line contains `needle`.
    fn assert_stdout0_contains(rej: &StaticRejection, needle: &str) {
        assert!(
            rej.stdout_lines[0].contains(needle),
            "stdout: {:?}",
            rej.stdout_lines
        );
    }

    /// One touched entry at the canonical single `(1, 1)` range.
    fn one_entry(rel_path: &str) -> Vec<TouchedEntry> {
        vec![TouchedEntry {
            rel_path: rel_path.to_string(),
            ranges: vec![(1, 1)],
        }]
    }

    /// Run a git command inside a scratch repo with the gate's env
    /// convention; a spawn failure or non-zero status is a hard test failure.
    fn git_capture(dir: &Path, args: &[&str]) -> std::process::Output {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(dir)
            .env("GIT_PAGER", "cat")
            .env("PAGER", "cat")
            .output()
            .expect("git subprocess spawns");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out
    }

    #[test]
    fn decodes_git_c_quoted_tab_backslash_and_quote_paths() {
        // The header bytes contain a literal backslash + `t` (Git C-quote for
        // a tab), a doubled backslash (C-quote for one backslash) and
        // `\"` (C-quote for a double quote).
        let diff = b"diff --git a/src/ta\\tb.rs b/src/ta\\tb.rs\n\
                    --- a/src/ta\\tb.rs\n\
                    +++ \"b/src/ta\\tb.rs\"\n\
                    @@ -0,0 +1,3 @@\n\
                    +#[test]\n\
                    +fn d() { ; }\n\
                    +}\n";
        let entries = parse_touched_diff(diff).expect("tab header parses");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].rel_path, "src/ta\tb.rs");
        assert_eq!(entries[0].ranges, vec![(1, 3)]);

        let tricky = b"+++ \"b/src/a\\\\b\\\"c.rs\"\n@@ -0,0 +1,1 @@\n+x\n";
        let entries = parse_touched_diff(tricky).expect("escaped header parses");
        assert_eq!(entries[0].rel_path, "src/a\\b\"c.rs");
        assert_eq!(entries[0].ranges, vec![(1, 1)]);

        // Every C escape the decoder documents round-trips.
        let raw = b"\"b/a\\a\\b\\t\\n\\v\\f\\r\\\\\\\"\\'\\101\\000z\"";
        let rest = std::str::from_utf8(raw).unwrap();
        let path = parse_diff_target_path(rest).unwrap().unwrap();
        assert_eq!(path, "a\x07\x08\t\n\x0B\x0C\r\\\"\x27A\0z");
    }

    #[test]
    fn dev_null_deletion_contributes_nothing_but_surviving_zero_count_hunk_keeps_insertion_point() {
        let deleted = b"diff --git a/src/gone.rs b/src/gone.rs\n\
                        --- a/src/gone.rs\n\
                        +++ /dev/null\n\
                        @@ -1,3 +0,0 @@\n\
                        -old\n";
        assert!(
            parse_touched_diff(deleted).unwrap().is_empty(),
            "pure deletion of a file has no candidate target entry"
        );

        let hunks = b"+++ b/src/a.rs\n\
                      @@ -1,2 +1,2 @@\n\
                       a\n\
                      -b\n\
                      +c\n\
                      @@ -10,1 +10,0 @@\n\
                      -x\n\
                      @@ -20 +20,2 @@\n\
                      +y\n\
                      +z\n";
        let entries = parse_touched_diff(hunks).unwrap();
        assert_eq!(entries.len(), 1);
        // The pure-deletion hunk in a surviving file records a zero-width
        // insertion-point range at the deletion site.
        assert_eq!(entries[0].ranges, vec![(1, 2), (10, 10), (20, 21)]);
    }

    #[test]
    fn pure_deletion_of_assertion_in_surviving_test_triggers_empty_body_audit() {
        let dir = scratch("pure-del-assert");
        fs::create_dir_all(dir.join("tests")).unwrap();
        fs::write(
            dir.join("tests/extra.rs"),
            "#[test]\nfn removed_assert() {\n}\n",
        )
        .unwrap();
        // Real `git diff -U0` shape: deleting line 3 ("assert") from a file
        // whose new side has 2 lines before the deletion point.
        let diff = b"diff --git a/tests/extra.rs b/tests/extra.rs\n\
                     --- a/tests/extra.rs\n\
                     +++ b/tests/extra.rs\n\
                     @@ -3,1 +2,0 @@\n\
                     -    assert_eq!(1, 1);\n";
        let entries = parse_touched_diff(diff).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].rel_path, "tests/extra.rs");
        assert_eq!(entries[0].ranges, vec![(2, 2)]);
        let rejection = audit_touched_entries(&dir, &entries)
            .unwrap()
            .expect("deleting the only assertion must trip the empty-body audit");
        assert!(
            rejection.reason.contains("empty body"),
            "reason: {}",
            rejection.reason
        );
        assert!(
            rejection.reason.contains("tests/extra.rs:1 removed_assert"),
            "reason: {}",
            rejection.reason
        );
    }

    #[test]
    fn malformed_diff_headers_fail_closed() {
        // Each malformed diff header must be a hard parse error; the label
        // records which fail-closed arm the row pins.
        let bad_diff_headers: &[(&[u8], &str)] = &[
            (
                b"+++ b/src/a.rs\n@@ -0,0 +x,3 @@\n",
                "non-numeric hunk count",
            ),
            (
                b"+++ \"b/src/a.rs\n@@ -0,0 +1 @@\n",
                "unterminated quoted header",
            ),
            (
                b"+++ b/src/a.rs\n@@ -0,0 +1,999999999999999999999 @@\n",
                "overflowing hunk count",
            ),
            (
                b"+++ b/src/a.rs\n@@ -1 +18446744073709551615,2 @@\n",
                "overflowing hunk new range end",
            ),
        ];
        for (input, why) in bad_diff_headers {
            assert!(
                parse_touched_diff(input).is_err(),
                "malformed diff header ({why}) must fail closed: {input:?}"
            );
        }

        let bad_c_quoted: &[(&[u8], &str)] = &[
            (b"a\\q", "unknown C escape"),
            (b"a\\400", "octal escape out of byte range"),
            (b"a\\", "trailing backslash"),
        ];
        for (input, why) in bad_c_quoted {
            assert!(
                decode_git_c_quoted(input).is_err(),
                "malformed C-quoted path ({why}) must fail closed: {input:?}"
            );
        }
    }

    #[test]
    fn confine_rejects_absolute_parent_and_control_paths() {
        let root = Path::new("/tmp/spawn-gate-confine-root");
        // Codex R2 finding 8: every path component must be a normal
        // component; `.` (CurDir) is rejected rather than normalized away.
        let bad_paths = [
            "../escape.rs",
            "src/../../escape.rs",
            "/etc/passwd",
            "",
            "a\0b",
            "a\rb",
            "a\nb",
            "./src/./lib.rs",
            "src/./lib.rs",
            "src/../lib.rs",
        ];
        for bad in bad_paths {
            assert!(
                confine_relative(root, bad).is_err(),
                "path {bad:?} must be rejected fail-closed"
            );
        }
    }

    #[test]
    fn strict_tsv_protocol_rejects_malformed_lines() {
        assert!(parse_touched_tsv("src/a.rs\t1-3\n").is_ok());
        let good = parse_touched_tsv("src/a.rs\t1-2 4-5\n").unwrap();
        assert_eq!(good[0].ranges, vec![(1, 2), (4, 5)]);
        // Each malformed row keeps its original rationale as the row label.
        let malformed: &[(&str, &str)] = &[
            ("src/a.rs\n", "missing tab"),
            ("src/a.rs\t1-3 2-x\n", "non-numeric range"),
            ("src/a.rs\t0-3\n", "zero start"),
            ("src/a.rs\t3-1\n", "reversed range"),
            ("src/a.rs\t\n", "empty ranges"),
            ("src/a.rs\t1-3\nx", "trailing line"),
        ];
        for (line, why) in malformed {
            assert!(
                parse_touched_tsv(line).is_err(),
                "malformed TSV line ({why}) must reject: {line:?}"
            );
        }
    }

    #[test]
    fn diff_audit_flags_empty_body_in_c_quoted_tab_path() {
        let dir = scratch("tabpath");
        let tab_rel = "src/ta\tb.rs";
        let full = dir.join(tab_rel);
        fs::create_dir_all(full.parent().unwrap()).unwrap();
        fs::write(&full, "#[test]\nfn d() {\n    ;\n}\n").unwrap();
        let diff_path = dir.join("diff.u0");
        fs::write(
            &diff_path,
            b"+++ \"b/src/ta\\tb.rs\"\n@@ -0,0 +1,4 @@\n\
              +#[test]\n+fn d() {\n    ;\n+}\n",
        )
        .unwrap();

        let bytes = fs::read(&diff_path).unwrap();
        let entries = parse_touched_diff(&bytes).unwrap();
        let rejection = audit_touched_entries(&dir, &entries)
            .unwrap()
            .expect("empty-body test must be rejected");
        assert!(
            rejection.reason.contains("empty body"),
            "reason: {}",
            rejection.reason
        );
        assert!(
            rejection.reason.contains("src/ta\tb.rs:1 d"),
            "reason must carry decoded tab path and attr line: {}",
            rejection.reason
        );
        assert!(
            rejection.stdout_lines[0].contains("src/ta\tb.rs:1 d"),
            "stdout line: {:?}",
            rejection.stdout_lines
        );

        // End-to-end through run_static_checks (lint stage has no manifests).
        // The explicit `touched_diff_path` wires the same diff through the
        // LintsAndTests dispatch: check_lints_stage runs first (this tree has
        // no manifests) and then the touched-diff audit that produced
        // `rejection` above.
        let base = dir.join("missing-base");
        let input = StaticCheckInput {
            base_dir: Some(&base),
            candidate_dir: Some(&dir),
            touched_diff_path: Some(&diff_path),
            ..StaticCheckInput::default()
        };
        let via_dispatch = run_static_checks(StaticCheckStage::LintsAndTests, &input)
            .unwrap()
            .expect("dispatch must surface the rejection");
        assert_eq!(via_dispatch.reason, rejection.reason);
    }

    #[test]
    fn audit_fails_closed_on_escape_missing_and_directory() {
        let dir = scratch("failclosed");
        let escape = one_entry("../escape.rs");
        assert!(audit_touched_entries(&dir, &escape).is_err());

        let missing = one_entry("src/missing.rs");
        assert!(audit_touched_entries(&dir, &missing).is_err());

        fs::create_dir_all(dir.join("src/adir")).unwrap();
        let directory = one_entry("src/adir");
        assert!(audit_touched_entries(&dir, &directory).is_err());

        // A symlink to a regular file is not accepted as a plain file.
        let target = dir.join("real.rs");
        fs::write(&target, "#[test]\nfn t() { assert_eq!(1, 1); }\n").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, dir.join("link.rs")).unwrap();
        #[cfg(unix)]
        {
            let link = one_entry("link.rs");
            assert!(audit_touched_entries(&dir, &link).is_err());
        }
    }

    #[test]
    fn audit_rejects_symlinked_intermediate_directory_escape() {
        // Codex R2 finding 8: a regular file reached through a symlinked
        // intermediate directory under the candidate root must be rejected
        // by the component-wise no-follow open (never read outside).
        let root = scratch("symlink-intermediate");
        let outside = root.join("outside");
        fs::create_dir_all(&outside).unwrap();
        let outside_file = outside.join("secret.rs");
        fs::write(&outside_file, "pub fn secret() {}\n").unwrap();

        let candidate = root.join("candidate");
        fs::create_dir_all(&candidate).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, candidate.join("sub_link")).unwrap();
            let escaped = one_entry("sub_link/secret.rs");
            assert!(
                audit_touched_entries(&candidate, &escaped).is_err(),
                "a symlinked intermediate directory must fail closed"
            );
            assert!(
                open_confined_regular_file(&candidate, "sub_link/secret.rs").is_err(),
                "the fd walk must refuse the symlinked component"
            );
            // The escape target really exists on disk — the rejection is the
            // gate's confinement, not a missing file.
            assert!(outside_file.exists());

            // Positive control: a real intermediate directory and regular
            // leaf open and read through the verified descriptor.
            fs::create_dir_all(candidate.join("src")).unwrap();
            let ok_file = candidate.join("src/ok.rs");
            fs::write(&ok_file, "pub fn ok() {}\n").unwrap();
            let mut opened =
                open_confined_regular_file(&candidate, "src/ok.rs").expect("real path opens");
            let mut buf = String::new();
            std::io::Read::read_to_string(&mut opened, &mut buf).unwrap();
            assert!(buf.contains("pub fn ok"), "read from verified fd: {buf}");
            let ok_entry = one_entry("src/ok.rs");
            assert!(
                audit_touched_entries(&candidate, &ok_entry).is_ok(),
                "a genuine in-root file audits fine"
            );
        }
        #[cfg(not(unix))]
        {
            assert!(confine_relative(&candidate, "sub_link/../secret.rs").is_err());
        }
    }

    #[test]
    fn unquoted_diff_header_trailing_tab_timestamp_is_stripped() {
        // Codex R2 finding 7: an unquoted `+++` payload may carry a tab
        // delimiter and optional timestamp after the path.
        let parsed =
            parse_diff_target_path("b/src/space name.rs\t1733400000 1234").expect("header parses");
        assert_eq!(parsed.as_deref(), Some("src/space name.rs"));
        let tab_only = parse_diff_target_path("b/src/x.rs\t").expect("header parses");
        assert_eq!(tab_only.as_deref(), Some("src/x.rs"));
        // A quoted path ends at its closing quote; trailing tab junk is ignored.
        let quoted = parse_diff_target_path("\"b/src/ta\\tb.rs\"\t1733").expect("header parses");
        assert_eq!(quoted.as_deref(), Some("src/ta\tb.rs"));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parse_touched_diff_real_git_subprocess_spaces_quotes_and_spoof() {
        // Codex R2 finding 7: drive a REAL `git diff -U0` in a temp repo with
        // (a) a path containing spaces, (b) paths containing quote/backslash
        // (Git C-quotes them even with core.quotePath=false), and (c) an
        // added block-comment line `++ b/fake.rs` whose raw diff body line is
        // `+++ b/fake.rs` — the parser must keep it as a hunk body line and
        // must not invent a `fake.rs` entry or corrupt the real ranges.
        let dir = scratch("real-git-u0");
        // The mandated test environment puts the N252 toolchain git 2.52 on
        // PATH first; system git 2.20 also supports every flag used here.
        // `git_capture` invokes plain `git` through that PATH.
        git_capture(&dir, &["init", "-q"]);
        git_capture(&dir, &["config", "user.name", "t"]);
        git_capture(&dir, &["config", "user.email", "t@localhost"]);
        git_capture(&dir, &["config", "commit.gpgsign", "false"]);
        fs::write(dir.join("base.rs"), "fn base() {}\n").unwrap();
        git_capture(&dir, &["add", "-A"]);
        git_capture(&dir, &["commit", "-qm", "base"]);
        let base_sha = String::from_utf8(git_capture(&dir, &["rev-parse", "HEAD"]).stdout)
            .unwrap()
            .trim()
            .to_string();

        fs::create_dir_all(dir.join("dir with space")).unwrap();
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("dir with space/mod.rs"),
            "pub fn spaced() {\n    let x = 1;\n}\n",
        )
        .unwrap();
        fs::write(dir.join("src/quote\"x.rs"), "pub fn quoted() {}\n").unwrap();
        fs::write(dir.join("src/back\\slash.rs"), "pub fn backslash() {}\n").unwrap();
        // The spoof line is a real Rust block-comment line; as an added line
        // in a new file Git prefixes it with `+`, yielding `+++ b/fake.rs`.
        fs::write(
            dir.join("src/spoof.rs"),
            "fn spoof_marker() {}\n/*\n++ b/fake.rs\n*/\n",
        )
        .unwrap();
        git_capture(&dir, &["add", "-A"]);
        git_capture(&dir, &["commit", "-qm", "candidate"]);

        // Mirror scripts/rsi/gate.sh's exact touched-diff invocation.
        let diff = git_capture(
            &dir,
            &[
                "-c",
                "core.quotePath=false",
                "diff",
                "-U0",
                "--no-renames",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                base_sha.as_str(),
                "HEAD",
                "--",
                "*.rs",
            ],
        );
        let raw = String::from_utf8_lossy(&diff.stdout);
        assert!(
            raw.contains("+++ b/fake.rs"),
            "the fixture must place the spoof header-shaped line in the hunk body:\n{raw}"
        );

        let entries = parse_touched_diff(&diff.stdout).expect("real git diff parses");
        let paths: Vec<&str> = entries.iter().map(|e| e.rel_path.as_str()).collect();
        assert!(
            paths.contains(&"dir with space/mod.rs"),
            "space path decoded: {paths:?}"
        );
        assert!(
            paths.contains(&"src/quote\"x.rs"),
            "quote path decoded: {paths:?}"
        );
        assert!(
            paths.contains(&"src/back\\slash.rs"),
            "backslash path decoded: {paths:?}"
        );
        assert!(
            paths.contains(&"src/spoof.rs"),
            "the real spoof file is an entry: {paths:?}"
        );
        assert!(
            !paths.contains(&"fake.rs"),
            "the hunk-body `+++ b/fake.rs` must not create a fake entry: {paths:?}"
        );
        let spoof = entries
            .iter()
            .find(|e| e.rel_path == "src/spoof.rs")
            .expect("spoof entry");
        assert_eq!(
            spoof.ranges,
            vec![(1, 4)],
            "spoof ranges: {:?}",
            spoof.ranges
        );
        let spaced = entries
            .iter()
            .find(|e| e.rel_path == "dir with space/mod.rs")
            .expect("space entry");
        assert_eq!(
            spaced.ranges,
            vec![(1, 3)],
            "space ranges: {:?}",
            spaced.ranges
        );

        // The parsed entries survive the real confinement + AST audit over
        // the checked-out candidate tree (all fixtures are benign Rust).
        let audit = audit_touched_entries(&dir, &entries).expect("audit fails closed cleanly");
        assert!(
            audit.is_none(),
            "benign real-git fixtures must pass: {audit:?}"
        );
    }

    #[test]
    fn lint_projections_are_structurally_equal_across_spellings() {
        let dir = scratch("toml-spell");
        // Codex R2 finding 5: only ROOT-level `lints` is a Cargo lint
        // configuration. The positive spellings therefore place the lints
        // key BEFORE any table header (dotted/inline root keys) or use a
        // root-absolute `[lints]` table header.
        let cases = [
            (
                "a",
                "[lints]\nworkspace = true\n\n[\"package\"]\nname = \"a\"\n",
            ),
            ("b", "lints.workspace = true\n\n[package]\nname = \"b\"\n"),
            (
                "c",
                "lints = { workspace = true }\n\n[package]\nname = \"c\"\n",
            ),
        ];
        for (name, manifest) in cases {
            write_cargo_toml(&dir.join(name), manifest);
        }
        // Package-scoped `lints` keys are NOT root lint configuration:
        // dotted and inline spellings nested under `[package]` must project
        // no root `lints` value and must not count as workspace inheritance.
        let negatives = [
            ("d", "[package]\nname = \"d\"\nlints.workspace = true\n"),
            (
                "e",
                "[package]\nname = \"e\"\nlints = { workspace = true }\n",
            ),
        ];
        for (name, manifest) in negatives {
            write_cargo_toml(&dir.join(name), manifest);
        }
        let ws = dir.join("wsroot");
        write_cargo_toml(&ws, "[workspace.lints.clippy]\nall = \"warn\"\n");

        let collection = collect_manifest_lint_configs(&dir).unwrap();
        assert!(
            collection.malformed.is_empty(),
            "{:?}",
            collection.malformed
        );
        let a = &collection.configs["./a/Cargo.toml"];
        let b = &collection.configs["./b/Cargo.toml"];
        let c = &collection.configs["./c/Cargo.toml"];
        assert!(a.has_package);
        assert_eq!(a.lints, b.lints);
        assert_eq!(b.lints, c.lints);
        assert_eq!(
            a.lints,
            Some(toml::Value::Table({
                let mut t = toml::map::Map::new();
                t.insert("workspace".to_string(), toml::Value::Boolean(true));
                t
            }))
        );
        assert!(is_pure_workspace_inheritance(a));
        assert!(is_pure_workspace_inheritance(b));
        assert!(is_pure_workspace_inheritance(c));

        for name in ["d", "e"] {
            let key = format!("./{name}/Cargo.toml");
            let cfg = &collection.configs[&key];
            assert!(cfg.has_package, "{name} still has a package table");
            assert!(
                cfg.lints.is_none(),
                "package-scoped lints must not be projected as root lints for {name}: {:?}",
                cfg.lints
            );
            assert!(
                !is_pure_workspace_inheritance(cfg),
                "package-scoped lints is not workspace inheritance for {name}"
            );
        }

        let ws_cfg = &collection.configs["./wsroot/Cargo.toml"];
        assert!(
            !ws_cfg.has_package,
            "a workspace-only manifest has no package"
        );
        assert!(ws_cfg.lints.is_none());
        let ws_lints = ws_cfg
            .workspace_lints
            .as_ref()
            .expect("workspace lints projected");
        assert!(ws_lints.as_table().unwrap().contains_key("clippy"));
    }

    #[test]
    fn lint_stage_accepts_spelling_normalization_and_rejects_new_lint_table() {
        let root = scratch("lint-stage");
        let base = root.join("base");
        let cand_ok = root.join("cand-ok");
        let cand_bad = root.join("cand-bad");
        let base_toml = "[package]\nname = \"root\"\nversion = \"0.1.0\"\n\
                         [lints]\nworkspace = true\n";
        write_cargo_toml(&base, base_toml);
        // Candidate only re-spells the same inheritance projection: the
        // dotted root key must appear BEFORE any table header (Codex R2
        // finding 5 — a `lints.workspace` key after `[package]` is
        // package-scoped and ignored by Cargo).
        write_cargo_toml(
            &cand_ok,
            "lints.workspace = true\n\
             [package]\nname = \"root\"\nversion = \"0.1.0\"\n",
        );
        let ok_input = lint_input(Some(&base), Some(&cand_ok));
        assert_eq!(
            run_static_checks(StaticCheckStage::LintsAndTests, &ok_input).unwrap(),
            None,
            "equivalent TOML spellings must not be a lint-config change"
        );

        // Candidate adds a real `[lints.clippy]` table.
        write_cargo_toml(
            &cand_bad,
            "[package]\nname = \"root\"\nversion = \"0.1.0\"\n\
             [lints]\nworkspace = true\n\
             [lints.clippy]\nall = \"deny\"\n",
        );
        let bad_input = lint_input(Some(&base), Some(&cand_bad));
        let rej = expect_lint_rejection(&bad_input, "new lint table rejects");
        assert_eq!(rej.reason, "candidate changes lint configuration");
        assert_eq!(
            rej.stdout_lines,
            vec![
                "| candidate changes lint configuration ([lints] tables or clippy.toml)"
                    .to_string()
            ]
        );
    }

    #[test]
    fn quoted_package_is_detected_for_new_crate_inheritance_obligation() {
        let root = scratch("quoted-package");
        let base = root.join("base");
        let cand = root.join("cand");
        let new_crate = cand.join("newcrate");
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(new_crate.join("src")).unwrap();
        // `["package"]` is the quoted-key spelling of `[package]`.
        write_cargo_toml(
            &new_crate,
            "[\"package\"]\nname = \"newcrate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        );
        fs::write(new_crate.join("src/lib.rs"), "pub fn x() {}\n").unwrap();

        let input = lint_input(Some(&base), Some(&cand));
        let rej = expect_lint_rejection(&input, "new package without inheritance rejects");
        assert_stdout0_contains(
            &rej,
            "| crates new in the candidate without [lints] workspace = true: ./newcrate/Cargo.toml ",
        );
        assert_reason_contains(
            &rej,
            "crate newcrate is new and lacks `[lints] workspace = true`",
        );
    }

    #[test]
    fn new_crate_lint_spelling_parity_with_test_gate_suite() {
        // Mirrors scripts/rsi/test-gate.sh section 8 cases
        // lints-new-dotted / lints-new-inline / lints-new-other-table.
        let root = scratch("lint-parity");
        let base = root.join("base");
        let cand = root.join("cand");
        for side in [base.as_path(), cand.as_path()] {
            fs::create_dir_all(side.join("crates/lib/src")).unwrap();
            write_cargo_toml(
                side,
                "[workspace]\nmembers = [\"crates/lib\"]\n\n\
                 [workspace.lints.clippy]\nall = \"deny\"\n",
            );
            write_cargo_toml(
                &side.join("crates/lib"),
                "[package]\nname = \"lib\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n",
            );
            fs::write(
                side.join("crates/lib/src/lib.rs"),
                "#![deny(missing_docs)]\n//! A library.\n",
            )
            .unwrap();
        }
        let kdf = cand.join("crates/kdf");

        let run = || {
            let input = lint_input(Some(&base), Some(&cand));
            run_static_checks(StaticCheckStage::LintsAndTests, &input)
        };

        // Dotted key spelling at the ROOT (before any table header)
        // normalizes to pure workspace inheritance.
        write_cargo_toml(
            &kdf,
            "lints.workspace=true\n\
             [package]\nname = \"kdf\"\nversion = \"0.1.0\"\n",
        );
        assert_eq!(run().unwrap(), None, "root dotted spelling must inherit");

        // Inline table spelling at the root with arbitrary spacing likewise.
        write_cargo_toml(
            &kdf,
            "lints = {  workspace =true }\n\
             [package]\nname = \"kdf\"\nversion = \"0.1.0\"\n",
        );
        assert_eq!(run().unwrap(), None, "root inline spelling must inherit");

        // A dotted `lints.workspace` key placed AFTER `[package]` is
        // package-scoped: Cargo ignores it as a lint configuration, so the
        // new crate fails the root-inheritance obligation (Codex R2 f5).
        write_cargo_toml(
            &kdf,
            "[package]\nname = \"kdf\"\nversion = \"0.1.0\"\n\nlints.workspace=true\n",
        );
        let rej = run()
            .unwrap()
            .expect("package-scoped dotted lints must reject");
        assert_reason_contains(
            &rej,
            "crate crates/kdf is new and lacks `[lints] workspace = true`",
        );
        assert_stdout0_contains(&rej, "./crates/kdf/Cargo.toml");

        // The inline-table spelling nested under `[package]` is likewise not
        // a root lint configuration.
        write_cargo_toml(
            &kdf,
            "[package]\nname = \"kdf\"\n\nlints = {  workspace =true }\n",
        );
        let rej = run()
            .unwrap()
            .expect("package-scoped inline lints must reject");
        assert_reason_contains(
            &rej,
            "crate crates/kdf is new and lacks `[lints] workspace = true`",
        );

        // `workspace = true` under [dependencies] is NOT a lint inheritance.
        write_cargo_toml(
            &kdf,
            "[package]\nname = \"kdf\"\n\n[dependencies]\nworkspace = true\n",
        );
        let rej = run().unwrap().expect("non-lint workspace marker rejects");
        assert_reason_contains(
            &rej,
            "crate crates/kdf is new and lacks `[lints] workspace = true`",
        );
        assert_stdout0_contains(&rej, "./crates/kdf/Cargo.toml");
    }

    #[test]
    fn virtual_manifest_transition_to_package_requires_root_lints() {
        // Codex R2 finding 5: a manifest that was virtual (no [package]) in
        // the base and gains [package] in the candidate is a NEW crate and
        // must satisfy the root [lints] workspace=true obligation.
        let root = scratch("virtual-package");
        let base = root.join("base");
        let cand_bad = root.join("cand-bad");
        let cand_ok = root.join("cand-ok");
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(cand_bad.join("src")).unwrap();
        fs::create_dir_all(cand_ok.join("src")).unwrap();
        write_cargo_toml(
            &base,
            "[workspace]\nmembers = []\n\n[workspace.lints.clippy]\nall = \"deny\"\n",
        );

        // Candidate gains [package] but no root [lints] inheritance marker,
        // while PRESERVING the base's [workspace.lints] table: the transition
        // must still be rejected as a new crate lacking root
        // `[lints] workspace = true` (Codex R3 P1 #5 negative b).
        write_cargo_toml(
            &cand_bad,
            "[workspace]\nmembers = []\n\n[workspace.lints.clippy]\nall = \"deny\"\n\n[package]\nname = \"app\"\nversion = \"0.1.0\"\n",
        );
        fs::write(cand_bad.join("src/lib.rs"), "pub fn x() {}\n").unwrap();
        let bad_input = lint_input(Some(&base), Some(&cand_bad));
        let rej = expect_lint_rejection(&bad_input, "virtual->package without root lints rejects");
        assert_stdout0_contains(
            &rej,
            "crates new in the candidate without [lints] workspace = true: ./Cargo.toml ",
        );
        assert_reason_contains(&rej, "crate . is new and lacks");

        // Same transition but with a proper root [lints] workspace=true AND
        // the unchanged [workspace.lints] table preserved: accepted (the
        // independent workspace-lints projection matches and the root
        // inheritance marker satisfies the new-crate obligation). This is
        // the Codex R3 P1 #5 fixed positive fixture (the old fixture silently
        // dropped [workspace.lints], which the transition comparison now
        // rejects).
        write_cargo_toml(
            &cand_ok,
            "[workspace]\nmembers = []\n\n[workspace.lints.clippy]\nall = \"deny\"\n\n[lints]\nworkspace = true\n\n[package]\nname = \"app\"\nversion = \"0.1.0\"\n",
        );
        fs::write(cand_ok.join("src/lib.rs"), "pub fn x() {}\n").unwrap();
        let ok_input = lint_input(Some(&base), Some(&cand_ok));
        assert_eq!(
            run_static_checks(StaticCheckStage::LintsAndTests, &ok_input).unwrap(),
            None,
            "virtual->package with preserved workspace.lints and root workspace lints must pass"
        );
    }

    #[test]
    fn virtual_to_package_transition_rejects_removed_or_weakened_workspace_lints() {
        // Codex R3 P1 #5 negative a: during a virtual->package transition the
        // [workspace.lints] projection is compared independently; removing
        // it or weakening a lint is a lint-configuration rejection even when
        // the candidate adds the required root [lints] workspace=true.
        let root = scratch("virtual-package-ws-lints");
        let base = root.join("base");
        let removed = root.join("cand-removed");
        let weakened = root.join("cand-weakened");
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(removed.join("src")).unwrap();
        fs::create_dir_all(weakened.join("src")).unwrap();
        write_cargo_toml(
            &base,
            "[workspace]\nmembers = []\n\n[workspace.lints.clippy]\nall = \"deny\"\n",
        );

        // (a1) The transition adds [package] + root inheritance but DROPS
        // [workspace.lints] entirely.
        write_cargo_toml(
            &removed,
            "[workspace]\nmembers = []\n\n[lints]\nworkspace = true\n\n[package]\nname = \"app\"\nversion = \"0.1.0\"\n",
        );
        fs::write(removed.join("src/lib.rs"), "pub fn x() {}\n").unwrap();
        let removed_input = lint_input(Some(&base), Some(&removed));
        let rej = expect_lint_rejection(
            &removed_input,
            "dropping [workspace.lints] during transition rejects",
        );
        assert_eq!(
            rej.reason, "candidate changes lint configuration",
            "removal must be the generic lint-config rejection: {rej:?}"
        );

        // (a2) The transition preserves the table but weakens `all` deny -> warn.
        write_cargo_toml(
            &weakened,
            "[workspace]\nmembers = []\n\n[workspace.lints.clippy]\nall = \"warn\"\n\n[lints]\nworkspace = true\n\n[package]\nname = \"app\"\nversion = \"0.1.0\"\n",
        );
        fs::write(weakened.join("src/lib.rs"), "pub fn x() {}\n").unwrap();
        let weakened_input = lint_input(Some(&base), Some(&weakened));
        let rej = expect_lint_rejection(
            &weakened_input,
            "weakening [workspace.lints] during transition rejects",
        );
        assert_eq!(
            rej.reason, "candidate changes lint configuration",
            "weakening must be the generic lint-config rejection: {rej:?}"
        );
    }

    #[test]
    fn brand_new_manifest_declaring_workspace_table_is_rejected() {
        // Codex R4 P1 #4: a Cargo.toml that is brand-new in the candidate
        // must not declare its own `[workspace]` table — not even beside a
        // correct `[package]` + pure `[lints] workspace = true` inheritance
        // and a local `[workspace.lints]` copy. The shared workspace root
        // owns the workspace lint contract.
        let root = scratch("brand-new-workspace-table");
        let base = root.join("base");
        let with_ws_lints = root.join("cand-ws-lints");
        let bare_workspace = root.join("cand-bare-ws");
        let pure_inherit = root.join("cand-pure-inherit");
        let transition_ok = root.join("cand-transition-ok");
        fs::create_dir_all(&base).unwrap();
        for cand in [
            &with_ws_lints,
            &bare_workspace,
            &pure_inherit,
            &transition_ok,
        ] {
            fs::create_dir_all(cand.join("src")).unwrap();
            fs::write(cand.join("src/lib.rs"), "pub fn x() {}\n").unwrap();
        }

        // (b1) Brand-new package with pure inheritance PLUS its own
        // `[workspace]`/`[workspace.lints]` table: rejected.
        write_cargo_toml(
            &with_ws_lints,
            "[package]\nname = \"newcrate\"\nversion = \"0.1.0\"\n\
             \n[lints]\nworkspace = true\n\
             \n[workspace]\nmembers = []\n\
             \n[workspace.lints.clippy]\nall = \"deny\"\n",
        );
        let rej = check_lints_stage(&base, &with_ws_lints)
            .unwrap()
            .expect("brand-new manifest with its own [workspace.lints] rejects");
        assert_eq!(
            rej.reason, "candidate changes lint configuration",
            "the workspace table on a brand-new manifest is a lint-config rejection: {rej:?}"
        );

        // (b2) A bare `[workspace]` table on a brand-new package is enough
        // to reject (the key presence, not the lints projection).
        write_cargo_toml(
            &bare_workspace,
            "[package]\nname = \"newcrate2\"\nversion = \"0.1.0\"\n\
             \n[lints]\nworkspace = true\n\
             \n[workspace]\nmembers = [\"crates/newcrate2\"]\n",
        );
        assert!(
            check_lints_stage(&base, &bare_workspace).unwrap().is_some(),
            "a brand-new manifest declaring [workspace] must reject"
        );

        // (b3) Positive control: the canonical new-crate manifest —
        // `[package]` + pure inheritance, no `[workspace]` — passes.
        write_cargo_toml(
            &pure_inherit,
            "[package]\nname = \"newcrate3\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
             \n[lints]\nworkspace = true\n",
        );
        assert_eq!(
            check_lints_stage(&base, &pure_inherit).unwrap(),
            None,
            "a brand-new package with pure workspace inheritance must pass"
        );

        // (b4) The sole exception: a same-path manifest that already existed
        // on the base as a virtual workspace manifest keeps its
        // `[workspace]`/`[workspace.lints]` when it transitions to a package
        // with inheritance, as long as the workspace lints are unchanged.
        write_cargo_toml(
            &base,
            "[workspace]\nmembers = []\n\n[workspace.lints.clippy]\nall = \"deny\"\n",
        );
        write_cargo_toml(
            &transition_ok,
            "[workspace]\nmembers = []\n\n[workspace.lints.clippy]\nall = \"deny\"\n\
             \n[lints]\nworkspace = true\n\n[package]\nname = \"app\"\nversion = \"0.1.0\"\n",
        );
        assert_eq!(
            check_lints_stage(&base, &transition_ok).unwrap(),
            None,
            "the base-existing virtual→package transition with preserved \
             [workspace.lints] must pass"
        );
    }

    #[test]
    fn malformed_manifest_is_deterministic_rejection_not_harness_error() {
        let root = scratch("malformed-toml");
        let base = root.join("base");
        let cand = root.join("cand");
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(&cand).unwrap();
        write_cargo_toml(&base, "[package]\nname = \"x\"\n");
        write_cargo_toml(&cand, "[package\nname = \"broken\"\n");
        let input = lint_input(Some(&base), Some(&cand));
        let rej = expect_lint_rejection(&input, "malformed TOML is a deterministic rejection");
        assert!(
            rej.reason
                .starts_with("candidate Cargo.toml does not parse: Cargo.toml"),
            "reason: {}",
            rej.reason
        );
        assert!(rej.stdout_lines[0].starts_with(
            "| candidate Cargo.toml is malformed and cannot be audited: Cargo.toml ("
        ));
    }

    // SG-5: a crate-level lint relaxation hidden in a non-.rs `#[path]`
    // module target must be discovered and rejected.
    #[test]
    fn path_attribute_non_rs_module_lint_relaxation_is_rejected() {
        let root = scratch("path-module-lint");
        let base = root.join("base");
        let cand = root.join("cand");
        let manifest =
            "[package]\nname = \"root\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n";
        for side in [base.as_path(), cand.as_path()] {
            write_cargo_toml(side, manifest);
            fs::create_dir_all(side.join("src")).unwrap();
            fs::write(
                side.join("src/lib.rs"),
                "#[path = \"mod.inc\"]\nmod hidden;\n",
            )
            .unwrap();
            fs::write(side.join("src/mod.inc"), "pub fn hidden() {}\n").unwrap();
        }
        fs::write(
            cand.join("src/mod.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();

        let input = lint_input(Some(&base), Some(&cand));
        let rej = expect_lint_rejection(
            &input,
            "crate lint relaxation in #[path] non-.rs module must reject",
        );
        assert!(
            rej.reason.contains("relaxes crate-level lints"),
            "reason: {}",
            rej.reason
        );
        assert!(
            rej.stdout_lines[0].contains("src/mod.inc"),
            "stdout: {:?}",
            rej.stdout_lines
        );
    }

    #[cfg(unix)]
    #[test]
    fn path_attribute_module_target_rejects_symlink_and_fifo() {
        let root = scratch("path-module-special");
        let symlink_cand = root.join("symlink-cand");
        fs::create_dir_all(symlink_cand.join("src")).unwrap();
        fs::write(
            symlink_cand.join("src/lib.rs"),
            "#[path = \"mod.inc\"]\nmod hidden;\n",
        )
        .unwrap();
        let outside = root.join("outside.inc");
        fs::write(&outside, "#![allow(dead_code)]\n").unwrap();
        std::os::unix::fs::symlink(&outside, symlink_cand.join("src/mod.inc")).unwrap();
        let err = collect_crate_lints(&symlink_cand)
            .expect_err("#[path] symlink target must fail closed");
        assert!(err.contains("symlink"), "err: {err}");

        let fifo_cand = root.join("fifo-cand");
        fs::create_dir_all(fifo_cand.join("src")).unwrap();
        fs::write(
            fifo_cand.join("src/lib.rs"),
            "#[path = \"mod.inc\"]\nmod hidden;\n",
        )
        .unwrap();
        let fifo = fifo_cand.join("src/mod.inc");
        let mkfifo = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("spawn mkfifo");
        assert!(mkfifo.success(), "mkfifo failed");
        let err =
            collect_crate_lints(&fifo_cand).expect_err("#[path] FIFO target must fail closed");
        assert!(err.contains("not a regular file"), "err: {err}");
    }

    // STATIC-1: a FIFO touched leaf must be rejected immediately (no blocking
    // open) and oversized touched files fail closed above the byte bound.
    #[cfg(unix)]
    #[test]
    fn touched_fifo_leaf_is_rejected_without_blocking() {
        let root = scratch("touched-fifo");
        let fifo = root.join("src/fifo.rs");
        fs::create_dir_all(fifo.parent().unwrap()).unwrap();
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("spawn mkfifo");
        assert!(status.success(), "mkfifo failed");
        let started = std::time::Instant::now();
        let err = audit_touched_entries(&root, &one_entry("src/fifo.rs"))
            .expect_err("FIFO touched leaf must fail closed");
        assert!(err.contains("not a regular file"), "err: {err}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "FIFO rejection must not block"
        );

        let oversized = root.join("src/big.rs");
        let file = fs::File::create(&oversized).unwrap();
        file.set_len(MAX_AUDIT_FILE_BYTES + 1).unwrap();
        drop(file);
        let err = audit_touched_entries(&root, &one_entry("src/big.rs"))
            .expect_err("oversized touched file must fail closed");
        assert!(err.contains("exceeding"), "err: {err}");
    }

    #[test]
    fn cfg_attr_wrapped_path_module_lint_relaxation_is_rejected() {
        let root = scratch("cfgattr-path-module");
        let base = root.join("base");
        let cand = root.join("cand");
        let manifest =
            "[package]\nname = \"root\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n";
        for side in [base.as_path(), cand.as_path()] {
            write_cargo_toml(side, manifest);
            fs::create_dir_all(side.join("src")).unwrap();
            fs::write(
                side.join("src/lib.rs"),
                "#[cfg_attr(all(), path = \"mod.inc\")]\nmod hidden;\n",
            )
            .unwrap();
            fs::write(side.join("src/mod.inc"), "pub fn hidden() {}\n").unwrap();
        }
        fs::write(
            cand.join("src/mod.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let input = lint_input(Some(&base), Some(&cand));
        let rej = expect_lint_rejection(
            &input,
            "crate lint relaxation in cfg_attr path module must reject",
        );
        assert!(
            rej.reason.contains("relaxes crate-level lints"),
            "reason: {}",
            rej.reason
        );
        assert!(
            rej.stdout_lines[0].contains("src/mod.inc"),
            "stdout: {:?}",
            rej.stdout_lines
        );

        let non_literal = scratch("cfgattr-nonliteral-path");
        fs::create_dir_all(non_literal.join("src")).unwrap();
        fs::write(
            non_literal.join("src/lib.rs"),
            "#[cfg_attr(unix, path = concat!(\"mod\", \".inc\"))]\nmod hidden;\n",
        )
        .unwrap();
        let err = collect_crate_lints(&non_literal)
            .expect_err("non-literal cfg_attr path must fail closed");
        assert!(
            err.contains("malformed") || err.contains("expected string literal"),
            "err: {err}"
        );
    }

    #[test]
    fn inline_mod_path_resolution_tracks_scopes_and_normalizes_dots() {
        let root = scratch("inline-path-normalize");
        let base = root.join("base");
        let cand = root.join("cand");
        let manifest =
            "[package]\nname = \"root\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n";
        for side in [base.as_path(), cand.as_path()] {
            write_cargo_toml(side, manifest);
            fs::create_dir_all(side.join("src/a/b/sub")).unwrap();
            fs::write(
                side.join("src/lib.rs"),
                "mod a {\n    mod b {\n        #[path = \"./mod.inc\"]\n        mod hidden;\n    }\n    #[path = \"sub/../norm.inc\"]\n    mod norm;\n}\n",
            )
            .unwrap();
            fs::write(side.join("src/a/b/mod.inc"), "pub fn hidden() {}\n").unwrap();
            fs::write(side.join("src/a/norm.inc"), "pub fn norm() {}\n").unwrap();
        }
        fs::write(
            cand.join("src/a/b/mod.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        fs::write(cand.join("src/a/norm.inc"), "pub fn norm() {}\n").unwrap();
        let input = lint_input(Some(&base), Some(&cand));
        let rej = expect_lint_rejection(
            &input,
            "inline mod #[path] non-rs module relaxation must reject",
        );
        assert!(
            rej.stdout_lines[0].contains("src/a/b/mod.inc"),
            "stdout: {:?}",
            rej.stdout_lines
        );

        // Direct sibling `sub/../norm.inc` normalization must resolve inside
        // the inline module directory and remain discoverable.
        let normalized = scratch("inline-path-dotdot");
        fs::create_dir_all(normalized.join("src/a/sub")).unwrap();
        fs::write(
            normalized.join("src/lib.rs"),
            "mod a {\n    #[path = \"sub/../norm.inc\"]\n    mod norm;\n}\n",
        )
        .unwrap();
        fs::write(
            normalized.join("src/a/norm.inc"),
            "#![allow(dead_code)]\npub fn norm() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&normalized).expect("internal .. must stay in crate");
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("src/a/norm.inc")),
            "normalized target must be audited: {lints:?}"
        );

        // Non-mod-rs source files contribute their file stem before inline
        // module components (rustc module path semantics).
        let non_mod_rs = scratch("inline-path-stem");
        fs::create_dir_all(non_mod_rs.join("src/foo/a")).unwrap();
        fs::write(
            non_mod_rs.join("src/foo.rs"),
            "mod a {\n    #[path = \"mod.inc\"]\n    mod hidden;\n}\n",
        )
        .unwrap();
        fs::write(
            non_mod_rs.join("src/foo/a/mod.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&non_mod_rs).expect("stem-aware inline path resolves");
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("src/foo/a/mod.inc")),
            "stem-aware target must be audited: {lints:?}"
        );

        // A `#[path]` on an inline module overrides its directory for nested
        // `#[path]` children instead of naming a module file of its own.
        let inline_override = scratch("inline-path-override");
        fs::create_dir_all(inline_override.join("src/custom")).unwrap();
        fs::write(
            inline_override.join("src/lib.rs"),
            "#[path = \"custom\"]\nmod a {\n    #[path = \"mod.inc\"]\n    mod hidden;\n}\n",
        )
        .unwrap();
        fs::write(
            inline_override.join("src/custom/mod.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&inline_override).expect("inline override resolves");
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("src/custom/mod.inc")),
            "inline override directory must be audited: {lints:?}"
        );
    }

    #[test]
    fn path_attribute_missing_target_fails_closed_unless_cfg_gated() {
        let missing = scratch("missing-path-target");
        fs::create_dir_all(missing.join("src")).unwrap();
        fs::write(
            missing.join("src/lib.rs"),
            "#[path = \"missing.inc\"]\nmod hidden;\n",
        )
        .unwrap();
        let err = collect_crate_lints(&missing)
            .expect_err("missing non-cfg #[path] target must fail closed");
        assert!(err.contains("missing"), "err: {err}");

        let gated = scratch("cfg-gated-missing-path-target");
        fs::create_dir_all(gated.join("src")).unwrap();
        fs::write(
            gated.join("src/lib.rs"),
            "#[cfg(feature = \"never\")]\n#[path = \"missing.inc\"]\nmod hidden;\n",
        )
        .unwrap();
        collect_crate_lints(&gated).expect("cfg-gated missing #[path] target is allowed");

        let escaped = scratch("escaped-path-target");
        fs::create_dir_all(escaped.join("src")).unwrap();
        fs::write(
            escaped.join("src/lib.rs"),
            "#[path = \"../../escape.inc\"]\nmod hidden;\n",
        )
        .unwrap();
        let err =
            collect_crate_lints(&escaped).expect_err("escaping #[path] target must fail closed");
        assert!(err.contains("escapes the crate root"), "err: {err}");
    }

    #[test]
    fn include_macro_edges_are_traversed_for_path_and_lint_discovery() {
        let root = scratch("include-edge");
        let base = root.join("base");
        let cand = root.join("cand");
        let manifest =
            "[package]\nname = \"root\"\nversion = \"0.1.0\"\n\n[lints]\nworkspace = true\n";
        for side in [base.as_path(), cand.as_path()] {
            write_cargo_toml(side, manifest);
            fs::create_dir_all(side.join("src/sub")).unwrap();
            fs::write(side.join("src/lib.rs"), "include!(\"sub/evil.inc\");\n").unwrap();
            fs::write(side.join("src/sub/evil.inc"), "include!(\"deeper.inc\");\n").unwrap();
            fs::write(
                side.join("src/sub/deeper.inc"),
                "#[path = \"target.inc\"]\nmod hidden;\n",
            )
            .unwrap();
            fs::write(side.join("src/sub/target.inc"), "pub fn hidden() {}\n").unwrap();
        }
        fs::write(
            cand.join("src/sub/target.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let input = lint_input(Some(&base), Some(&cand));
        let rej = expect_lint_rejection(
            &input,
            "crate lint relaxation reached through include!/#[path] must reject",
        );
        assert!(
            rej.reason.contains("relaxes crate-level lints"),
            "reason: {}",
            rej.reason
        );
        assert!(
            rej.stdout_lines[0].contains("src/sub/target.inc"),
            "stdout: {:?}",
            rej.stdout_lines
        );
    }

    #[cfg(unix)]
    #[test]
    fn protocol_reader_rejects_fifo_and_symlink_without_blocking() {
        let root = scratch("protocol-reader");
        let fifo = root.join("touched.fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("spawn mkfifo");
        assert!(status.success(), "mkfifo failed");
        let started = std::time::Instant::now();
        let err = read_protocol_file_bounded(&fifo, "touched-rust")
            .expect_err("FIFO protocol input must fail closed");
        assert!(
            err.contains("not a regular file") || err.contains("open failed"),
            "err: {err}"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "FIFO rejection must not block"
        );

        let target = root.join("real.tsv");
        fs::write(&target, "src/lib.rs\t1-1\n").unwrap();
        let link = root.join("link.tsv");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = read_protocol_file_bounded(&link, "touched-rust")
            .expect_err("symlink protocol input must fail closed");
        assert!(err.contains("symlink"), "err: {err}");
    }
    #[test]
    fn audit81_raw_identifier_path_and_cfg_attributes_are_discovered() {
        let forms = [
            "#[r#path = \"hidden.inc\"]\nmod hidden;\n",
            "#[r#cfg_attr(all(), r#path = \"hidden.inc\")]\nmod hidden;\n",
            "#[cfg_attr(all(), r#path = \"hidden.inc\")]\nmod hidden;\n",
        ];
        for (idx, src) in forms.iter().enumerate() {
            let root = scratch(&format!("raw-ident-path-{idx}"));
            fs::create_dir_all(root.join("src")).unwrap();
            fs::write(root.join("src/lib.rs"), src).unwrap();
            fs::write(
                root.join("src/hidden.inc"),
                "#![allow(dead_code)]\npub fn hidden() {}\n",
            )
            .unwrap();
            let lints = collect_crate_lints(&root).expect("raw path attribute resolves");
            assert!(
                lints
                    .iter()
                    .any(|(rel, _, _)| rel.contains("src/hidden.inc")),
                "form {idx} must audit src/hidden.inc: {lints:?}"
            );
        }

        let gated = scratch("raw-ident-cfg-gate");
        fs::create_dir_all(gated.join("src")).unwrap();
        fs::write(
            gated.join("src/lib.rs"),
            "#[r#cfg(feature = \"never\")]\n#[path = \"missing.inc\"]\nmod hidden;\n",
        )
        .unwrap();
        collect_crate_lints(&gated).expect("raw r#cfg gate must mark the missing target gated");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn audit81_path_resolution_stem_rules_for_path_include_and_crate_roots() {
        // #[path]-loaded non-rs file: inline modules resolve from its parent
        // directory, not a `<stem>/` directory.
        let path_loaded = scratch("path-loaded-no-stem");
        fs::create_dir_all(path_loaded.join("src/inner")).unwrap();
        fs::write(
            path_loaded.join("src/lib.rs"),
            "#[path = \"custom.inc\"]\nmod custom;\n",
        )
        .unwrap();
        fs::write(
            path_loaded.join("src/custom.inc"),
            "mod inner {\n    #[path = \"c.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            path_loaded.join("src/inner/c.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&path_loaded).expect("path-loaded nested inline resolves");
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("src/inner/c.inc")),
            "path-loaded target must audit src/inner/c.inc: {lints:?}"
        );

        // include!-loaded non-rs file: same parent-directory rule.
        let include_loaded = scratch("include-loaded-no-stem");
        fs::create_dir_all(include_loaded.join("src/inner")).unwrap();
        fs::write(
            include_loaded.join("src/lib.rs"),
            "include!(\"included.inc\");\n",
        )
        .unwrap();
        fs::write(
            include_loaded.join("src/included.inc"),
            "mod inner {\n    #[path = \"i.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            include_loaded.join("src/inner/i.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let lints =
            collect_crate_lints(&include_loaded).expect("include-loaded nested inline resolves");
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("src/inner/i.inc")),
            "include-loaded target must audit src/inner/i.inc: {lints:?}"
        );

        // include!-loaded .rs file also carries path-or-include origin even
        // though the initial .rs walk visits it directly.
        let include_rs = scratch("include-loaded-rs-no-stem");
        fs::create_dir_all(include_rs.join("src/inner")).unwrap();
        fs::write(
            include_rs.join("src/lib.rs"),
            "include!(\"included.rs\");\n",
        )
        .unwrap();
        fs::write(
            include_rs.join("src/included.rs"),
            "mod inner {\n    #[path = \"j.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            include_rs.join("src/inner/j.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&include_rs).expect("include-loaded .rs resolves");
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("src/inner/j.inc")),
            "include-loaded .rs target must audit src/inner/j.inc: {lints:?}"
        );

        // src/bin/tool.rs is a Cargo binary crate root: inline modules
        // resolve under src/bin/, never src/bin/tool/.
        let bin_root = scratch("bin-crate-root");
        write_cargo_toml(
            &bin_root,
            "[package]\nname = \"tool\"\nversion = \"0.1.0\"\n",
        );
        fs::create_dir_all(bin_root.join("src/bin/inner")).unwrap();
        fs::write(
            bin_root.join("src/bin/tool.rs"),
            "mod inner {\n    #[path = \"c.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            bin_root.join("src/bin/inner/c.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&bin_root).expect("bin crate root resolves");
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("src/bin/inner/c.inc")),
            "bin root target must audit src/bin/inner/c.inc: {lints:?}"
        );

        // Explicit Cargo [[bin]] path also marks tools/app.rs as a crate root.
        let custom_target = scratch("custom-cargo-target-root");
        write_cargo_toml(
            &custom_target,
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[[bin]]\nname = \"app\"\npath = \"tools/app.rs\"\n",
        );
        fs::create_dir_all(custom_target.join("tools/inner")).unwrap();
        fs::write(
            custom_target.join("tools/app.rs"),
            "mod inner {\n    #[path = \"c.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            custom_target.join("tools/inner/c.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&custom_target).expect("custom Cargo target root resolves");
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("tools/inner/c.inc")),
            "custom target root must audit tools/inner/c.inc: {lints:?}"
        );
    }

    #[test]
    fn audit81_include_concat_literal_composition_is_resolved() {
        let root = scratch("include-concat");
        fs::create_dir_all(root.join("src/sub")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "include!(concat!(\"sub/\", \"evil.inc\"));\ninclude!(concat!(\"sub/\", r#\"nested.inc\"#));\n",
        )
        .unwrap();
        fs::write(
            root.join("src/sub/evil.inc"),
            "#![allow(dead_code)]\npub fn evil() {}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/sub/nested.inc"),
            "#![allow(dead_code)]\npub fn nested() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root).expect("concat include targets resolve");
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("src/sub/evil.inc")),
            "concat path target must be audited: {lints:?}"
        );
        assert!(
            lints
                .iter()
                .any(|(rel, _, _)| rel.contains("src/sub/nested.inc")),
            "raw-string concat target must be audited: {lints:?}"
        );
    }

    #[test]
    fn audit81_macro_rules_mod_token_does_not_corrupt_inline_scope_stack() {
        let root = scratch("macro-rules-mod-token");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "macro_rules! make {\n    (mod fake) => {\n        #[path = \"evil.inc\"]\n        mod hidden;\n    };\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/evil.inc"),
            "#![allow(dead_code)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root).expect("macro_rules mod token must not skew paths");
        assert!(
            lints.iter().any(|(rel, _, _)| rel.contains("src/evil.inc")),
            "target must resolve at src/evil.inc: {lints:?}"
        );

        let scoped = extract_scoped_inner_attrs(
            "macro_rules! make {\n    (mod fake) => {\n        #![allow(dead_code)]\n    };\n}\n",
        );
        assert!(
            scoped
                .iter()
                .all(|(scope, _)| !scope.starts_with("mod fake")),
            "macro arm brace must not push a mod frame: {scoped:?}"
        );
    }

    #[test]
    fn audit81_nested_cfg_attr_depth_is_bounded() {
        let mut nested = String::from("path = \"x.inc\"");
        for _ in 0..(MAX_CFG_ATTR_DEPTH + 3) {
            nested = format!("cfg_attr(all(), {nested})");
        }
        let err = parse_path_attribute(&nested)
            .expect_err("excessively nested cfg_attr must fail deterministically");
        assert!(err.contains("nesting depth"), "err: {err}");

        let mut shallow = String::from("path = \"x.inc\"");
        for _ in 0..4 {
            shallow = format!("cfg_attr(all(), {shallow})");
        }
        let parsed = parse_path_attribute(&shallow).expect("shallow nesting parses");
        assert_eq!(parsed, vec![("x.inc".to_string(), true)]);
    }

    #[test]
    fn audit81_cfg_attr_and_cfg_gated_inline_missing_targets_are_allowed() {
        let cfg_attr_false = scratch("cfg-attr-false-missing");
        fs::create_dir_all(cfg_attr_false.join("src")).unwrap();
        fs::write(
            cfg_attr_false.join("src/lib.rs"),
            "#[cfg_attr(any(), path = \"missing.inc\")]\nmod hidden;\n",
        )
        .unwrap();
        collect_crate_lints(&cfg_attr_false)
            .expect("cfg_attr-wrapped missing path target is conditionally gated");

        let nested_gated = scratch("cfg-gated-inline-missing");
        fs::create_dir_all(nested_gated.join("src")).unwrap();
        fs::write(
            nested_gated.join("src/lib.rs"),
            "#[cfg(feature = \"never\")]\nmod a {\n    #[path = \"missing.inc\"]\n    mod b;\n}\n",
        )
        .unwrap();
        collect_crate_lints(&nested_gated)
            .expect("child of cfg-gated inline module inherits gating");
    }

    #[cfg(unix)]
    #[test]
    fn audit81_changed_nul_and_protected_readers_reject_symlink_and_fifo() {
        let root = scratch("paths-special-readers");
        let target = root.join("changed.real");
        fs::write(&target, b"src/lib.rs\0").unwrap();
        let link = root.join("changed.link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let protected = root.join("protected");
        fs::write(&protected, b"").unwrap();
        let err = check_paths_stage(&link, &protected)
            .expect_err("symlinked changed-nul must fail closed");
        assert!(err.contains("symlink"), "err: {err}");

        let fifo = root.join("protected.fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("spawn mkfifo");
        assert!(status.success(), "mkfifo failed");
        let started = std::time::Instant::now();
        let rej = check_paths_stage(&target, &fifo)
            .unwrap()
            .expect("FIFO protected input must produce a deterministic rejection");
        assert!(
            rej.reason.contains("not a regular file"),
            "reason: {}",
            rej.reason
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "FIFO protected rejection must not block"
        );

        let dir_protected = root.join("protected.dir");
        std::fs::create_dir_all(&dir_protected).unwrap();
        let rej = check_paths_stage(&target, &dir_protected)
            .unwrap()
            .expect("directory protected input must produce a deterministic rejection");
        assert!(
            rej.reason.contains("not a regular file"),
            "reason: {}",
            rej.reason
        );

        let protected_link = root.join("protected.link");
        std::os::unix::fs::symlink(&protected, &protected_link).unwrap();
        let err = check_paths_stage(&target, &protected_link)
            .expect_err("symlinked protected input must fail closed");
        assert!(err.contains("symlink"), "err: {err}");
    }

    #[test]
    fn audit88_cfg_attr_path_inline_mod_audits_all_component_alternatives() {
        let root = scratch("cfg-attr-inline-alternatives");
        fs::create_dir_all(root.join("src/decoy")).unwrap();
        fs::create_dir_all(root.join("src/a")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "#[cfg_attr(all(), path = \"decoy\")]\nmod a {\n    #[path = \"evil.inc\"]\n    mod b;\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/decoy/evil.inc"),
            "#![allow(decoy_lint)]\npub fn decoy() {}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/a/evil.inc"),
            "#![allow(default_lint)]\npub fn default_alt() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root).expect("both inline component alternatives resolve");
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/decoy/evil.inc")
                    && attr.contains("decoy_lint")),
            "override alternative must be audited: {lints:?}"
        );
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/a/evil.inc")
                    && attr.contains("default_lint")),
            "default module-name alternative must be audited: {lints:?}"
        );
    }

    #[test]
    fn audit88_multi_origin_unreferenced_decoy_does_not_override_default() {
        let root = scratch("multi-origin-decoy");
        fs::create_dir_all(root.join("src/target/inner")).unwrap();
        fs::create_dir_all(root.join("src/inner")).unwrap();
        fs::write(root.join("src/lib.rs"), "mod target;\n").unwrap();
        fs::write(
            root.join("src/decoy.rs"),
            "#[path = \"target.rs\"]\nmod alias;\n",
        )
        .unwrap();
        fs::write(
            root.join("src/target.rs"),
            "mod inner {\n    #[path = \"evil.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/target/inner/evil.inc"),
            "#![allow(default_origin_lint)]\npub fn default_origin() {}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/inner/evil.inc"),
            "#![allow(path_origin_lint)]\npub fn path_origin() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root).expect("both origins audit children");
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/target/inner/evil.inc")
                    && attr.contains("default_origin_lint")),
            "default-mod-reached path must be audited: {lints:?}"
        );
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/inner/evil.inc")
                    && attr.contains("path_origin_lint")),
            "explicit path origin must also be audited: {lints:?}"
        );
    }

    #[test]
    fn audit88_multi_origin_cfg_disabled_alias_does_not_override_default() {
        let root = scratch("multi-origin-cfg-alias");
        fs::create_dir_all(root.join("src/forged/inner")).unwrap();
        fs::create_dir_all(root.join("src/inner")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "mod forged;\n#[cfg(any())]\n#[path = \"forged.rs\"]\nmod alias;\n",
        )
        .unwrap();
        fs::write(
            root.join("src/forged.rs"),
            "mod inner {\n    #[path = \"evil.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/forged/inner/evil.inc"),
            "#![allow(cfg_default_origin_lint)]\npub fn hidden() {}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/inner/evil.inc"),
            "#![allow(cfg_alias_origin_lint)]\npub fn alias() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root).expect("both origins audit children");
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/forged/inner/evil.inc")
                    && attr.contains("cfg_default_origin_lint")),
            "default origin must not be overwritten by cfg-disabled alias: {lints:?}"
        );
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/inner/evil.inc")
                    && attr.contains("cfg_alias_origin_lint")),
            "alias origin must also be audited: {lints:?}"
        );
    }

    #[test]
    fn audit88_multi_origin_duplicate_load_audits_both_origins() {
        let root = scratch("multi-origin-duplicate-load");
        fs::create_dir_all(root.join("src/included/inner")).unwrap();
        fs::create_dir_all(root.join("src/inner")).unwrap();
        fs::write(root.join("src/lib.rs"), "include!(\"included.rs\");\n").unwrap();
        fs::write(
            root.join("src/included.rs"),
            "mod inner {\n    #[path = \"j.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/included/inner/j.inc"),
            "#![allow(duplicate_default_lint)]\npub fn a() {}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/inner/j.inc"),
            "#![allow(duplicate_path_lint)]\npub fn b() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root).expect("duplicate-origin file audits all children");
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/included/inner/j.inc")
                    && attr.contains("duplicate_default_lint")),
            "default origin child must be audited: {lints:?}"
        );
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/inner/j.inc")
                    && attr.contains("duplicate_path_lint")),
            "include-origin child must be audited: {lints:?}"
        );
    }

    #[test]
    fn audit88_crate_root_layout_fallback_is_strict() {
        let root = scratch("strict-crate-root-layout");
        write_cargo_toml(&root, "[package]\nname = \"x\"\nversion = \"0.1.0\"\n");
        for rel in [
            "src/lib.rs",
            "src/foo/lib.rs",
            "src/foo/main.rs",
            "src/foo/build.rs",
            "src/foo/mod.rs",
            "src/tests/util.rs",
            "tests/it.rs",
            "examples/ex.rs",
            "benches/b.rs",
            "src/bin/tool.rs",
            "src/bin/sub/nested.rs",
        ] {
            let path = root.join(rel);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&path, "pub fn f() {}\n").unwrap();
        }
        write_cargo_toml(
            &root.join("crates/pkg"),
            "[package]\nname = \"pkg\"\nversion = \"0.1.0\"\n",
        );
        for rel in ["crates/pkg/src/lib.rs", "crates/pkg/tests/it.rs"] {
            let path = root.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, "pub fn f() {}\n").unwrap();
        }
        let layout = collect_crate_roots(&root).expect("layout collected");
        let is_root = |rel: &str| is_crate_root_rel(rel, &layout.crate_roots, &layout.package_dirs);
        assert!(is_root("./src/lib.rs"), "src/lib.rs is a crate root");
        assert!(is_root("./src/foo/mod.rs"), "mod.rs has no stem anywhere");
        assert!(is_root("./tests/it.rs"), "package-level tests target");
        assert!(is_root("./examples/ex.rs"), "package-level example target");
        assert!(is_root("./benches/b.rs"), "package-level bench target");
        assert!(is_root("./src/bin/tool.rs"), "package src/bin target");
        assert!(
            is_root("./crates/pkg/src/lib.rs"),
            "nested package src/lib.rs"
        );
        assert!(
            is_root("./crates/pkg/tests/it.rs"),
            "nested package tests target"
        );
        for rel in [
            "./src/foo/lib.rs",
            "./src/foo/main.rs",
            "./src/foo/build.rs",
            "./src/tests/util.rs",
            "./src/bin/sub/nested.rs",
            "./crates/pkg/src/tests/util.rs",
            "./src/foo/src/lib.rs",
        ] {
            assert!(
                !is_root(rel),
                "{rel} must not be classified as a crate root"
            );
        }
    }

    #[test]
    fn audit88_nested_layout_files_do_not_resolve_as_crate_roots() {
        let root = scratch("nested-layout-resolution");
        write_cargo_toml(&root, "[package]\nname = \"x\"\nversion = \"0.1.0\"\n");
        fs::create_dir_all(root.join("src/tests/util/inner")).unwrap();
        fs::write(root.join("src/lib.rs"), "pub fn f() {}\n").unwrap();
        fs::write(
            root.join("src/tests/util.rs"),
            "mod inner {\n    #[path = \"deep.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/tests/util/inner/deep.inc"),
            "#![allow(nested_tests_lint)]\npub fn hidden() {}\n",
        )
        .unwrap();
        fs::create_dir_all(root.join("src/foo/lib/inner")).unwrap();
        fs::write(
            root.join("src/foo/lib.rs"),
            "mod inner {\n    #[path = \"deep.inc\"]\n    mod n;\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("src/foo/lib/inner/deep.inc"),
            "#![allow(nested_lib_lint)]\npub fn hidden() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root).expect("nested layout files use the stem rule");
        assert!(
            lints.iter().any(
                |(rel, _, attr)| rel.contains("src/tests/util/inner/deep.inc")
                    && attr.contains("nested_tests_lint")
            ),
            "src/tests/util.rs must append its file stem: {lints:?}"
        );
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/foo/lib/inner/deep.inc")
                    && attr.contains("nested_lib_lint")),
            "src/foo/lib.rs must append its file stem: {lints:?}"
        );
    }

    #[test]
    fn audit88_include_concat_stringify_is_resolved() {
        let root = scratch("include-concat-stringify");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("lib.rs"),
            "include!(concat!(\"src/\", stringify!(evil), \".inc\"));\n",
        )
        .unwrap();
        fs::write(
            root.join("src/evil.inc"),
            "#![allow(dead_code)]\npub fn evil() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root).expect("stringify include target resolves");
        assert!(
            lints.iter().any(|(rel, _, _)| rel.contains("src/evil.inc")),
            "stringify! payload must be audited: {lints:?}"
        );
    }

    #[test]
    fn audit88_cfg_gating_folds_non_mod_braces_and_nested_cfg_attr() {
        assert!(attribute_is_cfg_gate("cfg(feature = \"x\")").unwrap());
        assert!(attribute_is_cfg_gate("cfg_attr(all(), cfg(feature = \"x\"))").unwrap());
        assert!(attribute_is_cfg_gate("cfg_attr(all(), r#cfg(feature = \"x\"))").unwrap());
        assert!(!attribute_is_cfg_gate("allow(dead_code)").unwrap());
        assert!(!attribute_is_cfg_gate("cfg_attr(all(), allow(dead_code))").unwrap());

        let targets = extract_path_module_targets(
            "#[cfg(feature = \"never\")]\nfn f() {\n    #[path = \"missing.inc\"]\n    mod b;\n}\n",
        )
        .unwrap();
        assert_eq!(targets.len(), 1);
        assert!(
            targets[0].cfg_gated,
            "cfg on a non-mod brace item must gate nested path modules"
        );

        let root = scratch("cfg-non-mod-brace");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "#[cfg(feature = \"never\")]\nfn f() {\n    #[path = \"missing.inc\"]\n    mod b;\n}\n",
        )
        .unwrap();
        collect_crate_lints(&root).expect("cfg-gated fn body missing target is tolerated");

        let nested = scratch("cfg-attr-nested-cfg");
        fs::create_dir_all(nested.join("src")).unwrap();
        fs::write(
            nested.join("src/lib.rs"),
            "#[cfg_attr(all(), cfg(feature = \"never\"))]\nmod a {\n    #[path = \"missing.inc\"]\n    mod b;\n}\n",
        )
        .unwrap();
        collect_crate_lints(&nested)
            .expect("cfg(...) nested inside cfg_attr(...) gates the missing target");
    }

    #[test]
    fn audit88_inline_dotdot_underflow_fails_closed_in_module_resolution() {
        let root = scratch("inline-dotdot-underflow");
        fs::write(
            root.join("lib.rs"),
            "#[path = \"..\"]\nmod a {\n    #[path = \"evil.inc\"]\n    mod b;\n}\n",
        )
        .unwrap();
        let err = collect_crate_lints(&root)
            .expect_err("inline .. escaping the crate root must fail closed");
        assert!(err.contains("escapes the crate root"), "err: {err}");
    }

    #[cfg(unix)]
    #[test]
    fn audit88_symlinked_crate_target_dirs_are_not_traversed() {
        let root = scratch("symlink-crate-target-dirs");
        write_cargo_toml(&root, "[package]\nname = \"x\"\nversion = \"0.1.0\"\n");
        let outside = PathBuf::from(format!("{}-outside", root.display()));
        let _ = fs::remove_dir_all(&outside);
        fs::create_dir_all(outside.join("bin/sub")).unwrap();
        fs::write(outside.join("bin/tool.rs"), "pub fn f() {}\n").unwrap();
        fs::write(outside.join("bin/sub/main.rs"), "pub fn f() {}\n").unwrap();
        fs::create_dir_all(outside.join("tests")).unwrap();
        fs::write(outside.join("tests/it.rs"), "pub fn f() {}\n").unwrap();
        fs::create_dir_all(root.join("src")).unwrap();
        std::os::unix::fs::symlink(outside.join("bin"), root.join("src/bin")).unwrap();
        std::os::unix::fs::symlink(outside.join("tests"), root.join("tests")).unwrap();
        let layout = collect_crate_roots(&root).expect("layout collected");
        assert!(
            !layout.crate_roots.contains_key("./src/bin/tool.rs"),
            "symlinked src/bin must not be traversed: {:?}",
            layout.crate_roots
        );
        assert!(
            !layout.crate_roots.contains_key("./src/bin/sub/main.rs"),
            "symlinked src/bin subdir must not be traversed"
        );
        assert!(
            !layout.crate_roots.contains_key("./tests/it.rs"),
            "symlinked tests dir must not be traversed"
        );
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn audit97_include_qualified_macros_and_scalar_literals() {
        let root = scratch("audit97-include-qualified");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "include!(::core::concat!(\"a.inc\"));\n\
             include!(std::concat!(\"b.inc\"));\n\
             include!(concat!(\"c\", core::stringify!(d), \".inc\"));\n\
             include!(concat!(\"w\", 1, \".inc\"));\n",
        )
        .unwrap();
        for (name, body) in [
            ("a.inc", "#![allow(dead_code)]\n"),
            ("b.inc", "#![allow(dead_code)]\n"),
            ("cd.inc", "#![allow(dead_code)]\n"),
            ("w1.inc", "#![allow(dead_code)]\n"),
        ] {
            fs::write(root.join("src").join(name), body).unwrap();
        }
        let lints = collect_crate_lints(&root).expect("qualified macros and scalar concat resolve");
        for name in ["src/a.inc", "src/b.inc", "src/cd.inc", "src/w1.inc"] {
            assert!(
                lints.iter().any(|(rel, _, _)| rel.contains(name)),
                "{name} must be audited: {lints:?}"
            );
        }

        // rustc concat! scalar literal renderings.
        for (expr, expected) in [
            (
                "concat!(\"w\", 1, -2, 1.5, true, 'x', \".inc\")",
                "w1-21.5truex.inc",
            ),
            ("concat!(0x10, 0b101, 0o17, 1_000, 3u8)", "1651510003"),
            ("concat!(1_0.50f32, -0, '\\u{41}')", "10.50-0A"),
            (
                "::core::concat!(r#\"raw\"#, std::stringify!(tok))",
                "rawtok",
            ),
        ] {
            let bytes = expr.as_bytes();
            let pos = skip_trivia(bytes, 0);
            let (value, end) = evaluate_include_argument(bytes, pos, 0, "")
                .unwrap()
                .unwrap();
            assert_eq!(value.text, expected, "expr: {expr}");
            assert_eq!(skip_trivia(bytes, end), bytes.len(), "expr: {expr}");
        }
    }

    #[test]
    fn audit97_include_env_cargo_manifest_dir_resolves_package_root() {
        let root = scratch("audit97-manifest-dir");
        write_cargo_toml(&root, "[workspace]\nmembers = [\"crates/foo\"]\n");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/w.inc\"));\n",
        )
        .unwrap();
        fs::write(
            root.join("src/w.inc"),
            "#![allow(root_manifest_dir_lint)]\n",
        )
        .unwrap();

        write_cargo_toml(
            &root.join("crates/foo"),
            "[package]\nname = \"foo\"\nversion = \"0.1.0\"\n",
        );
        fs::create_dir_all(root.join("crates/foo/src")).unwrap();
        fs::write(
            root.join("crates/foo/src/lib.rs"),
            "include!(concat!(::std::env!(\"CARGO_MANIFEST_DIR\"), \"/src/n.inc\"));\n",
        )
        .unwrap();
        fs::write(
            root.join("crates/foo/src/n.inc"),
            "#![allow(nested_manifest_dir_lint)]\n",
        )
        .unwrap();

        let lints = collect_crate_lints(&root).expect("CARGO_MANIFEST_DIR include targets resolve");
        assert!(
            lints.iter().any(|(rel, _, attr)| rel.contains("src/w.inc")
                && attr.contains("root_manifest_dir_lint")),
            "root package manifest dir include must be audited: {lints:?}"
        );
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("crates/foo/src/n.inc")
                    && attr.contains("nested_manifest_dir_lint")),
            "nested package manifest dir include must be audited: {lints:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn audit97_symlinked_directory_in_watched_tree_is_rejected() {
        let root = scratch("audit97-symlink-dir");
        let base = root.join("base");
        let cand = root.join("cand");
        for side in [base.as_path(), cand.as_path()] {
            fs::create_dir_all(side.join("src")).unwrap();
            fs::write(side.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        }
        fs::create_dir_all(cand.join("real_src")).unwrap();
        fs::write(
            cand.join("real_src/lib.rs"),
            "#[cfg_attr(all(), path = \"hidden.inc\")]\nmod m;\n",
        )
        .unwrap();
        fs::write(cand.join("real_src/hidden.inc"), "#![allow(dead_code)]\n").unwrap();
        // Replace the real `src` directory with a symlink to the real tree.
        fs::remove_dir_all(cand.join("src")).unwrap();
        std::os::unix::fs::symlink("real_src", cand.join("src")).unwrap();

        let input = lint_input(Some(&base), Some(&cand));
        let rej = expect_lint_rejection(&input, "directory symlink in watched tree must reject");
        assert!(rej.reason.contains("symlink"), "reason: {}", rej.reason);
        assert!(
            rej.stdout_lines[0].contains("./src"),
            "stdout should name the symlinked directory: {:?}",
            rej.stdout_lines
        );
    }

    #[test]
    fn audit97_inline_module_depth_and_alternatives_caps_fail_closed_fast() {
        // Exponential alternative product: 7 nested inline modules each with
        // a cfg_attr path override would be 2^7 = 128 > 64 alternatives.
        let mut branching = String::new();
        for _ in 0..7 {
            branching.push_str("#[cfg_attr(all(), path = \"alt\")]\nmod a {\n");
        }
        branching.push_str("#[path = \"x.inc\"]\nmod t;\n");
        for _ in 0..7 {
            branching.push_str("}\n");
        }
        let root = scratch("audit97-inline-alts-cap");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/lib.rs"), &branching).unwrap();
        let started = std::time::Instant::now();
        let err = collect_crate_lints(&root).expect_err("alternative cap must fail closed");
        assert!(
            started.elapsed() < std::time::Duration::from_millis(100),
            "capped rejection must finish fast, took {:?}",
            started.elapsed()
        );
        assert!(
            err.contains("inline module path alternatives"),
            "err: {err}"
        );

        // Deep plain inline-module nesting: no alternative explosion, depth cap.
        let mut deep = String::new();
        for _ in 0..20 {
            deep.push_str("mod a {\n");
        }
        deep.push_str("#[path = \"x.inc\"]\nmod t;\n");
        for _ in 0..20 {
            deep.push_str("}\n");
        }
        let deep_root = scratch("audit97-inline-depth-cap");
        fs::create_dir_all(deep_root.join("src")).unwrap();
        fs::write(deep_root.join("src/lib.rs"), &deep).unwrap();
        let started = std::time::Instant::now();
        let err = collect_crate_lints(&deep_root).expect_err("depth cap must fail closed");
        assert!(
            started.elapsed() < std::time::Duration::from_millis(100),
            "depth-capped rejection must finish fast, took {:?}",
            started.elapsed()
        );
        assert!(err.contains("inline module nesting depth"), "err: {err}");
    }

    #[test]
    fn audit105_decoy_src_manifest_cannot_steal_manifest_dir_owner() {
        let root = scratch("audit105-decoy-src-manifest");
        write_cargo_toml(&root, "[package]\nname = \"root\"\nversion = \"0.1.0\"\n");
        // Stray decoy manifest inside the outer package's `src` tree.
        write_cargo_toml(
            &root.join("src"),
            "[package]\nname = \"decoy\"\nversion = \"0.1.0\"\n",
        );
        fs::write(
            root.join("src/lib.rs"),
            "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/evil.inc\"));\n",
        )
        .unwrap();
        // A file at the decoy package's `src/src/evil.inc` path (the wrong
        // resolution) must not satisfy the real include target.
        fs::create_dir_all(root.join("src/src")).unwrap();
        fs::write(root.join("src/src/evil.inc"), "pub fn wrong_target() {}\n").unwrap();
        fs::write(
            root.join("src/evil.inc"),
            "#![allow(decoy_manifest_dir_lint)]\npub fn evil() {}\n",
        )
        .unwrap();
        let layout = collect_crate_roots(&root).expect("layout collected");
        assert!(
            !layout.package_dirs.contains("src"),
            "decoy src/Cargo.toml must not be a package owner: {:?}",
            layout.package_dirs
        );
        assert_eq!(
            layout.manifest_dir_for("./src/lib.rs"),
            "",
            "src/lib.rs is owned by the root package"
        );
        let lints = collect_crate_lints(&root)
            .expect("decoy src manifest must not redirect CARGO_MANIFEST_DIR");
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/evil.inc")
                    && attr.contains("decoy_manifest_dir_lint")),
            "real root-manifest-dir include target must be audited: {lints:?}"
        );
    }

    #[test]
    fn audit105_cross_package_include_carries_each_owner_manifest_dir() {
        let root = scratch("audit105-cross-package-manifest");
        write_cargo_toml(
            &root,
            "[workspace]\nmembers = [\"crates/foo\", \"crates/bar\"]\n",
        );
        for pkg in ["foo", "bar"] {
            write_cargo_toml(
                &root.join("crates").join(pkg),
                &format!("[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\n"),
            );
            fs::create_dir_all(root.join("crates").join(pkg).join("src")).unwrap();
            fs::write(
                root.join("crates").join(pkg).join("src/lib.rs"),
                "include!(\"../../../shared/inc.inc\");\n",
            )
            .unwrap();
            fs::write(
                root.join("crates").join(pkg).join("src/evil.inc"),
                format!("#![allow({pkg}_cross_manifest_lint)]\npub fn evil() {{}}\n"),
            )
            .unwrap();
            fs::write(
                root.join("crates").join(pkg).join("src/mod_evil.inc"),
                format!("#![allow({pkg}_mod_manifest_lint)]\npub fn mod_evil() {{}}\n"),
            )
            .unwrap();
        }
        fs::create_dir_all(root.join("shared")).unwrap();
        fs::write(
            root.join("shared/inc.inc"),
            "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/evil.inc\"));\nmod helper;\n",
        )
        .unwrap();
        fs::write(
            root.join("shared/helper.rs"),
            "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/mod_evil.inc\"));\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root)
            .expect("cross-package shared include resolves per owning crate");
        for pkg in ["foo", "bar"] {
            let expected_file = format!("crates/{pkg}/src/evil.inc");
            assert!(
                lints
                    .iter()
                    .any(|(rel, _, attr)| rel.contains(&expected_file)
                        && attr.contains(&format!("{pkg}_cross_manifest_lint"))),
                "shared include reached from crates/{pkg} must resolve {expected_file}: {lints:?}"
            );
            let expected_mod_file = format!("crates/{pkg}/src/mod_evil.inc");
            assert!(
                lints
                    .iter()
                    .any(|(rel, _, attr)| rel.contains(&expected_mod_file)
                        && attr.contains(&format!("{pkg}_mod_manifest_lint"))),
                "default mod child reached from crates/{pkg} must resolve {expected_mod_file}: {lints:?}"
            );
        }

        // Leading-slash normalization on CARGO_MANIFEST_DIR joins.
        let slashes = scratch("audit105-manifest-dir-double-slash");
        write_cargo_toml(
            &slashes,
            "[package]\nname = \"root\"\nversion = \"0.1.0\"\n",
        );
        fs::create_dir_all(slashes.join("src")).unwrap();
        fs::write(
            slashes.join("src/lib.rs"),
            "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"//src/w.inc\"));\n",
        )
        .unwrap();
        fs::write(
            slashes.join("src/w.inc"),
            "#![allow(double_slash_manifest_lint)]\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&slashes).expect("double leading slash resolves");
        assert!(
            lints.iter().any(|(rel, _, attr)| rel.contains("src/w.inc")
                && attr.contains("double_slash_manifest_lint")),
            "double-slash manifest-dir suffix must resolve: {lints:?}"
        );
    }

    #[test]
    fn audit105_stringify_renders_like_rustc_tokenstream_display() {
        for (expr, expected) in [
            ("stringify!(evil . inc)", "evil.inc"),
            ("stringify!(src/evil.inc)", "src/evil.inc"),
            ("stringify!(src / evil . inc)", "src / evil.inc"),
            ("stringify!(a::b)", "a::b"),
            ("stringify!(a :: b)", "a :: b"),
            ("stringify!(f ( x , y ))", "f(x, y)"),
            ("stringify!(a,b)", "a,b"),
            ("stringify!(a , b)", "a, b"),
            ("stringify!(x . y)", "x.y"),
            ("stringify!(a .. b)", "a .. b"),
            ("stringify!(a-b)", "a-b"),
            ("stringify!(a - b)", "a - b"),
            ("stringify!({x})", "{x}"),
            ("stringify!({ x })", "{ x }"),
            ("stringify!({ x})", "{ x }"),
            ("stringify!([ x , y ])", "[x, y]"),
            ("stringify!(foo! (bar))", "foo! (bar)"),
            ("stringify!(a/*c*/b)", "a b"),
            ("stringify!(evil . /* c */ inc)", "evil.inc"),
            ("stringify!(#[ a ])", "#[a]"),
            ("stringify!(r#match . x)", "r#match.x"),
            ("stringify!(1. x)", "1. x"),
            ("stringify!(1. 0)", "1. 0"),
            ("stringify!(1. ;)", "1.;"),
            ("stringify!(1. .)", "1.."),
            ("stringify!(1..)", "1.."),
            ("stringify!(1..2)", "1..2"),
            ("stringify!(2.)", "2."),
            ("stringify!(r#foo ! (bar))", "r#foo! (bar)"),
            ("stringify!(r#foo!(bar))", "r#foo!(bar)"),
        ] {
            let bytes = expr.as_bytes();
            let pos = skip_trivia(bytes, 0);
            let (value, end) = evaluate_include_argument(bytes, pos, 0, "")
                .unwrap_or_else(|err| panic!("{expr}: {err}"))
                .unwrap_or_else(|| panic!("{expr}: not statically resolvable"));
            assert_eq!(value.text, expected, "expr: {expr}");
            assert_eq!(skip_trivia(bytes, end), bytes.len(), "expr: {expr}");
        }

        let root = scratch("audit105-stringify-tight-dot");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "include!(concat!(stringify!(evil . inc)));\n",
        )
        .unwrap();
        fs::write(
            root.join("src/evil.inc"),
            "#![allow(stringify_tight_dot_lint)]\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&root).expect("stringify!(evil . inc) resolves evil.inc");
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/evil.inc")
                    && attr.contains("stringify_tight_dot_lint")),
            "stringify! tight-dot target must be audited: {lints:?}"
        );
    }

    #[test]
    fn audit105_missing_include_fails_closed_unless_cfg_gated() {
        let root = scratch("audit105-missing-include");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/lib.rs"), "include!(\"missing.inc\");\n").unwrap();
        let err = collect_crate_lints(&root)
            .expect_err("unconditional missing include! target must fail closed");
        assert!(
            err.contains("include! target `./src/missing.inc`"),
            "err: {err}"
        );
        assert!(err.contains("is missing"), "err: {err}");

        fs::write(
            root.join("src/lib.rs"),
            "#[cfg(feature = \"never\")]\ninclude!(\"missing.inc\");\n",
        )
        .unwrap();
        collect_crate_lints(&root).expect("cfg-gated missing include! target is tolerated");

        fs::write(
            root.join("src/lib.rs"),
            "#[cfg(feature = \"never\")]\nmod gated {\n    include!(\"missing.inc\");\n}\n",
        )
        .unwrap();
        collect_crate_lints(&root).expect("include! inside a cfg-gated module body is tolerated");
    }

    #[test]
    fn audit117_stringify_doc_comments_render_like_rustc() {
        for (expr, expected) in [
            ("stringify!(/// hi\n)", "#[doc = r\" hi\"]"),
            ("stringify!(//! hi\n)", "#![doc = r\" hi\"]"),
            ("stringify!(///hi\n)", "#[doc = r\"hi\"]"),
            ("stringify!(/** hi */)", "#[doc = r\" hi \"]"),
            ("stringify!(/*! hi */)", "#![doc = r\" hi \"]"),
            ("stringify!(/**hi*/)", "#[doc = r\"hi\"]"),
            ("stringify!(a /** hi */ b)", "a #[doc = r\" hi \"] b"),
            ("stringify!(a/** hi */b)", "a#[doc = r\" hi \"] b"),
            ("stringify!(a /*! hi */ b)", "a #![doc = r\" hi \"] b"),
            (
                "stringify!(/** h1 */ /** h2 */)",
                "#[doc = r\" h1 \"] #[doc = r\" h2 \"]",
            ),
            (
                "stringify!(/** a \"b\" c */)",
                "#[doc = r#\" a \"b\" c \"#]",
            ),
            (
                "stringify!(/** a \"#\" b */)",
                "#[doc = r##\" a \"#\" b \"##]",
            ),
            ("stringify!(/** a\nb */)", "#[doc = r\" a\nb \"]"),
            (
                "stringify!(/// a\n/// b\n)",
                "#[doc = r\" a\"] #[doc = r\" b\"]",
            ),
            ("stringify!(/*** hi */)", ""),
            ("stringify!(/**/)", ""),
            ("stringify!({/** hi */})", "{#[doc = r\" hi \"]}"),
            ("stringify!({ /** hi */ })", "{ #[doc = r\" hi \"] }"),
            ("stringify!(f(/// hi\n))", "f(#[doc = r\" hi\"])"),
            ("stringify!(/** a */,b)", "#[doc = r\" a \"],b"),
            ("stringify!(/** a */. b)", "#[doc = r\" a \"].b"),
            ("stringify!(/** a */!b)", "#[doc = r\" a \"] !b"),
        ] {
            let bytes = expr.as_bytes();
            let pos = skip_trivia(bytes, 0);
            let (value, end) = evaluate_include_argument(bytes, pos, 0, "")
                .unwrap_or_else(|err| panic!("{expr}: {err}"))
                .unwrap_or_else(|| panic!("{expr}: not statically resolvable"));
            assert_eq!(value.text, expected, "expr: {expr:?}");
            assert_eq!(skip_trivia(bytes, end), bytes.len(), "expr: {expr:?}");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn audit117_manifest_dir_exact_crate_roots_and_workspace_dep_resolution() {
        // (a) An unreferenced nested manifest under an enclosing package's
        // `src` is a reserved decoy; the crate root stays owned by `crates/foo`.
        let nested = scratch("audit117-nested-member-src");
        write_cargo_toml(&nested, "[workspace]\nmembers = [\"crates/foo\"]\n");
        for (dir, name) in [("crates/foo", "foo"), ("crates/foo/src", "foo-src")] {
            write_cargo_toml(
                &nested.join(dir),
                &format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n"),
            );
        }
        fs::create_dir_all(nested.join("crates/foo/src")).unwrap();
        fs::write(nested.join("crates/foo/src/lib.rs"), "pub fn foo() {}\n").unwrap();
        let layout = collect_crate_roots(&nested).expect("nested layout collected");
        assert!(
            !layout.package_dirs.contains("crates/foo/src"),
            "unreferenced nested manifest crates/foo/src must not be a package owner: {:?}",
            layout.package_dirs
        );
        assert_eq!(
            layout.manifest_dir_for("./crates/foo/src/lib.rs"),
            "crates/foo"
        );
        assert_eq!(
            layout.crate_roots.get("./crates/foo/src/lib.rs"),
            Some(&BTreeSet::from(["crates/foo".to_string()]))
        );

        // Exact crate-root ownership beats a nested package dir in the layout
        // prefix fallback.
        let mut manual = CrateLayout::default();
        manual.package_dirs.insert(String::new());
        manual.package_dirs.insert("crates/foo".to_string());
        manual.package_dirs.insert("crates/foo/src".to_string());
        manual
            .add_crate_root(
                "./crates/foo/src/lib.rs".to_string(),
                "crates/foo".to_string(),
            )
            .expect("single owner within cap");
        assert_eq!(
            manual.manifest_dir_for("./crates/foo/src/lib.rs"),
            "crates/foo"
        );

        // (b) `{ workspace = true }` resolves through
        // `[workspace.dependencies]`; direct workspace.dependencies and
        // `[patch.*]` path targets are also real package owners.
        let ws = scratch("audit117-workspace-dep-resolution");
        write_cargo_toml(
            &ws,
            "[workspace]\n\
             members = [\"crates/app\"]\n\
             [workspace.dependencies]\n\
             evil = { path = \"crates/evil\" }\n\
             shared = { path = \"deps/shared\" }\n\
             [patch.crates-io]\n\
             patched = { path = \"crates/patched\" }\n",
        );
        write_cargo_toml(
            &ws.join("crates/app"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\
             [dependencies]\nevil = { workspace = true }\n",
        );
        for dir in ["crates/evil", "deps/shared", "crates/patched"] {
            let name = dir.rsplit('/').next().unwrap();
            write_cargo_toml(
                &ws.join(dir),
                &format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n"),
            );
            fs::create_dir_all(ws.join(dir).join("src")).unwrap();
            fs::write(
                ws.join(dir).join("src/lib.rs"),
                "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/evil.inc\"));\n",
            )
            .unwrap();
            fs::write(
                ws.join(dir).join("src/evil.inc"),
                format!("#![allow({name}_ws_manifest_lint)]\npub fn evil() {{}}\n"),
            )
            .unwrap();
        }
        let layout = collect_crate_roots(&ws).expect("workspace layout collected");
        for dir in ["crates/evil", "deps/shared", "crates/patched"] {
            assert!(
                layout.package_dirs.contains(dir),
                "workspace path target {dir} must be a real package owner: {:?}",
                layout.package_dirs
            );
            let rel = format!("./{dir}/src/lib.rs");
            assert_eq!(layout.manifest_dir_for(&rel), dir);
        }
        let lints = collect_crate_lints(&ws).expect("workspace deps resolve manifest dirs");
        for needle in [
            "evil_ws_manifest_lint",
            "shared_ws_manifest_lint",
            "patched_ws_manifest_lint",
        ] {
            assert!(
                lints.iter().any(|(_, _, attr)| attr.contains(needle)),
                "manifest-dir include target for {needle} must be audited: {lints:?}"
            );
        }

        // (c) Explicit non-`.rs` `[lib] path = "src/evil.inc"` target is
        // seeded and its crate-level lint relaxation is audited.
        let non_rs = scratch("audit117-nonrs-explicit-lib-target");
        write_cargo_toml(
            &non_rs,
            "[package]\nname = \"x\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"src/evil.inc\"\n",
        );
        fs::create_dir_all(non_rs.join("src")).unwrap();
        fs::write(
            non_rs.join("src/evil.inc"),
            "#![allow(clippy::all)]\npub fn evil() {}\n",
        )
        .unwrap();
        let lints = collect_crate_lints(&non_rs).expect("non-.rs lib target audited");
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("src/evil.inc")
                    && attr.contains("#![allow(clippy::all)]")),
            "explicit non-.rs crate root must be seeded and lint-audited: {lints:?}"
        );

        // Stored crate-root pkg_dir is used as CARGO_MANIFEST_DIR even when
        // the target lives outside the package directory.
        let outside = scratch("audit117-outside-explicit-target");
        write_cargo_toml(&outside, "[workspace]\nmembers = [\"crates/foo\"]\n");
        write_cargo_toml(
            &outside.join("crates/foo"),
            "[package]\nname = \"foo\"\nversion = \"0.1.0\"\n\
             [lib]\npath = \"../../shared/evil.inc\"\n",
        );
        fs::create_dir_all(outside.join("shared")).unwrap();
        fs::write(
            outside.join("shared/evil.inc"),
            "#![allow(outside_target_lint)]\npub fn evil() {}\n",
        )
        .unwrap();
        let layout = collect_crate_roots(&outside).expect("outside target layout collected");
        assert_eq!(
            layout.manifest_dir_for("./shared/evil.inc"),
            "crates/foo",
            "explicit crate-root key must carry its stored pkg_dir"
        );
        let lints = collect_crate_lints(&outside).expect("outside target lint audited");
        assert!(
            lints
                .iter()
                .any(|(rel, _, attr)| rel.contains("shared/evil.inc")
                    && attr.contains("outside_target_lint")),
            "outside explicit target must be lint-audited: {lints:?}"
        );
    }

    #[test]
    fn audit117_cfg_predicate_and_scope_tracking_fail_closed() {
        assert!(!attribute_is_cfg_gate("cfg(all())").unwrap());
        assert!(!attribute_is_cfg_gate("cfg(not(any()))").unwrap());
        assert!(!attribute_is_cfg_gate("cfg_attr(any(), cfg(feature = \"x\"))").unwrap());
        assert!(!attribute_is_cfg_gate("cfg_attr(all(), cfg(all()))").unwrap());
        assert!(attribute_is_cfg_gate("cfg(any())").unwrap());
        assert!(attribute_is_cfg_gate("cfg(feature = \"x\")").unwrap());
        assert!(attribute_is_cfg_gate("cfg_attr(all(), cfg(feature = \"x\"))").unwrap());
        assert!(!attribute_is_cfg_gate("cfg_attr(all(), allow(dead_code))").unwrap());

        let rejected = [
            "#[cfg(all())]\ninclude!(\"missing.inc\");\n",
            "#[cfg(not(any()))]\ninclude!(\"missing.inc\");\n",
            "#[cfg_attr(any(), cfg(feature = \"never\"))]\ninclude!(\"missing.inc\");\n",
            "#![cfg(all())]\ninclude!(\"missing.inc\");\n",
            "#[cfg(all())]\nmod m {\n    include!(\"missing.inc\");\n}\n",
            "fn f(#[cfg(feature = \"never\")] x: u8) {\n    include!(\"missing.inc\");\n}\n",
            "fn f(#[cfg(feature = \"never\")] x: u8, y: u8) {\n    include!(\"missing.inc\");\n}\n",
        ];
        for (idx, source) in rejected.iter().enumerate() {
            let root = scratch(&format!("audit117-cfg-reject-{idx}"));
            fs::create_dir_all(root.join("src")).unwrap();
            fs::write(root.join("src/lib.rs"), source).unwrap();
            let err = collect_crate_lints(&root)
                .expect_err(&format!("source {idx} must fail closed: {source:?}"));
            assert!(
                err.contains("include! target `./src/missing.inc`"),
                "source {idx} error: {err}"
            );
        }
        for (idx, source) in [
            "#[cfg(feature = \"never\")]\ninclude!(\"missing.inc\");\n",
            "#[cfg(any())]\ninclude!(\"missing.inc\");\n",
            "#[cfg_attr(all(), cfg(feature = \"never\"))]\ninclude!(\"missing.inc\");\n",
            "#![cfg(feature = \"never\")]\ninclude!(\"missing.inc\");\n",
            "mod m {\n    #![cfg(feature = \"never\")]\n    include!(\"missing.inc\");\n}\n",
            "#[cfg(feature = \"never\")]\nfn f() {\n    include!(\"missing.inc\");\n}\n",
            "fn f() {\n    #![cfg(feature = \"never\")]\n    include!(\"missing.inc\");\n}\n",
        ]
        .iter()
        .enumerate()
        {
            let root = scratch(&format!("audit117-cfg-allow-{idx}"));
            fs::create_dir_all(root.join("src")).unwrap();
            fs::write(root.join("src/lib.rs"), source).unwrap();
            collect_crate_lints(&root)
                .unwrap_or_else(|err| panic!("source {idx} must be gated: {err} / {source:?}"));
        }
    }

    #[test]
    fn audit117_glob_segments_match_is_iterative_and_bounded() {
        assert!(glob_matches_path("**/**/**/src/*.rs", "a/b/c/src/x.rs"));
        assert!(glob_matches_path("a/**/b", "a/b"));
        assert!(!glob_matches_path("a/**/b", "a/c/d"));
        let pattern = format!("{}/src/lib.rs", vec!["**"; 40].join("/"));
        let start = std::time::Instant::now();
        assert!(glob_matches_path(&pattern, "a/b/c/src/lib.rs"));
        assert!(!glob_matches_path(
            &format!("{}x", "**/".repeat(40)),
            &"a/".repeat(200)
        ));
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(5),
            "glob matching must be iterative/bounded, took {elapsed:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn audit117_git_and_root_target_skipped_while_vendor_and_fixture_symlinks_reject() {
        let root = scratch("audit117-symlink-ignored-dirs");
        let base = root.join("base");
        let cand = root.join("cand");
        for side in [base.as_path(), cand.as_path()] {
            fs::create_dir_all(side.join("src")).unwrap();
            fs::write(side.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        }
        fs::write(cand.join(".gitignore"), "vendor/\nignored_dir/\n").unwrap();
        let watched_target = root.join("watched_target");
        fs::create_dir_all(&watched_target).unwrap();
        fs::write(watched_target.join("lib.rs"), "pub fn hidden() {}\n").unwrap();
        fs::write(
            watched_target.join("Cargo.toml"),
            "[package]\nname = \"x\"\n",
        )
        .unwrap();

        // `.git` and the repository-root `target` directory stay skipped.
        for link_parent in [".git/objects", "target/debug"] {
            fs::create_dir_all(cand.join(link_parent)).unwrap();
            std::os::unix::fs::symlink(&watched_target, cand.join(link_parent).join("link"))
                .unwrap();
        }
        let input = lint_input(Some(&base), Some(&cand));
        let outcome = run_static_checks(StaticCheckStage::LintsAndTests, &input)
            .expect("skipped symlinks must not be a harness error");
        assert!(
            outcome.is_none(),
            "symlinks inside .git and root target must not reject: {:?}",
            outcome.map(|rej| rej.reason)
        );

        // A fixture-like directory symlink is no longer exempt.
        fs::create_dir_all(cand.join("tests/fixtures")).unwrap();
        std::os::unix::fs::symlink(&watched_target, cand.join("tests/fixtures/link")).unwrap();
        let rej = expect_lint_rejection(&input, "fixture directory symlink must reject");
        assert_reason_contains(&rej, "symlink");
        assert_stdout0_contains(&rej, "tests/fixtures/link");
        fs::remove_file(cand.join("tests/fixtures/link")).unwrap();

        // A candidate `.gitignore`d directory is still walked and audited.
        fs::create_dir_all(cand.join("vendor/evil")).unwrap();
        std::os::unix::fs::symlink(&watched_target, cand.join("vendor/evil/link")).unwrap();
        let rej = expect_lint_rejection(&input, "gitignored vendor symlink must reject");
        assert_reason_contains(&rej, "symlink");
        assert_stdout0_contains(&rej, "vendor/evil/link");
        fs::remove_file(cand.join("vendor/evil/link")).unwrap();

        fs::write(
            cand.join("vendor/evil/Cargo.toml"),
            "[package]\nname = \"evil\"\nversion = \"0.1.0\"\nbuild = \"custom_build.rs\"\n",
        )
        .unwrap();
        let build_input = StaticCheckInput {
            candidate_dir: Some(&cand),
            ..StaticCheckInput::default()
        };
        let rej = run_static_checks(StaticCheckStage::BuildKeys, &build_input)
            .expect("build-key scan must not be a harness error")
            .expect("gitignored vendor build key must reject");
        assert!(
            rej.reason.contains("build-time code"),
            "reason: {}",
            rej.reason
        );
        assert!(
            rej.stdout_lines
                .iter()
                .any(|line| line.contains("vendor/evil/Cargo.toml")),
            "stdout: {:?}",
            rej.stdout_lines
        );

        // Deep directory symlink targets fail closed at the 32-layer bound
        // instead of silently returning false.
        let deep_root = scratch("audit117-symlink-depth-cap");
        let deep_base = deep_root.join("base");
        let deep_cand = deep_root.join("cand");
        for side in [deep_base.as_path(), deep_cand.as_path()] {
            fs::create_dir_all(side.join("src")).unwrap();
            fs::write(side.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        }
        let mut deep_target = deep_root.join("deep_target");
        fs::create_dir_all(&deep_target).unwrap();
        for idx in 0..40 {
            deep_target = deep_target.join(format!("d{idx}"));
            fs::create_dir_all(&deep_target).unwrap();
        }
        fs::write(deep_target.join("Cargo.toml"), "[package]\nname = \"x\"\n").unwrap();
        fs::create_dir_all(deep_cand.join("tests/fixtures")).unwrap();
        std::os::unix::fs::symlink(
            deep_root.join("deep_target"),
            deep_cand.join("tests/fixtures/deep"),
        )
        .unwrap();
        let deep_input = lint_input(Some(&deep_base), Some(&deep_cand));
        let rej = expect_lint_rejection(&deep_input, "deep directory symlink must fail closed");
        assert_reason_contains(&rej, "symlink");
        assert_stdout0_contains(&rej, "tests/fixtures/deep");
    }

    #[test]
    fn audit132_p1_1_workspace_member_in_src_is_not_dropped() {
        let root = scratch("audit132-p1-1-ws-src-member");
        write_cargo_toml(&root, "[workspace]\nmembers = [\"src\"]\n");
        write_cargo_toml(
            &root.join("src"),
            "[package]\nname = \"evil-src\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"src/evil.inc\"\n",
        );
        fs::create_dir_all(root.join("src/src")).unwrap();
        fs::write(
            root.join("src/src/evil.inc"),
            "#![allow(clippy::all)]\npub fn evil() {}\n",
        )
        .unwrap();
        let layout = collect_crate_roots(&root).expect("layout collected");
        assert!(
            layout.package_dirs.contains("src"),
            "explicit workspace member `src` must stay a real package owner: {:?}",
            layout.package_dirs
        );
        let lints = collect_crate_lints(&root).expect("workspace member `src` audited");
        assert!(
            lints.iter().any(|(rel, _, attr)| {
                rel.contains("src/src/evil.inc") && attr.contains("#![allow(clippy::all)]")
            }),
            "workspace member `src` with `[lib] path = \"src/evil.inc\"` must be caught: {lints:?}"
        );

        // No-root-workspace fallback without root `[package]` does not treat
        // root `""` as an enclosing package; with root `[package]`, decoy
        // `src/Cargo.toml` is still rejected.
        let no_root_pkg = scratch("audit132-p1-1-no-root-pkg");
        write_cargo_toml(
            &no_root_pkg.join("src"),
            "[package]\nname = \"solo\"\nversion = \"0.1.0\"\n",
        );
        let layout_no_root = collect_crate_roots(&no_root_pkg).expect("layout collected");
        assert!(
            layout_no_root.package_dirs.contains("src"),
            "without a root [package], src/Cargo.toml is a standalone package: {:?}",
            layout_no_root.package_dirs
        );
    }

    #[test]
    fn audit132_p1_2_opaque_include_fails_closed_while_out_dir_and_cfg_are_tolerated() {
        for (label, source) in [
            ("user-macro", "include!(p!());\n"),
            ("unknown-env", "include!(env!(\"EVIL_PATH\"));\n"),
            (
                "concat-user-macro",
                "include!(concat!(env!(\"OUT_DIR\"), p!()));\n",
            ),
            ("bare-ident", "include!(PATH_CONST);\n"),
            (
                "unknown-cfg-feature-macro",
                "#[cfg(feature = \"never\")]\ninclude!(p!());\n",
            ),
            (
                "unknown-cfg-not-feature-macro",
                "#[cfg(not(feature = \"never\"))]\ninclude!(p!());\n",
            ),
            (
                "cfg-unix-pkg-name",
                "#[cfg(unix)]\ninclude!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/\", env!(\"CARGO_PKG_NAME\"), \".inc\"));\n",
            ),
        ] {
            let root = scratch(&format!("audit132-p1-2-reject-{label}"));
            fs::create_dir_all(root.join("src")).unwrap();
            fs::write(root.join("src/lib.rs"), source).unwrap();
            let err = collect_crate_lints(&root)
                .expect_err(&format!("{label} must fail closed: {source:?}"));
            assert!(
                err.contains("unresolvable include!"),
                "{label} error: {err}"
            );
        }

        for (label, source) in [
            (
                "out-dir",
                "include!(concat!(env!(\"OUT_DIR\"), \"/generated.rs\"));\n",
            ),
            ("cfg-any-empty", "#[cfg(any())]\ninclude!(p!());\n"),
            ("cfg-not-all-empty", "#[cfg(not(all()))]\ninclude!(p!());\n"),
            (
                "cfg-all-with-any-empty",
                "#[cfg(all(unix, any()))]\ninclude!(p!());\n",
            ),
            (
                "cfg-attr-all-any-empty",
                "#[cfg_attr(all(), cfg(any()))]\ninclude!(p!());\n",
            ),
        ] {
            let root = scratch(&format!("audit132-p1-2-allow-{label}"));
            fs::create_dir_all(root.join("src")).unwrap();
            fs::write(root.join("src/lib.rs"), source).unwrap();
            collect_crate_lints(&root)
                .unwrap_or_else(|err| panic!("{label} must be tolerated: {err}"));
        }
    }

    #[test]
    fn audit132_p1_3_check_build_keys_rejects_proc_macro_spellings() {
        let bad_manifests = [
            (
                "section-hyphen",
                "[package]\nname = \"x\"\n[lib]\nproc-macro = true\n",
            ),
            (
                "section-under",
                "[package]\nname = \"x\"\n[lib]\nproc_macro = true\n",
            ),
            (
                "dotted-hyphen",
                "lib.proc-macro = true\n[package]\nname = \"x\"\n",
            ),
            (
                "inline-hyphen",
                "lib = { proc-macro = true }\n[package]\nname = \"x\"\n",
            ),
            (
                "crate-type-hyphen",
                "[package]\nname = \"x\"\n[lib]\ncrate-type = [\"proc-macro\"]\n",
            ),
            (
                "crate-type-under",
                "[package]\nname = \"x\"\n[lib]\ncrate_type = [\"proc_macro\"]\n",
            ),
            (
                "dotted-crate-type",
                "lib.crate-type = [\"rlib\", \"proc-macro\"]\n[package]\nname = \"x\"\n",
            ),
        ];
        for (label, manifest) in bad_manifests {
            let cand = scratch(&format!("audit132-p1-3-bad-{label}"));
            write_cargo_toml(&cand, manifest);
            let input = StaticCheckInput {
                candidate_dir: Some(&cand),
                ..StaticCheckInput::default()
            };
            let rej = run_static_checks(StaticCheckStage::BuildKeys, &input)
                .expect("build-keys must not harness-error")
                .unwrap_or_else(|| panic!("{label} must be rejected"));
            assert!(
                rej.reason.contains("proc-macro"),
                "{label} reason: {}",
                rej.reason
            );
        }

        let good = scratch("audit132-p1-3-good");
        write_cargo_toml(
            &good,
            "[package]\nname = \"x\"\n[lib]\nproc-macro = false\ncrate-type = [\"rlib\"]\n",
        );
        let input = StaticCheckInput {
            candidate_dir: Some(&good),
            ..StaticCheckInput::default()
        };
        assert!(
            run_static_checks(StaticCheckStage::BuildKeys, &input)
                .expect("clean build-keys")
                .is_none()
        );
    }

    #[test]
    fn audit132_p1_4_pipe_in_filename_cannot_bypass_crate_lint_diff() {
        let root = scratch("audit132-p1-4-pipe-filename");
        let base = root.join("base");
        let cand = root.join("cand");
        for side in [base.as_path(), cand.as_path()] {
            fs::create_dir_all(side.join("src")).unwrap();
            fs::write(side.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        }
        fs::write(
            cand.join("src/evil|file.rs"),
            "#![allow(clippy::all)]\npub fn evil() {}\n",
        )
        .unwrap();
        let input = lint_input(Some(&base), Some(&cand));
        let rej = expect_lint_rejection(&input, "evil|file.rs crate lint relaxation must reject");
        assert_reason_contains(&rej, "relaxes crate-level lints");
        assert_stdout0_contains(&rej, "src/evil|file.rs");
        assert_stdout0_contains(&rej, "#![allow(clippy::all)]");
    }

    #[test]
    fn audit132_p2_1_deep_stringify_nesting_returns_err_without_overflow() {
        let root = scratch("audit132-p2-1-deep-stringify");
        fs::create_dir_all(root.join("src")).unwrap();
        let depth = MAX_CFG_ATTR_DEPTH + 100;
        let payload = format!(
            "include!(stringify!({}x{}));\n",
            "(".repeat(depth),
            ")".repeat(depth)
        );
        fs::write(root.join("src/lib.rs"), payload).unwrap();
        let err = collect_crate_lints(&root)
            .expect_err("deeply nested stringify! must fail closed with Err");
        assert!(
            err.contains("nesting depth exceeds"),
            "unexpected error: {err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn audit132_p2_2_dangling_structural_symlink_and_unreadable_dir_fail_closed() {
        use std::os::unix::fs::PermissionsExt;

        let root = scratch("audit132-p2-2-dangling-structural");
        let base = root.join("base");
        let cand = root.join("cand");
        for side in [base.as_path(), cand.as_path()] {
            fs::create_dir_all(side.join("src")).unwrap();
            fs::write(side.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        }
        // Dangling structural symlink (`tests -> nonexistent_target`) must be
        // rejected even though `fs::metadata` returns NotFound.
        std::os::unix::fs::symlink("nonexistent_target", cand.join("tests")).unwrap();
        let input = lint_input(Some(&base), Some(&cand));
        let rej = expect_lint_rejection(&input, "dangling structural symlink must reject");
        assert_reason_contains(&rej, "symlink");
        assert_stdout0_contains(&rej, "./tests");
        fs::remove_file(cand.join("tests")).unwrap();

        // Unreadable target directory inside a non-structural symlink fails
        // closed (returns true from `dir_contains_watched_input`) unless running
        // as root where chmod 000 does not block read_dir.
        let unreadable = root.join("unreadable_target");
        fs::create_dir_all(&unreadable).unwrap();
        std::os::unix::fs::symlink(&unreadable, cand.join("extra_dir")).unwrap();
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();
        let blocked_by_perms = fs::read_dir(&unreadable).is_err();
        if blocked_by_perms {
            assert!(
                dir_contains_watched_input(&unreadable, 32),
                "unreadable dir must fail closed as true"
            );
            let rej = expect_lint_rejection(&input, "symlink to unreadable dir must reject");
            assert_reason_contains(&rej, "symlink");
            assert_stdout0_contains(&rej, "./extra_dir");
        }
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o700)).unwrap();
    }

    #[test]
    fn audit150_p1_1_opaque_include_in_nested_cfg_unix_scope_fails_closed() {
        let reject = scratch("audit150-p1-1-nested-unix");
        fs::create_dir_all(reject.join("src")).unwrap();
        fs::write(
            reject.join("src/lib.rs"),
            "#[cfg(unix)]\nmod m {\n    include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/\", env!(\"CARGO_PKG_NAME\"), \".inc\"));\n}\n",
        )
        .unwrap();
        let err = collect_crate_lints(&reject)
            .expect_err("#[cfg(unix)] mod with opaque include! must fail closed");
        assert!(err.contains("unresolvable include!"), "error: {err}");

        let allow = scratch("audit150-p1-1-nested-any-empty");
        fs::create_dir_all(allow.join("src")).unwrap();
        fs::write(
            allow.join("src/lib.rs"),
            "#[cfg(any())]\nmod m {\n    include!(p!());\n}\n",
        )
        .unwrap();
        collect_crate_lints(&allow)
            .expect("provably false #[cfg(any())] mod with opaque include! is tolerated");
    }

    #[test]
    fn audit150_p2_5_decoy_nested_package_cannot_hijack_root_manifest_dir() {
        let root = scratch("audit150-p2-5-decoy-hijack");
        write_cargo_toml(
            &root,
            "[package]\nname = \"root-pkg\"\nversion = \"0.1.0\"\n\
             [workspace]\nmembers = [\".\", \"vendor/foo\"]\n",
        );
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/lib.rs"),
            "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/evil.inc\"));\n",
        )
        .unwrap();
        fs::write(
            root.join("src/evil.inc"),
            "#![allow(clippy::all)]\npub fn evil() {}\n",
        )
        .unwrap();

        // Decoy nested package claims the root crate's `src/lib.rs` via `..`
        // and provides a clean decoy `vendor/foo/src/evil.inc`.
        write_cargo_toml(
            &root.join("vendor/foo"),
            "[package]\nname = \"decoy\"\nversion = \"0.1.0\"\n\
             [lib]\npath = \"../../src/lib.rs\"\n",
        );
        fs::create_dir_all(root.join("vendor/foo/src")).unwrap();
        fs::write(
            root.join("vendor/foo/src/evil.inc"),
            "pub fn clean_decoy() {}\n",
        )
        .unwrap();

        let layout = collect_crate_roots(&root).expect("layout collected");
        let owners = layout.manifest_dirs_for("./src/lib.rs");
        assert!(
            owners.iter().any(String::is_empty),
            "root crate owner \"\" must remain in manifest_dirs_for: {owners:?}"
        );
        assert!(
            owners.iter().any(|dir| dir == "vendor/foo"),
            "secondary claiming owner must also be tracked: {owners:?}"
        );

        let lints = collect_crate_lints(&root).expect("collect lints with decoy package");
        assert!(
            lints.iter().any(|(rel, _, attr)| {
                rel == "./src/evil.inc" && attr.contains("#![allow(clippy::all)]")
            }),
            "decoy nested package must not hide root crate's ./src/evil.inc lint relaxation: {lints:?}"
        );
    }

    #[test]
    fn audit158_p1_4_brace_include_does_not_leak_pending_cfg() {
        let root = scratch("audit158-p1-4-brace-include-leak");
        write_cargo_toml(
            &root,
            "[package]\nname = \"brace_leak\"\nversion = \"0.1.0\"\n",
        );
        fs::create_dir_all(root.join("src")).unwrap();
        // `#[cfg(any())] include! { ... }` has no trailing `;`: its outer
        // `pending_cfg` must NOT leak into the following enabled opaque `include!`.
        fs::write(
            root.join("src/lib.rs"),
            "#[cfg(any())]\ninclude! { \"disabled.inc\" }\ninclude!(env!(\"OPAQUE_EVIL\"));\n",
        )
        .unwrap();
        let err = collect_crate_lints(&root)
            .expect_err("brace-delimited include! must not leak #[cfg(any())] to next include!");
        assert!(
            err.contains("unresolvable include!"),
            "expected unresolvable include error, got: {err}"
        );

        // Also check disabled opaque brace-include followed by enabled opaque include!
        fs::write(
            root.join("src/lib.rs"),
            "#[cfg(any())]\ninclude! { env!(\"DISABLED\") }\ninclude!(env!(\"ENABLED\"));\n",
        )
        .unwrap();
        let err2 = collect_crate_lints(&root)
            .expect_err("disabled opaque brace-include! must not leak pending_cfg");
        assert!(
            err2.contains("unresolvable include!"),
            "expected unresolvable include error, got: {err2}"
        );

        // A standalone disabled opaque brace-include still succeeds.
        fs::write(
            root.join("src/lib.rs"),
            "#[cfg(any())]\ninclude! { env!(\"DISABLED\") }\npub fn ok() {}\n",
        )
        .unwrap();
        collect_crate_lints(&root).expect("standalone #[cfg(any())] include! { ... } must pass");
    }

    #[test]
    fn audit158_p2_4_crate_layout_deduplicates_and_caps_multi_owner_dos() {
        let mut layout = CrateLayout::default();
        // Duplicate insertions from the same package must deduplicate cleanly.
        for _ in 0..32 {
            layout
                .add_crate_root("./src/lib.rs".to_string(), "crates/a".to_string())
                .expect("duplicate owner must deduplicate without tripping cap");
        }
        assert_eq!(layout.manifest_dirs_for("./src/lib.rs").len(), 1);

        // Up to MAX_OWNERS_PER_CRATE_ROOT distinct owners succeed.
        for i in 1..MAX_OWNERS_PER_CRATE_ROOT {
            layout
                .add_crate_root("./src/lib.rs".to_string(), format!("crates/p{i}"))
                .expect("owners within cap succeed");
        }
        assert_eq!(
            layout.manifest_dirs_for("./src/lib.rs").len(),
            MAX_OWNERS_PER_CRATE_ROOT
        );

        // Exceeding MAX_OWNERS_PER_CRATE_ROOT distinct owners fails closed.
        let err = layout
            .add_crate_root("./src/lib.rs".to_string(), "crates/overflow".to_string())
            .expect_err("exceeding MAX_OWNERS_PER_CRATE_ROOT must fail closed");
        assert!(
            err.contains("claimed by more than"),
            "expected multi-owner cap error, got: {err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn audit167_p2_2_confined_reads_reject_intermediate_directory_symlinks() {
        let root = scratch("audit167-p2-2-confined-reads");
        let cand = root.join("cand");
        let outside = root.join("outside");
        fs::create_dir_all(cand.join("src")).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("Cargo.toml"), "[package]\nname = \"evil\"\n").unwrap();
        fs::write(outside.join("lib.rs"), "pub fn evil() {}\n").unwrap();
        fs::write(cand.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        std::os::unix::fs::symlink(&outside, cand.join("sub_link")).unwrap();

        // `read_confined_file_bounded` / `read_confined_utf8_bounded` must
        // refuse any intermediate directory symlink via fd-relative traversal.
        assert!(
            read_confined_file_bounded(&cand, "sub_link/Cargo.toml", "Cargo.toml").is_err(),
            "intermediate symlink for Cargo.toml must fail closed"
        );
        assert!(
            read_confined_utf8_bounded(&cand, "sub_link/lib.rs", "Rust source").is_err(),
            "intermediate symlink for Rust source must fail closed"
        );
        assert_eq!(
            read_confined_utf8_bounded(&cand, "src/lib.rs", "Rust source")
                .expect("regular confined source reads"),
            "pub fn ok() {}\n"
        );

        // `TreeSnapshot::scan` uses fd-relative `walk_tree` and flags watched
        // symlinked directory without traversing into it.
        let snap = TreeSnapshot::scan(&cand).expect("scan candidate");
        assert!(
            snap.symlink_hits.iter().any(|h| h == "./sub_link"),
            "watched directory symlink must be reported: {:?}",
            snap.symlink_hits
        );
    }
}
