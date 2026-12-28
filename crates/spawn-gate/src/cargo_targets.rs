//! Cargo target-root discovery for the `spawn-gate audit-rust` CLI
//! (Codex R2 High finding 9, Codex R3 P1 #7 precedence fix).
//!
//! The previous discovery only knew `src/lib.rs`, `src/main.rs`, flat
//! `src/bin/*.rs` files and explicit `[lib]`/`[[bin]] path` entries. It
//! missed the Cargo-standard `src/bin/<name>/main.rs` layout and treated a
//! malformed `Cargo.toml` as "no manifest", silently auditing an incomplete
//! target set. This module implements the Cargo package target rules
//! (implicit autolib/autobins plus explicit targets) as a fallible,
//! deterministic resolver shared by the binary and its integration tests.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Kind of a discovered Cargo crate root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrateTargetKind {
    /// A library target (`[lib]` or implicit `src/lib.rs`).
    Lib,
    /// A binary target (`[[bin]]`, `src/main.rs`, `src/bin/*.rs`,
    /// `src/bin/*/main.rs`).
    Bin,
}

/// One auditable crate root discovered inside a Cargo package directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrateTarget {
    /// Path to the crate-root source file (relative to the resolver root when
    /// the root was relative, otherwise absolute).
    pub path: PathBuf,
    /// Whether the target is a library or a binary.
    pub kind: CrateTargetKind,
    /// Cargo target name (package name for `src/main.rs`, file/directory
    /// stem for auto-discovered bins, manifest-declared name otherwise).
    pub name: String,
}

impl CrateTarget {
    fn new(path: PathBuf, kind: CrateTargetKind, name: impl Into<String>) -> Self {
        Self {
            path,
            kind,
            name: name.into(),
        }
    }
}

/// Discover every Rust crate-root file of the Cargo package rooted at `root`.
///
/// Rules implemented (matching Cargo's target auto-discovery and explicit
/// target inference, verified against Cargo 1.95.0 `cargo metadata`):
///
/// - `src/lib.rs` is the implicit library unless `package.autolib = false`;
///   an explicit `[lib]` table contributes its `path` (default
///   `src/lib.rs` when the table exists without `path`; a missing default is
///   a resolution error).
/// - `src/main.rs` is the implicit package-named binary unless
///   `package.autobins = false`.
/// - Every `src/bin/*.rs` file is an implicit binary named after its stem.
/// - Every `src/bin/<dir>/main.rs` is an implicit binary named `<dir>`.
/// - Every `[[bin]]` entry contributes its explicit `path`. A path-less
///   entry runs Cargo 1.95's exact inference (`resolve_pathless_bin`): the
///   matching inferred candidates are collected first in order
///   `src/main.rs` (only when `bin.name == package.name`),
///   `src/bin/<name>.rs`, `src/bin/<name>/main.rs`; exactly one match wins
///   on every edition. With zero or multiple matches, edition 2015 (and the
///   omitted-edition default) applies the `legacy_bin_path` chain
///   `src/<name>.rs` (only without a library target) -> `src/main.rs` ->
///   `src/bin/main.rs`; editions 2018+ instead raise the not-found (zero)
///   or ambiguity (>=2, naming the first two candidates) error.
/// - The effective edition comes from a literal `package.edition`, or from
///   `edition.workspace = true`. The `[package] workspace = "<path>"`
///   pointer is consulted ONLY when the edition is inherited via
///   `edition.workspace = true`; a literal or omitted `package.edition`
///   ignores the pointer entirely (Codex R6 P1 #3). Under inheritance the
///   edition is read from the package's own `[workspace.package]` (a root
///   package), the explicit pointer target, or the nearest APPLICABLE
///   ancestor `[workspace]` manifest. An ancestor workspace that excludes the
///   package (a LITERAL normalized path-prefix `exclude` hit with no literal
///   `members` prefix hit; `members` takes precedence) is skipped and the walk
///   continues to an outer workspace, matching Cargo 1.95
///   `src/cargo/core/workspace.rs:2169` (`WorkspaceRootConfig::is_excluded`;
///   Codex R7 P1 #1, Codex R8 P1 #1: the root-walk check does NOT expand
///   globs, so `exclude = ["crates/*"]` does not exclude `crates/demo`). The
///   selected workspace's `[workspace.package].edition` is the only source; a
///   missing one is a hard error and the walk never falls through to an outer
///   workspace (Codex R6 P1 #4). A relative crate root (e.g. `.`) is
///   lexical-absoluteized before the ancestor walk so invocation from a
///   member directory reaches the ws root.
///
/// Explicit-file mode (`audit-rust <file.rs>`) first runs its upward
/// `Cargo.toml` walk from the SUPPLIED path after lexical absolutization
/// only — never after `canonicalize` — so a symlinked bin such as
/// `demo/src/bin/tool.rs -> ../shared/tool_impl.rs` still finds
/// `demo/Cargo.toml`; membership is then confirmed by canonical identity
/// (with lexical equality as the fallback) against the resolved targets
/// (Codex R7 P1 #2). If the lexical walk finds no matching target, a
/// canonical-ancestry walk rescues a file reached through a symlinked
/// directory above the package (e.g. `alias -> demo/src/bin` and
/// `alias/tool.rs`; Codex R8 P1 #2); only when neither walk finds a manifest
/// does the legacy `src/lib.rs`/`src/main.rs` heuristic apply.
///
/// A present but unparseable `Cargo.toml`, an unreadable `src/bin`
/// directory, a non-directory `root`, or an unresolvable explicit target is
/// an error so callers fail closed (CLI exit 2) instead of auditing a
/// partial target set. A missing `Cargo.toml` falls back to pure layout
/// discovery (ad-hoc directories).
///
/// Results are deduplicated by path and sorted by path for deterministic
/// output.
// The Cargo rule branches (manifest tables, implicit layouts, explicit
// targets) are one cohesive resolver; splitting them would scatter the
// precedence/dedup logic that the tests pin.
#[allow(clippy::too_many_lines)]
pub fn discover_crate_targets(root: &Path) -> Result<Vec<CrateTarget>, String> {
    if !root.is_dir() {
        return Err(format!("crate root is not a directory: {}", root.display()));
    }
    // Resolve a relative root (the CLI passes `--crate-root .`) to an
    // absolute, lexically normalized path BEFORE the manifest/edition parent
    // walk: `Path::parent()` on `.` yields an empty component, so the
    // ancestor scan would re-read the member manifest and never reach the
    // workspace root, silently falling back to edition 2015 (Codex R5 P1 #5).
    let root = absolutize_root(root)?;

    let mut targets: BTreeMap<PathBuf, CrateTarget> = BTreeMap::new();
    let add = |targets: &mut BTreeMap<PathBuf, CrateTarget>,
               path: PathBuf,
               kind: CrateTargetKind,
               name: String| {
        // Only existing regular files are auditable roots. Symlinks are
        // followed by `is_file` (the audit opens the path itself).
        if path.is_file() {
            targets
                .entry(path.clone())
                .or_insert_with(|| CrateTarget::new(path, kind, name));
        }
    };

    let manifest_path = root.join("Cargo.toml");
    let manifest = match fs::read_to_string(&manifest_path) {
        Ok(text) => Some(text),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            return Err(format!(
                "cannot read manifest {}: {err}",
                manifest_path.display()
            ));
        }
    };

    let mut package_name = String::new();
    let mut autolib = true;
    let mut autobins = true;
    let mut has_lib_table = false;
    let mut lib_path: Option<String> = None;
    let mut lib_name: Option<String> = None;
    let mut explicit_bins: Vec<(String, Option<String>)> = Vec::new();
    // Cargo's path-less `[[bin]]` inference differs between the 2015
    // legacy layout and editions 2018+ (Codex R4 P1 #6). Omitted edition
    // defaults to 2015, matching Cargo.
    let mut edition = BinEdition::Legacy2015;

    if let Some(text) = &manifest {
        let value = toml::from_str::<toml::Value>(text).map_err(|err| {
            format!(
                "failed to parse Cargo manifest {}: {err}",
                manifest_path.display()
            )
        })?;
        let Some(table) = value.as_table() else {
            return Err(format!(
                "Cargo manifest {} is not a TOML table",
                manifest_path.display()
            ));
        };
        edition = resolve_manifest_edition(&root, table)?;

        if let Some(package) = table.get("package").and_then(toml::Value::as_table) {
            if let Some(name) = package.get("name").and_then(toml::Value::as_str) {
                package_name = name.to_string();
            }
            if let Some(autolib_value) = package.get("autolib").and_then(toml::Value::as_bool) {
                autolib = autolib_value;
            }
            if let Some(autobins_value) = package.get("autobins").and_then(toml::Value::as_bool) {
                autobins = autobins_value;
            }
        }

        if let Some(lib) = table.get("lib").and_then(toml::Value::as_table) {
            has_lib_table = true;
            lib_path = lib
                .get("path")
                .and_then(toml::Value::as_str)
                .map(str::to_string);
            lib_name = lib
                .get("name")
                .and_then(toml::Value::as_str)
                .map(str::to_string);
        }

        if let Some(bins) = table.get("bin").and_then(toml::Value::as_array) {
            for bin in bins {
                let Some(bin_table) = bin.as_table() else {
                    return Err(format!(
                        "Cargo manifest {} has a non-table [[bin]] entry",
                        manifest_path.display()
                    ));
                };
                let name = bin_table
                    .get("name")
                    .and_then(toml::Value::as_str)
                    .unwrap_or("bin")
                    .to_string();
                let path = bin_table
                    .get("path")
                    .and_then(toml::Value::as_str)
                    .map(str::to_string);
                explicit_bins.push((name, path));
            }
        }
    }

    // Whether a library target exists for the legacy `src/<name>.rs`
    // fallback suppression: an explicit `[lib]` (with or without path) or
    // the implicit autolib root `src/lib.rs` (autolib defaults to true).
    // Computed before the library section moves `lib_path` out of its
    // `Option`.
    let lib_target_present =
        lib_path.is_some() || has_lib_table || (autolib && root.join("src/lib.rs").is_file());

    // Library targets: explicit [lib] wins over the implicit autolib root.
    if let Some(lib_path) = lib_path {
        let path = resolve_manifest_relative(&root, &lib_path)?;
        let name = lib_name.unwrap_or_else(|| {
            if package_name.is_empty() {
                "lib".to_string()
            } else {
                package_name.clone()
            }
        });
        add(&mut targets, path, CrateTargetKind::Lib, name);
    } else if has_lib_table {
        // `[lib]` present without `path`: Cargo's default is src/lib.rs.
        // Unlike the implicit autolib root, an explicit `[lib]` table makes
        // the default mandatory: a missing file is a resolution error
        // (Cargo: "can't find library ... rename file to src/lib.rs or
        // specify lib.path") (Codex R3 P1 #7).
        let path = root.join("src/lib.rs");
        if !path.is_file() {
            let name = lib_name.unwrap_or_else(|| {
                if package_name.is_empty() {
                    "lib".to_string()
                } else {
                    package_name.clone()
                }
            });
            return Err(format!(
                "can't find library `{name}` at `src/lib.rs` in {}; rename file to `src/lib.rs` or specify `[lib] path`",
                root.display()
            ));
        }
        let name = lib_name.unwrap_or_else(|| {
            if package_name.is_empty() {
                "lib".to_string()
            } else {
                package_name.clone()
            }
        });
        add(&mut targets, path, CrateTargetKind::Lib, name);
    } else if autolib {
        add(
            &mut targets,
            root.join("src/lib.rs"),
            CrateTargetKind::Lib,
            if package_name.is_empty() {
                "lib".to_string()
            } else {
                package_name.clone()
            },
        );
    }

    // Implicit package binary src/main.rs.
    if autobins {
        add(
            &mut targets,
            root.join("src/main.rs"),
            CrateTargetKind::Bin,
            if package_name.is_empty() {
                "main".to_string()
            } else {
                package_name.clone()
            },
        );

        // src/bin/*.rs and src/bin/<dir>/main.rs.
        let bin_dir = root.join("src/bin");
        if bin_dir.exists() {
            let entries = fs::read_dir(&bin_dir).map_err(|err| {
                format!(
                    "cannot read binary target directory {}: {err}",
                    bin_dir.display()
                )
            })?;
            for entry in entries {
                let entry = entry
                    .map_err(|err| format!("cannot read entry in {}: {err}", bin_dir.display()))?;
                let path = entry.path();
                // Cargo 1.95 `infer_any` (src/cargo/util/toml/targets.rs
                // ~line 744) classifies each src/bin entry with the
                // NON-FOLLOWING `DirEntry::file_type().is_dir()`: a symlink
                // at src/bin/<name> pointing at a directory is therefore NOT
                // the nested <name>/main.rs target. The flat *.rs branch keys
                // on the extension and the `add` closure's `is_file()` follows
                // a symlink to a real .rs file, matching Cargo's flat inference
                // (Codex R6 P1 #2, pinned with real cargo metadata).
                let file_type = entry
                    .file_type()
                    .map_err(|err| format!("cannot stat entry in {}: {err}", bin_dir.display()))?;
                if file_type.is_dir() {
                    let main_rs = path.join("main.rs");
                    if main_rs.is_file() {
                        let name = path.file_name().map_or_else(
                            || "bin".to_string(),
                            |s| s.to_string_lossy().into_owned(),
                        );
                        add(&mut targets, main_rs, CrateTargetKind::Bin, name);
                    }
                } else if path.extension().is_some_and(|ext| ext == "rs") && path.is_file() {
                    let stem = path
                        .file_stem()
                        .map_or_else(|| "bin".to_string(), |s| s.to_string_lossy().into_owned());
                    add(&mut targets, path, CrateTargetKind::Bin, stem);
                }
            }
        }
    }

    // Explicit [[bin]] targets (always honored, even with autobins = false).
    for (name, path) in explicit_bins {
        if let Some(rel) = path {
            add(
                &mut targets,
                resolve_manifest_relative(&root, &rel)?,
                CrateTargetKind::Bin,
                name,
            );
        } else {
            // Path-less explicit bin: Cargo's exact edition-aware inference
            // precedence (Codex R3 P1 #7, R4 P1 #6). The resolved path is an
            // existing file or the helper returns a hard resolution error.
            let resolved =
                resolve_pathless_bin(&root, &name, &package_name, edition, lib_target_present)?;
            add(&mut targets, resolved, CrateTargetKind::Bin, name);
        }
    }

    Ok(targets.into_values().collect())
}

/// Cargo edition family governing path-less explicit `[[bin]]` inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinEdition {
    /// Edition 2015 and the omitted-edition default (Cargo defaults to
    /// 2015): the legacy `src/<name>.rs` top-level layout is a candidate.
    Legacy2015,
    /// Editions 2018/2021/2024 (and later years): only the modern candidate
    /// set `src/main.rs` (package-named bins), `src/bin/<name>.rs` and
    /// `src/bin/<name>/main.rs` is considered; `src/<name>.rs` is ignored.
    Modern,
}

impl BinEdition {
    /// Classify a literal `package.edition` string. Cargo's default edition
    /// is 2015; the inference layout changed with edition 2018.
    fn from_edition_str(edition: &str) -> Self {
        let year = edition
            .chars()
            .take(4)
            .collect::<String>()
            .parse::<u32>()
            .unwrap_or(2015);
        if year < 2018 {
            Self::Legacy2015
        } else {
            Self::Modern
        }
    }
}

/// Read `[workspace.package].edition` from a parsed workspace manifest.
fn workspace_package_edition(table: &toml::Table) -> Option<&str> {
    table
        .get("workspace")
        .and_then(toml::Value::as_table)
        .and_then(|workspace| workspace.get("package"))
        .and_then(toml::Value::as_table)
        .and_then(|package| package.get("edition"))
        .and_then(toml::Value::as_str)
}

/// Read and parse a workspace manifest at `manifest_path`, returning its
/// `[workspace.package].edition` when present. A missing/unreadable/unparseable
/// manifest is a hard error so callers fail closed.
fn read_workspace_package_edition(manifest_path: &Path) -> Result<Option<String>, String> {
    if manifest_path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!(
            "workspace manifest path {} must not contain `..` traversal",
            manifest_path.display()
        ));
    }
    let meta = fs::symlink_metadata(manifest_path).map_err(|err| {
        format!(
            "cannot read workspace manifest {}: {err}",
            manifest_path.display()
        )
    })?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "workspace manifest {} must not be a symlink",
            manifest_path.display()
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!(
            "workspace manifest {} is not a regular file",
            manifest_path.display()
        ));
    }
    let text = fs::read_to_string(manifest_path).map_err(|err| {
        format!(
            "cannot read workspace manifest {}: {err}",
            manifest_path.display()
        )
    })?;
    let value = toml::from_str::<toml::Value>(&text).map_err(|err| {
        format!(
            "failed to parse workspace manifest {}: {err}",
            manifest_path.display()
        )
    })?;
    Ok(value
        .as_table()
        .and_then(workspace_package_edition)
        .map(str::to_string))
}

/// Resolve a `[package] workspace = "<path>"` pointer (Cargo 1.95 honors
/// this as the workspace-root location) to its `Cargo.toml` path. A pointer
/// naming a directory gets `Cargo.toml` appended; a pointer naming a file
/// is used verbatim. Relative pointers resolve against the package's
/// absolute directory.
fn package_workspace_manifest(root: &Path, workspace_rel: &str) -> Result<PathBuf, String> {
    if workspace_rel.is_empty() {
        return Err("[package] workspace pointer must not be empty".to_string());
    }
    let candidate = Path::new(workspace_rel);
    if candidate.is_absolute() {
        return Err(format!(
            "[package] workspace pointer `{workspace_rel}` must be a relative path"
        ));
    }
    let root_abs = normalize_lexical(root);
    let boundary = workspace_pointer_boundary(&root_abs);
    let canon_boundary = fs::canonicalize(&boundary).unwrap_or_else(|_| boundary.clone());
    let joined = normalize_lexical(&root_abs.join(candidate));
    if !joined.starts_with(&boundary) {
        return Err(format!(
            "[package] workspace pointer `{workspace_rel}` escapes the crate/workspace root {}",
            boundary.display()
        ));
    }
    let target = if joined.is_dir() {
        joined.join("Cargo.toml")
    } else {
        joined
    };
    let target = normalize_lexical(&target);
    if !target.starts_with(&boundary) {
        return Err(format!(
            "[package] workspace pointer `{workspace_rel}` escapes the crate/workspace root {}",
            boundary.display()
        ));
    }
    ensure_within_root(
        &canon_boundary,
        &target,
        "[package] workspace pointer",
        workspace_rel,
    )?;
    Ok(target)
}

/// Determine the directory that bounds a `[package] workspace = "..."` pointer:
/// the nearest ancestor directory containing a `Cargo.toml` (a real workspace
/// root), or the crate root's parent when no ancestor manifest exists (the
/// common standalone `pkg` + sibling `../workspace` layout).
fn workspace_pointer_boundary(crate_root: &Path) -> PathBuf {
    let mut dir = crate_root.parent();
    while let Some(current) = dir {
        if current.join("Cargo.toml").is_file() {
            return normalize_lexical(current);
        }
        dir = current.parent();
    }
    crate_root
        .parent()
        .map_or_else(|| crate_root.to_path_buf(), normalize_lexical)
}

/// Verify that `candidate` (lexically already inside the allowed root) has no
/// symlink component that resolves outside `canon_root`. Checks the nearest
/// existing path prefix so dangling targets inside the root are still handled
/// by the caller's regular-file validation.
fn ensure_within_root(
    canon_root: &Path,
    candidate: &Path,
    label: &str,
    raw: &str,
) -> Result<(), String> {
    let mut probe = candidate.to_path_buf();
    loop {
        if let Ok(canon) = fs::canonicalize(&probe) {
            if !canon.starts_with(canon_root) {
                return Err(format!(
                    "{label} `{raw}` resolves via symlink outside the allowed root {}: {}",
                    canon_root.display(),
                    canon.display()
                ));
            }
            return Ok(());
        }
        if !probe.pop() {
            return Err(format!(
                "{label} `{raw}` escapes the allowed root {}",
                canon_root.display()
            ));
        }
    }
}

/// Lexically normalize a path without touching the filesystem or resolving
/// symlinks: drop `.` components and fold `..` over the accumulated path.
/// This mirrors Cargo 1.95's `cargo_util::paths::normalize_path` when
/// absolutizing a caller-supplied root ([`absolutize_root`]) and when
/// comparing resolved target identities. Note that the
/// `WorkspaceRootConfig::is_excluded` entry comparison itself is deliberately
/// RAW (`pkg_manifest.starts_with(ws_dir.join(entry))`, no folding of the
/// entry's `..`); see [`ancestor_workspace_applies`] (Codex R9 P1 #2).
fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push("..");
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// Lexically turn a possibly-relative crate root into an absolute path
/// without resolving symlinks (so `/home` -> `/data00/home` style aliases do
/// not change the paths the caller reports). `.` components are dropped and
/// `..` components fold over the accumulated path.
fn absolutize_root(root: &Path) -> Result<PathBuf, String> {
    let absolute = if root.is_absolute() {
        root.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|err| format!("cannot determine the current directory: {err}"))?
            .join(root)
    };
    Ok(normalize_lexical(&absolute))
}

/// Resolve the effective edition of the package manifest at `root`.
///
/// Resolution order, matching Cargo 1.95 (`src/cargo/util/toml/targets.rs`
/// and `workspace.rs`) and pinned against real `cargo metadata` (Codex R6
/// P1 #3/#4):
///   1. A literal `package.edition = "20xx"` is returned directly. A
///      `[package] workspace = "<path>"` pointer is NOT consulted for a
///      literal edition: real Cargo reports the literal (2015) even when
///      the pointer names a workspace declaring edition 2024.
///   2. An omitted (or unrecognized) `package.edition` defaults to Cargo's
///      2015. The workspace pointer is again irrelevant unless the edition
///      is explicitly inherited via `edition.workspace = true`.
///   3. Only `edition = { workspace = true }` inherits: an explicit
///      `[package] workspace` pointer names the ONE workspace manifest to
///      read; otherwise the nearest APPLICABLE `[workspace]` manifest is the
///      package's own manifest (a root package) or the first ancestor
///      `Cargo.toml` containing a `[workspace]` table that does not exclude
///      the package (an excluding ancestor with no overriding `members`
///      pattern is skipped and the walk continues outward, Codex R7 P1 #1).
///      That selected manifest's `[workspace.package].edition` is the only
///      source; if it is missing the resolution is a hard error (Cargo fails
///      with "`workspace.package.edition` was not defined" and never walks to
///      an outer workspace).
///
/// A virtual workspace manifest with no `[package]`, or a package with no
/// edition key, defaults to Cargo's 2015. An explicit
/// `edition.workspace = true` that cannot yield a readable nearest edition
/// is a hard error: silently falling back to 2015 would apply the legacy
/// path precedence and wrongly accept a modern ambiguity.
fn resolve_manifest_edition(root: &Path, table: &toml::Table) -> Result<BinEdition, String> {
    let Some(package) = table.get("package").and_then(toml::Value::as_table) else {
        // A virtual workspace manifest has no package edition.
        return Ok(BinEdition::Legacy2015);
    };

    match package.get("edition") {
        // (1) Literal edition wins outright; the package.workspace pointer
        // is irrelevant and must not be inspected (Codex R6 P1 #3).
        Some(toml::Value::String(edition)) => Ok(BinEdition::from_edition_str(edition)),
        // (2) Explicit inheritance is the only case that reads a workspace
        // manifest.
        Some(toml::Value::Table(edition_table))
            if edition_table.get("workspace") == Some(&toml::Value::Boolean(true)) =>
        {
            resolve_inherited_edition(root, table, package)
        }
        // (3) No edition key (or an unrecognized form): Cargo's 2015
        // default. A [package] workspace pointer does not change the
        // default without edition.workspace = true (Codex R6 P1 #3).
        _ => Ok(BinEdition::Legacy2015),
    }
}

/// Resolve `edition.workspace = true` to the nearest APPLICABLE workspace's
/// `[workspace.package].edition` (Codex R6 P1 #4; Codex R7 P1 #1: ancestor
/// workspaces that exclude the package via `exclude` — with `members` taking
/// precedence — are skipped and the walk continues to outer ancestors).
fn resolve_inherited_edition(
    root: &Path,
    table: &toml::Table,
    package: &toml::Table,
) -> Result<BinEdition, String> {
    // An explicit [package] workspace pointer names the ONLY manifest
    // consulted: a missing/unreadable target or one without
    // [workspace.package].edition is a hard error.
    if let Some(workspace_rel) = package.get("workspace").and_then(toml::Value::as_str) {
        let manifest_path = package_workspace_manifest(root, workspace_rel)?;
        let edition = read_workspace_package_edition(&manifest_path)?.ok_or_else(|| {
            format!(
                "cannot resolve edition for package at {}: [package] workspace = {workspace_rel:?} \
                 points to {} but no readable [workspace.package].edition was found there",
                root.display(),
                manifest_path.display()
            )
        })?;
        return Ok(BinEdition::from_edition_str(&edition));
    }

    // A package manifest that itself declares [workspace] is the nearest
    // workspace root (a root package whose edition is inherited).
    if table.contains_key("workspace") {
        let manifest_path = root.join("Cargo.toml");
        return edition_from_nearest_workspace(root, &manifest_path, table);
    }

    // Walk ancestors and select the nearest APPLICABLE [workspace] manifest.
    // An ancestor workspace that excludes this package (and whose literal
    // `members` prefixes do not claim it) is skipped so the walk continues to
    // an outer workspace, matching Cargo 1.95
    // `WorkspaceRootConfig::is_excluded` at workspace.rs:2169 (Codex R7
    // P1 #1; Codex R8 P1 #1: the check is a literal normalized path-prefix
    // comparison and does NOT expand globs). The first applicable workspace's
    // [workspace.package].edition is the only inheritance source; a missing
    // edition there is a hard error and the walk never continues to an outer
    // workspace (Codex R6 P1 #4).
    let pkg_manifest = root.join("Cargo.toml");
    let mut ancestor = root.parent();
    while let Some(dir) = ancestor {
        let manifest_path = dir.join("Cargo.toml");
        if let Ok(text) = fs::read_to_string(&manifest_path)
            && let Ok(value) = toml::from_str::<toml::Value>(&text)
            && let Some(ancestor_table) = value.as_table()
            && ancestor_table.contains_key("workspace")
            && ancestor_workspace_applies(ancestor_table, dir, &pkg_manifest)
        {
            return edition_from_nearest_workspace(root, &manifest_path, ancestor_table);
        }
        // Otherwise this ancestor workspace either has no `[workspace]` table,
        // fails to parse, or excludes the package under Cargo's literal prefix
        // rule: keep walking outward to an applicable outer workspace.
        ancestor = dir.parent();
    }

    Err(format!(
        "cannot resolve edition for package at {}: edition.workspace = true but no readable \
         [workspace.package].edition was found in the same manifest or an ancestor Cargo.toml",
        root.display()
    ))
}

/// Classify the edition declared by the nearest workspace manifest, failing
/// closed when that manifest lacks `[workspace.package].edition` instead of
/// walking to an outer workspace (Codex R6 P1 #4).
fn edition_from_nearest_workspace(
    root: &Path,
    workspace_manifest: &Path,
    workspace_table: &toml::Table,
) -> Result<BinEdition, String> {
    match workspace_package_edition(workspace_table) {
        Some(edition) => Ok(BinEdition::from_edition_str(edition)),
        None => Err(format!(
            "cannot resolve edition for package at {}: edition.workspace = true but the nearest \
             workspace manifest {} has no [workspace.package].edition; Cargo selects the nearest \
             workspace only and fails rather than inheriting from an outer workspace",
            root.display(),
            workspace_manifest.display()
        )),
    }
}

/// Read the string array `workspace.<key>` (`members` or `exclude`) from a
/// parsed workspace manifest table; a missing/malformed array is empty.
fn workspace_string_array(table: &toml::Table, key: &str) -> Vec<String> {
    table
        .get("workspace")
        .and_then(toml::Value::as_table)
        .and_then(|workspace| workspace.get(key))
        .and_then(toml::Value::as_array)
        .map(|array| {
            array
                .iter()
                .filter_map(toml::Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Decide whether an ancestor `[workspace]` manifest rooted at `ws_dir` is
/// the applicable nearest workspace for the package whose manifest is
/// `pkg_manifest` (`<pkg_dir>/Cargo.toml`).
///
/// This mirrors Cargo 1.95's `WorkspaceRootConfig::is_excluded`
/// (`src/cargo/core/workspace.rs:2169` at the `rust-1.95.0` tag), which the
/// ancestor root walk (`Workspace::find_root` -> `WorkspaceConfig::get_ws_root`
/// -> `is_excluded`) applies to the ORIGINAL package manifest path:
///
/// ```text
/// let excluded = exclude.iter()
///     .any(|ex| manifest_path.starts_with(root_dir.join(ex)));
/// let explicit_member = members.iter()
///     .any(|mem| manifest_path.starts_with(root_dir.join(mem)));
/// !explicit_member && excluded
/// ```
///
/// Both comparisons are the RAW, component-wise [`Path::starts_with`]
/// prefixes of `manifest_path` against `ws_dir.join(entry)` — the entry string
/// is joined verbatim and is NOT lexically normalized, so `..` components are
/// not folded (Codex R9 P1 #2). This is byte-for-byte Cargo 1.95
/// `WorkspaceRootConfig::is_excluded` (`src/cargo/core/workspace.rs:2169` at
/// the `rust-1.95.0` tag):
///
/// ```text
/// let excluded = exclude.iter()
///     .any(|ex| manifest_path.starts_with(root_dir.join(ex)));
/// let explicit_member = members.iter()
///     .any(|mem| manifest_path.starts_with(root_dir.join(mem)));
/// !explicit_member && excluded
/// ```
///
/// Rust 1.95's `Path::components` iterator drops literal `.` (`CurDir`)
/// components but retains `..` (`ParentDir`), so `exclude = ["./crates/demo/"]`
/// still prefix-matches `crates/demo/Cargo.toml` while
/// `exclude = ["crates/../crates/demo"]` keeps its literal `..` and does NOT
/// prefix-match `crates/demo/Cargo.toml` (pinned against real host
/// `cargo metadata` 1.95.0 on the R9 dotdot matrix: the latter leaves the
/// inner workspace applicable and its edition 2015 drives `src/demo.rs`).
/// Cargo does NOT expand `members`/`exclude` globs during the nearest-root
/// walk either — glob expansion happens later in
/// `WorkspaceRootConfig::members_paths` while loading the member set. A glob
/// entry such as `crates/*` is therefore compared as the literal path component
/// `*` and never prefix-matches a real package directory `crates/demo`
/// (pinned against real `cargo metadata` 1.95.0, Codex R8 P1 #1).
///
/// The production callers pass `ws_dir`/`pkg_manifest` that are already
/// absolutized and `..`-free via [`absolutize_root`] (the package root is
/// normalized before its ancestor walk), so the raw join is well-defined.
///
/// Resolution order:
/// 1. A literal `members` prefix hit makes the workspace applicable (`true`);
///    Cargo's `explicit_member` makes it beat `exclude`.
/// 2. Otherwise a literal `exclude` prefix hit means the package is excluded
///    (`false`); the caller skips this workspace and keeps walking outward.
/// 3. With neither hit the workspace is the nearest applicable one (`true`).
///
/// Plain entries still cover every descendant directory because
/// `Path::starts_with` is component-wise (`exclude = ["sub"]` covers
/// `sub/demo/Cargo.toml`), while a component-wise lookalike (`subx`) does not.
fn ancestor_workspace_applies(table: &toml::Table, ws_dir: &Path, pkg_manifest: &Path) -> bool {
    // Deliberately no `normalize_lexical` on either side: mirror Cargo's raw
    // `manifest_path.starts_with(root_dir.join(entry))` exactly (R9 P1 #2).
    let literal_prefix_hit = |entry: &str| pkg_manifest.starts_with(ws_dir.join(entry));

    let members = workspace_string_array(table, "members");
    if members.iter().any(|member| literal_prefix_hit(member)) {
        return true;
    }
    let exclude = workspace_string_array(table, "exclude");
    !exclude.iter().any(|entry| literal_prefix_hit(entry))
}

/// Format the Cargo-style ambiguity error naming the first two candidates
/// in resolution order.
fn pathless_bin_ambiguity_error(root: &Path, name: &str, first: &str, second: &str) -> String {
    format!(
        "cannot infer path for `{name}` bin in {}: Cargo doesn't know which to use because multiple target files found at `{first}` and `{second}`",
        root.display()
    )
}

/// Resolve the default root of a path-less explicit `[[bin]]` entry using
/// Cargo 1.95's exact `target_path` + `inferred_bins` + `legacy_bin_path`
/// algorithm (`src/cargo/util/toml/targets.rs` at the `rust-1.95.0` tag).
///
/// The inferred candidate set for the requested bin `name` is computed FIRST,
/// in Cargo's matching order:
///   1. `src/main.rs` — `inferred_bins` names that entry after the PACKAGE,
///      so it matches only when `name == package_name` and the file exists;
///   2. `src/bin/<name>.rs` (the flat file stem);
///   3. `src/bin/<name>/main.rs` (the directory target name).
///
/// Candidate (3) requires `src/bin/<name>` to be a REAL directory entry:
/// Cargo builds the inferred list with the non-following
/// `DirEntry::file_type().is_dir()`, so a symlink at that path to a
/// directory is excluded even though `<link>/main.rs` resolves through the
/// link (Codex R6 P1 #2). Candidate (2) keeps a symlink to a `.rs` file
/// because the flat branch is extension-based and opens the path later.
///
/// Exactly one matching candidate is returned for EVERY edition, including
/// 2015: this is why a 2015 crate that has BOTH `src/<name>.rs` and
/// `src/bin/<name>.rs` resolves the flat `src/bin/<name>.rs` — the top-level
/// legacy file is not an inferred candidate and the legacy chain is only
/// consulted when the inferred match count is zero or at least two (Codex
/// R5 P1 #4). With zero or multiple matches, edition 2015 runs
/// [`legacy_bin_path`] in order (`src/<name>.rs` only when no library
/// target, then `src/main.rs`, then `src/bin/main.rs`) and returns the first
/// hit; otherwise Cargo's not-found (zero) or ambiguity (≥2, naming the
/// first two candidates in order) error is returned. Editions 2018+ never
/// apply the legacy chain.
///
/// The returned path is guaranteed to be an existing regular file.
fn resolve_pathless_bin(
    root: &Path,
    name: &str,
    package_name: &str,
    edition: BinEdition,
    lib_target_present: bool,
) -> Result<PathBuf, String> {
    let main_rs = root.join("src/main.rs");
    let flat = root.join("src/bin").join(format!("{name}.rs"));
    let nested_dir = root.join("src/bin").join(name);
    let nested = nested_dir.join("main.rs");

    // Ordered inferred candidates whose inferred target name equals `name`.
    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    if name == package_name && main_rs.is_file() {
        candidates.push(("src/main.rs".to_string(), main_rs));
    }
    if flat.is_file() {
        candidates.push((format!("src/bin/{name}.rs"), flat));
    }
    // Non-following directory classification mirrors Cargo's infer_any; a
    // symlinked directory must not enter the inferred candidate set.
    if nested_bin_dir_is_real_dir(root, name) && nested.is_file() {
        candidates.push((format!("src/bin/{name}/main.rs"), nested));
    }

    // Exactly one inferred match wins on every edition.
    if candidates.len() == 1 {
        return Ok(candidates.pop().expect("one candidate").1);
    }

    // Zero or multiple inferred matches: the edition-2015 legacy chain may
    // rescue the resolution (Cargo emits an "erroneously implicitly
    // accepted" warning there, but the path is what metadata reports).
    if edition == BinEdition::Legacy2015
        && let Some(legacy) = legacy_bin_path(root, name, lib_target_present)
    {
        return Ok(legacy);
    }

    if candidates.is_empty() {
        Err(format!(
            "can't find `{name}` bin in {} at `src/bin/{name}.rs` or `src/bin/{name}/main.rs`; specify [[bin]] path if the target lives elsewhere",
            root.display()
        ))
    } else {
        Err(pathless_bin_ambiguity_error(
            root,
            name,
            &candidates[0].0,
            &candidates[1].0,
        ))
    }
}

/// True when `src/bin/<name>` is a directory entry itself rather than a
/// symlink to a directory. Uses `symlink_metadata` (non-following) to mirror
/// Cargo 1.95's `DirEntry::file_type().is_dir()` classification of nested
/// bin directories (Codex R6 P1 #2). A missing path or a stat error yields
/// `false`; the subsequent `main.rs` existence check still fails closed.
fn nested_bin_dir_is_real_dir(root: &Path, name: &str) -> bool {
    fs::symlink_metadata(root.join("src/bin").join(name))
        .is_ok_and(|metadata| metadata.file_type().is_dir())
}

/// Cargo 1.95 `legacy_bin_path`: the edition-2015 fallback chain consulted
/// only when a path-less `[[bin]]` has zero or multiple inferred matches.
/// The top-level `src/<name>.rs` is suppressed when a library target exists
/// (Cargo passes `has_lib`); then `src/main.rs` and `src/bin/main.rs` are
/// tried in that order.
fn legacy_bin_path(root: &Path, name: &str, has_lib: bool) -> Option<PathBuf> {
    if !has_lib {
        let top_level = root.join("src").join(format!("{name}.rs"));
        if top_level.is_file() {
            return Some(top_level);
        }
    }
    let main_rs = root.join("src/main.rs");
    if main_rs.is_file() {
        return Some(main_rs);
    }
    let bin_main = root.join("src/bin/main.rs");
    if bin_main.is_file() {
        return Some(bin_main);
    }
    None
}

/// Convenience wrapper returning only the deduplicated root paths.
pub fn discover_crate_root_paths(root: &Path) -> Result<Vec<PathBuf>, String> {
    Ok(discover_crate_targets(root)?
        .into_iter()
        .map(|target| target.path)
        .collect())
}

/// Resolve an explicit manifest-relative target path (`[lib].path` /
/// `[[bin]].path`). Rejects absolute paths, `..` traversal, symlink escapes
/// outside the crate root, and targets that do not resolve to a regular file
/// inside the crate root (GT-1).
fn resolve_manifest_relative(manifest_dir: &Path, rel: &str) -> Result<PathBuf, String> {
    if rel.is_empty() {
        return Err("explicit Cargo target path must not be empty".to_string());
    }
    let candidate = Path::new(rel);
    if candidate.is_absolute() {
        return Err(format!(
            "explicit Cargo target path `{rel}` must not be absolute"
        ));
    }
    if candidate.components().any(|component| {
        matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return Err(format!(
            "explicit Cargo target path `{rel}` must not contain `..` traversal"
        ));
    }
    let root_abs = normalize_lexical(manifest_dir);
    let canon_root = fs::canonicalize(&root_abs).map_err(|err| {
        format!(
            "cannot canonicalize crate root {} for explicit target `{rel}`: {err}",
            manifest_dir.display()
        )
    })?;
    let joined = normalize_lexical(&root_abs.join(candidate));
    if !joined.starts_with(&root_abs) {
        return Err(format!(
            "explicit Cargo target path `{rel}` escapes the crate root {}",
            manifest_dir.display()
        ));
    }
    ensure_within_root(&canon_root, &joined, "explicit Cargo target path", rel)?;
    let canon_target = fs::canonicalize(&joined).map_err(|err| {
        format!(
            "explicit Cargo target path `{rel}` in {} does not resolve to a regular file: {err}",
            manifest_dir.display()
        )
    })?;
    if !canon_target.starts_with(&canon_root) {
        return Err(format!(
            "explicit Cargo target path `{rel}` resolves via symlink outside the crate root {}",
            manifest_dir.display()
        ));
    }
    let meta = fs::metadata(&canon_target)
        .map_err(|err| format!("cannot stat explicit Cargo target path `{rel}`: {err}"))?;
    if !meta.is_file() {
        return Err(format!(
            "explicit Cargo target path `{rel}` in {} is not a regular file",
            manifest_dir.display()
        ));
    }
    Ok(joined)
}

/// Determine whether an explicitly named `.rs` file is a crate root of the
/// nearest Cargo package above the path the caller supplied.
///
/// Classification runs THREE ordered ancestry walks, each feeding a shared
/// `saw_manifest` flag (Codex R7 P1 #2; Codex R8 P1 #2; Codex R9 P1 #1/#3):
///
/// 1. **Lexical path first.** The supplied path is lexical-absolutized
///    (`.`/`..` folded, symlinks NOT resolved) and the upward `Cargo.toml`
///    walk starts from it. This is what makes
///    `demo/src/bin/tool.rs -> ../../../shared/tool_impl.rs` classify as a
///    root: the lexical path stays inside `demo/`, so `demo/Cargo.toml` is
///    found and the supplied file matches the resolved flat bin by canonical
///    identity. `Some(true)` returns immediately; `Some(false)` records that a
///    real manifest was found but its resolved target set did not claim the
///    file. A target-discovery error propagates (CLI exit 2).
/// 2. **Canonicalized parent + original file name.** Only the parent directory
///    is canonicalized (resolving a directory-symlink component) while the
///    original file name is appended. This rescues the COMBINED shape
///    `alias -> demo/src/bin` together with
///    `demo/src/bin/tool.rs -> ../../../shared/tool_impl.rs` (Codex R9 P1 #3):
///    canonicalizing the whole file lands in `shared/`, above which no
///    `Cargo.toml` exists, and the lexical walk from `alias/` never enters
///    `demo/`; canonicalizing just the parent re-enters `demo/src/bin`, so
///    `demo/Cargo.toml` is found and the symlinked name matches the discovered
///    flat-bin target by canonical identity.
/// 3. **Full canonicalized file path.** The whole file is canonicalized
///    (resolving a file-level symlink as well) and the walk is repeated from
///    its real location, unless stage 2 already walked that exact path (the
///    parent-only-symlink case). The file is a root ONLY when it matches a
///    discovered Cargo target there; a canonical file that is not a discovered
///    target (e.g. the R6 symlinked nested bin `src/bin/demo -> outside/`
///    whose `outside/main.rs` is not a target) yields `false`.
///
/// After the walks, if ANY walk found a real `Cargo.toml` (`saw_manifest`)
/// and none returned `true`, the verdict is `false`: the manifest's resolved
/// target set is authoritative and the legacy `src/lib.rs`/`src/main.rs`
/// component heuristic must NOT override it (Codex R9 P1 #1). This fixes
/// `autobins = false` with a valid `src/lib.rs` and a symlinked
/// `src/main.rs -> ../../shared/main.rs` (no manifest above `shared/`): the
/// lexical walk finds `demo/Cargo.toml`, its target set contains only the
/// library, and the heuristic no longer promotes the unlisted symlinked
/// `main.rs` to a root. The legacy heuristic runs ONLY when all three walks
/// returned `None` (no `Cargo.toml` on any ancestry), preserving ad-hoc
/// directory discovery.
///
/// Once a manifest is found its targets are resolved and the supplied file is
/// matched by canonical identity (falling back to lexical equality when a path
/// cannot be canonicalized). This correctly classifies `src/bin/tool.rs` and
/// `src/bin/tool/main.rs` as roots (the old `parent == src` heuristic did
/// not). A present but broken nearest manifest is an error so callers fail
/// closed.
pub fn explicit_file_is_crate_root(file: &Path) -> Result<bool, String> {
    let lexical = absolutize_root(file)?;
    let mut saw_manifest = false;

    // Stage 1: lexical ancestry walk. `Some(true)` is an immediate root;
    // `Some(false)` means a manifest was found but did not claim the file;
    // `None` means no manifest on this ancestry.
    match classify_ancestor_manifest(&lexical)? {
        Some(true) => return Ok(true),
        Some(false) => saw_manifest = true,
        None => {}
    }

    // Stage 2: canonicalize the parent directory but keep the original file
    // name. This rescues a file reached through a symlinked directory
    // component that hides the real package manifest from the lexical walk
    // (`alias/tool.rs` where `alias -> demo/src/bin`), including the case
    // where `tool.rs` is itself an out-of-tree symlink (R9 P1 #3).
    let mut stage2_path: Option<PathBuf> = None;
    if let (Some(parent), Some(file_name)) = (lexical.parent(), lexical.file_name())
        && let Ok(canon_parent) = fs::canonicalize(parent)
    {
        let resolved = canon_parent.join(file_name);
        stage2_path = Some(resolved.clone());
        if resolved != lexical {
            match classify_ancestor_manifest(&resolved)? {
                Some(true) => return Ok(true),
                Some(false) => saw_manifest = true,
                None => {}
            }
        }
    }

    // Stage 3: full canonicalized file path (resolves a file-level symlink
    // too). Skip the walk when stage 2 already produced this exact path (the
    // symlink was only in a parent directory).
    if let Ok(canonical_file) = fs::canonicalize(&lexical)
        && canonical_file != lexical
        && stage2_path.as_deref() != Some(canonical_file.as_path())
    {
        match classify_ancestor_manifest(&canonical_file)? {
            Some(true) => return Ok(true),
            Some(false) => saw_manifest = true,
            None => {}
        }
    }

    // A real Cargo.toml was found on some ancestry and it did not claim the
    // supplied file: the no-manifest layout heuristic must not override the
    // manifest target set (R9 P1 #1).
    if saw_manifest {
        return Ok(false);
    }

    // All three walks found no Cargo.toml: legacy layout heuristic.
    let is_legacy_root = lexical
        .file_name()
        .is_some_and(|name| name == "lib.rs" || name == "main.rs")
        && lexical
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|dir_name| dir_name == "src");
    Ok(is_legacy_root)
}

/// Walk ALL ancestor directories from `file`'s parent upward, resolve each
/// `[package]` manifest's Cargo targets, and report whether `file` is one of
/// them. Returns `Ok(Some(true))` as soon as ANY ancestor package claims
/// `file`; returns `Ok(Some(false))` only after the full walk when at least
/// one `[package]` manifest was seen and none claimed `file`; `Ok(None)` when
/// no package manifest exists anywhere on the ancestry. Non-package manifests
/// are skipped (`GT-2`), and a decoy `[package]` manifest planted inside
/// `src/` cannot downgrade the real crate-root file (`Audit 67 P1-5`) because
/// the walk continues to outer package manifests. Target discovery errors
/// propagate so the caller fails closed (CLI exit 2).
fn classify_ancestor_manifest(file: &Path) -> Result<Option<bool>, String> {
    let mut dir = file.parent().map(Path::to_path_buf);
    let mut saw_package = false;
    while let Some(current) = dir {
        let manifest = current.join("Cargo.toml");
        if manifest.is_file() {
            // GT-2: a stray non-package `Cargo.toml` (for example a decoy
            // planted at `crates/new/src/Cargo.toml`) is not a crate manifest
            // and must not downgrade a real crate-root file to Submodule mode.
            // Skip it and continue the ancestor walk.
            let text = fs::read_to_string(&manifest)
                .map_err(|err| format!("cannot read manifest {}: {err}", manifest.display()))?;
            let value = toml::from_str::<toml::Value>(&text).map_err(|err| {
                format!(
                    "failed to parse Cargo manifest {}: {err}",
                    manifest.display()
                )
            })?;
            let has_package = value
                .as_table()
                .is_some_and(|table| table.get("package").is_some_and(toml::Value::is_table));
            if has_package {
                saw_package = true;
                let targets = discover_crate_targets(&current)?;
                if file_matches_resolved_target(file, &targets) {
                    return Ok(Some(true));
                }
            }
        }
        dir = current.parent().map(Path::to_path_buf);
    }
    if saw_package {
        Ok(Some(false))
    } else {
        Ok(None)
    }
}

/// Whether `file` denotes the same crate-root file as one of `targets`.
/// Canonical identity is used when both sides can be canonicalized (so a
/// symlinked supplied path matches the target path it resolves to); otherwise
/// the lexically absolute (normalized) paths are compared.
fn file_matches_resolved_target(file: &Path, targets: &[CrateTarget]) -> bool {
    let supplied_canonical = fs::canonicalize(file).ok();
    let file_lexical = absolutize_root(file).unwrap_or_else(|_| file.to_path_buf());
    for target in targets {
        let target_canonical = fs::canonicalize(&target.path).ok();
        let same_root = match (supplied_canonical.as_deref(), target_canonical.as_deref()) {
            (Some(supplied), Some(resolved)) => supplied == resolved,
            // Canonicalization unavailable (e.g. a target path that no longer
            // exists): compare the lexically absolute normalized paths.
            _ => {
                file_lexical == target.path
                    || absolutize_root(&target.path).is_ok_and(|resolved| resolved == file_lexical)
            }
        };
        if same_root {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "spawn-gate-cargo-targets-{prefix}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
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

    fn write(root: &Path, rel: &str, content: &[u8]) {
        let full = root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("parent dirs");
        }
        fs::write(full, content).expect("write file");
    }

    fn paths(root: &Path) -> Vec<String> {
        discover_crate_root_paths(root)
            .expect("discover")
            .into_iter()
            .map(|p| p.strip_prefix(root).unwrap_or(&p).display().to_string())
            .collect()
    }

    /// Minimal `[package]` manifest shared by the layout and membership
    /// fixtures (name `demo`, version `0.1.0`, no edition line).
    const DEMO_PKG_TOML: &[u8] = b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\n";

    /// Path-less package-named `[[bin]]` under an explicit edition 2015 with
    /// `autobins = false` (the R5 legacy-chain matrix spelling).
    const PATHLESS_PKG_BIN_TOML_2015: &str = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2015\"\n\
         autobins = false\n\n[[bin]]\nname = \"demo\"\n";

    /// Edition-inheriting path-less package-named bin member manifest used by
    /// the R6/R7/R8/R9 workspace fixtures. The member carries no edition
    /// literal; the selected (nearest applicable) workspace supplies it.
    const INHERITED_EDITION_PKG_BIN_TOML: &[u8] =
        b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition.workspace = true\n\
          autobins = false\n\n[[bin]]\nname = \"demo\"\n";

    /// Parse a workspace Cargo.toml fragment into its root table for the
    /// lexical `ancestor_workspace_applies` pins.
    fn parse_workspace_table(text: &str) -> toml::Table {
        toml::from_str::<toml::Value>(text)
            .expect("parse workspace toml")
            .as_table()
            .expect("table")
            .clone()
    }

    /// Collect the Bin targets of a discovery result (the repeated
    /// `kind == CrateTargetKind::Bin` filter in the path-less bin matrix).
    fn bin_targets(targets: &[CrateTarget]) -> Vec<&CrateTarget> {
        targets
            .iter()
            .filter(|t| t.kind == CrateTargetKind::Bin)
            .collect()
    }

    /// Relative display paths of discovered targets, stripped against the
    /// crate root (the assertion shape used by the explicit target-list
    /// tests).
    fn target_rel_paths(root: &Path, targets: &[CrateTarget]) -> Vec<String> {
        targets
            .iter()
            .map(|t| {
                t.path
                    .strip_prefix(root)
                    .unwrap_or(&t.path)
                    .display()
                    .to_string()
            })
            .collect()
    }

    #[test]
    fn discovers_flat_and_nested_bin_layouts_and_default_roots() {
        let tmp = TempDir::new("layouts");
        let crate_dir = tmp.path().join("demo");
        write(&crate_dir, "Cargo.toml", DEMO_PKG_TOML);
        write(&crate_dir, "src/lib.rs", b"pub fn x() {}\n");
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/tool.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/nested/main.rs", b"fn main() {}\n");
        // A non-Rust file in src/bin is not a target.
        write(&crate_dir, "src/bin/README.txt", b"notes\n");
        // A directory under src/bin without main.rs is not a target.
        write(&crate_dir, "src/bin/empty/helper.rs", b"pub fn h() {}\n");

        let mut found = paths(&crate_dir);
        found.sort();
        assert_eq!(
            found,
            vec![
                "src/bin/nested/main.rs".to_string(),
                "src/bin/tool.rs".to_string(),
                "src/lib.rs".to_string(),
                "src/main.rs".to_string(),
            ]
        );
    }

    #[test]
    fn explicit_custom_lib_and_bin_paths_are_discovered_and_deduped() {
        let tmp = TempDir::new("explicit");
        let crate_dir = tmp.path().join("demo");
        write(
            &crate_dir,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n\
              [lib]\npath = \"src/custom_lib.rs\"\n\n\
              [[bin]]\nname = \"tool\"\npath = \"src/bin/tool.rs\"\n",
        );
        write(&crate_dir, "src/lib.rs", b"pub fn x() {}\n");
        write(&crate_dir, "src/custom_lib.rs", b"pub fn c() {}\n");
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/tool.rs", b"fn main() {}\n");

        let targets = discover_crate_targets(&crate_dir).expect("discover");
        let rel = target_rel_paths(&crate_dir, &targets);
        assert!(rel.contains(&"src/custom_lib.rs".to_string()));
        // An explicit [lib] path REPLACES the implicit src/lib.rs target
        // (verified against `cargo metadata` target discovery).
        assert!(
            !rel.contains(&"src/lib.rs".to_string()),
            "explicit [lib] path must suppress the implicit lib root: {rel:?}"
        );
        assert!(rel.contains(&"src/bin/tool.rs".to_string()));
        // Explicit [[bin]] entries are additive with auto-discovery: the
        // package src/main.rs and the nested bin are still present.
        assert!(rel.contains(&"src/main.rs".to_string()));
        // The explicit bin and the flat auto-bin are the same path: once.
        assert_eq!(
            targets
                .iter()
                .filter(|t| t.path.ends_with("src/bin/tool.rs"))
                .count(),
            1
        );
        let tool = targets
            .iter()
            .find(|t| t.path.ends_with("src/bin/tool.rs"))
            .expect("tool target");
        assert_eq!(tool.kind, CrateTargetKind::Bin);
        assert_eq!(tool.name, "tool");
    }

    #[test]
    fn autolib_and_autobins_false_suppress_implicit_layout() {
        let tmp = TempDir::new("auto-off");
        let crate_dir = tmp.path().join("demo");
        write(
            &crate_dir,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nautolib = false\nautobins = false\n\n\
              [[bin]]\nname = \"explicit\"\npath = \"tools/explicit.rs\"\n",
        );
        write(&crate_dir, "src/lib.rs", b"pub fn x() {}\n");
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/tool.rs", b"fn main() {}\n");
        write(&crate_dir, "tools/explicit.rs", b"fn main() {}\n");

        let found = paths(&crate_dir);
        assert_eq!(found, vec!["tools/explicit.rs".to_string()]);
    }

    #[test]
    fn malformed_manifest_is_an_error() {
        let tmp = TempDir::new("broken-toml");
        let crate_dir = tmp.path().join("demo");
        write(
            &crate_dir,
            "Cargo.toml",
            b"[package]\nname = \"broken\"\nthis = = not toml\n",
        );
        write(&crate_dir, "src/lib.rs", b"pub fn x() {}\n");
        let err = discover_crate_targets(&crate_dir).expect_err("malformed manifest must error");
        assert!(err.contains("failed to parse Cargo manifest"), "{err}");
        assert!(err.contains("Cargo.toml"), "{err}");
    }

    #[test]
    fn missing_manifest_falls_back_to_layout() {
        let tmp = TempDir::new("no-manifest");
        let crate_dir = tmp.path().join("scratch");
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        let found = paths(&crate_dir);
        assert_eq!(found, vec!["src/main.rs".to_string()]);
    }

    #[test]
    fn non_directory_root_is_an_error() {
        let tmp = TempDir::new("not-dir");
        let file = tmp.path().join("not-a-dir");
        fs::write(&file, b"x").unwrap();
        let err = discover_crate_targets(&file).expect_err("file root must error");
        assert!(err.contains("not a directory"), "{err}");
    }

    #[test]
    fn explicit_file_membership_classifies_bin_layouts_as_roots() {
        let tmp = TempDir::new("membership");
        let crate_dir = tmp.path().join("demo");
        write(&crate_dir, "Cargo.toml", DEMO_PKG_TOML);
        write(&crate_dir, "src/lib.rs", b"#![forbid(unsafe_code)]\n");
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/tool.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/nested/main.rs", b"fn main() {}\n");
        write(&crate_dir, "src/module.rs", b"pub fn m() {}\n");
        write(&crate_dir, "src/bin/tool/helper.rs", b"pub fn h() {}\n");

        assert!(explicit_file_is_crate_root(&crate_dir.join("src/lib.rs")).unwrap());
        assert!(explicit_file_is_crate_root(&crate_dir.join("src/main.rs")).unwrap());
        assert!(explicit_file_is_crate_root(&crate_dir.join("src/bin/tool.rs")).unwrap());
        assert!(explicit_file_is_crate_root(&crate_dir.join("src/bin/nested/main.rs")).unwrap());
        assert!(
            !explicit_file_is_crate_root(&crate_dir.join("src/module.rs")).unwrap(),
            "ordinary module is not a crate root"
        );
        assert!(
            !explicit_file_is_crate_root(&crate_dir.join("src/bin/tool/helper.rs")).unwrap(),
            "non-root file inside a bin directory is a submodule"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_root_file_membership_resolves() {
        let tmp = TempDir::new("symlink-member");
        let crate_dir = tmp.path().join("demo");
        write(&crate_dir, "Cargo.toml", DEMO_PKG_TOML);
        write(&crate_dir, "src/real_main.rs", b"fn main() {}\n");
        symlink(
            crate_dir.join("src/real_main.rs"),
            crate_dir.join("src/main.rs"),
        )
        .expect("symlink main.rs");
        assert!(explicit_file_is_crate_root(&crate_dir.join("src/main.rs")).unwrap());
    }

    const PATHLESS_PKG_BIN_TOML: &str = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\
         autobins = false\n\n[[bin]]\nname = \"demo\"\n";

    #[test]
    fn pathless_package_named_bin_autobins_false_resolves_src_main() {
        // Codex R3 P1 #7 core case: autobins=false suppresses the implicit
        // src/main.rs branch, but a path-less explicit [[bin]] whose name
        // equals the package name must still resolve to src/main.rs with
        // Cargo precedence.
        let tmp = TempDir::new("p7-main-only");
        let crate_dir = tmp.path().join("demo");
        write(&crate_dir, "Cargo.toml", PATHLESS_PKG_BIN_TOML.as_bytes());
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");

        let targets = discover_crate_targets(&crate_dir).expect("pathless pkg bin resolves");
        let bins = bin_targets(&targets);
        assert_eq!(bins.len(), 1, "exactly one bin target: {targets:?}");
        assert!(
            bins[0].path.ends_with("src/main.rs"),
            "must resolve src/main.rs, got {}",
            bins[0].path.display()
        );
        assert_eq!(bins[0].name, "demo");

        // File mode classifies the same src/main.rs as a crate root.
        assert!(
            explicit_file_is_crate_root(&crate_dir.join("src/main.rs")).expect("file mode"),
            "src/main.rs must be a crate root in explicit-file mode"
        );
    }

    const PATHLESS_PKG_BIN_TOML_2024: &str = "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n";

    #[test]
    fn pathless_modern_edition_main_wins_over_layouts_is_ambiguous() {
        // Codex R4 P1 #6: under a modern edition (2018+), `src/main.rs` is
        // only the FIRST candidate of the ordered modern set, not an
        // unconditional winner. With main + flat + nested all present,
        // Cargo 1.95 reports the ambiguity naming the first two candidates
        // in order (`src/main.rs` and `src/bin/demo.rs`). The old test
        // pinned the buggy unconditional main-wins for every edition.
        let tmp = TempDir::new("p7-modern-main-all");
        let crate_dir = tmp.path().join("demo");
        write(
            &crate_dir,
            "Cargo.toml",
            PATHLESS_PKG_BIN_TOML_2024.as_bytes(),
        );
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/demo.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/demo/main.rs", b"fn main() {}\n");

        let err = discover_crate_targets(&crate_dir)
            .expect_err("modern main + bin layouts must be ambiguous");
        assert!(err.contains("cannot infer path for `demo` bin"), "{err}");
        assert!(
            err.contains("`src/main.rs`"),
            "first candidate must be main: {err}"
        );
        assert!(
            err.contains("`src/bin/demo.rs`"),
            "second candidate must be the flat layout: {err}"
        );
        assert!(
            !err.contains("src/bin/demo/main.rs` and"),
            "the error names only the first two candidates: {err}"
        );
    }

    #[test]
    fn pathless_modern_main_plus_flat_ambiguous_in_both_modes() {
        // The exact Cargo 1.95 main+flat ambiguity, propagated by both
        // directory discovery and explicit-file classification.
        let tmp = TempDir::new("p7-modern-main-flat");
        let crate_dir = tmp.path().join("demo");
        write(
            &crate_dir,
            "Cargo.toml",
            PATHLESS_PKG_BIN_TOML_2024.as_bytes(),
        );
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/demo.rs", b"fn main() {}\n");

        let err = discover_crate_targets(&crate_dir)
            .expect_err("main + flat is ambiguous in directory mode");
        assert!(err.contains("cannot infer path for `demo` bin"), "{err}");
        assert!(err.contains("`src/main.rs` and `src/bin/demo.rs`"), "{err}");

        let file_err = explicit_file_is_crate_root(&crate_dir.join("src/bin/demo.rs"))
            .expect_err("ambiguity must propagate in explicit-file mode");
        assert!(
            file_err.contains("cannot infer path for `demo` bin")
                && file_err.contains("`src/main.rs` and `src/bin/demo.rs`"),
            "file mode must surface the same edition-aware ambiguity: {file_err}"
        );

        // A modern crate with ONLY src/main.rs (package-named) resolves it.
        let only_main = TempDir::new("p7-modern-main-only");
        let only_main_dir = only_main.path().join("demo");
        write(
            &only_main_dir,
            "Cargo.toml",
            PATHLESS_PKG_BIN_TOML_2024.as_bytes(),
        );
        write(&only_main_dir, "src/main.rs", b"fn main() {}\n");
        let targets = discover_crate_targets(&only_main_dir).expect("modern main-only resolves");
        assert!(
            targets
                .iter()
                .any(|t| t.kind == CrateTargetKind::Bin && t.path.ends_with("src/main.rs")),
            "modern main-only must resolve src/main.rs: {targets:?}"
        );
    }

    #[test]
    fn pathless_legacy_all_layouts_resolve_top_level_via_legacy_chain() {
        // Codex R5 P1 #4 CORRECTION of the former
        // `pathless_legacy_edition_main_wins_over_all_layouts` expectation,
        // which pinned the old legacy-first bug. With M+T+F+N all present
        // under edition 2015 there are THREE inferred candidates
        // (`src/main.rs`, `src/bin/demo.rs`, `src/bin/demo/main.rs`); the
        // exactly-one rule does not fire, so the edition-2015
        // `legacy_bin_path` chain runs and its first hit is the top-level
        // `src/demo.rs` (no library target). Pinned against real Cargo
        // 1.95 `cargo metadata` (matrix case H_MTFN_2015 -> src/demo.rs;
        // Cargo additionally emits an "erroneously implicitly accepted"
        // warning). Only that one bin target exists because autobins=false.
        let tmp = TempDir::new("r5-legacy-all-four");
        let crate_dir = tmp.path().join("demo");
        write(
            &crate_dir,
            "Cargo.toml",
            PATHLESS_PKG_BIN_TOML_2015.as_bytes(),
        );
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        write(&crate_dir, "src/demo.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/demo.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/demo/main.rs", b"fn main() {}\n");

        let targets = discover_crate_targets(&crate_dir).expect("legacy chain resolves");
        let bins = bin_targets(&targets);
        assert_eq!(
            bins.len(),
            1,
            "only the legacy-chain-resolved bin target: {targets:?}"
        );
        assert!(
            bins[0].path.ends_with("src/demo.rs"),
            "M+T+F+N 2015 must resolve the top-level src/demo.rs via the legacy chain: {}",
            bins[0].path.display()
        );
        assert!(
            explicit_file_is_crate_root(&crate_dir.join("src/demo.rs")).expect("file mode"),
            "src/demo.rs is the resolved crate root in explicit-file mode"
        );
        assert!(
            !explicit_file_is_crate_root(&crate_dir.join("src/main.rs")).expect("file mode"),
            "src/main.rs is NOT the resolved root when the legacy chain picks src/demo.rs"
        );
        assert!(
            !explicit_file_is_crate_root(&crate_dir.join("src/bin/demo.rs")).expect("file mode"),
            "src/bin/demo.rs is NOT the resolved root in the multi-match legacy case"
        );
        assert!(
            !explicit_file_is_crate_root(&crate_dir.join("src/bin/demo/main.rs"))
                .expect("file mode"),
            "src/bin/demo/main.rs is NOT the resolved root in the multi-match legacy case"
        );
    }

    /// Build a path-less package-named `[[bin]]` crate with the given
    /// edition line (`""` for the omitted-edition 2015 default) and the
    /// listed relative Rust files. Returns the temp dir (kept alive by the
    /// caller) and the crate directory.
    fn r5_build_bin_case(prefix: &str, edition_line: &str, files: &[&str]) -> (TempDir, PathBuf) {
        let tmp = TempDir::new(prefix);
        let crate_dir = tmp.path().join("demo");
        let toml = format!(
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n{edition_line}\
             autobins = false\n\n[[bin]]\nname = \"demo\"\n"
        );
        write(&crate_dir, "Cargo.toml", toml.as_bytes());
        for rel in files {
            write(&crate_dir, rel, b"fn main() {}\n");
        }
        (tmp, crate_dir)
    }

    #[test]
    fn r5_pathless_tf_both_infers_flat_bin_in_both_modes() {
        // Codex R5 P1 #4 headline case: BOTH the legacy top-level
        // `src/demo.rs` (T) and the inferred flat `src/bin/demo.rs` (F)
        // exist under edition 2015 with no lib. The inferred candidate set
        // has exactly ONE match (F; T is not an inferred candidate), so the
        // exactly-one rule returns F for EVERY edition. Real Cargo 1.95
        // matrix: a_A_TF_2015, m_A_TF_omit and p_A_TF_2024 all report
        // src/bin/demo.rs. The old legacy-first code wrongly returned T.
        for (label, edition_line) in [
            ("2015", "edition = \"2015\"\n"),
            ("omit", ""),
            ("2024", "edition = \"2024\"\n"),
        ] {
            let (_tmp, crate_dir) = r5_build_bin_case(
                &format!("r5-tf-both-{label}"),
                edition_line,
                &["src/demo.rs", "src/bin/demo.rs"],
            );

            assert_eq!(
                paths(&crate_dir),
                vec!["src/bin/demo.rs".to_string()],
                "TF-both edition {label}: directory mode must select the flat inferred bin"
            );
            assert!(
                explicit_file_is_crate_root(&crate_dir.join("src/bin/demo.rs"))
                    .unwrap_or_else(|e| panic!("TF-both {label} file mode F: {e}")),
                "TF-both edition {label}: src/bin/demo.rs must be a crate root"
            );
            assert!(
                !explicit_file_is_crate_root(&crate_dir.join("src/demo.rs"))
                    .unwrap_or_else(|e| panic!("TF-both {label} file mode T: {e}")),
                "TF-both edition {label}: the legacy top-level file must NOT be the root"
            );
        }
    }

    #[test]
    fn r5_pathless_t_only_uses_legacy_top_or_modern_not_found() {
        // T-only (`src/demo.rs`, no inferred bin candidates): edition 2015
        // / omitted default runs the legacy chain and returns T in both
        // modes (Cargo matrix b_T_only_2015 / o_T_only_omit); edition 2024
        // never applies the legacy chain and errors not-found
        // (r_T_only_2024).
        for (label, edition_line) in [("2015", "edition = \"2015\"\n"), ("omit", "")] {
            let (_tmp, crate_dir) = r5_build_bin_case(
                &format!("r5-t-only-{label}"),
                edition_line,
                &["src/demo.rs"],
            );
            assert_eq!(
                paths(&crate_dir),
                vec!["src/demo.rs".to_string()],
                "T-only edition {label}: directory mode must resolve src/demo.rs"
            );
            assert!(
                explicit_file_is_crate_root(&crate_dir.join("src/demo.rs"))
                    .unwrap_or_else(|e| panic!("T-only {label} file mode: {e}")),
                "T-only edition {label}: src/demo.rs must be a crate root"
            );
        }

        let (_tmp, modern_dir) =
            r5_build_bin_case("r5-t-only-2024", "edition = \"2024\"\n", &["src/demo.rs"]);
        let err = discover_crate_targets(&modern_dir)
            .expect_err("edition 2024 with only the legacy top layout must be not-found");
        assert!(err.contains("can't find `demo` bin"), "{err}");
        assert!(err.contains("src/bin/demo.rs"), "{err}");
    }

    #[test]
    fn r5_pathless_multi_match_legacy_chain_table() {
        // Codex R5 P1 #4 mandated parametrization of the zero/multi-match
        // edition-2015 legacy chain, each row pinned to real Cargo 1.95
        // metadata:
        //   MF          (main + flat)            -> src/main.rs
        //   MFT no-lib  (main + top + flat)      -> src/demo.rs
        //   MFL + lib   (main + top + flat+lib)  -> src/main.rs (top suppressed)
        //   B-only      (src/bin/main.rs)        -> src/bin/main.rs
        //   FN          (flat + nested)          -> ambiguity naming F then N
        type Row = (
            &'static str,
            &'static [&'static str],
            Option<&'static str>,
            Option<&'static str>,
        );
        let rows: &[Row] = &[
            (
                "MF",
                &["src/main.rs", "src/bin/demo.rs"],
                Some("src/main.rs"),
                None,
            ),
            (
                "MFT-no-lib",
                &["src/main.rs", "src/demo.rs", "src/bin/demo.rs"],
                Some("src/demo.rs"),
                None,
            ),
            (
                "MFL-with-lib",
                &[
                    "src/main.rs",
                    "src/demo.rs",
                    "src/lib.rs",
                    "src/bin/demo.rs",
                ],
                Some("src/main.rs"),
                None,
            ),
            (
                "B-only-bin-main",
                &["src/bin/main.rs"],
                Some("src/bin/main.rs"),
                None,
            ),
            (
                "FN-ambiguity",
                &["src/bin/demo.rs", "src/bin/demo/main.rs"],
                None,
                Some("`src/bin/demo.rs` and `src/bin/demo/main.rs`"),
            ),
        ];

        for (tag, files, want_path, want_err) in rows {
            let (_tmp, crate_dir) =
                r5_build_bin_case(&format!("r5-chain-{tag}"), "edition = \"2015\"\n", files);
            match (want_path, want_err) {
                (Some(suffix), None) => {
                    let targets = discover_crate_targets(&crate_dir)
                        .unwrap_or_else(|e| panic!("{tag}: expected resolution, got {e}"));
                    let bins = bin_targets(&targets);
                    assert_eq!(bins.len(), 1, "{tag}: exactly one bin target: {targets:?}");
                    assert!(
                        bins[0].path.ends_with(suffix),
                        "{tag}: expected {suffix}, got {}",
                        bins[0].path.display()
                    );
                    assert!(
                        explicit_file_is_crate_root(&crate_dir.join(suffix))
                            .unwrap_or_else(|e| panic!("{tag} explicit-file mode: {e}")),
                        "{tag}: {suffix} must classify as a crate root"
                    );
                }
                (None, Some(fragment)) => {
                    let err = discover_crate_targets(&crate_dir)
                        .expect_err(&format!("{tag}: expected ambiguity error"));
                    assert!(
                        err.contains(fragment),
                        "{tag}: error {err:?} does not contain {fragment:?}"
                    );
                }
                _ => panic!("{tag}: malformed table row"),
            }
        }
    }

    #[test]
    fn r5_absolutize_root_lexically_normalizes_without_symlinks() {
        // Codex R5 P1 #5: `--crate-root .` must become an absolute path so
        // the ancestor workspace walk works; normalization is lexical only.
        let cwd = std::env::current_dir().expect("current dir");
        assert_eq!(absolutize_root(Path::new(".")).expect("dot root"), cwd);
        assert_eq!(
            absolutize_root(Path::new("./a/../b")).expect("fold"),
            cwd.join("b")
        );
        assert_eq!(
            absolutize_root(Path::new("a/../../b")).expect("parent fold"),
            cwd.parent().expect("cwd has parent").join("b")
        );
        // Absolute paths pass through with lexical normalization.
        let absolute = cwd.join("x/../y");
        assert_eq!(absolutize_root(&absolute).expect("absolute"), cwd.join("y"));
    }

    #[test]
    fn r5_edition_workspace_pointer_and_orphan_fail_closed() {
        // Codex R5 P1 #5 unit coverage for the edition resolution layer.
        // Codex R6 P1 #3 corrected the precedence: a LITERAL or OMITTED
        // edition wins over a [package] workspace pointer; only
        // `edition.workspace = true` consults a workspace manifest. Cases
        // (a) and (d) still cover inherited-edition fail-closed behavior;
        // (b)/(c) were rewritten for the corrected ordering.

        // (a) Explicit `edition.workspace = true` together with
        // [package] workspace = "../custom-ws" is honored via the pointer
        // FIRST in the inheritance path: the pointed manifest declares
        // edition 2024, so an MF layout is the modern ambiguity.
        let pointer_modern = TempDir::new("r5-pkg-ws-pointer-2024");
        let p_root = pointer_modern.path();
        write(
            p_root,
            "custom-ws/Cargo.toml",
            b"[workspace]\nmembers = []\n\n[workspace.package]\nedition = \"2024\"\n",
        );
        let member = p_root.join("pkg");
        write(
            &member,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition.workspace = true\nworkspace = \"../custom-ws\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
        );
        write(&member, "src/main.rs", b"fn main() {}\n");
        write(&member, "src/bin/demo.rs", b"fn main() {}\n");
        let err = discover_crate_targets(&member)
            .expect_err("package.workspace pointer to edition 2024 must yield modern ambiguity");
        assert!(err.contains("`src/main.rs` and `src/bin/demo.rs`"), "{err}");

        // (b) Codex R6 P1 #3: an OMITTED edition defaults to 2015 and the
        // [package] workspace pointer is NOT consulted at all. The pointer
        // target is readable but has no [workspace.package].edition; that
        // must be irrelevant. With only src/main.rs and a package-named
        // path-less bin, the 2015 default resolves src/main.rs exactly.
        let pointer_no_ed = TempDir::new("r6-omitted-edition-ignores-pointer-no-ed");
        let n_root = pointer_no_ed.path();
        write(
            n_root,
            "custom-ws/Cargo.toml",
            b"[workspace]\nmembers = []\n",
        );
        let member_no_ed = n_root.join("pkg");
        write(
            &member_no_ed,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nworkspace = \"../custom-ws\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
        );
        write(&member_no_ed, "src/main.rs", b"fn main() {}\n");
        assert_eq!(
            paths(&member_no_ed),
            vec!["src/main.rs".to_string()],
            "omitted edition must default to 2015 and ignore the workspace pointer"
        );

        // (c) A DANGLING [package] workspace pointer with an omitted edition
        // is likewise never opened: the crate resolves on the 2015 default
        // instead of propagating a missing-manifest read error.
        let pointer_missing = TempDir::new("r6-omitted-edition-ignores-pointer-missing");
        let member_missing = pointer_missing.path().join("pkg");
        write(
            &member_missing,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nworkspace = \"../does-not-exist-ws\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
        );
        write(&member_missing, "src/main.rs", b"fn main() {}\n");
        assert_eq!(
            paths(&member_missing),
            vec!["src/main.rs".to_string()],
            "a missing pointer target must not be read when edition is omitted"
        );

        // (d) Orphan crate with edition.workspace = true and no workspace
        // manifest in the same file or any ancestor: explicit hard error.
        let orphan = TempDir::new("r5-orphan-edition-workspace");
        let orphan_dir = orphan.path().join("orphan");
        write(&orphan_dir, "Cargo.toml", INHERITED_EDITION_PKG_BIN_TOML);
        write(&orphan_dir, "src/main.rs", b"fn main() {}\n");
        let err = discover_crate_targets(&orphan_dir)
            .expect_err("orphan edition.workspace=true must fail closed");
        assert!(
            err.contains("edition.workspace = true but no readable [workspace.package].edition"),
            "{err}"
        );
    }

    #[test]
    fn pathless_legacy_top_level_demo_rs_resolves_without_lib() {
        // Codex R4 P1 #6 required case: edition 2015 (and the omitted
        // edition default) with the legacy top-level `src/demo.rs` layout
        // and no library target resolves it in both modes.
        for edition_line in ["edition = \"2015\"\n", ""] {
            let tag = if edition_line.is_empty() {
                "p7-legacy-top-omitted"
            } else {
                "p7-legacy-top-2015"
            };
            let tmp = TempDir::new(tag);
            let crate_dir = tmp.path().join("demo");
            let toml = format!(
                "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n{edition_line}autobins = false\n\n[[bin]]\nname = \"demo\"\n"
            );
            write(&crate_dir, "Cargo.toml", toml.as_bytes());
            write(&crate_dir, "src/demo.rs", b"fn main() {}\n");

            let targets = discover_crate_targets(&crate_dir).expect("legacy top resolves");
            assert!(
                targets
                    .iter()
                    .any(|t| t.kind == CrateTargetKind::Bin && t.path.ends_with("src/demo.rs")),
                "edition line {edition_line:?} must resolve src/demo.rs: {targets:?}"
            );
            assert!(
                explicit_file_is_crate_root(&crate_dir.join("src/demo.rs")).expect("file mode"),
                "src/demo.rs must be a crate root in explicit-file mode"
            );
        }

        // A library target suppresses the legacy top-level fallback: with
        // the implicit autolib src/lib.rs (default autolib=true) the same
        // src/demo.rs is not a bin candidate and the resolver reports
        // not-found for the src/bin spellings.
        let with_lib = TempDir::new("p7-legacy-top-with-lib");
        let with_lib_dir = with_lib.path().join("demo");
        write(
            &with_lib_dir,
            "Cargo.toml",
            PATHLESS_PKG_BIN_TOML.as_bytes(),
        );
        write(&with_lib_dir, "src/demo.rs", b"fn main() {}\n");
        write(&with_lib_dir, "src/lib.rs", b"pub fn x() {}\n");
        let err = discover_crate_targets(&with_lib_dir)
            .expect_err("legacy top is suppressed when a lib target exists");
        assert!(err.contains("can't find `demo` bin"), "{err}");
        assert!(err.contains("src/bin/demo.rs"), "{err}");

        // `autolib = false` with src/lib.rs present removes the implicit
        // lib target, so the top-level layout resolves again.
        let autolib_off = TempDir::new("p7-legacy-top-autolib-off");
        let autolib_off_dir = autolib_off.path().join("demo");
        let toml = b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2015\"\nautolib = false\nautobins = false\n\n[[bin]]\nname = \"demo\"\n";
        write(&autolib_off_dir, "Cargo.toml", toml);
        write(&autolib_off_dir, "src/demo.rs", b"fn main() {}\n");
        write(&autolib_off_dir, "src/lib.rs", b"pub fn x() {}\n");
        assert_eq!(paths(&autolib_off_dir), vec!["src/demo.rs".to_string()]);
    }

    #[test]
    fn pathless_edition_workspace_inheritance_is_resolved() {
        // Codex R4 P1 #6 recommended case: `edition.workspace = true`
        // inherits from the same-file [workspace.package] (root package +
        // workspace manifest) or the nearest ancestor workspace Cargo.toml.
        // Inherited 2024 keeps the modern ambiguity; inherited 2015 keeps
        // the legacy top-level fallback.

        // (w1) Same-file workspace.package edition = 2024.
        let same_file = TempDir::new("p7-ws-same-file");
        let root_pkg = same_file.path().join("demo");
        write(
            &root_pkg,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition.workspace = true\nautobins = false\n\n\
              [workspace]\nmembers = []\n\n[workspace.package]\nedition = \"2024\"\n\n[[bin]]\nname = \"demo\"\n",
        );
        write(&root_pkg, "src/main.rs", b"fn main() {}\n");
        write(&root_pkg, "src/bin/demo.rs", b"fn main() {}\n");
        let err = discover_crate_targets(&root_pkg)
            .expect_err("same-file inherited 2024 must use modern ambiguity");
        assert!(err.contains("cannot infer path for `demo` bin"), "{err}");
        assert!(err.contains("`src/main.rs` and `src/bin/demo.rs`"), "{err}");

        // (w2) Parent workspace at <tmp>/ws with edition 2024; member crate
        // at ws/crates/demo.
        let parent_modern = TempDir::new("p7-ws-parent-2024");
        let ws_root = parent_modern.path().join("ws");
        write(
            &ws_root,
            "Cargo.toml",
            b"[workspace]\nmembers = [\"crates/demo\"]\n\n[workspace.package]\nedition = \"2024\"\nversion = \"0.1.0\"\n",
        );
        let member = ws_root.join("crates/demo");
        write(
            &member,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nedition.workspace = true\nversion.workspace = true\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
        );
        write(&member, "src/main.rs", b"fn main() {}\n");
        write(&member, "src/bin/demo.rs", b"fn main() {}\n");
        let err = discover_crate_targets(&member)
            .expect_err("parent inherited 2024 must use modern ambiguity");
        assert!(err.contains("`src/main.rs` and `src/bin/demo.rs`"), "{err}");

        // (w3) Parent workspace edition = 2015 with the legacy top layout.
        let parent_legacy = TempDir::new("p7-ws-parent-2015");
        let ws15 = parent_legacy.path().join("ws");
        write(
            &ws15,
            "Cargo.toml",
            b"[workspace]\nmembers = [\"crates/demo\"]\n\n[workspace.package]\nedition = \"2015\"\n",
        );
        let member15 = ws15.join("crates/demo");
        write(
            &member15,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nedition.workspace = true\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
        );
        write(&member15, "src/demo.rs", b"fn main() {}\n");
        assert_eq!(paths(&member15), vec!["src/demo.rs".to_string()]);
    }

    #[test]
    fn pathless_package_named_bin_falls_back_to_flat_and_nested() {
        // Cargo matrix E/F: no src/main.rs -> exactly one bin layout wins.
        let flat_tmp = TempDir::new("p7-flat");
        let flat_dir = flat_tmp.path().join("demo");
        write(&flat_dir, "Cargo.toml", PATHLESS_PKG_BIN_TOML.as_bytes());
        write(&flat_dir, "src/bin/demo.rs", b"fn main() {}\n");
        assert_eq!(paths(&flat_dir), vec!["src/bin/demo.rs".to_string()]);

        let nested_tmp = TempDir::new("p7-nested");
        let nested_dir = nested_tmp.path().join("demo");
        write(&nested_dir, "Cargo.toml", PATHLESS_PKG_BIN_TOML.as_bytes());
        write(&nested_dir, "src/bin/demo/main.rs", b"fn main() {}\n");
        assert_eq!(paths(&nested_dir), vec!["src/bin/demo/main.rs".to_string()]);
    }

    #[test]
    fn pathless_bin_ambiguous_flat_and_nested_is_error_in_both_modes() {
        // Cargo matrix D/J: both candidates present -> hard resolution error.
        let tmp = TempDir::new("p7-ambiguous");
        let crate_dir = tmp.path().join("demo");
        write(&crate_dir, "Cargo.toml", PATHLESS_PKG_BIN_TOML.as_bytes());
        write(&crate_dir, "src/bin/demo.rs", b"fn main() {}\n");
        write(&crate_dir, "src/bin/demo/main.rs", b"fn main() {}\n");

        let err = discover_crate_targets(&crate_dir)
            .expect_err("ambiguous pathless bin must error in directory mode");
        assert!(err.contains("cannot infer path for `demo` bin"), "{err}");
        assert!(err.contains("src/bin/demo.rs"), "{err}");
        assert!(err.contains("src/bin/demo/main.rs"), "{err}");

        // File mode reaches the same resolver through the nearest manifest
        // and must propagate the error instead of classifying the file.
        let file_err = explicit_file_is_crate_root(&crate_dir.join("src/bin/demo.rs"))
            .expect_err("ambiguity must propagate in explicit-file mode");
        assert!(
            file_err.contains("cannot infer path for `demo` bin"),
            "{file_err}"
        );
    }

    #[test]
    fn pathless_bin_without_any_candidate_is_error() {
        // Cargo matrix G/K: zero candidates -> not-found resolution error.
        let tmp = TempDir::new("p7-none");
        let crate_dir = tmp.path().join("demo");
        write(&crate_dir, "Cargo.toml", PATHLESS_PKG_BIN_TOML.as_bytes());
        let err = discover_crate_targets(&crate_dir).expect_err("missing pathless bin must error");
        assert!(err.contains("can't find `demo` bin"), "{err}");
        assert!(err.contains("src/bin/demo.rs"), "{err}");
        assert!(err.contains("src/bin/demo/main.rs"), "{err}");
    }

    #[test]
    fn pathless_nonpackage_named_bin_uses_bin_layout_precedence() {
        // name="tool" != package "demo": src/main.rs is never the default;
        // flat then nested, with the same ambiguity rule.
        let toml = b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nautobins = false\n\n\
                     [[bin]]\nname = \"tool\"\n";
        let flat_tmp = TempDir::new("p7-tool-flat");
        let flat_dir = flat_tmp.path().join("demo");
        write(&flat_dir, "Cargo.toml", toml);
        write(&flat_dir, "src/bin/tool.rs", b"fn main() {}\n");
        assert_eq!(paths(&flat_dir), vec!["src/bin/tool.rs".to_string()]);

        let nested_tmp = TempDir::new("p7-tool-nested");
        let nested_dir = nested_tmp.path().join("demo");
        write(&nested_dir, "Cargo.toml", toml);
        write(&nested_dir, "src/bin/tool/main.rs", b"fn main() {}\n");
        assert_eq!(paths(&nested_dir), vec!["src/bin/tool/main.rs".to_string()]);

        let amb_tmp = TempDir::new("p7-tool-amb");
        let amb_dir = amb_tmp.path().join("demo");
        write(&amb_dir, "Cargo.toml", toml);
        write(&amb_dir, "src/bin/tool.rs", b"fn main() {}\n");
        write(&amb_dir, "src/bin/tool/main.rs", b"fn main() {}\n");
        let err = discover_crate_targets(&amb_dir).expect_err("tool ambiguity errors");
        assert!(err.contains("cannot infer path for `tool` bin"), "{err}");
    }

    #[test]
    fn pathless_lib_table_defaults_to_src_lib_and_errors_when_missing() {
        // Cargo matrix L/M: an explicit [lib] without path defaults to
        // src/lib.rs; missing is a hard error even with autolib=false.
        let toml = b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nautolib = false\n\n[lib]\n";
        let ok_tmp = TempDir::new("p7-lib-ok");
        let ok_dir = ok_tmp.path().join("demo");
        write(&ok_dir, "Cargo.toml", toml);
        write(&ok_dir, "src/lib.rs", b"pub fn x() {}\n");
        let targets = discover_crate_targets(&ok_dir).expect("pathless [lib] resolves");
        assert!(
            targets
                .iter()
                .any(|t| t.kind == CrateTargetKind::Lib && t.path.ends_with("src/lib.rs")),
            "src/lib.rs must be the lib target: {targets:?}"
        );

        let missing_tmp = TempDir::new("p7-lib-missing");
        let missing_dir = missing_tmp.path().join("demo");
        write(&missing_dir, "Cargo.toml", toml);
        let err =
            discover_crate_targets(&missing_dir).expect_err("missing pathless [lib] must error");
        assert!(err.contains("can't find library `demo`"), "{err}");
        assert!(err.contains("src/lib.rs"), "{err}");
    }

    #[test]
    fn pathless_package_named_bin_matrix_with_and_without_lib() {
        // The exact CLI-required matrix at the resolver level: autobins=false
        // + pathless [[bin]] name="<pkg>" resolves src/main.rs both with and
        // without src/lib.rs, in directory and explicit-file modes.
        for with_lib in [true, false] {
            let tmp = TempDir::new(if with_lib {
                "p7-matrix-with-lib"
            } else {
                "p7-matrix-no-lib"
            });
            let crate_dir = tmp.path().join("demo");
            write(&crate_dir, "Cargo.toml", PATHLESS_PKG_BIN_TOML.as_bytes());
            write(&crate_dir, "src/main.rs", b"fn main() {}\n");
            if with_lib {
                write(&crate_dir, "src/lib.rs", b"pub fn x() {}\n");
            }

            let targets = discover_crate_targets(&crate_dir).expect("directory mode");
            assert!(
                targets
                    .iter()
                    .any(|t| { t.kind == CrateTargetKind::Bin && t.path.ends_with("src/main.rs") }),
                "with_lib={with_lib}: directory mode must include src/main.rs: {targets:?}"
            );
            if with_lib {
                assert!(
                    targets
                        .iter()
                        .any(|t| t.kind == CrateTargetKind::Lib && t.path.ends_with("src/lib.rs")),
                    "with_lib=true must also include src/lib.rs: {targets:?}"
                );
            } else {
                assert!(
                    !targets.iter().any(|t| t.kind == CrateTargetKind::Lib),
                    "with_lib=false must not invent a lib target: {targets:?}"
                );
            }

            assert!(
                explicit_file_is_crate_root(&crate_dir.join("src/main.rs")).expect("file mode"),
                "with_lib={with_lib}: explicit-file mode must classify src/main.rs as root"
            );
        }
    }

    #[test]
    fn r6_literal_edition_precedes_package_workspace_pointer() {
        // Codex R6 P1 #3, pinned against real Cargo 1.95 `cargo metadata`
        // (probe fixture /tmp/r6-p1-probe/e3): a member under a workspace
        // root carries `workspace = ".."` and a LITERAL `edition = "2015"`
        // while the workspace declares edition 2024. The literal must win;
        // with only the legacy top-level src/demo.rs present (no
        // src/main.rs), the 2015 legacy chain resolves src/demo.rs. The old
        // pointer-first ordering inherited 2024 and failed not-found.
        let tmp = TempDir::new("r6-p1-3-literal-beats-pointer");
        let ws_root = tmp.path().join("ws");
        write(
            &ws_root,
            "Cargo.toml",
            b"[workspace]\nmembers = [\"demo\"]\n\n[workspace.package]\nedition = \"2024\"\n",
        );
        let member = ws_root.join("demo");
        write(
            &member,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2015\"\nworkspace = \"..\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
        );
        write(&member, "src/demo.rs", b"fn main() {}\n");

        assert_eq!(paths(&member), vec!["src/demo.rs".to_string()]);
        assert!(
            explicit_file_is_crate_root(&member.join("src/demo.rs")).expect("file mode"),
            "src/demo.rs is the resolved root under the literal 2015 edition"
        );
    }

    #[test]
    fn r6_nearest_workspace_only_for_inherited_edition() {
        // Codex R6 P1 #4, pinned against real Cargo 1.95 (probe fixture
        // /tmp/r6-p1-probe/e4: `cargo metadata` rc=101 "`workspace.package.edition`
        // was not defined"): an OUTER workspace declares edition 2015, but
        // the NEAREST ancestor [workspace] (inner/) has no
        // [workspace.package].edition. `edition.workspace = true` must fail
        // closed against the nearest manifest only and must NOT walk to the
        // outer workspace and silently inherit 2015.
        let tmp = TempDir::new("r6-p1-4-nearest-only");
        let outer = tmp.path().join("outer");
        write(
            &outer,
            "Cargo.toml",
            b"[workspace]\nmembers = [\"inner\"]\n\n[workspace.package]\nedition = \"2015\"\n",
        );
        let inner = outer.join("inner");
        write(&inner, "Cargo.toml", b"[workspace]\nmembers = [\"demo\"]\n");
        let member = inner.join("demo");
        write(&member, "Cargo.toml", INHERITED_EDITION_PKG_BIN_TOML);
        write(&member, "src/main.rs", b"fn main() {}\n");

        let err = discover_crate_targets(&member)
            .expect_err("nearest workspace lacking edition must be a hard error");
        assert!(
            err.contains("nearest workspace manifest")
                && err.contains("inner/Cargo.toml")
                && err.contains("[workspace.package].edition"),
            "error must name the nearest inner workspace and its missing edition: {err}"
        );
    }

    #[test]
    fn r6_pathless_bin_symlinked_nested_dir_is_not_a_candidate() {
        // Codex R6 P1 #2 exact case, pinned against real Cargo 1.95 metadata
        // (probe fixture /tmp/r6-p1-probe/case2): edition 2015,
        // autobins=false, path-less package-named [[bin]] demo; both
        // src/main.rs and the legacy top-level src/demo.rs exist;
        // src/bin/demo is a SYMLINK to an outside directory containing
        // main.rs. Cargo's non-following file_type().is_dir() classification
        // excludes the symlinked nested candidate, leaving exactly
        // src/main.rs as the one inferred match. The old code followed the
        // link, saw main + nested (+legacy), and the zero/>=2 branch ran the
        // 2015 legacy chain to wrongly return src/demo.rs.

        let tmp = TempDir::new("r6-p1-2-symlink-nested");
        let crate_dir = tmp.path().join("demo");
        let outside = tmp.path().join("outside_target");
        write(
            &outside,
            "main.rs",
            b"fn main() { println!(\"outside\"); }\n",
        );
        write(
            &crate_dir,
            "Cargo.toml",
            PATHLESS_PKG_BIN_TOML_2015.as_bytes(),
        );
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        write(&crate_dir, "src/demo.rs", b"fn main() {}\n");
        fs::create_dir_all(crate_dir.join("src/bin")).expect("create src/bin");
        symlink(&outside, crate_dir.join("src/bin/demo")).expect("symlink src/bin/demo");

        let targets = discover_crate_targets(&crate_dir).expect("resolves src/main.rs");
        let bins = bin_targets(&targets);
        assert_eq!(bins.len(), 1, "exactly one bin target: {targets:?}");
        assert!(
            bins[0].path.ends_with("src/main.rs"),
            "symlinked nested dir must not be followed; expected src/main.rs, got {}",
            bins[0].path.display()
        );
        assert!(
            explicit_file_is_crate_root(&crate_dir.join("src/main.rs")).expect("file mode"),
            "src/main.rs is the resolved root"
        );
        assert!(
            !explicit_file_is_crate_root(&crate_dir.join("src/demo.rs")).expect("file mode"),
            "src/demo.rs must NOT be selected via the legacy chain"
        );
        let linked_main = crate_dir.join("src/bin/demo/main.rs");
        assert!(
            !explicit_file_is_crate_root(&linked_main).expect("file mode"),
            "the symlink-reachable nested main.rs is not a crate root"
        );
    }

    #[test]
    fn r6_autobin_scan_skips_symlinked_dir_but_keeps_symlinked_flat_rs() {
        // Codex R6 P1 #2 second site: the implicit src/bin scan must mirror
        // Cargo's infer_any (targets.rs:744). A symlink at src/bin/<name>
        // to a directory is skipped (non-following is_dir), while a
        // symlinked flat src/bin/tool.rs to a real file IS discovered (the
        // .rs extension branch follows the link when the root is opened).
        // Pinned with real cargo metadata (probes V3/V6 under
        // /tmp/r6-p1-probe).

        let tmp = TempDir::new("r6-p1-2-autobin-symlinks");
        let root = tmp.path();
        let crate_dir = root.join("demo");
        write(root, "outside_dir/main.rs", b"fn main() {}\n");
        write(root, "outside_tool.rs", b"fn main() {}\n");
        let outside_dir = root.join("outside_dir");
        let outside_file = root.join("outside_tool.rs");
        write(
            &crate_dir,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2015\"\n",
        );
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        fs::create_dir_all(crate_dir.join("src/bin")).expect("create src/bin");
        symlink(&outside_dir, crate_dir.join("src/bin/nestedlink")).expect("dir symlink");
        symlink(&outside_file, crate_dir.join("src/bin/tool.rs")).expect("file symlink");

        let mut found = paths(&crate_dir);
        found.sort();
        assert_eq!(
            found,
            vec!["src/bin/tool.rs".to_string(), "src/main.rs".to_string(),],
            "symlinked dir target skipped; symlinked flat .rs kept: {found:?}"
        );
    }

    // ---- Codex R7 P1 #1: Cargo 1.95 workspace.exclude/members precedence ----

    // ---- Codex R7/R8 P1 #1: Cargo 1.95 literal is_excluded prefix rule ----

    #[test]
    fn r8_ancestor_workspace_applies_uses_cargo_literal_prefix_rule() {
        // Direct table-driven pin of `ancestor_workspace_applies` against the
        // exact Cargo 1.95 `WorkspaceRootConfig::is_excluded` rule
        // (workspace.rs:2169): literal component-wise normalized prefixes,
        // NO glob expansion during the ancestor root walk. The paths below do
        // not need to exist because the comparison is purely lexical.
        let ws_root = Path::new("/tmp/r8-unit-literal-ws");
        let inner_dir = ws_root.join("inner");
        let crates_demo_manifest = ws_root.join("inner/crates/demo/Cargo.toml");

        // Headline R8 case (E): inner `members = ["crates/*"]` (glob) plus
        // literal `exclude = ["crates/demo"]`. The glob member does NOT
        // prefix-match `crates/demo` (the `*` is a literal component), but
        // the literal exclude does -> the inner workspace is excluded.
        let e_inner = parse_workspace_table(
            "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/demo\"]\n",
        );
        assert!(
            !ancestor_workspace_applies(&e_inner, &inner_dir, &crates_demo_manifest),
            "glob members must not claim crates/demo; literal exclude must"
        );

        // d1: a glob in `exclude = ["crates/*"]` alone does NOT exclude
        // `crates/demo` during the root walk -> the inner workspace applies.
        let d1_inner = parse_workspace_table("[workspace]\nexclude = [\"crates/*\"]\n");
        assert!(
            ancestor_workspace_applies(&d1_inner, &inner_dir, &crates_demo_manifest),
            "a glob exclude is compared literally and must not match"
        );

        // d2/d3: a LITERAL `members = ["crates/demo"]` prefix hits and beats
        // the glob `exclude = ["crates/*"]` -> the inner workspace applies.
        let d2_inner = parse_workspace_table(
            "[workspace]\nmembers = [\"crates/demo\"]\nexclude = [\"crates/*\"]\n\n\
             [workspace.package]\nedition = \"2015\"\n",
        );
        assert!(
            ancestor_workspace_applies(&d2_inner, &inner_dir, &crates_demo_manifest),
            "literal members must beat a glob exclude"
        );

        // Plain directory exclude covers descendant packages component-wise.
        let c_inner = parse_workspace_table("[workspace]\nexclude = [\"sub\"]\n");
        assert!(
            !ancestor_workspace_applies(
                &c_inner,
                &inner_dir,
                &ws_root.join("inner/sub/demo/Cargo.toml")
            ),
            "exclude = [\"sub\"] must cover sub/demo/Cargo.toml"
        );
        // ...but not a component-wise prefix lookalike (`subx`).
        assert!(
            ancestor_workspace_applies(
                &c_inner,
                &inner_dir,
                &ws_root.join("inner/subx/demo/Cargo.toml")
            ),
            "exclude = [\"sub\"] must not match the sibling component `subx`"
        );

        // A plain exact member prefix claims the package (case a/b style).
        let plain_member =
            parse_workspace_table("[workspace]\nmembers = [\"demo\"]\nexclude = [\"demo\"]\n");
        assert!(ancestor_workspace_applies(
            &plain_member,
            &inner_dir,
            &ws_root.join("inner/demo/Cargo.toml")
        ));

        // No members/exclude hits -> the ancestor is the nearest applicable ws.
        let empty = parse_workspace_table("[workspace]\n");
        assert!(ancestor_workspace_applies(
            &empty,
            &inner_dir,
            &crates_demo_manifest
        ));

        // `./` and trailing `/` spellings normalize to the same literal prefix.
        let dotted = parse_workspace_table("[workspace]\nexclude = [\"./crates/demo/\"]\n");
        assert!(!ancestor_workspace_applies(
            &dotted,
            &inner_dir,
            &crates_demo_manifest
        ));
    }

    /// Build one R7 nested workspace-exclude matrix tree. Every member uses
    /// the edition-inheriting path-less package-named bin with the M+F+T
    /// layout (`src/main.rs`, `src/bin/demo.rs`, `src/demo.rs`): a modern
    /// inherited edition yields the M/F ambiguity error, while the 2015
    /// legacy chain resolves `src/demo.rs` exactly. Returns the member dir.
    fn r7_write_nested_case(
        tmp: &TempDir,
        outer_toml: &[u8],
        inner_rel: &str,
        inner_toml: Option<&[u8]>,
        member_rel: &str,
    ) -> PathBuf {
        let root = tmp.path();
        write(root, "Cargo.toml", outer_toml);
        if let Some(inner) = inner_toml {
            write(root, &format!("{inner_rel}/Cargo.toml"), inner);
        }
        let member = root.join(member_rel);
        write(&member, "Cargo.toml", INHERITED_EDITION_PKG_BIN_TOML);
        write(&member, "src/main.rs", b"fn main() {}\n");
        write(&member, "src/bin/demo.rs", b"fn main() {}\n");
        write(&member, "src/demo.rs", b"fn main() {}\n");
        member
    }

    const R7_OUTER_2024_DEMO: &[u8] =
        b"[workspace]\nmembers = [\"inner/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n";
    const R7_OUTER_2015_DEMO: &[u8] =
        b"[workspace]\nmembers = [\"inner/demo\"]\n\n[workspace.package]\nedition = \"2015\"\n";
    const R7_OUTER_2024_SUB: &[u8] =
        b"[workspace]\nmembers = [\"inner/sub/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n";
    const R7_OUTER_2024_CRATES: &[u8] =
        b"[workspace]\nmembers = [\"inner/crates/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n";

    #[test]
    fn r7_workspace_exclude_members_precedence_matrix() {
        // (a) Outer ws includes `inner/demo` @2024; the inner ws excludes
        // plain `demo` and omits edition. The excluding inner ws is skipped
        // and the outer 2024 edition drives the modern M/F ambiguity.
        let a = TempDir::new("r7-a-exclude-plain");
        let a_member = r7_write_nested_case(
            &a,
            R7_OUTER_2024_DEMO,
            "inner",
            Some(b"[workspace]\nexclude = [\"demo\"]\n"),
            "inner/demo",
        );
        let err = discover_crate_targets(&a_member)
            .expect_err("(a) must inherit outer 2024 and hit the modern ambiguity");
        assert!(
            err.contains("`src/main.rs` and `src/bin/demo.rs`"),
            "(a) expected outer-2024 M/F ambiguity, got: {err}"
        );
        assert!(
            !err.contains("has no [workspace.package].edition"),
            "(a) must skip the edition-less excluding inner ws: {err}"
        );

        // (b) Inner ws lists `members = [\"demo\"]` AND
        // `exclude = [\"demo\"]` with no edition. `members` wins, so the
        // inner ws is selected and its missing edition is a hard error
        // (R6 P1 #4 intact); the outer 2015 must NOT be consulted.
        let b = TempDir::new("r7-b-members-beats-exclude");
        let b_member = r7_write_nested_case(
            &b,
            R7_OUTER_2015_DEMO,
            "inner",
            Some(b"[workspace]\nmembers = [\"demo\"]\nexclude = [\"demo\"]\n"),
            "inner/demo",
        );
        let err = discover_crate_targets(&b_member)
            .expect_err("(b) members precedence selects the edition-less inner ws");
        assert!(err.contains("nearest workspace manifest"), "(b) {err}");
        assert!(
            err.contains("inner/Cargo.toml"),
            "(b) names inner manifest: {err}"
        );
        assert!(err.contains("[workspace.package].edition"), "(b) {err}");

        // (c) Inner ws `exclude = [\"sub\"]` excludes the descendant package
        // at `inner/sub/demo` via directory-prefix; skip to outer @2024.
        let c = TempDir::new("r7-c-exclude-dir-prefix");
        let c_member = r7_write_nested_case(
            &c,
            R7_OUTER_2024_SUB,
            "inner",
            Some(b"[workspace]\nexclude = [\"sub\"]\n"),
            "inner/sub/demo",
        );
        let err = discover_crate_targets(&c_member)
            .expect_err("(c) descendant of an excluded dir must skip inner");
        assert!(
            err.contains("`src/main.rs` and `src/bin/demo.rs`"),
            "(c) expected outer-2024 M/F ambiguity, got: {err}"
        );

        // (d1) A GLOB in `exclude = ["crates/*"]` is NOT expanded during
        // Cargo 1.95's nearest-root `is_excluded` literal prefix walk: the
        // literal component `*` does not prefix-match `crates/demo`, so the
        // edition-less inner workspace APPLIES and its missing edition is a
        // hard error naming the inner manifest (real `cargo metadata` 1.95
        // rc101: "`workspace.package.edition` was not defined"). The outer
        // 2024 must NOT be consulted (Codex R8 P1 #1; this reverses the R8
        // glob-expansion expectation).
        let d1 = TempDir::new("r8-d1-glob-exclude-literal");
        let d1_member = r7_write_nested_case(
            &d1,
            R7_OUTER_2024_CRATES,
            "inner",
            Some(b"[workspace]\nexclude = [\"crates/*\"]\n"),
            "inner/crates/demo",
        );
        let err = discover_crate_targets(&d1_member)
            .expect_err("(d1) literal glob exclude must not skip the edition-less inner ws");
        assert!(
            err.contains("inner/Cargo.toml") && err.contains("[workspace.package].edition"),
            "(d1) must fail against the inner manifest only, got: {err}"
        );

        // (d2) `members = [\"crates/demo\"]` overrides
        // `exclude = [\"crates/*\"]`; the inner ws declares edition 2015, so
        // the legacy chain resolves the top-level `src/demo.rs` exactly
        // (proving the INNER workspace and its edition were selected).
        let d2 = TempDir::new("r7-d2-members-overrides-glob");
        let d2_member = r7_write_nested_case(
            &d2,
            R7_OUTER_2024_CRATES,
            "inner",
            Some(
                b"[workspace]\nmembers = [\"crates/demo\"]\nexclude = [\"crates/*\"]\n\n\
                  [workspace.package]\nedition = \"2015\"\n",
            ),
            "inner/crates/demo",
        );
        assert_eq!(
            paths(&d2_member),
            vec!["src/demo.rs".to_string()],
            "(d2) explicit members must beat the glob exclude and select inner 2015"
        );

        // (d3) Same members-over-glob precedence but the inner ws has no
        // edition: selecting inner is a hard missing-edition error rather
        // than falling through to the outer 2024.
        let d3 = TempDir::new("r7-d3-members-overrides-glob-no-ed");
        let d3_member = r7_write_nested_case(
            &d3,
            R7_OUTER_2024_CRATES,
            "inner",
            Some(b"[workspace]\nmembers = [\"crates/demo\"]\nexclude = [\"crates/*\"]\n"),
            "inner/crates/demo",
        );
        let err = discover_crate_targets(&d3_member)
            .expect_err("(d3) members precedence selects edition-less inner");
        assert!(
            err.contains("inner/Cargo.toml") && err.contains("[workspace.package].edition"),
            "(d3) must fail against the inner manifest only: {err}"
        );
    }

    #[test]
    fn r8_headline_glob_members_literal_exclude_inherits_outer_2024() {
        // The exact Codex R8 P1 #1 headline, cross-checked against real Cargo
        // 1.95 (`cargo metadata --no-deps` on /tmp/r8p1-truth/E*): the outer
        // workspace literally lists `inner/crates/demo` with edition 2024; the
        // inner workspace declares a GLOB `members = ["crates/*"]` and a
        // LITERAL `exclude = ["crates/demo"]` with no edition. Cargo's
        // literal `is_excluded` skips the inner workspace (the glob member
        // does not prefix-match `crates/demo`; the literal exclude does), so
        // the member inherits the outer 2024 edition.
        let inner_toml = b"[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/demo\"]\n";

        // Ambiguity variant (M + F bare files): inherited 2024 drives the
        // modern M/F ambiguity error naming src/main.rs and src/bin/demo.rs.
        let amb = TempDir::new("r8-e-amb-glob-members-lit-exclude");
        let amb_member = r7_write_nested_case(
            &amb,
            R7_OUTER_2024_CRATES,
            "inner",
            Some(inner_toml),
            "inner/crates/demo",
        );
        let err = discover_crate_targets(&amb_member)
            .expect_err("E-amb must inherit outer 2024 and hit the modern M/F ambiguity");
        assert!(
            err.contains("`src/main.rs` and `src/bin/demo.rs`"),
            "E-amb expected outer-2024 M/F ambiguity, got: {err}"
        );
        assert!(
            !err.contains("[workspace.package].edition"),
            "E-amb must skip the edition-less inner workspace: {err}"
        );

        // Clean variant: only src/main.rs carrying the required forbid
        // attribute -> exactly that one root resolves.
        let clean = TempDir::new("r8-e-clean-glob-members-lit-exclude");
        let root = clean.path();
        write(root, "Cargo.toml", R7_OUTER_2024_CRATES);
        write(root, "inner/Cargo.toml", inner_toml);
        let member = root.join("inner/crates/demo");
        write(&member, "Cargo.toml", INHERITED_EDITION_PKG_BIN_TOML);
        write(
            &member,
            "src/main.rs",
            b"#![forbid(unsafe_code)]\n\nfn main() {}\n",
        );
        let targets =
            discover_crate_targets(&member).expect("E-clean resolves the single main bin");
        let rel = target_rel_paths(&member, &targets);
        assert_eq!(
            rel,
            vec!["src/main.rs".to_string()],
            "E-clean targets: {rel:?}"
        );
        assert!(
            explicit_file_is_crate_root(&member.join("src/main.rs")).expect("main is a root"),
            "E-clean src/main.rs must be classified as a crate root"
        );
    }

    // ---- Codex R7 P1 #2: explicit-file walk starts from the lexical path ----

    #[cfg(unix)]
    #[test]
    fn r7_explicit_symlink_outside_package_uses_lexical_manifest_walk() {
        let tmp = TempDir::new("r7-symlink-outside");
        let root = tmp.path();
        let crate_dir = root.join("demo");
        write(&crate_dir, "Cargo.toml", DEMO_PKG_TOML);
        // The real binary implementation lives OUTSIDE the package tree.
        write(
            root,
            "shared/tool_impl.rs",
            b"#![forbid(unsafe_code)]\n\nfn main() {}\n",
        );
        fs::create_dir_all(crate_dir.join("src/bin")).expect("create src/bin");
        let link = crate_dir.join("src/bin/tool.rs");
        // From `demo/src/bin/`, three `..` reach the temp root, then shared/.
        symlink("../../../shared/tool_impl.rs", &link).expect("create outside-target symlink");
        assert!(
            link.symlink_metadata()
                .expect("lstat link")
                .file_type()
                .is_symlink(),
            "fixture must be a symlink"
        );

        // The supplied symlink path is inside demo/: the lexical walk finds
        // demo/Cargo.toml and canonical identity matches the resolved flat bin.
        assert!(
            explicit_file_is_crate_root(&link).expect("lexical walk + canonical match"),
            "symlinked src/bin/tool.rs pointing outside the package must be a crate root"
        );

        // The out-of-tree target file named directly has no Cargo.toml above
        // it (root/shared is not a package) and is not a conventional root
        // name, so it is not classified as a root on its own.
        let outside_target = root.join("shared/tool_impl.rs");
        assert!(
            !explicit_file_is_crate_root(&outside_target).expect("outside target classification"),
            "the out-of-tree symlink target alone is not a crate root"
        );
    }

    // ---- Codex R8 P1 #2: canonical ancestry fallback for a directory alias ----

    #[cfg(unix)]
    #[test]
    fn r8_directory_symlink_alias_above_package_canonical_fallback() {
        let tmp = TempDir::new("r8-alias-dir-symlink");
        let root = tmp.path();
        let demo = root.join("demo");
        write(&demo, "Cargo.toml", DEMO_PKG_TOML);
        // The real flat bin exists (content need not carry forbid for the
        // classification unit; the CLI test enforces the policy end to end).
        write(&demo, "src/bin/tool.rs", b"fn main() {}\n");
        // `alias` is a directory symlink OUTSIDE demo pointing at
        // demo/src/bin. There is no Cargo.toml above `alias` on the lexical
        // ancestry (the temp root holds only demo/ and the alias link).
        symlink(demo.join("src/bin"), root.join("alias")).expect("alias -> demo/src/bin");

        let alias_tool = root.join("alias/tool.rs");
        assert!(
            explicit_file_is_crate_root(&alias_tool)
                .expect("canonical fallback finds demo's tool target"),
            "alias/tool.rs must be classified as demo's crate root via canonical ancestry"
        );

        // Control: the real path resolves to the same discovered flat bin.
        assert!(
            explicit_file_is_crate_root(&demo.join("src/bin/tool.rs"))
                .expect("real path classifies"),
            "demo/src/bin/tool.rs is a crate root"
        );

        // The R6 symlinked nested-bin case stays non-root through the new
        // fallback: `src/bin/demo -> outside_target/` with outside/main.rs
        // that is not a discovered target must remain `false`.
        let outside = root.join("outside_target");
        write(&outside, "main.rs", b"fn main() {}\n");
        let nested_link_dir = demo.join("src/bin/demo");
        symlink(&outside, &nested_link_dir).expect("src/bin/demo -> outside_target");
        let linked_main = nested_link_dir.join("main.rs");
        assert!(
            !explicit_file_is_crate_root(&linked_main)
                .expect("r6 linked nested main classification"),
            "the symlink-reachable outside main.rs is not a discovered crate target"
        );
    }

    // ---- Codex R9 P1 #1: a found manifest gates the legacy layout heuristic ----

    #[cfg(unix)]
    #[test]
    fn r9_p1_1_autobins_false_symlinked_main_heuristic_gated() {
        let tmp = TempDir::new("r9-p1-1-heuristic-gate");
        let root = tmp.path();
        let demo = root.join("demo");
        // autobins = false with no explicit [[bin]]: the ONLY Cargo target is
        // the library src/lib.rs.
        write(
            &demo,
            "Cargo.toml",
            b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\nautobins = false\n",
        );
        write(
            &demo,
            "src/lib.rs",
            b"#![forbid(unsafe_code)]\n\npub fn add(a: u32, b: u32) -> u32 { a + b }\n",
        );
        // src/main.rs is a symlink to an implementation OUTSIDE the package;
        // the shared/ tree carries no Cargo.toml.
        write(root, "shared/main.rs", b"fn main() {}\n");
        symlink("../../shared/main.rs", demo.join("src/main.rs"))
            .expect("demo/src/main.rs -> ../../shared/main.rs");

        // The lexical walk finds demo/Cargo.toml and reports Some(false) (its
        // target set is only src/lib.rs); the canonical-parent and full
        // canonical walks land in manifest-less shared/. saw_manifest must
        // gate the src/main.rs heuristic -> Ok(false), never the old true.
        let supplied = demo.join("src/main.rs");
        assert!(
            !explicit_file_is_crate_root(&supplied).expect("classification ok"),
            "an unlisted symlinked src/main.rs under autobins=false must not be a crate root"
        );

        // The library remains the single real root and the only discovered
        // target.
        assert!(
            explicit_file_is_crate_root(&demo.join("src/lib.rs")).expect("lib classification"),
            "demo/src/lib.rs remains the crate root"
        );
        assert_eq!(paths(&demo), vec!["src/lib.rs".to_string()]);
    }

    // ---- Codex R9 P1 #2: raw (non-normalized) `..` prefix comparison ----

    #[test]
    fn r9_p1_2_dotdot_exclude_compared_raw_like_cargo() {
        // Direct table-driven pin of `ancestor_workspace_applies` against the
        // exact Cargo 1.95 `is_excluded` raw comparison
        // (workspace.rs:2173/2178), cross-checked with live
        // `cargo metadata --no-deps` on /tmp/r9p1-truth/{F,K,L,M,N}-*. The
        // synthetic paths need not exist because the comparison is lexical.
        let ws_root = Path::new("/tmp/r9-unit-dotdot-ws");
        let inner_dir = ws_root.join("inner");
        let demo_manifest = ws_root.join("inner/crates/demo/Cargo.toml");

        // `crates/../crates/demo` retains its literal ParentDir component
        // under the raw starts_with and does NOT prefix-match
        // `crates/demo/Cargo.toml` -> the inner workspace APPLIES (real cargo
        // F/K: demo inherits inner edition 2015 and resolves src/demo.rs).
        let dotdot_exclude = parse_workspace_table(
            "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/../crates/demo\"]\n\n\
             [workspace.package]\nedition = \"2015\"\n",
        );
        assert!(
            ancestor_workspace_applies(&dotdot_exclude, &inner_dir, &demo_manifest),
            "a literal `..` in an exclude entry must not fold and must not exclude"
        );

        // The same `..` spelling in a members entry does not claim either;
        // the glob exclude `crates/*` is a literal `*` component and misses,
        // so the workspace still applies.
        let dotdot_member = parse_workspace_table(
            "[workspace]\nmembers = [\"crates/../crates/demo\"]\nexclude = [\"crates/*\"]\n",
        );
        assert!(
            ancestor_workspace_applies(&dotdot_member, &inner_dir, &demo_manifest),
            "a literal `..` members entry does not prefix-match; no exclude hit -> applies"
        );

        // Control: a plain literal exclude still excludes the package.
        let plain_exclude = parse_workspace_table(
            "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/demo\"]\n",
        );
        assert!(
            !ancestor_workspace_applies(&plain_exclude, &inner_dir, &demo_manifest),
            "a plain crates/demo exclude must still exclude"
        );

        // `./crates/demo/` still matches because Rust 1.95's Components drops
        // the literal CurDir (live cargo L: the inner ws is skipped -> outer
        // 2024). This pins that the R8 `./` spelling behavior is preserved by
        // the raw comparison.
        let dotslash_exclude =
            parse_workspace_table("[workspace]\nexclude = [\"./crates/demo/\"]\n");
        assert!(
            !ancestor_workspace_applies(&dotslash_exclude, &inner_dir, &demo_manifest),
            "./crates/demo/ must still prefix-match (CurDir is ignored by starts_with)"
        );
    }

    #[test]
    fn r9_p1_2_dotdot_exclude_nested_tree_inherits_inner_2015() {
        // Full prescribed R9 P1 #2 tree, identical to the real-cargo truth
        // fixture /tmp/r9p1-truth/F-dotdot (cargo metadata 1.95 via the
        // member manifest: demo edition = 2015, bin `demo` ->
        // src/demo.rs, workspace_root = inner). The raw `..` exclude must not
        // skip the inner 2015 workspace; the edition-2015 legacy chain then
        // rescues the path-less package-named bin (M + F + T layout) to the
        // top-level src/demo.rs exactly as in R7 case d2.
        let tmp = TempDir::new("r9-p1-2-dotdot-tree");
        let root = tmp.path();
        write(
            root,
            "Cargo.toml",
            b"[workspace]\nmembers = [\"inner/crates/demo\"]\n\n[workspace.package]\nedition = \"2024\"\n",
        );
        write(
            root,
            "inner/Cargo.toml",
            b"[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/../crates/demo\"]\n\n\
              [workspace.package]\nedition = \"2015\"\n",
        );
        let member = root.join("inner/crates/demo");
        write(&member, "Cargo.toml", INHERITED_EDITION_PKG_BIN_TOML);
        write(&member, "src/main.rs", b"fn main() {}\n");
        write(&member, "src/bin/demo.rs", b"fn main() {}\n");
        write(
            &member,
            "src/demo.rs",
            b"#![forbid(unsafe_code)]\n\nfn main() {}\n",
        );

        assert_eq!(
            paths(&member),
            vec!["src/demo.rs".to_string()],
            "the dotdot exclude must leave inner 2015 selected and resolve src/demo.rs"
        );
        assert!(
            explicit_file_is_crate_root(&member.join("src/demo.rs")).expect("demo.rs root"),
            "the resolved legacy root src/demo.rs is a crate root"
        );
    }

    // ---- Codex R9 P1 #3: combined directory alias + file symlink ----

    #[cfg(unix)]
    #[test]
    fn r9_p1_3_combined_directory_alias_and_file_symlink_rescued() {
        let tmp = TempDir::new("r9-p1-3-combined-alias");
        let root = tmp.path();
        let demo = root.join("demo");
        write(&demo, "Cargo.toml", DEMO_PKG_TOML);
        // The flat bin file is itself a symlink to an out-of-tree impl.
        write(root, "shared/tool_impl.rs", b"fn main() {}\n");
        fs::create_dir_all(demo.join("src/bin")).expect("create demo/src/bin");
        symlink("../../../shared/tool_impl.rs", demo.join("src/bin/tool.rs"))
            .expect("demo/src/bin/tool.rs -> ../../../shared/tool_impl.rs");
        // A directory alias above the package points at demo/src/bin.
        symlink(demo.join("src/bin"), root.join("alias")).expect("alias -> demo/src/bin");

        // Stage 2 (canonical parent + original name) re-enters demo/src/bin
        // and matches the symlinked flat bin via canonical identity.
        let alias_tool = root.join("alias/tool.rs");
        assert!(
            explicit_file_is_crate_root(&alias_tool)
                .expect("combined alias+symlink classification"),
            "alias/tool.rs (directory alias AND file symlink) must be demo's crate root"
        );

        // The canonical real spelling classifies identically.
        assert!(
            explicit_file_is_crate_root(&demo.join("src/bin/tool.rs"))
                .expect("real spelling classification"),
            "demo/src/bin/tool.rs is a crate root"
        );
    }

    #[test]
    fn gt1_explicit_target_paths_reject_escape_and_non_regular_targets() {
        let tmp = TempDir::new("gt1-explicit-escape");
        let root = tmp.path();
        let crate_dir = root.join("demo");
        write(&crate_dir, "src/lib.rs", b"pub fn x() {}\n");
        write(root, "outside.rs", b"fn main() {}\n");
        write(&crate_dir, "src/real.rs", b"pub fn r() {}\n");
        fs::create_dir_all(crate_dir.join("src/dir_target")).expect("dir target");

        let cases: &[(&str, &str)] = &[
            (
                "[package]\nname=\"demo\"\nversion=\"0.1.0\"\n[lib]\npath=\"../outside.rs\"\n",
                "traversal",
            ),
            (
                "[package]\nname=\"demo\"\nversion=\"0.1.0\"\n[lib]\npath=\"/etc/passwd\"\n",
                "must not be absolute",
            ),
            (
                "[package]\nname=\"demo\"\nversion=\"0.1.0\"\n[lib]\npath=\"src/missing.rs\"\n",
                "does not resolve to a regular file",
            ),
            (
                "[package]\nname=\"demo\"\nversion=\"0.1.0\"\n[lib]\npath=\"src/dir_target\"\n",
                "not a regular file",
            ),
            (
                "[package]\nname=\"demo\"\nversion=\"0.1.0\"\n[[bin]]\nname=\"b\"\npath=\"../outside.rs\"\n",
                "traversal",
            ),
        ];
        for (toml, needle) in cases {
            write(&crate_dir, "Cargo.toml", toml.as_bytes());
            let err = discover_crate_targets(&crate_dir)
                .expect_err(&format!("manifest must be rejected: {toml}"));
            assert!(
                err.contains(needle),
                "expected `{needle}` in error for {toml}: {err}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn gt1_symlink_escape_in_explicit_target_and_workspace_pointer_rejected() {
        let tmp = TempDir::new("gt1-symlink");
        let root = tmp.path();
        let crate_dir = root.join("crate");
        write(root, "outside.rs", b"pub fn out() {}\n");
        write(&crate_dir, "src/lib.rs", b"pub fn x() {}\n");
        fs::create_dir_all(crate_dir.join("src")).expect("src dir");
        symlink(root.join("outside.rs"), crate_dir.join("src/link.rs"))
            .expect("explicit symlink escape");
        write(
            &crate_dir,
            "Cargo.toml",
            b"[package]\nname=\"demo\"\nversion=\"0.1.0\"\n[lib]\npath=\"src/link.rs\"\n",
        );
        let err = discover_crate_targets(&crate_dir)
            .expect_err("symlinked explicit target escaping crate root must be rejected");
        assert!(
            err.contains("symlink") || err.contains("outside"),
            "symlink escape diagnostic: {err}"
        );

        // Workspace pointer: absolute, escaping `../../`, and symlink escape.
        write(
            &crate_dir,
            "Cargo.toml",
            b"[package]\nname=\"demo\"\nversion=\"0.1.0\"\nedition.workspace = true\nworkspace = \"/tmp/evil-ws\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
        );
        write(&crate_dir, "src/main.rs", b"fn main() {}\n");
        let err = discover_crate_targets(&crate_dir).expect_err("absolute pointer rejected");
        assert!(err.contains("relative path"), "absolute pointer: {err}");

        write(
            &crate_dir,
            "Cargo.toml",
            b"[package]\nname=\"demo\"\nversion=\"0.1.0\"\nedition.workspace = true\nworkspace = \"../../evil-ws\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
        );
        let err = discover_crate_targets(&crate_dir).expect_err("escape pointer rejected");
        assert!(err.contains("escapes"), "escaping pointer: {err}");

        let outside_ws = TempDir::new("gt1-outside-ws");
        write(
            outside_ws.path(),
            "evil/Cargo.toml",
            b"[workspace]\nmembers=[]\n\n[workspace.package]\nedition=\"2024\"\n",
        );
        symlink(outside_ws.path().join("evil"), root.join("evil-link")).expect("pointer symlink");
        write(
            &crate_dir,
            "Cargo.toml",
            b"[package]\nname=\"demo\"\nversion=\"0.1.0\"\nedition.workspace = true\nworkspace = \"../evil-link\"\nautobins = false\n\n[[bin]]\nname = \"demo\"\n",
        );
        let err = discover_crate_targets(&crate_dir).expect_err("symlink pointer rejected");
        assert!(err.contains("symlink"), "symlink pointer: {err}");
    }

    #[test]
    fn gt2_non_package_decoy_manifest_in_src_does_not_downgrade_lib_root() {
        let tmp = TempDir::new("gt2-decoy");
        let crate_dir = tmp.path().join("new");
        write(&crate_dir, "Cargo.toml", DEMO_PKG_TOML);
        write(&crate_dir, "src/lib.rs", b"pub fn x() {}\n");
        // Decoy manifest inside src/ without [package].
        write(&crate_dir, "src/Cargo.toml", b"[workspace]\nmembers = []\n");
        assert!(
            explicit_file_is_crate_root(&crate_dir.join("src/lib.rs"))
                .expect("classification succeeds"),
            "decoy non-package manifest must be skipped, real package still claims lib.rs"
        );
    }
}
