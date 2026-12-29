//! Native Rust token-stream pure-move verifier superseding `scripts/move-check.py`.
//!
//! Verifies that a refactor splitting one Rust source file (`base_source` ->
//! `head_source` + `added_files`) moves items cleanly without altering tokens,
//! allowing only header `use`/`mod` declarations, `#[cfg(test)]` attributes,
//! optional `pub(super)` / `pub(crate)` visibility promotion on moved items,
//! and rustfmt trailing-comma normalization.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::str::FromStr;

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use serde::{Deserialize, Serialize};
use syn::__private::quote::ToTokens;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::visit_mut::{self as visit_mut, VisitMut};
use syn::{
    AngleBracketedGenericArguments, Attribute, Expr, ExprArray, ExprCall, ExprClosure,
    ExprMethodCall, ExprStruct, ExprTuple, FieldsNamed, FieldsUnnamed, Generics, ImplItemFn, Item,
    ItemEnum, ItemFn, Meta, PatSlice, PatStruct, PatTuple, PatTupleStruct, Stmt, TraitItemFn,
    TypeFnPtr, TypeTuple, UseGroup, WhereClause,
};

/// Non-fatal review flag emitted by [`verify_pure_move`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveFlag {
    /// File or item context.
    pub location: String,
    /// Explanation of the flagged construct.
    pub message: String,
}

/// Hard failure proving a refactor changed code beyond a pure move.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveViolation {
    /// File path or comparison phase.
    pub location: String,
    /// Explanation of the discrepancy.
    pub message: String,
}

/// Strict visibility class used by the R4 P2-2 matching rule.
///
/// Only a private (inherited) item may be promoted to a restricted visibility
/// (`pub(crate)` / `pub(super)` / `pub(in ...)` / `pub(self)`) when the rest
/// of its tokens are identical. Every other visibility delta — demotions,
/// restricted-to-restricted changes, or promotion to fully public — is a hard
/// mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisibilityKind {
    /// No visibility modifier (`fn f`, `struct S`).
    Private,
    /// `pub(crate)`, `pub(super)`, `pub(self)`, `pub(in path)`.
    Restricted,
    /// `pub`.
    Public,
}

impl VisibilityKind {
    /// Classify a syn visibility node.
    fn from_syn(vis: &syn::Visibility) -> Self {
        match vis {
            syn::Visibility::Public(_) => VisibilityKind::Public,
            syn::Visibility::Restricted(_) => VisibilityKind::Restricted,
            syn::Visibility::Inherited => VisibilityKind::Private,
        }
    }
}

/// Repository-relative parent directory of a repo-relative path (`""` at root).
fn path_parent_dir(path: &str) -> String {
    path.replace('\\', "/")
        .rsplit_once('/')
        .map_or_else(String::new, |(dir, _)| dir.to_string())
}

/// Outcome of verifying a pure-move refactor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveCheckReport {
    /// True iff zero violations were found.
    pub ok: bool,
    /// Violations preventing pure-move acceptance.
    pub violations: Vec<MoveViolation>,
    /// Advisory review flags (e.g. `super::` depth shift, glob re-exports).
    pub flags: Vec<MoveFlag>,
    /// Number of items verified as moved verbatim.
    pub moved_items: usize,
}

/// One record from `git diff --raw -z --no-renames <base> <head>`.
///
/// The NUL-terminated wire format is
/// `:<src_mode> <dst_mode> <src_oid> <dst_oid> <status>\0<path>\0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawDiffRecord {
    /// Git mode of the path on the base side (`000000` when absent).
    pub src_mode: String,
    /// Git mode of the path on the head side (`000000` when absent).
    pub dst_mode: String,
    /// Base blob OID (may be abbreviated by git).
    pub src_oid: String,
    /// Head blob OID (may be abbreviated by git).
    pub dst_oid: String,
    /// Diff status (`A`, `M`, `D`, ...; renames are disabled).
    pub status: String,
    /// Repository-relative path (raw bytes, no quoting with `-z`).
    pub path: String,
}

/// Parse the stdout of `git diff --raw -z --no-renames`.
///
/// Unlike the tab/newline `--raw` format, `-z` separates the header and the
/// path with NUL bytes and emits no C-style quoting. Paths are required to be
/// valid UTF-8: a non-UTF-8 path is a fail-closed input error rather than a
/// lossy replacement that could alias another path (Codex High R2 P1-3).
pub fn parse_raw_diff_z(output: &[u8]) -> Result<Vec<RawDiffRecord>, String> {
    let text = std::str::from_utf8(output)
        .map_err(|err| format!("raw diff output is not valid UTF-8: {err}"))?;
    let mut fields = text.split('\0');
    let mut records = Vec::new();
    while let Some(header) = fields.next() {
        if header.is_empty() {
            continue;
        }
        let path = fields
            .next()
            .ok_or_else(|| format!("raw diff record header without path: {header:?}"))?;
        let header = header.strip_prefix(':').unwrap_or(header);
        let parts: Vec<&str> = header.split_whitespace().collect();
        if parts.len() < 5 {
            return Err(format!("malformed raw diff record header: {header:?}"));
        }
        records.push(RawDiffRecord {
            src_mode: parts[0].to_string(),
            dst_mode: parts[1].to_string(),
            src_oid: parts[2].to_string(),
            dst_oid: parts[3].to_string(),
            status: parts[4].to_string(),
            path: path.to_string(),
        });
    }
    Ok(records)
}

/// Whether a git mode denotes a regular (or absent) path that may be read as
/// Rust source.
///
/// `120000` (symlink) and `160000` (gitlink/submodule) are rejected: a symlink
/// target string must never be fed to the Rust parser as source.
pub fn is_regular_diff_mode(mode: &str) -> bool {
    matches!(mode, "000000" | "100644" | "100755")
}

/// One record from `git ls-tree -z <commit> -- <paths>`.
///
/// The NUL-terminated wire format is `<mode> <type> <oid>\t<path>\0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeModeEntry {
    /// Git object mode (`100644`, `100755`, `120000` symlink, `160000` gitlink).
    pub mode: String,
    /// Repository-relative path.
    pub path: String,
}

/// Parse the stdout of `git ls-tree -z`.
///
/// Every explicitly inspected path is mode-gated at both endpoints through this
/// parser so unchanged symlinks (`120000`) and gitlinks (`160000`) are rejected
/// before `git show` reads blobs (Codex High R2 P1-3). Non-UTF-8 output is a
/// hard parse error.
pub fn parse_ls_tree_modes(output: &[u8]) -> Result<Vec<TreeModeEntry>, String> {
    let text = std::str::from_utf8(output)
        .map_err(|err| format!("ls-tree output is not valid UTF-8: {err}"))?;
    let mut entries = Vec::new();
    for record in text.split('\0') {
        if record.is_empty() {
            continue;
        }
        let (meta, path) = record
            .split_once('\t')
            .ok_or_else(|| format!("malformed ls-tree record (missing TAB): {record:?}"))?;
        let mode = meta
            .split_whitespace()
            .next()
            .ok_or_else(|| format!("ls-tree record missing mode: {record:?}"))?;
        entries.push(TreeModeEntry {
            mode: mode.to_string(),
            path: path.to_string(),
        });
    }
    Ok(entries)
}

/// Role of an explicit path in the endpoint presence/mode gate (Codex High
/// R3 P2-3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplicitPathRole {
    /// The declared `<source>` file: must be a regular file at both endpoints.
    Source,
    /// A `--allow` path introduced by this diff (raw status `A`): must be
    /// absent at base and a regular file at head.
    AddedAllow,
    /// A `--allow` path not introduced by this diff: must be a regular file at
    /// BOTH endpoints (a nonexistent allow path is never silently ignored).
    ExistingAllow,
}

/// Index [`TreeModeEntry`] records into a `path -> git mode` map.
pub fn tree_mode_map(entries: &[TreeModeEntry]) -> BTreeMap<String, String> {
    entries
        .iter()
        .map(|entry| (entry.path.clone(), entry.mode.clone()))
        .collect()
}

/// Codex High R14 P1-5: find a non-regular head tree entry that a resolved
/// module candidate would pass through.
///
/// A candidate can match directly (`src/dormant.rs` is itself a `120000`
/// symlink to a file) or through an ancestor directory that is a symlink or
/// gitlink (`src/dormant/mod.rs` resolves through the recursive ls-tree entry
/// `src/dormant` with mode `120000` — a symlinked directory — or `160000`
/// for a submodule). `git ls-tree -r` lists a symlink-to-directory as a single
/// `120000` leaf and never recurses into its target, so ancestor-prefix matching
/// is the only way to see the activation. Returns the matched
/// `(tree path, git mode)` pair.
pub fn matching_nonregular_entry<'a>(
    candidate: &str,
    nonregular: &'a BTreeMap<String, String>,
) -> Option<(&'a str, &'a str)> {
    if let Some((path, mode)) = nonregular.get_key_value(candidate) {
        return Some((path.as_str(), mode.as_str()));
    }
    let mut prefix = String::new();
    for component in candidate.split('/') {
        if component.is_empty() || component == "." {
            continue;
        }
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(component);
        if prefix == candidate {
            break;
        }
        if let Some((path, mode)) = nonregular.get_key_value(&prefix) {
            return Some((path.as_str(), mode.as_str()));
        }
    }
    None
}

/// Human-readable kind label for a non-regular git mode.
fn nonregular_mode_kind(mode: &str) -> &'static str {
    match mode {
        "120000" => "symlink",
        "160000" => "gitlink/submodule",
        _ => "non-regular tree entry",
    }
}

/// Build the R14 P1-5 violation for a module candidate that resolves through
/// an unchanged non-regular head tree entry. The diagnostic names both the
/// resolved candidate and the offending tree path plus its git mode so the CLI
/// and tests can pin the exact activation.
fn nonregular_activation_violation(
    candidate: &str,
    matched_path: &str,
    mode: &str,
    declaration: &str,
    declaring: &str,
    context: &str,
) -> MoveViolation {
    MoveViolation {
        location: candidate.to_string(),
        message: format!(
            "module declaration `{declaration}`{context} declared in `{declaring}` resolves to \
             `{candidate}`, which passes through the unchanged head tree entry `{matched_path}` \
             with git mode `{mode}` ({kind}); the regular-only tree listing drops this entry, so \
             a new `mod` could activate a symlink or gitlink whose target contents are never \
             reviewed as regular Rust source. A pure move may only wire declarations to regular \
             files under review or to declarations that already existed in the base",
            kind = nonregular_mode_kind(mode),
        ),
    }
}

/// Check one resolved candidate against the non-regular head mode map and push
/// the R14 P1-5 violation on a match. Returns `true` when a match was found
/// (callers should skip the ordinary regular-tree activation logic for it).
fn push_nonregular_candidate_violation(
    candidate: &str,
    nonregular: Option<&BTreeMap<String, String>>,
    declaration: &str,
    declaring: &str,
    context: &str,
    violations: &mut Vec<MoveViolation>,
) -> bool {
    let Some(nonregular) = nonregular else {
        return false;
    };
    let Some((matched_path, mode)) = matching_nonregular_entry(candidate, nonregular) else {
        return false;
    };
    violations.push(nonregular_activation_violation(
        candidate,
        matched_path,
        mode,
        declaration,
        declaring,
        context,
    ));
    true
}

/// Check one explicit path's presence and git mode at the base and head
/// endpoints according to its [`ExplicitPathRole`].
///
/// Returns `Some(message)` with a human-readable violation when the role's
/// endpoint contract is broken, or `None` when the path satisfies it.
pub fn check_explicit_path_endpoint(
    path: &str,
    role: ExplicitPathRole,
    base_modes: &BTreeMap<String, String>,
    head_modes: &BTreeMap<String, String>,
) -> Option<String> {
    let endpoint_violation = |modes: &BTreeMap<String, String>, endpoint: &str| -> Option<String> {
        match modes.get(path) {
            None => Some(format!("`{path}` is missing at the {endpoint} endpoint")),
            Some(mode) if !is_regular_diff_mode(mode) => Some(format!(
                "`{path}` has non-regular git mode `{mode}` at the {endpoint} endpoint"
            )),
            Some(_) => None,
        }
    };
    match role {
        ExplicitPathRole::Source | ExplicitPathRole::ExistingAllow => {
            endpoint_violation(base_modes, "base")
                .or_else(|| endpoint_violation(head_modes, "head"))
        }
        ExplicitPathRole::AddedAllow => {
            if let Some(mode) = base_modes.get(path) {
                return Some(format!(
                    "`{path}` is diff-added but already present at base with git mode `{mode}`"
                ));
            }
            endpoint_violation(head_modes, "head")
        }
    }
}

/// Parse the stdout of `git ls-tree -r -z --name-only <commit>`: NUL-separated
/// repository-relative paths with empty records skipped and strict UTF-8
/// (a non-UTF-8 tree is a fail-closed input error).
pub fn parse_ls_tree_name_only_z(output: &[u8]) -> Result<Vec<String>, String> {
    let text = std::str::from_utf8(output)
        .map_err(|err| format!("ls-tree --name-only output is not valid UTF-8: {err}"))?;
    Ok(text
        .split('\0')
        .filter(|path| !path.is_empty())
        .map(str::to_string)
        .collect())
}

/// Whether `normalized` (a `/`-separated repo-relative Rust path) is one of
/// Cargo's standard autodiscovered target-root spellings (Codex High R4 P1-3 /
/// R5 P1-3).
///
/// The matcher is component-based and understands an optional workspace-member
/// package prefix (`<prefix>/...` where `<prefix>` is any directory chain with
/// no `src` component):
/// - root crate spellings `lib.rs` / `main.rs` at the repository root;
/// - `<prefix>/src/lib.rs` / `<prefix>/src/main.rs`;
/// - `<prefix>/src/bin/<name>.rs` (one component) or
///   `<prefix>/src/bin/<tool>/main.rs`;
/// - `<prefix>/{tests,examples,benches}/<name>.rs` or
///   `<prefix>/{tests,examples,benches}/<name>/main.rs`.
///
/// The FIRST `src` component is the crate source directory; a later `src`
/// segment is ordinary module tree (so `crates/demo/src/sub/main.rs` and
/// `crates/demo/src/tests/foo.rs` are NOT target roots). Likewise a
/// `tests`/`examples`/`benches` segment preceded by a `src` component is an
/// ordinary in-crate module path, not an autodiscovered integration target.
pub fn is_standard_cargo_target_root(normalized: &str) -> bool {
    let p = normalized.replace('\\', "/");
    let comps: Vec<&str> = p.split('/').collect();
    if comps.is_empty() {
        return false;
    }
    if comps.len() == 1 && (comps[0] == "lib.rs" || comps[0] == "main.rs") {
        return true;
    }
    if let Some(src_idx) = comps.iter().position(|component| *component == "src") {
        let after_src = &comps[src_idx + 1..];
        match after_src {
            ["lib.rs" | "main.rs"] => return true,
            ["bin", name] if !name.is_empty() && has_rs_extension(name) => return true,
            ["bin", tool, "main.rs"] if !tool.is_empty() => return true,
            _ => {}
        }
    }
    for (idx, component) in comps.iter().enumerate() {
        if !matches!(*component, "tests" | "examples" | "benches") {
            continue;
        }
        // A kind directory inside a `src/` tree is an ordinary module subtree.
        if comps[..idx].contains(&"src") {
            continue;
        }
        let after_kind = &comps[idx + 1..];
        match after_kind {
            [name] if !name.is_empty() && has_rs_extension(name) => return true,
            [tool, "main.rs"] if !tool.is_empty() => return true,
            _ => {}
        }
    }
    false
}

/// Case-sensitive Rust source extension test used by module-layout gates.
///
/// The move-checker reasons about repository paths where the canonical
/// extension is lowercase `.rs`; unlike a case-insensitive extension match,
/// `Foo.RS` is not treated as a Rust source file.
fn has_rs_extension(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .is_some_and(|ext| ext == "rs")
}

/// Classify a path **relative to one package manifest's directory** as a
/// standard Cargo target-root spelling (Codex High R6 P1-2).
///
/// [`is_standard_cargo_target_root`] matches repository-relative spellings
/// and tolerates an arbitrary member-prefix chain, but its kind-directory arm
/// rejects any `tests`/`examples`/`benches` segment preceded by an earlier
/// `src` component. That is correct for a repo-global path such as
/// `crates/demo/src/tests/foo.rs` (an in-crate module), but it wrongly rejects
/// a genuine integration target when the *package directory itself* contains a
/// `src` component — for a member manifest at `src/member/Cargo.toml`, the
/// target `src/member/tests/check/main.rs` is package-relative
/// `tests/check/main.rs` and must be discovered.
///
/// The package-relative grammar is therefore exact and anchored at the first
/// component:
/// - `lib.rs` / `main.rs` at the package root (the caller only honors these
///   for the repository-root package, whose prefix is empty);
/// - `src/lib.rs` / `src/main.rs`;
/// - `src/bin/<name>.rs` or `src/bin/<tool>/main.rs`;
/// - `{tests,examples,benches}/<name>.rs` or
///   `{tests,examples,benches}/<tool>/main.rs`.
pub fn is_package_relative_standard_target_root(rel: &str) -> bool {
    let p = rel.replace('\\', "/");
    let comps: Vec<&str> = p.split('/').collect();
    if comps.is_empty() || comps.iter().any(|component| component.is_empty()) {
        return false;
    }
    match comps.as_slice() {
        ["lib.rs" | "main.rs"] | ["src", "lib.rs" | "main.rs"] => true,
        ["src", "bin", name] if !name.is_empty() && has_rs_extension(name) => true,
        ["src", "bin", tool, "main.rs"] if !tool.is_empty() => true,
        [kind, name]
            if matches!(*kind, "tests" | "examples" | "benches")
                && !name.is_empty()
                && has_rs_extension(name) =>
        {
            true
        }
        [kind, tool, "main.rs"]
            if matches!(*kind, "tests" | "examples" | "benches") && !tool.is_empty() =>
        {
            true
        }
        _ => false,
    }
}

/// Directory in which a declaring file's child modules live, following rustc
/// module resolution for every Cargo target kind (Codex High R3 P1-5 / R4 P1-3).
///
/// This is the `target_roots = None` entry point: it applies the standard
/// Cargo target-root spelling rules only. Callers that have parsed the head
/// manifests should use [`module_directory_with_roots`] with the extracted
/// explicit/custom target roots.
pub fn module_directory(declaring_path: &str) -> String {
    module_directory_with_roots(declaring_path, None)
}

/// Roots-aware variant of [`module_directory`].
///
/// `target_roots` is the set of repository-relative Cargo target source paths
/// extracted from the head manifests (explicit `[lib].path` /
/// `[[bin]].path` / ... plus standard autodiscovered roots that were not
/// suppressed by an `autobins`/`autotests`/... manifest flag). A path listed
/// in `roots` is a target root and its child modules live in its parent
/// directory.
///
/// Codex High R5 P1-3: when `Some(roots)` is supplied the standard spelling
/// fallback is NOT applied — only exact `roots` membership makes a path a
/// target root. This keeps paths whose autodiscovery was disabled by
/// `autobins = false` (etc.) on the ordinary stem-directory rule. The
/// standard spelling rules from [`is_standard_cargo_target_root`] are applied
/// only when `target_roots` is `None` (base-side paths that may not appear in
/// the head tree list).
pub fn module_directory_with_roots(
    declaring_path: &str,
    target_roots: Option<&BTreeSet<String>>,
) -> String {
    let raw = declaring_path.replace('\\', "/");
    let normalized = normalize_repo_relative(&raw).unwrap_or(raw.clone());
    let (parent, file_name) = match normalized.rsplit_once('/') {
        Some((dir, name)) => (dir, name),
        None => ("", normalized.as_str()),
    };
    if file_name == "mod.rs" {
        return parent.to_string();
    }
    match target_roots {
        Some(roots) => {
            if roots.contains(&normalized) {
                return parent.to_string();
            }
        }
        None => {
            if is_standard_cargo_target_root(&normalized) {
                return parent.to_string();
            }
        }
    }
    let stem = file_name.strip_suffix(".rs").unwrap_or(file_name);
    if parent.is_empty() {
        stem.to_string()
    } else {
        format!("{parent}/{stem}")
    }
}

/// Parsed `[package]` auto-discovery switches for one manifest (Codex High R5
/// P1-3). Defaults are all `true`, matching Cargo. A manifest without a
/// `[package]` table (virtual workspace) never suppresses autodiscovery.
// The four booleans are the direct Rust representation of Cargo's four
// `autobins`/`autotests`/`autoexamples`/`autobenches` manifest switches;
// collapsing them into enums would obscure the 1:1 parse mapping.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
struct PkgAutoDiscovery {
    /// Manifest package directory with a trailing `/` (`""` for the repo root).
    prefix: String,
    autobins: bool,
    autotests: bool,
    autoexamples: bool,
    autobenches: bool,
    /// `[package] autolib` (Cargo default `true`). When false the conventional
    /// `src/lib.rs` auto-root is suppressed (Codex High R9 P1-2).
    autolib: bool,
    /// A top-level `[lib]` table with an explicit `path = "..."` was parsed.
    /// The conventional `src/lib.rs` is then NOT the package library root and
    /// must be demoted to an ordinary module file (Codex High R9 P1-2).
    has_explicit_lib_path: bool,
    has_package_table: bool,
}

impl PkgAutoDiscovery {
    fn new(prefix: String) -> Self {
        Self {
            prefix,
            autobins: true,
            autotests: true,
            autoexamples: true,
            autobenches: true,
            autolib: true,
            has_explicit_lib_path: false,
            has_package_table: false,
        }
    }

    /// Whether a standard-root path relative to this package prefix belongs to
    /// an auto-discovery category that the manifest explicitly disabled, or
    /// the default library spelling that an explicit `[lib] path` /
    /// `autolib = false` has demoted to an ordinary module (Codex High R9
    /// P1-2).
    fn auto_root_suppressed(&self, rel: &str) -> bool {
        if !self.has_package_table && !self.has_explicit_lib_path {
            return false;
        }
        // The default library root: suppressed when the manifest names a
        // different (or no) library target. An explicit `[lib] path =
        // "src/lib.rs"` is inserted into `roots` directly by the manifest
        // parse arm, so this suppression never drops that explicit root.
        if rel == "src/lib.rs" || rel == "lib.rs" {
            return self.has_explicit_lib_path || !self.autolib;
        }
        if rel == "src/main.rs" || rel.starts_with("src/bin/") {
            return !self.autobins;
        }
        if rel.starts_with("tests/") {
            return !self.autotests;
        }
        if rel.starts_with("examples/") {
            return !self.autoexamples;
        }
        if rel.starts_with("benches/") {
            return !self.autobenches;
        }
        false
    }
}

/// Extract the complete set of Cargo target source roots from head manifests
/// and the head tree (Codex High R4 P1-3 / R5 P1-3).
///
/// `manifests` is `(repository-relative Cargo.toml path, TOML source)` for
/// every manifest in the head tree. Explicit `[lib].path` and
/// `[[bin]]`/`[[test]]`/`[[example]]`/`[[bench]]` `path` values are normalized
/// against the manifest's package directory and are ALWAYS kept. Standard
/// autodiscovered roots that actually occur in `head_rust_paths` are added as
/// well, including `src/bin/<tool>/main.rs` and `tests/<name>/main.rs` layouts,
/// except categories explicitly disabled by `[package] autobins` /
/// `autotests` / `autoexamples` / `autobenches = false`. Unparseable manifests
/// fail open (all standard roots remain).
#[allow(clippy::too_many_lines)]
pub fn extract_cargo_target_roots(
    manifests: &[(&str, &str)],
    head_rust_paths: &[String],
) -> BTreeSet<String> {
    let mut roots: BTreeSet<String> = BTreeSet::new();
    let tree: BTreeSet<&str> = head_rust_paths.iter().map(String::as_str).collect();
    let mut packages: Vec<PkgAutoDiscovery> = Vec::new();

    for (manifest_path, toml_source) in manifests {
        let manifest_norm = manifest_path.replace('\\', "/");
        let pkg_prefix = match manifest_norm.rsplit_once('/') {
            Some((dir, _)) if !dir.is_empty() => format!("{dir}/"),
            _ => String::new(),
        };
        let add_relative = |roots: &mut BTreeSet<String>, rel: &str| {
            let joined = format!("{pkg_prefix}{rel}");
            if let Ok(normalized) = normalize_repo_relative(&joined) {
                roots.insert(normalized);
            }
        };

        let mut pkg = PkgAutoDiscovery::new(pkg_prefix.clone());
        if let Ok(value) = toml::from_str::<toml::Value>(toml_source)
            && let Some(table) = value.as_table()
        {
            if let Some(package) = table.get("package").and_then(toml::Value::as_table) {
                pkg.has_package_table = true;
                pkg.autobins = package
                    .get("autobins")
                    .and_then(toml::Value::as_bool)
                    .unwrap_or(true);
                pkg.autotests = package
                    .get("autotests")
                    .and_then(toml::Value::as_bool)
                    .unwrap_or(true);
                pkg.autoexamples = package
                    .get("autoexamples")
                    .and_then(toml::Value::as_bool)
                    .unwrap_or(true);
                pkg.autobenches = package
                    .get("autobenches")
                    .and_then(toml::Value::as_bool)
                    .unwrap_or(true);
                pkg.autolib = package
                    .get("autolib")
                    .and_then(toml::Value::as_bool)
                    .unwrap_or(true);
            }

            // `[lib]` is a top-level table (NOT under `[package]`).
            if let Some(lib) = table.get("lib").and_then(toml::Value::as_table) {
                match lib.get("path").and_then(toml::Value::as_str) {
                    Some(path) => {
                        // Codex High R9 P1-2: an explicit library path makes
                        // the conventional `src/lib.rs` a plain module file
                        // unless that same spelling is the explicit path.
                        pkg.has_explicit_lib_path = true;
                        add_relative(&mut roots, path);
                    }
                    None => add_relative(&mut roots, "src/lib.rs"),
                }
            }
            // `[[bin]]`, `[[test]]`, `[[example]]`, `[[bench]]` are top-level
            // arrays of tables; explicit paths survive every auto switch.
            for key in ["bin", "test", "example", "bench"] {
                if let Some(targets) = table.get(key).and_then(toml::Value::as_array) {
                    for target in targets {
                        if let Some(path) = target
                            .as_table()
                            .and_then(|t| t.get("path"))
                            .and_then(toml::Value::as_str)
                        {
                            add_relative(&mut roots, path);
                        }
                    }
                }
            }
        }
        packages.push(pkg);
    }

    // Codex High R7 P1-2: classify every head Rust path in ONE pass against
    // its NEAREST OWNING package. The previous code ran the repo-global
    // `is_standard_cargo_target_root` scan unconditionally and then an
    // additive package-relative scan. The repo-global matcher treats any
    // `tests`/`examples`/`benches` segment not preceded by a `src` component
    // as an integration target, which falsely classifies an ordinary module
    // tree under a custom `[lib] path` — e.g. a repository-root package with
    // `[lib] path = "misc/lib.rs"` makes `misc/tests/demo.rs` a plain
    // submodule reached via `misc/tests.rs`, NOT a Cargo target root.
    //
    // For a path with an owning package the exact package-relative grammar is
    // authoritative (with that package's auto-discovery switches and the
    // non-empty-prefix bare `lib.rs`/`main.rs` guard). The repo-global
    // grammar is used ONLY for paths outside every known package prefix (no
    // manifests supplied, or orphan trees outside all package directories),
    // preserving the fail-open R5 behavior.
    for path in head_rust_paths {
        let owner = packages
            .iter()
            .filter(|pkg| path.starts_with(&pkg.prefix))
            .max_by_key(|pkg| pkg.prefix.len());
        let Some(owner) = owner else {
            if is_standard_cargo_target_root(path) {
                roots.insert(path.clone());
            }
            continue;
        };
        let rel = &path[owner.prefix.len()..];
        if !is_package_relative_standard_target_root(rel) {
            continue;
        }
        // Bare package-root `lib.rs`/`main.rs` spellings are only honored for
        // the repository-root package (empty prefix); a member package keeps
        // its roots under `src/`.
        if !owner.prefix.is_empty() && (rel == "lib.rs" || rel == "main.rs") {
            continue;
        }
        if owner.auto_root_suppressed(rel) {
            continue;
        }
        roots.insert(path.clone());
    }

    // Explicit tree-presence insertion for the two default crate roots (the
    // scan above already covers them; this keeps the default-root contract
    // explicit and honors the `autobins` / `autolib` switches and an
    // explicit `[lib] path` via `auto_root_suppressed`, Codex High R9 P1-2).
    for pkg in &packages {
        for default_rel in ["src/lib.rs", "src/main.rs"] {
            let candidate = format!("{}{default_rel}", pkg.prefix);
            if !tree.contains(candidate.as_str()) || roots.contains(&candidate) {
                continue;
            }
            if pkg.auto_root_suppressed(default_rel) {
                continue;
            }
            roots.insert(candidate);
        }
    }
    roots
}

/// Lexically normalize a repo-relative path, rejecting any `..` component that
/// would escape the repository root.
fn normalize_repo_relative(path: &str) -> Result<String, String> {
    let mut stack: Vec<&str> = Vec::new();
    for component in path.split('/') {
        if component.is_empty() || component == "." {
            continue;
        }
        if component == ".." {
            if stack.pop().is_none() {
                return Err(format!(
                    "path `{path}` escapes the repository root via `..`"
                ));
            }
        } else {
            stack.push(component);
        }
    }
    Ok(stack.join("/"))
}

/// Validate an explicit `#[path = "..."]` value for the gate's security
/// policy. The path must be a safe relative module path: no leading `/` or
/// `\` (absolute filesystem path), no Windows drive prefix (`C:`), no NUL
/// byte, and no empty or `..` path segments (Codex High R2 P1-4 / R3 P1-5).
///
/// The raw attribute value is used WITHOUT trimming: `" foo.rs "` is accepted
/// verbatim as a filename containing spaces (the same spelling rustc would
/// resolve), so it can never be silently canonicalized into `foo.rs`.
/// Backslashes are accepted as separators and normalized to `/` by the caller.
fn validate_explicit_path(attr_path: &str) -> Result<String, String> {
    let normalized = attr_path.replace('\\', "/");
    if normalized.is_empty() {
        return Err("`#[path = \"\"]` is empty".to_string());
    }
    if normalized.contains('\0') {
        return Err(format!(
            "`#[path = \"{attr_path}\"]` contains a NUL byte; module paths must be plain text"
        ));
    }
    if normalized.starts_with('/') {
        return Err(format!(
            "`#[path = \"{attr_path}\"]` is absolute; module paths must be relative"
        ));
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!(
            "`#[path = \"{attr_path}\"]` uses a Windows drive prefix; module paths must be relative"
        ));
    }
    for component in normalized.split('/') {
        if component.is_empty() {
            return Err(format!(
                "`#[path = \"{attr_path}\"]` contains an empty path segment"
            ));
        }
        if component == ".." {
            return Err(format!(
                "`#[path = \"{attr_path}\"]` contains a `..` segment; module paths must stay inside the module tree"
            ));
        }
    }
    Ok(normalized)
}

/// Resolve the EXACT repository-relative candidate paths for a `mod <name>;`
/// declaration.
///
/// With an explicit `#[path = "..."]`, the path is validated as a safe
/// relative path and normalized relative to the declaring file's parent
/// directory (rustc semantics). Without one, the default layout uses
/// [`module_directory`] and yields `<module_dir>/<name>.rs` and
/// `<module_dir>/<name>/mod.rs`.
///
/// The caller must require the added file path to equal one of these candidates
/// exactly; loose suffix matching (which would accept `notfoo.rs` for `foo`) is
/// forbidden.
pub fn resolve_mod_candidates(
    declaring_path: &str,
    mod_name: &str,
    path_attr: Option<&str>,
) -> Result<Vec<String>, String> {
    resolve_mod_candidates_with_roots(declaring_path, mod_name, path_attr, None)
}

/// Roots-aware variant of [`resolve_mod_candidates`] (Codex High R4 P1-3).
pub fn resolve_mod_candidates_with_roots(
    declaring_path: &str,
    mod_name: &str,
    path_attr: Option<&str>,
    target_roots: Option<&BTreeSet<String>>,
) -> Result<Vec<String>, String> {
    resolve_mod_candidates_inner(declaring_path, mod_name, path_attr, target_roots, false)
}

/// Codex High R5 P1-4: resolve a child declaration inside a file that was
/// ITSELF loaded through an explicit `#[path = "..."]` pointing at a
/// non-`mod.rs` file.
///
/// rustc 1.95 semantics (verified by direct compilation): for
/// `#[path = "sub/custom.rs"] mod foo;`, a pathless `mod bar;` inside
/// `sub/custom.rs` resolves to `sub/bar.rs` / `sub/bar/mod.rs` — i.e. relative
/// to the explicit file's PARENT directory — NOT the conventional stem directory
/// `sub/custom/bar.rs`. Explicit child `#[path]` values already join against
/// the declaring file's parent in the ordinary path, so only the pathless
/// branch changes.
pub fn resolve_mod_candidates_explicit_loaded(
    declaring_path: &str,
    mod_name: &str,
    path_attr: Option<&str>,
    target_roots: Option<&BTreeSet<String>>,
) -> Result<Vec<String>, String> {
    resolve_mod_candidates_inner(declaring_path, mod_name, path_attr, target_roots, true)
}

/// Filesystem name of a module identifier. A raw identifier `r#type` names
/// the module `type` on disk (`src/type.rs`, `src/type/mod.rs`); the `r#`
/// prefix is only a keyword-escaping spelling and must never appear in a
/// path (Codex High R15 F5). The raw spelling is still preserved in
/// `raw_tokens` / `header_sig` for identity comparisons.
pub fn module_fs_name(mod_name: &str) -> &str {
    mod_name.strip_prefix("r#").unwrap_or(mod_name)
}

fn resolve_mod_candidates_inner(
    declaring_path: &str,
    mod_name: &str,
    path_attr: Option<&str>,
    target_roots: Option<&BTreeSet<String>>,
    force_parent: bool,
) -> Result<Vec<String>, String> {
    if mod_name.is_empty() || mod_name.contains('/') || mod_name.contains("..") {
        return Err(format!("invalid module name `{mod_name}`"));
    }
    let declaring_norm = normalize_repo_relative(&declaring_path.replace('\\', "/"))
        .unwrap_or_else(|_| declaring_path.replace('\\', "/"));
    if let Some(attr_path) = path_attr {
        let attr_path = validate_explicit_path(attr_path)?;
        let file_parent = path_parent_dir(&declaring_norm);
        let joined = if file_parent.is_empty() {
            attr_path
        } else {
            format!("{file_parent}/{attr_path}")
        };
        let normalized = normalize_repo_relative(&joined)?;
        return Ok(vec![normalized]);
    }
    let module_dir = if force_parent {
        path_parent_dir(&declaring_norm)
    } else {
        module_directory_with_roots(declaring_path, target_roots)
    };
    let fs_name = module_fs_name(mod_name);
    Ok(vec![
        if module_dir.is_empty() {
            format!("{fs_name}.rs")
        } else {
            format!("{module_dir}/{fs_name}.rs")
        },
        if module_dir.is_empty() {
            format!("{fs_name}/mod.rs")
        } else {
            format!("{module_dir}/{fs_name}/mod.rs")
        },
    ])
}

/// Render a token stream with whitespace normalized ONLY between token trees.
///
/// Token trees are joined with single spaces and groups keep their delimiters;
/// [`TokenTree::Literal`] rendering is the literal's exact source text, so
/// whitespace INSIDE string/char/raw literals is never collapsed. This makes
/// `#[cfg(foo = "a b")]` and `#[cfg(foo = "a  b")]` compare as different
/// signatures (Codex High R2 P1-6), unlike `str::split_whitespace` which
/// would erase the distinction.
pub(crate) fn render_tokens_normalized(stream: &TokenStream) -> String {
    let trees: Vec<TokenTree> = stream.clone().into_iter().collect();
    let mut out = String::new();
    for (idx, tree) in trees.iter().enumerate() {
        let rendered = render_token_tree(tree);
        if idx == 0 {
            out.push_str(&rendered);
            continue;
        }
        // Codex High R4 P1-7: preserve punctuation spacing. A `Joint` punct
        // immediately followed by another punct is a multi-character operator
        // (`=>`, `->`, `::`, `..=`) and must be rendered without the space
        // that would erase the distinction from the spaced spelling (`= >`).
        // A joint punct followed by a group/ident/literal still gets a space
        // (e.g. `#` before `[...]` is `Alone` anyway; `&'a` keeps its shape).
        let join_directly = matches!(&trees[idx - 1], TokenTree::Punct(prev)
            if prev.spacing() == proc_macro2::Spacing::Joint)
            && matches!(tree, TokenTree::Punct(_));
        if !join_directly {
            out.push(' ');
        }
        out.push_str(&rendered);
    }
    out
}

/// Render one token tree without inserting whitespace inside it.
fn render_token_tree(tree: &TokenTree) -> String {
    match tree {
        TokenTree::Group(group) => {
            let inner = render_tokens_normalized(&group.stream());
            let (open, close) = match group.delimiter() {
                Delimiter::Parenthesis => ("(", ")"),
                Delimiter::Brace => ("{", "}"),
                Delimiter::Bracket => ("[", "]"),
                Delimiter::None => ("", ""),
            };
            format!("{open}{inner}{close}")
        }
        TokenTree::Punct(punct) => punct.as_char().to_string(),
        TokenTree::Ident(ident) => ident.to_string(),
        TokenTree::Literal(literal) => literal.to_string(),
    }
}

/// Render a source slice as a normalized token string, falling back to
/// whitespace collapsing if the slice cannot be tokenized (defensive; the
/// enclosing file was already parsed by `syn`).
fn render_source_tokens(raw: &str) -> String {
    match TokenStream::from_str(raw) {
        Ok(stream) => render_tokens_normalized(&stream),
        Err(_) => raw.split_whitespace().collect::<Vec<_>>().join(" "),
    }
}

/// Render one attribute's exact source span with inter-token whitespace
/// normalized but literal internals preserved.
fn render_attr_normalized(source: &str, attr: &Attribute) -> String {
    let raw = crate::slice_span(source, attr.span()).unwrap_or_default();
    render_source_tokens(raw)
}

/// Render a module declaration's outer header signature: every non-doc outer
/// attribute except the `#[path = "..."]` location directive (which is the
/// mechanism that locates the externalized file and is validated separately by
/// [`validate_explicit_path`] / [`resolve_mod_candidates`]), the visibility
/// spelling, and the `mod <name>` tail. Used to prove an inline module's
/// semantic outer header (`#[cfg(test)]`, `#[allow(...)]`, visibility) survives
/// externalization unchanged (Codex High R2 P1-6).
fn mod_outer_header_signature(
    source: &str,
    attrs: &[Attribute],
    vis: &syn::Visibility,
    name: &syn::Ident,
) -> Vec<String> {
    let mut signature = Vec::new();
    for attr in attrs {
        if attr_path_is(attr, "doc") || attr_path_is(attr, "path") {
            continue;
        }
        if matches!(attr.style, syn::AttrStyle::Outer) {
            signature.push(render_attr_normalized(source, attr));
        }
    }
    let vis_raw = crate::slice_span(source, vis.span()).unwrap_or_default();
    signature.push(render_source_tokens(vis_raw));
    signature.push(format!("mod {name}"));
    signature
}

/// Render a module's INNER attributes (`#![...]`) that are not doc comments.
fn mod_inner_attr_signature(source: &str, attrs: &[Attribute]) -> Vec<String> {
    attrs
        .iter()
        .filter(|attr| matches!(attr.style, syn::AttrStyle::Inner(_)) && !attr_path_is(attr, "doc"))
        .map(|attr| render_attr_normalized(source, attr))
        .collect()
}

fn parse_rust_source_guarded(source: &str) -> Result<syn::File, String> {
    if let Some((line, column, reason)) = crate::preparse_limit_exceeded(source) {
        let limit = match reason {
            "angle-bracket nesting" => crate::MAX_PARSE_ANGLE_DEPTH,
            "unary prefix operator nesting" => crate::MAX_PARSE_UNARY_DEPTH,
            "else-if chain nesting" => crate::MAX_PARSE_ELSE_IF_DEPTH,
            _ => crate::MAX_PARSE_DELIMITER_DEPTH,
        };
        return Err(format!("{reason} exceeds limit {limit} at {line}:{column}"));
    }
    syn::parse_file(source).map_err(|err| err.to_string())
}

/// Render a file's non-doc inner attributes (`#![...]`) as a comparable
/// signature. Doc comments (`#![doc = "..."]`, `//!`) are ignored so comment-only
/// updates do not count as policy changes. Whitespace is normalized between
/// tokens only; literal contents are preserved verbatim.
pub fn file_inner_attr_signature(source: &str) -> Result<Vec<String>, MoveViolation> {
    let file = parse_rust_source_guarded(source).map_err(|err| MoveViolation {
        location: "<source>".to_string(),
        message: format!("parse error: {err}"),
    })?;
    Ok(file
        .attrs
        .iter()
        .filter(|attr| !attr_path_is(attr, "doc"))
        .map(|attr| render_attr_normalized(source, attr))
        .collect())
}

/// Scan every `mod` declaration in a parsed source (top-level and nested
/// inline modules) for a conditional `#[cfg_attr(..., path = "...")]`.
///
/// A conditional `path` attribute can redirect module resolution depending on
/// cfg predicates and is rejected outright on extracted/added module
/// declarations (Codex High R2 P1-4). Parse failures are left to the regular
/// extraction path to report.
fn cfg_attr_path_violations(location: &str, source: &str) -> Vec<MoveViolation> {
    let Ok(file) = parse_rust_source_guarded(source) else {
        return Vec::new();
    };
    let mut violations = Vec::new();
    collect_cfg_attr_path_violations(location, &file.items, &mut violations);
    violations
}

fn collect_cfg_attr_path_violations(
    location: &str,
    items: &[Item],
    violations: &mut Vec<MoveViolation>,
) {
    for item in items {
        let Item::Mod(module) = item else {
            continue;
        };
        if module_attrs_contain_cfg_attr_path(&module.attrs) {
            violations.push(MoveViolation {
                location: location.to_string(),
                message: format!(
                    "mod `{}` declares a conditional `#[cfg_attr(..., path = ...)]`; \
                     conditional module-path hijacks are rejected",
                    module.ident
                ),
            });
        }
        if let Some((_, content)) = &module.content {
            collect_cfg_attr_path_violations(location, content, violations);
        }
    }
}

/// True when any attribute is `#[cfg_attr(cond, ...path...)]` with a `path`
/// meta anywhere in its (possibly nested) payload.
fn module_attrs_contain_cfg_attr_path(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if !attr_path_is(attr, "cfg_attr") {
            return false;
        }
        let Meta::List(list) = &attr.meta else {
            return false;
        };
        crate::lints::parse_meta_entries(&list.tokens)
            .is_ok_and(|metas| metas.iter().any(meta_contains_path))
    })
}

/// Recursively test whether a parsed `Meta` is or contains a `path` entry.
fn meta_contains_path(meta: &Meta) -> bool {
    match meta {
        Meta::Path(_) => false,
        Meta::NameValue(nv) => path_is_named(&nv.path, "path"),
        Meta::List(list) => {
            if path_is_named(&list.path, "path") {
                return true;
            }
            // Nested `cfg_attr(...)` payloads.
            crate::lints::parse_meta_entries(&list.tokens)
                .is_ok_and(|metas| metas.iter().any(meta_contains_path))
        }
    }
}

/// Codex High R4 P1-5: true when the attribute list contains a `#[cfg(...)]`
/// whose predicate is provably false under the restricted evaluator below
/// (`false`, `not(true)`, `all(..., false, ...)`, `any(<all false>)`, ...).
///
/// Codex High R6 P1-4: a `#[cfg_attr(<provably true pred>, cfg(<dead>))]`
/// (including through nested `cfg_attr` wrappers) applies a provably-false
/// `cfg` and therefore also disables the item. A `cfg_attr` whose condition is
/// unknown (e.g. `test`, `unix`) or provably false is NOT treated as disabling:
/// the payload may never be applied.
pub fn cfg_is_provably_false(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if attr_path_is(attr, "cfg") {
            return matches!(&attr.meta, Meta::List(list) if cfg_predicate_is_false(&list.tokens));
        }
        if attr_path_is(attr, "cfg_attr") {
            return cfg_attr_applies_dead_cfg(&attr.meta);
        }
        false
    })
}

/// True when a `#[cfg_attr(pred, applied, ...)]` attribute applies a nested
/// `cfg(...)` predicate that the restricted evaluator proves false, with every
/// enclosing `cfg_attr` condition provably true. Ordinary applied attributes
/// (`allow`, `derive`, `test`, `path`, ...) are ignored.
fn cfg_attr_applies_dead_cfg(meta: &Meta) -> bool {
    let Meta::List(list) = meta else {
        return false;
    };
    if !meta_path_last_is(&list.path, "cfg_attr") {
        return false;
    }
    let Ok(entries) = crate::lints::parse_meta_entries(&list.tokens) else {
        return false;
    };
    let Some(pred) = entries.first() else {
        return false;
    };
    // The cfg_attr condition must be provably true for its payload to apply.
    if cfg_predicate_value(&pred.to_token_stream()) != Some(true) {
        return false;
    }
    for applied in entries.iter().skip(1) {
        if let Meta::List(applied_list) = applied
            && meta_path_last_is(&applied_list.path, "cfg")
            && cfg_predicate_is_false(&applied_list.tokens)
        {
            return true;
        }
        if cfg_attr_applies_dead_cfg(applied) {
            return true;
        }
    }
    false
}

/// Codex High R4 P1-5 / R10 P2-1: true when the item carries an attribute
/// that actually introduces a configuration gate. Used to build the
/// conservative "unconditionally reachable" set: a declaration with a real
/// conditional attribute is excluded from that set even if the predicate
/// cannot be evaluated.
///
/// Codex High R10 P1-2 rewrites the old naive "path is `cfg` or `cfg_attr`"
/// test, which treated EVERY `#[cfg_attr(...)]` as conditional. That made an
/// ordinary lint/derive payload such as
/// `#[cfg_attr(unix, cfg_attr(debug_assertions, allow(dead_code)))]` look
/// gated, so a valid move of an unconditional `fn` behind that wrapper was
/// falsely rejected by the route-compatibility gate. The recursive rules:
/// - a direct `#[cfg(...)]` attribute is a gate -> `true`;
/// - `#[cfg_attr(pred, payloads...)]` is a gate ONLY when at least one
///   payload is itself `#[cfg(...)]` or a recursive `cfg_attr(...)` whose
///   payload chain contains a `cfg(...)`;
/// - ordinary payloads (`allow(dead_code)`, `derive(...)`,
///   `cfg_attr(debug_assertions, allow(dead_code))`) -> `false`;
/// - a malformed `cfg_attr` whose meta entries cannot be parsed fails closed
///   -> `true` (conservative: treat unknown conditional shape as gated).
///
/// This stays consistent with the private `cfg_atom_set` /
/// `collect_cfg_attr_nested_cfg_atoms` helpers, which only record atoms for
/// nested cfg chains and emit nothing for ordinary-only payloads.
pub fn has_any_cfg_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(attr_introduces_cfg_gate)
}

fn attr_introduces_cfg_gate(attr: &Attribute) -> bool {
    if attr_path_is(attr, "cfg") {
        return true;
    }
    if attr_path_is(attr, "cfg_attr") {
        return cfg_attr_meta_has_cfg_payload(&attr.meta);
    }
    false
}

/// Classify the meta of a `#[cfg_attr(pred, payload, ...)]` attribute.
/// Returns true when any applied payload introduces a cfg gate. A parse
/// failure or a non-list meta fails closed (true).
fn cfg_attr_meta_has_cfg_payload(meta: &Meta) -> bool {
    let Meta::List(list) = meta else {
        return true;
    };
    let Ok(entries) = crate::lints::parse_meta_entries(&list.tokens) else {
        return true;
    };
    // Codex High R11 (Finding 3): an empty payload list such as
    // `#[cfg_attr(unix, cfg_attr())]` recurses here with zero entries. The
    // old `entries[1..]` slice panicked with "start index 1 out of range for
    // slice of length 0". A `cfg_attr()` with no predicate and no applied
    // attribute is malformed; fail closed and treat it as a configuration
    // gate (conservative reachability exclusion), matching the parse-failure
    // branch above.
    if entries.is_empty() {
        return true;
    }
    // entries[0] is the condition predicate; the remaining entries are the
    // attributes applied when the predicate holds.
    entries.iter().skip(1).any(cfg_payload_meta_is_gate)
}

/// Whether a single `cfg_attr` payload meta is a nested `cfg(...)` gate or a
/// further `cfg_attr(...)` wrapper that itself contains a cfg gate.
fn cfg_payload_meta_is_gate(meta: &Meta) -> bool {
    let Meta::List(list) = meta else {
        return false;
    };
    let is_cfg = meta_path_last_is(&list.path, "cfg");
    if is_cfg {
        return true;
    }
    let is_cfg_attr = meta_path_last_is(&list.path, "cfg_attr");
    if is_cfg_attr {
        return cfg_attr_meta_has_cfg_payload(meta);
    }
    false
}

/// Codex High R5 P1-5: extract the normalized atomic configuration set from
/// the `#[cfg(...)]` attributes carried by an item or module declaration.
///
/// Direct `cfg` attributes are flattened with the conservative rules below.
/// Codex High R6 P1-4 additionally walks `#[cfg_attr(...)]` payloads: when a
/// `cfg_attr` applies a nested `cfg(...)` (directly or through further
/// `cfg_attr` wrappers), the composition is recorded as ONE opaque canonical
/// atom `cfg_attr(<pred>,<nested-cfg-meta>)` rather than flattening the
/// predicate into a plain atom. Flattening would make
/// `#[cfg_attr(unix, cfg(windows))]` look like the harmless route atom
/// `{unix}` and let an item `#[cfg(unix)]` pass the subset check despite the
/// contradictory nested gate. `#[cfg_attr(test, allow(...))]` /
/// `#[cfg_attr(feature = "x", derive(Debug))]` apply ordinary attributes and
/// contribute no cfg atom.
///
/// The normalization is deliberately flat and conservative for direct cfgs:
/// - a bare path (`unix`, `test`, `windows`) renders as one canonical atom;
/// - a name-value predicate (`feature = "x"`) renders as one canonical atom;
/// - `all(a, b, ...)` contributes the UNION of its arms' atom sets, because
///   the accumulated atom set along a route represents the conjunction;
/// - `not(...)` and `any(...)` are OPAQUE single canonical atoms, so
///   `not(unix)` never compares equal to `unix` and `any(...)` is not split
///   into its arms;
/// - any other/unknown predicate form is likewise an opaque whole atom.
///
/// Multiple `cfg` attributes are ANDed by rustc; their atom sets are unioned.
pub(crate) fn cfg_atom_set(attrs: &[Attribute]) -> BTreeSet<String> {
    let mut atoms = BTreeSet::new();
    for attr in attrs {
        if attr_path_is(attr, "cfg") {
            collect_cfg_attr_atoms(&attr.meta, &mut atoms);
        } else if attr_path_is(attr, "cfg_attr") {
            collect_cfg_attr_nested_cfg_atoms(&attr.meta, &mut atoms);
        }
    }
    atoms
}

/// Record opaque canonical atoms for every `cfg(...)` applied by a
/// `#[cfg_attr(pred, ...)]` attribute, descending through nested
/// `cfg_attr` payloads (Codex High R6 P1-4).
fn collect_cfg_attr_nested_cfg_atoms(meta: &Meta, out: &mut BTreeSet<String>) {
    let Meta::List(list) = meta else {
        return;
    };
    if !meta_path_last_is(&list.path, "cfg_attr") {
        return;
    }
    let Ok(entries) = crate::lints::parse_meta_entries(&list.tokens) else {
        return;
    };
    let Some(pred) = entries.first() else {
        return;
    };
    let pred_render = render_tokens_normalized(&pred.to_token_stream());
    for applied in entries.iter().skip(1) {
        let is_nested_cfg = matches!(applied, Meta::List(applied_list)
            if meta_path_last_is(&applied_list.path, "cfg"));
        let is_nested_cfg_attr = matches!(applied, Meta::List(applied_list)
            if meta_path_last_is(&applied_list.path, "cfg_attr"));
        if is_nested_cfg {
            out.insert(format!(
                "cfg_attr({pred_render},{})",
                render_meta_canonical(applied)
            ));
        } else if is_nested_cfg_attr {
            // Codex High R7 P1-3: recurse into the inner cfg_attr FIRST into a
            // temporary set. Only when that inner wrapper actually applies a
            // nested `cfg(...)` chain do we record the outer composition. An
            // inner cfg_attr whose payload is an ordinary attribute
            // (`allow(dead_code)`, `derive(...)`, ...) contributes ZERO cfg
            // atoms; emitting the composed opaque atom anyway made
            // `#[cfg_attr(unix, cfg_attr(debug_assertions, allow(dead_code)))]`
            // poison route atom sets and rejected valid moves of
            // `#[cfg(unix)]` items behind that edge.
            //
            // Codex High R9 P1-3: the inner atoms must be RE-WRAPPED by the
            // outer predicate and the standalone inner atoms must NOT be
            // propagated into `out`. The old `out.extend(nested_atoms)`
            // leaked `cfg_attr(inner,cfg(...))` as a sibling atom of the
            // fully-wrapped chain, so an item gated by the full outer+inner
            // chain matched a destination edge carrying only the inner
            // wrapper and an over-gated move was wrongly accepted. The exact
            // atom set for `#[cfg_attr(O, cfg_attr(I, cfg(C)))]` is now the
            // single fully-wrapped atom `cfg_attr(O,cfg_attr(I,cfg(C)))`.
            let mut nested_atoms = BTreeSet::new();
            collect_cfg_attr_nested_cfg_atoms(applied, &mut nested_atoms);
            for inner_atom in nested_atoms {
                out.insert(format!("cfg_attr({pred_render},{inner_atom})"));
            }
        }
    }
}

/// Canonical rendering of a parsed [`Meta`] for cfg-atom identity. List
/// metas are reconstructed as `<last-path-ident>(<normalized inner tokens>)`
/// so `cfg(windows)` does not acquire the whitespace that
/// [`render_tokens_normalized`] inserts between the path identifier and the
/// parenthesis group of a whole `Meta::List` token stream.
fn render_meta_canonical(meta: &Meta) -> String {
    match meta {
        Meta::List(list) => {
            let name = list
                .path
                .segments
                .last()
                .map(|segment| ident_normalized(&segment.ident))
                .unwrap_or_default();
            format!("{name}({})", render_tokens_normalized(&list.tokens))
        }
        _ => render_tokens_normalized(&meta.to_token_stream()),
    }
}

/// Unwrap the outer `cfg(...)` attribute wrapper. Under syn 3,
/// `#[cfg(all(unix, feature = "x"))]` parses to
/// `Meta::List { path: Path("cfg"), tokens: all(unix, feature = "x") }`;
/// the actual predicate is the single [`Meta`] parsed from `list.tokens`.
/// Inspecting `list.path` directly would see the outer name `cfg` and never
/// split `all(...)`.
fn collect_cfg_attr_atoms(meta: &Meta, out: &mut BTreeSet<String>) {
    if let Meta::List(list) = meta
        && meta_path_last_is(&list.path, "cfg")
    {
        match syn::parse2::<Meta>(list.tokens.clone()) {
            Ok(predicate) => collect_cfg_predicate_atoms(&predicate, out),
            // Malformed predicate: keep the whole attribute as one opaque atom.
            Err(_) => {
                out.insert(render_tokens_normalized(&meta.to_token_stream()));
            }
        }
    } else {
        collect_cfg_predicate_atoms(meta, out);
    }
}

fn collect_cfg_predicate_atoms(meta: &Meta, out: &mut BTreeSet<String>) {
    match meta {
        Meta::Path(path) => {
            out.insert(render_tokens_normalized(&path.to_token_stream()));
        }
        Meta::NameValue(name_value) => {
            out.insert(render_tokens_normalized(&name_value.to_token_stream()));
        }
        Meta::List(list) => {
            let name = list
                .path
                .segments
                .last()
                .map(|segment| ident_normalized(&segment.ident));
            if name.as_deref() == Some("all") {
                // `all(...)` splits into the union of its arm atoms. A parse
                // failure falls back to the opaque whole predicate.
                match crate::lints::parse_meta_entries(&list.tokens) {
                    Ok(arms) => {
                        for arm in &arms {
                            collect_cfg_predicate_atoms(arm, out);
                        }
                    }
                    Err(_) => {
                        out.insert(render_tokens_normalized(&meta.to_token_stream()));
                    }
                }
            } else {
                // `not(...)` / `any(...)` and every other list predicate stay
                // opaque canonical atoms; only `all(...)` is split (R5 P1-5).
                out.insert(render_tokens_normalized(&meta.to_token_stream()));
            }
        }
    }
}

/// Whether `atoms` (the cumulative edge configuration) is compatible with an
/// item's own configuration set under the R5 P1-5 subset rule: every edge
/// atom must be declared by the item. An unconditional item (`item_cfgs`
/// empty) therefore only accepts a cfg-free route.
pub(crate) fn edge_cfgs_compatible(
    edge_cfgs: &BTreeSet<String>,
    item_cfgs: &BTreeSet<String>,
) -> bool {
    edge_cfgs.is_subset(item_cfgs)
}

/// Evaluate a restricted `cfg` predicate token stream.
///
/// Returns `Some(true/false)` when the predicate's truth value is provable
/// from literal booleans and the combinators `not`/`all`/`any`; `None` for
/// unknown cfg keys (e.g. `unix`, `feature = "x"`) which must never be assumed
/// false.
fn cfg_predicate_value(tokens: &TokenStream) -> Option<bool> {
    let expr = syn::parse2::<Expr>(tokens.clone()).ok()?;
    eval_cfg_expr(&expr)
}

fn cfg_predicate_is_false(tokens: &TokenStream) -> bool {
    cfg_predicate_value(tokens) == Some(false)
}

fn eval_cfg_expr(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Lit(lit) => match &lit.lit {
            syn::Lit::Bool(b) => Some(b.value),
            _ => None,
        },
        Expr::Paren(paren) => eval_cfg_expr(&paren.expr),
        Expr::Group(group) => eval_cfg_expr(&group.expr),
        Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Not(_)) => {
            eval_cfg_expr(&unary.expr).map(|value| !value)
        }
        Expr::Path(path) => {
            let ident = path
                .path
                .segments
                .last()
                .map(|seg| ident_normalized(&seg.ident))?;
            match ident.as_str() {
                "true" => Some(true),
                "false" => Some(false),
                _ => None,
            }
        }
        Expr::Call(call) => {
            let Expr::Path(callee_path) = &*call.func else {
                return None;
            };
            let name = callee_path
                .path
                .segments
                .last()
                .map(|seg| ident_normalized(&seg.ident))?;
            let args: Vec<&Expr> = call.args.iter().collect();
            match name.as_str() {
                "not" if args.len() == 1 => eval_cfg_expr(args[0]).map(|v| !v),
                "all" => {
                    // Codex High R7 P2-1: evaluate EVERY arm instead of
                    // returning `None` on the first unknown operand. A
                    // provably-false arm (e.g. an empty `any()` which is
                    // `Some(false)`) decides the conjunction as `Some(false)`
                    // even when an earlier arm is unknown; unknown arms only
                    // prevent a provable `Some(true)` conclusion.
                    let mut all_known_true = true;
                    for arg in args {
                        match eval_cfg_expr(arg) {
                            Some(false) => return Some(false),
                            Some(true) => {}
                            None => all_known_true = false,
                        }
                    }
                    if all_known_true { Some(true) } else { None }
                }
                "any" => {
                    // Symmetric R7 P2-1 rule: a provably-true arm decides
                    // `Some(true)`; after all arms, `Some(false)` only when
                    // every arm is known false (vacuously true for `any()`
                    // with zero args); any unknown arm yields `None`.
                    let mut all_known_false = true;
                    for arg in args {
                        match eval_cfg_expr(arg) {
                            Some(true) => return Some(true),
                            Some(false) => {}
                            None => all_known_false = false,
                        }
                    }
                    if all_known_false { Some(false) } else { None }
                }
                _ => None,
            }
        }
        // `feature = "x"` parses as an assignment, and every other
        // unrecognized expression form is an unknown configuration key.
        _ => None,
    }
}

/// Codex High R4 P1-8 / R5 P1-9: return the static family name of a
/// source-relative include macro invoked anywhere inside `item`
/// (`include!`, `include_str!`, `include_bytes!`), including calls nested
/// inside opaque macro argument streams such as
/// `wrapper!(include_bytes!("policy.bin"))` or
/// `cfg_if! { ... include!("...") ... }`. `macro_rules! include { ... }`
/// definitions are NOT matched: the rule name is followed by a delimiter group
/// with no `!` bang token.
fn find_source_relative_include(item: &Item) -> Option<&'static str> {
    struct IncludeVisitor<'a>(&'a mut Option<&'static str>);
    impl<'ast> Visit<'ast> for IncludeVisitor<'_> {
        fn visit_macro(&mut self, mac: &'ast syn::Macro) {
            if self.0.is_none() {
                // Direct macro invocation at an AST-visible position (including
                // multi-segment paths whose final segment is the family name).
                if let Some(last) = mac.path.segments.last()
                    && let Some(family) = include_family_name(&last.ident.to_string())
                {
                    *self.0 = Some(family);
                }
                // R5 P1-9: the macro's own argument token stream is opaque to
                // syn traversal; walk it recursively for nested include calls.
                if self.0.is_none() {
                    *self.0 = scan_include_in_token_stream(&mac.tokens);
                }
            }
            visit::visit_macro(self, mac);
        }
    }
    let mut found = None;
    let mut visitor = IncludeVisitor(&mut found);
    visitor.visit_item(item);
    found
}

/// Map an include-family identifier to its static diagnostic name.
fn include_family_name(name: &str) -> Option<&'static str> {
    // Codex High R6 P1-7: a raw identifier such as `r#include!` renders with
    // the `r#` prefix through `Ident::to_string`; strip it before matching so
    // the raw-keyword spelling is still recognized as an include family.
    let bare = name.strip_prefix("r#").unwrap_or(name);
    match bare {
        "include" => Some("include"),
        "include_str" => Some("include_str"),
        "include_bytes" => Some("include_bytes"),
        _ => None,
    }
}

/// Recursively scan a `proc_macro2` token stream for an include-family macro
/// call. Every `TokenTree::Group` is descended into so calls nested inside
/// `(...)` / `{...}` / `[...]` (and inside nested macro arguments) are found.
fn scan_include_in_token_stream(stream: &TokenStream) -> Option<&'static str> {
    let trees: Vec<TokenTree> = stream.clone().into_iter().collect();
    scan_include_in_trees(&trees)
}

fn scan_include_in_trees(trees: &[TokenTree]) -> Option<&'static str> {
    // Descend into groups first.
    for tree in trees {
        if let TokenTree::Group(group) = tree
            && let Some(found) = scan_include_in_token_stream(&group.stream())
        {
            return Some(found);
        }
    }
    // Detect a path (optionally multi-segment `a::b::include_bytes`) whose
    // final identifier is an include family, immediately followed by `!` and a
    // delimiter group — the syntactic shape of a macro invocation.
    let mut i = 0usize;
    while i < trees.len() {
        if let TokenTree::Ident(ident) = &trees[i] {
            let mut path_end = i;
            let mut last_name = ident.to_string();
            // Consume chained `:: Ident` path segments.
            loop {
                let is_colon = |tt: Option<&TokenTree>| matches!(tt, Some(TokenTree::Punct(punct)) if punct.as_char() == ':');
                let next_ident = trees.get(path_end + 3);
                if is_colon(trees.get(path_end + 1))
                    && is_colon(trees.get(path_end + 2))
                    && let Some(TokenTree::Ident(next)) = next_ident
                {
                    path_end += 3;
                    last_name = next.to_string();
                } else {
                    break;
                }
            }
            if let Some(family) = include_family_name(&last_name)
                && let Some(TokenTree::Punct(bang)) = trees.get(path_end + 1)
                && bang.as_char() == '!'
                && matches!(trees.get(path_end + 2), Some(TokenTree::Group(_)))
            {
                return Some(family);
            }
        }
        i += 1;
    }
    None
}

/// Head-side `mod <name>;` declaration information used for exact matching.
///
/// Declarations are kept in insertion order as a list (not a name-keyed map)
/// so two declarations with the same name under mutually exclusive
/// `#[cfg(...)]` predicates (`#[cfg(unix)] mod existing;` /
/// `#[cfg(not(unix))] mod existing;`) are both preserved and matched as a
/// multiset (Codex High R2 P2-1).
#[derive(Debug, Clone)]
struct HeadModDecl {
    /// Module name.
    name: String,
    /// Whitespace-normalized full item token vector (attrs + `mod name;`).
    raw_tokens: Vec<String>,
    /// Explicit `#[path = "..."]` value, if any.
    path_attr: Option<String>,
    /// Canonical outer header signature (non-doc attrs + visibility + mod name).
    header_sig: Vec<String>,
    /// Number of `macro_rules!` definitions preceding this declaration in the
    /// head source's top-level sequence (Codex High R4 P1-6).
    macro_rank: usize,
    /// True when the declaration carries a `#[cfg(...)]` predicate that is
    /// provably false for every target (R4 P1-5).
    cfg_provably_false: bool,
    /// True when the declaration carries any `#[cfg(...)]` / `#[cfg_attr(...)]`
    /// attribute (R4 P1-5 unconditional reachability).
    has_cfg_attr: bool,
    /// Normalized atomic cfg set of the declaration's own `#[cfg(...)]`
    /// attributes (R5 P1-5 subset route gate).
    cfg_atoms: BTreeSet<String>,
    /// True when the declaration carries `#[macro_use]` directly or via
    /// `#[cfg_attr(.., macro_use)]`, mirroring the predicate in
    /// `macro_boundary_ranks` (Codex High R15 F1). Used by the retained-rank
    /// counter so a kept/extracted macro-use module counts as a retained
    /// macro boundary for downstream moved items.
    is_macro_use: bool,
}

/// One distinct live `mod` declaration route that resolves to a reachable file
/// (Codex High R5 P1-7, refined by R6 P1-5). The cumulative cfg sets and head
/// root ranks for a target are tracked separately in
/// [`Reachability::route_cfg_sets`] and [`Reachability::root_ranks`]; the
/// cumulative added macro ranks in [`Reachability::cum_ranks`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ModRoute {
    /// Repository-relative file containing the declaration.
    declaring_file: String,
    /// Declared module name.
    mod_name: String,
    /// Explicit `#[path = "..."]` value, if any.
    path_attr: Option<String>,
    /// Unique identity of the declaration SITE within its declaring file
    /// (R6 P1-5): `top#<ParsedItem.top_index>` for physical-file items,
    /// `inline-child#<ordinal>` for an out-of-line child of an inline level,
    /// `head-decl-<n>` for a head top-level `mod` slot. Two distinct
    /// declarations with the same name/path/cfg no longer collapse.
    decl_site: String,
    /// Sorted normalized cumulative cfg atom vector observed on the route
    /// (R6 P1-5 identity component; distinguishes the dual-cfg declaration
    /// shapes `#[cfg(unix)] mod m;` vs `#[cfg(all(unix, ...))] mod m;`).
    edge_cfg_key: Vec<String>,
}

/// An out-of-line `mod child;` declaration contained in an inline module body.
#[derive(Debug, Clone)]
struct ChildModDecl {
    /// Module label (`mod child;`).
    label: String,
    /// Module name (`child`).
    name: String,
    /// Explicit `#[path = "..."]` value on the child declaration, if any.
    path_attr: Option<String>,
    /// Whitespace-normalized full item token vector (attrs + declaration).
    raw_tokens: Vec<String>,
    /// Number of `macro_rules!` definitions preceding this child declaration
    /// within the enclosing inline body sequence (R4 P1-6).
    macro_rank: usize,
    /// Normalized atomic cfg set of the child declaration's own `#[cfg(...)]`
    /// attributes (R5 P1-5 nested inline-stack cfgs).
    cfg_atoms: BTreeSet<String>,
    /// True when the child carries any `#[cfg(...)]` / `#[cfg_attr(...)]`
    /// attribute (R4 P1-5 unconditional route tracking through inline stacks).
    has_cfg_attr: bool,
    /// True when the child's `#[cfg(...)]` predicate is provably false
    /// (R5 P1-5: dead inline-stack edges are not enumerated as live routes).
    cfg_provably_false: bool,
    /// Ordinal of this out-of-line child declaration among the level's
    /// out-of-line `mod` children in source order (R6 P1-5 `decl_site`).
    site_ordinal: usize,
}

/// Structured recursive view of an inline `mod name { ... }` block (R4 P1-4).
///
/// The root externalized inline module is represented by
/// [`ItemKind::InlineMod`]; nested inline modules inside it are carried here so
/// their child-module resolution can be checked recursively.
#[derive(Debug, Clone)]
struct InlineTree {
    /// Module name.
    name: String,
    /// Canonical outer header signature (attrs + visibility + `mod name`).
    outer_header: Vec<String>,
    /// Explicit `#[path = "..."]` on the inline block itself, if any.
    path_attr: Option<String>,
    /// Out-of-line child `mod child;` declarations directly in this block.
    child_mods: Vec<ChildModDecl>,
    /// Nested inline modules directly in this block.
    nested_inlines: Vec<InlineTree>,
    /// Macro-boundary rank of this inline block among its sibling items.
    macro_rank: usize,
    /// Normalized atomic cfg set of the inline block's own `#[cfg(...)]`
    /// attributes (R5 P1-5).
    cfg_atoms: BTreeSet<String>,
    /// True when the inline block carries any `#[cfg(...)]` / `#[cfg_attr(...)]`
    /// attribute (R4 P1-5 unconditional route tracking through inline stacks).
    has_cfg_attr: bool,
    /// True when the inline block's `#[cfg(...)]` predicate is provably false
    /// (R5 P1-5: a dead inline stack contributes no live routes).
    cfg_provably_false: bool,
}

#[derive(Debug, Clone)]
enum ItemKind {
    HeaderUse,
    HeaderModDecl {
        name: String,
        /// Explicit `#[path = "..."]` value on the declaration, if any.
        path_attr: Option<String>,
        /// Canonical outer header signature for inline-module externalization.
        header_sig: Vec<String>,
    },
    InlineMod {
        name: String,
        body_tokens: Vec<String>,
        /// Canonical outer header signature of the inline module
        /// (`#[cfg(test)]`, `#[allow(...)]`, visibility, `mod name`).
        outer_header: Vec<String>,
        /// Canonical non-doc inner attribute signatures (`#![...]`).
        inner_attrs: Vec<String>,
        /// Out-of-line child `mod child;` declarations contained in the block.
        child_mods: Vec<ChildModDecl>,
        /// Explicit `#[path = "..."]` on the inline block itself (R4 P1-4).
        path_attr: Option<String>,
        /// Nested inline modules, checked recursively (R4 P1-4).
        nested_inlines: Vec<InlineTree>,
    },
    MovedBody {
        tokens: Vec<String>,
        /// Tokens with the leading visibility modifier removed (all forms).
        visibility_stripped: Vec<String>,
        /// Strict visibility class of the base item (R4 P2-2).
        vis: VisibilityKind,
        /// True when this item is itself a `macro_rules!` definition (R4 P1-6).
        is_macro_rules: bool,
    },
}

#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // independent extraction predicates; F1 adds is_macro_use_mod
struct ParsedItem {
    label: String,
    kind: ItemKind,
    raw_tokens: Vec<String>,
    is_glob_use: bool,
    non_test_attrs: Vec<String>,
    /// Macro-boundary rank in the item's own top-level sequence (R4 P1-6).
    macro_rank: usize,
    /// Zero-based index of the item in its source file's top-level sequence
    /// (R5 P1-8 retained-macro rank lookup).
    top_index: usize,
    /// Whether the item carries any `#[cfg]`/`#[cfg_attr]` attribute (R4 P1-5).
    has_cfg_attr: bool,
    /// Whether the item carries a provably-false `#[cfg(...)]` (R4 P1-5).
    cfg_provably_false: bool,
    /// Normalized atomic cfg set of the item's own `#[cfg(...)]` attributes
    /// (R5 P1-5 subset route gate).
    cfg_atoms: BTreeSet<String>,
    /// Source-relative include-family macro invoked by this item, if any (R4 P1-8).
    source_include: Option<&'static str>,
    /// True for a top-level `mod` carrying `#[macro_use]` directly or through
    /// `#[cfg_attr(.., macro_use)]` — the exact predicate `macro_boundary_ranks`
    /// uses to assign macro ranks (Codex High R15 F1).
    is_macro_use_mod: bool,
}

impl ItemKind {
    /// Outer header signature for module kinds (inline block or out-of-line decl).
    fn outer_header(&self) -> &[String] {
        match self {
            ItemKind::InlineMod { outer_header, .. } => outer_header,
            ItemKind::HeaderModDecl { header_sig, .. } => header_sig,
            _ => &[],
        }
    }
}

/// Verify that `(head_source, added_files)` is a pure token-preserving split of `base_source`.
///
/// `source_path` is the repository-relative path of the declaring source file
/// (the `move-check` `<source>` positional), used for exact Rust module
/// resolution (`mod foo;` -> `<module_dir>/foo.rs`).
///
/// This is the library entry point used by unit tests; the CLI additionally
/// supplies the full head tree via [`verify_pure_move_with_context`] /
/// [`verify_pure_move_with_tree_modes`].
pub fn verify_pure_move(
    source_path: &str,
    base_source: &str,
    head_source: &str,
    added_files: &[(&str, &str)],
) -> MoveCheckReport {
    verify_pure_move_with_context(
        source_path,
        base_source,
        head_source,
        added_files,
        None,
        None,
    )
}

/// Full roots-aware verification entry (Codex High R4 P1-3).
///
/// `target_roots` is the set of Cargo target source roots extracted from the
/// head manifests (see [`extract_cargo_target_roots`]); `None` applies the
/// standard Cargo spelling rules only.
///
/// This legacy entry supplies no non-regular head tree mode map, so the R14
/// P1-5 symlink/gitlink activation gate is inert; the CLI calls
/// [`verify_pure_move_with_tree_modes`] with the complete `ls-tree` mode split.
#[allow(clippy::too_many_lines)]
pub fn verify_pure_move_with_context(
    source_path: &str,
    base_source: &str,
    head_source: &str,
    added_files: &[(&str, &str)],
    head_rust_paths: Option<&[String]>,
    target_roots: Option<&BTreeSet<String>>,
) -> MoveCheckReport {
    verify_pure_move_with_tree_modes(
        source_path,
        base_source,
        head_source,
        added_files,
        head_rust_paths,
        target_roots,
        None,
    )
}

/// Codex High R14 P1-5 entry: identical to [`verify_pure_move_with_context`]
/// but additionally receives the head tree's NON-regular entries as a
/// `repository-relative path -> git mode` map (symlinks `120000`, gitlinks
/// `160000`, and any other non-regular mode). Every resolved module candidate
/// that exactly matches such an entry or passes through one via an ancestor
/// directory is rejected with a path+mode violation before any blob is read
/// as Rust source. `None` disables the gate for legacy callers and unit tests
/// that only construct the regular path set.
#[allow(clippy::too_many_lines)]
pub fn verify_pure_move_with_tree_modes(
    source_path: &str,
    base_source: &str,
    head_source: &str,
    added_files: &[(&str, &str)],
    head_rust_paths: Option<&[String]>,
    target_roots: Option<&BTreeSet<String>>,
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
) -> MoveCheckReport {
    // Candidate-independent structural violations (inner-attr signature,
    // parse failures, cfg-path redirects, macro boundary order, added-file
    // loading). The retention-subset search below only re-runs the matching
    // gates and can never repair these.
    let mut early_violations: Vec<MoveViolation> = Vec::new();

    // Normalize the declaring path once so `./src/big.rs` and `src/big.rs`
    // resolve to the same repo-relative module candidates.
    let source_path = match normalize_repo_relative(source_path.replace('\\', "/").as_str()) {
        Ok(normalized) => normalized,
        Err(message) => {
            early_violations.push(MoveViolation {
                location: source_path.to_string(),
                message,
            });
            return failure_report(early_violations, Vec::new());
        }
    };

    // P1-5: file-level inner attributes of the declared source must be
    // identical on both sides (doc-only inner attributes are ignored).
    match (
        file_inner_attr_signature(base_source),
        file_inner_attr_signature(head_source),
    ) {
        (Ok(base_attrs), Ok(head_attrs)) => {
            if base_attrs != head_attrs {
                early_violations.push(MoveViolation {
                    location: source_path.clone(),
                    message: format!(
                        "file-level inner attributes changed between base and head \
                         (base={base_attrs:?}, head={head_attrs:?}); move `#![...]` \
                         attributes only together with the item they belong to"
                    ),
                });
            }
        }
        (Err(v), _) | (_, Err(v)) => early_violations.push(v),
    }

    let Ok(base_items) = extract_items("base", base_source).map_err(|v| early_violations.push(v))
    else {
        return failure_report(early_violations, Vec::new());
    };
    let Ok(head_items) = extract_items("head", head_source).map_err(|v| early_violations.push(v))
    else {
        return failure_report(early_violations, Vec::new());
    };

    // P1-4: conditional `#[cfg_attr(..., path = ...)]` module redirects are
    // rejected on the source endpoints and every added file.
    early_violations.extend(cfg_attr_path_violations("base", base_source));
    early_violations.extend(cfg_attr_path_violations("head", head_source));
    for (path, text) in added_files {
        early_violations.extend(cfg_attr_path_violations(path, text));
    }

    // P1-7: extracted inline modules must not cross `macro_rules!` textual
    // scoping boundaries. This Phase-2 pairing is retention-independent and
    // stays an early veto. The Phase-1 kept-item rank/identity check is
    // retention-aware and runs inside `run_move_match_pipeline` for both the
    // greedy pass and every subset candidate (Codex High R11 Finding 2).
    early_violations.extend(macro_boundary_inline_mod_violations(
        base_source,
        head_source,
    ));

    let added_map = load_added_files(added_files, &mut early_violations);
    if !early_violations.is_empty() {
        return failure_report(early_violations, Vec::new());
    }

    // Flags produced while collecting the head view are independent of the
    // retention choice; each pipeline evaluation clones this seed and appends
    // its own matching flags.
    let mut head_flags: Vec<MoveFlag> = Vec::new();
    let head = collect_head_items(&base_items, &head_items, &mut head_flags);

    // R4 P1-5/P1-6: compute dual reachability and root-rank propagation from
    // the head tree BEFORE matching so the moved-body rank and unconditional
    // gates can consult it. Reachability depends only on the head tree and the
    // added files, NOT on which duplicate macro the greedy matcher retains, so
    // it is computed once and shared by every candidate evaluation.
    let tree_set: Option<BTreeSet<String>> =
        head_rust_paths.map(|paths| paths.iter().cloned().collect());
    let reach = tree_set.as_ref().map(|tree| {
        compute_reachable_rust_files(
            &source_path,
            &head_items,
            &head.mod_decls,
            &added_map,
            tree,
            target_roots,
        )
    });

    // Greedy first-fit retention — the historical behavior. A clean greedy
    // result is returned immediately so every existing green fixture follows
    // the exact pre-R10 code path.
    let greedy = run_move_match_pipeline(
        &source_path,
        base_source,
        head_source,
        &base_items,
        &head_items,
        &head,
        &added_map,
        tree_set.as_ref(),
        reach.as_ref(),
        target_roots,
        head_nonregular_modes,
        &head_flags,
        None,
    );

    if !early_violations.is_empty() {
        return MoveCheckReport {
            ok: false,
            violations: early_violations
                .into_iter()
                .chain(greedy.violations)
                .collect(),
            flags: greedy.flags,
            moved_items: greedy.moved_items,
        };
    }
    if greedy.ok {
        return greedy;
    }

    // Codex High R10 P1-1: the greedy first-fit pairs a single head kept slot
    // with the FIRST of several token-identical `macro_rules!` definitions.
    // In the Codex fixture the head's retained macro is the LATER duplicate
    // (base idx2) while the EARLIER duplicate (base idx0) is the macro co-moved
    // with the `fn` that textually uses it; greedy retention of idx0 inflates
    // the moved fn's retained rank (1 vs the head `mod` root rank {0}) and
    // falsely rejects a valid move. When the greedy failure is a macro-rank
    // violation and ambiguous duplicate macro groups exist with
    // `0 < R < K` head slots, enumerate deterministic retention subsets and
    // re-run the full gate pipeline per candidate; adopt the first
    // zero-violation outcome. Otherwise keep the default greedy report.
    if macro_rank_violation_present(&greedy.violations) {
        // Codex High R12 Finding 3: when no ambiguous duplicate group exists
        // (e.g. a single top-level `macro_rules!` moved out while every kept
        // call site uses a qualified path or a function-local shadow binding,
        // so the R12 lexical-scope collector proves no kept call binds the
        // moved macro), the greedy first-fit assignment is unambiguous but the
        // default checker still adjudicates kept ranks in raw mode
        // (`retention = None`), which vetoes the valid extraction before any
        // candidate search. Re-run the FULL pipeline with the greedy
        // assignment evaluated under retention-ADJUSTED ranks: an empty
        // `MacroRetentionCandidate` forces no slot, so matching is identical
        // to the greedy pass while `macro_boundary_kept_rank_violations`
        // counts only retained preceding macros. The mode-independent
        // retained-slot token identity check still rejects reordered distinct
        // definitions (Finding 1).
        let greedy_candidate = MacroRetentionCandidate::default();
        let greedy_adjusted = run_move_match_pipeline(
            &source_path,
            base_source,
            head_source,
            &base_items,
            &head_items,
            &head,
            &added_map,
            tree_set.as_ref(),
            reach.as_ref(),
            target_roots,
            head_nonregular_modes,
            &head_flags,
            Some(&greedy_candidate),
        );
        if greedy_adjusted.ok {
            return greedy_adjusted;
        }

        let groups = duplicate_macro_rule_groups(&base_items, &head.kept_items);
        if !groups.is_empty() {
            for candidate in enumerate_macro_retention_candidates(&groups) {
                let report = run_move_match_pipeline(
                    &source_path,
                    base_source,
                    head_source,
                    &base_items,
                    &head_items,
                    &head,
                    &added_map,
                    tree_set.as_ref(),
                    reach.as_ref(),
                    target_roots,
                    head_nonregular_modes,
                    &head_flags,
                    Some(&candidate),
                );
                if report.ok {
                    return report;
                }
            }
        }
    }

    greedy
}

/// Run the complete 1:1 matching + gate pipeline for one fixed macro
/// retention choice. `retention = None` selects the greedy first-fit matching
/// (the default); `Some(candidate)` forces the enumerated retention subset
/// for ambiguous token-identical `macro_rules!` groups (Codex High R10 P1-1).
/// Every run uses fresh violation/flag/accumulator state so candidate
/// evaluations cannot contaminate each other or the greedy fallback.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
fn run_move_match_pipeline<'a>(
    source_path: &str,
    base_source: &str,
    head_source: &str,
    base_items: &[ParsedItem],
    head_items: &[ParsedItem],
    head: &HeadCollection,
    added_map: &'a [AddedFile<'a>],
    tree_set: Option<&BTreeSet<String>>,
    reach: Option<&Reachability>,
    target_roots: Option<&BTreeSet<String>>,
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
    seed_flags: &[MoveFlag],
    retention: Option<&MacroRetentionCandidate>,
) -> MoveCheckReport {
    let mut violations: Vec<MoveViolation> = Vec::new();
    let mut flags: Vec<MoveFlag> = seed_flags.to_vec();

    // Codex High R11 Finding 2: the kept-item macro boundary rank and
    // invocation-identity gates are evaluated per retention choice. The
    // greedy (`None`) run reproduces the historical raw comparison; each
    // subset candidate gets the retention-adjusted, identity-aware check.
    violations.extend(macro_boundary_kept_rank_violations(
        base_source,
        head_source,
        retention,
    ));

    let (base_remaining, matched_head_mod_slots) = match_head_against_base(
        base_items,
        &head.kept_items,
        &head.use_tokens,
        &head.mod_decls,
        &mut flags,
        &mut violations,
        retention,
    );
    let added_body_items = flatten_added_items(added_map, &mut flags);

    // R5 P1-8: for every base top-level item index, count the RETAINED
    // (head-kept, 1:1 matched) top-level `macro_rules!` definitions preceding
    // it. This is the external rank a co-moved group must preserve against the
    // head `mod` root position.
    //
    // Codex High R9 P1-5: retention is decided by the exact 1-to-1 match
    // outcome (`base_remaining` = base items that did NOT consume a head kept
    // slot), NOT by a `BTreeSet<&Vec<String>>` of token vectors. A token-set
    // collapsed two token-identical `macro_rules!` definitions into one entry,
    // so when the first identical macro stayed in the head source and the
    // second was moved into an added file, BOTH base macros were counted as
    // retained and the moved `fn`'s base rank was inflated by one, rejecting
    // the valid `1 + 1 + 0 = 2` chain.
    let removed_top_indices: BTreeSet<usize> =
        base_remaining.iter().map(|item| item.top_index).collect();
    let mut base_retained_before: BTreeMap<usize, usize> = BTreeMap::new();
    let mut retained_macro_count = 0usize;
    for item in base_items {
        base_retained_before.insert(item.top_index, retained_macro_count);
        let retained_rules = matches!(
            &item.kind,
            ItemKind::MovedBody {
                is_macro_rules: true,
                ..
            }
        ) && !removed_top_indices.contains(&item.top_index);
        // Codex High R15 F1: a top-level `#[macro_use]` module is itself a
        // macro boundary (exactly as `macro_boundary_ranks` counts it). It
        // contributes to the retained rank when it stays in the head as a
        // HeaderModDecl, stays as a retained InlineMod, or is extracted in
        // place to a matching head `#[macro_use] mod ...;` slot of the same
        // `(name, outer header signature, macro_rank)` (the extraction
        // checker verifies the added target carries the identical body).
        let retained_macro_use_mod = item.is_macro_use_mod
            && match &item.kind {
                ItemKind::HeaderModDecl { .. } => !removed_top_indices.contains(&item.top_index),
                ItemKind::InlineMod {
                    name, outer_header, ..
                } => {
                    !removed_top_indices.contains(&item.top_index)
                        || head.mod_decls.iter().any(|h| {
                            h.is_macro_use
                                && h.name == *name
                                && h.header_sig == *outer_header
                                && h.macro_rank == item.macro_rank
                        })
                }
                _ => false,
            };
        if retained_rules || retained_macro_use_mod {
            retained_macro_count += 1;
        }
    }

    let mut claimed_targets: BTreeSet<String> = BTreeSet::new();
    let mut claimed_head_mod_slots: BTreeSet<usize> = BTreeSet::new();
    let mut inline_claims: Vec<InlineClaim> = Vec::new();
    let mut rank_pairs: Vec<RankPair> = Vec::new();
    let outcome = {
        let mut accum = MatchAccum {
            claimed_targets: &mut claimed_targets,
            claimed_head_mod_slots: &mut claimed_head_mod_slots,
            inline_claims: &mut inline_claims,
            flags: &mut flags,
            violations: &mut violations,
            source_path,
            target_roots,
            head_nonregular_modes,
            rank_pairs: &mut rank_pairs,
            base_retained_before: &base_retained_before,
        };
        match_removed_base_items(
            source_path,
            &base_remaining,
            &head.mod_decls,
            added_map,
            &added_body_items,
            &mut accum,
        )
    };
    let moved_items = outcome.moved_items;

    violations.extend(added_inner_attr_violations(added_map, &claimed_targets));

    // R4 P1-6 + R5 P1-8: macro-boundary rank preservation for ordinary moved
    // bodies and retained-macro containment for co-moved groups.
    violations.extend(check_moved_body_macro_ranks(&rank_pairs, reach));

    // R4 P1-5: unconditional base items must land in unconditionally reachable
    // files; unconditional extracted inline modules likewise.
    violations.extend(check_unconditional_reachability(
        &rank_pairs,
        &inline_claims,
        reach,
    ));

    // R5 P1-5: every moved item/inline module needs at least one live route
    // whose cumulative cfg atoms are a subset of the item's own cfg atoms.
    violations.extend(check_cfg_route_compatibility(
        &rank_pairs,
        &inline_claims,
        reach,
    ));

    // Codex High R3 P1-5/P1-8 + R4 P2-1/P1-5 + R5 P1-7/P2-5: with the head
    // tree available, run declaration-scoped ambiguity, reachability,
    // distinct-route, and the new-mod-activates-pre-existing-file gates.
    if let (Some(tree), Some(reach)) = (tree_set, reach) {
        violations.extend(head_tree_gate_violations(
            source_path,
            head_items,
            &head.mod_decls,
            &matched_head_mod_slots,
            &claimed_head_mod_slots,
            added_map,
            &added_body_items,
            &outcome.matched_added,
            &claimed_targets,
            tree,
            reach,
            target_roots,
            head_nonregular_modes,
        ));
    }

    MoveCheckReport {
        ok: violations.is_empty(),
        violations,
        flags,
        moved_items,
    }
}

/// A deterministic retention choice for one evaluation of the P1-1 search.
/// `forced_retained` lists base top-level indices of duplicate
/// `macro_rules!` groups that THIS candidate pairs with head kept slots (the
/// macro stays in the head source); `forced_removed` lists the sibling indices
/// that must instead remain in `base_remaining` and be matched into added
/// files. Indices outside these sets use the ordinary greedy first-fit.
#[derive(Debug, Clone, Default)]
struct MacroRetentionCandidate {
    forced_retained: BTreeSet<usize>,
    forced_removed: BTreeSet<usize>,
}

/// One token-identical group of top-level `macro_rules!` definitions in the
/// base source with `K` members and `R` matching head kept slots
/// (`0 < R < K`), i.e. the ambiguous shape the P1-1 subset search resolves.
#[derive(Debug, Clone)]
struct DuplicateMacroGroup {
    /// Base top-level indices of the identical definitions, in source order.
    base_indices: Vec<usize>,
    /// Number of head kept token slots carrying the same macro token vector.
    head_slots: usize,
}

/// Collect the ambiguous duplicate `macro_rules!` groups that can make the
/// greedy first-fit retention choose the wrong identical definition.
fn duplicate_macro_rule_groups(
    base_items: &[ParsedItem],
    head_kept: &[Vec<String>],
) -> Vec<DuplicateMacroGroup> {
    // Token vector -> base top indices of top-level macro_rules definitions.
    let mut groups: BTreeMap<Vec<String>, Vec<usize>> = BTreeMap::new();
    for item in base_items {
        if matches!(
            &item.kind,
            ItemKind::MovedBody {
                is_macro_rules: true,
                ..
            }
        ) {
            groups
                .entry(item.raw_tokens.clone())
                .or_default()
                .push(item.top_index);
        }
    }
    let mut result = Vec::new();
    for (tokens, base_indices) in groups {
        let k = base_indices.len();
        if k < 2 {
            continue;
        }
        let r = head_kept.iter().filter(|tok| *tok == &tokens).count();
        if r > 0 && r < k {
            result.push(DuplicateMacroGroup {
                base_indices,
                head_slots: r,
            });
        }
    }
    // Deterministic order: earliest base index first.
    result.sort_by_key(|g| g.base_indices.first().copied().unwrap_or(usize::MAX));
    result
}

/// Maximum number of retention combinations evaluated across all ambiguous
/// groups (the cartesian product is capped to keep pathological fixtures
/// bounded; real moves have one or two duplicate groups).
const MACRO_RETENTION_CANDIDATE_CAP: usize = 64;

/// Maximum number of per-group `R`-of-`K` index combinations materialized by the
/// bounded generator. The priority order (greedy prefix, opposite suffix,
/// boundary splits, then lex fill) puts the semantically likely retention
/// shapes first, so the search never needs the full `C(K,R)` set (which is
/// ~6.0e8 for `32 choose 16` and used to OOM the gate).
const MACRO_RETENTION_GROUP_COMBO_CAP: usize = 128;

/// Enumerate deterministic alternative retention subsets for the ambiguous
/// groups as a bounded breadth-first search over per-group choice tuples
/// (Codex High R11 F2 + F7).
///
/// Each coordinate `t[g]` indexes the ordered R-of-K combo list of group `g`
/// (combo 0 is the greedy first-R prefix). The old mixed-radix odometer
/// skipped the all-prefix tuple (it was assumed identical to the greedy pass,
/// but the greedy pass uses raw ranks and never evaluates the candidate-aware
/// adjusted ranks/identity map) and varied the LAST group fastest, so with a
/// large later group the tuple that flips an EARLIER small group (e.g.
/// `[1, 0]`) was unreachable inside the 64-candidate cap even though it is
/// the only assignment satisfying the rank equations.
///
/// BFS seed order makes the likely-correct shapes come first:
/// 1. `[0, 0, .., 0]` — the all-greedy prefix tuple, now EMITTED as a real
///    candidate so candidate-aware adjudication can rescue prefix-valid moves
///    (F2);
/// 2. `[1, 1, .., 1]` — the all-suffix tuple when every group has a suffix
///    combo (the proven "move the prefix duplicates + interleaved fn, retain
///    the suffix" shape);
/// 3. each single-group flip `e_g` (`t[g] = 1`, others 0) for groups with at
///    least two combos — this puts an earlier-group flip such as `[1, 0]`
///    among the first candidates regardless of later-group combo counts.
///
/// After seeding, FIFO one-step increments `t[g] + 1` drive the BFS. A
/// `BTreeSet<Vec<usize>>` dedupes tuples; emission stops at
/// [`MACRO_RETENTION_CANDIDATE_CAP`] and neighbor expansion stops once the
/// cap is reached, so large group counts stay bounded.
fn enumerate_macro_retention_candidates(
    groups: &[DuplicateMacroGroup],
) -> Vec<MacroRetentionCandidate> {
    let group_count = groups.len();
    if group_count == 0 {
        return Vec::new();
    }
    // Per-group ordered list of R-of-K index combinations; combo 0 is the
    // greedy first-R prefix that `match_head_against_base` produces.
    //
    // Codex High R12 Finding 6: for group coordinates at/beyond the global
    // candidate cap only choice indices 0 and 1 are ever read — Seed 1 is
    // `[0; G]`, Seed 2 is `[1; G]`, and Seed 3's single-flip tuples fill the
    // 64 `seen` slots before the seed loop reaches `g_idx >= 64` (the
    // enqueue cap below stops seeding at 64 total tuples). Materializing up
    // to 128 length-R combos for EVERY one of G=256 duplicate groups used to
    // allocate quadratic-ish memory before the search cap could bite; bound
    // those tail groups to the two seed choices.
    let mut group_combos: Vec<Vec<BTreeSet<usize>>> = Vec::with_capacity(group_count);
    for (g_idx, group) in groups.iter().enumerate() {
        let combo_cap = if g_idx < MACRO_RETENTION_CANDIDATE_CAP {
            MACRO_RETENTION_GROUP_COMBO_CAP
        } else {
            2
        };
        let mut combos = Vec::new();
        for index_combo in
            bounded_index_combinations(group.base_indices.len(), group.head_slots, combo_cap)
        {
            let retained: BTreeSet<usize> = index_combo
                .into_iter()
                .map(|bit| group.base_indices[bit])
                .collect();
            combos.push(retained);
        }
        group_combos.push(combos);
    }
    let choice_counts: Vec<usize> = group_combos.iter().map(Vec::len).collect();

    let mut queue: VecDeque<Vec<usize>> = VecDeque::new();
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    // Enqueue one tuple under the GLOBAL cap. Returns true when the tuple was
    // inserted into `seen`/`queue`; once `seen` already holds
    // [`MACRO_RETENTION_CANDIDATE_CAP`] tuples no further tuple (and hence no
    // further length-G allocation) is accepted.
    let enqueue = |tuple: Vec<usize>,
                   queue: &mut VecDeque<Vec<usize>>,
                   seen: &mut BTreeSet<Vec<usize>>|
     -> bool {
        if seen.len() >= MACRO_RETENTION_CANDIDATE_CAP {
            return false;
        }
        if seen.insert(tuple.clone()) {
            queue.push_back(tuple);
            true
        } else {
            false
        }
    };

    // Seed 1: all-prefix (the previously skipped greedy tuple).
    enqueue(vec![0usize; group_count], &mut queue, &mut seen);
    // Seed 2: all-suffix, only when every group actually has a choice 1.
    if choice_counts.iter().all(|count| *count >= 2) {
        enqueue(vec![1usize; group_count], &mut queue, &mut seen);
    }
    // Seed 3: each single-group first flip, in group order. Stop as soon as
    // the global tuple cap is full (the cap strictly bounds `seen.len()` and
    // every queued/allocated tuple across the whole function to <= 64).
    for g_idx in 0..group_count {
        if seen.len() >= MACRO_RETENTION_CANDIDATE_CAP {
            break;
        }
        if choice_counts[g_idx] >= 2 {
            let mut flip = vec![0usize; group_count];
            flip[g_idx] = 1;
            enqueue(flip, &mut queue, &mut seen);
        }
    }

    let mut candidates = Vec::new();
    while let Some(tuple) = queue.pop_front() {
        if candidates.len() >= MACRO_RETENTION_CANDIDATE_CAP {
            break;
        }
        let mut candidate = MacroRetentionCandidate::default();
        for (g_idx, choice_idx) in tuple.iter().enumerate() {
            let group = &groups[g_idx];
            let retained = &group_combos[g_idx][*choice_idx];
            for idx in &group.base_indices {
                if retained.contains(idx) {
                    candidate.forced_retained.insert(*idx);
                } else {
                    candidate.forced_removed.insert(*idx);
                }
            }
        }
        candidates.push(candidate);
        if candidates.len() >= MACRO_RETENTION_CANDIDATE_CAP {
            break;
        }
        // BFS expansion: one-step increment of each coordinate. Seeds already
        // cover the `1` neighbors; `seen` suppresses duplicates. Break the
        // coordinate walk immediately once the global cap is full so no
        // neighbor tuples are even cloned.
        for g_idx in 0..group_count {
            if seen.len() >= MACRO_RETENTION_CANDIDATE_CAP {
                break;
            }
            if tuple[g_idx] + 1 < choice_counts[g_idx] {
                let mut neighbor = tuple.clone();
                neighbor[g_idx] += 1;
                enqueue(neighbor, &mut queue, &mut seen);
            }
        }
    }
    candidates
}

/// Enumerate at most `limit` deterministic `r`-element index combinations of
/// `0..n` in RETENTION-SEARCH PRIORITY ORDER (Codex High R11 Finding 1):
///
/// 1. the greedy prefix `[0, 1, .., r-1]` — always combo index 0 so the
///    caller's all-greedy tuple skip and the greedy first-fit alignment hold;
/// 2. the opposite suffix `[n-r, .., n-1]` — for `n = 32, r = 16` this is
///    `[16, .., 31]`, the valid "move the first 16 duplicates + the interleaved
///    `fn`, retain the last 16" shape that a pure prefix/lex search would only
///    reach after materializing ~6e8 combinations;
/// 3. boundary splits `[0..j] ++ [n-(r-j)..n]` for `j = 0..=r` (the j=0 and
///    j=r cases duplicate steps 2 and 1 and are deduped);
/// 4. a lexicographic fill of the remaining combinations via the iterative
///    rightmost-increment algorithm until `limit` unique combos are emitted or
///    `C(n, r)` is exhausted.
///
/// The old recursive `index_combinations` fully materialized `C(n, r)`
/// vectors before the caller's cap could take effect (`32 choose 16` ≈
/// 601 million), causing an OOM/hang on the R11 stress fixture. This generator
/// is iterative, allocates only the returned ≤ `limit` vectors, and does O(r)
/// work per emitted combo plus the bounded boundary prefixes.
/// Insert one combination into the bounded output, deduping against `seen`
/// and stopping once `limit` unique combos are held.
fn push_bounded_combo(
    out: &mut Vec<Vec<usize>>,
    seen: &mut BTreeSet<Vec<usize>>,
    limit: usize,
    combo: Vec<usize>,
) {
    if out.len() >= limit {
        return;
    }
    if seen.insert(combo.clone()) {
        out.push(combo);
    }
}

fn bounded_index_combinations(n: usize, r: usize, limit: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    if r > n || limit == 0 {
        return out;
    }
    // 1. Greedy prefix (must remain the first emitted combo).
    push_bounded_combo(&mut out, &mut seen, limit, (0..r).collect());
    // 2. Opposite suffix.
    if r > 0 {
        push_bounded_combo(&mut out, &mut seen, limit, ((n - r)..n).collect());
    }
    // 3. Boundary splits: a prefix of length `j` followed by a suffix of
    //    length `r - j`.
    for j in 0..=r {
        // Codex High R11 F6: once the cap is reached, stop constructing
        // further `r`-element vectors (the helper below would only discard
        // them); large groups must stay linear in the emitted cap, not in
        // `r` boundary iterations each allocating an `r`-vector.
        if out.len() >= limit {
            break;
        }
        let mut combo = Vec::with_capacity(r);
        combo.extend(0..j);
        let suffix_len = r - j;
        if suffix_len > 0 {
            combo.extend((n - suffix_len)..n);
        }
        push_bounded_combo(&mut out, &mut seen, limit, combo);
    }
    // 4. Lexicographic fill from the prefix using the standard next-combination
    //    advance (rightmost position that can be incremented, tail reset). The
    //    same `combo` is advanced repeatedly, walking the whole lex sequence.
    if out.len() < limit {
        let mut combo: Vec<usize> = (0..r).collect();
        loop {
            let mut i = r;
            while i > 0 && combo[i - 1] == n - r + (i - 1) {
                i -= 1;
            }
            if i == 0 {
                break; // every combination exhausted
            }
            let pos = i - 1;
            combo[pos] += 1;
            for j in (pos + 1)..r {
                combo[j] = combo[j - 1] + 1;
            }
            push_bounded_combo(&mut out, &mut seen, limit, combo.clone());
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

/// True when the greedy report contains a macro-boundary/rank gate violation —
/// the only class the retention-subset search can repair.
fn macro_rank_violation_present(violations: &[MoveViolation]) -> bool {
    violations.iter().any(|v| {
        v.message.contains("macro_rules!")
            || v.message.contains("macro boundary")
            || v.message.contains("retained rank")
            || v.message.contains("rank(s)")
    })
}

/// P1-6 policy: a non-doc file-level inner attribute on an added file is
/// allowed ONLY when that file is the exact extraction target of an
/// externalized inline module whose own inner attributes match. Any other
/// added file carrying `#![...]` is attribute smuggling.
fn added_inner_attr_violations(
    added_map: &[AddedFile<'_>],
    claimed_targets: &BTreeSet<String>,
) -> Vec<MoveViolation> {
    let mut violations = Vec::new();
    for added in added_map {
        if !claimed_targets.contains(added.path) && !added.inner_attrs.is_empty() {
            violations.push(MoveViolation {
                location: added.path.to_string(),
                message: format!(
                    "added file carries file-level inner attribute(s) {:?}; non-doc `#![...]` \
                     in a moved file is only allowed when it exactly preserves an externalized \
                     inline module's inner attributes",
                    added.inner_attrs
                ),
            });
        }
    }
    violations
}

/// R4 P1-5/P1-6 + R5 P1-4/P1-5/P1-7: dual module reachability from the head
/// source tree plus macro-rank propagation, distinct declaration routes, and
/// cumulative cfg atom sets.
struct Reachability {
    /// Files reachable through declarations that are not provably false.
    live: BTreeSet<String>,
    /// Files reachable through declarations carrying no `#[cfg]`/`#[cfg_attr]`.
    unconditional: BTreeSet<String>,
    /// For each reachable file, the set of macro-boundary ranks of the head
    /// source `mod` root declaration(s) that reach it.
    root_ranks: BTreeMap<String, BTreeSet<usize>>,
    /// For each reachable target file, the DISTINCT declaration edges that
    /// resolve to it (R5 P1-7), deduped per target by
    /// `(declaring file, mod name, explicit path)`.
    routes: BTreeMap<String, Vec<ModRoute>>,
    /// For each reachable target file, the distinct cumulative normalized cfg
    /// atom sets observed along live routes (R5 P1-5). Each inner vector is the
    /// sorted atom set; an empty vector denotes a cfg-free route.
    route_cfg_sets: BTreeMap<String, BTreeSet<Vec<String>>>,
    /// For each reachable target file, the distinct cumulative added-module
    /// macro ranks observed along live routes (R6 P1-6): the sum of the local
    /// `macro_rank` of every added-file/inline-level edge declaration on the
    /// route, excluding the head root rank tracked in [`Self::root_ranks`] and
    /// the target-local candidate rank added by the rank gate.
    cum_ranks: BTreeMap<String, BTreeSet<usize>>,
    /// For every visited file key, the set of `force_parent` modes under which
    /// it was reached (R6 P1-3). A file loaded through an explicit
    /// `#[path = "non-mod.rs"]` edge is reached with `true`; ordinary pathless
    /// layout with `false`. The activation gate must resolve a non-claimed
    /// added file's child declarations under EVERY recorded mode.
    file_force_parents: BTreeMap<String, BTreeSet<bool>>,
    /// For each reachable target file, the atomic chain-offset set observed at
    /// each arrival: `head root rank + cumulative added macro rank` for the
    /// SAME route context (R6 P1-6). The rank equation is
    /// `chain_offset + cand_rank == base_rank`; recording the sum atomically
    /// avoids cross-product mixing of root ranks and cum ranks from different
    /// routes to the same target.
    chain_offsets: BTreeMap<String, BTreeSet<usize>>,
}

impl Reachability {
    /// Whether `path` is loaded by at least one explicit `#[path]` edge naming
    /// a file, which switches its pathless child resolution to the explicit
    /// file's parent directory (R5 P1-4).
    fn explicit_loaded_force(&self, path: &str) -> bool {
        self.routes
            .get(path)
            .is_some_and(|routes| routes.iter().any(|route| route.path_attr.is_some()))
    }
}

/// One queued state in the R5 route-state BFS.
#[derive(Debug, Clone)]
struct RouteState {
    /// File whose top-level `mod` declarations are traversed.
    file: String,
    /// Head root macro rank propagated along the route.
    root_rank: usize,
    /// Cumulative normalized cfg atom set along edges to this file.
    cum_cfgs: BTreeSet<String>,
    /// This file was loaded via an explicit `#[path]` at a non-`mod.rs`
    /// location; its pathless children resolve against its parent dir.
    force_parent: bool,
    /// Cumulative added-module macro rank accumulated along the route to this
    /// file (R6 P1-6): sum of the local macro ranks of the edge declarations
    /// in added files/inline levels traversed after the head root.
    cum_added_macro_rank: usize,
}

/// Record one route arrival at `target`: live set, root rank, cumulative cfg
/// set, cumulative added macro rank, the file's force-parent mode, and the
/// distinct declaration-edge route (R5 P1-7 dedup per target by edge identity;
/// R6 P1-5 refines the identity with the declaration site and cfg key).
#[allow(clippy::too_many_arguments)]
fn record_route_arrival(
    target: &str,
    declaring: &str,
    decl_name: &str,
    path_attr: Option<&str>,
    decl_site: &str,
    root_rank: usize,
    cum_added: usize,
    child_force: bool,
    cum_cfgs: &BTreeSet<String>,
    live: &mut BTreeSet<String>,
    root_ranks: &mut BTreeMap<String, BTreeSet<usize>>,
    cum_ranks: &mut BTreeMap<String, BTreeSet<usize>>,
    chain_offsets: &mut BTreeMap<String, BTreeSet<usize>>,
    file_force_parents: &mut BTreeMap<String, BTreeSet<bool>>,
    routes: &mut BTreeMap<String, Vec<ModRoute>>,
    route_cfg_sets: &mut BTreeMap<String, BTreeSet<Vec<String>>>,
    seen_edges: &mut BTreeSet<ModRoute>,
) {
    live.insert(target.to_string());
    root_ranks
        .entry(target.to_string())
        .or_default()
        .insert(root_rank);
    cum_ranks
        .entry(target.to_string())
        .or_default()
        .insert(cum_added);
    chain_offsets
        .entry(target.to_string())
        .or_default()
        .insert(root_rank + cum_added);
    file_force_parents
        .entry(target.to_string())
        .or_default()
        .insert(child_force);
    route_cfg_sets
        .entry(target.to_string())
        .or_default()
        .insert(cum_cfgs.iter().cloned().collect());
    let route = ModRoute {
        declaring_file: declaring.to_string(),
        mod_name: decl_name.to_string(),
        path_attr: path_attr.map(str::to_string),
        decl_site: decl_site.to_string(),
        edge_cfg_key: cum_cfgs.iter().cloned().collect(),
    };
    if seen_edges.insert(route.clone()) {
        routes.entry(target.to_string()).or_default().push(route);
    }
}

/// Resolve one `mod` declaration's candidates with roots awareness and keep
/// only those present in the head Rust tree. Resolution errors yield no
/// candidates; the matching gates surface resolution failures separately.
fn reachable_tree_candidates(
    declaring: &str,
    name: &str,
    path_attr: Option<&str>,
    tree: &BTreeSet<String>,
    target_roots: Option<&BTreeSet<String>>,
) -> Vec<String> {
    match resolve_mod_candidates_with_roots(declaring, name, path_attr, target_roots) {
        Ok(candidates) => candidates
            .into_iter()
            .filter(|candidate| tree.contains(candidate))
            .collect(),
        Err(_) => Vec::new(),
    }
}

/// Mutable graph state for the R5 route-state BFS. All route maps and the work
/// queue live here so top-level file edges and nested inline-module stacks
/// share one arrival/dedup path (Codex High R5 P1-5/P1-7).
struct RouteGraph<'a> {
    tree: &'a BTreeSet<String>,
    target_roots: Option<&'a BTreeSet<String>>,
    live: BTreeSet<String>,
    root_ranks: BTreeMap<String, BTreeSet<usize>>,
    routes: BTreeMap<String, Vec<ModRoute>>,
    route_cfg_sets: BTreeMap<String, BTreeSet<Vec<String>>>,
    cum_ranks: BTreeMap<String, BTreeSet<usize>>,
    chain_offsets: BTreeMap<String, BTreeSet<usize>>,
    file_force_parents: BTreeMap<String, BTreeSet<bool>>,
    // Dedup of distinct declaration edges (R6 P1-5 identity includes the
    // declaration site and cumulative cfg key).
    seen_edges: BTreeSet<ModRoute>,
    queue: VecDeque<RouteState>,
    // Queue-state dedup key includes the cumulative added macro rank (R6 P1-6)
    // so the same file reached via differently-ranked intermediate routes is
    // expanded under each rank context. The BFS step cap in
    // `compute_reachable_rust_files` bounds pathological `#[path]` cycles
    // whose cumulative rank could otherwise grow without bound.
    queued_states: BTreeSet<(String, usize, Vec<String>, bool, usize)>,
}

impl RouteGraph<'_> {
    /// Record one route arrival and enqueue the target file for traversal of
    /// its own top-level declarations.
    #[allow(clippy::too_many_arguments)]
    fn record_and_enqueue(
        &mut self,
        target: &str,
        declaring: &str,
        decl_name: &str,
        path_attr: Option<&str>,
        decl_site: &str,
        root_rank: usize,
        cum_added: usize,
        cum_cfgs: &BTreeSet<String>,
        child_force: bool,
    ) {
        record_route_arrival(
            target,
            declaring,
            decl_name,
            path_attr,
            decl_site,
            root_rank,
            cum_added,
            child_force,
            cum_cfgs,
            &mut self.live,
            &mut self.root_ranks,
            &mut self.cum_ranks,
            &mut self.chain_offsets,
            &mut self.file_force_parents,
            &mut self.routes,
            &mut self.route_cfg_sets,
            &mut self.seen_edges,
        );
        let state_key = (
            target.to_string(),
            root_rank,
            cum_cfgs.iter().cloned().collect::<Vec<_>>(),
            child_force,
            cum_added,
        );
        if self.queued_states.insert(state_key) {
            self.queue.push_back(RouteState {
                file: target.to_string(),
                root_rank,
                cum_cfgs: cum_cfgs.clone(),
                force_parent: child_force,
                cum_added_macro_rank: cum_added,
            });
        }
    }

    /// Emit the out-of-line child edges directly contained in one inline
    /// module level and recurse through nested inline blocks. `declaring` is
    /// the virtual declaring file of the level and `level_force` its R5 P1-4
    /// parent-directory rule. `cum_cfgs` already includes every enclosing
    /// block/edge cfg atom, including this level's owning inline block.
    #[allow(clippy::too_many_arguments)]
    fn emit_inline_level(
        &mut self,
        declaring: &str,
        level_force: bool,
        children: &[ChildModDecl],
        nested: &[InlineTree],
        root_rank: usize,
        cum_cfgs: &BTreeSet<String>,
        level_cum: usize,
    ) {
        for child in children {
            if child.cfg_provably_false {
                continue;
            }
            let Ok(candidates) = resolve_mod_candidates_inner(
                declaring,
                &child.name,
                child.path_attr.as_deref(),
                self.target_roots,
                level_force,
            ) else {
                continue;
            };
            let mut edge_cum = cum_cfgs.clone();
            edge_cum.extend(child.cfg_atoms.iter().cloned());
            let child_force = child.path_attr.is_some();
            // R6 P1-6: this child declaration's local macro rank (macros
            // preceding it within the enclosing inline body) joins the
            // cumulative added-module rank for the resolved target.
            let next_cum = level_cum + child.macro_rank;
            let decl_site = format!("inline-child#{}", child.site_ordinal);
            for candidate in candidates {
                if !self.tree.contains(&candidate) {
                    continue;
                }
                self.record_and_enqueue(
                    &candidate,
                    declaring,
                    &child.name,
                    child.path_attr.as_deref(),
                    &decl_site,
                    root_rank,
                    next_cum,
                    &edge_cum,
                    child_force,
                );
            }
        }
        for node in nested {
            if node.cfg_provably_false {
                continue;
            }
            let mut block_cum = cum_cfgs.clone();
            block_cum.extend(node.cfg_atoms.iter().cloned());
            let next_decl = inline_virtual_declaring(
                declaring,
                &node.name,
                node.path_attr.as_deref(),
                self.target_roots,
                level_force,
            );
            let next_force = virtual_declaring_is_explicit_file(&next_decl);
            // R6 P1-6: macros preceding this nested inline block among its
            // sibling items in the current level count toward the cumulative
            // rank seen by the block's own child edges.
            let next_level_cum = level_cum + node.macro_rank;
            self.emit_inline_level(
                &next_decl,
                next_force,
                &node.child_mods,
                &node.nested_inlines,
                root_rank,
                &block_cum,
                next_level_cum,
            );
        }
    }

    /// Emit every module edge declared at the top level of one physical file
    /// state: out-of-line `mod x;` headers (resolved with the state's P1-4
    /// force flag) and inline `mod x { ... }` blocks whose child stacks are
    /// walked by [`Self::emit_inline_level`].
    fn emit_file_items(
        &mut self,
        file: &str,
        state_force: bool,
        items: &[ParsedItem],
        root_rank: usize,
        cum_cfgs: &BTreeSet<String>,
        state_cum: usize,
    ) {
        for item in items {
            match &item.kind {
                ItemKind::HeaderModDecl {
                    name, path_attr, ..
                } => {
                    if item.cfg_provably_false {
                        continue;
                    }
                    // R5 P1-4: a file reached through an explicit `#[path]`
                    // resolves its own pathless children against its parent.
                    let candidates = if state_force {
                        resolve_mod_candidates_explicit_loaded(
                            file,
                            name,
                            path_attr.as_deref(),
                            self.target_roots,
                        )
                    } else {
                        resolve_mod_candidates_with_roots(
                            file,
                            name,
                            path_attr.as_deref(),
                            self.target_roots,
                        )
                    };
                    let Ok(candidates) = candidates else {
                        continue;
                    };
                    let mut edge_cum = cum_cfgs.clone();
                    edge_cum.extend(item.cfg_atoms.iter().cloned());
                    let child_force = path_attr.is_some();
                    // R6 P1-6: the declaration's local macro rank (macros
                    // preceding it in this physical file) accumulates into the
                    // rank context of the resolved target.
                    let next_cum = state_cum + item.macro_rank;
                    let decl_site = format!("top#{}", item.top_index);
                    for candidate in candidates {
                        if !self.tree.contains(&candidate) {
                            continue;
                        }
                        self.record_and_enqueue(
                            &candidate,
                            file,
                            name,
                            path_attr.as_deref(),
                            &decl_site,
                            root_rank,
                            next_cum,
                            &edge_cum,
                            child_force,
                        );
                    }
                }
                ItemKind::InlineMod {
                    name,
                    path_attr,
                    child_mods,
                    nested_inlines,
                    ..
                } => {
                    if item.cfg_provably_false {
                        continue;
                    }
                    let mut block_cum = cum_cfgs.clone();
                    block_cum.extend(item.cfg_atoms.iter().cloned());
                    let virtual_decl = inline_virtual_declaring(
                        file,
                        name,
                        path_attr.as_deref(),
                        self.target_roots,
                        state_force,
                    );
                    let virtual_force = virtual_declaring_is_explicit_file(&virtual_decl);
                    // R6 P1-6: macros preceding this inline block among the
                    // physical file's top-level items join the level's cum.
                    let level_cum = state_cum + item.macro_rank;
                    self.emit_inline_level(
                        &virtual_decl,
                        virtual_force,
                        child_mods,
                        nested_inlines,
                        root_rank,
                        &block_cum,
                        level_cum,
                    );
                }
                _ => {}
            }
        }
    }
}

/// Walk one inline-module level's cfg-free child edges for the R4 P1-5
/// unconditional reachability set, recursing through nested inline blocks
/// with the same virtual-directory/P1-4 rules as the live BFS.
#[allow(clippy::too_many_arguments)]
fn emit_unconditional_inline_level(
    declaring: &str,
    level_force: bool,
    children: &[ChildModDecl],
    nested: &[InlineTree],
    tree: &BTreeSet<String>,
    target_roots: Option<&BTreeSet<String>>,
    unconditional: &mut BTreeSet<String>,
    uqueue: &mut VecDeque<(String, bool)>,
    uqueued: &mut BTreeSet<(String, bool)>,
) {
    for child in children {
        if child.has_cfg_attr {
            continue;
        }
        let Ok(candidates) = resolve_mod_candidates_inner(
            declaring,
            &child.name,
            child.path_attr.as_deref(),
            target_roots,
            level_force,
        ) else {
            continue;
        };
        let child_force = child.path_attr.is_some();
        for candidate in candidates {
            if tree.contains(&candidate)
                && unconditional.insert(candidate.clone())
                && uqueued.insert((candidate.clone(), child_force))
            {
                uqueue.push_back((candidate, child_force));
            }
        }
    }
    for node in nested {
        if node.has_cfg_attr {
            continue;
        }
        let next_decl = inline_virtual_declaring(
            declaring,
            &node.name,
            node.path_attr.as_deref(),
            target_roots,
            level_force,
        );
        let next_force = virtual_declaring_is_explicit_file(&next_decl);
        emit_unconditional_inline_level(
            &next_decl,
            next_force,
            &node.child_mods,
            &node.nested_inlines,
            tree,
            target_roots,
            unconditional,
            uqueue,
            uqueued,
        );
    }
}

/// Compute the live and unconditional reachable file sets and propagate the
/// head top-level macro-rank of every seed `mod` declaration along edges
/// (Codex High R4 P1-5/P1-6 + R5 P1-4/P1-5/P1-7).
///
/// Live traversal skips declarations/inline blocks whose `#[cfg(...)]`
/// predicate is provably false and accumulates normalized cfg atom sets along
/// every route, including nested inline-module stacks. Unconditional
/// traversal follows ONLY edges carrying no `#[cfg]`/`#[cfg_attr]` attribute.
/// BFS recurses through the contents of added files (the only file contents
/// the verifier receives); pre-existing tree files are recorded as reachable
/// seeds/edges but cannot be recursed into here.
// The live route-state BFS and the parallel unconditional BFS share their
// seed/resolve rules and are kept in one function so the two reachability
// views cannot drift; splitting them would duplicate the candidate logic.
#[allow(clippy::too_many_lines)]
fn compute_reachable_rust_files(
    source_path: &str,
    head_items: &[ParsedItem],
    head_mod_decls: &[HeadModDecl],
    added_map: &[AddedFile<'_>],
    tree: &BTreeSet<String>,
    target_roots: Option<&BTreeSet<String>>,
) -> Reachability {
    let mut graph = RouteGraph {
        tree,
        target_roots,
        live: BTreeSet::new(),
        root_ranks: BTreeMap::new(),
        routes: BTreeMap::new(),
        route_cfg_sets: BTreeMap::new(),
        cum_ranks: BTreeMap::new(),
        chain_offsets: BTreeMap::new(),
        file_force_parents: BTreeMap::new(),
        seen_edges: BTreeSet::new(),
        queue: VecDeque::new(),
        queued_states: BTreeSet::new(),
    };

    // Seed 1: head source top-level out-of-line `mod` declarations, each with
    // its own macro-boundary rank and cfg atom set. Head roots start the
    // cumulative added-module rank at 0 (R6 P1-6).
    for (head_idx, decl) in head_mod_decls.iter().enumerate() {
        if decl.cfg_provably_false {
            continue;
        }
        let candidates = reachable_tree_candidates(
            source_path,
            &decl.name,
            decl.path_attr.as_deref(),
            tree,
            target_roots,
        );
        let cum_cfgs = decl.cfg_atoms.clone();
        let force_parent = decl.path_attr.is_some();
        let decl_site = format!("head-decl-{head_idx}");
        for candidate in candidates {
            graph.record_and_enqueue(
                &candidate,
                source_path,
                &decl.name,
                decl.path_attr.as_deref(),
                &decl_site,
                decl.macro_rank,
                0,
                &cum_cfgs,
                force_parent,
            );
        }
    }

    // Seed 2: head source top-level INLINE `mod` blocks. Their child stacks
    // are routes too (R5 P1-5 nested inline cfgs / P1-7 distinct routes).
    for item in head_items {
        let ItemKind::InlineMod {
            name,
            path_attr,
            child_mods,
            nested_inlines,
            ..
        } = &item.kind
        else {
            continue;
        };
        if item.cfg_provably_false {
            continue;
        }
        let virtual_decl =
            inline_virtual_declaring(source_path, name, path_attr.as_deref(), target_roots, false);
        let virtual_force = virtual_declaring_is_explicit_file(&virtual_decl);
        graph.emit_inline_level(
            &virtual_decl,
            virtual_force,
            child_mods,
            nested_inlines,
            item.macro_rank,
            &item.cfg_atoms,
            0,
        );
    }

    // R6 P1-6 cycle guard: a `#[path]`-wired cycle among added files could
    // otherwise grow the cumulative rank on every lap and enqueue forever.
    // Legitimate module trees are shallow DAGs; the cap is far above any
    // real fixture and only bounds pathological graphs.
    let mut processed_states = 0usize;
    while let Some(state) = graph.queue.pop_front() {
        processed_states += 1;
        if processed_states > MAX_ROUTE_BFS_STATES {
            break;
        }
        let Some(added) = added_map.iter().find(|added| added.path == state.file) else {
            continue;
        };
        graph.emit_file_items(
            &state.file,
            state.force_parent,
            &added.items,
            state.root_rank,
            &state.cum_cfgs,
            state.cum_added_macro_rank,
        );
    }

    // Unconditional BFS: cfg-free edges only, including inline stacks and the
    // R5 P1-4 explicit-load parent rule.
    let mut unconditional: BTreeSet<String> = BTreeSet::new();
    let mut uqueue: VecDeque<(String, bool)> = VecDeque::new();
    let mut uqueued: BTreeSet<(String, bool)> = BTreeSet::new();
    for decl in head_mod_decls {
        if decl.has_cfg_attr {
            continue;
        }
        let force = decl.path_attr.is_some();
        for candidate in reachable_tree_candidates(
            source_path,
            &decl.name,
            decl.path_attr.as_deref(),
            tree,
            target_roots,
        ) {
            if unconditional.insert(candidate.clone()) && uqueued.insert((candidate.clone(), force))
            {
                uqueue.push_back((candidate, force));
            }
        }
    }
    for item in head_items {
        let ItemKind::InlineMod {
            name,
            path_attr,
            child_mods,
            nested_inlines,
            ..
        } = &item.kind
        else {
            continue;
        };
        if item.has_cfg_attr {
            continue;
        }
        let virtual_decl =
            inline_virtual_declaring(source_path, name, path_attr.as_deref(), target_roots, false);
        let virtual_force = virtual_declaring_is_explicit_file(&virtual_decl);
        emit_unconditional_inline_level(
            &virtual_decl,
            virtual_force,
            child_mods,
            nested_inlines,
            tree,
            target_roots,
            &mut unconditional,
            &mut uqueue,
            &mut uqueued,
        );
    }
    while let Some((path, force_parent)) = uqueue.pop_front() {
        let Some(added) = added_map.iter().find(|added| added.path == path) else {
            continue;
        };
        for item in &added.items {
            match &item.kind {
                ItemKind::HeaderModDecl {
                    name, path_attr, ..
                } => {
                    if item.has_cfg_attr {
                        continue;
                    }
                    let candidates = if force_parent {
                        resolve_mod_candidates_explicit_loaded(
                            &path,
                            name,
                            path_attr.as_deref(),
                            target_roots,
                        )
                    } else {
                        resolve_mod_candidates_with_roots(
                            &path,
                            name,
                            path_attr.as_deref(),
                            target_roots,
                        )
                    };
                    let Ok(candidates) = candidates else {
                        continue;
                    };
                    let child_force = path_attr.is_some();
                    for candidate in candidates {
                        if tree.contains(&candidate)
                            && unconditional.insert(candidate.clone())
                            && uqueued.insert((candidate.clone(), child_force))
                        {
                            uqueue.push_back((candidate, child_force));
                        }
                    }
                }
                ItemKind::InlineMod {
                    name,
                    path_attr,
                    child_mods,
                    nested_inlines,
                    ..
                } => {
                    if item.has_cfg_attr {
                        continue;
                    }
                    let virtual_decl = inline_virtual_declaring(
                        &path,
                        name,
                        path_attr.as_deref(),
                        target_roots,
                        force_parent,
                    );
                    let virtual_force = virtual_declaring_is_explicit_file(&virtual_decl);
                    emit_unconditional_inline_level(
                        &virtual_decl,
                        virtual_force,
                        child_mods,
                        nested_inlines,
                        tree,
                        target_roots,
                        &mut unconditional,
                        &mut uqueue,
                        &mut uqueued,
                    );
                }
                _ => {}
            }
        }
    }

    Reachability {
        live: graph.live,
        unconditional,
        root_ranks: graph.root_ranks,
        routes: graph.routes,
        route_cfg_sets: graph.route_cfg_sets,
        cum_ranks: graph.cum_ranks,
        chain_offsets: graph.chain_offsets,
        file_force_parents: graph.file_force_parents,
    }
}

/// Maximum number of route-BFS file states expanded in one reachability
/// computation (R6 P1-6 cycle bound; see the queue loop in
/// [`compute_reachable_rust_files`]).
const MAX_ROUTE_BFS_STATES: usize = 100_000;

/// Format a rank set for diagnostics, e.g. `[0, 2]`.
fn format_rank_set(ranks: &BTreeSet<usize>) -> String {
    ranks
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Build the duplicate-route violation for a live file compiled under more
/// than one distinct declaration route (Codex High R5 P1-7; extended to every
/// live reachable file by R7 P1-4 so header-only intermediate routers such
/// as `router.rs` reached via two `#[path = "router.rs"] mod ...;`
/// declarations are rejected even when they carry no moved body themselves).
fn duplicate_route_violation(path: &str, routes: &[ModRoute]) -> MoveViolation {
    let route_desc = routes
        .iter()
        .map(|route| {
            let path_note = route
                .path_attr
                .as_deref()
                .map(|p| format!(" #[path = \"{p}\"]"))
                .unwrap_or_default();
            format!(
                "`mod {}{}` declared in `{}`",
                route.mod_name, path_note, route.declaring_file
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    MoveViolation {
        location: path.to_string(),
        message: format!(
            "same added file `{path}` is compiled under {} distinct mod declaration \
             routes ({route_desc}); a pure move target must be wired by exactly one \
             declaration, otherwise the moved items are compiled under multiple module \
             paths and scopes",
            routes.len()
        ),
    }
}

/// Codex High R3 P1-8 + R4 P2-1/P1-5 tree gates: declaration-scoped ambiguous
/// layout, new-mod-activation of unreviewed files, and reachability of every
/// consumed added file in the live tree.
#[allow(clippy::too_many_arguments)]
fn head_tree_gate_violations(
    source_path: &str,
    head_items: &[ParsedItem],
    head_mod_decls: &[HeadModDecl],
    matched_head_mod_slots: &BTreeSet<usize>,
    claimed_head_mod_slots: &BTreeSet<usize>,
    added_map: &[AddedFile<'_>],
    added_body_items: &[(&str, &ParsedItem)],
    matched_added: &[bool],
    claimed_targets: &BTreeSet<String>,
    tree: &BTreeSet<String>,
    reach: &Reachability,
    target_roots: Option<&BTreeSet<String>>,
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
) -> Vec<MoveViolation> {
    let mut violations = Vec::new();

    // R4 P2-1 + R5 P2-5/P1-4: ambiguity is scoped to the head source and
    // REACHABLE added files, recursing into nested inline modules with the
    // correct virtual child directories.
    violations.extend(declaration_scoped_ambiguity(
        source_path,
        head_items,
        added_map,
        reach,
        tree,
        target_roots,
        head_nonregular_modes,
    ));

    // R4 P1-5: new `mod` declarations must not activate pre-existing files the
    // verifier never reviewed. R14 P1-5 extends this to unchanged symlinks
    // and gitlinks that the regular-only tree listing drops.
    violations.extend(new_mod_activation_violations(
        source_path,
        head_mod_decls,
        matched_head_mod_slots,
        claimed_head_mod_slots,
        added_map,
        claimed_targets,
        tree,
        target_roots,
        Some(reach),
        head_nonregular_modes,
    ));

    // R3 P1-8: every consumed (matched or claimed) added file must be live
    // reachable from the head source's module declarations.
    let mut consumed_paths: BTreeSet<&str> = BTreeSet::new();
    for (idx, used) in matched_added.iter().enumerate() {
        if *used {
            consumed_paths.insert(added_body_items[idx].0);
        }
    }
    for path in claimed_targets {
        consumed_paths.insert(path.as_str());
    }
    for path in consumed_paths {
        if !reach.live.contains(path) {
            violations.push(MoveViolation {
                location: path.to_string(),
                message: format!(
                    "added Rust file `{path}` is not reachable from the head module tree: \
                     no `mod` declaration in `{source_path}` or a reachable added file resolves \
                     to it via the exact module-layout candidates; an orphaned added file cannot \
                     be a pure move target"
                ),
            });
        }
    }

    // Codex High R7 P1-4: the exactly-one-distinct-route rule applies to
    // EVERY live reachable file, not only consumed (body-bearing) added
    // files. A header-only intermediate added router such as `router.rs`
    // reached by two `#[path = "router.rs"] mod left;` / `mod right;`
    // declarations collapses into one BFS state and carries no moved body, so
    // the old consumed-only check never inspected its route count even though
    // every body below it is compiled under two module paths/scopes.
    //
    // Codex High R9 P1-4: the duplicate-route gate is scoped to files ADDED
    // by this move. Two pre-existing unchanged declarations sharing one
    // pre-existing `#[path = "shared.rs"]` file (present identically in base
    // and head) are the repository's own reviewed layout and must not block an
    // unrelated move into a new singly-wired helper; the new-mod-activation
    // gate below still rejects a NEW route that activates an unreviewed
    // pre-existing file.
    let added_paths: BTreeSet<&str> = added_map.iter().map(|a| a.path).collect();
    for path in &reach.live {
        if !added_paths.contains(path.as_str()) {
            continue;
        }
        if let Some(routes) = reach.routes.get(path)
            && routes.len() > 1
        {
            violations.push(duplicate_route_violation(path, routes));
        }
    }

    violations
}

/// R4 P2-1 + R5 P2-5/P1-4: declaration-scoped ambiguous-layout detection.
///
/// Scope is strictly the head source plus REACHABLE added files (unreachable
/// added files are not part of the compiled tree and are ignored). The walk
/// recurses into nested inline modules (`mod inner { mod dup; }`) using each
/// inline block's virtual child directory, and honors the R5 P1-4
/// parent-directory rule for files loaded through an explicit `#[path]`.
fn declaration_scoped_ambiguity(
    source_path: &str,
    head_items: &[ParsedItem],
    added_map: &[AddedFile<'_>],
    reach: &Reachability,
    tree: &BTreeSet<String>,
    target_roots: Option<&BTreeSet<String>>,
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
) -> Vec<MoveViolation> {
    let mut violations = Vec::new();
    scan_ambiguity_file(
        source_path,
        head_items,
        false,
        tree,
        target_roots,
        head_nonregular_modes,
        &mut violations,
    );
    for added in added_map {
        if !reach.live.contains(added.path) {
            continue;
        }
        let force_parent = reach.explicit_loaded_force(added.path);
        scan_ambiguity_file(
            added.path,
            &added.items,
            force_parent,
            tree,
            target_roots,
            head_nonregular_modes,
            &mut violations,
        );
    }
    violations
}

/// Scan every top-level item of one physical file for ambiguous `mod` layouts,
/// descending into inline modules.
fn scan_ambiguity_file(
    file_path: &str,
    items: &[ParsedItem],
    force_parent: bool,
    tree: &BTreeSet<String>,
    target_roots: Option<&BTreeSet<String>>,
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
    violations: &mut Vec<MoveViolation>,
) {
    for item in items {
        // Codex High R6 P2-5: a declaration whose cfg predicate is provably
        // false (including a `cfg_attr(<true pred>, cfg(<dead>))` composition
        // recognized by the R6 P1-4 evaluator) is never compiled, so neither
        // its pathless layout ambiguity nor the inline tree it contains can
        // be a live ambiguity. Skip the whole item.
        if item.cfg_provably_false {
            continue;
        }
        match &item.kind {
            ItemKind::HeaderModDecl {
                name, path_attr, ..
            } if path_attr.is_none() => {
                check_ambiguous_pair(
                    file_path,
                    name,
                    None,
                    force_parent,
                    tree,
                    target_roots,
                    head_nonregular_modes,
                    violations,
                );
            }
            ItemKind::InlineMod {
                name,
                path_attr,
                child_mods,
                nested_inlines,
                ..
            } => {
                let virtual_decl = inline_virtual_declaring(
                    file_path,
                    name,
                    path_attr.as_deref(),
                    target_roots,
                    force_parent,
                );
                let virtual_force = virtual_declaring_is_explicit_file(&virtual_decl);
                scan_ambiguity_tree_level(
                    &virtual_decl,
                    virtual_force,
                    child_mods,
                    nested_inlines,
                    tree,
                    target_roots,
                    head_nonregular_modes,
                    violations,
                );
            }
            _ => {}
        }
    }
}

/// Recurse through one inline-module level's classified child declarations and
/// nested inline trees.
#[allow(clippy::too_many_arguments)]
fn scan_ambiguity_tree_level(
    declaring: &str,
    force_parent: bool,
    children: &[ChildModDecl],
    nested: &[InlineTree],
    tree: &BTreeSet<String>,
    target_roots: Option<&BTreeSet<String>>,
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
    violations: &mut Vec<MoveViolation>,
) {
    for child in children {
        // Codex High R6 P2-5: dead cfg-gated child declarations are not live
        // modules and must not produce an ambiguity diagnostic.
        if child.cfg_provably_false {
            continue;
        }
        if child.path_attr.is_none() {
            check_ambiguous_pair(
                declaring,
                &child.name,
                None,
                force_parent,
                tree,
                target_roots,
                head_nonregular_modes,
                violations,
            );
        }
    }
    for node in nested {
        // Codex High R6 P2-5: a provably-false nested inline block is never
        // compiled; do not descend into its child declarations at all.
        if node.cfg_provably_false {
            continue;
        }
        let next = inline_virtual_declaring(
            declaring,
            &node.name,
            node.path_attr.as_deref(),
            target_roots,
            force_parent,
        );
        let next_force = virtual_declaring_is_explicit_file(&next);
        scan_ambiguity_tree_level(
            &next,
            next_force,
            &node.child_mods,
            &node.nested_inlines,
            tree,
            target_roots,
            head_nonregular_modes,
            violations,
        );
    }
}

/// Flag a pathless `mod name;` when BOTH `<dir>/<name>.rs` and
/// `<dir>/<name>/mod.rs` exist in the head tree.
///
/// Codex High R14 P1-5: independently of the regular-tree ambiguity rule,
/// every resolved candidate is checked against the non-regular head mode map
/// so a `120000` symlink file or symlinked directory / `160000` gitlink reached
/// by the declaration is rejected with its path and mode.
#[allow(clippy::too_many_arguments)]
fn check_ambiguous_pair(
    declaring: &str,
    name: &str,
    path_attr: Option<&str>,
    force_parent: bool,
    tree: &BTreeSet<String>,
    target_roots: Option<&BTreeSet<String>>,
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
    violations: &mut Vec<MoveViolation>,
) {
    let candidates = if force_parent {
        resolve_mod_candidates_explicit_loaded(declaring, name, path_attr, target_roots)
    } else {
        resolve_mod_candidates_with_roots(declaring, name, path_attr, target_roots)
    };
    let Ok(candidates) = candidates else {
        return;
    };
    for candidate in &candidates {
        push_nonregular_candidate_violation(
            candidate,
            head_nonregular_modes,
            &format!("mod {name};"),
            declaring,
            "",
            violations,
        );
    }
    if candidates.len() == 2 && tree.contains(&candidates[0]) && tree.contains(&candidates[1]) {
        violations.push(MoveViolation {
            location: candidates[0].clone(),
            message: format!(
                "ambiguous module layout for `mod {name};` declared in `{declaring}`: both \
                 `{}` and `{}` exist in the head tree; rustc cannot uniquely resolve this \
                 declaration",
                candidates[0], candidates[1]
            ),
        });
    }
}

/// Whether a virtual declaring path produced by [`inline_virtual_declaring`]
/// is an explicit non-`mod.rs` file, so its pathless children use the
/// parent-directory rule (R5 P1-4).
fn virtual_declaring_is_explicit_file(virtual_decl: &str) -> bool {
    has_rs_extension(virtual_decl) && virtual_decl != "mod.rs" && !virtual_decl.ends_with("/mod.rs")
}

/// R4 P1-5: forbid a newly added `mod` declaration from activating a
/// pre-existing, unreviewed Rust file.
///
/// Exemptions: head slots matched 1-to-1 against unchanged base
/// `HeaderModDecl`s, head slots claimed as the stub of an extracted inline
/// module (its children are checked by [`check_inline_child_mods`]), and
/// declarations whose resolved candidates are all added files under review
/// (the legitimate wiring of a move target). `HeaderModDecl`s inside claimed
/// inline-extraction targets are owned by the recursive child-mod checker;
/// only declarations in non-claimed added files are scanned here.
///
/// Codex High R6 P1-3: an added file reached through an explicit
/// `#[path = "non-mod.rs"]` edge carries `force_parent = true` in
/// [`Reachability::file_force_parents`]; its pathless child declarations must
/// be resolved under EVERY recorded force mode (default `{false}`), and the
/// scan descends into nested inline module stacks inside added files. The
/// head source itself always resolves with `force_parent = false`.
#[allow(clippy::too_many_arguments)]
fn new_mod_activation_violations(
    source_path: &str,
    head_mod_decls: &[HeadModDecl],
    matched_head_mod_slots: &BTreeSet<usize>,
    claimed_head_mod_slots: &BTreeSet<usize>,
    added_map: &[AddedFile<'_>],
    claimed_targets: &BTreeSet<String>,
    tree: &BTreeSet<String>,
    target_roots: Option<&BTreeSet<String>>,
    reach: Option<&Reachability>,
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
) -> Vec<MoveViolation> {
    let added_path_set: BTreeSet<&str> = added_map.iter().map(|added| added.path).collect();
    let mut violations = Vec::new();

    let mut check_declaration = |declaring: &str,
                                 name: &str,
                                 path_attr: Option<&str>,
                                 force_parent: bool,
                                 context: &str| {
        let Ok(candidates) =
            resolve_mod_candidates_inner(declaring, name, path_attr, target_roots, force_parent)
        else {
            return;
        };
        for candidate in candidates {
            // Codex High R14 P1-5: a candidate that exactly matches or passes
            // through an unchanged symlink/gitlink head entry is rejected with
            // its path+mode BEFORE the regular-tree membership/activation logic
            // (the regular tree deliberately omits non-regular modes).
            if push_nonregular_candidate_violation(
                &candidate,
                head_nonregular_modes,
                &format!("mod {name};"),
                declaring,
                context,
                &mut violations,
            ) {
                continue;
            }
            if !tree.contains(&candidate) || added_path_set.contains(candidate.as_str()) {
                continue;
            }
            violations.push(MoveViolation {
                location: candidate.clone(),
                message: format!(
                    "new `mod {name};` declaration{context} activates pre-existing unreviewed \
                     file `{candidate}` (resolved from `{declaring}`{}); a pure move may only wire \
                     declarations to the added files under review or to declarations that already \
                     existed in the base",
                    if force_parent {
                        ", parent-directory `#[path]` resolution"
                    } else {
                        ""
                    }
                ),
            });
        }
    };

    for (idx, decl) in head_mod_decls.iter().enumerate() {
        if matched_head_mod_slots.contains(&idx) || claimed_head_mod_slots.contains(&idx) {
            continue;
        }
        // Codex High R7 P2-1: a provably-dead head declaration such as
        // `#[cfg(any())] mod helper;` is compiled out in every configuration
        // and therefore cannot activate its resolved file.
        if decl.cfg_provably_false {
            continue;
        }
        // The head source is the declared root file: its own pathless
        // declarations always use the ordinary stem-directory rule.
        check_declaration(
            source_path,
            &decl.name,
            decl.path_attr.as_deref(),
            false,
            " in the head source",
        );
    }
    for added in added_map {
        // Children of a claimed inline-extraction target are matched and
        // rank/resolved checked by check_inline_child_mods.
        if claimed_targets.contains(added.path) {
            continue;
        }
        let force_modes: BTreeSet<bool> = reach
            .and_then(|r| r.file_force_parents.get(added.path).cloned())
            .unwrap_or_else(|| BTreeSet::from([false]));
        scan_activation_file(
            added.path,
            &force_modes,
            &added.items,
            target_roots,
            &format!(" in added file `{}`", added.path),
            &mut check_declaration,
        );
    }
    violations
}

/// Scan the top-level items of one physical added file for activation
/// violations, resolving every top-level `mod` declaration under each
/// recorded force-parent mode and descending into inline module stacks.
fn scan_activation_file(
    file_path: &str,
    force_modes: &BTreeSet<bool>,
    items: &[ParsedItem],
    target_roots: Option<&BTreeSet<String>>,
    context: &str,
    check_declaration: &mut impl FnMut(&str, &str, Option<&str>, bool, &str),
) {
    for item in items {
        // Codex High R7 P2-1: a top-level item whose own `#[cfg(...)]` is
        // provably false (including `#[cfg(all(unix, any()))]` once the
        // evaluator handles full-arg `all`/`any`) is compiled out and cannot
        // activate a module file. This covers both `HeaderModDecl` and
        // `InlineMod` variants because the flag lives on `ParsedItem`.
        if item.cfg_provably_false {
            continue;
        }
        match &item.kind {
            ItemKind::HeaderModDecl {
                name, path_attr, ..
            } => {
                for &force_parent in force_modes {
                    check_declaration(file_path, name, path_attr.as_deref(), force_parent, context);
                }
            }
            ItemKind::InlineMod {
                name,
                path_attr,
                child_mods,
                nested_inlines,
                ..
            } => {
                for &file_force in force_modes {
                    let virtual_decl = inline_virtual_declaring(
                        file_path,
                        name,
                        path_attr.as_deref(),
                        target_roots,
                        file_force,
                    );
                    let level_force = virtual_declaring_is_explicit_file(&virtual_decl);
                    scan_activation_tree_level(
                        &virtual_decl,
                        level_force,
                        child_mods,
                        nested_inlines,
                        target_roots,
                        context,
                        check_declaration,
                    );
                }
            }
            _ => {}
        }
    }
}

/// Recurse through one inline-module level's child declarations for the
/// R6 P1-3 activation scan.
fn scan_activation_tree_level(
    declaring: &str,
    level_force: bool,
    children: &[ChildModDecl],
    nested: &[InlineTree],
    target_roots: Option<&BTreeSet<String>>,
    context: &str,
    check_declaration: &mut impl FnMut(&str, &str, Option<&str>, bool, &str),
) {
    for child in children {
        // Codex High R7 P2-1: a dead out-of-line child declaration
        // (`#[cfg(any())] mod helper;`) activates nothing.
        if child.cfg_provably_false {
            continue;
        }
        check_declaration(
            declaring,
            &child.name,
            child.path_attr.as_deref(),
            level_force,
            context,
        );
    }
    for node in nested {
        // Codex High R7 P2-1: a provably-dead nested inline module is skipped
        // as a whole — neither its own declaration nor its children activate
        // any file.
        if node.cfg_provably_false {
            continue;
        }
        let next = inline_virtual_declaring(
            declaring,
            &node.name,
            node.path_attr.as_deref(),
            target_roots,
            level_force,
        );
        let next_force = virtual_declaring_is_explicit_file(&next);
        scan_activation_tree_level(
            &next,
            next_force,
            &node.child_mods,
            &node.nested_inlines,
            target_roots,
            context,
            check_declaration,
        );
    }
}

/// R6 P1-6: verify the cumulative macro-scope equation for one matched pair:
///
/// `head root rank + cumulative added-module macro rank + target-local cand
/// rank == base rank`.
///
/// `reach.chain_offsets[target]` holds the atomic `root_rank + cum_added`
/// sums recorded per route arrival, so the check accepts the pair when ANY
/// live route context satisfies the equation. Targets with no recorded chain
/// offset are unreachable and are diagnosed by the route-reachability gate;
/// this helper returns `None` for them.
fn cumulative_rank_equation_violation(
    pair: &RankPair,
    reach: &Reachability,
) -> Option<MoveViolation> {
    let offsets = reach.chain_offsets.get(pair.target_path.as_str())?;
    let required_offset = pair.base_rank.saturating_sub(pair.cand_rank);
    let equation_holds = pair.base_rank >= pair.cand_rank && offsets.contains(&required_offset);
    if equation_holds {
        return None;
    }
    let root_ranks = reach
        .root_ranks
        .get(pair.target_path.as_str())
        .map_or_else(|| "[]".to_string(), format_rank_set);
    let cum_ranks = reach
        .cum_ranks
        .get(pair.target_path.as_str())
        .map_or_else(|| "[]".to_string(), format_rank_set);
    Some(MoveViolation {
        location: pair.target_path.clone(),
        message: format!(
            "moved item `{}` macro-scope chain across intermediate modules is inconsistent: \
             base rank {} must equal head root ranks [{}] + cumulative added-module macro ranks \
             [{}] + target rank {}; no route to `{}` satisfies the equation (required root+cum \
             offset {}, observed chain offsets [{}]); the textual order of `macro_rules!` \
             definitions relative to intermediate `mod` declarations changed",
            pair.label,
            pair.base_rank,
            root_ranks,
            cum_ranks,
            pair.cand_rank,
            pair.target_path,
            required_offset,
            format_rank_set(offsets),
        ),
    })
}

/// R4 P1-6: macro-boundary rank preservation for matched ordinary moved
/// bodies.
///
/// For a target file that does NOT itself receive a co-moved
/// `macro_rules!` definition, every pair's base rank must equal the rank set
/// of the head `mod` root declaration(s) reaching that target. When macro
/// rules are co-moved into the same target, the group instead must preserve
/// the relative rank structure: the `cand_rank - base_rank` delta must be
/// constant across the whole group (the constant accounts for boundary rules
/// that stayed in the source or were absent at the target root).
///
/// R6 P1-6 additionally applies the cumulative chain equation
/// `root_rank + cum_added + cand_rank == base_rank` to every pair in both
/// branches, covering multi-level extraction through intermediate added
/// modules whose own preceding `macro_rules!` definitions shift the visible
/// macro scope.
#[allow(clippy::too_many_lines)]
fn check_moved_body_macro_ranks(
    pairs: &[RankPair],
    reach: Option<&Reachability>,
) -> Vec<MoveViolation> {
    let Some(reach) = reach else {
        return Vec::new();
    };
    let mut violations = Vec::new();
    let mut by_target: BTreeMap<&str, Vec<&RankPair>> = BTreeMap::new();
    for pair in pairs {
        by_target
            .entry(pair.target_path.as_str())
            .or_default()
            .push(pair);
    }
    for (target, group) in &by_target {
        let has_co_moved_rules = group
            .iter()
            .any(|pair| pair.base_is_rules || pair.cand_is_rules);
        if has_co_moved_rules {
            let group_delta = group[0].cand_rank.cast_signed() - group[0].base_rank.cast_signed();
            for pair in group.iter().skip(1) {
                let delta = pair.cand_rank.cast_signed() - pair.base_rank.cast_signed();
                if delta != group_delta {
                    violations.push(MoveViolation {
                        location: pair.target_path.clone(),
                        message: format!(
                            "moved item `{}` crossed a `macro_rules!` boundary inside `{target}`: \
                             base rank {} maps to target rank {} (delta {delta}), while the \
                             co-moved group preserves delta {group_delta}; the interleaving of \
                             items with `macro_rules!` definitions changed",
                            pair.label, pair.base_rank, pair.cand_rank,
                        ),
                    });
                }
            }
            // R5 P1-8: the constant-delta check only preserves order WITHIN the
            // co-moved group. The group must ALSO stay positioned relative to
            // the retained `macro_rules!` definitions that remain in the base
            // source: the head `mod` root rank reaching `target` must contain
            // each pair's count of retained source macros preceding it.
            for pair in group {
                let Some(ranks) = reach.root_ranks.get(*target) else {
                    violations.push(MoveViolation {
                        location: pair.target_path.clone(),
                        message: format!(
                            "moved item `{}` crossed a `macro_rules!` boundary (base retained \
                             rank {}, head module rank(s) empty); `{target}` is not reached by any \
                             live head `mod` declaration",
                            pair.label, pair.base_retained_rank,
                        ),
                    });
                    continue;
                };
                if !ranks.contains(&pair.base_retained_rank) {
                    violations.push(MoveViolation {
                        location: pair.target_path.clone(),
                        message: format!(
                            "co-moved group containing `{}` is placed at head `mod` root rank(s) \
                             [{}], but {} retained `macro_rules!` definition(s) precede this item \
                             in the base source (retained rank {}); the moved group must keep its \
                             position relative to every macro that stayed in the source",
                            pair.label,
                            format_rank_set(ranks),
                            pair.base_retained_rank,
                            pair.base_retained_rank,
                        ),
                    });
                }
            }
            // R6 P1-6: the cumulative chain equation applies to every pair,
            // including co-moved groups split across multiple added levels.
            for pair in group {
                if let Some(violation) = cumulative_rank_equation_violation(pair, reach) {
                    violations.push(violation);
                }
            }
            continue;
        }
        for pair in group {
            let Some(ranks) = reach.root_ranks.get(*target) else {
                violations.push(MoveViolation {
                    location: pair.target_path.clone(),
                    message: format!(
                        "moved item `{}` crossed a `macro_rules!` boundary (base rank {}, head \
                         module rank(s) empty); `{target}` is not reached by any live head `mod` \
                         declaration",
                        pair.label, pair.base_rank,
                    ),
                });
                continue;
            };
            // Codex High R7 P1-5: for a target with NO co-moved macro rule,
            // the head root rank set must contain the item's RETAINED rank —
            // the number of `macro_rules!` definitions that stayed in the
            // base source before it. Comparing against the full `base_rank`
            // wrongly rejected a valid cumulative chain where a macro was
            // co-moved into an intermediate added module: e.g. `macro_rules! m`
            // moved into `outer.rs` ahead of `mod child;` and `fn f` moved
            // alone into `outer/child.rs` has `base_rank = 1` (m precedes
            // f in the base) but `base_retained_rank = 0` (m did not stay),
            // head root rank `{0}`, cumulative added rank `1`, candidate rank
            // `0`; the chain equation below (`0 + 1 + 0 == 1`) accepts the
            // ordering while the retained-root containment check verifies the
            // position relative to macros left in the source.
            if !ranks.contains(&pair.base_retained_rank) {
                violations.push(MoveViolation {
                    location: pair.target_path.clone(),
                    message: format!(
                        "moved item `{}` crossed a `macro_rules!` boundary ({} retained \
                         `macro_rules!` definition(s) precede it in the base source, retained rank \
                         {}; head `mod` root rank(s) reaching `{target}` are [{}]); the `mod` \
                         declaration must preserve the item's position relative to every macro \
                         that stayed in the source; macros co-moved into intermediate added \
                         modules are checked by the cumulative chain equation",
                        pair.label,
                        pair.base_retained_rank,
                        pair.base_retained_rank,
                        format_rank_set(ranks),
                    ),
                });
            }
            // R6 P1-6: cumulative equation across intermediate added
            // modules (the retained-root containment check above covers the
            // macros left in the source; this covers the full chain including
            // co-moved intermediate macros).
            if let Some(violation) = cumulative_rank_equation_violation(pair, reach) {
                violations.push(violation);
            }
        }
    }
    violations
}

/// R4 P1-5: an item/module that was unconditional in the base must land in a
/// file reachable through unconditional (cfg-free) module edges in the head
/// tree.
fn check_unconditional_reachability(
    pairs: &[RankPair],
    inline_claims: &[InlineClaim],
    reach: Option<&Reachability>,
) -> Vec<MoveViolation> {
    let Some(reach) = reach else {
        return Vec::new();
    };
    let mut violations = Vec::new();
    for pair in pairs {
        if !pair.base_has_cfg && !reach.unconditional.contains(&pair.target_path) {
            violations.push(MoveViolation {
                location: pair.target_path.clone(),
                message: format!(
                    "unconditionally compiled moved item `{}` lands in `{}`, which is reachable \
                     only through a `#[cfg(...)]`-gated `mod` declaration in the head tree; the \
                     item carried no cfg attribute in the base source, so this move changes its \
                     compilation reachability",
                    pair.label, pair.target_path,
                ),
            });
        }
    }
    for claim in inline_claims {
        if !claim.base_has_cfg && !reach.unconditional.contains(&claim.path) {
            violations.push(MoveViolation {
                location: claim.path.clone(),
                message: format!(
                    "unconditionally compiled extracted inline module lands in `{}`, which is \
                     reachable only through a `#[cfg(...)]`-gated `mod` declaration in the head \
                     tree; the inline module carried no cfg attribute in the base source",
                    claim.path
                ),
            });
        }
    }
    violations
}

/// R5 P1-5: cfg subset compatibility across enclosing module routes.
///
/// For every matched moved body and every claimed inline extraction, at least
/// one live route to its target file must have cumulative edge cfg atoms that
/// are a subset of the item's own cfg atoms (`edge_cfgs ⊆ item_cfgs`). An
/// unconditional item (`item_cfgs = {}`) therefore only accepts a cfg-free
/// route; `#[cfg(unix)]` accepts `{}`/`{unix}` but rejects `{windows}` or
/// `{unix, feature = "x"}`. Targets with no live route are already diagnosed by
/// the reachability gate and are skipped here.
fn check_cfg_route_compatibility(
    pairs: &[RankPair],
    inline_claims: &[InlineClaim],
    reach: Option<&Reachability>,
) -> Vec<MoveViolation> {
    let Some(reach) = reach else {
        return Vec::new();
    };
    let mut violations = Vec::new();
    let mut check_target = |target: &str, subject: &str, item_cfgs: &BTreeSet<String>| {
        let Some(route_sets) = reach.route_cfg_sets.get(target) else {
            return;
        };
        let compatible = route_sets.iter().any(|edge_vec| {
            let edge_cfgs: BTreeSet<String> = edge_vec.iter().cloned().collect();
            edge_cfgs_compatible(&edge_cfgs, item_cfgs)
        });
        if !compatible {
            violations.push(MoveViolation {
                location: target.to_string(),
                message: format!(
                    "moved {subject} carries cfg atom set {item_cfgs:?}, but no live module route \
                     to `{target}` has enclosing cfg atoms that are a subset of it (observed route \
                     cfg sets: {route_sets:?}); a move must preserve the item's compilation \
                     configuration across every enclosing `#[cfg(...)]` mod edge"
                ),
            });
        }
    };
    for pair in pairs {
        check_target(
            &pair.target_path,
            &format!("item `{}`", pair.label),
            &pair.item_cfgs,
        );
    }
    for claim in inline_claims {
        check_target(&claim.path, "extracted inline module", &claim.cfg_atoms);
    }
    violations
}

/// Build a failed report carrying the collected diagnostics and zero moves.
fn failure_report(violations: Vec<MoveViolation>, flags: Vec<MoveFlag>) -> MoveCheckReport {
    MoveCheckReport {
        ok: false,
        violations,
        flags,
        moved_items: 0,
    }
}

/// One newly added file: its repository-relative path, classified items, and
/// canonical non-doc file-level inner attribute signatures.
struct AddedFile<'a> {
    /// Repository-relative path of the added file.
    path: &'a str,
    /// Classified top-level items.
    items: Vec<ParsedItem>,
    /// Canonical non-doc inner attributes (`#![...]`) of the file root.
    inner_attrs: Vec<String>,
}

/// Audit each newly added file and classify its items, returning
/// [`AddedFile`] records in input order. Parse errors are pushed; inner
/// attributes are collected for the post-match inline-module policy rather
/// than banned up front (an inline module extraction may legitimately carry
/// matching inner attributes).
fn load_added_files<'a>(
    added_files: &'a [(&'a str, &'a str)],
    violations: &mut Vec<MoveViolation>,
) -> Vec<AddedFile<'a>> {
    let mut added_map = Vec::with_capacity(added_files.len());
    for (path, text) in added_files {
        let inner_attrs = file_inner_attr_signature(text).unwrap_or_default();
        match extract_items(path, text) {
            Ok(items) => added_map.push(AddedFile {
                path,
                items,
                inner_attrs,
            }),
            Err(v) => violations.push(v),
        }
    }
    added_map
}

/// Head-side item collections produced by [`collect_head_items`].
struct HeadCollection {
    /// Raw token vectors of unchanged inline modules / moved bodies kept in head.
    kept_items: Vec<Vec<String>>,
    /// Out-of-line `mod name;` declarations in source order (multiset; duplicate
    /// names under mutually exclusive cfg predicates are retained).
    mod_decls: Vec<HeadModDecl>,
    /// Raw token vectors of head `use` declarations.
    use_tokens: BTreeSet<Vec<String>>,
}

fn collect_head_items(
    base_items: &[ParsedItem],
    head_items: &[ParsedItem],
    flags: &mut Vec<MoveFlag>,
) -> HeadCollection {
    let base_headers: BTreeSet<&Vec<String>> = base_items
        .iter()
        .filter(|item| {
            matches!(
                item.kind,
                ItemKind::HeaderUse | ItemKind::HeaderModDecl { .. }
            )
        })
        .map(|item| &item.raw_tokens)
        .collect();
    let mut head_kept = Vec::new();
    let mut head_mod_decls: Vec<HeadModDecl> = Vec::new();
    let mut head_use_tokens = BTreeSet::new();
    for item in head_items {
        let is_new_header = !base_headers.contains(&item.raw_tokens);
        match &item.kind {
            ItemKind::HeaderUse => {
                head_use_tokens.insert(item.raw_tokens.clone());
                if is_new_header && item.is_glob_use {
                    flags.push(MoveFlag {
                        location: "head".to_string(),
                        message: format!("glob import added: `{}`", item.label),
                    });
                }
                if is_new_header {
                    for attr in &item.non_test_attrs {
                        flags.push(MoveFlag {
                            location: "head".to_string(),
                            message: format!("attribute other than #[cfg(test)] added: {attr}"),
                        });
                    }
                }
            }
            ItemKind::HeaderModDecl {
                name,
                path_attr,
                header_sig,
            } => {
                head_mod_decls.push(HeadModDecl {
                    name: name.clone(),
                    raw_tokens: item.raw_tokens.clone(),
                    path_attr: path_attr.clone(),
                    header_sig: header_sig.clone(),
                    macro_rank: item.macro_rank,
                    cfg_provably_false: item.cfg_provably_false,
                    has_cfg_attr: item.has_cfg_attr,
                    cfg_atoms: item.cfg_atoms.clone(),
                    is_macro_use: item.is_macro_use_mod,
                });
                if is_new_header {
                    for attr in &item.non_test_attrs {
                        flags.push(MoveFlag {
                            location: "head".to_string(),
                            message: format!("attribute other than #[cfg(test)] added: {attr}"),
                        });
                    }
                }
            }
            ItemKind::InlineMod { .. } | ItemKind::MovedBody { .. } => {
                head_kept.push(item.raw_tokens.clone());
            }
        }
    }
    HeadCollection {
        kept_items: head_kept,
        mod_decls: head_mod_decls,
        use_tokens: head_use_tokens,
    }
}

fn match_head_against_base<'a>(
    base_items: &'a [ParsedItem],
    head_kept: &[Vec<String>],
    head_use_tokens: &BTreeSet<Vec<String>>,
    head_mod_decls: &[HeadModDecl],
    flags: &mut Vec<MoveFlag>,
    violations: &mut Vec<MoveViolation>,
    retention: Option<&MacroRetentionCandidate>,
) -> (Vec<&'a ParsedItem>, BTreeSet<usize>) {
    let mut base_remaining = Vec::new();
    let mut used_head = vec![false; head_kept.len()];
    // Codex High R3 P2-4: each head `mod` declaration slot is consumed at most
    // once, so two identical base declarations against one head declaration
    // report the disappearance instead of both matching the same slot.
    let mut used_head_mod_decls = vec![false; head_mod_decls.len()];
    // R4 P1-5: indices of head mod slots consumed by a base HeaderModDecl.
    let mut matched_head_mod_slots: BTreeSet<usize> = BTreeSet::new();
    for b_item in base_items {
        // Codex High R10 P1-1: for duplicate token-identical `macro_rules!`
        // groups under a retention candidate, force WHICH sibling consumes the
        // single head slot. `Some(true)` forces this index to be retained in
        // the head (consume a token-equal slot; if none is free the candidate
        // is infeasible and falls through to a rejecting outcome);
        // `Some(false)` forces this sibling to move into an added file (never
        // consume a head slot even if a token-equal one is free); `None`
        // (greedy pass or an uncontrolled item) keeps the first-fit match.
        let forced_retain: Option<bool> = match retention {
            None => None,
            Some(choice) => {
                if choice.forced_retained.contains(&b_item.top_index) {
                    Some(true)
                } else if choice.forced_removed.contains(&b_item.top_index) {
                    Some(false)
                } else {
                    None
                }
            }
        };
        let try_head_slot = match forced_retain {
            Some(false) => false,
            // `None` = ordinary greedy first-fit; `Some(true)` = forced
            // retention, which still needs a free token-equal head slot.
            _ => true,
        };
        if try_head_slot
            && let Some(pos) = head_kept
                .iter()
                .enumerate()
                .position(|(i, tok)| !used_head[i] && tok == &b_item.raw_tokens)
        {
            used_head[pos] = true;
            continue;
        }
        match &b_item.kind {
            ItemKind::HeaderUse => {
                if !head_use_tokens.contains(&b_item.raw_tokens) {
                    flags.push(MoveFlag {
                        location: "head".to_string(),
                        message: format!("import removed: {}", b_item.label),
                    });
                }
            }
            ItemKind::HeaderModDecl { name, .. } => {
                // P2-1/P2-4: match unchanged out-of-line `mod name;`
                // declarations as a strict 1-to-1 multiset of raw token
                // vectors, so duplicate names under mutually exclusive
                // `#[cfg(...)]` predicates all survive and a multiplicity
                // drop is reported.
                let matched_slot = head_mod_decls.iter().enumerate().find_map(|(idx, decl)| {
                    (!used_head_mod_decls[idx] && decl.raw_tokens == b_item.raw_tokens)
                        .then_some(idx)
                });
                if let Some(idx) = matched_slot {
                    used_head_mod_decls[idx] = true;
                    matched_head_mod_slots.insert(idx);
                    continue;
                }
                violations.push(MoveViolation {
                    location: "head".to_string(),
                    message: format!("existing `mod {name};` declaration disappeared from source"),
                });
            }
            ItemKind::InlineMod { .. } | ItemKind::MovedBody { .. } => {
                base_remaining.push(b_item);
            }
        }
    }
    for (i, used) in used_head.iter().enumerate() {
        if !used {
            let preview = head_kept[i]
                .iter()
                .take(6)
                .cloned()
                .collect::<Vec<_>>()
                .join(" ");
            violations.push(MoveViolation {
                location: "head".to_string(),
                message: format!("head added what is not mod/use: `{preview}`"),
            });
        }
    }
    (base_remaining, matched_head_mod_slots)
}

fn flatten_added_items<'a>(
    added_map: &'a [AddedFile<'a>],
    flags: &mut Vec<MoveFlag>,
) -> Vec<(&'a str, &'a ParsedItem)> {
    let mut added_body_items = Vec::new();
    for added in added_map {
        let path = added.path;
        for item in &added.items {
            match &item.kind {
                ItemKind::HeaderUse | ItemKind::HeaderModDecl { .. } => {
                    if item.is_glob_use {
                        flags.push(MoveFlag {
                            location: path.to_string(),
                            message: format!("glob import added in moved file: `{}`", item.label),
                        });
                    }
                    for attr in &item.non_test_attrs {
                        flags.push(MoveFlag {
                            location: path.to_string(),
                            message: format!("attribute other than #[cfg(test)] added: {attr}"),
                        });
                    }
                }
                ItemKind::InlineMod { .. } | ItemKind::MovedBody { .. } => {
                    added_body_items.push((path, item));
                }
            }
        }
    }
    added_body_items
}

/// One claimed extracted inline module record for the R5 P1-5 cfg gate.
#[derive(Debug, Clone)]
struct InlineClaim {
    /// Added file receiving the externalized inline module.
    path: String,
    /// Whether the base inline module carried any cfg attribute.
    base_has_cfg: bool,
    /// Normalized atomic cfg set of the base inline module's own cfg attrs.
    cfg_atoms: BTreeSet<String>,
}

/// One matched ordinary moved-body pair recorded for the R4 P1-6/P1-5 gates.
struct RankPair {
    /// Human-readable item label for diagnostics.
    label: String,
    /// Added file receiving the item.
    target_path: String,
    /// Base item's macro-boundary rank in the declared source.
    base_rank: usize,
    /// Candidate item's macro-boundary rank inside the target file.
    cand_rank: usize,
    /// Whether the base item is itself a `macro_rules!` definition.
    base_is_rules: bool,
    /// Whether the candidate is itself a `macro_rules!` definition.
    cand_is_rules: bool,
    /// Whether the base item carried any cfg attribute.
    base_has_cfg: bool,
    /// Normalized atomic cfg set of the base item's own cfg attrs (R5 P1-5).
    item_cfgs: BTreeSet<String>,
    /// Count of retained (head-kept, token-present) top-level `macro_rules!`
    /// definitions preceding the base item in the base source (R5 P1-8).
    base_retained_rank: usize,
}

/// Mutable per-run accumulators shared by the base-item matchers.
struct MatchAccum<'a> {
    /// Added-file paths claimed as exact inline-module extraction targets.
    claimed_targets: &'a mut BTreeSet<String>,
    /// Head mod-declaration slots claimed as inline-extraction stubs (R4 P1-5).
    claimed_head_mod_slots: &'a mut BTreeSet<usize>,
    /// Claimed extracted inline module records (R5 P1-5 cfg route gate).
    inline_claims: &'a mut Vec<InlineClaim>,
    /// Advisory review flags.
    flags: &'a mut Vec<MoveFlag>,
    /// Hard violations.
    violations: &'a mut Vec<MoveViolation>,
    /// Repository-relative path of the declared source file.
    source_path: &'a str,
    /// Cargo target roots for module resolution (R4 P1-3).
    target_roots: Option<&'a BTreeSet<String>>,
    /// R14 P1-5: non-regular head tree entries (`path -> mode`).
    head_nonregular_modes: Option<&'a BTreeMap<String, String>>,
    /// Matched ordinary body pairs for post-match rank/cfg gates.
    rank_pairs: &'a mut Vec<RankPair>,
    /// For every base source top-level index, the number of retained
    /// (head-kept) `macro_rules!` definitions preceding it (R5 P1-8).
    base_retained_before: &'a BTreeMap<usize, usize>,
}

/// Result of the two-phase base-removal matching.
struct MatchOutcome {
    /// Number of base items matched as moved (inline modules + moved bodies).
    moved_items: usize,
    /// Bitmap over `added_body_items` consumed by a base item.
    matched_added: Vec<bool>,
}

fn match_removed_base_items(
    source_path: &str,
    base_remaining: &[&ParsedItem],
    head_mod_decls: &[HeadModDecl],
    added_map: &[AddedFile<'_>],
    added_body_items: &[(&str, &ParsedItem)],
    accum: &mut MatchAccum<'_>,
) -> MatchOutcome {
    let mut matched_added = vec![false; added_body_items.len()];
    let mut moved_items = 0usize;

    // Codex High R3 P1-7 strict phase 1: match ALL inline-module extractions
    // first. `match_inline_mod` refuses a target path already claimed or with
    // any consumed body item, so one added file can never be double-consumed.
    for base_item in base_remaining
        .iter()
        .filter(|item| matches!(item.kind, ItemKind::InlineMod { .. }))
    {
        let mut ctx = InlineModCtx {
            source_path,
            head_mod_decls,
            added_map,
            added_body_items,
            matched_added: &mut matched_added,
            claimed_targets: &mut *accum.claimed_targets,
            claimed_head_mod_slots: &mut *accum.claimed_head_mod_slots,
            inline_claims: &mut *accum.inline_claims,
            target_roots: accum.target_roots,
            head_nonregular_modes: accum.head_nonregular_modes,
        };
        if match_inline_mod(&mut ctx, base_item, &mut *accum.violations) {
            moved_items += 1;
        }
    }

    // Phase 2: ordinary moved bodies match only unconsumed entries whose path
    // is not an already-claimed inline extraction target.
    for base_item in base_remaining
        .iter()
        .filter(|item| matches!(item.kind, ItemKind::MovedBody { .. }))
    {
        if match_moved_body(
            base_item,
            added_body_items,
            &mut matched_added,
            &*accum.claimed_targets,
            accum.source_path,
            &mut *accum.rank_pairs,
            &mut *accum.flags,
            &mut *accum.violations,
            accum.base_retained_before,
        ) {
            moved_items += 1;
        }
    }

    for (idx, used) in matched_added.iter().enumerate() {
        if !used {
            let (path, item) = added_body_items[idx];
            accum.violations.push(MoveViolation {
                location: path.to_string(),
                message: format!("added item `{}` not moved from source", item.label),
            });
        }
    }
    MatchOutcome {
        moved_items,
        matched_added,
    }
}

/// Immutable resolution context plus the per-run matched-item bitmap and the
/// set of added-file paths claimed as inline-module extraction targets.
struct InlineModCtx<'a> {
    /// Repository-relative path of the declaring source file.
    source_path: &'a str,
    /// Head-side `mod name;` declarations in source order.
    head_mod_decls: &'a [HeadModDecl],
    /// All added files with their classified items and inner attrs.
    added_map: &'a [AddedFile<'a>],
    /// Flattened added body items with their source path.
    added_body_items: &'a [(&'a str, &'a ParsedItem)],
    /// Bitmap of `added_body_items` already claimed by another base item.
    matched_added: &'a mut [bool],
    /// Added-file paths claimed as exact inline-module targets.
    claimed_targets: &'a mut BTreeSet<String>,
    /// Head mod-declaration slots claimed as inline-extraction stubs.
    claimed_head_mod_slots: &'a mut BTreeSet<usize>,
    /// Claimed extracted inline module records (R5 P1-5 cfg route gate).
    inline_claims: &'a mut Vec<InlineClaim>,
    /// Cargo target roots for module resolution (R4 P1-3).
    target_roots: Option<&'a BTreeSet<String>>,
    /// R14 P1-5: non-regular head tree entries (`path -> mode`).
    head_nonregular_modes: Option<&'a BTreeMap<String, String>>,
}

#[allow(clippy::too_many_lines)]
fn match_inline_mod(
    ctx: &mut InlineModCtx<'_>,
    base: &ParsedItem,
    violations: &mut Vec<MoveViolation>,
) -> bool {
    let ItemKind::InlineMod {
        name,
        body_tokens,
        outer_header: _,
        inner_attrs,
        child_mods,
        path_attr: base_inline_path,
        nested_inlines,
    } = &base.kind
    else {
        return false;
    };
    let Some(head_slot) = find_matching_head_mod(
        name,
        base.kind.outer_header(),
        ctx.head_mod_decls,
        violations,
    ) else {
        return false;
    };
    ctx.claimed_head_mod_slots.insert(head_slot);
    let head_decl = &ctx.head_mod_decls[head_slot];

    // P1-3/P1-4: resolve the EXACT repo-relative file path(s) rustc would use
    // for this declaration, honoring validated `#[path]` and layout roots.
    let candidates = match resolve_mod_candidates_with_roots(
        ctx.source_path,
        name,
        head_decl.path_attr.as_deref(),
        ctx.target_roots,
    ) {
        Ok(candidates) => candidates,
        Err(message) => {
            violations.push(MoveViolation {
                location: "head".to_string(),
                message,
            });
            return false;
        }
    };
    let Some(target) = ctx
        .added_map
        .iter()
        .find(|added| candidates.iter().any(|candidate| candidate == added.path))
    else {
        let path_note = head_decl
            .path_attr
            .as_deref()
            .map_or_else(String::new, |p| format!(" with #[path = \"{p}\"]"));
        violations.push(MoveViolation {
            location: format!("{name}.rs"),
            message: format!(
                "missing added module file for moved `mod {name}`; expected exactly one of \
                 {candidates:?} (resolved from `{}`{path_note})",
                ctx.source_path
            ),
        });
        return false;
    };
    let target_path = target.path.to_string();

    // P1-7 strict single-consumption: before any preservation check or claim,
    // refuse if this target path is already claimed by another inline match or
    // any of its flattened body items already has `matched_added == true`.
    let already_consumed = ctx.claimed_targets.contains(&target_path)
        || ctx
            .added_body_items
            .iter()
            .enumerate()
            .any(|(idx, (path, _))| *path == target_path.as_str() && ctx.matched_added[idx]);
    if already_consumed {
        violations.push(MoveViolation {
            location: target_path.clone(),
            message: format!(
                "added module file `{target_path}` is consumed by more than one base item; \
                 strict two-phase matching forbids double-consumption of one added file"
            ),
        });
        return false;
    }

    // R4 P1-8: a source-relative include family macro inside the extracted
    // inline module resolves relative to the physical declaring file; moving
    // the block across parent directories changes where the included file is
    // found.
    if let Some(mac_name) = base.source_include {
        check_include_parent_shift(mac_name, ctx.source_path, target_path.as_str(), violations);
    }

    // Every preservation layer is checked independently so all drift classes
    // are reported in one pass.
    let inner_ok = check_inline_inner_attrs(name, target, inner_attrs, violations);
    let children_ok = check_inline_child_mods(
        ctx.source_path,
        name,
        base_inline_path.as_deref(),
        child_mods,
        nested_inlines,
        target,
        ctx.target_roots,
        head_decl.path_attr.is_some(),
        ctx.head_nonregular_modes,
        violations,
    );
    let body_ok = check_inline_body_tokens(name, target, body_tokens, violations);
    let ok = inner_ok && children_ok && body_ok;

    if ok {
        for (idx, (path, _)) in ctx.added_body_items.iter().enumerate() {
            if *path == target_path.as_str() {
                ctx.matched_added[idx] = true;
            }
        }
        ctx.claimed_targets.insert(target_path.clone());
        ctx.inline_claims.push(InlineClaim {
            path: target_path,
            base_has_cfg: base.has_cfg_attr,
            cfg_atoms: base.cfg_atoms.clone(),
        });
    }
    ok
}

/// R4 P1-8: emit a hard violation when an include-family macro's declaring
/// file and the move target live in different parent directories.
fn check_include_parent_shift(
    mac_name: &str,
    source_path: &str,
    target_path: &str,
    violations: &mut Vec<MoveViolation>,
) {
    let src_parent = path_parent_dir(source_path);
    let dst_parent = path_parent_dir(target_path);
    if src_parent != dst_parent {
        violations.push(MoveViolation {
            location: target_path.to_string(),
            message: format!(
                "moved item/module invokes source-relative `{mac_name}!` across different \
                 parent directories (`{src_parent}` -> `{dst_parent}`); the included file \
                 resolves relative to the containing source file, so this move changes its \
                 target"
            ),
        });
    }
}

/// Select the head-side `mod <name>;` declaration slot whose outer header
/// signature exactly matches the base inline module. Same-named declarations
/// under mutually exclusive cfg predicates are considered in source order
/// (P2-1). Returns the slot index into `head_mod_decls` (R4 P1-5).
fn find_matching_head_mod(
    name: &str,
    outer_header: &[String],
    head_mod_decls: &[HeadModDecl],
    violations: &mut Vec<MoveViolation>,
) -> Option<usize> {
    let same_name: Vec<usize> = head_mod_decls
        .iter()
        .enumerate()
        .filter(|(_, decl)| decl.name.as_str() == name)
        .map(|(idx, _)| idx)
        .collect();
    if same_name.is_empty() {
        violations.push(MoveViolation {
            location: "head".to_string(),
            message: format!("inline `mod {name}` removed without adding `mod {name};` to source"),
        });
        return None;
    }
    let Some(idx) = same_name
        .iter()
        .copied()
        .find(|&idx| head_mod_decls[idx].header_sig.as_slice() == outer_header)
    else {
        violations.push(MoveViolation {
            location: "head".to_string(),
            message: format!(
                "externalized inline `mod {name}` outer header changed: base {outer_header:?} \
                 but head `mod {name};` declaration(s) have {:?}; dropped or changed \
                 `#[cfg(test)]`/allow/visibility attributes are not a pure move",
                same_name
                    .iter()
                    .map(|&i| &head_mod_decls[i].header_sig)
                    .collect::<Vec<_>>()
            ),
        });
        return None;
    };
    Some(idx)
}

/// P1-6: the inline module's non-doc inner attributes must equal the target
/// file's file-level inner attributes (literal spaces preserved).
fn check_inline_inner_attrs(
    name: &str,
    target: &AddedFile<'_>,
    inner_attrs: &[String],
    violations: &mut Vec<MoveViolation>,
) -> bool {
    if target.inner_attrs.as_slice() == inner_attrs {
        return true;
    }
    violations.push(MoveViolation {
        location: target.path.to_string(),
        message: format!(
            "inner attributes of externalized `mod {name}` do not match target file {}: \
             inline module has {inner_attrs:?}, target file has {:?}",
            target.path, target.inner_attrs
        ),
    });
    false
}

/// Compute the virtual declaring file whose parent directory rustc uses to
/// resolve out-of-line children of an inline `mod <name> { ... }` block that
/// is textually contained in `containing_file` (R4 P1-4 / R5 P1-4).
///
/// For the ordinary case the inline block behaves like the virtual file
/// `<module_directory(containing_file)>/<name>/mod.rs`, so BOTH plain
/// `mod child;` and `#[path = "child.rs"] mod child;` resolve relative to
/// `<module_directory(containing_file)>/<name>/`. An explicit `#[path = P]`
/// on the inline block relocates that virtual location: a `.rs` spelling names
/// the module file itself; any other spelling names a directory whose
/// `mod.rs` is the virtual declaring file.
///
/// When `force_parent` is true the containing file was itself loaded through
/// an explicit `#[path]` at a non-`mod.rs` location; per rustc 1.95
/// semantics (verified by direct compilation) the inline module's directory is
/// then `<parent(containing_file)>/<name>/` rather than the stem directory
/// `<stem(containing_file)>/<name>/`.
fn inline_virtual_declaring(
    containing_file: &str,
    name: &str,
    path_attr: Option<&str>,
    target_roots: Option<&BTreeSet<String>>,
    force_parent: bool,
) -> String {
    // Codex High R15 F5: a raw identifier (`r#type`) maps to the filesystem
    // name `type` when constructing the virtual `<name>/mod.rs` base.
    let fs_name = module_fs_name(name);
    let default_base = if force_parent {
        let parent = path_parent_dir(containing_file);
        if parent.is_empty() {
            fs_name.to_string()
        } else {
            format!("{parent}/{fs_name}")
        }
    } else {
        let dir = module_directory_with_roots(containing_file, target_roots);
        if dir.is_empty() {
            fs_name.to_string()
        } else {
            format!("{dir}/{fs_name}")
        }
    };
    let Some(p) = path_attr else {
        return format!("{default_base}/mod.rs");
    };
    let Ok(validated) = validate_explicit_path(p) else {
        return format!("{default_base}/mod.rs");
    };
    let parent = path_parent_dir(containing_file);
    let joined = if parent.is_empty() {
        validated
    } else {
        format!("{parent}/{validated}")
    };
    let Ok(normalized) = normalize_repo_relative(&joined) else {
        return format!("{default_base}/mod.rs");
    };
    // Codex High R14 P2-2: this helper is only ever called for INLINE modules
    // with a body (`ItemKind::InlineMod`). For an inline block the `#[path]`
    // value names the DIRECTORY in which the block's pathless children are
    // resolved, regardless of whether the spelling ends in `.rs`. Empirically
    // rustc resolves
    // `#[path = "fixtures.rs"] mod inner { mod helper; }` to
    // `fixtures.rs/helper.rs` (the `fixtures.rs` component is a directory
    // name). The previous `has_rs_extension` branch returned `fixtures.rs` as
    // a virtual explicit file with force-parent resolution, so `helper` was
    // mis-resolved to the decoy `src/helper.rs`. Genuine out-of-line loads
    // (`#[path = "x.rs"] mod x;`) name a file and are handled by the module
    // candidate resolvers with `force_parent = true`.
    format!("{normalized}/mod.rs")
}

/// P1-4/P1-6: check the out-of-line child `mod child;` declarations of an
/// externalized inline module.
///
/// The base inline block lives textually in `source_path`; its children are
/// resolved from the virtual declaring file
/// [`inline_virtual_declaring`] (R4 P1-4 correction: the default is
/// `<module_dir(source_path)>/<inline_name>/mod.rs`, NOT
/// `<module_dir(source_path)>/<inline_name>.rs`, so a child `#[path]` is
/// resolved relative to the inline module's own directory). The target file
/// `target.path` physically contains the extracted body, so its direct
/// children declare relative to `target.path`.
///
/// Matching is a strict 1-to-1 multiset of normalized declaration tokens; each
/// matched pair must additionally have equal macro-boundary ranks (R4 P1-6)
/// and identical resolved repository candidate paths on both layouts. Nested
/// inline modules are checked recursively.
#[allow(clippy::too_many_arguments)]
fn check_inline_child_mods(
    source_path: &str,
    inline_name: &str,
    inline_path_attr: Option<&str>,
    child_mods: &[ChildModDecl],
    nested_inlines: &[InlineTree],
    target: &AddedFile<'_>,
    target_roots: Option<&BTreeSet<String>>,
    // R5 P1-4: the physical target file was loaded by the head stub's explicit
    // `#[path]` (non-`mod.rs` spelling), so its root-level pathless children
    // resolve against the target's parent directory.
    target_explicit_loaded: bool,
    // R14 P1-5: non-regular head tree entries used to reject child
    // declarations resolving through symlinks/gitlinks.
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
    violations: &mut Vec<MoveViolation>,
) -> bool {
    // Target root-level out-of-line declarations viewed as ChildModDecl.
    let mut target_children: Vec<ChildModDecl> = Vec::new();
    let mut target_nested: Vec<InlineTree> = Vec::new();
    for item in &target.items {
        match &item.kind {
            ItemKind::HeaderModDecl {
                name, path_attr, ..
            } => {
                target_children.push(ChildModDecl {
                    label: format!("mod {name};"),
                    name: name.clone(),
                    path_attr: path_attr.clone(),
                    raw_tokens: item.raw_tokens.clone(),
                    macro_rank: item.macro_rank,
                    cfg_atoms: item.cfg_atoms.clone(),
                    has_cfg_attr: item.has_cfg_attr,
                    cfg_provably_false: item.cfg_provably_false,
                    site_ordinal: item.top_index,
                });
            }
            ItemKind::InlineMod {
                name,
                outer_header,
                child_mods: kids,
                path_attr,
                nested_inlines: deeper,
                ..
            } => {
                target_nested.push(InlineTree {
                    name: name.clone(),
                    outer_header: outer_header.clone(),
                    path_attr: path_attr.clone(),
                    child_mods: kids.clone(),
                    nested_inlines: deeper.clone(),
                    macro_rank: item.macro_rank,
                    cfg_atoms: item.cfg_atoms.clone(),
                    has_cfg_attr: item.has_cfg_attr,
                    cfg_provably_false: item.cfg_provably_false,
                });
            }
            _ => {}
        }
    }

    let base_declaring = inline_virtual_declaring(
        source_path,
        inline_name,
        inline_path_attr,
        target_roots,
        false,
    );
    let base_force = virtual_declaring_is_explicit_file(&base_declaring);
    check_inline_tree_level(
        &format!("mod {inline_name}"),
        child_mods,
        nested_inlines,
        &base_declaring,
        base_force,
        &target_children,
        &target_nested,
        target.path,
        target_explicit_loaded,
        target_roots,
        head_nonregular_modes,
        violations,
    )
}

/// Recursive one-level checker shared by the externalized root and every
/// nested inline module (R4 P1-4 / R5 P1-4).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn check_inline_tree_level(
    level_label: &str,
    base_children: &[ChildModDecl],
    base_nested: &[InlineTree],
    base_declaring: &str,
    base_force_parent: bool,
    target_children: &[ChildModDecl],
    target_nested: &[InlineTree],
    target_declaring: &str,
    target_force_parent: bool,
    target_roots: Option<&BTreeSet<String>>,
    head_nonregular_modes: Option<&BTreeMap<String, String>>,
    violations: &mut Vec<MoveViolation>,
) -> bool {
    let mut all_match = true;
    let mut child_used = vec![false; target_children.len()];

    for child in base_children {
        let found = target_children.iter().enumerate().find_map(|(idx, decl)| {
            (!child_used[idx] && decl.raw_tokens == child.raw_tokens).then_some(idx)
        });
        let Some(idx) = found else {
            all_match = false;
            violations.push(MoveViolation {
                location: target_declaring.to_string(),
                message: format!(
                    "out-of-line child module declaration `{}` from inline {level_label} is \
                     missing or changed in the extracted target `{target_declaring}`",
                    child.label
                ),
            });
            continue;
        };
        child_used[idx] = true;
        let target_child = &target_children[idx];

        // R4 P1-6: the child must occupy the same macro_rules textual-scoping
        // rank within the enclosing body on both sides.
        if child.macro_rank != target_child.macro_rank {
            all_match = false;
            violations.push(MoveViolation {
                location: target_declaring.to_string(),
                message: format!(
                    "child module `{}` crossed a `macro_rules!` boundary while extracting \
                     {level_label} (base rank {}, target rank {}); the interleaving of child \
                     declarations with macro definitions is not preserved by a multiset match",
                    child.name, child.macro_rank, target_child.macro_rank
                ),
            });
        }

        let base_candidates = resolve_mod_candidates_inner(
            base_declaring,
            &child.name,
            child.path_attr.as_deref(),
            target_roots,
            base_force_parent,
        );
        let target_candidates = resolve_mod_candidates_inner(
            target_declaring,
            &child.name,
            target_child.path_attr.as_deref(),
            target_roots,
            target_force_parent,
        );
        // Codex High R14 P1-5: a child declaration in the extracted target must
        // not resolve through an unchanged symlink/gitlink head entry. The
        // paired base/target candidate equality below guarantees the same path
        // on the base layout; the head mode map is the authoritative gate.
        if let Ok(target_c) = &target_candidates {
            for candidate in target_c {
                if push_nonregular_candidate_violation(
                    candidate,
                    head_nonregular_modes,
                    &format!("mod {};", child.name),
                    target_declaring,
                    &format!(" in extracted inline `{level_label}`"),
                    violations,
                ) {
                    all_match = false;
                }
            }
        }
        match (base_candidates, target_candidates) {
            (Ok(base_c), Ok(target_c)) if base_c == target_c => {}
            (Ok(base_c), Ok(target_c)) => {
                all_match = false;
                violations.push(MoveViolation {
                    location: target_declaring.to_string(),
                    message: format!(
                        "child module `{}` resolution changed when inline `{level_label}` moved: \
                         base candidates {base_c:?} (declared inside `{base_declaring}`) vs \
                         target candidates {target_c:?} (from `{target_declaring}`); the child \
                         file must resolve to the same repository path",
                        child.name
                    ),
                });
            }
            (Err(err), _) | (_, Err(err)) => {
                all_match = false;
                violations.push(MoveViolation {
                    location: target_declaring.to_string(),
                    message: err,
                });
            }
        }
    }

    // No EXTRA child declarations may appear on the target side.
    for (idx, decl) in target_children.iter().enumerate() {
        if !child_used[idx] {
            all_match = false;
            violations.push(MoveViolation {
                location: target_declaring.to_string(),
                message: format!(
                    "extra out-of-line child module declaration `{}` in target `{target_declaring}` \
                     has no matching child in base {level_label}; the child-mod multiset must be \
                     exactly 1-to-1",
                    decl.label
                ),
            });
        }
    }

    // Recurse into nested inline modules, paired by name + outer header.
    let mut nested_used = vec![false; target_nested.len()];
    for base_node in base_nested {
        let found = target_nested.iter().enumerate().find_map(|(idx, node)| {
            (!nested_used[idx]
                && node.name == base_node.name
                && node.outer_header == base_node.outer_header)
                .then_some(idx)
        });
        let Some(idx) = found else {
            all_match = false;
            violations.push(MoveViolation {
                location: target_declaring.to_string(),
                message: format!(
                    "nested inline module `mod {}` inside {level_label} is missing or its outer \
                     header changed in target `{target_declaring}`",
                    base_node.name
                ),
            });
            continue;
        };
        nested_used[idx] = true;
        let target_node = &target_nested[idx];

        // R4 P1-6: a nested inline module must sit at the same macro_rules
        // boundary rank among its sibling items on both sides.
        if base_node.macro_rank != target_node.macro_rank {
            all_match = false;
            violations.push(MoveViolation {
                location: target_declaring.to_string(),
                message: format!(
                    "nested inline module `mod {}` inside {level_label} crossed a \
                     `macro_rules!` boundary (base rank {}, target rank {}); the interleaving \
                     of nested modules with macro definitions is not preserved",
                    base_node.name, base_node.macro_rank, target_node.macro_rank
                ),
            });
        }

        let base_next = inline_virtual_declaring(
            base_declaring,
            &base_node.name,
            base_node.path_attr.as_deref(),
            target_roots,
            base_force_parent,
        );
        let target_next = inline_virtual_declaring(
            target_declaring,
            &target_node.name,
            target_node.path_attr.as_deref(),
            target_roots,
            target_force_parent,
        );
        let base_next_force = virtual_declaring_is_explicit_file(&base_next);
        let target_next_force = virtual_declaring_is_explicit_file(&target_next);
        if !check_inline_tree_level(
            &format!("mod {} (nested in {level_label})", base_node.name),
            &base_node.child_mods,
            &base_node.nested_inlines,
            &base_next,
            base_next_force,
            &target_node.child_mods,
            &target_node.nested_inlines,
            &target_next,
            target_next_force,
            target_roots,
            head_nonregular_modes,
            violations,
        ) {
            all_match = false;
        }
    }
    for (idx, node) in target_nested.iter().enumerate() {
        if !nested_used[idx] {
            all_match = false;
            violations.push(MoveViolation {
                location: target_declaring.to_string(),
                message: format!(
                    "extra nested inline module `mod {}` in target `{target_declaring}` has no \
                     matching nested module in base {level_label}",
                    node.name
                ),
            });
        }
    }

    all_match
}

/// P1-6: the moved module's body items must token-match the target file's
/// items. Out-of-line child `mod` declarations are excluded (they are checked
/// 1-to-1 by [`check_inline_child_mods`]); everything else — including
/// top-level `use` declarations such as `use super::*;` — is included so an
/// inline-use mutation is a hard mismatch.
fn check_inline_body_tokens(
    name: &str,
    target: &AddedFile<'_>,
    body_tokens: &[String],
    violations: &mut Vec<MoveViolation>,
) -> bool {
    let mut combined_target_tokens = Vec::new();
    for t_item in &target.items {
        if !matches!(t_item.kind, ItemKind::HeaderModDecl { .. }) {
            combined_target_tokens.extend(t_item.raw_tokens.iter().cloned());
        }
    }
    if combined_target_tokens == body_tokens {
        return true;
    }
    violations.push(MoveViolation {
        location: target.path.to_string(),
        message: format!("tokens of moved `mod {name}` do not match original inline module"),
    });
    false
}

#[allow(clippy::too_many_arguments)]
fn match_moved_body(
    base_item: &ParsedItem,
    added_body_items: &[(&str, &ParsedItem)],
    matched_added: &mut [bool],
    claimed_targets: &BTreeSet<String>,
    source_path: &str,
    rank_pairs: &mut Vec<RankPair>,
    flags: &mut Vec<MoveFlag>,
    violations: &mut Vec<MoveViolation>,
    base_retained_before: &BTreeMap<usize, usize>,
) -> bool {
    let ItemKind::MovedBody {
        tokens,
        visibility_stripped,
        vis: base_vis,
        is_macro_rules: base_is_rules,
    } = &base_item.kind
    else {
        return false;
    };
    let label = &base_item.label;
    let found = added_body_items
        .iter()
        .enumerate()
        .position(|(idx, (path, cand))| {
            if matched_added[idx] || claimed_targets.contains(*path) {
                return false;
            }
            if cand.raw_tokens == *tokens {
                return true;
            }
            // R4 P2-2: the ONLY permitted visibility delta is a private
            // (inherited) base item promoted to a restricted visibility on the
            // candidate, with every other token identical after stripping the
            // leading visibility. Exact raw equality above covers unchanged
            // visibility (including identical `pub(crate)` spellings).
            if let ItemKind::MovedBody {
                visibility_stripped: cand_stripped,
                vis: cand_vis,
                ..
            } = &cand.kind
                && *base_vis == VisibilityKind::Private
                && *cand_vis == VisibilityKind::Restricted
                && cand_stripped == visibility_stripped
            {
                return true;
            }
            false
        });
    let Some(idx) = found else {
        violations.push(MoveViolation {
            location: "base".to_string(),
            message: format!("removed item `{label}` not found verbatim in any added file"),
        });
        return false;
    };
    matched_added[idx] = true;
    let (target_path, cand) = added_body_items[idx];

    // R4 P1-8: source-relative include! family macros must not cross parent
    // directories when their containing item moves.
    if let Some(mac_name) = base_item.source_include {
        check_include_parent_shift(mac_name, source_path, target_path, violations);
    }

    // Record the pair for the R4 P1-6 macro-rank gate and R4 P1-5/R5 P1-5
    // cfg gates, plus the R5 P1-8 retained-macro containment rank.
    if let ItemKind::MovedBody {
        is_macro_rules: cand_is_rules,
        ..
    } = &cand.kind
    {
        rank_pairs.push(RankPair {
            label: label.clone(),
            target_path: target_path.to_string(),
            base_rank: base_item.macro_rank,
            cand_rank: cand.macro_rank,
            base_is_rules: *base_is_rules,
            cand_is_rules: *cand_is_rules,
            base_has_cfg: base_item.has_cfg_attr,
            item_cfgs: base_item.cfg_atoms.clone(),
            base_retained_rank: *base_retained_before.get(&base_item.top_index).unwrap_or(&0),
        });
    }

    if tokens.iter().any(|t| t == "super" || t == "self") {
        flags.push(MoveFlag {
            location: target_path.to_string(),
            message: format!(
                "moved item `{label}` contains `super::` or `self::`; verify module depth"
            ),
        });
    }
    true
}

fn extract_items(location: &str, source: &str) -> Result<Vec<ParsedItem>, MoveViolation> {
    let file = parse_rust_source_guarded(source).map_err(|err| MoveViolation {
        location: location.to_string(),
        message: format!("parse error: {err}"),
    })?;
    // Assign each top-level item its macro_rules boundary rank in this file.
    let ranks = macro_boundary_ranks(&file.items);
    let mut items = Vec::with_capacity(file.items.len());
    for (top_index, (item, macro_rank)) in file.items.into_iter().zip(ranks).enumerate() {
        let mut parsed = classify_item(source, item);
        parsed.macro_rank = macro_rank;
        parsed.top_index = top_index;
        items.push(parsed);
    }
    Ok(items)
}

/// Return the macro-boundary rank (number of preceding top-level
/// `macro_rules!` definitions and `#[macro_use]` modules) for every
/// top-level item, in source order (Codex High R14 P1-3).
fn macro_boundary_ranks(items: &[Item]) -> Vec<usize> {
    let mut boundary_count = 0usize;
    items
        .iter()
        .map(|item| {
            let rank = boundary_count;
            let is_macro_rules =
                matches!(item, Item::Macro(macro_item) if macro_item.ident.is_some());
            let is_macro_use_mod =
                matches!(item, Item::Mod(module) if has_macro_use_attr(&module.attrs).0);
            if is_macro_rules || is_macro_use_mod {
                boundary_count += 1;
            }
            rank
        })
        .collect()
}

/// Strip a leading visibility modifier (and any leading outer attributes are
/// left untouched by the caller's token layout) from a normalized token vector.
///
/// Unlike the R3 helper this handles every [`syn::Visibility`] spelling,
/// including `pub(self)` and `pub(in path::to::module)`, so the R4 P2-2
/// Private -> Restricted promotion comparison sees identical remainder tokens.
fn strip_visibility_tokens(tokens: &[String]) -> Vec<String> {
    let mut idx = 0usize;
    while idx + 1 < tokens.len() && tokens[idx] == "#" && tokens[idx + 1] == "[" {
        idx += 2;
        let mut depth = 1usize;
        while idx < tokens.len() && depth > 0 {
            if tokens[idx] == "[" {
                depth += 1;
            } else if tokens[idx] == "]" {
                depth -= 1;
            }
            idx += 1;
        }
    }
    if idx < tokens.len() && tokens[idx] == "pub" {
        idx += 1;
        // `pub(...)` restricted visibility: consume the parenthesized group as
        // represented by the flattened token vector (`(`, ..., `)`).
        if idx < tokens.len() && tokens[idx] == "(" {
            let mut depth = 0usize;
            while idx < tokens.len() {
                if tokens[idx] == "(" {
                    depth += 1;
                } else if tokens[idx] == ")" {
                    depth -= 1;
                    if depth == 0 {
                        idx += 1;
                        break;
                    }
                }
                idx += 1;
            }
        }
        // Preserve any leading outer attribute tokens before the visibility.
        let attr_end = {
            let mut a = 0usize;
            while a + 1 < tokens.len() && tokens[a] == "#" && tokens[a + 1] == "[" {
                a += 2;
                let mut depth = 1usize;
                while a < tokens.len() && depth > 0 {
                    if tokens[a] == "[" {
                        depth += 1;
                    } else if tokens[a] == "]" {
                        depth -= 1;
                    }
                    a += 1;
                }
            }
            a
        };
        let mut out = Vec::with_capacity(tokens.len() - (idx - attr_end));
        out.extend_from_slice(&tokens[..attr_end]);
        out.extend_from_slice(&tokens[idx..]);
        return out;
    }
    tokens.to_vec()
}

/// Classify the direct children of an inline module body into out-of-line
/// child declarations (with intra-body macro ranks) and nested inline trees
/// (R4 P1-4/P1-6), while the caller separately accumulates body tokens.
fn classify_inline_children(
    source: &str,
    content: &[Item],
) -> (Vec<ChildModDecl>, Vec<InlineTree>) {
    let mut child_mods = Vec::new();
    let mut nested_inlines = Vec::new();
    let mut boundary_count = 0usize;
    for sub in content {
        let rank = boundary_count;
        let is_macro_rules = matches!(sub, Item::Macro(m) if m.ident.is_some());
        let is_macro_use_mod =
            matches!(sub, Item::Mod(module) if has_macro_use_attr(&module.attrs).0);
        if is_macro_rules || is_macro_use_mod {
            boundary_count += 1;
        }
        if let Item::Mod(sub_mod) = sub {
            let sub_attrs = &sub_mod.attrs;
            if sub_mod.content.is_none() {
                child_mods.push(ChildModDecl {
                    label: format!("mod {};", sub_mod.ident),
                    name: sub_mod.ident.to_string(),
                    path_attr: extract_path_attr(sub_attrs),
                    raw_tokens: normalize_item_tokens(source, sub),
                    macro_rank: rank,
                    cfg_atoms: cfg_atom_set(sub_attrs),
                    has_cfg_attr: has_any_cfg_attr(sub_attrs),
                    cfg_provably_false: cfg_is_provably_false(sub_attrs),
                    site_ordinal: child_mods.len(),
                });
            } else {
                let (grandchildren, great_nested) = sub_mod
                    .content
                    .as_ref()
                    .map_or((Vec::new(), Vec::new()), |(_, c)| {
                        classify_inline_children(source, c)
                    });
                nested_inlines.push(InlineTree {
                    name: sub_mod.ident.to_string(),
                    outer_header: mod_outer_header_signature(
                        source,
                        sub_attrs,
                        &sub_mod.vis,
                        &sub_mod.ident,
                    ),
                    path_attr: extract_path_attr(sub_attrs),
                    child_mods: grandchildren,
                    nested_inlines: great_nested,
                    macro_rank: rank,
                    cfg_atoms: cfg_atom_set(sub_attrs),
                    has_cfg_attr: has_any_cfg_attr(sub_attrs),
                    cfg_provably_false: cfg_is_provably_false(sub_attrs),
                });
            }
        }
    }
    (child_mods, nested_inlines)
}

/// Classify one syn-parsed top-level item into the verifier's compact
/// [`ParsedItem`] representation, including cfg atom sets and the R5 P1-9
/// nested include scan. The match is a flat 1:1 mapping over `syn::Item`
/// variants; splitting it would scatter the classification invariants.
#[allow(clippy::too_many_lines)]
fn classify_item(source: &str, item: Item) -> ParsedItem {
    let raw_tokens = normalize_item_tokens(source, &item);
    let item_attrs_ref = item_attrs(&item);
    let item_has_cfg = has_any_cfg_attr(item_attrs_ref);
    let item_cfg_false = cfg_is_provably_false(item_attrs_ref);
    let item_cfg_atoms = cfg_atom_set(item_attrs_ref);
    let source_include = find_source_relative_include(&item);
    let is_macro_rules = matches!(&item, Item::Macro(macro_item) if macro_item.ident.is_some());
    // Codex High R15 F1: mirror `macro_boundary_ranks`'s `#[macro_use]`
    // predicate (direct attribute or `#[cfg_attr(.., macro_use)]`).
    let is_macro_use_mod =
        matches!(&item, Item::Mod(module) if has_macro_use_attr(&module.attrs).0);
    match item {
        Item::Use(item_use) => {
            let is_glob = item_use_has_glob(&item_use.tree);
            let non_test_attrs = collect_non_test_attrs(source, &item_use.attrs);
            let label = item_use_summary(source, &item_use);
            ParsedItem {
                label,
                kind: ItemKind::HeaderUse,
                raw_tokens,
                is_glob_use: is_glob,
                non_test_attrs,
                macro_rank: 0,
                top_index: 0,
                has_cfg_attr: item_has_cfg,
                cfg_provably_false: item_cfg_false,
                cfg_atoms: item_cfg_atoms,
                source_include,
                is_macro_use_mod,
            }
        }
        Item::Mod(item_mod) => {
            let name = item_mod.ident.to_string();
            let non_test_attrs = collect_non_test_attrs(source, &item_mod.attrs);
            let header_sig =
                mod_outer_header_signature(source, &item_mod.attrs, &item_mod.vis, &item_mod.ident);
            if let Some((_, content)) = item_mod.content {
                let mut body_tokens = Vec::new();
                for sub in &content {
                    // P1-6: an out-of-line `mod child;` is a child module
                    // declaration matched 1-to-1 against the extraction target
                    // (with resolved-candidate equality); it is not part of the
                    // inline body token stream. Every other item — including
                    // `use` declarations and nested inline modules — is
                    // preserved verbatim in `body_tokens`, so mutating an
                    // inline `use super::*;` can no longer slip through.
                    if let Item::Mod(sub_mod) = sub
                        && sub_mod.content.is_none()
                    {
                        continue;
                    }
                    body_tokens.extend(normalize_item_tokens(source, sub));
                }
                let (child_mods, nested_inlines) = classify_inline_children(source, &content);
                let inner_attrs = mod_inner_attr_signature(source, &item_mod.attrs);
                let inline_path = extract_path_attr(&item_mod.attrs);
                ParsedItem {
                    label: format!("mod {name}"),
                    kind: ItemKind::InlineMod {
                        name,
                        body_tokens,
                        outer_header: header_sig,
                        inner_attrs,
                        child_mods,
                        path_attr: inline_path,
                        nested_inlines,
                    },
                    raw_tokens,
                    is_glob_use: false,
                    non_test_attrs,
                    macro_rank: 0,
                    top_index: 0,
                    has_cfg_attr: item_has_cfg,
                    cfg_provably_false: item_cfg_false,
                    cfg_atoms: item_cfg_atoms,
                    source_include,
                    is_macro_use_mod,
                }
            } else {
                let path_attr = extract_path_attr(&item_mod.attrs);
                ParsedItem {
                    label: format!("mod {name};"),
                    kind: ItemKind::HeaderModDecl {
                        name,
                        path_attr,
                        header_sig,
                    },
                    raw_tokens,
                    is_glob_use: false,
                    non_test_attrs,
                    macro_rank: 0,
                    top_index: 0,
                    has_cfg_attr: item_has_cfg,
                    cfg_provably_false: item_cfg_false,
                    cfg_atoms: item_cfg_atoms,
                    source_include,
                    is_macro_use_mod,
                }
            }
        }
        other => {
            let label = item_label(&other);
            let vis = item_visibility_kind(&other);
            let stripped = strip_visibility_tokens(&raw_tokens);
            ParsedItem {
                label,
                kind: ItemKind::MovedBody {
                    tokens: raw_tokens.clone(),
                    visibility_stripped: stripped,
                    vis,
                    is_macro_rules,
                },
                raw_tokens,
                is_glob_use: false,
                non_test_attrs: Vec::new(),
                macro_rank: 0,
                top_index: 0,
                has_cfg_attr: item_has_cfg,
                cfg_provably_false: item_cfg_false,
                cfg_atoms: item_cfg_atoms,
                source_include,
                is_macro_use_mod,
            }
        }
    }
}

/// Borrow the attribute list of any top-level item variant that carries one.
fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(i) => &i.attrs,
        Item::Enum(i) => &i.attrs,
        Item::Fn(i) => &i.attrs,
        Item::Impl(i) => &i.attrs,
        Item::Macro(i) => &i.attrs,
        Item::Mod(i) => &i.attrs,
        Item::Static(i) => &i.attrs,
        Item::Struct(i) => &i.attrs,
        Item::Trait(i) => &i.attrs,
        Item::Type(i) => &i.attrs,
        Item::Union(i) => &i.attrs,
        Item::Use(i) => &i.attrs,
        _ => &[],
    }
}

/// Extract the strict visibility class of a non-`mod` top-level item.
fn item_visibility_kind(item: &Item) -> VisibilityKind {
    let vis = match item {
        Item::Const(i) => &i.vis,
        Item::Enum(i) => &i.vis,
        Item::Fn(i) => &i.vis,
        Item::Static(i) => &i.vis,
        Item::Struct(i) => &i.vis,
        Item::Trait(i) => &i.vis,
        Item::Type(i) => &i.vis,
        Item::Union(i) => &i.vis,
        _ => return VisibilityKind::Private,
    };
    VisibilityKind::from_syn(vis)
}

/// Module identity carried by a boundary sequence entry for pairing base
/// inline modules with head out-of-line `mod name;` declarations.
struct BoundaryModInfo {
    /// Module name.
    name: String,
    /// Canonical outer header signature (non-doc attrs + visibility + mod name).
    header_sig: Vec<String>,
    /// True for an out-of-line `mod name;` declaration, false for an inline
    /// `mod name { ... }` block.
    is_out_of_line: bool,
}

/// Kind of a top-level macro-scoping boundary slot (Codex High R14 P1-3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundaryKind {
    /// A top-level `macro_rules! name { ... }` definition.
    MacroRules,
    /// A top-level `#[macro_use] mod name { ... }` inline module whose rules
    /// are (partially) published into the enclosing scope.
    MacroUseInlineMod,
    /// A top-level `#[macro_use] mod name;` out-of-line declaration; the
    /// contents of the child file are opaque to the root-source checker.
    MacroUseOutOfLineMod,
    /// A plain (non-`#[macro_use]`) module declaration/block.
    PlainMod,
    /// Any other top-level item.
    Other,
}

impl BoundaryKind {
    fn is_macro_boundary(self) -> bool {
        matches!(
            self,
            BoundaryKind::MacroRules
                | BoundaryKind::MacroUseInlineMod
                | BoundaryKind::MacroUseOutOfLineMod
        )
    }

    fn is_macro_use(self) -> bool {
        matches!(
            self,
            BoundaryKind::MacroUseInlineMod | BoundaryKind::MacroUseOutOfLineMod
        )
    }
}

/// One macro name published by a `#[macro_use]` inline module, together with
/// whether the publication is unconditional and provably live.
#[derive(Debug, Clone)]
struct PublishedMacro {
    /// Normalized macro name (raw `r#` prefix stripped).
    name: String,
    /// True iff the module, every intermediate `#[macro_use]` module and the
    /// rule itself carry no configuration gate and are not provably dead.
    definite: bool,
}

/// One top-level item's position relative to macro-scoping boundaries.
struct BoundaryEntry {
    /// Normalized item token vector (identity for shared-item matching).
    tokens: Vec<String>,
    /// Human-readable item label.
    label: String,
    /// Number of macro-boundary slots preceding this item.
    rank: usize,
    /// Boundary classification (Codex High R14 P1-3).
    kind: BoundaryKind,
    /// Rule name for a `macro_rules! name { ... }` entry (normalized; Codex
    /// High R11 Finding 2 invocation-identity resolution); `None` otherwise.
    macro_name: Option<String>,
    /// Module pairing info when this entry is a `mod` item.
    mod_info: Option<BoundaryModInfo>,
    /// Macro names provided by this boundary (one entry for `macro_rules!`;
    /// recursively collected names for inline `#[macro_use]` modules).
    published: Vec<PublishedMacro>,
    /// The item carries a provably-false configuration gate
    /// (`#[cfg(any())]` etc.): it is absent from the compiled source and is
    /// skipped by provider walks.
    cfg_dead: bool,
    /// The item carries any configuration-introducing attribute (conditional
    /// but not provably dead).
    conditional: bool,
    /// An inline `#[macro_use]` module contains a non-dead out-of-line
    /// `#[macro_use] mod child;` (or an out-of-line macro-use grandchild),
    /// so its published name set is not fully known.
    has_opaque_child: bool,
}

impl BoundaryEntry {
    /// True for slots that participate in macro textual scoping.
    fn is_macro_boundary_slot(&self) -> bool {
        self.kind.is_macro_boundary()
    }

    /// True when the entry is an opaque macro provider: an out-of-line
    /// `#[macro_use] mod;` or an inline macro-use module with an out-of-line
    /// macro-use child whose rules cannot be enumerated from the root source.
    fn is_opaque_macro_provider(&self) -> bool {
        match self.kind {
            BoundaryKind::MacroUseOutOfLineMod => !self.cfg_dead,
            BoundaryKind::MacroUseInlineMod => !self.cfg_dead && self.has_opaque_child,
            _ => false,
        }
    }

    /// Whether this entry provides macro `name` at the enclosing textual
    /// scope. Returns `Some(definite)` for a known matching provider
    /// (`definite == false` for a conditional publication), or `None` when the
    /// entry does not provide the name / is an opaque provider that may.
    fn provides_name(&self, name: &str) -> Option<bool> {
        if self.cfg_dead {
            return None;
        }
        match self.kind {
            BoundaryKind::MacroRules => {
                (self.macro_name.as_deref() == Some(name)).then_some(!self.conditional)
            }
            BoundaryKind::MacroUseInlineMod => {
                if let Some(pm) = self.published.iter().find(|pm| pm.name == name) {
                    return Some(pm.definite);
                }
                // A known inline module with an opaque out-of-line macro-use
                // child may also publish `name` from that child file.
                self.has_opaque_child.then_some(false)
            }
            BoundaryKind::MacroUseOutOfLineMod => {
                // Codex High R15 F2: a faithful inline -> out-of-line
                // extraction pairs a base `MacroUseInlineMod` with this head
                // declaration and copies the verified inline publication set
                // (and opaque-child flag) onto the head entry. Honor those
                // known publications so the backward provider walk stops at
                // the extracted module with the exact provider set instead of
                // walking past it to an older same-name top-level rule. A
                // genuine opaque OOL `#[macro_use] mod;` with no modeled body
                // and no copied publications keeps the conservative
                // `Some(false)` possible-provider answer.
                if let Some(pm) = self.published.iter().find(|pm| pm.name == name) {
                    return Some(pm.definite);
                }
                Some(false)
            }
            _ => None,
        }
    }
}

/// Strip a leading raw-identifier prefix (`r#path` -> `path`).
fn strip_raw_ident(raw: &str) -> &str {
    raw.strip_prefix("r#").unwrap_or(raw)
}

/// Normalized spelling of an identifier for attribute-name matching.
fn ident_normalized(ident: &syn::Ident) -> String {
    strip_raw_ident(&ident.to_string()).to_string()
}

/// Whether `path` is an unqualified single-segment identifier named `name`,
/// ignoring any `r#` raw-identifier prefix (SC-6).
fn path_is_named(path: &syn::Path, name: &str) -> bool {
    path.leading_colon.is_none()
        && path.segments.len() == 1
        && path
            .segments
            .first()
            .is_some_and(|segment| ident_normalized(&segment.ident) == name)
}

/// Whether an attribute path is the unqualified identifier `name`.
fn attr_path_is(attr: &Attribute, name: &str) -> bool {
    path_is_named(attr.path(), name)
}

/// Whether the last segment of `path` is named `name` (raw-aware).
fn meta_path_last_is(path: &syn::Path, name: &str) -> bool {
    path.segments
        .last()
        .is_some_and(|segment| ident_normalized(&segment.ident) == name)
}

/// Strip the raw-identifier prefix from a macro name spelling. `r#stringify!`
/// refers to the same `macro_rules! stringify` binding as `stringify!`
/// (Codex High R14 P1-2).
fn normalize_macro_ident(name: &str) -> &str {
    strip_raw_ident(name)
}

/// Normalize a `proc_macro2::Ident` macro/rule name (the `Display` spelling of
/// a raw identifier retains the `r#` prefix on both the token and syn paths).
fn macro_ident_name(ident: &proc_macro2::Ident) -> String {
    normalize_macro_ident(&ident.to_string()).to_string()
}

/// Recognize `#[macro_use]` directly and through `#[cfg_attr(pred, macro_use)]`
/// payloads (recursively through nested cfg_attr chains). Returns
/// `(present, conditional)`; `conditional` is true when the macro_use is
/// reached through a configuration attribute or the item itself carries a
/// direct `#[cfg(...)]` gate (Codex High R14 P1-3).
fn has_macro_use_attr(attrs: &[Attribute]) -> (bool, bool) {
    let mut present = false;
    let mut conditional = false;
    for attr in attrs {
        if attr_path_is(attr, "macro_use") {
            present = true;
        } else if attr_path_is(attr, "cfg_attr") {
            if meta_contains_macro_use(&attr.meta) {
                present = true;
                conditional = true;
            }
        } else if attr_path_is(attr, "cfg") {
            conditional = true;
        }
    }
    (present, conditional)
}

/// Recursive meta walk looking for a `macro_use` attribute inside a
/// `cfg_attr` payload chain.
fn meta_contains_macro_use(meta: &Meta) -> bool {
    match meta {
        Meta::Path(path) => path_is_named(path, "macro_use"),
        Meta::List(list) => {
            if path_is_named(&list.path, "macro_use") {
                return true;
            }
            if path_is_named(&list.path, "cfg_attr") {
                match crate::lints::parse_meta_entries(&list.tokens) {
                    Ok(entries) => entries.iter().skip(1).any(meta_contains_macro_use),
                    // Malformed meta: fall back to the raw spelling so a
                    // `macro_use` payload is never silently missed.
                    Err(_) => list.tokens.to_string().contains("macro_use"),
                }
            } else {
                false
            }
        }
        Meta::NameValue(_) => false,
    }
}

/// Recursively collect the macro names published by an inline
/// `#[macro_use] mod` body.
///
/// `chain_definite` is the definiteness of the enclosing module/macro_use
/// chain (all gates unconditional and non-dead). Direct `macro_rules!` items
/// and rules inside nested unconditional `#[macro_use]` inline modules are
/// collected; rules inside plain nested modules are private and not published.
/// `has_opaque_child` is set when a non-dead out-of-line `#[macro_use] mod
/// child;` is encountered at any depth.
fn collect_macro_use_published(
    module: &syn::ItemMod,
    chain_definite: bool,
) -> (Vec<PublishedMacro>, bool) {
    let mut by_name: BTreeMap<String, bool> = BTreeMap::new();
    let mut opaque_child = false;
    let Some((_, items)) = &module.content else {
        // An out-of-line module declaration is opaque to the root source.
        return (Vec::new(), true);
    };
    for item in items {
        match item {
            Item::Macro(macro_item) if macro_item.ident.is_some() => {
                let name = macro_ident_name(macro_item.ident.as_ref().expect("guarded"));
                let definite = chain_definite
                    && !has_any_cfg_attr(&macro_item.attrs)
                    && !cfg_is_provably_false(&macro_item.attrs);
                by_name
                    .entry(name)
                    .and_modify(|d| *d |= definite)
                    .or_insert(definite);
            }
            Item::Mod(child) => {
                let (mu_present, mu_conditional) = has_macro_use_attr(&child.attrs);
                let child_dead = cfg_is_provably_false(&child.attrs);
                if child.content.is_none() {
                    if mu_present && !child_dead {
                        opaque_child = true;
                    }
                } else if mu_present {
                    let child_chain = chain_definite
                        && !mu_conditional
                        && !has_any_cfg_attr(&child.attrs)
                        && !child_dead;
                    let (mut child_published, child_opaque) =
                        collect_macro_use_published(child, child_chain);
                    for pm in child_published.drain(..) {
                        by_name
                            .entry(pm.name)
                            .and_modify(|d| *d |= pm.definite)
                            .or_insert(pm.definite);
                    }
                    if child_opaque {
                        opaque_child = true;
                    }
                }
            }
            _ => {}
        }
    }
    let published = by_name
        .into_iter()
        .map(|(name, definite)| PublishedMacro { name, definite })
        .collect();
    (published, opaque_child)
}

/// Build one [`BoundaryEntry`] for a top-level item at the given pre-item
/// boundary rank.
fn boundary_entry_for_item(source: &str, item: &Item, rank: usize) -> BoundaryEntry {
    let tokens = normalize_item_tokens(source, item);
    let label = item_label(item);
    match item {
        Item::Macro(macro_item) if macro_item.ident.is_some() => {
            let name = macro_ident_name(macro_item.ident.as_ref().expect("guarded"));
            let dead = cfg_is_provably_false(&macro_item.attrs);
            let conditional = has_any_cfg_attr(&macro_item.attrs);
            BoundaryEntry {
                tokens,
                label,
                rank,
                kind: BoundaryKind::MacroRules,
                macro_name: Some(name.clone()),
                mod_info: None,
                published: vec![PublishedMacro {
                    name,
                    definite: !conditional && !dead,
                }],
                cfg_dead: dead,
                conditional,
                has_opaque_child: false,
            }
        }
        Item::Mod(module) => {
            let mod_info = Some(BoundaryModInfo {
                name: module.ident.to_string(),
                header_sig: mod_outer_header_signature(
                    source,
                    &module.attrs,
                    &module.vis,
                    &module.ident,
                ),
                is_out_of_line: module.content.is_none(),
            });
            let (mu_present, mu_conditional) = has_macro_use_attr(&module.attrs);
            if !mu_present {
                return BoundaryEntry {
                    tokens,
                    label,
                    rank,
                    kind: BoundaryKind::PlainMod,
                    macro_name: None,
                    mod_info,
                    published: Vec::new(),
                    cfg_dead: false,
                    conditional: false,
                    has_opaque_child: false,
                };
            }
            let dead = cfg_is_provably_false(&module.attrs);
            let conditional = mu_conditional || has_any_cfg_attr(&module.attrs);
            let (published, has_opaque_child) =
                collect_macro_use_published(module, !conditional && !dead);
            let kind = if module.content.is_none() {
                BoundaryKind::MacroUseOutOfLineMod
            } else {
                BoundaryKind::MacroUseInlineMod
            };
            BoundaryEntry {
                tokens,
                label,
                rank,
                kind,
                macro_name: None,
                mod_info,
                published,
                cfg_dead: dead,
                conditional,
                has_opaque_child,
            }
        }
        _ => BoundaryEntry {
            tokens,
            label,
            rank,
            kind: BoundaryKind::Other,
            macro_name: None,
            mod_info: None,
            published: Vec::new(),
            cfg_dead: false,
            conditional: false,
            has_opaque_child: false,
        },
    }
}

/// Build the boundary-rank sequence for a parsed source's top-level items.
fn macro_boundary_sequence(source: &str, items: &[Item]) -> Vec<BoundaryEntry> {
    let mut boundary_count = 0usize;
    let mut sequence = Vec::with_capacity(items.len());
    for item in items {
        let rank = boundary_count;
        let entry = boundary_entry_for_item(source, item, rank);
        if entry.is_macro_boundary_slot() {
            boundary_count += 1;
        }
        sequence.push(entry);
    }
    sequence
}

/// Phase 2 of the P1-7/P1-9 boundary check: base inline `mod foo { ... }`
/// blocks paired with head out-of-line `mod foo;` declarations by exact name
/// and outer header signature, strict 1-to-1. This pairing is independent of
/// the duplicate-macro retention subset (an inline module is either extracted
/// or not), so it stays an early veto in
/// [`verify_pure_move_with_context`].
fn macro_boundary_inline_mod_violations(
    base_source: &str,
    head_source: &str,
) -> Vec<MoveViolation> {
    let Ok(base_file) = parse_rust_source_guarded(base_source) else {
        return Vec::new();
    };
    let Ok(head_file) = parse_rust_source_guarded(head_source) else {
        return Vec::new();
    };
    let base_sequence = macro_boundary_sequence(base_source, &base_file.items);
    let head_sequence = macro_boundary_sequence(head_source, &head_file.items);
    let mut violations = Vec::new();

    let mut used_head_mod = vec![false; head_sequence.len()];
    for base_entry in base_sequence.iter().filter(|entry| {
        entry
            .mod_info
            .as_ref()
            .is_some_and(|info| !info.is_out_of_line)
    }) {
        let Some(base_mod) = &base_entry.mod_info else {
            continue;
        };
        let Some(head_pos) = head_sequence
            .iter()
            .enumerate()
            .find_map(|(idx, head_entry)| {
                let head_mod = head_entry.mod_info.as_ref()?;
                if used_head_mod[idx] || !head_mod.is_out_of_line {
                    return None;
                }
                (head_mod.name == base_mod.name && head_mod.header_sig == base_mod.header_sig)
                    .then_some(idx)
            })
        else {
            continue;
        };
        used_head_mod[head_pos] = true;
        let head_rank = head_sequence[head_pos].rank;
        if head_rank != base_entry.rank {
            violations.push(MoveViolation {
                location: "head".to_string(),
                message: format!(
                    "inline module `{}` crossed a `macro_rules!` boundary (base rank {}, head rank {}); \
                     moving an extracted module across a macro definition changes textual macro scoping",
                    base_mod.name, base_entry.rank, head_rank
                ),
            });
        }
    }
    violations
}

/// Collect the names of ordinary macro invocations (`name!()` / `name!{}` /
/// `name![]`) anywhere inside one top-level item. `macro_rules!` definitions
/// are modeled as lexical shadow frames and their arm RHS transcribers are
/// scanned for indirect invocations (Codex High R14 P1-4a).
///
/// Resolution modeling (Codex High R11 F3; R12 Findings 1+2; R14 P1-2/P2-1):
/// - Only UNQUALIFIED single-segment paths are collected. `other::m!()`,
///   `crate::m!()` and leading-colon `::m!()` do not textually refer to a
///   bare top-level `macro_rules! m` in the enclosing module.
/// - Raw identifiers (`r#stringify!`) normalize to their underlying name; the
///   keyword denylist is applied to the RAW spelling so `if !(cond)` is
///   skipped while the genuine raw-keyword macro `r#if!()` records `if`.
/// - A lexical stack of `macro_rules!` name frames models textual shadowing.
/// - A `macro_rules!` / `#[macro_use] mod` carrying ANY configuration gate
///   does NOT create a definite shadow; provably-dead rules are skipped.
/// - Macro argument token streams are parsed with four strategies (comma
///   expression list, statement block, file item list, flat token fallback)
///   so block-local `macro_rules!` shadows inside macro arguments are modeled
///   (Codex High R14 P2-1); nested calls such as `assert_eq!(m!(), 1)` and
///   `outer!(inner!(m!()))` are reached.
struct MacroInvocationNameCollector {
    names: Vec<String>,
    scopes: Vec<BTreeSet<String>>,
}

/// Rust control-flow keywords whose token pattern `Ident ! Group` is unary
/// negation / syntax rather than a macro invocation (`if !(cond)`,
/// `return !(x)`, ...). These must never be collected as macro names.
const MACRO_TOKEN_SYNTAX_KEYWORDS: &[&str] = &[
    "macro_rules",
    "if",
    "while",
    "match",
    "return",
    "break",
    "in",
    "yield",
    "else",
];

/// Maximum recursion depth for the flat token-tree fallback walk.
const MACRO_ARG_SCAN_MAX_DEPTH: u32 = 64;

impl MacroInvocationNameCollector {
    fn new() -> Self {
        Self {
            names: Vec::new(),
            scopes: vec![BTreeSet::new()],
        }
    }

    fn name_is_shadowed(&self, name: &str) -> bool {
        self.scopes.iter().any(|frame| frame.contains(name))
    }

    /// Record one invocation whose head spelling is the raw `Ident` display
    /// (possibly carrying an `r#` prefix). Keyword filtering uses the raw
    /// spelling first; a raw-keyword genuine macro (`r#if!`) bypasses the
    /// keyword denylist after normalization (Codex High R14 P1-2).
    fn record_invocation_raw(&mut self, raw_name: &str) {
        let is_raw_ident = raw_name.starts_with("r#");
        let normalized = normalize_macro_ident(raw_name);
        if !is_raw_ident && MACRO_TOKEN_SYNTAX_KEYWORDS.contains(&normalized) {
            return;
        }
        if self.name_is_shadowed(normalized) {
            return;
        }
        if !self.names.iter().any(|existing| existing == normalized) {
            self.names.push(normalized.to_string());
        }
    }

    /// Parse-and-visit one opaque macro argument token stream using the
    /// prescribed four strategies (Codex High R14 P2-1).
    fn collect_macro_arg_invocations(&mut self, stream: TokenStream, depth: u32) {
        if depth > MACRO_ARG_SCAN_MAX_DEPTH {
            return;
        }
        // Strategy 1: comma-separated expressions (`assert_eq!(a, b)`,
        // `assert_eq!({ ... }, 2)`). syn 3 no longer implements `Parse` for
        // `Punctuated` directly; `parse_terminated` is the equivalent entry.
        let comma_exprs = syn::parse::Parser::parse2(
            |input: syn::parse::ParseStream| {
                syn::punctuated::Punctuated::<Expr, syn::token::Comma>::parse_terminated(input)
            },
            stream.clone(),
        );
        if let Ok(exprs) = comma_exprs {
            for expr in &exprs {
                visit::visit_expr(self, expr);
            }
            return;
        }
        // Strategy 2: a statement sequence (block-within).
        if let Ok(stmts) = syn::parse::Parser::parse2(syn::Block::parse_within, stream.clone()) {
            self.scopes.push(BTreeSet::new());
            for stmt in &stmts {
                visit::visit_stmt(self, stmt);
            }
            self.scopes.pop();
            return;
        }
        // Strategy 3: a full item sequence (file).
        if let Ok(file) = syn::parse2::<syn::File>(stream.clone()) {
            self.scopes.push(BTreeSet::new());
            for item in &file.items {
                visit::visit_item(self, item);
            }
            self.scopes.pop();
            return;
        }
        // Strategy 4: flat token-tree fallback with block-aware brace groups.
        self.collect_token_stream_flat(stream, depth);
    }

    /// Flat recursive token walk for streams that are not valid Rust AST
    /// (macro templates with metavariables, `$x!()` calls, ...).
    fn collect_token_stream_flat(&mut self, stream: TokenStream, depth: u32) {
        let trees: Vec<TokenTree> = stream.into_iter().collect();
        let mut i = 0usize;
        while i < trees.len() {
            if Self::is_macro_rules_template_header(&trees, i) {
                // Skip `macro_rules ! Ident Group` wholesale: the Group is
                // the rule template and must not be scanned as call sites.
                i += 4;
                continue;
            }
            if let Some(raw_name) = Self::macro_invocation_raw_name_at(&trees, i) {
                // A metavariable call `$x!()` has a `$` punct immediately
                // before the head ident and is not a real invocation.
                let is_metavar =
                    i >= 1 && matches!(&trees[i - 1], TokenTree::Punct(p) if p.as_char() == '$');
                // Qualification via an immediately preceding `::` pair
                // (`other::m!()`, `crate::m!()`, `::m!()`).
                let qualified = i >= 2
                    && matches!(&trees[i - 2], TokenTree::Punct(p) if p.as_char() == ':' && p.spacing() == proc_macro2::Spacing::Joint)
                    && matches!(&trees[i - 1], TokenTree::Punct(p) if p.as_char() == ':' && p.spacing() == proc_macro2::Spacing::Alone);
                if !is_metavar && !qualified {
                    self.record_invocation_raw(&raw_name);
                }
            }
            if let TokenTree::Group(group) = &trees[i] {
                match group.delimiter() {
                    Delimiter::Brace => {
                        // Model a brace group as a block so block-local
                        // `macro_rules!` shadows are registered (P2-1).
                        let block_stream = TokenStream::from(TokenTree::Group(group.clone()));
                        if let Ok(block) = syn::parse2::<syn::Block>(block_stream) {
                            self.visit_block(&block);
                        } else {
                            self.collect_macro_arg_invocations(group.stream(), depth + 1);
                        }
                    }
                    Delimiter::Parenthesis | Delimiter::Bracket => {
                        self.collect_macro_arg_invocations(group.stream(), depth + 1);
                    }
                    Delimiter::None => {}
                }
            }
            i += 1;
        }
    }

    /// True when `trees[i..i+4]` is the header of a nested
    /// `macro_rules! name { ... }` template.
    fn is_macro_rules_template_header(trees: &[TokenTree], i: usize) -> bool {
        let Some(TokenTree::Ident(kw)) = trees.get(i) else {
            return false;
        };
        if kw != "macro_rules" {
            return false;
        }
        let Some(TokenTree::Punct(bang)) = trees.get(i + 1) else {
            return false;
        };
        if bang.as_char() != '!' || bang.spacing() != proc_macro2::Spacing::Alone {
            return false;
        }
        matches!(trees.get(i + 2), Some(TokenTree::Ident(_)))
            && matches!(trees.get(i + 3), Some(TokenTree::Group(_)))
    }

    /// Return the raw head spelling when `trees[i]` starts an
    /// `Ident ! Alone Group` macro invocation at this stream level.
    fn macro_invocation_raw_name_at(trees: &[TokenTree], i: usize) -> Option<String> {
        let TokenTree::Ident(ident) = trees.get(i)? else {
            return None;
        };
        let TokenTree::Punct(bang) = trees.get(i + 1)? else {
            return None;
        };
        if bang.as_char() != '!' || bang.spacing() != proc_macro2::Spacing::Alone {
            return None;
        }
        matches!(trees.get(i + 2), Some(TokenTree::Group(_))).then(|| ident.to_string())
    }
}

impl<'ast> Visit<'ast> for MacroInvocationNameCollector {
    fn visit_block(&mut self, block: &'ast syn::Block) {
        // Function bodies and other brace blocks are lexical scopes for
        // block-local `macro_rules!` definitions.
        self.scopes.push(BTreeSet::new());
        visit::visit_block(self, block);
        self.scopes.pop();
    }

    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        // `#[macro_use] mod m { macro_rules! x { ... } }` publishes the
        // rules into the enclosing scope: definitions land in the current
        // top frame instead of a private module frame. A cfg gate on the
        // module (direct `#[cfg(...)]`, a cfg-introducing `#[cfg_attr(...)]`,
        // or a `#[cfg_attr(pred, macro_use)]` wrapper) makes the publication
        // conditional/opaque: use a private frame that is popped after the
        // body so the module's rules cannot definitively shadow the enclosing
        // call site (Codex High R12 Finding 1; R14 P1-3).
        let (macro_use_present, macro_use_conditional) = has_macro_use_attr(&node.attrs);
        let dead = cfg_is_provably_false(&node.attrs);
        let publish_definite =
            macro_use_present && !macro_use_conditional && !has_any_cfg_attr(&node.attrs) && !dead;
        if publish_definite {
            visit::visit_item_mod(self, node);
        } else {
            self.scopes.push(BTreeSet::new());
            visit::visit_item_mod(self, node);
            self.scopes.pop();
        }
    }

    fn visit_item_macro(&mut self, item_mac: &'ast syn::ItemMacro) {
        // A `macro_rules! name { ... }` item DEFINES a rule in the active
        // lexical frame. Its arm RHS transcribers are scanned for indirect
        // invocations (Codex High R14 P1-4a); the LHS matchers are templates.
        if !path_is_named(&item_mac.mac.path, "macro_rules") {
            visit::visit_item_macro(self, item_mac);
            return;
        }
        // A provably-dead definition is absent from the compiled source: no
        // shadow and no RHS calls.
        if cfg_is_provably_false(&item_mac.attrs) {
            return;
        }
        let gated = has_any_cfg_attr(&item_mac.attrs);
        let own_name = item_mac.ident.as_ref().map(macro_ident_name);
        // An ungated rule inserts its normalized name into the active frame
        // (persists for later sibling calls in this scope). A conditional
        // rule shadows only while its own RHS is scanned (self-recursion).
        let mut inserted_for_rhs_only = false;
        if let (Some(name), Some(frame)) = (own_name.as_ref(), self.scopes.last_mut()) {
            if gated {
                // Codex High R15 F7 (P2): only treat the insert as RHS-only
                // when THIS gated rule actually introduced the name. A
                // conditional duplicate of an earlier definite same-name rule
                // returns `false` from `BTreeSet::insert`; unconditionally
                // marking it RHS-only made the post-RHS `frame.remove` erase
                // the earlier definite binding, so the trailing sibling call
                // was collected as an unresolved invocation.
                inserted_for_rhs_only = frame.insert(name.clone());
            } else {
                frame.insert(name.clone());
            }
        }
        for rhs in macro_rules_rhs_streams(item_mac.mac.tokens.clone()) {
            self.collect_macro_arg_invocations(rhs, 0);
        }
        if inserted_for_rhs_only
            && let (Some(name), Some(frame)) = (own_name.as_ref(), self.scopes.last_mut())
        {
            frame.remove(name);
        }
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let unqualified = mac.path.leading_colon.is_none() && mac.path.segments.len() == 1;
        if unqualified {
            let raw_name = mac.path.segments[0].ident.to_string();
            self.record_invocation_raw(&raw_name);
        }
        // Codex High R12 Finding 2 / R14 P2-1: syn does not visit macro
        // token streams, so parse/scan the arguments for nested invocations
        // before delegating (the default visitor only walks the path).
        self.collect_macro_arg_invocations(mac.tokens.clone(), 0);
        visit::visit_macro(self, mac);
    }
}

fn macro_invocation_names(item: &Item) -> Vec<String> {
    let mut collector = MacroInvocationNameCollector::new();
    collector.visit_item(item);
    collector.names
}

/// Extract every arm RHS transcriber token stream from a `macro_rules!`
/// body: each top-level Group immediately following the `=>` arrow
/// (`Punct('=', Joint)` + `Punct('>', Alone)`). LHS matcher groups are never
/// returned, so metavariable patterns are not scanned as call sites.
fn macro_rules_rhs_streams(body: TokenStream) -> Vec<TokenStream> {
    let trees: Vec<TokenTree> = body.into_iter().collect();
    let mut rhs_streams = Vec::new();
    let mut i = 0usize;
    while i + 2 < trees.len() {
        let is_arrow = matches!(&trees[i], TokenTree::Punct(p) if p.as_char() == '=' && p.spacing() == proc_macro2::Spacing::Joint)
            && matches!(&trees[i + 1], TokenTree::Punct(p) if p.as_char() == '>' && p.spacing() == proc_macro2::Spacing::Alone);
        if is_arrow {
            if let TokenTree::Group(group) = &trees[i + 2] {
                rhs_streams.push(group.stream());
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    rhs_streams
}

/// Collect the invocation names inside a retained top-level `macro_rules!`
/// rule's arm RHS transcribers, with the rule's own normalized name placed in
/// the shadow frame so direct self-recursion (`wrap!($x)` in `wrap`'s RHS)
/// is not reported as an external binding (Codex High R14 P1-4a).
fn macro_rules_rhs_invocation_names(rule: &syn::ItemMacro, own_name: &str) -> Vec<String> {
    let mut collector = MacroInvocationNameCollector::new();
    if let Some(frame) = collector.scopes.last_mut() {
        frame.insert(normalize_macro_ident(own_name).to_string());
    }
    for rhs in macro_rules_rhs_streams(rule.mac.tokens.clone()) {
        collector.collect_macro_arg_invocations(rhs, 0);
    }
    collector.names
}

/// All preceding providers of macro `name` before sequence position
/// `before_pos`, in ascending source order, plus whether the walk reached an
/// unconditional definite provider that stops the backward resolution
/// (Codex High R14 P1-1).
struct PrecedingBindings {
    /// Base/head sequence positions of every matching provider encountered
    /// (conditional non-dead providers and opaque macro-use modules are
    /// included; the nearest unconditional definite provider is included and
    /// stops the walk).
    providers: Vec<usize>,
    /// True when an unconditional, provably-live definite provider was found.
    has_unconditional: bool,
}

/// Walk backward from `before_pos` collecting every possible textual provider
/// of `name`. Provably-dead entries are skipped; conditional non-dead
/// `macro_rules!` and opaque/conditional `#[macro_use]` modules are recorded
/// and the walk continues to earlier providers; only an unconditional
/// definite provider stops it.
fn possible_preceding_macro_bindings(
    sequence: &[BoundaryEntry],
    before_pos: usize,
    name: &str,
) -> PrecedingBindings {
    let mut providers_desc = Vec::new();
    let mut has_unconditional = false;
    for pos in (0..before_pos).rev() {
        let entry = &sequence[pos];
        if entry.cfg_dead {
            continue;
        }
        let Some(definite) = entry.provides_name(name) else {
            continue;
        };
        providers_desc.push(pos);
        if definite {
            has_unconditional = true;
            break;
        }
    }
    providers_desc.reverse();
    PrecedingBindings {
        providers: providers_desc,
        has_unconditional,
    }
}

/// True when a kept item is an opaque macro consumer whose unchanged contents
/// may depend on macros provided earlier in the root source (Codex High R14
/// P1-4b; R15 F4 closes the `include!` gap for inline modules): a non-dead
/// out-of-line `mod;`, an inline module recursively containing a non-dead
/// out-of-line child module at any depth, OR ANY item (including an
/// `Item::Mod` block such as `mod kept { include!("payload.inc"); }`) whose
/// collected invocations include `include!`.
fn item_has_opaque_macro_consumer(item: &Item) -> bool {
    // Codex High R15 F4: the include! check must run for every item variant,
    // including inline `Item::Mod` blocks — the old match only consulted
    // `macro_invocation_names` in the `other` arm, so
    // `mod kept { include!(...); }` escaped the opaque-consumer sweep.
    let includes = macro_invocation_names(item)
        .iter()
        .any(|name| name == "include");
    let out_of_line_child = match item {
        Item::Mod(module) => {
            if module.content.is_none() {
                !cfg_is_provably_false(&module.attrs)
            } else {
                mod_contains_nondead_out_of_line_child(module)
            }
        }
        _ => false,
    };
    includes || out_of_line_child
}

/// Recursive check for any non-dead out-of-line `mod child;` inside an inline
/// module tree (any depth).
fn mod_contains_nondead_out_of_line_child(module: &syn::ItemMod) -> bool {
    let Some((_, items)) = &module.content else {
        return false;
    };
    items.iter().any(|item| match item {
        Item::Mod(child) => {
            if child.content.is_none() {
                !cfg_is_provably_false(&child.attrs)
            } else {
                mod_contains_nondead_out_of_line_child(child)
            }
        }
        _ => false,
    })
}

/// Adjudicate one collected invocation name at a paired kept context using the
/// P1-1 provider-set survival/equality rule. Returns the violations for this
/// single name/context. `wildcard` marks the conservative opaque-consumer pass
/// (message lead differs).
#[allow(clippy::too_many_arguments)]
fn adjudicate_macro_name_at(
    base_sequence: &[BoundaryEntry],
    head_sequence: &[BoundaryEntry],
    base_to_head_provider: &BTreeMap<usize, usize>,
    b_idx: usize,
    h_idx: usize,
    label: &str,
    name: &str,
    wildcard: bool,
) -> Vec<MoveViolation> {
    let lead = if wildcard {
        format!("opaque macro consumer `{label}` may indirectly use macro `{name}`")
    } else {
        format!("kept item `{label}` invokes macro `{name}`")
    };
    let base_bindings = possible_preceding_macro_bindings(base_sequence, b_idx, name);
    let head_bindings = possible_preceding_macro_bindings(head_sequence, h_idx, name);

    // Case 1: no preceding provider in base. A newly appearing head provider
    // is the R13 F3 new-shadow crossing, rejected in every retention mode.
    if base_bindings.providers.is_empty() {
        if !head_bindings.providers.is_empty() {
            return vec![MoveViolation {
                location: "head".to_string(),
                message: format!(
                    "{lead} which had no preceding top-level macro provider in base, but is \
                     newly shadowed at head provider position(s) {:?}; crossed a `macro_rules!` \
                     boundary during the move",
                    head_bindings.providers
                ),
            }];
        }
        return Vec::new();
    }

    // Rule 1: every base provider occurrence must survive retention and map to
    // a head provider slot under this assignment.
    let mut expected_head = Vec::with_capacity(base_bindings.providers.len());
    let mut unmapped = Vec::new();
    for b_pos in &base_bindings.providers {
        match base_to_head_provider.get(b_pos) {
            Some(h_pos) => expected_head.push(*h_pos),
            None => unmapped.push(*b_pos),
        }
    }
    if !unmapped.is_empty() {
        return vec![MoveViolation {
            location: "head".to_string(),
            message: format!(
                "{lead}; the base binding (macro_rules provider occurrence at top-level \
                 position(s) {unmapped:?}) is moved out of the retained head source under this \
                 retention assignment; the invocation would resolve to a different definition \
                 after the move"
            ),
        }];
    }

    // Rule 2: the verbatim head resolution must be exactly the mapped provider
    // set with the same unconditional/conditional structure.
    if head_bindings.providers.is_empty() {
        return vec![MoveViolation {
            location: "head".to_string(),
            message: format!(
                "{lead} but no preceding macro provider for `{name}` is visible at its head \
                 position; the retained definition identity does not match the base resolution"
            ),
        }];
    }
    // An inline `#[macro_use] mod` extracted to a paired out-of-line
    // `#[macro_use] mod;` is modeled opaque on the head side (the child file is
    // outside the root source), but the extraction pairing carries the verified
    // identical header/body identity, so inherit the base provider's
    // definiteness when comparing the stop-structure flag.
    let head_effective_unconditional = head_bindings.providers.iter().any(|h_pos| {
        if head_sequence[*h_pos].provides_name(name) == Some(true) {
            return true;
        }
        base_to_head_provider.iter().any(|(b_pos, mapped_h)| {
            *mapped_h == *h_pos && base_sequence[*b_pos].provides_name(name) == Some(true)
        })
    });
    if head_bindings.providers != expected_head
        || head_effective_unconditional != base_bindings.has_unconditional
    {
        return vec![MoveViolation {
            location: "head".to_string(),
            message: format!(
                "{lead} that resolves to base provider occurrence(s) {:?} (mapped to head \
                 position(s) {expected_head:?}) but the verbatim head resolution is provider(s) \
                 {:?} (unconditional structure base={}, head={}; retention identity mismatch \
                 across the macro boundary",
                base_bindings.providers,
                head_bindings.providers,
                base_bindings.has_unconditional,
                head_effective_unconditional
            ),
        }];
    }
    Vec::new()
}

/// Codex High R15 F3: build the RHS-dependency map keyed by
/// `(provider sequence position, published rule name)`. It covers every
/// non-dead top-level `macro_rules!` and every rule published inside a
/// top-level inline `#[macro_use]` module (recursing through nested
/// macro-use inline blocks, which share the top-level provider slot).
///
/// Why this exists: unqualified macro invocations inside a macro rule's RHS
/// resolve at the **call site** of the outer rule (`wrap!()`), not at the
/// outer rule's definition site. A dependency rule defined AFTER the outer
/// rule but BEFORE the kept call is therefore a call-site dependency and must
/// be adjudicated in the kept item's `(b_idx, h_idx)` context.
fn build_rhs_deps_by_provider(
    base_file: &syn::File,
    base_sequence: &[BoundaryEntry],
) -> BTreeMap<(usize, String), Vec<String>> {
    let mut map: BTreeMap<(usize, String), Vec<String>> = BTreeMap::new();
    for (b_idx, item) in base_file.items.iter().enumerate() {
        match item {
            Item::Macro(mac_item) if path_is_named(&mac_item.mac.path, "macro_rules") => {
                if cfg_is_provably_false(&mac_item.attrs) {
                    continue;
                }
                let Some(ident) = mac_item.ident.as_ref() else {
                    continue;
                };
                let rule_name = macro_ident_name(ident);
                let deps = macro_rules_rhs_invocation_names(mac_item, &rule_name);
                map.insert((b_idx, rule_name), deps);
            }
            Item::Mod(module) => {
                let is_macro_use_inline = base_sequence
                    .get(b_idx)
                    .is_some_and(|entry| entry.kind == BoundaryKind::MacroUseInlineMod);
                if is_macro_use_inline
                    && has_macro_use_attr(&module.attrs).0
                    && !cfg_is_provably_false(&module.attrs)
                {
                    collect_inline_macro_rhs_deps(module, &mut map, b_idx);
                }
            }
            _ => {}
        }
    }
    map
}

/// Recursively collect RHS dependency names for `macro_rules!` rules inside an
/// inline `#[macro_use]` module tree, keying every rule by the TOP-LEVEL
/// provider position `provider_pos` (the sequence slot of the root inline
/// module). Nested macro-use inline modules publish into the same slot.
fn collect_inline_macro_rhs_deps(
    module: &syn::ItemMod,
    map: &mut BTreeMap<(usize, String), Vec<String>>,
    provider_pos: usize,
) {
    let Some((_brace, items)) = &module.content else {
        return;
    };
    for item in items {
        match item {
            Item::Macro(mac_item) if path_is_named(&mac_item.mac.path, "macro_rules") => {
                if cfg_is_provably_false(&mac_item.attrs) {
                    continue;
                }
                let Some(ident) = mac_item.ident.as_ref() else {
                    continue;
                };
                let rule_name = macro_ident_name(ident);
                let deps = macro_rules_rhs_invocation_names(mac_item, &rule_name);
                map.entry((provider_pos, rule_name))
                    .and_modify(|existing| {
                        for dep in &deps {
                            if !existing.contains(dep) {
                                existing.push(dep.clone());
                            }
                        }
                    })
                    .or_insert(deps);
            }
            Item::Mod(child)
                if child.content.is_some()
                    && has_macro_use_attr(&child.attrs).0
                    && !cfg_is_provably_false(&child.attrs) =>
            {
                collect_inline_macro_rhs_deps(child, map, provider_pos);
            }
            _ => {}
        }
    }
}

/// Codex High R15 F3: adjudicate a kept call site's seed invocation names
/// together with the transitive macro-RHS dependency closure. Each popped
/// name is adjudicated at the kept `(b_idx, h_idx)` context via
/// [`adjudicate_macro_name_at`]; its providers' RHS dependency lists (from
/// [`build_rhs_deps_by_provider`]) are then expanded through a deduplicated
/// BFS (`VecDeque` worklist + `BTreeSet` visited) on both the base sequence
/// and the verbatim head sequence (head provider positions are reverse-mapped
/// to base positions through `base_to_head_provider`). This catches e.g.
/// `wrap!` -> RHS `stringify!` where `stringify` is defined after `wrap` and
/// moved out of the retained source.
#[allow(clippy::too_many_arguments)]
fn adjudicate_call_site_rhs_closure(
    base_sequence: &[BoundaryEntry],
    head_sequence: &[BoundaryEntry],
    base_to_head_provider: &BTreeMap<usize, usize>,
    rhs_deps_by_provider: &BTreeMap<(usize, String), Vec<String>>,
    b_idx: usize,
    h_idx: usize,
    label: &str,
    seeds: Vec<String>,
) -> Vec<MoveViolation> {
    let mut violations = Vec::new();
    let mut worklist: VecDeque<String> = seeds.into_iter().collect();
    let mut visited: BTreeSet<String> = BTreeSet::new();
    while let Some(name) = worklist.pop_front() {
        if !visited.insert(name.clone()) {
            continue;
        }
        violations.extend(adjudicate_macro_name_at(
            base_sequence,
            head_sequence,
            base_to_head_provider,
            b_idx,
            h_idx,
            label,
            &name,
            false,
        ));
        let push_deps = |provider_pos: usize,
                         rule_name: &str,
                         worklist: &mut VecDeque<String>,
                         visited: &BTreeSet<String>| {
            if let Some(deps) = rhs_deps_by_provider.get(&(provider_pos, rule_name.to_string())) {
                for dep in deps {
                    if !visited.contains(dep) && !worklist.iter().any(|queued| queued == dep) {
                        worklist.push_back(dep.clone());
                    }
                }
            }
        };
        // Expand through the base providers of this name at the call context.
        let base_providers =
            possible_preceding_macro_bindings(base_sequence, b_idx, &name).providers;
        for p in base_providers {
            push_deps(p, &name, &mut worklist, &visited);
        }
        // Expand through the verbatim head providers; map each head slot back
        // to its base provider to look up the base-source dependency graph.
        let head_providers =
            possible_preceding_macro_bindings(head_sequence, h_idx, &name).providers;
        for h_pos in head_providers {
            let Some((&b_pos, _)) = base_to_head_provider
                .iter()
                .find(|(_, mapped_h)| **mapped_h == h_pos)
            else {
                continue;
            };
            push_deps(b_pos, &name, &mut worklist, &visited);
        }
    }
    violations
}

/// Phase 1 of the P1-7/P1-9 boundary check, made RETENTION-AWARE inside the
/// match pipeline (Codex High R11 Finding 2) and extended with the R14
/// macro-use provider model, raw-ident normalization, indirect RHS calls and
/// the opaque-consumer wildcard check (Codex High R14 P1-1..P1-4).
///
/// `retention = None` runs the greedy first-fit mapping and reproduces the
/// historical raw rank comparison and violation wording exactly (the greedy
/// failure still carries the `macro_rules!` marker that triggers the subset
/// search). `Some(candidate)` evaluates one enumerated subset.
#[allow(clippy::too_many_lines)]
fn macro_boundary_kept_rank_violations(
    base_source: &str,
    head_source: &str,
    retention: Option<&MacroRetentionCandidate>,
) -> Vec<MoveViolation> {
    let Ok(base_file) = parse_rust_source_guarded(base_source) else {
        return Vec::new();
    };
    let Ok(head_file) = parse_rust_source_guarded(head_source) else {
        return Vec::new();
    };
    let base_sequence = macro_boundary_sequence(base_source, &base_file.items);
    // Codex High R15 F2: the head sequence is mutated below when a faithful
    // inline -> OOL `#[macro_use]` extraction pair is recognized, copying the
    // base inline module's verified publication set onto the head OOL entry.
    let mut head_sequence = macro_boundary_sequence(head_source, &head_file.items);
    if !base_sequence
        .iter()
        .any(BoundaryEntry::is_macro_boundary_slot)
        && !head_sequence
            .iter()
            .any(BoundaryEntry::is_macro_boundary_slot)
    {
        return Vec::new();
    }

    // Strict 1-to-1 token pairing with a consumed-slot bitmap, identical to
    // the historical Phase-1 loop. For non-macro kept items with unique token
    // vectors this is the exact head counterpart; for ambiguous macro groups
    // the candidate identity map below overrides the first-fit assignment.
    let mut used_head = vec![false; head_sequence.len()];
    let mut pair: Vec<Option<usize>> = vec![None; base_sequence.len()];
    for (b_idx, base_entry) in base_sequence.iter().enumerate() {
        let Some(head_pos) = head_sequence
            .iter()
            .enumerate()
            .find_map(|(idx, head_entry)| {
                (!used_head[idx] && head_entry.tokens == base_entry.tokens).then_some(idx)
            })
        else {
            continue;
        };
        used_head[head_pos] = true;
        pair[b_idx] = Some(head_pos);
    }

    // Retention status of every base macro_rules occurrence under this
    // evaluation.
    let mut base_macro_retained: BTreeMap<usize, bool> = BTreeMap::new();
    for (b_idx, entry) in base_sequence.iter().enumerate() {
        if entry.kind != BoundaryKind::MacroRules {
            continue;
        }
        let retained = match retention {
            None => pair[b_idx].is_some(),
            Some(candidate) => {
                if candidate.forced_retained.contains(&b_idx) {
                    true
                } else if candidate.forced_removed.contains(&b_idx) {
                    false
                } else {
                    pair[b_idx].is_some()
                }
            }
        };
        base_macro_retained.insert(b_idx, retained);
    }

    let mut violations = Vec::new();

    // Strict positional identity between the retained base macro_rules
    // sequence and the head macro_rules sequence (R11 F1).
    let retained_base_macros: Vec<usize> = base_macro_retained
        .iter()
        .filter_map(|(b_idx, kept)| (*kept).then_some(*b_idx))
        .collect();
    let head_macros: Vec<usize> = head_sequence
        .iter()
        .enumerate()
        .filter_map(|(h_idx, entry)| (entry.kind == BoundaryKind::MacroRules).then_some(h_idx))
        .collect();
    if retained_base_macros.len() != head_macros.len() {
        violations.push(MoveViolation {
            location: "head".to_string(),
            message: format!(
                "retained macro_rules! sequence length mismatch: {} retained base macro slot(s) \
                 but {} head macro slot(s); a retained `macro_rules!` crossed a `macro_rules!` \
                 boundary during the move",
                retained_base_macros.len(),
                head_macros.len()
            ),
        });
    }

    // Identity map: base macro_rules position -> head macro slot position.
    let mut base_to_head_macro: BTreeMap<usize, usize> = BTreeMap::new();
    for (slot, (b_idx, h_idx)) in retained_base_macros
        .iter()
        .zip(head_macros.iter())
        .enumerate()
    {
        if base_sequence[*b_idx].tokens != head_sequence[*h_idx].tokens {
            let base_name = base_sequence[*b_idx]
                .macro_name
                .clone()
                .unwrap_or_else(|| base_sequence[*b_idx].label.clone());
            let head_name = head_sequence[*h_idx]
                .macro_name
                .clone()
                .unwrap_or_else(|| head_sequence[*h_idx].label.clone());
            violations.push(MoveViolation {
                location: "head".to_string(),
                message: format!(
                    "retained macro_rules! `{base_name}` crossed a `macro_rules!` boundary \
                     (retained macro slot {slot}: base top-level position {b_idx} -> head macro \
                     position {h_idx}, head rule `{head_name}`; definition tokens differ); retained \
                     macro definitions must keep the same positional order with identical bodies"
                ),
            });
        }
        base_to_head_macro.insert(*b_idx, *h_idx);
    }

    // P1-3 pairing layer for `#[macro_use]` modules: token-identical pairs
    // (unchanged inline blocks or out-of-line declarations) plus in-place
    // extraction pairs base inline `#[macro_use] mod a {…}` <-> head
    // out-of-line `#[macro_use] mod a;` matched by name and header signature.
    let mut macro_use_pair: BTreeMap<usize, usize> = BTreeMap::new();
    let mut used_head_macro_use = vec![false; head_sequence.len()];
    for (b_idx, h_idx) in pair.iter().enumerate() {
        if let Some(h) = h_idx
            && base_sequence[b_idx].kind.is_macro_use()
            && head_sequence[*h].kind.is_macro_use()
        {
            macro_use_pair.insert(b_idx, *h);
            used_head_macro_use[*h] = true;
        }
    }
    for (b_idx, base_entry) in base_sequence.iter().enumerate() {
        if base_entry.kind != BoundaryKind::MacroUseInlineMod || macro_use_pair.contains_key(&b_idx)
        {
            continue;
        }
        let Some(base_info) = &base_entry.mod_info else {
            continue;
        };
        let Some(h_idx) = head_sequence
            .iter()
            .enumerate()
            .find_map(|(h, head_entry)| {
                if used_head_macro_use[h] || head_entry.kind != BoundaryKind::MacroUseOutOfLineMod {
                    return None;
                }
                let head_info = head_entry.mod_info.as_ref()?;
                (head_info.name == base_info.name && head_info.header_sig == base_info.header_sig)
                    .then_some(h)
            })
        else {
            continue;
        };
        used_head_macro_use[h_idx] = true;
        macro_use_pair.insert(b_idx, h_idx);
        // Codex High R15 F2: the extraction checker verifies the added target
        // carries the inline module's identical body, so the head OOL entry's
        // modeled publication set is exactly the base inline entry's. Copy
        // `published` (name + definiteness) and `has_opaque_child` so the
        // backward provider walk over the head sequence stops at this
        // definite extracted `#[macro_use] mod;` and yields the exact provider
        // set instead of walking past it to an older same-name top-level rule.
        head_sequence[h_idx]
            .published
            .clone_from(&base_sequence[b_idx].published);
        head_sequence[h_idx].has_opaque_child = base_sequence[b_idx].has_opaque_child;
    }

    // Sorted retained macro-use boundaries zip 1-to-1 with sorted head
    // macro-use boundaries; token identity (or name+header for extraction
    // pairs) must hold. Swapping two `#[macro_use] mod a`/`b` slots fails.
    let retained_base_macro_use: Vec<usize> = macro_use_pair.keys().copied().collect();
    let head_macro_use: Vec<usize> = head_sequence
        .iter()
        .enumerate()
        .filter_map(|(h_idx, entry)| entry.kind.is_macro_use().then_some(h_idx))
        .collect();
    if retained_base_macro_use.len() != head_macro_use.len() {
        violations.push(MoveViolation {
            location: "head".to_string(),
            message: format!(
                "retained `#[macro_use]` module sequence length mismatch: {} retained base \
                 macro-use slot(s) but {} head macro-use slot(s); a `#[macro_use]` module crossed \
                 a `macro_rules!` boundary during the move",
                retained_base_macro_use.len(),
                head_macro_use.len()
            ),
        });
    }
    for (slot, (b_idx, h_idx)) in retained_base_macro_use
        .iter()
        .zip(head_macro_use.iter())
        .enumerate()
    {
        let base_entry = &base_sequence[*b_idx];
        let head_entry = &head_sequence[*h_idx];
        let identity_ok = if base_entry.kind == BoundaryKind::MacroUseInlineMod
            && head_entry.kind == BoundaryKind::MacroUseOutOfLineMod
        {
            match (&base_entry.mod_info, &head_entry.mod_info) {
                (Some(bm), Some(hm)) => bm.name == hm.name && bm.header_sig == hm.header_sig,
                _ => false,
            }
        } else {
            base_entry.tokens == head_entry.tokens
        };
        if !identity_ok {
            let base_name = base_entry
                .mod_info
                .as_ref()
                .map_or_else(|| base_entry.label.clone(), |m| m.name.clone());
            let head_name = head_entry
                .mod_info
                .as_ref()
                .map_or_else(|| head_entry.label.clone(), |m| m.name.clone());
            violations.push(MoveViolation {
                location: "head".to_string(),
                message: format!(
                    "retained `#[macro_use]` module `{base_name}` crossed a `macro_rules!` \
                     boundary (macro-use slot {slot}: base position {b_idx} -> head position \
                     {h_idx}, head module `{head_name}`; module identity/order differs); macro-use \
                     module order changes textual macro publication"
                ),
            });
        }
    }

    // Combined provider map for the P1-1 adjudication.
    let mut base_to_head_provider: BTreeMap<usize, usize> = BTreeMap::new();
    for (b, h) in &base_to_head_macro {
        base_to_head_provider.insert(*b, *h);
    }
    for (b, h) in &macro_use_pair {
        base_to_head_provider.insert(*b, *h);
    }

    // Codex High R15 F3: RHS dependency graph keyed by
    // `(base provider position, rule name)` for top-level and macro-use-inline
    // rules; the call-site closure BFS expands through it.
    let rhs_deps_by_provider = build_rhs_deps_by_provider(&base_file, &base_sequence);

    // Retention status of every boundary slot for adjusted rank counting.
    let mut base_boundary_retained: BTreeMap<usize, bool> = BTreeMap::new();
    for (b, retained) in &base_macro_retained {
        base_boundary_retained.insert(*b, *retained);
    }
    for b in macro_use_pair.keys() {
        base_boundary_retained.insert(*b, true);
    }

    // Rank comparison for paired kept non-boundary items.
    for (b_idx, base_entry) in base_sequence.iter().enumerate() {
        if base_entry.is_macro_boundary_slot() {
            continue;
        }
        let Some(h_idx) = pair[b_idx] else {
            continue;
        };
        let head_entry = &head_sequence[h_idx];
        let base_rank = match retention {
            None => base_entry.rank,
            Some(_) => base_sequence
                .iter()
                .enumerate()
                .take(b_idx)
                .filter(|(p, entry)| {
                    entry.is_macro_boundary_slot() && base_boundary_retained.get(p) == Some(&true)
                })
                .count(),
        };
        if head_entry.rank != base_rank {
            violations.push(MoveViolation {
                location: "head".to_string(),
                message: format!(
                    "item `{}` crossed a `macro_rules!` boundary (base rank {}, head rank {}); \
                     macro_rules textual scoping makes reordering across a shadowing definition unsafe",
                    base_entry.label, base_rank, head_entry.rank
                ),
            });
        }
    }

    // Invocation-identity strengthening for paired kept ordinary items. Paired
    // items have byte-identical normalized token vectors on both sides, so the
    // invocation name set is the same; only the surrounding layout differs.
    for (b_idx, base_entry) in base_sequence.iter().enumerate() {
        if base_entry.is_macro_boundary_slot() {
            continue;
        }
        let Some(h_idx) = pair[b_idx] else {
            continue;
        };
        let Some(base_item) = base_file.items.get(b_idx) else {
            continue;
        };
        // Codex High R15 F3: adjudicate the seed invocations AND their
        // transitive macro-RHS dependency closure at this kept call context.
        // RHS calls resolve at the outer rule's call site, so a dependency
        // defined after the outer rule (but before this call) is covered even
        // though the definition-site loop below adjudicates RHS names at the
        // rule's own (earlier) position.
        let seeds = macro_invocation_names(base_item);
        violations.extend(adjudicate_call_site_rhs_closure(
            &base_sequence,
            &head_sequence,
            &base_to_head_provider,
            &rhs_deps_by_provider,
            b_idx,
            h_idx,
            &base_entry.label,
            seeds,
        ));
    }

    // P1-4a: indirect invocations inside retained top-level macro_rules arm
    // RHS transcribers, with the rule's own name shadowed for recursion.
    for (b_idx, h_idx) in &base_to_head_macro {
        let Some(Item::Macro(mac_item)) = base_file.items.get(*b_idx) else {
            continue;
        };
        let own_name = base_sequence[*b_idx].macro_name.clone().unwrap_or_default();
        let rhs_names = macro_rules_rhs_invocation_names(mac_item, &own_name);
        for name in rhs_names {
            violations.extend(adjudicate_macro_name_at(
                &base_sequence,
                &head_sequence,
                &base_to_head_provider,
                *b_idx,
                *h_idx,
                &base_sequence[*b_idx].label,
                &name,
                false,
            ));
        }
    }

    // P1-4a/P1-3: invocations inside retained inline `#[macro_use]` modules
    // (the collector recursively scans internal macro_rules RHSs and honors
    // the module's own published shadows).
    for (b_idx, h_idx) in &macro_use_pair {
        if base_sequence[*b_idx].kind != BoundaryKind::MacroUseInlineMod {
            continue;
        }
        let Some(base_item) = base_file.items.get(*b_idx) else {
            continue;
        };
        let label = base_sequence[*b_idx].label.clone();
        for name in macro_invocation_names(base_item) {
            violations.extend(adjudicate_macro_name_at(
                &base_sequence,
                &head_sequence,
                &base_to_head_provider,
                *b_idx,
                *h_idx,
                &label,
                &name,
                false,
            ));
        }
    }

    // P1-4b: conservative wildcard check for unchanged opaque child modules
    // and `include!` consumers. The child file's macro dependencies are not
    // visible in the root source, so EVERY macro name provided by any
    // non-dead MacroRules / inline MacroUseMod before the consumer on either
    // side must survive the exact provider equality check, and every
    // preceding opaque MacroUseMod must map identically.
    for (b_idx, base_entry) in base_sequence.iter().enumerate() {
        let Some(h_idx) = pair[b_idx] else {
            continue;
        };
        let Some(base_item) = base_file.items.get(b_idx) else {
            continue;
        };
        if !item_has_opaque_macro_consumer(base_item) {
            continue;
        }
        let mut wildcard_names: BTreeSet<String> = BTreeSet::new();
        for entry in base_sequence.iter().take(b_idx) {
            if entry.cfg_dead {
                continue;
            }
            match entry.kind {
                BoundaryKind::MacroRules => {
                    if let Some(name) = &entry.macro_name {
                        wildcard_names.insert(name.clone());
                    }
                }
                BoundaryKind::MacroUseInlineMod => {
                    for pm in &entry.published {
                        wildcard_names.insert(pm.name.clone());
                    }
                }
                _ => {}
            }
        }
        for entry in head_sequence.iter().take(h_idx) {
            if entry.cfg_dead {
                continue;
            }
            match entry.kind {
                BoundaryKind::MacroRules => {
                    if let Some(name) = &entry.macro_name {
                        wildcard_names.insert(name.clone());
                    }
                }
                BoundaryKind::MacroUseInlineMod => {
                    for pm in &entry.published {
                        wildcard_names.insert(pm.name.clone());
                    }
                }
                _ => {}
            }
        }
        for name in wildcard_names {
            violations.extend(adjudicate_macro_name_at(
                &base_sequence,
                &head_sequence,
                &base_to_head_provider,
                b_idx,
                h_idx,
                &base_entry.label,
                &name,
                true,
            ));
        }

        // Every preceding non-dead opaque macro-use provider must be retained
        // and map to exactly the preceding opaque providers on the head side.
        let base_opaque_before: Vec<usize> = base_sequence
            .iter()
            .enumerate()
            .take(b_idx)
            .filter(|(_, entry)| entry.is_opaque_macro_provider())
            .map(|(p, _)| p)
            .collect();
        let head_opaque_before: Vec<usize> = head_sequence
            .iter()
            .enumerate()
            .take(h_idx)
            .filter(|(_, entry)| entry.is_opaque_macro_provider())
            .map(|(p, _)| p)
            .collect();
        let all_opaque_mapped = base_opaque_before
            .iter()
            .all(|p| macro_use_pair.contains_key(p));
        let mapped_opaque: Vec<usize> = base_opaque_before
            .iter()
            .filter_map(|p| macro_use_pair.get(p).copied())
            .collect();
        if !all_opaque_mapped || mapped_opaque != head_opaque_before {
            violations.push(MoveViolation {
                location: "head".to_string(),
                message: format!(
                    "opaque macro consumer `{}` is preceded by `#[macro_use]` module(s) \
                     {base_opaque_before:?} whose retained mapping {mapped_opaque:?} does not \
                     match the head preceding opaque layout {head_opaque_before:?}; crossed a \
                     `macro_rules!` boundary while moving an unchanged child module",
                    base_entry.label
                ),
            });
        }
    }

    violations
}

fn item_use_has_glob(tree: &syn::UseTree) -> bool {
    match tree {
        syn::UseTree::Glob(_) => true,
        syn::UseTree::Path(p) => item_use_has_glob(&p.tree),
        syn::UseTree::Group(g) => g.items.iter().any(item_use_has_glob),
        _ => false,
    }
}

fn collect_non_test_attrs(source: &str, attrs: &[syn::Attribute]) -> Vec<String> {
    let mut out = Vec::new();
    for attr in attrs {
        if attr_path_is(attr, "doc") {
            continue;
        }
        let is_cfg_test = attr_path_is(attr, "cfg")
            && matches!(&attr.meta, syn::Meta::List(list) if strip_raw_ident(list.tokens.to_string().trim()) == "test");
        if !is_cfg_test {
            let rendered = crate::slice_span(source, attr.span()).map_or_else(
                || "#[...]".to_string(),
                |s| s.split_whitespace().collect::<Vec<_>>().join(" "),
            );
            out.push(rendered);
        }
    }
    out
}

fn item_use_summary(source: &str, item: &syn::ItemUse) -> String {
    crate::slice_span(source, item.span()).map_or_else(
        || "use ...".to_string(),
        |s| s.split_whitespace().collect::<Vec<_>>().join(" "),
    )
}

/// Extract the string value of an explicit `#[path = "..."]` attribute on a
/// `mod` declaration. Both `#[path = "x.rs"]` and `#[path("x.rs")]` forms are
/// accepted; non-string or malformed payloads yield `None` (the parser already
/// accepted the file, and path resolution falls back to default layout only
/// when no explicit path is present).
fn extract_path_attr(attrs: &[syn::Attribute]) -> Option<String> {
    for attr in attrs {
        if !attr_path_is(attr, "path") {
            continue;
        }
        match &attr.meta {
            syn::Meta::NameValue(nv) => {
                if let Expr::Lit(lit) = &nv.value
                    && let syn::Lit::Str(s) = &lit.lit
                {
                    return Some(s.value());
                }
            }
            syn::Meta::List(list) => {
                if let Ok(lit) = syn::parse2::<syn::LitStr>(list.tokens.clone()) {
                    return Some(lit.value());
                }
            }
            syn::Meta::Path(_) => {}
        }
    }
    None
}

fn item_label(item: &Item) -> String {
    match item {
        Item::Const(i) => format!("const {}", i.ident),
        Item::Enum(i) => format!("enum {}", i.ident),
        Item::Fn(i) => format!("fn {}", i.sig.ident),
        Item::Impl(_) => "impl".to_string(),
        Item::Macro(i) => i
            .ident
            .as_ref()
            .map_or_else(|| "macro!".to_string(), |id| format!("macro {id}")),
        Item::Static(i) => format!("static {}", i.ident),
        Item::Struct(i) => format!("struct {}", i.ident),
        Item::Trait(i) => format!("trait {}", i.ident),
        Item::Type(i) => format!("type {}", i.ident),
        _ => "item".to_string(),
    }
}

fn normalize_item_tokens(source: &str, item: &Item) -> Vec<String> {
    let Some((item_start, item_end)) = crate::span_byte_range(source, item.span()) else {
        return Vec::new();
    };
    let Some(slice) = source.get(item_start..item_end) else {
        return Vec::new();
    };
    // Codex High R3 P1-3/P1-4: normalization is driven by the parsed AST, not
    // token-level heuristics. First record the source offset of every opaque
    // macro delimiter open so the rendered token stream can route those groups
    // back to the injective raw-macro encoder (this catches both `foo!(...)`
    // and `macro_rules! name { ... }`, where the rule name sits between `!`
    // and the brace). Then a VisitMut pass removes only OPTIONAL trailing
    // commas at parsed punctuated positions and elides single-expr closure
    // block braces. Rendered AST groups retain their original spans, so
    // `flatten_rendered` maps macro groups back to their source offsets.
    let mut macro_collector = MacroOffsetCollector {
        source,
        opens: BTreeSet::new(),
    };
    macro_collector.visit_item(item);

    let mut mutated = item.clone();
    CommaClosureNormalizer.visit_item_mut(&mut mutated);

    let rendered = mutated.to_token_stream();
    let mut out = Vec::new();
    flatten_rendered(&rendered, source, &macro_collector.opens, &mut out);
    out.extend(extract_non_doc_comments(slice));
    out
}

/// Visitor recording the byte offset of the opening delimiter of every
/// `Macro` node (including `macro_rules!` definitions). Macro token streams
/// are opaque to AST traversal, so the delimiter span is the routing key.
struct MacroOffsetCollector<'a> {
    source: &'a str,
    opens: BTreeSet<usize>,
}

impl<'ast> Visit<'ast> for MacroOffsetCollector<'_> {
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if let Some((open, _)) = crate::span_byte_range(self.source, mac.delimiter.span().open()) {
            self.opens.insert(open);
        }
        visit::visit_macro(self, mac);
    }

    /// Codex High R4 P1-7: route attribute meta payload delimiters (the
    /// `(...)` of `#[cfg(...)]`, `#[allow(...)]`, ...) through the injective
    /// raw-macro encoder so Joint/Alone punctuation spacing inside attribute
    /// payloads (`=>` vs `= >`) survives normalization.
    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        if let Meta::List(list) = &attr.meta
            && let Some((open, _)) =
                crate::span_byte_range(self.source, list.delimiter.span().open())
        {
            self.opens.insert(open);
        }
        visit::visit_attribute(self, attr);
    }
}

/// AST pass normalizing optional trailing commas and single-bare-expression
/// closure block braces (Codex High R3 P1-3/P1-4).
///
/// The 1-element tuple/pattern/type guards are deliberate: `return (x,)` is
/// an `ExprTuple` with one element and a trailing comma that MUST survive so
/// it stays distinct from `return (x)` (an `Expr::Paren`).
struct CommaClosureNormalizer;

impl VisitMut for CommaClosureNormalizer {
    fn visit_expr_call_mut(&mut self, node: &mut ExprCall) {
        let _ = node.args.pop_punct();
        visit_mut::visit_expr_call_mut(self, node);
    }

    fn visit_expr_method_call_mut(&mut self, node: &mut ExprMethodCall) {
        let _ = node.args.pop_punct();
        visit_mut::visit_expr_method_call_mut(self, node);
    }

    fn visit_expr_array_mut(&mut self, node: &mut ExprArray) {
        let _ = node.elems.pop_punct();
        visit_mut::visit_expr_array_mut(self, node);
    }

    fn visit_expr_struct_mut(&mut self, node: &mut ExprStruct) {
        let _ = node.fields.pop_punct();
        visit_mut::visit_expr_struct_mut(self, node);
    }

    fn visit_expr_tuple_mut(&mut self, node: &mut ExprTuple) {
        if node.elems.len() > 1 {
            let _ = node.elems.pop_punct();
        }
        visit_mut::visit_expr_tuple_mut(self, node);
    }

    fn visit_expr_closure_mut(&mut self, node: &mut ExprClosure) {
        // `|| { expr }` (one bare expression statement) normalizes to
        // `|| expr` by replacing the block body with its inner expression;
        // the block braces then disappear from the rendered stream.
        if let Expr::Block(block_expr) = &*node.body
            && block_expr.block.stmts.len() == 1
            && matches!(&block_expr.block.stmts[0], Stmt::Expr(_, None))
            && let Stmt::Expr(inner, None) = &block_expr.block.stmts[0]
        {
            *node.body = inner.clone();
        }
        visit_mut::visit_expr_closure_mut(self, node);
    }

    fn visit_fields_named_mut(&mut self, node: &mut FieldsNamed) {
        let _ = node.named.pop_punct();
        visit_mut::visit_fields_named_mut(self, node);
    }

    fn visit_fields_unnamed_mut(&mut self, node: &mut FieldsUnnamed) {
        let _ = node.unnamed.pop_punct();
        visit_mut::visit_fields_unnamed_mut(self, node);
    }

    fn visit_generics_mut(&mut self, node: &mut Generics) {
        let _ = node.params.pop_punct();
        visit_mut::visit_generics_mut(self, node);
    }

    fn visit_impl_item_fn_mut(&mut self, node: &mut ImplItemFn) {
        let _ = node.sig.inputs.pop_punct();
        visit_mut::visit_impl_item_fn_mut(self, node);
    }

    fn visit_item_enum_mut(&mut self, node: &mut ItemEnum) {
        let _ = node.variants.pop_punct();
        visit_mut::visit_item_enum_mut(self, node);
    }

    fn visit_item_fn_mut(&mut self, node: &mut ItemFn) {
        let _ = node.sig.inputs.pop_punct();
        visit_mut::visit_item_fn_mut(self, node);
    }

    fn visit_pat_slice_mut(&mut self, node: &mut PatSlice) {
        let _ = node.elems.pop_punct();
        visit_mut::visit_pat_slice_mut(self, node);
    }

    fn visit_pat_struct_mut(&mut self, node: &mut PatStruct) {
        let _ = node.fields.pop_punct();
        visit_mut::visit_pat_struct_mut(self, node);
    }

    fn visit_pat_tuple_mut(&mut self, node: &mut PatTuple) {
        if node.elems.len() > 1 {
            let _ = node.elems.pop_punct();
        }
        visit_mut::visit_pat_tuple_mut(self, node);
    }

    fn visit_pat_tuple_struct_mut(&mut self, node: &mut PatTupleStruct) {
        let _ = node.elems.pop_punct();
        visit_mut::visit_pat_tuple_struct_mut(self, node);
    }

    fn visit_trait_item_fn_mut(&mut self, node: &mut TraitItemFn) {
        let _ = node.sig.inputs.pop_punct();
        visit_mut::visit_trait_item_fn_mut(self, node);
    }

    fn visit_type_fn_ptr_mut(&mut self, node: &mut TypeFnPtr) {
        let _ = node.inputs.pop_punct();
        visit_mut::visit_type_fn_ptr_mut(self, node);
    }

    fn visit_type_tuple_mut(&mut self, node: &mut TypeTuple) {
        if node.elems.len() > 1 {
            let _ = node.elems.pop_punct();
        }
        visit_mut::visit_type_tuple_mut(self, node);
    }

    fn visit_use_group_mut(&mut self, node: &mut UseGroup) {
        let _ = node.items.pop_punct();
        visit_mut::visit_use_group_mut(self, node);
    }

    fn visit_where_clause_mut(&mut self, node: &mut WhereClause) {
        let _ = node.predicates.pop_punct();
        visit_mut::visit_where_clause_mut(self, node);
    }

    fn visit_angle_bracketed_generic_arguments_mut(
        &mut self,
        node: &mut AngleBracketedGenericArguments,
    ) {
        let _ = node.args.pop_punct();
        visit_mut::visit_angle_bracketed_generic_arguments_mut(self, node);
    }
}

/// Faithfully flatten a rendered AST token stream into comparable token
/// strings. Ordinary groups recurse with every comma/punct preserved (comma
/// normalization already happened in the AST pass); groups whose open span
/// matches a recorded macro delimiter are encoded injectively via
/// [`flatten_macro_raw`] so macro matchers keep every comma and spacing detail.
fn flatten_rendered(
    stream: &TokenStream,
    source: &str,
    macro_opens: &BTreeSet<usize>,
    out: &mut Vec<String>,
) {
    for tt in stream.clone() {
        match tt {
            TokenTree::Group(group) => {
                let open_byte =
                    crate::span_byte_range(source, group.span_open()).map(|(start, _)| start);
                let is_macro_group = open_byte.is_some_and(|byte| macro_opens.contains(&byte));
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => ("(", ")"),
                    Delimiter::Brace => ("{", "}"),
                    Delimiter::Bracket => ("[", "]"),
                    Delimiter::None => ("", ""),
                };
                if !open.is_empty() {
                    out.push(open.to_string());
                }
                if is_macro_group {
                    flatten_macro_raw(&group.stream(), out);
                } else {
                    flatten_rendered(&group.stream(), source, macro_opens, out);
                }
                if !close.is_empty() {
                    out.push(close.to_string());
                }
            }
            TokenTree::Punct(punct) => out.push(punct.as_char().to_string()),
            TokenTree::Ident(ident) => out.push(ident.to_string()),
            TokenTree::Literal(literal) => out.push(literal.to_string()),
        }
    }
}

/// Flatten an opaque macro argument stream with an injective, spacing-aware
/// encoding. Puncts carry their `Joint`/`Alone` spacing (`MP:+J` vs `MP:+A`),
/// idents and literals are prefixed to avoid collisions with ordinary token
/// strings, and nested groups are recursed raw so no comma or delimiter is
/// dropped or normalized away (Codex High R2 P1-5).
fn flatten_macro_raw(stream: &TokenStream, out: &mut Vec<String>) {
    for tt in stream.clone() {
        match tt {
            TokenTree::Group(group) => {
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => ("(", ")"),
                    Delimiter::Brace => ("{", "}"),
                    Delimiter::Bracket => ("[", "]"),
                    Delimiter::None => ("", ""),
                };
                if !open.is_empty() {
                    out.push(format!("MDELIM:{open}"));
                }
                flatten_macro_raw(&group.stream(), out);
                if !close.is_empty() {
                    out.push(format!("MDELIM:{close}"));
                }
            }
            TokenTree::Punct(punct) => {
                let spacing = if punct.spacing() == proc_macro2::Spacing::Joint {
                    "J"
                } else {
                    "A"
                };
                out.push(format!("MP:{}{spacing}", punct.as_char()));
            }
            TokenTree::Ident(ident) => {
                out.push(format!("MI:{ident}"));
            }
            TokenTree::Literal(literal) => {
                out.push(format!("ML:{literal}"));
            }
        }
    }
}

fn extract_non_doc_comments(source: &str) -> Vec<String> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if let Some(next_idx) = skip_string_or_char(source, bytes, idx) {
            idx = next_idx;
            continue;
        }
        if bytes[idx] == b'/' && idx + 1 < bytes.len() && bytes[idx + 1] == b'/' {
            let end = bytes[idx + 2..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(bytes.len(), |off| idx + 2 + off);
            let comment = source[idx..end].trim_end();
            if !comment.starts_with("///") && !comment.starts_with("//!") {
                out.push(format!("COMMENT:{comment}"));
            }
            idx = end;
        } else if bytes[idx] == b'/' && idx + 1 < bytes.len() && bytes[idx + 1] == b'*' {
            let end = find_block_comment_end(bytes, idx + 2);
            let inner = source[idx..end]
                .lines()
                .map(str::trim_start)
                .collect::<Vec<_>>()
                .join("\n");
            if !inner.starts_with("/**") && !inner.starts_with("/*!") {
                out.push(format!("COMMENT:{inner}"));
            }
            idx = end;
        } else {
            idx += 1;
        }
    }
    out
}

fn skip_string_or_char(source: &str, bytes: &[u8], idx: usize) -> Option<usize> {
    if (bytes[idx] == b'r' || (bytes[idx] == b'b' && bytes.get(idx + 1) == Some(&b'r')))
        && let Some(end) = skip_raw_string(bytes, idx)
    {
        return Some(end);
    }
    if bytes[idx] == b'"' {
        return Some(skip_quoted(bytes, idx + 1, b'"'));
    }
    if bytes[idx] == b'\'' {
        // Distinguish char literal from lifetime (`'a` / `'static`).
        let mut cursor = idx + 1;
        if cursor < bytes.len() && bytes[cursor] == b'\\' {
            cursor += 2;
            while cursor < bytes.len() && bytes[cursor] != b'\'' && bytes[cursor] != b'\n' {
                cursor += 1;
            }
            if bytes.get(cursor) == Some(&b'\'') {
                return Some(cursor + 1);
            }
        } else if let Some(ch) = source[cursor..].chars().next()
            && ch != '\n'
        {
            let after_ch = cursor + ch.len_utf8();
            if bytes.get(after_ch) == Some(&b'\'') {
                return Some(after_ch + 1);
            }
        }
    }
    None
}

fn skip_raw_string(bytes: &[u8], start: usize) -> Option<usize> {
    let mut cursor = if bytes[start] == b'b' {
        start + 1
    } else {
        start
    };
    if bytes.get(cursor) != Some(&b'r') {
        return None;
    }
    cursor += 1;
    let mut hashes = 0usize;
    while bytes.get(cursor) == Some(&b'#') {
        hashes += 1;
        cursor += 1;
    }
    if bytes.get(cursor) != Some(&b'"') {
        return None;
    }
    cursor += 1;
    while cursor < bytes.len() {
        if bytes[cursor] == b'"' {
            let rest = &bytes[cursor + 1..];
            if rest.len() >= hashes && rest[..hashes].iter().all(|&b| b == b'#') {
                return Some(cursor + 1 + hashes);
            }
        }
        cursor += 1;
    }
    Some(bytes.len())
}

fn skip_quoted(bytes: &[u8], mut cursor: usize, quote: u8) -> usize {
    while cursor < bytes.len() {
        if bytes[cursor] == b'\\' {
            cursor = (cursor + 2).min(bytes.len());
        } else if bytes[cursor] == quote {
            return cursor + 1;
        } else {
            cursor += 1;
        }
    }
    bytes.len()
}

fn find_block_comment_end(bytes: &[u8], mut cursor: usize) -> usize {
    let mut depth = 1usize;
    while cursor + 1 < bytes.len() && depth > 0 {
        if bytes[cursor] == b'/' && bytes[cursor + 1] == b'*' {
            depth += 1;
            cursor += 2;
        } else if bytes[cursor] == b'*' && bytes[cursor + 1] == b'/' {
            depth -= 1;
            cursor += 2;
        } else {
            cursor += 1;
        }
    }
    if depth > 0 { bytes.len() } else { cursor }
}

#[cfg(test)]
mod d_slim_support {
    //! Shared test-only helpers for the r6–r15 `move_check` regression
    //! clusters. Every rN module keeps its own named `#[test]` functions,
    //! fixtures and R-round rationale comments; this module only removes
    //! byte-identical helper copies (one-item attribute parsing, the context
    //! verifier entry points, the probe macro-name collector and the
    //! boundary-sequence parser). The helper bodies are the exact unions of
    //! the per-module copies they replace.
    use super::*;

    /// Parse a one-item fixture source (with leading outer attributes) and
    /// return that item's attributes. The match covers every item kind the
    /// R-round fixtures spell; the shorter per-module `attrs_of` copies were
    /// strict subsets of this full match.
    pub(crate) fn fixture_attrs(src: &str) -> Vec<Attribute> {
        let file = syn::parse_file(src).expect("parse fixture file");
        let Some(item) = file.items.into_iter().next() else {
            panic!("fixture has one item");
        };
        match item {
            Item::Fn(item) => item.attrs,
            Item::Struct(item) => item.attrs,
            Item::Mod(item) => item.attrs,
            Item::Enum(item) => item.attrs,
            Item::Use(item) => item.attrs,
            Item::Const(item) => item.attrs,
            Item::Static(item) => item.attrs,
            Item::Trait(item) => item.attrs,
            Item::Impl(item) => item.attrs,
            Item::Type(item) => item.attrs,
            Item::Macro(item) => item.attrs,
            _ => Vec::new(),
        }
    }

    /// Run the full context-aware verifier with an explicit head tree and no
    /// target roots (standard Cargo spelling rules), mirroring the
    /// integration `r5_ctx` helper but callable from the in-crate unit
    /// modules. This is the exact body shared by the r10–r13 `rN_ctx`
    /// copies.
    pub(crate) fn run_ctx(
        source: &str,
        base: &str,
        head: &str,
        added: &[(&str, &str)],
        tree: &[&str],
    ) -> MoveCheckReport {
        let tree_paths: Vec<String> = tree.iter().map(ToString::to_string).collect();
        verify_pure_move_with_context(source, base, head, added, Some(&tree_paths), None)
    }

    /// [`run_ctx`] with the fixed declaring path `src/lib.rs` used by the
    /// r15 pipeline fixtures (which enter through the tree-modes entry with
    /// `None` modes, exactly equivalent to [`verify_pure_move_with_context`]).
    pub(crate) fn run_lib_ctx(
        base: &str,
        head: &str,
        added: &[(&str, &str)],
        tree: &[&str],
    ) -> MoveCheckReport {
        run_ctx("src/lib.rs", base, head, added, tree)
    }

    /// r14 P1-5 entry: the fixed `src/lib.rs` + `src/moved.rs` tree with the
    /// single added `src/moved.rs` blob, plus the head non-regular mode map
    /// (symlinks `120000` / gitlinks `160000`).
    pub(crate) fn run_lib_modes(
        base: &str,
        head: &str,
        moved: &str,
        modes: Option<&BTreeMap<String, String>>,
    ) -> MoveCheckReport {
        let tree_paths: Vec<String> = vec!["src/lib.rs".to_string(), "src/moved.rs".to_string()];
        let added = [("src/moved.rs", moved)];
        verify_pure_move_with_tree_modes(
            "src/lib.rs",
            base,
            head,
            &added,
            Some(&tree_paths),
            None,
            modes,
        )
    }

    /// Wrap a body in a probe function and collect its macro invocation
    /// names. The wrapper function's own name is irrelevant to the scan;
    /// this is the shared body of the r12/r13/r14/r15 probe helpers.
    pub(crate) fn probe_macro_names(body: &str) -> Vec<String> {
        let src = format!("fn d_slim_probe() {{\n{body}\n}}");
        let file = syn::parse_file(&src).expect("probe parses");
        let item = file.items.into_iter().next().expect("probe has one item");
        macro_invocation_names(&item)
    }

    /// Parse a source and return its macro boundary sequence; shared by the
    /// r14/r15 `rN_sequence` copies.
    pub(crate) fn boundary_sequence(source: &str) -> Vec<BoundaryEntry> {
        let file = syn::parse_file(source).expect("source parses");
        macro_boundary_sequence(source, &file.items)
    }
}

#[cfg(test)]
mod r6_move_check_unit_tests {
    //! Codex High R6 (PR #409) unit tests for the cfg-atom / include-family
    //! helpers that are `pub(crate)` or private to this module.
    use super::*;

    use super::d_slim_support::fixture_attrs as attrs_of;

    #[test]
    fn r6_p1_4_cfg_atom_set_walks_cfg_attr_nested_cfg() {
        let attrs = attrs_of("#[cfg_attr(unix, cfg(windows))]\nfn x() {}\n");
        let atoms = cfg_atom_set(&attrs);
        assert!(
            atoms.contains("cfg_attr(unix,cfg(windows))"),
            "nested cfg composition must be one opaque canonical atom: {atoms:?}"
        );
        assert!(
            !atoms.contains("unix"),
            "the cfg_attr predicate must not be flattened into a plain atom: {atoms:?}"
        );
        assert!(
            !atoms.contains("cfg(windows)"),
            "the nested cfg must stay inside the opaque cfg_attr atom: {atoms:?}"
        );
    }

    #[test]
    fn r6_p1_4_cfg_attr_ordinary_payloads_yield_no_atoms() {
        for src in [
            "#[cfg_attr(test, allow(dead_code))]\nfn x() {}\n",
            "#[cfg_attr(feature = \"x\", derive(Debug))]\nstruct X;\n",
            "#[cfg_attr(unix, path = \"custom.rs\")]\nmod m;\n",
            "#[cfg_attr(all(unix, not(miri)), core::prelude::v1::test)]\nfn t() {}\n",
        ] {
            let attrs = attrs_of(src);
            let atoms = cfg_atom_set(&attrs);
            assert!(
                atoms.is_empty(),
                "ordinary cfg_attr payload yields no cfg atom for {src}: {atoms:?}"
            );
        }
    }

    #[test]
    fn r6_p1_4_nested_cfg_attr_chain_records_each_level() {
        let attrs =
            attrs_of("#[cfg_attr(unix, cfg_attr(feature = \"x\", cfg(windows)))]\nfn x() {}\n");
        let atoms = cfg_atom_set(&attrs);
        // Codex High R9 P1-3: the chain contributes EXACTLY one atom -- the
        // fully outer-wrapped composition. The standalone inner atom must
        // NOT leak (it made an over-gated item match an inner-only route).
        let expected = "cfg_attr(unix,cfg_attr(feature = \"x\",cfg(windows)))".to_string();
        assert_eq!(
            atoms,
            BTreeSet::from([expected.clone()]),
            "atom set: {atoms:?}"
        );
        assert!(
            !atoms.contains("cfg_attr(feature = \"x\",cfg(windows))"),
            "standalone inner atom must be absent: {atoms:?}"
        );
        assert!(
            atoms
                .iter()
                .any(|atom| atom.starts_with("cfg_attr(unix,cfg_attr(")),
            "outer composition atom expected: {atoms:?}"
        );
    }

    #[test]
    fn r6_p1_4_provably_false_direct_and_cfg_attr_compositions() {
        assert!(cfg_is_provably_false(&attrs_of(
            "#[cfg(any())]\nfn x() {}\n"
        )));
        assert!(cfg_is_provably_false(&attrs_of(
            "#[cfg_attr(all(), cfg(any()))]\nfn x() {}\n"
        )));
        assert!(!cfg_is_provably_false(&attrs_of(
            "#[cfg_attr(unix, cfg(windows))]\nfn x() {}\n"
        )));
        assert!(!cfg_is_provably_false(&attrs_of(
            "#[cfg_attr(false, cfg(any()))]\nfn x() {}\n"
        )));
        assert!(!cfg_is_provably_false(&attrs_of(
            "#[cfg_attr(test, allow(dead_code))]\nfn x() {}\n"
        )));
        assert!(cfg_is_provably_false(&attrs_of(
            "#[cfg(false)]\nfn x() {}\n"
        )));
    }

    #[test]
    fn r6_p1_7_include_family_strips_raw_ident_prefix() {
        assert_eq!(include_family_name("include"), Some("include"));
        assert_eq!(include_family_name("include_str"), Some("include_str"));
        assert_eq!(include_family_name("include_bytes"), Some("include_bytes"));
        assert_eq!(include_family_name("r#include"), Some("include"));
        assert_eq!(include_family_name("r#include_str"), Some("include_str"));
        assert_eq!(
            include_family_name("r#include_bytes"),
            Some("include_bytes")
        );
        assert_eq!(include_family_name("include_other"), None);
        assert_eq!(include_family_name("r#not_include"), None);
    }

    #[test]
    fn r6_p1_2_package_relative_helper_accepts_exact_grammar() {
        assert!(is_package_relative_standard_target_root(
            "tests/check/main.rs"
        ));
        assert!(is_package_relative_standard_target_root(
            "src/bin/tool/main.rs"
        ));
        assert!(is_package_relative_standard_target_root("lib.rs"));
        assert!(!is_package_relative_standard_target_root(
            "src/member/tests/x.rs"
        ));
        assert!(!is_package_relative_standard_target_root(
            "tests/it/helper.rs"
        ));
        assert!(!is_package_relative_standard_target_root(
            "tests/helper.txt"
        ));
    }

    #[test]
    fn r6_p1_6_cumulative_rank_equation_helper() {
        use std::collections::{BTreeMap, BTreeSet};

        const TARGET: &str = "crates/demo/src/r6p16_outer/r6p16_child.rs";

        fn pair(base_rank: usize, cand_rank: usize, label: &str) -> RankPair {
            RankPair {
                label: label.to_string(),
                target_path: TARGET.to_string(),
                base_rank,
                cand_rank,
                base_is_rules: true,
                cand_is_rules: true,
                base_has_cfg: false,
                item_cfgs: BTreeSet::new(),
                base_retained_rank: 0,
            }
        }

        fn reach(root_ranks: &[usize], cum_ranks: &[usize], offsets: &[usize]) -> Reachability {
            let set = |values: &[usize]| values.iter().copied().collect::<BTreeSet<_>>();
            Reachability {
                live: BTreeSet::new(),
                unconditional: BTreeSet::new(),
                root_ranks: BTreeMap::from([(TARGET.to_string(), set(root_ranks))]),
                routes: BTreeMap::new(),
                route_cfg_sets: BTreeMap::new(),
                cum_ranks: BTreeMap::from([(TARGET.to_string(), set(cum_ranks))]),
                chain_offsets: BTreeMap::from([(TARGET.to_string(), set(offsets))]),
                file_force_parents: BTreeMap::new(),
            }
        }

        // PASS order: root 0 + cum 1 -> atomic offset 1.
        let pass = reach(&[0], &[1], &[1]);
        assert!(
            cumulative_rank_equation_violation(&pair(1, 0, "`macro m2`"), &pass).is_none(),
            "m2: 0+1+0 == base 1"
        );
        assert!(
            cumulative_rank_equation_violation(&pair(2, 1, "`fn use_m1`"), &pass).is_none(),
            "use_m1: 0+1+1 == base 2"
        );

        // FAIL order: root 0 + cum 0 -> offset 0; both pairs require offset 1.
        let fail = reach(&[0], &[0], &[0]);
        let m2 = cumulative_rank_equation_violation(&pair(1, 0, "`macro m2`"), &fail)
            .expect("m2 equation violation in FAIL order");
        assert!(m2.message.contains("base rank 1"), "{}", m2.message);
        assert!(
            m2.message.contains("observed chain offsets [0]"),
            "{}",
            m2.message
        );
        let use_m1 = cumulative_rank_equation_violation(&pair(2, 1, "`fn use_m1`"), &fail)
            .expect("use_m1 equation violation in FAIL order");
        assert!(use_m1.message.contains("base rank 2"), "{}", use_m1.message);

        // A route context from a different path may satisfy the equation via
        // any recorded atomic offset (multi-route target): route A is
        // root 0 + cum 0 -> offset 0; route B is root 0 + cum 1 -> offset 1.
        let multi = reach(&[0], &[0, 1], &[0, 1]);
        assert!(cumulative_rank_equation_violation(&pair(2, 1, "x"), &multi).is_none());

        // No chain context at all -> helper defers to the reachability gate.
        let empty = Reachability {
            live: BTreeSet::new(),
            unconditional: BTreeSet::new(),
            root_ranks: BTreeMap::new(),
            routes: BTreeMap::new(),
            route_cfg_sets: BTreeMap::new(),
            cum_ranks: BTreeMap::new(),
            chain_offsets: BTreeMap::new(),
            file_force_parents: BTreeMap::new(),
        };
        assert!(cumulative_rank_equation_violation(&pair(1, 0, "x"), &empty).is_none());
    }
}

#[cfg(test)]
mod r7_move_check_unit_tests {
    //! Codex High R7 (PR #409 round R8) unit tests for the cfg evaluator
    //! (P2-1), nested cfg_attr atom collection (P1-3), and nearest-owning
    //! package target-root classification (P1-2).
    use super::*;

    use super::d_slim_support::fixture_attrs as attrs_of;

    /// Parse a cfg predicate source (e.g. `all(unix, any())`) as an
    /// expression and evaluate it with the restricted static evaluator.
    fn eval_predicate(src: &str) -> Option<bool> {
        let expr: Expr = syn::parse_str(src).expect("parse cfg predicate");
        eval_cfg_expr(&expr)
    }

    #[test]
    fn r7_p2_1_eval_all_any_evaluate_every_arm() {
        // The exact Codex regression: an unknown first arm must not hide a
        // provably-false nested `any()`.
        assert_eq!(eval_predicate("all(unix, any())"), Some(false));
        assert_eq!(eval_predicate("any()"), Some(false));
        assert_eq!(eval_predicate("all()"), Some(true));
        assert_eq!(eval_predicate("any(unix, all())"), Some(true));

        // A deciding arm anywhere in the list wins.
        assert_eq!(eval_predicate("all(false, unix)"), Some(false));
        assert_eq!(eval_predicate("all(unix, false)"), Some(false));
        assert_eq!(eval_predicate("any(true, unix)"), Some(true));
        assert_eq!(eval_predicate("any(unix, true)"), Some(true));
        assert_eq!(eval_predicate("all(unix, any(false))"), Some(false));
        // An unknown arm in `any` blocks a provable `Some(false)` even when
        // every known arm is false (brief P2-1 symmetric rule).
        assert_eq!(eval_predicate("any(unix, all(false))"), None);
        assert_eq!(eval_predicate("any(false, all(false))"), Some(false));
        assert_eq!(eval_predicate("any(all(false), any())"), Some(false));

        // Unknown arms still prevent a provable verdict when no arm decides.
        assert_eq!(eval_predicate("all(unix, test)"), None);
        assert_eq!(eval_predicate("any(unix, any())"), None);
        assert_eq!(eval_predicate("all(unix, any(windows))"), None);
        // Negation maps the inner verdict.
        assert_eq!(eval_predicate("not(any())"), Some(true));
        assert_eq!(eval_predicate("not(all())"), Some(false));
    }

    #[test]
    fn r7_p1_3_ordinary_nested_cfg_attr_chain_emits_zero_atoms() {
        // Exact P1-3 bug shape: the inner cfg_attr applies an ordinary
        // attribute, so the whole chain contributes NO cfg atom.
        for src in [
            "#[cfg_attr(unix, cfg_attr(debug_assertions, allow(dead_code)))]\nfn x() {}\n",
            "#[cfg_attr(unix, cfg_attr(debug_assertions, derive(Debug)))]\nstruct X;\n",
            "#[cfg_attr(test, cfg_attr(feature = \"x\", allow(unused)))]\nuse std::fs;\n",
        ] {
            let atoms = cfg_atom_set(&attrs_of(src));
            assert!(
                atoms.is_empty(),
                "ordinary nested cfg_attr must yield no atoms for {src}: {atoms:?}"
            );
        }

        // Control: when the inner wrapper really applies a nested cfg, the
        // chain records EXACTLY the fully-wrapped composition atom (Codex
        // High R9 P1-3): the standalone compact inner cfg_attr atom must no
        // longer leak into the set.
        let atoms = cfg_atom_set(&attrs_of(
            "#[cfg_attr(unix, cfg_attr(debug_assertions, cfg(windows)))]\nfn x() {}\n",
        ));
        let expected = "cfg_attr(unix,cfg_attr(debug_assertions,cfg(windows)))".to_string();
        assert_eq!(atoms, BTreeSet::from([expected]), "atom set: {atoms:?}");
        assert!(
            !atoms.contains("cfg_attr(debug_assertions,cfg(windows))"),
            "standalone inner cfg_attr atom must be absent: {atoms:?}"
        );
        assert!(
            atoms.iter().any(|atom| atom.contains("cfg(windows)")),
            "the nested cfg(windows) chain must be represented: {atoms:?}"
        );
    }

    #[test]
    fn r7_p1_2_custom_lib_path_owner_grammar_classifies_misc_tree() {
        // Repository-root package with a custom [lib] path: the package prefix
        // is empty and the package-relative grammar is authoritative.
        let manifests = [(
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"misc/lib.rs\"\n",
        )];
        let paths: Vec<String> = [
            "misc/lib.rs",
            "misc/tests.rs",
            "misc/tests/demo.rs",
            "misc/tests/demo/helper.rs",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let roots = extract_cargo_target_roots(&manifests, &paths);
        assert!(
            roots.contains("misc/lib.rs"),
            "the explicit [lib] path is always a target root: {roots:?}"
        );
        assert!(
            !roots.contains("misc/tests/demo.rs"),
            "misc/tests/demo.rs is an ordinary submodule of the custom lib \
             (reached via misc/tests.rs), not an integration target: {roots:?}"
        );
        assert!(
            !roots.contains("misc/tests.rs"),
            "misc/tests.rs is a module declaration file, not a target root: {roots:?}"
        );
        assert!(
            !roots.contains("misc/tests/demo/helper.rs"),
            "deep ordinary module stays out of the root set: {roots:?}"
        );
    }

    #[test]
    fn r7_p1_2_paths_without_owner_keep_repo_global_grammar() {
        // No manifests / no owning package: the repo-global standard grammar
        // remains the fail-open classifier.
        let paths: Vec<String> = [
            "tests/demo.rs",
            "examples/tool/main.rs",
            "crates/x/src/lib.rs",
            "some/ordinary/module.rs",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let roots = extract_cargo_target_roots(&[], &paths);
        assert!(
            roots.contains("tests/demo.rs"),
            "global grammar keeps tests root: {roots:?}"
        );
        assert!(
            roots.contains("examples/tool/main.rs"),
            "global grammar keeps examples tool root: {roots:?}"
        );
        assert!(
            roots.contains("crates/x/src/lib.rs"),
            "global grammar keeps src lib root: {roots:?}"
        );
        assert!(
            !roots.contains("some/ordinary/module.rs"),
            "ordinary path is not a target root: {roots:?}"
        );
    }

    #[test]
    fn r7_p1_2_member_package_prefix_uses_package_relative_grammar() {
        // A member manifest at crates/demo/Cargo.toml owns its prefix; a
        // package-relative tests/ root is discovered even though the repo
        // global grammar would also match, while a custom misc tree under the
        // member is not.
        let manifests = [(
            "crates/demo/Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"custom/lib.rs\"\n",
        )];
        let paths: Vec<String> = [
            "crates/demo/custom/lib.rs",
            "crates/demo/tests/it.rs",
            "crates/demo/custom/tests/deep.rs",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let roots = extract_cargo_target_roots(&manifests, &paths);
        assert!(
            roots.contains("crates/demo/custom/lib.rs"),
            "explicit member [lib] path kept: {roots:?}"
        );
        assert!(
            roots.contains("crates/demo/tests/it.rs"),
            "package-relative tests/it.rs is an integration target: {roots:?}"
        );
        assert!(
            !roots.contains("crates/demo/custom/tests/deep.rs"),
            "custom lib's internal tests/ subtree is ordinary modules: {roots:?}"
        );
    }
}

#[cfg(test)]
mod r9_move_check_unit_tests {
    //! Codex High R9 (PR #409, R8 review) unit tests for the custom-lib-root
    //! demotion (P1-2) and the nested `cfg_attr` atom wrapping (P1-3).
    use super::*;

    use super::d_slim_support::fixture_attrs as attrs_of;

    #[test]
    fn r9_p1_2_explicit_lib_path_demotes_default_src_lib_to_module() {
        // Exact R8 P1-2 layout: the Cargo library root is `src/entry.rs`
        // (`[lib] path`); `src/entry.rs` declares `mod lib;` which loads the
        // ordinary file `src/lib.rs`; that file declares `mod child;` whose
        // pathless child must resolve under the STEM directory `src/lib/`.
        let manifests = [(
            "Cargo.toml",
            "[package]\nname = \"r9p12-demo\"\nversion = \"0.1.0\"\n\n\
             [lib]\npath = \"src/entry.rs\"\n",
        )];
        let paths = ["src/entry.rs", "src/lib.rs", "src/lib/child.rs"].map(str::to_string);
        let roots = extract_cargo_target_roots(&manifests, &paths);
        assert!(
            roots.contains("src/entry.rs"),
            "explicit [lib] path must be a root: {roots:?}"
        );
        assert!(
            !roots.contains("src/lib.rs"),
            "the default src/lib.rs must be demoted to an ordinary module when \
             [lib] path names another file: {roots:?}"
        );

        // `mod child;` inside the demoted `src/lib.rs` resolves to the stem
        // directory `src/lib/child.rs` (NOT the target-root parent rule
        // `src/child.rs`).
        let candidates =
            resolve_mod_candidates_with_roots("src/lib.rs", "child", None, Some(&roots))
                .expect("candidates");
        assert!(
            candidates.contains(&"src/lib/child.rs".to_string()),
            "stem resolution must find src/lib/child.rs: {candidates:?}"
        );
        assert!(
            !candidates.contains(&"src/child.rs".to_string()),
            "demoted src/lib.rs must not use the target-root parent rule: {candidates:?}"
        );

        // `mod lib;` inside the explicit root `src/entry.rs` still resolves
        // to `src/lib.rs` via the target-root parent rule.
        let entry_candidates =
            resolve_mod_candidates_with_roots("src/entry.rs", "lib", None, Some(&roots))
                .expect("entry candidates");
        assert!(
            entry_candidates.contains(&"src/lib.rs".to_string()),
            "mod lib from the explicit entry root must resolve src/lib.rs: {entry_candidates:?}"
        );

        // Discrimination guard: if `src/lib.rs` were wrongly kept as a root
        // (the R8 bug), `mod child;` would resolve to `src/child.rs`.
        let buggy_roots = BTreeSet::from(["src/entry.rs".to_string(), "src/lib.rs".to_string()]);
        let buggy =
            resolve_mod_candidates_with_roots("src/lib.rs", "child", None, Some(&buggy_roots))
                .expect("buggy candidates");
        assert!(
            buggy.contains(&"src/child.rs".to_string()),
            "documents the old wrong resolution the fix prevents: {buggy:?}"
        );
    }

    #[test]
    fn r9_p1_2_autolib_false_suppresses_default_src_lib_root() {
        let manifests = [(
            "Cargo.toml",
            "[package]\nname = \"r9p12-no-lib\"\nautolib = false\n",
        )];
        let paths = ["src/lib.rs", "src/main.rs"].map(str::to_string);
        let roots = extract_cargo_target_roots(&manifests, &paths);
        assert!(
            !roots.contains("src/lib.rs"),
            "autolib = false must suppress the default src/lib.rs root: {roots:?}"
        );
        assert!(
            roots.contains("src/main.rs"),
            "autobins stays default-true so src/main.rs remains a root: {roots:?}"
        );

        // With src/lib.rs demoted, its children use the stem directory.
        let candidates =
            resolve_mod_candidates_with_roots("src/lib.rs", "helper", None, Some(&roots))
                .expect("candidates");
        assert!(
            candidates.contains(&"src/lib/helper.rs".to_string()),
            "autolib=false demotes src/lib.rs to stem resolution: {candidates:?}"
        );
    }

    #[test]
    fn r9_p1_2_explicit_lib_path_equal_to_default_still_keeps_root() {
        // `[lib] path = "src/lib.rs"` explicitly names the conventional
        // spelling: the direct manifest insertion must survive suppression.
        let manifests = [(
            "Cargo.toml",
            "[package]\nname = \"r9p12-same\"\n\n[lib]\npath = \"src/lib.rs\"\n",
        )];
        let paths = ["src/lib.rs"].map(str::to_string);
        let roots = extract_cargo_target_roots(&manifests, &paths);
        assert!(
            roots.contains("src/lib.rs"),
            "an explicit [lib] path equal to the default must keep src/lib.rs: {roots:?}"
        );
    }

    #[test]
    fn r9_p1_3_two_level_chain_emits_single_fully_wrapped_atom() {
        let attrs = attrs_of(
            "#[cfg_attr(feature = \"outer\", cfg_attr(feature = \"inner\", \
             cfg(feature = \"enabled\")))]\nfn r9_p1_3_chain_item() -> u32 { 3 }\n",
        );
        let atoms = cfg_atom_set(&attrs);
        let expected = BTreeSet::from([
            "cfg_attr(feature = \"outer\",cfg_attr(feature = \"inner\",cfg(feature = \"enabled\")))"
                .to_string(),
        ]);
        assert_eq!(atoms, expected, "exact fully-wrapped atom set: {atoms:?}");
        assert!(
            !atoms.contains("cfg_attr(feature = \"inner\",cfg(feature = \"enabled\"))"),
            "the standalone inner atom must not leak: {atoms:?}"
        );

        // The destination edge carrying ONLY the inner wrapper has exactly the
        // inner atom -- the R8 reject/accept discrimination.
        let edge_attrs =
            attrs_of("#[cfg_attr(feature = \"inner\", cfg(feature = \"enabled\"))]\nmod r9p13;\n");
        let edge_atoms = cfg_atom_set(&edge_attrs);
        assert_eq!(
            edge_atoms,
            BTreeSet::from(
                ["cfg_attr(feature = \"inner\",cfg(feature = \"enabled\"))".to_string()]
            )
        );
    }

    #[test]
    fn r9_p1_3_three_level_chain_wraps_cleanly() {
        let attrs = attrs_of("#[cfg_attr(a, cfg_attr(b, cfg_attr(c, cfg(d))))]\nfn f() {}\n");
        let atoms = cfg_atom_set(&attrs);
        assert_eq!(
            atoms,
            BTreeSet::from(["cfg_attr(a,cfg_attr(b,cfg_attr(c,cfg(d))))".to_string()]),
            "three-level chain must yield one fully wrapped atom: {atoms:?}"
        );
    }

    #[test]
    fn r9_p1_3_ordinary_only_nested_payload_emits_zero_atoms() {
        for src in [
            "#[cfg_attr(unix, cfg_attr(debug_assertions, allow(dead_code)))]\nfn x() {}\n",
            "#[cfg_attr(feature = \"outer\", cfg_attr(feature = \"inner\", allow(unused)))]\n\
             fn x() {}\n",
        ] {
            let atoms = cfg_atom_set(&attrs_of(src));
            assert!(
                atoms.is_empty(),
                "ordinary nested payload yields no atoms: {src}: {atoms:?}"
            );
        }
    }
}

#[cfg(test)]
mod r10_move_check_unit_tests {
    //! Codex High R10 (PR #409, R9 review) unit tests for the exact
    //! retention-subset search over token-identical duplicate
    //! `macro_rules!` groups (P1-1) and the recursive `cfg_attr` gate
    //! classifier that distinguishes real cfg payloads from ordinary
    //! lint/derive wrappers (P1-2).
    use super::*;

    /// The byte-identical duplicate macro fragment used in every copy of the
    /// P1-1 fixture so token-vector equality is exact.
    const R10_DUP_MACRO: &str = "macro_rules! r10_p1_1_m {\n    () => { 1 };\n}\n";

    use super::d_slim_support::fixture_attrs as r10_attrs_of;
    use super::d_slim_support::run_ctx as r10_ctx;

    #[test]
    fn r10_p1_1_duplicate_macro_later_retention_subset_accepted() {
        // Exact Codex High R9 P1-1 case. Base `src/lib.rs` top indices:
        //   0 = first identical `m`
        //   1 = `pub fn f` that textually invokes `m!()`
        //   2 = second identical `m`
        // Head `src/lib.rs` keeps `mod moved;` (root rank 0), the LATER
        // duplicate `m` (semantically the retained sibling), and a
        // `pub use moved::f;` re-export. The added `src/moved.rs` carries the
        // EARLIER duplicate `m` followed by `f`.
        //
        // The greedy first-fit pairs the single head macro slot with base
        // idx0, so the moved `f` gets base_retained_rank 1 while the head
        // `mod moved` root rank is {0} -> false rejection. The R-of-K subset
        // search enumerates retention of base idx2 and re-runs the pipeline;
        // that candidate preserves `1 + 0 == 1` structure with retained rank
        // 0 and must be accepted.
        let base = format!(
            "{R10_DUP_MACRO}\npub fn r10_p1_1_f() -> u32 {{\n    r10_p1_1_m!();\n    2\n}}\n\n{R10_DUP_MACRO}"
        );
        let head = format!("mod moved;\n\n{R10_DUP_MACRO}\npub use moved::r10_p1_1_f as f;\n");
        // NOTE: the re-export aliases the moved function to the public name
        // `f`; the moved fn keeps its original name `r10_p1_1_f` so the
        // verbatim token match is exact.
        let moved = format!(
            "{R10_DUP_MACRO}\npub fn r10_p1_1_f() -> u32 {{\n    r10_p1_1_m!();\n    2\n}}\n"
        );
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved.as_str())];

        let report = r10_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            report.ok,
            "the later-retention subset must rescue the Codex duplicate-macro \
             move: violations = {:#?}",
            report.violations
        );
        assert_eq!(
            report.moved_items, 2,
            "the earlier macro and f are the two moved items: {report:?}"
        );
    }

    #[test]
    fn r10_p1_1_duplicate_macro_reversed_order_still_rejected() {
        // Negative control for the subset search: identical base/head as the
        // positive case, but inside `src/moved.rs` the `fn f` is placed BEFORE
        // the co-moved duplicate macro. No retention subset can preserve the
        // relative macro boundary order: under greedy retention of idx0 the
        // retained-rank containment fails (rank 1 vs root {0}); under the
        // alternative retention of idx2 the co-moved group's rank delta is not
        // constant (f shifts by -1 while the macro shifts by 0). The report
        // must remain a rejection.
        let base = format!(
            "{R10_DUP_MACRO}\npub fn r10_p1_1_f() -> u32 {{\n    r10_p1_1_m!();\n    2\n}}\n\n{R10_DUP_MACRO}"
        );
        let head = format!("mod moved;\n\n{R10_DUP_MACRO}\npub use moved::r10_p1_1_f as f;\n");
        let moved_reversed = format!(
            "pub fn r10_p1_1_f() -> u32 {{\n    r10_p1_1_m!();\n    2\n}}\n\n{R10_DUP_MACRO}"
        );
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved_reversed.as_str())];

        let report = r10_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            !report.ok,
            "reversing f before the co-moved macro must stay rejected even \
             after the retention-subset search: {report:?}"
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.message.contains("macro_rules!")
                    || v.message.contains("macro boundary")
                    || v.message.contains("retained rank")
                    || v.message.contains("rank")),
            "the rejection must be a macro-rank boundary violation: {:#?}",
            report.violations
        );
    }

    #[test]
    fn r10_p1_1_duplicate_macros_multiset_chain_unit_accepted() {
        // Unit-level reproduction of the R9 P1-5 `1 + 1 + 0 = 2` chain
        // (integration counterpart: static_checks.rs
        // `r9_p1_5_duplicate_identical_macros_multiset_chain_accepted`).
        // Greedy first-fit retention of the FIRST base macro is the correct
        // choice here and the fast path must still accept the chain; the new
        // search machinery must not perturb the historical outcome.
        let base = r"macro_rules! r10_p1_1_chain_m {
    () => { 1 };
}

macro_rules! r10_p1_1_chain_m {
    () => { 1 };
}

fn r10_p1_1_chain_f() -> u32 {
    r10_p1_1_chain_m!();
    2
}
";
        let head = "macro_rules! r10_p1_1_chain_m {\n    () => { 1 };\n}\n\n\
                    mod r10_p1_1_outer;\n";
        let outer_src = r"macro_rules! r10_p1_1_chain_m {
    () => { 1 };
}

mod r10_p1_1_child;
";
        let child_src = r"fn r10_p1_1_chain_f() -> u32 {
    r10_p1_1_chain_m!();
    2
}
";
        let tree = [
            "crates/demo/src/lib.rs",
            "crates/demo/src/r10_p1_1_outer.rs",
            "crates/demo/src/r10_p1_1_outer/r10_p1_1_child.rs",
        ];
        let added = [
            ("crates/demo/src/r10_p1_1_outer.rs", outer_src),
            (
                "crates/demo/src/r10_p1_1_outer/r10_p1_1_child.rs",
                child_src,
            ),
        ];

        let report = r10_ctx("crates/demo/src/lib.rs", base, head, &added, &tree);
        assert!(
            report.ok,
            "the 1+1+0=2 multiset chain must remain accepted at unit level: \
             {:#?}",
            report.violations
        );
        assert_eq!(
            report.moved_items, 2,
            "second macro and f moved: {report:?}"
        );
    }

    #[test]
    fn r10_p1_2_ordinary_only_nested_cfg_attr_mod_accepted() {
        // Exact Codex High R9 P1-2 positive shape: the head module edge is
        // wrapped in a nested `cfg_attr` chain whose innermost payload is an
        // ORDINARY lint attribute (`allow(dead_code)`). The chain introduces
        // no configuration gate, so the edge is unconditionally reachable and
        // the unconditional `fn f` moved verbatim into `src/moved.rs` must be
        // accepted. The old naive classifier treated every `cfg_attr` as a
        // gate and falsely rejected this move.
        let base = "fn r10_p1_2_f() -> u32 {\n    7\n}\n";
        let head = "#[cfg_attr(unix, cfg_attr(debug_assertions, allow(dead_code)))]\n\
                    mod moved;\n";
        let moved = "fn r10_p1_2_f() -> u32 {\n    7\n}\n";
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved)];

        let report = r10_ctx("src/lib.rs", base, head, &added, &tree);
        assert!(
            report.ok,
            "ordinary-only nested cfg_attr wrapper must not gate the move: \
             {:#?}",
            report.violations
        );
    }

    #[test]
    fn r10_p1_2_nested_cfg_payload_gates_route_rejected() {
        // Negative counterpart: the same chain but the innermost payload is a
        // real `cfg(feature = "x")` gate. The head route to `src/moved.rs` is
        // then conditional while the moved `fn` itself is unconditional with
        // empty cfg atoms; the unconditional-reachability and/or cfg-route
        // compatibility gate must reject the move.
        let base = "fn r10_p1_2_f() -> u32 {\n    7\n}\n";
        let head = "#[cfg_attr(unix, cfg_attr(debug_assertions, cfg(feature = \"x\")))]\n\
                    mod moved;\n";
        let moved = "fn r10_p1_2_f() -> u32 {\n    7\n}\n";
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved)];

        let report = r10_ctx("src/lib.rs", base, head, &added, &tree);
        assert!(
            !report.ok,
            "a real nested cfg payload must keep the route gated and reject \
             the unconditional move: {report:?}"
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.message.contains("cfg") || v.message.contains("conditional")),
            "the rejection must come from a cfg/reachability gate: {:#?}",
            report.violations
        );
    }

    #[test]
    fn r10_p1_2_recursive_classifier_truth_table() {
        // Direct unit coverage of the recursive classifier used to build the
        // unconditional-reachability set.
        assert!(has_any_cfg_attr(&r10_attrs_of("#[cfg(unix)]\nfn x() {}\n")));
        assert!(has_any_cfg_attr(&r10_attrs_of(
            "#[cfg_attr(unix, cfg(windows))]\nfn x() {}\n"
        )));
        assert!(has_any_cfg_attr(&r10_attrs_of(
            "#[cfg_attr(unix, cfg_attr(debug_assertions, cfg(feature = \"x\")))]\n\
             mod moved;\n"
        )));
        // Ordinary single payloads are not gates.
        assert!(!has_any_cfg_attr(&r10_attrs_of(
            "#[cfg_attr(unix, allow(dead_code))]\nfn x() {}\n"
        )));
        assert!(!has_any_cfg_attr(&r10_attrs_of(
            "#[cfg_attr(feature = \"x\", derive(Debug))]\nstruct X;\n"
        )));
        // Ordinary-only nested chain is not a gate (the P1-2 core fix).
        assert!(!has_any_cfg_attr(&r10_attrs_of(
            "#[cfg_attr(unix, cfg_attr(debug_assertions, allow(dead_code)))]\n\
             mod moved;\n"
        )));
        // A plain non-cfg attribute is not a gate.
        assert!(!has_any_cfg_attr(&r10_attrs_of(
            "#[allow(dead_code)]\nfn x() {}\n"
        )));
    }
}

#[cfg(test)]
mod r11_move_check_unit_tests {
    //! Codex High R11 (PR #409, R10 review) unit tests:
    //! - Finding 1: bounded `R`-of-`K` combination generator with the
    //!   prefix -> suffix -> boundary -> lex priority order (no full
    //!   `C(32,16)` materialization) and the 16+fn+16 stress move;
    //! - Finding 2: retention-aware kept-item macro boundary ranks plus the
    //!   invocation-identity rule for the `m#1, f, m#2, g` fixture;
    //! - Finding 3: empty nested `cfg_attr()` payload fails closed without
    //!   panicking on `entries[1..]`.
    use super::*;

    const R11_F2_M: &str = "macro_rules! r11_f2_m {\n    () => { 1 };\n}\n";
    const R11_F1_M: &str = "macro_rules! r11_f1_m {\n    () => { 1 };\n}\n";

    use super::d_slim_support::fixture_attrs as r11_attrs_of;
    use super::d_slim_support::run_ctx as r11_ctx;

    fn sixteen_macros() -> String {
        (0..16).map(|_| R11_F1_M.to_string()).collect::<String>()
    }

    // ------------------------------------------------------------------
    // Finding 1: bounded combination generator
    // ------------------------------------------------------------------

    #[test]
    fn r11_f1_bounded_generator_ordering_cap_and_no_full_materialization() {
        // The exact Codex stress shape: 32 choose 16 (~601 million combos).
        let start = std::time::Instant::now();
        let combos = bounded_index_combinations(32, 16, MACRO_RETENTION_GROUP_COMBO_CAP);
        let elapsed = start.elapsed();

        // Combo 0 is always the greedy prefix [0..16].
        assert_eq!(combos[0], (0..16).collect::<Vec<usize>>());
        // Combo 1 is the opposite suffix [16..32] — the valid retention
        // shape for "move the first 16 duplicates + interleaved fn".
        assert_eq!(combos[1], (16..32).collect::<Vec<usize>>());
        // The cap is honored exactly and the generator never materializes
        // C(32,16).
        assert_eq!(combos.len(), MACRO_RETENTION_GROUP_COMBO_CAP);
        for combo in &combos {
            assert_eq!(combo.len(), 16);
            assert!(combo.iter().all(|i| *i < 32));
            for w in combo.windows(2) {
                assert!(w[0] < w[1], "combos must be strictly increasing: {combo:?}");
            }
        }
        let unique: BTreeSet<&Vec<usize>> = combos.iter().collect();
        assert_eq!(unique.len(), combos.len(), "emitted combos must be unique");
        // Iterative bounded generation must be effectively instant (debug
        // build included); the old recursive version OOMed/hung here.
        assert!(
            elapsed.as_secs() < 5,
            "bounded generator took too long: {elapsed:?}"
        );

        // Small exhaustive case: n=4, r=2 has only 6 combos; the generator
        // must emit ALL of them with prefix first and suffix second.
        let all = bounded_index_combinations(4, 2, 128);
        assert_eq!(all[0], vec![0, 1]);
        assert_eq!(all[1], vec![2, 3]);
        let expected: BTreeSet<Vec<usize>> = [
            vec![0, 1],
            vec![0, 2],
            vec![0, 3],
            vec![1, 2],
            vec![1, 3],
            vec![2, 3],
        ]
        .into_iter()
        .collect();
        let got: BTreeSet<Vec<usize>> = all.into_iter().collect();
        assert_eq!(got, expected, "small case must enumerate every combo");

        // A tight cap stops after `limit` with the priority prefixes intact.
        let capped = bounded_index_combinations(32, 16, 3);
        assert_eq!(capped.len(), 3);
        assert_eq!(capped[0], (0..16).collect::<Vec<_>>());
        assert_eq!(capped[1], (16..32).collect::<Vec<_>>());

        // Degenerate inputs.
        assert!(bounded_index_combinations(2, 3, 128).is_empty());
        assert!(bounded_index_combinations(32, 16, 0).is_empty());
        assert_eq!(
            bounded_index_combinations(5, 0, 128),
            vec![Vec::<usize>::new()]
        );
    }

    #[test]
    fn r11_f1_sixteen_identical_macros_with_interleaved_fn_suffix_retention_accepted() {
        // Exact Codex R11 Finding 1 end-to-end stress:
        //   base: 16 identical `m` (top_index 0..15), `f -> m!()` (16),
        //         16 more identical `m` (top_index 17..32).
        //   move the FIRST 16 macros + `f` to src/moved.rs; head keeps
        //   `mod moved;` followed by the LAST 16 retained copies.
        // The old recursive generator tried to materialize C(32,16) before
        // capping and OOMed; the bounded generator emits the suffix combo as
        // candidate #1 and the pipeline accepts immediately.
        let first16 = sixteen_macros();
        let last16 = sixteen_macros();
        let base = format!(
            "{first16}\npub fn r11_f1_f() -> u32 {{\n    r11_f1_m!();\n    7\n}}\n\n{last16}"
        );
        let head = format!("mod moved;\n\n{last16}");
        let moved =
            format!("{first16}\npub fn r11_f1_f() -> u32 {{\n    r11_f1_m!();\n    7\n}}\n");
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved.as_str())];

        let start = std::time::Instant::now();
        let report = r11_ctx("src/lib.rs", &base, &head, &added, &tree);
        let elapsed = start.elapsed();
        assert!(
            report.ok,
            "the 16+fn+16 suffix-retention move must be accepted without \
             materializing C(32,16): violations = {:#?}",
            report.violations
        );
        assert_eq!(
            report.moved_items, 17,
            "the first 16 macros and the interleaved f are the 17 moved items"
        );
        assert!(
            elapsed.as_secs() < 15,
            "stress move check took too long (possible combinatorial blowup): {elapsed:?}"
        );
    }

    #[test]
    fn r11_f1_illegal_reversed_stress_layout_still_rejected() {
        // Illegal variant of the stress shape: inside moved.rs the dependent
        // `f` is placed BEFORE the 16 co-moved macros, reversing the base
        // boundary interleaving (f follows the first macro block in base).
        // No retention subset can preserve the per-target rank delta; the
        // report must stay a rejection and the capped search must terminate.
        let first16 = sixteen_macros();
        let last16 = sixteen_macros();
        let base = format!(
            "{first16}\npub fn r11_f1_bad_f() -> u32 {{\n    r11_f1_m!();\n    7\n}}\n\n{last16}"
        );
        let head = format!("mod moved;\n\n{last16}");
        let moved_reversed =
            format!("pub fn r11_f1_bad_f() -> u32 {{\n    r11_f1_m!();\n    7\n}}\n\n{first16}");
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved_reversed.as_str())];

        let report = r11_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            !report.ok,
            "reversing f before the 16 co-moved macros must remain rejected: {report:?}"
        );
        assert!(
            report.violations.iter().any(|v| {
                v.message.contains("macro_rules!")
                    || v.message.contains("macro boundary")
                    || v.message.contains("rank")
            }),
            "the rejection must be macro-rank related: {:#?}",
            report.violations
        );
    }

    // ------------------------------------------------------------------
    // Finding 2: retention-aware kept-item boundary + identity rule
    // ------------------------------------------------------------------

    fn r11_f2_base_positive() -> String {
        // m#1 (pos0), f -> m!() (pos1), m#2 (pos2), g -> m!() (pos3).
        format!(
            "{R11_F2_M}\npub fn r11_f2_f() -> u32 {{\n    r11_f2_m!();\n    2\n}}\n\n\
             {R11_F2_M}\npub fn r11_f2_g() -> u32 {{\n    r11_f2_m!();\n    3\n}}\n"
        )
    }

    fn r11_f2_head_g_after_m() -> String {
        // Head: `mod moved;`, the retained (second) macro, then g AFTER it.
        format!(
            "mod moved;\n\n{R11_F2_M}\npub fn r11_f2_g() -> u32 {{\n    r11_f2_m!();\n    3\n}}\n"
        )
    }

    fn r11_f2_moved_m1_and_f() -> String {
        format!("{R11_F2_M}\npub fn r11_f2_f() -> u32 {{\n    r11_f2_m!();\n    2\n}}\n")
    }

    #[test]
    fn r11_f2_g_after_retained_second_macro_suffix_candidate_accepted() {
        // Exact Codex High R11 Finding 2 positive fixture. The early raw
        // rank check used to veto g (base rank 2 vs head rank 1) BEFORE the
        // subset search; now the greedy run records the crossing and the
        // suffix candidate (retain base top_index 2 = m#2) is evaluated with
        // retention-adjusted ranks and the invocation-identity rule, and the
        // full pipeline accepts the move.
        let base = r11_f2_base_positive();
        let head = r11_f2_head_g_after_m();
        let moved = r11_f2_moved_m1_and_f();
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved.as_str())];

        let report = r11_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            report.ok,
            "the exact R11 F2 fixture (move m#1+f, keep m#2+g) must pass: \
             violations = {:#?}",
            report.violations
        );
        assert_eq!(
            report.moved_items, 2,
            "m#1 and f are the two moved items: {report:?}"
        );

        // Direct checker contract: the suffix candidate is clean while the
        // greedy (None) mapping still reports the raw 2-vs-1 crossing so the
        // search is triggered.
        let suffix = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([2]),
            forced_removed: BTreeSet::from([0]),
        };
        let candidate_violations = macro_boundary_kept_rank_violations(&base, &head, Some(&suffix));
        assert!(
            candidate_violations.is_empty(),
            "suffix retention must satisfy adjusted ranks and identity: {candidate_violations:#?}"
        );
        let greedy_violations = macro_boundary_kept_rank_violations(&base, &head, None);
        assert!(
            greedy_violations
                .iter()
                .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
            "greedy raw rank mismatch must still be reported to trigger search: \
             {greedy_violations:#?}"
        );
    }

    #[test]
    fn r11_f2_control_head_g_before_retained_macro_end_to_end_rejected() {
        // Control (a): the head keeps g BEFORE the retained macro. Head g's
        // invocation has no preceding `macro_rules! m` at all and its head
        // rank (0) disagrees with the adjusted base rank (1); every candidate
        // must reject and the end-to-end report must be a macro violation.
        let base = r11_f2_base_positive();
        let head = format!(
            "mod moved;\n\npub fn r11_f2_g() -> u32 {{\n    r11_f2_m!();\n    3\n}}\n\n{R11_F2_M}"
        );
        let moved = r11_f2_moved_m1_and_f();
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved.as_str())];

        let report = r11_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            !report.ok,
            "g placed before the retained macro in head must be rejected: {report:?}"
        );
        assert!(
            report.violations.iter().any(|v| {
                v.message.contains("macro_rules!")
                    || v.message.contains("boundary")
                    || v.message.contains("resolves")
                    || v.message.contains("identity")
            }),
            "the rejection must be a macro boundary/identity violation: {:#?}",
            report.violations
        );

        // The suffix candidate itself must fail the identity/rank checker.
        let suffix = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([2]),
            forced_removed: BTreeSet::from([0]),
        };
        let violations = macro_boundary_kept_rank_violations(&base, &head, Some(&suffix));
        assert!(
            !violations.is_empty(),
            "head-g-before-m suffix candidate must violate: {violations:#?}"
        );
    }

    #[test]
    fn r11_f2_control_wrong_candidate_moves_the_binding_occurrence_rejected() {
        // Controls (b) and (c) at the candidate-identity level:
        //
        // (b) Positive-order base `m#1, f, m#2, g` where g resolves to m#2
        //     (pos2). A candidate that retains m#1 (prefix) and forces m#2
        //     removed moves the very occurrence g binds -> identity reject.
        let base = r11_f2_base_positive();
        let head = r11_f2_head_g_after_m();
        let wrong_prefix = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([0]),
            forced_removed: BTreeSet::from([2]),
        };
        let violations = macro_boundary_kept_rank_violations(&base, &head, Some(&wrong_prefix));
        assert!(
            violations.iter().any(|v| v.message.contains("is moved out")
                || v.message.contains("retention identity mismatch")),
            "moving g's base binding m#2 must reject the prefix candidate: {violations:#?}"
        );

        // (c) Base `m#1, g, m#2`: g sits BETWEEN the duplicates and resolves
        //     to m#1 (pos0). The suffix candidate maps the head slot to m#2
        //     while g's base resolution is m#1 -> reject (raw ranks happen to
        //     be equal 1==1, which is exactly why the identity rule exists).
        let base_c = format!(
            "{R11_F2_M}\npub fn r11_f2_c_g() -> u32 {{\n    r11_f2_m!();\n    3\n}}\n\n{R11_F2_M}"
        );
        let head_c = format!(
            "mod moved;\n\n{R11_F2_M}\npub fn r11_f2_c_g() -> u32 {{\n    r11_f2_m!();\n    3\n}}\n"
        );
        let suffix_for_c = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([2]),
            forced_removed: BTreeSet::from([0]),
        };
        let bad = macro_boundary_kept_rank_violations(&base_c, &head_c, Some(&suffix_for_c));
        assert!(
            !bad.is_empty(),
            "g originally bound to m#1 must not be remapped to retained m#2: {bad:#?}"
        );
        assert!(
            bad.iter()
                .any(|v| v.message.contains("crossed a `macro_rules!` boundary")
                    || v.message.contains("moved out")
                    || v.message.contains("identity mismatch")),
            "control (c) must be a rank/identity violation: {bad:#?}"
        );

        // The identity-preserving prefix assignment for the same fixture
        // (retain m#1, move m#2) is clean under the checker.
        let prefix_for_c = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([0]),
            forced_removed: BTreeSet::from([2]),
        };
        let good = macro_boundary_kept_rank_violations(&base_c, &head_c, Some(&prefix_for_c));
        assert!(
            good.is_empty(),
            "retaining g's actual binding m#1 must pass identity: {good:#?}"
        );
    }

    // ------------------------------------------------------------------
    // Finding 3: empty nested cfg_attr must not panic
    // ------------------------------------------------------------------

    #[test]
    fn r11_f3_empty_nested_cfg_attr_fails_closed_without_panic() {
        // Exact Codex High R11 Finding 3 repro: the inner `cfg_attr()` has
        // zero meta entries; the old `entries[1..]` slice panicked with
        // "start index 1 out of range for slice of length 0".
        let attrs = r11_attrs_of("#[cfg_attr(unix, cfg_attr())]\nfn r11_f3_x() {}\n");
        assert!(
            has_any_cfg_attr(&attrs),
            "empty malformed nested cfg_attr must fail closed as a gate"
        );

        // Deeper nesting with an empty payload at the bottom.
        let deep = r11_attrs_of(
            "#[cfg_attr(unix, cfg_attr(debug_assertions, cfg_attr()))]\nfn r11_f3_y() {}\n",
        );
        assert!(has_any_cfg_attr(&deep));

        // A direct end-to-end move check carrying the malformed attribute on
        // the moved item must return a report instead of panicking.
        let base = "#[cfg_attr(unix, cfg_attr())]\npub fn r11_f3_f() -> u32 { 1 }\n";
        let head = "mod moved;\n";
        let moved = "#[cfg_attr(unix, cfg_attr())]\npub fn r11_f3_f() -> u32 { 1 }\n";
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved)];
        let report = r11_ctx("src/lib.rs", base, head, &added, &tree);
        // The malformed attribute travels with the moved function verbatim;
        // the move is accepted and — crucially — the classifier did not panic.
        assert!(
            report.ok,
            "the F3 fixture must return a report instead of panicking: {:#?}",
            report.violations
        );
        assert_eq!(report.moved_items, 1);
    }
}

#[cfg(test)]
mod r12_move_check_unit_tests {
    //! Codex High R12 (PR #409, R11 review) regression tests for the seven
    //! retained-macro-order (F1), all-prefix candidate (F2), lexical-scope
    //! invocation collector (F3), boundary-cap early stop (F6), and fair BFS
    //! candidate exploration (F7) fixes.
    use super::*;

    use super::d_slim_support::run_ctx as r12_ctx;

    // ------------------------------------------------------------------
    // Finding 1 (P1): swapped distinct retained macro definitions must
    // be rejected in BOTH retention modes; the identity-preserving
    // earlier-duplicate extraction with distinct macros in order passes.
    // ------------------------------------------------------------------

    const R12_F1_PICK_ONE: &str = "macro_rules! r12_f1_pick {\n    () => { 1 };\n}\n";
    const R12_F1_PICK_TWO: &str = "macro_rules! r12_f1_pick {\n    () => { 2 };\n}\n";
    const R12_F1_PICK_FN: &str = "pub fn r12_f1_f() -> u32 {\n    r12_f1_pick!();\n    7\n}\n";
    const R12_F1_A: &str = "macro_rules! r12_f1_a {\n    () => { 10 };\n}\n";
    const R12_F1_P: &str = "macro_rules! r12_f1_pick {\n    () => { 1 };\n}\n";
    const R12_F1_B: &str = "macro_rules! r12_f1_b {\n    () => { 20 };\n}\n";

    #[test]
    fn r12_f1_verbatim_swapped_distinct_picks_rejected() {
        // Exact Codex R11 P1 repro: two same-named but DIFFERENT-bodied
        // `macro_rules! pick` definitions; the head swaps their order and
        // extracts `f` (which calls `pick!`) into moved.rs after both. The
        // sorted retained-slot zip must compare base slot 0 (body 1) against
        // head slot 0 (body 2) and reject the crossing in the greedy pass.
        let base = format!("{R12_F1_PICK_ONE}{R12_F1_PICK_TWO}{R12_F1_PICK_FN}");
        let head = format!("{R12_F1_PICK_TWO}{R12_F1_PICK_ONE}mod moved;\n");
        let moved = R12_F1_PICK_FN.to_string();
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved.as_str())];

        let report = r12_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            !report.ok,
            "swapping two distinct retained pick definitions must fail: {:#?}",
            report.violations
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
            "the rejection must name the macro_rules boundary crossing: {:#?}",
            report.violations
        );

        // The mode-independent slot identity check fires for the None
        // (greedy) checker directly as well.
        let direct = macro_boundary_kept_rank_violations(&base, &head, None);
        assert!(
            direct
                .iter()
                .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
            "None-mode slot zip must detect the swapped bodies: {direct:#?}"
        );
    }

    #[test]
    fn r12_f1_positive_earlier_identical_duplicate_extracted_with_distinct_order() {
        // Positive control: base order is A, P#1, f(calls pick), P#2, B.
        // The move extracts the EARLIER identical P#1 together with f (its
        // textual binding) into moved.rs; the head keeps A, the later P#2
        // and B in their original relative order. The suffix-index
        // retention candidate (retain base slot 3 = P#2, remove slot 1 =
        // P#1) is identity-preserving and the full pipeline must accept.
        let base = format!(
            "{R12_F1_A}{R12_F1_P}pub fn r12_f1_f() -> u32 {{\n    r12_f1_pick!();\n    7\n}}\n\n\
             {R12_F1_P}{R12_F1_B}"
        );
        let head = format!("{R12_F1_A}mod moved;\n\n{R12_F1_P}{R12_F1_B}");
        let moved =
            format!("{R12_F1_P}pub fn r12_f1_f() -> u32 {{\n    r12_f1_pick!();\n    7\n}}\n");
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved.as_str())];

        let report = r12_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            report.ok,
            "earlier identical duplicate co-moved with its caller plus ordered \
             distinct macros must pass: {:#?}",
            report.violations
        );
        assert_eq!(
            report.moved_items, 2,
            "P#1 and f are the two moved items: {report:?}"
        );

        // Checker-level contract for the winning assignment: force the P
        // group's later slot (base index 3) retained and the earlier slot
        // (index 1) removed; A (0) and B (4) fall back to first-fit pairing.
        let winning = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([3]),
            forced_removed: BTreeSet::from([1]),
        };
        let clean = macro_boundary_kept_rank_violations(&base, &head, Some(&winning));
        assert!(
            clean.is_empty(),
            "the identity-preserving F1 assignment must be checker-clean: {clean:#?}"
        );
    }

    // ------------------------------------------------------------------
    // Finding 2: the exact m_1, kept_between, m_2, moved, kept_after
    // prefix fixture passes; moving kept_between's own binding rejects.
    // ------------------------------------------------------------------

    const R12_F2_M: &str = "macro_rules! r12_f2_m {\n    () => { 1 };\n}\n";

    fn r12_f2_base() -> String {
        format!(
            "{R12_F2_M}pub fn r12_f2_kept_between() -> u32 {{\n    r12_f2_m!();\n    2\n}}\n\n\
             {R12_F2_M}pub fn r12_f2_moved() -> u32 {{\n    3\n}}\n\n\
             pub fn r12_f2_kept_after() -> u32 {{\n    4\n}}\n"
        )
    }

    #[test]
    fn r12_f2_exact_prefix_fixture_accepted() {
        // Exact Codex R11 F2 fixture. The greedy raw-rank veto on
        // kept_after (base raw rank 2 vs head rank 1) is rescued by the
        // prefix retention adjudicated with adjusted ranks: m_2 (base slot
        // 2) is marked moved-out, so kept_after's retained base rank is 1
        // == head rank 1; kept_between's binding m_1 (slot 0) stays.
        let base = r12_f2_base();
        let head = format!(
            "{R12_F2_M}pub fn r12_f2_kept_between() -> u32 {{\n    r12_f2_m!();\n    2\n}}\n\n\
             mod moved;\n\npub fn r12_f2_kept_after() -> u32 {{\n    4\n}}\n"
        );
        let moved = format!("{R12_F2_M}pub fn r12_f2_moved() -> u32 {{\n    3\n}}\n");
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved.as_str())];

        let report = r12_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            report.ok,
            "the exact F2 prefix fixture must pass: {:#?}",
            report.violations
        );
        assert_eq!(
            report.moved_items, 2,
            "m_2 and `moved` are the two moved items: {report:?}"
        );

        // Direct checker contract: the all-prefix candidate (retain base
        // slot 0 = m_1, remove slot 2 = m_2) is clean under adjusted ranks.
        let prefix = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([0]),
            forced_removed: BTreeSet::from([2]),
        };
        let prefix_violations = macro_boundary_kept_rank_violations(&base, &head, Some(&prefix));
        assert!(
            prefix_violations.is_empty(),
            "the prefix candidate must be checker-clean: {prefix_violations:#?}"
        );
        // The raw greedy (None) still reports the 2-vs-1 crossing that
        // triggers the adjusted adjudication.
        let greedy_violations = macro_boundary_kept_rank_violations(&base, &head, None);
        assert!(
            greedy_violations
                .iter()
                .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
            "the raw greedy must report the rank crossing: {greedy_violations:#?}"
        );
    }

    #[test]
    fn r12_f2_negative_moving_kept_between_binding_rejected() {
        // Negative control: the head places kept_between BEFORE the single
        // retained m and kept_after after it, while the added file carries
        // m_2 + moved. The assignment that moves m_1 (kept_between's actual
        // preceding binding) is rejected by the invocation-identity rule;
        // the head-order inversion is independently rank-rejected.
        let base = r12_f2_base();
        let head = format!(
            "mod moved;\n\npub fn r12_f2_kept_between() -> u32 {{\n    r12_f2_m!();\n    2\n}}\n\n\
             {R12_F2_M}pub fn r12_f2_kept_after() -> u32 {{\n    4\n}}\n"
        );
        let moved = format!("{R12_F2_M}pub fn r12_f2_moved() -> u32 {{\n    3\n}}\n");
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", moved.as_str())];

        let report = r12_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            !report.ok,
            "moving kept_between's binding / inverting head order must reject: {report:?}"
        );
        assert!(
            report.violations.iter().any(|v| {
                v.message.contains("macro_rules!")
                    || v.message.contains("boundary")
                    || v.message.contains("moved out")
                    || v.message.contains("identity")
                    || v.message.contains("rank")
            }),
            "the rejection must be a macro boundary/identity/rank violation: {:#?}",
            report.violations
        );
    }

    #[test]
    fn r12_f2_enumerator_emits_all_prefix_first() {
        // The all-prefix tuple must be emitted as candidate 0 (the old
        // odometer skipped choice 0 for every group).
        let groups = vec![DuplicateMacroGroup {
            base_indices: vec![0, 2],
            head_slots: 1,
        }];
        let candidates = enumerate_macro_retention_candidates(&groups);
        assert!(candidates.len() >= 2, "2-of-1 group has two choices");
        assert!(
            candidates[0].forced_retained.contains(&0) && candidates[0].forced_removed.contains(&2),
            "candidate 0 is the all-prefix assignment (retain slot 0): {:?}",
            candidates[0]
        );
        assert!(
            candidates[1].forced_retained.contains(&2) && candidates[1].forced_removed.contains(&0),
            "candidate 1 is the all-suffix assignment (retain slot 2): {:?}",
            candidates[1]
        );
    }

    // ------------------------------------------------------------------
    // Finding 3: unqualified single-segment collection + lexical shadow
    // stack, at collector, checker-contract, and end-to-end levels.
    // ------------------------------------------------------------------

    const R12_F3_M: &str = "macro_rules! r12_f3_m {\n    () => { 1 };\n}\n";

    // The four lexical-scope shapes exercised at collector, checker-contract
    // and end-to-end levels. They are shared verbatim (up to the insignificant
    // leading indentation of a probe body) by the F3 tests below so the same
    // fixture cannot drift between the three adjudication layers.
    const R12_F3_QUALIFIED: &str =
        "other::r12_f3_m!();\n    ::r12_f3_m!();\n    crate::r12_f3_m!();\n    self::r12_f3_m!();";
    const R12_F3_LOCAL_BEFORE: &str =
        "macro_rules! r12_f3_m {\n        () => { 1 };\n    }\n    r12_f3_m!();";
    const R12_F3_CALL_BEFORE: &str =
        "r12_f3_m!();\n    macro_rules! r12_f3_m {\n        () => { 1 };\n    }";
    const R12_F3_SCOPE_EXIT: &str = "{\n        macro_rules! r12_f3_m {\n            () => { 1 };\n        }\n        \
                                     r12_f3_m!();\n    }\n    r12_f3_m!();";

    use super::d_slim_support::probe_macro_names as r12_f3_names_of_probe;

    #[test]
    fn r12_f3_collector_qualification_and_lexical_shadow_stack() {
        // Qualified / leading-colon / crate / self paths never refer to a
        // bare top-level `macro_rules! r12_f3_m`.
        let qualified = R12_F3_QUALIFIED;
        assert!(
            r12_f3_names_of_probe(qualified).is_empty(),
            "qualified paths must not be collected as bare macro names"
        );

        // A function-local macro_rules defined BEFORE the call shadows the
        // top-level name for the remainder of the function block.
        let local_before = R12_F3_LOCAL_BEFORE;
        assert!(
            r12_f3_names_of_probe(local_before).is_empty(),
            "a preceding local macro_rules must shadow the top-level name"
        );

        // A call BEFORE the local definition is visited first and still
        // resolves to the outer top-level binding (source order).
        let call_before = R12_F3_CALL_BEFORE;
        assert_eq!(
            r12_f3_names_of_probe(call_before),
            vec!["r12_f3_m".to_string()],
            "a call preceding the local definition must be collected"
        );

        // A local rule inside a nested block shadows only inside that block;
        // the outer call after the block exits binds the top-level macro.
        let scope_exit = R12_F3_SCOPE_EXIT;
        assert_eq!(
            r12_f3_names_of_probe(scope_exit),
            vec!["r12_f3_m".to_string()],
            "the post-block outer call must escape the popped scope"
        );
    }

    fn r12_f3_contract_violations(shape: &str) -> Vec<MoveViolation> {
        let base = format!("{R12_F3_M}pub fn r12_f3_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
        let head =
            format!("mod moved;\n\npub fn r12_f3_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
        // The top-level m (base slot 0) is forced moved-out; the kept fn is
        // base slot 1 / head slot 1.
        let candidate = MacroRetentionCandidate {
            forced_retained: BTreeSet::new(),
            forced_removed: BTreeSet::from([0]),
        };
        macro_boundary_kept_rank_violations(&base, &head, Some(&candidate))
    }

    #[test]
    fn r12_f3_checker_contract_four_shapes() {
        let qualified = R12_F3_QUALIFIED;
        assert!(
            r12_f3_contract_violations(qualified).is_empty(),
            "qualified calls with top-level m moved must be checker-clean"
        );

        let local_before = R12_F3_LOCAL_BEFORE;
        assert!(
            r12_f3_contract_violations(local_before).is_empty(),
            "a local shadowing definition before the call must be checker-clean"
        );

        let call_before = R12_F3_CALL_BEFORE;
        let bad = r12_f3_contract_violations(call_before);
        assert!(
            bad.iter().any(|v| v.message.contains("is moved out")),
            "call-before-local-def must attribute the call to the moved top-level \
             binding: {bad:#?}"
        );

        let scope_exit = R12_F3_SCOPE_EXIT;
        let bad = r12_f3_contract_violations(scope_exit);
        assert!(
            bad.iter().any(|v| v.message.contains("is moved out")),
            "post-scope-exit call must attribute to the moved top-level binding: {bad:#?}"
        );
    }

    #[test]
    fn r12_f3_qualified_and_local_shadow_extraction_accepted() {
        // End-to-end PASSES mandated by Finding 3: with the single top-level
        // m moved into moved.rs, a kept fn whose calls are all qualified or
        // locally shadowed must be accepted (the adjusted greedy-default
        // adjudication closes the unambiguous single-macro case).
        let shapes = [R12_F3_QUALIFIED, R12_F3_LOCAL_BEFORE];
        for shape in shapes {
            let base =
                format!("{R12_F3_M}pub fn r12_f3_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
            let head =
                format!("mod moved;\n\npub fn r12_f3_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
            let tree = ["src/lib.rs", "src/moved.rs"];
            let added = [("src/moved.rs", R12_F3_M)];
            let report = r12_ctx("src/lib.rs", &base, &head, &added, &tree);
            assert!(
                report.ok,
                "qualified/local-shadow shape must pass end-to-end (shape={shape:?}): \
                 {:#?}",
                report.violations
            );
            assert_eq!(
                report.moved_items, 1,
                "only the top-level m moves: {report:?}"
            );
        }
    }

    #[test]
    fn r12_f3_call_before_local_def_or_scope_exit_rejected() {
        // End-to-end REJECTS mandated by Finding 3: a kept call that
        // textually binds the moved top-level m (call before the local def,
        // or after a nested shadow scope exits) must still fail.
        let shapes = [R12_F3_CALL_BEFORE, R12_F3_SCOPE_EXIT];
        for shape in shapes {
            let base =
                format!("{R12_F3_M}pub fn r12_f3_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
            let head =
                format!("mod moved;\n\npub fn r12_f3_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
            let tree = ["src/lib.rs", "src/moved.rs"];
            let added = [("src/moved.rs", R12_F3_M)];
            let report = r12_ctx("src/lib.rs", &base, &head, &added, &tree);
            assert!(
                !report.ok,
                "call-before-def / scope-exit shape must be rejected (shape={shape:?}): \
                 {report:?}"
            );
            assert!(
                report.violations.iter().any(|v| {
                    v.message.contains("moved out")
                        || v.message.contains("boundary")
                        || v.message.contains("rank")
                        || v.message.contains("macro_rules!")
                }),
                "the rejection must attribute the call to the moved macro: {:#?}",
                report.violations
            );
        }
    }

    // ------------------------------------------------------------------
    // Finding 6: the boundary-split loop stops constructing vectors once
    // the cap is full (4000 choose 2000 with limit 128 stays instant).
    // ------------------------------------------------------------------

    #[test]
    fn r12_f6_large_boundary_cap_stops_early() {
        let start = std::time::Instant::now();
        let combos = bounded_index_combinations(4000, 2000, 128);
        let elapsed = start.elapsed();

        assert_eq!(combos.len(), 128, "the cap is honored exactly");
        assert_eq!(
            combos[0],
            (0..2000).collect::<Vec<usize>>(),
            "combo 0 is the greedy prefix 0..2000"
        );
        assert_eq!(
            combos[1],
            (2000..4000).collect::<Vec<usize>>(),
            "combo 1 is the opposite suffix 2000..4000"
        );
        for combo in &combos {
            assert_eq!(combo.len(), 2000);
            assert!(combo.iter().all(|i| *i < 4000));
            for window in combo.windows(2) {
                assert!(window[0] < window[1], "combos must be strictly increasing");
            }
        }
        let unique: BTreeSet<&Vec<usize>> = combos.iter().collect();
        assert_eq!(unique.len(), combos.len(), "emitted combos must be unique");
        assert!(
            elapsed.as_secs() < 5,
            "cap-bound generator must stay near-instant: {elapsed:?}"
        );
    }

    // ------------------------------------------------------------------
    // Finding 7: BFS tuple exploration puts an earlier group's suffix
    // flip within the first candidates even when a later group has 128
    // choices; the nested two-group end-to-end chain accepts [1,1].
    // ------------------------------------------------------------------

    #[test]
    fn r12_f7_bfs_emits_earlier_group_flip_within_first_four() {
        // Group 0 has 2 choices (2-of-1); group 1 has 128 choices
        // (16-of-8 = C(16,8), exactly the per-group cap). The tuple
        // [1, 0] — flip the EARLIER small group to its suffix while the
        // large later group stays at its prefix — must be candidate index
        // 2 (seeds [0,0], [1,1], [1,0], [0,1] in FIFO order), well within
        // the first four candidates that the old last-group-fastest
        // odometer could never reach under the 64-candidate cap.
        let groups = vec![
            DuplicateMacroGroup {
                base_indices: vec![100, 101],
                head_slots: 1,
            },
            DuplicateMacroGroup {
                base_indices: (0..16).collect(),
                head_slots: 8,
            },
        ];
        let candidates = enumerate_macro_retention_candidates(&groups);
        assert_eq!(candidates.len(), MACRO_RETENTION_CANDIDATE_CAP);
        let pos = candidates
            .iter()
            .position(|c| {
                c.forced_retained.contains(&101)
                    && c.forced_removed.contains(&100)
                    && (0..8).all(|i| c.forced_retained.contains(&i))
                    && (8..16).all(|i| c.forced_removed.contains(&i))
            })
            .expect("the [1,0] tuple must be enumerated");
        assert!(
            pos < 4,
            "earlier-group flip must appear within the first 4 candidates, \
             found at position {pos}"
        );
    }

    const R12_F7_A: &str = "macro_rules! r12_f7_a {\n    () => { 1 };\n}\n";
    const R12_F7_B: &str = "macro_rules! r12_f7_b {\n    () => { 2 };\n}\n";

    #[test]
    fn r12_f7_two_groups_large_later_contiguous_suffix_flip_accepted() {
        // Full two-group regression with a NESTED single-route chain:
        //
        // base top-level layout (19 items):
        //   0  A#0 (r12_f7_a)
        //   1  fn r12_f7_f0 { r12_f7_a!(); 7 }
        //   2..17  B#0..B#15 (16 identical r12_f7_b macros)
        //   18 A#1
        // head layout (10 items):
        //   0  mod moved;                       (root macro rank 0)
        //   1..8  8 contiguous B macros         (the LATER B suffix B#8..B#15)
        //   9  A#1
        // added src/moved.rs: A#0 + f0 + `#[path = "moved_b.rs"] mod moved_b;`
        //   (the nested edge declaration has macro_rank 1 from the preceding A)
        // added src/moved_b.rs: 8 B macros     (the EARLIER B prefix B#0..B#7)
        //
        // The only rank/identity-satisfying assignment is BFS tuple [1,1]
        // (candidate emission index 1): retain A#1 (base 18) and B#8..B#15
        // (base 10..17) in head order; move A#0+f0 to moved.rs and B#0..B#7
        // to moved_b.rs. Rank equations balance atomically:
        //   moved.rs   pairs delta 0/0, root offset {0};
        //   moved_b.rs B pairs base_rank 1+j vs cand_rank j -> req 1,
        //              chain offset root 0 + nested-edge cum rank 1 = {1}.
        // The old odometer never tried g0=1 while g1 walked 128 combos.
        let b16: String = (0..16).map(|_| R12_F7_B).collect();
        let b8: String = (0..8).map(|_| R12_F7_B).collect();
        let base = format!(
            "{R12_F7_A}pub fn r12_f7_f0() -> u32 {{\n    r12_f7_a!();\n    7\n}}\n\n{b16}{R12_F7_A}"
        );
        let head = format!("mod moved;\n\n{b8}{R12_F7_A}");
        let moved_rs = format!(
            "{R12_F7_A}pub fn r12_f7_f0() -> u32 {{\n    r12_f7_a!();\n    7\n}}\n\n\
             #[path = \"moved_b.rs\"]\nmod moved_b;\n"
        );
        let moved_b_rs = b8;
        let tree = ["src/lib.rs", "src/moved.rs", "src/moved_b.rs"];
        let added = [
            ("src/moved.rs", moved_rs.as_str()),
            ("src/moved_b.rs", moved_b_rs.as_str()),
        ];

        let report = r12_ctx("src/lib.rs", &base, &head, &added, &tree);
        assert!(
            report.ok,
            "the nested two-group suffix-flip chain must pass: {:#?}",
            report.violations
        );
        assert_eq!(
            report.moved_items, 10,
            "A#0 + f0 + 8 earlier B macros move (10 items): {report:?}"
        );

        // Checker contract for the winning [1,1] candidate: the sorted
        // retained base macros [B#8..B#15 (10..17), A#1 (18)] zip exactly
        // with head macros [B slots 1..8, A slot 9].
        let winning = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([18, 10, 11, 12, 13, 14, 15, 16, 17]),
            forced_removed: BTreeSet::from([0, 2, 3, 4, 5, 6, 7, 8, 9]),
        };
        let clean = macro_boundary_kept_rank_violations(&base, &head, Some(&winning));
        assert!(
            clean.is_empty(),
            "the [1,1] assignment must be checker-clean: {clean:#?}"
        );

        // The [0,0] prefix candidate retains A#0 (base 0) and B#0..B#7
        // (base 2..9); the sorted retained sequence starts with token A while
        // the head macro sequence starts with token B -> F1 slot crossing.
        let prefix = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([0, 2, 3, 4, 5, 6, 7, 8, 9]),
            forced_removed: BTreeSet::from([18, 10, 11, 12, 13, 14, 15, 16, 17]),
        };
        let bad = macro_boundary_kept_rank_violations(&base, &head, Some(&prefix));
        assert!(
            bad.iter()
                .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
            "the [0,0] prefix assignment must cross an A-vs-B macro boundary: {bad:#?}"
        );
    }
}

#[cfg(test)]
mod r13_move_check_unit_tests {
    //! Codex High R13 (PR #409, R12 review) regression tests for the six R12
    //! findings closed by the R13 implementation round:
    //! - F1: configuration-gated local `macro_rules!` / gated
    //!   `#[macro_use] mod` must NOT create a definite lexical shadow;
    //! - F2: nested macro invocations inside opaque macro argument token
    //!   streams (`assert_eq!(m!(), 1)`, `outer!(inner!(m!()))`) are
    //!   collected, while qualified paths and control-flow `if !` are not;
    //! - F3: a call with no preceding base binding that is newly shadowed by
    //!   a retained head definition is rejected in BOTH retention modes even
    //!   when the raw macro rank is preserved;
    //! - F6: the retention BFS enforces the global 64-candidate cap across
    //!   256 duplicate groups without materializing tail combo lists.
    use super::*;

    use super::d_slim_support::probe_macro_names as r13_names_of_probe;
    use super::d_slim_support::run_ctx as r13_ctx;

    // ------------------------------------------------------------------
    // Finding 1: cfg-gated shadowing definitions are not definite shadows.
    // ------------------------------------------------------------------

    const R13_F1_OUTER: &str = "macro_rules! r13_f1_m {\n    () => { 1 };\n}\n";

    const R13_F1_GATED_DIRECT: &str =
        "#[cfg(any())]\n    macro_rules! r13_f1_m {\n        () => { 9 };\n    }\n    r13_f1_m!();";

    const R13_F1_GATED_CFG_ATTR: &str = "#[cfg_attr(unix, cfg(any()))]\n    macro_rules! r13_f1_m {\n        () => { 9 };\n    }\n    r13_f1_m!();";

    const R13_F1_GATED_MACRO_USE: &str = "#[cfg(any())]\n    #[macro_use]\n    mod r13_f1_inner {\n        macro_rules! r13_f1_m {\n            () => { 9 };\n        }\n    }\n    r13_f1_m!();";

    const R13_F1_UNCONDITIONAL_ALLOW: &str = "#[allow(unused_macros)]\n    macro_rules! r13_f1_m {\n        () => { 9 };\n    }\n    r13_f1_m!();";

    const R13_F1_PUBLISH_MACRO_USE: &str = "#[macro_use]\n    mod r13_f1_inner {\n        macro_rules! r13_f1_m {\n            () => { 9 };\n        }\n    }\n    r13_f1_m!();";

    #[test]
    fn r13_f1_gated_definitions_do_not_shadow_at_collector() {
        // A direct `#[cfg(any())]` gate makes the local rule conditional:
        // the call still binds the outer top-level `r13_f1_m`.
        assert_eq!(
            r13_names_of_probe(R13_F1_GATED_DIRECT),
            vec!["r13_f1_m".to_string()],
            "direct cfg-gated macro_rules must not insert a shadow frame"
        );

        // A cfg-introducing `#[cfg_attr(unix, cfg(any()))]` gate is detected
        // by the recursive cfg-payload classifier.
        assert_eq!(
            r13_names_of_probe(R13_F1_GATED_CFG_ATTR),
            vec!["r13_f1_m".to_string()],
            "cfg_attr-introduced cfg gate must not insert a shadow frame"
        );

        // A gated `#[macro_use] mod` gets a private frame that is popped
        // after the module body; its rules must not publish to the call site.
        assert_eq!(
            r13_names_of_probe(R13_F1_GATED_MACRO_USE),
            vec!["r13_f1_m".to_string()],
            "gated #[macro_use] module must not publish its rules"
        );

        // Positive controls: an UNGATED local rule (even with an allow lint
        // attribute) shadows, and an ungated `#[macro_use]` module publishes.
        assert!(
            r13_names_of_probe(R13_F1_UNCONDITIONAL_ALLOW).is_empty(),
            "an unconditional local macro_rules must still shadow"
        );
        assert!(
            r13_names_of_probe(R13_F1_PUBLISH_MACRO_USE).is_empty(),
            "an ungated #[macro_use] module must still publish its rules"
        );
    }

    fn r13_f1_report(shape: &str) -> MoveCheckReport {
        let base =
            format!("{R13_F1_OUTER}pub fn r13_f1_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
        let head =
            format!("mod moved;\n\npub fn r13_f1_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", R13_F1_OUTER)];
        r13_ctx("src/lib.rs", &base, &head, &added, &tree)
    }

    #[test]
    fn r13_f1_gated_shadow_shapes_with_outer_moved_rejected() {
        // End-to-end Codex R12 Finding 1: the outer `r13_f1_m` is moved into
        // src/moved.rs while the kept fn's only same-named local binding is
        // cfg-conditional (absent when the gate is false). The invocation
        // therefore textually binds the moved outer rule and the move must be
        // rejected for all three gate spellings.
        for shape in [
            R13_F1_GATED_DIRECT,
            R13_F1_GATED_CFG_ATTR,
            R13_F1_GATED_MACRO_USE,
        ] {
            let report = r13_f1_report(shape);
            assert!(
                !report.ok,
                "gated-shadow shape must be rejected (shape={shape:?}): {:#?}",
                report.violations
            );
            assert!(
                report.violations.iter().any(|v| {
                    v.message.contains("moved out")
                        || v.message.contains("newly shadowed")
                        || v.message.contains("boundary")
                        || v.message.contains("macro_rules!")
                }),
                "rejection must attribute the call to the moved outer macro \
                 (shape={shape:?}): {:#?}",
                report.violations
            );
        }
    }

    #[test]
    fn r13_f1_unconditional_local_shadow_extraction_accepted() {
        // The positive control: a definite unconditional local rule shadows
        // the moved outer name inside the kept fn, so moving the outer macro
        // out is identity-preserving and the full pipeline accepts.
        let report = r13_f1_report(R13_F1_UNCONDITIONAL_ALLOW);
        assert!(
            report.ok,
            "unconditional local shadow must pass end-to-end: {:#?}",
            report.violations
        );
        assert_eq!(
            report.moved_items, 1,
            "only the outer r13_f1_m moves: {report:?}"
        );
    }

    // ------------------------------------------------------------------
    // Finding 2: recursive scanning of opaque macro argument token streams.
    // ------------------------------------------------------------------

    const R13_F2_M: &str = "macro_rules! r13_f2_m {\n    () => { 1 };\n}\n";

    const R13_F2_NESTED_ASSERT: &str = "assert_eq!(r13_f2_m!(), 1);";

    const R13_F2_NESTED_DEEP: &str = "outer!(inner!(r13_f2_m!()));";

    const R13_F2_GATED_BEFORE_ASSERT: &str = "#[cfg(any())]\n    macro_rules! r13_f2_m {\n        () => { 9 };\n    }\n    assert_eq!(r13_f2_m!(), 1);";

    const R13_F2_QUALIFIED_NESTED: &str = "assert_eq!(other::r13_f2_m!(), 1);";

    const R13_F2_LOCAL_SHADOW_NESTED: &str =
        "macro_rules! r13_f2_m {\n        () => { 1 };\n    }\n    assert_eq!(r13_f2_m!(), 1);";

    const R13_F2_IF_KEYWORD: &str = "assert_eq!(if !(true) { 1 } else { 2 }, 1);";

    #[test]
    fn r13_f2_nested_token_stream_invocations_collected() {
        // `assert_eq!(m!(), 1)`: the nested `m!()` lives in assert_eq's opaque
        // token stream and must be discovered by the recursive scan.
        let names = r13_names_of_probe(R13_F2_NESTED_ASSERT);
        assert!(
            names.contains(&"assert_eq".to_string()) && names.contains(&"r13_f2_m".to_string()),
            "nested call inside assert_eq args must be collected: {names:?}"
        );

        // Deeply nested `outer!(inner!(m!()))` collects every level.
        let names = r13_names_of_probe(R13_F2_NESTED_DEEP);
        for expected in ["outer", "inner", "r13_f2_m"] {
            assert!(
                names.contains(&expected.to_string()),
                "deeply nested `{expected}!` must be collected: {names:?}"
            );
        }

        // A gated local rule before the assert does not shadow, so the nested
        // m call still binds the outer top-level name.
        let names = r13_names_of_probe(R13_F2_GATED_BEFORE_ASSERT);
        assert!(
            names.contains(&"r13_f2_m".to_string()),
            "gated local before nested assert must not hide m: {names:?}"
        );

        // Qualified nested paths are not bare references to the top-level m.
        let names = r13_names_of_probe(R13_F2_QUALIFIED_NESTED);
        assert!(
            !names.contains(&"r13_f2_m".to_string()),
            "qualified `other::m!()` must not collect bare m: {names:?}"
        );
        assert!(
            names.contains(&"assert_eq".to_string()),
            "the outer assert_eq itself is still collected: {names:?}"
        );

        // An unconditional local rule shadows the nested m call.
        let names = r13_names_of_probe(R13_F2_LOCAL_SHADOW_NESTED);
        assert!(
            !names.contains(&"r13_f2_m".to_string()),
            "a preceding local macro_rules must shadow the nested m: {names:?}"
        );

        // `if !(cond)` tokenizes as `Ident ! Group` but is control-flow
        // syntax, never a macro invocation named `if`.
        let names = r13_names_of_probe(R13_F2_IF_KEYWORD);
        assert!(
            !names.contains(&"if".to_string()),
            "`if !(...)` must not be collected as a macro named if: {names:?}"
        );
        assert!(
            names.contains(&"assert_eq".to_string()),
            "the enclosing assert_eq is collected: {names:?}"
        );
    }

    fn r13_f2_report(shape: &str) -> MoveCheckReport {
        let base = format!("{R13_F2_M}pub fn r13_f2_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
        let head =
            format!("mod moved;\n\npub fn r13_f2_keep() -> u32 {{\n    {shape}\n    2\n}}\n");
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", R13_F2_M)];
        r13_ctx("src/lib.rs", &base, &head, &added, &tree)
    }

    #[test]
    fn r13_f2_nested_calls_to_moved_macro_rejected() {
        for shape in [
            R13_F2_NESTED_ASSERT,
            R13_F2_NESTED_DEEP,
            R13_F2_GATED_BEFORE_ASSERT,
        ] {
            let report = r13_f2_report(shape);
            assert!(
                !report.ok,
                "nested call to the moved macro must be rejected (shape={shape:?}): \
                 {:#?}",
                report.violations
            );
            assert!(
                report.violations.iter().any(|v| {
                    v.message.contains("moved out")
                        || v.message.contains("newly shadowed")
                        || v.message.contains("boundary")
                }),
                "the rejection must name the macro boundary/moved binding \
                 (shape={shape:?}): {:#?}",
                report.violations
            );
        }
    }

    #[test]
    fn r13_f2_nested_control_controls_accepted() {
        for shape in [
            R13_F2_QUALIFIED_NESTED,
            R13_F2_LOCAL_SHADOW_NESTED,
            R13_F2_IF_KEYWORD,
        ] {
            let report = r13_f2_report(shape);
            assert!(
                report.ok,
                "qualified / locally-shadowed / control-flow nested shapes must \
                 pass (shape={shape:?}): {:#?}",
                report.violations
            );
            assert_eq!(
                report.moved_items, 1,
                "only the outer r13_f2_m moves (shape={shape:?}): {report:?}"
            );
        }
    }

    // ------------------------------------------------------------------
    // Finding 3: newly-shadowed call with no preceding base binding.
    // ------------------------------------------------------------------

    const R13_F3_UNRELATED: &str = "macro_rules! r13_f3_unrelated {\n    () => { 0 };\n}\n";
    const R13_F3_OUTER: &str = "macro_rules! r13_f3_outer_m {\n    () => { 1 };\n}\n";

    fn r13_f3_kept_fn() -> String {
        "pub fn r13_f3_kept() -> u32 {\n    r13_f3_outer_m!();\n    2\n}\n".to_string()
    }

    /// Base order: unrelated U (slot 0), kept K (slot 1, calls outer_m),
    /// outer_m O (slot 2, defined AFTER the call).
    fn r13_f3_base() -> String {
        format!("{R13_F3_UNRELATED}{}\n{R13_F3_OUTER}", r13_f3_kept_fn())
    }

    /// Bad head order: `mod moved;`, then O moved AHEAD of K (the moved U is
    /// the added file). Raw ranks for K are preserved (base rank 1 from U;
    /// head rank 1 from O), so only the new-shadow branch catches the cross.
    fn r13_f3_head_bad() -> String {
        format!("mod moved;\n\n{R13_F3_OUTER}{}", r13_f3_kept_fn())
    }

    /// Good head order: K stays BEFORE O exactly as in base; U is extracted.
    fn r13_f3_head_good() -> String {
        format!("mod moved;\n\n{}\n{R13_F3_OUTER}", r13_f3_kept_fn())
    }

    #[test]
    fn r13_f3_newly_shadowed_call_rejected_in_both_modes() {
        let base = r13_f3_base();
        let head_bad = r13_f3_head_bad();

        for retention in [None, Some(MacroRetentionCandidate::default())] {
            let violations =
                macro_boundary_kept_rank_violations(&base, &head_bad, retention.as_ref());
            assert!(
                violations
                    .iter()
                    .any(|v| v.message.contains("newly shadowed")
                        && v.message.contains("crossed a `macro_rules!` boundary")),
                "the bad head order must raise the new-shadow crossing in \
                 retention={retention:?}: {violations:#?}"
            );
        }

        // An explicit assignment retaining O (base slot 2) and removing U
        // (base slot 0) exercises the same mode-independent branch.
        let explicit = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([2]),
            forced_removed: BTreeSet::from([0]),
        };
        let violations = macro_boundary_kept_rank_violations(&base, &head_bad, Some(&explicit));
        assert!(
            violations
                .iter()
                .any(|v| v.message.contains("newly shadowed")),
            "explicit retention must still report the new-shadow crossing: {violations:#?}"
        );
    }

    #[test]
    fn r13_f3_order_preserved_control_checker_contract() {
        let base = r13_f3_base();
        let head_good = r13_f3_head_good();

        // Greedy raw mode sees the expected rank veto (base K rank 1 from U
        // vs head K rank 0 before O) but must NOT raise the new-shadow branch
        // (no preceding head binding for outer_m at K's position).
        let greedy = macro_boundary_kept_rank_violations(&base, &head_good, None);
        assert!(
            greedy
                .iter()
                .any(|v| v.message.contains("crossed a `macro_rules!` boundary")),
            "the good order still triggers the raw rank veto that opens \
             adjusted adjudication: {greedy:#?}"
        );
        assert!(
            !greedy.iter().any(|v| v.message.contains("newly shadowed")),
            "the preserved K-before-O order must not be a new-shadow crossing: {greedy:#?}"
        );

        // The default retention candidate falls back to first-fit pairing
        // (U moved out, O retained); adjusted ranks balance and the checker
        // is clean.
        let adjusted = macro_boundary_kept_rank_violations(
            &base,
            &head_good,
            Some(&MacroRetentionCandidate::default()),
        );
        assert!(
            adjusted.is_empty(),
            "the order-preserving control must be checker-clean under adjusted \
             ranks: {adjusted:#?}"
        );
    }

    #[test]
    fn r13_f3_exact_codex_repro_end_to_end() {
        let base = r13_f3_base();
        let head_bad = r13_f3_head_bad();
        let tree = ["src/lib.rs", "src/moved.rs"];
        let added = [("src/moved.rs", R13_F3_UNRELATED)];

        let report = r13_ctx("src/lib.rs", &base, &head_bad, &added, &tree);
        assert!(
            !report.ok,
            "the exact Codex R12 F3 repro (unrelated U moved out, O pulled \
             ahead of the calling K) must be rejected: {:#?}",
            report.violations
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.message.contains("newly shadowed")),
            "the end-to-end report must carry the new-shadow violation: {:#?}",
            report.violations
        );

        // The order-preserving head (K before O) with the same moved U passes.
        let head_good = r13_f3_head_good();
        let good = r13_ctx("src/lib.rs", &base, &head_good, &added, &tree);
        assert!(
            good.ok,
            "the K-before-O preserved order must pass end-to-end: {:#?}",
            good.violations
        );
        assert_eq!(good.moved_items, 1, "only U moves: {good:?}");
    }

    // ------------------------------------------------------------------
    // Finding 6: the global 64-candidate cap bounds a 256-group BFS.
    // ------------------------------------------------------------------

    #[test]
    fn r13_f6_bfs_strict_global_cap_g256() {
        // 256 disjoint 2-of-1 duplicate groups (base slots 2g/2g+1). Every
        // group has exactly the two seed choices (prefix retain 2g, suffix
        // retain 2g+1). Seed construction fills `seen` to exactly 64
        // ([0;G], [1;G], then 62 single flips), so emission must yield exactly
        // CAP candidates and never clone length-G neighbors.
        let groups: Vec<DuplicateMacroGroup> = (0..256)
            .map(|g| DuplicateMacroGroup {
                base_indices: vec![2 * g, 2 * g + 1],
                head_slots: 1,
            })
            .collect();

        let start = std::time::Instant::now();
        let candidates = enumerate_macro_retention_candidates(&groups);
        let elapsed = start.elapsed();

        assert_eq!(
            candidates.len(),
            MACRO_RETENTION_CANDIDATE_CAP,
            "the global cap must yield exactly 64 candidates for G=256"
        );

        // Every candidate is a well-formed partition of all 512 base slots:
        // exactly one member of each pair is forced retained and the other
        // forced removed.
        for candidate in &candidates {
            assert_eq!(candidate.forced_retained.len(), 256);
            assert_eq!(candidate.forced_removed.len(), 256);
            assert!(
                candidate
                    .forced_retained
                    .is_disjoint(&candidate.forced_removed)
            );
            for g in 0..256usize {
                let even = 2 * g;
                let odd = 2 * g + 1;
                let even_retained = candidate.forced_retained.contains(&even);
                let odd_retained = candidate.forced_retained.contains(&odd);
                assert!(
                    even_retained != odd_retained,
                    "group {g} must retain exactly one of slots {even}/{odd}: {candidate:?}"
                );
                assert_eq!(
                    candidate.forced_removed.contains(&even),
                    !even_retained,
                    "the non-retained slot must be forced removed"
                );
                assert_eq!(
                    candidate.forced_removed.contains(&odd),
                    !odd_retained,
                    "the non-retained slot must be forced removed"
                );
            }
        }

        assert!(
            elapsed.as_millis() < 5_000,
            "the capped 256-group enumeration must stay near-instant: {elapsed:?}"
        );
    }
}

#[cfg(test)]
mod r14_move_check_unit_tests {
    //! Codex High R14 (PR #409, R13 review) regression tests for the unified
    //! preceding-provider set (P1-1), raw-identifier normalization (P1-2),
    //! `#[macro_use]` boundary modeling (P1-3), indirect RHS / opaque
    //! consumer adjudication (P1-4), and depth-bounded macro-argument parsing
    //! with block-local shadows (P2-1).
    use super::*;

    use super::d_slim_support::boundary_sequence as r14_sequence;
    use super::d_slim_support::probe_macro_names as r14_names_of_probe;
    use super::d_slim_support::run_lib_modes as r14_p1_5_run;

    // ------------------------------------------------------------------
    // P1-1: possible_preceding_macro_bindings provider-set walk.
    // ------------------------------------------------------------------

    #[test]
    fn r14_p1_1_conditional_only_provider_is_recorded_without_unconditional() {
        let src = "#[cfg(feature = \"extra\")]\nmacro_rules! r14_p1_m {\n    () => { 1 };\n}\n\
                    pub fn r14_g() -> u32 { r14_p1_m!(); 2 }\n";
        let seq = r14_sequence(src);
        assert_eq!(seq.len(), 2);
        let bindings = possible_preceding_macro_bindings(&seq, 1, "r14_p1_m");
        assert_eq!(bindings.providers, vec![0]);
        assert!(!bindings.has_unconditional);
        assert!(seq[0].conditional);
        assert!(!seq[0].cfg_dead);
    }

    #[test]
    fn r14_p1_1_provably_dead_provider_is_skipped() {
        let src = "#[cfg(any())]\nmacro_rules! r14_p1_m {\n    () => { 1 };\n}\n\
                    pub fn r14_g() -> u32 { r14_p1_m!(); 2 }\n";
        let seq = r14_sequence(src);
        assert!(seq[0].cfg_dead);
        let bindings = possible_preceding_macro_bindings(&seq, 1, "r14_p1_m");
        assert!(bindings.providers.is_empty());
        assert!(!bindings.has_unconditional);
    }

    #[test]
    fn r14_p1_1_conditional_nearer_falls_through_to_unconditional_farther() {
        let src = "macro_rules! r14_p1_m {\n    () => { 1 };\n}\n\
                    #[cfg(feature = \"extra\")]\nmacro_rules! r14_p1_m {\n    () => { 2 };\n}\n\
                    pub fn r14_g() -> u32 { r14_p1_m!(); 3 }\n";
        let seq = r14_sequence(src);
        let bindings = possible_preceding_macro_bindings(&seq, 2, "r14_p1_m");
        // Ascending order: unconditional far slot 0, conditional near slot 1.
        assert_eq!(bindings.providers, vec![0, 1]);
        assert!(bindings.has_unconditional);
    }

    #[test]
    fn r14_p1_1_nearest_unconditional_stops_walk() {
        let src = "macro_rules! r14_p1_m {\n    () => { 1 };\n}\n\
                    macro_rules! r14_p1_m {\n    () => { 2 };\n}\n\
                    #[cfg(feature = \"extra\")]\nmacro_rules! r14_p1_m {\n    () => { 3 };\n}\n\
                    pub fn r14_g() -> u32 { r14_p1_m!(); 4 }\n";
        let seq = r14_sequence(src);
        let bindings = possible_preceding_macro_bindings(&seq, 3, "r14_p1_m");
        // Conditional slot 2 (nearest) then unconditional slot 1 stop; slot 0
        // is definitively shadowed and must not be in the possible set.
        assert_eq!(bindings.providers, vec![1, 2]);
        assert!(bindings.has_unconditional);
    }

    #[test]
    fn r14_p1_1_identical_base_head_conditional_set_is_checker_clean() {
        // Base == head: the full provider set (conditional + unconditional)
        // maps identity and the adjudication must accept.
        let src = "macro_rules! r14_p1_set {\n    () => { 1 };\n}\n\
                   #[cfg(feature = \"extra\")]\nmacro_rules! r14_p1_set {\n    () => { 2 };\n}\n\
                   pub fn r14_p1_g() -> u32 { r14_p1_set!(); 3 }\n";
        let violations = macro_boundary_kept_rank_violations(src, src, None);
        assert!(
            violations.is_empty(),
            "identical conditional provider layout must be clean: {violations:#?}"
        );
    }

    // ------------------------------------------------------------------
    // P1-2: raw identifiers normalize at every boundary/query site.
    // ------------------------------------------------------------------

    #[test]
    fn r14_p1_2_raw_ident_call_normalizes_to_rule_name() {
        assert_eq!(
            r14_names_of_probe("r#stringify!();"),
            vec!["stringify".to_string()]
        );
    }

    #[test]
    fn r14_p1_2_raw_keyword_macro_is_recorded_after_normalization() {
        // `r#if!()` is a genuine macro whose normalized name is the keyword
        // `if`; the keyword denylist applies to the RAW spelling only.
        assert_eq!(r14_names_of_probe("r#if!();"), vec!["if".to_string()]);
        assert_eq!(r14_names_of_probe("r#while!();"), vec!["while".to_string()]);
    }

    #[test]
    fn r14_p1_2_plain_keyword_negation_is_not_a_macro() {
        let names = r14_names_of_probe("if !(true) { let _ = 1; }");
        assert!(
            names.is_empty(),
            "`if !(cond)` is syntax, not a macro: {names:?}"
        );
    }

    #[test]
    fn r14_p1_2_raw_call_resolves_to_plain_macro_rules_binding() {
        let src = "macro_rules! r14_p2_stringify {\n    () => { \"x\" };\n}\n\
                   pub fn r14_p2_f() -> &'static str {\n    let _ = r14_p2_stringify!();\n    \"y\"\n}\n";
        // The call uses the raw spelling of the SAME identifier (no r# needed
        // for a non-keyword name, but exercise the prefix path directly too).
        let raw_src = src.replace("r14_p2_stringify!()", "r#r14_p2_stringify!()");
        let violations = macro_boundary_kept_rank_violations(&raw_src, &raw_src, None);
        assert!(
            violations.is_empty(),
            "raw-identifier call must resolve to the normalized macro_rules binding: {violations:#?}"
        );
    }

    // ------------------------------------------------------------------
    // P1-3: #[macro_use] modules are boundary providers.
    // ------------------------------------------------------------------

    const R14_MU_A: &str = "#[macro_use]\nmod r14_p3_a {\n    macro_rules! r14_p3_m_a {\n        () => { 1 };\n    }\n}\n";
    const R14_MU_B: &str = "#[macro_use]\nmod r14_p3_b {\n    macro_rules! r14_p3_m_b {\n        () => { 2 };\n    }\n}\n";

    #[test]
    fn r14_p1_3_has_macro_use_attr_recognizes_cfg_attr_payload() {
        let file = syn::parse_file(
            "#[cfg_attr(unix, macro_use)]\nmod r14_x {\n    macro_rules! r14_m { () => { 1 } }\n}\n",
        )
        .unwrap();
        let Item::Mod(m) = &file.items[0] else {
            panic!("expected mod")
        };
        let (present, conditional) = has_macro_use_attr(&m.attrs);
        assert!(present);
        assert!(conditional, "cfg_attr-wrapped macro_use is conditional");

        let file2 = syn::parse_file("#[macro_use]\nmod r14_y {}\n").unwrap();
        let Item::Mod(m2) = &file2.items[0] else {
            panic!("expected mod")
        };
        let (present2, conditional2) = has_macro_use_attr(&m2.attrs);
        assert!(present2);
        assert!(!conditional2);
    }

    #[test]
    fn r14_p1_3_swapping_macro_use_modules_fails_zip() {
        let base = format!("{R14_MU_A}{R14_MU_B}pub fn r14_p3_f() {{}}\n");
        let head = format!("{R14_MU_B}{R14_MU_A}pub fn r14_p3_f() {{}}\n");
        let violations = macro_boundary_kept_rank_violations(&base, &head, None);
        assert!(
            violations
                .iter()
                .any(|v| v.message.contains("`#[macro_use]` module")
                    && v.message.contains("crossed a `macro_rules!` boundary")),
            "swapped macro_use module order must fail the sorted zip: {violations:#?}"
        );
    }

    #[test]
    fn r14_p1_3_kept_item_crossing_macro_use_rank_rejected() {
        let base = format!("{R14_MU_A}pub fn r14_p3_f() -> u32 {{ 1 }}\n");
        let head = format!("pub fn r14_p3_f() -> u32 {{ 1 }}\n{R14_MU_A}");
        let violations = macro_boundary_kept_rank_violations(&base, &head, None);
        assert!(
            violations.iter().any(|v| v.message.contains("r14_p3_f")
                && v.message.contains("crossed a `macro_rules!` boundary")),
            "moving a kept item across a macro_use mod must fail rank: {violations:#?}"
        );
    }

    #[test]
    fn r14_p1_3_removing_macro_use_ahead_of_call_rejected() {
        let base =
            format!("{R14_MU_A}pub fn r14_p3_f() -> u32 {{\n    r14_p3_m_a!();\n    2\n}}\n");
        let head = "pub fn r14_p3_f() -> u32 {\n    r14_p3_m_a!();\n    2\n}\n".to_string();
        let violations = macro_boundary_kept_rank_violations(&base, &head, None);
        assert!(
            violations.iter().any(|v| v.message.contains("r14_p3_m_a")
                && (v.message.contains("moved out")
                    || v.message.contains("no preceding macro provider"))),
            "removing the macro_use provider ahead of a call must reject: {violations:#?}"
        );
    }

    #[test]
    fn r14_p1_3_inline_macro_use_extracted_to_out_of_line_pairs_clean() {
        let base =
            format!("{R14_MU_A}pub fn r14_p3_f() -> u32 {{\n    r14_p3_m_a!();\n    2\n}}\n");
        let head = "#[macro_use]\nmod r14_p3_a;\n\n\
                    pub fn r14_p3_f() -> u32 {\n    r14_p3_m_a!();\n    2\n}\n"
            .to_string();
        let violations = macro_boundary_kept_rank_violations(&base, &head, None);
        assert!(
            violations.is_empty(),
            "faithful inline->OOL macro_use extraction with a downstream call must pass: {violations:#?}"
        );
    }

    #[test]
    fn r14_p1_3_dead_macro_use_module_is_not_a_provider() {
        let src = "#[cfg(any())]\n#[macro_use]\nmod r14_p3_dead {\n    macro_rules! r14_p3_dead_m {\n        () => { 1 };\n    }\n}\n\
                    pub fn r14_p3_g() { r14_p3_dead_m!(); }\n";
        let seq = r14_sequence(src);
        assert!(seq[0].cfg_dead);
        assert_eq!(seq[0].kind, BoundaryKind::MacroUseInlineMod);
        let bindings = possible_preceding_macro_bindings(&seq, 1, "r14_p3_dead_m");
        assert!(bindings.providers.is_empty());
    }

    // ------------------------------------------------------------------
    // P1-4a: indirect invocations through macro_rules RHS transcribers.
    // ------------------------------------------------------------------

    #[test]
    fn r14_p1_4a_rhs_scan_finds_indirect_call_and_shadows_self_recursion() {
        let src = "macro_rules! r14_wrap {\n    ($x:expr) => { r14_inner!($x) };\n    () => { r14_wrap!() };\n}\n";
        let file = syn::parse_file(src).unwrap();
        let Item::Macro(rule) = &file.items[0] else {
            panic!("expected macro_rules")
        };
        let names = macro_rules_rhs_invocation_names(rule, "r14_wrap");
        assert!(
            names.contains(&"r14_inner".to_string()),
            "RHS transcriber indirect call must be collected: {names:?}"
        );
        assert!(
            !names.contains(&"r14_wrap".to_string()),
            "direct self-recursion must be shadowed by the rule's own name: {names:?}"
        );

        // A metavariable call `$x!()` is not a real invocation.
        let meta_src = "macro_rules! r14_meta {\n    ($x:ident) => { $x!() };\n}\n";
        let meta_file = syn::parse_file(meta_src).unwrap();
        let Item::Macro(meta_rule) = &meta_file.items[0] else {
            panic!("expected macro_rules")
        };
        let meta_names = macro_rules_rhs_invocation_names(meta_rule, "r14_meta");
        assert!(
            meta_names.is_empty(),
            "metavariable calls must be skipped: {meta_names:?}"
        );
    }

    #[test]
    fn r14_p1_4a_retained_rule_rhs_dependency_on_moved_rule_rejected() {
        let base = "macro_rules! r14_p4_inner {\n    () => { 1 };\n}\n\
                    macro_rules! r14_p4_wrap {\n    () => { r14_p4_inner!(); };\n}\n";
        let head = "macro_rules! r14_p4_wrap {\n    () => { r14_p4_inner!(); };\n}\n";
        let candidate = MacroRetentionCandidate {
            forced_retained: BTreeSet::new(),
            forced_removed: BTreeSet::from([0]),
        };
        let violations = macro_boundary_kept_rank_violations(base, head, Some(&candidate));
        assert!(
            violations
                .iter()
                .any(|v| v.message.contains("r14_p4_inner") && v.message.contains("is moved out")),
            "RHS indirect dependency on the moved inner rule must reject: {violations:#?}"
        );
    }

    #[test]
    fn r14_p1_4a_retained_rule_rhs_with_both_rules_kept_clean() {
        let src = "macro_rules! r14_p4_inner {\n    () => { 1 };\n}\n\
                   macro_rules! r14_p4_wrap {\n    () => { r14_p4_inner!(); };\n}\n";
        let violations = macro_boundary_kept_rank_violations(src, src, None);
        assert!(
            violations.is_empty(),
            "both rules retained identically must pass: {violations:#?}"
        );
    }

    // ------------------------------------------------------------------
    // P1-4b: conservative opaque consumer wildcard pass.
    // ------------------------------------------------------------------

    #[test]
    fn r14_p1_4b_opaque_consumer_classification() {
        let ool = syn::parse_file("mod r14_child;\n").unwrap();
        assert!(item_has_opaque_macro_consumer(&ool.items[0]));

        let inline_plain = syn::parse_file("mod r14_child {\n    fn inner() {}\n}\n").unwrap();
        assert!(!item_has_opaque_macro_consumer(&inline_plain.items[0]));

        let inline_with_ool_grandchild =
            syn::parse_file("mod r14_outer {\n    mod r14_inner;\n}\n").unwrap();
        assert!(item_has_opaque_macro_consumer(
            &inline_with_ool_grandchild.items[0]
        ));

        let include_fn = syn::parse_file("pub fn r14_f() { include!(\"r14_x.rs\"); }\n").unwrap();
        assert!(item_has_opaque_macro_consumer(&include_fn.items[0]));

        let plain_fn = syn::parse_file("pub fn r14_f() { let _ = 1; }\n").unwrap();
        assert!(!item_has_opaque_macro_consumer(&plain_fn.items[0]));
    }

    #[test]
    fn r14_p1_4b_child_mod_before_any_macro_passes() {
        let src = "mod r14_p4_child;\n\
                   macro_rules! r14_p4_m { () => { 1 } }\n\
                   pub fn r14_p4_f() {}\n";
        let violations = macro_boundary_kept_rank_violations(src, src, None);
        assert!(
            violations.is_empty(),
            "child mod preceding all macros has no wildcard names: {violations:#?}"
        );
    }

    #[test]
    fn r14_p1_4b_identical_suffix_duplicate_retained_between_moved_and_child_passes() {
        // Spec shape: m#1 (slot 0) is moved out; identical m#2 (slot 1) is
        // retained and sits between the moved occurrence and `mod child;`.
        let base = "macro_rules! r14_p4_wm {\n    () => { 1 };\n}\n\
                    macro_rules! r14_p4_wm {\n    () => { 1 };\n}\n\
                    mod r14_p4_child;\n";
        let head = "macro_rules! r14_p4_wm {\n    () => { 1 };\n}\n\
                    mod r14_p4_child;\n";
        let candidate = MacroRetentionCandidate {
            forced_retained: BTreeSet::from([1]),
            forced_removed: BTreeSet::from([0]),
        };
        let violations = macro_boundary_kept_rank_violations(base, head, Some(&candidate));
        assert!(
            violations.is_empty(),
            "the retained identical suffix provider keeps the opaque child resolution: {violations:#?}"
        );
    }

    #[test]
    fn r14_p1_4b_macro_moved_ahead_of_unchanged_child_mod_rejected() {
        // Spec conservative rejection: `stringify!` provider moved out of the
        // root while an unchanged out-of-line `mod child;` remains; no
        // retained unconditional shadow.
        let base = "macro_rules! r14_p4_stringify {\n    () => { \"x\" };\n}\n\
                    mod r14_p4_child;\n";
        let head = "mod r14_p4_child;\n";
        let candidate = MacroRetentionCandidate {
            forced_retained: BTreeSet::new(),
            forced_removed: BTreeSet::from([0]),
        };
        let violations = macro_boundary_kept_rank_violations(base, head, Some(&candidate));
        assert!(
            violations
                .iter()
                .any(|v| v.message.contains("opaque macro consumer")
                    && v.message.contains("r14_p4_stringify")),
            "the wildcard pass must conservatively reject the child's lost macro: {violations:#?}"
        );
    }

    // ------------------------------------------------------------------
    // P2-1: macro-argument AST parsing + block-local shadow modeling.
    // ------------------------------------------------------------------

    #[test]
    fn r14_p2_1_live_block_local_rule_shadows_outer_name_in_arg() {
        let names = r14_names_of_probe(
            "assert_eq!({ macro_rules! r14_p2_block_m { () => { 2 }; } r14_p2_block_m!() }, 2);",
        );
        assert!(
            !names.contains(&"r14_p2_block_m".to_string()),
            "the block-local rule must shadow its own call inside the argument: {names:?}"
        );
        assert!(
            names.contains(&"assert_eq".to_string()),
            "outer assert_eq still collected: {names:?}"
        );
    }

    #[test]
    fn r14_p2_1_dead_block_local_rule_does_not_shadow() {
        let names = r14_names_of_probe(
            "assert_eq!({ #[cfg(any())] macro_rules! r14_p2_dead_m { () => { 2 }; } \
             r14_p2_dead_m!() }, 2);",
        );
        assert!(
            names.contains(&"r14_p2_dead_m".to_string()),
            "a provably-dead local rule must not create a shadow; the call is collected: {names:?}"
        );
    }

    #[test]
    fn r14_p2_1_dead_inner_shadow_then_outer_moved_rejected() {
        let base = "macro_rules! r14_p2_outer_m {\n    () => { 9 };\n}\n\
                    pub fn r14_p2_keep() -> u32 {\n    \
                    assert_eq!({ #[cfg(any())] macro_rules! r14_p2_outer_m { () => { 2 }; } \
                    r14_p2_outer_m!() }, 2);\n    1\n}\n";
        let head = "mod moved;\n\n\
                    pub fn r14_p2_keep() -> u32 {\n    \
                    assert_eq!({ #[cfg(any())] macro_rules! r14_p2_outer_m { () => { 2 }; } \
                    r14_p2_outer_m!() }, 2);\n    1\n}\n";
        let candidate = MacroRetentionCandidate {
            forced_retained: BTreeSet::new(),
            forced_removed: BTreeSet::from([0]),
        };
        let violations = macro_boundary_kept_rank_violations(base, head, Some(&candidate));
        assert!(
            violations.iter().any(|v| v.message.contains("r14_p2_outer_m")
                && v.message.contains("is moved out")),
            "dead inner rule leaves the call bound to the moved outer macro: {violations:#?}"
        );
    }

    #[test]
    fn r14_p2_1_live_inner_shadow_makes_outer_m_extraction_clean() {
        let base = "macro_rules! r14_p2_outer_m {\n    () => { 9 };\n}\n\
                    pub fn r14_p2_keep() -> u32 {\n    \
                    assert_eq!({ macro_rules! r14_p2_outer_m { () => { 2 }; } \
                    r14_p2_outer_m!() }, 2);\n    1\n}\n";
        let head = "mod moved;\n\n\
                    pub fn r14_p2_keep() -> u32 {\n    \
                    assert_eq!({ macro_rules! r14_p2_outer_m { () => { 2 }; } \
                    r14_p2_outer_m!() }, 2);\n    1\n}\n";
        let candidate = MacroRetentionCandidate {
            forced_retained: BTreeSet::new(),
            forced_removed: BTreeSet::from([0]),
        };
        let violations = macro_boundary_kept_rank_violations(base, head, Some(&candidate));
        assert!(
            violations.is_empty(),
            "a live block-local shadow means the unused outer macro may move: {violations:#?}"
        );
    }

    #[test]
    fn r14_p2_1_deeply_nested_groups_terminate() {
        let mut body = String::from("r14_p2_deep!()");
        for _ in 0..100 {
            body = format!("({body})");
        }
        body.push(';');
        let names = r14_names_of_probe(&body);
        assert!(
            names.contains(&"r14_p2_deep".to_string()),
            "deep nesting still reaches the call: {names:?}"
        );
    }

    // ------------------------------------------------------------------
    // Codex High R14 P1-5: symlink / gitlink activation through the
    // non-regular head tree mode map.
    // ------------------------------------------------------------------

    /// Minimal valid function move used by the P1-5 fixtures: the moved body
    /// `r14_p1_5_moved_fn` lands in the added `src/moved.rs`; the head keeps
    /// an unrelated `r14_p1_5_keep` and wires `mod moved;`. When
    /// `with_dormant_mod` is true the head ALSO declares `mod dormant;`, the
    /// new activation the R14 P1-5 gate must reject when the head tree maps
    /// the dormant path to a non-regular mode.
    fn r14_p1_5_fixture(with_dormant_mod: bool) -> (String, String, String) {
        let base = "pub fn r14_p1_5_moved_fn() -> u32 {\n    42\n}\n\n\
                    pub fn r14_p1_5_keep() -> u32 {\n    7\n}\n"
            .to_string();
        let mut head = String::from("mod moved;\n");
        if with_dormant_mod {
            head.push_str("mod dormant;\n");
        }
        head.push_str("\npub fn r14_p1_5_keep() -> u32 {\n    7\n}\n");
        let moved = "pub fn r14_p1_5_moved_fn() -> u32 {\n    42\n}\n".to_string();
        (base, head, moved)
    }

    #[test]
    fn r14_p1_5_matching_nonregular_entry_exact_and_ancestor() {
        let mut modes = BTreeMap::new();
        modes.insert("src/dormant.rs".to_string(), "120000".to_string());
        modes.insert("src/dormant".to_string(), "120000".to_string());
        modes.insert("sub/link".to_string(), "160000".to_string());

        // Exact symlink-file candidate.
        let hit = matching_nonregular_entry("src/dormant.rs", &modes).expect("exact hit");
        assert_eq!(hit, ("src/dormant.rs", "120000"));
        // Candidates inside a symlinked directory resolve via the ancestor.
        let hit = matching_nonregular_entry("src/dormant/mod.rs", &modes)
            .expect("ancestor hit for mod.rs");
        assert_eq!(hit, ("src/dormant", "120000"));
        let hit = matching_nonregular_entry("src/dormant/helper.rs", &modes)
            .expect("ancestor hit for helper.rs");
        assert_eq!(hit, ("src/dormant", "120000"));
        // A gitlink ancestor is reported with its own mode.
        let hit = matching_nonregular_entry("sub/link/crate.rs", &modes).expect("gitlink hit");
        assert_eq!(hit, ("sub/link", "160000"));
        // Unrelated candidates (including prefix look-alikes) miss.
        assert!(matching_nonregular_entry("src/other.rs", &modes).is_none());
        assert!(matching_nonregular_entry("src/dormantx.rs", &modes).is_none());
        assert!(matching_nonregular_entry("sub/linkage.rs", &modes).is_none());
    }

    #[test]
    fn r14_p1_5_symlink_file_activation_rejected_with_mode_map() {
        let (base, head, moved) = r14_p1_5_fixture(true);

        // Legacy entry (no mode map) keeps the historical permissive behavior:
        // the extraction itself is clean and the omitted symlink is invisible
        // to the regular-only tree.
        let tree_paths: Vec<String> = vec!["src/lib.rs".to_string(), "src/moved.rs".to_string()];
        let added = [("src/moved.rs", moved.as_str())];
        let legacy = verify_pure_move_with_context(
            "src/lib.rs",
            &base,
            &head,
            &added,
            Some(&tree_paths),
            None,
        );
        assert!(
            legacy.ok,
            "without the mode map the valid extraction must pass (gate is opt-in): \
             {:#?}",
            legacy.violations
        );

        // An empty map is equivalent to having no non-regular entries.
        let empty = r14_p1_5_run(&base, &head, &moved, Some(&BTreeMap::new()));
        assert!(
            empty.ok,
            "empty nonregular map must not reject: {:#?}",
            empty.violations
        );

        // The unchanged 120000 symlink `src/dormant.rs` activated by the new
        // `mod dormant;` is rejected with a path+mode violation.
        let mut modes = BTreeMap::new();
        modes.insert("src/dormant.rs".to_string(), "120000".to_string());
        let report = r14_p1_5_run(&base, &head, &moved, Some(&modes));
        assert!(
            !report.ok,
            "symlink-file activation must be rejected: {report:?}"
        );
        let violation = report
            .violations
            .iter()
            .find(|v| v.location == "src/dormant.rs" && v.message.contains("120000"))
            .expect("a P1-5 violation anchored at the symlink candidate");
        assert!(
            violation.message.contains("symlink"),
            "message must classify the mode: {}",
            violation.message
        );
        assert!(
            violation.message.contains("src/dormant.rs"),
            "message must name the candidate path: {}",
            violation.message
        );
    }

    #[test]
    fn r14_p1_5_symlinked_directory_activation_rejected_via_ancestor() {
        let (base, head, moved) = r14_p1_5_fixture(true);
        // `src/dormant` is itself a 120000 symlink to a directory (or a
        // 160000 gitlink); the declaration resolves to `src/dormant/mod.rs`,
        // which matches through the ancestor prefix.
        for (mode, kind) in [("120000", "symlink"), ("160000", "gitlink")] {
            let mut modes = BTreeMap::new();
            modes.insert("src/dormant".to_string(), mode.to_string());
            let report = r14_p1_5_run(&base, &head, &moved, Some(&modes));
            assert!(
                !report.ok,
                "{kind} directory activation must be rejected: {report:?}"
            );
            let violation = report
                .violations
                .iter()
                .find(|v| {
                    v.location == "src/dormant/mod.rs"
                        && v.message.contains("src/dormant")
                        && v.message.contains(mode)
                })
                .unwrap_or_else(|| {
                    panic!(
                        "expected ancestor-prefix {kind} violation: {:#?}",
                        report.violations
                    )
                });
            assert!(
                violation.message.contains(kind),
                "message must classify {kind}: {}",
                violation.message
            );
        }
    }

    #[test]
    fn r14_p1_5_symlink_entry_without_activating_mod_is_clean() {
        // The non-regular map is consulted only at declaration resolution
        // sites: an unchanged symlink that no head `mod` declaration reaches
        // must not veto an otherwise valid move.
        let (base, head_no_dormant, moved) = r14_p1_5_fixture(false);
        let mut modes = BTreeMap::new();
        modes.insert("src/dormant.rs".to_string(), "120000".to_string());
        modes.insert("src/dormant".to_string(), "120000".to_string());
        let report = r14_p1_5_run(&base, &head_no_dormant, &moved, Some(&modes));
        assert!(
            report.ok,
            "unactivated symlink entries must not reject the move: {:#?}",
            report.violations
        );
    }

    // ------------------------------------------------------------------
    // Codex High R14 P2-2: an INLINE `#[path = "fixtures.rs"]` block uses
    // the spelling as a child-module DIRECTORY even with a `.rs` suffix.
    // ------------------------------------------------------------------

    #[test]
    fn r14_p2_2_inline_path_rs_suffix_is_directory_base() {
        // The virtual declaring file for the inline block is always
        // `<joined>/mod.rs`; the `.rs`-suffixed spelling is a directory
        // name component, NOT an explicit file.
        let virtual_decl =
            inline_virtual_declaring("src/lib.rs", "inner", Some("fixtures.rs"), None, false);
        assert_eq!(virtual_decl, "src/fixtures.rs/mod.rs");
        assert!(
            !virtual_declaring_is_explicit_file(&virtual_decl),
            "the `<path>/mod.rs` virtual declaring must use ordinary directory \
             resolution, not the explicit-file parent rule"
        );

        // The inline block's pathless `mod helper;` resolves inside that
        // directory: `src/fixtures.rs/helper.rs` (+ the `helper/mod.rs`
        // alternative). This is the rustc-verified geometry.
        let candidates = resolve_mod_candidates_with_roots(&virtual_decl, "helper", None, None)
            .expect("pathless child candidates");
        assert_eq!(
            candidates,
            vec![
                "src/fixtures.rs/helper.rs".to_string(),
                "src/fixtures.rs/helper/mod.rs".to_string(),
            ]
        );

        // Contrast: the OLD buggy explicit-file branch would have treated
        // `src/fixtures.rs` as a loaded file with force-parent resolution and
        // sent `helper` to the decoy `src/helper.rs`. The explicit-loaded
        // resolver still models that genuine OOL `#[path = "x.rs"] mod x;`
        // geometry and must keep working.
        let decoy_geometry =
            resolve_mod_candidates_explicit_loaded("src/fixtures.rs", "helper", None, None)
                .expect("explicit-loaded child candidates");
        assert_eq!(
            decoy_geometry,
            vec!["src/helper.rs".to_string(), "src/helper/mod.rs".to_string(),],
            "the force-parent rule remains correct for a genuine explicit \
             non-mod.rs OUT-OF-LINE load"
        );

        // A genuine out-of-line explicit path is a single file candidate and
        // is NOT routed through inline_virtual_declaring.
        let ool = resolve_mod_candidates("src/lib.rs", "test_alias", Some("helper.rs"))
            .expect("OOL explicit candidate");
        assert_eq!(ool, vec!["src/helper.rs".to_string()]);

        // The classifier itself still recognizes real explicit file spellings
        // (used by the OOL force state machinery and inline pairing).
        assert!(virtual_declaring_is_explicit_file("src/custom/loader.rs"));
        assert!(!virtual_declaring_is_explicit_file("src/inner/mod.rs"));
        assert!(!virtual_declaring_is_explicit_file("mod.rs"));

        // The move-verifier's explicit-path policy rejects lexical `..`
        // segments (fail-closed; the audit walker in main.rs has its own
        // collected-key-filtered normalization), so such a spelling falls back
        // to the conventional `<module_dir>/<name>/mod.rs` virtual declaring.
        let climb = inline_virtual_declaring("src/lib.rs", "inner", Some("../custom"), None, false);
        assert_eq!(climb, "src/inner/mod.rs");
        let no_attr = inline_virtual_declaring("src/lib.rs", "inner", None, None, false);
        assert_eq!(no_attr, "src/inner/mod.rs");
    }
}

#[cfg(test)]
mod r15_move_check_unit_tests {
    //! Codex High R15 (PR #409, R14 review) regression tests closing the six
    //! P1 findings plus the F7 frame-removal P2:
    //! - F1: `#[macro_use]` modules count as retained macro boundaries in
    //!   `base_retained_before` (kept inline/OOL slots and in-place extractions).
    //! - F2: a faithful inline -> out-of-line `#[macro_use]` extraction copies
    //!   the verified published set onto the head sequence entry.
    //! - F3: macro-RHS dependency closures are adjudicated at the kept call
    //!   site (RHS calls resolve at the outer rule's call site).
    //! - F4: `include!` inside a kept inline module is an opaque consumer.
    //! - F5: raw identifiers (`r#type`) map to the filesystem name `type`.
    //! - F7: a conditional duplicate frame insert must not erase an earlier
    //!   definite same-name binding.
    use super::*;

    use super::d_slim_support::boundary_sequence as r15_sequence;
    use super::d_slim_support::probe_macro_names as r15_probe_names;
    use super::d_slim_support::run_lib_ctx as r15_pipeline;

    fn r15_violation_text(report: &MoveCheckReport) -> String {
        report
            .violations
            .iter()
            .map(|v| v.message.clone())
            .collect::<Vec<_>>()
            .join("\n")
    }

    // ------------------------------------------------------------------
    // F1: retained `#[macro_use]` modules contribute to retained rank.
    // ------------------------------------------------------------------

    #[test]
    fn r15_f1_kept_macro_use_module_counts_as_retained_rank_pass() {
        // Exact R15 F1 MUST-PASS fixture: the `#[macro_use] mod macros`
        // boundary stays verbatim in the head at the same slot; the following
        // `fn f` (which calls the published rule) moves verbatim into
        // `src/moved.rs` reached by `mod moved;` placed AFTER macros.
        let base = r"#[macro_use] mod r15_f1_macros {
    macro_rules! r15_f1_m {
        () => { 1 };
    }
}

fn r15_f1_f() -> u32 {
    r15_f1_m!()
}
";
        let head = r"#[macro_use] mod r15_f1_macros {
    macro_rules! r15_f1_m {
        () => { 1 };
    }
}

mod r15_f1_moved;
";
        let moved = "fn r15_f1_f() -> u32 {\n    r15_f1_m!()\n}\n";
        let report = r15_pipeline(
            base,
            head,
            &[("src/r15_f1_moved.rs", moved)],
            &["src/lib.rs", "src/r15_f1_moved.rs"],
        );
        assert!(
            report.ok,
            "a function moved after a kept #[macro_use] module must pass: {}",
            r15_violation_text(&report)
        );
    }

    #[test]
    fn r15_f1_mod_before_macro_use_control_rejects_precise_rank_message() {
        // Control: `mod moved;` is placed BEFORE the kept macro-use boundary in
        // the head, so the moved file's root rank is 0 while the item's
        // retained rank is 1. The containment gate must name `retained rank 1`
        // and head ranks `[0]` (pre-F1 only the cumulative equation fired with
        // the wrong retained count 0).
        let base = r"#[macro_use] mod r15_f1c_macros {
    macro_rules! r15_f1c_m {
        () => { 1 };
    }
}

fn r15_f1c_f() -> u32 {
    r15_f1c_m!()
}
";
        let head = r"mod r15_f1c_moved;

#[macro_use] mod r15_f1c_macros {
    macro_rules! r15_f1c_m {
        () => { 1 };
    }
}
";
        let moved = "fn r15_f1c_f() -> u32 {\n    r15_f1c_m!()\n}\n";
        let report = r15_pipeline(
            base,
            head,
            &[("src/r15_f1c_moved.rs", moved)],
            &["src/lib.rs", "src/r15_f1c_moved.rs"],
        );
        assert!(
            !report.ok,
            "reordered mod before the macro boundary must reject"
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| { v.message.contains("retained rank 1") && v.message.contains("[0]") }),
            "the containment violation must state retained rank 1 vs head [0]: {}",
            r15_violation_text(&report)
        );
    }

    #[test]
    fn r15_f1_extracted_macro_use_module_with_co_moved_fn_pass() {
        // F1 clause (c): the macro-use inline module is itself extracted in
        // place to `src/r15_f1x_macros.rs` (head `#[macro_use] mod ...;` at the
        // same boundary slot) while the downstream `fn` moves to a sibling
        // `src/r15_f1x_moved.rs`. The extracted macro-use slot still counts as
        // a retained boundary for the co-moved function's rank.
        let base = r"#[macro_use] mod r15_f1x_macros {
    macro_rules! r15_f1x_m {
        () => { 1 };
    }
}

fn r15_f1x_f() -> u32 {
    r15_f1x_m!()
}
";
        let head = r"#[macro_use] mod r15_f1x_macros;

mod r15_f1x_moved;
";
        let macros_file = "macro_rules! r15_f1x_m {\n    () => { 1 };\n}\n";
        let moved_file = "fn r15_f1x_f() -> u32 {\n    r15_f1x_m!()\n}\n";
        let report = r15_pipeline(
            base,
            head,
            &[
                ("src/r15_f1x_macros.rs", macros_file),
                ("src/r15_f1x_moved.rs", moved_file),
            ],
            &[
                "src/lib.rs",
                "src/r15_f1x_macros.rs",
                "src/r15_f1x_moved.rs",
            ],
        );
        assert!(
            report.ok,
            "in-place macro-use extraction plus a downstream fn move must pass: {}",
            r15_violation_text(&report)
        );
    }

    // ------------------------------------------------------------------
    // F2: faithful macro-use extraction keeps the exact provider set.
    // ------------------------------------------------------------------

    #[test]
    fn r15_f2_extracted_macro_use_provider_set_is_exact() {
        // Exact R15 F2 reproducer: an older top-level `macro_rules! m { 0 }`
        // is shadowed by the rule inside `#[macro_use] mod macros { m { 1 } }`;
        // the kept `fn f` calls `m!()`. Extracting `macros` verbatim to an
        // out-of-line declaration must NOT make the head walk include the older
        // top-level provider.
        let base = "macro_rules! r15_f2_m {\n    () => { 0 };\n}\n\
                    #[macro_use] mod r15_f2_macros {\n    \
                    macro_rules! r15_f2_m {\n        () => { 1 };\n    }\n}\n\
                    fn r15_f2_f() -> u32 { r15_f2_m!() }\n";
        let head = "macro_rules! r15_f2_m {\n    () => { 0 };\n}\n\
                    #[macro_use] mod r15_f2_macros;\n\
                    fn r15_f2_f() -> u32 { r15_f2_m!() }\n";
        let violations = macro_boundary_kept_rank_violations(base, head, None);
        assert!(
            violations.is_empty(),
            "faithful #[macro_use] extraction must preserve the exact provider set: {violations:#?}"
        );
    }

    // ------------------------------------------------------------------
    // F3: call-site RHS dependency closure.
    // ------------------------------------------------------------------

    #[test]
    fn r15_f3_callsite_rhs_dep_moved_out_rejected() {
        // Exact R15 F3 reproducer: `wrap!`'s RHS calls `r15_p3_stringify!`;
        // the stringify rule is defined AFTER wrap and BEFORE the kept call
        // site `f`. Moving stringify into a plain sibling module changes f's
        // expansion; adjudicating wrap's RHS only at wrap's definition site
        // (where stringify is not yet preceding) misses it. The call-site
        // closure must name the moved dependency.
        let base = "macro_rules! r15_p3_wrap {\n    () => { r15_p3_stringify!(token) };\n}\n\
                    macro_rules! r15_p3_stringify {\n    ($t:tt) => { \"local\" };\n}\n\
                    fn r15_p3_f() -> &'static str { r15_p3_wrap!() }\n";
        let head = "macro_rules! r15_p3_wrap {\n    () => { r15_p3_stringify!(token) };\n}\n\
                    mod r15_p3_moved;\n\
                    fn r15_p3_f() -> &'static str { r15_p3_wrap!() }\n";
        let violations = macro_boundary_kept_rank_violations(base, head, None);
        assert!(
            violations.iter().any(|v| {
                v.message.contains("r15_p3_stringify") && v.message.contains("moved out")
            }),
            "the call-site RHS closure must reject the moved stringify dependency: {violations:#?}"
        );
    }

    #[test]
    fn r15_f3_callsite_rhs_dep_identical_layout_clean() {
        let src = "macro_rules! r15_p3b_wrap {\n    () => { r15_p3b_stringify!(token) };\n}\n\
                   macro_rules! r15_p3b_stringify {\n    ($t:tt) => { \"local\" };\n}\n\
                   fn r15_p3b_f() -> &'static str { r15_p3b_wrap!() }\n";
        let violations = macro_boundary_kept_rank_violations(src, src, None);
        assert!(
            violations.is_empty(),
            "identical layout with the full RHS dependency chain must be clean: {violations:#?}"
        );
    }

    // ------------------------------------------------------------------
    // F4: include! inside an inline module is an opaque consumer.
    // ------------------------------------------------------------------

    #[test]
    fn r15_f4_include_inside_inline_mod_is_opaque_consumer() {
        let include_inline = syn::parse_file("mod r15_p4_kept { include!(\"payload.inc\"); }\n")
            .expect("include inline mod parses");
        assert!(
            item_has_opaque_macro_consumer(&include_inline.items[0]),
            "an inline module containing include! must be an opaque macro consumer"
        );

        let plain_inline =
            syn::parse_file("mod r15_p4_plain { fn x() {} }\n").expect("plain inline mod parses");
        assert!(
            !item_has_opaque_macro_consumer(&plain_inline.items[0]),
            "a plain inline module without include/OOL children is not opaque"
        );

        let include_fn =
            syn::parse_file("fn r15_p4_f() { include!(\"x.inc\"); }\n").expect("include fn parses");
        assert!(item_has_opaque_macro_consumer(&include_fn.items[0]));
    }

    #[test]
    fn r15_f4_include_inline_mod_sweeps_preceding_macro_reject() {
        // Exact R15 F4 fixture: the kept inline module's `include!` escapes
        // the old predicate (which only looked for out-of-line child mods).
        // The wildcard sweep must adjudicate the preceding stringify provider
        // that was moved into `mod r15_p4_moved;`.
        let base = "macro_rules! r15_p4_stringify {\n    () => { \"x\" };\n}\n\
                    mod r15_p4_kept {\n    include!(\"payload.inc\");\n}\n";
        let head = "mod r15_p4_moved;\n\
                    mod r15_p4_kept {\n    include!(\"payload.inc\");\n}\n";
        let violations = macro_boundary_kept_rank_violations(base, head, None);
        assert!(
            violations.iter().any(|v| {
                v.message.contains("opaque macro consumer")
                    && v.message.contains("r15_p4_stringify")
            }),
            "the include-bearing inline module must sweep the moved preceding macro: {violations:#?}"
        );
    }

    // ------------------------------------------------------------------
    // F5: raw module identifiers resolve through the filesystem name.
    // ------------------------------------------------------------------

    #[test]
    fn r15_f5_raw_ident_module_uses_fs_name_candidates() {
        assert_eq!(
            resolve_mod_candidates("src/lib.rs", "r#type", None).expect("raw mod candidates"),
            vec!["src/type.rs".to_string(), "src/type/mod.rs".to_string()],
            "pathless raw ident `r#type` must probe `type.rs` / `type/mod.rs`"
        );
        assert_eq!(
            resolve_mod_candidates_explicit_loaded("src/custom/loader.rs", "r#type", None, None)
                .expect("explicit-loaded raw candidates"),
            vec![
                "src/custom/type.rs".to_string(),
                "src/custom/type/mod.rs".to_string()
            ],
            "force-parent raw ident resolution must strip r#"
        );
        assert_eq!(
            inline_virtual_declaring("src/lib.rs", "r#type", None, None, false),
            "src/type/mod.rs",
            "inline virtual declaring base must use the raw ident's FS name"
        );
        // The raw spelling remains intact in the boundary/label surface.
        let seq = r15_sequence("mod r#type;\n");
        assert_eq!(
            seq[0].mod_info.as_ref().map(|m| m.name.as_str()),
            Some("r#type"),
            "header/mod identity keeps the raw identifier spelling"
        );
    }

    // ------------------------------------------------------------------
    // F7 (P2): conditional duplicate frame insert must not erase a definite
    // earlier same-name binding.
    // ------------------------------------------------------------------

    #[test]
    fn r15_f7_gated_duplicate_does_not_erase_definite_block_shadow() {
        let names = r15_probe_names(
            "macro_rules! r15_p7_m {\n        () => { 1 };\n    }\n\
             #[cfg(unix)]\n    macro_rules! r15_p7_m {\n        () => { 2 };\n    }\n\
             r15_p7_m!();",
        );
        assert!(
            !names.contains(&"r15_p7_m".to_string()),
            "the earlier definite rule must survive the conditional duplicate \
             insert/cleanup so the trailing call stays shadowed: {names:?}"
        );
    }

    #[test]
    fn r15_f7_gated_first_still_collects_trailing_call() {
        let names = r15_probe_names(
            "#[cfg(unix)]\n    macro_rules! r15_p7_gated {\n        () => { 2 };\n    }\n\
             r15_p7_gated!();",
        );
        assert_eq!(
            names,
            vec!["r15_p7_gated".to_string()],
            "a conditional-only local rule is popped after its RHS scan, so the \
             trailing sibling call is collected: {names:?}"
        );
    }
}

#[cfg(test)]
mod audit47_move_check_tests {
    use super::*;

    fn fn_attrs(src: &str) -> Vec<Attribute> {
        syn::parse_str::<syn::ItemFn>(src).expect("fn parses").attrs
    }

    #[test]
    fn sc6_raw_identifier_attributes_are_recognized() {
        let attrs = fn_attrs("#[r#cfg(any())] fn f() {}");
        assert!(has_any_cfg_attr(&attrs), "raw r#cfg must be a gate");
        assert!(
            cfg_is_provably_false(&attrs),
            "raw r#cfg(any()) must be provably false"
        );

        let item: syn::ItemMod = syn::parse_str("#[r#path = \"x.rs\"] mod m;").expect("mod parses");
        assert_eq!(extract_path_attr(&item.attrs).as_deref(), Some("x.rs"));

        let raw_cfg_attr: syn::ItemMod =
            syn::parse_str("#[r#cfg_attr(all(), path = \"x.rs\")] mod m;").expect("mod parses");
        assert!(
            module_attrs_contain_cfg_attr_path(&raw_cfg_attr.attrs),
            "raw cfg_attr path hijack must be detected"
        );

        let raw_macro_use: syn::ItemMod =
            syn::parse_str("#[r#cfg_attr(all(), r#macro_use)] mod m {}")
                .expect("raw macro_use mod parses");
        assert!(
            has_macro_use_attr(&raw_macro_use.attrs).0,
            "raw cfg_attr(macro_use) must be recognized"
        );
    }

    #[test]
    fn sc7_inline_macro_use_mod_increments_boundary_rank() {
        let source = "mod outer { #[macro_use] mod a {} mod b; }";
        let file = syn::parse_file(source).expect("source parses");
        let Item::Mod(outer) = &file.items[0] else {
            panic!("outer module");
        };
        let (_, content) = outer.content.as_ref().expect("inline content");
        let (child_mods, _) = classify_inline_children(source, content);
        let b = child_mods
            .iter()
            .find(|m| m.name == "b")
            .expect("mod b child decl");
        assert_eq!(
            b.macro_rank, 1,
            "#[macro_use] inline module must increment boundary rank"
        );
    }

    #[test]
    fn sc9_empty_cfg_attr_does_not_panic_in_macro_use_walk() {
        let meta: Meta = syn::parse_str("cfg_attr()").expect("empty cfg_attr parses");
        assert!(!meta_contains_macro_use(&meta));
        let meta_attr: Meta =
            syn::parse_str("r#cfg_attr(all(), r#macro_use)").expect("raw cfg_attr parses");
        assert!(meta_contains_macro_use(&meta_attr));
    }
}
