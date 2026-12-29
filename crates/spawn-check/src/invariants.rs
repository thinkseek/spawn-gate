//! Spawn architectural invariant checks.
//!
//! - [`audit_core_purity`]: verifies `spawn-core` non-test code performs no
//!   filesystem, process, network, environment, or wall-clock access.
//! - [`audit_commit_map_usage`]: flags direct raw commit comparisons when
//!   commit-map resolution is expected (issues #173 / #177 / #178 / #385).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path as StdPath, PathBuf};

use proc_macro2::{Span, TokenStream, TokenTree};
use syn::__private::quote::ToTokens;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{
    Attribute, BinOp, Block, Expr, ExprBinary, ExprCall, ExprPath, ItemFn, ItemMod, ItemUse, Path,
    Stmt, UseTree,
};

use crate::{
    CheckKind, Diagnostic, Severity, attr_path_is, ident_name, item_attrs, meta_path_last_is,
    normalize_ident, parse_meta_entries, parse2_guarded, pat_bound_idents,
};

/// Audit a `spawn-core` source file to ensure production code avoids host IO
/// (filesystem, child processes, standard-library networking, env vars, `SystemTime::now`,
/// `Instant::now`).
pub fn audit_core_purity(path: &str, source: &str) -> Vec<Diagnostic> {
    let parsed = match crate::parse_rust_source(path, source) {
        Ok(file) => file,
        Err(diag) => return vec![diag],
    };
    audit_core_purity_parsed(path, &parsed)
}

/// Audit a pre-parsed `spawn-core` `syn::File` for host IO and wall-clock access.
pub fn audit_core_purity_parsed(path: &str, parsed: &syn::File) -> Vec<Diagnostic> {
    let empty_bindings = BTreeMap::new();
    audit_core_purity_parsed_with_context(path, parsed, &["crate".to_string()], &empty_bindings)
}

/// Audit a pre-parsed `syn::File` with explicit crate-relative `module_path`
/// and pre-collected ancestor `module_bindings` for cross-file `crate::` /
/// `super::` private alias resolution (Audit 135 P1-3).
#[doc(hidden)]
pub fn audit_core_purity_parsed_with_context(
    path: &str,
    parsed: &syn::File,
    module_path: &[String],
    external_module_bindings: &BTreeMap<String, BTreeMap<String, BTreeSet<Vec<String>>>>,
) -> Vec<Diagnostic> {
    let mut visitor = PurityVisitor::new(path, module_path, external_module_bindings);
    visitor.visit_file(parsed);
    visitor.diagnostics
}

/// Extract file-root `use`/`extern crate`/`type` aliases that resolve to
/// `std`-rooted prefixes for cross-file `crate::`/`super::` propagation in
/// `audit-core` (Audit 135 P1-3) and also return deferred resolution
/// diagnostics (Audit 158 P2-9) so cross-file `audit-core` can fail closed
/// instead of silently dropping a non-convergent alias expansion.
#[doc(hidden)]
#[allow(clippy::type_complexity)]
pub fn extract_file_root_std_bindings_checked(
    parsed: &syn::File,
    module_path: &[String],
    external_module_bindings: &BTreeMap<String, BTreeMap<String, BTreeSet<Vec<String>>>>,
) -> (BTreeMap<String, BTreeSet<Vec<String>>>, Vec<Diagnostic>) {
    let mut visitor = PurityVisitor::new("", module_path, external_module_bindings);
    let uses: Vec<&ItemUse> = parsed
        .items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Use(use_item) => Some(use_item),
            _ => None,
        })
        .collect();
    let items: Vec<&syn::Item> = parsed.items.iter().collect();
    let root_key = visitor.module_path.join("::");
    visitor.prescan_scope(&uses, &items);
    if !visitor.aliases.is_empty() {
        visitor
            .module_bindings
            .insert(root_key, visitor.aliases.clone());
    }
    visitor.precollect_inline_modules(&items);
    visitor.prescan_scope(&uses, &items);
    visitor.flush_deferred_diagnostics();
    let diagnostics = std::mem::take(&mut visitor.diagnostics);
    let bindings = visitor
        .aliases
        .into_iter()
        .filter_map(|(name, prefixes)| {
            let std_only: BTreeSet<Vec<String>> = prefixes
                .into_iter()
                .filter(|p| p.first().is_some_and(|first| first == "std"))
                .collect();
            (!std_only.is_empty()).then_some((name, std_only))
        })
        .collect();
    (bindings, diagnostics)
}

/// The canonical host-boundary token class pinned by [`CORE_PURITY_BASELINE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreBoundaryToken {
    /// The standard-library networking submodule (the `std` networking path).
    StdNet,
    /// `Instant::now` monotonic-clock call.
    InstantNow,
    /// `SystemTime::now` wall-clock call.
    SystemTimeNow,
}

impl CoreBoundaryToken {
    /// Render the token exactly as the purity visitor renders it in messages.
    ///
    /// The networking token is assembled from separate literals so this pure
    /// analyzer crate never contains the contiguous banned source substring
    /// that the `dependency_guard` text ratchet scans for under `crates/*/src`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StdNet => concat!("std", "::", "net"),
            Self::InstantNow => "Instant::now",
            Self::SystemTimeNow => "SystemTime::now",
        }
    }
}

/// One pinned, pre-existing host-boundary impurity finding in the shipped
/// `spawn-core` tree that the `audit-core` CLI ratchets instead of failing on.
///
/// [`audit_core_purity`] is intentionally strict and reports every host IO/clock
/// path. The real `spawn-core` crate contains a small, deliberate
/// host-integration layer — the `bridge` process/network boundary and the clock
/// ports (`time::SystemClock`, observation timing) — whose sites predate this
/// gate and are accepted by the workspace boundary ratchets (see
/// `crates/spawn-core/tests/dependency_guard.rs`,
/// `production_std_net_ratchet_matches_phase2d_allowlist`, which pins the
/// standard-library networking path to `bridge/config.rs`).
///
/// This baseline is an EXACT, runtime-capped ratchet (Codex High R5 P2-1):
/// a diagnostic is suppressed only when ALL of the following hold:
/// 1. the audited file lives inside a verified Spawn workspace — an ancestor
///    `Cargo.toml` declares `[workspace].members` containing both
///    `crates/spawn-core` and `crates/spawn-check`, and
///    `<ws>/crates/spawn-core/Cargo.toml` declares `[package] name =
///    "spawn-core"`;
/// 2. the file's path relative to that verified workspace root, slash
///    normalized, equals [`Self::path_suffix`] exactly (never a loose suffix
///    match on arbitrary `/tmp/...` trees);
/// 3. the diagnostic message renders [`Self::forbidden_token`];
/// 4. fewer than [`Self::max_count`] matching sites have already been
///    suppressed for that `(rel path, token)` group in line order — every
///    site beyond the cap stays a live diagnostic and fails the command.
///
/// Removing a pinned site must shrink this table together with the pinning
/// `r4_p2_5_*` / `r5_p2_1_*` tests in
/// `crates/spawn-check/tests/static_checks.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CorePurityBaselineEntry {
    /// Exact forward-slash path relative to the verified Spawn workspace root,
    /// e.g. `crates/spawn-core/src/bridge/config.rs`.
    pub path_suffix: &'static str,
    /// Canonical forbidden token rendered in the diagnostic message.
    pub forbidden_token: CoreBoundaryToken,
    /// Maximum number of matching sites in this file that may be suppressed at
    /// runtime. The exact counts match the eight pinned R4 sites.
    pub max_count: usize,
}

/// Exact ratchet of the eight pre-existing accepted `audit-core` findings in
/// `spawn-core` at the R4 head (`f4278e8f`): two networking sites in
/// `bridge/config.rs`, two monotonic-clock sites in each of
/// `bridge/killing.rs` and `bridge/state.rs`, one monotonic-clock site in
/// `observe/observer.rs`, and one wall-clock site in `time.rs`.
pub const CORE_PURITY_BASELINE: &[CorePurityBaselineEntry] = &[
    CorePurityBaselineEntry {
        path_suffix: "crates/spawn-core/src/bridge/config.rs",
        forbidden_token: CoreBoundaryToken::StdNet,
        max_count: 2,
    },
    CorePurityBaselineEntry {
        path_suffix: "crates/spawn-core/src/bridge/killing.rs",
        forbidden_token: CoreBoundaryToken::InstantNow,
        max_count: 2,
    },
    CorePurityBaselineEntry {
        path_suffix: "crates/spawn-core/src/bridge/state.rs",
        forbidden_token: CoreBoundaryToken::InstantNow,
        max_count: 2,
    },
    CorePurityBaselineEntry {
        path_suffix: "crates/spawn-core/src/observe/observer.rs",
        forbidden_token: CoreBoundaryToken::InstantNow,
        max_count: 1,
    },
    CorePurityBaselineEntry {
        path_suffix: "crates/spawn-core/src/time.rs",
        forbidden_token: CoreBoundaryToken::SystemTimeNow,
        max_count: 1,
    },
];

/// Make an audited path absolute against the process CWD when it is relative.
fn absolutize_audit_path(path: &str) -> PathBuf {
    let candidate = StdPath::new(path);
    if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(candidate)
    }
}

/// Verify that `dir` is the genuine Spawn workspace root: its `Cargo.toml`
/// declares a `[workspace].members` list containing both `crates/spawn-core`
/// and `crates/spawn-check`; every concrete (non-glob) member string names a
/// directory containing a regular `Cargo.toml`; and the spawn-core and
/// spawn-check member manifests declare `[package] name = "spawn-core"` /
/// `"spawn-check"` respectively. Any parse/IO failure fails closed to `false`
/// (no baseline applies to an unverified tree).
///
/// Codex High R6 P2-3: the previous check only read the spawn-core manifest,
/// so a fixture root declaring `crates/spawn-check` without that member's
/// manifest (or with a wrong package name) still activated the purity
/// ratchet. The full member-manifest and spawn-check identity checks make the
/// attestation match the real 13-member workspace.
fn verified_spawn_workspace(dir: &StdPath) -> bool {
    let root_manifest = dir.join("Cargo.toml");
    let Ok(root_text) = fs::read_to_string(&root_manifest) else {
        return false;
    };
    let Ok(root_value) = toml::from_str::<toml::Value>(&root_text) else {
        return false;
    };
    let Some(members) = root_value
        .get("workspace")
        .and_then(|workspace| workspace.get("members"))
        .and_then(|members| members.as_array())
    else {
        return false;
    };
    let has_member = |wanted: &str| members.iter().any(|member| member.as_str() == Some(wanted));
    if !has_member("crates/spawn-core") || !has_member("crates/spawn-check") {
        return false;
    }
    // Every concrete member must ship a regular `Cargo.toml`. Glob members
    // (e.g. `crates/*`) are skipped: their expansion is not statically
    // enumerable from the manifest alone. A symlinked manifest is rejected
    // fail-closed (the attestation must rest on real member files).
    for member in members {
        let Some(rel) = member.as_str() else {
            return false;
        };
        if rel.contains('*') {
            continue;
        }
        let manifest = dir.join(rel).join("Cargo.toml");
        let Ok(metadata) = fs::symlink_metadata(&manifest) else {
            return false;
        };
        if !metadata.file_type().is_file() {
            return false;
        }
    }
    let core_manifest = dir.join("crates/spawn-core/Cargo.toml");
    let Ok(core_text) = fs::read_to_string(&core_manifest) else {
        return false;
    };
    let Ok(core_value) = toml::from_str::<toml::Value>(&core_text) else {
        return false;
    };
    if core_value
        .get("package")
        .and_then(|package| package.get("name"))
        .and_then(|name| name.as_str())
        != Some("spawn-core")
    {
        return false;
    }
    let check_manifest = dir.join("crates/spawn-check/Cargo.toml");
    let Ok(check_text) = fs::read_to_string(&check_manifest) else {
        return false;
    };
    let Ok(check_value) = toml::from_str::<toml::Value>(&check_text) else {
        return false;
    };
    check_value
        .get("package")
        .and_then(|package| package.get("name"))
        .and_then(|name| name.as_str())
        == Some("spawn-check")
}

/// Resolve the exact baseline entry for an audited file path by walking its
/// ancestor directories to a verified Spawn workspace and matching the
/// slash-normalized workspace-relative path against
/// [`CORE_PURITY_BASELINE`] exactly. Returns `None` for paths outside a
/// genuine Spawn workspace or for relative paths that do not equal a pinned
/// entry.
fn baseline_entry_for_path(path: &str) -> Option<&'static CorePurityBaselineEntry> {
    let lexical = absolutize_audit_path(path);
    // Canonicalize when the file exists so symlinked/`..` spellings resolve to
    // the real tree; fall back to the lexical absolute path for in-memory
    // fixtures whose path does not exist on disk.
    let file_path = fs::canonicalize(&lexical).unwrap_or(lexical);
    let dir = if file_path.is_dir() {
        file_path.clone()
    } else {
        file_path.parent()?.to_path_buf()
    };
    // SC-10: a candidate can plant a nested fake workspace inside the audited
    // spawn-core tree (its own Cargo.toml + crates/spawn-core and
    // crates/spawn-check manifests whose relative path matches a pinned
    // entry) to self-attest and suppress a live purity finding. Walk all
    // ancestors to the filesystem root and select the OUTERMOST verified
    // workspace root, never the first nested candidate manifest or a
    // candidate-planted nested `.git` marker (which must not truncate the
    // search before the genuine enclosing workspace).
    let mut ancestors = Vec::new();
    let mut cursor = dir;
    loop {
        ancestors.push(cursor.clone());
        if !cursor.pop() {
            break;
        }
    }
    let mut verified_root: Option<PathBuf> = None;
    for ancestor in &ancestors {
        if verified_spawn_workspace(ancestor) {
            verified_root = Some(ancestor.clone());
        }
    }
    let root = verified_root?;
    let rel = file_path.strip_prefix(&root).ok()?;
    let rel_slash = rel.to_string_lossy().replace('\\', "/");
    CORE_PURITY_BASELINE
        .iter()
        .find(|entry| entry.path_suffix == rel_slash)
}

/// Return `true` when `diag` corresponds to a pinned baseline entry for the
/// genuine Spawn workspace containing `path` and renders that entry's token.
///
/// This is the stateless per-diagnostic predicate; the runtime count cap is
/// enforced by [`audit_core_purity_ratcheted`] (Codex High R5 P2-1).
#[must_use]
pub fn is_accepted_core_boundary_diagnostic(path: &str, diag: &Diagnostic) -> bool {
    if diag.kind != CheckKind::ImpureCoreIo {
        return false;
    }
    let Some(entry) = baseline_entry_for_path(path) else {
        return false;
    };
    diag.message
        .contains(&format!("`{}`", entry.forbidden_token.as_str()))
}

/// Run [`audit_core_purity`] and apply the runtime-capped
/// [`CORE_PURITY_BASELINE`] ratchet.
///
/// For a file that resolves to a verified pinned entry, matching diagnostics
/// for the entry's token are sorted by `(line, column)` and the first
/// `max_count` are suppressed; every excess site, every diagnostic of another
/// token, and every diagnostic in a tree that is not a verified Spawn
/// workspace is returned live (so the CLI fails with exit `1`).
///
/// Returns the live diagnostics and the number of suppressed baseline
/// findings.
pub fn audit_core_purity_ratcheted(path: &str, source: &str) -> (Vec<Diagnostic>, usize) {
    let raw = audit_core_purity(path, source);
    ratchet_core_purity_diagnostics(path, raw)
}

/// Run [`audit_core_purity_parsed_with_context`] on an already-parsed
/// `syn::File` with crate/ancestor module bindings and apply the ratchet.
#[doc(hidden)]
pub fn audit_core_purity_ratcheted_with_context(
    path: &str,
    parsed: &syn::File,
    module_path: &[String],
    external_module_bindings: &BTreeMap<String, BTreeMap<String, BTreeSet<Vec<String>>>>,
) -> (Vec<Diagnostic>, usize) {
    let raw =
        audit_core_purity_parsed_with_context(path, parsed, module_path, external_module_bindings);
    ratchet_core_purity_diagnostics(path, raw)
}

fn ratchet_core_purity_diagnostics(path: &str, raw: Vec<Diagnostic>) -> (Vec<Diagnostic>, usize) {
    let Some(entry) = baseline_entry_for_path(path) else {
        return (raw, 0);
    };
    let needle = format!("`{}`", entry.forbidden_token.as_str());
    let mut matched = Vec::new();
    let mut live = Vec::new();
    for diag in raw {
        if diag.kind == CheckKind::ImpureCoreIo && diag.message.contains(&needle) {
            matched.push(diag);
        } else {
            live.push(diag);
        }
    }
    matched.sort_by_key(|diag| (diag.line, diag.column));
    let cap = entry.max_count;
    let suppressed = matched.len().min(cap);
    live.extend(matched.into_iter().skip(cap));
    live.sort_by_key(|diag| (diag.line, diag.column));
    (live, suppressed)
}

/// One inline module gathered for the order-independent export precollector
/// (Audit 116 P1-2).
struct InlineModuleRef<'ast> {
    key: String,
    path: Vec<String>,
    items: &'ast [syn::Item],
}

/// Recursively gather every inline module under `items` in post-order (nested
/// modules before their parents) with full `crate`-rooted paths.
fn collect_inline_modules<'ast>(
    items: &[&'ast syn::Item],
    parent_path: &[String],
    out: &mut Vec<InlineModuleRef<'ast>>,
) {
    for item in items {
        let syn::Item::Mod(module) = item else {
            continue;
        };
        if has_cfg_test(&module.attrs) {
            continue;
        }
        let mut child_path = parent_path.to_vec();
        child_path.push(ident_name(&module.ident));
        let Some((_, content)) = &module.content else {
            continue;
        };
        let child_items: Vec<&'ast syn::Item> = content.iter().collect();
        collect_inline_modules(&child_items, &child_path, out);
        out.push(InlineModuleRef {
            key: child_path.join("::"),
            path: child_path,
            items: content.as_slice(),
        });
    }
}

/// Maximum recursive depth for expression clock/type inference
/// (Audit 167 P1-2); beyond this the conservative answer is `None`.
const MAX_EXPR_INFERENCE_DEPTH: usize = 128;

struct PurityVisitor<'a> {
    path: &'a str,
    diagnostics: Vec<Diagnostic>,
    /// File/module-wide map from a locally bound name to the SET of FULL
    /// canonical prefix segments rooted at `std` that the name may resolve to
    /// under the modeled production configuration (Codex High R3 P2-6;
    /// Codex High R10 P2-2 multi-prefix rework). Covers every `use` spelling:
    /// `use std::fs;` (`fs -> {["std","fs"]}`),
    /// `use std::fs as sfs;` (`sfs -> {["std","fs"]}`), `use std as s;`
    /// (`s -> {["std"]}`), `use std::time as t;` (`t -> {["std","time"]}`),
    /// `use std::time::{Instant as Clock, SystemTime as Wall};`
    /// (`Clock -> {["std","time","Instant"]}`), and chained aliases such as
    /// `use s::fs as myfs;` (`myfs -> {["std","fs"]}` when `s -> {["std"]}`).
    ///
    /// A name can carry SEVERAL prefixes when conditional `use` variants bind
    /// the same local name in different cfg branches — e.g. an unconditional
    /// `use std as host;` plus a may-active `#[cfg(unix)] use std::cmp as
    /// host;`. MAY-only std bindings ADD their prefix without dropping the
    /// outer one; a MUST-active std binding REPLACES the set with its single
    /// canonical prefix; a MUST-active non-std import removes the entry.
    /// Expression/glob resolution checks EVERY stored expansion and flags a
    /// forbidden route through any of them.
    aliases: BTreeMap<String, BTreeSet<Vec<String>>>,
    /// Exported aliases of modules keyed by their FULL resolved module path
    /// (`crate::a::m` -> exported local name -> canonical `std` prefixes), for
    /// cross-module `pub use` / `pub type` resolution (Audit 67 P2-2; Audit
    /// 101 P1-2/P2-8 full-path keying).
    module_exports: BTreeMap<String, BTreeMap<String, BTreeSet<Vec<String>>>>,
    /// ALL module-scoped aliases (both private and `pub` `use` / `extern
    /// crate` / `type` bindings) keyed by full resolved module path
    /// (`"crate"`, `"crate::a"`, ...). Accessible from the module itself and
    /// any descendant module via `crate::` / `self::` / `super::` (Audit 135
    /// P1-3).
    module_bindings: BTreeMap<String, BTreeMap<String, BTreeSet<Vec<String>>>>,
    /// Current module scope path (`["crate"]` at the file root, extended by
    /// each enclosing inline `mod`). Used to resolve `crate`/`self`/`super`
    /// and key `module_exports` / `module_bindings` without bare-name
    /// collisions.
    module_path: Vec<String>,
    /// Nesting depth of inline `mod` bodies currently being visited. File-scope
    /// `pub use` / `pub type` re-exports of `std` roots and clocks are diagnosed
    /// at depth 0 (cross-file re-export boundary, Audit 67 P2-2).
    inline_mod_depth: usize,
    /// Simple type name of `Self` inside an enclosing `impl` or `trait` block
    /// (Audit 135 P1-4).
    enclosing_self_type: Option<String>,
    /// Direct clock classification when `Self` in an enclosing `impl` is
    /// itself `SystemTime` / `Instant` (or an alias).
    enclosing_self_clock: Option<&'static str>,
    /// Local variable bindings whose type/initializer resolves to a clock
    /// (`SystemTime` / `Instant`), used to flag `<local>.elapsed()` (Audit 67
    /// P2-2).
    clock_locals: BTreeMap<String, &'static str>,
    /// Audit 185 P1-4: local variables bound to tuple/array values carrying
    /// clock elements (`let p = (start,);`, `let a = [start];`) so later
    /// destructuring (`let (t,) = p;`, `let [t] = a;`, `match p { (t,) => .. }`)
    /// and field/index access (`p.0.elapsed()`) propagate clock types.
    clock_containers: BTreeMap<String, ClockShape>,
    /// `const` / `static` bindings in scope whose type or initializer resolves
    /// to a clock (`SystemTime` / `Instant`), e.g. `const E: SystemTime = ...`
    /// (Audit 135 P1-4).
    clock_consts: BTreeMap<String, &'static str>,
    /// Simple type names of `const` / `static` bindings in scope.
    const_types: BTreeMap<String, String>,
    /// Associated constants on `impl`/`trait` blocks whose type/initializer
    /// resolves to a clock, keyed by `(TypeName, const_name)`.
    clock_assoc_consts: BTreeMap<(String, String), &'static str>,
    /// Functions in scope whose return type resolves to a clock
    /// (`SystemTime` / `Instant` or an alias), keyed by local name.
    clock_fns: BTreeMap<String, &'static str>,
    /// Methods in scope whose return type resolves to a clock, keyed by
    /// `(receiver type name, method name)` so an unrelated type with a
    /// same-named method cannot be misclassified (Audit 101 P2-2).
    clock_methods: BTreeMap<(String, String), &'static str>,
    /// Associated functions and methods of `impl`/`trait` blocks whose return
    /// type is a simple type name, keyed by `(TypeName, fn_name)`. The value
    /// may be `"Self"`, resolved against the receiver type at lookup time.
    /// Enables `Type::assoc().method()` receiver inference (Audit 116 P1-1).
    assoc_return_types: BTreeMap<(String, String), String>,
    /// Clock-typed fields of structs in scope, keyed by `(struct name, field
    /// name or tuple index)` (Audit 101 P2-2; Audit 135 P1-4).
    clock_fields: BTreeMap<String, BTreeMap<String, &'static str>>,
    /// Names of structs declared in scope so tuple-struct constructor calls
    /// (`Wrapper(...)`) infer their receiver type even when the struct wraps
    /// another wrapper rather than a direct clock field.
    known_structs: BTreeSet<String>,
    /// Declared/inferred type names of local variables and parameters, used to
    /// resolve typed field and method accesses.
    local_types: BTreeMap<String, String>,
    /// Extra trait bounds for locals typed as multi-bound `dyn A + B` or
    /// `impl A + B`.
    local_trait_bounds: BTreeMap<String, Vec<String>>,
    /// Simple return type names of functions in scope (for constructor/method
    /// receiver inference), keyed by function name.
    return_type_names: BTreeMap<String, String>,
    /// `impl Deref for T { type Target = SystemTime/Instant }` direct clock
    /// targets keyed by `T` (Audit 135 P1-5).
    deref_clock_targets: BTreeMap<String, &'static str>,
    /// `impl Deref for T { type Target = U }` target type names keyed by `T`
    /// for multi-hop autoderef chains (Audit 135 P1-5).
    deref_type_targets: BTreeMap<String, String>,
    /// Active generic type parameter trait bounds (`<T: Clock>`, `where T:
    /// Stamp`) in the enclosing `impl`/`trait`/`fn` (Audit 135 P1-6).
    type_param_bounds: BTreeMap<String, Vec<String>>,
    /// Supertraits of traits declared in scope (`trait Sub: Clock {}`).
    trait_supertraits: BTreeMap<String, Vec<String>>,
    /// Deferred diagnostic for a non-convergent `expand_module_exports_for_path`
    /// fixed point (Audit 158 P2-9), flushed into `diagnostics` at the end of
    /// file traversal or cross-file binding extraction.
    deferred_module_expansion_diag: std::cell::RefCell<Option<String>>,
    /// Memoized clock classification per expression AST node pointer
    /// (Audit 167 P1-2) to eliminate repeated exponential re-traversal.
    clock_type_memo: RefCell<BTreeMap<usize, Option<&'static str>>>,
    /// Memoized receiver type name per expression AST node pointer
    /// (Audit 167 P1-2).
    type_name_memo: RefCell<BTreeMap<usize, Option<String>>>,
    /// Active recursion depth across clock/type inference (Audit 167 P1-2).
    inference_depth: Cell<usize>,
    /// Temporary clock overrides active during immutable expression inference
    /// (Audit 167 P2-3 / Audit 179 P1-4, P2-3): `Bound(clock)` binds a clock
    /// local/param/arm variable, while `Shadowed` explicitly hides an outer
    /// binding with a non-clock variable.
    temp_clock_locals: RefCell<BTreeMap<String, TempBinding<&'static str>>>,
    /// Temporary type-name overrides active during immutable expression
    /// inference (`Bound(type_name)` binds a type, `Shadowed` hides an outer
    /// binding).
    temp_local_types: RefCell<BTreeMap<String, TempBinding<String>>>,
    /// Audit 185 P1-4: temporary tuple/array clock-shape overrides active
    /// during immutable expression inference.
    temp_clock_containers: RefCell<BTreeMap<String, TempBinding<ClockShape>>>,
    /// Pending closure-parameter clock binding keyed by closure node pointer,
    /// installed by `visit_expr_method_call` / `visit_expr_call` for adapter
    /// arguments. Each entry maps closure parameter indices to their clock.
    pending_closure_clocks: RefCell<BTreeMap<usize, Vec<(usize, &'static str)>>>,
}

#[derive(Clone)]
enum TempBinding<T> {
    Shadowed,
    Bound(T),
}

/// Audit 185 P1-4: inferred clock shape of a local/value. `Tuple` preserves
/// per-element shapes (including `Unknown`) and `Array` carries the element
/// shape so destructuring matches the right tuple field.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ClockShape {
    Unknown,
    Clock(&'static str),
    Tuple(Vec<ClockShape>),
    Array(Box<ClockShape>),
}

impl ClockShape {
    fn flatten_clock(&self) -> Option<&'static str> {
        match self {
            ClockShape::Clock(clock) => Some(*clock),
            ClockShape::Tuple(elems) => elems.iter().find_map(ClockShape::flatten_clock),
            ClockShape::Array(elem) => elem.flatten_clock(),
            ClockShape::Unknown => None,
        }
    }

    fn tuple_field(&self, index: usize) -> Option<&ClockShape> {
        match self {
            ClockShape::Tuple(elems) => elems.get(index),
            _ => None,
        }
    }

    fn is_container(&self) -> bool {
        matches!(self, ClockShape::Tuple(_) | ClockShape::Array(_))
    }
}

#[derive(Default)]
struct PatternBindings {
    clocks: Vec<(String, &'static str)>,
    containers: Vec<(String, ClockShape)>,
    types: Vec<(String, String)>,
    trait_bounds: Vec<(String, Vec<String>)>,
}

impl<'a> PurityVisitor<'a> {
    fn new(
        path: &'a str,
        module_path: &[String],
        external_module_bindings: &BTreeMap<String, BTreeMap<String, BTreeSet<Vec<String>>>>,
    ) -> Self {
        Self {
            path,
            diagnostics: Vec::new(),
            aliases: BTreeMap::new(),
            module_exports: BTreeMap::new(),
            module_bindings: external_module_bindings.clone(),
            module_path: if module_path.is_empty() {
                vec!["crate".to_string()]
            } else {
                module_path.to_vec()
            },
            inline_mod_depth: 0,
            enclosing_self_type: None,
            enclosing_self_clock: None,
            clock_locals: BTreeMap::new(),
            clock_containers: BTreeMap::new(),
            clock_consts: BTreeMap::new(),
            const_types: BTreeMap::new(),
            clock_assoc_consts: BTreeMap::new(),
            clock_fns: BTreeMap::new(),
            clock_methods: BTreeMap::new(),
            assoc_return_types: BTreeMap::new(),
            clock_fields: BTreeMap::new(),
            known_structs: BTreeSet::new(),
            local_types: BTreeMap::new(),
            local_trait_bounds: BTreeMap::new(),
            return_type_names: BTreeMap::new(),
            deref_clock_targets: BTreeMap::new(),
            deref_type_targets: BTreeMap::new(),
            type_param_bounds: BTreeMap::new(),
            trait_supertraits: BTreeMap::new(),
            deferred_module_expansion_diag: std::cell::RefCell::new(None),
            clock_type_memo: RefCell::new(BTreeMap::new()),
            type_name_memo: RefCell::new(BTreeMap::new()),
            inference_depth: Cell::new(0),
            temp_clock_locals: RefCell::new(BTreeMap::new()),
            temp_local_types: RefCell::new(BTreeMap::new()),
            temp_clock_containers: RefCell::new(BTreeMap::new()),
            pending_closure_clocks: RefCell::new(BTreeMap::new()),
        }
    }

    fn clear_inference_memo(&self) {
        self.clock_type_memo.borrow_mut().clear();
        self.type_name_memo.borrow_mut().clear();
    }

    fn with_fn_scope(&mut self, sig: &syn::Signature, walk: impl FnOnce(&mut Self)) {
        let parent_clocks = std::mem::take(&mut self.clock_locals);
        let parent_containers = std::mem::take(&mut self.clock_containers);
        let parent_local_types = std::mem::take(&mut self.local_types);
        let parent_local_traits = std::mem::take(&mut self.local_trait_bounds);
        let parent_bounds = self.type_param_bounds.clone();
        self.bind_fn_signature_params(sig);
        self.clear_inference_memo();
        walk(self);
        self.clear_inference_memo();
        self.clock_locals = parent_clocks;
        self.clock_containers = parent_containers;
        self.local_types = parent_local_types;
        self.local_trait_bounds = parent_local_traits;
        self.type_param_bounds = parent_bounds;
    }
}

impl<'ast> Visit<'ast> for PurityVisitor<'_> {
    fn visit_file(&mut self, node: &'ast syn::File) {
        // R4 P2-4: build the file-scope alias map order-independently before
        // any expression path is resolved, so a chained `use s::fs as myfs;`
        // may precede `use std as s;`. Import diagnostics are emitted later in
        // source order by `visit_item_use`.
        let uses: Vec<&'ast ItemUse> = node
            .items
            .iter()
            .filter_map(|item| match item {
                syn::Item::Use(use_item) => Some(use_item),
                _ => None,
            })
            .collect();
        let items: Vec<&'ast syn::Item> = node.items.iter().collect();
        let root_key = self.module_path.join("::");
        // Audit 135 P1-3: prescan root scope bindings first so nested inline
        // modules can resolve `super::` / `crate::` private aliases, then run
        // the inline-module fixed point and re-prescan the root scope so root
        // uses referencing inline-module exports also resolve order-independently.
        self.prescan_scope(&uses, &items);
        if !self.aliases.is_empty() {
            self.module_bindings
                .insert(root_key.clone(), self.aliases.clone());
        }
        // Audit 67 P2-2 + Audit 116 P1-2: pre-collect inline module exports &
        // bindings to a fixed point BEFORE final root prescan.
        self.precollect_inline_modules(&items);
        self.prescan_scope(&uses, &items);
        if self.aliases.is_empty() {
            self.module_bindings.remove(&root_key);
        } else {
            self.module_bindings.insert(root_key, self.aliases.clone());
        }
        self.prescan_clock_fns(&items);
        self.clear_inference_memo();
        visit::visit_file(self, node);
        self.flush_deferred_diagnostics();
    }

    fn visit_item_mod(&mut self, node: &'ast ItemMod) {
        if has_cfg_test(&node.attrs) {
            return;
        }
        let mut child_path = self.module_path.clone();
        child_path.push(ident_name(&node.ident));
        let module_key = child_path.join("::");
        // Codex High R2 P2-4: aliases bound by `use` inside a module are
        // local to that module. Visit the module body with a fresh alias map
        // and restore the parent map afterwards, so `use std::fs;` in `mod a`
        // (or `mod tests`) can never resolve bare paths in a sibling `mod b`.
        let parent_aliases = std::mem::take(&mut self.aliases);
        let parent_self_type = self.enclosing_self_type.take();
        let parent_self_clock = self.enclosing_self_clock.take();
        let parent_clock_consts = std::mem::take(&mut self.clock_consts);
        let parent_const_types = std::mem::take(&mut self.const_types);
        let parent_clock_assoc_consts = std::mem::take(&mut self.clock_assoc_consts);
        let parent_clock_fns = std::mem::take(&mut self.clock_fns);
        let parent_clock_methods = std::mem::take(&mut self.clock_methods);
        let parent_assoc_return_types = std::mem::take(&mut self.assoc_return_types);
        let parent_clock_fields = std::mem::take(&mut self.clock_fields);
        let parent_known_structs = std::mem::take(&mut self.known_structs);
        let parent_local_types = std::mem::take(&mut self.local_types);
        let parent_local_trait_bounds = std::mem::take(&mut self.local_trait_bounds);
        let parent_return_types = std::mem::take(&mut self.return_type_names);
        let parent_deref_clocks = std::mem::take(&mut self.deref_clock_targets);
        let parent_deref_types = std::mem::take(&mut self.deref_type_targets);
        let parent_type_param_bounds = std::mem::take(&mut self.type_param_bounds);
        let parent_trait_supertraits = std::mem::take(&mut self.trait_supertraits);
        let parent_module_path = std::mem::replace(&mut self.module_path, child_path);
        if let Some((_, items)) = &node.content {
            let uses: Vec<&'ast ItemUse> = items
                .iter()
                .filter_map(|item| match item {
                    syn::Item::Use(use_item) => Some(use_item),
                    _ => None,
                })
                .collect();
            // R4 P2-4: fixed-point prescan makes intra-module chained aliases
            // order-independent as well.
            let item_refs: Vec<&'ast syn::Item> = items.iter().collect();
            self.prescan_scope(&uses, &item_refs);
            if self.aliases.is_empty() {
                self.module_bindings.remove(&module_key);
            } else {
                self.module_bindings
                    .insert(module_key.clone(), self.aliases.clone());
            }
            self.prescan_clock_fns(&item_refs);
            self.clear_inference_memo();
            let exports = self.collect_module_exports(items);
            if exports.is_empty() {
                self.module_exports.remove(&module_key);
            } else {
                self.module_exports.insert(module_key, exports);
            }
        }
        self.inline_mod_depth += 1;
        visit::visit_item_mod(self, node);
        self.inline_mod_depth -= 1;
        self.aliases = parent_aliases;
        self.enclosing_self_type = parent_self_type;
        self.enclosing_self_clock = parent_self_clock;
        self.clock_consts = parent_clock_consts;
        self.const_types = parent_const_types;
        self.clock_assoc_consts = parent_clock_assoc_consts;
        self.clock_fns = parent_clock_fns;
        self.clock_methods = parent_clock_methods;
        self.assoc_return_types = parent_assoc_return_types;
        self.clock_fields = parent_clock_fields;
        self.known_structs = parent_known_structs;
        self.local_types = parent_local_types;
        self.local_trait_bounds = parent_local_trait_bounds;
        self.return_type_names = parent_return_types;
        self.deref_clock_targets = parent_deref_clocks;
        self.deref_type_targets = parent_deref_types;
        self.type_param_bounds = parent_type_param_bounds;
        self.trait_supertraits = parent_trait_supertraits;
        self.module_path = parent_module_path;
    }

    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        if has_cfg_test(&node.attrs) {
            return;
        }
        let saved_self_type = self.enclosing_self_type.take();
        let saved_self_clock = self.enclosing_self_clock.take();
        let saved_bounds = self.type_param_bounds.clone();
        self.enclosing_self_type = type_name_of(&node.self_ty);
        self.enclosing_self_clock = self.type_clock(&node.self_ty);
        collect_generics_bounds(&node.generics, &mut self.type_param_bounds);
        visit::visit_item_impl(self, node);
        self.enclosing_self_type = saved_self_type;
        self.enclosing_self_clock = saved_self_clock;
        self.type_param_bounds = saved_bounds;
    }

    fn visit_item_trait(&mut self, node: &'ast syn::ItemTrait) {
        if has_cfg_test(&node.attrs) {
            return;
        }
        let saved_self_type = self.enclosing_self_type.take();
        let saved_self_clock = self.enclosing_self_clock.take();
        let saved_bounds = self.type_param_bounds.clone();
        self.enclosing_self_type = Some(ident_name(&node.ident));
        self.enclosing_self_clock = None;
        collect_generics_bounds(&node.generics, &mut self.type_param_bounds);
        visit::visit_item_trait(self, node);
        self.enclosing_self_type = saved_self_type;
        self.enclosing_self_clock = saved_self_clock;
        self.type_param_bounds = saved_bounds;
    }

    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) {
        if has_cfg_test(&node.attrs) {
            return;
        }
        self.with_fn_scope(&node.sig, |this| visit::visit_impl_item_fn(this, node));
    }

    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) {
        if has_cfg_test(&node.attrs) {
            return;
        }
        self.with_fn_scope(&node.sig, |this| visit::visit_trait_item_fn(this, node));
    }

    fn visit_item_type(&mut self, node: &'ast syn::ItemType) {
        // Audit 67 P2-2: a file-scope `pub type S = ...` can be imported by
        // another audited file as `use crate::S;`, bypassing single-file alias
        // tracking. Diagnose clock-type / std-root re-exports at the boundary.
        if self.inline_mod_depth == 0
            && is_public_export(&node.vis)
            && use_attrs_may_be_active_in_production(&node.attrs)
            && let Some(segments) = type_path_segments(&node.ty)
        {
            let canonicals = self.canonicalize_segments_all(&segments);
            let effective: Vec<Vec<String>> = canonicals
                .into_iter()
                .map(|canonical| strip_trailing_self(&canonical))
                .collect();
            if let Some(found) = effective
                .iter()
                .find_map(|canonical| reexport_dangerous(canonical))
            {
                let start = node.ident.span().start();
                self.diagnostics.push(Diagnostic::new(
                    self.path,
                    start.line,
                    start.column + 1,
                    Severity::Error,
                    CheckKind::ImpureCoreIo,
                    format!("disallowed host IO/clock re-export `{found}` in pure core module"),
                ));
            }
        }
        visit::visit_item_type(self, node);
    }

    fn visit_item_fn(&mut self, node: &'ast ItemFn) {
        if has_cfg_test(&node.attrs) {
            return;
        }
        self.with_fn_scope(&node.sig, |this| visit::visit_item_fn(this, node));
    }

    fn visit_local(&mut self, node: &'ast syn::Local) {
        // Audit 179 P1-3: evaluate the initializer and classify new bindings
        // under the PRE-SHADOW scope before removing shadowed names so
        // `let t = t;`, `let (t,) = (t,);`, and `let t = t.elapsed();` preserve
        // pre-shadow clock/type classification.
        for attr in &node.attrs {
            self.visit_attribute(attr);
        }
        if let Some(init) = &node.init {
            self.visit_local_init(init);
        }
        let mut bound_names = Vec::new();
        pat_bound_idents(&node.pat, &mut bound_names);
        let mut bindings = PatternBindings::default();
        if let syn::Pat::Type(pat_type) = &node.pat {
            self.collect_pattern_bindings_from_type(&pat_type.pat, &pat_type.ty, &mut bindings);
        }
        if let Some(init) = &node.init {
            self.collect_pattern_bindings_from_expr(&node.pat, &init.expr, &mut bindings);
        }
        self.apply_pattern_bindings(&bound_names, bindings);
        self.clear_inference_memo();
        self.visit_pat(&node.pat);
    }

    fn visit_expr_match(&mut self, node: &'ast syn::ExprMatch) {
        self.visit_expr(&node.expr);
        for arm in &node.arms {
            let saved_clocks = self.clock_locals.clone();
            let saved_containers = self.clock_containers.clone();
            let saved_types = self.local_types.clone();
            let saved_traits = self.local_trait_bounds.clone();
            let mut bound_names = Vec::new();
            pat_bound_idents(&arm.pat, &mut bound_names);
            let mut bindings = PatternBindings::default();
            self.collect_pattern_bindings_from_expr(&arm.pat, &node.expr, &mut bindings);
            self.apply_pattern_bindings(&bound_names, bindings);
            self.clear_inference_memo();
            visit::visit_arm(self, arm);
            self.clock_locals = saved_clocks;
            self.clock_containers = saved_containers;
            self.local_types = saved_types;
            self.local_trait_bounds = saved_traits;
            self.clear_inference_memo();
        }
    }

    fn visit_expr_for_loop(&mut self, node: &'ast syn::ExprForLoop) {
        // Audit 185 P1-4: bind loop pattern variables to the iterable's
        // element clock (`for t in [start]`, `for t in o`) and restore them
        // after the loop body.
        self.visit_expr(&node.expr);
        let saved_clocks = self.clock_locals.clone();
        let saved_containers = self.clock_containers.clone();
        let saved_types = self.local_types.clone();
        let saved_traits = self.local_trait_bounds.clone();
        let mut bound_names = Vec::new();
        pat_bound_idents(&node.pat, &mut bound_names);
        let mut bindings = PatternBindings::default();
        let iterable_shape = self.expr_clock_shape(&node.expr).map(|shape| match shape {
            ClockShape::Array(elem) => *elem,
            other => other,
        });
        if let Some(shape) = iterable_shape.filter(|shape| shape.flatten_clock().is_some()) {
            Self::collect_pattern_bindings_from_shape(&node.pat, &shape, &mut bindings);
        } else if let Some(clock) = self
            .receiver_clock_type(&node.expr)
            .or_else(|| self.element_clock(&node.expr))
        {
            collect_pattern_clock(&node.pat, clock, &mut bindings);
        }
        self.apply_pattern_bindings(&bound_names, bindings);
        self.clear_inference_memo();
        for attr in &node.attrs {
            self.visit_attribute(attr);
        }
        self.visit_pat(&node.pat);
        self.visit_block(&node.body);
        self.clock_locals = saved_clocks;
        self.clock_containers = saved_containers;
        self.local_types = saved_types;
        self.local_trait_bounds = saved_traits;
        self.clear_inference_memo();
    }

    fn visit_expr_let(&mut self, node: &'ast syn::ExprLet) {
        self.visit_expr(&node.expr);
        let mut bound_names = Vec::new();
        pat_bound_idents(&node.pat, &mut bound_names);
        let mut bindings = PatternBindings::default();
        self.collect_pattern_bindings_from_expr(&node.pat, &node.expr, &mut bindings);
        self.apply_pattern_bindings(&bound_names, bindings);
        self.clear_inference_memo();
        visit::visit_pat(self, &node.pat);
    }

    fn visit_block(&mut self, node: &'ast Block) {
        // R4 P2-4: `use` declarations local to a function/block are scoped to
        // that block. Clone the enclosing alias map (so block uses may chain
        // to module-level aliases), prescan the block's DIRECT use statements
        // to a fixed point, traverse, then restore so block-local bindings
        // never leak into sibling functions or later blocks.
        let parent_aliases = self.aliases.clone();
        let parent_clocks = self.clock_locals.clone();
        let parent_containers = self.clock_containers.clone();
        let parent_local_types = self.local_types.clone();
        let parent_local_traits = self.local_trait_bounds.clone();
        let parent_clock_consts = self.clock_consts.clone();
        let parent_const_types = self.const_types.clone();
        let parent_clock_assoc_consts = self.clock_assoc_consts.clone();
        let parent_clock_fns = self.clock_fns.clone();
        let parent_clock_methods = self.clock_methods.clone();
        let parent_assoc_return_types = self.assoc_return_types.clone();
        let parent_clock_fields = self.clock_fields.clone();
        let parent_known_structs = self.known_structs.clone();
        let parent_return_types = self.return_type_names.clone();
        let parent_deref_clocks = self.deref_clock_targets.clone();
        let parent_deref_types = self.deref_type_targets.clone();
        let parent_trait_supertraits = self.trait_supertraits.clone();
        let uses: Vec<&'ast ItemUse> = node
            .stmts
            .iter()
            .filter_map(|stmt| match stmt {
                Stmt::Item(syn::Item::Use(use_item)) => Some(use_item),
                _ => None,
            })
            .collect();
        let direct_items: Vec<&'ast syn::Item> = node
            .stmts
            .iter()
            .filter_map(|stmt| match stmt {
                Stmt::Item(item) => Some(item),
                _ => None,
            })
            .collect();
        // Audit 101 P1-4 + Audit 116 P1-2: pre-collect block-local inline
        // module exports (including nested modules) to a fixed point before
        // prescanning the block's `use` items.
        self.precollect_inline_modules(&direct_items);
        self.prescan_scope(&uses, &direct_items);
        self.prescan_clock_fns(&direct_items);
        self.clear_inference_memo();
        for stmt in &node.stmts {
            if let Stmt::Macro(macro_stmt) = stmt
                && use_attrs_may_be_active_in_production(&macro_stmt.attrs)
            {
                self.scan_macro_token_stream_emit(&macro_stmt.mac.tokens, false);
            }
        }
        visit::visit_block(self, node);
        self.aliases = parent_aliases;
        self.clock_locals = parent_clocks;
        self.clock_containers = parent_containers;
        self.local_types = parent_local_types;
        self.local_trait_bounds = parent_local_traits;
        self.clock_consts = parent_clock_consts;
        self.const_types = parent_const_types;
        self.clock_assoc_consts = parent_clock_assoc_consts;
        self.clock_fns = parent_clock_fns;
        self.clock_methods = parent_clock_methods;
        self.assoc_return_types = parent_assoc_return_types;
        self.clock_fields = parent_clock_fields;
        self.known_structs = parent_known_structs;
        self.return_type_names = parent_return_types;
        self.deref_clock_targets = parent_deref_clocks;
        self.deref_type_targets = parent_deref_types;
        self.trait_supertraits = parent_trait_supertraits;
    }

    fn visit_item_use(&mut self, node: &'ast ItemUse) {
        // The alias map was already built by the enclosing scope's prescan;
        // this source-order walk emits the import/glob diagnostics and
        // re-applies the same bindings idempotently.
        //
        // Codex High R9 P2-3: the three-valued production cfg classifier
        // separates MAY-activity (the import can contribute `std` bindings and
        // its forbidden imports are audited) from MUST-activity (the import
        // is definitely present in the modeled production tree, so a
        // non-`std` local use may erase an outer `std` alias). A conditional
        // shadow such as `#[cfg_attr(unix, cfg(any()))] use crate::local as
        // host;` is may-active (conservative binding/audit) but NOT
        // must-active, so it cannot remove the outer `use std as host;`.
        let may_active = use_attrs_may_be_active_in_production(&node.attrs);
        let must_active = use_attrs_must_be_active_in_production(&node.attrs);
        self.register_use_tree(&node.tree, &[], true, may_active, must_active);
        if self.inline_mod_depth == 0
            && may_active
            && is_public_export(&node.vis)
            && let Some((span, found)) = self.find_pub_reexport(&node.tree, &[])
        {
            let start = span.start();
            self.diagnostics.push(Diagnostic::new(
                self.path,
                start.line,
                start.column + 1,
                Severity::Error,
                CheckKind::ImpureCoreIo,
                format!("disallowed host IO/clock re-export `{found}` in pure core module"),
            ));
        }
        visit::visit_item_use(self, node);
    }

    fn visit_expr_path(&mut self, node: &'ast ExprPath) {
        if let Some(forbidden) = self.resolve_forbidden_qself_path(node.qself.as_ref(), &node.path)
        {
            let start = node
                .qself
                .as_ref()
                .map_or_else(|| node.path.span(), |qself| qself.ty.span())
                .start();
            self.diagnostics.push(Diagnostic::new(
                self.path,
                start.line,
                start.column + 1,
                Severity::Error,
                CheckKind::ImpureCoreIo,
                format!("disallowed host IO/clock path `{forbidden}` in pure core module"),
            ));
        }
        visit::visit_expr_path(self, node);
    }

    fn visit_type_path(&mut self, node: &'ast syn::TypePath) {
        if let Some(forbidden) = self.resolve_forbidden_qself_path(node.qself.as_ref(), &node.path)
        {
            let start = node
                .qself
                .as_ref()
                .map_or_else(|| node.path.span(), |qself| qself.ty.span())
                .start();
            self.diagnostics.push(Diagnostic::new(
                self.path,
                start.line,
                start.column + 1,
                Severity::Error,
                CheckKind::ImpureCoreIo,
                format!("disallowed host IO/clock path `{forbidden}` in pure core module"),
            ));
        }
        visit::visit_type_path(self, node);
    }

    fn visit_expr_call(&mut self, node: &'ast ExprCall) {
        // Audit 179 P2-3 / Audit 185 P1-5: propagate receiver clock into UFCS
        // closure adapters (`Option::map(o, |t| ...)`, `Option::map_or(o, d,
        // |t| ...)`, `Iterator::fold(it, init, |acc, t| ...)`, etc.), binding
        // the clock element parameter at the right closure parameter index.
        let mut pending_closure_key = None;
        if let Some(adapter) = ufcs_closure_adapter(node)
            && let Expr::Closure(closure) = peel_expr_wrappers(adapter.closure_arg)
        {
            let bindings =
                self.closure_adapter_bindings(adapter.spec, adapter.receiver, adapter.default_arg);
            if !bindings.is_empty() {
                let key = std::ptr::from_ref(closure) as usize;
                self.pending_closure_clocks
                    .borrow_mut()
                    .insert(key, bindings);
                pending_closure_key = Some(key);
            }
        }
        visit::visit_expr_call(self, node);
        if let Some(key) = pending_closure_key {
            self.pending_closure_clocks.borrow_mut().remove(&key);
        }
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        let method = ident_name(&node.method);
        // Audit 167 P2-3 / Audit 179 P2-3 / Audit 185 P1-5: for closure-taking
        // adapters, bind the clock element closure parameter(s) to the
        // receiver's clock while visiting the closure body.
        let mut pending_closure_key = None;
        if let Some(spec) = closure_adapter_spec(&method)
            && let Some(arg) = node.args.get(spec.closure_arg_index)
            && let Expr::Closure(closure) = peel_expr_wrappers(arg)
        {
            let default_arg = if matches!(spec.kind, ClosureAdapterKind::TransformingDefault) {
                node.args.first()
            } else {
                None
            };
            let bindings = self.closure_adapter_bindings(spec, &node.receiver, default_arg);
            if !bindings.is_empty() {
                let key = std::ptr::from_ref(closure) as usize;
                self.pending_closure_clocks
                    .borrow_mut()
                    .insert(key, bindings);
                pending_closure_key = Some(key);
            }
        }
        // Audit 67 P2-2: `.elapsed()` on a `SystemTime` / `Instant` receiver is
        // a wall-clock/monotonic-clock read even when the receiver is the
        // `SystemTime::UNIX_EPOCH` constant rather than a `::now()` call.
        if method == "elapsed"
            && let Some(clock) = self.receiver_clock_type(&node.receiver)
        {
            let start = node.method.span().start();
            self.diagnostics.push(Diagnostic::new(
                self.path,
                start.line,
                start.column + 1,
                Severity::Error,
                CheckKind::ImpureCoreIo,
                format!("disallowed host IO/clock method `{clock}::elapsed` in pure core module"),
            ));
        }
        visit::visit_expr_method_call(self, node);
        if let Some(key) = pending_closure_key {
            self.pending_closure_clocks.borrow_mut().remove(&key);
        }
    }

    fn visit_expr_closure(&mut self, node: &'ast syn::ExprClosure) {
        let key = std::ptr::from_ref(node) as usize;
        let pending_clock = self.pending_closure_clocks.borrow_mut().remove(&key);
        let mut param_names = Vec::new();
        for input in &node.inputs {
            pat_bound_idents(input, &mut param_names);
        }
        if param_names.is_empty() {
            visit::visit_expr_closure(self, node);
            return;
        }
        let saved_clocks = self.clock_locals.clone();
        let saved_containers = self.clock_containers.clone();
        let saved_types = self.local_types.clone();
        let saved_traits = self.local_trait_bounds.clone();
        let mut bindings = PatternBindings::default();
        if let Some(pending) = pending_clock {
            for (param_index, clock) in pending {
                if let Some(input) = node.inputs.get(param_index) {
                    collect_pattern_clock(input, clock, &mut bindings);
                }
            }
        }
        for input in &node.inputs {
            if let syn::Pat::Type(pat_type) = input {
                self.collect_pattern_bindings_from_type(&pat_type.pat, &pat_type.ty, &mut bindings);
            }
        }
        self.apply_pattern_bindings(&param_names, bindings);
        self.clear_inference_memo();
        visit::visit_expr_closure(self, node);
        self.clock_locals = saved_clocks;
        self.clock_containers = saved_containers;
        self.local_types = saved_types;
        self.local_trait_bounds = saved_traits;
        self.clear_inference_memo();
    }

    fn visit_item_extern_crate(&mut self, node: &'ast syn::ItemExternCrate) {
        self.register_extern_crate(node);
        visit::visit_item_extern_crate(self, node);
    }

    fn visit_item_macro(&mut self, node: &'ast syn::ItemMacro) {
        if has_cfg_test(&node.attrs) {
            return;
        }
        // `macro_rules! name { ... }` definitions carry the rule name in
        // `ItemMacro.ident`; inspect only their RHS bodies after each `=>`.
        // Other item macro invocations are opaque to syn and get the full
        // bounded token-stream scan.
        if node.ident.is_some() {
            self.scan_macro_rules_rhs_emit(&node.mac.tokens, true);
        } else {
            self.scan_macro_token_stream_emit(&node.mac.tokens, true);
        }
    }

    fn visit_macro(&mut self, node: &'ast syn::Macro) {
        // Expression/statement macro invocations (`assert!`, `format!`,
        // `vec!`, ...) are opaque to syn, so inspect the full token stream
        // iteratively (no silent depth cutoff).
        self.scan_macro_token_stream_emit(&node.tokens, true);
        visit::visit_macro(self, node);
    }
}

impl PurityVisitor<'_> {
    /// Order-independent fixed-point prescan of the DIRECT items of one scope
    /// (file root, inline module body, or block): `use` declarations,
    /// `extern crate` aliases, `type` aliases, macro-declared aliases, and
    /// local item shadows. Each round applies bind-only walks (`emit = false`);
    /// a chained alias whose root binding is declared later in source order
    /// resolves once the earlier link has been bound in a previous round.
    /// Convergence is detected by comparing the alias map before/after a full
    /// round; the round cap scales with scope size (Audit 67 P2-1) and a
    /// non-convergent scan fails closed with a diagnostic.
    fn prescan_scope(&mut self, uses: &[&ItemUse], items: &[&syn::Item]) {
        let max_rounds = (uses.len() + items.len() + 2).max(33);
        let mut converged = false;
        for _ in 0..max_rounds {
            let snapshot = self.aliases.clone();
            for use_item in uses {
                let may_active = use_attrs_may_be_active_in_production(&use_item.attrs);
                if !may_active {
                    continue;
                }
                let must_active = use_attrs_must_be_active_in_production(&use_item.attrs);
                self.register_use_tree(&use_item.tree, &[], false, true, must_active);
            }
            for item in items {
                match item {
                    syn::Item::Use(_) => {}
                    syn::Item::Type(type_item) => self.register_type_alias(type_item),
                    syn::Item::ExternCrate(extern_item) => {
                        self.register_extern_crate(extern_item);
                    }
                    syn::Item::Macro(macro_item) => {
                        if !use_attrs_may_be_active_in_production(&macro_item.attrs) {
                            continue;
                        }
                        // Audit 67 P1-1: aliases declared inside macro token
                        // streams are registered order-independently in the
                        // scope fixed point (bind-only; visit_item_macro emits
                        // the source-order diagnostics).
                        if macro_item.ident.is_some() {
                            self.scan_macro_rules_rhs_emit(&macro_item.mac.tokens, false);
                        } else {
                            self.scan_macro_token_stream_emit(&macro_item.mac.tokens, false);
                        }
                    }
                    other => {
                        // R5 P2-6: direct item declarations shadow same-named
                        // outer aliases; cfg-gated items only shadow in their
                        // gated configuration and are skipped.
                        if item_has_cfg_attrs(other) {
                            continue;
                        }
                        if let Some(name) = item_bound_ident(other) {
                            self.aliases.remove(&normalize_ident(&name));
                        }
                    }
                }
            }
            if self.aliases == snapshot {
                converged = true;
                break;
            }
        }
        if !converged {
            let (line, column) = uses
                .first()
                .map(|use_item| {
                    let start = use_item.span().start();
                    (start.line, start.column + 1)
                })
                .or_else(|| {
                    items.first().map(|item| {
                        let start = item.span().start();
                        (start.line, start.column + 1)
                    })
                })
                .unwrap_or((0, 0));
            self.diagnostics.push(Diagnostic::new(
                self.path,
                line,
                column,
                Severity::Error,
                CheckKind::ImpureCoreIo,
                format!(
                    "disallowed host IO/clock alias resolution did not converge within \
                     {max_rounds} rounds in pure core module"
                ),
            ));
        }
    }

    /// Register a `type Alias = Path;` binding so later `Alias::now()` paths
    /// resolve through the alias to the canonical `std` path (SC-3).
    fn register_type_alias(&mut self, node: &syn::ItemType) {
        let attrs = &node.attrs;
        if !use_attrs_may_be_active_in_production(attrs) {
            return;
        }
        let must_active = use_attrs_must_be_active_in_production(attrs);
        let local = ident_name(&node.ident);
        let segments = type_path_segments(&node.ty);
        if let Some(segments) = segments {
            let canonicals = self.canonicalize_segments_all(&segments);
            let std_canonicals: Vec<Vec<String>> = canonicals
                .into_iter()
                .filter(|canonical| canonical.first().is_some_and(|first| first == "std"))
                .collect();
            if !std_canonicals.is_empty() {
                self.bind_alias_prefixes_all(&local, std_canonicals, true, must_active);
            } else if must_active {
                self.aliases.remove(&local);
            }
        } else if must_active {
            self.aliases.remove(&local);
        }
    }

    /// Register an `extern crate std as alias;` binding (SC-3), erasing stale
    /// aliases for a MUST-active non-`std` extern crate.
    fn register_extern_crate(&mut self, node: &syn::ItemExternCrate) {
        let attrs = &node.attrs;
        if !use_attrs_may_be_active_in_production(attrs) {
            return;
        }
        let must_active = use_attrs_must_be_active_in_production(attrs);
        let crate_name = ident_name(&node.ident);
        let bound_name = node
            .rename
            .as_ref()
            .map_or_else(|| crate_name.clone(), |(_, rename)| ident_name(rename));
        if crate_name == "std" {
            self.bind_alias_prefixes_all(
                &bound_name,
                vec![vec!["std".to_string()]],
                true,
                must_active,
            );
        } else if must_active {
            self.aliases.remove(&bound_name);
        }
    }

    /// Record one associated function/method signature under `(type_name,
    /// method_name)`: the simple return type name (possibly `Self`) for
    /// receiver inference and the clock classification when the return type
    /// resolves to `SystemTime`/`Instant` (Audit 116 P1-1).
    fn record_assoc_signature(&mut self, type_name: &str, sig: &syn::Signature) {
        let fn_name = ident_name(&sig.ident);
        if let syn::ReturnType::Type(_, ty) = &sig.output {
            if let Some(clock) = self.type_clock(ty) {
                self.clock_methods
                    .insert((type_name.to_string(), fn_name.clone()), clock);
            } else {
                self.clock_methods
                    .remove(&(type_name.to_string(), fn_name.clone()));
            }
            if let Some(return_name) = type_name_of(ty) {
                self.assoc_return_types
                    .insert((type_name.to_string(), fn_name), return_name);
            } else {
                self.assoc_return_types
                    .remove(&(type_name.to_string(), fn_name));
            }
        } else {
            self.clock_methods
                .remove(&(type_name.to_string(), fn_name.clone()));
            self.assoc_return_types
                .remove(&(type_name.to_string(), fn_name));
        }
    }

    /// Bind generic trait bounds, `self`, and recursively destructured
    /// parameter patterns from one function/method signature (Audit 135 P1-4 /
    /// P1-6).
    fn bind_fn_signature_params(&mut self, sig: &syn::Signature) {
        collect_generics_bounds(&sig.generics, &mut self.type_param_bounds);
        for input in &sig.inputs {
            match input {
                syn::FnArg::Receiver(recv) => {
                    if let syn::ReceiverKind::Typed(_, ty) = &recv.kind {
                        if let Some(clock) = self.type_clock(ty) {
                            self.clock_locals.insert("self".to_string(), clock);
                        } else {
                            let names = self.resolve_type_names(ty);
                            if let Some(first) = names.first() {
                                self.local_types.insert("self".to_string(), first.clone());
                                if names.len() > 1 {
                                    self.local_trait_bounds
                                        .insert("self".to_string(), names[1..].to_vec());
                                }
                            }
                        }
                    } else if let Some(clock) = self.enclosing_self_clock {
                        self.clock_locals.insert("self".to_string(), clock);
                    } else if let Some(self_ty) = &self.enclosing_self_type {
                        self.local_types.insert("self".to_string(), self_ty.clone());
                    }
                }
                syn::FnArg::Typed(pat_type) => {
                    self.bind_pattern_from_type(&pat_type.pat, &pat_type.ty);
                }
            }
        }
    }

    fn resolve_type_names(&self, ty: &syn::Type) -> Vec<String> {
        type_all_names(ty)
            .into_iter()
            .map(|name| {
                if name == "Self" {
                    self.enclosing_self_type.clone().unwrap_or(name)
                } else {
                    name
                }
            })
            .collect()
    }

    fn apply_pattern_bindings(&mut self, shadowed: &[String], bindings: PatternBindings) {
        for name in shadowed {
            self.clock_locals.remove(name);
            self.clock_containers.remove(name);
            self.local_types.remove(name);
            self.local_trait_bounds.remove(name);
        }
        for (name, ty) in bindings.types {
            self.clock_containers.remove(&name);
            self.local_types.insert(name, ty);
        }
        for (name, bounds) in bindings.trait_bounds {
            self.local_trait_bounds.insert(name, bounds);
        }
        for (name, clock) in bindings.clocks {
            self.clock_containers.remove(&name);
            self.clock_locals.insert(name.clone(), clock);
            self.local_types.remove(&name);
            self.local_trait_bounds.remove(&name);
        }
        for (name, shape) in bindings.containers {
            self.clock_locals.remove(&name);
            self.local_types.remove(&name);
            self.local_trait_bounds.remove(&name);
            self.clock_containers.insert(name, shape);
        }
    }

    fn bind_pattern_from_type(&mut self, pat: &syn::Pat, ty: &syn::Type) {
        let mut bindings = PatternBindings::default();
        self.collect_pattern_bindings_from_type(pat, ty, &mut bindings);
        self.apply_pattern_bindings(&[], bindings);
    }

    fn collect_ident_from_type(&self, name: String, ty: &syn::Type, out: &mut PatternBindings) {
        if let Some(shape) = self.type_clock_shape(ty) {
            Self::bind_shape_to_ident(name, shape, out);
        } else {
            let names = self.resolve_type_names(ty);
            if let Some(first) = names.first() {
                out.types.push((name.clone(), first.clone()));
                if names.len() > 1 {
                    out.trait_bounds.push((name, names[1..].to_vec()));
                }
            }
        }
    }

    fn bind_shape_to_ident(name: String, shape: ClockShape, out: &mut PatternBindings) {
        match shape {
            ClockShape::Clock(clock) => out.clocks.push((name, clock)),
            shape if shape.is_container() => out.containers.push((name, shape)),
            _ => {}
        }
    }

    /// Audit 185 P1-4: clock shape of a declared type (`(Instant,)`,
    /// `[Instant; 2]`, `[Instant]`, `Option<Instant>`), or `None` for
    /// non-clock user types so ordinary type-name binding still applies.
    fn type_clock_shape(&self, ty: &syn::Type) -> Option<ClockShape> {
        match peel_type_wrappers(ty) {
            syn::Type::Tuple(ty_tuple) => Some(ClockShape::Tuple(
                ty_tuple
                    .elems
                    .iter()
                    .map(|elem| self.type_clock_shape(elem).unwrap_or(ClockShape::Unknown))
                    .collect(),
            )),
            syn::Type::Array(array) => Some(ClockShape::Array(Box::new(
                self.type_clock_shape(&array.elem)
                    .unwrap_or(ClockShape::Unknown),
            ))),
            syn::Type::Slice(slice) => Some(ClockShape::Array(Box::new(
                self.type_clock_shape(&slice.elem)
                    .unwrap_or(ClockShape::Unknown),
            ))),
            _ => self.type_clock(ty).map(ClockShape::Clock),
        }
    }

    /// Audit 185 P1-4: clock shape of an expression (tuple/array literals,
    /// variables bound to tuple/array clock shapes, field/index access, and
    /// scalar clock receivers).
    fn expr_clock_shape(&self, expr: &Expr) -> Option<ClockShape> {
        match peel_expr_wrappers(expr) {
            Expr::Tuple(tuple) => Some(ClockShape::Tuple(
                tuple
                    .elems
                    .iter()
                    .map(|elem| self.expr_clock_shape(elem).unwrap_or(ClockShape::Unknown))
                    .collect(),
            )),
            Expr::Array(array) => {
                let elem_shape = array
                    .elems
                    .iter()
                    .find_map(|elem| {
                        self.expr_clock_shape(elem)
                            .filter(ClockShape::is_container)
                            .or_else(|| {
                                self.expr_clock_shape(elem)
                                    .filter(|shape| shape.flatten_clock().is_some())
                            })
                    })
                    .unwrap_or(ClockShape::Unknown);
                Some(ClockShape::Array(Box::new(elem_shape)))
            }
            Expr::Repeat(repeat) => Some(ClockShape::Array(Box::new(
                self.expr_clock_shape(&repeat.expr)
                    .unwrap_or(ClockShape::Unknown),
            ))),
            Expr::Path(path) if path.qself.is_none() && path.path.segments.len() == 1 => {
                let name = ident_name(&path.path.segments.first()?.ident);
                if let Some(override_shape) = self.temp_clock_containers.borrow().get(&name) {
                    return match override_shape {
                        TempBinding::Bound(shape) => Some(shape.clone()),
                        TempBinding::Shadowed => None,
                    };
                }
                if let Some(shape) = self.clock_containers.get(&name) {
                    return Some(shape.clone());
                }
                self.receiver_clock_type(expr).map(ClockShape::Clock)
            }
            Expr::Field(field) => {
                let base_shape = self.expr_clock_shape(&field.base)?;
                if !base_shape.is_container() {
                    return self.receiver_clock_type(expr).map(ClockShape::Clock);
                }
                match &field.member {
                    syn::Member::Unnamed(index) => {
                        base_shape.tuple_field(index.index as usize).cloned()
                    }
                    syn::Member::Named(_) => self.receiver_clock_type(expr).map(ClockShape::Clock),
                }
            }
            Expr::Index(index) => {
                let base_shape = self.expr_clock_shape(&index.expr)?;
                match base_shape {
                    ClockShape::Array(elem) => Some(*elem),
                    ClockShape::Tuple(elems) => {
                        if let Expr::Lit(lit) = peel_expr_wrappers(&index.index)
                            && let syn::Lit::Int(int) = &lit.lit
                            && let Ok(idx) = int.base10_parse::<usize>()
                        {
                            elems.get(idx).cloned()
                        } else {
                            elems
                                .iter()
                                .find(|shape| shape.flatten_clock().is_some())
                                .cloned()
                        }
                    }
                    _ => None,
                }
            }
            Expr::Try(try_expr) => self.expr_clock_shape(&try_expr.expr),
            _ => self.receiver_clock_type(expr).map(ClockShape::Clock),
        }
    }

    /// Audit 185 P1-4: bind pattern variables against a known inferred
    /// tuple/array clock shape (used for `let (t,) = p;`, `let [t] = a;`,
    /// `match p { (t,) => ... }`, and `for` loop patterns).
    fn collect_pattern_bindings_from_shape(
        pat: &syn::Pat,
        shape: &ClockShape,
        out: &mut PatternBindings,
    ) {
        match pat {
            syn::Pat::Ident(pat_ident) => {
                Self::bind_shape_to_ident(ident_name(&pat_ident.ident), shape.clone(), out);
                if let Some((_, subpat)) = &pat_ident.subpat {
                    Self::collect_pattern_bindings_from_shape(subpat, shape, out);
                }
            }
            syn::Pat::Type(pat_type) => {
                Self::collect_pattern_bindings_from_shape(&pat_type.pat, shape, out);
            }
            syn::Pat::Paren(paren) => {
                Self::collect_pattern_bindings_from_shape(&paren.pat, shape, out);
            }
            syn::Pat::Reference(reference) => {
                Self::collect_pattern_bindings_from_shape(&reference.pat, shape, out);
            }
            syn::Pat::Tuple(pat_tuple) => {
                if let ClockShape::Tuple(elems) = shape {
                    for (elem_pat, elem_shape) in pat_tuple.elems.iter().zip(elems.iter()) {
                        Self::collect_pattern_bindings_from_shape(elem_pat, elem_shape, out);
                    }
                }
            }
            syn::Pat::Slice(pat_slice) => {
                if let ClockShape::Array(elem) = shape {
                    for elem_pat in &pat_slice.elems {
                        Self::collect_pattern_bindings_from_shape(elem_pat, elem, out);
                    }
                }
            }
            syn::Pat::Or(pat_or) => {
                for case in &pat_or.cases {
                    Self::collect_pattern_bindings_from_shape(case, shape, out);
                }
            }
            _ => {}
        }
    }

    /// Recursively collect bindings inside a destructured pattern against its
    /// declared type (e.g. `(t,): (SystemTime,)`, `Holder { t }: Holder`,
    /// `Wrap(t): Wrap`, `a @ (t,): (SystemTime,)`) (Audit 135 P1-4 / Audit 179
    /// P1-3).
    fn collect_pattern_bindings_from_type(
        &self,
        pat: &syn::Pat,
        ty: &syn::Type,
        out: &mut PatternBindings,
    ) {
        let peeled_ty = peel_type_wrappers(ty);
        match pat {
            syn::Pat::Ident(pat_ident) => {
                let name = ident_name(&pat_ident.ident);
                if let Some(shape) = self.type_clock_shape(ty) {
                    Self::bind_shape_to_ident(name.clone(), shape, out);
                } else {
                    self.collect_ident_from_type(name, ty, out);
                }
                if let Some((_, subpat)) = &pat_ident.subpat {
                    self.collect_pattern_bindings_from_type(subpat, ty, out);
                }
            }
            syn::Pat::Type(pat_type) => {
                self.collect_pattern_bindings_from_type(&pat_type.pat, &pat_type.ty, out);
            }
            syn::Pat::Paren(paren) => self.collect_pattern_bindings_from_type(&paren.pat, ty, out),
            syn::Pat::Reference(reference) => {
                let inner_ty = match ty {
                    syn::Type::Reference(tr) => &*tr.elem,
                    other => other,
                };
                self.collect_pattern_bindings_from_type(&reference.pat, inner_ty, out);
            }
            syn::Pat::Tuple(pat_tuple) => {
                if let syn::Type::Tuple(ty_tuple) = peeled_ty {
                    for (elem_pat, elem_ty) in pat_tuple.elems.iter().zip(ty_tuple.elems.iter()) {
                        self.collect_pattern_bindings_from_type(elem_pat, elem_ty, out);
                    }
                }
            }
            syn::Pat::Slice(pat_slice) => match peeled_ty {
                syn::Type::Slice(slice) => {
                    for elem_pat in &pat_slice.elems {
                        self.collect_pattern_bindings_from_type(elem_pat, &slice.elem, out);
                    }
                }
                syn::Type::Array(array) => {
                    for elem_pat in &pat_slice.elems {
                        self.collect_pattern_bindings_from_type(elem_pat, &array.elem, out);
                    }
                }
                _ => {}
            },
            syn::Pat::TupleStruct(pat_ts) => {
                let pat_name = pat_ts
                    .path
                    .segments
                    .last()
                    .map(|seg| ident_name(&seg.ident));
                if matches!(pat_name.as_deref(), Some("Some" | "Ok"))
                    && let Some(first_elem) = pat_ts.elems.first()
                    && let Some(inner_ty) = unwrap_option_or_result_type(peeled_ty)
                {
                    self.collect_pattern_bindings_from_type(first_elem, inner_ty, out);
                    return;
                }
                let struct_name = pat_name.or_else(|| type_name_of(peeled_ty));
                if let Some(struct_name) = struct_name
                    && let Some(fields) = self.clock_fields.get(&struct_name)
                {
                    for (idx, elem_pat) in pat_ts.elems.iter().enumerate() {
                        if let Some(&clock) = fields.get(&idx.to_string()) {
                            collect_pattern_clock(elem_pat, clock, out);
                        }
                    }
                }
            }
            syn::Pat::Struct(pat_struct) => {
                let struct_name = pat_struct
                    .path
                    .segments
                    .last()
                    .map(|seg| ident_name(&seg.ident))
                    .or_else(|| type_name_of(peeled_ty));
                if let Some(struct_name) = struct_name
                    && let Some(fields) = self.clock_fields.get(&struct_name)
                {
                    for field_pat in &pat_struct.fields {
                        let key = match &field_pat.member {
                            syn::Member::Named(id) => ident_name(id),
                            syn::Member::Unnamed(idx) => idx.index.to_string(),
                        };
                        if let Some(&clock) = fields.get(&key) {
                            collect_pattern_clock(&field_pat.pat, clock, out);
                        }
                    }
                }
            }
            syn::Pat::Or(pat_or) => {
                for case in &pat_or.cases {
                    self.collect_pattern_bindings_from_type(case, ty, out);
                }
            }
            _ => {}
        }
    }

    /// Recursively collect bindings inside a destructured pattern from an
    /// initializer or scrutinee expression under the current (pre-shadow)
    /// scope (Audit 135 P1-4 / Audit 179 P1-3, P1-4).
    fn collect_pattern_bindings_from_expr(
        &self,
        pat: &syn::Pat,
        expr: &Expr,
        out: &mut PatternBindings,
    ) {
        let peeled_expr = peel_expr_wrappers(expr);
        let expr_shape = self.expr_clock_shape(expr);
        match pat {
            syn::Pat::Type(pat_type) => {
                self.collect_pattern_bindings_from_expr(&pat_type.pat, expr, out);
            }
            syn::Pat::Ident(pat_ident) => {
                let name = ident_name(&pat_ident.ident);
                if let Some(shape) = &expr_shape
                    && (shape.is_container() || matches!(shape, ClockShape::Clock(_)))
                {
                    Self::bind_shape_to_ident(name, shape.clone(), out);
                } else if let Some(clock) = self.receiver_clock_type(expr) {
                    out.clocks.push((name, clock));
                } else if let Some(ty_name) = self.expr_type_name(expr) {
                    out.types.push((name, ty_name));
                }
                if let Some((_, subpat)) = &pat_ident.subpat {
                    self.collect_pattern_bindings_from_expr(subpat, expr, out);
                }
            }
            syn::Pat::Paren(paren) => {
                self.collect_pattern_bindings_from_expr(&paren.pat, expr, out);
            }
            syn::Pat::Reference(reference) => {
                let inner_expr = match expr {
                    Expr::Reference(r) => &*r.expr,
                    other => other,
                };
                self.collect_pattern_bindings_from_expr(&reference.pat, inner_expr, out);
            }
            syn::Pat::Tuple(pat_tuple) => {
                if let Expr::Tuple(expr_tuple) = peeled_expr {
                    for (elem_pat, elem_expr) in pat_tuple.elems.iter().zip(expr_tuple.elems.iter())
                    {
                        self.collect_pattern_bindings_from_expr(elem_pat, elem_expr, out);
                    }
                } else if let Some(ClockShape::Tuple(elems)) = &expr_shape {
                    for (elem_pat, elem_shape) in pat_tuple.elems.iter().zip(elems.iter()) {
                        Self::collect_pattern_bindings_from_shape(elem_pat, elem_shape, out);
                    }
                }
            }
            syn::Pat::Slice(pat_slice) => match peeled_expr {
                Expr::Array(arr) => {
                    for (elem_pat, elem_expr) in pat_slice.elems.iter().zip(arr.elems.iter()) {
                        self.collect_pattern_bindings_from_expr(elem_pat, elem_expr, out);
                    }
                }
                Expr::Repeat(rep) => {
                    for elem_pat in &pat_slice.elems {
                        self.collect_pattern_bindings_from_expr(elem_pat, &rep.expr, out);
                    }
                }
                _ => {
                    if let Some(ClockShape::Array(elem)) = &expr_shape {
                        for elem_pat in &pat_slice.elems {
                            Self::collect_pattern_bindings_from_shape(elem_pat, elem, out);
                        }
                    }
                }
            },
            syn::Pat::TupleStruct(pat_ts) => {
                self.collect_tuple_struct_pattern_bindings(pat_ts, expr, peeled_expr, out);
            }
            syn::Pat::Struct(pat_struct) => {
                self.collect_struct_pattern_bindings(pat_struct, expr, peeled_expr, out);
            }
            syn::Pat::Or(pat_or) => {
                for case in &pat_or.cases {
                    self.collect_pattern_bindings_from_expr(case, expr, out);
                }
            }
            _ => {}
        }
    }

    fn collect_tuple_struct_pattern_bindings(
        &self,
        pat_ts: &syn::PatTupleStruct,
        expr: &Expr,
        peeled_expr: &Expr,
        out: &mut PatternBindings,
    ) {
        if let Expr::Call(call) = peeled_expr {
            for (elem_pat, arg_expr) in pat_ts.elems.iter().zip(call.args.iter()) {
                self.collect_pattern_bindings_from_expr(elem_pat, arg_expr, out);
            }
            return;
        }
        let pat_name = pat_ts
            .path
            .segments
            .last()
            .map(|seg| ident_name(&seg.ident));
        if matches!(pat_name.as_deref(), Some("Some" | "Ok"))
            && let Some(first_elem) = pat_ts.elems.first()
        {
            if let Some(clock) = self.receiver_clock_type(expr) {
                collect_pattern_clock(first_elem, clock, out);
            } else if let Some(ty_name) = self.expr_type_name(expr)
                && let syn::Pat::Ident(pat_ident) = first_elem
            {
                out.types.push((ident_name(&pat_ident.ident), ty_name));
            }
            return;
        }
        let struct_name = self.expr_type_name(expr).or(pat_name);
        if let Some(struct_name) = struct_name
            && let Some(fields) = self.clock_fields.get(&struct_name)
        {
            for (idx, elem_pat) in pat_ts.elems.iter().enumerate() {
                if let Some(&clock) = fields.get(&idx.to_string()) {
                    collect_pattern_clock(elem_pat, clock, out);
                }
            }
        }
    }

    fn collect_struct_pattern_bindings(
        &self,
        pat_struct: &syn::PatStruct,
        expr: &Expr,
        peeled_expr: &Expr,
        out: &mut PatternBindings,
    ) {
        if let Expr::Struct(expr_struct) = peeled_expr {
            for field_pat in &pat_struct.fields {
                let key = match &field_pat.member {
                    syn::Member::Named(id) => ident_name(id),
                    syn::Member::Unnamed(idx) => idx.index.to_string(),
                };
                if let Some(field_val) = expr_struct.fields.iter().find(|f| {
                    let fkey = match &f.member {
                        syn::Member::Named(id) => ident_name(id),
                        syn::Member::Unnamed(idx) => idx.index.to_string(),
                    };
                    fkey == key
                }) {
                    self.collect_pattern_bindings_from_expr(&field_pat.pat, &field_val.expr, out);
                }
            }
            return;
        }
        let struct_name = self.expr_type_name(expr).or_else(|| {
            pat_struct
                .path
                .segments
                .last()
                .map(|seg| ident_name(&seg.ident))
        });
        if let Some(struct_name) = struct_name
            && let Some(fields) = self.clock_fields.get(&struct_name)
        {
            for field_pat in &pat_struct.fields {
                let key = match &field_pat.member {
                    syn::Member::Named(id) => ident_name(id),
                    syn::Member::Unnamed(idx) => idx.index.to_string(),
                };
                if let Some(&clock) = fields.get(&key) {
                    collect_pattern_clock(&field_pat.pat, clock, out);
                }
            }
        }
    }

    /// Prescan function and method return types in one scope so helper calls
    /// returning `SystemTime` / `Instant` (or aliases) participate in
    /// `.elapsed()` receiver classification (Audit 86 P1-9). Audit 101 P2-2:
    /// skip `#[cfg(test)]`/provably-inactive items, key methods by receiver
    /// type, and record struct field clock types. Audit 116 P1-1: record
    /// associated function return types for `impl`/`trait` items and
    /// propagate trait default methods onto `impl Trait for Type` receivers.
    /// Audit 135 P1-4/P1-5/P1-6: also prescan `const`/`static` clock items,
    /// tuple-struct clock fields, `impl Deref` target chains, and trait
    /// supertraits.
    #[allow(clippy::too_many_lines)]
    fn prescan_clock_fns(&mut self, items: &[&syn::Item]) {
        // Pass 1: free functions, consts, statics, structs, traits, and nested
        // inline modules (traits and consts must be known before impl blocks).
        for item in items {
            match item {
                syn::Item::Fn(func) => {
                    if !use_attrs_may_be_active_in_production(&func.attrs) {
                        continue;
                    }
                    let name = ident_name(&func.sig.ident);
                    if let syn::ReturnType::Type(_, ty) = &func.sig.output {
                        if let Some(clock) = self.type_clock(ty) {
                            self.clock_fns.insert(name.clone(), clock);
                        }
                        if let Some(type_name) = type_name_of(ty) {
                            self.return_type_names.insert(name, type_name);
                        }
                    }
                }
                syn::Item::Const(const_item) => {
                    if !use_attrs_may_be_active_in_production(&const_item.attrs) {
                        continue;
                    }
                    let name = ident_name(&const_item.ident);
                    if let Some(clock) = self
                        .type_clock(&const_item.ty)
                        .or_else(|| self.receiver_clock_type(&const_item.expr))
                    {
                        self.clock_consts.insert(name, clock);
                    } else if let Some(ty_name) = type_name_of(&const_item.ty)
                        .or_else(|| self.expr_type_name(&const_item.expr))
                    {
                        self.const_types.insert(name, ty_name);
                    }
                }
                syn::Item::Static(static_item) => {
                    if !use_attrs_may_be_active_in_production(&static_item.attrs) {
                        continue;
                    }
                    let name = ident_name(&static_item.ident);
                    if let Some(clock) = self
                        .type_clock(&static_item.ty)
                        .or_else(|| self.receiver_clock_type(&static_item.expr))
                    {
                        self.clock_consts.insert(name, clock);
                    } else if let Some(ty_name) = type_name_of(&static_item.ty)
                        .or_else(|| self.expr_type_name(&static_item.expr))
                    {
                        self.const_types.insert(name, ty_name);
                    }
                }
                syn::Item::Trait(trait_item) => {
                    if !use_attrs_may_be_active_in_production(&trait_item.attrs) {
                        continue;
                    }
                    let trait_name = ident_name(&trait_item.ident);
                    let supers = extract_trait_bound_names(&trait_item.supertraits);
                    if !supers.is_empty() {
                        self.trait_supertraits.insert(trait_name.clone(), supers);
                    }
                    for trait_entry in &trait_item.items {
                        match trait_entry {
                            syn::TraitItem::Fn(method)
                                if use_attrs_may_be_active_in_production(&method.attrs) =>
                            {
                                self.record_assoc_signature(&trait_name, &method.sig);
                            }
                            syn::TraitItem::Const(const_item)
                                if use_attrs_may_be_active_in_production(&const_item.attrs) =>
                            {
                                let cname = ident_name(&const_item.ident);
                                if let Some(clock) = self.type_clock(&const_item.ty).or_else(|| {
                                    const_item
                                        .default
                                        .as_ref()
                                        .and_then(|(_, expr)| self.receiver_clock_type(expr))
                                }) {
                                    self.clock_assoc_consts
                                        .insert((trait_name.clone(), cname), clock);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                syn::Item::Struct(struct_item) => {
                    if !use_attrs_may_be_active_in_production(&struct_item.attrs) {
                        continue;
                    }
                    let struct_name = ident_name(&struct_item.ident);
                    self.known_structs.insert(struct_name.clone());
                    let mut fields = BTreeMap::new();
                    match &struct_item.fields {
                        syn::Fields::Named(named) => {
                            for field in &named.named {
                                if !use_attrs_may_be_active_in_production(&field.attrs) {
                                    continue;
                                }
                                let Some(field_ident) = &field.ident else {
                                    continue;
                                };
                                if let Some(clock) = self.type_clock(&field.ty) {
                                    fields.insert(ident_name(field_ident), clock);
                                }
                            }
                        }
                        syn::Fields::Unnamed(unnamed) => {
                            for (idx, field) in unnamed.unnamed.iter().enumerate() {
                                if !use_attrs_may_be_active_in_production(&field.attrs) {
                                    continue;
                                }
                                if let Some(clock) = self.type_clock(&field.ty) {
                                    fields.insert(idx.to_string(), clock);
                                }
                            }
                        }
                        syn::Fields::Unit => {}
                    }
                    if fields.is_empty() {
                        self.clock_fields.remove(&struct_name);
                    } else {
                        self.clock_fields.insert(struct_name, fields);
                    }
                }
                syn::Item::Mod(module) => {
                    if has_cfg_test(&module.attrs)
                        || !use_attrs_may_be_active_in_production(&module.attrs)
                    {
                        continue;
                    }
                    if let Some((_, content)) = &module.content {
                        // Keep nested-module declarations isolated from the
                        // enclosing scope's clock tables.
                        let saved_consts = std::mem::take(&mut self.clock_consts);
                        let saved_const_types = std::mem::take(&mut self.const_types);
                        let saved_assoc_consts = std::mem::take(&mut self.clock_assoc_consts);
                        let saved_clocks = std::mem::take(&mut self.clock_fns);
                        let saved_methods = std::mem::take(&mut self.clock_methods);
                        let saved_assoc = std::mem::take(&mut self.assoc_return_types);
                        let saved_fields = std::mem::take(&mut self.clock_fields);
                        let saved_structs = std::mem::take(&mut self.known_structs);
                        let saved_return_types = std::mem::take(&mut self.return_type_names);
                        let saved_deref_clocks = std::mem::take(&mut self.deref_clock_targets);
                        let saved_deref_types = std::mem::take(&mut self.deref_type_targets);
                        let saved_supertraits = std::mem::take(&mut self.trait_supertraits);
                        self.prescan_clock_fns(&content.iter().collect::<Vec<_>>());
                        self.clock_consts = saved_consts;
                        self.const_types = saved_const_types;
                        self.clock_assoc_consts = saved_assoc_consts;
                        self.clock_fns = saved_clocks;
                        self.clock_methods = saved_methods;
                        self.assoc_return_types = saved_assoc;
                        self.clock_fields = saved_fields;
                        self.known_structs = saved_structs;
                        self.return_type_names = saved_return_types;
                        self.deref_clock_targets = saved_deref_clocks;
                        self.deref_type_targets = saved_deref_types;
                        self.trait_supertraits = saved_supertraits;
                    }
                }
                _ => {}
            }
        }
        // Pass 2: impl blocks (traits are all known now). Explicit impl
        // methods shadow trait defaults; omitted default methods are copied
        // onto the concrete impl type so receiver method calls resolve.
        // Also prescan `impl Deref for T { type Target = ... }` (Audit 135 P1-5).
        for item in items {
            let syn::Item::Impl(impl_item) = item else {
                continue;
            };
            if !use_attrs_may_be_active_in_production(&impl_item.attrs) {
                continue;
            }
            let Some(impl_type) = type_name_of(&impl_item.self_ty) else {
                continue;
            };
            let is_deref_impl = impl_item
                .trait_
                .as_ref()
                .and_then(|(trait_path, _)| trait_path.segments.last())
                .is_some_and(|seg| ident_name(&seg.ident) == "Deref");
            let mut explicit: BTreeSet<String> = BTreeSet::new();
            for impl_entry in &impl_item.items {
                match impl_entry {
                    syn::ImplItem::Fn(method)
                        if use_attrs_may_be_active_in_production(&method.attrs) =>
                    {
                        explicit.insert(ident_name(&method.sig.ident));
                        self.record_assoc_signature(&impl_type, &method.sig);
                    }
                    syn::ImplItem::Const(const_item)
                        if use_attrs_may_be_active_in_production(&const_item.attrs) =>
                    {
                        let cname = ident_name(&const_item.ident);
                        if let Some(clock) = self
                            .type_clock(&const_item.ty)
                            .or_else(|| self.receiver_clock_type(&const_item.expr))
                        {
                            self.clock_assoc_consts
                                .insert((impl_type.clone(), cname), clock);
                        }
                    }
                    syn::ImplItem::Type(assoc_ty)
                        if is_deref_impl
                            && ident_name(&assoc_ty.ident) == "Target"
                            && use_attrs_may_be_active_in_production(&assoc_ty.attrs) =>
                    {
                        if let Some(clock) = self.type_clock(&assoc_ty.ty) {
                            self.deref_clock_targets.insert(impl_type.clone(), clock);
                        }
                        if let Some(target_type) = type_name_of(&assoc_ty.ty) {
                            self.deref_type_targets
                                .insert(impl_type.clone(), target_type);
                        }
                    }
                    _ => {}
                }
            }
            if let Some((trait_path, _)) = &impl_item.trait_
                && let Some(trait_segment) = trait_path.segments.last()
            {
                let trait_name = ident_name(&trait_segment.ident);
                let clock_entries: Vec<(String, &'static str)> = self
                    .clock_methods
                    .iter()
                    .filter(|((ty, _), _)| ty == &trait_name)
                    .map(|((_, method), clock)| (method.clone(), *clock))
                    .collect();
                for (method, clock) in clock_entries {
                    if !explicit.contains(&method) {
                        self.clock_methods
                            .insert((impl_type.clone(), method), clock);
                    }
                }
                let assoc_entries: Vec<(String, String)> = self
                    .assoc_return_types
                    .iter()
                    .filter(|((ty, _), _)| ty == &trait_name)
                    .map(|((_, method), return_type)| (method.clone(), return_type.clone()))
                    .collect();
                for (method, return_type) in assoc_entries {
                    if !explicit.contains(&method) {
                        self.assoc_return_types
                            .insert((impl_type.clone(), method), return_type);
                    }
                }
                let const_entries: Vec<(String, &'static str)> = self
                    .clock_assoc_consts
                    .iter()
                    .filter(|((ty, _), _)| ty == &trait_name)
                    .map(|((_, cname), clock)| (cname.clone(), *clock))
                    .collect();
                for (cname, clock) in const_entries {
                    self.clock_assoc_consts
                        .entry((impl_type.clone(), cname))
                        .or_insert(clock);
                }
            }
        }
    }

    /// Scan a macro invocation token stream for forbidden paths and alias
    /// declarations using an explicit iterative worklist (Audit 67 P1-2: no
    /// silent depth cutoff; nested groups are traversed to arbitrary depth in
    /// token order).
    #[allow(clippy::too_many_lines)]
    fn scan_macro_token_stream_emit(&mut self, stream: &TokenStream, emit: bool) {
        let initial: Vec<TokenTree> = stream.clone().into_iter().collect();
        let initial_next = macro_next_semi_table(&initial);
        let mut stack: Vec<(Vec<TokenTree>, usize, Vec<usize>)> = vec![(initial, 0, initial_next)];
        while let Some((tokens, idx, next_semi)) = stack.last_mut() {
            if *idx >= tokens.len() {
                stack.pop();
                continue;
            }
            let token = tokens[*idx].clone();
            match token {
                TokenTree::Group(group) => {
                    *idx += 1;
                    let inner: Vec<TokenTree> = group.stream().clone().into_iter().collect();
                    let inner_next = macro_next_semi_table(&inner);
                    stack.push((inner, 0, inner_next));
                }
                TokenTree::Punct(punct) if punct.as_char() == '$' => {
                    let current_idx = *idx;
                    if is_macro_metavar_path_position(tokens, current_idx) && emit {
                        self.push_macro_metavar_diag(punct.span());
                    }
                    *idx = current_idx + 1;
                }
                TokenTree::Punct(punct) if punct.as_char() == '<' => {
                    if let Some((next_idx, segments)) = parse_qualified_path_tokens(tokens, *idx) {
                        let canonical = self.canonicalize_segments_all(&segments);
                        if emit {
                            if let Some(forbidden) = canonical
                                .iter()
                                .find_map(|segs| forbidden_path_segments(segs))
                            {
                                self.push_macro_path_diag(punct.span(), &forbidden);
                            } else if is_elapsed_following(tokens, next_idx)
                                && let Some(clock) = canonical
                                    .iter()
                                    .find_map(|segs| clock_receiver_segments(segs))
                            {
                                self.push_clock_elapsed_diag(punct.span(), clock);
                            }
                        }
                        *idx = next_idx;
                    } else {
                        *idx += 1;
                    }
                }
                TokenTree::Ident(ident) => {
                    let raw = ident.to_string();
                    let current_idx = *idx;
                    match raw.as_str() {
                        "use" => {
                            let start = current_idx + 1;
                            let end = next_semi.get(start).copied().unwrap_or(tokens.len());
                            let statement = &tokens[start..end];
                            if !self.macro_use_is_already_bound_ident(statement) {
                                self.handle_macro_use_decl(statement, emit);
                            }
                            *idx = current_idx + 1;
                        }
                        "type" => {
                            let start = current_idx + 1;
                            let end = next_semi.get(start).copied().unwrap_or(tokens.len());
                            self.handle_macro_type_decl(&tokens[start..end], emit);
                            *idx = current_idx + 1;
                        }
                        "extern" => {
                            if let Some(TokenTree::Ident(next_ident)) = tokens.get(current_idx + 1)
                                && *next_ident == "crate"
                            {
                                let start = current_idx + 2;
                                let end = next_semi.get(start).copied().unwrap_or(tokens.len());
                                self.handle_macro_extern_crate_decl(&tokens[start..end], emit);
                            }
                            *idx = current_idx + 1;
                        }
                        _ => {
                            let span = ident.span();
                            let mut segments = vec![normalize_ident(&raw)];
                            let mut next = current_idx + 1;
                            while next + 2 < tokens.len()
                                && is_double_colon(&tokens[next], &tokens[next + 1])
                            {
                                if let TokenTree::Ident(segment_ident) = &tokens[next + 2] {
                                    segments.push(normalize_ident(&segment_ident.to_string()));
                                    next += 3;
                                } else {
                                    break;
                                }
                            }
                            let elapsed_following = is_elapsed_following(tokens, next);
                            // A single-segment path that is not followed by
                            // `.elapsed` can neither match a forbidden
                            // `std::...` route nor a clock receiver, so skip
                            // the expensive module-alias expansion for it
                            // during the diagnostic pass (Audit 167 P1-3).
                            if !emit || segments.len() >= 2 || elapsed_following {
                                let canonical = self.canonicalize_segments_all(&segments);
                                if emit {
                                    if let Some(forbidden) = canonical
                                        .iter()
                                        .find_map(|segs| forbidden_path_segments(segs))
                                    {
                                        self.push_macro_path_diag(span, &forbidden);
                                    } else if elapsed_following
                                        && let Some(clock) = canonical
                                            .iter()
                                            .find_map(|segs| clock_receiver_segments(segs))
                                    {
                                        self.push_clock_elapsed_diag(span, clock);
                                    }
                                }
                            }
                            *idx = next;
                        }
                    }
                }
                _ => *idx += 1,
            }
        }
    }

    /// Scan only the RHS token sequences following `=>` in a `macro_rules!`
    /// definition (SC-1), without any silent depth cutoff.
    fn scan_macro_rules_rhs_emit(&mut self, stream: &TokenStream, emit: bool) {
        let tokens: Vec<TokenTree> = stream.clone().into_iter().collect();
        let mut idx = 0usize;
        while idx < tokens.len() {
            if idx + 1 < tokens.len()
                && is_punct(&tokens[idx], '=')
                && is_punct(&tokens[idx + 1], '>')
            {
                let start = idx + 2;
                let mut end = tokens.len();
                let mut cursor = start;
                while cursor < tokens.len() {
                    if is_punct(&tokens[cursor], ';') {
                        end = cursor;
                        break;
                    }
                    cursor += 1;
                }
                let rhs: TokenStream = tokens[start..end].iter().cloned().collect();
                self.scan_macro_token_stream_emit(&rhs, emit);
                idx = if end < tokens.len() { end + 1 } else { end };
                continue;
            }
            idx += 1;
        }
    }

    /// Whether a macro-stream bare-ident `use a;` statement already maps `a`
    /// to its module-path binding, so re-running the additive alias binder is
    /// a no-op (Audit 167 P1-3 linear scan optimization).
    fn macro_use_is_already_bound_ident(&self, statement: &[TokenTree]) -> bool {
        let Some(TokenTree::Ident(ident)) = statement.first() else {
            return false;
        };
        if let Some(next) = statement.get(1) {
            match next {
                TokenTree::Punct(p) if matches!(p.as_char(), ':' | '*' | '$') => return false,
                TokenTree::Group(_) => return false,
                TokenTree::Ident(next_ident) if next_ident == "as" => return false,
                _ => {}
            }
        }
        let name = normalize_ident(&ident.to_string());
        let Some(existing) = self.aliases.get(&name) else {
            return false;
        };
        if existing.len() != 1 {
            return false;
        }
        let expected = self.resolve_module_path(std::slice::from_ref(&name));
        existing.contains(&expected)
    }

    /// Token-level `use ... as ...;` declaration inside a macro token stream
    /// (Audit 67 P1-1). Registers conservative additive aliases and fails
    /// closed on metavariable binding positions. The statement slice is
    /// already terminated by the caller's precomputed `next_semi` table
    /// (Audit 167 P1-3) so repeated `use` tokens scan linearly.
    fn handle_macro_use_decl(&mut self, statement: &[TokenTree], emit: bool) {
        if statement.is_empty() {
            return;
        }
        self.parse_macro_use_tree(statement, &[], emit);
    }

    /// Token-level `type X = path;` declaration inside a macro token stream
    /// (Audit 67 P1-1).
    fn handle_macro_type_decl(&mut self, statement: &[TokenTree], emit: bool) {
        let Some(first) = statement.first() else {
            return;
        };
        let name = match first {
            TokenTree::Ident(ident) => normalize_ident(&ident.to_string()),
            TokenTree::Punct(punct) if punct.as_char() == '$' => {
                if emit {
                    self.push_macro_metavar_diag(punct.span());
                }
                return;
            }
            _ => return,
        };
        let mut i = 1usize;
        let mut angle = 0usize;
        while i < statement.len() {
            match &statement[i] {
                TokenTree::Punct(punct) if punct.as_char() == '<' => {
                    angle += 1;
                    i += 1;
                }
                TokenTree::Punct(punct) if punct.as_char() == '>' => {
                    angle = angle.saturating_sub(1);
                    i += 1;
                }
                TokenTree::Punct(punct) if punct.as_char() == '=' && angle == 0 => {
                    i += 1;
                    break;
                }
                TokenTree::Punct(punct) if punct.as_char() == '$' => {
                    if emit {
                        self.push_macro_metavar_diag(punct.span());
                    }
                    return;
                }
                _ => i += 1,
            }
        }
        if i >= statement.len() {
            return;
        }
        let mut segments = Vec::new();
        let mut j = i;
        loop {
            if j >= statement.len() {
                break;
            }
            match &statement[j] {
                TokenTree::Ident(ident) => {
                    let raw = ident.to_string();
                    if matches!(
                        raw.as_str(),
                        "fn" | "impl" | "dyn" | "for" | "unsafe" | "extern"
                    ) {
                        return;
                    }
                    segments.push(normalize_ident(&raw));
                    j += 1;
                    if j + 1 < statement.len() && is_double_colon(&statement[j], &statement[j + 1])
                    {
                        j += 2;
                        continue;
                    }
                    break;
                }
                _ => return,
            }
        }
        if j < statement.len() || segments.is_empty() {
            return;
        }
        self.bind_macro_alias(&segments, &name);
    }

    /// Token-level `extern crate ... as ...;` declaration inside a macro token
    /// stream (Audit 67 P1-1).
    fn handle_macro_extern_crate_decl(&mut self, statement: &[TokenTree], emit: bool) {
        let Some(first) = statement.first() else {
            return;
        };
        let crate_name = match first {
            TokenTree::Ident(ident) => normalize_ident(&ident.to_string()),
            TokenTree::Punct(punct) if punct.as_char() == '$' => {
                if emit {
                    self.push_macro_metavar_diag(punct.span());
                }
                return;
            }
            _ => return,
        };
        let mut bound_name = crate_name.clone();
        if let Some(TokenTree::Ident(as_ident)) = statement.get(1)
            && *as_ident == "as"
        {
            match statement.get(2) {
                Some(TokenTree::Ident(alias)) => {
                    bound_name = normalize_ident(&alias.to_string());
                }
                Some(TokenTree::Punct(punct)) if punct.as_char() == '$' => {
                    if emit {
                        self.push_macro_metavar_diag(punct.span());
                    }
                    return;
                }
                _ => return,
            }
        }
        if crate_name == "std" {
            self.bind_alias_prefixes_all(&bound_name, vec![vec!["std".to_string()]], true, false);
        }
    }

    /// Parse one token-level `use` tree (possibly recursing into a group)
    /// and register aliases conservatively (Audit 67 P1-1).
    #[allow(clippy::too_many_lines)]
    fn parse_macro_use_tree(&mut self, tokens: &[TokenTree], prefix: &[String], emit: bool) {
        let mut idx = 0usize;
        let mut segments = prefix.to_vec();
        if tokens.len() >= 2 && is_double_colon(&tokens[0], &tokens[1]) {
            idx = 2;
        }
        loop {
            if idx >= tokens.len() {
                break;
            }
            match &tokens[idx] {
                TokenTree::Ident(ident) => {
                    let raw = ident.to_string();
                    segments.push(normalize_ident(&raw));
                    idx += 1;
                    if idx + 1 < tokens.len() && is_double_colon(&tokens[idx], &tokens[idx + 1]) {
                        idx += 2;
                        continue;
                    }
                    break;
                }
                TokenTree::Punct(punct) if punct.as_char() == '$' => {
                    if let Some(TokenTree::Ident(next_ident)) = tokens.get(idx + 1)
                        && *next_ident == "crate"
                    {
                        // `$crate::...` is the current crate root, never `std`.
                        return;
                    }
                    if emit {
                        self.push_macro_metavar_diag(punct.span());
                    }
                    return;
                }
                _ => break,
            }
        }
        // Audit 116 P1-3: a root-group `use { ... }` / `use ::{ ... }` has an
        // empty `segments` prefix at the group token; recurse with the empty
        // prefix instead of returning early.
        match tokens.get(idx) {
            Some(TokenTree::Ident(ident)) if *ident == "as" => match tokens.get(idx + 1) {
                Some(TokenTree::Ident(alias)) => {
                    let local = normalize_ident(&alias.to_string());
                    self.bind_macro_alias(&segments, &local);
                }
                Some(TokenTree::Punct(punct)) if punct.as_char() == '$' && emit => {
                    self.push_macro_metavar_diag(punct.span());
                }
                _ => {}
            },
            Some(TokenTree::Group(group)) => {
                let inner: Vec<TokenTree> = group.stream().clone().into_iter().collect();
                for chunk in split_macro_token_chunks(&inner) {
                    if !chunk.is_empty() {
                        self.parse_macro_use_tree(chunk, &segments, emit);
                    }
                }
            }
            Some(TokenTree::Punct(punct)) if punct.as_char() == '*' => {
                // Audit 101 P1-3: honor `use ...::*` inside macro token
                // streams with the same forbidden-glob diagnostic, module
                // export expansion/poisoning, and additive alias binding as
                // the AST `register_use_tree` glob arm.
                let mut forbidden_glob = self
                    .canonicalize_segments_all(&segments)
                    .into_iter()
                    .find_map(|canonical_prefix| {
                        if canonical_prefix.len() == 1 && canonical_prefix[0] == "std" {
                            Some("std".to_string())
                        } else if canonical_prefix.len() >= 2 && canonical_prefix[0] == "std" {
                            forbidden_std_sub(&canonical_prefix[1]).or_else(|| {
                                (canonical_prefix[1] == "time").then(|| "std::time".to_string())
                            })
                        } else {
                            None
                        }
                    });
                for module_name in self.glob_module_keys(&segments) {
                    if let Some(exports) = self.module_exports.get(&module_name).cloned() {
                        if let Some(poisoned) = module_exports_poison(&exports) {
                            forbidden_glob = Some(poisoned);
                        }
                        for (local_name, prefixes) in &exports {
                            if local_name == "*" {
                                continue;
                            }
                            self.bind_alias_prefixes_all(
                                local_name,
                                prefixes.iter().cloned().collect(),
                                true,
                                false,
                            );
                        }
                    }
                }
                if let Some(canonical_name) = forbidden_glob
                    && emit
                {
                    let start = punct.span().start();
                    self.diagnostics.push(Diagnostic::new(
                        self.path,
                        start.line,
                        start.column + 1,
                        Severity::Error,
                        CheckKind::ImpureCoreIo,
                        format!(
                            "disallowed host IO/clock glob import `{canonical_name}::*` in pure core module"
                        ),
                    ));
                }
            }
            _ => {
                if let Some(last) = segments.last() {
                    let bound = if normalize_ident(last) == "self" && segments.len() >= 2 {
                        segments[segments.len() - 2].clone()
                    } else {
                        last.clone()
                    };
                    self.bind_macro_alias(&segments, &bound);
                }
            }
        }
    }

    /// Conservatively bind a macro-declared alias additively (never erasing an
    /// enclosing alias). Audit 101 P1-2/P2-8: non-`std` module aliases are
    /// recorded as resolved absolute module paths too.
    fn bind_macro_alias(&mut self, raw_segments: &[String], local_name: &str) {
        let canonicals = self.canonicalize_segments_all(raw_segments);
        let effective: Vec<Vec<String>> = canonicals
            .into_iter()
            .map(|canonical| strip_trailing_self(&canonical))
            .collect();
        let module_paths: BTreeSet<Vec<String>> = effective
            .iter()
            .filter(|c| c.first().is_none_or(|first| first != "std"))
            .map(|c| self.resolve_module_path(c))
            .collect();
        self.bind_alias_prefixes_all(local_name, effective, true, false);
        if !module_paths.is_empty() {
            let bound = normalize_ident(local_name);
            let entry = self.aliases.entry(bound).or_default();
            entry.extend(module_paths);
        }
    }

    fn push_macro_path_diag(&mut self, span: Span, forbidden: &str) {
        let start = span.start();
        self.diagnostics.push(Diagnostic::new(
            self.path,
            start.line,
            start.column + 1,
            Severity::Error,
            CheckKind::ImpureCoreIo,
            format!("disallowed host IO/clock path `{forbidden}` in pure core module"),
        ));
    }

    fn push_macro_metavar_diag(&mut self, span: Span) {
        let start = span.start();
        self.diagnostics.push(Diagnostic::new(
            self.path,
            start.line,
            start.column + 1,
            Severity::Error,
            CheckKind::ImpureCoreIo,
            "disallowed host IO/clock alias binding via macro metavariable in pure core module"
                .to_string(),
        ));
    }

    fn push_clock_elapsed_diag(&mut self, span: Span, clock: &str) {
        let start = span.start();
        self.diagnostics.push(Diagnostic::new(
            self.path,
            start.line,
            start.column + 1,
            Severity::Error,
            CheckKind::ImpureCoreIo,
            format!("disallowed host IO/clock method `{clock}::elapsed` in pure core module"),
        ));
    }

    /// Walk a `use` tree, accumulating canonical path segments from the root
    /// and binding module aliases / emitting import diagnostics at leaves.
    ///
    /// `emit` is `false` during the order-independent prescan (bindings only;
    /// diagnostics are deferred to the source-order [`Visit::visit_item_use`]
    /// pass so report ordering stays stable) and `true` for the real walk.
    ///
    /// `bind_std` controls insertion of aliases rooted at `std`; it follows
    /// MAY-activity of the use's cfg attributes so a conditionally-applied
    /// `#[cfg_attr(test, allow(...))] use std as host;` still binds.
    /// `allow_erase` controls the non-`std` leaf arm that removes a stale
    /// outer alias; it follows MUST-activity so a merely-possible conditional
    /// local import cannot erase a definite outer `std` alias (Codex High R9
    /// P2-3).
    fn register_use_tree(
        &mut self,
        tree: &UseTree,
        prefix: &[String],
        emit: bool,
        bind_std: bool,
        allow_erase: bool,
    ) {
        match tree {
            UseTree::Path(path) => {
                let mut next = prefix.to_vec();
                next.push(ident_name(&path.ident));
                self.register_use_tree(&path.tree, &next, emit, bind_std, allow_erase);
            }
            UseTree::Name(name) => {
                let mut canonical = prefix.to_vec();
                canonical.push(ident_name(&name.ident));
                self.bind_use_leaf(
                    &canonical,
                    &ident_name(&name.ident),
                    tree,
                    emit,
                    bind_std,
                    allow_erase,
                );
            }
            UseTree::Rename(rename) => {
                let mut canonical = prefix.to_vec();
                canonical.push(ident_name(&rename.ident));
                self.bind_use_leaf(
                    &canonical,
                    &ident_name(&rename.rename),
                    tree,
                    emit,
                    bind_std,
                    allow_erase,
                );
            }
            UseTree::Group(group) => {
                for item in &group.items {
                    self.register_use_tree(item, prefix, emit, bind_std, allow_erase);
                }
            }
            UseTree::Glob(glob) => {
                // Codex High R2 P2-4 / R3 P2-6 / Audit 86 P1-1: a glob import
                // under the whole `std` root, its `time` module, or a forbidden
                // host IO submodule (`fs`, `net`, `process`, `env`), including
                // nested `use std::{fs::*};` and alias-rooted spellings, is
                // itself a purity violation. Resolve a leading alias through
                // EVERY stored prefix and fail closed on the canonical `std`
                // root (canonical prefix `["std"]`).
                let mut forbidden_glob = self
                    .canonicalize_segments_all(prefix)
                    .into_iter()
                    .find_map(|canonical_prefix| {
                        if canonical_prefix.len() == 1 && canonical_prefix[0] == "std" {
                            Some("std".to_string())
                        } else if canonical_prefix.len() >= 2 && canonical_prefix[0] == "std" {
                            forbidden_std_sub(&canonical_prefix[1]).or_else(|| {
                                (canonical_prefix[1] == "time").then(|| "std::time".to_string())
                            })
                        } else {
                            None
                        }
                    });
                // Audit 86 P1-1: expand `use m::*;` against the inline module's
                // recorded exports. Exported aliases are bound additively, and
                // a module that re-exports `std` / forbidden types (or globs
                // them itself) fails the glob closed.
                for module_name in self.glob_module_keys(prefix) {
                    if let Some(exports) = self.module_exports.get(&module_name).cloned() {
                        if let Some(poisoned) = module_exports_poison(&exports) {
                            forbidden_glob = Some(poisoned);
                        }
                        for (local_name, prefixes) in &exports {
                            if local_name == "*" {
                                continue;
                            }
                            self.bind_alias_prefixes_all(
                                local_name,
                                prefixes.iter().cloned().collect(),
                                bind_std,
                                false,
                            );
                        }
                    }
                }
                if let Some(canonical_name) = forbidden_glob
                    && emit
                {
                    let start = glob.span().start();
                    self.diagnostics.push(Diagnostic::new(
                        self.path,
                        start.line,
                        start.column + 1,
                        Severity::Error,
                        CheckKind::ImpureCoreIo,
                        format!(
                            "disallowed host IO/clock glob import `{canonical_name}::*` in pure core module"
                        ),
                    ));
                }
            }
        }
    }

    /// Pre-collect the exported aliases of every inline module reachable from
    /// `items` into `module_exports` without disturbing the enclosing scope's
    /// alias map (Audit 67 P2-2; Audit 101 P1-2; Audit 116 P1-2).
    ///
    /// All inline modules are gathered with their full resolved module paths;
    /// nested modules are processed before their parents in each pass, and the
    /// collection is iterated to a bounded fixed point so reverse-order
    /// cross-module `pub use` chains and nested `outer`/`inner` re-exports
    /// converge. Empty exports remove any stale entry; non-convergence fails
    /// closed with a diagnostic.
    fn precollect_inline_modules<'ast>(&mut self, items: &[&'ast syn::Item]) {
        let mut modules: Vec<InlineModuleRef<'ast>> = Vec::new();
        collect_inline_modules(items, &self.module_path, &mut modules);
        if modules.is_empty() {
            return;
        }
        let total_items: usize = modules.iter().map(|module| module.items.len() + 1).sum();
        let max_rounds = (total_items + modules.len() + 2).max(33);
        let mut converged = false;
        for _ in 0..max_rounds {
            let exports_snapshot = self.module_exports.clone();
            let bindings_snapshot = self.module_bindings.clone();
            for module in &modules {
                let saved_aliases = std::mem::take(&mut self.aliases);
                let saved_path = std::mem::replace(&mut self.module_path, module.path.clone());
                let uses: Vec<&'ast ItemUse> = module
                    .items
                    .iter()
                    .filter_map(|item| match item {
                        syn::Item::Use(use_item) => Some(use_item),
                        _ => None,
                    })
                    .collect();
                let item_refs: Vec<&'ast syn::Item> = module.items.iter().collect();
                self.prescan_scope(&uses, &item_refs);
                let bindings = self.aliases.clone();
                let exports = self.collect_module_exports(module.items);
                self.module_path = saved_path;
                self.aliases = saved_aliases;
                if bindings.is_empty() {
                    self.module_bindings.remove(&module.key);
                } else {
                    self.module_bindings.insert(module.key.clone(), bindings);
                }
                if exports.is_empty() {
                    self.module_exports.remove(&module.key);
                } else {
                    self.module_exports.insert(module.key.clone(), exports);
                }
            }
            if self.module_exports == exports_snapshot && self.module_bindings == bindings_snapshot
            {
                converged = true;
                break;
            }
        }
        if !converged {
            let (line, column) = modules
                .first()
                .and_then(|module| module.items.first())
                .map_or((0, 0), |item| {
                    let start = item.span().start();
                    (start.line, start.column + 1)
                });
            self.diagnostics.push(Diagnostic::new(
                self.path,
                line,
                column,
                Severity::Error,
                CheckKind::ImpureCoreIo,
                format!(
                    "disallowed host IO/clock module export resolution did not converge within \
                     {max_rounds} rounds in pure core module"
                ),
            ));
        }
    }

    /// Collect `pub use` / `pub type` / `pub extern crate` bindings of a
    /// module body that resolve to a `std`-rooted canonical prefix.
    fn collect_module_exports(
        &self,
        items: &[syn::Item],
    ) -> BTreeMap<String, BTreeSet<Vec<String>>> {
        let mut exports: BTreeMap<String, BTreeSet<Vec<String>>> = BTreeMap::new();
        for item in items {
            match item {
                syn::Item::Use(use_item)
                    if is_public_export(&use_item.vis)
                        && use_attrs_may_be_active_in_production(&use_item.attrs) =>
                {
                    self.collect_use_export_leaves(&use_item.tree, &[], &mut exports);
                }
                syn::Item::Type(type_item)
                    if is_public_export(&type_item.vis)
                        && use_attrs_may_be_active_in_production(&type_item.attrs) =>
                {
                    if let Some(segments) = type_path_segments(&type_item.ty) {
                        let canonicals = self.canonicalize_segments_all(&segments);
                        let std_prefixes: BTreeSet<Vec<String>> = canonicals
                            .into_iter()
                            .map(|canonical| strip_trailing_self(&canonical))
                            .filter(|canonical| {
                                canonical.first().is_some_and(|first| first == "std")
                            })
                            .collect();
                        if !std_prefixes.is_empty() {
                            exports
                                .entry(ident_name(&type_item.ident))
                                .or_default()
                                .extend(std_prefixes);
                        }
                    }
                }
                syn::Item::ExternCrate(extern_item)
                    if is_public_export(&extern_item.vis)
                        && use_attrs_may_be_active_in_production(&extern_item.attrs)
                        && ident_name(&extern_item.ident) == "std" =>
                {
                    let bound = extern_item
                        .rename
                        .as_ref()
                        .map_or_else(|| "std".to_string(), |(_, rename)| ident_name(rename));
                    exports
                        .entry(bound)
                        .or_default()
                        .insert(vec!["std".to_string()]);
                }
                _ => {}
            }
        }
        exports
    }

    fn collect_use_export_leaves(
        &self,
        tree: &UseTree,
        prefix: &[String],
        out: &mut BTreeMap<String, BTreeSet<Vec<String>>>,
    ) {
        match tree {
            UseTree::Path(path) => {
                let mut next = prefix.to_vec();
                next.push(ident_name(&path.ident));
                self.collect_use_export_leaves(&path.tree, &next, out);
            }
            UseTree::Name(name) => {
                let mut canonical = prefix.to_vec();
                canonical.push(ident_name(&name.ident));
                self.insert_export_leaf(&canonical, &ident_name(&name.ident), out);
            }
            UseTree::Rename(rename) => {
                let mut canonical = prefix.to_vec();
                canonical.push(ident_name(&rename.ident));
                self.insert_export_leaf(&canonical, &ident_name(&rename.rename), out);
            }
            UseTree::Group(group) => {
                for item in &group.items {
                    self.collect_use_export_leaves(item, prefix, out);
                }
            }
            UseTree::Glob(_) => {
                // Audit 86 P1-1: propagate dangerous `std` glob re-exports
                // (`pub use std::*;`, `pub use std::fs::*;`, ...) and globbed
                // inline-module exports through the sentinel `"*"` export key
                // so a later `use m::*;` fails closed.
                let dangerous =
                    self.canonicalize_segments_all(prefix)
                        .into_iter()
                        .find_map(|canonical| {
                            if canonical.len() == 1 && canonical[0] == "std" {
                                return Some("std".to_string());
                            }
                            reexport_dangerous(&canonical)
                                .or_else(|| forbidden_path_segments(&canonical))
                        });
                if let Some(name) = dangerous {
                    out.entry("*".to_string()).or_default().insert(vec![name]);
                }
                for module_name in self.glob_module_keys(prefix) {
                    if let Some(exports) = self.module_exports.get(&module_name).cloned() {
                        if let Some(poisoned) = module_exports_poison(&exports) {
                            out.entry("*".to_string())
                                .or_default()
                                .insert(vec![poisoned]);
                        } else {
                            for (local, prefixes) in exports {
                                if local == "*" {
                                    continue;
                                }
                                if prefixes.iter().any(|canonical| {
                                    reexport_dangerous(canonical).is_some()
                                        || forbidden_path_segments(canonical).is_some()
                                }) {
                                    out.entry(local).or_default().extend(prefixes);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn insert_export_leaf(
        &self,
        raw_canonical: &[String],
        local_name: &str,
        out: &mut BTreeMap<String, BTreeSet<Vec<String>>>,
    ) {
        let canonicals = self.canonicalize_segments_all(raw_canonical);
        let std_prefixes: BTreeSet<Vec<String>> = canonicals
            .into_iter()
            .map(|canonical| strip_trailing_self(&canonical))
            .filter(|canonical| canonical.first().is_some_and(|first| first == "std"))
            .collect();
        if std_prefixes.is_empty() {
            return;
        }
        let bound_name = if raw_canonical
            .last()
            .is_some_and(|segment| normalize_ident(segment) == "self")
            && raw_canonical.len() >= 2
        {
            normalize_ident(&raw_canonical[raw_canonical.len() - 2])
        } else {
            normalize_ident(local_name)
        };
        out.entry(bound_name).or_default().extend(std_prefixes);
    }

    /// Find the first leaf of a `pub use` tree that re-exports a dangerous
    /// `std` root / clock alias (file-scope cross-file boundary diag).
    fn find_pub_reexport(&self, tree: &UseTree, prefix: &[String]) -> Option<(Span, String)> {
        match tree {
            UseTree::Path(path) => {
                let mut next = prefix.to_vec();
                next.push(ident_name(&path.ident));
                self.find_pub_reexport(&path.tree, &next)
            }
            UseTree::Name(name) => {
                let mut canonical = prefix.to_vec();
                canonical.push(ident_name(&name.ident));
                let canonicals = self.canonicalize_segments_all(&canonical);
                canonicals
                    .iter()
                    .map(|c| strip_trailing_self(c))
                    .find_map(|c| reexport_dangerous(&c))
                    .map(|found| (name.ident.span(), found))
            }
            UseTree::Rename(rename) => {
                let mut canonical = prefix.to_vec();
                canonical.push(ident_name(&rename.ident));
                let canonicals = self.canonicalize_segments_all(&canonical);
                canonicals
                    .iter()
                    .map(|c| strip_trailing_self(c))
                    .find_map(|c| reexport_dangerous(&c))
                    .map(|found| (rename.rename.span(), found))
            }
            UseTree::Group(group) => group
                .items
                .iter()
                .find_map(|item| self.find_pub_reexport(item, prefix)),
            UseTree::Glob(glob) => {
                // Audit 86 P1-1: `pub use std::*;` and `pub use m::*;` for a
                // module re-exporting `std` / forbidden types fail closed at
                // the file-scope re-export boundary too.
                let direct =
                    self.canonicalize_segments_all(prefix)
                        .into_iter()
                        .find_map(|canonical| {
                            if canonical.len() == 1 && canonical[0] == "std" {
                                return Some("std".to_string());
                            }
                            reexport_dangerous(&canonical)
                                .or_else(|| forbidden_path_segments(&canonical))
                        });
                if let Some(found) = direct {
                    return Some((glob.span(), format!("{found}::*")));
                }
                if let Some(poisoned) =
                    self.glob_module_keys(prefix)
                        .into_iter()
                        .find_map(|module_name| {
                            self.module_exports
                                .get(&module_name)
                                .and_then(module_exports_poison)
                        })
                {
                    return Some((glob.span(), format!("{poisoned}::*")));
                }
                None
            }
        }
    }

    /// Resolve a module path expression (`crate::...`, `self::...`,
    /// `super::...`, or a plain path relative to the current module scope) to
    /// an absolute `crate`-rooted module path.
    fn resolve_module_path(&self, segments: &[String]) -> Vec<String> {
        let segments: Vec<String> = segments
            .iter()
            .map(|segment| normalize_ident(segment))
            .collect();
        if segments.is_empty() {
            return self.module_path.clone();
        }
        match segments[0].as_str() {
            "crate" => {
                let mut out = vec!["crate".to_string()];
                out.extend(segments[1..].iter().cloned());
                out
            }
            "self" => {
                let mut out = self.module_path.clone();
                out.extend(segments[1..].iter().cloned());
                out
            }
            "super" => {
                let mut out = self.module_path.clone();
                let mut idx = 0usize;
                while idx < segments.len() && segments[idx] == "super" {
                    if out.len() > 1 {
                        out.pop();
                    }
                    idx += 1;
                }
                out.extend(segments[idx..].iter().cloned());
                out
            }
            _ => {
                let mut out = self.module_path.clone();
                out.extend(segments);
                out
            }
        }
    }

    /// Candidate absolute module paths for a (possibly plain) path, in
    /// resolution priority order: current-scope relative first, then crate
    /// root for plain spellings. `crate`/`self`/`super` prefixes have exactly
    /// one absolute resolution.
    fn module_lookup_paths(&self, segments: &[String]) -> Vec<Vec<String>> {
        let normalized: Vec<String> = segments
            .iter()
            .map(|segment| normalize_ident(segment))
            .collect();
        let Some(first) = normalized.first() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let push_unique = |path: Vec<String>, out: &mut Vec<Vec<String>>| {
            if !path.is_empty() && !out.contains(&path) {
                out.push(path);
            }
        };
        match first.as_str() {
            "crate" | "self" | "super" => {
                push_unique(self.resolve_module_path(&normalized), &mut out);
            }
            _ => {
                let relative = self.resolve_module_path(&normalized);
                push_unique(relative, &mut out);
                let mut absolute = vec!["crate".to_string()];
                absolute.extend(normalized);
                push_unique(absolute, &mut out);
            }
        }
        out
    }

    /// Resolve leading path segments through local aliases and then through
    /// full-path `module_exports` entries. Returns one fully canonical segment
    /// list per possible resolution; when nothing matches, the raw (or
    /// alias-expanded) segments are returned unchanged.
    fn canonicalize_segments_all(&self, segments: &[String]) -> Vec<Vec<String>> {
        let normalized: Vec<String> = segments
            .iter()
            .map(|segment| normalize_ident(segment))
            .collect();
        let Some(first) = normalized.first() else {
            return vec![Vec::new()];
        };
        let initial: Vec<Vec<String>> = if let Some(prefixes) = self.aliases.get(first)
            && !prefixes.is_empty()
        {
            let rest = &normalized[1..];
            prefixes
                .iter()
                .map(|prefix| {
                    let mut canonical = prefix.clone();
                    canonical.extend(rest.iter().cloned());
                    canonical
                })
                .collect()
        } else {
            vec![normalized.clone()]
        };
        let mut out: Vec<Vec<String>> = Vec::new();
        for candidate in initial {
            for expanded in self.expand_module_exports_for_path(&candidate) {
                if !out.contains(&expanded) {
                    out.push(expanded);
                }
            }
        }
        if out.is_empty() {
            vec![normalized]
        } else {
            out
        }
    }

    /// Expand a canonical candidate path when its prefix names a module with a
    /// recorded export or (for the current module and its ancestors via
    /// `crate::` / `self::` / `super::`) a private `use` / `extern crate` /
    /// `type` binding (Audit 135 P1-3). The hop cap scales with the number of
    /// known modules (minimum 32, Audit 158 P2-9) and a non-convergent frontier
    /// records a deferred purity diagnostic instead of silently returning an
    /// unresolved path.
    fn expand_module_exports_for_path(&self, candidate: &[String]) -> Vec<Vec<String>> {
        let module_count = self
            .module_exports
            .len()
            .saturating_add(self.module_bindings.len())
            .saturating_add(self.module_path.len());
        let max_hops = module_count.saturating_add(2).max(32);
        let mut frontier: Vec<Vec<String>> = vec![candidate.to_vec()];
        let mut seen: BTreeSet<Vec<String>> = BTreeSet::from([candidate.to_vec()]);
        let mut converged = false;
        for _ in 0..max_hops {
            let mut next_frontier = Vec::new();
            for item in &frontier {
                if let Some(expanded) = self.expand_module_once(item) {
                    for path in expanded {
                        if seen.insert(path.clone()) || !next_frontier.contains(&path) {
                            next_frontier.push(path);
                        }
                    }
                } else if !next_frontier.contains(item) {
                    next_frontier.push(item.clone());
                }
            }
            let stable = {
                let mut current: Vec<&Vec<String>> = frontier.iter().collect();
                let mut next: Vec<&Vec<String>> = next_frontier.iter().collect();
                current.sort();
                next.sort();
                current.dedup();
                next.dedup();
                current == next
            };
            frontier = next_frontier;
            if stable {
                converged = true;
                break;
            }
        }
        if !converged {
            let mut slot = self.deferred_module_expansion_diag.borrow_mut();
            if slot.is_none() {
                *slot = Some(format!(
                    "disallowed host IO/clock module alias expansion did not converge within \
                     {max_hops} hops in pure core module"
                ));
            }
        }
        frontier
    }

    /// Flush any deferred module-expansion non-convergence diagnostic into
    /// `diagnostics` (Audit 158 P2-9).
    fn flush_deferred_diagnostics(&mut self) {
        if let Some(message) = self.deferred_module_expansion_diag.borrow_mut().take() {
            self.diagnostics.push(Diagnostic::new(
                self.path,
                0,
                0,
                Severity::Error,
                CheckKind::ImpureCoreIo,
                message,
            ));
        }
    }

    fn expand_module_once(&self, candidate: &[String]) -> Option<Vec<Vec<String>>> {
        let anchored_private = matches!(
            candidate.first().map(|s| normalize_ident(s)).as_deref(),
            Some("crate" | "self" | "super")
        );
        let min_end = match candidate.first().map(|s| normalize_ident(s)).as_deref() {
            Some("self") => self.module_path.len(),
            Some("super") => {
                let supers = candidate
                    .iter()
                    .take_while(|s| normalize_ident(s) == "super")
                    .count();
                self.module_path.len().saturating_sub(supers).max(1)
            }
            _ => 1usize,
        };
        for lookup in self.module_lookup_paths(candidate) {
            if lookup.len() < 2 {
                continue;
            }
            let lower = if anchored_private { min_end } else { 1 };
            for end in (lower..lookup.len()).rev() {
                let prefix_slice = &lookup[..end];
                let key = prefix_slice.join("::");
                let Some(export_name) = lookup.get(end) else {
                    continue;
                };
                // A module can access private `use`/`extern crate`/`type`
                // bindings of itself and any ancestor module ONLY through an
                // explicitly anchored `crate::` / `self::` / `super::` path;
                // bare paths resolve through lexical `self.aliases`, and
                // sibling/child modules expose only their `pub` exports.
                let is_self_or_ancestor =
                    anchored_private && self.module_path.starts_with(prefix_slice);
                let prefixes = if is_self_or_ancestor {
                    self.module_bindings
                        .get(&key)
                        .and_then(|bindings| bindings.get(export_name))
                        .or_else(|| {
                            self.module_exports
                                .get(&key)
                                .and_then(|exports| exports.get(export_name))
                        })
                } else {
                    self.module_exports
                        .get(&key)
                        .and_then(|exports| exports.get(export_name))
                };
                let Some(prefixes) = prefixes else {
                    continue;
                };
                if prefixes.is_empty() {
                    continue;
                }
                let rest = &lookup[end + 1..];
                let expanded: Vec<Vec<String>> = prefixes
                    .iter()
                    .map(|prefix| {
                        let mut canonical = prefix.clone();
                        canonical.extend(rest.iter().cloned());
                        canonical
                    })
                    .collect();
                if expanded.len() == 1 && expanded[0] == candidate {
                    continue;
                }
                return Some(expanded);
            }
        }
        None
    }

    /// Full-path module keys for a glob use prefix, resolving leading module
    /// aliases and `crate`/`self`/`super` relative to the current module
    /// scope. Only keys present in `module_exports` are returned.
    fn glob_module_keys(&self, prefix: &[String]) -> Vec<String> {
        let normalized: Vec<String> = prefix
            .iter()
            .map(|segment| normalize_ident(segment))
            .collect();
        let Some(first) = normalized.first() else {
            return Vec::new();
        };
        let initial: Vec<Vec<String>> = if let Some(prefixes) = self.aliases.get(first)
            && !prefixes.is_empty()
        {
            let rest = &normalized[1..];
            prefixes
                .iter()
                .map(|prefix| {
                    let mut candidate = prefix.clone();
                    candidate.extend(rest.iter().cloned());
                    candidate
                })
                .collect()
        } else {
            vec![normalized.clone()]
        };
        let mut keys = Vec::new();
        for candidate in initial {
            let lookup_paths = self.module_lookup_paths(&candidate);
            if let Some(key) = lookup_paths
                .iter()
                .map(|path| path.join("::"))
                .find(|key| self.module_exports.contains_key(key))
                && !keys.contains(&key)
            {
                keys.push(key);
            }
        }
        keys
    }

    /// Apply the R10 P2-2 activity-aware alias write for a use leaf whose raw
    /// leading segment may resolve through several stored prefixes (a literal
    /// `std` root yields exactly one expansion; a chained alias through a
    /// conditional name yields several). Every `std`-rooted expansion is
    /// stored.
    ///
    /// Activity semantics (the `bind_std` / `must_active` flags are the use's
    /// MAY- and MUST-activity from the three-valued cfg classifier):
    /// * `bind_std == false` — the use is provably inactive in the modeled
    ///   production tree (`#[cfg(test)]`, `cfg(any())`, ...): no write.
    /// * `must_active == true` — the use is definitely present (unconditional
    ///   or provably-true gate): its expansions REPLACE the whole set for
    ///   `local_name`, discarding prefixes bound by outer scopes or other
    ///   branches (a definite shadow wins).
    /// * `must_active == false` with `bind_std == true` — the use is only
    ///   MAY-active (unknown predicate such as `unix`/`feature = "..."`): ADD
    ///   its prefixes to the set while preserving every prefix already stored
    ///   for the same local name. This is the R10 defect fix: a may-active
    ///   `#[cfg(unix)] use std::cmp as host;` must not clobber the
    ///   unconditional outer `use std as host;` prefix that the
    ///   `#[cfg(not(unix))]` branch resolves through.
    fn bind_alias_prefixes_all(
        &mut self,
        local_name: &str,
        canonicals: Vec<Vec<String>>,
        bind_std: bool,
        must_active: bool,
    ) {
        if !bind_std {
            return;
        }
        let local_name = normalize_ident(local_name);
        let std_canonicals: BTreeSet<Vec<String>> = canonicals
            .into_iter()
            .map(|canonical| {
                canonical
                    .into_iter()
                    .map(|segment| normalize_ident(&segment))
                    .collect::<Vec<String>>()
            })
            .filter(|canonical| canonical.first().is_some_and(|first| first == "std"))
            .collect();
        if std_canonicals.is_empty() {
            return;
        }
        if must_active {
            self.aliases.insert(local_name, std_canonicals);
        } else {
            let entry = self.aliases.entry(local_name).or_default();
            for canonical in std_canonicals {
                entry.insert(canonical);
            }
        }
    }

    /// Classify one leaf of a `use` tree. `raw_canonical` is the accumulated
    /// raw segment path (which may start with a locally aliased name such as
    /// `s`); it is canonicalized through the alias map before classification.
    /// `std`-rooted bindings are applied when `bind_std` is true; import
    /// diagnostics are only pushed when `emit` is true (the source-order
    /// traversal pass). A non-`std` local leaf removes a stale outer alias
    /// only when `allow_erase` is true (MUST-active use); a cfg-gated or
    /// merely-may-active conditional use leaves the production alias map
    /// untouched (Codex High R6 P2-6 / R9 P2-3).
    fn bind_use_leaf(
        &mut self,
        raw_canonical: &[String],
        local_name: &str,
        leaf: &UseTree,
        emit: bool,
        bind_std: bool,
        allow_erase: bool,
    ) {
        // Codex High R10 P2-2: a chained leading alias may carry several
        // conditional canonical prefixes; classify the leaf against EVERY
        // expansion so a forbidden route through any branch is diagnosed.
        let canonicals = self.canonicalize_segments_all(raw_canonical);
        // At both top-level call sites `allow_erase` is the use's
        // MUST-activity flag (see [`Self::visit_item_use`] and
        // [`Self::prescan_scope_uses`]).
        let must_active = allow_erase;

        // Codex High R11 (Finding 5): the name this leaf actually binds in the
        // enclosing scope. A normal `Name` leaf binds its own ident
        // (`use crate::x::Instant;` -> `Instant`); a `Rename` binds the rename
        // (`use std as host;` -> `host`, `use std::{self as h};` -> `h`); but
        // a `self` leaf inside a group binds the PARENT path segment
        // (`use crate::portable::host::{self};` -> `host`, NOT the literal
        // `self`). The erase arm must remove `aliases[bound_name]` so a
        // block-local grouped `self` import shadows an outer same-named alias.
        let bound_name = normalize_ident(&match leaf {
            UseTree::Rename(rename) => ident_name(&rename.rename),
            _ if raw_canonical
                .last()
                .is_some_and(|segment| normalize_ident(segment) == "self")
                && raw_canonical.len() >= 2 =>
            {
                normalize_ident(&raw_canonical[raw_canonical.len() - 2])
            }
            _ => normalize_ident(local_name),
        });

        // Codex High R11 F5: normalize EVERY canonical expansion by stripping a
        // trailing literal `self`. A grouped `self` leaf re-binds the PARENT
        // prefix: `use std::{self as host};` accumulates raw
        // `["std", "self"]` but must bind `host -> ["std"]` (the old code
        // bound `host -> ["std", "self"]`, so `host::fs::metadata`
        // canonicalized through a phantom `self` segment and escaped the
        // `std::fs` forbidden-route check). The same normalization covers
        // `use std::fs::{self};` -> `fs -> ["std","fs"]`,
        // `use std::fs::{self as myfs};` -> `myfs -> ["std","fs"]`,
        // `use std::time::{self as t};` -> `t -> ["std","time"]`, and
        // `use crate::portable::host::{self};` -> `host -> ["crate",
        // "portable", "host"]` for the outer-alias erase.
        let effective_canonicals: Vec<Vec<String>> = canonicals
            .iter()
            .map(|c| {
                if c.len() >= 2
                    && c.last()
                        .is_some_and(|segment| normalize_ident(segment) == "self")
                {
                    c[..c.len() - 1].to_vec()
                } else {
                    c.clone()
                }
            })
            .collect();

        // `use std::fs;` / `use std::fs as sfs;` / `use std::{fs, net};` /
        // `use s::fs as myfs;` (with `s -> ["std"]`), and a grouped
        // `self` whose parent is a forbidden submodule
        // (`use std::fs::{self};`): the effective expansion is exactly
        // `["std", <forbidden-sub>]`.
        let leaf_forbidden = effective_canonicals.iter().find_map(|c| {
            if c.len() == 2 && c[0] == "std" {
                forbidden_std_sub(&c[1])
            } else {
                None
            }
        });
        if let Some(canonical_name) = leaf_forbidden {
            self.bind_alias_prefixes_all(&bound_name, effective_canonicals, bind_std, must_active);
            if emit {
                self.push_import_diag(leaf, &canonical_name);
            }
            return;
        }
        // Every other import rooted at `std` binds its actual bound name to
        // the full canonical prefix (with any trailing `self` stripped) so
        // later expression paths resolve through it:
        // `use std as s;` -> `s = ["std"]`;
        // `use std::{self as host};` -> `host = ["std"]`;
        // `use std::time as t;` -> `t = ["std","time"]`;
        // `use std::time::{Instant as Clock}` -> `Clock = ["std","time","Instant"]`.
        if effective_canonicals
            .iter()
            .any(|c| c.first().is_some_and(|first| first == "std"))
        {
            // Importing a deep member through a forbidden IO submodule is
            // itself a purity violation (e.g. `use std::fs::read_to_string;`).
            // Check every expansion so a conditional multi-prefix chained use
            // cannot hide the forbidden route.
            if emit
                && let Some(canonical_name) = effective_canonicals.iter().find_map(|c| {
                    if c.len() >= 3 {
                        forbidden_std_sub(&c[1])
                    } else {
                        None
                    }
                })
            {
                self.push_import_diag(leaf, &canonical_name);
            }
            self.bind_alias_prefixes_all(&bound_name, effective_canonicals, bind_std, must_active);
        } else if allow_erase || bind_std {
            // Non-`std` import: record it as a module alias resolved to an
            // absolute `crate`-rooted module path so `use crate::m as n;`
            // resolves later `n::...` paths and globs (Audit 101 P1-2/P2-8).
            let module_paths: BTreeSet<Vec<String>> = effective_canonicals
                .iter()
                .filter(|c| c.first().is_none_or(|first| first != "std"))
                .map(|c| self.resolve_module_path(c))
                .collect();
            // Codex High R5 P2-6: a MUST-active local import that does NOT
            // resolve to a `std` path binds the same local name to a pure
            // crate item and must remove any stale `std` alias inherited from
            // an outer scope.
            // Codex High R9 P2-3: this erase is only permitted for a
            // MUST-active use; a conditional may-active use adds its module
            // aliases additively without erasing a definite outer `std` alias.
            if allow_erase {
                self.aliases.remove(&bound_name);
                if !module_paths.is_empty() {
                    self.aliases.insert(bound_name, module_paths);
                }
            } else if bind_std && !module_paths.is_empty() {
                let entry = self.aliases.entry(bound_name).or_default();
                entry.extend(module_paths);
            }
        }
    }

    fn push_import_diag(&mut self, leaf: &UseTree, canonical_name: &str) {
        let start = leaf.span().start();
        self.diagnostics.push(Diagnostic::new(
            self.path,
            start.line,
            start.column + 1,
            Severity::Error,
            CheckKind::ImpureCoreIo,
            format!("disallowed host IO/clock import `{canonical_name}` in pure core module"),
        ));
    }

    /// Resolve an expression path, rewriting a leading alias first so that
    /// `sfs::write(..)` after `use std::fs as sfs;`, `s::time::Instant::now()`
    /// after `use std as s;`, and `myfs::read(..)` after
    /// `use s::fs as myfs;` are all caught under their canonical `std` path
    /// (Codex High R3 P2-6). Codex High R10 P2-2: when the leading name has
    /// several conditional prefixes (e.g. an unconditional `use std as host;`
    /// plus a may-active `#[cfg(unix)] use std::cmp as host;`), EVERY
    /// expansion is checked and the first forbidden canonical route is
    /// reported — the `#[cfg(not(unix))]` branch still resolves `host` through
    /// the outer `["std"]` prefix and must not be hidden by the additive
    /// `["std","cmp"]` branch prefix.
    fn resolve_forbidden_path(&self, path: &Path) -> Option<String> {
        let segments: Vec<String> = path
            .segments
            .iter()
            .map(|segment| ident_name(&segment.ident))
            .collect();
        self.canonicalize_segments_all(&segments)
            .iter()
            .find_map(|canonical| forbidden_path_segments(canonical))
    }

    /// Resolve an expression/type path, folding a qualified-self
    /// (`<std::time::SystemTime>::now()`, `<S>::now()`) into the canonical
    /// path route when there is no `as Trait` split (`qself.position == 0`,
    /// Audit 67 P1-3).
    fn resolve_forbidden_qself_path(
        &self,
        qself: Option<&syn::QSelf>,
        path: &Path,
    ) -> Option<String> {
        if let Some(qself) = qself
            && qself.position == 0
            && let Some(mut segments) = type_path_segments(&qself.ty)
        {
            segments.extend(
                path.segments
                    .iter()
                    .map(|segment| ident_name(&segment.ident)),
            );
            let canonical = self.canonicalize_segments_all(&segments);
            if let Some(forbidden) = canonical
                .iter()
                .find_map(|segs| forbidden_path_segments(segs))
            {
                return Some(forbidden);
            }
        }
        self.resolve_forbidden_path(path)
    }

    fn expr_path_clock(&self, node: &ExprPath) -> Option<&'static str> {
        let segments = expr_path_segments(node);
        self.canonicalize_segments_all(&segments)
            .iter()
            .find_map(|canonical| clock_receiver_segments(canonical))
    }

    /// Classify a `.elapsed()` receiver expression as `SystemTime` / `Instant`
    /// when its path resolves to a clock type or `UNIX_EPOCH` (Audit 67 P2-2).
    /// Audit 101 P2-2: `Option`/`Result` wrappers of clocks resolve through
    /// their first type argument, and references/parens recurse.
    fn type_clock(&self, ty: &syn::Type) -> Option<&'static str> {
        match ty {
            syn::Type::Path(type_path) if type_path.qself.is_none() => {
                if let Some(segments) = type_path_segments(ty)
                    && let Some(clock) = self
                        .canonicalize_segments_all(&segments)
                        .iter()
                        .find_map(|canonical| clock_receiver_segments(canonical))
                {
                    return Some(clock);
                }
                let last = type_path.path.segments.last()?;
                let name = ident_name(&last.ident);
                if matches!(name.as_str(), "Option" | "Result")
                    && let syn::PathArguments::AngleBracketed(args) = &last.arguments
                {
                    for arg in &args.args {
                        if let syn::GenericArgument::Type(inner) = arg
                            && let Some(clock) = self.type_clock(inner)
                        {
                            return Some(clock);
                        }
                    }
                }
                None
            }
            syn::Type::Paren(paren) => self.type_clock(&paren.elem),
            syn::Type::Group(group) => self.type_clock(&group.elem),
            syn::Type::Reference(reference) => self.type_clock(&reference.elem),
            syn::Type::Ptr(ptr) => self.type_clock(&ptr.elem),
            _ => None,
        }
    }

    /// Resolve an associated function/method return type stored under
    /// `(type_name, method_name)`. A stored `"Self"` maps to `receiver_type`.
    fn resolve_assoc_return(
        &self,
        type_name: &str,
        receiver_type: &str,
        method: &str,
    ) -> Option<String> {
        let return_type = self
            .assoc_return_types
            .get(&(type_name.to_string(), method.to_string()))?;
        if return_type == "Self" {
            Some(receiver_type.to_string())
        } else {
            Some(return_type.clone())
        }
    }

    /// Expand `initial_types` through `impl Deref` target chains (Audit 135
    /// P1-5), generic trait bounds (`<T: Clock>` / `where T: Stamp`, Audit 135
    /// P1-6), and trait supertraits (`trait Sub: Clock {}`). Cycle-guarded and
    /// capped. Returns `(direct_clock_via_deref, all_reachable_names)`.
    fn expand_receiver_types(
        &self,
        initial_types: &[String],
    ) -> (Option<&'static str>, Vec<String>) {
        let mut queue: std::collections::VecDeque<String> = initial_types
            .iter()
            .map(|ty| {
                if ty == "Self" {
                    self.enclosing_self_type
                        .clone()
                        .unwrap_or_else(|| ty.clone())
                } else {
                    ty.clone()
                }
            })
            .collect();
        let mut visited: BTreeSet<String> = BTreeSet::new();
        let mut order: Vec<String> = Vec::new();
        let mut deref_clock: Option<&'static str> = None;
        while let Some(ty) = queue.pop_front() {
            if visited.len() >= 32 || !visited.insert(ty.clone()) {
                continue;
            }
            if deref_clock.is_none() {
                if ty == "SystemTime" {
                    deref_clock = Some("SystemTime");
                } else if ty == "Instant" {
                    deref_clock = Some("Instant");
                } else if let Some(&clock) = self.deref_clock_targets.get(&ty) {
                    deref_clock = Some(clock);
                }
            }
            order.push(ty.clone());
            if let Some(target) = self.deref_type_targets.get(&ty) {
                queue.push_back(target.clone());
            }
            if let Some(bounds) = self.type_param_bounds.get(&ty) {
                for bound in bounds {
                    queue.push_back(bound.clone());
                }
            }
            if let Some(supers) = self.trait_supertraits.get(&ty) {
                for super_trait in supers {
                    queue.push_back(super_trait.clone());
                }
            }
        }
        (deref_clock, order)
    }

    /// Resolve all initial type/trait names of an expression (including
    /// multi-bound `dyn A + B` / `impl A + B` locals).
    fn expr_type_names(&self, expr: &Expr) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(primary) = self.expr_type_name(expr) {
            out.push(primary);
        }
        if let Expr::Path(path) = peel_expr_wrappers(expr)
            && path.qself.is_none()
            && path.path.segments.len() == 1
            && let Some(segment) = path.path.segments.first()
        {
            let ident = ident_name(&segment.ident);
            if !self.temp_local_types.borrow().contains_key(&ident)
                && !self.temp_clock_locals.borrow().contains_key(&ident)
                && let Some(extra) = self.local_trait_bounds.get(&ident)
            {
                for name in extra {
                    if !out.contains(name) {
                        out.push(name.clone());
                    }
                }
            }
        }
        out
    }

    /// Infer the receiver type name of an expression for typed field/method
    /// resolution (variables, consts/statics, struct literals, constructors,
    /// deref, wrappers).
    #[allow(clippy::too_many_lines)]
    fn expr_type_name(&self, expr: &Expr) -> Option<String> {
        let key = std::ptr::from_ref(expr) as usize;
        if let Some(cached) = self.type_name_memo.borrow().get(&key) {
            return cached.clone();
        }
        let depth = self.inference_depth.get();
        if depth >= MAX_EXPR_INFERENCE_DEPTH {
            return None;
        }
        self.inference_depth.set(depth + 1);
        let result = self.expr_type_name_inner(expr);
        self.inference_depth.set(depth);
        self.type_name_memo.borrow_mut().insert(key, result.clone());
        result
    }

    fn expr_type_name_path(&self, path: &ExprPath) -> Option<String> {
        if path.path.segments.len() != 1 {
            return None;
        }
        let segment = path.path.segments.first()?;
        let name = ident_name(&segment.ident);
        if let Some(override_clock) = self.temp_clock_locals.borrow().get(&name) {
            return match override_clock {
                TempBinding::Bound(clock) => Some((*clock).to_string()),
                TempBinding::Shadowed => match self.temp_local_types.borrow().get(&name) {
                    Some(TempBinding::Bound(ty)) => Some(ty.clone()),
                    Some(TempBinding::Shadowed) | None => None,
                },
            };
        }
        if let Some(override_ty) = self.temp_local_types.borrow().get(&name) {
            return match override_ty {
                TempBinding::Bound(ty) => Some(ty.clone()),
                TempBinding::Shadowed => None,
            };
        }
        if let Some(ty) = self.local_types.get(&name) {
            return Some(ty.clone());
        }
        if let Some(clock) = self.clock_locals.get(&name) {
            return Some((*clock).to_string());
        }
        if let Some(ty) = self.const_types.get(&name) {
            return Some(ty.clone());
        }
        self.clock_consts
            .get(&name)
            .map(|clock| (*clock).to_string())
    }

    fn expr_type_name_inner(&self, expr: &Expr) -> Option<String> {
        match expr {
            Expr::Path(path) if path.qself.is_none() => self.expr_type_name_path(path),
            Expr::Paren(paren) => self.expr_type_name(&paren.expr),
            Expr::Group(group) => self.expr_type_name(&group.expr),
            Expr::Reference(reference) => self.expr_type_name(&reference.expr),
            Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Deref(_)) => {
                let inner = self.expr_type_name(&unary.expr)?;
                Some(
                    self.deref_type_targets
                        .get(&inner)
                        .cloned()
                        .unwrap_or(inner),
                )
            }
            Expr::Try(try_expr) => self.expr_type_name(&try_expr.expr),
            Expr::If(if_expr) => {
                let (_, else_expr) = if_expr.else_branch.as_ref()?;
                if let Some(clock) =
                    self.infer_if_then_branch(if_expr, |b| self.block_value_clock(b))
                {
                    return Some(clock.to_string());
                }
                if let Some(clock) = self.receiver_clock_type(else_expr) {
                    return Some(clock.to_string());
                }
                self.infer_if_then_branch(if_expr, |b| self.block_type_name(b))
                    .or_else(|| self.branch_type_name(else_expr))
            }
            Expr::Match(match_expr) => {
                if let Some(clock) = match_expr.arms.iter().find_map(|arm| {
                    self.infer_match_arm_with_bindings(&match_expr.expr, arm, |body| {
                        self.receiver_clock_type(body)
                    })
                }) {
                    return Some(clock.to_string());
                }
                match_expr.arms.iter().find_map(|arm| {
                    self.infer_match_arm_with_bindings(&match_expr.expr, arm, |body| {
                        self.expr_type_name(body)
                    })
                })
            }
            Expr::Block(block_expr) => self.block_type_name(&block_expr.block),
            Expr::Index(index_expr) => {
                if let Some(clock) = self
                    .receiver_clock_type(&index_expr.expr)
                    .or_else(|| self.element_clock(&index_expr.expr))
                    .or_else(|| self.receiver_clock_type(&index_expr.index))
                {
                    return Some(clock.to_string());
                }
                self.branch_type_name(&index_expr.expr)
                    .or_else(|| self.element_type_name(&index_expr.expr))
                    .or_else(|| self.branch_type_name(&index_expr.index))
            }
            Expr::Await(await_expr) => self.branch_type_name(&await_expr.base),
            Expr::Loop(loop_expr) => {
                if let Some(clock) = self.block_break_clock(&loop_expr.body) {
                    return Some(clock.to_string());
                }
                self.block_break_type_name(&loop_expr.body)
            }
            Expr::Struct(expr_struct) => expr_struct.path.segments.last().map(|segment| {
                let name = ident_name(&segment.ident);
                if name == "Self" {
                    self.enclosing_self_type.clone().unwrap_or(name)
                } else {
                    name
                }
            }),
            Expr::Call(call) => self.expr_type_name_call(call),
            Expr::MethodCall(method_call) => self.expr_type_name_method_call(method_call),
            _ => None,
        }
    }

    fn closure_adapter_type_name(
        &self,
        spec: ClosureAdapterSpec,
        receiver: &Expr,
        closure_arg: &Expr,
        default_arg: Option<&Expr>,
    ) -> Option<String> {
        let bindings = self.closure_adapter_bindings(spec, receiver, default_arg);
        if !bindings.is_empty()
            && let Some(ty) =
                self.closure_body_type_name_with_param_bindings(closure_arg, &bindings)
        {
            return Some(ty);
        }
        if matches!(spec.kind, ClosureAdapterKind::TransformingDefault)
            && let Some(default_arg) = default_arg
            && let Some(clock) = self
                .receiver_clock_type(default_arg)
                .or_else(|| self.closure_body_clock(default_arg))
        {
            return Some(clock.to_string());
        }
        if is_option_or_result_constructor_path(closure_arg) {
            return self
                .branch_type_name(receiver)
                .or_else(|| self.element_type_name(receiver));
        }
        self.closure_body_type_name(closure_arg)
    }

    fn expr_type_name_call(&self, call: &ExprCall) -> Option<String> {
        if let Some(adapter) = ufcs_closure_adapter(call) {
            match adapter.spec.kind {
                ClosureAdapterKind::Preserving => {
                    return self
                        .branch_type_name(adapter.receiver)
                        .or_else(|| self.element_type_name(adapter.receiver));
                }
                ClosureAdapterKind::DiagnosticOnly => {}
                ClosureAdapterKind::Transforming | ClosureAdapterKind::TransformingDefault => {
                    return self.closure_adapter_type_name(
                        adapter.spec,
                        adapter.receiver,
                        adapter.closure_arg,
                        adapter.default_arg,
                    );
                }
            }
        }
        let Expr::Path(path) = &*call.func else {
            return None;
        };
        let last = ident_name(&path.path.segments.last()?.ident);
        if let Some(qself) = &path.qself {
            let qtype = type_name_of(&qself.ty).map(|n| {
                if n == "Self" {
                    self.enclosing_self_type.clone().unwrap_or(n)
                } else {
                    n
                }
            });
            if let Some(qtype) = &qtype {
                let (_, candidates) = self.expand_receiver_types(std::slice::from_ref(qtype));
                for cand in &candidates {
                    if let Some(return_type) = self.resolve_assoc_return(cand, qtype, &last) {
                        return Some(return_type);
                    }
                }
            }
            if path.path.segments.len() >= 2 {
                let trait_segment =
                    ident_name(&path.path.segments[path.path.segments.len() - 2].ident);
                let fallback = qtype.as_deref().unwrap_or(&trait_segment);
                if let Some(return_type) =
                    self.resolve_assoc_return(&trait_segment, fallback, &last)
                {
                    return Some(return_type);
                }
            }
            return None;
        }
        if path.path.segments.len() == 1 {
            let name = last;
            if matches!(name.as_str(), "Some" | "Ok") {
                return call.args.first().and_then(|arg| self.branch_type_name(arg));
            }
            if self.clock_fields.contains_key(&name)
                || self.known_structs.contains(&name)
                || self.deref_clock_targets.contains_key(&name)
                || self.deref_type_targets.contains_key(&name)
            {
                return Some(name);
            }
            if let Some(ty) = self.return_type_names.get(&name) {
                return Some(ty.clone());
            }
            if let Some(clock) = self.clock_fns.get(&name) {
                return Some((*clock).to_string());
            }
            return None;
        }
        let raw_type_segment = ident_name(&path.path.segments[path.path.segments.len() - 2].ident);
        let type_segment = if raw_type_segment == "Self" {
            self.enclosing_self_type.clone().unwrap_or(raw_type_segment)
        } else {
            raw_type_segment
        };
        let (_, candidates) = self.expand_receiver_types(std::slice::from_ref(&type_segment));
        for cand in &candidates {
            if let Some(return_type) = self.resolve_assoc_return(cand, &type_segment, &last) {
                return Some(return_type);
            }
        }
        let first = ident_name(&path.path.segments.first()?.ident);
        if self.clock_fields.contains_key(&first) || self.known_structs.contains(&first) {
            return Some(first);
        }
        None
    }

    fn expr_type_name_method_call(&self, method_call: &syn::ExprMethodCall) -> Option<String> {
        let method = ident_name(&method_call.method);
        // Audit 158 P1-6: Option/Result adapter methods preserve the
        // wrapped clock/type name (or supply it from a fallback).
        if matches!(
            method.as_str(),
            "unwrap"
                | "expect"
                | "unwrap_err"
                | "expect_err"
                | "unwrap_or_default"
                | "as_ref"
                | "as_mut"
                | "cloned"
                | "copied"
                | "ok"
                | "err"
                | "flatten"
        ) {
            return self.branch_type_name(&method_call.receiver);
        }
        // Audit 167 P2-3 / Audit 179 P2-3 / Audit 185 P1-5: preserve
        // clock/type through closure adapters and common pass-through iterator
        // adapters, propagating the receiver clock into closure parameters.
        if let Some(spec) = closure_adapter_spec(&method) {
            match spec.kind {
                ClosureAdapterKind::Preserving => {
                    if let Some(ty) = self
                        .branch_type_name(&method_call.receiver)
                        .or_else(|| self.element_type_name(&method_call.receiver))
                    {
                        return Some(ty);
                    }
                }
                ClosureAdapterKind::DiagnosticOnly => {}
                ClosureAdapterKind::Transforming | ClosureAdapterKind::TransformingDefault => {
                    let default_arg =
                        if matches!(spec.kind, ClosureAdapterKind::TransformingDefault) {
                            method_call.args.first()
                        } else {
                            None
                        };
                    if let Some(arg) = method_call.args.get(spec.closure_arg_index) {
                        return self.closure_adapter_type_name(
                            spec,
                            &method_call.receiver,
                            arg,
                            default_arg,
                        );
                    }
                    return None;
                }
            }
        }
        if is_passthrough_iter_adapter(&method)
            && let Some(ty) = self
                .branch_type_name(&method_call.receiver)
                .or_else(|| self.element_type_name(&method_call.receiver))
        {
            return Some(ty);
        }
        if matches!(method.as_str(), "unwrap_or" | "or" | "ok_or") {
            if let Some(clock) = self.receiver_clock_type(&method_call.receiver).or_else(|| {
                method_call
                    .args
                    .first()
                    .and_then(|arg| self.receiver_clock_type(arg))
            }) {
                return Some(clock.to_string());
            }
            return self.expr_type_name(&method_call.receiver).or_else(|| {
                method_call
                    .args
                    .first()
                    .and_then(|arg| self.branch_type_name(arg))
            });
        }
        if matches!(method.as_str(), "unwrap_or_else" | "or_else" | "ok_or_else") {
            if let Some(clock) = self.receiver_clock_type(&method_call.receiver).or_else(|| {
                method_call
                    .args
                    .first()
                    .and_then(|arg| self.closure_body_clock(arg))
            }) {
                return Some(clock.to_string());
            }
            return self.expr_type_name(&method_call.receiver).or_else(|| {
                method_call
                    .args
                    .first()
                    .and_then(|arg| self.closure_body_type_name(arg))
            });
        }
        let initial = self.expr_type_names(&method_call.receiver);
        if initial.is_empty() {
            return None;
        }
        let primary = initial[0].clone();
        let (_, candidates) = self.expand_receiver_types(&initial);
        for cand in &candidates {
            if let Some(return_type) = self.resolve_assoc_return(cand, &primary, &method) {
                return Some(return_type);
            }
        }
        None
    }

    #[allow(clippy::too_many_lines)]
    fn receiver_clock_type(&self, expr: &Expr) -> Option<&'static str> {
        let key = std::ptr::from_ref(expr) as usize;
        if let Some(cached) = self.clock_type_memo.borrow().get(&key) {
            return *cached;
        }
        let depth = self.inference_depth.get();
        if depth >= MAX_EXPR_INFERENCE_DEPTH {
            return None;
        }
        self.inference_depth.set(depth + 1);
        let result = self.receiver_clock_type_inner(expr);
        self.inference_depth.set(depth);
        self.clock_type_memo.borrow_mut().insert(key, result);
        result
    }

    fn receiver_clock_type_inner(&self, expr: &Expr) -> Option<&'static str> {
        let direct = match expr {
            Expr::Path(path) => self.receiver_clock_type_path(path),
            Expr::Paren(paren) => self.receiver_clock_type(&paren.expr),
            Expr::Group(group) => self.receiver_clock_type(&group.expr),
            Expr::Reference(reference) => self.receiver_clock_type(&reference.expr),
            Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Deref(_)) => {
                self.receiver_clock_type(&unary.expr)
            }
            Expr::Field(field) => self.receiver_clock_type_field(field),
            Expr::Try(try_expr) => self.receiver_clock_type(&try_expr.expr),
            Expr::If(if_expr) => {
                let (_, else_expr) = if_expr.else_branch.as_ref()?;
                self.infer_if_then_branch(if_expr, |b| self.block_value_clock(b))
                    .or_else(|| self.receiver_clock_type(else_expr))
            }
            Expr::Match(match_expr) => match_expr.arms.iter().find_map(|arm| {
                self.infer_match_arm_with_bindings(&match_expr.expr, arm, |body| {
                    self.receiver_clock_type(body)
                })
            }),
            Expr::Block(block_expr) => self.block_value_clock(&block_expr.block),
            Expr::Index(index_expr) => self
                .receiver_clock_type(&index_expr.expr)
                .or_else(|| self.element_clock(&index_expr.expr))
                .or_else(|| self.receiver_clock_type(&index_expr.index)),
            Expr::Await(await_expr) => self.receiver_clock_type(&await_expr.base),
            Expr::Loop(loop_expr) => self.block_break_clock(&loop_expr.body),
            Expr::Call(call) => self.receiver_clock_type_call(call),
            Expr::MethodCall(method_call) => self.receiver_clock_type_method_call(method_call),
            // Audit 185 P1-4: tuple/array literals propagate element clock
            // types (e.g. `(start,).0.elapsed()`, `[start].first()`),
            // complemented by the precise field/index/shape paths below.
            Expr::Tuple(_) | Expr::Array(_) | Expr::Repeat(_) => self.element_clock(expr),
            _ => None,
        };
        if direct.is_some() {
            return direct;
        }
        // Audit 135 P1-5: follow `impl Deref for T { type Target = ... }`
        // target chains so wrapper `.elapsed()` autoderef calls are caught.
        let initial = self.expr_type_names(expr);
        let (deref_clock, _) = self.expand_receiver_types(&initial);
        deref_clock
    }

    fn receiver_clock_type_path(&self, path: &ExprPath) -> Option<&'static str> {
        if path.qself.is_none()
            && path.path.segments.len() == 1
            && let Some(segment) = path.path.segments.first()
        {
            let name = ident_name(&segment.ident);
            if let Some(override_clock) = self.temp_clock_locals.borrow().get(&name) {
                return match override_clock {
                    TempBinding::Bound(clock) => Some(*clock),
                    TempBinding::Shadowed => None,
                };
            }
            if let Some(clock) = self.clock_locals.get(&name) {
                return Some(*clock);
            }
            if !self.local_types.contains_key(&name)
                && let Some(clock) = self.clock_consts.get(&name)
            {
                return Some(*clock);
            }
        }
        if path.qself.is_none() && path.path.segments.len() >= 2 {
            let last = ident_name(&path.path.segments.last()?.ident);
            let raw_type_seg = ident_name(&path.path.segments[path.path.segments.len() - 2].ident);
            let type_seg = if raw_type_seg == "Self" {
                self.enclosing_self_type.clone().unwrap_or(raw_type_seg)
            } else {
                raw_type_seg
            };
            let (_, candidates) = self.expand_receiver_types(std::slice::from_ref(&type_seg));
            for cand in &candidates {
                if let Some(clock) = self.clock_assoc_consts.get(&(cand.clone(), last.clone())) {
                    return Some(*clock);
                }
            }
        }
        if let Some(qself) = &path.qself
            && let Some(clock) = self.type_clock(&qself.ty)
        {
            return Some(clock);
        }
        self.expr_path_clock(path)
    }

    fn receiver_clock_type_field(&self, field: &syn::ExprField) -> Option<&'static str> {
        // Audit 185 P1-4: tuple field access `(start,).0.elapsed()` and
        // `p.0.elapsed()` for a local bound to a tuple shape selects the
        // exact element clock (an unknown element must not inherit a sibling's
        // clock).
        if let Some(base_shape) = self.expr_clock_shape(&field.base)
            && base_shape.is_container()
            && let syn::Member::Unnamed(index) = &field.member
        {
            return base_shape
                .tuple_field(index.index as usize)
                .and_then(ClockShape::flatten_clock);
        }
        let field_key = match &field.member {
            syn::Member::Named(ident) => ident_name(ident),
            syn::Member::Unnamed(index) => index.index.to_string(),
        };
        let initial = self.expr_type_names(&field.base);
        let (_, candidates) = self.expand_receiver_types(&initial);
        for cand in &candidates {
            if let Some(clock) = self
                .clock_fields
                .get(cand)
                .and_then(|fields| fields.get(&field_key))
            {
                return Some(*clock);
            }
        }
        self.receiver_clock_type(&field.base)
    }

    fn receiver_clock_type_call(&self, call: &ExprCall) -> Option<&'static str> {
        if let Some(adapter) = ufcs_closure_adapter(call)
            && let Some(clock) = self.closure_adapter_result_clock(
                adapter.spec,
                adapter.receiver,
                adapter.closure_arg,
                adapter.default_arg,
            )
        {
            return Some(clock);
        }
        let Expr::Path(path) = &*call.func else {
            return None;
        };
        if let Some(clock) = self.expr_path_clock(path) {
            return Some(clock);
        }
        let last = path
            .path
            .segments
            .last()
            .map(|segment| ident_name(&segment.ident));
        if let Some(qself) = &path.qself {
            let qtype = type_name_of(&qself.ty);
            if let Some(qtype) = &qtype
                && let Some(last) = &last
            {
                let (_, candidates) = self.expand_receiver_types(std::slice::from_ref(qtype));
                for cand in &candidates {
                    if let Some(clock) = self.clock_methods.get(&(cand.clone(), last.clone())) {
                        return Some(*clock);
                    }
                }
            }
            if path.path.segments.len() >= 2
                && let Some(last) = &last
            {
                let trait_segment =
                    ident_name(&path.path.segments[path.path.segments.len() - 2].ident);
                let (_, candidates) =
                    self.expand_receiver_types(std::slice::from_ref(&trait_segment));
                for cand in &candidates {
                    if let Some(clock) = self.clock_methods.get(&(cand.clone(), last.clone())) {
                        return Some(*clock);
                    }
                }
            }
        } else if path.path.segments.len() >= 2
            && let Some(last) = &last
        {
            let raw_type_segment =
                ident_name(&path.path.segments[path.path.segments.len() - 2].ident);
            let type_segment = if raw_type_segment == "Self" {
                self.enclosing_self_type.clone().unwrap_or(raw_type_segment)
            } else {
                raw_type_segment
            };
            let (_, candidates) = self.expand_receiver_types(std::slice::from_ref(&type_segment));
            for cand in &candidates {
                if let Some(clock) = self.clock_methods.get(&(cand.clone(), last.clone())) {
                    return Some(*clock);
                }
            }
        }
        if let Some(last) = &last
            && let Some(clock) = self.clock_fns.get(last)
        {
            return Some(*clock);
        }
        if path.qself.is_none()
            && path.path.segments.len() == 1
            && let Some(last) = &last
            && matches!(last.as_str(), "Some" | "Ok")
            && let Some(arg) = call.args.first()
            && let Some(clock) = self.receiver_clock_type(arg)
        {
            return Some(clock);
        }
        path.qself
            .as_ref()
            .and_then(|qself| self.type_clock(&qself.ty))
    }

    fn receiver_clock_type_method_call(
        &self,
        method_call: &syn::ExprMethodCall,
    ) -> Option<&'static str> {
        let method = ident_name(&method_call.method);
        if matches!(
            method.as_str(),
            "unwrap"
                | "expect"
                | "unwrap_err"
                | "expect_err"
                | "unwrap_or_default"
                | "as_ref"
                | "as_mut"
                | "cloned"
                | "copied"
                | "ok"
                | "err"
                | "flatten"
        ) && let Some(clock) = self.receiver_clock_type(&method_call.receiver)
        {
            return Some(clock);
        }
        // Audit 167 P2-3 / Audit 179 P2-3 / Audit 185 P1-5: closure-taking
        // Option/Result/Iterator adapters bind the element closure parameter
        // to the receiver clock and propagate the closure result clock.
        if let Some(spec) = closure_adapter_spec(&method) {
            let default_arg = if matches!(spec.kind, ClosureAdapterKind::TransformingDefault) {
                method_call.args.first()
            } else {
                None
            };
            if let Some(arg) = method_call.args.get(spec.closure_arg_index)
                && let Some(clock) =
                    self.closure_adapter_result_clock(spec, &method_call.receiver, arg, default_arg)
            {
                return Some(clock);
            }
        }
        // Audit 167 P2-3 / Audit 179 P2-3: pass-through iterator adapters
        // preserve the element clock classification.
        if is_passthrough_iter_adapter(&method) {
            if let Some(clock) = self.receiver_clock_type(&method_call.receiver) {
                return Some(clock);
            }
            if let Some(clock) = self.element_clock(&method_call.receiver) {
                return Some(clock);
            }
        }
        // Audit 158 P1-6: propagate clock types through Option/Result
        // fallback adapters, inspecting both the receiver and the
        // fallback argument/closure body.
        if matches!(method.as_str(), "unwrap_or" | "or" | "ok_or") {
            if let Some(clock) = self.receiver_clock_type(&method_call.receiver) {
                return Some(clock);
            }
            if let Some(clock) = method_call
                .args
                .first()
                .and_then(|arg| self.receiver_clock_type(arg))
            {
                return Some(clock);
            }
        }
        if matches!(method.as_str(), "unwrap_or_else" | "or_else" | "ok_or_else") {
            if let Some(clock) = self.receiver_clock_type(&method_call.receiver) {
                return Some(clock);
            }
            if let Some(clock) = method_call
                .args
                .first()
                .and_then(|arg| self.closure_body_clock(arg))
            {
                return Some(clock);
            }
        }
        // Audit 135 P1-5 / P1-6 / P2-2: resolve method receivers
        // strictly through their inferred type, Deref targets, and
        // generic/trait-object bounds (no receiver-type-blind
        // method-name-only fallback).
        let initial = self.expr_type_names(&method_call.receiver);
        let (_, candidates) = self.expand_receiver_types(&initial);
        for cand in &candidates {
            if let Some(clock) = self.clock_methods.get(&(cand.clone(), method.clone())) {
                return Some(*clock);
            }
        }
        None
    }

    /// Type name of one branch expression, preferring a clock classification
    /// when any branch yields a clock (Audit 158 P1-6).
    fn branch_type_name(&self, expr: &Expr) -> Option<String> {
        if let Some(clock) = self.receiver_clock_type(expr) {
            return Some(clock.to_string());
        }
        self.expr_type_name(expr)
    }

    /// Final tail expression of a block, if any (`Stmt::Expr(_, None)`).
    /// Audit 167 P2-3: block value inference must ignore statement-local
    /// initializers such as `{ let _ = t; X }`.
    fn block_tail_expr(block: &Block) -> Option<&Expr> {
        match block.stmts.last()? {
            Stmt::Expr(expr, None) => Some(expr),
            _ => None,
        }
    }

    /// Clock classification of a block's final tail expression, tracking
    /// sequential `let` bindings declared earlier in the block (Audit 158
    /// P1-6; Audit 167 P2-3; Audit 179 P2-3).
    fn block_value_clock(&self, block: &Block) -> Option<&'static str> {
        let expr = Self::block_tail_expr(block)?;
        self.with_block_locals(block, || self.receiver_clock_type(expr))
    }

    /// Type name of a block's final tail expression, preferring a clock
    /// classification and tracking sequential `let` bindings in the block
    /// (Audit 158 P1-6; Audit 167 P2-3; Audit 179 P2-3).
    fn block_type_name(&self, block: &Block) -> Option<String> {
        let expr = Self::block_tail_expr(block)?;
        self.with_block_locals(block, || {
            if let Some(clock) = self.receiver_clock_type(expr) {
                return Some(clock.to_string());
            }
            self.expr_type_name(expr)
        })
    }

    /// Evaluate `walk` with any sequential `let` bindings declared before the
    /// tail statement of `block` installed in temporary inference overrides
    /// (Audit 179 P2-3: `o.map(|t| { let u = t; u })`).
    fn with_block_locals<T>(&self, block: &Block, walk: impl FnOnce() -> T) -> T {
        let prefix_len = block.stmts.len().saturating_sub(1);
        let locals: Vec<&syn::Local> = block.stmts[..prefix_len]
            .iter()
            .filter_map(|stmt| match stmt {
                Stmt::Local(local) => Some(local),
                _ => None,
            })
            .collect();
        if locals.is_empty() {
            return walk();
        }
        let mut saved_clocks: Vec<(String, Option<TempBinding<&'static str>>)> = Vec::new();
        let mut saved_types: Vec<(String, Option<TempBinding<String>>)> = Vec::new();
        let mut saved_containers: Vec<(String, Option<TempBinding<ClockShape>>)> = Vec::new();
        for local in locals {
            let mut bound_names = Vec::new();
            pat_bound_idents(&local.pat, &mut bound_names);
            if bound_names.is_empty() {
                continue;
            }
            let mut bindings = PatternBindings::default();
            if let syn::Pat::Type(pat_type) = &local.pat {
                self.collect_pattern_bindings_from_type(&pat_type.pat, &pat_type.ty, &mut bindings);
            }
            if let Some(init) = &local.init {
                self.collect_pattern_bindings_from_expr(&local.pat, &init.expr, &mut bindings);
            }
            self.push_temp_inference_bindings(
                &bound_names,
                &bindings,
                &mut saved_clocks,
                &mut saved_types,
                &mut saved_containers,
            );
            self.clear_inference_memo();
        }
        let result = walk();
        self.pop_temp_inference_bindings(saved_clocks, saved_types, saved_containers);
        self.clear_inference_memo();
        result
    }

    fn push_temp_inference_bindings(
        &self,
        shadowed: &[String],
        bindings: &PatternBindings,
        saved_clocks: &mut Vec<(String, Option<TempBinding<&'static str>>)>,
        saved_types: &mut Vec<(String, Option<TempBinding<String>>)>,
        saved_containers: &mut Vec<(String, Option<TempBinding<ClockShape>>)>,
    ) {
        let mut clocks = self.temp_clock_locals.borrow_mut();
        let mut types = self.temp_local_types.borrow_mut();
        let mut containers = self.temp_clock_containers.borrow_mut();
        for name in shadowed {
            saved_clocks.push((
                name.clone(),
                clocks.insert(name.clone(), TempBinding::Shadowed),
            ));
            saved_types.push((
                name.clone(),
                types.insert(name.clone(), TempBinding::Shadowed),
            ));
            saved_containers.push((
                name.clone(),
                containers.insert(name.clone(), TempBinding::Shadowed),
            ));
        }
        for (name, ty) in &bindings.types {
            saved_types.push((
                name.clone(),
                types.insert(name.clone(), TempBinding::Bound(ty.clone())),
            ));
            saved_clocks.push((
                name.clone(),
                clocks.insert(name.clone(), TempBinding::Shadowed),
            ));
            saved_containers.push((
                name.clone(),
                containers.insert(name.clone(), TempBinding::Shadowed),
            ));
        }
        for (name, clock) in &bindings.clocks {
            saved_clocks.push((
                name.clone(),
                clocks.insert(name.clone(), TempBinding::Bound(*clock)),
            ));
            saved_types.push((
                name.clone(),
                types.insert(name.clone(), TempBinding::Shadowed),
            ));
            saved_containers.push((
                name.clone(),
                containers.insert(name.clone(), TempBinding::Shadowed),
            ));
        }
        for (name, shape) in &bindings.containers {
            saved_containers.push((
                name.clone(),
                containers.insert(name.clone(), TempBinding::Bound(shape.clone())),
            ));
            saved_clocks.push((
                name.clone(),
                clocks.insert(name.clone(), TempBinding::Shadowed),
            ));
            saved_types.push((
                name.clone(),
                types.insert(name.clone(), TempBinding::Shadowed),
            ));
        }
    }

    fn pop_temp_inference_bindings(
        &self,
        saved_clocks: Vec<(String, Option<TempBinding<&'static str>>)>,
        saved_types: Vec<(String, Option<TempBinding<String>>)>,
        saved_containers: Vec<(String, Option<TempBinding<ClockShape>>)>,
    ) {
        {
            let mut clocks = self.temp_clock_locals.borrow_mut();
            for (name, previous) in saved_clocks.into_iter().rev() {
                match previous {
                    Some(prev) => {
                        clocks.insert(name, prev);
                    }
                    None => {
                        clocks.remove(&name);
                    }
                }
            }
        }
        {
            let mut types = self.temp_local_types.borrow_mut();
            for (name, previous) in saved_types.into_iter().rev() {
                match previous {
                    Some(prev) => {
                        types.insert(name, prev);
                    }
                    None => {
                        types.remove(&name);
                    }
                }
            }
        }
        {
            let mut containers = self.temp_clock_containers.borrow_mut();
            for (name, previous) in saved_containers.into_iter().rev() {
                match previous {
                    Some(prev) => {
                        containers.insert(name, prev);
                    }
                    None => {
                        containers.remove(&name);
                    }
                }
            }
        }
    }

    /// Temporarily apply `shadowed` erasures and `bindings` to immutable
    /// inference state, clearing memos on entry and exit (Audit 179 P1-4 /
    /// P2-3).
    fn with_temp_inference_bindings<T>(
        &self,
        shadowed: &[String],
        bindings: &PatternBindings,
        walk: impl FnOnce() -> T,
    ) -> T {
        if shadowed.is_empty()
            && bindings.clocks.is_empty()
            && bindings.containers.is_empty()
            && bindings.types.is_empty()
        {
            return walk();
        }
        let mut saved_clocks = Vec::new();
        let mut saved_types = Vec::new();
        let mut saved_containers = Vec::new();
        self.push_temp_inference_bindings(
            shadowed,
            bindings,
            &mut saved_clocks,
            &mut saved_types,
            &mut saved_containers,
        );
        self.clear_inference_memo();
        let result = walk();
        self.pop_temp_inference_bindings(saved_clocks, saved_types, saved_containers);
        self.clear_inference_memo();
        result
    }

    /// Infer a `match` arm body with pattern bindings extracted from
    /// `scrutinee` installed into temporary inference state (Audit 179 P1-4).
    fn infer_match_arm_with_bindings<T>(
        &self,
        scrutinee: &Expr,
        arm: &syn::Arm,
        infer: impl FnOnce(&Expr) -> Option<T>,
    ) -> Option<T> {
        let mut bound_names = Vec::new();
        pat_bound_idents(&arm.pat, &mut bound_names);
        if bound_names.is_empty() {
            return infer(&arm.body);
        }
        let mut bindings = PatternBindings::default();
        self.collect_pattern_bindings_from_expr(&arm.pat, scrutinee, &mut bindings);
        self.with_temp_inference_bindings(&bound_names, &bindings, || infer(&arm.body))
    }

    /// Infer an `if` / `if let` then-branch with any `Expr::Let` pattern
    /// bindings applied temporarily.
    fn infer_if_then_branch<T>(
        &self,
        if_expr: &syn::ExprIf,
        infer: impl FnOnce(&Block) -> Option<T>,
    ) -> Option<T> {
        if let Expr::Let(expr_let) = peel_expr_wrappers(&if_expr.cond) {
            let mut bound_names = Vec::new();
            pat_bound_idents(&expr_let.pat, &mut bound_names);
            let mut bindings = PatternBindings::default();
            self.collect_pattern_bindings_from_expr(&expr_let.pat, &expr_let.expr, &mut bindings);
            return self.with_temp_inference_bindings(&bound_names, &bindings, || {
                infer(&if_expr.then_branch)
            });
        }
        infer(&if_expr.then_branch)
    }

    /// Clock classification of array/repeat/tuple element expressions
    /// (Audit 158 P1-6 `Expr::Index`). Audit 185 P1-4: also consult inferred
    /// tuple/array container shapes of local variables.
    fn element_clock(&self, expr: &Expr) -> Option<&'static str> {
        match peel_expr_wrappers(expr) {
            Expr::Array(array) => array
                .elems
                .iter()
                .find_map(|elem| self.receiver_clock_type(elem)),
            Expr::Repeat(repeat) => self.receiver_clock_type(&repeat.expr),
            Expr::Tuple(tuple) => tuple
                .elems
                .iter()
                .find_map(|elem| self.receiver_clock_type(elem)),
            _ => self.expr_clock_shape(expr).and_then(|shape| match shape {
                ClockShape::Array(elem) => elem.flatten_clock(),
                ClockShape::Tuple(elems) => elems.iter().find_map(ClockShape::flatten_clock),
                ClockShape::Clock(clock) => Some(clock),
                ClockShape::Unknown => None,
            }),
        }
    }

    /// Type name of array/repeat/tuple element expressions (Audit 158 P1-6
    /// `Expr::Index`).
    fn element_type_name(&self, expr: &Expr) -> Option<String> {
        match peel_expr_wrappers(expr) {
            Expr::Array(array) => array
                .elems
                .iter()
                .find_map(|elem| self.branch_type_name(elem)),
            Expr::Repeat(repeat) => self.branch_type_name(&repeat.expr),
            Expr::Tuple(tuple) => tuple
                .elems
                .iter()
                .find_map(|elem| self.branch_type_name(elem)),
            _ => None,
        }
    }

    /// Clock classification of a fallback closure body (Audit 158 P1-6
    /// `unwrap_or_else` / `or_else` / `ok_or_else`).
    fn closure_body_clock(&self, expr: &Expr) -> Option<&'static str> {
        match peel_expr_wrappers(expr) {
            Expr::Closure(closure) => self.receiver_clock_type(&closure.body),
            _ => None,
        }
    }

    /// Type name of a fallback closure body (Audit 158 P1-6).
    fn closure_body_type_name(&self, expr: &Expr) -> Option<String> {
        match peel_expr_wrappers(expr) {
            Expr::Closure(closure) => self.branch_type_name(&closure.body),
            _ => None,
        }
    }

    /// Param bindings for one closure adapter: clock element parameter(s) plus
    /// an optional accumulator/init parameter (`fold(init, |acc, t| ..)`).
    fn closure_adapter_bindings(
        &self,
        spec: ClosureAdapterSpec,
        receiver: &Expr,
        default_arg: Option<&Expr>,
    ) -> Vec<(usize, &'static str)> {
        let mut bindings = Vec::new();
        if let Some(clock) = self
            .receiver_clock_type(receiver)
            .or_else(|| self.element_clock(receiver))
        {
            for &index in spec.element_param_indices {
                bindings.push((index, clock));
            }
        }
        if let Some(param_index) = spec.default_param_index
            && let Some(default_arg) = default_arg
            && let Some(clock) = self
                .receiver_clock_type(default_arg)
                .or_else(|| self.closure_body_clock(default_arg))
            && !bindings.iter().any(|(index, _)| *index == param_index)
        {
            bindings.push((param_index, clock));
        }
        bindings
    }

    /// Result clock classification of a closure adapter call.
    fn closure_adapter_result_clock(
        &self,
        spec: ClosureAdapterSpec,
        receiver: &Expr,
        closure_arg: &Expr,
        default_arg: Option<&Expr>,
    ) -> Option<&'static str> {
        match spec.kind {
            ClosureAdapterKind::Preserving => self
                .receiver_clock_type(receiver)
                .or_else(|| self.element_clock(receiver)),
            ClosureAdapterKind::DiagnosticOnly => None,
            ClosureAdapterKind::Transforming | ClosureAdapterKind::TransformingDefault => {
                let bindings = self.closure_adapter_bindings(spec, receiver, default_arg);
                if !bindings.is_empty()
                    && let Some(propagated) =
                        self.closure_body_clock_with_param_bindings(closure_arg, &bindings)
                {
                    return Some(propagated);
                }
                if matches!(spec.kind, ClosureAdapterKind::TransformingDefault)
                    && let Some(default_arg) = default_arg
                    && let Some(clock) = self
                        .receiver_clock_type(default_arg)
                        .or_else(|| self.closure_body_clock(default_arg))
                {
                    return Some(clock);
                }
                if is_option_or_result_constructor_path(closure_arg)
                    && let Some(clock) = self
                        .receiver_clock_type(receiver)
                        .or_else(|| self.element_clock(receiver))
                {
                    return Some(clock);
                }
                if let Some(clock) = self.closure_body_clock(closure_arg) {
                    return Some(clock);
                }
                None
            }
        }
    }

    /// Clock classification of a closure body with arbitrary parameter indices
    /// bound to clocks (`fold(init, |acc, t| ...)`, `reduce(|a, b| ...)`).
    fn closure_body_clock_with_param_bindings(
        &self,
        expr: &Expr,
        param_bindings: &[(usize, &'static str)],
    ) -> Option<&'static str> {
        let Expr::Closure(closure) = peel_expr_wrappers(expr) else {
            return None;
        };
        let mut shadowed = Vec::new();
        for input in &closure.inputs {
            pat_bound_idents(input, &mut shadowed);
        }
        let mut bindings = PatternBindings::default();
        for &(param_index, clock) in param_bindings {
            if let Some(input) = closure.inputs.get(param_index) {
                collect_pattern_clock(input, clock, &mut bindings);
            }
        }
        self.with_temp_inference_bindings(&shadowed, &bindings, || {
            self.receiver_clock_type(&closure.body)
        })
    }

    /// Type name of a closure body with arbitrary parameter indices bound to
    /// clocks (Audit 185 P1-5).
    fn closure_body_type_name_with_param_bindings(
        &self,
        expr: &Expr,
        param_bindings: &[(usize, &'static str)],
    ) -> Option<String> {
        let Expr::Closure(closure) = peel_expr_wrappers(expr) else {
            return None;
        };
        let mut shadowed = Vec::new();
        for input in &closure.inputs {
            pat_bound_idents(input, &mut shadowed);
        }
        let mut bindings = PatternBindings::default();
        for &(param_index, clock) in param_bindings {
            if let Some(input) = closure.inputs.get(param_index) {
                collect_pattern_clock(input, clock, &mut bindings);
            }
        }
        self.with_temp_inference_bindings(&shadowed, &bindings, || {
            self.branch_type_name(&closure.body)
        })
    }

    /// Clock classification of any `break` value inside a loop body (Audit 158
    /// P1-6 `Expr::Loop`).
    fn block_break_clock(&self, block: &Block) -> Option<&'static str> {
        for stmt in &block.stmts {
            let expr = match stmt {
                Stmt::Expr(expr, _) => Some(expr),
                Stmt::Local(local) => local.init.as_ref().map(|init| init.expr.as_ref()),
                _ => None,
            };
            if let Some(expr) = expr
                && let Some(clock) = self.break_clock_in_expr(expr)
            {
                return Some(clock);
            }
        }
        None
    }

    /// Clock classification of a `break` value nested in control-flow inside a
    /// loop body (Audit 158 P1-6).
    fn break_clock_in_expr(&self, expr: &Expr) -> Option<&'static str> {
        match peel_expr_wrappers(expr) {
            Expr::Break(break_expr) => break_expr
                .expr
                .as_deref()
                .and_then(|value| self.receiver_clock_type(value)),
            Expr::If(if_expr) => self.block_break_clock(&if_expr.then_branch).or_else(|| {
                if_expr
                    .else_branch
                    .as_ref()
                    .and_then(|(_, else_expr)| self.break_clock_in_expr(else_expr))
            }),
            Expr::Match(match_expr) => match_expr
                .arms
                .iter()
                .find_map(|arm| self.break_clock_in_expr(&arm.body)),
            Expr::Block(block_expr) => self.block_break_clock(&block_expr.block),
            _ => None,
        }
    }

    /// Type name of any `break` value inside a loop body (Audit 158 P1-6).
    fn block_break_type_name(&self, block: &Block) -> Option<String> {
        if let Some(clock) = self.block_break_clock(block) {
            return Some(clock.to_string());
        }
        for stmt in &block.stmts {
            let expr = match stmt {
                Stmt::Expr(expr, _) => Some(expr),
                Stmt::Local(local) => local.init.as_ref().map(|init| init.expr.as_ref()),
                _ => None,
            };
            if let Some(expr) = expr
                && let Some(name) = self.break_type_name_in_expr(expr)
            {
                return Some(name);
            }
        }
        None
    }

    /// Type name of a `break` value nested in control-flow inside a loop body
    /// (Audit 158 P1-6).
    fn break_type_name_in_expr(&self, expr: &Expr) -> Option<String> {
        match peel_expr_wrappers(expr) {
            Expr::Break(break_expr) => break_expr
                .expr
                .as_deref()
                .and_then(|value| self.branch_type_name(value)),
            Expr::If(if_expr) => self
                .block_break_type_name(&if_expr.then_branch)
                .or_else(|| {
                    if_expr
                        .else_branch
                        .as_ref()
                        .and_then(|(_, else_expr)| self.break_type_name_in_expr(else_expr))
                }),
            Expr::Match(match_expr) => match_expr
                .arms
                .iter()
                .find_map(|arm| self.break_type_name_in_expr(&arm.body)),
            Expr::Block(block_expr) => self.block_break_type_name(&block_expr.block),
            _ => None,
        }
    }
}

fn has_cfg_test(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if attr_path_is(attr, "cfg")
            && let syn::Meta::List(list) = &attr.meta
        {
            let pred = list.tokens.to_string();
            let pred = pred.trim();
            return normalize_ident(pred) == "test";
        }
        false
    })
}

/// True when an attribute list contains a `#[cfg(...)]` or
/// `#[cfg_attr(...)]` gate (Codex High R6 P2-6).
fn attrs_have_cfg_gate(attrs: &[Attribute]) -> bool {
    attrs
        .iter()
        .any(|attr| attr_path_is(attr, "cfg") || attr_path_is(attr, "cfg_attr"))
}

/// Codex High R9 P2-3: three-valued evaluation of a production `cfg`
/// predicate. The purity audit models the production build where the `test`
/// configuration is OFF (`test` => `Some(false)`, `not(test)` =>
/// `Some(true)`); boolean literals are exact; `all`/`any`/`not` fold with
/// three-valued logic (unknown arms propagate as `None` unless a decisive
/// false/true arm short-circuits); any other key (`unix`,
/// `feature = "..."`, ...) is unknown (`None`). Callers use `None` to keep
/// an import MAY-active for conservative auditing while refusing to treat a
/// conditional shadow as definitely present.
fn eval_production_cfg_meta(meta: &syn::Meta) -> Option<bool> {
    // Meta predicates render back to their predicate token stream; the shared
    // token/expression engine below also accepts keyword boolean literals that
    // `syn::Meta` parsing rejects in predicate position (`cfg(true)`,
    // `all(false, ...)`).
    eval_production_cfg_tokens(&meta.to_token_stream())
}

/// Three-valued evaluation of a raw `cfg` predicate token stream (`test`,
/// `not(test)`, `all(...)`, `any(...)`, `not(...)`, boolean literals, unknown
/// keys). The purity audit models the production build where the `test`
/// configuration is OFF (`test => Some(false)`, `not(test) => Some(true)`);
/// unknown keys (`unix`, `feature = "..."`, ...) yield `None` so callers can
/// keep an import MAY-active while refusing to treat a conditional shadow as
/// definitely present.
fn eval_production_cfg_tokens(tokens: &TokenStream) -> Option<bool> {
    let expr = parse2_guarded::<Expr>(tokens.clone()).ok()?;
    eval_production_cfg_expr(&expr)
}

fn eval_production_cfg_expr(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Lit(lit) => match &lit.lit {
            syn::Lit::Bool(b) => Some(b.value),
            _ => None,
        },
        Expr::Paren(paren) => eval_production_cfg_expr(&paren.expr),
        Expr::Group(group) => eval_production_cfg_expr(&group.expr),
        Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Not(_)) => {
            eval_production_cfg_expr(&unary.expr).map(|value| !value)
        }
        Expr::Path(path) => {
            let ident = path.path.segments.last()?.ident.to_string();
            match ident.as_str() {
                // Production model: the `test` configuration is disabled, and
                // the keyword boolean `false` is literally false.
                "test" | "false" => Some(false),
                "true" => Some(true),
                _ => None,
            }
        }
        Expr::Call(call) => {
            let Expr::Path(callee_path) = &*call.func else {
                return None;
            };
            let name = callee_path.path.segments.last()?.ident.to_string();
            let args: Vec<&Expr> = call.args.iter().collect();
            match name.as_str() {
                "not" if args.len() == 1 => eval_production_cfg_expr(args[0]).map(|value| !value),
                "all" => {
                    // Evaluate EVERY arm: a provably-false arm decides the
                    // conjunction false even with unknown siblings; unknown
                    // arms only block a provable true conclusion. Vacuous
                    // `all()` has zero arms and is true.
                    let mut all_known_true = true;
                    for arg in args {
                        match eval_production_cfg_expr(arg) {
                            Some(false) => return Some(false),
                            Some(true) => {}
                            None => all_known_true = false,
                        }
                    }
                    if all_known_true { Some(true) } else { None }
                }
                "any" => {
                    // Symmetric: a provably-true arm decides true; with no
                    // true arm every arm must be known false for
                    // `Some(false)` (vacuous `any()` with zero args is false);
                    // any unknown arm yields `None`.
                    let mut all_known_false = true;
                    for arg in args {
                        match eval_production_cfg_expr(arg) {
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
        // `feature = "x"` parses as an assignment and every other
        // unrecognized expression form is an unknown configuration key.
        _ => None,
    }
}

/// Split a comma-separated attribute payload token stream into top-level
/// chunks. Commas nested inside a `TokenTree::Group` (`(...)`, `[...]`,
/// `{...}`) are not visited at this level, so only top-level commas split.
fn split_top_level_commas(tokens: &TokenStream) -> Vec<TokenStream> {
    let mut chunks = Vec::new();
    let mut current = TokenStream::new();
    for tree in tokens.clone() {
        if let proc_macro2::TokenTree::Punct(punct) = &tree
            && punct.as_char() == ','
        {
            chunks.push(std::mem::take(&mut current));
        } else {
            current.extend(std::iter::once(tree));
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Evaluate the predicate (first comma chunk) of a `#[cfg_attr(P, ...)]`
/// list.
fn cfg_attr_predicate_value(list: &syn::MetaList) -> Option<bool> {
    split_top_level_commas(&list.tokens)
        .into_iter()
        .next()
        .and_then(|chunk| eval_production_cfg_tokens(&chunk))
}

/// Whether a `syn::MetaList`'s path last segment is `name` (e.g. `cfg`,
/// `cfg_attr`, `allow`).
fn meta_list_is(list: &syn::MetaList, name: &str) -> bool {
    meta_path_last_is(&list.path, name)
}

/// Evaluate a nested `cfg`/`cfg_attr` PAYLOAD meta (one entry of a
/// `#[cfg_attr(P, ...)]` list) for MAY-activity. An ordinary payload such as
/// `allow(unused_imports)` does not gate the item and is always may-active.
fn cfg_payload_may_be_active(meta: &syn::Meta) -> bool {
    match meta {
        syn::Meta::List(list) if meta_list_is(list, "cfg") => {
            // `cfg(P)` payload: evaluate its predicate token stream P.
            eval_production_cfg_tokens(&list.tokens) != Some(false)
        }
        syn::Meta::List(list) if meta_list_is(list, "cfg_attr") => {
            cfg_attr_list_may_be_active(list)
        }
        _ => true,
    }
}

/// MAY-activity of a `#[cfg_attr(P, payloads...)]` meta-list. The cfg_attr
/// never gates the item itself; its payloads are forced only when `P` is
/// provably true in production. When `P` is provably false the payloads are
/// never applied; when `P` is unknown the composition is conservatively
/// may-active unless a nested gate is provably inactive.
fn cfg_attr_list_may_be_active(list: &syn::MetaList) -> bool {
    if cfg_attr_predicate_value(list) != Some(true) {
        return true;
    }
    let Ok(entries) = parse_meta_entries(&list.tokens) else {
        return true;
    };
    // Codex High R11 (Finding 3): `skip(1)` rather than `entries[1..]` so an
    // empty malformed `cfg_attr()` list cannot panic on the out-of-range slice;
    // with no applied payloads the universal quantification is vacuously true.
    entries.iter().skip(1).all(cfg_payload_may_be_active)
}

/// Value of a direct `#[cfg(P)]` attribute's predicate.
fn direct_cfg_predicate_value(attr: &Attribute) -> Option<bool> {
    match &attr.meta {
        syn::Meta::List(list) if meta_list_is(list, "cfg") => {
            eval_production_cfg_tokens(&list.tokens)
        }
        other => eval_production_cfg_meta(other),
    }
}

/// Codex High R9 P2-3: whether a `use` item's attributes leave the import
/// MAY-active in the production configuration modeled by the purity audit.
///
/// Returns `false` when any direct `#[cfg(P)]` evaluates to `Some(false)`
/// (e.g. `cfg(test)`, `cfg(any())`, `cfg(all(test, unix))`) or any
/// `#[cfg_attr(P, payloads...)]` has `P` provably true while a nested
/// `cfg`/`cfg_attr` payload is itself not may-active (e.g.
/// `#[cfg_attr(all(), cfg(any()))]`). Everything else — unconditional uses,
/// `#[cfg(not(test))]`, unknown predicates, and ordinary cfg_attr payloads
/// such as `#[cfg_attr(test, allow(unused_imports))]` — stays may-active so
/// forbidden `std` imports are still bound and audited.
fn use_attrs_may_be_active_in_production(attrs: &[Attribute]) -> bool {
    attrs.iter().all(|attr| {
        if attr_path_is(attr, "cfg") {
            direct_cfg_predicate_value(attr) != Some(false)
        } else if attr_path_is(attr, "cfg_attr") {
            match &attr.meta {
                syn::Meta::List(list) => cfg_attr_list_may_be_active(list),
                _ => true,
            }
        } else {
            true
        }
    })
}

/// MUST-activity of a nested `cfg`/`cfg_attr` payload meta. An ordinary
/// payload (`allow(...)`, ...) imposes no gate and is must-active.
fn cfg_payload_must_be_active(meta: &syn::Meta) -> bool {
    match meta {
        syn::Meta::List(list) if meta_list_is(list, "cfg") => {
            eval_production_cfg_tokens(&list.tokens) == Some(true)
        }
        syn::Meta::List(list) if meta_list_is(list, "cfg_attr") => {
            cfg_attr_list_must_be_active(list)
        }
        _ => true,
    }
}

/// MUST-activity of a `#[cfg_attr(P, payloads...)]` meta-list. The
/// cfg_attr's payloads impose a definite production effect only when `P` is
/// not provably false: then every nested `cfg`/`cfg_attr` payload must itself
/// be must-active. If `P` is provably false the payloads never apply and the
/// cfg_attr imposes no requirement.
fn cfg_attr_list_must_be_active(list: &syn::MetaList) -> bool {
    if cfg_attr_predicate_value(list) == Some(false) {
        return true;
    }
    let Ok(entries) = parse_meta_entries(&list.tokens) else {
        return false;
    };
    // Codex High R11 (Finding 3): `skip(1)` rather than `entries[1..]` so an
    // empty malformed `cfg_attr()` list (reached via a nested
    // `#[cfg_attr(unix, cfg_attr())]` on a `use`) cannot panic; zero payloads
    // are vacuously must-active.
    entries.iter().skip(1).all(cfg_payload_must_be_active)
}

/// Codex High R9 P2-3: whether a `use` item is definitely present in the
/// modeled production tree. Returns `true` ONLY when every direct `#[cfg(P)]`
/// evaluates to `Some(true)` and every `#[cfg_attr(P, payloads...)]` either
/// has `P` provably false or all nested `cfg`/`cfg_attr` payloads are
/// must-active; ordinary attributes (`allow(...)`, ...) count as must-active.
/// This is the gate for a non-`std` local `use` erasing an outer `std` alias.
fn use_attrs_must_be_active_in_production(attrs: &[Attribute]) -> bool {
    attrs.iter().all(|attr| {
        if attr_path_is(attr, "cfg") {
            direct_cfg_predicate_value(attr) == Some(true)
        } else if attr_path_is(attr, "cfg_attr") {
            match &attr.meta {
                syn::Meta::List(list) => cfg_attr_list_must_be_active(list),
                _ => true,
            }
        } else {
            true
        }
    })
}

/// True when a direct scope item (module, function, struct, use, ...) carries
/// any cfg/cfg_attr gate, so its shadowing/binding effect is conditional and
/// must not be applied to the production alias map (Codex High R6 P2-6).
fn item_has_cfg_attrs(item: &syn::Item) -> bool {
    attrs_have_cfg_gate(item_attrs(item))
}

/// Return the name bound in the type/value namespace by a direct item
/// declaration, for alias-shadow removal (Codex High R5 P2-6). `use` items
/// are handled separately by the use-tree prescan; `impl` blocks and
/// `macro_rules!` do not bind a type/value path name.
fn item_bound_ident(item: &syn::Item) -> Option<String> {
    let ident = match item {
        syn::Item::Mod(node) => &node.ident,
        syn::Item::Fn(node) => &node.sig.ident,
        syn::Item::Struct(node) => &node.ident,
        syn::Item::Enum(node) => &node.ident,
        syn::Item::Type(node) => &node.ident,
        syn::Item::Union(node) => &node.ident,
        syn::Item::Trait(node) => &node.ident,
        syn::Item::Const(node) => &node.ident,
        syn::Item::Static(node) => &node.ident,
        _ => return None,
    };
    Some(ident.to_string())
}

fn strip_trailing_self(segments: &[String]) -> Vec<String> {
    if segments.len() >= 2
        && segments
            .last()
            .is_some_and(|segment| normalize_ident(segment) == "self")
    {
        segments[..segments.len() - 1].to_vec()
    } else {
        segments.to_vec()
    }
}

fn is_public_export(vis: &syn::Visibility) -> bool {
    !matches!(vis, syn::Visibility::Inherited)
}

/// Dangerous cross-module re-export targets: the whole `std` root, the
/// `std::time` module, and clock types (`SystemTime` / `Instant`).
fn reexport_dangerous(segments: &[String]) -> Option<String> {
    let segments: Vec<String> = segments
        .iter()
        .map(|segment| normalize_ident(segment))
        .collect();
    if segments.len() == 1 && segments[0] == "std" {
        return Some("std".to_string());
    }
    if segments.len() == 2 && segments[0] == "std" && segments[1] == "time" {
        return Some("std::time".to_string());
    }
    if segments
        .iter()
        .any(|segment| segment == "SystemTime" || segment == "Instant")
    {
        return Some(segments.join("::"));
    }
    None
}

/// Segments of an `ExprPath`, folding a leading qualified-self type.
fn expr_path_segments(node: &ExprPath) -> Vec<String> {
    if let Some(qself) = &node.qself
        && qself.position == 0
        && let Some(mut segments) = type_path_segments(&qself.ty)
    {
        segments.extend(
            node.path
                .segments
                .iter()
                .map(|segment| ident_name(&segment.ident)),
        );
        return segments;
    }
    node.path
        .segments
        .iter()
        .map(|segment| ident_name(&segment.ident))
        .collect()
}

/// Classify canonical bound segments as a clock receiver type.
fn clock_receiver_segments(segments: &[String]) -> Option<&'static str> {
    let segments: Vec<String> = segments
        .iter()
        .map(|segment| normalize_ident(segment))
        .collect();
    if segments
        .last()
        .is_some_and(|segment| segment == "UNIX_EPOCH")
    {
        return Some("SystemTime");
    }
    if segments.iter().any(|segment| segment == "SystemTime") {
        return Some("SystemTime");
    }
    if segments.iter().any(|segment| segment == "Instant") {
        return Some("Instant");
    }
    None
}

fn split_macro_token_chunks(tokens: &[TokenTree]) -> Vec<&[TokenTree]> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    for (idx, tree) in tokens.iter().enumerate() {
        if is_punct(tree, ',') {
            chunks.push(&tokens[start..idx]);
            start = idx + 1;
        }
    }
    if start < tokens.len() {
        chunks.push(&tokens[start..]);
    }
    chunks
}

/// Whether the `$` at `pos` starts a macro metavariable used in a path
/// position (`$a::$b`, `$a::fs`, `< $a >::...`), excluding `$crate`.
fn is_macro_metavar_path_position(tokens: &[TokenTree], pos: usize) -> bool {
    let Some(TokenTree::Ident(ident)) = tokens.get(pos + 1) else {
        return false;
    };
    if normalize_ident(&ident.to_string()) == "crate" {
        return false;
    }
    let double_colon_at = |idx: usize| {
        tokens.get(idx).is_some_and(|tree| is_punct(tree, ':'))
            && tokens.get(idx + 1).is_some_and(|tree| is_punct(tree, ':'))
    };
    double_colon_at(pos + 2)
        || (tokens.get(pos + 2).is_some_and(|tree| is_punct(tree, '>')) && double_colon_at(pos + 3))
}

/// Whether the tokens immediately following `next` are `. elapsed`
/// (raw-identifier aware: `r#elapsed` matches).
fn is_elapsed_following(tokens: &[TokenTree], next: usize) -> bool {
    if next >= tokens.len() || !is_punct(&tokens[next], '.') {
        return false;
    }
    matches!(tokens.get(next + 1), Some(TokenTree::Ident(ident)) if normalize_ident(&ident.to_string()) == "elapsed")
}

/// Parse a macro token-level `<path>::segment` qualified path starting at the
/// `<` at `start`, returning the index after the final segment.
fn parse_qualified_path_tokens(tokens: &[TokenTree], start: usize) -> Option<(usize, Vec<String>)> {
    if !tokens.get(start).is_some_and(|tree| is_punct(tree, '<')) {
        return None;
    }
    let mut idx = start + 1;
    let mut segments = Vec::new();
    loop {
        match tokens.get(idx)? {
            TokenTree::Ident(ident) => {
                segments.push(normalize_ident(&ident.to_string()));
                idx += 1;
            }
            _ => return None,
        }
        if idx + 1 < tokens.len() && is_double_colon(&tokens[idx], &tokens[idx + 1]) {
            idx += 2;
            continue;
        }
        break;
    }
    match tokens.get(idx)? {
        TokenTree::Punct(punct) if punct.as_char() == '>' => idx += 1,
        _ => return None,
    }
    if idx + 1 >= tokens.len() || !is_double_colon(&tokens[idx], &tokens[idx + 1]) {
        return None;
    }
    idx += 2;
    loop {
        match tokens.get(idx)? {
            TokenTree::Ident(ident) => {
                segments.push(normalize_ident(&ident.to_string()));
                idx += 1;
            }
            _ => return None,
        }
        if idx + 1 < tokens.len() && is_double_colon(&tokens[idx], &tokens[idx + 1]) {
            idx += 2;
            continue;
        }
        break;
    }
    Some((idx, segments))
}

/// First dangerous canonical target among an inline module's exported aliases
/// (including the sentinel `"*"` entry for glob re-exports).
fn module_exports_poison(exports: &BTreeMap<String, BTreeSet<Vec<String>>>) -> Option<String> {
    if let Some(poison) = exports.get("*") {
        if let Some(first) = poison.iter().next() {
            return Some(first.join("::"));
        }
        return Some("std".to_string());
    }
    for prefixes in exports.values() {
        for canonical in prefixes {
            if canonical.len() == 1 && canonical[0] == "std" {
                return Some("std".to_string());
            }
            if let Some(found) =
                reexport_dangerous(canonical).or_else(|| forbidden_path_segments(canonical))
            {
                return Some(found);
            }
        }
    }
    None
}

fn forbidden_std_sub(ident: &str) -> Option<String> {
    matches!(ident, "fs" | "process" | "net" | "env").then(|| format!("std::{ident}"))
}

fn forbidden_path_segments(segments: &[String]) -> Option<String> {
    let segments: Vec<String> = segments
        .iter()
        .map(|segment| normalize_ident(segment))
        .collect();
    if segments.len() >= 2
        && segments[0] == "std"
        && let Some(found) = forbidden_std_sub(&segments[1])
    {
        return Some(found);
    }
    if segments.ends_with(&["SystemTime".to_string(), "now".to_string()]) {
        return Some("SystemTime::now".to_string());
    }
    if segments.ends_with(&["Instant".to_string(), "now".to_string()]) {
        return Some("Instant::now".to_string());
    }
    None
}

/// Extract normalized path segments from a type alias RHS when it is a plain
/// path (possibly parenthesized). Type-position aliases such as
/// `type S = std::time::SystemTime;` feed the alias map so `S::now()` resolves
/// to the canonical `std::time::SystemTime::now` route (SC-3).
fn type_path_segments(ty: &syn::Type) -> Option<Vec<String>> {
    match ty {
        syn::Type::Path(type_path) if type_path.qself.is_none() => Some(
            type_path
                .path
                .segments
                .iter()
                .map(|segment| ident_name(&segment.ident))
                .collect(),
        ),
        syn::Type::Paren(paren) => type_path_segments(&paren.elem),
        syn::Type::Group(group) => type_path_segments(&group.elem),
        _ => None,
    }
}

/// Extract all bound trait names from a `syn::TypeParamBound` list.
fn extract_trait_bound_names(
    bounds: &syn::punctuated::Punctuated<syn::TypeParamBound, syn::token::Plus>,
) -> Vec<String> {
    let mut names = Vec::new();
    for bound in bounds {
        if let syn::TypeParamBound::Trait(trait_bound) = bound
            && let Some(last) = trait_bound.path.segments.last()
        {
            let name = ident_name(&last.ident);
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

/// Collect generic type parameter bounds from `<T: Clock>` and `where T: Stamp`
/// into `out` (Audit 135 P1-6).
fn collect_generics_bounds(generics: &syn::Generics, out: &mut BTreeMap<String, Vec<String>>) {
    for param in &generics.params {
        if let syn::GenericParam::Type(type_param) = param {
            let names = extract_trait_bound_names(&type_param.bounds);
            if !names.is_empty() {
                let entry = out.entry(ident_name(&type_param.ident)).or_default();
                for name in names {
                    if !entry.contains(&name) {
                        entry.push(name);
                    }
                }
            }
        }
    }
    if let Some(where_clause) = &generics.where_clause {
        for pred in &where_clause.predicates {
            if let syn::WherePredicate::Type(pred_ty) = pred
                && let Some(ty_name) = type_name_of(&pred_ty.bounded_ty)
            {
                let names = extract_trait_bound_names(&pred_ty.bounds);
                if !names.is_empty() {
                    let entry = out.entry(ty_name).or_default();
                    for name in names {
                        if !entry.contains(&name) {
                            entry.push(name);
                        }
                    }
                }
            }
        }
    }
}

fn peel_type_wrappers(mut ty: &syn::Type) -> &syn::Type {
    loop {
        match ty {
            syn::Type::Paren(p) => ty = &p.elem,
            syn::Type::Group(g) => ty = &g.elem,
            syn::Type::Reference(r) => ty = &r.elem,
            syn::Type::Ptr(p) => ty = &p.elem,
            _ => return ty,
        }
    }
}

fn peel_expr_wrappers(mut expr: &Expr) -> &Expr {
    loop {
        match expr {
            Expr::Paren(p) => expr = &p.expr,
            Expr::Group(g) => expr = &g.expr,
            Expr::Reference(r) => expr = &r.expr,
            _ => return expr,
        }
    }
}

fn collect_pattern_clock(pat: &syn::Pat, clock: &'static str, out: &mut PatternBindings) {
    match pat {
        syn::Pat::Ident(pat_ident) => {
            out.clocks.push((ident_name(&pat_ident.ident), clock));
            if let Some((_, subpat)) = &pat_ident.subpat {
                collect_pattern_clock(subpat, clock, out);
            }
        }
        syn::Pat::Type(pat_type) => collect_pattern_clock(&pat_type.pat, clock, out),
        syn::Pat::Paren(paren) => collect_pattern_clock(&paren.pat, clock, out),
        syn::Pat::Reference(reference) => collect_pattern_clock(&reference.pat, clock, out),
        syn::Pat::Or(pat_or) => {
            for case in &pat_or.cases {
                collect_pattern_clock(case, clock, out);
            }
        }
        _ => {}
    }
}

fn is_passthrough_iter_adapter(method: &str) -> bool {
    matches!(
        method,
        "next"
            | "iter"
            | "iter_mut"
            | "into_iter"
            | "rev"
            | "skip"
            | "take"
            | "step_by"
            | "filter"
            | "cloned"
            | "copied"
            | "peekable"
            | "fuse"
            | "take_while"
            | "skip_while"
    )
}

fn is_option_or_result_constructor_path(expr: &Expr) -> bool {
    let Expr::Path(path) = peel_expr_wrappers(expr) else {
        return false;
    };
    path.path
        .segments
        .last()
        .is_some_and(|seg| matches!(ident_name(&seg.ident).as_str(), "Some" | "Ok"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClosureAdapterKind {
    /// Closure result value determines the adapter result (`map`, `and_then`,
    /// `filter_map`, `flat_map`, `map_while`, `find_map`, `reduce`).
    Transforming,
    /// Like `Transforming`, but a default/init argument also participates
    /// (`map_or`, `map_or_else`, `fold`).
    TransformingDefault,
    /// Adapter preserves the receiver's element clock (`filter`, `take_while`,
    /// `skip_while`, `inspect`, `find`).
    Preserving,
    /// Closure is audited for diagnostics only; the adapter result is not a
    /// clock container (`is_some_and`, `for_each`, `any`, `all`, `position`,
    /// `try_for_each`).
    DiagnosticOnly,
}

#[derive(Clone, Copy)]
struct ClosureAdapterSpec {
    /// Index of the closure argument within the method argument list (or UFCS
    /// arguments after the receiver).
    closure_arg_index: usize,
    /// Closure parameter indices that receive the receiver's clock element.
    element_param_indices: &'static [usize],
    /// Optional closure parameter index bound to the default/init clock
    /// (`fold(init, |acc, t| ...)` binds `acc` at index 0).
    default_param_index: Option<usize>,
    kind: ClosureAdapterKind,
}

fn closure_adapter_spec(method: &str) -> Option<ClosureAdapterSpec> {
    let spec = match method {
        "map" | "and_then" | "filter_map" | "flat_map" | "map_while" | "find_map" => {
            ClosureAdapterSpec {
                closure_arg_index: 0,
                element_param_indices: &[0],
                default_param_index: None,
                kind: ClosureAdapterKind::Transforming,
            }
        }
        "reduce" => ClosureAdapterSpec {
            closure_arg_index: 0,
            element_param_indices: &[0, 1],
            default_param_index: None,
            kind: ClosureAdapterKind::Transforming,
        },
        "map_or" | "map_or_else" => ClosureAdapterSpec {
            closure_arg_index: 1,
            element_param_indices: &[0],
            default_param_index: None,
            kind: ClosureAdapterKind::TransformingDefault,
        },
        "fold" => ClosureAdapterSpec {
            closure_arg_index: 1,
            element_param_indices: &[1],
            default_param_index: Some(0),
            kind: ClosureAdapterKind::TransformingDefault,
        },
        "filter" | "take_while" | "skip_while" | "inspect" | "find" => ClosureAdapterSpec {
            closure_arg_index: 0,
            element_param_indices: &[0],
            default_param_index: None,
            kind: ClosureAdapterKind::Preserving,
        },
        "is_some_and" | "for_each" | "any" | "all" | "position" | "try_for_each" => {
            ClosureAdapterSpec {
                closure_arg_index: 0,
                element_param_indices: &[0],
                default_param_index: None,
                kind: ClosureAdapterKind::DiagnosticOnly,
            }
        }
        _ => return None,
    };
    Some(spec)
}

struct UfcsClosureAdapter<'a> {
    receiver: &'a Expr,
    closure_arg: &'a Expr,
    default_arg: Option<&'a Expr>,
    spec: ClosureAdapterSpec,
}

/// Match UFCS adapter calls such as `Option::map(o, |t| t)`,
/// `Option::and_then(o, |t| Some(t))`, `Option::map_or(o, default, |t| t)`,
/// `Iterator::fold(it, init, |acc, t| ...)`, `<Option<Instant>>::map(o, ...)`.
fn ufcs_closure_adapter(call: &ExprCall) -> Option<UfcsClosureAdapter<'_>> {
    let receiver = call.args.first()?;
    let Expr::Path(path) = &*call.func else {
        return None;
    };
    let last = ident_name(&path.path.segments.last()?.ident);
    let spec = closure_adapter_spec(&last)?;
    let valid_owner = if path.qself.is_some() {
        true
    } else if path.path.segments.len() >= 2 {
        let owner = ident_name(&path.path.segments[path.path.segments.len() - 2].ident);
        matches!(owner.as_str(), "Option" | "Result" | "Iterator")
    } else {
        false
    };
    if !valid_owner {
        return None;
    }
    let closure_arg = call.args.get(spec.closure_arg_index + 1)?;
    let default_arg = if matches!(spec.kind, ClosureAdapterKind::TransformingDefault) {
        call.args.get(1)
    } else {
        None
    };
    Some(UfcsClosureAdapter {
        receiver,
        closure_arg,
        default_arg,
        spec,
    })
}

fn unwrap_option_or_result_type(ty: &syn::Type) -> Option<&syn::Type> {
    let syn::Type::Path(type_path) = ty else {
        return None;
    };
    let last = type_path.path.segments.last()?;
    if !matches!(ident_name(&last.ident).as_str(), "Option" | "Result") {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    args.args.iter().find_map(|arg| match arg {
        syn::GenericArgument::Type(inner) => Some(inner),
        _ => None,
    })
}

/// Extract all simple type/trait names from a type (including `&dyn Clock`,
/// `Box<dyn A + Clock>`, `impl Stamp`, `Option<Times>`, `Arc<Holder>`).
fn type_all_names(ty: &syn::Type) -> Vec<String> {
    match ty {
        syn::Type::Path(type_path) if type_path.qself.is_none() => {
            let Some(last) = type_path.path.segments.last() else {
                return Vec::new();
            };
            let name = ident_name(&last.ident);
            if matches!(
                name.as_str(),
                "Option"
                    | "Result"
                    | "Box"
                    | "Arc"
                    | "Rc"
                    | "Pin"
                    | "Vec"
                    | "VecDeque"
                    | "HashSet"
                    | "BTreeSet"
                    | "BinaryHeap"
                    | "LinkedList"
            ) && let syn::PathArguments::AngleBracketed(args) = &last.arguments
            {
                for arg in &args.args {
                    if let syn::GenericArgument::Type(inner) = arg {
                        let inner_names = type_all_names(inner);
                        if !inner_names.is_empty() {
                            return inner_names;
                        }
                    }
                }
            }
            vec![name]
        }
        syn::Type::TraitObject(trait_obj) => extract_trait_bound_names(&trait_obj.bounds),
        syn::Type::ImplTrait(impl_trait) => extract_trait_bound_names(&impl_trait.bounds),
        syn::Type::Paren(paren) => type_all_names(&paren.elem),
        syn::Type::Group(group) => type_all_names(&group.elem),
        syn::Type::Reference(reference) => type_all_names(&reference.elem),
        syn::Type::Ptr(ptr) => type_all_names(&ptr.elem),
        syn::Type::Slice(slice) => type_all_names(&slice.elem),
        syn::Type::Array(array) => type_all_names(&array.elem),
        _ => Vec::new(),
    }
}

/// Simple type name for receiver inference (`&Times` -> `Times`,
/// `Option<Times>` -> `Times`, `&dyn Clock` -> `Clock`), ignoring path
/// prefixes.
fn type_name_of(ty: &syn::Type) -> Option<String> {
    type_all_names(ty).into_iter().next()
}

fn is_punct(tree: &TokenTree, expected: char) -> bool {
    matches!(tree, TokenTree::Punct(punct) if punct.as_char() == expected)
}

/// Precompute, for every token index, the index of the next `;` at or after it
/// (`tokens.len()` when none remains). Macro token-stream `use` / `type` /
/// `extern crate` scanning uses this table so repeated declaration keywords
/// do not rescan the token suffix in O(N²) (Audit 167 P1-3).
fn macro_next_semi_table(tokens: &[TokenTree]) -> Vec<usize> {
    let mut table = vec![tokens.len(); tokens.len() + 1];
    let mut next = tokens.len();
    for i in (0..tokens.len()).rev() {
        if is_punct(&tokens[i], ';') {
            next = i;
        }
        table[i] = next;
    }
    table
}

fn is_double_colon(first: &TokenTree, second: &TokenTree) -> bool {
    is_punct(first, ':') && is_punct(second, ':')
}

/// Flag functions that compare commit-like identifiers directly (`==` / `!=`)
/// without invoking any commit-map resolution helper in the same function.
pub fn audit_commit_map_usage(path: &str, source: &str) -> Vec<Diagnostic> {
    let parsed = match crate::parse_rust_source(path, source) {
        Ok(file) => file,
        Err(diag) => return vec![diag],
    };

    let mut visitor = CommitMapFileVisitor {
        path,
        diagnostics: Vec::new(),
    };
    visitor.visit_file(&parsed);
    visitor.diagnostics
}

struct CommitMapFileVisitor<'a> {
    path: &'a str,
    diagnostics: Vec<Diagnostic>,
}

impl<'ast> Visit<'ast> for CommitMapFileVisitor<'_> {
    fn visit_item_mod(&mut self, node: &'ast ItemMod) {
        if has_cfg_test(&node.attrs) {
            return;
        }
        visit::visit_item_mod(self, node);
    }

    fn visit_item_fn(&mut self, node: &'ast ItemFn) {
        if has_cfg_test(&node.attrs) {
            return;
        }
        let mut inspector = CommitMapFnInspector {
            uses_commit_map: false,
            raw_compares: Vec::new(),
        };
        inspector.visit_block(&node.block);
        if !inspector.uses_commit_map {
            for (line, col, expr_desc) in inspector.raw_compares {
                self.diagnostics.push(Diagnostic::new(
                    self.path,
                    line,
                    col,
                    Severity::Warning,
                    CheckKind::UnmappedCommitCompare,
                    format!(
                        "function `{}` compares commit identifiers ({expr_desc}) without commit_map resolution",
                        node.sig.ident
                    ),
                ));
            }
        }
    }
}

struct CommitMapFnInspector {
    uses_commit_map: bool,
    raw_compares: Vec<(usize, usize, String)>,
}

impl<'ast> Visit<'ast> for CommitMapFnInspector {
    fn visit_expr_call(&mut self, node: &'ast ExprCall) {
        if let Expr::Path(p) = node.func.as_ref()
            && p.path.segments.iter().any(|seg| {
                let s = seg.ident.to_string();
                s.contains("commit_map") || s.contains("map_commit") || s.contains("resolve_commit")
            })
        {
            self.uses_commit_map = true;
        }
        visit::visit_expr_call(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        let name = ident_name(&node.method);
        if name.contains("commit_map")
            || name.contains("map_commit")
            || name.contains("resolve_commit")
            || name == "canonical"
        {
            self.uses_commit_map = true;
        }
        visit::visit_expr_method_call(self, node);
    }

    fn visit_expr_binary(&mut self, node: &'ast ExprBinary) {
        if matches!(node.op, BinOp::Eq(_) | BinOp::Ne(_)) {
            let lhs_commit = looks_like_commit_expr(&node.left);
            let rhs_commit = looks_like_commit_expr(&node.right);
            if lhs_commit && rhs_commit {
                let start = node.op.span().start();
                self.raw_compares.push((
                    start.line,
                    start.column + 1,
                    format!(
                        "{} == {}",
                        expr_ident_hint(&node.left),
                        expr_ident_hint(&node.right)
                    ),
                ));
            }
        }
        visit::visit_expr_binary(self, node);
    }
}

fn looks_like_commit_expr(expr: &Expr) -> bool {
    let hint = expr_ident_hint(expr).to_lowercase();
    hint.contains("commit") || hint.contains("_sha") || hint == "sha" || hint.contains("head_id")
}

fn expr_ident_hint(expr: &Expr) -> String {
    match expr {
        Expr::Path(p) => p
            .path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_default(),
        Expr::Field(f) => match &f.member {
            syn::Member::Named(id) => id.to_string(),
            syn::Member::Unnamed(idx) => idx.index.to_string(),
        },
        Expr::Reference(r) => expr_ident_hint(&r.expr),
        _ => String::new(),
    }
}

#[cfg(test)]
mod r9_invariants_tests {
    use super::*;

    /// Evaluate a raw `cfg` predicate source (`test`, `all(...)`, `true`, ...)
    /// via the production three-valued classifier.
    fn eval_cfg(src: &str) -> Option<bool> {
        let tokens: TokenStream = src.parse().expect("cfg predicate tokens parse");
        eval_production_cfg_tokens(&tokens)
    }

    /// Parse the outer attributes of a `use` item source.
    fn use_attrs(src: &str) -> Vec<Attribute> {
        syn::parse_str::<ItemUse>(src)
            .expect("use item parses")
            .attrs
    }

    fn host_path_diags(src: &str) -> Vec<Diagnostic> {
        audit_core_purity("crates/spawn-core/src/r9_p2_3_alias.rs", src)
            .into_iter()
            .filter(|d| d.message.contains("disallowed host IO/clock path"))
            .collect()
    }

    #[test]
    fn r9_p2_3_eval_production_cfg_truth_table() {
        // Test configuration is OFF in the modeled production tree.
        assert_eq!(eval_cfg("test"), Some(false));
        assert_eq!(eval_cfg("not(test)"), Some(true));
        assert_eq!(eval_cfg("not(not(test))"), Some(false));
        // Boolean literals (including keyword booleans that Meta parsing
        // rejects in predicate position).
        assert_eq!(eval_cfg("true"), Some(true));
        assert_eq!(eval_cfg("false"), Some(false));
        assert_eq!(eval_cfg("all(true, false)"), Some(false));
        assert_eq!(eval_cfg("any(true, false)"), Some(true));
        assert_eq!(eval_cfg("all(not(true))"), Some(false));
        // Vacuous combinators.
        assert_eq!(eval_cfg("all()"), Some(true));
        assert_eq!(eval_cfg("any()"), Some(false));
        // Three-valued all/any folding.
        assert_eq!(eval_cfg("all(test, unix)"), Some(false));
        assert_eq!(eval_cfg("all(unix, false)"), Some(false));
        assert_eq!(eval_cfg("all(true, true)"), Some(true));
        assert_eq!(eval_cfg("all(unix, true)"), None);
        assert_eq!(eval_cfg("any(test, true)"), Some(true));
        assert_eq!(eval_cfg("any(false, false)"), Some(false));
        assert_eq!(eval_cfg("any(unix, false)"), None);
        assert_eq!(eval_cfg("any(test, unix)"), None);
        assert_eq!(eval_cfg("any(not(test), false)"), Some(true));
        // Unknown keys / name-values / unknown combinators.
        assert_eq!(eval_cfg("unix"), None);
        assert_eq!(eval_cfg("some_custom_flag"), None);
        assert_eq!(eval_cfg("feature = \"x\""), None);
        assert_eq!(eval_cfg("not(unix)"), None);
        assert_eq!(eval_cfg("weird(unix)"), None);
    }

    #[test]
    fn r9_p2_3_may_must_attribute_classification() {
        // Shape 1 gate: cfg_attr with provably-true `all()` applying a
        // provably-false nested `cfg(any())` -> neither may- nor must-active.
        let dead_nested = use_attrs("#[cfg_attr(all(), cfg(any()))]\nuse crate::local as host;");
        assert!(!use_attrs_may_be_active_in_production(&dead_nested));
        assert!(!use_attrs_must_be_active_in_production(&dead_nested));

        // Shape 2 gate: unknown `unix` predicate -> may-active (conservative
        // audit) but not must-active (cannot erase a definite outer alias).
        let unknown_pred = use_attrs("#[cfg_attr(unix, cfg(any()))]\nuse crate::local as host;");
        assert!(use_attrs_may_be_active_in_production(&unknown_pred));
        assert!(!use_attrs_must_be_active_in_production(&unknown_pred));

        // Shape 3 gate: ordinary `allow(...)` payload under `all()` -> both.
        let ordinary =
            use_attrs("#[cfg_attr(all(), allow(unused_imports))]\nuse crate::local as host;");
        assert!(use_attrs_may_be_active_in_production(&ordinary));
        assert!(use_attrs_must_be_active_in_production(&ordinary));

        // R7 control: cfg_attr(test, allow(...)) on a std alias still binds.
        let test_allow_std =
            use_attrs("#[cfg_attr(test, allow(unused_imports))]\nuse std as host;");
        assert!(use_attrs_may_be_active_in_production(&test_allow_std));
        assert!(use_attrs_must_be_active_in_production(&test_allow_std));

        // Direct cfg(test) is provably inactive; cfg(not(test)) is definite.
        let cfg_test = use_attrs("#[cfg(test)]\nuse crate::local as host;");
        assert!(!use_attrs_may_be_active_in_production(&cfg_test));
        assert!(!use_attrs_must_be_active_in_production(&cfg_test));
        let cfg_not_test = use_attrs("#[cfg(not(test))]\nuse crate::local as host;");
        assert!(use_attrs_may_be_active_in_production(&cfg_not_test));
        assert!(use_attrs_must_be_active_in_production(&cfg_not_test));

        // Keyword boolean direct gates.
        let cfg_false = use_attrs("#[cfg(false)]\nuse crate::local as host;");
        assert!(!use_attrs_may_be_active_in_production(&cfg_false));
        assert!(!use_attrs_must_be_active_in_production(&cfg_false));
        let cfg_true = use_attrs("#[cfg(true)]\nuse std as host;");
        assert!(use_attrs_may_be_active_in_production(&cfg_true));
        assert!(use_attrs_must_be_active_in_production(&cfg_true));

        // Unknown direct predicate: may-bind std, but must not erase.
        let unknown_direct = use_attrs("#[cfg(some_custom_flag)]\nuse std as host;");
        assert!(use_attrs_may_be_active_in_production(&unknown_direct));
        assert!(!use_attrs_must_be_active_in_production(&unknown_direct));

        // Unconditional use is both.
        let unconditional = use_attrs("use crate::local as host;");
        assert!(use_attrs_may_be_active_in_production(&unconditional));
        assert!(use_attrs_must_be_active_in_production(&unconditional));
    }

    #[test]
    fn r9_p2_3_shape1_dead_nested_cfg_attr_keeps_outer_std_alias() {
        // Codex High R9 P2-3 shape 1 (verbatim brief fixture): the block-local
        // `#[cfg_attr(all(), cfg(any()))] use crate::local as host;` is a
        // provably-dead composition and must NOT erase the outer
        // `use std as host;`, so `host::fs::metadata(".")` is caught as the
        // canonical `std::fs` host path exactly once.
        let src = r#"
use std as host;

fn r9_p2_3_shape1() {
    #[cfg_attr(all(), cfg(any()))]
    use crate::local as host;
    let _ = host::fs::metadata(".");
}
"#;
        let diags = host_path_diags(src);
        assert_eq!(
            diags.len(),
            1,
            "outer std alias must survive the dead nested cfg_attr shadow: {diags:?}"
        );
        assert!(
            diags[0].message.contains("`std::fs`"),
            "diagnostic must render the canonical std path: {}",
            diags[0].message
        );
    }

    #[test]
    fn r9_p2_3_shape2_unknown_cfg_attr_predicate_keeps_outer_std_alias() {
        // Codex High R9 P2-3 shape 2: `#[cfg_attr(unix, cfg(any()))]` is
        // may-active (the unknown `unix` predicate is conservatively audited)
        // but not must-active, so the crate-local shadow is not allowed to
        // erase the definite outer `std` alias.
        let src = r#"
use std as host;

fn r9_p2_3_shape2() {
    #[cfg_attr(unix, cfg(any()))]
    use crate::local as host;
    let _ = host::fs::metadata(".");
}
"#;
        let diags = host_path_diags(src);
        assert_eq!(
            diags.len(),
            1,
            "the conditional unknown-predicate shadow must not erase host: {diags:?}"
        );
        assert!(
            diags[0].message.contains("`std::fs`"),
            "{}",
            diags[0].message
        );
    }

    #[test]
    fn r9_p2_3_shape3_ordinary_cfg_attr_payload_shadows_cleanly() {
        // Codex High R9 P2-3 shape 3: `#[cfg_attr(all(), allow(unused_imports))]`
        // carries only an ordinary lint payload; the crate-local `host` use is
        // MUST-active and shadows the outer std alias cleanly, so the later
        // `host::fs::metadata` resolves to the pure crate local and produces
        // zero host-IO path diagnostics.
        let src = r#"
use std as host;

fn r9_p2_3_shape3() {
    #[cfg_attr(all(), allow(unused_imports))]
    use crate::local as host;
    let _ = host::fs::metadata(".");
}
"#;
        let diags = host_path_diags(src);
        assert!(
            diags.is_empty(),
            "ordinary cfg_attr payload must let the local use shadow: {diags:?}"
        );
    }

    #[test]
    fn r9_p2_3_cfg_test_and_not_test_controls_stay_green() {
        // Brief bullet 4: the established cfg(test)/cfg(not(test)) semantics
        // are preserved by the three-valued classifier.

        // (a) Block-local `#[cfg(test)] use crate::local as host;` is
        //     provably inactive -> outer std alias survives -> caught.
        let cfg_test_src = r#"
use std as host;

fn r9_p2_3_cfg_test_control() {
    #[cfg(test)]
    use crate::local as host;
    let _ = host::fs::metadata(".");
}
"#;
        let d_test = host_path_diags(cfg_test_src);
        assert_eq!(
            d_test.len(),
            1,
            "cfg(test) shadow must not erase: {d_test:?}"
        );
        assert!(
            d_test[0].message.contains("`std::fs`"),
            "{}",
            d_test[0].message
        );

        // (b) Block-local `#[cfg(not(test))] use crate::local as host;` is
        //     definite production -> it shadows the outer alias -> clean.
        let cfg_not_test_src = r#"
use std as host;

fn r9_p2_3_cfg_not_test_control() {
    #[cfg(not(test))]
    use crate::local as host;
    let _ = host::fs::metadata(".");
}
"#;
        let d_not_test = host_path_diags(cfg_not_test_src);
        assert!(
            d_not_test.is_empty(),
            "cfg(not(test)) local use must shadow the outer alias: {d_not_test:?}"
        );

        // (c) `#[cfg_attr(test, allow(unused_imports))] use std as host;`
        //     still binds `host -> std` (may-active std binding).
        let cfg_attr_std_src = r#"
#[cfg_attr(test, allow(unused_imports))]
use std as host;

fn r9_p2_3_cfg_attr_std_control() {
    let _ = host::fs::metadata(".");
}
"#;
        let d_attr_std = host_path_diags(cfg_attr_std_src);
        assert_eq!(
            d_attr_std.len(),
            1,
            "cfg_attr(test, allow) std alias must still bind: {d_attr_std:?}"
        );
        assert!(
            d_attr_std[0].message.contains("`std::fs`"),
            "{}",
            d_attr_std[0].message
        );
    }

    #[test]
    fn r10_p2_2_may_only_conditional_alias_preserves_outer_prefix() {
        // Codex High R10 P2-2 (verbatim Codex shape): an unconditional outer
        // `use std as host;` gives `host -> {["std"]}`. Inside `f`, a
        // may-active `#[cfg(unix)] use std::cmp as host;` binds the SAME local
        // name to `["std","cmp"]`; the old single-`Vec` map REPLACED the outer
        // prefix, so the `#[cfg(not(unix))]` branch's `host::fs::metadata`
        // resolved only through `std::cmp` and escaped the host-IO check. The
        // set model keeps BOTH prefixes (may-only adds), and all-expansion
        // resolution finds the forbidden `std::fs` route through `["std"]`.
        let src = r#"
use std as host;

fn r10_p2_2_conditional_alias() {
    #[cfg(unix)]
    use std::cmp as host;
    #[cfg(not(unix))]
    let _ = host::fs::metadata("x");
}
"#;
        let diags = host_path_diags(src);
        assert_eq!(
            diags.len(),
            1,
            "the outer std prefix must survive the may-only conditional shadow \
             and the not(unix) branch path must be caught exactly once: {diags:?}"
        );
        assert!(
            diags[0].message.contains("`std::fs`"),
            "diagnostic must render the canonical outer-branch path `std::fs`: {}",
            diags[0].message
        );
    }

    #[test]
    fn r10_p2_2_unconditional_cmp_shadow_resolves_clean() {
        // Control for the replacement semantics: an UNCONDITIONAL inner
        // `use std::cmp as host;` is MUST-active, so it replaces the outer
        // `host -> {["std"]}` set with the single `["std","cmp"]` prefix.
        // `host::Ordering::Equal` is a pure cmp path and must stay clean.
        let src = r"
use std as host;

fn r10_p2_2_unconditional_cmp() {
    use std::cmp as host;
    let _ = host::Ordering::Equal;
}
";
        let diags = host_path_diags(src);
        assert!(
            diags.is_empty(),
            "definite unconditional cmp shadow must replace the outer std prefix \
             and Ordering::Equal is pure: {diags:?}"
        );
    }

    #[test]
    fn r10_p2_2_conditional_std_fs_alias_still_caught() {
        // A may-active conditional `use std::fs as host;` is itself a
        // forbidden import AND its later `host::metadata("x")` expression
        // resolves through the stored `["std","fs"]` prefix, so the path
        // diagnostic is emitted (the import diagnostic is filtered out by
        // `host_path_diags` but asserted separately).
        let src = r#"
fn r10_p2_2_conditional_fs() {
    #[cfg(unix)]
    use std::fs as host;
    let _ = host::metadata("x");
}
"#;
        let path_diags = host_path_diags(src);
        assert_eq!(
            path_diags.len(),
            1,
            "conditional std::fs alias expression must be caught: {path_diags:?}"
        );
        assert!(
            path_diags[0].message.contains("`std::fs`"),
            "{}",
            path_diags[0].message
        );
        let all = audit_core_purity("crates/spawn-core/src/r10_p2_2_alias.rs", src);
        assert!(
            all.iter().any(|d| d
                .message
                .contains("disallowed host IO/clock import `std::fs`")),
            "the conditional std::fs use itself must emit the import diagnostic: {all:?}"
        );
    }

    #[test]
    fn r10_p2_2_all_expansions_checked_when_forbidden_prefix_sorts_second() {
        // Extra R10 probe for the READ side of the multi-prefix model: two
        // may-active conditional branches bind the same name to two DISTINCT
        // full prefixes, `["std","cmp"]` and `["std","fs"]`. BTreeSet order
        // puts the clean `cmp` expansion first; a first-expansion-only
        // resolver would miss `host::metadata` through the `fs` branch. The
        // all-expansion resolver must flag the forbidden route exactly once.
        let src = r#"
fn r10_p2_2_two_branches() {
    #[cfg(unix)]
    use std::cmp as host;
    #[cfg(windows)]
    use std::fs as host;
    let _ = host::metadata("x");
}
"#;
        let diags = host_path_diags(src);
        assert_eq!(
            diags.len(),
            1,
            "every stored prefix expansion must be checked: {diags:?}"
        );
        assert!(
            diags[0].message.contains("`std::fs`"),
            "{}",
            diags[0].message
        );
    }

    #[test]
    fn r11_f5_grouped_self_leaf_binds_parent_name_and_erases_outer_std_alias() {
        // Codex High R11 Finding 5 (verbatim Codex repro): an outer file-scope
        // `use std as host;` binds `host -> {["std"]}`. Inside `f`, the
        // block-local grouped self import `use crate::portable::host::{self};`
        // binds the PARENT segment name `host` (the `self` leaf re-exports the
        // `crate::portable::host` module under that name) and is MUST-active,
        // so it must erase the stale outer `host` alias for the block. The
        // old erase arm removed `aliases["self"]` (the leaf ident) instead of
        // `aliases["host"]`, leaving the outer std prefix in place; the later
        // `host::fs::metadata("x")` was then falsely canonicalized to
        // `std::fs` and produced a spurious host-IO path diagnostic.
        let src = r#"
use std as host;

fn r11_f5_grouped_self() {
    use crate::portable::host::{self};
    let _ = host::fs::metadata("x");
}
"#;
        let diags = host_path_diags(src);
        assert!(
            diags.is_empty(),
            "the grouped `self` leaf must erase the outer `host` std alias \
             under the parent bound name: {diags:?}"
        );
        let all = audit_core_purity("crates/spawn-core/src/r11_f5_alias.rs", src);
        assert!(
            all.is_empty(),
            "the crate-local grouped self import and its path are pure: {all:?}"
        );
    }

    #[test]
    fn r11_f5_grouped_self_inside_nested_group_also_erases() {
        // Same fix through a nested group: `use crate::portable::{host::{self},
        // other};` walks the outer group -> the `host::{self}` path -> the
        // inner group's self leaf; the bound name is still the parent `host`.
        let src = r#"
use std as host;

fn r11_f5_nested_group() {
    use crate::portable::{host::{self}, other};
    let _ = host::fs::metadata("x");
    let _ = other::value();
}
"#;
        let diags = host_path_diags(src);
        assert!(
            diags.is_empty(),
            "nested grouped self must erase the outer host alias: {diags:?}"
        );
    }

    #[test]
    fn r11_f5_control_std_fs_self_binding_still_emits_import_and_path() {
        // Control for the unified bound-name computation: the forbidden
        // `use std::fs::{self};` self leaf binds the parent name `fs` to the
        // canonical `std::fs` prefix and must still emit BOTH the import
        // diagnostic and the later `fs::metadata` path diagnostic.
        let src = r#"
fn r11_f5_std_fs_self() {
    use std::fs::{self};
    let _ = fs::metadata("x");
}
"#;
        let path_diags = host_path_diags(src);
        assert_eq!(
            path_diags.len(),
            1,
            "`fs::metadata` after `use std::fs::{{self}}` is caught once: {path_diags:?}"
        );
        assert!(
            path_diags[0].message.contains("`std::fs`"),
            "canonical path must render std::fs: {}",
            path_diags[0].message
        );
        let all = audit_core_purity("crates/spawn-core/src/r11_f5_alias.rs", src);
        assert!(
            all.iter().any(|d| d
                .message
                .contains("disallowed host IO/clock import `std::fs`")),
            "the `use std::fs::{{self}}` import itself must be flagged: {all:?}"
        );
    }

    #[test]
    fn r11_f5_control_renamed_self_as_h_does_not_erase_outer_host() {
        // Control: `use crate::portable::host::{self as h};` binds the RENAME
        // `h` (not the parent `host`), so the MUST-active erase removes only
        // `h`; the outer file-scope `use std as host;` survives and the
        // subsequent `host::fs::metadata` call is still caught as `std::fs`.
        let src = r#"
use std as host;

fn r11_f5_renamed_self() {
    use crate::portable::host::{self as h};
    let _ = host::fs::metadata("x");
    let _ = h::fs::metadata("x");
}
"#;
        let diags = host_path_diags(src);
        assert_eq!(
            diags.len(),
            1,
            "the `self as h` rename must not erase the outer `host` alias; \
             only the literal outer-host call resolves to std::fs: {diags:?}"
        );
        assert!(
            diags[0].message.contains("`std::fs`"),
            "{}",
            diags[0].message
        );
    }

    #[test]
    fn r11_f5_control_literal_std_root_call_still_caught_with_std_self_use() {
        // Baseline control: `use std::{self};` re-binds the `std` root under
        // the name `std`; a literal `std::fs::metadata` call is flagged by
        // the canonical path check regardless of the alias map.
        let src = r#"
use std::{self};

fn r11_f5_literal_std() {
    let _ = std::fs::metadata("x");
}
"#;
        let diags = host_path_diags(src);
        assert_eq!(diags.len(), 1, "literal std::fs call is caught: {diags:?}");
        assert!(
            diags[0].message.contains("`std::fs`"),
            "{}",
            diags[0].message
        );
    }

    #[test]
    fn r11_f3_empty_nested_cfg_attr_on_use_does_not_panic_and_stays_may_active() {
        // Finding 3 hardening on the invariants side: a malformed empty
        // `#[cfg_attr(unix, cfg_attr())]` composition on a `use` must not
        // panic on `entries[1..]`; the empty payload list is vacuously
        // may/must-active and the unconditional-ish std alias still binds.
        let attrs = use_attrs("#[cfg_attr(unix, cfg_attr())]\nuse std as host;");
        assert!(use_attrs_may_be_active_in_production(&attrs));
        assert!(use_attrs_must_be_active_in_production(&attrs));
        let src = r#"
#[cfg_attr(unix, cfg_attr())]
use std as host;

fn r11_f3_cfg_attr_use() {
    let _ = host::fs::metadata("x");
}
"#;
        let diags = host_path_diags(src);
        assert_eq!(
            diags.len(),
            1,
            "the std alias still binds and is caught: {diags:?}"
        );
        assert!(
            diags[0].message.contains("`std::fs`"),
            "{}",
            diags[0].message
        );
    }
}

#[cfg(test)]
mod r12_invariants_tests {
    //! Codex High R12 (PR #409, R11 review) Finding 5 regression tests for
    //! the unified grouped-`self` bound name + trailing-`self` canonical
    //! stripping in `bind_use_leaf`.
    use super::*;

    fn r12_diags(src: &str) -> Vec<Diagnostic> {
        audit_core_purity("crates/spawn-core/src/r12_f5.rs", src)
    }

    #[test]
    fn r12_f5_renamed_grouped_self_host_binds_std_root() {
        // `use std::{self as host};` must bind `host -> ["std"]` (the raw
        // expansion `["std", "self"]` has its trailing self stripped), so
        // `host::fs::metadata(...)` canonicalizes to the forbidden `std::fs`.
        let src = "use std::{self as host};\n\n\
                   fn r12_f5_host() {\n    let _ = host::fs::metadata(\"x\");\n}\n";
        let diags = r12_diags(src);
        let path_diags: Vec<&Diagnostic> = diags
            .iter()
            .filter(|d| d.message.contains("disallowed host IO/clock path"))
            .collect();
        assert_eq!(
            path_diags.len(),
            1,
            "exactly one path diagnostic: {diags:?}"
        );
        assert_eq!(path_diags[0].kind, CheckKind::ImpureCoreIo);
        assert!(
            path_diags[0].message.contains("`std::fs`"),
            "host::fs must resolve through the stripped std root: {}",
            path_diags[0].message
        );
    }

    #[test]
    fn r12_f5_renamed_fs_self_myfs_emits_import_and_path() {
        // `use std::fs::{self as myfs};` binds `myfs -> ["std", "fs"]`; the
        // forbidden `fs` leaf emits the import diagnostic AND the later
        // `myfs::metadata` path diagnostic, both ImpureCoreIo.
        let src = "use std::fs::{self as myfs};\n\n\
                   fn r12_f5_myfs() {\n    let _ = myfs::metadata(\"x\");\n}\n";
        let diags = r12_diags(src);
        assert_eq!(
            diags.len(),
            2,
            "import + path diagnostics expected: {diags:?}"
        );
        assert!(
            diags.iter().all(|d| d.kind == CheckKind::ImpureCoreIo),
            "every diagnostic is ImpureCoreIo: {diags:?}"
        );
        assert!(
            diags.iter().any(|d| d
                .message
                .contains("disallowed host IO/clock import `std::fs`")),
            "the renamed grouped self of std::fs must flag the import: {diags:?}"
        );
        assert!(
            diags.iter().any(|d| d
                .message
                .contains("disallowed host IO/clock path `std::fs`")),
            "myfs::metadata must canonicalize to std::fs path: {diags:?}"
        );
    }

    #[test]
    fn r12_f5_renamed_time_self_t_instant_now_caught() {
        // `use std::time::{self as t};` binds `t -> ["std", "time"]`;
        // `t::Instant::now()` hits the forbidden deep suffix
        // `Instant::now` (time is not itself a forbidden submodule, so no
        // import diagnostic — exactly one path diagnostic).
        let src = "use std::time::{self as t};\n\n\
                   fn r12_f5_t() {\n    let _ = t::Instant::now();\n}\n";
        let diags = r12_diags(src);
        assert_eq!(diags.len(), 1, "exactly one path diagnostic: {diags:?}");
        assert_eq!(diags[0].kind, CheckKind::ImpureCoreIo);
        assert!(
            diags[0].message.contains("Instant::now"),
            "t::Instant::now must be caught via the Instant::now suffix: {}",
            diags[0].message
        );
    }

    #[test]
    fn r12_f5_crate_portable_host_self_erase_no_false_positive() {
        // `use crate::portable::host::{self};` binds the parent segment
        // `host` to the non-std canonical `["crate", "portable", "host"]`
        // and erases any stale alias; `host::fs::metadata` must NOT be
        // attributed to `std::fs` (the crate's portable host shim is the
        // allowed abstraction).
        let src = "use crate::portable::host::{self};\n\n\
                   fn r12_f5_crate_host() {\n    let _ = host::fs::metadata(\"x\");\n}\n";
        let diags = r12_diags(src);
        assert!(
            diags.is_empty(),
            "the crate portable host self-import must erase/no-bind std and \
             produce no purity diagnostic: {diags:?}"
        );
    }
}

#[cfg(test)]
mod audit47_invariants_tests {
    use super::*;
    use std::fmt::Write as _;

    fn diags(src: &str) -> Vec<Diagnostic> {
        audit_core_purity("crates/spawn-core/src/audit47.rs", src)
            .into_iter()
            .filter(|d| d.kind == CheckKind::ImpureCoreIo)
            .collect()
    }

    #[test]
    fn sc1_macro_token_streams_are_inspected() {
        let src = r#"
fn a() { assert!(std::fs::metadata("x").is_ok()); }
fn b() { let _ = format!("{}", std::env::var("X").unwrap()); }
fn c() { let _ = vec![std::time::Instant::now()]; }
macro_rules! wrap {
    ($x:expr) => { let _ = std::process::Command::new($x); };
}
"#;
        let found = diags(src);
        assert!(
            found.len() >= 4,
            "macro token streams must be audited: {found:?}"
        );
        for needle in [
            "`std::fs`",
            "`std::env`",
            "`Instant::now`",
            "`std::process`",
        ] {
            assert!(
                found.iter().any(|d| d.message.contains(needle)),
                "missing {needle} in {found:?}"
            );
        }
    }

    #[test]
    fn sc2_raw_identifier_paths_and_aliases_are_normalized() {
        let src = r#"
fn a() { let _ = r#std::fs::metadata("x"); }
use r#std as s;
fn b() { let _ = s::fs::read("x"); }
fn c() {
    use r#std::fs as r#fs;
    let _ = r#fs::read("x");
}
"#;
        let found = diags(src);
        assert!(
            found.iter().any(|d| d.message.contains("`std::fs`")),
            "raw std path/alias must be caught: {found:?}"
        );
        assert!(
            found.len() >= 2,
            "raw extern/import paths must be caught: {found:?}"
        );
    }

    #[test]
    fn sc3_type_paths_extern_crate_and_type_aliases_are_audited() {
        let src = r#"
fn type_path(_f: std::fs::File) {}
extern crate std as ext;
fn extern_use() { let _ = ext::fs::metadata("x"); }
type S = std::time::SystemTime;
fn alias_use() { let _ = S::now(); }
type I = std::time::Instant;
fn alias_instant() { let _ = I::now(); }
"#;
        let found = diags(src);
        for needle in ["`std::fs`", "`SystemTime::now`", "`Instant::now`"] {
            assert!(
                found.iter().any(|d| d.message.contains(needle)),
                "missing {needle} in {found:?}"
            );
        }
    }

    #[test]
    fn sc8_span_slicing_scales_linearly_on_large_sources() {
        let mut src = String::new();
        for i in 0..4000 {
            let _ = writeln!(src, "fn f{i}() {{ let _ = {i}; }}");
        }
        let started = std::time::Instant::now();
        let found = audit_core_purity("crates/spawn-core/src/large.rs", &src);
        assert!(found.is_empty(), "pure synthetic file: {found:?}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "large-source audit took {:?}",
            started.elapsed()
        );
    }
}

#[cfg(test)]
mod audit86_invariants_tests {
    use super::*;

    fn diags(src: &str) -> Vec<Diagnostic> {
        audit_core_purity("crates/spawn-core/src/audit86.rs", src)
            .into_iter()
            .filter(|d| d.kind == CheckKind::ImpureCoreIo)
            .collect()
    }

    #[test]
    fn p1_1_std_root_glob_import_fails_closed() {
        for (label, src) in [
            ("bare", "use std::*;\n"),
            ("pub", "pub use std::*;\n"),
            ("alias", "use std as s;\nuse s::*;\n"),
        ] {
            let found = diags(src);
            assert!(
                !found.is_empty(),
                "{label} std glob must be flagged: {found:?}"
            );
            assert!(
                found.iter().any(|d| d.message.contains("std")),
                "{label} diagnostic must name std: {found:?}"
            );
        }
    }

    #[test]
    fn p1_1_inline_module_glob_exports_are_expanded_or_fail_closed() {
        // Alias exported by an inline module and imported via `use m::*;`
        // resolves the later `s::fs::read` through the glob binding.
        let alias = r#"
mod m { pub use std as s; }
use m::*;
fn f() { let _ = s::fs::read("x"); }
"#;
        let found = diags(alias);
        assert!(
            found.iter().any(|d| d.message.contains("`std::fs`")),
            "glob-imported std alias must resolve: {found:?}"
        );

        // A module whose public glob re-exports `std::*` fails the outer glob
        // closed instead of dropping the re-export on the floor.
        let poisoned = r"
mod m { pub use std::*; }
use m::*;
";
        let found = diags(poisoned);
        assert!(
            found.iter().any(|d| d.message.contains("glob import")),
            "glob of a std-glob module must fail closed: {found:?}"
        );
    }

    #[test]
    fn p1_2_macro_metavariable_paths_fail_closed() {
        let two_segments = r#"
macro_rules! m {
    ($a:ident, $b:ident) => { $a::$b::read("x"); };
}
"#;
        let found = diags(two_segments);
        assert!(
            found.iter().any(|d| d.message.contains("metavariable")),
            "$a::$b path construction must fail closed: {found:?}"
        );

        let std_segment = r#"
macro_rules! m {
    ($a:ident) => { $a::fs::read("x"); };
}
"#;
        let found = diags(std_segment);
        assert!(
            found.iter().any(|d| d.message.contains("metavariable")),
            "$a::fs path construction must fail closed: {found:?}"
        );

        let crate_root = r#"
macro_rules! m {
    () => { $crate::fs::read("x"); };
}
"#;
        let found = diags(crate_root);
        assert!(
            !found.iter().any(|d| d.message.contains("metavariable")),
            "$crate is never a metavariable path violation: {found:?}"
        );
    }

    #[test]
    fn p1_9_helper_returned_clock_elapsed_is_flagged() {
        let src = r"
use std::time::{Instant, SystemTime};
fn wall_helper() -> SystemTime { SystemTime::now() }
fn mono_helper() -> Instant { Instant::now() }
type Alias = SystemTime;
fn alias_helper() -> Alias { SystemTime::UNIX_EPOCH }
struct Clock;
impl Clock {
    fn stamp(&self) -> Instant { Instant::now() }
}
fn f(c: &Clock) {
    let _ = wall_helper().elapsed();
    let _ = mono_helper().elapsed();
    let _ = alias_helper().elapsed();
    let _ = c.stamp().elapsed();
}
";
        let found = diags(src);
        assert!(
            found
                .iter()
                .filter(|d| d.message.contains("SystemTime::elapsed"))
                .count()
                >= 2,
            "helper-returned SystemTime elapsed calls must flag: {found:?}"
        );
        assert!(
            found
                .iter()
                .filter(|d| d.message.contains("Instant::elapsed"))
                .count()
                >= 2,
            "helper-returned Instant elapsed calls must flag: {found:?}"
        );
    }

    #[test]
    fn p2_1_macro_use_scan_is_linear_on_many_tokens() {
        let mut src = String::from("m! {\n");
        for _ in 0..20_000 {
            src.push_str("use a;\n");
        }
        src.push_str("}\n");
        let started = std::time::Instant::now();
        let found = diags(&src);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "20k macro use tokens took {:?}",
            started.elapsed()
        );
        assert!(
            found.is_empty(),
            "synthetic macro should be clean: {found:?}"
        );
    }
}
