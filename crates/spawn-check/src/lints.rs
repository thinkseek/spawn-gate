//! Cargo manifest and Rust crate-level lint policy audits.
//!
//! Enforces workspace lint inheritance (`[lints] workspace = true`) for new
//! crates, blocks weakening `[lints]` overrides, rejects `build =` /
//! `proc-macro = true`, and flags crate/module-level `#![allow(...)]`
//! smuggling or missing `#![forbid(unsafe_code)]`.
//!
//! The manifest audit parses real TOML ([`toml::Value`]) so dotted keys
//! (`package.build = "..."`, `lib.proc-macro = true`,
//! `lints.clippy.all = "allow"`) and inline tables
//! (`package = { build = "..." }`) are inspected with the same structural
//! rules as `[section]` headers. The Rust attribute audit walks file-level
//! inner attributes and every inline `mod` recursively, parses payloads with
//! `syn::Meta`, and recurses into `#[cfg_attr(cond, ...)]` payloads.

use syn::spanned::Spanned;
use syn::{Attribute, Item, Meta, Token};
use toml::Value as TomlValue;

use crate::{CheckKind, Diagnostic, Severity};

/// Parse a comma-separated attribute payload (`Meta` list). syn 3 no longer
/// implements `Parse` for `Punctuated` directly, so the terminated list is
/// parsed through a small wrapper.
pub(crate) fn parse_meta_entries(
    tokens: &proc_macro2::TokenStream,
) -> Result<Vec<Meta>, syn::Error> {
    struct MetaEntries(Vec<Meta>);

    impl syn::parse::Parse for MetaEntries {
        fn parse(input: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
            let mut entries = Vec::new();
            while !input.is_empty() {
                entries.push(input.parse::<Meta>()?);
                if input.peek(Token![,]) {
                    input.parse::<Token![,]>()?;
                }
            }
            Ok(MetaEntries(entries))
        }
    }

    syn::parse2::<MetaEntries>(tokens.clone()).map(|entries| entries.0)
}

/// Audit a `Cargo.toml` manifest for lint inheritance and build-time hooks.
pub fn audit_cargo_manifest(path: &str, toml_source: &str, is_new_crate: bool) -> Vec<Diagnostic> {
    let root = match toml::from_str::<TomlValue>(toml_source) {
        Ok(value) => value,
        Err(err) => {
            let (line, column) = err.span().map_or((1, 0), |range| {
                byte_offset_to_line_col(toml_source, range.start)
            });
            return vec![Diagnostic::new(
                path,
                line,
                column + 1,
                Severity::Error,
                CheckKind::ParseError,
                format!("failed to parse Cargo.toml: {err}"),
            )];
        }
    };

    let mut diagnostics = Vec::new();
    let Some(table) = root.as_table() else {
        diagnostics.push(Diagnostic::new(
            path,
            1,
            1,
            Severity::Error,
            CheckKind::ParseError,
            "Cargo.toml root must be a TOML table",
        ));
        return diagnostics;
    };

    let has_package = table.contains_key("package");
    check_package_build(table, path, &mut diagnostics);
    check_lib_proc_macro(table, path, &mut diagnostics);
    let (saw_lints_section, saw_workspace_lints_true) =
        check_lints_table(table, path, &mut diagnostics);
    if !manifest_is_workspace_root(path) {
        check_workspace_lints(table, path, &mut diagnostics);
    }

    if is_new_crate && has_package && (!saw_lints_section || !saw_workspace_lints_true) {
        diagnostics.push(Diagnostic::new(
            path,
            1,
            1,
            Severity::Error,
            CheckKind::MissingWorkspaceLints,
            "new crate Cargo.toml must inherit `[lints] workspace = true`",
        ));
    }

    diagnostics
}

/// TOML table map type used by the parsed manifest root.
type TomlTable = toml::map::Map<String, TomlValue>;

/// Flag `package.build = "script.rs"` or `package.build = true` in any TOML
/// spelling (section key, dotted key, or inline table). `build = false`
/// disables build-script discovery and executes nothing, so it is not flagged
/// (Codex High R4 P1-2/P2-3).
fn check_package_build(table: &TomlTable, path: &str, diagnostics: &mut Vec<Diagnostic>) {
    let Some(package) = table.get("package").and_then(TomlValue::as_table) else {
        return;
    };
    if let Some(script) = package.get("build").and_then(TomlValue::as_str) {
        diagnostics.push(Diagnostic::new(
            path,
            1,
            1,
            Severity::Error,
            CheckKind::BuildTimeConfig,
            format!("Cargo.toml defines a `package.build = \"{script}\"` build script key"),
        ));
        return;
    }
    if package.get("build").and_then(TomlValue::as_bool) == Some(true) {
        diagnostics.push(Diagnostic::new(
            path,
            1,
            1,
            Severity::Error,
            CheckKind::BuildTimeConfig,
            "Cargo.toml defines `package.build = true`".to_owned(),
        ));
    }
}

/// Flag `[lib] proc-macro = true` in section, dotted, or inline spelling.
///
/// Cargo's manifest key is the hyphenated `proc-macro`, but the legacy
/// underscore spelling `proc_macro` is accepted by some tooling and must be
/// caught by the structural audit as well (Codex High R2 P2-3).
fn check_lib_proc_macro(table: &TomlTable, path: &str, diagnostics: &mut Vec<Diagnostic>) {
    let Some(lib) = table.get("lib").and_then(TomlValue::as_table) else {
        return;
    };
    for key in ["proc-macro", "proc_macro"] {
        if lib.get(key).and_then(TomlValue::as_bool) == Some(true) {
            diagnostics.push(Diagnostic::new(
                path,
                1,
                1,
                Severity::Error,
                CheckKind::BuildTimeConfig,
                format!("Cargo.toml defines a `[lib] {key} = true` library target"),
            ));
        }
    }
    // Codex Audit 86 P1-6: Cargo also authorizes build-time proc-macro
    // execution through `[lib] crate-type = ["proc-macro"]` (and the legacy
    // underscore spelling `proc_macro`). Inspect both hyphenated and
    // underscore key spellings, in section/dotted/inline TOML forms.
    for key in ["crate-type", "crate_type"] {
        let Some(types) = lib.get(key).and_then(TomlValue::as_array) else {
            continue;
        };
        if types
            .iter()
            .filter_map(TomlValue::as_str)
            .any(|crate_type| crate_type == "proc-macro" || crate_type == "proc_macro")
        {
            diagnostics.push(Diagnostic::new(
                path,
                1,
                1,
                Severity::Error,
                CheckKind::BuildTimeConfig,
                format!("Cargo.toml defines a `[lib] {key}` entry for a proc-macro library target"),
            ));
        }
    }
}

/// Inspect the `[lints]` table: only `workspace = true` is permitted.
/// Returns `(saw_lints_section, saw_workspace_true)`.
fn check_lints_table(
    table: &TomlTable,
    path: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> (bool, bool) {
    let Some(lints) = table.get("lints") else {
        return (false, false);
    };
    let mut saw_workspace_true = false;
    match lints {
        TomlValue::Table(lints_table) => {
            for (key, value) in lints_table {
                if key == "workspace" {
                    if value.as_bool() == Some(true) {
                        saw_workspace_true = true;
                    } else {
                        diagnostics.push(Diagnostic::new(
                            path,
                            1,
                            1,
                            Severity::Error,
                            CheckKind::LintOverride,
                            "`[lints] workspace` must be `true`",
                        ));
                    }
                } else {
                    diagnostics.push(Diagnostic::new(
                        path,
                        1,
                        1,
                        Severity::Error,
                        CheckKind::LintOverride,
                        format!(
                            "disallowed `[lints]` key `{key}` (only `workspace = true` allowed)"
                        ),
                    ));
                }
            }
        }
        _ => {
            diagnostics.push(Diagnostic::new(
                path,
                1,
                1,
                Severity::Error,
                CheckKind::LintOverride,
                "`lints` must be a TOML table containing only `workspace = true`",
            ));
        }
    }
    (true, saw_workspace_true)
}

/// Whether `path` names the repository-root `Cargo.toml` (a top-level
/// relative `Cargo.toml`, or an absolute manifest with no ancestor
/// `Cargo.toml` above its directory). The root workspace legitimately owns
/// `[workspace.lints]`; nested candidate manifests must not define it (SC-15).
fn manifest_is_workspace_root(path: &str) -> bool {
    let candidate = std::path::Path::new(path);
    if candidate.file_name().and_then(|name| name.to_str()) != Some("Cargo.toml") {
        return false;
    }
    if !candidate.is_absolute() {
        let components: Vec<std::ffi::OsString> = candidate
            .components()
            .filter_map(|component| match component {
                std::path::Component::CurDir => None,
                other => Some(other.as_os_str().to_owned()),
            })
            .collect();
        if components.len() == 1 {
            return true;
        }
    }
    let absolute = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(candidate),
            Err(_) => return false,
        }
    };
    let Some(parent) = absolute.parent() else {
        return false;
    };
    let mut ancestor = parent.parent();
    while let Some(dir) = ancestor {
        if dir.join("Cargo.toml").is_file() {
            return false;
        }
        ancestor = dir.parent();
    }
    true
}

/// Reject a candidate manifest defining `[workspace.lints]` (or the dotted
/// `workspace.lints.clippy.all = ...` spelling); workspace policy belongs in
/// the root Cargo.toml.
fn check_workspace_lints(table: &TomlTable, path: &str, diagnostics: &mut Vec<Diagnostic>) {
    let Some(workspace) = table.get("workspace").and_then(TomlValue::as_table) else {
        return;
    };
    if workspace.contains_key("lints") {
        diagnostics.push(Diagnostic::new(
            path,
            1,
            1,
            Severity::Error,
            CheckKind::LintOverride,
            "candidate manifest defines `[workspace.lints]`; workspace lint policy belongs in the root Cargo.toml",
        ));
    }
}

/// Map a byte offset in `source` to a 1-based line and 0-based column.
fn byte_offset_to_line_col(source: &str, offset: usize) -> (usize, usize) {
    let offset = offset.min(source.len());
    let mut line = 1usize;
    let mut line_start = 0usize;
    for (idx, ch) in source.char_indices() {
        if idx >= offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            line_start = idx + 1;
        }
    }
    let column = source[line_start..offset].chars().count();
    (line, column)
}

/// Which file role an `audit-lints` invocation is checking.
///
/// Crate roots (`src/lib.rs`, `src/main.rs`, ...) must carry an unconditional
/// top-level `#![forbid(unsafe_code)]`; ordinary submodule files are only
/// audited for disallowed relaxations and must not be failed for lacking the
/// crate-root marker (Codex High R2 P2-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LintAuditMode {
    /// A crate root: enforce `#![forbid(unsafe_code)]` plus the relaxation policy.
    Root,
    /// A non-root module file: enforce the relaxation policy only.
    Submodule,
}

/// Audit crate-level `#![...]` attributes on a Rust source file.
///
/// `is_crate_root` selects [`LintAuditMode::Root`] when true and
/// [`LintAuditMode::Submodule`] otherwise.
pub fn audit_crate_lint_attrs(path: &str, source: &str, is_crate_root: bool) -> Vec<Diagnostic> {
    let mode = if is_crate_root {
        LintAuditMode::Root
    } else {
        LintAuditMode::Submodule
    };
    audit_crate_lint_attrs_mode(path, source, mode, &[])
}

/// Audit a Rust source file in an explicit [`LintAuditMode`].
pub fn audit_rust_lints(path: &str, source: &str, mode: LintAuditMode) -> Vec<Diagnostic> {
    audit_crate_lint_attrs_mode(path, source, mode, &[])
}

/// Audit crate/module-level lint attributes with an explicit exemption list for
/// inner `#![allow(...)]` lint names (e.g., `clippy::too_many_lines`).
pub fn audit_crate_lint_attrs_allowing(
    path: &str,
    source: &str,
    is_crate_root: bool,
    allowed_inner_allows: &[&str],
) -> Vec<Diagnostic> {
    let mode = if is_crate_root {
        LintAuditMode::Root
    } else {
        LintAuditMode::Submodule
    };
    audit_crate_lint_attrs_mode(path, source, mode, allowed_inner_allows)
}

fn audit_crate_lint_attrs_mode(
    path: &str,
    source: &str,
    mode: LintAuditMode,
    allowed_inner_allows: &[&str],
) -> Vec<Diagnostic> {
    let parsed = match crate::parse_rust_source(path, source) {
        Ok(file) => file,
        Err(diag) => return vec![diag],
    };

    let mut visitor = LintAttrInspector {
        path,
        allowed: allowed_inner_allows,
        diagnostics: Vec::new(),
    };
    // The `#![forbid(unsafe_code)]` marker counts ONLY when it is an
    // unconditional inner attribute directly on the crate-root file
    // (`syn::File.attrs`). A forbid inside an inline `mod`, inside a nested
    // module, or wrapped in `#[cfg_attr(...)]` must never satisfy the root
    // policy (Codex High R2 P2-2).
    let has_root_forbid_unsafe =
        mode == LintAuditMode::Root && root_has_unconditional_forbid_unsafe(&parsed.attrs);
    // File-level inner attributes (`#![...]`) are `syn::File.attrs`. The
    // relaxation walk recurses into `cfg_attr` payloads and every inline mod.
    visitor.inspect_attrs(&parsed.attrs);
    // Inline `mod m { ... }` blocks: syn merges the module's inner
    // `#![...]` attributes into `ItemMod.attrs` (with `AttrStyle::Inner`), and
    // recursion covers arbitrarily nested modules.
    visitor.inspect_items(&parsed.items);

    if mode == LintAuditMode::Root && !has_root_forbid_unsafe {
        visitor.diagnostics.push(Diagnostic::new(
            path,
            1,
            1,
            Severity::Error,
            CheckKind::MissingForbidUnsafe,
            "crate root must declare an unconditional top-level `#![forbid(unsafe_code)]`",
        ));
    }

    visitor.diagnostics
}

/// Match an unconditional top-level crate-root `#![forbid(unsafe_code)]`.
///
/// The attribute must be an inner (`#![...]`) attribute on the file root, its
/// directive path must be the UNQUALIFIED identifier `forbid` (exactly one
/// segment with no leading colon — so `tool::forbid(unsafe_code)` and
/// `::forbid(unsafe_code)` are different directives and never count), and its
/// payload must be the single unqualified lint path `unsafe_code`
/// (`Path::is_ident` rejects `::unsafe_code` and `crate::unsafe_code`). A
/// `#![cfg_attr(cond, forbid(unsafe_code))]` root attribute has directive path
/// `cfg_attr` and is therefore not counted; a
/// `#![forbid(dead_code, reason = "unsafe_code")]` payload has more than one
/// meta entry and is not counted either (Codex High R3 P2-5).
fn root_has_unconditional_forbid_unsafe(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if !matches!(attr.style, syn::AttrStyle::Inner(_)) {
            return false;
        }
        let Meta::List(list) = &attr.meta else {
            return false;
        };
        if !path_is_named(&list.path, "forbid") {
            return false;
        }
        let Ok(metas) = parse_meta_entries(&list.tokens) else {
            return false;
        };
        metas.len() == 1
            && matches!(&metas[0], Meta::Path(path) if path_is_named(path, "unsafe_code"))
    })
}

/// Whether `path` is an unqualified single-segment identifier named `name`,
/// ignoring a raw-identifier prefix (`r#forbid` matches `forbid`).
fn path_is_named(path: &syn::Path, name: &str) -> bool {
    path.leading_colon.is_none()
        && path.segments.len() == 1
        && path.segments.iter().next().is_some_and(|segment| {
            let raw = segment.ident.to_string();
            raw.strip_prefix("r#").unwrap_or(&raw) == name
        })
}

struct LintAttrInspector<'a> {
    path: &'a str,
    allowed: &'a [&'a str],
    diagnostics: Vec<Diagnostic>,
}

impl LintAttrInspector<'_> {
    fn inspect_items(&mut self, items: &[Item]) {
        for item in items {
            if let Item::Mod(module) = item {
                self.inspect_attrs(&module.attrs);
                if let Some((_, content)) = &module.content {
                    self.inspect_items(content);
                }
            }
        }
    }

    fn inspect_attrs(&mut self, attrs: &[Attribute]) {
        for attr in attrs {
            self.inspect_meta(&attr.meta);
        }
    }

    /// Inspect one parsed attribute payload. `#[cfg_attr(cond, <attrs>...)]`
    /// payloads are parsed as a punctuated `Meta` list and recursed into, so
    /// lint suppressions hidden behind a configuration predicate are audited.
    fn inspect_meta(&mut self, meta: &Meta) {
        let Meta::List(list) = meta else {
            return;
        };
        let directive = list
            .path
            .segments
            .last()
            .map(|segment| {
                let raw = segment.ident.to_string();
                raw.strip_prefix("r#").unwrap_or(&raw).to_string()
            })
            .unwrap_or_default();
        match directive.as_str() {
            "forbid" | "deny" | "allow" | "expect" => self.inspect_lint_list(&directive, list),
            "cfg_attr" => {
                let Ok(metas) = parse_meta_entries(&list.tokens) else {
                    return;
                };
                for inner in &metas {
                    self.inspect_meta(inner);
                }
            }
            _ => {}
        }
    }

    /// Inspect the comma-separated payload of a lint directive for
    /// disallowed `allow`/`expect` relaxations. The unconditional root
    /// `forbid(unsafe_code)` marker is matched separately by
    /// [`root_has_unconditional_forbid_unsafe`] so nested or conditional
    /// forbids never satisfy the crate-root policy.
    fn inspect_lint_list(&mut self, directive: &str, list: &syn::MetaList) {
        let Ok(metas) = parse_meta_entries(&list.tokens) else {
            return;
        };
        for meta in &metas {
            let Meta::Path(path) = meta else {
                // `reason = "..."` and other name-value/list payloads are not
                // lint paths.
                continue;
            };
            let segments: Vec<String> = path
                .segments
                .iter()
                .map(|segment| {
                    let raw = segment.ident.to_string();
                    raw.strip_prefix("r#").unwrap_or(&raw).to_string()
                })
                .collect();
            let lint_name = segments.join("::");
            if directive == "allow" || directive == "expect" {
                let normalized = lint_name.replace(' ', "");
                let exempted = self
                    .allowed
                    .iter()
                    .any(|item| item.replace(' ', "") == normalized);
                if !exempted {
                    let start = path.span().start();
                    self.diagnostics.push(Diagnostic::new(
                        self.path,
                        start.line,
                        start.column + 1,
                        Severity::Error,
                        CheckKind::DisallowedCrateAllow,
                        format!("disallowed crate/module-level `#{directive}({lint_name})`"),
                    ));
                }
            }
        }
    }
}

#[cfg(test)]
mod audit47_lint_tests {
    use super::*;

    #[test]
    fn audit86_p1_6_proc_macro_crate_type_is_rejected() {
        for (key, value) in [
            ("crate-type", "proc-macro"),
            ("crate-type", "proc_macro"),
            ("crate_type", "proc-macro"),
        ] {
            let manifest = format!(
                "[package]\nname = \"x\"\nversion = \"0.1.0\"\n\n[lib]\n{key} = [\"{value}\"]\n"
            );
            let diags = audit_cargo_manifest("crates/x/Cargo.toml", &manifest, false);
            assert!(
                diags
                    .iter()
                    .any(|d| d.kind == CheckKind::BuildTimeConfig
                        && d.message.contains("proc-macro")),
                "{key} = [\"{value}\"] must be rejected: {diags:?}"
            );
        }
        let ordinary = "[package]\nname = \"x\"\nversion = \"0.1.0\"\n\n[lib]\ncrate-type = [\"lib\", \"rlib\"]\n";
        let diags = audit_cargo_manifest("crates/x/Cargo.toml", ordinary, false);
        assert!(
            !diags.iter().any(|d| d.kind == CheckKind::BuildTimeConfig),
            "ordinary crate-type must stay clean: {diags:?}"
        );
    }

    #[test]
    fn sc4_raw_identifier_lint_attributes_are_flagged() {
        let src = "#![forbid(unsafe_code)]\n#![r#allow(dead_code)]\n";
        let diags = audit_crate_lint_attrs("crates/x/src/lib.rs", src, true);
        assert!(
            diags
                .iter()
                .any(|d| d.kind == CheckKind::DisallowedCrateAllow),
            "raw allow attr must be caught: {diags:?}"
        );

        let cfg_attr_src =
            "#![forbid(unsafe_code)]\n#[r#cfg_attr(all(), r#allow(dead_code))]\nmod m {}\n";
        let diags = audit_crate_lint_attrs("crates/x/src/lib.rs", cfg_attr_src, true);
        assert!(
            diags
                .iter()
                .any(|d| d.kind == CheckKind::DisallowedCrateAllow),
            "raw cfg_attr allow payload must be caught: {diags:?}"
        );
    }
}
