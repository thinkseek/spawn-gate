//! CLI entrypoint for `spawn-check` (`#385`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode, Output, Stdio};
use std::time::{Duration, Instant};

use syn::spanned::Spanned;
use syn::visit::{self, Visit};

use spawn_check::invariants::{
    audit_core_purity_ratcheted_with_context, extract_file_root_std_bindings_checked,
};
use spawn_check::{
    CheckKind, Diagnostic, ExplicitPathRole, LintAuditMode, MoveCheckReport, RawDiffRecord,
    Severity, TreeModeEntry, audit_cargo_manifest, audit_crate_lint_attrs, audit_rust_lints,
    audit_rust_tests, audit_rust_tests_in_ranges, check_explicit_path_endpoint, expr_attrs,
    extract_cargo_target_roots, ident_name, is_regular_diff_mode, item_attrs, meta_path_last_is,
    module_fs_name, normalize_ident, parse_ls_tree_modes, parse_meta_entries, parse_raw_diff_z,
    parse_rust_include_fragment, parse2_guarded, path_is_named, stmt_attrs, tree_mode_map,
    verify_pure_move_with_tree_modes,
};

// Codex High R6 P1-1/P2-1: the trust-boundary git resolver moved out of the
// CLI root into its own module so the env-boundary allowlist names exactly
// the file that performs the raw inherited-PATH trust scan.
mod trusted_git;

const USAGE_TEXT: &str = "Usage:\n  spawn-check audit-tests [--touched <s-e,s-e>] <file.rs>...\n  spawn-check audit-lints [--mode root|submodule] [--allow-submodule] <file.rs>...\n  spawn-check audit-core <spawn-core-src-dir>...\n  spawn-check audit-manifests <Cargo.toml>...\n  spawn-check move-check [-C <repo>] [--allow <path>]... <base> <head> <source>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("audit-tests") => cmd_audit_tests(&args[1..]),
        Some("audit-lints") => cmd_audit_lints(&args[1..]),
        Some("audit-core") => cmd_audit_core(&args[1..]),
        Some("audit-manifests") => cmd_audit_manifests(&args[1..]),
        Some("move-check") => cmd_move_check(&args[1..]),
        // R4 P2-8: informational flags print to stdout and succeed.
        Some("--help" | "-h") => {
            println!("{USAGE_TEXT}");
            ExitCode::SUCCESS
        }
        Some("--version" | "-V") => {
            println!("spawn-check {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        // R4 P2-8: a missing subcommand or an unknown command is a usage
        // error: diagnostic + usage on stderr and exit code 2 (never success).
        None => {
            eprintln!("spawn-check: missing subcommand");
            eprintln!("{USAGE_TEXT}");
            ExitCode::from(2)
        }
        Some(other) => {
            eprintln!("spawn-check: unknown subcommand `{other}`");
            eprintln!("{USAGE_TEXT}");
            ExitCode::from(2)
        }
    }
}

fn parse_ranges(spec: &str) -> Result<Vec<(usize, usize)>, String> {
    let parts: Vec<&str> = spec.split([',', ' ']).filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return Err("--touched range list must not be empty".to_string());
    }
    let mut ranges = Vec::new();
    for part in parts {
        let Some((s_raw, e_raw)) = part.split_once('-') else {
            return Err(format!("invalid range `{part}`, expected <start>-<end>"));
        };
        let start = s_raw
            .parse::<usize>()
            .map_err(|_| format!("invalid start line `{s_raw}`"))?;
        let end = e_raw
            .parse::<usize>()
            .map_err(|_| format!("invalid end line `{e_raw}`"))?;
        if start > end {
            return Err(format!(
                "invalid range `{part}`: start line {start} is greater than end line {end}"
            ));
        }
        ranges.push((start, end));
    }
    Ok(ranges)
}

/// Escape control bytes (C0/DEL/C1, including ESC/ANSI sequences) in paths
/// before writing them to the terminal (SC-11).
fn escape_control_bytes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_control() {
            let _ = write!(out, "\\u{{{:x}}}", ch as u32);
        } else {
            out.push(ch);
        }
    }
    out
}

/// Maximum source/manifest size accepted by the direct CLI audit commands.
/// Reads are bounded so a huge or unusual input cannot exhaust memory (SC-14).
const MAX_AUDIT_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Read a regular file for auditing: reject symlinks and FIFOs/special files
/// via `symlink_metadata` BEFORE opening (so a FIFO can never block), enforce
/// a byte cap, and read at most limit+1 bytes through the opened handle.
fn read_regular_file_bounded(path: &str) -> Result<String, String> {
    let shown = escape_control_bytes(path);
    let meta = fs::symlink_metadata(path).map_err(|err| format!("cannot read {shown}: {err}"))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "refusing symlink `{shown}`: audit inputs must be regular files"
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!(
            "refusing non-regular file `{shown}`: audit inputs must be regular files"
        ));
    }
    if meta.len() > MAX_AUDIT_FILE_BYTES {
        return Err(format!(
            "refusing `{shown}`: file size {} exceeds limit {} bytes",
            meta.len(),
            MAX_AUDIT_FILE_BYTES
        ));
    }
    let file = fs::File::open(path).map_err(|err| format!("cannot read {shown}: {err}"))?;
    let opened_meta = file
        .metadata()
        .map_err(|err| format!("cannot read {shown}: {err}"))?;
    if !opened_meta.is_file() {
        return Err(format!(
            "refusing non-regular file `{shown}` after open: audit inputs must be regular files"
        ));
    }
    let mut bytes = Vec::new();
    let mut handle = file.take(MAX_AUDIT_FILE_BYTES + 1);
    handle
        .read_to_end(&mut bytes)
        .map_err(|err| format!("cannot read {shown}: {err}"))?;
    if bytes.len() as u64 > MAX_AUDIT_FILE_BYTES {
        return Err(format!(
            "refusing `{shown}`: file exceeds limit {MAX_AUDIT_FILE_BYTES} bytes"
        ));
    }
    String::from_utf8(bytes).map_err(|err| format!("cannot read {shown}: {err}"))
}

fn print_diagnostics(diags: &[Diagnostic]) -> bool {
    let mut has_error = false;
    for diag in diags {
        eprintln!(
            "{}:{}:{}: {:?}: {}",
            escape_control_bytes(&diag.path),
            diag.line,
            diag.column,
            diag.kind,
            diag.message
        );
        if diag.severity == Severity::Error {
            has_error = true;
        }
    }
    has_error
}

fn cmd_audit_tests(args: &[String]) -> ExitCode {
    let mut touched: Option<Vec<(usize, usize)>> = None;
    let mut files = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        if args[idx] == "--touched" {
            let Some(spec) = args.get(idx + 1) else {
                eprintln!("--touched requires <start-end,start-end>");
                return ExitCode::from(2);
            };
            match parse_ranges(spec) {
                Ok(parsed) => touched = Some(parsed),
                Err(msg) => {
                    eprintln!("spawn-check audit-tests: {msg}");
                    return ExitCode::from(2);
                }
            }
            idx += 2;
        } else {
            files.push(&args[idx]);
            idx += 1;
        }
    }
    if files.is_empty() {
        eprintln!("missing <file.rs>...");
        return ExitCode::from(2);
    }

    let mut failed = false;
    for path in files {
        let src = match read_regular_file_bounded(path) {
            Ok(src) => src,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(2);
            }
        };
        let diags = match touched.as_deref() {
            Some(ranges) => audit_rust_tests_in_ranges(path, &src, ranges),
            None => audit_rust_tests(path, &src),
        };
        if print_diagnostics(&diags) {
            failed = true;
        }
    }
    if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn cmd_audit_lints(args: &[String]) -> ExitCode {
    let mut mode: Option<LintAuditMode> = None;
    let mut files = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = &args[idx];
        if arg == "--mode" {
            let Some(value) = args.get(idx + 1) else {
                eprintln!("audit-lints: --mode requires `root` or `submodule`");
                return ExitCode::from(2);
            };
            mode = Some(match value.as_str() {
                "root" => LintAuditMode::Root,
                "submodule" => LintAuditMode::Submodule,
                other => {
                    eprintln!("audit-lints: invalid --mode `{other}` (expected root|submodule)");
                    return ExitCode::from(2);
                }
            });
            idx += 2;
        } else if let Some(value) = arg.strip_prefix("--mode=") {
            mode = Some(match value {
                "root" => LintAuditMode::Root,
                "submodule" => LintAuditMode::Submodule,
                other => {
                    eprintln!("audit-lints: invalid --mode `{other}` (expected root|submodule)");
                    return ExitCode::from(2);
                }
            });
            idx += 1;
        } else if arg == "--allow-submodule" {
            // Convenience alias: every listed file is a non-root module.
            mode = Some(LintAuditMode::Submodule);
            idx += 1;
        } else {
            files.push(arg.clone());
            idx += 1;
        }
    }
    if files.is_empty() {
        eprintln!("missing <file.rs>...");
        return ExitCode::from(2);
    }
    let mut failed = false;
    for path in &files {
        let src = match read_regular_file_bounded(path) {
            Ok(src) => src,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(2);
            }
        };
        let diags = if let Some(explicit) = mode {
            audit_rust_lints(path, &src, explicit)
        } else {
            // SC-12 + Audit 86 P1-7 + Audit 101 P1-7: implicit mode resolves
            // the nearest ancestor Cargo.toml WITH a `[package]` table; decoy
            // manifests are skipped, while symlinked/unreadable/unparseable
            // manifests fail closed with exit 2.
            let is_root = match audit_path_is_crate_root_resolved(path) {
                Ok(is_root) => is_root,
                Err(err) => {
                    eprintln!("spawn-check audit-lints: {}", escape_control_bytes(&err));
                    return ExitCode::from(2);
                }
            };
            audit_crate_lint_attrs(path, &src, is_root)
        };
        if print_diagnostics(&diags) {
            failed = true;
        }
    }
    if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

/// Reject `root` when ANY component prefix is a symlink, not only the final
/// component (Codex High R5 P2-4). `fs::symlink_metadata` is used on each
/// accumulated prefix so the symlink itself is never followed. `Prefix`
/// (Windows drive) and `RootDir` are pushed as bases without being stat'd as
/// components; `.` contributes nothing; `..` is pushed and resolved by the
/// kernel during the lstat of the accumulated prefix.
///
/// On macOS the OS roots `/var` and `/tmp` are themselves symlinks to
/// `/private/...`; callers that pass a raw `std::env::temp_dir()` path will
/// therefore be rejected there. The r5 unit test skips itself when the temp
/// root is a symlink; production audit inputs on the Linux gate host have
/// real `/tmp` and `/data01` roots (verified with `readlink -f`).
fn reject_symlinked_ancestor(root: &Path) -> Result<(), String> {
    let mut prefix = PathBuf::new();
    for component in root.components() {
        match component {
            Component::Prefix(prefix_component) => {
                prefix.push(prefix_component.as_os_str());
            }
            Component::RootDir => {
                prefix.push(Component::RootDir.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                prefix.push("..");
            }
            Component::Normal(name) => {
                prefix.push(name);
                let meta = fs::symlink_metadata(&prefix)
                    .map_err(|err| format!("stat path component {}: {err}", prefix.display()))?;
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "symlinked path component `{}` is forbidden in audit-core input; \
                         symlinked ancestors are not followed",
                        prefix.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Collect every `.rs` file under `root` without following symlinks (R4 P2-5,
/// R5 P2-4).
///
/// Unlike the old heuristic this recurses into every directory (including
/// `tests/` and any `tests.rs` file) and fails closed with an error (exit 2)
/// when ANY component prefix of the input root or any directory entry is a
/// symlink or a directory entry cannot be read.
fn collect_rust_files_strict(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    // R5 P2-4: check the whole ancestor chain of the input (the final
    // `symlink_metadata(root)` below only covers the last component).
    reject_symlinked_ancestor(root)?;
    let meta =
        fs::symlink_metadata(root).map_err(|err| format!("stat {}: {err}", root.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "symlink `{}` is forbidden in audit-core input",
            root.display()
        ));
    }
    if meta.is_file() {
        if root.extension().is_some_and(|ext| ext == "rs") {
            out.push(root.to_path_buf());
        }
        return Ok(());
    }
    if !meta.is_dir() {
        return Err(format!(
            "not a regular file or directory: {}",
            root.display()
        ));
    }
    let entries =
        fs::read_dir(root).map_err(|err| format!("read_dir {}: {err}", root.display()))?;
    for entry in entries {
        let entry =
            entry.map_err(|err| format!("read_dir entry under {}: {err}", root.display()))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|err| format!("file_type {}: {err}", path.display()))?;
        if file_type.is_symlink() {
            return Err(format!(
                "symlink `{}` is forbidden in audit-core input",
                path.display()
            ));
        }
        if file_type.is_dir() {
            collect_rust_files_strict(&path, out)?;
        } else if file_type.is_file() && path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Extract an explicit `#[path = "..."]` value from a module's attributes.
fn path_attr_value(attrs: &[syn::Attribute]) -> Option<String> {
    for attr in attrs {
        if !path_is_named(attr.path(), "path") {
            continue;
        }
        if let syn::Meta::NameValue(nv) = &attr.meta
            && let syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(lit),
                ..
            }) = &nv.value
        {
            return Some(lit.value());
        }
    }
    None
}

/// Collect every `path = "..."` value nested inside `#[cfg_attr(..., ...)]`
/// payloads (including nested `cfg_attr` compositions). Audit 86 P1-3: every
/// possible cfg_attr path branch is modeled so a conditionally redirected
/// module cannot hide a production file.
fn cfg_attr_path_values(attrs: &[syn::Attribute]) -> Vec<String> {
    let mut values = Vec::new();
    for attr in attrs {
        if !path_is_named(attr.path(), "cfg_attr") {
            continue;
        }
        if let syn::Meta::List(list) = &attr.meta
            && let Ok(entries) = parse_meta_entries(&list.tokens)
        {
            for meta in entries.iter().skip(1) {
                collect_cfg_attr_paths(meta, &mut values);
            }
        }
    }
    values
}

fn collect_cfg_attr_paths(meta: &syn::Meta, values: &mut Vec<String>) {
    match meta {
        syn::Meta::NameValue(nv) if path_is_named(&nv.path, "path") => {
            if let syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(lit),
                ..
            }) = &nv.value
            {
                values.push(lit.value());
            }
        }
        syn::Meta::List(list) if path_is_named(&list.path, "cfg_attr") => {
            if let Ok(entries) = parse_meta_entries(&list.tokens) {
                for inner in entries.iter().skip(1) {
                    collect_cfg_attr_paths(inner, values);
                }
            }
        }
        _ => {}
    }
}

/// Codex High R5 P2-2: whether a parsed `#[cfg(...)]` PREDICATE requires the
/// test configuration. Only the predicate inside a `cfg` attribute reaches
/// this function; `cfg_attr` is never interpreted as a test gate.
///
/// Contract:
/// - bare `test` path -> `true`;
/// - `not(_)` -> `false` (conservative: `cfg(not(test))` is a PRODUCTION
///   edge, never a test-only one);
/// - `all(list)` -> any arm requires test;
/// - `any(list)` -> non-empty AND every arm requires test;
/// - anything else (name-values, unknown lists) -> `false`.
fn cfg_requires_test(meta: &syn::Meta) -> bool {
    match meta {
        syn::Meta::Path(path) => path_is_named(path, "test"),
        syn::Meta::NameValue(_) => false,
        syn::Meta::List(list) => {
            let name = list
                .path
                .segments
                .last()
                .map(|segment| ident_name(&segment.ident));
            match name.as_deref() {
                Some("all") => parse_meta_entries(&list.tokens)
                    .is_ok_and(|arms| arms.iter().any(cfg_requires_test)),
                Some("any") => parse_meta_entries(&list.tokens)
                    .is_ok_and(|arms| !arms.is_empty() && arms.iter().all(cfg_requires_test)),
                // `not(...)` and unknown combinators are never classified as
                // test-only by the conservative audit walker.
                _ => false,
            }
        }
    }
}

/// Whether ANY `#[cfg(...)]` attribute on `attrs` carries a predicate that
/// requires test. Attributes whose outer path is not `cfg` (including
/// `cfg_attr`) are ignored (R5 P2-2). In syn 3 `attr.meta` for
/// `#[cfg(P)]` is the outer `cfg(...)` list whose tokens are `P`; unwrap one
/// layer before evaluating the predicate.
fn cfg_attrs_require_test(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if !path_is_named(attr.path(), "cfg") {
            return false;
        }
        match &attr.meta {
            syn::Meta::List(outer) if meta_path_last_is(&outer.path, "cfg") => {
                match parse2_guarded::<syn::Meta>(outer.tokens.clone()) {
                    Ok(predicate) => cfg_requires_test(&predicate),
                    Err(_) => false,
                }
            }
            other => cfg_requires_test(other),
        }
    })
}

/// True for a file-level inner `#![cfg(test)]` attribute (R5 P2-2 syn-Meta
/// semantics; compound predicates such as `#![cfg(all(test, unix))]` also
/// count, while `#![cfg(not(test))]` does not).
fn file_has_inner_cfg_test(file: &syn::File) -> bool {
    file.attrs.iter().any(|attr| {
        matches!(attr.style, syn::AttrStyle::Inner(_))
            && cfg_attrs_require_test(std::slice::from_ref(attr))
    })
}

/// Lexically normalize a path to an absolute `PathBuf` without filesystem IO.
/// Relative paths are anchored at the process CWD. `.` components are dropped
/// and `..` pops the accumulated prefix. The strict collector has already
/// rejected symlinked ancestors of audited roots, so lexical keys are stable
/// identities for collected files and their resolved candidates (R5 P2-3).
fn audit_abs_path(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for component in abs.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// Absolute, forward-slash-normalized identity key for an audit path. Both
/// `audit-core crates/spawn-core/src` and
/// `audit-core /abs/.../crates/spawn-core/src` therefore key the same file
/// identically (R5 P2-3).
fn audit_abs_key(path: &Path) -> String {
    audit_abs_path(path).to_string_lossy().replace('\\', "/")
}

/// Whether a path relative to the audited source directory is a production
/// Cargo target root whose child modules live in its parent directory:
/// `lib.rs`, `main.rs`, `bin/<name>.rs`, or `bin/<tool>/main.rs`.
// The gate's module contract is lowercase `.rs` only (mirrors
// `move_check::has_rs_extension`); `Foo.RS` must not be treated as Rust.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
fn audit_is_src_target_root(rel_slash: &str) -> bool {
    if matches!(rel_slash, "lib.rs" | "main.rs") {
        return true;
    }
    let components: Vec<&str> = rel_slash.split('/').collect();
    matches!(components.as_slice(), ["bin", name] if name.ends_with(".rs") && !name.starts_with('.'))
        || matches!(components.as_slice(), ["bin", _tool, "main.rs"])
}

/// Whether a CLI-supplied source path denotes a Cargo target root (SC-12):
/// bare `lib.rs` / `main.rs`, a file directly under any `src/` directory
/// matching [`audit_is_src_target_root`] (`src/lib.rs`, `src/main.rs`,
/// `src/bin/<tool>.rs`, `src/bin/<tool>/main.rs`, including
/// `crates/<crate>/src/...` and `./`-prefixed relative spellings).
fn audit_path_is_crate_root(path: &str) -> bool {
    let normalized = path.replace('\\', "/");
    let mut trimmed = normalized.as_str();
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }
    if matches!(trimmed, "lib.rs" | "main.rs") {
        return true;
    }
    let components: Vec<&str> = trimmed.split('/').collect();
    let Some(src_index) = components.iter().rposition(|component| *component == "src") else {
        return false;
    };
    let rel_slash = components[src_index + 1..].join("/");
    audit_is_src_target_root(&rel_slash)
}

/// Resolve whether `path` is a Cargo crate root using the nearest ancestor
/// `Cargo.toml` containing a `[package]` table and its `[lib].path` /
/// `[[bin]].path` declarations (Audit 86 P1-7; Audit 101 P1-7).
///
/// Decoy ancestor manifests without `[package]` (empty files, `[workspace]`
/// manifests) are skipped by continuing up the ancestor chain. Symlinked
/// manifests and manifest read/parse failures fail closed with `Err` so the
/// CLI exits 2 instead of silently falling back to the path heuristic. Only
/// when NO ancestor manifest with `[package]` exists does the heuristic apply.
#[allow(clippy::too_many_lines)]
fn audit_path_is_crate_root_resolved(path: &str) -> Result<bool, String> {
    let abs = audit_abs_path(Path::new(path));
    let Some(start_dir) = abs.parent() else {
        return Ok(audit_path_is_crate_root(path));
    };
    // Audit 116 P1-5: a `Cargo.toml` lying inside the audited file's `src/`
    // tree is a nested fake manifest (e.g. `pkg/src/Cargo.toml` attempting to
    // redirect `[lib].path` away from `src/lib.rs`); never accept it as the
    // crate manifest.
    let src_root: Option<PathBuf> = {
        let mut prefix = PathBuf::new();
        let mut last_src = None;
        for component in abs.components() {
            prefix.push(component.as_os_str());
            if matches!(component, Component::Normal(name) if name == "src") {
                last_src = Some(prefix.clone());
            }
        }
        last_src
    };
    let mut cursor = Some(start_dir);
    let mut manifest: Option<(PathBuf, toml::map::Map<String, toml::Value>)> = None;
    while let Some(dir) = cursor {
        if src_root.as_ref().is_some_and(|root| dir.starts_with(root)) {
            cursor = dir.parent();
            continue;
        }
        let manifest_path = dir.join("Cargo.toml");
        match fs::symlink_metadata(&manifest_path) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(format!(
                    "cannot stat manifest `{}`: {err}",
                    manifest_path.display()
                ));
            }
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "refusing symlink `{}`: audit manifests must be regular files",
                        manifest_path.display()
                    ));
                }
                if !meta.file_type().is_file() {
                    return Err(format!(
                        "refusing non-regular manifest `{}`",
                        manifest_path.display()
                    ));
                }
                let toml_source = fs::read_to_string(&manifest_path).map_err(|err| {
                    format!("cannot read manifest `{}`: {err}", manifest_path.display())
                })?;
                let value = toml::from_str::<toml::Value>(&toml_source).map_err(|err| {
                    format!("cannot parse manifest `{}`: {err}", manifest_path.display())
                })?;
                let Some(table) = value.as_table() else {
                    return Err(format!(
                        "manifest `{}` root must be a TOML table",
                        manifest_path.display()
                    ));
                };
                if table
                    .get("package")
                    .and_then(toml::Value::as_table)
                    .is_some()
                {
                    manifest = Some((dir.to_path_buf(), table.clone()));
                    break;
                }
                // Decoy manifest without `[package]` (empty / `[workspace]`):
                // keep walking ancestors.
            }
        }
        cursor = dir.parent();
    }
    let Some((manifest_dir, table)) = manifest else {
        return Ok(audit_path_is_crate_root(path));
    };
    let key = audit_abs_key(&abs);
    let manifest_abs = audit_abs_path(&manifest_dir);
    let mut explicit_roots: BTreeSet<String> = BTreeSet::new();
    let mut has_explicit_lib_path = false;
    // Audit 116 P1-5: every explicit `[lib].path` / `[[bin]].path` must
    // resolve within the package root; an escaping/absolute path fails closed.
    let resolve_explicit_root = |rel: &str| -> Result<String, String> {
        let candidate = audit_abs_path(&manifest_dir.join(rel));
        if !candidate.starts_with(&manifest_abs) || candidate == manifest_abs {
            return Err(format!(
                "manifest `{}` target path `{rel}` escapes package root `{}`",
                manifest_dir.join("Cargo.toml").display(),
                manifest_dir.display()
            ));
        }
        Ok(audit_abs_key(&candidate))
    };
    if let Some(lib) = table.get("lib").and_then(toml::Value::as_table)
        && let Some(rel) = lib.get("path").and_then(toml::Value::as_str)
    {
        has_explicit_lib_path = true;
        explicit_roots.insert(resolve_explicit_root(rel)?);
    }
    if let Some(bins) = table.get("bin").and_then(toml::Value::as_array) {
        for bin in bins {
            if let Some(rel) = bin
                .as_table()
                .and_then(|entry| entry.get("path"))
                .and_then(toml::Value::as_str)
            {
                explicit_roots.insert(resolve_explicit_root(rel)?);
            }
        }
    }
    if explicit_roots.contains(&key) {
        return Ok(true);
    }
    if !audit_path_is_crate_root(path) {
        return Ok(false);
    }
    if has_explicit_lib_path {
        let manifest_key = audit_abs_key(&manifest_dir);
        let rel = key
            .strip_prefix(&format!("{manifest_key}/"))
            .unwrap_or(&key);
        if rel == "src/lib.rs" || rel == "lib.rs" {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Parent directory of a declaring file, falling back to `.` for a root-level
/// path. Module resolution places a non-`mod.rs` declaring file's pathless
/// children in its parent directory (R5 P1-4).
fn parent_dir_or_dot(path: &Path) -> PathBuf {
    path.parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

/// Absolute-aware mirror of `spawn_check::module_directory` for the audit
/// walker: the directory in which pathless child modules of `declaring` live.
/// `root_abs` is the audited source root that contains `declaring`; the
/// standard target-root spelling is tested relative to it.
fn audit_module_directory(declaring: &Path, root_abs: &Path) -> PathBuf {
    let file_name = declaring
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    let parent = parent_dir_or_dot(declaring);
    if file_name == "mod.rs" {
        return parent;
    }
    if let Ok(rel) = declaring.strip_prefix(root_abs) {
        let rel_slash = rel.to_string_lossy().replace('\\', "/");
        if audit_is_src_target_root(&rel_slash) {
            return parent;
        }
    }
    let stem = file_name.strip_suffix(".rs").unwrap_or(file_name);
    parent.join(stem)
}

/// Resolve the absolute candidate file keys for one `mod <name>;` edge in the
/// audit walker, mirroring rustc layout rules and the R5 P1-4 explicit-loaded
/// parent rule. Explicit `#[path]` values reject absolute spellings (an
/// absolute edge could escape every audited root). Relative spellings —
/// including lexical `..` segments that reach a sibling directory of the
/// declaring file inside a workspace collection root, e.g.
/// `src/orphan_a.rs` -> `../custom/loader.rs` (Codex High R12 Finding 4) —
/// are joined and lexically normalized by [`audit_abs_key`]; every caller
/// filters resolved keys against the strictly collected file set / phase-2
/// key set, so an escaping `..` target simply matches no collected file.
/// Returns the two conventional candidates for pathless modules
/// (`<dir>/<name>.rs` and `<dir>/<name>/mod.rs`) or the single explicit
/// path candidate.
fn resolve_audit_mod_candidates(
    declaring: &Path,
    mod_name: &str,
    force_parent: bool,
    root_abs: &Path,
) -> Vec<String> {
    if mod_name.is_empty() || mod_name.contains('/') || mod_name.contains("..") {
        return Vec::new();
    }
    let module_dir = if force_parent {
        parent_dir_or_dot(declaring)
    } else {
        audit_module_directory(declaring, root_abs)
    };
    let fs_name = module_fs_name(mod_name);
    vec![
        audit_abs_key(&module_dir.join(format!("{fs_name}.rs"))),
        audit_abs_key(&module_dir.join(fs_name).join("mod.rs")),
    ]
}

/// Declaring context for one point in the recursive inline-module walk.
struct AuditDeclCtx {
    /// The file against which pathless child `mod` declarations resolve
    /// (the physical file for top-level items; a virtual `.../<name>/mod.rs`
    /// or explicit `#[path]` file for an inline block's body).
    declaring: PathBuf,
    /// R5 P1-4: `declaring` is itself a non-`mod.rs` file loaded through an
    /// explicit `#[path]`, so pathless children resolve against its parent.
    force_parent: bool,
    /// Cumulative `cfg(test)` requirement from enclosing inline blocks.
    test_stack: bool,
    /// Audited source root containing this context.
    root_abs: PathBuf,
    /// Physical source-file directory used to resolve `include!` paths.
    include_base: PathBuf,
}

/// Syntactic context where an `include!` edge appeared (Audit 135 P2-4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IncludeContext {
    /// Item/module position (`include!("items.inc");`): target must parse as a
    /// full `syn::File`.
    Item {},
    /// Expression or statement position (`pub fn f() { include!("pure.inc"); }`):
    /// target may parse as either a `syn::File` or a statement/expression
    /// fragment under the pre-parse depth guard.
    ExprOrStmt {},
}

/// One resolved module edge in the R6 P2-4 `(file_key, force_parent)` state
/// graph. Unlike the old `(target, gated)` pair, the edge carries the force
/// mode under which the TARGET file's own pathless children must resolve:
/// an out-of-line declaration with an explicit `#[path]` names a file loaded
/// via the parent-directory rule (`target_force = true`); a pathless
/// declaration uses the conventional stem/`mod.rs` layout (`false`). This
/// mirrors `move_check`'s route BFS and closes the P2-4 hole where
/// `custom/loader.rs` reached via `#[path = "custom/loader.rs"]` resolved
/// its `mod shared;` against the nonexistent `custom/loader/` directory.
#[derive(Debug, Clone)]
struct AuditEdge {
    /// Absolute slash key of the resolved target file.
    target: String,
    /// Cumulative `cfg(test)` gate along the edge (true => test-tree edge).
    gated: bool,
    /// Force-parent mode for expanding the target file's outgoing edges.
    target_force: bool,
    /// True for explicit `#[path]` / `cfg_attr(path)` / `include!` targets
    /// (which must fail closed on out-of-root or non-regular targets).
    explicit: bool,
    /// Non-`None` when an explicit include/path attribute target could not be
    /// statically resolved (e.g. `include!(concat!(env!(...)))` or
    /// `include!($p)` in macro tokens). Audit 101 P1-5: unresolved targets
    /// fail closed (exit 2).
    unresolved: Option<String>,
    /// Syntactic context for `include!` edges (`None` for `mod` edges).
    include_context: Option<IncludeContext>,
    /// Normalized module identifier for out-of-line `mod <name>;` edges
    /// (used for cross-file `crate::` / `super::` module-path mapping).
    mod_name: Option<String>,
}

/// Flattened directive collected from a module's direct `use` /
/// `extern crate` items for include-macro export analysis (Audit 167 P1-1).
#[derive(Debug, Clone)]
enum IncludeExportAction {
    ExternCrate {
        crate_name: String,
        bound: String,
    },
    Use {
        segments: Vec<String>,
        bound: String,
        exported: bool,
    },
    Glob {
        prefix: Vec<String>,
        exported: bool,
    },
}

/// Static blueprint and mutable fixed-point state for one module or block
/// scope in a parsed file, keyed by `(absolute_file_key, scope_segments)`
/// where an empty path is the file root module and `#block:<line>:<col>`
/// segments denote block-local item scopes (Audit 179 P1-1 / P1-2).
#[derive(Debug, Clone, Default)]
struct IncludeModuleState {
    actions: Vec<IncludeExportAction>,
    /// Inline child modules: normalized name -> full child module path.
    inline_children: BTreeMap<String, Vec<String>>,
    /// Out-of-line child modules: normalized name -> resolved candidate file
    /// keys that are present in the parsed file map.
    out_of_line_children: BTreeMap<String, BTreeSet<String>>,
    root_aliases: BTreeMap<String, String>,
    include_aliases: BTreeSet<String>,
    exports: BTreeSet<String>,
    /// Local module rename/path aliases (`use crate::m as alias;`, `use a::b;`).
    module_aliases: BTreeMap<String, BTreeSet<IncludeModuleKey>>,
    /// Publicly re-exported module aliases (`pub use crate::m as alias;`).
    exported_module_aliases: BTreeMap<String, BTreeSet<IncludeModuleKey>>,
}

type IncludeModuleKey = (String, Vec<String>);
type IncludeParentEdge = (String, Vec<String>, String);
type IncludeParentMap = BTreeMap<String, Vec<IncludeParentEdge>>;

/// Fine-grained reverse-dependency key for the worklist fixed-point solver
/// (Audit 179 P2-4).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum IncludeDep {
    /// Depends on one named binding (`root_aliases`, `include_aliases`,
    /// `exports`, `module_aliases`, `exported_module_aliases`, or child module)
    /// in the given scope.
    Name(IncludeModuleKey, String),
    /// Depends on any export or module export added to the given scope (used
    /// by glob `use m::*;` actions).
    AllExports(IncludeModuleKey),
}

fn block_scope_segment(block: &syn::Block) -> String {
    let start = block.brace_token.span.open().start();
    format!("#block:{}:{}", start.line, start.column)
}

fn is_block_scope_segment(seg: &str) -> bool {
    seg.starts_with("#block:")
}

fn strip_trailing_block_scopes(mut path: Vec<String>) -> Vec<String> {
    while path.last().is_some_and(|seg| is_block_scope_segment(seg)) {
        path.pop();
    }
    path
}

/// Module export tables for `mod m { pub use std::include as go; }` include
/// alias resolution, including block-local inline modules, module rename
/// aliases, re-exports, and cross-file out-of-line module export propagation
/// (Audit 167 P1-1 / Audit 179 P1-1, P1-2, P2-4).
#[derive(Debug, Clone, Default)]
struct IncludeExportTables {
    states: BTreeMap<IncludeModuleKey, IncludeModuleState>,
    /// Reverse out-of-line parent edges: target file key -> parent
    /// `(file_key, parent_module_path, child_module_name)` entries.
    parents: IncludeParentMap,
    /// Best-effort crate root file key for each file (`src/lib.rs` /
    /// `src/main.rs` candidates under the file's effective audit root).
    crate_roots: BTreeMap<String, String>,
    files: BTreeSet<String>,
    /// Audit 185 P2-1: set when the worklist fixed-point solver exhausts its
    /// evaluation budget before draining. Edge discovery treats this as an
    /// unresolved edge (exit 2) rather than silently failing open.
    solver_failure: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct TableModCtx {
    declaring: PathBuf,
    force_parent: bool,
    root_abs: PathBuf,
}

impl IncludeExportTables {
    fn build(parsed: &BTreeMap<String, syn::File>, root_for: &BTreeMap<String, PathBuf>) -> Self {
        let mut collector = IncludeModuleCollector {
            parsed,
            states: BTreeMap::new(),
            parents: BTreeMap::new(),
        };
        let mut files = BTreeSet::new();
        for (file_key, file) in parsed {
            files.insert(file_key.clone());
            let root_abs = root_for
                .get(file_key)
                .cloned()
                .unwrap_or_else(|| parent_dir_or_dot(Path::new(file_key)));
            let ctx = TableModCtx {
                declaring: PathBuf::from(file_key),
                force_parent: false,
                root_abs,
            };
            collector
                .states
                .entry((file_key.clone(), Vec::new()))
                .or_default();
            let scope = IncludeModuleScope {
                file_key,
                mod_path: &[],
                ctx: &ctx,
            };
            collector.collect_items(&file.items, scope);
        }
        let IncludeModuleCollector {
            states, parents, ..
        } = collector;

        let mut crate_roots = BTreeMap::new();
        for file_key in &files {
            let root = root_for
                .get(file_key)
                .cloned()
                .unwrap_or_else(|| parent_dir_or_dot(Path::new(file_key)));
            let candidate_keys = [
                audit_abs_key(&root.join("lib.rs")),
                audit_abs_key(&root.join("main.rs")),
                audit_abs_key(&root.join("src").join("lib.rs")),
                audit_abs_key(&root.join("src").join("main.rs")),
            ];
            let resolved = candidate_keys
                .iter()
                .find(|key| parsed.contains_key(*key))
                .cloned()
                .unwrap_or_else(|| file_key.clone());
            crate_roots.insert(file_key.clone(), resolved);
        }

        let mut tables = Self {
            states,
            parents,
            crate_roots,
            files,
            solver_failure: None,
        };
        tables.solve_fixed_point();
        tables
    }

    fn contains_file(&self, file_key: &str) -> bool {
        self.files.contains(file_key)
    }

    fn contains_scope(&self, file_key: &str, scope: &[String]) -> bool {
        self.states
            .contains_key(&(file_key.to_string(), scope.to_vec()))
    }

    fn state_for_scope(&self, file_key: &str, scope: &[String]) -> Option<&IncludeModuleState> {
        self.states.get(&(file_key.to_string(), scope.to_vec()))
    }

    fn exports_for_key(&self, key: &IncludeModuleKey) -> Option<&BTreeSet<String>> {
        self.states.get(key).map(|state| &state.exports)
    }

    /// Solve include-macro and module-alias exports to a fixed point using a
    /// fine-grained reverse-dependency worklist with a bounded evaluation
    /// budget (Audit 179 P2-4). Only actions subscribed to a changed
    /// `(scope, name)` or `AllExports(scope)` are re-evaluated.
    ///
    /// Audit 185 P2-1: changed dependencies are batched per wave so a growing
    /// export set does not re-trigger every glob consumer once per added name
    /// (avoiding O(M^2*G) glob re-copies), and budget exhaustion is recorded
    /// as a fail-closed solver failure instead of silently dropping aliases.
    fn solve_fixed_point(&mut self) {
        self.solve_fixed_point_with_budget(None);
    }

    fn solve_fixed_point_with_budget(&mut self, budget_override: Option<usize>) {
        let mut actions: Vec<(IncludeModuleKey, IncludeExportAction)> = Vec::new();
        for (key, state) in &mut self.states {
            for action in std::mem::take(&mut state.actions) {
                actions.push((key.clone(), action));
            }
        }
        if actions.is_empty() {
            return;
        }
        let mut queue: VecDeque<usize> = (0..actions.len()).collect();
        let mut in_queue: Vec<bool> = vec![true; actions.len()];
        let mut reverse_deps: BTreeMap<IncludeDep, BTreeSet<usize>> = BTreeMap::new();
        let max_evals = budget_override.unwrap_or_else(|| {
            actions
                .len()
                .saturating_mul(32)
                .saturating_add(4096)
                .min(1_000_000)
        });
        let mut evals = 0usize;
        let mut failure: Option<String> = None;
        while !queue.is_empty() {
            // Process every action already queued for this wave, collecting
            // changed dependencies; waiters are enqueued once after the wave
            // so globs subscribe to the net export delta instead of being
            // re-evaluated on every individual export addition.
            let wave_len = queue.len();
            let mut wave_changed: BTreeSet<IncludeDep> = BTreeSet::new();
            let mut budget_hit = false;
            for _ in 0..wave_len {
                let Some(action_id) = queue.pop_front() else {
                    break;
                };
                if evals >= max_evals {
                    budget_hit = true;
                    break;
                }
                evals += 1;
                in_queue[action_id] = false;
                let (owner_key, action) = &actions[action_id];
                let mut deps = Vec::new();
                let effects = self.evaluate_include_action(owner_key, action, &mut deps);
                for dep in deps {
                    reverse_deps.entry(dep).or_default().insert(action_id);
                }
                let changed_deps = self.apply_include_action_effects(owner_key, effects);
                wave_changed.extend(changed_deps);
            }
            if budget_hit {
                failure = Some(format!(
                    "include alias worklist exhausted evaluation budget ({max_evals} evaluations) \
                     before convergence with {} pending action(s)",
                    queue.len().saturating_add(1)
                ));
                break;
            }
            for dep in &wave_changed {
                if let Some(waiters) = reverse_deps.get(dep) {
                    for &waiter in waiters {
                        if !in_queue[waiter] {
                            in_queue[waiter] = true;
                            queue.push_back(waiter);
                        }
                    }
                }
            }
        }
        self.solver_failure = failure;
    }

    fn apply_include_action_effects(
        &mut self,
        owner_key: &IncludeModuleKey,
        effects: IncludeActionEffects,
    ) -> Vec<IncludeDep> {
        let Some(entry) = self.states.get_mut(owner_key) else {
            return Vec::new();
        };
        let mut changed = Vec::new();
        for (name, root) in effects.root_aliases {
            if entry.root_aliases.get(&name) != Some(&root) {
                entry.root_aliases.insert(name.clone(), root);
                changed.push(IncludeDep::Name(owner_key.clone(), name));
            }
        }
        for name in effects.include_aliases {
            if entry.include_aliases.insert(name.clone()) {
                changed.push(IncludeDep::Name(owner_key.clone(), name));
                changed.push(IncludeDep::AllExports(owner_key.clone()));
            }
        }
        for name in effects.exports {
            if entry.exports.insert(name.clone()) {
                changed.push(IncludeDep::Name(owner_key.clone(), name));
                changed.push(IncludeDep::AllExports(owner_key.clone()));
            }
        }
        for (name, targets) in effects.module_aliases {
            let slot = entry.module_aliases.entry(name.clone()).or_default();
            let mut added = false;
            for target in targets {
                if slot.insert(target) {
                    added = true;
                }
            }
            if added {
                changed.push(IncludeDep::Name(owner_key.clone(), name));
                changed.push(IncludeDep::AllExports(owner_key.clone()));
            }
        }
        for (name, targets) in effects.exported_module_aliases {
            let slot = entry
                .exported_module_aliases
                .entry(name.clone())
                .or_default();
            let mut added = false;
            for target in targets {
                if slot.insert(target) {
                    added = true;
                }
            }
            if added {
                changed.push(IncludeDep::Name(owner_key.clone(), name));
                changed.push(IncludeDep::AllExports(owner_key.clone()));
            }
        }
        changed
    }

    fn lookup_root_alias(
        &self,
        file_key: &str,
        mod_path: &[String],
        name: &str,
        deps: &mut Vec<IncludeDep>,
    ) -> Option<String> {
        let mut resolved = None;
        for depth in 0..=mod_path.len() {
            let anc = (file_key.to_string(), mod_path[..depth].to_vec());
            deps.push(IncludeDep::Name(anc.clone(), name.to_string()));
            if let Some(root) = self
                .states
                .get(&anc)
                .and_then(|state| state.root_aliases.get(name))
            {
                resolved = Some(root.clone());
            }
        }
        resolved
    }

    fn has_effective_include_alias(
        &self,
        file_key: &str,
        mod_path: &[String],
        name: &str,
        deps: &mut Vec<IncludeDep>,
    ) -> bool {
        let mut found = false;
        for depth in 0..=mod_path.len() {
            let anc = (file_key.to_string(), mod_path[..depth].to_vec());
            deps.push(IncludeDep::Name(anc.clone(), name.to_string()));
            if self
                .states
                .get(&anc)
                .is_some_and(|state| state.include_aliases.contains(name))
            {
                found = true;
            }
        }
        found
    }

    fn evaluate_include_action(
        &self,
        key: &IncludeModuleKey,
        action: &IncludeExportAction,
        deps: &mut Vec<IncludeDep>,
    ) -> IncludeActionEffects {
        let file_key = &key.0;
        let mod_path = &key.1;
        let mut effects = IncludeActionEffects::default();
        match action {
            IncludeExportAction::ExternCrate { crate_name, bound } => {
                if matches!(crate_name.as_str(), "std" | "core") {
                    effects
                        .root_aliases
                        .push((bound.clone(), crate_name.clone()));
                }
            }
            IncludeExportAction::Use {
                segments,
                bound,
                exported,
            } => {
                self.evaluate_include_use_action(
                    key,
                    segments,
                    bound,
                    *exported,
                    deps,
                    &mut effects,
                );
            }
            IncludeExportAction::Glob { prefix, exported } => {
                if prefix.is_empty() {
                    return effects;
                }
                let target_modules =
                    self.resolve_module_paths_tracked(file_key, mod_path, prefix, None, Some(deps));
                for target in target_modules {
                    deps.push(IncludeDep::AllExports(target.clone()));
                    self.collect_glob_effects(key, &target, *exported, &mut effects);
                }
            }
        }
        effects
    }

    fn evaluate_include_use_action(
        &self,
        key: &IncludeModuleKey,
        raw_segments: &[String],
        bound: &str,
        exported: bool,
        deps: &mut Vec<IncludeDep>,
        effects: &mut IncludeActionEffects,
    ) {
        let file_key = &key.0;
        let mod_path = &key.1;
        let mut segments = raw_segments.to_vec();
        if segments.len() >= 2 && segments.last().is_some_and(|s| s == "self") {
            segments.pop();
        }
        let Some(first) = segments.first().cloned() else {
            return;
        };
        let resolved_root = self
            .lookup_root_alias(file_key, mod_path, &first, deps)
            .unwrap_or_else(|| first.clone());
        if segments.len() == 1 && matches!(resolved_root.as_str(), "std" | "core") {
            effects
                .root_aliases
                .push((bound.to_string(), resolved_root));
            return;
        }
        let last = segments.last().cloned().unwrap_or_default();
        let mut is_include = false;
        let mut target_module_keys = BTreeSet::new();
        if matches!(resolved_root.as_str(), "std" | "core") && last == "include" {
            is_include = true;
        } else if segments.len() == 1 {
            if last == "include"
                || self.has_effective_include_alias(file_key, mod_path, &last, deps)
            {
                is_include = true;
            }
            target_module_keys =
                self.resolve_module_paths_tracked(file_key, mod_path, &segments, None, Some(deps));
        } else {
            let prefix = &segments[..segments.len() - 1];
            let prefix_modules =
                self.resolve_module_paths_tracked(file_key, mod_path, prefix, None, Some(deps));
            for target in &prefix_modules {
                deps.push(IncludeDep::Name(target.clone(), last.clone()));
                if let Some(state) = self.states.get(target)
                    && (state.exports.contains(&last) || state.include_aliases.contains(&last))
                {
                    is_include = true;
                }
                if target == key
                    && self.has_effective_include_alias(file_key, mod_path, &last, deps)
                {
                    is_include = true;
                }
            }
            target_module_keys = self.step_module_paths(&prefix_modules, key, &last, Some(deps));
        }
        if is_include {
            effects.include_aliases.insert(bound.to_string());
            if exported {
                effects.exports.insert(bound.to_string());
            }
        }
        if !target_module_keys.is_empty() {
            effects
                .module_aliases
                .entry(bound.to_string())
                .or_default()
                .extend(target_module_keys.iter().cloned());
            if exported {
                effects
                    .exported_module_aliases
                    .entry(bound.to_string())
                    .or_default()
                    .extend(target_module_keys);
            }
        }
    }

    fn collect_glob_effects(
        &self,
        owner_key: &IncludeModuleKey,
        target: &IncludeModuleKey,
        exported: bool,
        effects: &mut IncludeActionEffects,
    ) {
        let Some(state) = self.states.get(target) else {
            return;
        };
        for name in &state.exports {
            effects.include_aliases.insert(name.clone());
            if exported {
                effects.exports.insert(name.clone());
            }
        }
        // Audit 185 P1-1: glob imports (`use super::*; go!(...)`) must see the
        // target scope's private `include_aliases` too (fail-closed privacy
        // over-approximation), not just its publicly exported names.
        for name in &state.include_aliases {
            effects.include_aliases.insert(name.clone());
            if exported {
                effects.exports.insert(name.clone());
            }
        }
        for (name, targets) in &state.exported_module_aliases {
            effects
                .module_aliases
                .entry(name.clone())
                .or_default()
                .extend(targets.iter().cloned());
            if exported {
                effects
                    .exported_module_aliases
                    .entry(name.clone())
                    .or_default()
                    .extend(targets.iter().cloned());
            }
        }
        for (name, child_path) in &state.inline_children {
            let child_key = (target.0.clone(), child_path.clone());
            effects
                .module_aliases
                .entry(name.clone())
                .or_default()
                .insert(child_key.clone());
            if exported {
                effects
                    .exported_module_aliases
                    .entry(name.clone())
                    .or_default()
                    .insert(child_key);
            }
        }
        for (name, file_targets) in &state.out_of_line_children {
            for file_target in file_targets {
                let child_key = (file_target.clone(), Vec::new());
                effects
                    .module_aliases
                    .entry(name.clone())
                    .or_default()
                    .insert(child_key.clone());
                if exported {
                    effects
                        .exported_module_aliases
                        .entry(name.clone())
                        .or_default()
                        .insert(child_key);
                }
            }
        }
        if target == owner_key {
            for (name, targets) in &state.module_aliases {
                effects
                    .module_aliases
                    .entry(name.clone())
                    .or_default()
                    .extend(targets.iter().cloned());
                if exported {
                    effects
                        .exported_module_aliases
                        .entry(name.clone())
                        .or_default()
                        .extend(targets.iter().cloned());
                }
            }
        }
    }

    fn resolve_module_paths_with_local_aliases(
        &self,
        file_key: &str,
        module_scope: &[String],
        segments: &[String],
        extra_local_aliases: Option<&BTreeMap<String, BTreeSet<IncludeModuleKey>>>,
    ) -> BTreeSet<IncludeModuleKey> {
        self.resolve_module_paths_tracked(
            file_key,
            module_scope,
            segments,
            extra_local_aliases,
            None,
        )
    }

    fn resolve_module_paths_tracked(
        &self,
        file_key: &str,
        module_scope: &[String],
        segments: &[String],
        extra_local_aliases: Option<&BTreeMap<String, BTreeSet<IncludeModuleKey>>>,
        mut deps: Option<&mut Vec<IncludeDep>>,
    ) -> BTreeSet<IncludeModuleKey> {
        if !self.files.contains(file_key) {
            return BTreeSet::new();
        }
        let origin = (file_key.to_string(), module_scope.to_vec());
        let mut current: BTreeSet<IncludeModuleKey> = BTreeSet::from([origin.clone()]);
        let mut idx = 0usize;
        let mut used_keyword = false;
        while idx < segments.len() {
            let seg = &segments[idx];
            match seg.as_str() {
                "crate" => {
                    let root_file = self
                        .crate_roots
                        .get(file_key)
                        .cloned()
                        .unwrap_or_else(|| file_key.to_string());
                    current = BTreeSet::from([(root_file, Vec::new())]);
                    used_keyword = true;
                    idx += 1;
                }
                "self" => {
                    current = current
                        .into_iter()
                        .map(|(file, path)| (file, strip_trailing_block_scopes(path)))
                        .collect();
                    used_keyword = true;
                    idx += 1;
                }
                "super" => {
                    let mut next = BTreeSet::new();
                    for (file, raw_path) in current {
                        let mut path = strip_trailing_block_scopes(raw_path);
                        if !path.is_empty() {
                            path.pop();
                            path = strip_trailing_block_scopes(path);
                            next.insert((file, path));
                        } else if let Some(parents_list) = self.parents.get(&file) {
                            for (parent_file, parent_path, _child_name) in parents_list {
                                next.insert((
                                    parent_file.clone(),
                                    strip_trailing_block_scopes(parent_path.clone()),
                                ));
                            }
                        }
                    }
                    current = next;
                    used_keyword = true;
                    idx += 1;
                }
                _ => break,
            }
        }
        let mut first_unqualified = !used_keyword;
        while idx < segments.len() {
            let seg = &segments[idx];
            if first_unqualified {
                first_unqualified = false;
                current = self.step_unqualified_first_segment(
                    file_key,
                    module_scope,
                    seg,
                    extra_local_aliases,
                    deps.as_deref_mut(),
                );
            } else {
                current = self.step_module_paths(&current, &origin, seg, deps.as_deref_mut());
            }
            if current.is_empty() {
                break;
            }
            idx += 1;
        }
        current
    }

    fn step_unqualified_first_segment(
        &self,
        file_key: &str,
        module_scope: &[String],
        seg: &str,
        extra_local_aliases: Option<&BTreeMap<String, BTreeSet<IncludeModuleKey>>>,
        mut deps: Option<&mut Vec<IncludeDep>>,
    ) -> BTreeSet<IncludeModuleKey> {
        let mut next = BTreeSet::new();
        if let Some(targets) = extra_local_aliases.and_then(|map| map.get(seg)) {
            next.extend(targets.iter().cloned());
        }
        let mut probe = module_scope.to_vec();
        loop {
            let probe_key = (file_key.to_string(), probe.clone());
            if let Some(dep_vec) = deps.as_deref_mut() {
                dep_vec.push(IncludeDep::Name(probe_key.clone(), seg.to_string()));
            }
            if let Some(state) = self.states.get(&probe_key) {
                if let Some(child_path) = state.inline_children.get(seg) {
                    next.insert((probe_key.0.clone(), child_path.clone()));
                }
                if let Some(targets) = state.out_of_line_children.get(seg) {
                    for target in targets {
                        next.insert((target.clone(), Vec::new()));
                    }
                }
                if let Some(targets) = state.module_aliases.get(seg) {
                    next.extend(targets.iter().cloned());
                }
                if let Some(targets) = state.exported_module_aliases.get(seg) {
                    next.extend(targets.iter().cloned());
                }
            }
            if probe.last().is_some_and(|s| is_block_scope_segment(s)) {
                probe.pop();
            } else {
                break;
            }
        }
        next
    }

    fn step_module_paths(
        &self,
        current: &BTreeSet<IncludeModuleKey>,
        origin: &IncludeModuleKey,
        seg: &str,
        mut deps: Option<&mut Vec<IncludeDep>>,
    ) -> BTreeSet<IncludeModuleKey> {
        let origin_mod = (
            origin.0.clone(),
            strip_trailing_block_scopes(origin.1.clone()),
        );
        let mut next = BTreeSet::new();
        for key in current {
            if let Some(dep_vec) = deps.as_deref_mut() {
                dep_vec.push(IncludeDep::Name(key.clone(), seg.to_string()));
            }
            let Some(state) = self.states.get(key) else {
                continue;
            };
            if let Some(child_path) = state.inline_children.get(seg) {
                next.insert((key.0.clone(), child_path.clone()));
            }
            if let Some(targets) = state.out_of_line_children.get(seg) {
                for target in targets {
                    next.insert((target.clone(), Vec::new()));
                }
            }
            if let Some(targets) = state.exported_module_aliases.get(seg) {
                next.extend(targets.iter().cloned());
            }
            if (key == origin || key == &origin_mod)
                && let Some(targets) = state.module_aliases.get(seg)
            {
                next.extend(targets.iter().cloned());
            }
        }
        next
    }
}

#[derive(Clone, Copy)]
struct IncludeModuleScope<'a> {
    file_key: &'a str,
    mod_path: &'a [String],
    ctx: &'a TableModCtx,
}

struct IncludeModuleCollector<'a> {
    parsed: &'a BTreeMap<String, syn::File>,
    states: BTreeMap<IncludeModuleKey, IncludeModuleState>,
    parents: IncludeParentMap,
}

impl IncludeModuleCollector<'_> {
    fn collect_items(&mut self, items: &[syn::Item], scope: IncludeModuleScope<'_>) {
        let mut local = IncludeModuleState::default();
        for item in items {
            match item {
                syn::Item::Use(use_item) => {
                    if cfg_attrs_require_test(&use_item.attrs) {
                        continue;
                    }
                    let exported = !matches!(use_item.vis, syn::Visibility::Inherited);
                    let mut prefix = Vec::new();
                    flatten_include_use_tree(
                        &use_item.tree,
                        &mut prefix,
                        exported,
                        &mut local.actions,
                    );
                }
                syn::Item::ExternCrate(ext) => {
                    if cfg_attrs_require_test(&ext.attrs) {
                        continue;
                    }
                    let crate_name = ident_name(&ext.ident);
                    let bound = ext
                        .rename
                        .as_ref()
                        .map_or_else(|| crate_name.clone(), |(_, rename)| ident_name(rename));
                    local
                        .actions
                        .push(IncludeExportAction::ExternCrate { crate_name, bound });
                }
                syn::Item::Mod(module) => {
                    if cfg_attrs_require_test(&module.attrs) {
                        continue;
                    }
                    let name = ident_name(&module.ident);
                    if let Some((_, child_items)) = &module.content {
                        self.collect_inline(module, child_items, &name, scope, &mut local);
                    } else {
                        self.collect_out_of_line(module, name, scope, &mut local);
                    }
                }
                _ => {}
            }
        }
        let entry = self
            .states
            .entry((scope.file_key.to_string(), scope.mod_path.to_vec()))
            .or_default();
        entry.actions.extend(local.actions);
        entry.inline_children.extend(local.inline_children);
        for (name, targets) in local.out_of_line_children {
            entry
                .out_of_line_children
                .entry(name)
                .or_default()
                .extend(targets);
        }
        // Audit 179 P1-1: walk function/const/impl/trait/expression blocks
        // inside items so block-local `mod m { pub use std::include as go; }`
        // and `use ... as alias;` items enter scoped export tables.
        for item in items {
            if !matches!(
                item,
                syn::Item::Use(_) | syn::Item::ExternCrate(_) | syn::Item::Mod(_)
            ) {
                let mut block_collector = BlockIncludeCollector {
                    collector: self,
                    file_key: scope.file_key,
                    ctx: scope.ctx,
                    mod_path: scope.mod_path.to_vec(),
                };
                block_collector.visit_item(item);
            }
        }
    }

    fn collect_inline(
        &mut self,
        module: &syn::ItemMod,
        child_items: &[syn::Item],
        name: &str,
        scope: IncludeModuleScope<'_>,
        local: &mut IncludeModuleState,
    ) {
        let raw_name = module.ident.to_string();
        let fs_name = module_fs_name(&raw_name);
        let mut child_path = scope.mod_path.to_vec();
        child_path.push(name.to_string());
        local
            .inline_children
            .insert(name.to_string(), child_path.clone());
        self.states
            .entry((scope.file_key.to_string(), child_path.clone()))
            .or_default();
        let explicit_paths = module_explicit_paths(&module.attrs);
        let parent = parent_dir_or_dot(&scope.ctx.declaring);
        let mut bases: Vec<PathBuf> = Vec::new();
        for attr_path in &explicit_paths {
            let attr_slash = attr_path.replace('\\', "/");
            let attr = Path::new(&attr_slash);
            let joined = if attr.is_absolute() {
                audit_abs_path(attr)
            } else {
                audit_abs_path(&parent.join(attr))
            };
            if !bases.contains(&joined) {
                bases.push(joined);
            }
        }
        if path_attr_value(&module.attrs).is_none() {
            let default_base = if scope.ctx.force_parent {
                parent.join(fs_name)
            } else {
                audit_module_directory(&scope.ctx.declaring, &scope.ctx.root_abs).join(fs_name)
            };
            if !bases.contains(&default_base) {
                bases.push(default_base);
            }
        }
        for base in bases {
            let child_ctx = TableModCtx {
                declaring: base.join("mod.rs"),
                force_parent: false,
                root_abs: scope.ctx.root_abs.clone(),
            };
            let child_scope = IncludeModuleScope {
                file_key: scope.file_key,
                mod_path: &child_path,
                ctx: &child_ctx,
            };
            self.collect_items(child_items, child_scope);
        }
    }

    fn collect_out_of_line(
        &mut self,
        module: &syn::ItemMod,
        name: String,
        scope: IncludeModuleScope<'_>,
        local: &mut IncludeModuleState,
    ) {
        let explicit_paths = module_explicit_paths(&module.attrs);
        let direct_path = path_attr_value(&module.attrs);
        let mut targets: BTreeSet<String> = BTreeSet::new();
        if !explicit_paths.is_empty() {
            let parent = parent_dir_or_dot(&scope.ctx.declaring);
            for attr_path in &explicit_paths {
                let target = audit_relative_target(&parent, attr_path);
                if self.parsed.contains_key(&target) {
                    targets.insert(target);
                }
            }
        }
        if direct_path.is_none() {
            for candidate in resolve_audit_mod_candidates(
                &scope.ctx.declaring,
                &module.ident.to_string(),
                scope.ctx.force_parent,
                &scope.ctx.root_abs,
            ) {
                if self.parsed.contains_key(&candidate) {
                    targets.insert(candidate);
                }
            }
        }
        for target in &targets {
            self.parents.entry(target.clone()).or_default().push((
                scope.file_key.to_string(),
                scope.mod_path.to_vec(),
                name.clone(),
            ));
        }
        local.out_of_line_children.insert(name, targets);
    }
}

struct BlockIncludeCollector<'a, 'b> {
    collector: &'a mut IncludeModuleCollector<'b>,
    file_key: &'a str,
    ctx: &'a TableModCtx,
    mod_path: Vec<String>,
}

impl<'ast> Visit<'ast> for BlockIncludeCollector<'_, '_> {
    fn visit_item_mod(&mut self, _node: &'ast syn::ItemMod) {
        // Module-level and block-local `Item::Mod` items are already collected
        // through `IncludeModuleCollector::collect_items`.
    }

    fn visit_block(&mut self, block: &'ast syn::Block) {
        let block_items: Vec<syn::Item> = block
            .stmts
            .iter()
            .filter_map(|stmt| match stmt {
                syn::Stmt::Item(item) => Some(item.clone()),
                _ => None,
            })
            .collect();
        let has_include_scope_item = block_items.iter().any(|item| match item {
            syn::Item::Mod(m) => !cfg_attrs_require_test(&m.attrs),
            syn::Item::Use(u) => !cfg_attrs_require_test(&u.attrs),
            syn::Item::ExternCrate(e) => !cfg_attrs_require_test(&e.attrs),
            _ => false,
        });
        if has_include_scope_item {
            self.mod_path.push(block_scope_segment(block));
            let child_path = self.mod_path.clone();
            let child_scope = IncludeModuleScope {
                file_key: self.file_key,
                mod_path: &child_path,
                ctx: self.ctx,
            };
            self.collector.collect_items(&block_items, child_scope);
            for stmt in &block.stmts {
                if !matches!(stmt, syn::Stmt::Item(_)) {
                    self.visit_stmt(stmt);
                }
            }
            self.mod_path.pop();
        } else {
            visit::visit_block(self, block);
        }
    }
}

fn module_explicit_paths(attrs: &[syn::Attribute]) -> Vec<String> {
    let mut paths = cfg_attr_path_values(attrs);
    if let Some(direct) = path_attr_value(attrs) {
        paths.insert(0, direct);
    }
    paths
}

/// Audit 185 P1-3: whether any `use` declaration parsed from a `macro_rules!`
/// RHS can bind an include macro alias (directly `std::include`, through an
/// existing alias name, or by renaming a binding to `include`).
fn macro_items_may_bind_include_alias(
    items: &[syn::Item],
    existing_include_aliases: &BTreeSet<String>,
) -> bool {
    items.iter().any(|item| match item {
        syn::Item::Use(use_item) => {
            use_tree_may_bind_include_alias(&use_item.tree, existing_include_aliases)
        }
        // An expansion-generated `extern crate std as s;` can compose with a
        // later `use s::include as go;` in the invoking module, so treat it as
        // include-alias-capable and fail closed.
        syn::Item::ExternCrate(ext) => {
            matches!(ident_name(&ext.ident).as_str(), "std" | "core")
        }
        _ => false,
    })
}

fn use_tree_may_bind_include_alias(
    tree: &syn::UseTree,
    existing_include_aliases: &BTreeSet<String>,
) -> bool {
    match tree {
        syn::UseTree::Path(path) => {
            use_tree_may_bind_include_alias(&path.tree, existing_include_aliases)
        }
        syn::UseTree::Name(name) => {
            let leaf = ident_name(&name.ident);
            leaf == "include" || existing_include_aliases.contains(&leaf)
        }
        syn::UseTree::Rename(rename) => {
            let leaf = ident_name(&rename.ident);
            leaf == "include"
                || existing_include_aliases.contains(&leaf)
                || ident_name(&rename.rename) == "include"
        }
        syn::UseTree::Group(group) => group
            .items
            .iter()
            .any(|item| use_tree_may_bind_include_alias(item, existing_include_aliases)),
        syn::UseTree::Glob(_) => false,
    }
}

fn flatten_include_use_tree(
    tree: &syn::UseTree,
    prefix: &mut Vec<String>,
    exported: bool,
    out: &mut Vec<IncludeExportAction>,
) {
    match tree {
        syn::UseTree::Path(path) => {
            prefix.push(ident_name(&path.ident));
            flatten_include_use_tree(&path.tree, prefix, exported, out);
            prefix.pop();
        }
        syn::UseTree::Name(name) => {
            let leaf = ident_name(&name.ident);
            let mut full = prefix.clone();
            full.push(leaf.clone());
            let bound = if leaf == "self" && full.len() >= 2 {
                full[full.len() - 2].clone()
            } else {
                leaf
            };
            out.push(IncludeExportAction::Use {
                segments: full,
                bound,
                exported,
            });
        }
        syn::UseTree::Rename(rename) => {
            let mut full = prefix.clone();
            full.push(ident_name(&rename.ident));
            out.push(IncludeExportAction::Use {
                segments: full,
                bound: ident_name(&rename.rename),
                exported,
            });
        }
        syn::UseTree::Group(group) => {
            for item in &group.items {
                flatten_include_use_tree(item, prefix, exported, out);
            }
        }
        syn::UseTree::Glob(_) => {
            out.push(IncludeExportAction::Glob {
                prefix: prefix.clone(),
                exported,
            });
        }
    }
}

#[derive(Default)]
struct IncludeActionEffects {
    root_aliases: Vec<(String, String)>,
    include_aliases: BTreeSet<String>,
    exports: BTreeSet<String>,
    module_aliases: BTreeMap<String, BTreeSet<IncludeModuleKey>>,
    exported_module_aliases: BTreeMap<String, BTreeSet<IncludeModuleKey>>,
}

/// Extract a statically-known string path from an include macro argument token
/// list: a single string literal or `concat!("a", "b", ...)` of literals.
fn extract_include_tokens_path(tokens: proc_macro2::TokenStream) -> Option<String> {
    let trees: Vec<proc_macro2::TokenTree> = tokens.into_iter().collect();
    let mut trimmed = trees.as_slice();
    while trimmed
        .last()
        .is_some_and(|tree| matches!(tree, proc_macro2::TokenTree::Punct(p) if p.as_char() == ','))
    {
        trimmed = &trimmed[..trimmed.len() - 1];
    }
    let first = trimmed.first()?;
    match first {
        proc_macro2::TokenTree::Literal(lit) => {
            let stream =
                proc_macro2::TokenStream::from(proc_macro2::TokenTree::Literal(lit.clone()));
            syn::parse2::<syn::LitStr>(stream)
                .ok()
                .map(|lit| lit.value())
        }
        proc_macro2::TokenTree::Ident(ident) if normalize_ident(&ident.to_string()) == "concat" => {
            let is_bang = matches!(
                trimmed.get(1),
                Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == '!'
            );
            let Some(proc_macro2::TokenTree::Group(group)) = trimmed.get(2) else {
                return None;
            };
            if !is_bang {
                return None;
            }
            let mut out = String::new();
            let inner: Vec<proc_macro2::TokenTree> = group.stream().into_iter().collect();
            let mut start = 0usize;
            for (idx, tree) in inner.iter().enumerate() {
                let comma = matches!(tree, proc_macro2::TokenTree::Punct(p) if p.as_char() == ',');
                if comma || idx + 1 == inner.len() {
                    let end = if comma { idx } else { idx + 1 };
                    let chunk: proc_macro2::TokenStream =
                        inner[start..end].iter().cloned().collect();
                    if !chunk.is_empty() {
                        out.push_str(&extract_include_tokens_path(chunk)?);
                    }
                    start = idx + 1;
                }
            }
            Some(out)
        }
        _ => None,
    }
}

/// Whether a macro invocation's path names `include` (raw-identifier aware).
fn is_include_macro(macro_item: &syn::Macro) -> bool {
    macro_item
        .path
        .segments
        .last()
        .is_some_and(|last| normalize_ident(&last.ident.to_string()) == "include")
}

/// Parse a single string literal token tree (`"..."`, `r#"..."#`, ...).
fn token_literal_string(tree: &proc_macro2::TokenTree) -> Option<String> {
    let proc_macro2::TokenTree::Literal(lit) = tree else {
        return None;
    };
    let stream = proc_macro2::TokenStream::from(proc_macro2::TokenTree::Literal(lit.clone()));
    syn::parse2::<syn::LitStr>(stream)
        .ok()
        .map(|lit| lit.value())
}

/// Whether a token tree is the given punctuation character.
fn token_is_punct(tree: &proc_macro2::TokenTree, expected: char) -> bool {
    matches!(tree, proc_macro2::TokenTree::Punct(punct) if punct.as_char() == expected)
}

/// Split a token slice on top-level commas (commas inside groups stay intact).
fn split_token_chunks(trees: &[proc_macro2::TokenTree]) -> Vec<&[proc_macro2::TokenTree]> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    for (idx, tree) in trees.iter().enumerate() {
        if token_is_punct(tree, ',') {
            chunks.push(&trees[start..idx]);
            start = idx + 1;
        }
    }
    if start < trees.len() {
        chunks.push(&trees[start..]);
    }
    chunks
}

/// Resolve a path relative to `base` and normalize it to an absolute slash key.
fn audit_relative_target(parent: &Path, raw: &str) -> String {
    let slash = raw.replace('\\', "/");
    let candidate = Path::new(&slash);
    if candidate.is_absolute() {
        audit_abs_key(candidate)
    } else {
        audit_abs_key(&parent.join(candidate))
    }
}

/// AST visitor that models every `mod` / `#[path]` / `cfg_attr(path)` /
/// `include!` edge in one physical file, including nested and local
/// `Item::Mod` blocks, `use std::include as inc;` / `use core::include as inc;`
/// macro aliases (Audit 135 P1-7), and expression/statement include context
/// (Audit 135 P2-4).
struct AuditEdgeVisitor<'a> {
    declaring: PathBuf,
    force_parent: bool,
    root_abs: PathBuf,
    include_base: PathBuf,
    gate: bool,
    /// Whether the visitor is currently inside an expression or statement
    /// (rather than item/module level) so `include!` edges record their
    /// syntactic context.
    in_expr_or_stmt: bool,
    /// Local macro names bound to `std::include` / `core::include` (or chained
    /// aliases thereof) in the current or enclosing scope (Audit 135 P1-7).
    include_aliases: BTreeSet<String>,
    /// Local aliases of `std` / `core` roots (`use std as s;`, `extern crate
    /// core as c;`) so chained `use s::include as inc;` resolves.
    root_aliases: BTreeMap<String, String>,
    /// Local module rename/path aliases (`use crate::m as alias;`, `use a::b;`)
    /// so `alias::go!(...)` resolves cleanly in both module and block scopes
    /// (Audit 179 P1-2).
    module_aliases: BTreeMap<String, BTreeSet<IncludeModuleKey>>,
    /// Physical parsed file key; preserved while recursing into inline modules.
    file_key: String,
    /// Current module/block scope path relative to the physical file root
    /// (empty at the file root).
    module_scope: Vec<String>,
    /// Module export tables for re-exported/qualified/glob include macro
    /// resolution (Audit 167 P1-1 / Audit 179 P1-1, P1-2, P2-4).
    include_tables: &'a IncludeExportTables,
    edges: &'a mut Vec<AuditEdge>,
}

impl AuditEdgeVisitor<'_> {
    fn seed_from_include_tables(&mut self) {
        let Some(state) = self
            .include_tables
            .state_for_scope(&self.file_key, &self.module_scope)
        else {
            return;
        };
        self.include_aliases
            .extend(state.include_aliases.iter().cloned());
        for (name, root) in &state.root_aliases {
            self.root_aliases.insert(name.clone(), root.clone());
        }
        for (name, targets) in &state.module_aliases {
            self.module_aliases
                .entry(name.clone())
                .or_default()
                .extend(targets.iter().cloned());
        }
    }

    fn current_ctx(&self) -> AuditDeclCtx {
        AuditDeclCtx {
            declaring: self.declaring.clone(),
            force_parent: self.force_parent,
            test_stack: self.gate,
            root_abs: self.root_abs.clone(),
            include_base: self.include_base.clone(),
        }
    }

    fn is_include_macro_in_scope(&self, macro_item: &syn::Macro) -> bool {
        if is_include_macro(macro_item) {
            return true;
        }
        let segments: Vec<String> = macro_item
            .path
            .segments
            .iter()
            .map(|segment| ident_name(&segment.ident))
            .collect();
        self.macro_path_is_include(&segments)
    }

    fn macro_path_is_include(&self, segments: &[String]) -> bool {
        let Some(last) = segments.last() else {
            return false;
        };
        if segments.len() == 1 {
            return last == "include" || self.include_aliases.contains(last);
        }
        if last == "include" {
            return true;
        }
        let prefix = &segments[..segments.len() - 1];
        let resolved = self.include_tables.resolve_module_paths_with_local_aliases(
            &self.file_key,
            &self.module_scope,
            prefix,
            Some(&self.module_aliases),
        );
        let enclosing_mod = strip_trailing_block_scopes(self.module_scope.clone());
        for key in resolved {
            if self
                .include_tables
                .exports_for_key(&key)
                .is_some_and(|exports| exports.contains(last))
            {
                return true;
            }
            // Audit 185 P1-1: a private ancestor `use std::include as go;`
            // is visible from descendant modules via `crate::go!`, `super::go!`,
            // `self::go!` (and deeper `super::super::go!`), even though it is
            // not publicly re-exported. Treat any resolved scope's
            // `include_aliases` as visible (fail-closed privacy
            // over-approximation) rather than restricting to the exact current
            // or enclosing module.
            if self
                .include_tables
                .state_for_scope(&key.0, &key.1)
                .is_some_and(|state| state.include_aliases.contains(last))
            {
                return true;
            }
            if key.0 == self.file_key
                && (key.1 == self.module_scope || key.1 == enclosing_mod)
                && self.include_aliases.contains(last)
            {
                return true;
            }
        }
        false
    }

    fn module_exports_for_prefix(&self, prefix: &[String]) -> BTreeSet<String> {
        let resolved = self.include_tables.resolve_module_paths_with_local_aliases(
            &self.file_key,
            &self.module_scope,
            prefix,
            Some(&self.module_aliases),
        );
        let mut exports = BTreeSet::new();
        for key in resolved {
            if let Some(state) = self.include_tables.state_for_scope(&key.0, &key.1) {
                exports.extend(state.exports.iter().cloned());
                // Audit 185 P1-1: glob/use visibility includes private
                // `include_aliases` in the target scope (fail-closed privacy
                // over-approximation) so `use super::*; go!("evil.inc")`
                // resolves a private ancestor alias.
                exports.extend(state.include_aliases.iter().cloned());
            }
            if key.0 == self.file_key && key.1 == self.module_scope {
                exports.extend(self.include_aliases.iter().cloned());
            }
        }
        exports
    }

    fn module_alias_exports_for_prefix(
        &self,
        prefix: &[String],
    ) -> BTreeMap<String, BTreeSet<IncludeModuleKey>> {
        let resolved = self.include_tables.resolve_module_paths_with_local_aliases(
            &self.file_key,
            &self.module_scope,
            prefix,
            Some(&self.module_aliases),
        );
        let mut out: BTreeMap<String, BTreeSet<IncludeModuleKey>> = BTreeMap::new();
        for key in resolved {
            let Some(state) = self.include_tables.state_for_scope(&key.0, &key.1) else {
                continue;
            };
            for (name, targets) in &state.exported_module_aliases {
                out.entry(name.clone())
                    .or_default()
                    .extend(targets.iter().cloned());
            }
            for (name, child_path) in &state.inline_children {
                out.entry(name.clone())
                    .or_default()
                    .insert((key.0.clone(), child_path.clone()));
            }
            for (name, file_targets) in &state.out_of_line_children {
                for file_target in file_targets {
                    out.entry(name.clone())
                        .or_default()
                        .insert((file_target.clone(), Vec::new()));
                }
            }
            if key.0 == self.file_key && key.1 == self.module_scope {
                for (name, targets) in &self.module_aliases {
                    out.entry(name.clone())
                        .or_default()
                        .extend(targets.iter().cloned());
                }
            }
        }
        out
    }

    fn prescan_include_aliases_from_items(&mut self, items: &[syn::Item]) {
        // Audit 158 P1-5: fixed point bounded by scope size so long reverse
        // chained aliases (`use std as a1; ... use a5::include as inc;`)
        // resolve regardless of declaration order, matching
        // `PurityVisitor::prescan_scope`. Non-convergence fails closed with an
        // unresolved edge (exit 2) instead of silently dropping the alias.
        let max_rounds = items.len().saturating_add(2).max(33);
        let mut converged = false;
        for _ in 0..max_rounds {
            let prev_inc = self.include_aliases.clone();
            let prev_roots = self.root_aliases.clone();
            let prev_mods = self.module_aliases.clone();
            for item in items {
                match item {
                    syn::Item::ExternCrate(ext) if !cfg_attrs_require_test(&ext.attrs) => {
                        let crate_name = ident_name(&ext.ident);
                        if matches!(crate_name.as_str(), "std" | "core") {
                            let bound = ext.rename.as_ref().map_or_else(
                                || crate_name.clone(),
                                |(_, rename)| ident_name(rename),
                            );
                            self.root_aliases.insert(bound, crate_name);
                        }
                    }
                    syn::Item::Use(use_item) if !cfg_attrs_require_test(&use_item.attrs) => {
                        self.register_include_use_tree(&use_item.tree, &[]);
                    }
                    _ => {}
                }
            }
            if self.include_aliases == prev_inc
                && self.root_aliases == prev_roots
                && self.module_aliases == prev_mods
            {
                converged = true;
                break;
            }
        }
        if !converged {
            let line = items.first().map_or(0, |item| item.span().start().line);
            self.push_unresolved(format!(
                "include alias resolution did not converge within {max_rounds} rounds at line {line}"
            ));
        }
    }

    fn prescan_include_aliases_from_stmts(&mut self, stmts: &[syn::Stmt]) {
        let items: Vec<syn::Item> = stmts
            .iter()
            .filter_map(|stmt| match stmt {
                syn::Stmt::Item(item) => Some(item.clone()),
                _ => None,
            })
            .collect();
        if !items.is_empty() {
            self.prescan_include_aliases_from_items(&items);
        }
    }

    fn register_include_use_tree(&mut self, tree: &syn::UseTree, prefix: &[String]) {
        match tree {
            syn::UseTree::Path(path) => {
                let mut next = prefix.to_vec();
                next.push(ident_name(&path.ident));
                self.register_include_use_tree(&path.tree, &next);
            }
            syn::UseTree::Name(name) => {
                let mut full = prefix.to_vec();
                let leaf = ident_name(&name.ident);
                full.push(leaf.clone());
                let bound = if leaf == "self" && full.len() >= 2 {
                    full[full.len() - 2].clone()
                } else {
                    leaf
                };
                self.record_include_use_leaf(&full, &bound);
            }
            syn::UseTree::Rename(rename) => {
                let mut full = prefix.to_vec();
                full.push(ident_name(&rename.ident));
                self.record_include_use_leaf(&full, &ident_name(&rename.rename));
            }
            syn::UseTree::Group(group) => {
                for item in &group.items {
                    self.register_include_use_tree(item, prefix);
                }
            }
            syn::UseTree::Glob(_) => {
                if !prefix.is_empty() {
                    let names = self.module_exports_for_prefix(prefix);
                    self.include_aliases.extend(names);
                    for (name, targets) in self.module_alias_exports_for_prefix(prefix) {
                        self.module_aliases.entry(name).or_default().extend(targets);
                    }
                }
            }
        }
    }

    fn record_include_use_leaf(&mut self, raw_segments: &[String], bound: &str) {
        let mut segments = raw_segments.to_vec();
        if segments.len() >= 2 && segments.last().is_some_and(|s| s == "self") {
            segments.pop();
        }
        let Some(first) = segments.first() else {
            return;
        };
        let resolved_root = self
            .root_aliases
            .get(first)
            .map_or(first.as_str(), String::as_str);
        if segments.len() == 1 && matches!(resolved_root, "std" | "core") {
            self.root_aliases
                .insert(bound.to_string(), resolved_root.to_string());
            return;
        }
        let last = segments.last().map(String::as_str);
        if matches!(resolved_root, "std" | "core") && last == Some("include") {
            self.include_aliases.insert(bound.to_string());
            return;
        }
        if let Some(last) = last
            && (last == "include" || self.include_aliases.contains(last))
            && (segments.len() == 1 || matches!(first.as_str(), "crate" | "self" | "super"))
        {
            self.include_aliases.insert(bound.to_string());
        }
        // Audit 167 P1-1: resolve `use m::go;` / `use crate::m::go as g;`
        // against module-scoped include macro exports (inline modules and
        // cross-file module export tables).
        if segments.len() >= 2
            && let Some(last) = segments.last()
        {
            let prefix = &segments[..segments.len() - 1];
            let exports = self.module_exports_for_prefix(prefix);
            if exports.contains(last) {
                self.include_aliases.insert(bound.to_string());
            }
        }
        // Audit 179 P1-2: record module rename/path aliases (`use crate::m as
        // alias;`, `use m as alias;`, `use a::b;`).
        let module_targets = self.include_tables.resolve_module_paths_with_local_aliases(
            &self.file_key,
            &self.module_scope,
            &segments,
            Some(&self.module_aliases),
        );
        if !module_targets.is_empty() {
            self.module_aliases
                .entry(bound.to_string())
                .or_default()
                .extend(module_targets);
        }
    }

    fn push_include_edge(&mut self, raw_path: &str) {
        let target = audit_relative_target(&self.include_base, raw_path);
        let ctx = if self.in_expr_or_stmt {
            IncludeContext::ExprOrStmt {}
        } else {
            IncludeContext::Item {}
        };
        self.edges.push(AuditEdge {
            target,
            gated: self.gate,
            target_force: true,
            explicit: true,
            unresolved: None,
            include_context: Some(ctx),
            mod_name: None,
        });
    }

    /// Record an explicit path attribute target found inside an opaque macro
    /// token stream (`#[path = "..."]` / `#[cfg_attr(..., path = "...")]`).
    fn push_macro_path_edge(&mut self, raw_path: &str) {
        let base = parent_dir_or_dot(&self.declaring);
        self.edges.push(AuditEdge {
            target: audit_relative_target(&base, raw_path),
            gated: self.gate,
            target_force: true,
            explicit: true,
            unresolved: None,
            include_context: None,
            mod_name: None,
        });
    }

    /// Record an unresolved explicit target that must fail closed (exit 2).
    fn push_unresolved(&mut self, detail: String) {
        self.edges.push(AuditEdge {
            target: String::new(),
            gated: self.gate,
            target_force: true,
            explicit: true,
            unresolved: Some(detail),
            include_context: None,
            mod_name: None,
        });
    }

    /// Scan one attribute meta chunk (`path = ...` or nested `cfg_attr(...)`).
    /// Audit 116 P1-4: only tokens in attribute context are modeled as
    /// `#[path]`; a non-literal value fails closed (unresolved), while
    /// ordinary macro payloads such as `some_macro! { path = "config.toml" }`
    /// are ignored.
    fn scan_attribute_entry(&mut self, trees: &[proc_macro2::TokenTree]) {
        let Some(proc_macro2::TokenTree::Ident(first)) = trees.first() else {
            return;
        };
        let name = normalize_ident(&first.to_string());
        if name == "path" {
            if matches!(
                trees.get(1),
                Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == '='
            ) {
                if let Some(value) = trees.get(2).and_then(token_literal_string) {
                    self.push_macro_path_edge(&value);
                } else {
                    let line = first.span().start().line;
                    self.push_unresolved(format!(
                        "path attribute at line {line} has an unresolved target expression"
                    ));
                }
            }
            return;
        }
        if name == "cfg_attr"
            && let Some(proc_macro2::TokenTree::Group(group)) = trees.get(1)
        {
            let inner: Vec<proc_macro2::TokenTree> = group.stream().into_iter().collect();
            for chunk in split_token_chunks(&inner).into_iter().skip(1) {
                if !chunk.is_empty() {
                    self.scan_attribute_entry(chunk);
                }
            }
        }
    }

    /// Scan only the RHS token sequences following `=>` in a `macro_rules!`
    /// definition (Audit 116 P1-4: LHS matcher patterns are not Rust items
    /// and must not be modeled as module/include edges).
    fn scan_macro_rules_rhs(&mut self, stream: &proc_macro2::TokenStream) {
        let tokens: Vec<proc_macro2::TokenTree> = stream.clone().into_iter().collect();
        let mut idx = 0usize;
        while idx < tokens.len() {
            if idx + 1 < tokens.len()
                && token_is_punct(&tokens[idx], '=')
                && token_is_punct(&tokens[idx + 1], '>')
            {
                let start = idx + 2;
                let mut end = tokens.len();
                let mut cursor = start;
                while cursor < tokens.len() {
                    if token_is_punct(&tokens[cursor], ';') {
                        end = cursor;
                        break;
                    }
                    cursor += 1;
                }
                let rhs: proc_macro2::TokenStream = tokens[start..end].iter().cloned().collect();
                self.scan_macro_tokens(&rhs, true);
                idx = if end < tokens.len() { end + 1 } else { end };
                continue;
            }
            idx += 1;
        }
    }

    /// Recursively scan an opaque macro token stream for nested `include!`
    /// invocations (`wrapper!(include!("evil.rs"))`, `cfg_if! { include!(..) }`)
    /// and attribute-context `#[path = "..."]` / `cfg_attr(..., path = "...")`
    /// tokens. Audit 101 P1-5/P1-6: unresolved include targets fail closed.
    /// Audit 158 P1-5: `use` / `extern crate` declarations buried in opaque
    /// macro tokens are parsed through `syn::ItemUse` / `ItemExternCrate` and
    /// resolved with the same order-independent fixed-point alias prescan as
    /// real items, so grouped `use std::{include as inc};`,
    /// `use std::{self as s};`, `extern crate std as s;`, and reverse-order
    /// alias chains cannot hide an aliased include!.
    /// Audit 185 P1-3: when this token stream is a `macro_rules!` expansion
    /// RHS that can bind an include alias (even through another module's
    /// `#[macro_use]` expansion), record an unresolved edge so cross-module
    /// `mk!(); go!("evil.rs")` cannot silently bypass the include audit.
    fn scan_macro_tokens(&mut self, stream: &proc_macro2::TokenStream, in_macro_rules_rhs: bool) {
        let mut include_items = Vec::new();
        if !collect_macro_include_items(stream, &mut include_items) {
            let line = stream
                .clone()
                .into_iter()
                .next()
                .map_or(0, |tree| tree.span().start().line);
            self.push_unresolved(format!(
                "macro token stream at line {line} exceeds the include-scan token budget"
            ));
            return;
        }
        if !include_items.is_empty() {
            if in_macro_rules_rhs {
                let existing_inc = self.include_aliases.clone();
                let mut generates_include_alias =
                    macro_items_may_bind_include_alias(&include_items, &existing_inc);
                if !generates_include_alias {
                    // Re-run the alias prescan from an empty include-alias set
                    // to detect aliases that this RHS itself binds (e.g.
                    // `use std::{self as s}; use s::include as inc;`), without
                    // mutating the surrounding scope.
                    let saved_inc = self.include_aliases.clone();
                    let saved_roots = self.root_aliases.clone();
                    let saved_mods = self.module_aliases.clone();
                    self.include_aliases.clear();
                    self.prescan_include_aliases_from_items(&include_items);
                    generates_include_alias = !self.include_aliases.is_empty()
                        || self.root_aliases != saved_roots
                        || self.module_aliases != saved_mods;
                    self.include_aliases = saved_inc;
                    self.root_aliases = saved_roots;
                    self.module_aliases = saved_mods;
                }
                if generates_include_alias {
                    let line = include_items
                        .first()
                        .map_or(0, |item| item.span().start().line);
                    self.push_unresolved(format!(
                        "include alias generated by macro_rules! expansion at line {line}"
                    ));
                }
            }
            self.prescan_include_aliases_from_items(&include_items);
        }
        self.scan_macro_tokens_inner(stream, in_macro_rules_rhs);
    }

    #[allow(clippy::too_many_lines)]
    fn scan_macro_tokens_inner(
        &mut self,
        stream: &proc_macro2::TokenStream,
        in_macro_rules_rhs: bool,
    ) {
        let trees: Vec<proc_macro2::TokenTree> = stream.clone().into_iter().collect();
        let mut i = 0usize;
        while i < trees.len() {
            if let proc_macro2::TokenTree::Group(group) = &trees[i] {
                self.scan_macro_tokens_inner(&group.stream(), in_macro_rules_rhs);
                i += 1;
                continue;
            }
            // Audit 185 P1-2: inside a `macro_rules!` RHS a metavariable used
            // as a macro path (`$m!($p)`, `$path::go!(...)`) is opaque to
            // static resolution; fail closed with an unresolved edge instead
            // of silently missing the expansion.
            if in_macro_rules_rhs
                && token_is_punct(&trees[i], '$')
                && matches!(trees.get(i + 1), Some(proc_macro2::TokenTree::Ident(_)))
            {
                let mut cursor = i + 2;
                while matches!(
                    trees.get(cursor),
                    Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == ':'
                ) && matches!(
                    trees.get(cursor + 1),
                    Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == ':'
                ) && matches!(
                    trees.get(cursor + 2),
                    Some(proc_macro2::TokenTree::Ident(_))
                ) {
                    cursor += 3;
                }
                if matches!(
                    trees.get(cursor),
                    Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == '!'
                ) {
                    let line = trees[i].span().start().line;
                    self.push_unresolved(format!(
                        "macro invocation via macro_rules metavariable at line {line}"
                    ));
                    i = cursor + 1;
                    continue;
                }
                i += 1;
                continue;
            }
            if token_is_punct(&trees[i], '#') {
                let mut j = i + 1;
                if matches!(
                    trees.get(j),
                    Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == '!'
                ) {
                    j += 1;
                }
                if let Some(proc_macro2::TokenTree::Group(group)) = trees.get(j)
                    && group.delimiter() == proc_macro2::Delimiter::Bracket
                {
                    let inner: Vec<proc_macro2::TokenTree> = group.stream().into_iter().collect();
                    for chunk in split_token_chunks(&inner) {
                        if !chunk.is_empty() {
                            self.scan_attribute_entry(chunk);
                        }
                    }
                    i = j + 1;
                    continue;
                }
                i += 1;
                continue;
            }
            if let proc_macro2::TokenTree::Ident(ident) = &trees[i] {
                let raw_ident = normalize_ident(&ident.to_string());
                // Audit 116 P1-4: nested `macro_rules! name { ... }` token
                // definitions scan only their RHS expansion sequences.
                if raw_ident == "macro_rules"
                    && matches!(
                        trees.get(i + 1),
                        Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == '!'
                    )
                {
                    let mut j = i + 2;
                    if matches!(trees.get(j), Some(proc_macro2::TokenTree::Ident(_))) {
                        j += 1;
                    }
                    if let Some(proc_macro2::TokenTree::Group(group)) = trees.get(j) {
                        self.scan_macro_rules_rhs(&group.stream());
                        i = j + 1;
                        continue;
                    }
                }
                let mut path_segments = vec![raw_ident];
                let mut j = i;
                loop {
                    let is_colon = |tree: Option<&proc_macro2::TokenTree>| matches!(tree, Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == ':');
                    if is_colon(trees.get(j + 1))
                        && is_colon(trees.get(j + 2))
                        && let Some(proc_macro2::TokenTree::Ident(next)) = trees.get(j + 3)
                    {
                        path_segments.push(normalize_ident(&next.to_string()));
                        j += 3;
                    } else {
                        break;
                    }
                }
                let is_bang = matches!(
                    trees.get(j + 1),
                    Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == '!'
                );
                if self.macro_path_is_include(&path_segments) && is_bang {
                    let line = ident.span().start().line;
                    if let Some(proc_macro2::TokenTree::Group(group)) = trees.get(j + 2) {
                        if let Some(path) = extract_include_tokens_path(group.stream()) {
                            self.push_include_edge(&path);
                        } else {
                            self.push_unresolved(format!(
                                "include! at line {line} has an unresolved target expression"
                            ));
                        }
                    } else {
                        self.push_unresolved(format!(
                            "include! at line {line} has no target argument"
                        ));
                    }
                }
                i = j + 1;
                continue;
            }
            i += 1;
        }
    }
}

/// Maximum total token-tree nodes inspected while collecting `use` /
/// `extern crate` declarations from one opaque macro token stream
/// (Audit 167 P1-3). Exceeding the budget fails closed as an unresolved edge
/// instead of allowing adversarial token floods to consume unbounded work.
const MAX_MACRO_INCLUDE_SCAN_TOKENS: usize = 65_536;

/// Collect `use` (`syn::ItemUse`) and `extern crate` (`syn::ItemExternCrate`)
/// declarations found anywhere inside an opaque macro token stream (Audit 158
/// P1-5). Parses through `parse2_guarded` so token nesting/chain guards apply
/// before `syn::parse2`, and skips `macro_rules!` matcher (LHS) token sequences
/// just like the main scanner.
///
/// Returns `false` when the token-count budget is exceeded so the caller can
/// fail closed.
///
/// Audit 167 P1-3: the terminator `;` search uses a single monotone cursor per
/// token list (every token is scanned at most once) instead of rescanning the
/// remaining token suffix for every `use`, eliminating the O(N²) adversarial
/// worst case. When no `;` remains after a `use`, a short trailing declaration
/// is still parsed with a synthetic `;`; a long unterminated token tail is
/// skipped in O(1) instead of feeding an invalid repeated-`use` stream to
/// `syn::parse2`.
fn collect_macro_include_items(
    stream: &proc_macro2::TokenStream,
    items: &mut Vec<syn::Item>,
) -> bool {
    let mut stack: Vec<Vec<proc_macro2::TokenTree>> = vec![stream.clone().into_iter().collect()];
    let mut token_budget = 0usize;
    while let Some(trees) = stack.pop() {
        token_budget = token_budget.saturating_add(trees.len());
        if token_budget > MAX_MACRO_INCLUDE_SCAN_TOKENS {
            return false;
        }
        let mut i = 0usize;
        // Monotone positions of the next `;` in this token list. `semi_cursor`
        // only moves forward, so the total scanning work over all `use` items
        // in one list is linear in the token count.
        let mut semi_cursor = 0usize;
        let mut next_semi: Option<usize> = None;
        while i < trees.len() {
            match &trees[i] {
                proc_macro2::TokenTree::Group(group) => {
                    stack.push(group.stream().into_iter().collect());
                    i += 1;
                    continue;
                }
                proc_macro2::TokenTree::Ident(ident) => {
                    let raw_ident = normalize_ident(&ident.to_string());
                    let is_extern_crate = raw_ident == "extern"
                        && matches!(
                            trees.get(i + 1),
                            Some(proc_macro2::TokenTree::Ident(next))
                                if normalize_ident(&next.to_string()) == "crate"
                        );
                    if raw_ident == "use" || is_extern_crate {
                        let search_from = i + 1;
                        if next_semi.is_none_or(|semi| semi < search_from) {
                            semi_cursor = semi_cursor.max(search_from);
                            next_semi = None;
                            while semi_cursor < trees.len() {
                                if token_is_punct(&trees[semi_cursor], ';') {
                                    next_semi = Some(semi_cursor);
                                    break;
                                }
                                semi_cursor += 1;
                            }
                        }
                        let (end, next) = if let Some(semi) = next_semi {
                            (semi, semi + 1)
                        } else {
                            if trees.len().saturating_sub(i) > 64 {
                                break;
                            }
                            (trees.len(), trees.len())
                        };
                        parse_macro_include_item(&raw_ident, &trees, i, end, items);
                        i = next;
                        continue;
                    }
                    if raw_ident == "macro_rules"
                        && matches!(
                            trees.get(i + 1),
                            Some(proc_macro2::TokenTree::Punct(p)) if p.as_char() == '!'
                        )
                    {
                        let mut j = i + 2;
                        if matches!(trees.get(j), Some(proc_macro2::TokenTree::Ident(_))) {
                            j += 1;
                        }
                        if let Some(proc_macro2::TokenTree::Group(group)) = trees.get(j) {
                            collect_macro_rules_include_rhs(group, &mut stack);
                            i = j + 1;
                            continue;
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    true
}

fn parse_macro_include_item(
    raw_ident: &str,
    trees: &[proc_macro2::TokenTree],
    start: usize,
    end: usize,
    items: &mut Vec<syn::Item>,
) {
    let mut item_tokens: Vec<proc_macro2::TokenTree> = trees[start..end].to_vec();
    if end < trees.len() {
        item_tokens.push(trees[end].clone());
    } else {
        item_tokens.push(proc_macro2::TokenTree::Punct(proc_macro2::Punct::new(
            ';',
            proc_macro2::Spacing::Alone,
        )));
    }
    let item_stream: proc_macro2::TokenStream = item_tokens.into_iter().collect();
    if raw_ident == "use" {
        if let Ok(use_item) = parse2_guarded::<syn::ItemUse>(item_stream) {
            items.push(syn::Item::Use(use_item));
        }
    } else if let Ok(ext_item) = parse2_guarded::<syn::ItemExternCrate>(item_stream) {
        items.push(syn::Item::ExternCrate(ext_item));
    }
}

fn collect_macro_rules_include_rhs(
    group: &proc_macro2::Group,
    stack: &mut Vec<Vec<proc_macro2::TokenTree>>,
) {
    let inner: Vec<proc_macro2::TokenTree> = group.stream().into_iter().collect();
    let mut idx = 0usize;
    while idx < inner.len() {
        if idx + 1 < inner.len()
            && token_is_punct(&inner[idx], '=')
            && token_is_punct(&inner[idx + 1], '>')
        {
            let start = idx + 2;
            let mut end = inner.len();
            let mut cursor = start;
            while cursor < inner.len() {
                if token_is_punct(&inner[cursor], ';') {
                    end = cursor;
                    break;
                }
                cursor += 1;
            }
            stack.push(inner[start..end].to_vec());
            idx = if end < inner.len() { end + 1 } else { end };
            continue;
        }
        idx += 1;
    }
}

impl<'ast> Visit<'ast> for AuditEdgeVisitor<'_> {
    fn visit_item(&mut self, node: &'ast syn::Item) {
        if let syn::Item::Mod(module) = node {
            let ctx = self.current_ctx();
            let scope = AuditModWalkScope {
                module_scope: &self.module_scope,
                file_key: &self.file_key,
                include_tables: self.include_tables,
            };
            walk_audit_mod(
                module,
                &ctx,
                &self.include_aliases,
                &self.root_aliases,
                &scope,
                self.edges,
            );
            return;
        }
        let saved = self.gate;
        if cfg_attrs_require_test(item_attrs(node)) {
            self.gate = true;
        }
        if let syn::Item::Macro(macro_item) = node
            && macro_item.ident.is_some()
        {
            // Audit 116 P1-4: `macro_rules!` definitions are scanned only on
            // their RHS token sequences after `=>`; LHS matchers are patterns,
            // not expandable module/include edges.
            self.scan_macro_rules_rhs(&macro_item.mac.tokens);
            self.gate = saved;
            return;
        }
        visit::visit_item(self, node);
        self.gate = saved;
    }

    fn visit_block(&mut self, node: &'ast syn::Block) {
        let saved_inc = self.include_aliases.clone();
        let saved_roots = self.root_aliases.clone();
        let saved_mods = self.module_aliases.clone();
        let saved_scope_len = self.module_scope.len();
        self.module_scope.push(block_scope_segment(node));
        if self
            .include_tables
            .contains_scope(&self.file_key, &self.module_scope)
        {
            self.seed_from_include_tables();
        } else {
            self.module_scope.truncate(saved_scope_len);
        }
        self.prescan_include_aliases_from_stmts(&node.stmts);
        visit::visit_block(self, node);
        self.module_scope.truncate(saved_scope_len);
        self.include_aliases = saved_inc;
        self.root_aliases = saved_roots;
        self.module_aliases = saved_mods;
    }

    fn visit_stmt(&mut self, node: &'ast syn::Stmt) {
        let saved = self.gate;
        let saved_ctx = self.in_expr_or_stmt;
        if cfg_attrs_require_test(stmt_attrs(node)) {
            self.gate = true;
        }
        if !matches!(node, syn::Stmt::Item(_)) {
            self.in_expr_or_stmt = true;
        }
        visit::visit_stmt(self, node);
        self.gate = saved;
        self.in_expr_or_stmt = saved_ctx;
    }

    fn visit_expr(&mut self, node: &'ast syn::Expr) {
        let saved = self.gate;
        let saved_ctx = self.in_expr_or_stmt;
        if cfg_attrs_require_test(expr_attrs(node)) {
            self.gate = true;
        }
        self.in_expr_or_stmt = true;
        visit::visit_expr(self, node);
        self.gate = saved;
        self.in_expr_or_stmt = saved_ctx;
    }

    fn visit_macro(&mut self, node: &'ast syn::Macro) {
        if self.is_include_macro_in_scope(node) {
            if let Some(path) = extract_include_tokens_path(node.tokens.clone()) {
                self.push_include_edge(&path);
            } else {
                let line = node
                    .path
                    .segments
                    .first()
                    .map_or(0, |segment| segment.ident.span().start().line);
                self.push_unresolved(format!(
                    "include! at line {line} has an unresolved target expression"
                ));
            }
        }
        self.scan_macro_tokens(&node.tokens, false);
        visit::visit_macro(self, node);
    }
}

/// Scope/tables passed through recursive inline-module edge walking.
struct AuditModWalkScope<'a> {
    module_scope: &'a [String],
    file_key: &'a str,
    include_tables: &'a IncludeExportTables,
}

fn inline_mod_bases(
    ctx: &AuditDeclCtx,
    fs_name: &str,
    direct_path: Option<&String>,
    explicit_paths: &[String],
) -> Vec<PathBuf> {
    let default_base = if ctx.force_parent {
        parent_dir_or_dot(&ctx.declaring).join(fs_name)
    } else {
        audit_module_directory(&ctx.declaring, &ctx.root_abs).join(fs_name)
    };
    let parent = parent_dir_or_dot(&ctx.declaring);
    let mut bases: Vec<PathBuf> = Vec::new();
    for attr_path in explicit_paths {
        let attr_slash = attr_path.replace('\\', "/");
        let attr = Path::new(&attr_slash);
        let joined = if attr.is_absolute() {
            audit_abs_path(attr)
        } else {
            audit_abs_path(&parent.join(attr))
        };
        if !bases.contains(&joined) {
            bases.push(joined);
        }
    }
    if direct_path.is_none() && !bases.contains(&default_base) {
        bases.push(default_base);
    }
    bases
}

/// Recursively enumerate module/include edges from one `syn::ItemMod`.
/// Out-of-line declarations emit resolved candidate keys for every direct
/// `#[path]` and `cfg_attr(..., path = ...)` branch plus the conventional
/// pathless candidates; inline blocks recurse into ALL body items (modules,
/// functions, local modules, macros) with each possible declaring base.
fn walk_audit_mod(
    module: &syn::ItemMod,
    ctx: &AuditDeclCtx,
    parent_include_aliases: &BTreeSet<String>,
    parent_root_aliases: &BTreeMap<String, String>,
    scope: &AuditModWalkScope<'_>,
    edges: &mut Vec<AuditEdge>,
) {
    let gate = ctx.test_stack || cfg_attrs_require_test(&module.attrs);
    let name = module.ident.to_string();
    let norm_name = ident_name(&module.ident);
    let direct_path = path_attr_value(&module.attrs);
    let cfg_paths = cfg_attr_path_values(&module.attrs);
    let mut explicit_paths = Vec::new();
    if let Some(direct) = &direct_path {
        explicit_paths.push(direct.clone());
    }
    explicit_paths.extend(cfg_paths);
    match &module.content {
        None => {
            if !explicit_paths.is_empty() {
                let parent = parent_dir_or_dot(&ctx.declaring);
                for attr_path in &explicit_paths {
                    edges.push(AuditEdge {
                        target: audit_relative_target(&parent, attr_path),
                        gated: gate,
                        target_force: true,
                        explicit: true,
                        unresolved: None,
                        include_context: None,
                        mod_name: Some(norm_name.clone()),
                    });
                }
            }
            // A direct `#[path]` replaces default resolution; cfg_attr paths
            // are conditional so the pathless default branch is also modeled
            // as production-reachable.
            if direct_path.is_none() {
                for candidate in resolve_audit_mod_candidates(
                    &ctx.declaring,
                    &name,
                    ctx.force_parent,
                    &ctx.root_abs,
                ) {
                    edges.push(AuditEdge {
                        target: candidate,
                        gated: gate,
                        target_force: false,
                        explicit: false,
                        unresolved: None,
                        include_context: None,
                        mod_name: Some(norm_name.clone()),
                    });
                }
            }
        }
        Some((_brace, items)) => {
            let fs_name = module_fs_name(&name);
            for base in inline_mod_bases(ctx, fs_name, direct_path.as_ref(), &explicit_paths) {
                let child_ctx = AuditDeclCtx {
                    declaring: base.join("mod.rs"),
                    force_parent: false,
                    test_stack: gate,
                    root_abs: ctx.root_abs.clone(),
                    include_base: ctx.include_base.clone(),
                };
                let mut child_scope = scope.module_scope.to_vec();
                child_scope.push(norm_name.clone());
                let mut visitor = AuditEdgeVisitor {
                    declaring: child_ctx.declaring.clone(),
                    force_parent: child_ctx.force_parent,
                    root_abs: child_ctx.root_abs.clone(),
                    include_base: child_ctx.include_base.clone(),
                    gate,
                    in_expr_or_stmt: false,
                    include_aliases: parent_include_aliases.clone(),
                    root_aliases: parent_root_aliases.clone(),
                    module_aliases: BTreeMap::new(),
                    file_key: scope.file_key.to_string(),
                    module_scope: child_scope,
                    include_tables: scope.include_tables,
                    edges,
                };
                visitor.seed_from_include_tables();
                visitor.prescan_include_aliases_from_items(items);
                for item in items {
                    visitor.visit_item(item);
                }
            }
        }
    }
}

/// Enumerate the outgoing module/include edges of one physical file under a
/// specific `force_parent` state (R6 P2-4). The state graph is keyed by
/// `(absolute file key, force_parent)`.
fn collect_audit_state_edges(
    key: &str,
    force_parent: bool,
    parsed: &BTreeMap<String, syn::File>,
    root_for: &BTreeMap<String, PathBuf>,
    include_tables: &IncludeExportTables,
) -> Vec<AuditEdge> {
    let Some(file) = parsed.get(key) else {
        return Vec::new();
    };
    let declaring = PathBuf::from(key);
    let root_abs = root_for
        .get(key)
        .cloned()
        .unwrap_or_else(|| parent_dir_or_dot(&declaring));
    let include_base = parent_dir_or_dot(&declaring);
    let mut edges = Vec::new();
    let fallback_tables;
    let tables = if include_tables.contains_file(key) {
        include_tables
    } else {
        fallback_tables = IncludeExportTables::build(parsed, root_for);
        &fallback_tables
    };
    let mut visitor = AuditEdgeVisitor {
        declaring,
        force_parent,
        root_abs,
        include_base,
        gate: false,
        in_expr_or_stmt: false,
        include_aliases: BTreeSet::new(),
        root_aliases: BTreeMap::new(),
        module_aliases: BTreeMap::new(),
        file_key: key.to_string(),
        module_scope: Vec::new(),
        include_tables: tables,
        edges: &mut edges,
    };
    visitor.seed_from_include_tables();
    visitor.prescan_include_aliases_from_items(&file.items);
    for item in &file.items {
        visitor.visit_item(item);
    }
    if let Some(detail) = &tables.solver_failure {
        edges.push(AuditEdge {
            target: String::new(),
            gated: false,
            target_force: true,
            explicit: true,
            unresolved: Some(detail.clone()),
            include_context: None,
            mod_name: None,
        });
    }
    edges
}

/// Insert one test-tree seed state into the tree set and the BFS queue.
fn seed_audit_test_state(
    tree: &mut BTreeSet<String>,
    queued: &mut BTreeSet<(String, bool)>,
    queue: &mut VecDeque<(String, bool)>,
    key: String,
    force: bool,
) {
    tree.insert(key.clone());
    if queued.insert((key.clone(), force)) {
        queue.push_back((key, force));
    }
}

/// Compute the set of ABSOLUTE slash keys of collected file paths that belong
/// to the test tree and must be excluded from the production purity audit
/// (R4 P2-5; R5 P2-2/P2-3 rewrite).
///
/// The walk is AST-driven and absolute-keyed:
/// 1. phase 1a seeds every cumulative-gated out-of-line edge found by scanning
///    PRODUCTION-reached files under only the force mode(s) the production BFS
///    actually reached (including predicates accumulated through nested inline
///    blocks), then drains the test queue over ALL outgoing edges;
/// 2. phase 1b handles files carrying an inner `#![cfg(test)]` marker: a file
///    already in the test tree (e.g. an explicit-`#[path]` loader entered via
///    a gated edge under its correct `target_force`) is skipped so its wrong
///    alternate force state is never scanned; a production-reached marker
///    file is seeded only under its recorded force mode(s); an unreached
///    marker orphan is deferred to phase 2;
/// 3. phase 2 handles true orphans (parsed files absent from both the
///    production reachability set and the phase-1 closure): inner-test orphan
///    KEYS are seeded themselves under exactly one force mode (an incoming
///    explicit-`#[path]` force wins, otherwise the R5 default
///    `force=false` stem/`mod.rs` scan), and gated edges declared by orphan
///    files seed their targets with the edge's own force; the queue is then
///    drained again;
/// 4. production reachability is computed from the audited crate roots
///    (`<root>/lib.rs`/`main.rs` and `bin/...` targets) over non-test edges;
///    a file is excluded ONLY when it is in the test tree and NOT
///    production-reachable, so a file shared by a test edge and a production
///    edge stays audited.
///
/// `cfg_attr` is never treated as a test gate, and `cfg(not(...))` /
/// `any(test, ...)` are classified per the R5 `cfg_requires_test` contract.
/// Files without any test marker — including `tests.rs` and `tests/evil.rs`
/// at the crate root — remain audited.
#[cfg(test)]
fn cfg_test_excluded_paths(files: &[PathBuf], roots: &[PathBuf]) -> BTreeSet<String> {
    let mut parsed: BTreeMap<String, syn::File> = BTreeMap::new();
    for path in files {
        let key = audit_abs_key(path);
        let path_text = path.to_string_lossy();
        let Ok(src) = read_regular_file_bounded(&path_text) else {
            continue;
        };
        let Ok(file) = spawn_check::parse_rust_source(&path_text, &src) else {
            continue;
        };
        parsed.insert(key, file);
    }
    cfg_test_excluded_paths_parsed(files, roots, &parsed)
}

#[allow(clippy::too_many_lines)]
fn cfg_test_excluded_paths_parsed(
    files: &[PathBuf],
    roots: &[PathBuf],
    parsed: &BTreeMap<String, syn::File>,
) -> BTreeSet<String> {
    let root_abs: Vec<PathBuf> = roots.iter().map(|root| audit_abs_path(root)).collect();

    // Codex High R14 P2-3: the CLI accepts either the conventional source
    // directory (`audit-core crates/spawn-core/src`) or the crate directory
    // (`audit-core crates/spawn-core`). Module resolution for a key needs the
    // deepest TARGET-ROOT BASE directory that contains it: for a crate dir
    // `<crate>` the Cargo source base is `<crate>/src`, so
    // `<crate>/src/lib.rs` strips to `lib.rs`, `<crate>/src/main.rs` to
    // `main.rs`, `<crate>/src/bin/tool.rs` to `bin/tool.rs`, and
    // `<crate>/src/bin/tool/main.rs` to `bin/tool/main.rs` — all recognized
    // by [`audit_is_src_target_root`]. Mapping every key to the bare supplied
    // crate root made `audit_module_directory` fall back to the stem directory
    // (`<crate>/src/lib/...`), so a plain production `mod helper;` in
    // `src/lib.rs` missed `src/helper.rs` and a test-only alias could wrongly
    // exclude the shared production file. A bare `.rs` file argument maps to
    // its parent directory.
    let mut effective_roots: Vec<PathBuf> = Vec::new();
    for root in &root_abs {
        if root.is_file() {
            effective_roots.push(parent_dir_or_dot(root));
        } else {
            effective_roots.push(root.clone());
            effective_roots.push(root.join("src"));
        }
    }

    let keys: Vec<String> = files.iter().map(|path| audit_abs_key(path)).collect();
    let collected: BTreeSet<String> = keys.iter().cloned().collect();

    // R6 P2-4: the module graph is a STATE graph keyed by
    // `(file_key, force_parent)`. A physical file can be reached both through a
    // pathless `mod` (stem/`mod.rs` child resolution, force=false) and through
    // an explicit `#[path = ".../foo.rs"]` edge (parent-directory resolution,
    // force=true); its outgoing pathless edges differ between the two states.
    // Edge emission is lazy via `collect_audit_state_edges`.
    let mut root_for: BTreeMap<String, PathBuf> = BTreeMap::new();
    for key in &keys {
        let declaring = PathBuf::from(key);
        let root = effective_roots
            .iter()
            .filter(|root| declaring.starts_with(root))
            .max_by_key(|root| root.components().count())
            .cloned()
            .unwrap_or_else(|| parent_dir_or_dot(&declaring));
        root_for.insert(key.clone(), root);
    }
    let include_tables = IncludeExportTables::build(parsed, &root_for);

    // Production reachability from the audited crate roots over non-test edges.
    // Both `<root>/lib.rs` (root is the `src` dir) and
    // `<root>/src/lib.rs` (root is the crate dir) are seeded, plus the
    // `bin/...` target spellings under either base. Queue states carry the
    // target's force-parent mode so explicitly-`#[path]`-loaded files expand
    // their children with the correct resolution rule.
    let mut prod_reachable: BTreeSet<String> = BTreeSet::new();
    let mut prod_queued: BTreeSet<(String, bool)> = BTreeSet::new();
    let mut prod_queue: VecDeque<(String, bool)> = VecDeque::new();
    for root in &root_abs {
        for base in [root.clone(), root.join("src")] {
            for key in &collected {
                let path = Path::new(key);
                if let Ok(rel) = path.strip_prefix(&base) {
                    let rel_slash = rel.to_string_lossy().replace('\\', "/");
                    if audit_is_src_target_root(&rel_slash) {
                        prod_reachable.insert(key.clone());
                        if prod_queued.insert((key.clone(), false)) {
                            prod_queue.push_back((key.clone(), false));
                        }
                    }
                }
            }
        }
    }
    while let Some((from, force)) = prod_queue.pop_front() {
        let edges = collect_audit_state_edges(&from, force, parsed, &root_for, &include_tables);
        for edge in edges {
            if edge.gated || !collected.contains(&edge.target) {
                continue;
            }
            prod_reachable.insert(edge.target.clone());
            let state = (edge.target.clone(), edge.target_force);
            if prod_queued.insert(state) {
                prod_queue.push_back((edge.target, edge.target_force));
            }
        }
    }

    // R7 P2-2: the force modes under which each parsed file is actually
    // reached by the PRODUCTION BFS. A file loaded only through an explicit
    // `#[path]` edge exists in `prod_queued` solely as `(key, true)`; its
    // pathless child edges must therefore be seeded only under the
    // force-parent state. Scanning the default `force=false` state for every
    // file used to resolve such a file's `#[cfg(test)] mod helper;` against
    // the stem directory (`custom/loader/helper.rs`) and falsely excluded an
    // unrelated production file at that stem path. Files absent from
    // `prod_queued` (orphans / test-only entries) keep the R5 default
    // `force=false` seed scan.
    let mut reached_forces_for_file: BTreeMap<String, BTreeSet<bool>> = BTreeMap::new();
    for (key, force) in &prod_queued {
        reached_forces_for_file
            .entry(key.clone())
            .or_default()
            .insert(*force);
    }

    // Test-tree seeding is split into phase 1a/1b and phase 2 (Codex High
    // R9 P2-2; Codex High R10 P2-1 restructure).
    //
    // Phase 1a seeds CUMULATIVE-GATED EDGE TARGETS only from the exact force
    // mode(s) the PRODUCTION BFS recorded in `reached_forces_for_file`, then
    // drains the queue to completion. A gated explicit-`#[path]` loader such
    // as `#[cfg(test)] #[path = "custom/loader.rs"] mod loader;` enters the
    // tree as `(loader, target_force=true)` and expands its own pathless
    // children under the parent-directory rule ONLY — never via the wrong
    // `force=false` stem scan that would resolve `mod helper;` to an
    // unrelated `custom/loader/helper.rs` decoy.
    let mut test_tree: BTreeSet<String> = BTreeSet::new();
    let mut test_queued: BTreeSet<(String, bool)> = BTreeSet::new();
    let mut test_queue: VecDeque<(String, bool)> = VecDeque::new();
    for (key, modes) in &reached_forces_for_file {
        for force in modes.iter().copied() {
            for edge in collect_audit_state_edges(key, force, parsed, &root_for, &include_tables) {
                if edge.gated && collected.contains(&edge.target) {
                    seed_audit_test_state(
                        &mut test_tree,
                        &mut test_queued,
                        &mut test_queue,
                        edge.target.clone(),
                        edge.target_force,
                    );
                }
            }
        }
    }
    drain_audit_test_queue(
        &mut test_tree,
        &mut test_queued,
        &mut test_queue,
        parsed,
        &root_for,
        &include_tables,
        &collected,
    );

    // Phase 1b handles files that themselves carry a file-level inner
    // `#![cfg(test)]` marker. The R9 code seeded EVERY such file under BOTH
    // force modes before edge expansion; that double seed is the R10 P2-1
    // hole: an inner-test explicit loader already entered the tree through
    // phase 1a as `(loader, true)`, and the extra `(loader, false)` state
    // ran the stem resolution and falsely excluded the
    // `custom/loader/helper.rs` decoy. The corrected rules:
    //   * already in the test tree (e.g. reached via a gated edge under the
    //     correct force) -> skip entirely, never add the alternate mode;
    //   * production-reached under recorded mode(s) -> seed the KEY only
    //     under those exact modes;
    //   * unreached inner-test orphan -> defer to phase 2, which honors an
    //     incoming explicit `#[path]` force before the default `force=false`.
    for (key, file) in parsed {
        if !file_has_inner_cfg_test(file) {
            continue;
        }
        if test_tree.contains(key) {
            continue;
        }
        if let Some(modes) = reached_forces_for_file.get(key) {
            for force in modes.iter().copied() {
                seed_audit_test_state(
                    &mut test_tree,
                    &mut test_queued,
                    &mut test_queue,
                    key.clone(),
                    force,
                );
            }
        }
    }
    drain_audit_test_queue(
        &mut test_tree,
        &mut test_queued,
        &mut test_queue,
        parsed,
        &root_for,
        &include_tables,
        &collected,
    );

    // Phase 2 covers TRUE orphans: parsed files that neither the production
    // BFS nor the phase-1 test closure reached. Two seed kinds are handled:
    //   (a) orphan KEYS carrying a file-level inner `#![cfg(test)]` marker
    //       (deferred from phase 1b) are seeded themselves under EXACTLY ONE
    //       force mode -- an incoming explicit `#[path]` edge forces
    //       parent-directory expansion (`true`); otherwise the R5 default
    //       `force=false` stem/`mod.rs` scan applies. They must never be
    //       seeded under both modes (the R10 P2-1 decoy hole);
    //   (b) gated edges declared by orphan files (e.g. an outer
    //       `#[cfg(test)] mod helper;` on an otherwise unmarked orphan root)
    //       seed their targets under the edge's own `target_force`, preserving
    //       the R9 phase-2 incoming-force behavior.
    let phase2: BTreeSet<String> = parsed
        .keys()
        .filter(|key| !prod_reachable.contains(*key) && !test_tree.contains(*key))
        .cloned()
        .collect();
    // Codex High R11 (Finding 4) / Codex High R12 (Finding 5): discover the
    // incoming force-parent modes of phase-2 orphans with a STATE WORKLIST
    // that propagates upgraded `target_force=true` states across MULTI-HOP
    // explicit-`#[path]` chains. The R10 single-pass scan only evaluated
    // every orphan under `force=false` and recorded direct explicit-true
    // edges; a chain `orphan.rs --#[path=custom/loader.rs]--> loader.rs
    // --inline mod inner { #[path="leaf.rs"] }--> custom/inner/leaf.rs`
    // never re-scanned the loader under `force=true`, so the nested explicit
    // leaf resolved against the wrong stem directory
    // (`custom/loader/inner/leaf.rs`, absent) and the inner-`#![cfg(test)]`
    // leaf was seeded under `force=false`, which expanded its pathless
    // `mod helper;` to the stem decoy `custom/inner/leaf/helper.rs` while
    // missing the real `custom/inner/helper.rs`.
    //
    // Codex High R12 Finding 5: the resolver returns ONE unified map used by
    // BOTH Phase-2 seeding passes below. The old split `incoming` (used for
    // inner-`#![cfg(test)]` key seeding) vs `active_modes` (used for gated
    // edge scans) maps could diverge on an oscillating cyclic graph, so the
    // two passes resolved the same orphan's children against different
    // directories.
    let active_modes = discover_phase2_incoming_forces(&phase2, parsed, &root_for, &include_tables);
    // (a) Inner-`#![cfg(test)]` orphan keys enter the test tree as their own
    // seed state under the resolved force mode(s) from the SAME unified map
    // that pass (b) scans.
    for key in &phase2 {
        let Some(file) = parsed.get(key) else {
            continue;
        };
        if !file_has_inner_cfg_test(file) {
            continue;
        }
        let seed_modes = active_modes
            .get(key)
            .cloned()
            .unwrap_or_else(|| BTreeSet::from([false]));
        for force in seed_modes {
            seed_audit_test_state(
                &mut test_tree,
                &mut test_queued,
                &mut test_queue,
                key.clone(),
                force,
            );
        }
    }
    // (b) Gated edges from orphan files seed their edge targets. Evaluated
    // over the EXACT SAME converged/resolved `active_modes` map as (a)
    // (Codex High R12 Finding 5); phantom states discarded by the fixed
    // point never scan edges and never seed a stem-relative decoy helper.
    for (key, seed_modes) in &active_modes {
        for force in seed_modes.iter().copied() {
            for edge in collect_audit_state_edges(key, force, parsed, &root_for, &include_tables) {
                if edge.gated && collected.contains(&edge.target) {
                    seed_audit_test_state(
                        &mut test_tree,
                        &mut test_queued,
                        &mut test_queue,
                        edge.target.clone(),
                        edge.target_force,
                    );
                }
            }
        }
    }
    drain_audit_test_queue(
        &mut test_tree,
        &mut test_queued,
        &mut test_queue,
        parsed,
        &root_for,
        &include_tables,
        &collected,
    );

    // Exclude only test-tree files that no production route reaches.
    test_tree
        .into_iter()
        .filter(|key| !prod_reachable.contains(key))
        .collect()
}

/// Maximum number of mode-mask flips applied to one phase-2 node by the
/// incremental solver. The cap is EVEN so the documented two-state oscillation
/// gadget (`A/{false}` <-> `A/{true}` via a self-referential `#[path]` edge)
/// lands back on its initial S0 mask `{false}` after exactly eight flips; the
/// ninth mismatch is left un-enqueued and the worklist drains deterministically.
const MAX_PHASE2_NODE_FLIPS: u8 = 8;

/// Cached edge lists for one phase-2 node: slot `0` is the force-`false`
/// scan, slot `1` the force-`true` scan.
type Phase2EdgeCacheSlots = [Option<Vec<(usize, bool)>>; 2];

/// Cached phase-2 edge list for one `(node, force)` scan state. The provider
/// is invoked at most once per slot, so a graph of `N` nodes collects audit
/// edges at most `2N` times (Codex High R14 P2-4 replaces the old whole-map
/// re-walk with `visited_states` that re-collected every state each iteration).
fn phase2_cached_edges<'a>(
    cache: &'a mut [Phase2EdgeCacheSlots],
    node: usize,
    force: bool,
    collect: &mut impl FnMut(usize, bool) -> Vec<(usize, bool)>,
) -> &'a Vec<(usize, bool)> {
    let slot = &mut cache[node][usize::from(force)];
    if slot.is_none() {
        *slot = Some(collect(node, force));
    }
    slot.as_ref().expect("the slot was just populated")
}

/// Derive the desired active-mode bitmask for one node from its active
/// incoming contribution refcounts. Bit `0` is force `false`, bit `1` is
/// force `true`; with no active incoming contribution the R5 default scan
/// `{false}` (mask `1`) applies.
fn phase2_desired_mask(in_count: &[usize; 2]) -> u8 {
    let mut mask = 0u8;
    if in_count[0] > 0 {
        mask |= 1;
    }
    if in_count[1] > 0 {
        mask |= 2;
    }
    if mask == 0 {
        mask = 1;
    }
    mask
}

/// Linear refcounted bitmask worklist for the phase-2 force fixed point
/// (Codex High R14 P2-4).
///
/// `nodes` are compact `0..n` ids in deterministic `BTreeSet` key order and
/// `collect_edges(node, force)` returns the phase-2-target edges of scanning
/// that node's file under the given force mode as
/// `(target_node, target_force)` pairs. Each `(node, force)` edge list is
/// cached at most once.
///
/// `mode[node]` is the currently APPLIED active-mode mask (initially `1`,
/// i.e. every node starts scanned under `{false}`). `in_count[node][g]` counts
/// active incoming edges whose target force bit is `g`; a source state is
/// active exactly when its bit is set in its node's mask. Nodes whose applied
/// mask differs from [`phase2_desired_mask`] sit in a dedup `VecDeque`; on
/// pop the mask is recomputed and, when the per-node flip cap is not reached,
/// replaced with the desired mask while the edge contributions of the newly
/// activated/deactivated source states are delta-applied to the refcounts.
/// Every edge target whose desired mask may have changed is enqueued. The
/// returned `Vec<u8>` is the final applied mask per node.
fn solve_phase2_mode_masks(
    n: usize,
    mut collect_edges: impl FnMut(usize, bool) -> Vec<(usize, bool)>,
) -> Vec<u8> {
    let mut cache: Vec<Phase2EdgeCacheSlots> = (0..n).map(|_| [None, None]).collect();
    let mut mode = vec![1u8; n];
    let mut in_count = vec![[0usize; 2]; n];
    let mut flips = vec![0u8; n];
    let mut queued = vec![false; n];
    let mut queue: VecDeque<usize> = VecDeque::new();

    // The initial applied map is every node at `{false}`; seed the refcounts
    // from exactly those active false states (one cached collection per node).
    for node in 0..n {
        let edges = phase2_cached_edges(&mut cache, node, false, &mut collect_edges);
        for (target, force_bit) in edges {
            in_count[*target][usize::from(*force_bit)] += 1;
        }
    }
    for node in 0..n {
        if mode[node] != phase2_desired_mask(&in_count[node]) {
            queued[node] = true;
            queue.push_back(node);
        }
    }

    while let Some(node) = queue.pop_front() {
        queued[node] = false;
        let desired = phase2_desired_mask(&in_count[node]);
        if mode[node] == desired {
            continue;
        }
        if flips[node] >= MAX_PHASE2_NODE_FLIPS {
            // Bounded termination for contrived oscillating cycles: leave the
            // applied mask unchanged and do not re-enqueue this node. The
            // even cap makes the canonical two-cycle settle on S0 `{false}`.
            continue;
        }
        let old_mask = mode[node];
        let new_mask = desired;
        flips[node] = flips[node].saturating_add(1);
        mode[node] = new_mask;

        // Delta-update the active incoming refcounts for every source-force
        // bit whose membership changed, then enqueue affected targets.
        for force_index in 0..2u8 {
            let bit = 1u8 << force_index;
            let was_active = old_mask & bit != 0;
            let now_active = new_mask & bit != 0;
            if was_active == now_active {
                continue;
            }
            let force = force_index == 1;
            let edges = phase2_cached_edges(&mut cache, node, force, &mut collect_edges);
            if now_active {
                for (target, force_bit) in edges {
                    in_count[*target][usize::from(*force_bit)] += 1;
                }
            } else {
                for (target, force_bit) in edges {
                    in_count[*target][usize::from(*force_bit)] =
                        in_count[*target][usize::from(*force_bit)].saturating_sub(1);
                }
            }
            for (target, _force_bit) in edges {
                let target = *target;
                if !queued[target] && mode[target] != phase2_desired_mask(&in_count[target]) {
                    queued[target] = true;
                    queue.push_back(target);
                }
            }
        }
    }

    mode
}

/// Resolve the unified force-parent mode map for phase-2 orphan files via the
/// linear refcounted bitmask worklist [`solve_phase2_mode_masks`] (Codex
/// High R11 Finding 4; R12 Finding 5 unifies the two previously split maps;
/// R14 P2-4 replaces the O(N^2) whole-map re-walk / `visited_states` loop
/// with cached per-`(file, force)` edges and compact node ids).
///
/// Returns ONE `BTreeMap<String, BTreeSet<bool>>` (`active_modes`) containing
/// EVERY key in `phase2`: each key maps to the force modes under which it is
/// scanned for BOTH Phase-2 seeding passes (inner-`#![cfg(test)]` key
/// seeding and gated-edge emission). A key with no incoming Phase-2 edge
/// keeps the R5 default `{false}` stem/`mod.rs` scan.
///
/// The solver starts every phase-2 key at `{false}` and incrementally applies
/// the derived incoming force sets; ordinary DAGs converge to the unique
/// fixed point. Contrived cyclic graphs that oscillate are terminated by the
/// per-node even flip cap, returning the settled consistent mask so both
/// seeding passes consume ONE map (the R12 Finding 5 contract).
fn discover_phase2_incoming_forces(
    phase2: &BTreeSet<String>,
    parsed: &BTreeMap<String, syn::File>,
    root_for: &BTreeMap<String, PathBuf>,
    include_tables: &IncludeExportTables,
) -> BTreeMap<String, BTreeSet<bool>> {
    let keys: Vec<String> = phase2.iter().cloned().collect();
    let index: BTreeMap<String, usize> = keys
        .iter()
        .enumerate()
        .map(|(idx, key)| (key.clone(), idx))
        .collect();

    let masks = solve_phase2_mode_masks(keys.len(), |node, force| {
        let raw = collect_audit_state_edges(&keys[node], force, parsed, root_for, include_tables);
        raw.into_iter()
            .filter_map(|edge| {
                index
                    .get(&edge.target)
                    .map(|&target| (target, edge.target_force))
            })
            .collect()
    });

    keys.into_iter()
        .zip(masks)
        .map(|(key, mask)| {
            let mut modes = BTreeSet::new();
            if mask & 1 != 0 {
                modes.insert(false);
            }
            if mask & 2 != 0 {
                modes.insert(true);
            }
            if modes.is_empty() {
                modes.insert(false);
            }
            (key, modes)
        })
        .collect()
}

/// Drain a test-tree seed queue to completion over ALL module edges. A
/// test-gated module's entire subtree is test-only, and each edge propagates
/// its target force mode so explicit-`#[path]` loaders expand their pathless
/// children with the parent-directory resolution rule.
fn drain_audit_test_queue(
    test_tree: &mut BTreeSet<String>,
    test_queued: &mut BTreeSet<(String, bool)>,
    test_queue: &mut VecDeque<(String, bool)>,
    parsed: &BTreeMap<String, syn::File>,
    root_for: &BTreeMap<String, PathBuf>,
    include_tables: &IncludeExportTables,
    collected: &BTreeSet<String>,
) {
    while let Some((from, force)) = test_queue.pop_front() {
        let edges = collect_audit_state_edges(&from, force, parsed, root_for, include_tables);
        for edge in edges {
            if !collected.contains(&edge.target) {
                continue;
            }
            test_tree.insert(edge.target.clone());
            let state = (edge.target.clone(), edge.target_force);
            if test_queued.insert(state) {
                test_queue.push_back((edge.target, edge.target_force));
            }
        }
    }
}

/// Effective root directories for containment checks: a file root covers its
/// parent directory, a directory root covers itself.
fn audit_root_dirs(roots: &[PathBuf]) -> Vec<PathBuf> {
    roots
        .iter()
        .map(|root| {
            let abs = audit_abs_path(root);
            if abs.is_file() {
                parent_dir_or_dot(&abs)
            } else {
                abs
            }
        })
        .collect()
}

fn audit_root_for_key(key: &str, effective_roots: &[PathBuf]) -> PathBuf {
    let declaring = PathBuf::from(key);
    effective_roots
        .iter()
        .filter(|root| declaring.starts_with(root))
        .max_by_key(|root| root.components().count())
        .cloned()
        .unwrap_or_else(|| parent_dir_or_dot(&declaring))
}

/// Validate EVERY path component of a target beneath `root_dir` with
/// `symlink_metadata`, rejecting intermediate symlinked directories (Audit 101
/// P2-6), and verify canonical containment after the component walk.
fn validate_audit_target_path(target_path: &Path, root_dir: &Path) -> Result<(), String> {
    let Ok(relative) = target_path.strip_prefix(root_dir) else {
        return Err(format!(
            "target `{}` escapes audited root `{}`",
            target_path.display(),
            root_dir.display()
        ));
    };
    let mut current = root_dir.to_path_buf();
    for component in relative.components() {
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "symlink `{}` is forbidden in audit-core input",
                        current.display()
                    ));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => {
                return Err(format!(
                    "stat path component `{}`: {err}",
                    current.display()
                ));
            }
        }
    }
    if let Ok(canonical_target) = fs::canonicalize(target_path) {
        let canonical_root = fs::canonicalize(root_dir).unwrap_or_else(|_| root_dir.to_path_buf());
        if !canonical_target.starts_with(&canonical_root) {
            return Err(format!(
                "canonical target `{}` escapes audited root `{}`",
                target_path.display(),
                root_dir.display()
            ));
        }
    }
    Ok(())
}

/// Cached read/parse outcome for one file in `cmd_audit_core` so each file is
/// read and parsed at most once across discovery, cfg-test exclusion, and
/// purity auditing (Audit 141).
enum AuditFileCache {
    Parsed { file: syn::File },
    ParseError { diag: Diagnostic },
    IoError { err: String },
}

/// Augment `files` with every regular file reachable through explicit
/// `#[path]` / `cfg_attr(path)` / `include!` targets regardless of extension,
/// populating `cache` once per file, and fail closed when an explicit/include
/// edge escapes the audited roots, cannot be statically resolved, or resolves
/// to a symlink / non-regular existing target (Audit 86 P1-3/P1-4; Audit 101
/// P1-5/P1-6/P2-6; Audit 135 P2-4; Audit 141 parsed-file reuse).
#[allow(clippy::too_many_lines)]
fn discover_audit_targets(
    files: &mut Vec<PathBuf>,
    roots: &[PathBuf],
    cache: &mut BTreeMap<String, AuditFileCache>,
) -> Result<(), String> {
    let root_dirs = audit_root_dirs(roots);
    let root_abs: Vec<PathBuf> = roots.iter().map(|root| audit_abs_path(root)).collect();
    let mut effective_roots: Vec<PathBuf> = Vec::new();
    for root in &root_abs {
        if root.is_file() {
            effective_roots.push(parent_dir_or_dot(root));
        } else {
            effective_roots.push(root.clone());
            effective_roots.push(root.join("src"));
        }
    }
    let mut seen: BTreeSet<String> = files.iter().map(|path| audit_abs_key(path)).collect();
    // Targets reached via `include!` in expression/statement context (eligible
    // for fragment parsing when not also targeted as a crate root / item mod).
    let mut expr_stmt_includes: BTreeSet<String> = BTreeSet::new();
    let mut item_targets: BTreeSet<String> = BTreeSet::new();
    for path in files.iter() {
        let key = audit_abs_key(path);
        let p = Path::new(&key);
        for root in &root_abs {
            for base in [root.clone(), root.join("src")] {
                if let Ok(rel) = p.strip_prefix(&base) {
                    let rel_slash = rel.to_string_lossy().replace('\\', "/");
                    if audit_is_src_target_root(&rel_slash) {
                        item_targets.insert(key.clone());
                    }
                }
            }
        }
    }
    let mut parsed: BTreeMap<String, syn::File> = BTreeMap::new();
    let mut root_for: BTreeMap<String, PathBuf> = BTreeMap::new();
    // Pre-parse every initially collected file before building module include
    // export tables so cross-file `mod m;` export lookup is order-independent
    // during edge discovery (Audit 167 P1-1).
    for path in files.clone() {
        let key = audit_abs_key(&path);
        root_for
            .entry(key.clone())
            .or_insert_with(|| audit_root_for_key(&key, &effective_roots));
        if cache.contains_key(&key) {
            if let Some(AuditFileCache::Parsed { file }) = cache.get(&key) {
                parsed.insert(key, file.clone());
            }
            continue;
        }
        let path_lossy = path.to_string_lossy();
        let path_str = path_lossy.replace('\\', "/");
        match read_regular_file_bounded(&path_lossy) {
            Err(err) => {
                cache.insert(key, AuditFileCache::IoError { err });
            }
            Ok(src) => match spawn_check::parse_rust_source(&path_str, &src) {
                Ok(file) => {
                    parsed.insert(key.clone(), file.clone());
                    cache.insert(key, AuditFileCache::Parsed { file });
                }
                Err(diag) => {
                    cache.insert(key, AuditFileCache::ParseError { diag });
                }
            },
        }
    }
    let mut include_tables = IncludeExportTables::build(&parsed, &root_for);
    let mut tables_dirty = false;
    let mut scanned_edges: BTreeSet<String> = BTreeSet::new();
    let mut worklist: VecDeque<PathBuf> = files.iter().cloned().collect();
    while let Some(path) = worklist.pop_front() {
        let key = audit_abs_key(&path);
        root_for
            .entry(key.clone())
            .or_insert_with(|| audit_root_for_key(&key, &effective_roots));
        if tables_dirty {
            include_tables = IncludeExportTables::build(&parsed, &root_for);
            tables_dirty = false;
        }
        if scanned_edges.contains(&key) {
            continue;
        }
        let allow_fragment = expr_stmt_includes.contains(&key) && !item_targets.contains(&key);
        let needs_parse = match cache.get(&key) {
            None => true,
            Some(AuditFileCache::ParseError { .. }) if allow_fragment => true,
            _ => false,
        };
        if needs_parse {
            let path_lossy = path.to_string_lossy();
            let path_str = path_lossy.replace('\\', "/");
            match read_regular_file_bounded(&path_lossy) {
                Err(err) => {
                    cache.insert(key.clone(), AuditFileCache::IoError { err });
                    scanned_edges.insert(key);
                    continue;
                }
                Ok(src) => {
                    let res = if allow_fragment {
                        parse_rust_include_fragment(&path_str, &src)
                    } else {
                        spawn_check::parse_rust_source(&path_str, &src)
                    };
                    match res {
                        Ok(file) => {
                            parsed.insert(key.clone(), file.clone());
                            cache.insert(key.clone(), AuditFileCache::Parsed { file });
                            tables_dirty = true;
                        }
                        Err(diag) => {
                            cache.insert(key.clone(), AuditFileCache::ParseError { diag });
                            continue;
                        }
                    }
                }
            }
        } else if !parsed.contains_key(&key) {
            if let Some(AuditFileCache::Parsed { file }) = cache.get(&key) {
                parsed.insert(key.clone(), file.clone());
                tables_dirty = true;
            } else {
                continue;
            }
        }
        if tables_dirty {
            include_tables = IncludeExportTables::build(&parsed, &root_for);
            tables_dirty = false;
        }
        scanned_edges.insert(key.clone());
        for force in [false, true] {
            let edges = collect_audit_state_edges(&key, force, &parsed, &root_for, &include_tables);
            for edge in edges {
                if let Some(detail) = &edge.unresolved {
                    if edge.gated {
                        // Audit 116 P1-4: provably #[cfg(test)]-gated edges
                        // are excluded from the production audit tree.
                        continue;
                    }
                    return Err(format!(
                        "unresolved explicit include/path target in `{key}`: {detail}"
                    ));
                }
                let target_path = Path::new(&edge.target);
                let Some(root_dir) = root_dirs.iter().find(|dir| target_path.starts_with(dir))
                else {
                    let kind = if edge.explicit {
                        "explicit module/include target"
                    } else {
                        "module target"
                    };
                    return Err(format!(
                        "{kind} `{}` from `{key}` escapes audited root",
                        edge.target
                    ));
                };
                validate_audit_target_path(target_path, root_dir)?;
                match fs::symlink_metadata(target_path) {
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => {
                        return Err(format!(
                            "stat explicit module/include target `{}`: {err}",
                            edge.target
                        ));
                    }
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            return Err(format!(
                                "symlink target `{}` is forbidden in audit-core input",
                                edge.target
                            ));
                        }
                        if !meta.file_type().is_file() {
                            if edge.explicit {
                                return Err(format!(
                                    "explicit module/include target `{}` is not a regular file",
                                    edge.target
                                ));
                            }
                            continue;
                        }
                        match edge.include_context {
                            Some(IncludeContext::ExprOrStmt {}) => {
                                expr_stmt_includes.insert(edge.target.clone());
                                // If this file was already seen earlier as an
                                // unparseable `.rs` file before the `include!`
                                // site was scanned, re-queue it for fragment
                                // parsing.
                                if matches!(
                                    cache.get(&edge.target),
                                    Some(AuditFileCache::ParseError { .. })
                                ) {
                                    worklist.push_back(PathBuf::from(&edge.target));
                                }
                            }
                            Some(IncludeContext::Item {}) | None => {
                                item_targets.insert(edge.target.clone());
                            }
                        }
                        if seen.insert(edge.target.clone()) {
                            let target_buf = PathBuf::from(&edge.target);
                            files.push(target_buf.clone());
                            worklist.push_back(target_buf);
                        }
                    }
                }
            }
        }
    }
    files.sort();
    Ok(())
}

/// Build per-file crate module paths and crate-wide ancestor `std` alias maps
/// from already-parsed ASTs so cross-file `crate::s::fs` / `super::s::net`
/// private aliases resolve during `cmd_audit_core` (Audit 135 P1-3).
type CrateBindingsMap = BTreeMap<String, BTreeMap<String, BTreeSet<Vec<String>>>>;

struct CrossFileModuleContext {
    file_ctx: BTreeMap<String, (String, Vec<String>)>,
    bindings_by_crate: BTreeMap<String, CrateBindingsMap>,
}

#[allow(clippy::too_many_lines)]
fn build_cross_file_module_context(
    files: &[PathBuf],
    roots: &[PathBuf],
    parsed: &BTreeMap<String, syn::File>,
) -> Result<CrossFileModuleContext, String> {
    let root_abs: Vec<PathBuf> = roots.iter().map(|root| audit_abs_path(root)).collect();
    let mut effective_roots: Vec<PathBuf> = Vec::new();
    for root in &root_abs {
        if root.is_file() {
            effective_roots.push(parent_dir_or_dot(root));
        } else {
            effective_roots.push(root.clone());
            effective_roots.push(root.join("src"));
        }
    }
    let collected: BTreeSet<String> = files.iter().map(|p| audit_abs_key(p)).collect();
    let mut root_for: BTreeMap<String, PathBuf> = BTreeMap::new();
    for key in &collected {
        root_for.insert(key.clone(), audit_root_for_key(key, &effective_roots));
    }
    let include_tables = IncludeExportTables::build(parsed, &root_for);

    // Identify crate target roots (`lib.rs`, `main.rs`, `bin/...`).
    let mut target_roots: Vec<String> = Vec::new();
    for root in &root_abs {
        for base in [root.clone(), root.join("src")] {
            for key in &collected {
                if let Ok(rel) = Path::new(key).strip_prefix(&base) {
                    let rel_slash = rel.to_string_lossy().replace('\\', "/");
                    if audit_is_src_target_root(&rel_slash) && !target_roots.contains(key) {
                        target_roots.push(key.clone());
                    }
                }
            }
        }
    }

    // Assign each reachable file its `(crate_root_key, module_path)` by BFS
    // from each target root over non-gated edges.
    let mut file_ctx: BTreeMap<String, (String, Vec<String>)> = BTreeMap::new();
    for root_key in &target_roots {
        let mut queue: VecDeque<(String, bool, Vec<String>)> = VecDeque::new();
        let mut visited: BTreeSet<(String, bool)> = BTreeSet::new();
        let root_path = vec!["crate".to_string()];
        file_ctx
            .entry(root_key.clone())
            .or_insert_with(|| (root_key.clone(), root_path.clone()));
        visited.insert((root_key.clone(), false));
        queue.push_back((root_key.clone(), false, root_path));
        while let Some((from, force, mod_path)) = queue.pop_front() {
            for edge in collect_audit_state_edges(&from, force, parsed, &root_for, &include_tables)
            {
                if edge.gated || !collected.contains(&edge.target) {
                    continue;
                }
                let mut child_path = mod_path.clone();
                if let Some(mod_name) = &edge.mod_name {
                    child_path.push(mod_name.clone());
                }
                file_ctx
                    .entry(edge.target.clone())
                    .or_insert_with(|| (root_key.clone(), child_path.clone()));
                if visited.insert((edge.target.clone(), edge.target_force)) {
                    queue.push_back((edge.target, edge.target_force, child_path));
                }
            }
        }
    }

    // Group files by crate root and iterate to a bounded fixed point so
    // chained cross-file `use crate::s as p;` aliases propagate to children.
    let mut by_crate: BTreeMap<String, Vec<(String, Vec<String>)>> = BTreeMap::new();
    for (file_key, (crate_key, mod_path)) in &file_ctx {
        by_crate
            .entry(crate_key.clone())
            .or_default()
            .push((file_key.clone(), mod_path.clone()));
    }
    let mut bindings_by_crate: BTreeMap<String, CrateBindingsMap> = BTreeMap::new();
    for (crate_key, members) in &by_crate {
        let mut crate_bindings: CrateBindingsMap = BTreeMap::new();
        // Audit 158 P2-9: scale the fixed-point round cap to member count
        // (minimum 32) and fail closed when the frontier still changes at the
        // cap instead of silently returning an unresolved binding set.
        let max_rounds = members.len().saturating_add(2).max(32);
        let mut converged = false;
        for _ in 0..max_rounds {
            let snapshot = crate_bindings.clone();
            for (file_key, mod_path) in members {
                let Some(file) = parsed.get(file_key) else {
                    continue;
                };
                let (extracted, diagnostics) =
                    extract_file_root_std_bindings_checked(file, mod_path, &crate_bindings);
                if let Some(diag) = diagnostics
                    .iter()
                    .find(|diag| diag.severity == Severity::Error)
                {
                    return Err(format!(
                        "cross-file module alias resolution failed for `{file_key}`: {}",
                        diag.message
                    ));
                }
                if !extracted.is_empty() {
                    let mod_key = mod_path.join("::");
                    let entry = crate_bindings.entry(mod_key).or_default();
                    for (name, prefixes) in extracted {
                        entry.entry(name).or_default().extend(prefixes);
                    }
                }
            }
            if crate_bindings == snapshot {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(format!(
                "cross-file module alias resolution did not converge within {max_rounds} \
                 rounds for crate `{crate_key}`"
            ));
        }
        bindings_by_crate.insert(crate_key.clone(), crate_bindings);
    }

    Ok(CrossFileModuleContext {
        file_ctx,
        bindings_by_crate,
    })
}

fn cmd_audit_core(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("missing <spawn-core-src-dir>...");
        return ExitCode::from(2);
    }
    let mut files = Vec::new();
    let roots: Vec<PathBuf> = args.iter().map(PathBuf::from).collect();
    for raw in &roots {
        if let Err(err) = collect_rust_files_strict(raw, &mut files) {
            eprintln!("spawn-check audit-core: {}", escape_control_bytes(&err));
            return ExitCode::from(2);
        }
    }
    files.sort();
    let mut cache: BTreeMap<String, AuditFileCache> = BTreeMap::new();
    if let Err(err) = discover_audit_targets(&mut files, &roots, &mut cache) {
        eprintln!("spawn-check audit-core: {}", escape_control_bytes(&err));
        return ExitCode::from(2);
    }
    let parsed_map: BTreeMap<String, syn::File> = cache
        .iter()
        .filter_map(|(k, entry)| match entry {
            AuditFileCache::Parsed { file } => Some((k.clone(), file.clone())),
            AuditFileCache::ParseError { .. } | AuditFileCache::IoError { .. } => None,
        })
        .collect();
    let excluded = cfg_test_excluded_paths_parsed(&files, &roots, &parsed_map);
    let CrossFileModuleContext {
        file_ctx,
        bindings_by_crate,
    } = match build_cross_file_module_context(&files, &roots, &parsed_map) {
        Ok(context) => context,
        Err(err) => {
            eprintln!("spawn-check audit-core: {}", escape_control_bytes(&err));
            return ExitCode::from(2);
        }
    };
    let empty_bindings: CrateBindingsMap = BTreeMap::new();
    let default_mod_path = vec!["crate".to_string()];
    let mut failed = false;
    let mut baselined_total = 0usize;
    for path in &files {
        let path_lossy = path.to_string_lossy();
        let path_str = path_lossy.replace('\\', "/");
        let abs_key = audit_abs_key(path);
        // R5 P2-3: exclusion keys are absolute-normalized; compare against the
        // same key so relative and absolute audit invocations agree.
        if excluded.contains(&abs_key) {
            continue;
        }
        let (diags, suppressed) = match cache.get(&abs_key) {
            Some(AuditFileCache::IoError { err }) => {
                eprintln!("{}", escape_control_bytes(err));
                return ExitCode::from(2);
            }
            Some(AuditFileCache::ParseError { diag }) => (vec![diag.clone()], 0),
            Some(AuditFileCache::Parsed { file }) => {
                let (mod_path, crate_bindings) = match file_ctx.get(&abs_key) {
                    Some((crate_key, mod_path)) => (
                        mod_path.as_slice(),
                        bindings_by_crate.get(crate_key).unwrap_or(&empty_bindings),
                    ),
                    None => (default_mod_path.as_slice(), &empty_bindings),
                };
                // R4 P2-5 reconciliation + Audit 135 P1-3 + Audit 141 reuse:
                // reuse the cached `syn::File` with cross-file crate/ancestor
                // bindings and apply the exact CORE_PURITY_BASELINE ratchet.
                audit_core_purity_ratcheted_with_context(&path_str, file, mod_path, crate_bindings)
            }
            None => {
                let src = match read_regular_file_bounded(&path_lossy) {
                    Ok(src) => src,
                    Err(err) => {
                        eprintln!("{}", escape_control_bytes(&err));
                        return ExitCode::from(2);
                    }
                };
                spawn_check::audit_core_purity_ratcheted(&path_str, &src)
            }
        };
        baselined_total += suppressed;
        if print_diagnostics(&diags) {
            failed = true;
        }
    }
    if baselined_total > 0 {
        eprintln!(
            "spawn-check audit-core: {baselined_total} pre-existing accepted core-boundary \
             finding(s) pinned by CORE_PURITY_BASELINE"
        );
    }
    if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn cmd_audit_manifests(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("missing <Cargo.toml>...");
        return ExitCode::from(2);
    }
    let mut failed = false;
    for path in args {
        let src = match read_regular_file_bounded(path) {
            Ok(src) => src,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(2);
            }
        };
        let mut diags = audit_cargo_manifest(path, &src, true);

        // R4 P2-3: a `build.rs` sitting next to the manifest is an implicit
        // custom-build target. Cargo only suppresses it when `package.build`
        // is explicitly `false`; `package.build = true` or a script path is
        // already flagged by `audit_cargo_manifest`/`check_package_build`.
        let manifest_parent = Path::new(path).parent().unwrap_or_else(|| Path::new("."));
        let build_rs = manifest_parent.join("build.rs");
        if fs::symlink_metadata(&build_rs).is_ok() {
            let build_disabled = match toml::from_str::<toml::Value>(&src) {
                Ok(value) => value
                    .get("package")
                    .and_then(|package| package.get("build"))
                    .is_some_and(|build| matches!(build, toml::Value::Boolean(false))),
                // A malformed manifest already produces a parse diagnostic;
                // fail closed on the build-script question too.
                Err(_) => false,
            };
            if !build_disabled {
                diags.push(Diagnostic::new(
                    path,
                    0,
                    0,
                    Severity::Error,
                    CheckKind::BuildTimeConfig,
                    "crate contains implicit `build.rs` without `package.build = false`",
                ));
            }
        }

        if print_diagnostics(&diags) {
            failed = true;
        }
    }
    if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

/// Fixed `-c` config overrides applied to every move-check git subprocess.
///
/// Audit 167 P0-4 / Audit 179 P0-1: a candidate-controlled repository can set
/// `remote.*.promisor` / `extensions.partialClone` / `remote.*.uploadpack` or
/// `remote.*.url = none::x` so that reading a missing object triggers a lazy
/// fetch or remote helper (`git-remote-none`). Rely on `-c protocol.allow=never`
/// plus explicit per-protocol denials and repository-enumerated overrides
/// (never `GIT_ALLOW_PROTOCOL=none`, which explicitly allows a protocol named
/// `none`).
const GIT_HARDENING_CONFIG: &[(&str, &str)] = &[
    ("core.hooksPath", "/dev/null"),
    ("core.fsmonitor", "false"),
    ("core.sshCommand", "false"),
    ("core.attributesFile", "/dev/null"),
    ("core.pager", "cat"),
    ("protocol.allow", "never"),
    ("protocol.file.allow", "never"),
    ("protocol.ext.allow", "never"),
    ("protocol.ssh.allow", "never"),
    ("protocol.http.allow", "never"),
    ("protocol.https.allow", "never"),
    ("protocol.git.allow", "never"),
];

/// Non-protocol/non-remote `-c` hardening applied to the `git config` probe
/// itself so it cannot trigger hooks, fsmonitor, ssh, attributes, or pager
/// without polluting protocol/remote config enumeration.
const GIT_PROBE_CONFIG: &[(&str, &str)] = &[
    ("core.hooksPath", "/dev/null"),
    ("core.fsmonitor", "false"),
    ("core.sshCommand", "false"),
    ("core.attributesFile", "/dev/null"),
    ("core.pager", "cat"),
];

struct IsolatedGitHome {
    path: PathBuf,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

fn unpredictable_hex_suffix() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut bytes = [0u8; 16];
    let got_urandom = fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .is_ok();
    if !got_urandom {
        let mut h1 = RandomState::new().build_hasher();
        h1.write_u32(std::process::id());
        h1.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
        if let Ok(dur) = SystemTime::now().duration_since(UNIX_EPOCH) {
            h1.write_u128(dur.as_nanos());
        }
        let mut h2 = RandomState::new().build_hasher();
        h2.write_u64(h1.finish());
        bytes[..8].copy_from_slice(&h1.finish().to_ne_bytes());
        bytes[8..].copy_from_slice(&h2.finish().to_ne_bytes());
    }
    let mut out = String::with_capacity(32);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn verify_isolated_git_home(home: &IsolatedGitHome) -> Result<&Path, String> {
    let meta = fs::symlink_metadata(&home.path).map_err(|err| {
        format!(
            "isolated git HOME {} disappeared or cannot be stated: {err}",
            home.path.display()
        )
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(format!(
            "isolated git HOME {} is no longer a regular directory",
            home.path.display()
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        if meta.dev() != home.dev || meta.ino() != home.ino {
            return Err(format!(
                "isolated git HOME {} changed identity (dev/ino mismatch)",
                home.path.display()
            ));
        }
        if meta.permissions().mode() & 0o777 != 0o700 {
            return Err(format!(
                "isolated git HOME {} permissions are not 0700",
                home.path.display()
            ));
        }
    }
    let mut entries = fs::read_dir(&home.path).map_err(|err| {
        format!(
            "cannot read isolated git HOME {}: {err}",
            home.path.display()
        )
    })?;
    if entries.next().is_some() {
        return Err(format!(
            "isolated git HOME {} is not empty",
            home.path.display()
        ));
    }
    Ok(&home.path)
}

fn create_isolated_git_home() -> Result<IsolatedGitHome, String> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for _ in 0u32..16 {
        let candidate = base.join(format!(
            "spawn-check-git-home-{pid}-{}",
            unpredictable_hex_suffix()
        ));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&candidate) {
            Ok(()) => {
                let meta = fs::symlink_metadata(&candidate).map_err(|err| {
                    format!(
                        "cannot stat freshly created git HOME {}: {err}",
                        candidate.display()
                    )
                })?;
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(format!(
                        "freshly created git HOME {} is not a directory",
                        candidate.display()
                    ));
                }
                #[cfg(unix)]
                let home = {
                    use std::os::unix::fs::{MetadataExt, PermissionsExt};
                    if meta.permissions().mode() & 0o777 != 0o700 {
                        return Err(format!(
                            "freshly created git HOME {} did not receive mode 0700",
                            candidate.display()
                        ));
                    }
                    IsolatedGitHome {
                        path: candidate,
                        dev: meta.dev(),
                        ino: meta.ino(),
                    }
                };
                #[cfg(not(unix))]
                let home = IsolatedGitHome { path: candidate };
                verify_isolated_git_home(&home)?;
                return Ok(home);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => {
                return Err(format!(
                    "cannot create isolated git HOME under {}: {err}",
                    base.display()
                ));
            }
        }
    }
    Err(format!(
        "exhausted attempts creating isolated git HOME under {}",
        base.display()
    ))
}

/// Private, empty, atomically created `0700` directory with verified `(dev,
/// ino)` used as `HOME` / `XDG_CONFIG_HOME` for git subprocesses so older git
/// versions (< 2.32, which ignore `GIT_CONFIG_GLOBAL`) cannot read
/// `$HOME/.gitconfig` or `$XDG_CONFIG_HOME/git/config` (Audit 167 P0-4 /
/// Audit 179 P2-2).
fn isolated_git_home() -> Result<&'static Path, String> {
    static HOME: std::sync::OnceLock<Result<IsolatedGitHome, String>> = std::sync::OnceLock::new();
    let home = HOME
        .get_or_init(create_isolated_git_home)
        .as_ref()
        .map_err(Clone::clone)?;
    verify_isolated_git_home(home)
}

fn path_within_root(root: &Path, candidate: &Path) -> bool {
    candidate == root || candidate.starts_with(root)
}

/// Sanitize child `PATH` to canonical, absolute, existing directories strictly
/// outside `repo` (never empty `""`, `.`, relative entries, or workspace-
/// contained directories; Audit 179 P0-1).
fn sanitized_git_path(repo: Option<&str>) -> Result<std::ffi::OsString, String> {
    let canonical_repo = match repo {
        Some(path) => Some(fs::canonicalize(path).map_err(|err| {
            format!("cannot canonicalize repository root `{path}` for PATH sanitization: {err}")
        })?),
        None => None,
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    let push_trusted = |out: &mut Vec<PathBuf>, dir: PathBuf| {
        if dir.as_os_str().is_empty() || !dir.is_absolute() {
            return;
        }
        if let Some(ref repo_root) = canonical_repo
            && path_within_root(repo_root, &dir)
        {
            return;
        }
        let Ok(canonical_dir) = fs::canonicalize(&dir) else {
            return;
        };
        if !canonical_dir.is_dir() {
            return;
        }
        if let Some(ref repo_root) = canonical_repo
            && path_within_root(repo_root, &canonical_dir)
        {
            return;
        }
        if !out.contains(&canonical_dir) {
            out.push(canonical_dir);
        }
    };
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            push_trusted(&mut dirs, dir);
        }
    }
    if dirs.is_empty() {
        for fallback in ["/usr/bin", "/bin"] {
            push_trusted(&mut dirs, PathBuf::from(fallback));
        }
    }
    std::env::join_paths(&dirs)
        .map_err(|err| format!("cannot join sanitized child PATH entries: {err}"))
}

/// Apply the environment isolation shared by every git subprocess and helper.
fn harden_git_environment(command: &mut Command, repo: Option<&str>) -> Result<(), String> {
    for (key, _) in std::env::vars_os() {
        if key.as_encoded_bytes().starts_with(b"GIT_") {
            command.env_remove(&key);
        }
    }
    let home = isolated_git_home()?;
    let safe_path = sanitized_git_path(repo)?;
    command
        .env("PATH", safe_path)
        .env("GIT_PAGER", "cat")
        .env("PAGER", "cat")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_ATTR_NOSYSTEM", "1")
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home);
    Ok(())
}

fn parse_git_version(stdout: &str) -> Option<(u32, u32)> {
    let version_token = stdout
        .split_whitespace()
        .find(|token| token.as_bytes().first().is_some_and(u8::is_ascii_digit))?;
    let mut parts = version_token.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    Some((major, minor))
}

/// Probe and cache `(major, minor)` version per canonical git binary path
/// (Audit 179 P0-1 / P2-1). Fails closed if the version cannot be determined.
fn git_version(git_bin: &Path) -> Result<(u32, u32), String> {
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<BTreeMap<PathBuf, (u32, u32)>>> = OnceLock::new();
    let canonical = fs::canonicalize(git_bin).unwrap_or_else(|_| git_bin.to_path_buf());
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(&ver) = guard.get(&canonical)
    {
        return Ok(ver);
    }
    let mut cmd = Command::new(&canonical);
    cmd.arg("--version");
    harden_git_environment(&mut cmd, None)?;
    let out = cmd
        .output()
        .map_err(|err| format!("git --version failed for {}: {err}", canonical.display()))?;
    if !out.status.success() {
        return Err(format!(
            "git --version exited {} for {}: {}",
            out.status,
            canonical.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed = parse_git_version(&stdout).ok_or_else(|| {
        format!(
            "cannot parse git version `{}` from {}",
            stdout.trim(),
            canonical.display()
        )
    })?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(canonical, parsed);
    }
    Ok(parsed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DangerousGitConfigKey {
    PartialClone,
    ProtocolAllow,
    RemotePromisor,
    RemoteUploadpack,
}

fn classify_dangerous_git_config_key(raw_key: &[u8]) -> Option<DangerousGitConfigKey> {
    if raw_key.eq_ignore_ascii_case(b"extensions.partialclone") {
        return Some(DangerousGitConfigKey::PartialClone);
    }
    let first_dot = raw_key.iter().position(|&b| b == b'.')?;
    let last_dot = raw_key.iter().rposition(|&b| b == b'.')?;
    if first_dot == last_dot {
        return None;
    }
    let section = &raw_key[..first_dot];
    let var = &raw_key[last_dot + 1..];
    if section.eq_ignore_ascii_case(b"protocol") && var.eq_ignore_ascii_case(b"allow") {
        return Some(DangerousGitConfigKey::ProtocolAllow);
    }
    if section.eq_ignore_ascii_case(b"remote") && var.eq_ignore_ascii_case(b"promisor") {
        return Some(DangerousGitConfigKey::RemotePromisor);
    }
    if section.eq_ignore_ascii_case(b"remote") && var.eq_ignore_ascii_case(b"uploadpack") {
        return Some(DangerousGitConfigKey::RemoteUploadpack);
    }
    None
}

fn git_config_bool_may_be_true(opt_val: Option<&[u8]>) -> bool {
    let Some(raw) = opt_val else {
        // Valueless boolean key in git config means `true`.
        return true;
    };
    let trimmed = raw.trim_ascii();
    !(trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(b"false")
        || trimmed.eq_ignore_ascii_case(b"no")
        || trimmed.eq_ignore_ascii_case(b"off")
        || trimmed == b"0")
}

#[derive(Debug, Default)]
struct RepoGitOverrides {
    cli_overrides: Vec<String>,
    env_overrides: Vec<(Vec<u8>, &'static str)>,
}

/// Build the hardened base git command with `--no-pager -C <repo>` and the
/// fixed `-c` overrides, without the final subcommand arguments.
fn hardened_git_command_base(git_bin: &Path, repo: &str) -> Result<Command, String> {
    let mut command = Command::new(git_bin);
    command.arg("--no-pager").arg("-C").arg(repo);
    for (key, value) in GIT_HARDENING_CONFIG {
        command.arg("-c").arg(format!("{key}={value}"));
    }
    harden_git_environment(&mut command, Some(repo))?;
    Ok(command)
}

/// Audit 185 P2-2: `GIT_NO_LAZY_FETCH` landed in Git 2.45.0, so repositories
/// carrying partial-clone/promisor configuration are rejected on older Git
/// versions instead of assuming the lazy-fetch disable env is honored.
const GIT_NO_LAZY_FETCH_MIN_VERSION: (u32, u32) = (2, 45);

/// Audit 185 P2-3: bounded wall-clock budget for the `git config --includes`
/// probe so a hostile `.git/config` `[include] path = <FIFO>` cannot hang
/// `spawn-check` forever.
const GIT_CONFIG_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

fn drain_child_pipe<R: std::io::Read + Send + 'static>(
    pipe: Option<R>,
) -> std::sync::mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut pipe) = pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        let _ = tx.send(buf);
    });
    rx
}

/// Run a subprocess with a bounded wall-clock timeout, draining stdout/stderr
/// on reader threads. On timeout the child is killed and reaped and `Err` is
/// returned so callers fail closed.
fn run_command_with_timeout(mut command: Command, timeout: Duration) -> Result<Output, String> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|err| format!("spawn subprocess with timeout failed: {err}"))?;
    let stdout_rx = drain_child_pipe(child.stdout.take());
    let stderr_rx = drain_child_pipe(child.stderr.take());
    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("wait on subprocess with timeout failed: {err}"));
            }
        }
    };
    if timed_out {
        return Err(format!(
            "timed out after {} ms (child killed)",
            timeout.as_millis()
        ));
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    let drain_timeout = remaining.max(Duration::from_millis(250));
    let stdout = stdout_rx
        .recv_timeout(drain_timeout)
        .map_err(|_| "timed out draining subprocess stdout".to_string())?;
    let stderr = stderr_rx
        .recv_timeout(drain_timeout)
        .map_err(|_| "timed out draining subprocess stderr".to_string())?;
    let status = status.ok_or_else(|| "subprocess status unavailable".to_string())?;
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// Enumerate effective repository config (local + worktree config + `--includes`)
/// using NUL-delimited raw bytes, enforce Git version fail-closed gates
/// (`< 2.45` partial-clone/promisor rejection; `< 2.31` rejection of `=`/non-UTF-8
/// dangerous keys), and build CLI (`-c`) and env (`GIT_CONFIG_COUNT`) overrides
/// (Audit 179 P0-1 / P2-1; Audit 185 P2-2/P2-3).
fn repo_git_hardening_overrides(
    git_bin: &Path,
    repo: &str,
    version: (u32, u32),
) -> Result<RepoGitOverrides, String> {
    repo_git_hardening_overrides_with_timeout(git_bin, repo, version, GIT_CONFIG_PROBE_TIMEOUT)
}

fn repo_git_hardening_overrides_with_timeout(
    git_bin: &Path,
    repo: &str,
    version: (u32, u32),
    timeout: Duration,
) -> Result<RepoGitOverrides, String> {
    let mut probe = Command::new(git_bin);
    probe.arg("--no-pager").arg("-C").arg(repo);
    for (key, value) in GIT_PROBE_CONFIG {
        probe.arg("-c").arg(format!("{key}={value}"));
    }
    harden_git_environment(&mut probe, Some(repo))?;
    probe.args(["config", "--includes", "--list", "-z"]);
    let out = run_command_with_timeout(probe, timeout)
        .map_err(|err| format!("git config hardening probe failed: {err}"))?;
    if !out.status.success() {
        return Err(format!(
            "git config hardening probe exited {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let mut raw_overrides: BTreeSet<(Vec<u8>, &'static str)> = BTreeSet::new();
    for entry in out.stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let (raw_key, opt_val) = match entry.iter().position(|&b| b == b'\n') {
            Some(pos) => (&entry[..pos], Some(&entry[pos + 1..])),
            None => (entry, None),
        };
        let Some(kind) = classify_dangerous_git_config_key(raw_key) else {
            continue;
        };
        match kind {
            DangerousGitConfigKey::PartialClone => {
                if version < GIT_NO_LAZY_FETCH_MIN_VERSION {
                    return Err(format!(
                        "refusing repository with extensions.partialclone on git {}.{} \
                         (git >= {}.{} required for GIT_NO_LAZY_FETCH)",
                        version.0,
                        version.1,
                        GIT_NO_LAZY_FETCH_MIN_VERSION.0,
                        GIT_NO_LAZY_FETCH_MIN_VERSION.1
                    ));
                }
            }
            DangerousGitConfigKey::RemotePromisor => {
                if version < GIT_NO_LAZY_FETCH_MIN_VERSION && git_config_bool_may_be_true(opt_val) {
                    return Err(format!(
                        "refusing repository with remote.*.promisor=true on git {}.{} \
                         (git >= {}.{} required for GIT_NO_LAZY_FETCH)",
                        version.0,
                        version.1,
                        GIT_NO_LAZY_FETCH_MIN_VERSION.0,
                        GIT_NO_LAZY_FETCH_MIN_VERSION.1
                    ));
                }
                raw_overrides.insert((raw_key.to_vec(), "false"));
            }
            DangerousGitConfigKey::ProtocolAllow => {
                raw_overrides.insert((raw_key.to_vec(), "never"));
            }
            DangerousGitConfigKey::RemoteUploadpack => {
                raw_overrides.insert((raw_key.to_vec(), "/bin/false"));
            }
        }
    }
    let mut overrides = RepoGitOverrides::default();
    for (raw_key, value) in raw_overrides {
        let needs_env_encoding = raw_key.contains(&b'=') || std::str::from_utf8(&raw_key).is_err();
        if needs_env_encoding {
            if version < (2, 31) {
                return Err(format!(
                    "refusing repository with dangerous git config key containing `=` or \
                     non-UTF-8 bytes on git {}.{} (git >= 2.31 required for GIT_CONFIG_COUNT)",
                    version.0, version.1
                ));
            }
            overrides.env_overrides.push((raw_key, value));
        } else if let Ok(key_str) = std::str::from_utf8(&raw_key) {
            overrides.cli_overrides.push(format!("{key_str}={value}"));
        }
    }
    Ok(overrides)
}

/// Build a `git` subprocess with every inherited `GIT_*` environment variable
/// scrubbed, child `PATH` sanitized, isolated `HOME` verified, and
/// config/hook/transport hardening applied so a candidate/operator environment
/// or malicious repository cannot redirect move-check's git reads or execute
/// uploadpack/hooks/external helpers (Audit 167 P0-4 / Audit 179 P0-1, P2-1,
/// P2-2).
fn git_command(git_bin: &Path, repo: &str, git_args: &[&str]) -> Result<Command, String> {
    let version = git_version(git_bin)?;
    let overrides = repo_git_hardening_overrides(git_bin, repo, version)?;
    let mut command = hardened_git_command_base(git_bin, repo)?;
    for override_arg in overrides.cli_overrides {
        command.arg("-c").arg(override_arg);
    }
    if !overrides.env_overrides.is_empty() {
        command.env(
            "GIT_CONFIG_COUNT",
            overrides.env_overrides.len().to_string(),
        );
        for (idx, (raw_key, value)) in overrides.env_overrides.iter().enumerate() {
            #[cfg(unix)]
            let key_os = {
                use std::os::unix::ffi::OsStrExt;
                std::ffi::OsStr::from_bytes(raw_key).to_os_string()
            };
            #[cfg(not(unix))]
            let key_os = std::ffi::OsString::from(std::str::from_utf8(raw_key).map_err(|_| {
                "non-UTF-8 git config key cannot be encoded on this platform".to_string()
            })?);
            command.env(format!("GIT_CONFIG_KEY_{idx}"), key_os);
            command.env(format!("GIT_CONFIG_VALUE_{idx}"), value);
        }
    }
    if let Some((&"diff", rest)) = git_args.split_first() {
        command.arg("diff");
        if !rest.contains(&"--no-ext-diff") {
            command.arg("--no-ext-diff");
        }
        if !rest.contains(&"--no-textconv") {
            command.arg("--no-textconv");
        }
        command.args(rest);
    } else {
        command.args(git_args);
    }
    Ok(command)
}

fn run_git(git_bin: &Path, repo: &str, git_args: &[&str]) -> Result<String, String> {
    let out = git_command(git_bin, repo, git_args)?
        .output()
        .map_err(|err| format!("git {}: {err}", git_args.join(" ")))?;
    if !out.status.success() {
        let err_msg = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "git {} exited {}: {}",
            git_args.join(" "),
            out.status,
            err_msg.trim()
        ));
    }
    // Paths and blob contents are Rust source or revision text and must be
    // valid UTF-8. A non-UTF-8 path in a git listing is a fail-closed input
    // error rather than a lossy replacement that could alias another path
    // (Codex High R2 P1-3).
    String::from_utf8(out.stdout).map_err(|err| {
        format!(
            "git {} stdout is not valid UTF-8: {err}",
            git_args.join(" ")
        )
    })
}

/// Run git and return raw stdout bytes (used for NUL-delimited `--raw -z`
/// records whose paths must not be lossily re-encoded).
fn run_git_bytes(git_bin: &Path, repo: &str, git_args: &[&str]) -> Result<Vec<u8>, String> {
    let out = git_command(git_bin, repo, git_args)?
        .output()
        .map_err(|err| format!("git {}: {err}", git_args.join(" ")))?;
    if !out.status.success() {
        let err_msg = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "git {} exited {}: {}",
            git_args.join(" "),
            out.status,
            err_msg.trim()
        ));
    }
    Ok(out.stdout)
}

/// Resolve a revision to a full commit OID via `git rev-parse --verify
/// <rev>^{commit}`. Ambiguous or non-commit refs are a startup fault (exit 2).
fn resolve_commit(git_bin: &Path, repo: &str, rev: &str) -> Result<String, String> {
    let spec = format!("{rev}^{{commit}}");
    let resolved = run_git(git_bin, repo, &["rev-parse", "--verify", &spec])?;
    Ok(resolved.trim().to_string())
}

struct MoveCheckArgs {
    repo: String,
    allowed: Vec<String>,
    base: String,
    head: String,
    source: String,
}

fn parse_move_check_args(args: &[String]) -> Result<MoveCheckArgs, String> {
    let mut repo = ".".to_string();
    let mut allowed = Vec::new();
    let mut positional = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "-C" => {
                let Some(dir) = args.get(idx + 1) else {
                    return Err("move-check: -C requires <repo>".to_string());
                };
                repo.clone_from(dir);
                idx += 2;
            }
            "--allow" => {
                let Some(path) = args.get(idx + 1) else {
                    return Err("move-check: --allow requires <path>".to_string());
                };
                allowed.push(path.clone());
                idx += 2;
            }
            other => {
                positional.push(other.to_string());
                idx += 1;
            }
        }
    }
    if positional.len() != 3 {
        return Err(
            "usage: spawn-check move-check [-C <repo>] [--allow <path>]... <base> <head> <source>"
                .to_string(),
        );
    }
    let mut pos = positional.into_iter();
    Ok(MoveCheckArgs {
        repo,
        allowed,
        base: pos.next().unwrap_or_default(),
        head: pos.next().unwrap_or_default(),
        source: pos.next().unwrap_or_default(),
    })
}

/// Reject records whose base or head mode is not regular (symlink `120000`,
/// gitlink `160000`, ...). Prints the failure and returns `true` when the
/// command must abort with exit 1.
fn reject_non_regular_modes(records: &[RawDiffRecord]) -> bool {
    for record in records {
        if !is_regular_diff_mode(&record.src_mode) || !is_regular_diff_mode(&record.dst_mode) {
            println!(
                "move-check: FAIL {}: non-regular git mode {} -> {} (status {}); \
                 symlinks and submodules are never read as Rust source",
                escape_control_bytes(&record.path),
                record.src_mode,
                record.dst_mode,
                record.status
            );
            return true;
        }
    }
    false
}

/// Repository-relative paths of added (status `A`) `.rs` records.
fn added_rust_paths(records: &[RawDiffRecord]) -> Vec<&str> {
    records
        .iter()
        .filter(|record| {
            record.status == "A"
                && Path::new(&record.path)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("rs"))
        })
        .map(|record| record.path.as_str())
        .collect()
}

/// Change gate: only the declared source, newly added `.rs` files, and
/// explicit `--allow` paths may differ between the endpoints. Returns `true`
/// after printing the first gate violation.
fn change_gate_violation(
    records: &[RawDiffRecord],
    source: &str,
    added_rs: &[&str],
    allowed: &[String],
) -> bool {
    for record in records {
        let changed = record.path.as_str();
        if changed != source
            && !added_rs.contains(&changed)
            && !allowed.iter().any(|path| path == changed)
        {
            println!(
                "move-check: FAIL {}: only {}, new .rs files, and --allow paths may change",
                escape_control_bytes(changed),
                escape_control_bytes(source)
            );
            return true;
        }
    }
    false
}

/// Build a `path -> git mode` map from `git ls-tree -z <commit> -- <paths>`
/// for one endpoint. Paths absent at the endpoint are simply absent from the
/// map; the role gate turns that into the appropriate violation.
fn endpoint_mode_map(
    git_bin: &Path,
    repo: &str,
    commit: &str,
    paths: &[String],
    endpoint: &str,
) -> Result<BTreeMap<String, String>, String> {
    let mut args: Vec<&str> = vec!["ls-tree", "-z", commit, "--"];
    let path_refs: Vec<&str> = paths.iter().map(String::as_str).collect();
    args.extend(path_refs.iter().copied());
    let out = run_git_bytes(git_bin, repo, &args)?;
    let entries: Vec<TreeModeEntry> = parse_ls_tree_modes(&out)
        .map_err(|err| format!("{endpoint} ls-tree output malformed: {err}"))?;
    Ok(tree_mode_map(&entries))
}

/// Assign each explicitly inspected path its endpoint-presence role (Codex
/// High R3 P2-3): the declared source is `Source`; a `--allow` path introduced
/// by this diff (raw status `A`) is `AddedAllow`; every other `--allow`
/// path is `ExistingAllow`; diff-added `.rs` files are `AddedAllow`.
fn explicit_path_roles(
    records: &[RawDiffRecord],
    source: &str,
    added_rs: &[&str],
    allowed: &[String],
) -> BTreeMap<String, ExplicitPathRole> {
    let mut roles: BTreeMap<String, ExplicitPathRole> = BTreeMap::new();
    roles.insert(source.to_string(), ExplicitPathRole::Source);
    for path in allowed {
        let role = if records
            .iter()
            .any(|record| record.path == *path && record.status == "A")
        {
            ExplicitPathRole::AddedAllow
        } else {
            ExplicitPathRole::ExistingAllow
        };
        // A path already registered as the declared source keeps `Source`.
        roles.entry(path.clone()).or_insert(role);
    }
    for path in added_rs {
        roles
            .entry((*path).to_string())
            .or_insert(ExplicitPathRole::AddedAllow);
    }
    roles
}

/// Role-aware endpoint presence/mode gate for every explicitly inspected path
/// (declared source, `--allow` paths, diff-added `.rs` files). Returns
/// human-readable violation messages; an ls-tree/parse failure is returned as
/// `Err` so the caller exits 2 (startup/input fault) rather than verdict 1.
fn explicit_endpoint_violations(
    git_bin: &Path,
    repo: &str,
    base_commit: &str,
    head_commit: &str,
    roles: &BTreeMap<String, ExplicitPathRole>,
) -> Result<Vec<String>, String> {
    let paths: Vec<String> = roles.keys().cloned().collect();
    let base_modes = endpoint_mode_map(git_bin, repo, base_commit, &paths, "base")?;
    let head_modes = endpoint_mode_map(git_bin, repo, head_commit, &paths, "head")?;
    Ok(roles
        .iter()
        .filter_map(|(path, role)| {
            check_explicit_path_endpoint(path, *role, &base_modes, &head_modes)
        })
        .collect())
}

/// Run `git ls-tree -r -z <head>` once and return EVERY recursive tree entry
/// with its mode (Codex High R14 P1-5). The single listing feeds the regular
/// path set, the manifest blob scan, and the non-regular mode map so the CLI
/// no longer issues three independent full-tree listings.
///
/// The tree listing carries modes instead of using `--name-only` (Codex High
/// R6 P2-2), so symlinks (`120000`) and gitlinks (`160000`) are never handed
/// to the path gates or `git show` as if they were regular source or manifest
/// blobs.
fn head_all_tree_entries(
    git_bin: &Path,
    repo: &str,
    head_commit: &str,
) -> Result<Vec<TreeModeEntry>, String> {
    let bytes = run_git_bytes(git_bin, repo, &["ls-tree", "-r", "-z", head_commit])?;
    parse_ls_tree_modes(&bytes)
}

/// Split one complete head recursive tree listing into:
///
/// * `regular_paths` — paths with git modes `100644`/`100755`, the sole
///   input to the verifier's tree/reachability gates and Cargo target-root
///   extraction (R5 P1-6 removed the `.rs` extension filter, so non-`.rs`
///   regular paths such as `policy.inc` stay visible);
/// * `regular_entries` — the same regular records (with modes), used to select
///   manifest blobs for `git show` (non-regular entries are never shown);
/// * `nonregular_modes` — every other path mapped to its git mode
///   (`120000` symlink, `160000` gitlink/submodule, ...), threaded to the
///   verifier's R14 P1-5 activation gate.
fn split_head_tree_entries(
    entries: &[TreeModeEntry],
) -> (Vec<String>, Vec<TreeModeEntry>, BTreeMap<String, String>) {
    let mut regular_paths = Vec::new();
    let mut regular_entries = Vec::new();
    let mut nonregular_modes = BTreeMap::new();
    for entry in entries {
        if matches!(entry.mode.as_str(), "100644" | "100755") {
            regular_paths.push(entry.path.clone());
            regular_entries.push(entry.clone());
        } else {
            nonregular_modes.insert(entry.path.clone(), entry.mode.clone());
        }
    }
    (regular_paths, regular_entries, nonregular_modes)
}

/// Load every `Cargo.toml` blob among the REGULAR head tree entries
/// (repository root manifest plus every workspace member manifest). The blobs
/// feed [`extract_cargo_target_roots`] so explicit `[lib].path` and
/// `[[bin]]`/`[[test]]`/`[[example]]`/`[[bench]]` targets participate in
/// module resolution (R4 P1-3).
///
/// Codex High R6 P2-2: the manifest path test is exact
/// (`Cargo.toml` at the root or a path component suffix `/Cargo.toml`) so a
/// look-alike such as `NotCargo.toml` is not loaded as a manifest, and only
/// regular-mode blobs are read (the caller supplies the regular split).
fn head_manifest_blobs_from_entries(
    git_bin: &Path,
    repo: &str,
    head_commit: &str,
    regular_entries: &[TreeModeEntry],
) -> Result<Vec<(String, String)>, String> {
    let mut blobs = Vec::new();
    for entry in regular_entries {
        let path = &entry.path;
        if path != "Cargo.toml" && !path.ends_with("/Cargo.toml") {
            continue;
        }
        let text = run_git(git_bin, repo, &["show", &format!("{head_commit}:{path}")])?;
        blobs.push((path.clone(), text));
    }
    Ok(blobs)
}

/// The head-tree inputs the move verifier consumes after one recursive
/// `ls-tree -r -z` parse (Codex High R14 P1-5/P1-3).
struct HeadTreeContext {
    /// Regular-mode (`100644`/`100755`) head paths.
    tree_paths: Vec<String>,
    /// Cargo target roots collected from regular manifest blobs.
    target_roots: BTreeSet<String>,
    /// Every non-regular head path mapped to its git mode (`120000` symlink,
    /// `160000` gitlink, ...).
    nonregular_modes: BTreeMap<String, String>,
}

/// Load the head recursive tree exactly once via `ls-tree -r -z`, split it
/// into the regular path list and the non-regular mode map, and parse every
/// regular manifest blob to collect explicit/autodiscovered Cargo target
/// roots. The result is the tree input of
/// [`verify_pure_move_with_tree_modes`] (Codex High R14 P1-5/P1-3).
fn load_head_tree_context(
    git_bin: &Path,
    repo: &str,
    head_commit: &str,
) -> Result<HeadTreeContext, String> {
    let head_entries = head_all_tree_entries(git_bin, repo, head_commit)?;
    let (tree_paths, regular_entries, nonregular_modes) = split_head_tree_entries(&head_entries);
    let manifest_blobs =
        head_manifest_blobs_from_entries(git_bin, repo, head_commit, &regular_entries)?;
    let manifest_refs: Vec<(&str, &str)> = manifest_blobs
        .iter()
        .map(|(path, text)| (path.as_str(), text.as_str()))
        .collect();
    let target_roots = extract_cargo_target_roots(&manifest_refs, &tree_paths);
    Ok(HeadTreeContext {
        tree_paths,
        target_roots,
        nonregular_modes,
    })
}

/// Blob contents loaded for the declared source on both endpoints and for
/// every added Rust file at the head endpoint.
struct MoveSources {
    base_src: String,
    head_src: String,
    added_contents: Vec<(String, String)>,
}

/// Load all source texts the verifier needs via `git show <oid>:<path>`.
fn load_move_sources(
    git_bin: &Path,
    repo: &str,
    base_commit: &str,
    head_commit: &str,
    source: &str,
    added_rs: &[&str],
) -> Result<MoveSources, String> {
    let base_src = run_git(git_bin, repo, &["show", &format!("{base_commit}:{source}")])?;
    let head_src = run_git(git_bin, repo, &["show", &format!("{head_commit}:{source}")])?;
    let mut added_contents = Vec::with_capacity(added_rs.len());
    for path in added_rs {
        let body = run_git(git_bin, repo, &["show", &format!("{head_commit}:{path}")])?;
        added_contents.push(((*path).to_string(), body));
    }
    Ok(MoveSources {
        base_src,
        head_src,
        added_contents,
    })
}

fn cmd_move_check(args: &[String]) -> ExitCode {
    let opts = match parse_move_check_args(args) {
        Ok(opts) => opts,
        Err(msg) => {
            eprintln!("{}", escape_control_bytes(&msg));
            return ExitCode::from(2);
        }
    };
    let (repo, allowed) = (opts.repo.as_str(), &opts.allowed);
    let (base, head, source) = (opts.base.as_str(), opts.head.as_str(), opts.source.as_str());

    // Codex High R5 P1-1 / R6 P1-1: resolve the git executable through the
    // trust-boundary rules BEFORE any git invocation; a missing/decoy git is
    // exit 2. The resolver returns the canonical trusted binary path.
    let git_bin = match trusted_git::resolve_trusted_git(Path::new(repo)) {
        Ok(bin) => bin,
        Err(err) => {
            eprintln!("move-check: {}", escape_control_bytes(&err));
            return ExitCode::from(2);
        }
    };

    // P1-2: pin both endpoints to commit OIDs before any diff or blob access.
    let (base_commit, head_commit) = match resolve_pinned_commits(&git_bin, repo, base, head) {
        Ok(commits) => commits,
        Err(err) => {
            eprintln!("move-check: {}", escape_control_bytes(&err));
            return ExitCode::from(2);
        }
    };

    let records = match fetch_raw_diff_records(&git_bin, repo, &base_commit, &head_commit) {
        Ok(records) => records,
        Err(err) => {
            eprintln!("move-check: {}", escape_control_bytes(&err));
            return ExitCode::from(2);
        }
    };

    // Reject symlinks/gitlinks before any blob is read as Rust source.
    if reject_non_regular_modes(&records) {
        return ExitCode::from(1);
    }
    let added_rs = added_rust_paths(&records);

    if change_gate_violation(&records, source, &added_rs, allowed) {
        return ExitCode::from(1);
    }

    // P1-3/P2-3: role-aware endpoint presence and mode gate for every
    // explicitly inspected path (declared source, --allow paths, added .rs),
    // including unchanged paths so a missing allow path or an unchanged
    // `120000` symlink / `160000` gitlink is rejected before blob reads.
    let roles = explicit_path_roles(&records, source, &added_rs, allowed);
    match explicit_endpoint_violations(&git_bin, repo, &base_commit, &head_commit, &roles) {
        Ok(messages) => {
            if !messages.is_empty() {
                for message in messages {
                    println!("move-check: FAIL {}", escape_control_bytes(&message));
                }
                return ExitCode::from(1);
            }
        }
        Err(err) => {
            eprintln!("move-check: {}", escape_control_bytes(&err));
            return ExitCode::from(2);
        }
    }

    let sources = match load_move_sources(
        &git_bin,
        repo,
        &base_commit,
        &head_commit,
        source,
        &added_rs,
    ) {
        Ok(sources) => sources,
        Err(err) => {
            eprintln!("move-check: {}", escape_control_bytes(&err));
            return ExitCode::from(2);
        }
    };
    let added_refs: Vec<(&str, &str)> = sources
        .added_contents
        .iter()
        .map(|(path, body)| (path.as_str(), body.as_str()))
        .collect();

    // Codex High R14 P1-5/P1-3: parse the recursive head tree ONCE. Regular
    // entries are the sole input to the path/reachability gates, target-root
    // extraction, and manifest `git show` reads; every non-regular entry
    // (symlink `120000`, gitlink `160000`, ...) goes into the mode map the
    // verifier uses to reject module activations through links BEFORE any
    // linked target is read as Rust source.
    let head_context = match load_head_tree_context(&git_bin, repo, &head_commit) {
        Ok(context) => context,
        Err(err) => {
            eprintln!("move-check: {}", escape_control_bytes(&err));
            return ExitCode::from(2);
        }
    };

    let report = verify_pure_move_with_tree_modes(
        source,
        &sources.base_src,
        &sources.head_src,
        &added_refs,
        Some(&head_context.tree_paths),
        Some(&head_context.target_roots),
        Some(&head_context.nonregular_modes),
    );
    emit_move_report(&report, source, added_refs.len())
}

/// P1-2: resolve both revision endpoints to pinned commit OIDs.
fn resolve_pinned_commits(
    git_bin: &Path,
    repo: &str,
    base: &str,
    head: &str,
) -> Result<(String, String), String> {
    let base_commit = resolve_commit(git_bin, repo, base)
        .map_err(|err| format!("cannot resolve base revision `{base}`: {err}"))?;
    let head_commit = resolve_commit(git_bin, repo, head)
        .map_err(|err| format!("cannot resolve head revision `{head}`: {err}"))?;
    Ok((base_commit, head_commit))
}

/// Fetch `git diff --raw -z --no-renames` between pinned OIDs and parse the
/// NUL-separated raw records.
fn fetch_raw_diff_records(
    git_bin: &Path,
    repo: &str,
    base_commit: &str,
    head_commit: &str,
) -> Result<Vec<RawDiffRecord>, String> {
    let raw_out = run_git_bytes(
        git_bin,
        repo,
        &[
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--raw",
            "-z",
            "--no-renames",
            "--ignore-submodules=none",
            base_commit,
            head_commit,
        ],
    )?;
    parse_raw_diff_z(&raw_out).map_err(|err| format!("malformed `git diff --raw -z` output: {err}"))
}

/// Print advisory flags and the pass/fail summary of a move verification
/// report, returning the process exit code (`0` pass, `1` policy violation).
fn emit_move_report(report: &MoveCheckReport, source: &str, added_count: usize) -> ExitCode {
    for flag in &report.flags {
        println!(
            "move-check: look: {}: {}",
            escape_control_bytes(&flag.location),
            escape_control_bytes(&flag.message)
        );
    }
    if report.ok {
        println!(
            "move-check: pass: {} tokens moved from {} into {} new file(s)",
            report.moved_items,
            escape_control_bytes(source),
            added_count
        );
        ExitCode::SUCCESS
    } else {
        for violation in &report.violations {
            println!(
                "move-check: FAIL {}: {}",
                escape_control_bytes(&violation.location),
                escape_control_bytes(&violation.message)
            );
        }
        ExitCode::from(1)
    }
}

#[cfg(test)]
mod j_slim_support {
    //! Shared scratch/audit/git mechanics extracted from the ten R5-R15
    //! bin-local regression modules in this file.
    //!
    //! Each round module originally carried its own byte-identical TempDir
    //! RAII guard (only the historical `/tmp` prefix tag and the sequence
    //! static name differed), its own `excluded_keys`/`abs_key` wrappers
    //! around the production audit walker, and the same trusted-git runner
    //! prelude. This module is the single home for those copies; the
    //! per-round modules keep their test names, fixtures and assertions and
    //! reach the shared helpers through `use super::j_slim_support::... as
    //! <LocalName>` aliases, so every call site and every fully-qualified
    //! test path is unchanged.
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Process-wide sequence for scratch paths. The original per-module
    /// statics each started at zero; the pid plus the per-call label and the
    /// distinct historical prefix tags already kept paths unique. A shared
    /// sequence preserves uniqueness across modules as well.
    static J_SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

    /// Unique per-test scratch directory under the system temp root, removed
    /// recursively on [`Drop`].
    ///
    /// `prefix` is the exact historical tag the module-local guard embedded
    /// (for example `pr409-r6-main` for the `r5_main_tests` guard, which kept
    /// its original PR409 round spelling); `label` is the scenario tag. The
    /// path shape is `<temp>/<prefix>-<label>-<pid>-<seq>`, identical to the
    /// original guards apart from the shared sequence counter.
    pub(crate) struct JTempDir {
        path: PathBuf,
    }

    impl JTempDir {
        /// Create the scratch tree (all parent directories) and return the
        /// guard. Creation failures panic exactly as the original
        /// `create_dir_all(...).expect(...)` guards did.
        pub(crate) fn new(prefix: &str, label: &str) -> Self {
            let seq = J_SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("{prefix}-{label}-{}-{seq}", std::process::id()));
            fs::create_dir_all(&path).expect("create j slim shared scratch dir");
            Self { path }
        }

        /// Root of the scratch tree.
        pub(crate) fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for JTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Collect every `.rs` file under `root` with the strict collector and
    /// compute the cfg-test exclusion set through the production phase seed
    /// scan. This is the exact body of the `excluded_keys` copies carried by
    /// the r5/r6/r7/r9/r10/r11 modules.
    pub(crate) fn excluded_keys(root: &Path) -> BTreeSet<String> {
        let mut files = Vec::new();
        collect_rust_files_strict(root, &mut files).expect("strict collect");
        let roots = vec![root.to_path_buf()];
        cfg_test_excluded_paths(&files, &roots)
    }

    /// Canonical absolute key for a fixture path; thin wrapper over the
    /// production [`audit_abs_key`], matching every module-local `abs_key`.
    pub(crate) fn abs_key(path: &Path) -> String {
        audit_abs_key(path)
    }

    /// Collect every `.rs` file under `root` with the strict collector,
    /// returning the file list. This is the exact body of the r13
    /// `r13_collected_files` helper.
    pub(crate) fn collected_rust_files(root: &Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        collect_rust_files_strict(root, &mut files).expect("strict collect");
        files
    }

    /// Resolve the trusted host git for `repo` and build the same
    /// panic-on-failure runner closure the per-round tests used.
    ///
    /// Returns `(git_bin, repo_str, git)`: the binary path and owned repo
    /// string are returned so callers can still pass them to
    /// `resolve_commit` / `head_all_tree_entries`; the closure owns clones
    /// of both values and keeps the original panic text
    /// (`git {args:?} failed: {err}`).
    pub(crate) fn git_test_harness(repo: &Path) -> (PathBuf, String, impl Fn(&[&str]) -> String) {
        let git_bin =
            crate::trusted_git::resolve_trusted_git(repo).expect("the host provides a trusted git");
        let repo_str = repo.to_string_lossy().into_owned();
        let runner_bin = git_bin.clone();
        let runner_repo = repo_str.clone();
        let git = move |args: &[&str]| {
            run_git(&runner_bin, &runner_repo, args)
                .unwrap_or_else(|err| panic!("git {args:?} failed: {err}"))
        };
        (git_bin, repo_str, git)
    }

    /// Run the version-portable repository prelude shared by the real-git
    /// fixtures: `init -q`, force the `main` branch name with
    /// `symbolic-ref` (the trusted resolver may select a host git older than
    /// `git init -b`), and configure the per-round test identity supplied by
    /// the caller (the `r5`/`r6`/`r14` identity strings stay at the call
    /// sites).
    pub(crate) fn git_init_main<G: Fn(&[&str]) -> String>(git: &G, email: &str, name: &str) {
        git(&["init", "-q"]);
        git(&["symbolic-ref", "HEAD", "refs/heads/main"]);
        git(&["config", "user.email", email]);
        git(&["config", "user.name", name]);
    }
}

#[cfg(test)]
mod r5_main_tests {
    //! Codex High R5 regression tests for the bin-local trust resolver and the
    //! absolute-key cfg-test exclusion walker (P1-1, P1-6, P2-2, P2-3, P2-4).
    use super::j_slim_support::{
        JTempDir as R5TempDir, abs_key, excluded_keys, git_init_main, git_test_harness,
    };
    use super::*;

    /// Write a shell-script executable at `path` (parent dirs created).
    fn make_executable(path: &Path) -> PathBuf {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, "#!/bin/sh\nexit 0\n").expect("write executable");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(path).expect("stat executable").permissions();
            perms.set_mode(0o755);
            fs::set_permissions(path, perms).expect("chmod executable");
        }
        path.to_path_buf()
    }

    #[test]
    fn r5_p1_1_trusted_git_from_skips_decoys_and_contained_bins() {
        let tmp = R5TempDir::new("pr409-r6-main", "git-resolve");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo root");

        // Candidate 1: existing but non-executable -> skipped.
        let non_exec = tmp.path().join("decoy-nonexec/git");
        fs::create_dir_all(non_exec.parent().unwrap()).expect("decoy dir");
        fs::write(&non_exec, "not an executable").expect("write decoy");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).unwrap();
        }

        // Candidate 2: executable decoy INSIDE the canonical repository ->
        // candidate-controlled content must never be executed.
        let inside_repo = make_executable(&repo.join("planted-git"));

        // Candidate 3: executable outside the repo -> accepted and returned
        // as its canonical path (R6 P1-1: the resolver canonicalizes).
        let outside = make_executable(&tmp.path().join("trusted-bin/git"));

        let resolved = crate::trusted_git::resolve_trusted_git_from(
            &repo,
            vec![non_exec.clone(), inside_repo, outside.clone()].into_iter(),
        )
        .expect("an outside executable git candidate must win");
        assert_eq!(
            resolved,
            fs::canonicalize(&outside).unwrap_or(outside.clone())
        );

        // A symlink candidate pointing at an executable outside the repo is
        // accepted (target exec bit + containment validated via canonicalize)
        // but R6 P1-1 requires the CANONICAL TARGET path to be returned, never
        // the lexical symlink path.
        let real_target = make_executable(&tmp.path().join("real-git"));
        let link = tmp.path().join("link-git");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real_target, &link).expect("symlink git candidate");
        let resolved_link =
            crate::trusted_git::resolve_trusted_git_from(&repo, vec![link.clone()].into_iter())
                .expect("symlink to a trusted executable must be accepted");
        assert_eq!(
            resolved_link,
            fs::canonicalize(&real_target).expect("canonical symlink target"),
            "R6 P1-1: resolver must return the canonical target, not the lexical symlink {link:?}"
        );
        assert_ne!(resolved_link, link);

        // Every candidate invalid (missing, non-exec, directory) -> the fixed
        // startup error that the CLI maps to exit 2.
        let missing = tmp.path().join("nope/git");
        let dir_candidate = tmp.path().join("a-directory");
        fs::create_dir_all(&dir_candidate).expect("dir candidate");
        let err = crate::trusted_git::resolve_trusted_git_from(
            &repo,
            vec![missing, non_exec, dir_candidate].into_iter(),
        )
        .unwrap_err();
        assert!(
            err.contains("no trusted `git` executable found"),
            "unexpected resolver error: {err}"
        );
    }

    #[test]
    #[allow(clippy::case_sensitive_file_extension_comparisons)]
    fn r5_p1_1_resolve_trusted_git_drives_real_repo_and_p1_6_lists_all_paths() {
        // End-to-end through the production resolver + git runner: a real git
        // repository containing both a `.rs` file and a non-`.rs` include
        // target must have BOTH paths in the regular split of the single
        // head `ls-tree` listing (R5 P1-6 removed the `.rs` extension filter;
        // R14 P1-5 keeps one listing and splits modes).
        let tmp = R5TempDir::new("pr409-r6-main", "git-tree");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(repo.join("src")).expect("create src");
        let (git_bin, repo_str, git) = git_test_harness(&repo);
        assert!(
            git_bin.is_absolute(),
            "trusted git must be an absolute path"
        );
        // The trusted resolver prefers the fixed /usr/bin/git (which may be
        // older than the toolchain git on PATH); use the version-portable
        // symbolic-ref idiom instead of `git init -b`.
        git_init_main(&git, "r5@example.com", "r5");
        fs::write(repo.join("src/lib.rs"), "fn main() {}\n").expect("lib.rs");
        fs::write(
            repo.join("src/policy.inc"),
            "// source-relative include target\n",
        )
        .expect("policy.inc");
        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "base"]);
        let head = resolve_commit(&git_bin, &repo_str, "HEAD").expect("HEAD oid");

        let head_entries =
            head_all_tree_entries(&git_bin, &repo_str, &head).expect("ls-tree -r -z must succeed");
        let (all_paths, _regular_entries, _nonregular) = split_head_tree_entries(&head_entries);
        assert!(
            all_paths.contains(&"src/lib.rs".to_string()),
            "rust path listed: {all_paths:?}"
        );
        assert!(
            all_paths.contains(&"src/policy.inc".to_string()),
            "R5 P1-6: non-.rs regular paths must be passed through: {all_paths:?}"
        );
        assert!(
            all_paths.iter().any(|path| path.ends_with(".inc")),
            "the extension filter must be gone: {all_paths:?}"
        );
    }

    /// Parse the single `#[cfg(...)]` predicate out of a one-attribute fn.
    fn cfg_predicate_of(src: &str) -> syn::Meta {
        let file = syn::parse_file(src).expect("parse cfg fixture");
        let attrs = match &file.items[0] {
            syn::Item::Fn(func) => &func.attrs,
            _ => panic!("expected the first fixture item to be a fn"),
        };
        let attr = &attrs[0];
        match &attr.meta {
            syn::Meta::List(outer) => {
                syn::parse2::<syn::Meta>(outer.tokens.clone()).expect("parse predicate")
            }
            _ => panic!("expected a cfg list meta"),
        }
    }

    #[test]
    fn r5_p2_2_cfg_requires_test_contract_table() {
        // Exact R5 P2-2 contract for the predicate classifier.
        let cases: &[(&str, bool)] = &[
            ("#[cfg(test)]\nfn f() {}\n", true),
            ("#[cfg(not(test))]\nfn f() {}\n", false),
            ("#[cfg(all(test, unix))]\nfn f() {}\n", true),
            ("#[cfg(all(unix, feature = \"x\"))]\nfn f() {}\n", false),
            ("#[cfg(any(test, feature = \"x\"))]\nfn f() {}\n", false),
            ("#[cfg(any(test))]\nfn f() {}\n", true),
            ("#[cfg(feature = \"x\")]\nfn f() {}\n", false),
            ("#[cfg(unix)]\nfn f() {}\n", false),
            ("#[cfg(all())]\nfn f() {}\n", false),
            ("#[cfg(any())]\nfn f() {}\n", false),
            ("#[cfg(not(any(test)))]\nfn f() {}\n", false),
            ("#[cfg(all(not(test), unix))]\nfn f() {}\n", false),
        ];
        for (src, expected) in cases {
            let predicate = cfg_predicate_of(src);
            assert_eq!(
                cfg_requires_test(&predicate),
                *expected,
                "cfg_requires_test mismatch for fixture {src:?}"
            );
        }
    }

    #[test]
    fn r5_p2_2_cfg_attr_and_inner_attrs_follow_contract() {
        let file = syn::parse_file(
            "#[cfg_attr(test, allow(dead_code))]\nfn r5_cfg_attr_fn() {}\n\
             #[cfg(test)]\nfn r5_cfg_fn() {}\n",
        )
        .expect("parse attr fixture");
        let cfg_attr_fn = match &file.items[0] {
            syn::Item::Fn(func) => &func.attrs,
            _ => panic!("first item must be the cfg_attr fn"),
        };
        assert!(
            !cfg_attrs_require_test(cfg_attr_fn),
            "cfg_attr(test, ...) must never be treated as a test gate"
        );
        let cfg_fn = match &file.items[1] {
            syn::Item::Fn(func) => &func.attrs,
            _ => panic!("second item must be the cfg fn"),
        };
        assert!(cfg_attrs_require_test(cfg_fn));

        let inner_test = syn::parse_file("#![cfg(test)]\nfn f() {}\n").unwrap();
        assert!(file_has_inner_cfg_test(&inner_test));
        let inner_not = syn::parse_file("#![cfg(not(test))]\nfn f() {}\n").unwrap();
        assert!(!file_has_inner_cfg_test(&inner_not));
        let inner_all = syn::parse_file("#![cfg(all(test, unix))]\nfn f() {}\n").unwrap();
        assert!(file_has_inner_cfg_test(&inner_all));
    }

    #[test]
    fn r5_p2_3_audit_abs_key_matches_relative_absolute_and_lexical() {
        let cwd = std::env::current_dir().expect("cwd");
        let rel = Path::new("crates/spawn-core/src/lib.rs");
        assert_eq!(audit_abs_key(rel), audit_abs_key(&cwd.join(rel)));
        let dotted = cwd.join("crates/spawn-core/src/./../src/lib.rs");
        assert_eq!(audit_abs_key(rel), audit_abs_key(&dotted));
        assert!(audit_abs_key(rel).starts_with('/'));

        assert!(audit_is_src_target_root("lib.rs"));
        assert!(audit_is_src_target_root("main.rs"));
        assert!(audit_is_src_target_root("bin/foo.rs"));
        assert!(audit_is_src_target_root("bin/foo/main.rs"));
        assert!(!audit_is_src_target_root("bin/foo/bar.rs"));
        assert!(!audit_is_src_target_root("bin/.hidden.rs"));
        assert!(!audit_is_src_target_root("tests/foo.rs"));
        assert!(!audit_is_src_target_root("other.rs"));
    }

    #[cfg(unix)]
    #[test]
    fn r5_p2_4_symlinked_ancestor_prefix_is_rejected() {
        let tmp = R5TempDir::new("pr409-r6-main", "symlink");
        // On macOS the system temp root itself is reached through the OS
        // `/var -> /private/var` symlink; skip rather than false-fail there.
        if fs::canonicalize(tmp.path()).unwrap().as_path() != tmp.path() {
            eprintln!("r5_p2_4: skipping because the temp root is a symlink");
            return;
        }
        let real_parent = tmp.path().join("real-parent");
        fs::create_dir_all(real_parent.join("src")).expect("real src");
        fs::write(real_parent.join("src/lib.rs"), "pub fn x() {}\n").expect("lib");

        let link_parent = tmp.path().join("link-parent");
        std::os::unix::fs::symlink(&real_parent, &link_parent).expect("parent symlink");
        let via_link = link_parent.join("src");
        let err = reject_symlinked_ancestor(&via_link).unwrap_err();
        assert!(
            err.contains("symlinked path component"),
            "prefix walk must name the symlink: {err}"
        );
        let mut out = Vec::new();
        assert!(
            collect_rust_files_strict(&via_link, &mut out).is_err(),
            "strict collector must fail through a symlinked ancestor"
        );

        let mut out = Vec::new();
        collect_rust_files_strict(&real_parent.join("src"), &mut out).expect("real tree collects");
        assert_eq!(out.len(), 1, "one .rs file collected: {out:?}");

        let root_link = tmp.path().join("root-link");
        std::os::unix::fs::symlink(real_parent.join("src"), &root_link).expect("root symlink");
        let mut out = Vec::new();
        assert!(
            collect_rust_files_strict(&root_link, &mut out).is_err(),
            "a symlinked final root must be rejected"
        );
    }

    #[test]
    fn r5_p2_3_inline_test_subtree_excluded_but_shared_production_route_kept() {
        let tmp = R5TempDir::new("pr409-r6-main", "excl-shared");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("inner")).expect("inner dir");
        // `#[cfg(test)] mod inner { mod sub; }` must exclude inner/sub.rs via
        // the inline-stack recursion; `#[cfg(test)] mod test_mod;` seeds
        // test_mod.rs, whose explicit `#[path = "shared.rs"]` edge reaches
        // shared.rs — but the ungated top-level `mod shared;` gives shared.rs
        // a production route, so it stays audited (P2-2 descendant rule).
        fs::write(
            root.join("lib.rs"),
            "#[cfg(test)]\nmod inner {\n    mod sub;\n}\n\n\
             #[cfg(test)]\nmod test_mod;\n\nmod shared;\n",
        )
        .expect("lib.rs");
        fs::write(root.join("inner/sub.rs"), "pub fn test_only() {}\n").expect("sub");
        fs::write(
            root.join("test_mod.rs"),
            "#[path = \"shared.rs\"]\nmod shared;\n",
        )
        .expect("test_mod");
        fs::write(root.join("shared.rs"), "pub fn shared() {}\n").expect("shared");

        let excluded = excluded_keys(&root);
        assert!(
            excluded.contains(&abs_key(&root.join("inner/sub.rs"))),
            "inline #[cfg(test)] subtree must exclude inner/sub.rs: {excluded:?}"
        );
        assert!(
            excluded.contains(&abs_key(&root.join("test_mod.rs"))),
            "the test-gated out-of-line module is a test seed: {excluded:?}"
        );
        assert!(
            !excluded.contains(&abs_key(&root.join("shared.rs"))),
            "shared.rs has an ungated production route and must stay audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&abs_key(&root.join("lib.rs"))),
            "crate root is never excluded: {excluded:?}"
        );
    }

    #[test]
    fn r5_p2_2_conservative_cfg_edges_remain_production_reachable() {
        let tmp = R5TempDir::new("pr409-r6-main", "cfg-conservative");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(&root).expect("src dir");
        fs::write(
            root.join("lib.rs"),
            "#[cfg(not(test))]\nmod real;\n\n\
             #[cfg(any(test, feature = \"x\"))]\nmod maybe;\n\n\
             #[cfg_attr(test, allow(dead_code))]\nmod attr;\n",
        )
        .expect("lib.rs");
        fs::write(root.join("real.rs"), "pub fn real() {}\n").unwrap();
        fs::write(root.join("maybe.rs"), "pub fn maybe() {}\n").unwrap();
        fs::write(root.join("attr.rs"), "pub fn attr() {}\n").unwrap();

        let excluded = excluded_keys(&root);
        assert!(
            excluded.is_empty(),
            "not(test)/any(test,..)/cfg_attr edges are production routes: {excluded:?}"
        );
    }

    #[test]
    fn r5_p2_3_inner_cfg_test_orphan_excluded_plain_tests_dir_kept() {
        let tmp = R5TempDir::new("pr409-r6-main", "orphan");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("tests")).expect("tests dir");
        fs::write(root.join("lib.rs"), "pub fn prod() {}\n").expect("lib");
        fs::write(
            root.join("test_orphan.rs"),
            "#![cfg(test)]\npub fn t() {}\n",
        )
        .expect("orphan");
        fs::write(root.join("tests/evil.rs"), "pub fn evil() {}\n").expect("evil");

        let excluded = excluded_keys(&root);
        assert!(
            excluded.contains(&abs_key(&root.join("test_orphan.rs"))),
            "inner #![cfg(test)] file is a test-tree seed: {excluded:?}"
        );
        assert!(
            !excluded.contains(&abs_key(&root.join("tests/evil.rs"))),
            "a plain tests/ file without any test marker remains audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&abs_key(&root.join("lib.rs"))),
            "crate root stays audited: {excluded:?}"
        );
    }
}

#[cfg(test)]
mod r6_main_tests {
    //! Codex High R6 bin-local regression tests (P2-2 ls-tree modes and the
    //! exact Cargo.toml path filter; later R6 audit state-graph cases).
    use super::j_slim_support::{
        JTempDir as R6MainTempDir, abs_key, excluded_keys, git_init_main, git_test_harness,
    };
    use super::*;

    #[test]
    fn r6_p2_2_ls_tree_modes_filter_and_exact_manifest_paths() {
        // R6 P2-2 + R14 P1-5: the single `head_all_tree_entries` ls-tree
        // listing carries mode records; `split_head_tree_entries` keeps only
        // 100644/100755 regular entries in the path set and routes every
        // non-regular entry (120000 symlinks) into the mode map;
        // `head_manifest_blobs_from_entries` selects manifests by an exact
        // root-or-`/Cargo.toml` suffix test over regular entries only.
        let tmp = R6MainTempDir::new("pr409-r7-main", "ls-tree-modes");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(repo.join("crates/foo/src")).expect("foo src");
        fs::create_dir_all(repo.join("crates/linkmember")).expect("linkmember");
        fs::create_dir_all(repo.join("scripts")).expect("scripts");
        let (git_bin, repo_str, git) = git_test_harness(&repo);
        git_init_main(&git, "r6@example.com", "r6");

        fs::write(
            repo.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/foo\"]\n",
        )
        .expect("root manifest");
        fs::write(
            repo.join("crates/foo/Cargo.toml"),
            "[package]\nname = \"foo\"\nversion = \"0.1.0\"\n",
        )
        .expect("member manifest");
        // Look-alike path that ends with `Cargo.toml` as a substring but is
        // not a manifest path under the exact component rule.
        fs::write(repo.join("crates/NotCargo.toml"), "not a manifest\n").expect("look-alike");
        // A regular executable script keeps mode 100755 and must be listed.
        let script = repo.join("scripts/tool.sh");
        fs::write(&script, "#!/bin/sh\nexit 0\n").expect("tool script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        }
        // Symlink tree entries (mode 120000) must be excluded.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("../../Cargo.toml", repo.join("planted-link"))
                .expect("planted symlink");
            std::os::unix::fs::symlink(
                "../foo/Cargo.toml",
                repo.join("crates/linkmember/Cargo.toml"),
            )
            .expect("symlink manifest");
        }

        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "base"]);
        let head = resolve_commit(&git_bin, &repo_str, "HEAD").expect("HEAD oid");

        let entries = head_all_tree_entries(&git_bin, &repo_str, &head).expect("all entries");
        let (paths, regular_entries, nonregular_modes) = split_head_tree_entries(&entries);
        assert!(
            paths.contains(&"Cargo.toml".to_string()),
            "root manifest listed: {paths:?}"
        );
        assert!(
            paths.contains(&"crates/foo/Cargo.toml".to_string()),
            "member manifest listed: {paths:?}"
        );
        assert!(
            paths.contains(&"scripts/tool.sh".to_string()),
            "mode-100755 regular file kept: {paths:?}"
        );
        assert!(
            !paths.contains(&"planted-link".to_string()),
            "mode-120000 symlink excluded from regular paths: {paths:?}"
        );
        assert!(
            !paths.iter().any(|p| p.ends_with("linkmember/Cargo.toml")),
            "symlink manifest excluded from tree paths: {paths:?}"
        );
        // R14 P1-5: both symlink records survive in the non-regular mode map
        // with their exact git mode for the activation gate.
        assert_eq!(
            nonregular_modes.get("planted-link").map(String::as_str),
            Some("120000"),
            "root symlink recorded as non-regular: {nonregular_modes:?}"
        );
        assert_eq!(
            nonregular_modes
                .get("crates/linkmember/Cargo.toml")
                .map(String::as_str),
            Some("120000"),
            "symlink manifest recorded as non-regular: {nonregular_modes:?}"
        );

        let manifests =
            head_manifest_blobs_from_entries(&git_bin, &repo_str, &head, &regular_entries)
                .expect("manifest blobs");
        let mut manifest_paths: Vec<String> =
            manifests.iter().map(|(path, _)| path.clone()).collect();
        manifest_paths.sort();
        assert_eq!(
            manifest_paths,
            vec![
                "Cargo.toml".to_string(),
                "crates/foo/Cargo.toml".to_string()
            ],
            "exact root-or-/Cargo.toml filter plus regular-mode filter: {manifest_paths:?}"
        );
        assert!(
            manifests.iter().all(|(path, _)| !path.contains("NotCargo")),
            "look-alike NotCargo.toml must never be loaded as a manifest"
        );
    }

    /// R6 P2-4 (Codex High): the audit exclusion graph must walk module edges
    /// as a `(file_key, force_parent)` state graph. `lib.rs` loads
    /// `custom/loader.rs` through an explicit `#[path]`, so the loader's
    /// pathless `mod shared;` resolves with parent-directory force to
    /// `custom/shared.rs` (rustc layout), NOT the nonexistent
    /// `custom/loader/shared.rs`. A separate `#[cfg(test)] #[path]` edge to
    /// the same `custom/shared.rs` must therefore NOT exclude it: the
    /// production route marks it reachable and the purity audit still sees
    /// it. A gated pathless child declared inside the force-loaded loader
    /// (`mod helper;` -> `custom/helper.rs`) is still discovered as a test
    /// seed through the `(loader, true)` state and excluded.
    #[test]
    fn r6_p2_4_explicit_path_force_parent_state_graph() {
        let tmp = R6MainTempDir::new("pr409-r7-main", "p24-force-state");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("custom")).expect("custom dir");
        fs::write(
            root.join("lib.rs"),
            "#[path = \"custom/loader.rs\"]\nmod loader;\n\n\
             #[cfg(test)]\n#[path = \"custom/shared.rs\"]\nmod shared_test;\n",
        )
        .expect("lib.rs");
        fs::write(
            root.join("custom/loader.rs"),
            "mod shared;\n\n#[cfg(test)]\nmod helper;\n",
        )
        .expect("loader.rs");
        fs::write(
            root.join("custom/shared.rs"),
            "pub fn r6_p2_4_shared() -> u32 { 7 }\n",
        )
        .expect("shared.rs");
        fs::write(
            root.join("custom/helper.rs"),
            "pub fn r6_p2_4_helper() {}\n",
        )
        .expect("helper.rs");

        let excluded = excluded_keys(&root);
        let shared_key = abs_key(&root.join("custom/shared.rs"));
        let helper_key = abs_key(&root.join("custom/helper.rs"));
        let loader_key = abs_key(&root.join("custom/loader.rs"));
        let lib_key = abs_key(&root.join("lib.rs"));

        assert!(
            !excluded.contains(&shared_key),
            "P2-4: custom/shared.rs has a production route via the #[path]-loaded \
             loader's force-parent `mod shared;` and must stay audited even \
             though a #[cfg(test)] edge targets the same file: {excluded:?}"
        );
        assert!(
            excluded.contains(&helper_key),
            "a #[cfg(test)] pathless child of a force-parent-loaded file must \
             resolve against the parent dir and be excluded: {excluded:?}"
        );
        assert!(
            !excluded.contains(&loader_key),
            "the explicitly #[path]-loaded production loader stays audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&lib_key),
            "crate root stays audited: {excluded:?}"
        );
        assert_eq!(
            excluded,
            BTreeSet::from([helper_key]),
            "only the test-only helper twin is excluded in this layout: {excluded:?}"
        );
    }

    /// Control for R6 P2-4: a file reached ONLY by a cumulative-gated
    /// explicit `#[path]` edge is still seeded as a test-tree state (with the
    /// edge's target force mode) and excluded. The state-graph rework must
    /// not weaken the R5 test-tree exclusion contract.
    #[test]
    fn r6_p2_4_gated_explicit_path_twin_without_production_route_excluded() {
        let tmp = R6MainTempDir::new("pr409-r7-main", "p24-gated-twin");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("custom")).expect("custom dir");
        fs::write(
            root.join("lib.rs"),
            "#[cfg(test)]\n#[path = \"custom/test_only.rs\"]\nmod test_only;\n",
        )
        .expect("lib.rs");
        fs::write(
            root.join("custom/test_only.rs"),
            "pub fn r6_p2_4_test_only() {}\n",
        )
        .expect("test_only.rs");

        let excluded = excluded_keys(&root);
        let twin_key = abs_key(&root.join("custom/test_only.rs"));
        let lib_key = abs_key(&root.join("lib.rs"));
        assert!(
            excluded.contains(&twin_key),
            "the cfg(test) explicit-path target is a test-tree seed: {excluded:?}"
        );
        assert!(
            !excluded.contains(&lib_key),
            "crate root is never excluded: {excluded:?}"
        );
    }
}

#[cfg(test)]
mod r7_main_tests {
    //! Codex High R7 bin-local regression tests (finding P2-2: the test-tree
    //! seed scan must use only the force-parent modes actually reached by the
    //! production BFS for each file).
    use super::j_slim_support::{JTempDir as R7MainTempDir, abs_key, excluded_keys};
    use super::*;

    /// R7 P2-2 (the exact Codex layout proof): the crate root loads a file
    /// ONLY through an explicit `#[path = "custom/loader.rs"]` edge, so
    /// `loader.rs` is reached by the production BFS solely in the
    /// force-parent state (`(loader, true)`). Its `#[cfg(test)] mod helper;`
    /// must resolve pathless children against the declaring file's PARENT
    /// directory (`custom/helper.rs`) and exclude that twin. The unrelated
    /// stem-directory look-alike `custom/loader/helper.rs` (which carries real
    /// host IO and must stay audited) must NOT be excluded. The pre-R7 code
    /// additionally scanned every file under the default `force=false` state,
    /// which resolved the test child to the stem dir and falsely excluded the
    /// decoy.
    #[test]
    fn r7_p2_2_explicit_path_only_loader_seeds_force_parent_test_child() {
        let tmp = R7MainTempDir::new("pr409-r8-main", "p22-force-only");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("custom/loader")).expect("custom/loader dir");

        // The ONLY module edge from the crate root is the explicit #[path].
        fs::write(
            root.join("lib.rs"),
            "#[path = \"custom/loader.rs\"]\nmod loader;\n",
        )
        .expect("lib.rs");
        fs::write(
            root.join("custom/loader.rs"),
            "// Explicitly #[path]-loaded: pathless children resolve against\n\
             // custom/ (the declaring file's parent), not custom/loader/.\n\
             #[cfg(test)]\nmod helper;\n",
        )
        .expect("loader.rs");
        // Correct force-parent resolution target: test-only twin, excluded.
        fs::write(
            root.join("custom/helper.rs"),
            "pub fn r7_p2_2_force_parent_helper() {}\n",
        )
        .expect("custom/helper.rs");
        // Stem-directory decoy: an ordinary production file that happens to
        // live at the force=false resolution path. It contains host clock IO
        // so the end-to-end audit must name it (covered by the R8 probe).
        fs::write(
            root.join("custom/loader/helper.rs"),
            "use std::time::SystemTime;\n\
             pub fn r7_p2_2_stem_decoy_now() -> u64 {\n\
                 SystemTime::now()\n\
                     .duration_since(std::time::UNIX_EPOCH)\n\
                     .map(|d| d.as_secs())\n\
                     .unwrap_or(0)\n\
             }\n",
        )
        .expect("custom/loader/helper.rs");

        let excluded = excluded_keys(&root);
        let force_parent_helper = abs_key(&root.join("custom/helper.rs"));
        let stem_decoy = abs_key(&root.join("custom/loader/helper.rs"));
        let loader_key = abs_key(&root.join("custom/loader.rs"));
        let lib_key = abs_key(&root.join("lib.rs"));

        assert!(
            excluded.contains(&force_parent_helper),
            "the #[cfg(test)] child of a force-parent-only file resolves to \
             custom/helper.rs and is excluded: {excluded:?}"
        );
        assert!(
            !excluded.contains(&stem_decoy),
            "the unrelated stem-dir file custom/loader/helper.rs has no test \
             route and must stay audited (R7 P2-2 regression): {excluded:?}"
        );
        assert!(
            !excluded.contains(&loader_key),
            "the explicitly path-loaded production loader stays audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&lib_key),
            "crate root stays audited: {excluded:?}"
        );
        assert_eq!(
            excluded,
            BTreeSet::from([force_parent_helper]),
            "exactly the force-parent test twin is excluded: {excluded:?}"
        );
    }

    /// Control: a file with NO production route (an orphan test entry) keeps
    /// the R5 default `force=false` seed scan, so a `#[cfg(test)] mod helper;`
    /// inside it resolves against its stem directory and excludes that twin.
    /// The R7 map-driven seed must not drop the default for unreached files.
    #[test]
    fn r7_p2_2_orphan_file_keeps_default_force_false_seed() {
        let tmp = R7MainTempDir::new("pr409-r8-main", "p22-orphan-default");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("orphan_entry")).expect("orphan stem dir");
        // Crate root with no edge to orphan_entry at all.
        fs::write(root.join("lib.rs"), "pub fn r7_p2_2_lib() {}\n").expect("lib.rs");
        fs::write(root.join("orphan_entry.rs"), "#[cfg(test)]\nmod helper;\n")
            .expect("orphan_entry.rs");
        // force=false pathless resolution uses the stem directory.
        fs::write(
            root.join("orphan_entry/helper.rs"),
            "pub fn r7_p2_2_orphan_helper() {}\n",
        )
        .expect("orphan_entry/helper.rs");

        let excluded = excluded_keys(&root);
        let orphan_helper = abs_key(&root.join("orphan_entry/helper.rs"));
        assert!(
            excluded.contains(&orphan_helper),
            "an unreached file keeps the force=false stem-dir seed and its \
             cfg(test) child is excluded: {excluded:?}"
        );
    }
}

#[cfg(test)]
mod r9_main_tests {
    //! Codex High R9 P2-2 bin-local regression: a `#[cfg(test)]`-gated
    //! explicit-`#[path]` loader is absent from the production BFS, so the
    //! two-phase seeding must still expand it under its incoming
    //! force-parent mode via the phase-1 gated-edge seed and queue drain, and
    //! must never run the wrong `force=false` stem scan that excludes an
    //! unrelated production decoy at `custom/loader/helper.rs`.
    use super::j_slim_support::{JTempDir as R9MainTempDir, abs_key, excluded_keys};
    use super::*;

    /// R9 P2-2 exact Codex scenario: the crate root's only loader edge is
    /// both `#[cfg(test)]`-gated and explicit-`#[path]`. The loader is not
    /// production-reached, but phase 1 seeds it under `target_force=true`
    /// from the root's reached `force=false` state and drains its subtree:
    /// `mod helper;` resolves to `custom/helper.rs` (parent rule). The
    /// stem-path look-alike `custom/loader/helper.rs` (host-IO decoy) has no
    /// test route and must remain audited.
    #[test]
    fn r9_p2_2_cfg_test_gated_explicit_loader_keeps_stem_decoy_audited() {
        let tmp = R9MainTempDir::new("pr409-r9-main", "gated-explicit-loader");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("custom/loader")).expect("custom/loader dir");

        fs::write(
            root.join("lib.rs"),
            "#[cfg(test)]\n#[path = \"custom/loader.rs\"]\nmod loader;\n",
        )
        .expect("lib.rs");
        fs::write(root.join("custom/loader.rs"), "#[cfg(test)]\nmod helper;\n").expect("loader.rs");
        fs::write(
            root.join("custom/helper.rs"),
            "pub fn r9_p2_2_helper() {}\n",
        )
        .expect("custom/helper.rs");
        // Unrelated production file at the force=false stem resolution path,
        // carrying host IO so an end-to-end audit would flag it.
        fs::write(
            root.join("custom/loader/helper.rs"),
            "pub fn r9_p2_2_production_decoy() -> u32 {\n\
             let _ = std::fs::metadata(\"x\");\n\
             9\n\
             }\n",
        )
        .expect("custom/loader/helper.rs decoy");

        let excluded = excluded_keys(&root);
        let real_helper = abs_key(&root.join("custom/helper.rs"));
        let stem_decoy = abs_key(&root.join("custom/loader/helper.rs"));
        let loader_key = abs_key(&root.join("custom/loader.rs"));
        let lib_key = abs_key(&root.join("lib.rs"));

        assert!(
            excluded.contains(&real_helper),
            "the force-parent test twin custom/helper.rs is excluded: {excluded:?}"
        );
        assert!(
            excluded.contains(&loader_key),
            "the cfg(test)-only explicit loader itself is test-tree and excluded: {excluded:?}"
        );
        assert!(
            !excluded.contains(&stem_decoy),
            "the stem-dir decoy custom/loader/helper.rs must NOT be excluded \
             (R9 P2-2): {excluded:?}"
        );
        assert!(
            !excluded.contains(&lib_key),
            "the crate root stays audited: {excluded:?}"
        );
        assert_eq!(
            excluded,
            BTreeSet::from([loader_key, real_helper]),
            "exactly the gated loader and its force-parent test twin are excluded: {excluded:?}"
        );
    }

    /// Phase-2 orphan cluster: an unreferenced orphan root loads an explicit
    /// `#[path]` loader through a `#[cfg(test)]` edge. The phase-2 incoming
    /// force map must scan the orphan loader under force-parent mode so its
    /// child resolves to `sub/helper.rs`, while the `sub/loader/helper.rs`
    /// stem decoy stays audited.
    #[test]
    fn r9_p2_2_phase2_orphan_explicit_loader_uses_incoming_force() {
        let tmp = R9MainTempDir::new("pr409-r9-main", "phase2-orphan-explicit");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("sub/loader")).expect("sub/loader dir");

        // Crate root has no edge to the orphan cluster at all.
        fs::write(root.join("lib.rs"), "pub fn r9_p2_2_lib() {}\n").expect("lib.rs");
        fs::write(
            root.join("orphan_root.rs"),
            "#[cfg(test)]\n#[path = \"sub/loader.rs\"]\nmod loader;\n",
        )
        .expect("orphan_root.rs");
        fs::write(root.join("sub/loader.rs"), "#[cfg(test)]\nmod helper;\n")
            .expect("sub/loader.rs");
        fs::write(
            root.join("sub/helper.rs"),
            "pub fn r9_p2_2_orphan_helper() {}\n",
        )
        .expect("sub/helper.rs");
        fs::write(
            root.join("sub/loader/helper.rs"),
            "pub fn r9_p2_2_orphan_stem_decoy() -> u32 { 1 }\n",
        )
        .expect("sub/loader/helper.rs decoy");

        let excluded = excluded_keys(&root);
        let real_helper = abs_key(&root.join("sub/helper.rs"));
        let stem_decoy = abs_key(&root.join("sub/loader/helper.rs"));
        let loader_key = abs_key(&root.join("sub/loader.rs"));
        let orphan_root_key = abs_key(&root.join("orphan_root.rs"));

        assert!(
            excluded.contains(&real_helper),
            "phase-2 explicit loader's force-parent twin is excluded: {excluded:?}"
        );
        assert!(
            excluded.contains(&loader_key),
            "the orphan explicit loader is test-tree: {excluded:?}"
        );
        assert!(
            !excluded.contains(&stem_decoy),
            "the phase-2 stem decoy must not be excluded: {excluded:?}"
        );
        assert!(
            !excluded.contains(&orphan_root_key),
            "the orphan root file itself is not a test seed (only its gated \
             edge targets are): {excluded:?}"
        );
    }
}

#[cfg(test)]
mod r10_main_tests {
    //! Codex High R10 P2-1 bin-local regression: a loader file that carries a
    //! FILE-LEVEL inner `#![cfg(test)]` marker AND is reached through a
    //! `#[cfg(test)] #[path = "custom/loader.rs"] mod loader;` edge must enter
    //! the test tree only as `(loader, force_parent=true)` (phase 1a gated
    //! edge seed + drain). The phase-1b double seed under `force=false` used
    //! to also expand the loader's pathless `mod helper;` via the stem
    //! directory `custom/loader/`, falsely excluding the unrelated host-IO
    //! decoy `custom/loader/helper.rs`. A standalone inner-test orphan must
    //! still be seeded (phase 2 key seed under the default force mode) and
    //! excluded.
    use super::j_slim_support::{JTempDir as R10MainTempDir, abs_key, excluded_keys};
    use super::*;

    #[test]
    fn r10_p2_1_inner_cfg_test_loader_single_force_keeps_stem_decoy_and_excludes_orphan() {
        let tmp = R10MainTempDir::new("pr409-r10-main", "inner-loader-single-force");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("custom/loader")).expect("custom/loader dir");

        // Crate root: the only loader edge is both test-gated and explicit
        // #[path] (outer attributes on the child mod).
        fs::write(
            root.join("lib.rs"),
            "#[cfg(test)]\n#[path = \"custom/loader.rs\"]\nmod loader;\n",
        )
        .expect("lib.rs");
        // The loader itself carries a FILE-LEVEL inner #![cfg(test)] (the R10
        // shape that triggered the old both-modes double seed) and declares a
        // pathless child `mod helper;`.
        fs::write(
            root.join("custom/loader.rs"),
            "#![cfg(test)]\n\nmod helper;\n",
        )
        .expect("loader.rs");
        // Correct force-parent resolution target: custom/helper.rs is the
        // loader's parent-directory twin and belongs to the test tree.
        fs::write(
            root.join("custom/helper.rs"),
            "pub fn r10_p2_1_real_helper() {}\n",
        )
        .expect("custom/helper.rs");
        // Unrelated production file at the force=false STEM resolution path;
        // it carries host IO so an end-to-end audit would flag it if wrongly
        // excluded from the audit set.
        fs::write(
            root.join("custom/loader/helper.rs"),
            "pub fn r10_p2_1_stem_decoy() -> u32 {\n\
             let _ = std::fs::metadata(\"x\");\n\
             9\n\
             }\n",
        )
        .expect("custom/loader/helper.rs decoy");
        // Standalone inner-test orphan with no incoming edge: phase 2 must
        // seed the key itself under force=false and exclude it.
        fs::write(
            root.join("test_orphan.rs"),
            "#![cfg(test)]\n\nfn r10_p2_1_orphan_test() {\n    assert!(true);\n}\n",
        )
        .expect("test_orphan.rs");

        let excluded = excluded_keys(&root);
        let loader_key = abs_key(&root.join("custom/loader.rs"));
        let real_helper = abs_key(&root.join("custom/helper.rs"));
        let stem_decoy = abs_key(&root.join("custom/loader/helper.rs"));
        let orphan_key = abs_key(&root.join("test_orphan.rs"));
        let lib_key = abs_key(&root.join("lib.rs"));

        assert!(
            excluded.contains(&loader_key),
            "the inner-cfg-test explicit loader is test-tree and excluded: {excluded:?}"
        );
        assert!(
            excluded.contains(&real_helper),
            "the force-parent twin custom/helper.rs is excluded: {excluded:?}"
        );
        assert!(
            excluded.contains(&orphan_key),
            "the standalone inner #![cfg(test)] orphan must still be excluded \
             via phase-2 key seeding: {excluded:?}"
        );
        assert!(
            !excluded.contains(&stem_decoy),
            "the stem-dir decoy custom/loader/helper.rs must NOT be excluded \
             (R10 P2-1 single-force fix): {excluded:?}"
        );
        assert!(
            !excluded.contains(&lib_key),
            "the crate root stays audited: {excluded:?}"
        );
        assert_eq!(
            excluded,
            BTreeSet::from([loader_key, real_helper, orphan_key]),
            "exactly the loader, its force-parent test twin, and the \
             standalone orphan are excluded: {excluded:?}"
        );
    }
}

#[cfg(test)]
mod r11_main_tests {
    //! Codex High R11 Finding 4 bin-local regressions: phase-2 orphan force
    //! propagation must cross MULTI-HOP explicit `#[path]` chains. The R10
    //! single-pass scan evaluated every phase-2 orphan under `force=false`,
    //! so a nested explicit leaf reached through an inline module block
    //! resolved against the wrong stem directory; the inner-`#![cfg(test)]`
    //! leaf then expanded its pathless `mod helper;` to the stem decoy
    //! (`custom/inner/leaf/helper.rs`) instead of the real parent-twin
    //! (`custom/inner/helper.rs`). The R11 worklist propagates upgraded
    //! `target_force=true` states across the whole chain.
    use super::j_slim_support::{JTempDir as R11MainTempDir, abs_key, excluded_keys};
    use super::*;

    /// The unrelated stem-resolution decoy must remain in the audited set and
    /// its host-IO call must still produce the canonical `std::fs` path
    /// diagnostic through the real purity checker.
    fn decoy_still_audited(decoy: &Path) {
        let src = fs::read_to_string(decoy).expect("read decoy source");
        let diags = spawn_check::invariants::audit_core_purity(
            "crates/spawn-core/src/r11_f4_decoy.rs",
            &src,
        );
        assert!(
            diags
                .iter()
                .any(|d| d.message.contains("disallowed host IO/clock path")
                    && d.message.contains("`std::fs`")),
            "the stem decoy keeps its std::fs host-IO diagnostic: {diags:?}"
        );
    }

    #[test]
    fn r11_f4_exact_orphan_nested_inline_path_chain_excludes_real_helper() {
        let tmp = R11MainTempDir::new("pr409-r11-main", "exact-orphan-nested-chain");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("custom/inner/leaf")).expect("create chain dirs");

        // Crate root stays a plain production root and does NOT reference the
        // orphan chain, so every chain file is a phase-2 true orphan.
        fs::write(root.join("lib.rs"), "pub fn r11_f4_lib_root() {}\n").expect("lib.rs");

        // Phase-2 orphan: explicit #[path] to the loader.
        fs::write(
            root.join("orphan.rs"),
            r#"#[path = "custom/loader.rs"]
mod loader;
"#,
        )
        .expect("orphan.rs");

        // Loader reaches the leaf through an INLINE module block whose
        // #[path] is relative to the virtual `custom/inner/mod.rs` parent.
        fs::write(
            root.join("custom/loader.rs"),
            r#"mod inner {
    #[path = "leaf.rs"]
    mod leaf;
}
"#,
        )
        .expect("custom/loader.rs");

        // The leaf carries the file-level inner test marker and a pathless
        // child `mod helper;`.
        fs::write(
            root.join("custom/inner/leaf.rs"),
            "#![cfg(test)]\n\nmod helper;\n",
        )
        .expect("custom/inner/leaf.rs");

        // Correct force-parent resolution target: custom/inner/helper.rs.
        fs::write(
            root.join("custom/inner/helper.rs"),
            "pub fn r11_f4_real_helper() {}\n",
        )
        .expect("custom/inner/helper.rs");

        // Wrong force=false STEM resolution: custom/inner/leaf/helper.rs,
        // carrying host IO that must remain audited.
        fs::write(
            root.join("custom/inner/leaf/helper.rs"),
            "pub fn r11_f4_stem_decoy() -> u32 {\n\
             let _ = std::fs::metadata(\"x\");\n\
             9\n\
             }\n",
        )
        .expect("custom/inner/leaf/helper.rs decoy");

        let excluded = excluded_keys(&root);
        let leaf_key = abs_key(&root.join("custom/inner/leaf.rs"));
        let real_helper = abs_key(&root.join("custom/inner/helper.rs"));
        let decoy_key = abs_key(&root.join("custom/inner/leaf/helper.rs"));
        let loader_key = abs_key(&root.join("custom/loader.rs"));
        let orphan_key = abs_key(&root.join("orphan.rs"));
        let lib_key = abs_key(&root.join("lib.rs"));

        assert_eq!(
            excluded,
            BTreeSet::from([leaf_key.clone(), real_helper.clone()]),
            "R11 F4 exact chain must exclude only the inner-test leaf and its \
             force-parent helper: {excluded:?}"
        );
        assert!(
            !excluded.contains(&decoy_key),
            "the stem decoy custom/inner/leaf/helper.rs must stay audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&loader_key),
            "the loader itself is not inner-test marked and stays audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&orphan_key),
            "the orphan root is not inner-test marked and stays audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&lib_key),
            "the crate root stays audited: {excluded:?}"
        );
        decoy_still_audited(&root.join("custom/inner/leaf/helper.rs"));
    }

    #[test]
    fn r11_f4_arbitrary_depth_four_hop_chain_propagates_force() {
        let tmp = R11MainTempDir::new("pr409-r11-main", "deep-four-hop-chain");
        let root = tmp.path().join("ws/src");
        fs::create_dir_all(root.join("deep/inner/leaf")).expect("create deep chain dirs");

        fs::write(root.join("lib.rs"), "pub fn r11_f4_deep_lib_root() {}\n").expect("lib.rs");

        // Hop 0: orphan -> explicit #[path] loader1.
        fs::write(
            root.join("deep_orphan.rs"),
            r#"#[path = "deep/loader1.rs"]
mod loader1;
"#,
        )
        .expect("deep_orphan.rs");

        // Hop 1: loader1 contains an inline `mod inner` with an explicit
        // #[path] loader2 resolved via the virtual deep/inner/mod.rs parent.
        fs::write(
            root.join("deep/loader1.rs"),
            r#"mod inner {
    #[path = "loader2.rs"]
    mod loader2;
}
"#,
        )
        .expect("deep/loader1.rs");

        // Hop 2: loader2 explicitly loads leaf.
        fs::write(
            root.join("deep/inner/loader2.rs"),
            r#"#[path = "leaf.rs"]
mod leaf;
"#,
        )
        .expect("deep/inner/loader2.rs");

        // Hop 3: inner-test leaf with a pathless helper.
        fs::write(
            root.join("deep/inner/leaf.rs"),
            "#![cfg(test)]\n\nmod helper;\n",
        )
        .expect("deep/inner/leaf.rs");

        // Real force-parent helper.
        fs::write(
            root.join("deep/inner/helper.rs"),
            "pub fn r11_f4_deep_real_helper() {}\n",
        )
        .expect("deep/inner/helper.rs");

        // Stem decoy with host IO.
        fs::write(
            root.join("deep/inner/leaf/helper.rs"),
            "pub fn r11_f4_deep_stem_decoy() -> u32 {\n\
             let _ = std::fs::metadata(\"x\");\n\
             9\n\
             }\n",
        )
        .expect("deep/inner/leaf/helper.rs decoy");

        let excluded = excluded_keys(&root);
        let leaf_key = abs_key(&root.join("deep/inner/leaf.rs"));
        let real_helper = abs_key(&root.join("deep/inner/helper.rs"));
        let decoy_key = abs_key(&root.join("deep/inner/leaf/helper.rs"));
        let loader1_key = abs_key(&root.join("deep/loader1.rs"));
        let loader2_key = abs_key(&root.join("deep/inner/loader2.rs"));
        let orphan_key = abs_key(&root.join("deep_orphan.rs"));

        assert_eq!(
            excluded,
            BTreeSet::from([leaf_key.clone(), real_helper.clone()]),
            "R11 F4 arbitrary-depth chain must propagate force through every \
             hop and exclude only leaf + real helper: {excluded:?}"
        );
        assert!(
            !excluded.contains(&decoy_key),
            "the deep stem decoy must stay audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&loader1_key),
            "loader1 stays audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&loader2_key),
            "loader2 stays audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&orphan_key),
            "the deep orphan stays audited: {excluded:?}"
        );
        decoy_still_audited(&root.join("deep/inner/leaf/helper.rs"));
    }
}

#[cfg(test)]
mod r12_main_tests {
    //! Codex High R12 (PR #409, R11 review) Finding 4 regression: the exact
    //! workspace-sibling `#[path = "../custom/..."]` orphan fixture. The
    //! convergent phase-2 fixed point plus lexical normalization of relative
    //! `..` explicit paths must exclude exactly the inner-test leaf and its
    //! PARENT-relative helper, while the stem-relative host-IO decoy stays
    //! audited and still reports `ImpureCoreIo` / `` `std::fs` ``.
    use super::j_slim_support::{
        JTempDir as R12MainTempDir, abs_key as r12_abs_key, excluded_keys as r12_excluded_keys,
    };
    use super::*;

    #[test]
    fn r12_f4_exact_workspace_sibling_custom_path_fixture() {
        let tmp = R12MainTempDir::new("pr409-r12-main", "exact-workspace-sibling-custom");
        // The audited root is `ws` itself: `src/` and `custom/` are siblings,
        // so the orphan `#[path]` spellings climb one `..` component.
        let ws = tmp.path().join("ws");
        fs::create_dir_all(ws.join("src")).expect("create ws/src");
        fs::create_dir_all(ws.join("custom/loader/leaf")).expect("create custom tree");

        // Phase-2 orphan A: explicit relative path climbing into custom/.
        fs::write(
            ws.join("src/orphan_a.rs"),
            "#[path = \"../custom/loader.rs\"]\nmod loader;\n",
        )
        .expect("orphan_a.rs");

        // Phase-2 orphan B: explicit path directly at the inner-test leaf.
        fs::write(
            ws.join("src/orphan_b.rs"),
            "#[path = \"../custom/loader/leaf.rs\"]\nmod leaf;\n",
        )
        .expect("orphan_b.rs");

        // Loader reached from A; its pathless `mod leaf;` resolves (under the
        // converged force=true explicit-loaded state) against custom/ ... but
        // the real leaf lives at custom/loader/leaf.rs, so the decisive edge
        // is B's explicit one directly at the leaf.
        fs::write(ws.join("custom/loader.rs"), "mod leaf;\n").expect("custom/loader.rs");

        // The inner-`#![cfg(test)]` leaf with a pathless child helper.
        fs::write(
            ws.join("custom/loader/leaf.rs"),
            "#![cfg(test)]\n\nmod helper;\n",
        )
        .expect("custom/loader/leaf.rs");

        // Correct parent-relative helper: custom/loader/helper.rs — this is
        // the file the test-tree drain must exclude.
        fs::write(
            ws.join("custom/loader/helper.rs"),
            "pub fn r12_f4_real_parent_helper() {}\n",
        )
        .expect("custom/loader/helper.rs");

        // Stem-relative decoy: custom/loader/leaf/helper.rs. Under the old
        // phantom (leaf, false) stem resolution this was pulled into the
        // test tree and skipped; the fixed point seeds leaf under {true}
        // only, so the drain resolves the parent-relative helper and the
        // decoy remains audited with its std::fs host-IO diagnostic.
        let decoy_path = ws.join("custom/loader/leaf/helper.rs");
        fs::write(
            &decoy_path,
            "pub fn r12_f4_stem_decoy() -> u32 {\n\
             let _ = std::fs::read_to_string(\"x\");\n\
             9\n\
             }\n",
        )
        .expect("custom/loader/leaf/helper.rs decoy");

        let excluded = r12_excluded_keys(&ws);
        let leaf_key = r12_abs_key(&ws.join("custom/loader/leaf.rs"));
        let real_helper_key = r12_abs_key(&ws.join("custom/loader/helper.rs"));
        let decoy_key = r12_abs_key(&decoy_path);
        let loader_key = r12_abs_key(&ws.join("custom/loader.rs"));
        let orphan_keys = [
            r12_abs_key(&ws.join("src/orphan_a.rs")),
            r12_abs_key(&ws.join("src/orphan_b.rs")),
        ];

        assert_eq!(
            excluded,
            BTreeSet::from([leaf_key.clone(), real_helper_key.clone()]),
            "the exact R12 F4 fixture must exclude ONLY the inner-test leaf and \
             its parent-relative helper: {excluded:?}"
        );
        assert!(
            !excluded.contains(&decoy_key),
            "the stem-relative decoy must remain audited: {excluded:?}"
        );
        assert!(
            !excluded.contains(&loader_key),
            "custom/loader.rs is not inner-test marked and stays audited: {excluded:?}"
        );
        assert!(
            orphan_keys.iter().all(|key| !excluded.contains(key)),
            "the orphan roots stay audited: {excluded:?}"
        );

        // The decoy's host-IO call is still diagnosed through the real
        // purity checker with the canonical `std::fs` route and the
        // ImpureCoreIo kind.
        let src = fs::read_to_string(&decoy_path).expect("read decoy source");
        let diags = spawn_check::invariants::audit_core_purity(
            "crates/spawn-core/src/r12_f4_stem_decoy.rs",
            &src,
        );
        assert!(
            diags.iter().any(|d| d.kind == CheckKind::ImpureCoreIo
                && d.message.contains("disallowed host IO/clock path")
                && d.message.contains("`std::fs`")),
            "the stem decoy must still report ImpureCoreIo / `std::fs`: {diags:?}"
        );
    }
}

#[cfg(test)]
mod r13_main_tests {
    //! Codex High R13 (PR #409, R12 review) regression tests for the two
    //! `main.rs`-side R12 findings:
    //! - F4: an inline `#[path = "../custom"] mod inner { ... }` block (path
    //!   attribute on an INLINE block) must join `..` spellings with the
    //!   declaring parent and lexically normalize, so its gated child resolves
    //!   to the real `custom/helper.rs` rather than a conventional
    //!   `src/inner/helper.rs` decoy;
    //! - F5: the phase-2 incoming-force solver returns ONE complete unified
    //!   `BTreeMap<String, BTreeSet<bool>>`; a self-oscillating cyclic graph
    //!   terminates on the freshly derived consistent map (all `{false}` for
    //!   the minimal gadget), and an explicit edge converges to `{true}`.
    use super::j_slim_support::{
        JTempDir as R13MainTempDir, collected_rust_files as r13_collected_files,
    };
    use super::*;

    // ------------------------------------------------------------------
    // Finding 4: inline `#[path = "../custom"]` with lexical `..` climb.
    // ------------------------------------------------------------------

    #[test]
    fn r13_f4_inline_parent_path_climbs_to_custom_helper() {
        let tmp = R13MainTempDir::new("pr409-r13-main", "inline-parent-path");
        let ws = tmp.path().join("ws");
        fs::create_dir_all(ws.join("src/inner")).expect("create ws/src/inner");
        fs::create_dir_all(ws.join("custom")).expect("create ws/custom");

        // The path attribute sits on the INLINE block `mod inner { ... }`
        // (not on an out-of-line `mod inner;`). Its `../custom` spelling must
        // be joined against `src/` and normalized to `ws/custom`.
        fs::write(
            ws.join("src/lib.rs"),
            "#[path = \"../custom\"]\n\
             mod inner {\n\
             #[cfg(test)]\n\
             mod helper;\n\
             }\n",
        )
        .expect("ws/src/lib.rs");

        // The REAL helper reached through the normalized inline path
        // (`ws/custom/mod.rs` virtual declaring -> pathless `mod helper;`
        // resolves to `ws/custom/helper.rs` because `mod.rs`'s directory is
        // the parent).
        let real_helper = ws.join("custom/helper.rs");
        fs::write(&real_helper, "pub fn r13_f4_real_custom_helper() {}\n")
            .expect("ws/custom/helper.rs");

        // The DECOY at the conventional `src/inner/helper.rs` location. The
        // pre-fix code rejected the inline `..` path and substituted
        // `src/inner/mod.rs` as the virtual declaring file, so the gated
        // `mod helper;` resolved to THIS decoy and excluded it while the real
        // custom helper was missed. The decoy carries a host-IO call so the
        // purity checker can prove it stays audited.
        let decoy_helper = ws.join("src/inner/helper.rs");
        fs::write(
            &decoy_helper,
            "pub fn r13_f4_src_inner_decoy() -> u32 {\n\
             let _ = std::fs::read_to_string(\"x\");\n\
             9\n\
             }\n",
        )
        .expect("ws/src/inner/helper.rs decoy");

        let files = r13_collected_files(&ws);
        let real_key = audit_abs_key(&real_helper);
        let decoy_key = audit_abs_key(&decoy_helper);
        let lib_key = audit_abs_key(&ws.join("src/lib.rs"));

        // Both audited-root spellings must yield the SAME exact singleton
        // exclusion: the real custom helper only.
        for roots in [vec![ws.join("src")], vec![ws.clone()]] {
            let excluded = cfg_test_excluded_paths(&files, &roots);
            assert_eq!(
                excluded,
                BTreeSet::from([real_key.clone()]),
                "inline `#[path=\"../custom\"]` must resolve the gated helper \
                 to ws/custom/helper.rs for roots={roots:?}: {excluded:?}"
            );
            assert!(
                !excluded.contains(&decoy_key),
                "the conventional src/inner/helper.rs decoy must stay audited \
                 for roots={roots:?}: {excluded:?}"
            );
            assert!(
                !excluded.contains(&lib_key),
                "the production lib.rs stays production-reachable: {excluded:?}"
            );
        }

        // The decoy remains subject to the production purity audit and still
        // emits the canonical host-IO diagnostic.
        let decoy_src = fs::read_to_string(&decoy_helper).expect("read decoy");
        let diags = spawn_check::invariants::audit_core_purity(
            "crates/spawn-core/src/r13_f4_src_inner_decoy.rs",
            &decoy_src,
        );
        assert!(
            diags.iter().any(|d| d.kind == CheckKind::ImpureCoreIo
                && d.message.contains("disallowed host IO/clock path")
                && d.message.contains("`std::fs`")),
            "the src/inner decoy must still report ImpureCoreIo / `std::fs`: {diags:?}"
        );
    }

    // ------------------------------------------------------------------
    // Finding 5: unified phase-2 force map and oscillation termination.
    // ------------------------------------------------------------------

    /// Minimal self-oscillating gadget (verified against the Python oracle
    /// before encoding):
    ///
    /// ```text
    /// A = /r13_f5_osc/a.rs   root = /r13_f5_osc
    ///   mod g { #[path = "../../a.rs"] mod e; }   // g is pathless inline
    /// B = /r13_f5_osc/b.rs   root = /r13_f5_osc   // plain file, no edges
    /// ```
    ///
    /// Scanning A under force=false gives the inline block the virtual
    /// declaring `/r13_f5_osc/a/g/mod.rs`; the nested explicit
    /// `../../a.rs` normalizes to A itself with `target_force=true`, so the
    /// next map promotes A to `{true}`. Scanning A under force=true moves the
    /// virtual declaring to `/r13_f5_osc/g/mod.rs`; the same `../../a.rs`
    /// normalizes to `/a.rs`, which is outside the phase-2 key set, so the
    /// next map collapses back to `{false}`. The maps alternate S0<->S1 and
    /// the solver returns the freshly derived repeated S0 map.
    #[test]
    fn r13_f5_oscillating_two_node_graph_returns_unified_map() {
        let a_key = "/r13_f5_osc/a.rs".to_string();
        let b_key = "/r13_f5_osc/b.rs".to_string();
        let root = PathBuf::from("/r13_f5_osc");

        let mut parsed: BTreeMap<String, syn::File> = BTreeMap::new();
        parsed.insert(
            a_key.clone(),
            syn::parse_file("mod g {\n    #[path = \"../../a.rs\"]\n    mod e;\n}\n")
                .expect("oscillation gadget A parses"),
        );
        parsed.insert(
            b_key.clone(),
            syn::parse_file("pub fn r13_f5_b() {}\n").expect("oscillation gadget B parses"),
        );
        let root_for: BTreeMap<String, PathBuf> =
            BTreeMap::from([(a_key.clone(), root.clone()), (b_key.clone(), root)]);
        let include_tables = IncludeExportTables::build(&parsed, &root_for);
        let phase2: BTreeSet<String> = BTreeSet::from([a_key.clone(), b_key.clone()]);

        // The two scan states of A are the documented oscillation edges.
        let a_false = collect_audit_state_edges(&a_key, false, &parsed, &root_for, &include_tables);
        assert_eq!(
            a_false.len(),
            1,
            "A/false emits exactly the nested edge: {a_false:?}"
        );
        assert_eq!(
            a_false[0].target, a_key,
            "A/false nested path normalizes to A"
        );
        assert!(
            a_false[0].target_force,
            "the explicit nested edge carries force=true"
        );
        assert!(!a_false[0].gated, "the gadget edge is not test-gated");

        let a_true = collect_audit_state_edges(&a_key, true, &parsed, &root_for, &include_tables);
        assert!(
            a_true.iter().any(|e| e.target == "/a.rs"),
            "A/true nested path climbs past the root to the phantom /a.rs: {a_true:?}"
        );
        assert!(
            !a_true.iter().any(|e| e.target == a_key),
            "A/true must not self-reference A: {a_true:?}"
        );

        // The solver must return ONE complete map equal to the repeated S0
        // state: every key scanned only under {false}.
        let modes = discover_phase2_incoming_forces(&phase2, &parsed, &root_for, &include_tables);
        assert_eq!(modes.len(), 2, "the unified map covers every phase-2 key");
        assert_eq!(
            modes.get(&a_key),
            Some(&BTreeSet::from([false])),
            "oscillation termination returns the consistent S0 map for A: {modes:?}"
        );
        assert_eq!(
            modes.get(&b_key),
            Some(&BTreeSet::from([false])),
            "B has no incoming edges and keeps the default {{false}}: {modes:?}"
        );

        // Replay BOTH Phase-2 consumption passes over the returned unified
        // map exactly as `cfg_test_excluded_paths` does: no scan of A under
        // the phantom `true` state may occur, and the A/false self-edge is
        // the only A edge replayed.
        let mut replay_forces: Vec<(String, bool)> = Vec::new();
        let mut replay_edges: Vec<(String, bool, String, bool)> = Vec::new();
        for (key, seed_modes) in &modes {
            for force in seed_modes.iter().copied() {
                replay_forces.push((key.clone(), force));
                for edge in
                    collect_audit_state_edges(key, force, &parsed, &root_for, &include_tables)
                {
                    replay_edges.push((key.clone(), force, edge.target, edge.target_force));
                }
            }
        }
        assert!(
            replay_forces
                .iter()
                .any(|(k, f)| k.as_str() == a_key && !*f),
            "the unified map scans A under false: {replay_forces:?}"
        );
        assert!(
            !replay_forces.iter().any(|(k, f)| k.as_str() == a_key && *f),
            "the phantom A/true state must never be consumed by either pass: {replay_forces:?}"
        );
        assert!(
            replay_edges
                .iter()
                .any(|(from, force, target, target_force)| {
                    from.as_str() == a_key && !*force && target.as_str() == a_key && *target_force
                }),
            "the replayed A/false pass carries the unified self-edge: {replay_edges:?}"
        );
        assert!(
            !replay_edges.iter().any(|(from, force, target, _)| {
                from.as_str() == a_key && *force && target == "/a.rs"
            }),
            "the phantom /a.rs edge must not be replayed from the unified map: {replay_edges:?}"
        );
    }

    #[test]
    fn r13_f5_explicit_edge_converges_to_true_mode() {
        // Fixed-point guard: a top-level explicit `#[path = "b.rs"] mod b;`
        // edge is force-independent in its target_force=true, so the solver
        // converges (not oscillates) to B={true} while A stays {false}.
        let a_key = "/r13_f5_fix/a.rs".to_string();
        let b_key = "/r13_f5_fix/b.rs".to_string();
        let root = PathBuf::from("/r13_f5_fix");

        let mut parsed: BTreeMap<String, syn::File> = BTreeMap::new();
        parsed.insert(
            a_key.clone(),
            syn::parse_file("#[path = \"b.rs\"]\nmod b;\n").expect("fixed-point gadget A parses"),
        );
        parsed.insert(
            b_key.clone(),
            syn::parse_file("pub fn r13_f5_fix_b() {}\n").expect("fixed-point gadget B parses"),
        );
        let root_for: BTreeMap<String, PathBuf> =
            BTreeMap::from([(a_key.clone(), root.clone()), (b_key.clone(), root)]);
        let include_tables = IncludeExportTables::build(&parsed, &root_for);
        let phase2: BTreeSet<String> = BTreeSet::from([a_key.clone(), b_key.clone()]);

        let modes = discover_phase2_incoming_forces(&phase2, &parsed, &root_for, &include_tables);
        assert_eq!(
            modes.get(&a_key),
            Some(&BTreeSet::from([false])),
            "the explicit-edge source keeps its default scan mode: {modes:?}"
        );
        assert_eq!(
            modes.get(&b_key),
            Some(&BTreeSet::from([true])),
            "the explicit #[path] target converges to force=true: {modes:?}"
        );
    }
}

#[cfg(test)]
mod r14_main_tests {
    //! Codex High R14 P1-5: real-git in-process CLI integration for the
    //! non-regular head-tree activation gate. Each repository performs a
    //! valid function extraction (`r14_p1_5_moved_fn`: `src/lib.rs` ->
    //! `src/moved.rs`) and carries an UNCHANGED mode-120000 tree entry at
    //! `src/dormant` (either a symlink-to-file `src/dormant.rs` or a
    //! symlinked directory `src/dormant`). The head `src/lib.rs` optionally
    //! gains the activating `mod dormant;`.
    use super::j_slim_support::{JTempDir as R14MainTempDir, git_init_main, git_test_harness};
    use super::*;

    /// Build the two-commit fixture. `link_kind` is `"file"` (the link itself
    /// is `src/dormant.rs`, mode 120000, pointing at a regular target) or
    /// `"dir"` (`src/dormant` is a mode-120000 symlink to a directory).
    /// Returns the scratch guard and the pinned base commit OID.
    fn build_r14_symlink_move_repo(
        link_kind: &str,
        add_dormant_mod: bool,
    ) -> (R14MainTempDir, String) {
        let tmp = R14MainTempDir::new(
            "pr409-r14-main",
            &format!("p15-{link_kind}-{add_dormant_mod}"),
        );
        let repo = tmp.path().join("repo");
        fs::create_dir_all(repo.join("src")).expect("src dir");
        fs::write(
            repo.join("Cargo.toml"),
            "[package]\nname = \"r14sym\"\nversion = \"0.1.0\"\n",
        )
        .expect("Cargo.toml");
        let base_lib = "pub fn r14_p1_5_moved_fn() -> u32 {\n    42\n}\n\n\
                        pub fn r14_p1_5_keep() -> u32 {\n    7\n}\n";
        fs::write(repo.join("src/lib.rs"), base_lib).expect("base src/lib.rs");

        // The non-regular entry is planted in the BASE commit and never
        // touched by the head commit, so it is absent from the base..head diff
        // records and can only be observed through the recursive head tree map.
        #[cfg(unix)]
        {
            match link_kind {
                "file" => {
                    fs::write(
                        repo.join("src/dormant-target.rs"),
                        "pub fn r14_p1_5_dormant_target() -> u32 { 9 }\n",
                    )
                    .expect("dormant symlink target file");
                    std::os::unix::fs::symlink("dormant-target.rs", repo.join("src/dormant.rs"))
                        .expect("mode-120000 file symlink src/dormant.rs");
                }
                "dir" => {
                    fs::create_dir_all(repo.join("src/dormant-dir")).expect("dormant target dir");
                    fs::write(
                        repo.join("src/dormant-dir/mod.rs"),
                        "pub fn r14_p1_5_dormant_dir() -> u32 { 9 }\n",
                    )
                    .expect("dormant target dir mod.rs");
                    std::os::unix::fs::symlink("dormant-dir", repo.join("src/dormant"))
                        .expect("mode-120000 dir symlink src/dormant");
                }
                other => panic!("unknown r14 link kind: {other}"),
            }
        }

        let (git_bin, repo_str, git) = git_test_harness(&repo);
        git_init_main(&git, "r14@example.com", "r14");
        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "r14 base"]);
        let base_oid = resolve_commit(&git_bin, &repo_str, "HEAD").expect("base commit oid");

        // Head: the valid extraction plus the optional dormant activation.
        let mut head_lib = String::from("mod moved;\n");
        if add_dormant_mod {
            head_lib.push_str("mod dormant;\n");
        }
        head_lib.push_str("\npub fn r14_p1_5_keep() -> u32 {\n    7\n}\n");
        fs::write(repo.join("src/lib.rs"), head_lib).expect("head src/lib.rs");
        fs::write(
            repo.join("src/moved.rs"),
            "pub fn r14_p1_5_moved_fn() -> u32 {\n    42\n}\n",
        )
        .expect("head src/moved.rs");
        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "r14 head extraction"]);

        (tmp, base_oid)
    }

    fn run_r14_move_check_cli(repo: &Path, base_oid: &str) -> ExitCode {
        let args: Vec<String> = vec![
            "-C".to_string(),
            repo.to_string_lossy().into_owned(),
            base_oid.to_string(),
            "HEAD".to_string(),
            "src/lib.rs".to_string(),
        ];
        cmd_move_check(&args)
    }

    #[test]
    #[cfg(unix)]
    fn r14_p1_5_cli_symlink_file_activation_exits_1() {
        let (tmp, base_oid) = build_r14_symlink_move_repo("file", true);
        let code = run_r14_move_check_cli(tmp.path().join("repo").as_path(), &base_oid);
        assert_eq!(
            code,
            ExitCode::from(1),
            "an unchanged mode-120000 `src/dormant.rs` activated by a new \
             `mod dormant;` alongside a valid extraction must be rejected"
        );
    }

    #[test]
    #[cfg(unix)]
    fn r14_p1_5_cli_symlinked_directory_activation_exits_1() {
        let (tmp, base_oid) = build_r14_symlink_move_repo("dir", true);
        let code = run_r14_move_check_cli(tmp.path().join("repo").as_path(), &base_oid);
        assert_eq!(
            code,
            ExitCode::from(1),
            "an unchanged mode-120000 `src/dormant` symlinked directory activated \
             by a new `mod dormant;` alongside a valid extraction must be rejected"
        );
    }

    #[test]
    #[cfg(unix)]
    fn r14_p1_5_cli_unactivated_symlink_with_valid_extraction_passes() {
        let (tmp, base_oid) = build_r14_symlink_move_repo("file", false);
        let code = run_r14_move_check_cli(tmp.path().join("repo").as_path(), &base_oid);
        assert_eq!(
            code,
            ExitCode::SUCCESS,
            "a valid extraction whose head does not declare the planted symlink \
             module must pass even though the non-regular entry exists in the tree"
        );
    }

    // ------------------------------------------------------------------
    // Codex High R14 P2-2: inline `#[path = "fixtures.rs"]` treats the
    // spelling as a DIRECTORY base for the inline block's children, so
    // `#[cfg(test)] mod helper;` resolves to `src/fixtures.rs/helper.rs`.
    // ------------------------------------------------------------------

    #[test]
    fn r14_p2_2_inline_rs_suffix_path_directory_geometry() {
        let tmp = R14MainTempDir::new("pr409-r14-main", "p22-inline-rs-dir");
        let repo = tmp.path().join("crate");
        // A real DIRECTORY whose name ends in `.rs` (the rustc layout the
        // finding proves: `fixtures.rs/helper.rs`).
        fs::create_dir_all(repo.join("src/fixtures.rs")).expect("src/fixtures.rs directory");
        fs::write(
            repo.join("Cargo.toml"),
            "[package]\nname = \"r14p22\"\nversion = \"0.1.0\"\n",
        )
        .expect("Cargo.toml");
        fs::write(
            repo.join("src/lib.rs"),
            "mod helper;\n\n\
             #[cfg(test)]\n\
             #[path = \"fixtures.rs\"]\n\
             mod test_fixtures {\n\
                 #[cfg(test)]\n\
                 mod helper;\n\
             }\n",
        )
        .expect("src/lib.rs");
        fs::write(
            repo.join("src/helper.rs"),
            "pub fn r14_p2_2_prod_helper() -> u32 {\n\
             let _ = std::fs::read_to_string(\"prod\");\n\
             1\n}\n",
        )
        .expect("src/helper.rs production module");
        let fixture_helper = repo.join("src/fixtures.rs/helper.rs");
        fs::write(
            &fixture_helper,
            "pub fn r14_p2_2_fixture_helper() -> u32 {\n\
             let _ = std::fs::read_to_string(\"fix\");\n\
             2\n}\n",
        )
        .expect("src/fixtures.rs/helper.rs test-only module");

        let mut files = Vec::new();
        collect_rust_files_strict(&repo, &mut files).expect("strict collect");
        let prod_key = audit_abs_key(&repo.join("src/helper.rs"));
        let fixture_key = audit_abs_key(&fixture_helper);
        let lib_key = audit_abs_key(&repo.join("src/lib.rs"));

        // Both the `src`-dir and the crate-dir root spellings must yield the
        // exact singleton exclusion: only the test-only directory subtree.
        for roots in [vec![repo.join("src")], vec![repo.clone()]] {
            let excluded = cfg_test_excluded_paths(&files, &roots);
            assert_eq!(
                excluded,
                BTreeSet::from([fixture_key.clone()]),
                "P2-2: `src/fixtures.rs/helper.rs` is the sole test exclusion for \
                 roots={roots:?}; the old explicit-file branch mis-resolved the \
                 gated child to `src/helper.rs` and excluded nothing here: {excluded:?}"
            );
            assert!(
                !excluded.contains(&prod_key),
                "the production `mod helper;` target `src/helper.rs` stays audited: {excluded:?}"
            );
            assert!(
                !excluded.contains(&lib_key),
                "`src/lib.rs` stays production-reachable: {excluded:?}"
            );
        }
    }

    // ------------------------------------------------------------------
    // Codex High R14 P2-3: `audit-core <crate>` (package directory rather
    // than `<crate>/src`) must map the `src/...` tree onto the `<crate>/src`
    // target-root base so plain production module edges resolve.
    // ------------------------------------------------------------------

    #[test]
    fn r14_p2_3_audit_core_crate_root_keeps_shared_production_helper() {
        let tmp = R14MainTempDir::new("pr409-r14-main", "p23-audit-core-root");
        let repo = tmp.path().join("r14p23crate");
        fs::create_dir_all(repo.join("src")).expect("src directory");
        fs::write(
            repo.join("Cargo.toml"),
            "[package]\nname = \"r14p23\"\nversion = \"0.1.0\"\n",
        )
        .expect("Cargo.toml");
        // The plain production edge `mod helper;` must resolve to
        // `src/helper.rs` even though the audit root is the crate directory.
        // The same file is aliased by a test-gated explicit `#[path]` edge;
        // the production route wins and the file stays audited.
        fs::write(
            repo.join("src/lib.rs"),
            "mod helper;\n\n\
             #[cfg(test)]\n\
             #[path = \"helper.rs\"]\n\
             mod test_alias;\n",
        )
        .expect("src/lib.rs");
        let helper = repo.join("src/helper.rs");
        fs::write(
            &helper,
            "pub fn r14_p2_3_helper() -> u32 {\n\
             let _ = std::fs::read_to_string(\"core\");\n\
             3\n}\n",
        )
        .expect("src/helper.rs with host IO");

        let mut files = Vec::new();
        collect_rust_files_strict(&repo, &mut files).expect("strict collect");
        let helper_key = audit_abs_key(&helper);
        let excluded = cfg_test_excluded_paths(&files, std::slice::from_ref(&repo));
        assert!(
            !excluded.contains(&helper_key),
            "P2-3: `src/helper.rs` has a production route via plain `mod helper;` \
             and must not be excluded when audit-core is given the crate dir: {excluded:?}"
        );

        // End-to-end CLI proof: the helper's `std::fs` call is a live
        // ImpureCoreIo finding (the CORE_PURITY_BASELINE only pins spawn-core
        // repo-relative paths), so `audit-core <crate>` exits 1. Before the
        // root fix the plain edge mis-resolved to `src/lib/helper.rs`, the
        // shared helper was treated as test-only and skipped, and the command
        // exited 0.
        let args = vec![repo.to_string_lossy().into_owned()];
        let code = cmd_audit_core(&args);
        assert_eq!(
            code,
            ExitCode::from(1),
            "audit-core on the crate directory must audit `src/helper.rs` and fail \
             on its disallowed `std::fs` host-IO call"
        );

        let helper_src = fs::read_to_string(&helper).expect("read helper source");
        let diags = spawn_check::invariants::audit_core_purity("r14p23/src/helper.rs", &helper_src);
        assert!(
            diags
                .iter()
                .any(|d| d.kind == CheckKind::ImpureCoreIo && d.message.contains("`std::fs`")),
            "`src/helper.rs` must emit ImpureCoreIo naming `std::fs`: {diags:?}"
        );
    }

    // ------------------------------------------------------------------
    // Codex High R14 P2-4: the phase-2 solver is linear in edge collection
    // via per-(node,force) caching and a refcounted bitmask worklist.
    // ------------------------------------------------------------------

    #[test]
    fn r14_p2_4_linear_chain_200_converges_with_cached_edge_bound() {
        const N: usize = 200;
        let root = PathBuf::from("/r14_p2_4_chain");
        let mut parsed: BTreeMap<String, syn::File> = BTreeMap::new();
        let mut root_for: BTreeMap<String, PathBuf> = BTreeMap::new();
        let mut phase2: BTreeSet<String> = BTreeSet::new();
        let mut keys: Vec<String> = Vec::with_capacity(N);
        for i in 0..N {
            let key = format!("/r14_p2_4_chain/f{i}.rs");
            keys.push(key.clone());
            phase2.insert(key.clone());
            root_for.insert(key.clone(), root.clone());
            // Every link is a top-level OUT-OF-LINE explicit `#[path]` edge,
            // so its target carries target_force=true under either scan force.
            let src = if i + 1 < N {
                format!("#[path = \"f{}.rs\"]\nmod next;\n", i + 1)
            } else {
                "pub fn r14_p2_4_chain_end() {}\n".to_string()
            };
            parsed.insert(key, syn::parse_file(&src).expect("chain file parses"));
        }
        let index: BTreeMap<String, usize> = keys
            .iter()
            .enumerate()
            .map(|(idx, key)| (key.clone(), idx))
            .collect();
        let include_tables = IncludeExportTables::build(&parsed, &root_for);

        // Count actual `collect_audit_state_edges` evaluations through the
        // counted variant of the solver core.
        let mut calls = 0usize;
        let masks = solve_phase2_mode_masks(N, |node, force| {
            calls += 1;
            let raw =
                collect_audit_state_edges(&keys[node], force, &parsed, &root_for, &include_tables);
            raw.into_iter()
                .filter_map(|edge| {
                    index
                        .get(&edge.target)
                        .map(|&target| (target, edge.target_force))
                })
                .collect::<Vec<_>>()
        });

        // Hand trace: the initial `{false}` seed collects all N false slots
        // (200); each of f1..f199 flips 1 -> 2 once and activates its true
        // slot (199 more); deactivation reuses the cached false list. Total
        // 399 <= 2N = 400 — the old whole-map re-walk would have re-collected
        // every state on every iteration (O(N^2) edge walks).
        assert_eq!(
            calls, 399,
            "each (node, force) edge list is collected at most once: {calls}"
        );
        assert!(
            calls <= 2 * N,
            "cached collection bound 2N: {calls} <= {}",
            2 * N
        );

        let id_of = |name: &str| -> usize {
            *index
                .get(&format!("/r14_p2_4_chain/{name}"))
                .expect("chain key indexed")
        };
        assert_eq!(
            masks[id_of("f0.rs")],
            1,
            "the un-pointed-at chain head f0 keeps the default {{false}} mask"
        );
        for i in 1..N {
            assert_eq!(
                masks[id_of(&format!("f{i}.rs"))],
                2,
                "f{i} receives an explicit target_force=true edge and converges to {{true}}"
            );
        }

        // The production entry returns the same unified map the two Phase-2
        // consumption passes read.
        let modes = discover_phase2_incoming_forces(&phase2, &parsed, &root_for, &include_tables);
        assert_eq!(
            modes.get(&keys[0]),
            Some(&BTreeSet::from([false])),
            "production map: chain head f0 = {{false}}"
        );
        for (i, key) in keys.iter().enumerate().skip(1) {
            assert_eq!(
                modes.get(key),
                Some(&BTreeSet::from([true])),
                "production map: f{i} = {{true}}"
            );
        }
    }
}

#[cfg(test)]
mod r15_main_tests {
    //! Codex High R15 F5 bin-local regression tests: raw module identifiers
    //! (`mod r#type;`) must resolve audit candidate keys through the filesystem
    //! name `type` while the raw spelling stays in the parsed identifier.
    use super::j_slim_support::JTempDir as R15MainTempDir;
    use super::*;

    #[test]
    fn r15_f5_audit_candidates_strip_raw_prefix() {
        let tmp = R15MainTempDir::new("pr409-r15-main", "raw-mod-candidates");
        let crate_root = tmp.path().join("crate");
        // The audit walker's root_abs is the audited source directory
        // (`.../crate/src`), so `src/lib.rs` strips to the target-root spelling
        // `lib.rs` and pathless children resolve against `.../crate/src`.
        let src_root = crate_root.join("src");
        fs::create_dir_all(&src_root).expect("src dir");
        fs::write(src_root.join("lib.rs"), "mod r#type;\n").expect("lib.rs");

        let declaring = src_root.join("lib.rs");
        let candidates = resolve_audit_mod_candidates(&declaring, "r#type", false, &src_root);
        assert_eq!(
            candidates.len(),
            2,
            "pathless raw mod yields two candidates"
        );
        assert!(
            candidates.iter().any(|k| k.ends_with("/src/type.rs")),
            "raw ident must probe src/type.rs, got {candidates:?}"
        );
        assert!(
            candidates.iter().any(|k| k.ends_with("/src/type/mod.rs")),
            "raw ident must probe src/type/mod.rs, got {candidates:?}"
        );
        assert!(
            candidates.iter().all(|k| !k.contains("r#")),
            "candidate keys must use the filesystem name without r#, got {candidates:?}"
        );

        // force_parent mode (non-mod.rs declaring file) uses the parent dir.
        let loader = src_root.join("custom/loader.rs");
        fs::create_dir_all(loader.parent().unwrap()).expect("custom dir");
        fs::write(&loader, "mod r#type;\n").expect("loader.rs");
        let forced = resolve_audit_mod_candidates(&loader, "r#type", true, &src_root);
        assert!(
            forced.iter().any(|k| k.ends_with("/src/custom/type.rs")),
            "force-parent raw mod must probe src/custom/type.rs, got {forced:?}"
        );
        assert!(forced.iter().all(|k| !k.contains("r#")));
    }

    #[test]
    fn r15_f5_walk_audit_mod_raw_inline_default_base() {
        let tmp = R15MainTempDir::new("pr409-r15-main", "raw-inline-walk");
        let crate_root = tmp.path().join("crate");
        let src_root = crate_root.join("src");
        fs::create_dir_all(&src_root).expect("src dir");
        let declaring = src_root.join("lib.rs");
        fs::write(&declaring, "mod r#inner { mod child; }\n").expect("lib.rs");

        let file = syn::parse_file("mod r#inner { mod child; }\n").expect("raw inline parses");
        let syn::Item::Mod(module) = &file.items[0] else {
            panic!("expected the parsed item to be Item::Mod");
        };

        let ctx = AuditDeclCtx {
            declaring: declaring.clone(),
            force_parent: false,
            test_stack: false,
            root_abs: src_root.clone(),
            include_base: src_root.clone(),
        };
        let mut edges = Vec::new();
        let include_tables = IncludeExportTables::default();
        let file_key = audit_abs_key(&declaring);
        let scope = AuditModWalkScope {
            module_scope: &[],
            file_key: &file_key,
            include_tables: &include_tables,
        };
        walk_audit_mod(
            module,
            &ctx,
            &BTreeSet::new(),
            &BTreeMap::new(),
            &scope,
            &mut edges,
        );

        assert!(
            !edges.is_empty(),
            "the raw inline module must recurse into its child edge"
        );
        assert!(
            edges
                .iter()
                .any(|e| e.target.ends_with("/src/inner/child.rs")),
            "inline default base must join the stripped FS name `inner`, \
             got targets {:?}",
            edges.iter().map(|e| &e.target).collect::<Vec<_>>()
        );
        assert!(
            edges.iter().all(|e| !e.target.contains("r#")),
            "walked edge targets must not contain the raw prefix: {edges:?}"
        );
    }
}

#[cfg(test)]
mod audit179_main_tests {
    //! Audit 179 unit regression tests for the worklist fixed-point solver
    //! (P2-4), isolated git HOME identity verification (P2-2), and git version
    //! / config-key / PATH hardening helpers (P0-1, P2-1).
    use super::j_slim_support::JTempDir;
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn p2_4_500_module_reverse_alias_chain_worklist_fast() {
        let root = PathBuf::from("/audit179_p2_4");
        let file_key = "/audit179_p2_4/src/lib.rs".to_string();
        let mut src = String::new();
        for i in 0..499 {
            let _ = writeln!(src, "mod m{i} {{ pub use crate::m{}::go; }}", i + 1);
        }
        src.push_str("mod m499 { pub use std::include as go; }\n");
        for i in 0..499 {
            let _ = writeln!(src, "use a{} as a{i};", i + 1);
        }
        src.push_str("use crate::m0 as a499;\n");
        src.push_str("a0::go!(\"evil.inc\");\n");

        let parsed_file = syn::parse_file(&src).expect("500-module chain parses");
        let parsed = BTreeMap::from([(file_key.clone(), parsed_file)]);
        let root_for = BTreeMap::from([(file_key.clone(), root.join("src"))]);

        let start = Instant::now();
        let tables = IncludeExportTables::build(&parsed, &root_for);
        let edges = collect_audit_state_edges(&file_key, false, &parsed, &root_for, &tables);
        let elapsed = start.elapsed();

        assert!(
            edges.iter().any(|e| e.target.ends_with("/src/evil.inc")),
            "500-module reverse alias chain must emit evil.inc include edge: {edges:?}"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "worklist fixed point + edge walk on 500-module reverse chain must finish in < 500ms, took {elapsed:?}"
        );
    }

    #[test]
    fn p2_2_isolated_git_home_verifies_empty_and_identity() {
        let home = isolated_git_home().expect("isolated git home must initialize");
        assert!(home.is_dir());
        assert!(
            fs::read_dir(home)
                .expect("read isolated home")
                .next()
                .is_none(),
            "isolated git home must remain empty"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let meta = fs::symlink_metadata(home).expect("stat isolated home");
            assert_eq!(meta.permissions().mode() & 0o777, 0o700);

            // Tampered non-empty directory fails verification.
            let tmp = JTempDir::new("a179-home", "tamper");
            let fake_dir = tmp.path().join("home");
            fs::create_dir(&fake_dir).expect("create fake home");
            fs::set_permissions(&fake_dir, fs::Permissions::from_mode(0o700)).expect("chmod 0700");
            let fake_meta = fs::symlink_metadata(&fake_dir).expect("stat fake home");
            let recorded = IsolatedGitHome {
                path: fake_dir.clone(),
                dev: fake_meta.dev(),
                ino: fake_meta.ino(),
            };
            assert!(verify_isolated_git_home(&recorded).is_ok());

            fs::write(fake_dir.join(".gitconfig"), "[core]\n").expect("plant file");
            assert!(
                verify_isolated_git_home(&recorded).is_err(),
                "non-empty isolated git home must fail closed"
            );

            // Replaced directory (different inode) fails verification.
            fs::remove_dir_all(&fake_dir).expect("remove fake home");
            fs::create_dir(&fake_dir).expect("recreate fake home");
            fs::set_permissions(&fake_dir, fs::Permissions::from_mode(0o700)).expect("chmod 0700");
            let new_meta = fs::symlink_metadata(&fake_dir).expect("stat recreated");
            if new_meta.ino() != recorded.ino {
                assert!(
                    verify_isolated_git_home(&recorded).is_err(),
                    "replaced isolated git home (inode mismatch) must fail closed"
                );
            }
        }
    }

    #[test]
    fn p0_1_git_version_and_config_key_classifiers() {
        assert_eq!(parse_git_version("git version 2.20.1\n"), Some((2, 20)));
        assert_eq!(parse_git_version("git version 2.52.0"), Some((2, 52)));
        assert_eq!(
            parse_git_version("git version 2.39.3 (Apple Git-146)"),
            Some((2, 39))
        );
        assert_eq!(parse_git_version("not a version"), None);

        assert!(matches!(
            classify_dangerous_git_config_key(b"extensions.partialclone"),
            Some(DangerousGitConfigKey::PartialClone)
        ));
        assert!(matches!(
            classify_dangerous_git_config_key(b"protocol.foo=bar.allow"),
            Some(DangerousGitConfigKey::ProtocolAllow)
        ));
        assert!(matches!(
            classify_dangerous_git_config_key(b"remote.origin.promisor"),
            Some(DangerousGitConfigKey::RemotePromisor)
        ));
        assert!(matches!(
            classify_dangerous_git_config_key(b"remote.origin.uploadpack"),
            Some(DangerousGitConfigKey::RemoteUploadpack)
        ));
        assert!(classify_dangerous_git_config_key(b"protocol.allow").is_none());
        assert!(git_config_bool_may_be_true(None));
        assert!(git_config_bool_may_be_true(Some(b"true")));
        assert!(!git_config_bool_may_be_true(Some(b"false")));
        assert!(!git_config_bool_may_be_true(Some(b"0")));
    }
}

#[cfg(test)]
mod audit185_main_tests {
    //! Audit 185 unit regression tests for solver fail-closed budget
    //! exhaustion + M=300/G=100 glob fan-in (P2-1), Git 2.45 lazy-fetch
    //! version gate (P2-2), and bounded FIFO include probe timeout (P2-3).
    use super::j_slim_support::JTempDir;
    use super::*;
    use std::time::Duration;

    #[test]
    fn p2_1_m300_g100_glob_fan_in_fast_without_budget_exhaustion() {
        let root = PathBuf::from("/audit185_m300_g100");
        let file_key = "/audit185_m300_g100/src/lib.rs".to_string();
        let mut src = String::new();
        src.push_str("mod m {\n");
        for i in 0..300 {
            let _ = writeln!(src, "    pub use std::include as a{i};");
        }
        src.push_str("}\n");
        for g in 0..100 {
            if g == 0 {
                src.push_str(
                    "mod g0 {\n    use crate::m::*;\n    pub fn f() { a0!(\"evil.inc\"); }\n}\n",
                );
            } else {
                let _ = writeln!(src, "mod g{g} {{ use crate::m::*; }}");
            }
        }
        let parsed_file = syn::parse_file(&src).expect("M300/G100 fixture parses");
        let parsed = BTreeMap::from([(file_key.clone(), parsed_file)]);
        let root_for = BTreeMap::from([(file_key.clone(), root.join("src"))]);

        let start = Instant::now();
        let tables = IncludeExportTables::build(&parsed, &root_for);
        assert!(
            tables.solver_failure.is_none(),
            "valid M=300 G=100 fixture must not exhaust solver budget: {:?}",
            tables.solver_failure
        );
        let edges = collect_audit_state_edges(&file_key, false, &parsed, &root_for, &tables);
        let elapsed = start.elapsed();
        assert!(
            edges.iter().any(|e| e.target.ends_with("/src/evil.inc")),
            "glob import must resolve a0 and emit evil.inc edge: {edges:?}"
        );
        assert!(
            edges.iter().all(|e| e.unresolved.is_none()),
            "valid M=300 G=100 fixture must not emit unresolved edges: {edges:?}"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "M=300 G=100 glob fan-in must finish in < 1s, took {elapsed:?}"
        );
    }

    #[test]
    fn p2_1_solver_budget_exhaustion_fails_closed_as_unresolved_edge() {
        let root = PathBuf::from("/audit185_budget");
        let file_key = "/audit185_budget/src/lib.rs".to_string();
        let parsed_file = syn::parse_file("use crate::m::go;\ngo!(\"evil.inc\");\n")
            .expect("budget fixture parses");
        let parsed = BTreeMap::from([(file_key.clone(), parsed_file)]);
        let root_for = BTreeMap::from([(file_key.clone(), root.join("src"))]);
        let mut tables = IncludeExportTables {
            states: BTreeMap::from([(
                (file_key.clone(), Vec::new()),
                IncludeModuleState {
                    actions: vec![IncludeExportAction::Use {
                        segments: vec!["crate".to_string(), "m".to_string(), "go".to_string()],
                        bound: "go".to_string(),
                        exported: false,
                    }],
                    ..IncludeModuleState::default()
                },
            )]),
            parents: BTreeMap::new(),
            crate_roots: BTreeMap::new(),
            files: BTreeSet::from([file_key.clone()]),
            solver_failure: None,
        };
        tables.solve_fixed_point_with_budget(Some(0));
        assert!(
            tables
                .solver_failure
                .as_deref()
                .is_some_and(|detail| detail.contains("exhausted evaluation budget")),
            "budget exhaustion must record solver_failure: {:?}",
            tables.solver_failure
        );

        let edges = collect_audit_state_edges(&file_key, false, &parsed, &root_for, &tables);
        assert!(
            edges.iter().any(|edge| edge
                .unresolved
                .as_deref()
                .is_some_and(|detail| detail.contains("exhausted evaluation budget"))),
            "budget exhaustion must surface as an unresolved edge (exit 2): {edges:?}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn p2_2_git_no_lazy_fetch_version_gate_is_2_45() {
        use std::os::unix::fs::PermissionsExt;

        assert_eq!(GIT_NO_LAZY_FETCH_MIN_VERSION, (2, 45));
        let tmp = JTempDir::new("a185", "p22-version-gate");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo dir");
        let script = tmp.path().join("fake-git");
        fs::write(
            &script,
            "#!/bin/sh\nprintf 'extensions.partialclone\\000origin\\000'\n",
        )
        .expect("write fake git");
        let mut perms = fs::metadata(&script).expect("stat fake git").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script, perms).expect("chmod fake git");
        let repo_str = repo.to_string_lossy().into_owned();

        let err = repo_git_hardening_overrides_with_timeout(
            &script,
            &repo_str,
            (2, 44),
            Duration::from_secs(2),
        )
        .expect_err("partialclone on git 2.44 must be rejected");
        assert!(
            err.contains("2.45"),
            "version gate error must name 2.45: {err}"
        );
        repo_git_hardening_overrides_with_timeout(
            &script,
            &repo_str,
            (2, 45),
            Duration::from_secs(2),
        )
        .expect("partialclone on git 2.45 is gated by GIT_NO_LAZY_FETCH support");

        fs::write(
            &script,
            "#!/bin/sh\nprintf 'remote.origin.promisor\\000true\\000'\n",
        )
        .expect("rewrite fake git for promisor");
        let err = repo_git_hardening_overrides_with_timeout(
            &script,
            &repo_str,
            (2, 44),
            Duration::from_secs(2),
        )
        .expect_err("promisor=true on git 2.44 must be rejected");
        assert!(err.contains("2.45"), "{err}");
        let ok = repo_git_hardening_overrides_with_timeout(
            &script,
            &repo_str,
            (2, 45),
            Duration::from_secs(2),
        )
        .expect("promisor=true on git 2.45 is allowed with override");
        assert!(
            ok.cli_overrides
                .iter()
                .any(|arg| arg == "remote.origin.promisor=false"),
            "promisor must be overridden false on git 2.45: {:?}",
            ok.cli_overrides
        );
    }

    #[cfg(unix)]
    fn find_git_in_path() -> Option<PathBuf> {
        let path_var = std::env::var_os("PATH")?;
        std::env::split_paths(&path_var)
            .map(|dir| dir.join("git"))
            .find(|candidate| candidate.is_file())
    }

    #[test]
    #[cfg(unix)]
    fn p2_3_git_config_probe_blocks_on_fifo_include_with_bounded_timeout() {
        let Some(git_bin) = find_git_in_path() else {
            // No git available in PATH: nothing to probe in this environment.
            return;
        };
        let tmp = JTempDir::new("a185", "p23-fifo-probe");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo dir");
        let init = Command::new(&git_bin)
            .arg("init")
            .arg("-q")
            .arg(&repo)
            .status()
            .expect("run git init");
        assert!(init.success(), "git init must succeed");

        let fifo = tmp.path().join("blocking-fifo");
        let mkfifo = Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("run mkfifo");
        assert!(mkfifo.success(), "mkfifo must succeed");

        let config_path = repo.join(".git/config");
        let mut config = fs::read_to_string(&config_path).expect("read repo config");
        let _ = writeln!(config, "[include]\n\tpath = {}", fifo.display());
        fs::write(&config_path, config).expect("write repo config with FIFO include");

        let repo_str = repo.to_string_lossy().into_owned();
        let start = Instant::now();
        let err = repo_git_hardening_overrides_with_timeout(
            &git_bin,
            &repo_str,
            (2, 52),
            Duration::from_millis(300),
        )
        .expect_err("FIFO include must fail closed via bounded timeout");
        let elapsed = start.elapsed();
        assert!(
            err.contains("timed out"),
            "FIFO include error must describe timeout: {err}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "FIFO include probe must be killed promptly, took {elapsed:?}"
        );

        // A clean repo still probes successfully after the timeout path.
        let clean_repo = tmp.path().join("clean-repo");
        fs::create_dir_all(&clean_repo).expect("create clean repo dir");
        assert!(
            Command::new(&git_bin)
                .arg("init")
                .arg("-q")
                .arg(&clean_repo)
                .status()
                .expect("run git init clean")
                .success()
        );
        repo_git_hardening_overrides_with_timeout(
            &git_bin,
            &clean_repo.to_string_lossy(),
            (2, 52),
            Duration::from_secs(2),
        )
        .expect("clean repo probe must still succeed after timeout");
    }
}
