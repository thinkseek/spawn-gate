//! Pure AST and policy static analyzer for Spawn (`#385`).
//!
//! Replaces brittle shell regex checks in `scripts/rsi/gate.sh` and Python
//! token comparison in `scripts/move-check.py` with `syn` / `proc-macro2`
//! analysis, and verifies Spawn architectural invariants without IO.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod invariants;
pub mod lints;
pub mod move_check;
pub mod tests_audit;

use proc_macro2::Span;
use serde::{Deserialize, Serialize};

pub use invariants::{
    CORE_PURITY_BASELINE, CoreBoundaryToken, CorePurityBaselineEntry, audit_commit_map_usage,
    audit_core_purity, audit_core_purity_ratcheted, is_accepted_core_boundary_diagnostic,
};
pub use lints::{
    LintAuditMode, audit_cargo_manifest, audit_crate_lint_attrs, audit_crate_lint_attrs_allowing,
    audit_rust_lints,
};
pub use move_check::{
    ExplicitPathRole, RawDiffRecord, TreeModeEntry, check_explicit_path_endpoint,
    extract_cargo_target_roots, file_inner_attr_signature, is_regular_diff_mode, module_directory,
    module_directory_with_roots, module_fs_name, parse_ls_tree_modes, parse_ls_tree_name_only_z,
    parse_raw_diff_z, resolve_mod_candidates, resolve_mod_candidates_with_roots, tree_mode_map,
    verify_pure_move, verify_pure_move_with_context, verify_pure_move_with_tree_modes,
};
pub use move_check::{MoveCheckReport, MoveFlag, MoveViolation};
pub use tests_audit::{audit_rust_tests, audit_rust_tests_in_ranges};

/// Extract the exact source slice covered by a `proc_macro2::Span` (`span-locations`).
pub(crate) fn slice_span(source: &str, span: Span) -> Option<&str> {
    let (start, end) = span_byte_range(source, span)?;
    (start <= end && end <= source.len()).then(|| &source[start..end])
}

/// Return the inclusive-start / exclusive-end byte offsets of a span in `source`.
///
/// `proc_macro2::Span::byte_range` (the `span-locations` feature, enabled by
/// this crate) exposes the exact byte offsets directly, so span slicing is
/// O(1) instead of rescanning the source from the beginning for every call.
pub(crate) fn span_byte_range(source: &str, span: Span) -> Option<(usize, usize)> {
    let range = span.byte_range();
    if range.start <= range.end && range.end <= source.len() {
        Some((range.start, range.end))
    } else {
        None
    }
}

/// Maximum delimiter nesting depth accepted before handing a Rust source file
/// to `syn::parse_file`.
///
/// `syn`/`proc-macro2` recursively parse nested groups, so an adversarial
/// source with tens of thousands of nested parentheses aborts the process with
/// a stack overflow (SIGABRT). A linear byte scan that rejects nesting deeper
/// than this bound before parsing keeps every audit command fail-closed with a
/// clean [`CheckKind::ParseError`] diagnostic.
pub(crate) const MAX_PARSE_DELIMITER_DEPTH: usize = 128;

/// 1-based line and 1-based column of `byte_idx` in `source`.
fn line_col_at_byte(source: &str, byte_idx: usize) -> (usize, usize) {
    let before = &source[..byte_idx.min(source.len())];
    let line = before.matches('\n').count() + 1;
    let column = before.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    (line, column)
}

/// Linear byte-scan delimiter-nesting guard (Audit 67 P1-6).
///
/// Tracks `()[]{}` nesting outside line/block comments (nested), ordinary and
/// byte/C strings, character literals, and raw strings (`r"..."`, `r#"..."#`,
/// `br#"..."#`, `cr#"..."#`). Returns the 1-based `(line, column)` of the
/// delimiter whose depth first exceeds [`MAX_PARSE_DELIMITER_DEPTH`].
#[allow(clippy::too_many_lines)]
pub(crate) fn delimiter_nesting_exceeded(source: &str) -> Option<(usize, usize)> {
    let bytes = source.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        // Line comment.
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment.
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut block_depth = 1usize;
            while i < bytes.len() && block_depth > 0 {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    block_depth += 1;
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    block_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Raw string literal (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`).
        let raw_r = if b == b'r' {
            Some(i)
        } else if (b == b'b' || b == b'c') && i + 1 < bytes.len() && bytes[i + 1] == b'r' {
            Some(i + 1)
        } else {
            None
        };
        if let Some(r_pos) = raw_r {
            let mut j = r_pos + 1;
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                j += 1;
                while j < bytes.len() {
                    if bytes[j] == b'"' {
                        let mut k = j + 1;
                        let mut matched = 0usize;
                        while matched < hashes && k < bytes.len() && bytes[k] == b'#' {
                            matched += 1;
                            k += 1;
                        }
                        if matched == hashes {
                            j = k;
                            break;
                        }
                    }
                    j += 1;
                }
                i = j;
                continue;
            }
            // Not a raw string (e.g. raw identifier `r#ident`): advance one.
            i += 1;
            continue;
        }
        // Ordinary (and byte/C) string literal.
        if b == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        // Character literal vs lifetime (`'a` / `'static` / `'_`).
        if b == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                let mut j = i + 1;
                j += 1; // backslash
                if j < bytes.len() {
                    j += 1; // escaped char
                }
                while j < bytes.len() {
                    if bytes[j] == b'\\' {
                        j = (j + 2).min(bytes.len());
                        continue;
                    }
                    if bytes[j] == b'\'' {
                        j += 1;
                        break;
                    }
                    j += 1;
                }
                i = j;
            } else if i + 1 < bytes.len() {
                let rest = &source[i + 1..];
                let mut chars = rest.chars();
                if let Some(ch) = chars.next() {
                    if chars.next() == Some('\'') {
                        i = i + 1 + ch.len_utf8() + 1;
                    } else {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
            continue;
        }
        match b {
            b'(' | b'[' | b'{' => {
                depth += 1;
                if depth > MAX_PARSE_DELIMITER_DEPTH {
                    return Some(line_col_at_byte(source, i));
                }
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

/// Parse a Rust source file after the delimiter-nesting guard, returning a
/// [`CheckKind::ParseError`] diagnostic on rejection or a `syn` parse failure.
///
/// The delimiter guard is a linear byte scan that rejects `()[]{}` nesting
/// deeper than [`MAX_PARSE_DELIMITER_DEPTH`] before `syn::parse_file` runs, so
/// adversarial deeply nested sources fail closed instead of aborting with a
/// stack overflow.
#[doc(hidden)]
pub fn parse_rust_source(path: &str, source: &str) -> Result<syn::File, Diagnostic> {
    if let Some((line, column)) = delimiter_nesting_exceeded(source) {
        return Err(Diagnostic::new(
            path,
            line,
            column,
            Severity::Error,
            CheckKind::ParseError,
            format!(
                "failed to parse Rust file: delimiter nesting exceeds limit {MAX_PARSE_DELIMITER_DEPTH}"
            ),
        ));
    }
    syn::parse_file(source).map_err(|err| {
        let start = err.span().start();
        Diagnostic::new(
            path,
            start.line,
            start.column + 1,
            Severity::Error,
            CheckKind::ParseError,
            format!("failed to parse Rust file: {err}"),
        )
    })
}

/// Severity of a static check finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// Advisory finding requiring human inspection.
    Warning,
    /// Hard policy violation that blocks gate acceptance.
    Error,
}

/// Classification of static analysis findings emitted by `spawn-check`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckKind {
    /// Source file failed to parse as valid Rust or Cargo TOML.
    ParseError,
    /// Test function has an empty body or only trivial `;` statements.
    EmptyTestBody,
    /// Assertion is provably tautological on deterministic literals
    /// (`assert!(true)`, `assert!(!false)`, `assert_eq!(1, 1)`).
    TautologicalAssertion,
    /// Test function performs no assertions, panic checks, or `Result` `?`.
    NoAssertions,
    /// Test function discards a check/assertion return value via `let _ = ...`.
    SwallowedResult,
    /// New workspace crate does not inherit `[lints] workspace = true`.
    MissingWorkspaceLints,
    /// `Cargo.toml` attempts to weaken or override workspace lint configuration.
    LintOverride,
    /// Rust crate/module introduces disallowed `#![allow(...)]` or drops `#![deny(...)]`.
    DisallowedCrateAllow,
    /// Crate root lacks `#![forbid(unsafe_code)]`.
    MissingForbidUnsafe,
    /// Manifest introduces build-time execution (`build = ...` or `proc-macro = true`).
    BuildTimeConfig,
    /// `spawn-core` production code references host IO or wall clocks.
    ImpureCoreIo,
    /// Guarded module compares raw commit IDs without `commit_map` resolution.
    UnmappedCommitCompare,
}

/// One diagnostic produced by `spawn-check`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    /// Repository-relative path of the checked file.
    pub path: String,
    /// 1-based line number (0 when file-level).
    pub line: usize,
    /// 1-based column number (0 when file-level).
    pub column: usize,
    /// Severity level.
    pub severity: Severity,
    /// Machine-readable diagnostic category.
    pub kind: CheckKind,
    /// Human-readable explanation.
    pub message: String,
}

impl Diagnostic {
    /// Construct a new diagnostic at `(line, column)`.
    pub fn new(
        path: impl Into<String>,
        line: usize,
        column: usize,
        severity: Severity,
        kind: CheckKind,
        message: impl Into<String>,
    ) -> Self {
        Self {
            path: path.into(),
            line,
            column,
            severity,
            kind,
            message: message.into(),
        }
    }
}

/// Whether `c` is a valid **first** character of a Rust identifier.
///
/// Rust identifiers follow Unicode XID_Start with the additional ASCII
/// underscore (`_foo`); the exact table is the one the compiler uses, so we
/// ask `syn` (which depends on the same `unicode-ident` data as `rustc`) to
/// parse the character as an identifier. This matters for boundary scanning:
/// U+0085 (NEL) is Rust whitespace and must terminate a `mod` keyword scan,
/// while U+00B7 (middle dot) is XID_Continue but not XID_Start.
pub fn is_rust_xid_start(c: char) -> bool {
    c == '_' || syn::parse_str::<syn::Ident>(&c.to_string()).is_ok()
}

/// Whether `c` is a valid **subsequent** character of a Rust identifier
/// (Unicode XID_Continue plus ASCII underscore).
///
/// The character is sandwiched between two ASCII identifier letters so that
/// separator/whitespace characters (which would make a lone-character parse
/// fail for unrelated token reasons) are judged as continuation characters
/// exactly as the Rust lexer judges them inside an identifier.
pub fn is_rust_xid_continue(c: char) -> bool {
    c == '_' || syn::parse_str::<syn::Ident>(&format!("x{c}y")).is_ok()
}

#[cfg(test)]
mod xid_tests {
    use super::{is_rust_xid_continue, is_rust_xid_start};

    #[test]
    fn rust_xid_boundaries_match_the_rust_lexer() {
        // U+0085 NEXT LINE is Rust whitespace: never an identifier char.
        assert!(!is_rust_xid_start('\u{0085}'));
        assert!(!is_rust_xid_continue('\u{0085}'));
        // U+00B7 MIDDLE DOT is XID_Continue (so `a·b` is one ident) but
        // not XID_Start (so `·b` is not an ident).
        assert!(!is_rust_xid_start('\u{00B7}'));
        assert!(is_rust_xid_continue('\u{00B7}'));
        // ASCII identifier rules.
        assert!(is_rust_xid_start('a'));
        assert!(is_rust_xid_start('_'));
        assert!(!is_rust_xid_start('0'));
        assert!(is_rust_xid_continue('0'));
        assert!(is_rust_xid_continue('_'));
        // Non-ASCII XID identifiers.
        assert!(is_rust_xid_start('é'));
        assert!(is_rust_xid_continue('é'));
        assert!(is_rust_xid_start('中'));
        assert!(is_rust_xid_continue('中'));
        // Whitespace and punctuation are neither.
        assert!(!is_rust_xid_continue(' '));
        assert!(!is_rust_xid_continue('\n'));
        assert!(!is_rust_xid_continue('-'));
        assert!(!is_rust_xid_start('.'));
    }
}
