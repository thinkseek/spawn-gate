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

use proc_macro2::{LineColumn, Span};
use serde::{Deserialize, Serialize};
use thiserror::Error;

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
    module_directory_with_roots, parse_ls_tree_modes, parse_ls_tree_name_only_z, parse_raw_diff_z,
    resolve_mod_candidates, resolve_mod_candidates_with_roots, tree_mode_map, verify_pure_move,
    verify_pure_move_with_context, verify_pure_move_with_head_tree,
    verify_pure_move_with_tree_modes,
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
/// With `span-locations`, a token span's end column is the column immediately
/// after its last character, so the returned range is the exact token byte range.
pub(crate) fn span_byte_range(source: &str, span: Span) -> Option<(usize, usize)> {
    let start = line_col_to_byte(source, span.start())?;
    let end = line_col_to_byte(source, span.end())?;
    Some((start, end))
}

/// Map a 1-based line / 0-based column [`LineColumn`] to a byte offset.
fn line_col_to_byte(source: &str, lc: LineColumn) -> Option<usize> {
    if lc.line == 0 {
        return None;
    }
    let mut cur_line = 1usize;
    let mut line_start = 0usize;
    if lc.line > 1 {
        for (idx, ch) in source.char_indices() {
            if ch == '\n' {
                cur_line += 1;
                if cur_line == lc.line {
                    line_start = idx + 1;
                    break;
                }
            }
        }
        if cur_line != lc.line {
            return None;
        }
    }
    let rest = &source[line_start..];
    let mut col_chars = 0usize;
    for (rel_byte, ch) in rest.char_indices() {
        if col_chars == lc.column {
            return Some(line_start + rel_byte);
        }
        if ch == '\n' {
            break;
        }
        col_chars += 1;
    }
    (col_chars == lc.column)
        .then_some(line_start + rest.len().min(rest.find('\n').unwrap_or(rest.len())))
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

/// Error returned when a batch check cannot proceed due to invalid input.
#[derive(Debug, Error)]
pub enum CheckError {
    /// A source file failed to parse.
    #[error("{path}: parse error: {detail}")]
    Parse {
        /// File path.
        path: String,
        /// Underlying parser message.
        detail: String,
    },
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
