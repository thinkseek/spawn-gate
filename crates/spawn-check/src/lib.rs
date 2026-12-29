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

/// Maximum angle-bracket/generic nesting depth accepted before parsing.
///
/// `syn` recurses through nested generic arguments (`Vec<Vec<...>>`), so this
/// bound prevents generic-type stack overflow before `syn::parse_file`.
pub(crate) const MAX_PARSE_ANGLE_DEPTH: usize = 128;

/// Maximum consecutive unary prefix operators (`!`, `-`, `*`, `&`) accepted
/// before parsing. Each prefix builds another recursive expression node.
pub(crate) const MAX_PARSE_UNARY_DEPTH: usize = 128;

/// Maximum `else if` chain depth accepted before parsing. Each `else if`
/// nests another condition expression in the parsed AST.
pub(crate) const MAX_PARSE_ELSE_IF_DEPTH: usize = 128;

/// Maximum closure chain (`|| || ...`) depth accepted before parsing. Each
/// `||` nests another closure expression in the parsed AST.
pub(crate) const MAX_PARSE_CLOSURE_DEPTH: usize = 128;

/// Maximum postfix call/field chain (`.method().method()...`) depth accepted
/// before parsing. Each postfix segment nests another expression node.
pub(crate) const MAX_PARSE_POSTFIX_DEPTH: usize = 128;

/// Maximum binary operator chain (`1 + 1 + ...`) depth accepted before
/// parsing. Each operator nests another binary expression node.
pub(crate) const MAX_PARSE_BINARY_DEPTH: usize = 128;

/// 1-based line and 1-based column of `byte_idx` in `source`.
fn line_col_at_byte(source: &str, byte_idx: usize) -> (usize, usize) {
    let before = &source[..byte_idx.min(source.len())];
    let line = before.matches('\n').count() + 1;
    let column = before.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    (line, column)
}

/// Parse limit whose counter exceeded its bound.
const LIMIT_DELIMITER: &str = "delimiter nesting";
const LIMIT_ANGLE: &str = "angle-bracket nesting";
const LIMIT_UNARY: &str = "unary prefix operator nesting";
const LIMIT_ELSE_IF: &str = "else-if chain nesting";
const LIMIT_CLOSURE: &str = "closure chain nesting";
const LIMIT_POSTFIX: &str = "postfix call chain nesting";
const LIMIT_BINARY: &str = "binary operator chain nesting";

pub(crate) fn limit_for_reason(reason: &str) -> usize {
    match reason {
        LIMIT_ANGLE => MAX_PARSE_ANGLE_DEPTH,
        LIMIT_UNARY => MAX_PARSE_UNARY_DEPTH,
        LIMIT_ELSE_IF => MAX_PARSE_ELSE_IF_DEPTH,
        LIMIT_CLOSURE => MAX_PARSE_CLOSURE_DEPTH,
        LIMIT_POSTFIX => MAX_PARSE_POSTFIX_DEPTH,
        LIMIT_BINARY => MAX_PARSE_BINARY_DEPTH,
        _ => MAX_PARSE_DELIMITER_DEPTH,
    }
}

/// Per-delimiter expression-chain counters. Entering a delimiter pushes the
/// enclosing counters and starts fresh; leaving it folds the inner counters
/// back into the enclosing frame (saturating add) so nested chains cannot
/// multiply past the bound.
#[derive(Clone, Copy, Default)]
struct ChainCounters {
    closure: usize,
    postfix: usize,
    binary: usize,
}

impl ChainCounters {
    fn merge_from(&mut self, inner: Self) {
        self.closure = self.closure.saturating_add(inner.closure);
        self.postfix = self.postfix.saturating_add(inner.postfix);
        self.binary = self.binary.saturating_add(inner.binary);
    }

    fn exceeded(&self) -> Option<&'static str> {
        if self.closure > MAX_PARSE_CLOSURE_DEPTH {
            Some(LIMIT_CLOSURE)
        } else if self.postfix > MAX_PARSE_POSTFIX_DEPTH {
            Some(LIMIT_POSTFIX)
        } else if self.binary > MAX_PARSE_BINARY_DEPTH {
            Some(LIMIT_BINARY)
        } else {
            None
        }
    }
}

#[derive(Default)]
struct PreParseGuardState {
    /// Stack of plausible generic `<` openers; `true` marks an opener that is
    /// clearly a type/path/turbofish generic (uppercase type, turbofish, or
    /// nested inside an existing generic), `false` an ambiguous adjacent
    /// comparison-looking opener. Only clear strong openers survive commas.
    angle_stack: Vec<bool>,
    unary_run: usize,
    prev_unary: bool,
    /// Whether the previous significant token can end an expression (so a
    /// following operator is infix / a following `.` is postfix).
    prev_expr_end: bool,
    brace_depth: usize,
    square_depth: usize,
    pending_else: bool,
    else_if_depth: usize,
    else_if_base: usize,
    chains: ChainCounters,
    chain_stack: Vec<ChainCounters>,
}

impl PreParseGuardState {
    fn clear_pending_else(&mut self) {
        if self.pending_else {
            self.pending_else = false;
            self.else_if_depth = 0;
        }
    }

    fn reset_unary(&mut self) {
        self.prev_unary = false;
        self.unary_run = 0;
    }

    fn reset_chains(&mut self) {
        self.chains = ChainCounters::default();
    }

    fn push_delim(&mut self) {
        self.chain_stack.push(self.chains);
        self.chains = ChainCounters::default();
        self.prev_expr_end = false;
        self.reset_unary();
    }

    fn pop_delim(&mut self, pos: usize) -> Option<(usize, &'static str)> {
        if let Some(outer) = self.chain_stack.pop() {
            let mut merged = outer;
            merged.merge_from(self.chains);
            self.chains = merged;
            if let Some(reason) = self.chains.exceeded() {
                return Some((pos, reason));
            }
        }
        self.prev_expr_end = true;
        self.reset_unary();
        None
    }

    fn record_binary(&mut self, pos: usize) -> Option<(usize, &'static str)> {
        if self.prev_expr_end {
            self.chains.binary = self.chains.binary.saturating_add(1);
            if self.chains.binary > MAX_PARSE_BINARY_DEPTH {
                return Some((pos, LIMIT_BINARY));
            }
        }
        self.prev_expr_end = false;
        self.reset_unary();
        None
    }

    fn record_postfix(&mut self, pos: usize) -> Option<(usize, &'static str)> {
        if self.prev_expr_end {
            self.chains.postfix = self.chains.postfix.saturating_add(1);
            if self.chains.postfix > MAX_PARSE_POSTFIX_DEPTH {
                return Some((pos, LIMIT_POSTFIX));
            }
        }
        None
    }

    fn record_closure(&mut self, pos: usize) -> Option<(usize, &'static str)> {
        self.chains.closure = self.chains.closure.saturating_add(1);
        if self.chains.closure > MAX_PARSE_CLOSURE_DEPTH {
            return Some((pos, LIMIT_CLOSURE));
        }
        self.prev_expr_end = false;
        self.reset_unary();
        None
    }

    fn ident(&mut self, word: &str, pos: usize) -> Option<(usize, &'static str)> {
        if word == "if" {
            self.reset_unary();
            self.reset_chains();
            self.prev_expr_end = false;
            if self.pending_else {
                self.pending_else = false;
                if self.else_if_depth == 0 {
                    self.else_if_base = self.brace_depth;
                }
                self.else_if_depth += 1;
                if self.else_if_depth > MAX_PARSE_ELSE_IF_DEPTH {
                    return Some((pos, LIMIT_ELSE_IF));
                }
            } else if self.else_if_depth > 0 && self.brace_depth <= self.else_if_base {
                self.else_if_depth = 0;
            }
            return None;
        }
        if matches!(word, "mut" | "const") {
            // `*const *const ...`, `&mut &mut ...`: qualifier keywords are
            // part of the unary/constructor chain, never a chain break.
            self.clear_pending_else();
            return None;
        }
        self.reset_unary();
        self.prev_expr_end = true;
        if word == "else" {
            self.pending_else = true;
            self.reset_chains();
        } else if matches!(
            word,
            "let"
                | "while"
                | "for"
                | "loop"
                | "match"
                | "return"
                | "break"
                | "continue"
                | "fn"
                | "struct"
                | "enum"
                | "impl"
                | "trait"
                | "use"
                | "mod"
                | "pub"
                | "static"
                | "type"
        ) {
            self.reset_chains();
        }
        if word != "else" && self.pending_else {
            self.pending_else = false;
            self.else_if_depth = 0;
        }
        None
    }

    fn unary_operator(&mut self, pos: usize) -> Option<(usize, &'static str)> {
        if self.pending_else {
            self.pending_else = false;
            self.else_if_depth = 0;
        }
        self.prev_expr_end = false;
        if self.prev_unary {
            self.unary_run += 1;
        } else {
            self.prev_unary = true;
            self.unary_run = 1;
        }
        (self.unary_run > MAX_PARSE_UNARY_DEPTH).then_some((pos, LIMIT_UNARY))
    }
}

/// Whether a `<` at `pos` plausibly opens a generic argument list, and if so
/// whether it is a clear type/path/turbofish generic (`true`) or an ambiguous
/// adjacent identifier-vs-identifier opener (`false`). Comparisons such as
/// `x < 1`, `foo(x < 1, ...)`, shifts `<<`, and `<=` are rejected.
fn angle_opener_plausible(state: &PreParseGuardState, bytes: &[u8], pos: usize) -> Option<bool> {
    if pos == 0 {
        return None;
    }
    let prev = bytes[pos - 1];
    let turbofish = prev == b':';
    if !(prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'>' || turbofish) {
        return None;
    }
    if turbofish && (pos < 2 || bytes[pos - 2] != b':') {
        return None;
    }
    // Next non-whitespace byte must be able to start a type / generic arg.
    let mut next = pos + 1;
    while next < bytes.len() && bytes[next].is_ascii_whitespace() {
        next += 1;
    }
    let &nb = bytes.get(next)?;
    let type_start = nb.is_ascii_alphabetic()
        || matches!(nb, b'_' | b'&' | b'*' | b'(' | b'[' | b'\'' | b':' | b'!');
    if !type_start || matches!(nb, b'<' | b'=') {
        return None;
    }
    if turbofish || prev == b'>' || !state.angle_stack.is_empty() {
        return Some(true);
    }
    // Scan back the identifier preceding `<`: uppercase-initial type names are
    // treated as definite generics (`Vec<`, `Option<`, `Result<`); lowercase
    // adjacent spellings (`x<y`) are weak and reset at `,`/closing delimiters.
    let mut start = pos - 1;
    while start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
        start -= 1;
    }
    let first = bytes[start];
    if first.is_ascii_uppercase() {
        Some(true)
    } else {
        Some(false)
    }
}

/// Linear pre-parse scan for recursion-amplifying source shapes: delimiter,
/// angle-bracket/generic, consecutive unary-prefix, and `else if` chain depth.
/// Returns `(byte_offset, reason)` of the first construct exceeding its bound.
#[allow(clippy::too_many_lines)]
fn scan_preparse_limits(source: &str) -> Option<(usize, &'static str)> {
    let bytes = source.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut state = PreParseGuardState::default();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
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
                state.clear_pending_else();
                state.reset_unary();
                state.prev_expr_end = true;
                i = j;
                continue;
            }
            // Not a raw string (e.g. raw identifier `r#ident`): advance one.
            i += 1;
            continue;
        }
        // Ordinary (and byte/C) string literal.
        if b == b'"' {
            state.clear_pending_else();
            state.reset_unary();
            state.prev_expr_end = true;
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
            state.clear_pending_else();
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
                state.reset_unary();
                state.prev_expr_end = true;
                i = j;
            } else if i + 1 < bytes.len() {
                let rest = &source[i + 1..];
                let mut chars = rest.chars();
                if let Some(ch) = chars.next() {
                    if chars.next() == Some('\'') {
                        // Char literal (`'x'`): an expression end.
                        i = i + 1 + ch.len_utf8() + 1;
                        state.reset_unary();
                        state.prev_expr_end = true;
                    } else {
                        // Lifetime (`'a`, `'static`, `'_`): consume the whole
                        // lifetime token without breaking an unary/constructor
                        // chain (`&'a &'a ...`).
                        let mut j = i + 1;
                        while j < bytes.len()
                            && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_')
                        {
                            j += 1;
                        }
                        if j == i + 1 {
                            j += 1;
                        }
                        i = j;
                    }
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
            continue;
        }
        // Identifier / keyword token.
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &source[start..i];
            if let Some(violation) = state.ident(word, start) {
                return Some(violation);
            }
            continue;
        }
        if b.is_ascii_digit() {
            state.clear_pending_else();
            state.reset_unary();
            state.prev_expr_end = true;
            i += 1;
            continue;
        }
        let pos = i;
        let next = bytes.get(i + 1).copied();
        match b {
            b'(' | b'[' | b'{' => {
                state.clear_pending_else();
                depth += 1;
                if depth > MAX_PARSE_DELIMITER_DEPTH {
                    return Some((pos, LIMIT_DELIMITER));
                }
                state.push_delim();
                match b {
                    b'[' => state.square_depth += 1,
                    b'{' => {
                        state.brace_depth += 1;
                        state.angle_stack.clear();
                    }
                    _ => {}
                }
                i += 1;
            }
            b')' | b']' | b'}' => {
                state.clear_pending_else();
                depth = depth.saturating_sub(1);
                match b {
                    b']' => state.square_depth = state.square_depth.saturating_sub(1),
                    b'}' => {
                        state.brace_depth = state.brace_depth.saturating_sub(1);
                        state.angle_stack.clear();
                        if state.else_if_depth > 0 && state.brace_depth < state.else_if_base {
                            state.else_if_depth = 0;
                        }
                    }
                    _ => state.angle_stack.clear(),
                }
                if let Some(violation) = state.pop_delim(pos) {
                    return Some(violation);
                }
                i += 1;
            }
            b';' => {
                state.clear_pending_else();
                if state.square_depth == 0 {
                    state.angle_stack.clear();
                }
                if state.brace_depth <= state.else_if_base {
                    state.else_if_depth = 0;
                }
                state.reset_chains();
                state.prev_expr_end = false;
                state.reset_unary();
                i += 1;
            }
            b',' => {
                state.clear_pending_else();
                state.reset_chains();
                state.prev_expr_end = false;
                state.reset_unary();
                // Ambiguous/comparison angle openers reset at `,`; definite
                // generic openers (`Vec<A, B>`) keep nesting accounting.
                if !state.angle_stack.iter().any(|strong| *strong) {
                    state.angle_stack.clear();
                }
                i += 1;
            }
            b'<' => {
                state.clear_pending_else();
                let shift_or_le = matches!(next, Some(b'<' | b'='));
                if shift_or_le {
                    state.reset_unary();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += if next == Some(b'<') { 2 } else { 1 };
                    if next == Some(b'=') {
                        i += 1;
                    }
                    continue;
                }
                if let Some(strong) = angle_opener_plausible(&state, bytes, pos) {
                    state.angle_stack.push(strong);
                    if state.angle_stack.len() > MAX_PARSE_ANGLE_DEPTH {
                        return Some((pos, LIMIT_ANGLE));
                    }
                    state.reset_unary();
                    state.prev_expr_end = false;
                    i += 1;
                    continue;
                }
                state.reset_unary();
                if let Some(violation) = state.record_binary(pos) {
                    return Some(violation);
                }
                i += 1;
            }
            b'>' => {
                state.clear_pending_else();
                state.reset_unary();
                if !state.angle_stack.is_empty() {
                    state.angle_stack.pop();
                    state.prev_expr_end = true;
                    i += 1;
                } else if next == Some(b'>') {
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                } else {
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += if next == Some(b'=') { 2 } else { 1 };
                }
            }
            b'=' => {
                state.clear_pending_else();
                if next == Some(b'=') {
                    state.reset_unary();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                } else if next == Some(b'>') {
                    state.reset_unary();
                    state.prev_expr_end = false;
                    i += 2;
                } else {
                    // Assignment separates expression chains (`let x = 1 + 1`).
                    state.reset_chains();
                    state.prev_expr_end = false;
                    state.reset_unary();
                    i += 1;
                }
            }
            b'!' => {
                state.clear_pending_else();
                if next == Some(b'=') {
                    state.reset_unary();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                } else if let Some(violation) = state.unary_operator(pos) {
                    return Some(violation);
                } else {
                    i += 1;
                }
            }
            b'-' => {
                state.clear_pending_else();
                if next == Some(b'>') {
                    state.reset_unary();
                    state.prev_expr_end = false;
                    i += 2;
                } else if next == Some(b'=') {
                    state.reset_unary();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                } else if state.prev_expr_end {
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 1;
                } else if let Some(violation) = state.unary_operator(pos) {
                    return Some(violation);
                } else {
                    i += 1;
                }
            }
            b'*' => {
                state.clear_pending_else();
                if next == Some(b'=') {
                    state.reset_unary();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                } else if state.prev_expr_end {
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 1;
                } else if let Some(violation) = state.unary_operator(pos) {
                    return Some(violation);
                } else {
                    i += 1;
                }
            }
            b'&' => {
                state.clear_pending_else();
                if matches!(next, Some(b'&' | b'=')) && state.prev_expr_end {
                    state.reset_unary();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                } else if state.prev_expr_end {
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 1;
                } else if let Some(violation) = state.unary_operator(pos) {
                    return Some(violation);
                } else {
                    i += 1;
                }
            }
            b'|' => {
                state.clear_pending_else();
                if next == Some(b'|') {
                    if state.prev_expr_end {
                        state.reset_unary();
                        if let Some(violation) = state.record_binary(pos) {
                            return Some(violation);
                        }
                        i += 2;
                    } else if let Some(violation) = state.record_closure(pos) {
                        return Some(violation);
                    } else {
                        i += 2;
                    }
                } else {
                    state.reset_unary();
                    if state.prev_expr_end {
                        if let Some(violation) = state.record_binary(pos) {
                            return Some(violation);
                        }
                    } else {
                        state.chains.closure = 0;
                        state.prev_expr_end = false;
                    }
                    i += 1;
                }
            }
            b'+' | b'%' | b'/' | b'^' => {
                state.clear_pending_else();
                state.reset_unary();
                if next == Some(b'=') {
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                } else {
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 1;
                }
            }
            b'.' => {
                state.clear_pending_else();
                state.reset_unary();
                if next == Some(b'.') {
                    state.prev_expr_end = false;
                    i += if bytes.get(i + 2) == Some(&b'.') {
                        3
                    } else {
                        2
                    };
                } else {
                    if let Some(violation) = state.record_postfix(pos) {
                        return Some(violation);
                    }
                    state.prev_expr_end = false;
                    i += 1;
                }
            }
            b'?' => {
                state.clear_pending_else();
                state.reset_unary();
                if state.prev_expr_end {
                    if let Some(violation) = state.record_postfix(pos) {
                        return Some(violation);
                    }
                    state.prev_expr_end = true;
                } else {
                    state.prev_expr_end = false;
                }
                i += 1;
            }
            _ => {
                state.clear_pending_else();
                state.reset_unary();
                state.prev_expr_end = false;
                i += 1;
            }
        }
    }
    None
}

/// Linear byte-scan delimiter/angle/unary/else-if nesting guard (Audit 67
/// P1-6, Audit 86 P1-5). Returns the 1-based `(line, column)` of the first
/// construct exceeding its bound.
pub(crate) fn preparse_limit_exceeded(source: &str) -> Option<(usize, usize, &'static str)> {
    scan_preparse_limits(source).map(|(offset, reason)| {
        let (line, column) = line_col_at_byte(source, offset);
        (line, column, reason)
    })
}

/// Parse a Rust source file after the pre-parse nesting guard, returning a
/// [`CheckKind::ParseError`] diagnostic on rejection or a `syn` parse failure.
///
/// The guard is a linear byte scan that rejects deeply nested `()[]{}`,
/// angle-bracket generics, consecutive unary prefix operators, `else if`
/// chains, closure chains, postfix call chains, and binary operator chains
/// before `syn::parse_file` runs, so adversarial sources fail closed instead
/// of aborting with a stack overflow.
#[doc(hidden)]
pub fn parse_rust_source(path: &str, source: &str) -> Result<syn::File, Diagnostic> {
    if let Some((line, column, reason)) = preparse_limit_exceeded(source) {
        return Err(Diagnostic::new(
            path,
            line,
            column,
            Severity::Error,
            CheckKind::ParseError,
            format!(
                "failed to parse Rust file: {reason} exceeds limit {}",
                limit_for_reason(reason)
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
