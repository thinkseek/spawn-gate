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
    audit_core_purity, audit_core_purity_parsed, audit_core_purity_ratcheted,
    audit_core_purity_ratcheted_parsed, is_accepted_core_boundary_diagnostic,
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

/// Maximum postfix call/field chain (`.method().method()...`, `f()()...`,
/// `a[b][c]...`) depth accepted before parsing. Each postfix segment nests
/// another expression node.
pub(crate) const MAX_PARSE_POSTFIX_DEPTH: usize = 256;

/// Maximum binary/cast/range operator chain (`1 + 1 + ...`, `x as T as U`,
/// `a..b..c`) depth accepted before parsing. Each operator nests another
/// expression node.
pub(crate) const MAX_PARSE_BINARY_DEPTH: usize = 256;

/// Maximum prefix/control expression nesting (`if if ...`, `return return`,
/// `match match ...`, `->` return-type chains, `for<'a>` binders) accepted
/// before parsing. Kept at 96 (with `->` return-type arrows weighted by 3
/// because `syn::TypeBareFn` allocates ~3× larger debug stack frames per
/// arrow) so even a 2 MiB debug test thread cannot overflow its stack.
pub(crate) const MAX_PARSE_PREFIX_DEPTH: usize = 96;

/// Maximum pattern-binding `@` chain depth (`let a @ b @ ... x = 1;`)
/// accepted before parsing. Each `@` nests another `PatIdent` node in `syn`.
pub(crate) const MAX_PARSE_PATTERN_DEPTH: usize = 128;

/// Shared combined recursion budget across all simultaneously open recursive
/// constructs (delimiters + angle brackets + unary prefixes + open prefix /
/// control constructs + open closures + open `@` patterns + open `else if`
/// chains). Prevents summed nesting within individual limits from overflowing
/// debug-build stacks while staying above single-construct 128-depth ceilings.
pub(crate) const MAX_PARSE_COMBINED_DEPTH: usize = 144;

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
const LIMIT_PREFIX: &str = "prefix/control expression nesting";
const LIMIT_PATTERN: &str = "pattern binding nesting";
const LIMIT_COMBINED: &str = "combined recursion nesting";

pub(crate) fn limit_for_reason(reason: &str) -> usize {
    match reason {
        LIMIT_ANGLE => MAX_PARSE_ANGLE_DEPTH,
        LIMIT_UNARY => MAX_PARSE_UNARY_DEPTH,
        LIMIT_ELSE_IF => MAX_PARSE_ELSE_IF_DEPTH,
        LIMIT_CLOSURE => MAX_PARSE_CLOSURE_DEPTH,
        LIMIT_POSTFIX => MAX_PARSE_POSTFIX_DEPTH,
        LIMIT_BINARY => MAX_PARSE_BINARY_DEPTH,
        LIMIT_PREFIX => MAX_PARSE_PREFIX_DEPTH,
        LIMIT_PATTERN => MAX_PARSE_PATTERN_DEPTH,
        LIMIT_COMBINED => MAX_PARSE_COMBINED_DEPTH,
        _ => MAX_PARSE_DELIMITER_DEPTH,
    }
}

/// Per-delimiter expression-chain counters. Entering a delimiter pushes the
/// enclosing counters and starts fresh; leaving a non-attribute delimiter
/// folds the inner counters back into the enclosing frame (saturating add) so
/// nested chains cannot multiply past the bound.
#[derive(Clone, Copy, Default)]
struct ChainCounters {
    closure: usize,
    postfix: usize,
    binary: usize,
    prefix: usize,
    /// Open block-headed control expressions (`if`, `while`, `match`, `loop`)
    /// whose `{ ... }` body has not yet closed at this delimiter level.
    block_control: usize,
}

impl ChainCounters {
    fn total_prefix(self) -> usize {
        self.prefix.saturating_add(self.block_control)
    }

    fn merge_from(&mut self, inner: Self) {
        self.closure = self.closure.saturating_add(inner.closure);
        self.postfix = self.postfix.saturating_add(inner.postfix);
        self.binary = self.binary.saturating_add(inner.binary);
        self.prefix = self.prefix.saturating_add(inner.prefix);
        self.block_control = self.block_control.saturating_add(inner.block_control);
    }

    fn exceeded(&self) -> Option<&'static str> {
        if self.closure > MAX_PARSE_CLOSURE_DEPTH {
            Some(LIMIT_CLOSURE)
        } else if self.postfix > MAX_PARSE_POSTFIX_DEPTH {
            Some(LIMIT_POSTFIX)
        } else if self.binary > MAX_PARSE_BINARY_DEPTH {
            Some(LIMIT_BINARY)
        } else if self.total_prefix() > MAX_PARSE_PREFIX_DEPTH {
            Some(LIMIT_PREFIX)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct ChainFrame {
    counters: ChainCounters,
    /// True for an outer attribute bracket (`#[...]` / `#![...]`). Its inner
    /// expression chains are checked while inside the bracket, then discarded
    /// on close so sequential attributes do not accumulate binary counts.
    is_attr_bracket: bool,
    /// Enclosing `@` pattern-binding depth active when this delimiter opened.
    pattern_depth: usize,
}

#[derive(Default)]
#[allow(clippy::struct_excessive_bools)]
struct PreParseGuardState {
    /// Stack of plausible generic `<` openers; `true` marks an opener that is
    /// clearly a type/path/turbofish generic (uppercase type, turbofish, or
    /// nested inside an existing generic), `false` an ambiguous adjacent
    /// comparison-looking opener. Weak openers are cleared as soon as an
    /// infix/comparison operator proves the `<` was a comparison.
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
    chain_stack: Vec<ChainFrame>,
    /// Running sums of open prefix/closure/pattern counts across `chain_stack`
    /// for O(1) combined recursion-budget checks.
    open_stack_prefix: usize,
    open_stack_closure: usize,
    open_stack_pattern: usize,
    /// Active `@` pattern-binding depth in the current delimiter frame.
    pattern_depth: usize,
    /// Last identifier token was a non-keyword (candidate macro path segment
    /// before `!`) and whether it was literally `macro_rules`.
    last_ident_nonkeyword: bool,
    last_ident_macro_rules: bool,
    /// `ident!` was seen; the next delimiter group is an opaque macro token
    /// stream whose contents are not parsed as Rust expressions.
    pending_macro: bool,
    /// `macro_rules! name {...}`: the next identifier is the macro name, not
    /// the body delimiter.
    pending_macro_rules_name: bool,
    /// `#` (optionally followed by `!`) was seen; the next `[` opens an
    /// attribute bracket (scanned with full bounds, never skipped opaquely).
    pending_attr: bool,
    /// `for` was seen; a following `<` opens a higher-ranked binder generic.
    pending_for_generic: bool,
    /// Trait-bound / type-bound context: `+` separates bounds parsed
    /// iteratively by `syn`, not an expression binary chain.
    in_bound_context: bool,
    in_where_clause: bool,
    in_trait_header: bool,
    in_type_header: bool,
    /// Stack of delimiter depths at which single-`|` closure parameter binders
    /// are currently open (`|a, b|`). Commas at the binder depth do not reset
    /// chains, and the closing `|` at the matching depth resets
    /// `in_bound_context`.
    closure_binder_depths: Vec<usize>,
    /// `.` was just scanned; the next identifier is a member/method name.
    pending_dot_member: bool,
    /// `.ident` (optionally followed by `::<...>`) was just scanned; an
    /// immediate `(` belongs to the same `Expr::MethodCall` node and must not
    /// double-count `chains.postfix`.
    after_dot_method_ident: bool,
    /// Angle-stack length when a method turbofish `.m::<...>` opened, so
    /// closing the matching `>` restores `after_dot_method_ident`.
    dot_turbofish_angle_base: Option<usize>,
}

impl PreParseGuardState {
    fn in_closure_binder_at(&self, delim_depth: usize) -> bool {
        self.closure_binder_depths.last().copied() == Some(delim_depth)
    }

    fn clear_dot_method_state(&mut self) {
        self.pending_dot_member = false;
        self.after_dot_method_ident = false;
    }

    fn check_combined(&self, delim_depth: usize, pos: usize) -> Option<(usize, &'static str)> {
        let active_prefix = self
            .open_stack_prefix
            .saturating_add(self.chains.total_prefix());
        let active_closure = self.open_stack_closure.saturating_add(self.chains.closure);
        let active_pattern = self.open_stack_pattern.saturating_add(self.pattern_depth);
        let combined = delim_depth
            .saturating_add(self.angle_stack.len())
            .saturating_add(self.unary_run)
            .saturating_add(active_prefix)
            .saturating_add(active_closure)
            .saturating_add(active_pattern)
            .saturating_add(self.else_if_depth);
        (combined > MAX_PARSE_COMBINED_DEPTH).then_some((pos, LIMIT_COMBINED))
    }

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

    /// Drop ambiguous comparison-looking `<` openers (and anything opened
    /// inside them) once an infix/comparison operator proves they were not
    /// generic argument lists.
    fn clear_weak_angles(&mut self) {
        if let Some(first_weak) = self.angle_stack.iter().position(|strong| !*strong) {
            self.angle_stack.truncate(first_weak);
        }
    }

    fn push_delim(&mut self, is_attr_bracket: bool) {
        self.open_stack_prefix = self
            .open_stack_prefix
            .saturating_add(self.chains.total_prefix());
        self.open_stack_closure = self.open_stack_closure.saturating_add(self.chains.closure);
        self.open_stack_pattern = self.open_stack_pattern.saturating_add(self.pattern_depth);
        self.chain_stack.push(ChainFrame {
            counters: self.chains,
            is_attr_bracket,
            pattern_depth: self.pattern_depth,
        });
        self.chains = ChainCounters::default();
        self.pattern_depth = 0;
        self.prev_expr_end = false;
        self.reset_unary();
    }

    fn pop_delim(
        &mut self,
        pos: usize,
        is_brace_close: bool,
        new_delim_depth: usize,
    ) -> Option<(usize, &'static str)> {
        while self
            .closure_binder_depths
            .last()
            .is_some_and(|&d| d > new_delim_depth)
        {
            self.closure_binder_depths.pop();
        }
        self.pattern_depth = 0;
        if let Some(frame) = self.chain_stack.pop() {
            self.open_stack_prefix = self
                .open_stack_prefix
                .saturating_sub(frame.counters.total_prefix());
            self.open_stack_closure = self
                .open_stack_closure
                .saturating_sub(frame.counters.closure);
            self.open_stack_pattern = self.open_stack_pattern.saturating_sub(frame.pattern_depth);
            if frame.is_attr_bracket {
                self.chains = frame.counters;
                self.prev_expr_end = false;
                self.reset_unary();
                return None;
            }
            let mut merged = frame.counters;
            merged.merge_from(self.chains);
            if is_brace_close {
                merged.block_control = merged.block_control.saturating_sub(1);
            }
            self.chains = merged;
            if let Some(reason) = self.chains.exceeded() {
                return Some((pos, reason));
            }
            if let Some(violation) = self.check_combined(new_delim_depth, pos) {
                return Some(violation);
            }
        }
        self.prev_expr_end = true;
        self.reset_unary();
        None
    }

    fn record_prefix(&mut self, pos: usize, delim_depth: usize) -> Option<(usize, &'static str)> {
        self.record_prefix_weighted(pos, delim_depth, 1)
    }

    fn record_prefix_weighted(
        &mut self,
        pos: usize,
        delim_depth: usize,
        weight: usize,
    ) -> Option<(usize, &'static str)> {
        self.chains.prefix = self.chains.prefix.saturating_add(weight);
        if self.chains.total_prefix() > MAX_PARSE_PREFIX_DEPTH {
            return Some((pos, LIMIT_PREFIX));
        }
        self.check_combined(delim_depth, pos)
    }

    fn record_block_control(
        &mut self,
        pos: usize,
        delim_depth: usize,
    ) -> Option<(usize, &'static str)> {
        self.chains.block_control = self.chains.block_control.saturating_add(1);
        if self.chains.total_prefix() > MAX_PARSE_PREFIX_DEPTH {
            return Some((pos, LIMIT_PREFIX));
        }
        self.check_combined(delim_depth, pos)
    }

    fn record_binary(&mut self, pos: usize) -> Option<(usize, &'static str)> {
        self.clear_weak_angles();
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

    fn record_range(&mut self, pos: usize) -> Option<(usize, &'static str)> {
        self.clear_weak_angles();
        self.chains.binary = self.chains.binary.saturating_add(1);
        if self.chains.binary > MAX_PARSE_BINARY_DEPTH {
            return Some((pos, LIMIT_BINARY));
        }
        self.prev_expr_end = false;
        self.reset_unary();
        None
    }

    fn record_postfix(&mut self, pos: usize) -> Option<(usize, &'static str)> {
        if self.prev_expr_end {
            self.clear_weak_angles();
            self.chains.postfix = self.chains.postfix.saturating_add(1);
            if self.chains.postfix > MAX_PARSE_POSTFIX_DEPTH {
                return Some((pos, LIMIT_POSTFIX));
            }
        } else {
            self.clear_weak_angles();
        }
        None
    }

    fn record_closure(&mut self, pos: usize, delim_depth: usize) -> Option<(usize, &'static str)> {
        self.chains.closure = self.chains.closure.saturating_add(1);
        if self.chains.closure > MAX_PARSE_CLOSURE_DEPTH {
            return Some((pos, LIMIT_CLOSURE));
        }
        self.prev_expr_end = false;
        self.reset_unary();
        self.check_combined(delim_depth, pos)
    }

    fn ident(
        &mut self,
        word: &str,
        pos: usize,
        delim_depth: usize,
    ) -> Option<(usize, &'static str)> {
        let raw = word.starts_with("r#");
        let is_for = !raw && word == "for";
        self.pending_for_generic = is_for;
        if !raw && word == "if" {
            self.reset_unary();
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
            return self.record_block_control(pos, delim_depth);
        }
        if !raw && matches!(word, "mut" | "const") {
            // `*const *const ...`, `&mut &mut ...`: qualifier keywords are
            // part of the unary/constructor chain, never a chain break.
            self.clear_pending_else();
            return None;
        }
        if !raw && matches!(word, "while" | "match" | "loop") {
            self.clear_pending_else();
            self.reset_unary();
            self.prev_expr_end = false;
            return self.record_block_control(pos, delim_depth);
        }
        if !raw && matches!(word, "for" | "yield" | "become" | "return" | "break") {
            self.clear_pending_else();
            self.reset_unary();
            self.prev_expr_end = false;
            return self.record_prefix(pos, delim_depth);
        }
        if !raw && word == "as" {
            self.clear_pending_else();
            self.reset_unary();
            if self.prev_expr_end {
                return self.record_binary(pos);
            }
            self.prev_expr_end = false;
            return None;
        }
        if !raw && matches!(word, "dyn" | "impl") {
            self.clear_pending_else();
            self.reset_unary();
            self.in_bound_context = true;
            self.prev_expr_end = true;
            return None;
        }
        if !raw && word == "trait" {
            self.clear_pending_else();
            self.reset_unary();
            self.in_trait_header = true;
            self.prev_expr_end = true;
            return None;
        }
        if !raw && word == "type" {
            self.clear_pending_else();
            self.reset_unary();
            self.in_type_header = true;
            self.prev_expr_end = true;
            return None;
        }
        if !raw && word == "where" {
            self.clear_pending_else();
            self.reset_unary();
            self.in_where_clause = true;
            self.prev_expr_end = true;
            return None;
        }
        if !raw && matches!(word, "async" | "move") {
            self.clear_pending_else();
            self.reset_unary();
            self.prev_expr_end = false;
            return None;
        }
        self.reset_unary();
        self.prev_expr_end = true;
        if !raw && word == "else" {
            self.pending_else = true;
        } else if self.pending_else && word != "else" {
            self.pending_else = false;
            self.else_if_depth = 0;
        }
        None
    }

    fn unary_operator(&mut self, pos: usize, delim_depth: usize) -> Option<(usize, &'static str)> {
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
        if self.unary_run > MAX_PARSE_UNARY_DEPTH {
            return Some((pos, LIMIT_UNARY));
        }
        self.check_combined(delim_depth, pos)
    }
}

/// Whether `word` is a Rust keyword (strict or reserved), used to tell a
/// macro path identifier from a keyword before `!` (`if !(...)` is unary, not
/// a macro invocation).
fn is_rust_keyword(word: &str) -> bool {
    matches!(
        word,
        "as" | "async"
            | "await"
            | "become"
            | "box"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "do"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "final"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "macro"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "override"
            | "priv"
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
            | "try"
            | "type"
            | "typeof"
            | "unsafe"
            | "unsized"
            | "use"
            | "virtual"
            | "where"
            | "while"
            | "yield"
    )
}

/// If a raw string literal (`r"..."`, `r#"..."#`, `br"..."`, `cr"..."`,
/// `br#"..."#`) starts at `i`, return the index just past its closing
/// delimiter. Raw identifiers (`r#ident`) and ordinary identifiers starting
/// with `r`/`br`/`cr` return `None` so the caller scans them as identifiers
/// from the original index instead of dropping their leading bytes.
fn raw_string_end(bytes: &[u8], i: usize) -> Option<usize> {
    let after_r = if bytes.get(i) == Some(&b'r') {
        i + 1
    } else if matches!(bytes.get(i), Some(b'b' | b'c')) && bytes.get(i + 1) == Some(&b'r') {
        i + 2
    } else {
        return None;
    };
    let mut j = after_r;
    let mut hashes = 0usize;
    while j < bytes.len() && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if bytes.get(j) != Some(&b'"') {
        return None;
    }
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
                return Some(k);
            }
        }
        j += 1;
    }
    Some(bytes.len())
}

/// Skip a balanced delimiter group starting at `start` as an opaque token
/// stream (macro invocation body or attribute tokens). `base_depth` is the
/// delimiter depth before opening this group. Returns the index just past the
/// matching closing delimiter, `Ok(None)` if the group is unbalanced, or the
/// delimiter-depth violation when nested groups exceed the bound.
#[allow(clippy::too_many_lines)]
fn skip_opaque_group(
    source: &str,
    bytes: &[u8],
    start: usize,
    base_depth: usize,
) -> Result<Option<usize>, (usize, &'static str)> {
    let expected_for = |b: u8| match b {
        b'(' => b')',
        b'[' => b']',
        b'{' => b'}',
        _ => 0,
    };
    let mut stack: Vec<u8> = Vec::new();
    stack.push(expected_for(bytes[start]));
    if base_depth + stack.len() > MAX_PARSE_DELIMITER_DEPTH {
        return Err((start, LIMIT_DELIMITER));
    }
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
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
        if let Some(end) = raw_string_end(bytes, i) {
            i = end;
            continue;
        }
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
        if b == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                let mut j = i + 1;
                j += 1;
                if j < bytes.len() {
                    j += 1;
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
        match b {
            b'(' | b'[' | b'{' => {
                stack.push(expected_for(b));
                if base_depth + stack.len() > MAX_PARSE_DELIMITER_DEPTH {
                    return Err((i, LIMIT_DELIMITER));
                }
                i += 1;
            }
            b')' | b']' | b'}' => {
                if stack.last().copied() == Some(b) {
                    stack.pop();
                    if stack.is_empty() {
                        return Ok(Some(i + 1));
                    }
                    i += 1;
                } else {
                    return Ok(None);
                }
            }
            _ => i += 1,
        }
    }
    Ok(None)
}

/// Peek past whitespace and comments after a `}`: whether the next token
/// begins a new statement/item (used to reset statement-scoped chain counters
/// without allowing expression chains to be split by block expressions).
fn next_token_starts_statement(source: &str, bytes: &[u8], from: usize) -> bool {
    let mut i = from;
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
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
        break;
    }
    let Some(&b) = bytes.get(i) else {
        return true;
    };
    if matches!(b, b'#' | b'{' | b'}' | b'\'') {
        return true;
    }
    if b.is_ascii_alphabetic() || b == b'_' {
        let start = i;
        while let Some(ch) = source[i..].chars().next() {
            if is_rust_xid_continue(ch) {
                i += ch.len_utf8();
            } else {
                break;
            }
        }
        let word = &source[start..i];
        return matches!(
            word,
            "fn" | "pub"
                | "struct"
                | "enum"
                | "impl"
                | "trait"
                | "use"
                | "mod"
                | "static"
                | "const"
                | "type"
                | "unsafe"
                | "if"
                | "while"
                | "for"
                | "loop"
                | "match"
                | "return"
                | "break"
                | "continue"
                | "let"
                | "extern"
                | "async"
                | "macro_rules"
                | "where"
                | "crate"
                | "super"
                | "self"
                | "Self"
        );
    }
    false
}

/// Whether a `<` at `pos` plausibly opens a generic argument list, and if so
/// whether it is a clear type/path/turbofish generic (`true`) or an ambiguous
/// adjacent identifier-vs-identifier opener (`false`). Comparisons such as
/// `x < 1`, `foo(x < 1, ...)`, shifts `<<`, and `<=` are rejected.
///
/// Inspects Unicode scalar values via [`is_rust_xid_start`] and
/// [`is_rust_xid_continue`] so non-ASCII generic identifiers (`é<é<...>>`) are
/// recognized identically to ASCII identifiers.
fn angle_opener_plausible(state: &PreParseGuardState, source: &str, pos: usize) -> Option<bool> {
    if pos == 0 {
        return None;
    }
    let prev_char = source[..pos].chars().next_back()?;
    let turbofish = prev_char == ':';
    if !(is_rust_xid_continue(prev_char) || prev_char == '>' || turbofish) {
        return None;
    }
    if turbofish && !source[..pos - 1].ends_with(':') {
        return None;
    }
    // Next non-whitespace scalar must be able to start a type / generic arg.
    let nc = source[pos + 1..].trim_start().chars().next()?;
    let type_start =
        is_rust_xid_start(nc) || matches!(nc, '&' | '*' | '(' | '[' | '\'' | ':' | '!');
    if !type_start || matches!(nc, '<' | '=') {
        return None;
    }
    if turbofish || prev_char == '>' || !state.angle_stack.is_empty() {
        return Some(true);
    }
    // Scan back the identifier preceding `<`: uppercase-initial type names are
    // treated as definite generics (`Vec<`, `Option<`, `Result<`); a generic
    // list introduced by an item/declaration keyword (`fn f<`, `struct S<`,
    // `impl<`, `trait T<`, `type A<`, `enum E<`) is also definite. Other
    // lowercase adjacent spellings (`x<y`, `é<é>`) are weak and cleared by
    // infix operators.
    let mut start = pos;
    for (idx, ch) in source[..pos].char_indices().rev() {
        if is_rust_xid_continue(ch) {
            start = idx;
        } else {
            break;
        }
    }
    let first_char = source[start..pos].chars().next()?;
    if first_char.is_uppercase() {
        return Some(true);
    }
    // Look back one identifier word before this name (skipping whitespace).
    let before = source[..start].trim_end();
    let mut word_start = before.len();
    for (idx, ch) in before.char_indices().rev() {
        if is_rust_xid_continue(ch) {
            word_start = idx;
        } else {
            break;
        }
    }
    if word_start < before.len() {
        let previous = &before[word_start..];
        if matches!(
            previous,
            "fn" | "struct" | "enum" | "trait" | "type" | "impl" | "union" | "where"
        ) {
            return Some(true);
        }
    }
    Some(false)
}

/// Linear pre-parse scan for recursion-amplifying source shapes: delimiter,
/// angle-bracket/generic, consecutive unary-prefix, `else if` chain depth,
/// closure/postfix/binary/prefix chains, `@` pattern bindings, ranges, casts,
/// return-type chains, and combined open recursion depth. Returns
/// `(byte_offset, reason)` of the first construct exceeding its bound.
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
        if let Some(end) = raw_string_end(bytes, i) {
            state.clear_pending_else();
            state.reset_unary();
            state.clear_dot_method_state();
            state.prev_expr_end = true;
            state.last_ident_nonkeyword = false;
            state.last_ident_macro_rules = false;
            state.pending_macro = false;
            state.pending_attr = false;
            state.pending_for_generic = false;
            i = end;
            continue;
        }
        // Ordinary (and byte/C) string literal.
        if b == b'"' {
            state.clear_pending_else();
            state.reset_unary();
            state.clear_dot_method_state();
            state.prev_expr_end = true;
            state.last_ident_nonkeyword = false;
            state.last_ident_macro_rules = false;
            state.pending_macro = false;
            state.pending_attr = false;
            state.pending_for_generic = false;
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
        // Character literal vs lifetime (`'a` / `'static` / `'é` / `'_`).
        if b == b'\'' {
            state.clear_pending_else();
            state.clear_dot_method_state();
            state.last_ident_nonkeyword = false;
            state.last_ident_macro_rules = false;
            state.pending_macro = false;
            state.pending_attr = false;
            state.pending_for_generic = false;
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
                        // Lifetime (`'a`, `'static`, `'é`, `'_`): consume the
                        // whole lifetime token without breaking an
                        // unary/constructor chain (`&'a &'a ...`).
                        let mut j = i + 1;
                        while let Some(lch) = source[j..].chars().next() {
                            if is_rust_xid_continue(lch) {
                                j += lch.len_utf8();
                            } else {
                                break;
                            }
                        }
                        if j == i + 1 {
                            j += ch.len_utf8();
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
        // Identifier / keyword token (UTF-8 / Unicode XID-aware, including raw
        // identifier `r#ident` / `r#é` as ONE non-keyword identifier token).
        let is_ascii_ident_start = b.is_ascii_alphabetic() || b == b'_';
        let non_ascii_char = if b >= 0x80 {
            source[i..].chars().next()
        } else {
            None
        };
        if let Some(ch) = non_ascii_char
            && !is_rust_xid_start(ch)
        {
            if ch.is_whitespace() || matches!(ch, '\u{200E}' | '\u{200F}') {
                i += ch.len_utf8();
                continue;
            }
            state.clear_pending_else();
            state.reset_unary();
            state.clear_dot_method_state();
            state.prev_expr_end = false;
            state.last_ident_nonkeyword = false;
            state.last_ident_macro_rules = false;
            state.pending_macro = false;
            state.pending_attr = false;
            state.pending_for_generic = false;
            i += ch.len_utf8();
            continue;
        }
        if is_ascii_ident_start || non_ascii_char.is_some() {
            let start = i;
            let was_dot_member = state.pending_dot_member;
            state.clear_dot_method_state();
            let is_raw_ident = b == b'r'
                && bytes.get(i + 1) == Some(&b'#')
                && source[i + 2..]
                    .chars()
                    .next()
                    .is_some_and(is_rust_xid_start);
            if is_raw_ident {
                i += 2;
            }
            while let Some(ch) = source[i..].chars().next() {
                if is_rust_xid_continue(ch) {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            let word = &source[start..i];
            if state.pending_macro && state.pending_macro_rules_name {
                // `macro_rules! name { ... }`: consume the macro name and keep
                // pending_macro so the following delimiter group is opaque.
                state.pending_macro_rules_name = false;
                state.pending_attr = false;
                state.pending_for_generic = false;
                state.reset_unary();
                state.prev_expr_end = true;
                state.last_ident_nonkeyword = !is_raw_ident && !is_rust_keyword(word);
                state.last_ident_macro_rules = false;
                continue;
            }
            state.pending_macro = false;
            state.pending_attr = false;
            if let Some(violation) = state.ident(word, start, depth) {
                return Some(violation);
            }
            if was_dot_member && (is_raw_ident || !is_rust_keyword(word)) {
                state.after_dot_method_ident = true;
            }
            state.last_ident_nonkeyword = !is_raw_ident && !is_rust_keyword(word);
            state.last_ident_macro_rules = !is_raw_ident && word == "macro_rules";
            continue;
        }
        if b.is_ascii_digit() {
            state.clear_pending_else();
            state.reset_unary();
            state.clear_dot_method_state();
            state.prev_expr_end = true;
            state.last_ident_nonkeyword = false;
            state.last_ident_macro_rules = false;
            state.pending_macro = false;
            state.pending_attr = false;
            state.pending_for_generic = false;
            i += 1;
            continue;
        }
        let pos = i;
        let next = bytes.get(i + 1).copied();
        let saved_last_ident_nonkeyword = state.last_ident_nonkeyword;
        let saved_last_ident_macro_rules = state.last_ident_macro_rules;
        let for_generic = state.pending_for_generic;
        let saved_after_dot_method = state.after_dot_method_ident;
        state.last_ident_nonkeyword = false;
        state.last_ident_macro_rules = false;
        state.pending_for_generic = false;
        state.clear_dot_method_state();
        if !matches!(b, b'(' | b'[' | b'{' | b'#' | b'!') {
            state.pending_macro = false;
            state.pending_attr = false;
        }
        match b {
            b'(' | b'[' | b'{' => {
                state.clear_pending_else();
                if state.pending_macro {
                    state.pending_macro = false;
                    state.pending_macro_rules_name = false;
                    state.pending_attr = false;
                    match skip_opaque_group(source, bytes, pos, depth) {
                        Ok(Some(end)) => {
                            state.reset_unary();
                            state.prev_expr_end = true;
                            i = end;
                            continue;
                        }
                        Ok(None) => {}
                        Err(violation) => return Some(violation),
                    }
                }
                let is_attr_bracket = b == b'[' && state.pending_attr;
                state.pending_attr = false;
                let was_expr_end = state.prev_expr_end;
                let is_method_call_paren = b == b'(' && saved_after_dot_method;
                if (b == b'(' || b == b'[')
                    && was_expr_end
                    && !is_attr_bracket
                    && !is_method_call_paren
                    && let Some(violation) = state.record_postfix(pos)
                {
                    return Some(violation);
                }
                depth += 1;
                if depth > MAX_PARSE_DELIMITER_DEPTH {
                    return Some((pos, LIMIT_DELIMITER));
                }
                if b == b'{' {
                    state.in_bound_context = false;
                    state.in_where_clause = false;
                    state.in_trait_header = false;
                    state.in_type_header = false;
                }
                state.push_delim(is_attr_bracket);
                if let Some(violation) = state.check_combined(depth, pos) {
                    return Some(violation);
                }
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
                        state.in_bound_context = false;
                        state.in_where_clause = false;
                        state.in_trait_header = false;
                        state.in_type_header = false;
                        if state.else_if_depth > 0 && state.brace_depth < state.else_if_base {
                            state.else_if_depth = 0;
                        }
                    }
                    _ => state.angle_stack.clear(),
                }
                if let Some(violation) = state.pop_delim(pos, b == b'}', depth) {
                    return Some(violation);
                }
                if b == b'}' && next_token_starts_statement(source, bytes, pos + 1) {
                    state.reset_chains();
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
                state.pattern_depth = 0;
                state.prev_expr_end = false;
                state.reset_unary();
                state.in_bound_context = false;
                state.in_where_clause = false;
                state.in_trait_header = false;
                state.in_type_header = false;
                state.closure_binder_depths.clear();
                state.pending_macro_rules_name = false;
                i += 1;
            }
            b',' => {
                state.clear_pending_else();
                let strong_generic = state.angle_stack.iter().any(|strong| *strong);
                if !strong_generic && !state.in_closure_binder_at(depth) {
                    state.reset_chains();
                }
                state.pattern_depth = 0;
                state.prev_expr_end = false;
                state.reset_unary();
                state.in_bound_context = false;
                // Ambiguous/comparison angle openers reset at `,`; definite
                // generic openers (`Vec<A, B>`, `for<'a, 'b>`) keep nesting
                // accounting (and their prefix/control nesting).
                if !strong_generic {
                    state.angle_stack.clear();
                }
                i += 1;
            }
            b':' => {
                state.clear_pending_else();
                state.reset_unary();
                if next == Some(b':') {
                    // Preserve method-call state across turbofish `.m::<T>()`.
                    if saved_after_dot_method && bytes.get(pos + 2) == Some(&b'<') {
                        state.after_dot_method_ident = true;
                    }
                    state.prev_expr_end = false;
                    i += 2;
                } else {
                    if state.in_where_clause
                        || state.in_trait_header
                        || state.in_type_header
                        || !state.angle_stack.is_empty()
                    {
                        state.in_bound_context = true;
                    }
                    state.prev_expr_end = false;
                    i += 1;
                }
            }
            b'<' => {
                state.clear_pending_else();
                let shift_or_le = matches!(next, Some(b'<' | b'='));
                if shift_or_le {
                    state.reset_unary();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    if next == Some(b'<') {
                        i += if bytes.get(pos + 2) == Some(&b'=') {
                            3
                        } else {
                            2
                        };
                    } else {
                        i += 2;
                    }
                    continue;
                }
                if for_generic {
                    state.angle_stack.push(true);
                    if state.angle_stack.len() > MAX_PARSE_ANGLE_DEPTH {
                        return Some((pos, LIMIT_ANGLE));
                    }
                    if let Some(violation) = state.check_combined(depth, pos) {
                        return Some(violation);
                    }
                    state.reset_unary();
                    state.prev_expr_end = false;
                    i += 1;
                    continue;
                }
                if let Some(strong) = angle_opener_plausible(&state, source, pos) {
                    if saved_after_dot_method {
                        state.dot_turbofish_angle_base = Some(state.angle_stack.len());
                    }
                    state.angle_stack.push(strong);
                    if state.angle_stack.len() > MAX_PARSE_ANGLE_DEPTH {
                        return Some((pos, LIMIT_ANGLE));
                    }
                    if let Some(violation) = state.check_combined(depth, pos) {
                        return Some(violation);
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
                // Consume `>=` before consulting angle_stack: `a < b >= c` is
                // a comparison, never a generic close followed by `=`.
                if next == Some(b'=') {
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                    continue;
                }
                // `>>` is a shift operator unless a clear generic opener is on
                // top of the stack (nested `Vec<Vec<T>>`).
                if next == Some(b'>') && !matches!(state.angle_stack.last(), Some(true)) {
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += if bytes.get(pos + 2) == Some(&b'=') {
                        3
                    } else {
                        2
                    };
                    continue;
                }
                if matches!(state.angle_stack.last(), Some(false)) {
                    state.clear_weak_angles();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 1;
                    continue;
                }
                if !state.angle_stack.is_empty() {
                    state.angle_stack.pop();
                    if state.dot_turbofish_angle_base == Some(state.angle_stack.len()) {
                        state.dot_turbofish_angle_base = None;
                        state.after_dot_method_ident = true;
                    }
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
                    i += 1;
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
                    state.clear_weak_angles();
                    state.pattern_depth = 0;
                    if state.in_closure_binder_at(depth) {
                        state.closure_binder_depths.pop();
                    }
                    state.prev_expr_end = false;
                    i += 2;
                } else {
                    // Assignment is a pattern boundary, never a chain reset.
                    state.reset_unary();
                    state.pattern_depth = 0;
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    state.in_bound_context = state.in_trait_header;
                    state.in_type_header = false;
                    i += 1;
                }
            }
            b'@' => {
                state.clear_pending_else();
                state.reset_unary();
                state.prev_expr_end = false;
                state.pattern_depth = state.pattern_depth.saturating_add(1);
                if state.pattern_depth > MAX_PARSE_PATTERN_DEPTH {
                    return Some((pos, LIMIT_PATTERN));
                }
                if let Some(violation) = state.check_combined(depth, pos) {
                    return Some(violation);
                }
                i += 1;
            }
            b'!' => {
                state.clear_pending_else();
                if state.pending_attr {
                    // `#!` inner attribute prefix; keep pending_attr for `[`.
                    state.reset_unary();
                    state.last_ident_nonkeyword = false;
                    state.last_ident_macro_rules = false;
                    state.prev_expr_end = false;
                    i += 1;
                    continue;
                }
                if next == Some(b'=') {
                    state.reset_unary();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                } else if saved_last_ident_nonkeyword {
                    state.pending_macro = true;
                    state.pending_macro_rules_name = saved_last_ident_macro_rules;
                    state.pending_attr = false;
                    state.reset_unary();
                    state.prev_expr_end = false;
                    i += 1;
                } else if let Some(violation) = state.unary_operator(pos, depth) {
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
                    // `syn::TypeBareFn` / `ReturnType` uses ~3x the debug stack
                    // frame size per nested `->` arrow, so weight each arrow by
                    // 3 against `MAX_PARSE_PREFIX_DEPTH` and the combined budget.
                    if let Some(violation) = state.record_prefix_weighted(pos, depth, 3) {
                        return Some(violation);
                    }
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
                } else if let Some(violation) = state.unary_operator(pos, depth) {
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
                } else if let Some(violation) = state.unary_operator(pos, depth) {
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
                } else if let Some(violation) = state.unary_operator(pos, depth) {
                    return Some(violation);
                } else {
                    i += 1;
                }
            }
            b'|' => {
                state.clear_pending_else();
                state.pattern_depth = 0;
                if next == Some(b'|') {
                    if state.prev_expr_end {
                        state.reset_unary();
                        if let Some(violation) = state.record_binary(pos) {
                            return Some(violation);
                        }
                        i += 2;
                    } else if let Some(violation) = state.record_closure(pos, depth) {
                        return Some(violation);
                    } else {
                        i += 2;
                    }
                } else if next == Some(b'=') {
                    state.reset_unary();
                    if let Some(violation) = state.record_binary(pos) {
                        return Some(violation);
                    }
                    i += 2;
                } else {
                    state.reset_unary();
                    if state.in_closure_binder_at(depth) {
                        // Closing `|` of a closure parameter binder: enter the
                        // closure expression body and clear any bound context
                        // opened by a parameter type such as `|_x: &dyn Fn()|`.
                        state.closure_binder_depths.pop();
                        state.in_bound_context = false;
                        state.prev_expr_end = false;
                    } else if state.prev_expr_end {
                        state.in_bound_context = false;
                        if let Some(violation) = state.record_binary(pos) {
                            return Some(violation);
                        }
                    } else {
                        state.closure_binder_depths.push(depth);
                        if let Some(violation) = state.record_closure(pos, depth) {
                            return Some(violation);
                        }
                    }
                    i += 1;
                }
            }
            b'+' | b'%' | b'/' | b'^' => {
                state.clear_pending_else();
                state.reset_unary();
                if b == b'+' && state.in_bound_context && next != Some(b'=') {
                    // Trait/type bound `+` suppresses only binary-chain
                    // counting; generic opener depth (`dyn Send + a<...>`)
                    // stays monotonic.
                    state.prev_expr_end = false;
                    i += 1;
                } else if next == Some(b'=') {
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
                    if let Some(violation) = state.record_range(pos) {
                        return Some(violation);
                    }
                    i += if bytes.get(pos + 2) == Some(&b'=') || bytes.get(pos + 2) == Some(&b'.') {
                        3
                    } else {
                        2
                    };
                } else {
                    if let Some(violation) = state.record_postfix(pos) {
                        return Some(violation);
                    }
                    state.pending_dot_member = true;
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
            b'#' => {
                state.clear_pending_else();
                state.reset_unary();
                state.pending_macro = false;
                state.pending_macro_rules_name = false;
                state.pending_attr = true;
                state.prev_expr_end = false;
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

/// Linear byte-scan delimiter/angle/unary/else-if/pattern/combined nesting
/// guard (Audit 67 P1-6, Audit 86 P1-5, Audit 135 P0-1..P0-6 / P1-1..P1-2).
/// Returns the 1-based `(line, column)` of the first construct exceeding its
/// bound.
pub(crate) fn preparse_limit_exceeded(source: &str) -> Option<(usize, usize, &'static str)> {
    scan_preparse_limits(source).map(|(offset, reason)| {
        let (line, column) = line_col_at_byte(source, offset);
        (line, column, reason)
    })
}

/// Iteratively render a `TokenStream` into Rust token syntax while enforcing
/// [`MAX_PARSE_DELIMITER_DEPTH`] on group nesting without recursing on the
/// call stack.
fn render_token_stream_bounded(tokens: &proc_macro2::TokenStream) -> Result<String, &'static str> {
    use proc_macro2::{Delimiter, Spacing, TokenTree};
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PrevKind {
        None {},
        Word {},
        AlonePunct {},
        JointPunct {},
    }
    let mut out = String::new();
    let mut stack: Vec<(proc_macro2::token_stream::IntoIter, Option<char>)> =
        vec![(tokens.clone().into_iter(), None)];
    let mut prev = PrevKind::None {};
    while let Some((iter, close_delim)) = stack.last_mut() {
        let Some(tt) = iter.next() else {
            let close = *close_delim;
            stack.pop();
            if let Some(ch) = close {
                out.push(ch);
                prev = PrevKind::None {};
            }
            continue;
        };
        match tt {
            TokenTree::Group(group) => {
                if stack.len() > MAX_PARSE_DELIMITER_DEPTH {
                    return Err(LIMIT_DELIMITER);
                }
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => (Some('('), Some(')')),
                    Delimiter::Bracket => (Some('['), Some(']')),
                    Delimiter::Brace => (Some('{'), Some('}')),
                    Delimiter::None => (None, None),
                };
                if matches!(prev, PrevKind::AlonePunct {}) {
                    out.push(' ');
                }
                if let Some(ch) = open {
                    out.push(ch);
                    prev = PrevKind::None {};
                }
                stack.push((group.stream().into_iter(), close));
            }
            TokenTree::Punct(p) => {
                let ch = p.as_char();
                if matches!(prev, PrevKind::AlonePunct {})
                    || (matches!(prev, PrevKind::Word {}) && ch == '#')
                {
                    out.push(' ');
                }
                out.push(ch);
                prev = if p.spacing() == Spacing::Joint {
                    PrevKind::JointPunct {}
                } else {
                    PrevKind::AlonePunct {}
                };
            }
            TokenTree::Ident(ident) => {
                if matches!(prev, PrevKind::Word {} | PrevKind::AlonePunct {}) {
                    out.push(' ');
                }
                out.push_str(&ident.to_string());
                prev = PrevKind::Word {};
            }
            TokenTree::Literal(lit) => {
                if matches!(prev, PrevKind::Word {} | PrevKind::AlonePunct {}) {
                    out.push(' ');
                }
                out.push_str(&lit.to_string());
                prev = PrevKind::Word {};
            }
        }
    }
    Ok(out)
}

/// Pre-parse recursion/chain guard for secondary `syn::parse2` calls on opaque
/// attribute or macro token streams (Audit 135 P0-2).
///
/// Iteratively verifies group nesting depth without recursing on the Rust call
/// stack, then runs [`scan_preparse_limits`] over the rendered token stream so
/// deeply nested unary/binary/angle/prefix/pattern/delimiter shapes are
/// rejected before `syn::parse2` can overflow the stack.
#[doc(hidden)]
pub fn guard_token_stream(tokens: &proc_macro2::TokenStream) -> Result<(), &'static str> {
    let rendered = render_token_stream_bounded(tokens)?;
    if let Some((_offset, reason)) = scan_preparse_limits(&rendered) {
        return Err(reason);
    }
    Ok(())
}

/// Run [`guard_token_stream`] before invoking `syn::parse2`.
#[doc(hidden)]
pub fn parse2_guarded<T: syn::parse::Parse>(tokens: proc_macro2::TokenStream) -> syn::Result<T> {
    if let Err(reason) = guard_token_stream(&tokens) {
        return Err(syn::Error::new(
            Span::call_site(),
            format!("{reason} exceeds limit {}", limit_for_reason(reason)),
        ));
    }
    syn::parse2(tokens)
}

/// Parse a comma-separated attribute payload (`Meta` list) after verifying
/// token-stream depth and chain bounds via [`guard_token_stream`].
#[doc(hidden)]
pub fn parse_meta_entries(tokens: &proc_macro2::TokenStream) -> Result<Vec<syn::Meta>, syn::Error> {
    struct MetaEntries(Vec<syn::Meta>);

    impl syn::parse::Parse for MetaEntries {
        fn parse(input: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
            let mut entries = Vec::new();
            while !input.is_empty() {
                entries.push(input.parse::<syn::Meta>()?);
                if input.peek(syn::Token![,]) {
                    input.parse::<syn::Token![,]>()?;
                }
            }
            Ok(MetaEntries(entries))
        }
    }

    parse2_guarded::<MetaEntries>(tokens.clone()).map(|entries| entries.0)
}

/// Strip a leading raw-identifier prefix (`r#cfg` -> `cfg`).
#[doc(hidden)]
pub fn strip_raw_ident(raw: &str) -> &str {
    raw.strip_prefix("r#").unwrap_or(raw)
}

/// Strip a leading raw-identifier prefix and return an owned `String`.
#[doc(hidden)]
pub fn normalize_ident(raw: &str) -> String {
    strip_raw_ident(raw).to_string()
}

/// Normalized spelling of a `syn`/`proc_macro2` identifier (`r#std` -> `std`).
#[doc(hidden)]
pub fn ident_name(ident: &proc_macro2::Ident) -> String {
    normalize_ident(&ident.to_string())
}

/// Whether `path` is an unqualified single-segment identifier named `name`,
/// ignoring any `r#` raw-identifier prefix.
#[doc(hidden)]
pub fn path_is_named(path: &syn::Path, name: &str) -> bool {
    path.leading_colon.is_none()
        && path.segments.len() == 1
        && path
            .segments
            .first()
            .is_some_and(|segment| ident_name(&segment.ident) == name)
}

/// Whether an attribute's path is the unqualified identifier `name`.
#[doc(hidden)]
pub fn attr_path_is(attr: &syn::Attribute, name: &str) -> bool {
    path_is_named(attr.path(), name)
}

/// Whether the final segment of `path` is named `name` (raw-identifier aware).
#[doc(hidden)]
pub fn meta_path_last_is(path: &syn::Path, name: &str) -> bool {
    path.segments
        .last()
        .is_some_and(|segment| ident_name(&segment.ident) == name)
}

/// Borrow the outer/inner attributes attached to a `syn::Item`.
#[doc(hidden)]
pub fn item_attrs(item: &syn::Item) -> &[syn::Attribute] {
    match item {
        syn::Item::Const(i) => &i.attrs,
        syn::Item::Enum(i) => &i.attrs,
        syn::Item::ExternCrate(i) => &i.attrs,
        syn::Item::Fn(i) => &i.attrs,
        syn::Item::ForeignMod(i) => &i.attrs,
        syn::Item::Impl(i) => &i.attrs,
        syn::Item::Macro(i) => &i.attrs,
        syn::Item::Mod(i) => &i.attrs,
        syn::Item::Static(i) => &i.attrs,
        syn::Item::Struct(i) => &i.attrs,
        syn::Item::Trait(i) => &i.attrs,
        syn::Item::TraitAlias(i) => &i.attrs,
        syn::Item::Type(i) => &i.attrs,
        syn::Item::Union(i) => &i.attrs,
        syn::Item::Use(i) => &i.attrs,
        _ => &[],
    }
}

/// Borrow the attributes attached to a `syn::Stmt`.
#[doc(hidden)]
pub fn stmt_attrs(stmt: &syn::Stmt) -> &[syn::Attribute] {
    match stmt {
        syn::Stmt::Local(local) => &local.attrs,
        syn::Stmt::Item(item) => item_attrs(item),
        syn::Stmt::Expr(expr, _) => expr_attrs(expr),
        syn::Stmt::Macro(mac) => &mac.attrs,
    }
}

/// Borrow the attributes attached to a `syn::Expr`.
#[doc(hidden)]
pub fn expr_attrs(expr: &syn::Expr) -> &[syn::Attribute] {
    match expr {
        syn::Expr::Array(e) => &e.attrs,
        syn::Expr::Assign(e) => &e.attrs,
        syn::Expr::Async(e) => &e.attrs,
        syn::Expr::Await(e) => &e.attrs,
        syn::Expr::Binary(e) => &e.attrs,
        syn::Expr::Block(e) => &e.attrs,
        syn::Expr::Break(e) => &e.attrs,
        syn::Expr::Call(e) => &e.attrs,
        syn::Expr::Cast(e) => &e.attrs,
        syn::Expr::Closure(e) => &e.attrs,
        syn::Expr::Const(e) => &e.attrs,
        syn::Expr::Continue(e) => &e.attrs,
        syn::Expr::Field(e) => &e.attrs,
        syn::Expr::ForLoop(e) => &e.attrs,
        syn::Expr::Group(e) => &e.attrs,
        syn::Expr::If(e) => &e.attrs,
        syn::Expr::Index(e) => &e.attrs,
        syn::Expr::Infer(e) => &e.attrs,
        syn::Expr::Let(e) => &e.attrs,
        syn::Expr::Lit(e) => &e.attrs,
        syn::Expr::Loop(e) => &e.attrs,
        syn::Expr::Macro(e) => &e.attrs,
        syn::Expr::Match(e) => &e.attrs,
        syn::Expr::MethodCall(e) => &e.attrs,
        syn::Expr::Paren(e) => &e.attrs,
        syn::Expr::Path(e) => &e.attrs,
        syn::Expr::Range(e) => &e.attrs,
        syn::Expr::RawAddr(e) => &e.attrs,
        syn::Expr::Reference(e) => &e.attrs,
        syn::Expr::Repeat(e) => &e.attrs,
        syn::Expr::Return(e) => &e.attrs,
        syn::Expr::Struct(e) => &e.attrs,
        syn::Expr::Try(e) => &e.attrs,
        syn::Expr::TryBlock(e) => &e.attrs,
        syn::Expr::Tuple(e) => &e.attrs,
        syn::Expr::Unary(e) => &e.attrs,
        syn::Expr::Unsafe(e) => &e.attrs,
        syn::Expr::While(e) => &e.attrs,
        syn::Expr::Yield(e) => &e.attrs,
        _ => &[],
    }
}

/// Collect every identifier bound by a `syn::Pat`, recursively walking type
/// ascriptions, parens, references, tuples, tuple-structs, structs, slices,
/// or-patterns, and `@` subpatterns.
pub(crate) fn pat_bound_idents(pat: &syn::Pat, out: &mut Vec<String>) {
    match pat {
        syn::Pat::Ident(ident) => {
            out.push(ident_name(&ident.ident));
            if let Some((_, subpat)) = &ident.subpat {
                pat_bound_idents(subpat, out);
            }
        }
        syn::Pat::Type(typed) => pat_bound_idents(&typed.pat, out),
        syn::Pat::Paren(paren) => pat_bound_idents(&paren.pat, out),
        syn::Pat::Reference(reference) => pat_bound_idents(&reference.pat, out),
        syn::Pat::Tuple(tuple) => {
            for elem in &tuple.elems {
                pat_bound_idents(elem, out);
            }
        }
        syn::Pat::TupleStruct(tuple_struct) => {
            for elem in &tuple_struct.elems {
                pat_bound_idents(elem, out);
            }
        }
        syn::Pat::Struct(struct_pat) => {
            for field in &struct_pat.fields {
                pat_bound_idents(&field.pat, out);
            }
        }
        syn::Pat::Slice(slice) => {
            for elem in &slice.elems {
                pat_bound_idents(elem, out);
            }
        }
        syn::Pat::Or(or_pat) => {
            for case in &or_pat.cases {
                pat_bound_idents(case, out);
            }
        }
        _ => {}
    }
}

/// Parse an `include!` fragment reached in expression/statement context after
/// running the pre-parse depth/chain guard (Audit 135 P2-4).
///
/// Accepts either a full item file (`syn::File`) or a statement/expression
/// sequence (`syn::Block::parse_within` / `syn::Expr`), wrapping statements in
/// a synthetic function item whose original source spans are preserved so
/// purity and edge audits inspect every expression and report exact lines.
#[doc(hidden)]
pub fn parse_rust_include_fragment(path: &str, source: &str) -> Result<syn::File, Diagnostic> {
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
    match syn::parse_file(source) {
        Ok(file) => Ok(file),
        Err(file_err) => {
            let stmts = syn::parse::Parser::parse_str(syn::Block::parse_within, source)
                .or_else(|_| {
                    syn::parse_str::<syn::Expr>(source)
                        .map(|expr| vec![syn::Stmt::Expr(expr, None)])
                })
                .map_err(|_| {
                    let start = file_err.span().start();
                    Diagnostic::new(
                        path,
                        start.line,
                        start.column + 1,
                        Severity::Error,
                        CheckKind::ParseError,
                        format!("failed to parse Rust file: {file_err}"),
                    )
                })?;
            let mut wrapper = syn::parse_file("fn __spawn_check_include_fragment() {}")
                .expect("synthetic include fragment wrapper parses");
            if let Some(syn::Item::Fn(func)) = wrapper.items.first_mut() {
                func.block.stmts = stmts;
            }
            Ok(wrapper)
        }
    }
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
/// underscore (`_foo`); ASCII characters take a direct bit/range fast-path
/// and non-ASCII characters consult `unicode-ident` (the exact UAX #31 table
/// used by `rustc` and `syn`) without allocating or invoking a parser.
pub fn is_rust_xid_start(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic() || c == '_'
    } else {
        unicode_ident::is_xid_start(c)
    }
}

/// Whether `c` is a valid **subsequent** character of a Rust identifier
/// (Unicode XID_Continue plus ASCII underscore).
///
/// ASCII characters take a direct range fast-path and non-ASCII characters
/// consult `unicode-ident` (the exact UAX #31 table used by `rustc` and
/// `syn`) without allocating or invoking a parser.
pub fn is_rust_xid_continue(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric() || c == '_'
    } else {
        unicode_ident::is_xid_continue(c)
    }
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
