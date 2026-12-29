//! AST-based test-quality checks for Rust test functions.
//!
//! Catches empty test bodies, provably tautological assertions on
//! deterministic literals (`assert!(true)`, `assert!(!false)`,
//! `assert_eq!(1, 1)`, `assert_eq!((42, "a"), (42, "a"))`), tests without any
//! assertion or `#[should_panic]`, and silently discarded assertion/`Result`
//! calls. Comparisons of variables, arithmetic, fields, calls, or floats are
//! never classified as tautological (Codex High R3 P2-8).

use std::collections::BTreeMap;
use std::rc::Rc;

use proc_macro2::TokenStream;
use quote_free::normalized_tokens;
use syn::__private::quote::ToTokens;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::visit_mut::{self as visit_mut, VisitMut};
use syn::{
    Attribute, Expr, ExprAsync, ExprAwait, ExprClosure, ExprLit, ExprMethodCall, ItemFn, ItemMod,
    Lit, Macro, Meta, Pat, Stmt, UnOp,
};

use crate::lints::parse_meta_entries;
use crate::{CheckKind, Diagnostic, Severity};

mod quote_free {
    use proc_macro2::{Delimiter, TokenStream, TokenTree};

    /// Render a `TokenStream` into a deterministic whitespace-free string for
    /// structural equality checks between LHS and RHS assertion operands.
    pub(super) fn normalized_tokens(stream: &TokenStream) -> String {
        let mut out = String::new();
        push_stream(stream, &mut out);
        out
    }

    fn push_stream(stream: &TokenStream, out: &mut String) {
        let trees: Vec<TokenTree> = stream.clone().into_iter().collect();
        for (idx, tt) in trees.iter().enumerate() {
            match tt {
                TokenTree::Group(group) => {
                    let (open, close) = match group.delimiter() {
                        Delimiter::Parenthesis => ('(', ')'),
                        Delimiter::Brace => ('{', '}'),
                        Delimiter::Bracket => ('[', ']'),
                        Delimiter::None => (' ', ' '),
                    };
                    if open != ' ' {
                        out.push(open);
                    }
                    push_stream(&group.stream(), out);
                    if close != ' ' {
                        out.push(close);
                    }
                }
                TokenTree::Punct(p) => {
                    // Ignore trailing comma before group close.
                    if p.as_char() == ',' && idx + 1 == trees.len() {
                        continue;
                    }
                    out.push(p.as_char());
                }
                TokenTree::Ident(ident) => {
                    if !out.is_empty() && !out.ends_with(['(', '{', '[', '.', ':', ',', ';']) {
                        out.push(' ');
                    }
                    out.push_str(&ident.to_string());
                }
                TokenTree::Literal(lit) => {
                    if !out.is_empty() && !out.ends_with(['(', '{', '[', '.', ':', ',', ';']) {
                        out.push(' ');
                    }
                    out.push_str(&lit.to_string());
                }
            }
        }
    }
}

/// Audit every `#[test]` (and `#[*::test]`) function in `source`.
pub fn audit_rust_tests(path: &str, source: &str) -> Vec<Diagnostic> {
    audit_rust_tests_filtered(path, source, None)
}

/// Audit only `#[test]` functions whose line spans intersect any `(start, end)` range.
pub fn audit_rust_tests_in_ranges(
    path: &str,
    source: &str,
    ranges: &[(usize, usize)],
) -> Vec<Diagnostic> {
    if ranges.is_empty() {
        return Vec::new();
    }
    audit_rust_tests_filtered(path, source, Some(ranges))
}

fn audit_rust_tests_filtered(
    path: &str,
    source: &str,
    touched_ranges: Option<&[(usize, usize)]>,
) -> Vec<Diagnostic> {
    let parsed = match crate::parse_rust_source(path, source) {
        Ok(file) => file,
        Err(diag) => return vec![diag],
    };

    let mut visitor = TestFileVisitor {
        path,
        touched_ranges,
        diagnostics: Vec::new(),
    };
    visitor.visit_file(&parsed);
    visitor.diagnostics
}

struct TestFileVisitor<'a> {
    path: &'a str,
    touched_ranges: Option<&'a [(usize, usize)]>,
    diagnostics: Vec<Diagnostic>,
}

impl<'ast> Visit<'ast> for TestFileVisitor<'_> {
    fn visit_item_fn(&mut self, node: &'ast ItemFn) {
        if has_test_attr(&node.attrs) {
            self.check_test_fn(node);
        }
        visit::visit_item_fn(self, node);
    }
}

impl TestFileVisitor<'_> {
    fn check_test_fn<'item>(&mut self, func: &'item ItemFn) {
        if let Some(ranges) = self.touched_ranges {
            let first_attr_line = func
                .attrs
                .iter()
                .map(|attr| attr.span().start().line)
                .min()
                .unwrap_or_else(|| func.sig.fn_token.span().start().line);
            let first_line = first_attr_line.min(func.sig.fn_token.span().start().line);
            let last_line = func.block.brace_token.span.close().end().line;
            if !ranges
                .iter()
                .any(|&(start, end)| start <= last_line && end >= first_line)
            {
                return;
            }
        }
        let name = func.sig.ident.to_string();
        let span_start = func.sig.ident.span().start();
        let line = span_start.line;
        let col = span_start.column + 1;
        let test_attr_pos = func
            .attrs
            .iter()
            .find(|attr| is_test_attr(attr))
            .map_or(span_start, |attr| attr.span().start());

        let non_empty_stmts: Vec<&Stmt> = func
            .block
            .stmts
            .iter()
            .filter(|stmt| !is_noop_stmt(stmt))
            .collect();

        if non_empty_stmts.is_empty() {
            self.diagnostics.push(Diagnostic::new(
                self.path,
                test_attr_pos.line,
                test_attr_pos.column + 1,
                Severity::Error,
                CheckKind::EmptyTestBody,
                format!("test `{name}` has an empty body"),
            ));
            return;
        }

        let should_panic = has_should_panic_attr(&func.attrs);
        let mut inspector: BodyInspector<'_, 'item> = BodyInspector {
            path: self.path,
            test_name: &name,
            cfg_test_active: !path_is_example_or_bench(self.path),
            meaningful_checks: 0,
            swallowed_calls: Vec::new(),
            diagnostics: Vec::new(),
            closure_bindings: BTreeMap::new(),
            closure_depth: 0,
            async_bindings: BTreeMap::new(),
            async_depth: 0,
        };
        inspector.visit_block(&func.block);
        self.diagnostics.extend(inspector.diagnostics);

        if inspector.meaningful_checks == 0 && !should_panic {
            if let Some((sw_line, sw_col, detail)) = inspector.swallowed_calls.first() {
                self.diagnostics.push(Diagnostic::new(
                    self.path,
                    *sw_line,
                    *sw_col,
                    Severity::Error,
                    CheckKind::SwallowedResult,
                    format!(
                        "test `{name}` discards `{detail}` via `let _ = ...` without asserting"
                    ),
                ));
            } else {
                self.diagnostics.push(Diagnostic::new(
                    self.path,
                    line,
                    col,
                    Severity::Error,
                    CheckKind::NoAssertions,
                    format!(
                        "test `{name}` performs no assertions, unwrap/expect, or #[should_panic] check"
                    ),
                ));
            }
        }
    }
}

/// Normalize a single path segment identifier by stripping the raw-identifier
/// prefix (`r#test` -> `test`).
fn normalized_ident(ident: &syn::Ident) -> String {
    let raw = ident.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_string()
}

/// Whether `path` is a single segment naming `expected`, ignoring any `r#`
/// raw-identifier prefix.
fn path_is_named(path: &syn::Path, expected: &str) -> bool {
    path.segments.len() == 1
        && path
            .segments
            .first()
            .is_some_and(|seg| normalized_ident(&seg.ident) == expected)
}

/// True when a path names the test attribute in any spelling: bare `test`,
/// or a qualified path whose final segment is `test`
/// (`core::prelude::v1::test`, `std::test`), including raw-identifier
/// spellings such as `r#test`.
fn path_is_test_attr(path: &syn::Path) -> bool {
    path_is_named(path, "test")
        || (path.segments.len() > 1
            && path
                .segments
                .last()
                .is_some_and(|seg| normalized_ident(&seg.ident) == "test"))
}

/// Inspect one payload meta of a `#[cfg_attr(cond, ...)]` attribute. A
/// `Meta::Path` is the applied attribute itself; a structured list whose path
/// names the test attribute (e.g. `#[cfg_attr(feature = "runtime",
/// tokio::test(flavor = "current_thread"))]`) is a test attribute with
/// arguments; a nested `cfg_attr(...)` list is recursed into with its condition
/// argument skipped (Codex High R3 P2-7 / R4 P2-6).
fn meta_payload_is_test(meta: &Meta) -> bool {
    match meta {
        Meta::Path(path) => path_is_test_attr(path),
        Meta::List(list) => {
            // R4 P2-6: `tokio::test(flavor = ...)`, `async_std::test`, etc.
            // inside a cfg_attr payload are test attributes even though they
            // carry a parenthesized argument list.
            if path_is_test_attr(&list.path) {
                return true;
            }
            if !path_is_named(&list.path, "cfg_attr") {
                return false;
            }
            let Ok(entries) = parse_meta_entries(&list.tokens) else {
                return false;
            };
            // entries[0] is the cfg condition; only the remaining entries are
            // the attributes applied when the condition holds.
            entries.iter().skip(1).any(meta_payload_is_test)
        }
        Meta::NameValue(_) => false,
    }
}

fn is_test_attr(attr: &Attribute) -> bool {
    if path_is_test_attr(attr.path()) {
        return true;
    }
    // `#[cfg_attr(<cond>, test)]` and
    // `#[cfg_attr(all(unix, not(miri)), core::prelude::v1::test)]` discover
    // the test attribute inside the conditional payload. The cfg condition
    // itself (e.g. `cfg_attr(test, ...)`) is never mistaken for the test
    // attribute because only payload arguments after the condition are read.
    if path_is_named(attr.path(), "cfg_attr")
        && let Meta::List(list) = &attr.meta
    {
        let Ok(entries) = parse_meta_entries(&list.tokens) else {
            return false;
        };
        return entries.iter().skip(1).any(meta_payload_is_test);
    }
    false
}

fn has_test_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(is_test_attr)
}

fn has_should_panic_attr(attrs: &[Attribute]) -> bool {
    attrs
        .iter()
        .any(|attr| path_is_named(attr.path(), "should_panic"))
}

fn is_noop_stmt(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Expr(Expr::Tuple(tuple), _) if tuple.elems.is_empty() => true,
        // syn 3 has no `Stmt::Empty`: a bare `;` parses as an expression
        // statement whose verbatim token stream is empty.
        Stmt::Expr(Expr::Verbatim(tokens), Some(_)) if tokens.is_empty() => true,
        Stmt::Expr(Expr::Block(block), _) => block.block.stmts.iter().all(is_noop_stmt),
        _ => false,
    }
}

struct BodyInspector<'a, 'ast> {
    path: &'a str,
    test_name: &'a str,
    /// Whether `cfg(test)` is active for this file. Unit tests and
    /// integration tests (`tests/*.rs`) both compile under `rustc --test`,
    /// which always sets `cfg(test)`; example/bench targets are the only ones
    /// modeled with `cfg(test)` off (Audit 116 P1-6).
    cfg_test_active: bool,
    meaningful_checks: usize,
    swallowed_calls: Vec<(usize, usize, String)>,
    diagnostics: Vec<Diagnostic>,
    /// Local closure bindings in the current block scope: `let f = || ...`
    /// and `let f = async || ...`. Values borrow the parsed AST (`'ast`).
    closure_bindings: BTreeMap<String, ClosureBinding<'ast>>,
    /// Recursion guard for walking a bound closure whose body calls the same
    /// binding (or a cycle of bindings).
    closure_depth: u32,
    /// Local bindings whose initializer produces a future that may be
    /// awaited later: `let fut = async { ... };`, `let fut = f();` where `f`
    /// is a tracked async closure, or an immediately-invoked async closure.
    async_bindings: BTreeMap<String, AsyncBinding<'ast>>,
    /// Recursion guard for walking a stored async block that awaits the same
    /// binding (syntactically possible even when the code would not compile).
    async_depth: u32,
}

/// The two lexical binding maps captured at a closure/future creation site
/// (Codex High R9 P2-4). The maps are shared through `Rc` so a binding and
/// every future/closure derived from it reuse the same immutable snapshot;
/// installing a snapshot as the visitor's live maps clones the inner maps
/// (their values are themselves cheap `Rc` handles).
#[derive(Clone, Default)]
struct CapturedEnv<'ast> {
    closures: Rc<BTreeMap<String, ClosureBinding<'ast>>>,
    async_bindings: Rc<BTreeMap<String, AsyncBinding<'ast>>>,
}

impl<'ast> CapturedEnv<'ast> {
    /// Snapshot the visitor's current live maps at a creation site.
    fn snapshot(
        closures: &BTreeMap<String, ClosureBinding<'ast>>,
        async_bindings: &BTreeMap<String, AsyncBinding<'ast>>,
    ) -> Self {
        Self {
            closures: Rc::new(closures.clone()),
            async_bindings: Rc::new(async_bindings.clone()),
        }
    }

    /// Clone the snapshot maps for installation as the visitor's live maps,
    /// removing the callee's parameter names: parameters bind inside the
    /// body and shadow any same-named outer captured bindings.
    fn swapped_maps(
        &self,
        param_names: &[String],
    ) -> (
        BTreeMap<String, ClosureBinding<'ast>>,
        BTreeMap<String, AsyncBinding<'ast>>,
    ) {
        let mut closures = (*self.closures).clone();
        let mut async_bindings = (*self.async_bindings).clone();
        for name in param_names {
            closures.remove(name);
            async_bindings.remove(name);
        }
        (closures, async_bindings)
    }

    /// Return a shared snapshot copy with the given parameter names removed.
    /// Used when a produced future inherits a callee closure's environment:
    /// the callee's parameters bind inside the future's body and shadow outer
    /// names (Codex High R9 P2-4).
    fn without_param_names(&self, param_names: &[String]) -> Self {
        let (closures, async_bindings) = self.swapped_maps(param_names);
        Self {
            closures: Rc::new(closures),
            async_bindings: Rc::new(async_bindings),
        }
    }
}

/// A tracked local closure binding. Besides the closure AST, it stores the
/// lexical environments captured at the closure's CREATION site as shared
/// immutable snapshots (Codex High R9 P2-4). A later shadowing `let h = ...`
/// in the same scope must not change which closure an earlier-created closure
/// or future resolves a captured name to: `let h = || assert!(true); let f =
/// async || h(); let fut = f(); let h = || assert_eq!(compute(), 1);
/// fut.await;` must walk the FIRST `h` through `f`'s captured map.
#[derive(Clone)]
struct ClosureBinding<'ast> {
    closure: &'ast ExprClosure,
    env: CapturedEnv<'ast>,
}

/// A tracked local future binding: the deferred body that runs when the
/// binding is `.await`ed (Codex High R5 P2-7; R7 P2-4 extends it from
/// block-only bodies to arbitrary async-closure body expressions; R9 P2-4
/// attaches the creation-site lexical snapshots inherited from the producing
/// closure or async block).
#[derive(Clone)]
struct AsyncBinding<'ast> {
    body: AsyncBodyRef<'ast>,
    env: CapturedEnv<'ast>,
}

/// The future produced by a call `callee()`: its deferred body plus the
/// lexical environment the produced future must run with (the callee closure's
/// creation-site snapshots, with the callee's parameter names removed).
struct ProducedFuture<'ast> {
    body: AsyncBodyRef<'ast>,
    env: CapturedEnv<'ast>,
}

impl<'ast> Visit<'ast> for BodyInspector<'_, 'ast> {
    fn visit_stmt(&mut self, node: &'ast Stmt) {
        if attrs_provably_inactive_in_test(stmt_attrs(node), self.cfg_test_active) {
            return;
        }
        visit::visit_stmt(self, node);
    }

    fn visit_item(&mut self, node: &'ast syn::Item) {
        if attrs_provably_inactive_in_test(item_attrs(node), self.cfg_test_active) {
            return;
        }
        visit::visit_item(self, node);
    }

    fn visit_expr(&mut self, node: &'ast Expr) {
        if attrs_provably_inactive_in_test(expr_attrs(node), self.cfg_test_active) {
            return;
        }
        visit::visit_expr(self, node);
    }

    fn visit_arm(&mut self, node: &'ast syn::Arm) {
        // Audit 101 P1-8: dead `cfg` arms never execute and must not credit
        // checks or emit tautology diagnostics.
        if attrs_provably_inactive_in_test(&node.attrs, self.cfg_test_active) {
            return;
        }
        visit::visit_arm(self, node);
    }

    fn visit_expr_if(&mut self, node: &'ast syn::ExprIf) {
        // Audit 101 P1-8: `if false { ... }` dead branch (still visiting the
        // live `else` branch when present).
        if expr_is_const_false(&node.cond) {
            if let Some((_else_token, else_branch)) = &node.else_branch {
                self.visit_expr(else_branch);
            }
            return;
        }
        visit::visit_expr_if(self, node);
    }

    fn visit_expr_while(&mut self, node: &'ast syn::ExprWhile) {
        // Audit 101 P1-8: `while false { ... }` never executes.
        if expr_is_const_false(&node.cond) {
            return;
        }
        visit::visit_expr_while(self, node);
    }

    fn visit_item_fn(&mut self, _node: &'ast ItemFn) {
        // Codex High R3 P2-7: a nested `fn` item is a separate definition
        // that is not executed by the enclosing test; assertions inside it
        // must not count toward the enclosing test's check count.
    }

    fn visit_item_mod(&mut self, _node: &'ast ItemMod) {
        // Nested modules (and the test functions they contain) are separate
        // items, not checks performed by the enclosing test body.
    }

    fn visit_block(&mut self, node: &'ast syn::Block) {
        // R4 P2-6: closure bindings are block-scoped. Snapshot the maps so
        // bindings introduced in this block (including a shadowing `let f`)
        // are discarded when the block exits and an outer `f` is restored.
        // R5 P2-7: async future bindings share the same scope discipline.
        let saved_closures = self.closure_bindings.clone();
        let saved_async = self.async_bindings.clone();
        visit::visit_block(self, node);
        self.closure_bindings = saved_closures;
        self.async_bindings = saved_async;
    }

    fn visit_local(&mut self, node: &'ast syn::Local) {
        // R4 P2-6 / R5 P2-7: register named initializer bindings so later
        // `f()`, `f().await` and `fut.await` calls can walk the bound bodies.
        // The initializer expression itself is not walked here for a bare
        // closure/async block (`visit_expr_closure` / `visit_expr_async` are
        // no-ops) because a merely-bound deferred body does not execute until
        // invoked/awaited. Shadowing by any other initializer removes the
        // stale binding so a later call cannot credit the old body.
        let mut names = Vec::new();
        pat_bound_idents(&node.pat, &mut names);
        if let Some(init) = &node.init {
            self.register_init_bindings(&names, &init.expr);
        } else {
            for name in &names {
                self.closure_bindings.remove(name);
                self.async_bindings.remove(name);
            }
        }

        if pat_is_wild(&node.pat)
            && let Some(init) = &node.init
        {
            // Codex High R14 P2-5: a wildcard binding still performs a real
            // check when its initializer ends in a credited operation
            // (`let _ = "1".parse::<u32>().unwrap();`, `.expect(..)`, or a
            // `?`-propagated `Result`). Peel transparent paren/group wrappers
            // before classifying the outer expression.
            let peeled = peel_outer_wrappers(&init.expr);

            // A direct check/assertion macro (`let _ = assert!(..)`,
            // `let _ = assert_eq!(..)`, `let _ = panic!(..)`) is a real
            // check: walk the whole local so `visit_macro` counts it and runs
            // the tautology audit.
            if is_counted_check_macro(peeled) {
                visit::visit_local(self, node);
                return;
            }

            // The outer call is itself a suspicious discarded result
            // (`let _ = parse::<u32>();`, `let _ = verify_something();`,
            // `let _ = format!(..)`). Record it as a swallowed call, but walk
            // only the nested subexpressions so genuine checks inside the
            // arguments/receiver (e.g. an inner `.unwrap()`) are still
            // credited; the outer call itself is never credited.
            if let Some(desc) = suspicious_swallowed_expr(peeled) {
                let start = node.pat.span().start();
                self.swallowed_calls
                    .push((start.line, start.column + 1, desc));
                match peeled {
                    Expr::Call(call) => {
                        for arg in &call.args {
                            self.visit_expr(arg);
                        }
                    }
                    Expr::MethodCall(mc) => {
                        self.visit_expr(&mc.receiver);
                        for arg in &mc.args {
                            self.visit_expr(arg);
                        }
                    }
                    // A non-counted macro's tokens are a `TokenStream`, not
                    // parsed expressions; `visit_macro` is intentionally not
                    // invoked because the macro itself is the discarded call.
                    Expr::Macro(_) | _ => {}
                }
                return;
            }

            // No suspicious outer call: traverse the initializer normally so
            // credited method calls (`unwrap`/`expect`), `?` operators, and
            // assertion macros nested in arguments are counted.
            visit::visit_local(self, node);
            return;
        }
        visit::visit_local(self, node);
    }

    fn visit_macro(&mut self, mac: &'ast Macro) {
        let ident = mac
            .path
            .segments
            .last()
            .map(|seg| normalized_ident(&seg.ident))
            .unwrap_or_default();
        let start = mac.path.span().start();
        let line = start.line;
        let col = start.column + 1;

        match ident.as_str() {
            "assert" | "debug_assert" => {
                if let Some(reason) = check_single_assert(&mac.tokens) {
                    self.diagnostics.push(Diagnostic::new(
                        self.path,
                        line,
                        col,
                        Severity::Error,
                        CheckKind::TautologicalAssertion,
                        format!(
                            "test `{}` contains tautological {ident}!({reason})",
                            self.test_name
                        ),
                    ));
                } else {
                    self.meaningful_checks += 1;
                }
            }
            "assert_eq" | "assert_ne" | "debug_assert_eq" | "debug_assert_ne" => {
                if let Some(reason) = check_binary_assert(&ident, &mac.tokens) {
                    self.diagnostics.push(Diagnostic::new(
                        self.path,
                        line,
                        col,
                        Severity::Error,
                        CheckKind::TautologicalAssertion,
                        format!(
                            "test `{}` contains tautological {ident}!({reason})",
                            self.test_name
                        ),
                    ));
                } else {
                    self.meaningful_checks += 1;
                }
            }
            "assert_matches" | "panic" | "unreachable" | "todo" => {
                self.meaningful_checks += 1;
            }
            other if other.starts_with("assert_") => {
                self.meaningful_checks += 1;
            }
            _ => {}
        }

        visit::visit_macro(self, mac);
    }

    fn visit_expr_method_call(&mut self, node: &'ast ExprMethodCall) {
        let method = normalized_ident(&node.method);
        if matches!(
            method.as_str(),
            "unwrap" | "expect" | "unwrap_err" | "expect_err"
        ) {
            self.meaningful_checks += 1;
        }
        visit::visit_expr_method_call(self, node);
    }

    fn visit_expr_closure(&mut self, _node: &'ast ExprClosure) {
        // Codex High R3 P2-7 / R4 P2-6: a closure expression that is merely
        // bound or passed around never executes its body as part of the
        // enclosing test unless it is immediately invoked or called through a
        // tracked binding. Those live cases are walked explicitly via
        // `walk_closure_call` / `walk_closure_body` (which bypass this
        // no-op by using the `visit::visit_expr_closure` free function).
    }

    fn visit_expr_async(&mut self, _node: &'ast ExprAsync) {
        // R4 P2-6: an inline `async { ... }` block is a deferred future; its
        // body runs only when the future is awaited. `visit_expr_await` walks
        // the block for the awaited shapes.
    }

    fn visit_expr_await(&mut self, node: &'ast ExprAwait) {
        // R4 P2-6: `.await` polls the base future, so an inline async block
        // or a closure call that produces a future executes its body here.
        // R5 P2-7: a plain path naming a tracked `let fut = async { ... }`
        // (or `let fut = tracked_async_closure();`) is walked from its
        // stored block as well.
        match peel_outer_wrappers(node.base.as_ref()) {
            Expr::Async(async_block) => {
                self.visit_block(&async_block.block);
            }
            Expr::Path(path) if path.path.segments.len() == 1 => {
                let name = path
                    .path
                    .segments
                    .first()
                    .map(|segment| normalized_ident(&segment.ident))
                    .unwrap_or_default();
                if let Some(binding) = self.async_bindings.get(&name).cloned() {
                    // R9 P2-4: the stored future runs with the lexical
                    // snapshots captured at its creation site, not the maps
                    // live at the `.await`.
                    self.with_captured_env(&binding.env, &[], |this| {
                        this.walk_async_body(binding.body);
                    });
                } else {
                    visit::visit_expr_await(self, node);
                }
            }
            Expr::Call(call) => {
                if !self.walk_closure_call(call, true) {
                    visit::visit_expr_await(self, node);
                }
            }
            _ => {
                visit::visit_expr_await(self, node);
            }
        }
    }

    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if let Expr::Path(path) = node.func.as_ref()
            && let Some(last) = path.path.segments.last()
        {
            let name = normalized_ident(&last.ident);
            if name.starts_with("assert_")
                || name.starts_with("check_")
                || name.starts_with("verify_")
                || name.starts_with("expect_")
                || name.starts_with("ensure_")
            {
                self.meaningful_checks += 1;
            }
        }

        // Codex High R3 P2-7 / R4 P2-6: recognize immediately-invoked
        // closures (including parenthesized callee `(|| { ... })()`) and
        // calls of tracked local closure bindings (`f()`). Synchronous
        // closure bodies execute now; non-awaited async shapes defer.
        if self.walk_closure_call(node, false) {
            return;
        }

        visit::visit_expr_call(self, node);
    }

    fn visit_expr_try(&mut self, node: &'ast syn::ExprTry) {
        self.meaningful_checks += 1;
        visit::visit_expr_try(self, node);
    }
}

/// The body of a closure that produces an async future when invoked
/// (Codex High R6 P2-7).
///
/// Rust 2024 stabilized `async || { ... }` async closures: the closure itself
/// carries `asyncness` and its body is an ordinary block/expression that runs
/// when the future returned by calling the closure is polled. The older shape
/// is a synchronous closure whose body is an `async { ... }` block
/// (`|| async { ... }`).
#[derive(Clone, Copy)]
enum AsyncBodyRef<'a> {
    /// An `async { ... }` block (the body of a synchronous closure returning a
    /// future), or the block body of an `async || { ... }` closure after the
    /// caller unwraps the outer [`Expr::Block`].
    Block(&'a syn::Block),
    /// The raw body expression of an `async || expr` closure (which may
    /// itself be an [`Expr::Block`]).
    Expr(&'a Expr),
}

/// Classify the body of a closure that yields a pollable future. Returns
/// `None` for an ordinary synchronous closure with a non-async body.
fn closure_async_body(closure: &ExprClosure) -> Option<AsyncBodyRef<'_>> {
    if closure.asyncness.is_some() {
        // `async || { ... }` / `async || expr`: the closure is itself async;
        // its body executes when the future returned by calling it is polled.
        return Some(AsyncBodyRef::Expr(closure.body.as_ref()));
    }
    match peel_outer_wrappers(closure.body.as_ref()) {
        Expr::Async(async_block) => Some(AsyncBodyRef::Block(&async_block.block)),
        _ => None,
    }
}

/// Collect the bound identifier names of a closure's parameters, looking
/// through the same pattern wrappers as [`pat_bound_idents`]. Parameter names
/// bind inside the closure body and shadow any same-named outer captured
/// bindings, so the captured-environment swap must remove them.
fn closure_param_names(closure: &ExprClosure) -> Vec<String> {
    let mut names = Vec::new();
    for pat in &closure.inputs {
        pat_bound_idents(pat, &mut names);
    }
    names
}

/// A closure call resolved to its AST plus, for a tracked local binding, the
/// creation-site lexical snapshot and the callee parameter names.
struct ResolvedClosure<'ast> {
    closure: &'ast ExprClosure,
    captures: Option<(CapturedEnv<'ast>, Vec<String>)>,
}

impl<'ast> BodyInspector<'_, 'ast> {
    /// Run `walk` with the visitor's binding maps temporarily replaced by the
    /// lexical snapshots captured at a closure/future creation site (Codex
    /// High R9 P2-4). The callee's own parameter names are removed from the
    /// snapshots because parameters bind inside the body and shadow captured
    /// outer names. The caller's live maps are restored afterwards so sibling
    /// statements keep the current scope environment.
    fn with_captured_env<R>(
        &mut self,
        env: &CapturedEnv<'ast>,
        param_names: &[String],
        walk: impl FnOnce(&mut BodyInspector<'_, 'ast>) -> R,
    ) -> R {
        let (swapped_closures, swapped_async) = env.swapped_maps(param_names);
        let saved_closures = std::mem::replace(&mut self.closure_bindings, swapped_closures);
        let saved_async = std::mem::replace(&mut self.async_bindings, swapped_async);
        let result = walk(self);
        self.closure_bindings = saved_closures;
        self.async_bindings = saved_async;
        result
    }

    /// Walk a call whose callee is an inline closure expression or a tracked
    /// local closure binding. Returns `true` when the call was recognized as a
    /// closure invocation and its children were walked; `false` when the callee
    /// is an ordinary path/expression and the caller should use the default
    /// traversal.
    ///
    /// `awaited` is true when the call is the base of an `.await`: in that
    /// case the produced future is polled and the closure body (including a
    /// nested `async {}` block or an `async || {}` async-closure body) is
    /// live.
    ///
    /// R9 P2-4: a call through a tracked binding walks the body under the
    /// environment captured when that closure was CREATED, so a later
    /// shadowing `let` cannot redirect the body's free names.
    fn walk_closure_call(&mut self, call: &'ast syn::ExprCall, awaited: bool) -> bool {
        let callee = peel_outer_wrappers(call.func.as_ref());
        let resolved: Option<ResolvedClosure<'ast>> = match callee {
            Expr::Closure(closure) => {
                // Codex High R10 P2-4: an inline closure is created at this
                // call site, so the visitor's live maps are its creation
                // environment. Its OWN parameters bind inside the body and
                // shadow same-named outer tracked bindings
                // (`let h = || assert!(..); (|h: fn()| h())(|| {});` must not
                // credit the outer `h` closure). For a parameter-free inline
                // closure the live maps need no swap; with parameters,
                // snapshot the current maps and strip the parameter names via
                // the captured-env swap below.
                let param_names = closure_param_names(closure);
                if param_names.is_empty() {
                    Some(ResolvedClosure {
                        closure,
                        captures: None,
                    })
                } else {
                    let env = CapturedEnv::snapshot(&self.closure_bindings, &self.async_bindings);
                    Some(ResolvedClosure {
                        closure,
                        captures: Some((env, param_names)),
                    })
                }
            }
            Expr::Path(path) if path.path.segments.len() == 1 => {
                let name = path
                    .path
                    .segments
                    .first()
                    .map(|segment| normalized_ident(&segment.ident))
                    .unwrap_or_default();
                let Some(binding) = self.closure_bindings.get(&name).cloned() else {
                    return false;
                };
                let param_names = closure_param_names(binding.closure);
                Some(ResolvedClosure {
                    closure: binding.closure,
                    captures: Some((binding.env, param_names)),
                })
            }
            _ => return false,
        };
        let Some(resolved) = resolved else {
            return false;
        };
        let closure = resolved.closure;

        // Call arguments are evaluated at invocation time in every case, in
        // the CALLER's lexical environment (the call site), not the closure's
        // creation environment.
        for arg in &call.args {
            self.visit_expr(arg);
        }

        // Codex High R6 P2-7: an `async || ...` closure (Rust 2024 async
        // closure) is itself future-producing, exactly like a synchronous
        // closure whose body is an `async { ... }` block.
        let produces_future = closure.asyncness.is_some()
            || matches!(peel_outer_wrappers(closure.body.as_ref()), Expr::Async(_));
        if awaited || !produces_future {
            match resolved.captures {
                None => self.walk_closure_body(closure),
                Some((env, param_names)) => {
                    self.with_captured_env(&env, &param_names, |this| {
                        this.walk_closure_body(closure);
                    });
                }
            }
        }
        // A non-awaited future-producing closure defers its body; assertions
        // there are not live checks of the enclosing test until `.await`.
        true
    }

    /// Walk a closure body with a recursion-depth guard so a self-referential
    /// or mutually-recursive binding cycle cannot loop the visitor forever.
    fn walk_closure_body(&mut self, closure: &'ast ExprClosure) {
        if self.closure_depth >= 32 {
            return;
        }
        self.closure_depth += 1;
        match closure_async_body(closure) {
            Some(AsyncBodyRef::Block(block)) => {
                // `(|| async { ... })()` awaited: the async block's statements
                // run when the returned future is polled.
                self.visit_block(block);
            }
            Some(AsyncBodyRef::Expr(body)) => match peel_outer_wrappers(body) {
                // `(async || { ... })().await`: the async closure's block body
                // runs when its returned future is polled (R6 P2-7). In this
                // syn version `Expr::Block` carries an `ExprBlock` wrapper.
                Expr::Block(expr_block) => self.visit_block(&expr_block.block),
                _ => {
                    // `async || expr` with a non-block body; traverse the body
                    // expression with all assertion/await overrides active.
                    visit::visit_expr(self, body);
                }
            },
            None => {
                // Ordinary synchronous closure body. Use the free traversal so
                // the closure's own `visit_expr_closure` no-op override is
                // bypassed for the body expression.
                visit::visit_expr(self, closure.body.as_ref());
            }
        }
        self.closure_depth -= 1;
    }

    /// Update the closure/future binding maps for one `let pat = init;`
    /// initializer (Codex High R5 P2-7). Every bound identifier is either
    /// registered with the body its initializer defers, or any stale binding
    /// from an earlier same-name declaration is removed so shadowing cannot
    /// credit an old closure/future.
    fn register_init_bindings(&mut self, names: &[String], init: &'ast Expr) {
        match peel_outer_wrappers(init) {
            Expr::Closure(closure) => {
                // R9 P2-4: snapshot the CURRENT lexical environment at the
                // closure's creation site. The closure's body resolves free
                // names against these shared snapshots for the rest of the
                // audit, even if a later `let` shadows the same name in the
                // enclosing scope.
                let env = CapturedEnv::snapshot(&self.closure_bindings, &self.async_bindings);
                for name in names {
                    self.closure_bindings.insert(
                        name.clone(),
                        ClosureBinding {
                            closure,
                            env: env.clone(),
                        },
                    );
                    // A closure value is not itself a polled future binding;
                    // `f().await` resolves through the closure map instead.
                    self.async_bindings.remove(name);
                }
            }
            Expr::Async(async_block) => {
                // R9 P2-4: an `async { ... }` block captures the environment
                // at its creation site as well.
                let env = CapturedEnv::snapshot(&self.closure_bindings, &self.async_bindings);
                for name in names {
                    self.async_bindings.insert(
                        name.clone(),
                        AsyncBinding {
                            body: AsyncBodyRef::Block(&async_block.block),
                            env: env.clone(),
                        },
                    );
                    self.closure_bindings.remove(name);
                }
            }
            Expr::Call(call) => {
                // `let fut = f();` / `let fut = (|| async { ... })();` where
                // the callee is an inline or tracked async-producing closure.
                if let Some(produced) = self.produced_future_from_call(call) {
                    for name in names {
                        self.async_bindings.insert(
                            name.clone(),
                            AsyncBinding {
                                body: produced.body,
                                env: produced.env.clone(),
                            },
                        );
                        self.closure_bindings.remove(name);
                    }
                } else {
                    for name in names {
                        self.closure_bindings.remove(name);
                        self.async_bindings.remove(name);
                    }
                }
            }
            _ => {
                for name in names {
                    self.closure_bindings.remove(name);
                    self.async_bindings.remove(name);
                }
            }
        }
    }

    /// If a call produces a future from an inline closure or a tracked local
    /// closure binding, return the deferred body reference together with the
    /// lexical environment the future must run under. Mirrors the callee
    /// resolution in [`Self::walk_closure_call`].
    ///
    /// Codex High R7 P2-4: the returned body is the full [`AsyncBodyRef`]
    /// rather than a block-only reference, so a non-block async-closure body
    /// (`let f = async || assert!(true); let future = f(); future.await;`) is
    /// retained and walked when the future is awaited.
    ///
    /// Codex High R9 P2-4: for a tracked callee the environment is the callee
    /// closure's OWN creation-site capture (inherited through the binding),
    /// not the caller's maps at the `f()` call; the callee's parameter names
    /// are stripped when the snapshot is installed.
    fn produced_future_from_call(&self, call: &'ast syn::ExprCall) -> Option<ProducedFuture<'ast>> {
        let callee = peel_outer_wrappers(call.func.as_ref());
        match callee {
            Expr::Closure(closure) => {
                // An inline closure expression is created at this call site,
                // so the current maps are exactly its creation environment.
                // Strip the inline closure's own parameters so they cannot
                // resolve to same-named outer tracked bindings.
                let body = closure_async_body(closure)?;
                let env = CapturedEnv::snapshot(&self.closure_bindings, &self.async_bindings)
                    .without_param_names(&closure_param_names(closure));
                Some(ProducedFuture { body, env })
            }
            Expr::Path(path) if path.path.segments.len() == 1 => {
                let name = path
                    .path
                    .segments
                    .first()
                    .map(|segment| normalized_ident(&segment.ident))
                    .unwrap_or_default();
                let binding = self.closure_bindings.get(&name)?;
                let body = closure_async_body(binding.closure)?;
                // Inherit the callee's creation-site snapshot environment and
                // filter out the callee's parameter names (brief R9 P2-4):
                // the produced future's body is the callee's body, where the
                // parameters shadow any same-named captured outer bindings.
                let env = binding
                    .env
                    .without_param_names(&closure_param_names(binding.closure));
                Some(ProducedFuture { body, env })
            }
            _ => None,
        }
    }

    /// Walk a stored deferred async body with a recursion-depth guard so a
    /// self-referential await cycle cannot loop the visitor forever. Block
    /// bodies go through [`Visit::visit_block`]; raw expression bodies of
    /// expression-bodied async closures are peeled once for an outer block and
    /// otherwise traversed as expressions (so assertion macros inside them
    /// are audited).
    fn walk_async_body(&mut self, body: AsyncBodyRef<'ast>) {
        if self.async_depth >= 32 {
            return;
        }
        self.async_depth += 1;
        match body {
            AsyncBodyRef::Block(block) => {
                self.visit_block(block);
            }
            AsyncBodyRef::Expr(expr) => match peel_outer_wrappers(expr) {
                Expr::Block(expr_block) => self.visit_block(&expr_block.block),
                _ => {
                    visit::visit_expr(self, expr);
                }
            },
        }
        self.async_depth -= 1;
    }
}

/// Attributes attached to one statement node.
fn stmt_attrs(stmt: &Stmt) -> &[Attribute] {
    match stmt {
        Stmt::Local(local) => &local.attrs,
        Stmt::Item(item) => item_attrs(item),
        Stmt::Expr(expr, _) => expr_attrs(expr),
        Stmt::Macro(mac) => &mac.attrs,
    }
}

/// Attributes attached to one item node.
fn item_attrs(item: &syn::Item) -> &[Attribute] {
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

/// Attributes attached to one expression node.
fn expr_attrs(expr: &Expr) -> &[Attribute] {
    match expr {
        Expr::Array(e) => &e.attrs,
        Expr::Assign(e) => &e.attrs,
        Expr::Async(e) => &e.attrs,
        Expr::Await(e) => &e.attrs,
        Expr::Binary(e) => &e.attrs,
        Expr::Block(e) => &e.attrs,
        Expr::Break(e) => &e.attrs,
        Expr::Call(e) => &e.attrs,
        Expr::Cast(e) => &e.attrs,
        Expr::Closure(e) => &e.attrs,
        Expr::Const(e) => &e.attrs,
        Expr::Continue(e) => &e.attrs,
        Expr::Field(e) => &e.attrs,
        Expr::ForLoop(e) => &e.attrs,
        Expr::Group(e) => &e.attrs,
        Expr::If(e) => &e.attrs,
        Expr::Index(e) => &e.attrs,
        Expr::Infer(e) => &e.attrs,
        Expr::Let(e) => &e.attrs,
        Expr::Lit(e) => &e.attrs,
        Expr::Loop(e) => &e.attrs,
        Expr::Macro(e) => &e.attrs,
        Expr::Match(e) => &e.attrs,
        Expr::MethodCall(e) => &e.attrs,
        Expr::Paren(e) => &e.attrs,
        Expr::Path(e) => &e.attrs,
        Expr::Range(e) => &e.attrs,
        Expr::RawAddr(e) => &e.attrs,
        Expr::Reference(e) => &e.attrs,
        Expr::Repeat(e) => &e.attrs,
        Expr::Return(e) => &e.attrs,
        Expr::Struct(e) => &e.attrs,
        Expr::Try(e) => &e.attrs,
        Expr::TryBlock(e) => &e.attrs,
        Expr::Tuple(e) => &e.attrs,
        Expr::Unary(e) => &e.attrs,
        Expr::Unsafe(e) => &e.attrs,
        Expr::While(e) => &e.attrs,
        Expr::Yield(e) => &e.attrs,
        _ => &[],
    }
}

/// Whether `path` names an example or bench target rather than a unit test
/// or integration test (`tests/*.rs`). `rustc --test` always enables
/// `cfg(test)` for unit and integration test targets, so only example/bench
/// targets model `cfg(test)` as `false` (Audit 116 P1-6).
///
/// Only the last crate-layout marker (`src`/`tests`/`examples`/`benches`) is
/// inspected, so an absolute ancestor directory such as `/tmp/tests/...`
/// never classifies a file. A marker nested inside `src/` is a source module.
fn path_is_example_or_bench(path: &str) -> bool {
    let normalized = path.replace('\\', "/");
    let components: Vec<&str> = normalized
        .split('/')
        .filter(|component| !component.is_empty() && *component != "." && *component != "..")
        .collect();
    let Some(marker_idx) = components
        .iter()
        .rposition(|component| matches!(*component, "src" | "tests" | "examples" | "benches"))
    else {
        return false;
    };
    let marker = components[marker_idx];
    if marker == "src" || (marker_idx > 0 && components[marker_idx - 1] == "src") {
        return false;
    }
    matches!(marker, "examples" | "benches")
}

/// True when a condition expression is a provably false constant (`false`,
/// `!true`, with transparent parens/groups).
fn expr_is_const_false(expr: &Expr) -> bool {
    matches!(
        eval_const_bool_literal(expr).as_deref(),
        Some("false" | "!true")
    )
}

/// Three-valued evaluation of a raw `cfg` predicate token stream under the
/// modeled `cfg(test)` value. `cfg(any())` and `cfg(false)` are provably
/// false; `cfg(not(test))` is provably false when `test_config` is true (and
/// provably true when it is false); unknown keys yield `None` (conservatively
/// active).
fn eval_test_cfg_tokens(tokens: &TokenStream, test_config: bool) -> Option<bool> {
    let expr = syn::parse2::<Expr>(tokens.clone()).ok()?;
    eval_test_cfg_expr(&expr, test_config)
}

fn eval_test_cfg_expr(expr: &Expr, test_config: bool) -> Option<bool> {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Bool(b), ..
        }) => Some(b.value),
        Expr::Paren(paren) => eval_test_cfg_expr(&paren.expr, test_config),
        Expr::Group(group) => eval_test_cfg_expr(&group.expr, test_config),
        Expr::Unary(unary) if matches!(unary.op, UnOp::Not(_)) => {
            eval_test_cfg_expr(&unary.expr, test_config).map(|value| !value)
        }
        Expr::Path(path) => {
            let ident = path
                .path
                .segments
                .last()
                .map(|seg| normalized_ident(&seg.ident))?;
            match ident.as_str() {
                "test" => Some(test_config),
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
                .map(|seg| normalized_ident(&seg.ident))?;
            let args: Vec<&Expr> = call.args.iter().collect();
            match name.as_str() {
                "not" if args.len() == 1 => {
                    eval_test_cfg_expr(args[0], test_config).map(|value| !value)
                }
                "all" => {
                    let mut all_known_true = true;
                    for arg in args {
                        match eval_test_cfg_expr(arg, test_config) {
                            Some(false) => return Some(false),
                            Some(true) => {}
                            None => all_known_true = false,
                        }
                    }
                    if all_known_true { Some(true) } else { None }
                }
                "any" => {
                    let mut all_known_false = true;
                    for arg in args {
                        match eval_test_cfg_expr(arg, test_config) {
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
        _ => None,
    }
}

/// Whether one nested `cfg_attr` payload meta is provably inactive under the
/// modeled `cfg(test)` value.
fn meta_provably_inactive_in_test(meta: &Meta, test_config: bool) -> bool {
    let Meta::List(list) = meta else {
        return false;
    };
    let name = list
        .path
        .segments
        .last()
        .map(|seg| normalized_ident(&seg.ident))
        .unwrap_or_default();
    match name.as_str() {
        "cfg" => eval_test_cfg_tokens(&list.tokens, test_config) == Some(false),
        "cfg_attr" => {
            let Ok(entries) = parse_meta_entries(&list.tokens) else {
                return false;
            };
            let Some((pred, payloads)) = entries.split_first() else {
                return false;
            };
            eval_test_cfg_tokens(&pred.to_token_stream(), test_config) == Some(true)
                && payloads
                    .iter()
                    .any(|payload| meta_provably_inactive_in_test(payload, test_config))
        }
        _ => false,
    }
}

/// Whether any `#[cfg(...)]` / `#[cfg_attr(..., ...)]` attribute on a node is
/// provably inactive under the modeled `cfg(test)` value. Provably-inactive
/// nodes (for example `#[cfg(any())]`, `#[cfg(false)]`, or `#[cfg(test)]` in
/// an integration target) never execute and must not contribute assertion
/// counts.
fn attrs_provably_inactive_in_test(attrs: &[Attribute], test_config: bool) -> bool {
    attrs.iter().any(|attr| {
        if path_is_named(attr.path(), "cfg") {
            matches!(&attr.meta, Meta::List(list)
                if eval_test_cfg_tokens(&list.tokens, test_config) == Some(false))
        } else if path_is_named(attr.path(), "cfg_attr") {
            let Meta::List(list) = &attr.meta else {
                return false;
            };
            let Ok(entries) = parse_meta_entries(&list.tokens) else {
                return false;
            };
            let Some((pred, payloads)) = entries.split_first() else {
                return false;
            };
            eval_test_cfg_tokens(&pred.to_token_stream(), test_config) == Some(true)
                && payloads
                    .iter()
                    .any(|payload| meta_provably_inactive_in_test(payload, test_config))
        } else {
            false
        }
    })
}

fn suspicious_swallowed_expr(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Call(call) => {
            if let Expr::Path(path) = call.func.as_ref()
                && let Some(last) = path.path.segments.last()
            {
                let name = normalized_ident(&last.ident);
                if name.starts_with("assert_")
                    || name.starts_with("check_")
                    || name.starts_with("verify_")
                    || name.starts_with("expect_")
                    || name.starts_with("ensure_")
                    || name == "verify"
                    || name.starts_with("parse")
                {
                    return Some(name);
                }
            }
            None
        }
        Expr::MethodCall(mc) => {
            let method = normalized_ident(&mc.method);
            if matches!(
                method.as_str(),
                "parse" | "check" | "verify" | "validate" | "run"
            ) || method.starts_with("assert_")
                || method.starts_with("check_")
            {
                return Some(format!(".{method}()"));
            }
            None
        }
        Expr::Macro(mac) => mac
            .mac
            .path
            .segments
            .last()
            .map(|seg| format!("{}!", normalized_ident(&seg.ident))),
        _ => None,
    }
}

fn split_top_level_args(tokens: &TokenStream) -> Vec<TokenStream> {
    let mut args = Vec::new();
    let mut current = Vec::new();
    for tt in tokens.clone() {
        match &tt {
            proc_macro2::TokenTree::Punct(p) if p.as_char() == ',' => {
                args.push(current.into_iter().collect());
                current = Vec::new();
            }
            _ => current.push(tt),
        }
    }
    if !current.is_empty() {
        args.push(current.into_iter().collect());
    }
    args
}

/// Recursively peel transparent grouping wrappers — explicit parentheses
/// (`Expr::Paren`) and macro/group token groups (`Expr::Group`) — to reach
/// the underlying expression (Codex High R4 P2-7).
fn peel_outer_wrappers(expr: &Expr) -> &Expr {
    let mut current = expr;
    loop {
        match current {
            Expr::Paren(paren) => current = &paren.expr,
            Expr::Group(group) => current = &group.expr,
            _ => return current,
        }
    }
}

/// Collect every identifier bound by a pattern, recursively looking through
/// type ascriptions, parentheses, references, tuple/tuple-struct/slice/struct/
/// or-patterns, and `@` subpatterns (Codex High R11 Finding 6). Used to
/// register `let f = ...` / `let (f, _g) = ...` closure bindings and to strip
/// closure parameter names from the captured-environment map so a parameter
/// that shadows an outer closure is not treated as the outer binding.
///
/// The old collector only handled `Ident`/`Type`/`Paren`/`Reference`/`Tuple`,
/// so `|Arg(h)|` (tuple-struct), `|Pair { f: h }|` (struct), `|[h]|` (slice),
/// `|(h | h)|` (or), and `|x @ Arg(h)|` (`@` subpattern) silently failed to
/// bind `h`; the shadow swap then left the OUTER `h` in the captured map and a
/// body call `h()` resolved to the outer closure, masking a real assertion.
fn pat_bound_idents(pat: &Pat, out: &mut Vec<String>) {
    match pat {
        Pat::Ident(ident) => {
            out.push(normalized_ident(&ident.ident));
            // `x @ SubPat` binds `x` AND all idents inside the subpattern.
            if let Some((_at, subpat)) = &ident.subpat {
                pat_bound_idents(subpat, out);
            }
        }
        Pat::Type(typed) => pat_bound_idents(&typed.pat, out),
        Pat::Paren(paren) => pat_bound_idents(&paren.pat, out),
        Pat::Reference(reference) => pat_bound_idents(&reference.pat, out),
        Pat::Tuple(tuple) => {
            for elem in &tuple.elems {
                pat_bound_idents(elem, out);
            }
        }
        Pat::TupleStruct(tuple_struct) => {
            for elem in &tuple_struct.elems {
                pat_bound_idents(elem, out);
            }
        }
        Pat::Struct(struct_pat) => {
            for field in &struct_pat.fields {
                pat_bound_idents(&field.pat, out);
            }
        }
        Pat::Slice(slice) => {
            for elem in &slice.elems {
                pat_bound_idents(elem, out);
            }
        }
        Pat::Or(or_pat) => {
            for case in &or_pat.cases {
                pat_bound_idents(case, out);
            }
        }
        _ => {}
    }
}

/// Audit a single-argument `assert!` / `debug_assert!` condition for a
/// provably tautological literal (Codex High R3 P2-8 / R4 P2-7). Only bool
/// literals and boolean-`not` of bool literals are flagged, with arbitrary
/// transparent parentheses/groups peeled: `assert!(true)`, `assert!(false)`,
/// `assert!(!true)`, `assert!(!false)`, `assert!((true))`,
/// `assert!(!(false))`. Comparisons such as `assert!(x == x)` are NOT
/// provably tautological here (overloaded `PartialEq` or side-effecting
/// operands) and are left to the ordinary check count.
fn check_single_assert(tokens: &TokenStream) -> Option<String> {
    let args = split_top_level_args(tokens);
    let cond_tokens = args.first()?;
    let expr: Expr = syn::parse2(cond_tokens.clone()).ok()?;
    eval_const_bool_literal(&expr)
}

/// Evaluate a syntactically constant boolean condition through transparent
/// parentheses/groups and a single boolean `!` layer over a bool literal.
/// Returns the canonical reason string (`"true"`, `"false"`, `"!true"`,
/// `"!false"`).
fn eval_const_bool_literal(expr: &Expr) -> Option<String> {
    match peel_outer_wrappers(expr) {
        Expr::Lit(ExprLit {
            lit: Lit::Bool(b), ..
        }) => Some(b.value.to_string()),
        Expr::Unary(unary) => match unary.op {
            UnOp::Not(_) => match peel_outer_wrappers(unary.expr.as_ref()) {
                Expr::Lit(ExprLit {
                    lit: Lit::Bool(b), ..
                }) => Some(format!("!{}", b.value)),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// Strip one layer of a token stream that consists of a single grouping tree
/// (parentheses or an invisible macro group), recursing through nested groups.
/// Used to compare assertion operands after P2-7 wrapper peeling.
fn peel_outer_token_group(tokens: &TokenStream) -> TokenStream {
    let trees: Vec<proc_macro2::TokenTree> = tokens.clone().into_iter().collect();
    if trees.len() == 1
        && let proc_macro2::TokenTree::Group(group) = &trees[0]
    {
        return peel_outer_token_group(&group.stream());
    }
    tokens.clone()
}

fn check_binary_assert(macro_name: &str, tokens: &TokenStream) -> Option<String> {
    let args = split_top_level_args(tokens);
    if args.len() < 2 {
        return None;
    }
    // Codex High R3 P2-8: tautology requires BOTH sides to be syntactically
    // identical AND provably deterministic / reflexive literals. Variables
    // (`x`), arithmetic (`a + b`), negated variables (`-x`), field accesses,
    // calls, and float literals (NaN != NaN, overloaded operators) never
    // qualify, even when the raw token streams are identical.
    let lhs_expr: Expr = syn::parse2(args[0].clone()).ok()?;
    let rhs_expr: Expr = syn::parse2(args[1].clone()).ok()?;
    // Codex High R6 P2-8: strip transparent parentheses/groups bottom-up
    // BEFORE the determinism gate so unary-wrapped literals such as
    // `[-(1)]` / `!(true)` classify through the peeled inner literal. The
    // stripped trees are reused for the structural token comparison below.
    let mut lhs_stripped = lhs_expr.clone();
    let mut rhs_stripped = rhs_expr.clone();
    StripParens.visit_expr_mut(&mut lhs_stripped);
    StripParens.visit_expr_mut(&mut rhs_stripped);
    if !is_deterministic_literal_expr(&lhs_stripped)
        || !is_deterministic_literal_expr(&rhs_stripped)
    {
        return None;
    }
    let lhs = normalized_tokens(&args[0]);
    let rhs = normalized_tokens(&args[1]);
    let op = if macro_name.ends_with("_eq") {
        "=="
    } else {
        "!="
    };
    if !lhs.is_empty() && lhs == rhs {
        return Some(format!("{lhs} {op} {rhs}"));
    }
    // R4 P2-7: `assert_eq!((1), 1)` / `assert_eq!(((1)), (1))` differ only by
    // transparent parentheses/groups; compare the peeled token streams.
    let lhs_peeled = normalized_tokens(&peel_outer_token_group(&args[0]));
    let rhs_peeled = normalized_tokens(&peel_outer_token_group(&args[1]));
    if !lhs_peeled.is_empty() && lhs_peeled == rhs_peeled {
        return Some(format!("{lhs_peeled} {op} {rhs_peeled}"));
    }
    // R5 P2-8: transparent parentheses/groups nested INSIDE composite
    // operands (`assert_eq!([(1)], [1])`, `assert_eq!((2, (3)), (2, 3))`)
    // are stripped bottom-up from the parsed expressions before comparing
    // their rendered token streams.
    let lhs_stripped_norm = normalized_tokens(&lhs_stripped.to_token_stream());
    let rhs_stripped_norm = normalized_tokens(&rhs_stripped.to_token_stream());
    if !lhs_stripped_norm.is_empty() && lhs_stripped_norm == rhs_stripped_norm {
        return Some(format!("{lhs_stripped_norm} {op} {rhs_stripped_norm}"));
    }
    None
}

/// Bottom-up visitor that removes every transparent `Expr::Paren` and
/// `Expr::Group` wrapper from an expression tree (Codex High R5 P2-8).
/// Children are stripped first, then the current node is unwrapped, so
/// parentheses nested inside arrays, tuples, calls, unary/binary operands
/// and field/index expressions all disappear.
struct StripParens;

impl VisitMut for StripParens {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        visit_mut::visit_expr_mut(self, expr);
        match expr {
            Expr::Paren(paren) => *expr = (*paren.expr).clone(),
            Expr::Group(group) => *expr = (*group.expr).clone(),
            _ => {}
        }
    }
}

/// Match a wildcard binding `_` through type ascriptions and parentheses /
/// references, e.g. `let _: Result<(), Error> = verify();`.
fn pat_is_wild(pat: &Pat) -> bool {
    match pat {
        Pat::Wild(_) => true,
        Pat::Type(typed) => pat_is_wild(&typed.pat),
        Pat::Paren(paren) => pat_is_wild(&paren.pat),
        Pat::Reference(reference) => pat_is_wild(&reference.pat),
        _ => false,
    }
}

/// Strict syntactic determinism / reflexivity gate for tautological assertion
/// operands (Codex High R3 P2-8).
///
/// Accepted shapes are literal values that cannot invoke overloaded operators
/// or evaluate to a non-reflexive value: every [`Lit`] except float literals
/// (`1.0` may be `NaN`), negation of an integer literal (`-1`), boolean `!`
/// of a bool literal (`!true`), and transparent compositions — parentheses,
/// references, tuples and arrays whose elements recursively satisfy the same
/// predicate.
///
/// Variables (`x`), unary ops on non-literals (`-x`), binary expressions
/// (`a + b`), field accesses (`s.x`), calls (`foo()`), indexing and float
/// literals are NOT provably deterministic/reflexive and therefore never
/// qualify as tautological.
fn is_deterministic_literal_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Lit(ExprLit { lit, .. }) => !matches!(lit, Lit::Float(_)),
        Expr::Unary(unary) => match unary.op {
            // Codex High R6 P2-8: peel transparent wrappers around the inner
            // literal so `-(1)` / `!((true))` classify exactly like `-1` /
            // `!true` (the binary-assert path strips wrappers first, but the
            // predicate stays correct for any direct caller).
            UnOp::Neg(_) => matches!(
                peel_outer_wrappers(unary.expr.as_ref()),
                Expr::Lit(ExprLit {
                    lit: Lit::Int(_),
                    ..
                })
            ),
            UnOp::Not(_) => matches!(
                peel_outer_wrappers(unary.expr.as_ref()),
                Expr::Lit(ExprLit {
                    lit: Lit::Bool(_),
                    ..
                })
            ),
            _ => false,
        },
        Expr::Paren(paren) => is_deterministic_literal_expr(&paren.expr),
        // R4 P2-7: macro group wrappers are transparent too.
        Expr::Group(group) => is_deterministic_literal_expr(&group.expr),
        Expr::Reference(reference) => is_deterministic_literal_expr(&reference.expr),
        Expr::Tuple(tuple) => tuple.elems.iter().all(is_deterministic_literal_expr),
        Expr::Array(array) => array.elems.iter().all(is_deterministic_literal_expr),
        _ => false,
    }
}

/// True when `expr` is a direct invocation of one of the check macro families
/// that [`BodyInspector::visit_macro`] credits as a meaningful test check
/// (Codex High R14 P2-5). The caller is expected to peel transparent
/// paren/group wrappers first. The set mirrors the counting arms of
/// `visit_macro`: the core assertion/debug families, the equality/inequality
/// and matches variants, the panic-family terminators, and any custom
/// `assert_*` macro.
fn is_counted_check_macro(expr: &Expr) -> bool {
    let Expr::Macro(expr_macro) = expr else {
        return false;
    };
    let Some(name) = expr_macro
        .mac
        .path
        .segments
        .last()
        .map(|segment| normalized_ident(&segment.ident))
    else {
        return false;
    };
    matches!(
        name.as_str(),
        "assert"
            | "debug_assert"
            | "assert_eq"
            | "assert_ne"
            | "debug_assert_eq"
            | "debug_assert_ne"
            | "assert_matches"
            | "panic"
            | "unreachable"
            | "todo"
    ) || name.starts_with("assert_")
}

#[cfg(test)]
mod r9_p2_4_lexical_capture_tests {
    use super::*;

    /// Count only tautological-assertion diagnostics. Every R9 shape also
    /// yields a `NoAssertions` diagnostic because the sole walked assertion is
    /// the tautological `assert!(true)` (which does not increment
    /// `meaningful_checks`); the R8 defect was that the creation-site closure
    /// was never resolved and the non-tautological shadow body was walked
    /// instead, producing ZERO tautology diagnostics.
    fn tautological_count(src: &str) -> usize {
        audit_rust_tests("crates/spawn-check/tests/r9_p2_4_shapes.rs", src)
            .into_iter()
            .filter(|d| d.kind == CheckKind::TautologicalAssertion)
            .count()
    }

    /// Count `NoAssertions` diagnostics. The R10 P2-4 defect was that an
    /// inline immediately-invoked closure's parameter name was not stripped
    /// from the live capture maps, so a same-named OUTER closure containing
    /// an assertion was wrongly credited as a live check even though the
    /// parameter is bound to a no-op argument.
    fn no_assertions_count(src: &str) -> usize {
        audit_rust_tests("crates/spawn-check/tests/r10_p2_4_shapes.rs", src)
            .into_iter()
            .filter(|d| d.kind == CheckKind::NoAssertions)
            .count()
    }

    /// Shape 1 — Codex R8 exact repro: `fut` is produced by `f()` and only
    /// awaited AFTER the later shadowing `let h`. The future must inherit
    /// `f`'s creation-site environment, where `h` is the first closure
    /// (`|| assert!(true)`).
    #[test]
    fn r9_p2_4_shape1_future_before_later_h_shadow() {
        let src = r"#[test]
fn r9_p2_4_shape1() {
    let h = || assert!(true);
    let f = async || h();
    let fut = f();
    let h = || assert_eq!(compute(), 1);
    fut.await;
}
";
        assert_eq!(tautological_count(src), 1, "source:\n{src}");
    }

    /// Shape 2: the async closure `f` is called and awaited directly after
    /// the `h` shadow; the awaited call must swap in `f`'s captured map.
    #[test]
    fn r9_p2_4_shape2_awaited_async_closure_after_h_shadow() {
        let src = r"#[test]
fn r9_p2_4_shape2() {
    let h = || assert!(true);
    let f = async || h();
    let h = || assert_eq!(compute(), 1);
    f().await;
}
";
        assert_eq!(tautological_count(src), 1, "source:\n{src}");
    }

    /// Shape 3: a direct `async { h() }` block captures the first `h` at its
    /// creation site; awaiting `fut` after the shadow must walk that block
    /// under the captured map.
    #[test]
    fn r9_p2_4_shape3_async_block_before_h_shadow() {
        let src = r"#[test]
fn r9_p2_4_shape3() {
    let h = || assert!(true);
    let fut = async { h() };
    let h = || assert_eq!(compute(), 1);
    fut.await;
}
";
        assert_eq!(tautological_count(src), 1, "source:\n{src}");
    }

    /// Shape 4: a plain synchronous closure `f` calling `h`; the direct
    /// `f()` call after the shadow must run `f`'s captured environment.
    #[test]
    fn r9_p2_4_shape4_sync_closure_call_after_h_shadow() {
        let src = r"#[test]
fn r9_p2_4_shape4() {
    let h = || assert!(true);
    let f = || h();
    let h = || assert_eq!(compute(), 1);
    f();
}
";
        assert_eq!(tautological_count(src), 1, "source:\n{src}");
    }

    /// Differential control: when the CREATION-site `h` is the
    /// non-tautological `assert_eq!(compute(), 1)` and the later shadow `h`
    /// is the tautological `assert!(true)`, the audit must follow lexical
    /// capture to the first binding and report ZERO tautologies — it must not
    /// "upgrade" to whichever shadow happens to contain a tautology.
    #[test]
    fn r9_p2_4_reversed_shadow_follows_creation_site_not_tautology() {
        let src = r"#[test]
fn r9_p2_4_reversed() {
    let h = || assert_eq!(compute(), 1);
    let f = async || h();
    let fut = f();
    let h = || assert!(true);
    fut.await;
}
";
        assert_eq!(tautological_count(src), 0, "source:\n{src}");
    }

    /// Shadowing at a LIVE call site still resolves the current binding: the
    /// capture snapshots freeze each closure's free names, but a direct call
    /// of the newest `h` walks the newest closure body.
    #[test]
    fn r9_p2_4_live_call_after_shadow_uses_current_binding() {
        let src = r"#[test]
fn r9_p2_4_live_shadow() {
    let h = || assert!(true);
    let h = || assert_eq!(1, 1);
    h();
}
";
        assert_eq!(tautological_count(src), 1, "source:\n{src}");
    }

    /// `closure_param_names` looks through nested tuple / ident patterns so
    /// the captured-env swap can strip callee parameters.
    #[test]
    fn r9_p2_4_closure_param_names_nested_patterns() {
        let closure: ExprClosure =
            syn::parse_str("|a, (b, c), ref d| a + b + c + d").expect("closure parses");
        assert_eq!(
            closure_param_names(&closure),
            vec![
                "a".to_string(),
                "b".to_string(),
                "c".to_string(),
                "d".to_string()
            ]
        );
    }

    /// Codex High R10 P2-4 (sync inline shadow, verbatim shape): the outer
    /// `h` closure contains a real (non-tautological) assertion, but the
    /// immediately-invoked inline closure binds its OWN parameter `h: fn()`
    /// to the no-op argument `|| {}`; the body's `h()` therefore calls the
    /// parameter, never the outer assertion closure. The old inline-closure
    /// arm walked the body with the live maps and did not strip the
    /// parameter name, so it credited the outer `h` and suppressed
    /// `NoAssertions`. The fix snapshots the call-site environment and swaps
    /// in maps with the inline closure's parameter names removed.
    #[test]
    fn r10_p2_4_sync_inline_param_shadow_credits_no_outer_assertion() {
        let src = r"#[test]
fn r10_p2_4_sync_shadow() {
    let h = || assert!(std::hint::black_box(true));
    (|h: fn()| h())(|| {});
}
";
        assert_eq!(
            no_assertions_count(src),
            1,
            "the parameter-shadowed inline call performs no live assertion: {src}"
        );
    }

    /// Async inline shape: the async closure's parameter `h` shadows any
    /// outer name and the produced future is awaited. This path was already
    /// handled by `produced_future_from_call` stripping parameter names via
    /// `CapturedEnv::without_param_names`; this test locks that behavior.
    #[test]
    fn r10_p2_4_async_inline_param_shadow_emits_no_assertions() {
        let src = r"#[test]
fn r10_p2_4_async_shadow() {
    let fut = (async |h: fn()| h())(|| {});
    fut.await;
}
";
        assert_eq!(
            no_assertions_count(src),
            1,
            "the awaited async inline closure only calls its no-op parameter: {src}"
        );
    }

    /// Stronger async variant with an outer assertion-bearing `h`: even when
    /// the live maps contain the outer closure, the async produced-future
    /// environment must strip the async closure's `h` parameter so the outer
    /// assertion is not credited.
    #[test]
    fn r10_p2_4_async_inline_param_shadow_with_outer_h() {
        let src = r"#[test]
fn r10_p2_4_async_shadow_outer() {
    let h = || assert!(std::hint::black_box(true));
    let fut = (async |h: fn()| h())(|| {});
    fut.await;
}
";
        assert_eq!(
            no_assertions_count(src),
            1,
            "the async parameter must shadow the outer assertion closure: {src}"
        );
    }

    /// Control: the inline closure's parameter is named `other`; its body
    /// calls BOTH `other()` (the no-op argument) and `h()` (the outer
    /// assertion closure, which is NOT shadowed). The outer assert is a real
    /// check, so no `NoAssertions` diagnostic may be emitted — the fix must
    /// strip only the callee's own parameter names.
    #[test]
    fn r10_p2_4_control_unrelated_param_still_calls_outer_h() {
        let src = r"#[test]
fn r10_p2_4_control() {
    let h = || assert!(std::hint::black_box(true));
    (|other: fn()| {
        other();
        h();
    })(|| {});
}
";
        assert_eq!(
            no_assertions_count(src),
            0,
            "the outer h() call is a live assertion not shadowed by `other`: {src}"
        );
    }

    /// Codex High R11 Finding 6 (verbatim Codex repro): a tuple-struct
    /// pattern parameter `Arg(h)` must bind `h` through the recursive pattern
    /// collector, so the inline closure's parameter shadows the outer
    /// assertion closure. The body `h()` invokes the no-op `Arg(|| {})`
    /// argument; the outer `h` assertion must not be credited and the test
    /// emits exactly one `NoAssertions` diagnostic.
    #[test]
    fn r11_f6_tuple_struct_pattern_param_shadows_outer_h() {
        let src = r"#[test]
fn r11_f6_tuple_struct() {
    struct Arg(fn());
    let h = || assert!(std::hint::black_box(true));
    (|Arg(h)| h())(Arg(|| {}));
}
";
        assert_eq!(
            no_assertions_count(src),
            1,
            "TupleStruct pattern `Arg(h)` must collect h as a param name: {src}"
        );
    }

    /// Struct-field pattern `Pair { f: h }` binds the inner ident `h`.
    #[test]
    fn r11_f6_struct_field_pattern_param_shadows_outer_h() {
        let src = r"#[test]
fn r11_f6_struct_pat() {
    struct Pair { f: fn() }
    let h = || assert!(std::hint::black_box(true));
    (|Pair { f: h }| h())(Pair { f: || {} });
}
";
        assert_eq!(
            no_assertions_count(src),
            1,
            "Struct field pattern `Pair {{ f: h }}` must bind h: {src}"
        );
    }

    /// Slice pattern `[h]` binds the element ident `h`.
    #[test]
    fn r11_f6_slice_pattern_param_shadows_outer_h() {
        let src = r"#[test]
fn r11_f6_slice_pat() {
    let h = || assert!(std::hint::black_box(true));
    (|[h]| h())([|| {}]);
}
";
        assert_eq!(
            no_assertions_count(src),
            1,
            "Slice pattern `[h]` must bind h: {src}"
        );
    }

    /// Or-pattern `(h | h)` binds `h` in every alternative.
    #[test]
    fn r11_f6_or_pattern_param_shadows_outer_h() {
        let src = r"#[test]
fn r11_f6_or_pat() {
    let h = || assert!(std::hint::black_box(true));
    (|(h | h)| h())(|| {});
}
";
        assert_eq!(
            no_assertions_count(src),
            1,
            "Or pattern `(h | h)` must bind h across cases: {src}"
        );
    }

    /// `@` subpattern `x @ Arg(h)` binds both the outer `x` and the nested
    /// tuple-struct ident `h`.
    #[test]
    fn r11_f6_at_subpattern_recurses_into_inner_pattern() {
        let src = r"#[test]
fn r11_f6_at_pat() {
    struct Arg(fn());
    let h = || assert!(std::hint::black_box(true));
    (|x @ Arg(h)| h())(Arg(|| {}));
}
";
        assert_eq!(
            no_assertions_count(src),
            1,
            "`x @ Arg(h)` must recurse through the @ subpattern and bind h: {src}"
        );
    }

    /// Control: the tuple-struct parameter binds an UNRELATED name `other`;
    /// the body calls both the no-op `other()` argument and the outer `h()`
    /// assertion closure, which is not stripped. The black_box assertion is
    /// a real live check, so no `NoAssertions` diagnostic is emitted.
    #[test]
    fn r11_f6_tuple_struct_unrelated_param_control_keeps_outer_assertion() {
        let src = r"#[test]
fn r11_f6_control() {
    struct Arg(fn());
    let h = || assert!(std::hint::black_box(true));
    (|Arg(other)| {
        other();
        h();
    })(Arg(|| {}));
}
";
        assert_eq!(
            no_assertions_count(src),
            0,
            "unrelated TupleStruct param `other` must not strip outer h: {src}"
        );
    }

    /// Direct unit coverage of the recursive `pat_bound_idents` arms and the
    /// resulting `closure_param_names` vectors.
    #[test]
    fn r11_f6_pat_bound_idents_direct_arms() {
        let cases: &[(&str, Vec<&str>)] = &[
            ("|Arg(h)| h()", vec!["h"]),
            ("|Pair { f: h }| h()", vec!["h"]),
            ("|[h]| h()", vec!["h"]),
            ("|x @ Arg(h)| x", vec!["x", "h"]),
            ("|(a, (b, c))| a", vec!["a", "b", "c"]),
            ("|&d| d", vec!["d"]),
        ];
        for (pat_src, expected) in cases {
            let closure: ExprClosure = syn::parse_str(pat_src).expect("closure parses");
            let names = closure_param_names(&closure);
            let expected_owned: Vec<String> = expected.iter().map(|s| (*s).to_string()).collect();
            assert_eq!(&names, &expected_owned, "pattern {pat_src}");
        }
        let or_closure: ExprClosure =
            syn::parse_str("|(h | h)| h()").expect("or-pattern closure parses");
        let or_names = closure_param_names(&or_closure);
        assert_eq!(
            or_names.iter().filter(|n| n.as_str() == "h").count(),
            2,
            "every Or case contributes its bound ident: {or_names:?}"
        );
    }
}

/// Codex High R14 P2-5: wildcard `let _ = ...` initializers must still credit
/// genuine checks performed by the discarded expression (terminal
/// `unwrap`/`expect`, `?` propagation) while bare suspicious calls remain
/// `SwallowedResult` and direct assertion macros keep their tautology audit.
#[cfg(test)]
mod r14_p2_5_wild_let_tests {
    use super::*;

    const PATH: &str = "crates/spawn-check/tests/r14_p2_5_wild_let.rs";

    fn audit(src: &str) -> Vec<Diagnostic> {
        audit_rust_tests(PATH, src)
    }

    fn kind_count(diags: &[Diagnostic], kind: CheckKind) -> usize {
        diags.iter().filter(|d| d.kind == kind).count()
    }

    /// Shape 1 — the Codex repro: a parse followed by terminal `unwrap`
    /// discarded through `let _ =`. The `.unwrap()` is a real check and must
    /// credit `meaningful_checks`, so the test emits NO diagnostic.
    #[test]
    fn r14_p2_5_wild_let_parse_unwrap_is_checked() {
        let src = r#"#[test]
fn r14_p2_5_parse_unwrap() {
    let _ = "1".parse::<u32>().unwrap();
}
"#;
        let diags = audit(src);
        assert!(
            diags.is_empty(),
            "terminal unwrap under `let _ =` must count as a check: {diags:?}"
        );
    }

    /// Shape 2 — terminal `.expect("valid")` is likewise a credited check.
    #[test]
    fn r14_p2_5_wild_let_parse_expect_is_checked() {
        let src = r#"#[test]
fn r14_p2_5_parse_expect() {
    let _ = "valid".parse::<u32>().expect("valid");
}
"#;
        let diags = audit(src);
        assert!(
            diags.is_empty(),
            "terminal expect under `let _ =` must count as a check: {diags:?}"
        );
    }

    /// Shape 3 — `?` propagation in a `Result`-returning test is a credited
    /// check via `visit_expr_try`, even when the parsed value is discarded.
    #[test]
    fn r14_p2_5_wild_let_try_question_is_checked() {
        let src = r#"#[test]
fn r14_p2_5_try_question() -> Result<(), Box<dyn std::error::Error>> {
    let _ = "1".parse::<u32>()?;
    Ok(())
}
"#;
        let diags = audit(src);
        assert!(
            diags.is_empty(),
            "`?` under `let _ =` in a Result test must count as a check: {diags:?}"
        );
    }

    /// Shape 4 — a bare `parse::<u32>()` with no terminal check is still a
    /// discarded suspicious result and must emit exactly one
    /// `SwallowedResult` (never `NoAssertions`).
    #[test]
    fn r14_p2_5_wild_let_bare_parse_still_swallowed() {
        let src = r#"#[test]
fn r14_p2_5_bare_parse() {
    let _ = "1".parse::<u32>();
}
"#;
        let diags = audit(src);
        assert_eq!(
            kind_count(&diags, CheckKind::SwallowedResult),
            1,
            "bare parse under `let _ =` must be SwallowedResult: {diags:?}"
        );
        assert_eq!(
            kind_count(&diags, CheckKind::NoAssertions),
            0,
            "the swallowed diagnostic supersedes NoAssertions: {diags:?}"
        );
        let swallowed = diags
            .iter()
            .find(|d| d.kind == CheckKind::SwallowedResult)
            .expect("one swallowed diagnostic");
        assert!(
            swallowed.message.contains(".parse()"),
            "detail should name the parse method: {}",
            swallowed.message
        );
    }

    /// Shape 5 — an arbitrary `verify_something()` call discarded via
    /// `let _ =` remains a `SwallowedResult`.
    #[test]
    fn r14_p2_5_wild_let_verify_call_still_swallowed() {
        let src = r"#[test]
fn r14_p2_5_verify_call() {
    let _ = verify_something();
}
";
        let diags = audit(src);
        assert_eq!(
            kind_count(&diags, CheckKind::SwallowedResult),
            1,
            "verify_something under `let _ =` must be SwallowedResult: {diags:?}"
        );
        assert_eq!(
            kind_count(&diags, CheckKind::NoAssertions),
            0,
            "the swallowed diagnostic supersedes NoAssertions: {diags:?}"
        );
        let swallowed = diags
            .iter()
            .find(|d| d.kind == CheckKind::SwallowedResult)
            .expect("one swallowed diagnostic");
        assert!(
            swallowed.message.contains("verify_something"),
            "detail should name the call: {}",
            swallowed.message
        );
    }

    /// Shape 6 — `let _ = assert!(true);` is a direct counted-check macro:
    /// it must still be tautology-audited and emit exactly one
    /// `TautologicalAssertion` (the pre-R14 behavior must not regress).
    #[test]
    fn r14_p2_5_wild_let_assert_true_still_tautological() {
        let src = r"#[test]
fn r14_p2_5_wild_assert() {
    let _ = assert!(true);
}
";
        let diags = audit(src);
        assert_eq!(
            kind_count(&diags, CheckKind::TautologicalAssertion),
            1,
            "wildcard-wrapped tautological assert must still be flagged: {diags:?}"
        );
    }
}

#[cfg(test)]
mod audit47_test_attr_tests {
    use super::*;

    #[test]
    fn sc5_raw_test_and_should_panic_attrs_are_recognized() {
        let empty = audit_rust_tests("x.rs", "#[r#test]\nfn t() {}\n");
        assert!(
            empty.iter().any(|d| d.kind == CheckKind::EmptyTestBody),
            "raw #[r#test] must be audited: {empty:?}"
        );

        let panicking = audit_rust_tests(
            "x.rs",
            "#[r#test]\n#[r#should_panic]\nfn t() { let x = 1; }\n",
        );
        assert!(
            !panicking.iter().any(|d| d.kind == CheckKind::NoAssertions),
            "raw #[r#should_panic] must suppress NoAssertions: {panicking:?}"
        );
    }
}

#[cfg(test)]
mod audit86_tests_audit_tests {
    use super::*;

    #[test]
    fn p1_8_dead_cfg_assertions_are_not_counted() {
        let src = r"
#[test]
fn dead_any_stmt() {
    #[cfg(any())]
    assert!(true);
}
#[test]
fn dead_false_stmt() {
    #[cfg(false)]
    assert!(true);
}
#[test]
fn dead_not_test_stmt() {
    #[cfg(not(test))]
    assert!(true);
}
#[test]
fn dead_any_block() {
    #[cfg(any())]
    {
        assert!(true);
    }
}
#[test]
fn live_assert() {
    assert_eq!(compute(), 1);
}
";
        // Unit-test target (`src/...`), where `cfg(test)` is active.
        let diags = audit_rust_tests("crates/spawn-check/src/audit86.rs", src);
        let tautologies: Vec<_> = diags
            .iter()
            .filter(|d| d.kind == CheckKind::TautologicalAssertion)
            .collect();
        assert!(
            tautologies.is_empty(),
            "dead cfg assertions must not be classified as tautological: {tautologies:?}"
        );
        let no_assertions: Vec<_> = diags
            .iter()
            .filter(|d| d.kind == CheckKind::NoAssertions)
            .collect();
        assert_eq!(
            no_assertions.len(),
            4,
            "each dead-cfg test executes no assertions: {diags:?}"
        );
    }

    #[test]
    fn p2_2_raw_assert_macro_is_counted_and_audited() {
        let src = r"
#[test]
fn raw_tautology() {
    r#assert!(true);
}
#[test]
fn raw_eq_tautology() {
    r#assert_eq!(1, 1);
}
#[test]
fn raw_counted() {
    r#assert!(compute());
}
";
        let diags = audit_rust_tests("tests/audit86_raw.rs", src);
        let tautologies: Vec<_> = diags
            .iter()
            .filter(|d| d.kind == CheckKind::TautologicalAssertion)
            .collect();
        assert_eq!(
            tautologies.len(),
            2,
            "raw assert/assert_eq tautologies must be flagged: {diags:?}"
        );
        assert!(
            !diags
                .iter()
                .any(|d| d.kind == CheckKind::NoAssertions && d.message.contains("raw_counted")),
            "raw assertion macros count as meaningful checks: {diags:?}"
        );
    }
}

#[cfg(test)]
mod audit101_tests_audit_tests {
    use super::*;

    const UNIT_PATH: &str = "crates/spawn-check/src/audit101.rs";

    #[test]
    fn p1_8_dead_cfg_match_arms_are_not_counted() {
        let src = r"
#[test]
fn dead_arm() {
    match compute() {
        0 => {
            #[cfg(any())]
            assert!(true);
        }
        _ => {}
    }
}
#[test]
fn live_arm() {
    match compute() {
        0 => { assert_eq!(compute(), 1); }
        _ => {}
    }
}
";
        let diags = audit_rust_tests(UNIT_PATH, src);
        assert!(
            !diags
                .iter()
                .any(|d| d.kind == CheckKind::TautologicalAssertion),
            "dead cfg match arm assertion must not be tautology-audited: {diags:?}"
        );
        assert!(
            diags
                .iter()
                .any(|d| d.kind == CheckKind::NoAssertions && d.message.contains("dead_arm")),
            "dead-only arm test has no live assertions: {diags:?}"
        );
        assert!(
            !diags
                .iter()
                .any(|d| d.kind == CheckKind::NoAssertions && d.message.contains("live_arm")),
            "live arm has a real assertion: {diags:?}"
        );
    }

    #[test]
    fn p2_4_if_false_and_while_false_dead_branches_are_skipped() {
        let src = r"
#[test]
fn dead_if() {
    if false { assert!(true); }
}
#[test]
fn dead_while() {
    while false { assert!(true); }
}
#[test]
fn live_else() {
    if false { assert!(true); } else { assert_eq!(compute(), 1); }
}
";
        let diags = audit_rust_tests(UNIT_PATH, src);
        assert!(
            !diags
                .iter()
                .any(|d| d.kind == CheckKind::TautologicalAssertion),
            "dead if/while branch asserts must not be audited: {diags:?}"
        );
        for name in ["dead_if", "dead_while"] {
            assert!(
                diags
                    .iter()
                    .any(|d| d.kind == CheckKind::NoAssertions && d.message.contains(name)),
                "{name} has no live assertions: {diags:?}"
            );
        }
        assert!(
            !diags
                .iter()
                .any(|d| d.kind == CheckKind::NoAssertions && d.message.contains("live_else")),
            "live else branch assertion must count: {diags:?}"
        );
    }

    #[test]
    fn p1_6_integration_target_models_cfg_test_as_true_examples_as_false() {
        let src = r"
#[test]
fn only_cfg_test() {
    #[cfg(test)]
    assert_eq!(compute(), 1);
}
#[test]
fn cfg_test_tautology() {
    #[cfg(test)]
    assert!(true);
}
#[test]
fn not_test_tautology() {
    #[cfg(not(test))]
    assert!(true);
}
";
        // Integration tests (`tests/*.rs`) and unit tests compile under
        // `rustc --test`, which always sets `cfg(test)`.
        for path in [UNIT_PATH, "tests/audit101.rs", "tests/it.rs"] {
            let diags = audit_rust_tests(path, src);
            assert!(
                !diags.iter().any(|d| {
                    d.kind == CheckKind::NoAssertions && d.message.contains("only_cfg_test")
                }),
                "{path}: cfg(test) is active in test targets, so its assert counts: {diags:?}"
            );
            assert!(
                diags.iter().any(|d| {
                    d.kind == CheckKind::TautologicalAssertion
                        && d.message.contains("cfg_test_tautology")
                }),
                "{path}: live #[cfg(test)] assert!(true) must be tautological: {diags:?}"
            );
            assert!(
                diags.iter().any(|d| {
                    d.kind == CheckKind::NoAssertions && d.message.contains("not_test_tautology")
                }),
                "{path}: cfg(not(test)) is inactive in test targets: {diags:?}"
            );
            assert!(
                !diags.iter().any(|d| {
                    d.kind == CheckKind::TautologicalAssertion
                        && d.message.contains("not_test_tautology")
                }),
                "{path}: dead cfg(not(test)) assert must not be tautology-audited: {diags:?}"
            );
        }

        // Example/bench targets are modeled with cfg(test) off.
        for path in ["examples/audit101.rs", "benches/audit101.rs"] {
            let diags = audit_rust_tests(path, src);
            assert!(
                diags.iter().any(|d| {
                    d.kind == CheckKind::NoAssertions && d.message.contains("only_cfg_test")
                }),
                "{path}: cfg(test) is inactive in example/bench targets: {diags:?}"
            );
            assert!(
                diags.iter().any(|d| {
                    d.kind == CheckKind::TautologicalAssertion
                        && d.message.contains("not_test_tautology")
                }),
                "{path}: cfg(not(test)) is active in example/bench targets: {diags:?}"
            );
            assert!(
                !diags.iter().any(|d| {
                    d.kind == CheckKind::TautologicalAssertion
                        && d.message.contains("only_cfg_test")
                }),
                "{path}: dead cfg(test) assert must not be tautology-audited: {diags:?}"
            );
        }
    }

    #[test]
    fn p1_6_ancestor_tests_component_in_absolute_path_is_not_integration() {
        // A unit target under an absolute path that happens to contain an
        // ancestor `tests` component must still model cfg(test) as active.
        for path in [
            "/tmp/tests/workspace/crates/demo/src/lib.rs",
            "/tmp/tests/workspace/crates/demo/src/tests/helpers.rs",
        ] {
            let diags = audit_rust_tests(
                path,
                r"
#[test]
fn only_cfg_test() {
    #[cfg(test)]
    assert_eq!(compute(), 1);
}
",
            );
            assert!(
                !diags.iter().any(|d| {
                    d.kind == CheckKind::NoAssertions && d.message.contains("only_cfg_test")
                }),
                "{path}: ancestor /tmp/tests must not flip cfg(test) off: {diags:?}"
            );
        }
    }

    #[test]
    fn p2_1_raw_identifiers_normalize_in_test_auditor() {
        let src = r#"
#[test]
fn raw_unwrap() {
    let value: Option<u32> = Some(1);
    value.r#unwrap();
}
#[test]
fn raw_expect() {
    let value: Option<u32> = Some(1);
    value.r#expect("ok");
}
#[test]
fn raw_parse_swallowed() {
    let _ = "1".r#parse::<u32>();
}
"#;
        let diags = audit_rust_tests(UNIT_PATH, src);
        assert!(
            !diags.iter().any(|d| {
                d.kind == CheckKind::NoAssertions
                    && (d.message.contains("raw_unwrap") || d.message.contains("raw_expect"))
            }),
            "raw r#unwrap/r#expect must count as checks: {diags:?}"
        );
        assert!(
            diags.iter().any(|d| {
                d.kind == CheckKind::SwallowedResult && d.message.contains("raw_parse_swallowed")
            }),
            "raw r#parse discarded result must be a swallowed call: {diags:?}"
        );
    }
}
