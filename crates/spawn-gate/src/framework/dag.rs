//! Deterministic DAG scheduling, glob change matching, cache keys, and
//! pipeline aggregation.
//!
//! Execution model:
//!
//! * `topo_order` (validated in [`crate::framework::ir`]) is layered into
//!   topological waves; every dependency lives in an earlier wave.
//! * Within a wave, `concurrency: serial` stages run first in order;
//!   `concurrency: parallel` stages run on scoped threads against a shared
//!   [`crate::framework::plugin::StageExecutor`].
//! * A stage whose `when_changed` globs match none of the NUL-delimited
//!   changed paths is recorded [`StageStatus::SkippedUnchanged`] and does
//!   **not** block dependents.
//! * A stage whose dependency ended in a blocking status is recorded
//!   [`StageStatus::SkippedDependency`] and propagates the halt.
//! * Policy attempts and verdicts come from [`crate::framework::policy`];
//!   cross-stage `quorum` combinators are applied in a post-pass.
//!
//! All ordering, matching, hashing, and aggregation is deterministic.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Instant;

use serde::Serialize;

use super::ir::{GatePipelineIr, PolicyCombinatorIr, SandboxLevel, StageDefIr};
use super::plugin::{
    PluginRegistry, RoBind, ScenarioSnapshotVault, SealedRef, SealedScript, StageExecRequest,
    StageExecResult, StageExecutor, resolve_program, sha256_confined_rel, sha256_hex,
};
use super::policy::{
    PolicyReason, StageVerdict, attempt_is_host_fault, attempt_plan, attempt_succeeded,
    combine_verdicts, evaluate_stage_policies,
};
use super::trust::{
    EffectiveTrustFloor, TrustViolation, qualifying_static_audit_stages, verification_stage_ids,
};
use crate::protected::{is_build_script_or_cargo_config, is_planted_cache_dir};

/// Outcome class for the whole pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineOverall {
    /// Every stage passed or was neutrally skipped.
    Passed,
    /// At least one stage was rejected / red / metric-regressed or a
    /// dependency halt propagated.
    Rejected,
    /// The kernel could not judge at least one stage (host/evidence fault).
    CannotJudge,
}

impl PipelineOverall {
    /// Stable wire code.
    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Rejected => "rejected",
            Self::CannotJudge => "cannot_judge",
        }
    }
}

/// Per-stage status in the run summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StageStatus {
    /// Policy accepted the stage.
    Accepted,
    /// A flaky attempt recovered.
    Flaked,
    /// Hard policy/trust rejection.
    Rejected,
    /// Red-before-green violation.
    MainRed,
    /// Metric guard regression.
    MetricRegression,
    /// Executor/host/evidence failure.
    CannotJudge,
    /// No `when_changed` glob matched; stage intentionally not run.
    SkippedUnchanged,
    /// An upstream stage blocked; this stage was not run.
    SkippedDependency,
}

impl StageStatus {
    /// Map a policy verdict to the persisted stage status.
    #[must_use]
    pub fn from_verdict(verdict: StageVerdict) -> Self {
        match verdict {
            StageVerdict::Accepted => Self::Accepted,
            StageVerdict::Flaked => Self::Flaked,
            StageVerdict::Rejected => Self::Rejected,
            StageVerdict::MainRed => Self::MainRed,
            StageVerdict::MetricRegression => Self::MetricRegression,
            StageVerdict::CannotJudge => Self::CannotJudge,
        }
    }

    /// Stable wire code.
    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Flaked => "flaked",
            Self::Rejected => "rejected",
            Self::MainRed => "main_red",
            Self::MetricRegression => "metric_regression",
            Self::CannotJudge => "cannot_judge",
            Self::SkippedUnchanged => "skipped_unchanged",
            Self::SkippedDependency => "skipped_dependency",
        }
    }

    /// Whether this status halts downstream propagation.
    #[must_use]
    pub fn blocks_downstream(self) -> bool {
        matches!(
            self,
            Self::Rejected
                | Self::MainRed
                | Self::MetricRegression
                | Self::CannotJudge
                | Self::SkippedDependency
        )
    }

    /// Whether the stage actually executed and passed (used by quorum).
    #[must_use]
    pub fn actually_passed(self) -> bool {
        matches!(self, Self::Accepted | Self::Flaked)
    }
}

/// One recorded process attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AttemptRecord {
    /// 1-based attempt number.
    pub attempt: u32,
    /// Process exit code.
    pub exit_code: i32,
    /// Whether the timeout killed the attempt.
    pub timed_out: bool,
    /// Attempt wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Whether the executor itself hit a host/wrapper/pipe fault so the guest
    /// never ran cleanly or its capture was compromised (wrapper launch
    /// failure, pipe read/panic, sealed-ref tamper, sandbox bind failure).
    pub host_fault: bool,
    /// Whether the attempt actually launched a guest process. Kernel builtins
    /// and HTTP-judge placeholders never launch a guest and set this `false`.
    #[serde(default)]
    pub guest_launched: bool,
}

impl AttemptRecord {
    /// Whether this attempt reached a real guest execution with complete
    /// evidence: a guest process was launched, it was not an executor host
    /// fault, and it was not killed by the timeout. The `forbid_empty_tests`
    /// floor counts only these attempts as genuine test verification; a
    /// pre-guest wrapper/launch failure or an in-process builtin must never
    /// satisfy the "tests ran" contract.
    #[must_use]
    pub fn executed_guest(&self) -> bool {
        self.guest_launched && !self.host_fault && !self.timed_out
    }
}

/// A metric observation attached to a stage in the summary.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StageMetric {
    /// Stage id.
    pub stage: String,
    /// Metric name.
    pub metric: String,
    /// Observed value.
    pub value: f64,
    /// Evidence source (`metric_line` or `json`).
    pub source: String,
}

/// Full record for one stage.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StageRecord {
    /// Stage id.
    pub id: String,
    /// Stage kind wire name.
    pub kind: String,
    /// Final status.
    pub status: StageStatus,
    /// Verdict code (mirrors status for consumers).
    pub verdict: Option<String>,
    /// Primary human-readable reason.
    pub reason: Option<String>,
    /// All per-combinator reasons.
    pub reasons: Vec<PolicyReason>,
    /// Attempt records in order.
    pub attempts: Vec<AttemptRecord>,
    /// Exit code of the final attempt.
    pub exit_code: Option<i32>,
    /// Summed attempt duration in milliseconds.
    pub duration_ms: u64,
    /// Deterministic SHA-256 cache key.
    pub cache_key: String,
    /// Changed paths that matched this stage's globs.
    pub matched_changed: Vec<String>,
    /// Bounded stdout preview of the representative attempt.
    pub stdout_preview: String,
    /// Bounded stderr preview of the representative attempt.
    pub stderr_preview: String,
    /// Whether any attempt timed out.
    pub timed_out: bool,
    /// Metrics extracted from this stage's output.
    pub metrics: Vec<StageMetric>,
    /// True when this record is a trust-floor rejection (sandbox/timeout
    /// boundary). Such a member can NEVER be excused by a quorum settlement,
    /// even when an accepted quorum owner lists it.
    pub trust_floor_violation: bool,
}

/// Aggregate stage counts by status.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct StageCounts {
    /// Total stages.
    pub total: usize,
    /// Accepted count.
    pub accepted: usize,
    /// Flaked count.
    pub flaked: usize,
    /// Rejected count.
    pub rejected: usize,
    /// Main-red count.
    pub main_red: usize,
    /// Metric-regression count.
    pub metric_regression: usize,
    /// Cannot-judge count.
    pub cannot_judge: usize,
    /// Skipped-unchanged count.
    pub skipped_unchanged: usize,
    /// Skipped-dependency count.
    pub skipped_dependency: usize,
}

impl StageCounts {
    fn add(&mut self, status: StageStatus) {
        self.total += 1;
        match status {
            StageStatus::Accepted => self.accepted += 1,
            StageStatus::Flaked => self.flaked += 1,
            StageStatus::Rejected => self.rejected += 1,
            StageStatus::MainRed => self.main_red += 1,
            StageStatus::MetricRegression => self.metric_regression += 1,
            StageStatus::CannotJudge => self.cannot_judge += 1,
            StageStatus::SkippedUnchanged => self.skipped_unchanged += 1,
            StageStatus::SkippedDependency => self.skipped_dependency += 1,
        }
    }
}

/// The complete deterministic pipeline run outcome (v1 summary JSON).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PipelineRunOutcome {
    /// Schema version.
    pub schema_version: u64,
    /// Summary kind discriminator.
    pub kind: &'static str,
    /// Pipeline name.
    pub name: String,
    /// Pipeline version.
    pub version: u64,
    /// Overall outcome class.
    pub overall: PipelineOverall,
    /// Status counts.
    pub counts: StageCounts,
    /// Stage records in `topo_order`.
    pub stages: Vec<StageRecord>,
    /// All extracted metrics with their stage.
    pub metrics: Vec<StageMetric>,
    /// Canonical topological order.
    pub topo_order: Vec<String>,
    /// Floor execution-enforcement findings (e.g. `empty_tests_forbidden`);
    /// non-empty forces the overall outcome to `rejected` unless a
    /// cannot-judge host fault already dominates.
    pub floor_enforcement: Vec<String>,
    /// Total scheduler wall-clock duration in milliseconds.
    pub duration_ms: u64,
}

/// One stage entry in the plan output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PlanStage {
    /// Stage id.
    pub id: String,
    /// Stage kind.
    pub kind: String,
    /// Required sandbox.
    pub sandbox: String,
    /// Timeout seconds.
    pub timeout_s: u64,
    /// Concurrency preference.
    pub concurrency: String,
    /// Dependency ids.
    pub depends_on: Vec<String>,
    /// Changed-path globs.
    pub when_changed: Vec<String>,
    /// Whether the stage would run given the supplied changed paths.
    pub would_run: bool,
    /// Matched changed paths.
    pub matched_changed: Vec<String>,
    /// Human-readable action fingerprint.
    pub action: String,
    /// Policy combinator wire kinds.
    pub policy_kinds: Vec<String>,
}

/// One plugin entry in the plan output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PlanPlugin {
    /// Plugin name.
    pub name: String,
    /// Plugin kind.
    pub kind: String,
    /// Entrypoint or endpoint.
    pub entrypoint: String,
    /// Capabilities.
    pub capabilities: Vec<String>,
    /// Pinned sha256.
    pub sha256: Option<String>,
}

/// The deterministic `pipeline-plan` output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PipelinePlan {
    /// Schema version.
    pub schema_version: u64,
    /// Plan kind discriminator.
    pub kind: &'static str,
    /// Pipeline name.
    pub name: String,
    /// Pipeline version.
    pub version: u64,
    /// Merged effective trust floor.
    pub trust_floor: EffectiveTrustFloor,
    /// Topological order.
    pub topo_order: Vec<String>,
    /// Topological waves (each wave is independent).
    pub waves: Vec<Vec<String>>,
    /// Planned stages in topo order.
    pub stages: Vec<PlanStage>,
    /// Declared plugins.
    pub plugins: Vec<PlanPlugin>,
}

// ---------------------------------------------------------------------------
// Glob matching
// ---------------------------------------------------------------------------

/// Deterministic glob matcher over `/`-separated paths.
///
/// Supported metacharacters: `*` matches any run of characters except `/`;
/// `?` matches exactly one character except `/`; `**` as a full path segment
/// matches zero or more path segments. A pattern without metacharacters is
/// matched exactly or as a directory prefix.
#[must_use]
pub fn glob_match(pattern: &str, path: &str) -> bool {
    if !pattern.chars().any(|c| matches!(c, '*' | '?')) {
        return pattern == path
            || path.starts_with(&format!("{pattern}/"))
            || (pattern.ends_with('/') && path.starts_with(pattern));
    }
    let pattern_parts: Vec<&str> = pattern.split('/').collect();
    let path_parts: Vec<&str> = path.split('/').collect();
    match_segments(&pattern_parts, &path_parts)
}

/// Rolling-row DP over pattern segments and path segments: O(pattern x text)
/// time and O(text) auxiliary memory (no `(p+1) x (t+1)` matrix allocation).
/// Consecutive `**` segments are collapsed on the fly.
pub(crate) fn match_segments(pat: &[&str], text: &[&str]) -> bool {
    let t = text.len();
    let mut prev = vec![false; t + 1];
    let mut cur = vec![false; t + 1];
    prev[0] = true;
    let mut prev_was_double_star = false;
    for &pattern_segment in pat {
        if pattern_segment == "**" {
            if prev_was_double_star {
                continue;
            }
            prev_was_double_star = true;
            cur.fill(false);
            cur[0] = prev[0];
            for j in 1..=t {
                // `**` matches zero segments (`prev[j]`) or consumes one
                // more path segment (`cur[j - 1]`).
                cur[j] = prev[j] || cur[j - 1];
            }
        } else {
            prev_was_double_star = false;
            cur.fill(false);
            for j in 1..=t {
                cur[j] = prev[j - 1] && segment_glob(pattern_segment, text[j - 1]);
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[t]
}

/// Glob match within a single path segment (`*`/`?`, no `/`) using the
/// two-pointer wildcard algorithm directly on UTF-8 byte offsets: O(1)
/// auxiliary memory, zero heap allocations, and Unicode-scalar-accurate `?`.
pub(crate) fn segment_glob(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_match = 0usize;
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            star_match = ti;
            pi += 1;
        } else if pi < p.len() && p[pi] == b'?' {
            let ch_len = text[ti..].chars().next().map_or(1, char::len_utf8);
            pi += 1;
            ti += ch_len;
        } else if pi < p.len()
            && let Some(pc) = pattern[pi..].chars().next()
            && let Some(tc) = text[ti..].chars().next()
            && pc == tc
        {
            let len = pc.len_utf8();
            pi += len;
            ti += len;
        } else if let Some(sp) = star_pi {
            let ch_len = text[star_match..].chars().next().map_or(1, char::len_utf8);
            star_match += ch_len;
            ti = star_match;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

// ---------------------------------------------------------------------------
// Direct protected-path matching (monotonic, negation-free)
// ---------------------------------------------------------------------------

/// Normalize a repo-relative path/rule into path components, dropping empty
/// and `.` components. Returns `None` for NUL/control bytes or a `..`
/// traversal component (callers fail closed).
pub(crate) fn normalize_rel_components(value: &str) -> Option<Vec<&str>> {
    if value.is_empty()
        || value.starts_with('/')
        || value.contains('\0')
        || value.chars().any(|c| (c as u32) < 0x20 || c == '\u{7f}')
    {
        return None;
    }
    let mut components = Vec::new();
    for component in value.split('/') {
        // Internal empty segments (doubled slashes) and `.` are collapsed to
        // canonical component form; a leading slash is rejected above rather
        // than silently dropped.
        if component.is_empty() || component == "." {
            continue;
        }
        if component == ".." {
            return None;
        }
        components.push(component);
    }
    Some(components)
}

/// Match one rule (protected rule or stage `when_changed` glob) against a
/// candidate changed path using canonical normalized components.
///
/// Both sides are normalized once into component form (`a/b/c`; empty and
/// `.` segments dropped; NUL/control bytes, leading `/`, and `..`
/// traversal reject the match as unsafe). Glob rules (containing `*`/`?`
/// segments) use the deterministic segment DP; plain rules use
/// component-boundary prefix semantics so `crates/spawn-gate` covers
/// `crates/spawn-gate/src/lib.rs` but NOT `crates/spawn-gate-evil/x`.
/// Matching never sees raw unnormalized strings, so spellings like
/// `./crates//spawn-gate/x` or `crates/./spawn-gate/x` cannot bypass a
/// component rule.
#[must_use]
pub fn rule_matches_path(rule: &str, path: &str) -> bool {
    let (Some(rule_components), Some(path_components)) = (
        normalize_rel_components(rule),
        normalize_rel_components(path),
    ) else {
        return false;
    };
    let rule_has_glob = rule_components
        .iter()
        .any(|component| component.contains('*') || component.contains('?'));
    if rule_has_glob {
        match_segments(&rule_components, &path_components)
    } else {
        path_components.len() >= rule_components.len()
            && rule_components
                .iter()
                .zip(path_components.iter())
                .all(|(rule_part, path_part)| rule_part == path_part)
    }
}

/// Match one effective protected rule against a candidate changed path.
///
/// This is the protected-rule-specific entry point over
/// [`rule_matches_path`]; the merged floor contains no `!` negations
/// (rejected at both trust layers), so every rule can only restrict.
#[must_use]
pub fn protected_rule_matches(rule: &str, path: &str) -> bool {
    rule_matches_path(rule, path)
}

/// A static-audit violation with the same wire shape as the legacy checker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AuditViolation {
    pub(crate) reason: String,
    pub(crate) paths: Vec<String>,
}

/// Run the kernel `static_audit` builtin directly against the effective
/// monotonic protected rules (never reparsed through the negation-aware
/// `ProtectedRules` parser) plus the build-time/cache-dir guards.
///
/// Every candidate changed path is normalized into canonical component form
/// exactly once; all rule/glob/guard matching runs against that form.
///
/// # Errors
///
/// Returns an error when a candidate changed path is unsafe (traversal,
/// absolute-root, or control bytes); the builtin turns that into a
/// fail-closed exit-1 result.
pub(crate) fn audit_changed_paths(
    rules: &[String],
    changed: &[String],
) -> Result<Option<AuditViolation>, String> {
    // Normalize each candidate ONCE; unsafe candidates fail closed.
    let mut normalized: Vec<(String, String)> = Vec::with_capacity(changed.len());
    for path in changed {
        let Some(components) = normalize_rel_components(path) else {
            return Err(format!(
                "static_audit: unsafe changed path `{path}` (traversal, absolute root, \
                 NUL, or control bytes)"
            ));
        };
        normalized.push((path.clone(), components.join("/")));
    }
    let touched: Vec<String> = normalized
        .iter()
        .filter(|(_raw, norm)| rules.iter().any(|rule| rule_matches_path(rule, norm)))
        .map(|(raw, _norm)| raw.clone())
        .collect();
    if !touched.is_empty() {
        return Ok(Some(AuditViolation {
            reason: "candidate touches protected paths".to_string(),
            paths: touched,
        }));
    }
    let build_time: Vec<String> = normalized
        .iter()
        .filter(|(_raw, norm)| is_build_script_or_cargo_config(norm))
        .map(|(raw, _norm)| raw.clone())
        .collect();
    if !build_time.is_empty() {
        return Ok(Some(AuditViolation {
            reason: "candidate adds build-time code (build.rs or .cargo/)".to_string(),
            paths: build_time,
        }));
    }
    let planted: Vec<String> = normalized
        .iter()
        .filter(|(_raw, norm)| is_planted_cache_dir(norm))
        .map(|(raw, _norm)| raw.clone())
        .collect();
    if !planted.is_empty() {
        return Ok(Some(AuditViolation {
            reason: "candidate changes a path under node_modules/ or target/".to_string(),
            paths: planted,
        }));
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Cache-input glob expansion against the canonical workspace
// ---------------------------------------------------------------------------

/// One matched cache input file with its content SHA-256.
#[derive(Serialize)]
struct CacheMatchedFile {
    /// Workspace-relative `/`-separated path.
    path: String,
    /// Lowercase hex SHA-256 of the file bytes (or an `unreadable:` marker).
    sha256: String,
}

/// One cache-input pattern and every workspace file it expanded to.
#[derive(Serialize)]
struct CacheInputHash {
    /// The declared glob/pattern string.
    pattern: String,
    /// Deterministically sorted matched files with content hashes.
    matches: Vec<CacheMatchedFile>,
}

/// Hard bound on directory entries walked during cache glob expansion (a
/// deterministic DoS bound; pipeline workspaces are source trees).
const CACHE_WALK_MAX_ENTRIES: usize = 200_000;

fn segment_targets_dir(seg: &str, dir_name: &str) -> bool {
    seg == dir_name || (seg != "*" && seg != "**" && segment_glob(seg, dir_name))
}

/// Whether a cache-input pattern explicitly names a top-level skipped
/// directory (such as root `target`). Wildcard-only first segments (`*`/`**`)
/// do not opt into walking Cargo's root `target` directory.
fn pattern_targets_root_dir(pattern: &str, dir_name: &str) -> bool {
    let Some(first) = pattern
        .split('/')
        .find(|seg| !seg.is_empty() && *seg != ".")
    else {
        return false;
    };
    segment_targets_dir(first, dir_name)
}

/// Whether any path segment of a cache-input pattern explicitly names a
/// directory skipped at every depth (such as `.git` in `crates/a/.git/**`).
fn pattern_targets_any_segment(pattern: &str, dir_name: &str) -> bool {
    pattern
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .any(|seg| segment_targets_dir(seg, dir_name))
}

fn patterns_need_git_or_root_target(patterns: &[String]) -> (bool, bool) {
    let need_git = patterns
        .iter()
        .any(|p| pattern_targets_any_segment(p, ".git"));
    let need_root_target = patterns
        .iter()
        .any(|p| pattern_targets_root_dir(p, "target"));
    (need_git, need_root_target)
}

/// Collect regular files under `root` as sorted workspace-relative paths.
/// Symlinks (files and directories) are not followed, keeping expansion
/// strictly confined to the canonical workspace tree.
///
/// The traversal is deterministic: every `read_dir` batch is sorted by
/// file name before descent. ANY directory read/enumeration/stat error or
/// the hard entry cap produces an `Err` — callers must fail closed instead
/// of emitting a partial cache key that silently drops matching files.
/// `.git` and the repository-root `target` directory are skipped unless the
/// caller explicitly asks to include them.
fn collect_workspace_files_with_options(
    root: &Path,
    include_git: bool,
    include_root_target: bool,
) -> Result<Vec<String>, String> {
    let mut files = Vec::new();
    let mut stack: Vec<(PathBuf, Vec<String>)> = vec![(root.to_path_buf(), Vec::new())];
    let mut entries_seen = 0usize;
    while let Some((dir, rel)) = stack.pop() {
        let read_dir = std::fs::read_dir(&dir)
            .map_err(|err| format!("read workspace directory {}: {err}", dir.display()))?;
        let mut entries: Vec<std::fs::DirEntry> = read_dir
            .collect::<Result<Vec<_>, _>>()
            .map_err(|err| format!("enumerate workspace directory {}: {err}", dir.display()))?;
        // Deterministic order independent of filesystem iteration order.
        entries.sort_by_key(std::fs::DirEntry::file_name);
        // Stack is LIFO: reverse so the sorted-first entry is processed first.
        for entry in entries.into_iter().rev() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if (!include_git && name == ".git")
                || (!include_root_target && rel.is_empty() && name == "target")
            {
                continue;
            }
            entries_seen += 1;
            if entries_seen > CACHE_WALK_MAX_ENTRIES {
                return Err(format!(
                    "workspace cache walk exceeded the {CACHE_WALK_MAX_ENTRIES}-entry DoS cap"
                ));
            }
            let mut child_rel = rel.clone();
            child_rel.push(name);
            let rel_string = child_rel.join("/");
            let file_type = entry
                .file_type()
                .map_err(|err| format!("stat workspace entry `{rel_string}`: {err}"))?;
            if file_type.is_dir() {
                stack.push((entry.path(), child_rel));
            } else if file_type.is_file() {
                files.push(rel_string);
            }
            // Symlinks are skipped so a link cannot escape the workspace.
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

#[cfg(test)]
fn collect_workspace_files(root: &Path) -> Result<Vec<String>, String> {
    collect_workspace_files_with_options(root, false, false)
}

type CachedWorkspaceFileList = Result<Arc<[String]>, String>;

/// Mutable workspace file list + file digest cache state invalidated whenever
/// a stage with workspace access executes. `generation` guards against
/// stale-entry insertion when `invalidate()` races with an unlocked scan/hash.
#[derive(Default)]
struct WorkspaceFileCacheState {
    generation: u64,
    file_lists: HashMap<(bool, bool), CachedWorkspaceFileList>,
    file_hashes: HashMap<String, String>,
}

/// Shared per-pipeline cache of canonicalized workspace root, enumerated
/// workspace files keyed independently by `(include_git, include_root_target)`,
/// and per-file SHA-256 digests across stages.
struct WorkspaceFileCache<'a> {
    workspace: &'a Path,
    canonical_root: OnceLock<Result<PathBuf, String>>,
    state: Mutex<WorkspaceFileCacheState>,
}

impl<'a> WorkspaceFileCache<'a> {
    fn new(workspace: &'a Path) -> Self {
        Self {
            workspace,
            canonical_root: OnceLock::new(),
            state: Mutex::new(WorkspaceFileCacheState::default()),
        }
    }

    fn invalidate(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.generation = guard.generation.wrapping_add(1);
            guard.file_lists.clear();
            guard.file_hashes.clear();
        }
    }

    fn root_canon(&self) -> Result<&Path, String> {
        self.canonical_root
            .get_or_init(|| {
                std::fs::canonicalize(self.workspace).map_err(|err| {
                    format!("canonicalize workspace {}: {err}", self.workspace.display())
                })
            })
            .as_deref()
            .map_err(Clone::clone)
    }

    fn files_for(&self, patterns: &[String]) -> Result<Arc<[String]>, String> {
        let root_canon = self.root_canon()?;
        let key = patterns_need_git_or_root_target(patterns);
        let captured_generation = match self.state.lock() {
            Ok(guard) => {
                if let Some(cached) = guard.file_lists.get(&key) {
                    return cached.clone();
                }
                Some(guard.generation)
            }
            Err(_) => None,
        };
        let computed = collect_workspace_files_with_options(root_canon, key.0, key.1)
            .map(Arc::<[String]>::from);
        if let Some(expected_gen) = captured_generation
            && let Ok(mut guard) = self.state.lock()
            && guard.generation == expected_gen
        {
            guard.file_lists.insert(key, computed.clone());
        }
        computed
    }

    fn hash_file(&self, rel: &str) -> Result<String, String> {
        let captured_generation = match self.state.lock() {
            Ok(guard) => {
                if let Some(cached) = guard.file_hashes.get(rel) {
                    return Ok(cached.clone());
                }
                Some(guard.generation)
            }
            Err(_) => None,
        };
        let root_canon = self.root_canon()?;
        let digest = sha256_confined_rel(root_canon, rel)?;
        if let Some(expected_gen) = captured_generation
            && let Ok(mut guard) = self.state.lock()
            && guard.generation == expected_gen
        {
            guard.file_hashes.insert(rel.to_string(), digest.clone());
        }
        Ok(digest)
    }

    fn expand_cache_inputs(&self, patterns: &[String]) -> Result<Vec<CacheInputHash>, String> {
        let all_files = self.files_for(patterns)?;
        let mut expanded = Vec::with_capacity(patterns.len());
        for pattern in patterns {
            let mut matches = Vec::new();
            for rel in all_files.iter() {
                if glob_match(pattern, rel) {
                    let sha256 = self.hash_file(rel)?;
                    matches.push(CacheMatchedFile {
                        path: rel.clone(),
                        sha256,
                    });
                }
            }
            matches.sort_by(|a, b| a.path.cmp(&b.path));
            expanded.push(CacheInputHash {
                pattern: pattern.clone(),
                matches,
            });
        }
        Ok(expanded)
    }
}

/// Load a strict NUL-delimited changed-path list (`git diff --name-only -z`).
///
/// The file is split strictly on `b'\0'`; there is NO newline fallback, NO
/// `\r` stripping, and NO lossy UTF-8. Every non-empty record must be valid
/// UTF-8 and contain no ASCII control characters (including `\r`/`\n`/TAB
/// and DEL); malformed records fail closed with a descriptive error. Empty
/// records (the NUL terminator after the final path, or separators) are
/// skipped.
///
/// # Errors
///
/// Returns a human-readable error when the file cannot be read or a record
/// violates the byte-fidelity contract.
pub fn load_changed_nul(path: Option<&Path>) -> Result<Vec<String>, String> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    let bytes = std::fs::read(path)
        .map_err(|err| format!("read changed-nul file {}: {err}", path.display()))?;
    parse_changed_nul_bytes(&bytes)
}

/// Parse strict NUL-delimited changed-path bytes (split out for unit tests).
pub fn parse_changed_nul_bytes(bytes: &[u8]) -> Result<Vec<String>, String> {
    let mut paths = Vec::new();
    for (index, chunk) in bytes.split(|b| *b == 0).enumerate() {
        if chunk.is_empty() {
            continue;
        }
        let text = std::str::from_utf8(chunk).map_err(|err| {
            format!("changed-nul record {index} is not valid UTF-8 (byte fidelity required): {err}")
        })?;
        if let Some(bad) = chunk.iter().find(|b| u32::from(**b) < 0x20 || **b == 0x7f) {
            return Err(format!(
                "changed-nul record {index} `{text}` contains forbidden ASCII control byte \
                 0x{bad:02x}; NUL mode preserves exact path bytes and rejects CR/LF/control chars"
            ));
        }
        paths.push(text.to_string());
    }
    Ok(paths)
}

/// Load a line-based changed-path list (`--changed <file>`).
///
/// Lines are split on `\n`; a single trailing `\r` is stripped from each
/// record so CRLF checkouts work (this `\r\n` tolerance is confined to
/// line mode). Records must be valid UTF-8; blank lines are skipped.
///
/// # Errors
///
/// Returns a human-readable error when the file cannot be read or contains
/// invalid UTF-8.
pub fn load_changed_lines(path: Option<&Path>) -> Result<Vec<String>, String> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    let bytes = std::fs::read(path)
        .map_err(|err| format!("read changed file {}: {err}", path.display()))?;
    parse_changed_lines_bytes(&bytes)
}

/// Parse line-delimited changed-path bytes with CRLF tolerance.
pub fn parse_changed_lines_bytes(bytes: &[u8]) -> Result<Vec<String>, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|err| format!("changed file is not valid UTF-8: {err}"))?;
    Ok(text
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect())
}

/// Return the sorted changed paths matching any of the stage globs/prefix
/// rules, matched against canonical normalized path components.
#[must_use]
pub fn matched_changed_paths(stage: &StageDefIr, changed: &[String]) -> Vec<String> {
    let mut matched: Vec<String> = changed
        .iter()
        .filter(|path| {
            stage
                .when_changed
                .iter()
                .any(|rule| rule_matches_path(rule, path))
        })
        .cloned()
        .collect();
    matched.sort();
    matched.dedup();
    matched
}

/// Layer `topo_order` into waves where each wave's stages are independent.
#[must_use]
pub fn compute_waves(ir: &GatePipelineIr) -> Vec<Vec<String>> {
    let mut wave_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut waves: Vec<Vec<String>> = Vec::new();
    for id in &ir.topo_order {
        let stage = ir
            .stages
            .iter()
            .find(|s| &s.id == id)
            .expect("topo order ids are validated against stages");
        let wave = stage
            .depends_on
            .iter()
            .map(|dep| wave_of[dep] + 1)
            .max()
            .unwrap_or(0);
        wave_of.insert(id.clone(), wave);
        while waves.len() <= wave {
            waves.push(Vec::new());
        }
        waves[wave].push(id.clone());
    }
    waves
}

// ---------------------------------------------------------------------------
// Cache key
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct CacheKeyInputs<'a> {
    cache_contract: &'static str,
    stage_id: &'a str,
    stage_spec: String,
    action_fingerprint: &'a str,
    trust_floor: String,
    changed_paths: Vec<String>,
    cache_inputs: Vec<CacheInputHash>,
}

/// Compute the deterministic SHA-256 stage cache key from the full stage spec,
/// resolved action fingerprint (including plugin content SHA), the effective
/// trust floor, sorted changed paths, and the expanded+hashed `cache_inputs`
/// glob matches (file bytes content hashes). Modifying any file matched by a
/// `cache_inputs` glob changes the key.
///
/// # Errors
///
/// Returns a human-readable error when the workspace walk or a matched file
/// hash fails; callers must turn that into a fail-closed CannotJudge record
/// rather than caching a partial key.
fn compute_stage_cache_key_with_cache(
    stage: &StageDefIr,
    action_fingerprint: &str,
    floor: &EffectiveTrustFloor,
    changed: &[String],
    cache: &WorkspaceFileCache<'_>,
) -> Result<String, String> {
    let stage_spec = serde_json::to_string(stage).unwrap_or_default();
    let trust_floor = serde_json::to_string(floor).unwrap_or_default();
    let mut changed_sorted = changed.to_vec();
    changed_sorted.sort();
    // Round 4 Fix 6: an explicit empty `cache_inputs: []` contract means the
    // stage declares NO content inputs. Return the deterministic empty
    // expansion immediately and do NOT walk the workspace tree — otherwise an
    // unrelated unreadable directory (e.g. a chmod-000 scratch dir) would
    // fail the cache key even though the stage depends on no files.
    let cache_inputs = if stage.cache_inputs.is_empty() {
        Vec::new()
    } else {
        cache.expand_cache_inputs(&stage.cache_inputs)?
    };
    let inputs = CacheKeyInputs {
        cache_contract: "spawn-gate-stage-cache-v1",
        stage_id: &stage.id,
        stage_spec,
        action_fingerprint,
        trust_floor,
        changed_paths: changed_sorted,
        cache_inputs,
    };
    let canonical = serde_json::to_vec(&inputs).expect("cache key inputs serialize");
    Ok(sha256_hex(&canonical))
}

/// Compute the deterministic SHA-256 stage cache key from the full stage spec,
/// resolved action fingerprint (including plugin content SHA), the effective
/// trust floor, sorted changed paths, and the expanded+hashed `cache_inputs`
/// glob matches (file bytes content hashes). Modifying any file matched by a
/// `cache_inputs` glob changes the key.
///
/// # Errors
///
/// Returns a human-readable error when the workspace walk or a matched file
/// hash fails; callers must turn that into a fail-closed CannotJudge record
/// rather than caching a partial key.
pub fn compute_stage_cache_key(
    stage: &StageDefIr,
    action_fingerprint: &str,
    floor: &EffectiveTrustFloor,
    changed: &[String],
    workspace: &Path,
) -> Result<String, String> {
    let cache = WorkspaceFileCache::new(workspace);
    compute_stage_cache_key_with_cache(stage, action_fingerprint, floor, changed, &cache)
}

// ---------------------------------------------------------------------------
// Action resolution
// ---------------------------------------------------------------------------

/// POSIX-sh dot-trampoline for direct (`sandbox: none`) launches of sealed
/// `#!/bin/sh` artifacts. The outer `sh -c` receives `$0=<logical_path>` and
/// `$1=<snapshot_path>`; the trampoline sources the sealed snapshot with `.`
/// so the script executes the immutable bytes while its `$0` stays the
/// logical path — preserving `$(dirname "$0")` sibling resolution (e.g.
/// `check-web.sh` finding `web-dependencies-reviewed` and `../..`).
const SH_DOT_TRAMPOLINE: &str = "__spawn_s=$1; shift; . \"$__spawn_s\"";

/// Mode-specific launch descriptor for one subprocess action.
struct LaunchSpec {
    /// argv for `sandbox: none` direct execution.
    direct_argv: Vec<String>,
    /// argv for `build`/`strict` bwrap execution (logical path coordinates).
    sandbox_argv: Vec<String>,
    /// Sandbox read-only binds (sealed snapshot file over the logical path).
    binds: Vec<RoBind>,
    /// Direct pre-spawn `(dev, ino)`/SHA-256 re-verification.
    verify: Option<SealedRef>,
    /// Extra environment for the child (logical path exposure).
    extra_env: BTreeMap<String, String>,
}

struct ResolvedAction {
    /// Content/shape fingerprint fed into the cache key.
    fingerprint: String,
    /// Whether this is an HTTP judge placeholder (not executed locally).
    http_judge: bool,
    /// Kernel builtin name when the action is a builtin.
    builtin: Option<String>,
    /// Subprocess launch descriptor (`None` for builtins/http judges).
    launch: Option<LaunchSpec>,
}

/// Build the direct + sandbox launch descriptors for one sealed artifact.
///
/// `executable` is `true` for snapshots sealed `0500` (executable plugins
/// and scenario scripts) and `false` for `0400` `gate_spec` scripts.
#[allow(clippy::too_many_arguments)]
fn sealed_launch(
    snapshot: &Path,
    logical: &Path,
    sha256: &str,
    dev: u64,
    ino: u64,
    sh_flags: Option<&[String]>,
    forward_args: &[String],
    executable: bool,
) -> LaunchSpec {
    let verify = Some(SealedRef {
        path: snapshot.to_path_buf(),
        sha256: sha256.to_string(),
        dev,
        ino,
    });
    // Under bwrap the immutable snapshot inode is bind-mounted directly over
    // the mutable logical path, so the workload's `$0`/path coordinates are
    // the logical ones while execution reads only the sealed bytes.
    let binds = vec![RoBind {
        src: snapshot.to_path_buf(),
        dst: logical.to_path_buf(),
    }];
    let logical_s = logical.display().to_string();
    let snapshot_s = snapshot.display().to_string();
    let mut extra_env = BTreeMap::new();
    extra_env.insert(
        "SPAWN_GATE_PLUGIN_LOGICAL_PATH".to_string(),
        logical_s.clone(),
    );

    // Direct (sandbox: none) argv.
    let direct_argv = if let Some(flags) = sh_flags {
        // POSIX `#!/bin/sh` (with optional simple flags): exact `$0` via the
        // dot-trampoline; `/bin/sh` reads ONLY the sealed snapshot path.
        let mut argv = vec!["/bin/sh".to_string()];
        argv.extend(flags.iter().cloned());
        argv.push("-c".to_string());
        argv.push(SH_DOT_TRAMPOLINE.to_string());
        argv.push(logical_s.clone()); // outer `$0`
        argv.push(snapshot_s.clone()); // outer `$1` (snapshot to dot)
        argv.extend(forward_args.iter().cloned());
        argv
    } else if !executable {
        // GateSpec without a supported sh shebang: interpret the sealed file
        // with `sh` directly (read permission suffices; `$0` is the snapshot).
        let mut argv = vec!["/bin/sh".to_string(), snapshot_s.clone()];
        argv.extend(forward_args.iter().cloned());
        argv
    } else {
        // Non-POSIX-sh executable (Python/ELF/...): execute the sealed
        // snapshot directly so the kernel opens the immutable inode for the
        // shebang interpreter; never rewrite argv[0] to a nonexistent logical
        // path (that breaks `#!/usr/bin/env python3`). The logical path is
        // exposed through SPAWN_GATE_PLUGIN_LOGICAL_PATH.
        let mut argv = vec![snapshot_s.clone()];
        argv.extend(forward_args.iter().cloned());
        argv
    };

    // Sandbox (bwrap) argv: the logical path is the bound snapshot inode.
    let sandbox_argv = if executable {
        // 0500 snapshot: execute the logical path directly; the kernel shebang
        // (`#!/bin/sh`, `#!/usr/bin/python3`, ELF) resolves against the bind.
        let mut argv = vec![logical_s.clone()];
        argv.extend(forward_args.iter().cloned());
        argv
    } else {
        // 0400 gate_spec: no execute bit on the sealed file; interpret via
        // `/bin/sh <logical>` — `$0` is still the logical path and `sh`
        // only needs read on the bound snapshot.
        let mut argv = vec!["/bin/sh".to_string(), logical_s.clone()];
        argv.extend(forward_args.iter().cloned());
        argv
    };

    LaunchSpec {
        direct_argv,
        sandbox_argv,
        binds,
        verify,
        extra_env,
    }
}

/// Extract the repo-relative path from a `scenario` action (empty for other
/// action kinds; callers only invoke it on scenario stages).
fn scenario_path(stage: &StageDefIr) -> &str {
    match &stage.action {
        super::ir::StageActionIr::Scenario { path } => path.as_str(),
        _ => "",
    }
}

/// Resolve a stage action into a launch descriptor plus a content-aware
/// fingerprint. Repo-relative `scenario` paths resolve against the canonical
/// `--workspace` root (never the IR file's directory), are confined inside it,
/// and are executed from the sealed scenario snapshot. Plugin actions execute
/// the registry's immutable sealed snapshot and map it over the logical
/// plugin path for `$0` compatibility.
#[allow(clippy::too_many_lines)] // one arm per action kind keeps the resolution table explicit
fn resolve_action(
    stage: &StageDefIr,
    _workspace: &Path,
    registry: &PluginRegistry,
    scenario_seals: &BTreeMap<String, Result<SealedScript, String>>,
) -> Result<ResolvedAction, String> {
    match &stage.action {
        super::ir::StageActionIr::Builtin { name } => Ok(ResolvedAction {
            fingerprint: format!("builtin:{name}"),
            http_judge: false,
            builtin: Some(name.clone()),
            launch: None,
        }),
        super::ir::StageActionIr::Command { argv } => Ok(ResolvedAction {
            fingerprint: format!(
                "command:{}",
                serde_json::to_string(argv).unwrap_or_default()
            ),
            http_judge: false,
            builtin: None,
            launch: Some(LaunchSpec {
                direct_argv: argv.clone(),
                sandbox_argv: argv.clone(),
                binds: Vec::new(),
                verify: None,
                extra_env: BTreeMap::new(),
            }),
        }),
        super::ir::StageActionIr::Scenario { path } => {
            // Scenarios were confined-opened and sealed eagerly before the
            // wave loop with the same flow as executable plugins.
            let sealed = scenario_seals
                .get(&stage.id)
                .ok_or_else(|| format!("scenario path `{path}` was not sealed"))?;
            let sealed = sealed
                .as_ref()
                .map_err(|err| format!("scenario `{path}` seal failed: {err}"))?;
            let launch = sealed_launch(
                &sealed.snapshot_path,
                &sealed.logical_path,
                &sealed.sha256,
                sealed.dev,
                sealed.ino,
                sealed.sh_flags.as_deref(),
                &[],
                true,
            );
            Ok(ResolvedAction {
                fingerprint: format!("scenario:{path}:{}", sealed.sha256),
                http_judge: false,
                builtin: None,
                launch: Some(launch),
            })
        }
        super::ir::StageActionIr::Plugin { plugin, args } => {
            let loaded = registry.get(plugin).ok_or_else(|| {
                format!("action references plugin `{plugin}` not present in registry")
            })?;
            match loaded.kind {
                super::ir::PluginKind::HttpJudge => Ok(ResolvedAction {
                    fingerprint: format!("http_judge:{plugin}:{}", loaded.def.entrypoint),
                    http_judge: true,
                    builtin: None,
                    launch: None,
                }),
                super::ir::PluginKind::Executable | super::ir::PluginKind::GateSpec => {
                    let snapshot = loaded
                        .path
                        .clone()
                        .expect("file plugin has sealed snapshot path");
                    // Logical path is the declared entrypoint under the
                    // canonical operator plugin directory; scripts resolve
                    // siblings via `$(dirname "$0")` against this coordinate.
                    let logical = registry.plugin_dir().join(&loaded.def.entrypoint);
                    let sha = loaded.sha256.clone().unwrap_or_default();
                    let executable = loaded.kind == super::ir::PluginKind::Executable;
                    let launch = sealed_launch(
                        &snapshot,
                        &logical,
                        &sha,
                        loaded.dev,
                        loaded.ino,
                        loaded.sh_flags.as_deref(),
                        args,
                        executable,
                    );
                    Ok(ResolvedAction {
                        fingerprint: format!(
                            "plugin-{}-{plugin}:{}:{}",
                            loaded.kind.as_wire(),
                            sha,
                            serde_json::to_string(args).unwrap_or_default()
                        ),
                        http_judge: false,
                        builtin: None,
                        launch: Some(launch),
                    })
                }
            }
        }
    }
}

/// Run a kernel builtin action as a synthetic captured result.
fn run_builtin(
    name: &str,
    stage: &StageDefIr,
    floor: &EffectiveTrustFloor,
    changed: &[String],
    changed_provided: bool,
) -> Result<StageExecResult, String> {
    let started = Instant::now();
    let result = match name {
        "pass" | "noop" | "ok" => StageExecResult {
            exit_code: 0,
            stdout: format!("builtin `{name}`: stage `{}` accepted\n", stage.id),
            stderr: String::new(),
            duration_ms: 0,
            timed_out: false,
            truncated: false,
            host_fault: false,
        },
        "fail" => StageExecResult {
            exit_code: 1,
            stdout: String::new(),
            stderr: format!("builtin `fail`: stage `{}` forced failure\n", stage.id),
            duration_ms: 0,
            timed_out: false,
            truncated: false,
            host_fault: false,
        },
        "static_audit" => run_static_audit(floor, changed, changed_provided),
        other => return Err(format!("unknown builtin `{other}`")),
    };
    Ok(StageExecResult {
        duration_ms: started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
        ..result
    })
}

/// The `static_audit` builtin body: fail closed when no changed-input flag
/// was supplied (an explicitly empty file is supplied with zero paths),
/// otherwise evaluate the merged monotonic protected rules directly.
fn run_static_audit(
    floor: &EffectiveTrustFloor,
    changed: &[String],
    changed_provided: bool,
) -> StageExecResult {
    if changed_provided {
        // Direct normalized matching over the merged monotonic rules; the
        // union is never reparsed through the negation-aware ProtectedRules
        // parser, and `!` rules are rejected at both trust layers.
        match audit_changed_paths(&floor.protected_paths, changed) {
            Ok(Some(violation)) => StageExecResult {
                exit_code: 1,
                stdout: format!(
                    "static_audit: {}: {}\n",
                    violation.reason,
                    violation.paths.join(" ")
                ),
                stderr: String::new(),
                duration_ms: 0,
                timed_out: false,
                truncated: false,
                host_fault: false,
            },
            Ok(None) => StageExecResult {
                exit_code: 0,
                stdout: format!(
                    "static_audit: {} changed path(s) clear of the effective trust floor\n",
                    changed.len()
                ),
                stderr: String::new(),
                duration_ms: 0,
                timed_out: false,
                truncated: false,
                host_fault: false,
            },
            Err(message) => StageExecResult {
                exit_code: 1,
                stdout: format!("static_audit: {message}\n"),
                stderr: String::new(),
                duration_ms: 0,
                timed_out: false,
                truncated: false,
                host_fault: false,
            },
        }
    } else {
        // No --changed/--changed-nul flag at all: the audit cannot judge an
        // implicit change set. An explicitly supplied empty changed file sets
        // `changed_provided=true` with zero paths and is allowed.
        StageExecResult {
            exit_code: 6,
            stdout: String::new(),
            stderr: "static_audit: no --changed or --changed-nul change list was supplied; \
                     failing closed (cannot judge the change set)"
                .to_string(),
            duration_ms: 0,
            timed_out: false,
            truncated: false,
            host_fault: false,
        }
    }
}

/// Char-safe bounded preview.
fn preview(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let truncated: String = text.chars().take(max_chars).collect();
    format!("{truncated}\n…[truncated {count} chars total]")
}

/// Build the per-attempt environment map (stage env plus deterministic
/// attempt markers).
fn attempt_env(stage: &StageDefIr, attempt_no: u64, budget: u64) -> BTreeMap<String, String> {
    let mut env = stage.env.clone();
    env.insert("SPAWN_GATE_STAGE_ID".to_string(), stage.id.clone());
    env.insert("SPAWN_GATE_ATTEMPT".to_string(), attempt_no.to_string());
    env.insert("SPAWN_GATE_ATTEMPTS".to_string(), budget.to_string());
    env
}

/// Immutable execution context shared by all stage workers.
struct RunContext<'a> {
    /// Canonical workspace root: cwd for direct executions and the sandbox
    /// tree/bind root; repo-relative scenario/cache paths resolve here.
    workspace: &'a Path,
    floor: &'a EffectiveTrustFloor,
    registry: &'a PluginRegistry,
    executor: &'a dyn StageExecutor,
    changed: &'a [String],
    /// Whether either `--changed` or `--changed-nul` was explicitly supplied
    /// (an explicitly supplied empty file still counts as supplied).
    changed_provided: bool,
    baseline: &'a BTreeMap<String, f64>,
    /// Eagerly sealed scenario scripts keyed by stage id (seal error string
    /// becomes that stage's CannotJudge resolution fault).
    scenario_seals: &'a BTreeMap<String, Result<SealedScript, String>>,
    /// Member stage ids excused STRICTLY by an inline-executed, fully
    /// accepted quorum owner (P1-7); populated during stage execution and
    /// consumed once by the final aggregation.
    quorum_excused: Arc<Mutex<BTreeSet<String>>>,
    /// When base-anchored, only quorum owners whose stage id belongs to the
    /// caller-supplied trusted/base stage set may record excusals.
    trusted_quorum_owners: Option<&'a BTreeSet<String>>,
    /// Shared per-run workspace file list + file SHA-256 cache.
    file_cache: WorkspaceFileCache<'a>,
}

impl RunContext<'_> {
    /// Whether a stage is allowed to own quorum excusals under the current
    /// (possibly base-anchored) trust boundary.
    fn quorum_owner_trusted(&self, owner_stage_id: &str) -> bool {
        self.trusted_quorum_owners
            .is_none_or(|trusted| trusted.contains(owner_stage_id))
    }
}

/// Evaluate a stage-owned `quorum` combinator inline against the settled
/// records of its members (all members live in earlier topological waves).
fn evaluate_quorum_inline(
    required: u64,
    members: &[String],
    records: &BTreeMap<String, StageRecord>,
) -> PolicyReason {
    let passing = members
        .iter()
        .filter(|sid| {
            records
                .get(*sid)
                .is_some_and(|record| record.status.actually_passed())
        })
        .count() as u64;
    let ok = passing >= required;
    let member_detail = members
        .iter()
        .map(|sid| {
            let status = records
                .get(sid)
                .map_or("missing", |record| record.status.code());
            format!("{sid}={status}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    PolicyReason {
        combinator: "quorum".to_string(),
        verdict: if ok {
            StageVerdict::Accepted
        } else {
            StageVerdict::Rejected
        },
        message: format!(
            "quorum {passing}/{} referenced stages passed (required {required}; members [{member_detail}])",
            members.len()
        ),
    }
}

/// Execute one stage end-to-end (skip/policy/attempts/inline-quorum).
#[allow(clippy::too_many_lines)] // stage execution is one ordered pipeline: skip, trust, resolve, run, decide
#[allow(clippy::cast_possible_truncation)] // attempt indices/budgets are tiny bounded vote/retry counts
fn run_stage(
    stage: &StageDefIr,
    ctx: &RunContext<'_>,
    records: &BTreeMap<String, StageRecord>,
) -> StageRecord {
    let matched = matched_changed_paths(stage, ctx.changed);
    let base_record = |status: StageStatus, reason: Option<String>| StageRecord {
        id: stage.id.clone(),
        kind: stage.kind.as_wire().to_string(),
        status,
        verdict: Some(status.code().to_string()),
        reason,
        reasons: Vec::new(),
        attempts: Vec::new(),
        exit_code: None,
        duration_ms: 0,
        cache_key: String::new(),
        matched_changed: matched.clone(),
        stdout_preview: String::new(),
        stderr_preview: String::new(),
        timed_out: false,
        metrics: Vec::new(),
        trust_floor_violation: false,
    };

    // Floor boundary FIRST, before any change-trigger/dependency skip. The
    // CLI shared preflight (`preflight_pipeline`) already enforced every
    // stage's sandbox/timeout and the structural contract up front in both
    // plan and run; this in-stage check is defense in depth for library
    // callers of `run_pipeline` and marks the record so quorum settlement
    // can never excuse a trust violation.
    if let Err(violation) = ctx
        .floor
        .check_stage(&stage.id, stage.sandbox, stage.timeout_s)
    {
        let message = violation.to_string();
        let mut record = base_record(StageStatus::Rejected, Some(message.clone()));
        record.trust_floor_violation = true;
        record.reasons.push(PolicyReason {
            combinator: "trust_floor".to_string(),
            verdict: StageVerdict::Rejected,
            message,
        });
        return record;
    }

    // Change-trigger skip (neutral for dependents): skipped stages do not run
    // and therefore avoid workspace-walk / cache-key hashing overhead.
    if !stage.when_changed.is_empty() && matched.is_empty() {
        return base_record(
            StageStatus::SkippedUnchanged,
            Some("no changed path matched when_changed globs".to_string()),
        );
    }

    // Resolve the action (scenario seals come from the eager pre-wave seal).
    let resolved = match resolve_action(stage, ctx.workspace, ctx.registry, ctx.scenario_seals) {
        Ok(resolved) => resolved,
        Err(message) => {
            let mut record = base_record(StageStatus::CannotJudge, Some(message.clone()));
            record.reasons.push(PolicyReason {
                combinator: "action_resolution".to_string(),
                verdict: StageVerdict::CannotJudge,
                message,
            });
            return record;
        }
    };

    let cache_key = match compute_stage_cache_key_with_cache(
        stage,
        &resolved.fingerprint,
        ctx.floor,
        ctx.changed,
        &ctx.file_cache,
    ) {
        Ok(key) => key,
        Err(message) => return cache_fault_record(stage, matched, message),
    };

    // HTTP judges are validated declarations but not executed locally.
    if resolved.http_judge {
        let message = format!(
            "http_judge plugin `{}` is registered and endpoint-valid but the local \
             runtime does not perform HTTP judging",
            stage.id
        );
        let mut record = base_record(StageStatus::CannotJudge, Some(message.clone()));
        record.cache_key = cache_key;
        record.reasons.push(PolicyReason {
            combinator: "http_judge".to_string(),
            verdict: StageVerdict::CannotJudge,
            message,
        });
        return record;
    }

    // Builtin actions carry no launch descriptor (they run in-process); all
    // other executed actions do.
    let launch: Option<&LaunchSpec> = resolved.launch.as_ref();

    let plan = attempt_plan(&stage.policy);
    let budget = plan.max_attempts() as usize;
    let mut results: Vec<StageExecResult> = Vec::new();
    let mut attempts: Vec<AttemptRecord> = Vec::new();
    let mut exec_fault: Option<String> = None;

    for attempt_no in 1..=budget {
        let env = attempt_env(stage, attempt_no as u64, budget as u64);
        let outcome = if let Some(builtin) = &resolved.builtin {
            run_builtin(builtin, stage, ctx.floor, ctx.changed, ctx.changed_provided)
                .map_err(super::plugin::StageExecError::Unsupported)
        } else {
            let launch = launch.expect("a non-builtin, non-http action has a launch descriptor");
            let mut env = env;
            env.extend(launch.extra_env.clone());
            let (argv, ro_binds, pre_spawn_verify) = if stage.sandbox == SandboxLevel::None {
                (
                    launch.direct_argv.clone(),
                    Vec::new(),
                    launch.verify.clone(),
                )
            } else {
                // Sandboxed launches need an absolute program because the
                // profile clears the environment and pins a deterministic
                // PATH; logical paths are already absolute.
                let mut argv = launch.sandbox_argv.clone();
                if !argv.is_empty() {
                    argv[0] = resolve_program(&argv[0], None);
                }
                // Round 4 Fix 4: sandbox launches also re-verify the sealed
                // snapshot `(dev,ino)` + SHA-256 immediately before spawn;
                // the executor performs the check in `run_sandboxed`.
                (argv, launch.binds.clone(), launch.verify.clone())
            };
            let request = StageExecRequest {
                argv,
                // Direct children run with cwd = canonical workspace; the
                // sandbox profile binds this same root read-write and chdirs
                // into it.
                work_dir: ctx.workspace.to_path_buf(),
                env,
                timeout_s: stage.timeout_s,
                sandbox: stage.sandbox,
                ro_binds,
                pre_spawn_verify,
            };
            ctx.executor.execute(&request)
        };

        match outcome {
            Ok(result) => {
                attempts.push(AttemptRecord {
                    attempt: attempt_no as u32,
                    exit_code: result.exit_code,
                    timed_out: result.timed_out,
                    duration_ms: result.duration_ms,
                    host_fault: result.host_fault,
                    guest_launched: launch.is_some(),
                });
                let succeeded = attempt_succeeded(&result);
                results.push(result);
                if plan.stop_on_success() && succeeded {
                    break;
                }
            }
            Err(err) => {
                exec_fault = Some(err.to_string());
                break;
            }
        }
    }

    // Any non-builtin stage executes with workspace access and may create,
    // modify, or delete files read by downstream stages' `cache_inputs`.
    if launch.is_some() {
        ctx.file_cache.invalidate();
    }

    let last = results.last();
    let duration_ms: u64 = results.iter().map(|r| r.duration_ms).sum();
    let timed_out = results.iter().any(|r| r.timed_out);
    let exit_code = last.map(|r| r.exit_code);
    let stdout_preview = last.map_or_else(String::new, |r| preview(&r.stdout, 4000));
    let stderr_preview = last.map_or_else(String::new, |r| preview(&r.stderr, 4000));

    if let Some(fault) = exec_fault {
        let mut record = base_record(StageStatus::CannotJudge, Some(fault.clone()));
        record.cache_key = cache_key;
        record.attempts = attempts;
        record.exit_code = exit_code;
        record.duration_ms = duration_ms;
        record.timed_out = timed_out;
        record.stdout_preview = stdout_preview;
        record.stderr_preview = stderr_preview;
        record.reasons.push(PolicyReason {
            combinator: "executor".to_string(),
            verdict: StageVerdict::CannotJudge,
            message: fault,
        });
        return record;
    }

    // P1-8: a timeout, exit-6, or executor-reported wrapper/drain host fault
    // on ANY attempt is classified CannotJudge BEFORE the entire policy chain
    // (red_before_green / pass_k_of_n / retry / metric_guard / quorum /
    // no-driver). No combinator may turn such evidence into Accepted or
    // Rejected for this stage.
    if results.iter().any(attempt_is_host_fault) {
        let detail = super::policy::first_host_fault(&results)
            .unwrap_or_else(|| "host fault observed in attempt evidence".to_string());
        let message = format!("host/wrapper fault classified before policy evaluation: {detail}");
        let mut record = base_record(StageStatus::CannotJudge, Some(message.clone()));
        record.cache_key = cache_key;
        record.attempts = attempts;
        record.exit_code = exit_code;
        record.duration_ms = duration_ms;
        record.timed_out = timed_out;
        record.stdout_preview = stdout_preview;
        record.stderr_preview = stderr_preview;
        record.reasons.push(PolicyReason {
            combinator: "host_fault".to_string(),
            verdict: StageVerdict::CannotJudge,
            message,
        });
        return record;
    }

    let mut decision = evaluate_stage_policies(&stage.policy, &results, ctx.baseline);

    // Inline quorum settlement at the exact moment this aggregator stage
    // executes: member records are already final (earlier waves), so the
    // quorum verdict is the true one observed by downstream stages and
    // nested quorums. This never rewrites a skipped stage. We also collect
    // the member sets and whether EVERY quorum combinator passed so the
    // excusal set can be recorded strictly on an Accepted owner (P1-7).
    let mut quorum_member_sets: Vec<Vec<String>> = Vec::new();
    let mut quorum_all_accepted = true;
    for combinator in &stage.policy {
        if let PolicyCombinatorIr::Quorum { required, stages } = combinator {
            let reason = evaluate_quorum_inline(*required, stages, records);
            if reason.verdict != StageVerdict::Accepted {
                quorum_all_accepted = false;
            }
            quorum_member_sets.push(stages.clone());
            decision.reasons.push(reason);
        }
    }
    if !quorum_member_sets.is_empty() {
        let verdicts: Vec<StageVerdict> = decision
            .reasons
            .iter()
            .map(|reason| reason.verdict)
            .collect();
        decision.verdict = combine_verdicts(&verdicts);
    }

    let status = StageStatus::from_verdict(decision.verdict);
    let reason = decision
        .reasons
        .iter()
        .find(|r| r.verdict == decision.verdict)
        .map(|r| r.message.clone())
        .or_else(|| decision.reasons.first().map(|r| r.message.clone()));

    let metrics = decision
        .metrics
        .into_iter()
        .map(|m| StageMetric {
            stage: stage.id.clone(),
            metric: m.metric,
            value: m.value,
            source: m.source,
        })
        .collect();

    // P1-7: record excused members strictly during inline execution ONLY when
    // the owner actually ran (real attempt evidence), every quorum
    // combinator on it succeeded inline, and its final status is exactly
    // Accepted. The final aggregation still applies the status/trust guards
    // (MainRed / SkippedDependency / trust violations are never excused).
    if status == StageStatus::Accepted
        && quorum_all_accepted
        && !quorum_member_sets.is_empty()
        && !attempts.is_empty()
        && ctx.quorum_owner_trusted(&stage.id)
        && let Ok(mut excused) = ctx.quorum_excused.lock()
    {
        for members in &quorum_member_sets {
            excused.extend(members.iter().cloned());
        }
    }

    StageRecord {
        id: stage.id.clone(),
        kind: stage.kind.as_wire().to_string(),
        status,
        verdict: Some(status.code().to_string()),
        reason,
        reasons: decision.reasons,
        attempts,
        exit_code,
        duration_ms,
        cache_key,
        matched_changed: matched,
        stdout_preview,
        stderr_preview,
        timed_out,
        metrics,
        trust_floor_violation: false,
    }
}

/// Build a fail-closed CannotJudge record for a cache-walk/hash failure.
fn cache_fault_record(stage: &StageDefIr, matched: Vec<String>, message: String) -> StageRecord {
    StageRecord {
        id: stage.id.clone(),
        kind: stage.kind.as_wire().to_string(),
        status: StageStatus::CannotJudge,
        verdict: Some(StageStatus::CannotJudge.code().to_string()),
        reason: Some(message.clone()),
        reasons: vec![PolicyReason {
            combinator: "cache_inputs".to_string(),
            verdict: StageVerdict::CannotJudge,
            message,
        }],
        attempts: Vec::new(),
        exit_code: None,
        duration_ms: 0,
        cache_key: String::new(),
        matched_changed: matched,
        stdout_preview: String::new(),
        stderr_preview: String::new(),
        timed_out: false,
        metrics: Vec::new(),
        trust_floor_violation: false,
    }
}

/// Whether `dep` is one of the member stages explicitly adjudicated by a
/// `quorum` combinator on `stage`. A quorum-bearing stage is the aggregator
/// for exactly those members: a blocking member must not halt the aggregator
/// before the aggregator runs its inline quorum settlement.
fn quorum_covers_stage(stage: &StageDefIr, dep: &str) -> bool {
    stage.policy.iter().any(|combinator| {
        matches!(
            combinator,
            PolicyCombinatorIr::Quorum { stages, .. }
                if stages.iter().any(|member| member == dep)
        )
    })
}

/// Post-execution teeth for the effective floor's structural requirements.
/// Returns human-readable enforcement findings (empty when satisfied).
fn floor_execution_findings(
    ir: &GatePipelineIr,
    floor: &EffectiveTrustFloor,
    records: &BTreeMap<String, StageRecord>,
) -> Vec<String> {
    let mut findings = Vec::new();
    if floor.require_static_audit {
        let anchors = qualifying_static_audit_stages(ir);
        let accepted = anchors.iter().any(|id| {
            records
                .get(id)
                .is_some_and(|record| record.status == StageStatus::Accepted)
        });
        if !accepted {
            findings.push(format!(
                "static_audit_not_accepted: required unconditional kernel static_audit \
                 stage(s) [{}] did not execute and end Accepted",
                anchors.join(", ")
            ));
        }
    }
    if floor.forbid_empty_tests {
        let verification = verification_stage_ids(ir);
        // Round 4 Fix 7: genuine guest execution evidence is required. A
        // stage that is merely not Skipped* but has zero attempts — pre-launch
        // setup error, executor spawn fault, or an unexecuted HTTP-judge
        // CannotJudge placeholder — does NOT satisfy the prohibition on empty
        // tests. Nor does an attempt whose guest never ran cleanly because of
        // an executor host fault (bwrap wrapper startup failure, pipe
        // read/panic, sealed-ref/bind fault) or a timeout kill: those are
        // host-fault/CannotJudge outcomes, not test verification.
        let has_real_guest_attempt = verification.iter().any(|id| {
            records
                .get(id)
                .is_some_and(|record| record.attempts.iter().any(AttemptRecord::executed_guest))
        });
        if !has_real_guest_attempt {
            findings.push(
                "empty_tests_forbidden: no scenario/benchmark/judge verification stage \
                 recorded a real guest execution with complete evidence (all skipped, failed \
                 setup/wrapper before launch, host/pipe fault, timeout, or unexecuted \
                 http_judge placeholders)"
                    .to_string(),
            );
        }
    }
    findings
}

/// Run the full pipeline and produce the deterministic outcome summary.
#[allow(clippy::too_many_arguments)]
pub fn run_pipeline(
    ir: &GatePipelineIr,
    floor: &EffectiveTrustFloor,
    registry: &PluginRegistry,
    executor: &dyn StageExecutor,
    changed: &[String],
    changed_provided: bool,
    baseline: &BTreeMap<String, f64>,
    workspace: &Path,
) -> PipelineRunOutcome {
    run_pipeline_with_trusted_quorum_owners(
        ir,
        floor,
        registry,
        executor,
        changed,
        changed_provided,
        baseline,
        workspace,
        None,
    )
}

/// Run the full pipeline with an explicit base-anchored quorum trust set:
/// when `trusted_quorum_owners` is `Some`, only stages whose ids belong to
/// that base/trusted set may record quorum excusals for other stages. A
/// candidate-added aggregator stage therefore cannot excuse a failing base
/// stage even if it is accepted.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)] // wave scheduling plus serial/parallel execution and aggregation
pub fn run_pipeline_with_trusted_quorum_owners(
    ir: &GatePipelineIr,
    floor: &EffectiveTrustFloor,
    registry: &PluginRegistry,
    executor: &dyn StageExecutor,
    changed: &[String],
    changed_provided: bool,
    baseline: &BTreeMap<String, f64>,
    workspace: &Path,
    trusted_quorum_owners: Option<&BTreeSet<String>>,
) -> PipelineRunOutcome {
    let started = Instant::now();
    let waves = compute_waves(ir);

    // P1-5: seal every workspace scenario script eagerly with the same
    // confined-open + (dev,ino) + SHA-256 flow as executable plugins, before
    // any wave runs. The vault root stays alive until the run finishes (its
    // Drop removes the private snapshot tree).
    let scenario_vault = ScenarioSnapshotVault::new();
    let mut scenario_seals: BTreeMap<String, Result<SealedScript, String>> = BTreeMap::new();
    match &scenario_vault {
        Ok(vault) => {
            for stage in &ir.stages {
                if matches!(&stage.action, super::ir::StageActionIr::Scenario { .. }) {
                    let outcome = vault
                        .seal_scenario(workspace, scenario_path(stage))
                        .map_err(|err| err.to_string());
                    scenario_seals.insert(stage.id.clone(), outcome);
                }
            }
            // All scenario files are sealed; lock the vault root read-only.
            // Round 4 Fix 4: a lock/chmod failure is propagated through every
            // scenario seal (the same fail-closed channel as vault creation
            // failure) so affected stages settle CannotJudge (rc6) instead of
            // running against a vault whose root could not be locked.
            if let Err(lock_err) = vault.lock_root() {
                let message = format!("scenario snapshot vault lock failed: {lock_err}");
                for stage in &ir.stages {
                    if matches!(&stage.action, super::ir::StageActionIr::Scenario { .. }) {
                        scenario_seals.insert(stage.id.clone(), Err(message.clone()));
                    }
                }
            }
        }
        Err(err) => {
            for stage in &ir.stages {
                if matches!(&stage.action, super::ir::StageActionIr::Scenario { .. }) {
                    scenario_seals.insert(stage.id.clone(), Err(err.to_string()));
                }
            }
        }
    }

    // P1-7: inline quorum excusals recorded by accepted owners during waves.
    let quorum_excused: Arc<Mutex<BTreeSet<String>>> = Arc::new(Mutex::new(BTreeSet::new()));

    let ctx = RunContext {
        workspace,
        floor,
        registry,
        executor,
        changed,
        changed_provided,
        baseline,
        scenario_seals: &scenario_seals,
        quorum_excused: Arc::clone(&quorum_excused),
        trusted_quorum_owners,
        file_cache: WorkspaceFileCache::new(workspace),
    };

    let mut records: BTreeMap<String, StageRecord> = BTreeMap::new();

    for wave in &waves {
        // Dependency-halt decisions are made from already-settled earlier
        // waves (wave layering guarantees every dep is in a prior wave).
        let mut runnable: Vec<&String> = Vec::new();
        for id in wave {
            let stage = ir
                .stages
                .iter()
                .find(|s| &s.id == id)
                .expect("stage exists");
            let blocked_by = stage.depends_on.iter().find_map(|dep| {
                // Quorum members are adjudicated by the aggregator's inline
                // quorum settlement, not by the generic dependency-halt rule.
                if quorum_covers_stage(stage, dep) {
                    return None;
                }
                records
                    .get(dep)
                    .filter(|r| r.status.blocks_downstream())
                    .map(|r| (dep.clone(), r.status))
            });
            if let Some((dep, dep_status)) = blocked_by {
                let matched = matched_changed_paths(stage, changed);
                let mut record = StageRecord {
                    id: id.clone(),
                    kind: stage.kind.as_wire().to_string(),
                    status: StageStatus::SkippedDependency,
                    verdict: Some(StageStatus::SkippedDependency.code().to_string()),
                    reason: Some(format!(
                        "upstream stage `{dep}` ended as `{}`; dependency halt propagated",
                        dep_status.code()
                    )),
                    reasons: Vec::new(),
                    attempts: Vec::new(),
                    exit_code: None,
                    duration_ms: 0,
                    cache_key: String::new(),
                    matched_changed: matched,
                    stdout_preview: String::new(),
                    stderr_preview: String::new(),
                    timed_out: false,
                    metrics: Vec::new(),
                    trust_floor_violation: false,
                };
                record.reasons.push(PolicyReason {
                    combinator: "dag".to_string(),
                    verdict: StageVerdict::Rejected,
                    message: record.reason.clone().unwrap_or_default(),
                });
                records.insert(id.clone(), record);
            } else {
                runnable.push(id);
            }
        }

        // Serial stages first, in topo order within the wave.
        let mut parallel_ids: Vec<String> = Vec::new();
        for id in runnable {
            let stage = ir
                .stages
                .iter()
                .find(|s| &s.id == id)
                .expect("stage exists");
            if stage.concurrency == super::ir::Concurrency::Serial {
                let record = run_stage(stage, &ctx, &records);
                records.insert(id.clone(), record);
            } else {
                parallel_ids.push(id.clone());
            }
        }

        // Parallel stages on scoped threads. The shared records reference is
        // confined to this scope; `thread::scope` joins every worker before
        // the borrow ends, and quorum members always live in earlier waves.
        if !parallel_ids.is_empty() {
            let ctx_ref: &RunContext<'_> = &ctx;
            let records_ref: &BTreeMap<String, StageRecord> = &records;
            let mut joined: Vec<(String, StageRecord)> = Vec::new();
            thread::scope(|scope| {
                let mut handles = Vec::new();
                for id in &parallel_ids {
                    let stage = ir
                        .stages
                        .iter()
                        .find(|s| &s.id == id)
                        .expect("stage exists");
                    let handle = scope.spawn(move || run_stage(stage, ctx_ref, records_ref));
                    handles.push((id.clone(), handle));
                }
                for (id, handle) in handles {
                    let record = handle.join().unwrap_or_else(|_| StageRecord {
                        id: id.clone(),
                        kind: "unknown".to_string(),
                        status: StageStatus::CannotJudge,
                        verdict: Some("cannot_judge".to_string()),
                        reason: Some("stage worker thread panicked".to_string()),
                        reasons: Vec::new(),
                        attempts: Vec::new(),
                        exit_code: None,
                        duration_ms: 0,
                        cache_key: String::new(),
                        matched_changed: Vec::new(),
                        stdout_preview: String::new(),
                        stderr_preview: String::new(),
                        timed_out: false,
                        metrics: Vec::new(),
                        trust_floor_violation: false,
                    });
                    joined.push((id, record));
                }
            });
            let mut parallel_mutated_workspace = false;
            for (id, record) in joined {
                if record.attempts.iter().any(|attempt| attempt.guest_launched) {
                    parallel_mutated_workspace = true;
                }
                records.insert(id, record);
            }
            if parallel_mutated_workspace {
                ctx.file_cache.invalidate();
            }
        }
    }

    // Floor execution teeth against final records. Quorum excusals were
    // recorded strictly inline by accepted owners during the waves (no
    // retroactive re-tally).
    let floor_enforcement = floor_execution_findings(ir, floor, &records);
    let excused_members: BTreeSet<String> = ctx
        .quorum_excused
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();

    let mut counts = StageCounts::default();
    let mut stages_out: Vec<StageRecord> = Vec::with_capacity(ir.topo_order.len());
    let mut metrics_out: Vec<StageMetric> = Vec::new();
    for id in &ir.topo_order {
        let record = records
            .remove(id)
            .expect("every topo stage produced a record");
        counts.add(record.status);
        metrics_out.extend(record.metrics.clone());
        stages_out.push(record);
    }

    // Aggregate with inline quorum excusal. An excusal only covers a
    // dissenting member whose final class is Rejected / MetricRegression /
    // CannotJudge; a TrustViolation record (flag), MainRed, or
    // SkippedDependency can NEVER be excused. The member's true status and
    // counts are preserved in `stages`/`counts` regardless.
    let mut cannot_judge = 0usize;
    let mut hard_rejection = 0usize;
    for record in &stages_out {
        let excused = excused_members.contains(&record.id)
            && !record.trust_floor_violation
            && matches!(
                record.status,
                StageStatus::Rejected | StageStatus::MetricRegression | StageStatus::CannotJudge
            );
        match record.status {
            StageStatus::CannotJudge if !excused => cannot_judge += 1,
            // MainRed can never be quorum-excused.
            StageStatus::MainRed => hard_rejection += 1,
            StageStatus::Rejected
            | StageStatus::MetricRegression
            | StageStatus::SkippedDependency
                if !excused =>
            {
                hard_rejection += 1;
            }
            _ => {}
        }
    }

    let mut overall = if cannot_judge > 0 {
        PipelineOverall::CannotJudge
    } else if hard_rejection > 0 {
        PipelineOverall::Rejected
    } else {
        PipelineOverall::Passed
    };
    if !floor_enforcement.is_empty() && overall == PipelineOverall::Passed {
        overall = PipelineOverall::Rejected;
    }

    PipelineRunOutcome {
        schema_version: ir.schema_version,
        kind: "spawn_gate_pipeline_run",
        name: ir.name.clone(),
        version: ir.version,
        overall,
        counts,
        stages: stages_out,
        metrics: metrics_out,
        topo_order: ir.topo_order.clone(),
        floor_enforcement,
        duration_ms: started.elapsed().as_millis().try_into().unwrap_or(u64::MAX),
    }
}

/// Shared fail-closed pre-flight boundary executed IDENTICALLY by
/// `pipeline-plan` and `pipeline-run` before any dependency/change-trigger
/// skip or execution.
///
/// Order: (1) every stage's sandbox/timeout against the effective floor;
/// (2) the structural floor contract (mandatory unconditional static-audit
/// anchor and verification stage); (3) the explicit changed-input requirement
/// whenever the effective floor requires static audit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreflightError {
    /// A trust-floor/contract violation (CLI exit code 1).
    Trust(TrustViolation),
    /// `require_static_audit` is on but neither `--changed` nor
    /// `--changed-nul` was supplied (an explicitly supplied EMPTY file still
    /// counts as provided). CLI exit code 6 (`CannotJudge`).
    MissingChangedInput,
}

impl std::fmt::Display for PreflightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Trust(violation) => write!(f, "{violation}"),
            Self::MissingChangedInput => write!(
                f,
                "effective trust floor requires static audit but no --changed or \
                 --changed-nul change list was supplied; pass an explicit change file \
                 (an empty file supplies zero paths) so the audit can judge the change set"
            ),
        }
    }
}

impl std::error::Error for PreflightError {}

/// Run the shared pre-flight boundary.
///
/// # Errors
///
/// Returns the first [`PreflightError`]; callers map [`PreflightError::Trust`]
/// to exit 1 and [`PreflightError::MissingChangedInput`] to exit 6.
pub fn preflight_pipeline(
    ir: &GatePipelineIr,
    floor: &EffectiveTrustFloor,
    changed_provided: bool,
) -> Result<(), PreflightError> {
    // ALL per-stage floor checks up front — never after a change-trigger or
    // dependency skip.
    for stage in &ir.stages {
        floor
            .check_stage(&stage.id, stage.sandbox, stage.timeout_s)
            .map_err(PreflightError::Trust)?;
    }
    // Structural contract (audit anchor / verification stage), identical in
    // plan and run; change triggers can never bypass it.
    super::trust::validate_floor_contract(ir, floor).map_err(PreflightError::Trust)?;
    // The static-audit floor can only judge an explicit change set.
    if floor.require_static_audit && !changed_provided {
        return Err(PreflightError::MissingChangedInput);
    }
    Ok(())
}

/// Build the deterministic plan (without executing).
///
/// Runs the same shared pre-flight boundary as `pipeline-run`; the
/// `changed_provided` flag is the explicit `--changed`/`--changed-nul`
/// presence (an empty file counts as provided).
///
/// # Errors
///
/// Returns the first [`PreflightError`] when the pipeline fails the shared
/// floor/changed-input boundary.
pub fn build_plan(
    ir: &GatePipelineIr,
    floor: &EffectiveTrustFloor,
    changed: &[String],
    changed_provided: bool,
) -> Result<PipelinePlan, PreflightError> {
    preflight_pipeline(ir, floor, changed_provided)?;
    let waves = compute_waves(ir);
    let mut stages = Vec::with_capacity(ir.topo_order.len());
    for id in &ir.topo_order {
        let stage = ir
            .stages
            .iter()
            .find(|s| &s.id == id)
            .expect("stage exists");
        let matched = matched_changed_paths(stage, changed);
        let would_run = stage.when_changed.is_empty() || !matched.is_empty();
        let action = match &stage.action {
            super::ir::StageActionIr::Builtin { name } => format!("builtin:{name}"),
            super::ir::StageActionIr::Command { argv } => {
                format!("command:{}", argv.join(" "))
            }
            super::ir::StageActionIr::Scenario { path } => format!("scenario:{path}"),
            super::ir::StageActionIr::Plugin { plugin, args } => {
                format!("plugin:{plugin} [{}]", args.join(" "))
            }
        };
        stages.push(PlanStage {
            id: stage.id.clone(),
            kind: stage.kind.as_wire().to_string(),
            sandbox: stage.sandbox.as_wire().to_string(),
            timeout_s: stage.timeout_s,
            concurrency: stage.concurrency.as_wire().to_string(),
            depends_on: stage.depends_on.clone(),
            when_changed: stage.when_changed.clone(),
            would_run,
            matched_changed: matched,
            action,
            policy_kinds: stage
                .policy
                .iter()
                .map(|p| p.kind_wire().to_string())
                .collect(),
        });
    }
    let plugins = ir
        .plugins
        .iter()
        .map(|p| PlanPlugin {
            name: p.name.clone(),
            kind: p.kind.as_wire().to_string(),
            entrypoint: p.entrypoint.clone(),
            capabilities: p.capabilities.clone(),
            sha256: p.sha256.clone(),
        })
        .collect();
    Ok(PipelinePlan {
        schema_version: ir.schema_version,
        kind: "spawn_gate_pipeline_plan",
        name: ir.name.clone(),
        version: ir.version,
        trust_floor: floor.clone(),
        topo_order: ir.topo_order.clone(),
        waves,
        stages,
        plugins,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_semantics() {
        assert!(glob_match("src/**/*.rs", "src/a/b/c.rs"));
        assert!(glob_match("src/**", "src/a/b"));
        assert!(glob_match("src/*", "src/foo.rs"));
        assert!(!glob_match("src/*", "src/a/foo.rs"));
        assert!(glob_match("*.toml", "Cargo.toml"));
        assert!(!glob_match("*.toml", "crates/x/Cargo.toml"));
        assert!(glob_match("scripts/rsi/", "scripts/rsi/gate.sh"));
        assert!(glob_match(
            "crates/spawn-gate",
            "crates/spawn-gate/src/lib.rs"
        ));
        assert!(!glob_match(
            "crates/spawn-gate",
            "crates/spawn-cli/src/lib.rs"
        ));
        assert!(glob_match("a?c", "abc"));
        assert!(!glob_match("a?c", "ac"));
    }

    #[test]
    fn audit130_glob_rolling_rows_two_pointer_and_path_bounds() {
        // Two-pointer intra-segment wildcard matching stays correct on
        // backtracking-heavy patterns.
        assert!(segment_glob("*a*a*a*a*b", &format!("{}b", "a".repeat(64))));
        assert!(!segment_glob("*a*a*a*a*b", &"a".repeat(64)));
        assert!(segment_glob("a?c*", "abcdef"));
        assert!(!segment_glob("a?c*z", "abcdef"));

        // Rolling-row segment matching across many segments (no matrix).
        let segments: Vec<String> = (0..256).map(|i| format!("s{i}")).collect();
        let text = segments.join("/");
        let mut pattern_segments = segments.clone();
        pattern_segments[128] = "**".to_string();
        pattern_segments[130] = "s13*".to_string();
        let pattern = pattern_segments.join("/");
        assert!(glob_match(&pattern, &text));
        assert!(glob_match("**/**/a", "x/y/z/a"));
        assert!(glob_match("a/**/b", "a/b"));

        // Hard byte/segment bounds on declared relative paths/globs.
        let ok64: String = (0..64)
            .map(|i| format!("s{i}"))
            .collect::<Vec<_>>()
            .join("/");
        assert!(
            crate::framework::ir::validate_relative_safe_path(&ok64).is_ok(),
            "64 segments must stay allowed"
        );
        let bad65: String = (0..65)
            .map(|i| format!("s{i}"))
            .collect::<Vec<_>>()
            .join("/");
        assert!(
            crate::framework::ir::validate_relative_safe_path(&bad65).is_err(),
            "65 segments must be rejected"
        );
        assert!(
            crate::framework::ir::validate_relative_safe_path(&"a".repeat(4097)).is_err(),
            "4097-byte path must be rejected"
        );
        assert!(
            crate::framework::ir::validate_relative_safe_path(&"a".repeat(4096)).is_ok(),
            "4096-byte path must stay allowed"
        );
    }

    #[test]
    fn audit130_quorum_excusals_require_trusted_owner_when_base_anchored() {
        struct BuiltinOnlyExecutor;
        impl StageExecutor for BuiltinOnlyExecutor {
            fn execute(
                &self,
                _request: &StageExecRequest,
            ) -> Result<StageExecResult, crate::framework::plugin::StageExecError> {
                panic!("builtin-only pipeline must not invoke the executor");
            }
        }

        let json = r#"{
          "schema_version": 1, "name": "q", "version": 1,
          "trust_floor": {"protected_paths": [], "min_sandbox": "none",
            "require_static_audit": false, "forbid_empty_tests": false, "max_timeout_s": 100},
          "plugins": [], "policies": {},
          "stages": [
            {"id": "bad1", "kind": "build", "depends_on": [], "when_changed": [],
             "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
             "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "fail"}, "policy": []},
            {"id": "fake_ok", "kind": "build", "depends_on": [], "when_changed": [],
             "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
             "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "pass"}, "policy": []},
            {"id": "agg", "kind": "judge", "depends_on": ["bad1", "fake_ok"],
             "when_changed": [], "sandbox": "none", "timeout_s": 5,
             "concurrency": "serial", "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "pass"},
             "policy": [{"kind": "quorum", "required": 1, "stages": ["bad1", "fake_ok"]}]}
          ],
          "topo_order": ["bad1", "fake_ok", "agg"]
        }"#;
        let ir = crate::framework::ir::parse_pipeline_ir(json).expect("IR parses");
        let floor = EffectiveTrustFloor {
            protected_paths: vec![],
            min_sandbox: SandboxLevel::None,
            require_static_audit: false,
            forbid_empty_tests: false,
            max_timeout_s: 100,
            protected_path_sources: BTreeSet::new(),
        };
        let registry = PluginRegistry::empty();
        let executor = BuiltinOnlyExecutor;
        let workspace = std::env::temp_dir();
        let changed: Vec<String> = Vec::new();
        let baseline = BTreeMap::new();

        // Unrestricted library call: the candidate-added owner can excuse.
        let unrestricted = run_pipeline(
            &ir, &floor, &registry, &executor, &changed, false, &baseline, &workspace,
        );
        assert_eq!(unrestricted.overall, PipelineOverall::Passed);

        // Base-anchored trust set excludes candidate-added `agg`: its quorum
        // cannot excuse the failing base stage.
        let base_owners: BTreeSet<String> = ["bad1", "fake_ok"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let anchored = run_pipeline_with_trusted_quorum_owners(
            &ir,
            &floor,
            &registry,
            &executor,
            &changed,
            false,
            &baseline,
            &workspace,
            Some(&base_owners),
        );
        assert_eq!(
            anchored.overall,
            PipelineOverall::Rejected,
            "candidate-added quorum owner must not excuse base stage rejection"
        );
    }

    #[test]
    fn changed_nul_loading() {
        let dir = std::env::temp_dir().join(format!(
            "w4-dag-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("changed.nul");
        std::fs::write(&path, b"src/a.rs\0src/b.rs\0").unwrap();
        let loaded = load_changed_nul(Some(&path)).unwrap();
        assert_eq!(loaded, vec!["src/a.rs", "src/b.rs"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn strict_nul_parser_preserves_bytes_and_rejects_controls() {
        assert_eq!(
            parse_changed_nul_bytes(b"src/a.rs\0src/b.rs\0").unwrap(),
            vec!["src/a.rs", "src/b.rs"]
        );
        // Trailing NUL terminator yields no empty record.
        assert_eq!(parse_changed_nul_bytes(b"a\0").unwrap(), vec!["a"]);
        // CR embedded in a NUL record is rejected (no CR stripping).
        assert!(parse_changed_nul_bytes(b"src/a\r.rs\0").is_err());
        // LF embedded is rejected.
        assert!(parse_changed_nul_bytes(b"src/a\n.rs\0").is_err());
        // TAB / DEL rejected.
        assert!(parse_changed_nul_bytes(b"src/a\t.rs\0").is_err());
        assert!(parse_changed_nul_bytes(b"src/a\x7f.rs\0").is_err());
        // Invalid UTF-8 rejected (no lossy replacement).
        assert!(parse_changed_nul_bytes(b"src/a\xff.rs\0").is_err());
        // `..` traversal is accepted by the loader itself but flagged by the
        // static-audit matcher (see protected matcher tests).
        assert_eq!(
            parse_changed_nul_bytes(b"../etc/passwd\0").unwrap(),
            vec!["../etc/passwd"]
        );
    }

    #[test]
    fn line_parser_strips_crlf_only_in_line_mode() {
        assert_eq!(
            parse_changed_lines_bytes(b"src/a.rs\r\nsrc/b.rs\r\n").unwrap(),
            vec!["src/a.rs", "src/b.rs"]
        );
        assert_eq!(
            parse_changed_lines_bytes(b"docs/readme.md\n").unwrap(),
            vec!["docs/readme.md"]
        );
        // A bare CR in the middle of a record is preserved (only trailing CRLF
        // is stripped); strict control rejection belongs to NUL mode/audit.
        let parsed = parse_changed_lines_bytes(b"src/a\rb.rs\n").unwrap();
        assert_eq!(parsed, vec!["src/a\rb.rs"]);
    }

    #[test]
    fn direct_protected_matcher_uses_component_boundaries_and_globs() {
        // Directory-prefix rules with component boundaries.
        assert!(protected_rule_matches(
            "crates/spawn-gate",
            "crates/spawn-gate/src/lib.rs"
        ));
        assert!(protected_rule_matches(
            "crates/spawn-gate/",
            "crates/spawn-gate/src/lib.rs"
        ));
        assert!(!protected_rule_matches(
            "crates/spawn-gate",
            "crates/spawn-gate-evil/src/lib.rs"
        ));
        // Exact file rule.
        assert!(protected_rule_matches("Cargo.toml", "Cargo.toml"));
        assert!(!protected_rule_matches("Cargo.toml", "Cargo.toml.bak"));
        // Segment globs.
        assert!(protected_rule_matches(
            "crates/**/Cargo.toml",
            "crates/spawn-gate/Cargo.toml"
        ));
        assert!(protected_rule_matches(
            "crates/**/Cargo.toml",
            "crates/Cargo.toml"
        ));
        assert!(!protected_rule_matches(
            "crates/**/Cargo.toml",
            "crates/spawn-gate/src/lib.rs"
        ));
        // Traversal candidates never match a positive rule (normalization
        // returns None -> false); the audit layer reports them as unsafe.
        assert!(!protected_rule_matches("crates/", "../crates/x.rs"));
    }

    #[test]
    fn audit_changed_paths_direct_enforcement_and_unsafe_candidates() {
        let rules = vec!["scripts/rsi/".to_string(), "Cargo.toml".to_string()];
        let violation = audit_changed_paths(&rules, &["scripts/rsi/gate.sh".to_string()]).unwrap();
        let violation = violation.expect("protected touch detected");
        assert_eq!(violation.reason, "candidate touches protected paths");
        assert_eq!(violation.paths, vec!["scripts/rsi/gate.sh"]);

        assert!(
            audit_changed_paths(&rules, &["src/main.rs".to_string()])
                .unwrap()
                .is_none()
        );

        // Traversal candidate -> hard error (fail closed).
        assert!(audit_changed_paths(&rules, &["../etc/passwd".to_string()]).is_err());

        // Build-time and cache-dir guards retained.
        let build = audit_changed_paths(&rules, &["crates/x/build.rs".to_string()])
            .unwrap()
            .expect("build.rs flagged");
        assert!(build.reason.contains("build-time"));
        let planted = audit_changed_paths(&rules, &["node_modules/pkg/index.js".to_string()])
            .unwrap()
            .expect("node_modules flagged");
        assert!(planted.reason.contains("node_modules"));
    }

    #[test]
    fn cache_key_tracks_glob_expanded_file_bytes() {
        let dir = std::env::temp_dir().join(format!(
            "w4-cache-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join("crates/spawn-gate")).unwrap();
        let manifest = dir.join("crates/spawn-gate/Cargo.toml");
        std::fs::write(&manifest, b"[package]\nname = \"v1\"\n").unwrap();

        let ir_json = r#"{
          "schema_version": 1, "name": "cache", "version": 1,
          "trust_floor": {"protected_paths": [], "min_sandbox": "none",
            "require_static_audit": false, "forbid_empty_tests": false, "max_timeout_s": 100},
          "plugins": [], "policies": {},
          "stages": [
            {"id": "s", "kind": "build", "depends_on": [], "when_changed": [],
             "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
             "cache_inputs": ["crates/**/Cargo.toml"], "env": {},
             "action": {"kind": "builtin", "name": "pass"}, "policy": []}
          ],
          "topo_order": ["s"]
        }"#;
        let ir = crate::framework::ir::parse_pipeline_ir(ir_json).unwrap();
        let stage = &ir.stages[0];
        let floor = EffectiveTrustFloor {
            protected_paths: vec![],
            min_sandbox: SandboxLevel::None,
            require_static_audit: false,
            forbid_empty_tests: false,
            max_timeout_s: 100,
            protected_path_sources: BTreeSet::new(),
        };
        let key_v1 = compute_stage_cache_key(stage, "builtin:pass", &floor, &[], &dir).unwrap();
        // Changing a matched glob file's bytes changes the key.
        std::fs::write(&manifest, b"[package]\nname = \"v2-changed\"\n").unwrap();
        let key_v2 = compute_stage_cache_key(stage, "builtin:pass", &floor, &[], &dir).unwrap();
        assert_ne!(key_v1, key_v2);

        // Adding an unrelated file does not change the key.
        std::fs::write(dir.join("crates/spawn-gate/other.txt"), b"unrelated").unwrap();
        let key_v2_again =
            compute_stage_cache_key(stage, "builtin:pass", &floor, &[], &dir).unwrap();
        assert_eq!(key_v2, key_v2_again);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn waves_respect_dependencies() {
        let json = r#"{
          "schema_version": 1, "name": "w", "version": 1,
          "trust_floor": {"protected_paths": [], "min_sandbox": "none",
            "require_static_audit": false, "forbid_empty_tests": false, "max_timeout_s": 100},
          "plugins": [], "policies": {},
          "stages": [
            {"id": "a", "kind": "build", "depends_on": [], "when_changed": [],
             "sandbox": "none", "timeout_s": 5, "concurrency": "parallel",
             "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "pass"}, "policy": []},
            {"id": "b", "kind": "build", "depends_on": ["a"], "when_changed": [],
             "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
             "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "pass"}, "policy": []},
            {"id": "c", "kind": "judge", "depends_on": ["a"], "when_changed": [],
             "sandbox": "none", "timeout_s": 5, "concurrency": "parallel",
             "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "pass"}, "policy": []}
          ],
          "topo_order": ["a", "b", "c"]
        }"#;
        let ir = crate::framework::ir::parse_pipeline_ir(json).unwrap();
        let waves = compute_waves(&ir);
        assert_eq!(waves[0], vec!["a"]);
        assert!(waves[1].contains(&"b".to_string()));
        assert!(waves[1].contains(&"c".to_string()));
    }

    #[test]
    fn normalized_rule_matching_handles_uncanny_spellings() {
        // Component normalization defeats `./`, `//`, and `./` segments.
        assert!(rule_matches_path(
            "crates/spawn-gate",
            "./crates/spawn-gate/src/lib.rs"
        ));
        assert!(rule_matches_path(
            "crates/spawn-gate",
            "crates//spawn-gate/src/lib.rs"
        ));
        assert!(rule_matches_path(
            "crates/spawn-gate",
            "crates/./spawn-gate/x.rs"
        ));
        assert!(rule_matches_path(
            "crates/**/Cargo.toml",
            "./crates/spawn-gate/Cargo.toml"
        ));
        assert!(rule_matches_path("scripts/rsi/", "scripts/rsi/gate.sh"));
        // Traversal/absolute/control candidates never match.
        assert!(!rule_matches_path("crates/", "../crates/x.rs"));
        assert!(!rule_matches_path("crates/", "/crates/x.rs"));
        // Sibling-prefix confusion still rejected on component boundaries.
        assert!(!rule_matches_path(
            "crates/spawn-gate",
            "crates/spawn-gate-evil/x.rs"
        ));
        // Built-in guards see normalized forms.
        assert!(is_build_script_or_cargo_config("./crates/x/build.rs"));
        assert!(is_build_script_or_cargo_config(".cargo/config.toml"));
        assert!(is_planted_cache_dir("./node_modules/pkg/index.js"));
        assert!(is_planted_cache_dir("crates/x/target/debug/foo"));
        assert!(!is_planted_cache_dir("crates/spawn-gate/src/lib.rs"));
    }

    #[test]
    fn preflight_changed_input_boundary_matches_audit_flag() {
        let json = r#"{
          "schema_version": 1, "name": "pf", "version": 1,
          "trust_floor": {"protected_paths": [], "min_sandbox": "none",
            "require_static_audit": true, "forbid_empty_tests": false, "max_timeout_s": 100},
          "plugins": [], "policies": {},
          "stages": [
            {"id": "audit", "kind": "static_audit", "depends_on": [], "when_changed": [],
             "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
             "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "static_audit"}, "policy": []}
          ],
          "topo_order": ["audit"]
        }"#;
        let ir = crate::framework::ir::parse_pipeline_ir(json).unwrap();
        let audit_floor = EffectiveTrustFloor {
            protected_paths: vec![],
            min_sandbox: SandboxLevel::None,
            require_static_audit: true,
            forbid_empty_tests: false,
            max_timeout_s: 100,
            protected_path_sources: BTreeSet::new(),
        };
        assert!(matches!(
            preflight_pipeline(&ir, &audit_floor, false),
            Err(PreflightError::MissingChangedInput)
        ));
        // An explicitly supplied empty file sets provided=true.
        assert!(preflight_pipeline(&ir, &audit_floor, true).is_ok());

        let loose_floor = EffectiveTrustFloor {
            require_static_audit: false,
            ..audit_floor
        };
        assert!(preflight_pipeline(&ir, &loose_floor, false).is_ok());
    }

    #[test]
    fn r4_terminal_cache_guard_components_match_directory_itself() {
        // Round 4 Fix 2: the built-in build/cache guards must match the
        // protected component at EVERY position, including the FINAL
        // component when the changed path IS the directory/file itself.
        assert!(is_build_script_or_cargo_config("build.rs"));
        assert!(is_build_script_or_cargo_config("nested/build.rs"));
        assert!(is_build_script_or_cargo_config("a/b/build.rs"));
        assert!(is_build_script_or_cargo_config(".cargo"));
        assert!(is_build_script_or_cargo_config("nested/.cargo"));
        assert!(is_build_script_or_cargo_config("nested/.cargo/config.toml"));
        assert!(is_build_script_or_cargo_config(".cargo/config.toml"));

        assert!(is_planted_cache_dir("node_modules"));
        assert!(is_planted_cache_dir("target"));
        assert!(is_planted_cache_dir("nested/node_modules"));
        assert!(is_planted_cache_dir("nested/target"));
        assert!(is_planted_cache_dir("nested/node_modules/pkg/index.js"));
        assert!(is_planted_cache_dir("nested/target/debug/foo"));
        assert!(is_planted_cache_dir("node_modules/pkg/index.js"));

        // Component-exact matching must not hit sibling-prefix names.
        assert!(!is_planted_cache_dir("target.rs"));
        assert!(!is_planted_cache_dir("src/target.rs"));
        assert!(!is_planted_cache_dir("node_modules_backup/x"));
        assert!(!is_planted_cache_dir("my-target-dir/x"));
        assert!(!is_build_script_or_cargo_config("build.rs.bak"));
        assert!(!is_build_script_or_cargo_config("mybuild.rs"));
        assert!(!is_build_script_or_cargo_config("cargo-config.toml"));
    }

    #[test]
    fn r4_attempt_executed_guest_classification() {
        let real = AttemptRecord {
            attempt: 1,
            exit_code: 0,
            timed_out: false,
            duration_ms: 10,
            host_fault: false,
            guest_launched: true,
        };
        assert!(real.executed_guest());

        let wrapper_fault = AttemptRecord {
            host_fault: true,
            ..real.clone()
        };
        assert!(!wrapper_fault.executed_guest());

        // An in-process builtin (or HTTP judge placeholder) never launches a
        // guest and must not satisfy forbid_empty_tests.
        let builtin = AttemptRecord {
            guest_launched: false,
            ..real.clone()
        };
        assert!(!builtin.executed_guest());

        let timed_out = AttemptRecord {
            timed_out: true,
            ..real.clone()
        };
        assert!(!timed_out.executed_guest());

        let both = AttemptRecord {
            host_fault: true,
            timed_out: true,
            ..real
        };
        assert!(!both.executed_guest());
    }

    fn dummy_judge_record(id: &str, attempts: Vec<AttemptRecord>) -> StageRecord {
        StageRecord {
            id: id.to_string(),
            kind: "judge".to_string(),
            status: StageStatus::CannotJudge,
            verdict: Some("cannot_judge".to_string()),
            reason: None,
            reasons: Vec::new(),
            attempts,
            exit_code: None,
            duration_ms: 0,
            cache_key: String::new(),
            matched_changed: Vec::new(),
            stdout_preview: String::new(),
            stderr_preview: String::new(),
            timed_out: false,
            metrics: Vec::new(),
            trust_floor_violation: false,
        }
    }

    fn r4_empty_tests_floor_ir() -> GatePipelineIr {
        let json = r#"{
          "schema_version": 1, "name": "r4-floor", "version": 1,
          "trust_floor": {"protected_paths": [], "min_sandbox": "none",
            "require_static_audit": false, "forbid_empty_tests": true, "max_timeout_s": 100},
          "plugins": [], "policies": {},
          "stages": [
            {"id": "j", "kind": "judge", "depends_on": [], "when_changed": [],
             "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
             "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "pass"}, "policy": []}
          ],
          "topo_order": ["j"]
        }"#;
        crate::framework::ir::parse_pipeline_ir(json).expect("floor IR parses")
    }

    #[test]
    fn r4_forbid_empty_tests_counts_only_real_guest_attempts() {
        let ir = r4_empty_tests_floor_ir();
        let floor = EffectiveTrustFloor {
            protected_paths: vec![],
            min_sandbox: SandboxLevel::None,
            require_static_audit: false,
            forbid_empty_tests: true,
            max_timeout_s: 100,
            protected_path_sources: BTreeSet::new(),
        };

        // A pre-guest wrapper/host fault attempt must NOT satisfy the floor.
        let host_fault_attempt = AttemptRecord {
            attempt: 1,
            exit_code: 1,
            timed_out: false,
            duration_ms: 3,
            host_fault: true,
            guest_launched: true,
        };
        let mut records = BTreeMap::new();
        records.insert(
            "j".to_string(),
            dummy_judge_record("j", vec![host_fault_attempt]),
        );
        let findings = floor_execution_findings(&ir, &floor, &records);
        assert!(
            findings.iter().any(|f| f.contains("empty_tests_forbidden")),
            "host-fault-only attempt must trip empty_tests_forbidden: {findings:?}"
        );

        // A timeout kill is also not complete guest evidence.
        let timeout_attempt = AttemptRecord {
            attempt: 1,
            exit_code: 137,
            timed_out: true,
            duration_ms: 1000,
            host_fault: false,
            guest_launched: true,
        };
        let mut records = BTreeMap::new();
        records.insert(
            "j".to_string(),
            dummy_judge_record("j", vec![timeout_attempt]),
        );
        let findings = floor_execution_findings(&ir, &floor, &records);
        assert!(
            findings.iter().any(|f| f.contains("empty_tests_forbidden")),
            "timeout-only attempt must trip empty_tests_forbidden: {findings:?}"
        );

        // A real guest attempt (even a non-zero exit) satisfies the floor.
        let real_attempt = AttemptRecord {
            attempt: 1,
            exit_code: 1,
            timed_out: false,
            duration_ms: 42,
            host_fault: false,
            guest_launched: true,
        };
        let mut records = BTreeMap::new();
        records.insert("j".to_string(), dummy_judge_record("j", vec![real_attempt]));
        let findings = floor_execution_findings(&ir, &floor, &records);
        assert!(
            !findings.iter().any(|f| f.contains("empty_tests_forbidden")),
            "a real guest attempt must satisfy forbid_empty_tests: {findings:?}"
        );
    }

    /// Short canonical root for the special-entry (FIFO/socket/symlink)
    /// fixture tree that hosts `sock.sock`. The ADR-012 hardened CI uses a
    /// `TMPDIR` of at least 90 bytes; rooting
    /// `w4-dag-special-<pid>-<nanos>/sock.sock` under that deep spelling
    /// would exceed the 108-byte `sockaddr_un.sun_path` budget and make
    /// `UnixListener::bind` panic with the SUN_LEN path-length error. Prefer
    /// canonical `/tmp` and fall back to the ambient temp directory where
    /// `/tmp` is unavailable; canonical spelling keeps the
    /// `sha256_confined_rel` containment check aligned.
    fn short_test_temp_root() -> PathBuf {
        let candidate = if Path::new("/tmp").is_dir() {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        std::fs::canonicalize(&candidate).unwrap_or(candidate)
    }

    /// RAII cleanup for the special-entry fixture directory. The guard is
    /// returned by [`exclusive_dag_test_dir`] immediately after the atomic
    /// exclusive `0o700` creation, before any fixture write or
    /// `UnixListener::bind`; it removes the whole tree on scope exit and on
    /// panic.
    struct DagTempDirGuard(PathBuf);

    impl AsRef<Path> for DagTempDirGuard {
        fn as_ref(&self) -> &Path {
            &self.0
        }
    }

    impl std::ops::Deref for DagTempDirGuard {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl std::fmt::Debug for DagTempDirGuard {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_tuple("DagTempDirGuard").field(&self.0).finish()
        }
    }

    impl Drop for DagTempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Compact unpredictable entropy for exclusive scratch names (mixes
    /// monotonic time, pid, retry attempt and a stack address). The security
    /// boundary is the atomic exclusive `mkdir` in
    /// [`exclusive_dag_test_dir`]; the suffix only defeats name squatting and
    /// makes collisions rare.
    #[allow(clippy::cast_possible_truncation)] // only the low 32 entropy bits are needed
    fn dag_exclusive_entropy(attempt: u64) -> u32 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let stack_marker = 0u8;
        let mut hasher = DefaultHasher::new();
        nanos.hash(&mut hasher);
        std::process::id().hash(&mut hasher);
        attempt.hash(&mut hasher);
        (std::ptr::addr_of!(stack_marker) as usize).hash(&mut hasher);
        hasher.finish() as u32
    }

    /// Atomically create the `w4-dag-special-<pid>-<nanos>-<entropy8>`
    /// fixture directory under [`short_test_temp_root`] with exclusive
    /// `DirBuilder::create` and mode `0o700`. A predictable shared-`/tmp`
    /// name can never be reused or hijacked by a pre-existing directory or
    /// symlink: `AlreadyExists` retries with fresh entropy (bounded to 64),
    /// every other error panics fail-closed, and the resulting mode is
    /// verified with `symlink_metadata` plus an explicit `set_permissions`
    /// when needed. `create_dir_all` is never used for this shared-`/tmp`
    /// scratch. The returned guard owns the directory before the caller
    /// writes fixtures or binds `sock.sock`.
    fn exclusive_dag_test_dir() -> DagTempDirGuard {
        let root = short_test_temp_root();
        let prefix = format!(
            "w4-dag-special-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let mut attempt = 0u64;
        loop {
            let candidate = root.join(format!("{prefix}-{:08x}", dag_exclusive_entropy(attempt)));
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&candidate) {
                Ok(()) => {
                    // Construct RAII cleanup owner immediately before any fallible checks.
                    let guard = DagTempDirGuard(candidate);
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let metadata = std::fs::symlink_metadata(&guard.0)
                            .expect("symlink_metadata on the freshly created dag test dir");
                        assert!(
                            metadata.file_type().is_dir(),
                            "exclusive dag test path is not a directory: {}",
                            guard.0.display()
                        );
                        if metadata.permissions().mode() & 0o777 != 0o700 {
                            std::fs::set_permissions(&guard.0, PermissionsExt::from_mode(0o700))
                                .expect("force mode 0o700 on exclusive dag test dir");
                        }
                    }
                    return guard;
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    attempt += 1;
                    assert!(
                        attempt < 64,
                        "exclusive dag test dir name kept colliding under {} after 64 retries",
                        root.display()
                    );
                }
                Err(error) => panic!(
                    "exclusive 0o700 dag test dir create failed at {}: {error}",
                    candidate.display()
                ),
            }
        }
    }

    #[test]
    fn r4_cache_walk_skips_fifo_socket_and_symlink() {
        use std::os::unix::net::UnixListener;
        // The guard is returned immediately after the atomic exclusive 0o700
        // creation, before any fixture write or socket bind; it removes the
        // tree on scope exit and on panic. The explicit remove_dir_all at the
        // end stays as the normal path.
        let dir = exclusive_dag_test_dir();
        std::fs::write(dir.join("keep.txt"), b"cache-me").unwrap();
        // FIFO (never opened by a writer; the walk must lstat-skip it).
        let mkfifo = std::process::Command::new("mkfifo")
            .arg(dir.join("pipe.fifo"))
            .status();
        if let Ok(status) = mkfifo {
            assert!(status.success(), "mkfifo failed: {status}");
        }
        // Unix socket.
        let _sock = UnixListener::bind(dir.join("sock.sock")).expect("bind unix socket");
        // Symlink to the regular file (must not be followed/enqueued).
        std::os::unix::fs::symlink(dir.join("keep.txt"), dir.join("link.txt")).unwrap();

        let files = collect_workspace_files(&dir).expect("walk succeeds");
        assert_eq!(
            files,
            vec!["keep.txt".to_string()],
            "special entries skipped: {files:?}"
        );

        // The confined hash helper rejects the FIFO/socket rather than
        // opening them (which would block on the FIFO).
        assert!(sha256_confined_rel(&dir, "pipe.fifo").is_err());
        assert!(sha256_confined_rel(&dir, "sock.sock").is_err());
        let digest = sha256_confined_rel(&dir, "keep.txt").expect("regular file hashes");
        assert_eq!(digest, sha256_hex(b"cache-me"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod audit47_dag_tests {
    use super::*;
    use crate::framework::ir::StageActionIr;
    use crate::framework::{Concurrency, StageKind};
    use std::fs;

    fn scenario_stage(path: &str) -> StageDefIr {
        StageDefIr {
            id: "s1".to_string(),
            kind: StageKind::Scenario,
            depends_on: Vec::new(),
            when_changed: Vec::new(),
            sandbox: SandboxLevel::None,
            timeout_s: 10,
            concurrency: Concurrency::Serial,
            cache_inputs: Vec::new(),
            env: BTreeMap::new(),
            action: StageActionIr::Scenario {
                path: path.to_string(),
            },
            policy: Vec::new(),
            paired_ab: None,
        }
    }

    #[test]
    fn gt13_scenario_fingerprint_uses_full_sha256() {
        let path = audit47_tmp("gt13-scn");
        fs::create_dir_all(&path).unwrap();
        let snapshot = path.join("snap.sh");
        fs::write(&snapshot, b"#!/bin/sh\n").unwrap();
        let sha_a = format!("{}0000000000000000", "a".repeat(48));
        let sha_b = format!("{}0000000000000000", "b".repeat(48));
        assert_eq!(sha_a.len(), 64);
        let registry = PluginRegistry::empty();
        let mut seals = BTreeMap::new();
        seals.insert(
            "s1".to_string(),
            Ok(SealedScript {
                snapshot_path: snapshot.clone(),
                logical_path: path.join("scenario.sh"),
                sha256: sha_a.clone(),
                dev: 0,
                ino: 0,
                sh_flags: None,
            }),
        );
        let action_a = resolve_action(&scenario_stage("scenario.sh"), &path, &registry, &seals)
            .expect("resolves");
        seals.insert(
            "s1".to_string(),
            Ok(SealedScript {
                snapshot_path: snapshot,
                logical_path: path.join("scenario.sh"),
                sha256: sha_b,
                dev: 0,
                ino: 0,
                sh_flags: None,
            }),
        );
        let action_b = resolve_action(&scenario_stage("scenario.sh"), &path, &registry, &seals)
            .expect("resolves");
        assert!(
            action_a.fingerprint.contains(&sha_a),
            "fingerprint must include full 64-char SHA: {}",
            action_a.fingerprint
        );
        assert_ne!(action_a.fingerprint, action_b.fingerprint);
        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn audit141_dag_cache_skips_git_and_root_target_and_shares_hashes() {
        let dir = audit47_tmp("p0-4-cache");
        fs::create_dir_all(dir.join(".git/objects")).unwrap();
        fs::write(dir.join(".git/objects/obj"), b"git-obj").unwrap();
        fs::create_dir_all(dir.join("target/debug")).unwrap();
        fs::write(dir.join("target/debug/out.rs"), b"generated").unwrap();
        fs::create_dir_all(dir.join("crates/a/target")).unwrap();
        fs::write(dir.join("crates/a/target/kept.rs"), b"nested").unwrap();
        fs::write(dir.join("src.rs"), b"pub fn x() {}\n").unwrap();

        let files = collect_workspace_files(&dir).expect("walk skips .git and root target");
        assert!(files.contains(&"src.rs".to_string()));
        assert!(files.contains(&"crates/a/target/kept.rs".to_string()));
        assert!(!files.iter().any(|p| p.starts_with(".git/")));
        assert!(!files.iter().any(|p| p.starts_with("target/")));

        // Explicit `target/**` pattern still reaches root `target/`.
        let cache = WorkspaceFileCache::new(&dir);
        let explicit = cache
            .expand_cache_inputs(&["target/**".to_string()])
            .expect("explicit target pattern walks root target");
        assert_eq!(explicit[0].matches.len(), 1);
        assert_eq!(explicit[0].matches[0].path, "target/debug/out.rs");

        // Unicode-scalar `?` matching works without heap allocation.
        assert!(segment_glob("a?c", "a中c"));
        assert!(!segment_glob("a?c", "a中x"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit150_p1_4_workspace_file_cache_invalidates_after_workspace_mutating_stage() {
        struct MutatingExecutor {
            payload: &'static str,
        }

        impl StageExecutor for MutatingExecutor {
            fn execute(
                &self,
                request: &StageExecRequest,
            ) -> Result<StageExecResult, super::super::plugin::StageExecError> {
                if request.argv.first().map(String::as_str) == Some("write-artifact") {
                    let generated = request.work_dir.join("generated");
                    fs::create_dir_all(&generated).unwrap();
                    fs::write(generated.join("out.txt"), self.payload).unwrap();
                }
                Ok(StageExecResult {
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: String::new(),
                    timed_out: false,
                    duration_ms: 1,
                    truncated: false,
                    host_fault: false,
                })
            }
        }

        let make_ir = |s1_cmd: &str| {
            let json = format!(
                r#"{{
                  "schema_version": 1, "name": "cache-invalidate", "version": 1,
                  "trust_floor": {{"protected_paths": [], "min_sandbox": "none",
                    "require_static_audit": false, "forbid_empty_tests": false, "max_timeout_s": 3600}},
                  "plugins": [], "policies": {{}},
                  "stages": [
                    {{"id": "s1", "kind": "build", "depends_on": [], "when_changed": [],
                     "sandbox": "none", "timeout_s": 30, "concurrency": "serial",
                     "cache_inputs": ["src/**"], "env": {{}},
                     "action": {{"kind": "command", "argv": ["{s1_cmd}"]}}, "policy": []}},
                    {{"id": "s2", "kind": "build", "depends_on": ["s1"], "when_changed": [],
                     "sandbox": "none", "timeout_s": 30, "concurrency": "serial",
                     "cache_inputs": ["generated/**"], "env": {{}},
                     "action": {{"kind": "command", "argv": ["consume-artifact"]}}, "policy": []}}
                  ],
                  "topo_order": ["s1", "s2"]
                }}"#
            );
            crate::framework::ir::parse_pipeline_ir(&json).expect("valid IR")
        };

        let dir = audit47_tmp("p1-4-cache-invalidate");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/a.rs"), b"pub fn a() {}\n").unwrap();

        let ir = make_ir("write-artifact");
        let floor = EffectiveTrustFloor {
            protected_paths: vec![],
            protected_path_sources: BTreeSet::new(),
            min_sandbox: SandboxLevel::None,
            require_static_audit: false,
            forbid_empty_tests: false,
            max_timeout_s: 3600,
        };
        let registry = PluginRegistry::empty();
        let baseline = BTreeMap::new();

        // Run 1: stage 1 creates `generated/out.txt` with "v1"; stage 2 must
        // observe it (after cache invalidation) in its cache_key.
        let out_v1 = run_pipeline(
            &ir,
            &floor,
            &registry,
            &MutatingExecutor { payload: "v1" },
            &[],
            true,
            &baseline,
            &dir,
        );
        let key_v1 = out_v1
            .stages
            .iter()
            .find(|s| s.id == "s2")
            .unwrap()
            .cache_key
            .clone();

        // Run 2: stage 1 overwrites `generated/out.txt` with "v2"; stage 2's
        // cache_key must change to reflect the mutated file.
        let out_v2 = run_pipeline(
            &ir,
            &floor,
            &registry,
            &MutatingExecutor { payload: "v2" },
            &[],
            true,
            &baseline,
            &dir,
        );
        let key_v2 = out_v2
            .stages
            .iter()
            .find(|s| s.id == "s2")
            .unwrap()
            .cache_key
            .clone();

        // Run 3: fresh workspace where `s1` does NOT create `generated/out.txt`.
        let dir_empty = audit47_tmp("p1-4-cache-empty");
        fs::create_dir_all(dir_empty.join("src")).unwrap();
        fs::write(dir_empty.join("src/a.rs"), b"pub fn a() {}\n").unwrap();
        let ir_noop = make_ir("noop");
        let out_empty = run_pipeline(
            &ir_noop,
            &floor,
            &registry,
            &MutatingExecutor { payload: "unused" },
            &[],
            true,
            &baseline,
            &dir_empty,
        );
        let key_empty = out_empty
            .stages
            .iter()
            .find(|s| s.id == "s2")
            .unwrap()
            .cache_key
            .clone();

        assert_ne!(
            key_v1, key_empty,
            "stage 2 cache_key must reflect newly created file from stage 1"
        );
        assert_ne!(
            key_v1, key_v2,
            "stage 2 cache_key must reflect modified file from stage 1"
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir_empty);
    }

    #[test]
    fn audit150_p2_4_independent_git_and_root_target_cache_and_nested_git() {
        assert_eq!(
            patterns_need_git_or_root_target(&["target/**".to_string()]),
            (false, true)
        );
        assert_eq!(
            patterns_need_git_or_root_target(&["crates/a/.git/**".to_string()]),
            (true, false)
        );
        assert_eq!(
            patterns_need_git_or_root_target(&["src/**".to_string()]),
            (false, false)
        );

        let dir = audit47_tmp("p2-4-independent-cache");
        fs::create_dir_all(dir.join(".git/objects")).unwrap();
        fs::write(dir.join(".git/objects/obj"), b"root-git").unwrap();
        fs::create_dir_all(dir.join("target/debug")).unwrap();
        fs::write(dir.join("target/debug/out.rs"), b"root-target").unwrap();
        fs::create_dir_all(dir.join("crates/a/.git")).unwrap();
        fs::write(dir.join("crates/a/.git/HEAD"), b"ref: refs/heads/main\n").unwrap();

        let cache = WorkspaceFileCache::new(&dir);

        // `target/**` enumerates root `target/` WITHOUT enumerating `.git/`.
        let target_files = cache
            .files_for(&["target/**".to_string()])
            .expect("target files");
        assert!(target_files.iter().any(|p| p == "target/debug/out.rs"));
        assert!(
            !target_files.iter().any(|p| p.contains(".git")),
            "target/** must not force .git enumeration: {target_files:?}"
        );

        // `crates/a/.git/**` enumerates nested `.git/` WITHOUT enumerating root `target/`.
        let nested_git_files = cache
            .files_for(&["crates/a/.git/**".to_string()])
            .expect("nested git files");
        assert!(nested_git_files.iter().any(|p| p == "crates/a/.git/HEAD"));
        assert!(
            !nested_git_files.iter().any(|p| p.starts_with("target/")),
            "crates/a/.git/** must not force root target enumeration: {nested_git_files:?}"
        );
        let expanded = cache
            .expand_cache_inputs(&["crates/a/.git/**".to_string()])
            .expect("expand nested .git");
        assert_eq!(expanded[0].matches.len(), 1);
        assert_eq!(expanded[0].matches[0].path, "crates/a/.git/HEAD");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit167_p2_1_workspace_file_cache_generation_guards_against_stale_insert() {
        let dir = audit47_tmp("audit167-p2-1-cache-gen");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/a.rs"), b"v1\n").unwrap();

        let cache = WorkspaceFileCache::new(&dir);
        let h1 = cache.hash_file("src/a.rs").expect("hash v1");
        let files1 = cache.files_for(&["src/**".to_string()]).expect("files v1");
        assert_eq!(files1.as_ref(), &["src/a.rs".to_string()]);

        // Capture generation before invalidation and verify invalidate bumps it
        // and clears cached entries so subsequent reads see updated state.
        let gen_before = cache.state.lock().unwrap().generation;
        fs::write(dir.join("src/a.rs"), b"v2-updated\n").unwrap();
        fs::write(dir.join("src/b.rs"), b"new\n").unwrap();
        cache.invalidate();
        let gen_after = cache.state.lock().unwrap().generation;
        assert_eq!(gen_after, gen_before.wrapping_add(1));

        // Simulate a stale writer that captured `gen_before` before `invalidate()`
        // and attempts to insert after `invalidate()`: guard must reject it.
        {
            let mut guard = cache.state.lock().unwrap();
            if guard.generation == gen_before {
                guard.file_hashes.insert("src/a.rs".to_string(), h1.clone());
            }
            assert!(
                !guard.file_hashes.contains_key("src/a.rs"),
                "stale generation must not insert old hash"
            );
        }

        let h2 = cache.hash_file("src/a.rs").expect("hash v2");
        assert_ne!(h1, h2, "post-invalidation hash must reflect updated file");
        let files2 = cache.files_for(&["src/**".to_string()]).expect("files v2");
        assert_eq!(
            files2.as_ref(),
            &["src/a.rs".to_string(), "src/b.rs".to_string()]
        );

        // Concurrent reader + invalidator stress test: after final write +
        // invalidate, cache must always serve the latest digest.
        std::thread::scope(|s| {
            let cache_ref = &cache;
            let reader = s.spawn(move || {
                for _ in 0..32 {
                    let _ = cache_ref.files_for(&["src/**".to_string()]);
                    let _ = cache_ref.hash_file("src/a.rs");
                }
            });
            for idx in 0..16 {
                fs::write(dir.join("src/a.rs"), format!("iter-{idx}\n")).unwrap();
                cache_ref.invalidate();
            }
            reader.join().unwrap();
        });
        fs::write(dir.join("src/a.rs"), b"final-version\n").unwrap();
        cache.invalidate();
        let h_final = cache.hash_file("src/a.rs").expect("final hash");
        let h_expected = sha256_confined_rel(&fs::canonicalize(&dir).unwrap(), "src/a.rs")
            .expect("expected final hash");
        assert_eq!(h_final, h_expected);

        let _ = fs::remove_dir_all(&dir);
    }

    fn audit47_tmp(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "spawn-gate-audit47-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }
}
