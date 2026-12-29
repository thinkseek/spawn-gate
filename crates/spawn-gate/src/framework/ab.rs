//! Native declarative A/B verification contract for `spawn-gate` v0.3.0.
//!
//! This module is the single canonical wire and execution contract for the
//! three-class `ab_policy`, the hard production-LOC bloat guard, the paired
//! interleaved Base-A vs Candidate-B benchmark, the monotonic stage-gradient
//! ladder, and the GitHub Markdown scorecard.
//!
//! It is 100% additive and optional: when a manifest omits `[ab_policy]` (or
//! `--git-base` is absent) the existing verify path is byte-for-byte unchanged.
//!
//! The closed ADTs mirror the frozen `spawn-core::stage_progress` wire shapes
//! (internally tagged with `stage`/`delta`/`verdict`/`reason`/`policy`) so
//! scorecards and JSON verdicts stay compatible with the wider Spawn gate
//! ecosystem. Speedups are carried as integer basis points where `10_000 bps
//! == 1.0x` (so `1.05x == 10_500 bps`).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::dag::rule_matches_path;
use super::ir::{SandboxLevel, validate_relative_safe_path};
use super::plugin::{StageExecRequest, StageExecutor, SubprocessStageExecutor};

// ---------------------------------------------------------------------------
// Closed wire ADTs
// ---------------------------------------------------------------------------

/// Why a change is bound to paired or Meta A/B verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case", deny_unknown_fields)]
pub enum AbReason {
    /// The change touches the verification/gate/health surface itself.
    MetaVerificationSurface {},
    /// A performance, latency, tuning or benchmark claim.
    PerformanceOrTuningClaim {},
    /// A policy/routing/scheduling or hot-path refactor.
    PolicyOrHotPathRefactor {},
    /// An explicit CLI override (`--ab-policy`).
    ManualOverride {},
}

impl AbReason {
    /// Stable snake_case wire label.
    #[must_use]
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::MetaVerificationSurface {} => "meta_verification_surface",
            Self::PerformanceOrTuningClaim {} => "performance_or_tuning_claim",
            Self::PolicyOrHotPathRefactor {} => "policy_or_hot_path_refactor",
            Self::ManualOverride {} => "manual_override",
        }
    }
}

/// The closed 3-class verification policy boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case", deny_unknown_fields)]
pub enum AbPolicy {
    /// Deterministic checks only; the paired benchmark fast-paths to skip.
    DirectVerify {},
    /// Paired Base-A vs Candidate-B evidence is required.
    PairedAbRequired {
        /// The signal mandating paired evidence.
        reason: AbReason,
    },
    /// Verification-surface edit: frozen calibration + Meta-A/B, PR-only.
    MetaAbLocked {
        /// Always [`AbReason::MetaVerificationSurface`] for auto classification.
        reason: AbReason,
    },
}

impl AbPolicy {
    /// Stable snake_case wire label for the policy variant.
    #[must_use]
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::DirectVerify {} => "direct_verify",
            Self::PairedAbRequired { .. } => "paired_ab_required",
            Self::MetaAbLocked { .. } => "meta_ab_locked",
        }
    }

    /// Whether this policy requires paired benchmark evidence by default.
    #[must_use]
    pub const fn requires_paired(self) -> bool {
        matches!(
            self,
            Self::PairedAbRequired { .. } | Self::MetaAbLocked { .. }
        )
    }
}

/// Paired-benchmark verdict with the speedup in basis points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case", deny_unknown_fields)]
pub enum AbBenchVerdict {
    /// At/above the improved ratio (default `>= 1.05x`, `>= 10_500 bps`).
    Improved {
        /// Speedup in basis points (`1.05x == 10_500`).
        speedup_bps: u32,
    },
    /// Inside the neutral plateau band (accepted; default `0.95x..1.05x`).
    NeutralPlateau {
        /// Speedup in basis points.
        speedup_bps: u32,
    },
    /// Below the regress ratio (default `< 0.95x`, `< 9_500 bps`).
    Regressed {
        /// Speedup in basis points.
        speedup_bps: u32,
    },
}

/// Convert a finite non-negative ratio to rounded integer basis points,
/// rejecting values whose scaled form overflows `f64` or `u32`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn ratio_to_bps(ratio: f64) -> Option<u32> {
    if !ratio.is_finite() || ratio < 0.0 {
        return None;
    }
    let scaled = ratio * 10_000.0;
    if !scaled.is_finite() || scaled > f64::from(u32::MAX) {
        return None;
    }
    let rounded = scaled.round();
    if !rounded.is_finite() || rounded < 0.0 || rounded > f64::from(u32::MAX) {
        return None;
    }
    Some(rounded as u32)
}

impl AbBenchVerdict {
    /// Classify a base/candidate median pair against configurable ratios.
    ///
    /// Returns `None` for non-finite/non-positive timings, non-finite or
    /// overflowing ratio configurations, or degenerate ratio boundaries.
    /// Classification compares the rounded integer basis-point speedup against
    /// the ratio-derived integer boundaries so the `1.05x` and `0.95x` edges
    /// are exact.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn classify(
        base_ms: f64,
        cand_ms: f64,
        improved_ratio: f64,
        regress_ratio: f64,
    ) -> Option<Self> {
        if !base_ms.is_finite()
            || !cand_ms.is_finite()
            || base_ms <= 0.0
            || cand_ms <= 0.0
            || !improved_ratio.is_finite()
            || !regress_ratio.is_finite()
            || improved_ratio <= 1.0
            || regress_ratio <= 0.0
            || regress_ratio > 1.0
        {
            return None;
        }
        let improved_bps = ratio_to_bps(improved_ratio)?;
        let regress_bps = ratio_to_bps(regress_ratio)?;
        if improved_bps <= regress_bps || regress_bps == 0 {
            return None;
        }
        let speedup = base_ms / cand_ms;
        if !speedup.is_finite() || speedup <= 0.0 {
            return None;
        }
        let bps = (speedup * 10_000.0).round();
        if !bps.is_finite() || bps < 0.0 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let speedup_bps = bps.min(f64::from(u32::MAX)) as u32;
        Some(if speedup_bps >= improved_bps {
            Self::Improved { speedup_bps }
        } else if speedup_bps >= regress_bps {
            Self::NeutralPlateau { speedup_bps }
        } else {
            Self::Regressed { speedup_bps }
        })
    }

    /// Stable snake_case wire label.
    #[must_use]
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::Improved { .. } => "improved",
            Self::NeutralPlateau { .. } => "neutral_plateau",
            Self::Regressed { .. } => "regressed",
        }
    }
}

/// Closed, strictly ordered gate stage reached by a candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case", deny_unknown_fields)]
pub enum GateStage {
    /// Commit/identity/trailer hygiene before any build (rank 10).
    ContractHygiene {},
    /// Static diff/LOC audit and structural checks (rank 20).
    StaticAudit {},
    /// Scoped compilation and clippy (rank 30).
    Build {},
    /// Black-box scenario execution (rank 50).
    Scenario {},
    /// Paired A/B benchmark measurement (rank 60).
    Benchmark {},
    /// Every stage passed (rank 100).
    Accepted {},
}

impl GateStage {
    /// Strictly increasing ladder rank (10, 20, 30, 50, 60, 100).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::ContractHygiene {} => 10,
            Self::StaticAudit {} => 20,
            Self::Build {} => 30,
            Self::Scenario {} => 50,
            Self::Benchmark {} => 60,
            Self::Accepted {} => 100,
        }
    }

    /// Stable snake_case wire label.
    #[must_use]
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::ContractHygiene {} => "contract_hygiene",
            Self::StaticAudit {} => "static_audit",
            Self::Build {} => "build",
            Self::Scenario {} => "scenario",
            Self::Benchmark {} => "benchmark",
            Self::Accepted {} => "accepted",
        }
    }

    /// Human scorecard label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ContractHygiene {} => "L1 ContractHygiene",
            Self::StaticAudit {} => "L1.5 StaticAudit",
            Self::Build {} => "L2 Build",
            Self::Scenario {} => "L3 Scenario",
            Self::Benchmark {} => "L4 Paired A/B Benchmark",
            Self::Accepted {} => "Accepted",
        }
    }

    /// Map a numeric rank back to its ladder stage (falls back to the nearest
    /// lower rung for forward-compatible rank gaps).
    #[must_use]
    pub fn from_rank(rank: u8) -> Self {
        match rank {
            0..=10 => Self::ContractHygiene {},
            11..=20 => Self::StaticAudit {},
            21..=30 => Self::Build {},
            31..=50 => Self::Scenario {},
            51..=60 => Self::Benchmark {},
            _ => Self::Accepted {},
        }
    }

    /// Map a spawn-gate stage-kind wire string to the gradient rung.
    #[must_use]
    pub fn from_stage_kind(kind: &str) -> Self {
        match kind {
            "static_audit" => Self::StaticAudit {},
            "build" => Self::Build {},
            "benchmark" => Self::Benchmark {},
            // `scenario`, `judge`, and any future execution kind sit at the
            // scenario rung.
            _ => Self::Scenario {},
        }
    }
}

/// Direction of progress relative to a previous gate round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "delta", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProgressDelta {
    /// Later stage, or fewer failures at the same stage.
    Advanced {},
    /// Same stage and failure count.
    Stalled {},
    /// Earlier stage, or more failures at the same stage.
    Regressed {},
}

impl ProgressDelta {
    /// Stable snake_case wire label.
    #[must_use]
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::Advanced {} => "advanced",
            Self::Stalled {} => "stalled",
            Self::Regressed {} => "regressed",
        }
    }

    /// Scorecard icon + label.
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Advanced {} => "🟢 advanced",
            Self::Stalled {} => "⚪ stalled",
            Self::Regressed {} => "🔴 regressed",
        }
    }
}

/// Position on the gate ladder plus the number of blocking checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateStageProgress {
    /// Furthest stage reached.
    pub reached: GateStage,
    /// Ladder rank of [`Self::reached`] (kept explicit for flat scorecards).
    pub rank: u8,
    /// Number of failing/blocking checks at the reached stage.
    pub failed_checks: usize,
}

impl GateStageProgress {
    /// Build a progress position with the rank derived from the stage.
    #[must_use]
    pub fn new(reached: GateStage, failed_checks: usize) -> Self {
        Self {
            reached,
            rank: reached.rank(),
            failed_checks,
        }
    }

    /// The fully accepted terminal position.
    #[must_use]
    pub const fn accepted() -> Self {
        Self {
            reached: GateStage::Accepted {},
            rank: GateStage::Accepted {}.rank(),
            failed_checks: 0,
        }
    }

    /// Compare this round with `previous`: rank first, then failure count.
    #[must_use]
    pub fn compare(self, previous: Self) -> ProgressDelta {
        if self.rank > previous.rank {
            ProgressDelta::Advanced {}
        } else if self.rank < previous.rank {
            ProgressDelta::Regressed {}
        } else if self.failed_checks < previous.failed_checks {
            ProgressDelta::Advanced {}
        } else if self.failed_checks > previous.failed_checks {
            ProgressDelta::Regressed {}
        } else {
            ProgressDelta::Stalled {}
        }
    }
}

// ---------------------------------------------------------------------------
// Declarative configuration (`[ab_policy]` and `[[stage]].paired_ab`)
// ---------------------------------------------------------------------------

/// Project-wide A/B policy configuration from `[ab_policy]` in `gate.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AbPolicyConfig {
    /// Globs whose touched paths lock the change to [`AbPolicy::MetaAbLocked`].
    pub meta_paths: Vec<String>,
    /// Globs whose touched paths require paired evidence (non-fix/docs).
    pub paired_paths: Vec<String>,
    /// Globs classifying changed paths as non-production (tests/docs/data).
    pub non_prod_globs: Vec<String>,
    /// Hard ceiling on net production LOC (`None` disables the guard).
    pub max_prod_net_loc: Option<i64>,
    /// Whether L1 commit-hygiene scanning is enabled.
    pub check_commit_hygiene: bool,
}

impl AbPolicyConfig {
    /// Fail-closed validation of every configured glob pattern: each pattern
    /// must be a safe repo-relative path within the hard byte/segment bounds
    /// (no absolute paths, NUL/control bytes, `..` traversal, or unbounded
    /// matcher input).
    pub fn validate(&self) -> Result<(), String> {
        for (field, patterns) in [
            ("meta_paths", &self.meta_paths),
            ("paired_paths", &self.paired_paths),
            ("non_prod_globs", &self.non_prod_globs),
        ] {
            for pattern in patterns {
                validate_relative_safe_path(pattern)
                    .map_err(|err| format!("ab_policy.{field} pattern `{pattern}`: {err}"))?;
            }
        }
        Ok(())
    }
}

/// Merge the candidate manifest's `[ab_policy]` with the base ref's policy
/// under a monotonic "strongest wins" rule.
///
/// A candidate edit to `gate.toml` must never be able to strip `meta_paths`
/// or `paired_paths`, disable the policy, loosen `max_prod_net_loc`, widen
/// `non_prod_globs` exclusions, or disable commit hygiene. When the base ref
/// declared `[ab_policy]`, any edit to the manifest file itself is also added
/// to `meta_paths` so touching `gate.toml` always classifies as Meta A/B
/// locked.
#[must_use]
pub fn merge_ab_policy_configs(
    candidate: Option<&AbPolicyConfig>,
    base: Option<&AbPolicyConfig>,
    manifest_rel_path: Option<&str>,
) -> Option<AbPolicyConfig> {
    if candidate.is_none() && base.is_none() {
        return None;
    }
    let mut merged = AbPolicyConfig::default();
    if let Some(base_cfg) = base {
        extend_unique(&mut merged.meta_paths, &base_cfg.meta_paths);
        extend_unique(&mut merged.paired_paths, &base_cfg.paired_paths);
        merged.non_prod_globs.clone_from(&base_cfg.non_prod_globs);
        merged.max_prod_net_loc = base_cfg.max_prod_net_loc;
        merged.check_commit_hygiene = base_cfg.check_commit_hygiene;
    }
    if let Some(cand_cfg) = candidate {
        extend_unique(&mut merged.meta_paths, &cand_cfg.meta_paths);
        extend_unique(&mut merged.paired_paths, &cand_cfg.paired_paths);
        if let Some(base_cfg) = base {
            // Non-prod exclusions are monotonic only downward: keep the
            // patterns both sides agree on so a candidate cannot expand the
            // exclusion set to hide production LOC.
            merged.non_prod_globs = base_cfg
                .non_prod_globs
                .iter()
                .filter(|pattern| cand_cfg.non_prod_globs.contains(pattern))
                .cloned()
                .collect();
        } else {
            merged.non_prod_globs.clone_from(&cand_cfg.non_prod_globs);
        }
        merged.max_prod_net_loc = match (merged.max_prod_net_loc, cand_cfg.max_prod_net_loc) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        merged.check_commit_hygiene |= cand_cfg.check_commit_hygiene;
    }
    if base.is_some()
        && let Some(manifest_path) = manifest_rel_path
    {
        extend_unique(&mut merged.meta_paths, &[manifest_path.to_string()]);
    }
    Some(merged)
}

fn extend_unique(dst: &mut Vec<String>, extra: &[String]) {
    for item in extra {
        if !dst.contains(item) {
            dst.push(item.clone());
        }
    }
}

/// Per-benchmark-stage paired A/B configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PairedAbConfig {
    /// Measured interleaved rounds (default 5, range 1..=20).
    #[serde(default = "default_runs")]
    pub runs: u32,
    /// Discarded warm-up rounds per side (default 1, range 0..=5).
    #[serde(default = "default_warmup")]
    pub warmup: u32,
    /// Speedup ratio at/above which the verdict is `improved` (default 1.05).
    #[serde(default = "default_improved_ratio")]
    pub improved_ratio: f64,
    /// Speedup ratio at/below which the verdict is `regressed` (default 0.95).
    #[serde(default = "default_regress_ratio")]
    pub regress_ratio: f64,
    /// Fraction of end-to-end runtime this stage represents (Amdahl weight).
    pub e2e_weight: Option<f64>,
    /// Optional safe git ref used as Base A under `--reconcile-e2e`.
    pub anchor: Option<String>,
    /// Net prod-LOC ceiling above which a non-improved bench is low-ROI bloat.
    pub max_unproven_prod_loc: Option<i64>,
    /// Optional minimum measured rounds enforced by [`Self::validate`]
    /// (backwards-compatible default `None`; existing manifests with `runs=1`
    /// keep their historical behavior).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_runs: Option<u32>,
}

fn default_runs() -> u32 {
    5
}
fn default_warmup() -> u32 {
    1
}
fn default_improved_ratio() -> f64 {
    1.05
}
fn default_regress_ratio() -> f64 {
    0.95
}

impl Default for PairedAbConfig {
    fn default() -> Self {
        Self {
            runs: default_runs(),
            warmup: default_warmup(),
            improved_ratio: default_improved_ratio(),
            regress_ratio: default_regress_ratio(),
            e2e_weight: None,
            anchor: None,
            max_unproven_prod_loc: None,
            min_runs: None,
        }
    }
}

impl PairedAbConfig {
    /// Fail-closed semantic validation of every numeric/ref bound.
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=20).contains(&self.runs) {
            return Err(format!("paired_ab.runs must be 1..=20 (got {})", self.runs));
        }
        if let Some(min_runs) = self.min_runs {
            if !(1..=20).contains(&min_runs) {
                return Err(format!(
                    "paired_ab.min_runs must be 1..=20 (got {min_runs})"
                ));
            }
            if self.runs < min_runs {
                return Err(format!(
                    "paired_ab.runs ({}) must be >= paired_ab.min_runs ({min_runs})",
                    self.runs
                ));
            }
        }
        if self.warmup > 5 {
            return Err(format!(
                "paired_ab.warmup must be 0..=5 (got {})",
                self.warmup
            ));
        }
        if !self.improved_ratio.is_finite() || self.improved_ratio <= 1.0 {
            return Err(format!(
                "paired_ab.improved_ratio must be finite and > 1.0 (got {})",
                self.improved_ratio
            ));
        }
        if !self.regress_ratio.is_finite() || self.regress_ratio <= 0.0 || self.regress_ratio > 1.0
        {
            return Err(format!(
                "paired_ab.regress_ratio must be finite in (0, 1] (got {})",
                self.regress_ratio
            ));
        }
        if self.improved_ratio <= self.regress_ratio {
            return Err(format!(
                "paired_ab.improved_ratio ({}) must exceed regress_ratio ({})",
                self.improved_ratio, self.regress_ratio
            ));
        }
        let Some(improved_bps) = ratio_to_bps(self.improved_ratio) else {
            return Err(format!(
                "paired_ab.improved_ratio ({}) overflows basis-point bounds",
                self.improved_ratio
            ));
        };
        let Some(regress_bps) = ratio_to_bps(self.regress_ratio) else {
            return Err(format!(
                "paired_ab.regress_ratio ({}) overflows basis-point bounds",
                self.regress_ratio
            ));
        };
        if regress_bps == 0 {
            return Err(format!(
                "paired_ab.regress_ratio ({}) rounds to 0 basis points",
                self.regress_ratio
            ));
        }
        if improved_bps <= regress_bps {
            return Err(format!(
                "paired_ab.improved_ratio ({}) and regress_ratio ({}) collapse onto the same \
                 basis-point boundary",
                self.improved_ratio, self.regress_ratio
            ));
        }
        if let Some(weight) = self.e2e_weight
            && (!weight.is_finite() || !(0.0..=1.0).contains(&weight))
        {
            return Err(format!(
                "paired_ab.e2e_weight must be finite in 0.0..=1.0 (got {weight})"
            ));
        }
        if let Some(anchor) = &self.anchor {
            validate_git_ref(anchor).map_err(|e| format!("paired_ab.anchor invalid: {e}"))?;
        }
        Ok(())
    }
}

/// Validate a single safe git ref (no leading `-`, NUL or control bytes).
pub fn validate_git_ref(ref_: &str) -> Result<(), String> {
    if ref_.is_empty()
        || ref_.starts_with('-')
        || ref_.contains('\0')
        || ref_.chars().any(|c| (c as u32) < 0x20 || c == '\u{7f}')
    {
        return Err(format!("invalid git ref `{ref_}`"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Diff statistics, violations, hygiene
// ---------------------------------------------------------------------------

/// Production/test LOC split computed from `git diff --numstat <base>`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DiffStats {
    /// Number of numstat file entries.
    pub files_changed: usize,
    /// Total added lines across all files.
    pub insertions: u64,
    /// Total deleted lines across all files.
    pub deletions: u64,
    /// `insertions - deletions` across all files.
    pub net_loc: i64,
    /// Net lines in production (non-`non_prod_globs`) files.
    pub prod_net_loc: i64,
    /// Net lines in non-production (`non_prod_globs`) files.
    pub test_net_loc: i64,
    /// Configured hard production-LOC ceiling (if any).
    pub max_prod_net_loc: Option<i64>,
    /// Whether the raw production net is within the configured ceiling.
    pub bloat_ok: bool,
}

/// One structured gate violation rendered in the scorecard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AbViolation {
    /// Ladder stage wire name (`contract_hygiene`/`static_audit`/`benchmark`).
    pub stage: String,
    /// Stable rule identifier.
    pub rule: String,
    /// Repo-relative path (empty for commit/global rules).
    pub path: String,
    /// Optional short commit SHA for commit-scoped rules.
    pub commit: Option<String>,
    /// Human-readable detail.
    pub detail: String,
}

impl AbViolation {
    pub(crate) fn new(
        stage: &str,
        rule: &str,
        path: impl Into<String>,
        detail: impl Into<String>,
        commit: Option<String>,
    ) -> Self {
        Self {
            stage: stage.to_string(),
            rule: rule.to_string(),
            path: path.into(),
            commit,
            detail: detail.into(),
        }
    }
}

/// Hardened git configuration prepended to every git invocation so an
/// untrusted repository `.git/config` or `.git/hooks/post-checkout` can never
/// execute candidate-controlled commands or spoof worktree diffs during
/// verify/diff/worktree setup.
/// - `core.fsmonitor=false`: disables fsmonitor hooks;
/// - `core.hooksPath=/dev/null`: disables repository hooks;
/// - `core.sshCommand=false`: neutralizes configured ssh commands;
/// - `core.pager=cat`: disables pagers;
/// - `core.attributesFile=/dev/null`: disables global attributes files;
/// - `protocol.allow=never` plus explicit per-protocol overrides
///   (`file`/`ext`/`ssh`/`http`/`https`/`git`): blocks partial-clone / remote
///   lazy fetches even when repo config sets `protocol.<name>.allow=always` or
///   when running on Git `< 2.45` without `GIT_NO_LAZY_FETCH`;
/// - `core.trustctime=true`, `core.checkStat=default`, `core.ignoreStat=false`:
///   prevents stat-cache loosening;
/// - `core.ignoreCase=false`: prevents case-folding from hiding files.
const GIT_HARDENING_CONFIG_ARGS: [&str; 32] = [
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.sshCommand=false",
    "-c",
    "core.pager=cat",
    "-c",
    "core.attributesFile=/dev/null",
    "-c",
    "protocol.allow=never",
    "-c",
    "protocol.file.allow=never",
    "-c",
    "protocol.ext.allow=never",
    "-c",
    "protocol.ssh.allow=never",
    "-c",
    "protocol.http.allow=never",
    "-c",
    "protocol.https.allow=never",
    "-c",
    "protocol.git.allow=never",
    "-c",
    "core.trustctime=true",
    "-c",
    "core.checkStat=default",
    "-c",
    "core.ignoreStat=false",
    "-c",
    "core.ignoreCase=false",
];

/// Protocols already hardcoded to `never` in [`GIT_HARDENING_CONFIG_ARGS`].
const HARDCODED_BLOCKED_PROTOCOLS: [&[u8]; 6] =
    [b"file", b"ext", b"ssh", b"http", b"https", b"git"];

/// Prefixes for spawn-gate temporary directories eligible for dead-PID reaping.
const STALE_TEMP_DIR_PREFIXES: [&str; 3] = [
    "spawn-gate-index-",
    "spawn-gate-ignore-",
    "spawn-gate-home-",
];

/// Wall-clock bound on the read-only repository config probe so a hostile
/// `.git/config` `[include] path = <FIFO>` can never hang the gate.
const REPO_CONFIG_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Parse a `git --version` stdout line (e.g. `git version 2.20.1`) into
/// `(major, minor)`.
fn parse_git_version(stdout: &str) -> Option<(u32, u32)> {
    let token = stdout
        .split_whitespace()
        .find(|part| part.bytes().next().is_some_and(|b| b.is_ascii_digit()))?;
    let mut parts = token.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor_raw = parts.next()?;
    let minor_digits: String = minor_raw.chars().take_while(char::is_ascii_digit).collect();
    let minor = minor_digits.parse::<u32>().ok()?;
    Some((major, minor))
}

const fn git_supports_config_count(version: (u32, u32)) -> bool {
    version.0 > 2 || (version.0 == 2 && version.1 >= 31)
}

const fn git_supports_no_lazy_fetch(version: (u32, u32)) -> bool {
    version.0 > 2 || (version.0 == 2 && version.1 >= 45)
}

const fn git_supports_attr_source(version: (u32, u32)) -> bool {
    version.0 > 2 || (version.0 == 2 && version.1 >= 42)
}

/// Probe and cache `(major, minor)` for a resolved `git` executable path.
fn probe_git_version(git_bin: &Path) -> Result<(u32, u32), String> {
    static VERSION_CACHE: OnceLock<Mutex<HashMap<PathBuf, (u32, u32)>>> = OnceLock::new();
    let key = fs::canonicalize(git_bin).unwrap_or_else(|_| git_bin.to_path_buf());
    let cache = VERSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(&ver) = guard.get(&key)
    {
        return Ok(ver);
    }
    let out = Command::new(git_bin)
        .arg("--version")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .output()
        .map_err(|err| format!("failed to probe git version `{}`: {err}", git_bin.display()))?;
    if !out.status.success() {
        return Err(format!(
            "git --version failed for `{}`: {}",
            git_bin.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let version = parse_git_version(&stdout).ok_or_else(|| {
        format!(
            "could not parse git version from `{}` output: `{}`",
            git_bin.display(),
            stdout.trim()
        )
    })?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, version);
    }
    Ok(version)
}

/// Check whether `candidate` is an executable regular file (following symlinks
/// on the binary path itself, e.g. `/bin/git -> /usr/bin/git`).
fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Resolve a trusted absolute `git` binary outside `workspace`, rejecting any
/// relative `PATH` entries and any candidate whose canonical path lies inside
/// `workspace`. Also returns a sanitized `PATH` containing only trusted
/// absolute non-workspace directories so git sub-helpers cannot be hijacked.
fn resolve_trusted_git_binary_with_path(
    workspace: &Path,
    path_env: Option<&OsStr>,
) -> Result<(PathBuf, OsString), String> {
    let ws_canon = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(raw_path) = path_env {
        for dir in std::env::split_paths(raw_path) {
            if !dir.is_absolute() || dir.as_os_str().is_empty() {
                continue;
            }
            if dir.starts_with(workspace) || dir.starts_with(&ws_canon) {
                continue;
            }
            if let Ok(dir_canon) = fs::canonicalize(&dir)
                && dir_canon.starts_with(&ws_canon)
            {
                continue;
            }
            if !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
    }
    for fallback in ["/usr/local/bin", "/usr/bin", "/bin"] {
        let fb = PathBuf::from(fallback);
        if !dirs.contains(&fb) {
            dirs.push(fb);
        }
    }

    let sanitized_path = std::env::join_paths(&dirs)
        .unwrap_or_else(|_| OsString::from("/usr/local/bin:/usr/bin:/bin"));

    for dir in &dirs {
        let candidate = dir.join("git");
        if !is_executable_file(&candidate) {
            continue;
        }
        let Ok(canon) = fs::canonicalize(&candidate) else {
            continue;
        };
        if canon.starts_with(&ws_canon) || candidate.starts_with(workspace) {
            continue;
        }
        return Ok((candidate, sanitized_path));
    }
    Err(format!(
        "refusing to run git: could not locate a trusted git executable outside `{}`",
        workspace.display()
    ))
}

/// Whether the resolved trusted `git` binary for `workspace` supports
/// `GIT_ATTR_SOURCE` (Git `>= 2.42`).
pub(crate) fn git_supports_attr_source_in(workspace: &Path) -> Result<bool, String> {
    let (git_bin, _) =
        resolve_trusted_git_binary_with_path(workspace, std::env::var_os("PATH").as_deref())?;
    let ver = probe_git_version(&git_bin)?;
    Ok(git_supports_attr_source(ver))
}

/// Reap stale `spawn-gate-{index,ignore,home}-<pid>-*` directories in `tmp_dir`
/// whose owning PID is no longer alive (same UID, best-effort, never following
/// symlinks).
fn reap_stale_temp_dirs_in(tmp_dir: &Path) {
    let Ok(entries) = fs::read_dir(tmp_dir) else {
        return;
    };
    let current_pid = std::process::id();
    #[cfg(unix)]
    let owner_uid = rustix::process::getuid().as_raw();

    for entry in entries.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let Some(rest) = STALE_TEMP_DIR_PREFIXES
            .iter()
            .find_map(|prefix| name.strip_prefix(prefix))
        else {
            continue;
        };
        let Some(pid_str) = rest.split('-').next() else {
            continue;
        };
        let Ok(pid_u32) = pid_str.parse::<u32>() else {
            continue;
        };
        if pid_u32 == 0 || pid_u32 == current_pid {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.file_type().is_dir() {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.uid() != owner_uid {
                continue;
            }
            let Ok(raw_pid) = i32::try_from(pid_u32) else {
                continue;
            };
            let Some(pid) = rustix::process::Pid::from_raw(raw_pid) else {
                continue;
            };
            if matches!(
                rustix::process::test_kill_process(pid),
                Err(rustix::io::Errno::SRCH)
            ) {
                let _ = fs::remove_dir_all(&path);
            }
        }
    }
}

/// Run best-effort dead-PID temp dir reaping once per process.
fn reap_stale_temp_dirs_once() {
    static REAP_ONCE: Once = Once::new();
    REAP_ONCE.call_once(|| {
        reap_stale_temp_dirs_in(&std::env::temp_dir());
    });
}

/// Create a private `0700` directory under `std::env::temp_dir()` with the
/// given `prefix` and monotonic counter.
fn create_private_temp_dir(prefix: &str, counter: &AtomicU64) -> Result<PathBuf, String> {
    reap_stale_temp_dirs_once();
    for attempt in 0..64 {
        let seq = counter.fetch_add(1, Ordering::Relaxed);
        let candidate =
            std::env::temp_dir().join(format!("{prefix}-{}-{seq}-{attempt}", std::process::id()));
        #[cfg(unix)]
        let res = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            builder.create(&candidate)
        };
        #[cfg(not(unix))]
        let res = fs::create_dir(&candidate);
        match res {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(format!("create temp dir `{prefix}`: {err}")),
        }
    }
    Err(format!("could not allocate a unique temp dir `{prefix}`"))
}

/// Process-scoped private `HOME`/`XDG_CONFIG_HOME` directory for git
/// invocations, with the `(dev, ino)` identity recorded at creation.
struct IsolatedGitHome {
    path: PathBuf,
    dev: u64,
    ino: u64,
}

/// Return an unpredictable lowercase-hex suffix from `/dev/urandom` (or a
/// time/PID/counter fallback on non-Unix) so another same-UID process cannot
/// predict and pre-plant contents inside a spawn-gate temp directory.
fn random_temp_dir_suffix() -> Result<String, String> {
    #[cfg(unix)]
    {
        let mut bytes = [0u8; 16];
        let mut source = fs::File::open("/dev/urandom")
            .map_err(|err| format!("open /dev/urandom for temp dir suffix: {err}"))?;
        source
            .read_exact(&mut bytes)
            .map_err(|err| format!("read /dev/urandom for temp dir suffix: {err}"))?;
        Ok(crate::cache::encode_hex(&bytes))
    }
    #[cfg(not(unix))]
    {
        static FALLBACK_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = FALLBACK_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        Ok(format!("{nanos:032x}{seq:016x}"))
    }
}

/// Open a directory path with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` so a
/// symlink or non-directory swapped in at the path is rejected atomically.
#[cfg(unix)]
fn open_isolated_git_home_dir(path: &Path) -> Result<fs::File, String> {
    use rustix::fs::{Mode, OFlags};
    let owned = rustix::fs::openat(
        rustix::fs::CWD,
        path,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|err| format!("open isolated git home `{}`: {err}", path.display()))?;
    Ok(fs::File::from(owned))
}

/// Verify an open isolated git home descriptor: it is an owner-owned `0700`
/// directory, matches the recorded `(dev, ino)` identity when expected, and is
/// still completely empty (no planted `.gitconfig`/`git/attributes`/etc.).
#[cfg(unix)]
fn check_isolated_git_home_fd(
    file: &fs::File,
    path: &Path,
    expected: Option<(u64, u64)>,
) -> Result<(u64, u64), String> {
    use std::os::unix::fs::MetadataExt;
    let meta = file
        .metadata()
        .map_err(|err| format!("fstat isolated git home `{}`: {err}", path.display()))?;
    if !meta.file_type().is_dir() {
        return Err(format!(
            "isolated git home `{}` is not a directory",
            path.display()
        ));
    }
    if meta.uid() != rustix::process::getuid().as_raw() {
        return Err(format!(
            "isolated git home `{}` owner mismatch (uid {}, expected {})",
            path.display(),
            meta.uid(),
            rustix::process::getuid().as_raw()
        ));
    }
    if meta.mode() & 0o777 != 0o700 {
        return Err(format!(
            "isolated git home `{}` mode is {:04o}, expected 0700",
            path.display(),
            meta.mode() & 0o777
        ));
    }
    if let Some((dev, ino)) = expected
        && (meta.dev() != dev || meta.ino() != ino)
    {
        return Err(format!(
            "isolated git home `{}` identity changed (expected dev={} ino={}, found dev={} ino={})",
            path.display(),
            dev,
            ino,
            meta.dev(),
            meta.ino()
        ));
    }
    let entries = rustix::fs::Dir::read_from(file)
        .map_err(|err| format!("read isolated git home `{}`: {err}", path.display()))?;
    for entry in entries {
        let entry =
            entry.map_err(|err| format!("read isolated git home `{}`: {err}", path.display()))?;
        let name = entry.file_name().to_bytes();
        if name == b"." || name == b".." {
            continue;
        }
        return Err(format!(
            "isolated git home `{}` is not empty (found `{}`); refusing to run git",
            path.display(),
            String::from_utf8_lossy(name)
        ));
    }
    Ok((meta.dev(), meta.ino()))
}

/// Re-verify a cached isolated git home right before a git invocation.
fn verify_isolated_git_home(home: &IsolatedGitHome) -> Result<(), String> {
    #[cfg(unix)]
    {
        let file = open_isolated_git_home_dir(&home.path)?;
        check_isolated_git_home_fd(&file, &home.path, Some((home.dev, home.ino)))?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let meta = fs::symlink_metadata(&home.path)
            .map_err(|err| format!("stat isolated git home `{}`: {err}", home.path.display()))?;
        if !meta.file_type().is_dir() {
            return Err(format!(
                "isolated git home `{}` is not a directory",
                home.path.display()
            ));
        }
        let mut entries = fs::read_dir(&home.path)
            .map_err(|err| format!("read isolated git home `{}`: {err}", home.path.display()))?;
        if let Some(entry) = entries.next() {
            let entry = entry.map_err(|err| {
                format!("read isolated git home `{}`: {err}", home.path.display())
            })?;
            return Err(format!(
                "isolated git home `{}` is not empty (found `{}`); refusing to run git",
                home.path.display(),
                entry.file_name().to_string_lossy()
            ));
        }
        Ok(())
    }
}

/// Create a fresh unpredictable `0700` directory for the isolated git home.
///
/// Audit 179 P2-1: the name includes 128 random bits plus the PID so it cannot
/// be guessed/pre-planted, creation uses an atomic `0700` mkdir mode, and the
/// resulting descriptor is verified (owner, mode, empty) with its `(dev, ino)`
/// identity recorded for re-verification before every git spawn.
fn create_isolated_git_home_dir() -> Result<IsolatedGitHome, String> {
    reap_stale_temp_dirs_once();
    let pid = std::process::id();
    for _attempt in 0..64 {
        let suffix = random_temp_dir_suffix()?;
        let candidate = std::env::temp_dir().join(format!("spawn-gate-home-{pid}-{suffix}"));
        #[cfg(unix)]
        let res = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            builder.create(&candidate)
        };
        #[cfg(not(unix))]
        let res = fs::create_dir(&candidate);
        match res {
            Ok(()) => {
                #[cfg(unix)]
                {
                    let checked = open_isolated_git_home_dir(&candidate)
                        .and_then(|file| check_isolated_git_home_fd(&file, &candidate, None));
                    match checked {
                        Ok((dev, ino)) => {
                            return Ok(IsolatedGitHome {
                                path: candidate,
                                dev,
                                ino,
                            });
                        }
                        Err(err) => {
                            let _ = fs::remove_dir_all(&candidate);
                            return Err(err);
                        }
                    }
                }
                #[cfg(not(unix))]
                {
                    return Ok(IsolatedGitHome {
                        path: candidate,
                        dev: 0,
                        ino: 0,
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(format!("create isolated git home: {err}")),
        }
    }
    Err("could not allocate a unique isolated git home directory".to_string())
}

/// Return a process-scoped private empty `0700` directory used as `HOME` and
/// `XDG_CONFIG_HOME` for every git invocation so older Git versions (such as
/// Git 2.20.1, which ignore `GIT_CONFIG_GLOBAL`) cannot read `$HOME/.gitconfig`
/// or `$XDG_CONFIG_HOME/git/{config,attributes,ignore}`.
///
/// Audit 179 P2-1: the hidden directory is unpredictable, created atomically
/// at mode `0700`, and its recorded `(dev, ino)` identity plus emptiness are
/// re-verified on every call (i.e. immediately before every git spawn). Any
/// planted `.gitconfig` or identity swap fails closed.
fn isolated_git_home_dir() -> Result<PathBuf, String> {
    static HOME_DIR: OnceLock<Mutex<Option<IsolatedGitHome>>> = OnceLock::new();
    let tmp_root = std::env::temp_dir();
    let slot = HOME_DIR.get_or_init(|| Mutex::new(None));
    let mut guard = slot
        .lock()
        .map_err(|_| "isolated git home mutex poisoned".to_string())?;
    if let Some(existing) = guard.as_ref()
        && existing.path.parent() == Some(tmp_root.as_path())
    {
        verify_isolated_git_home(existing)?;
        return Ok(existing.path.clone());
    }
    let created = create_isolated_git_home_dir()?;
    let path = created.path.clone();
    *guard = Some(created);
    Ok(path)
}

/// Locate the git subcommand within `args`, skipping global option/value
/// pairs (callers may prefix `-c key=value` options before the subcommand).
fn git_subcommand_index(args: &[&str]) -> usize {
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx] {
            "-c" | "-C" | "--git-dir" | "--work-tree" | "--namespace" => idx += 2,
            "--no-pager" | "--paginate" | "-p" | "--literal-pathspecs" => idx += 1,
            _ => break,
        }
    }
    idx.min(args.len())
}

/// Find the nearest enclosing `.git` entry for `workspace` that represents a
/// git repository marker. A scratch `.git` directory containing none of
/// `HEAD`, `config`, `index`, or `commondir` (such as non-repo static-check
/// fixtures testing `.git/` symlink skipping) is ignored; any real/corrupt
/// `.git` directory or non-directory `.git` file/symlink is returned.
fn nearest_git_marker(workspace: &Path) -> Result<Option<PathBuf>, String> {
    let abs = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    for dir in abs.ancestors() {
        let dot_git = dir.join(".git");
        let meta = match fs::symlink_metadata(&dot_git) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => {
                return Err(format!("failed to inspect `{}`: {err}", dot_git.display()));
            }
        };
        if meta.file_type().is_dir() {
            let has_repo_file = ["HEAD", "config", "index", "commondir"]
                .iter()
                .any(|name| fs::symlink_metadata(dot_git.join(name)).is_ok());
            if has_repo_file {
                return Ok(Some(dot_git));
            }
            return Ok(None);
        }
        return Ok(Some(dot_git));
    }
    Ok(None)
}

/// True when a gitattributes file contains at least one non-empty,
/// non-comment rule line.
fn has_active_gitattributes_rules(bytes: &[u8]) -> bool {
    for raw_line in bytes.split(|&b| b == b'\n') {
        let trimmed = raw_line.trim_ascii();
        if !trimmed.is_empty() && !trimmed.starts_with(b"#") {
            return true;
        }
    }
    false
}

/// True when a gitattributes file contains any rule or `[attr]` macro setting
/// content-transform attributes (`ident`, `working-tree-encoding`, `filter`)
/// that could hide working-tree modifications from `git diff` (especially on
/// Git `< 2.42` where `GIT_ATTR_SOURCE` is ignored).
fn gitattributes_has_transform_rules(bytes: &[u8]) -> bool {
    for raw_line in bytes.split(|&b| b == b'\n') {
        let trimmed = raw_line.trim_ascii();
        if trimmed.is_empty() || trimmed.starts_with(b"#") {
            continue;
        }
        let Ok(line) = std::str::from_utf8(trimmed) else {
            // Unparseable non-UTF-8 gitattributes line fails closed.
            return true;
        };
        let mut tokens = line.split_whitespace();
        let Some(first) = tokens.next() else {
            continue;
        };
        if first.starts_with("[attr]") {
            return true;
        }
        for tok in tokens {
            if tok == "ident"
                || tok.starts_with("ident=")
                || tok == "working-tree-encoding"
                || tok.starts_with("working-tree-encoding=")
                || tok == "filter"
                || tok.starts_with("filter=")
            {
                return true;
            }
        }
    }
    false
}

/// Reject any candidate-added or candidate-modified `.gitattributes` file in
/// `workspace` (relative to `merge_base`) that introduces `ident`,
/// `working-tree-encoding`, `filter`, or `[attr]` macro rules.
pub(crate) fn reject_hazardous_candidate_gitattributes(
    workspace: &Path,
    merge_base: &str,
) -> Result<(), String> {
    let mut attr_paths: BTreeSet<String> = BTreeSet::new();
    for args in [&["ls-files", "-z"][..], &["ls-files", "--others", "-z"][..]] {
        let out = git_raw_output(workspace, args)?;
        if !out.status.success() {
            return Err(format!(
                "git {} failed: {}",
                args.join(" "),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        for record in out.stdout.split(|&b| b == 0) {
            if record.is_empty() {
                continue;
            }
            let rel = decode_git_utf8_path(record, "git ls-files")?;
            if rel.rsplit('/').next() == Some(".gitattributes") {
                attr_paths.insert(rel);
            }
        }
    }
    for rel in attr_paths {
        let label = format!("worktree gitattributes `{rel}`");
        let worktree_bytes = match scan_path_safely(&workspace.join(&rel), &label)? {
            ScannedEntry::Regular(bytes) => bytes,
            ScannedEntry::Symlink(_) => {
                return Err(format!(
                    "refusing to diff: `{rel}` is a symlinked .gitattributes file"
                ));
            }
            ScannedEntry::Skipped | ScannedEntry::Missing => continue,
        };
        let base_bytes = read_base_blob(workspace, merge_base, &rel)?;
        if base_bytes.as_deref() == Some(worktree_bytes.as_slice()) {
            continue;
        }
        if gitattributes_has_transform_rules(&worktree_bytes) {
            return Err(format!(
                "refusing to diff: candidate-modified `{rel}` defines active transform \
                 attributes (ident/working-tree-encoding/filter/macro)"
            ));
        }
    }
    Ok(())
}

/// Validate critical internal entries inside a `.git` directory, linked
/// worktree `gitdir`, or `commondir`: none of the security-critical entries
/// may be symlinks, and `info/attributes` (if present) must contain no active
/// non-comment rules.
fn validate_gitdir_internal_entries(gitdir: &Path) -> Result<(), String> {
    const CRITICAL_ENTRIES: [&str; 8] = [
        "worktrees",
        "commondir",
        "info",
        "objects",
        "refs",
        "HEAD",
        "config",
        "index",
    ];
    for entry_name in CRITICAL_ENTRIES {
        let entry = gitdir.join(entry_name);
        match fs::symlink_metadata(&entry) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "refusing to run git: internal git entry `{}` is a symlink",
                    entry.display()
                ));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(format!(
                    "refusing to run git: failed to inspect `{}`: {err}",
                    entry.display()
                ));
            }
        }
    }
    let attrs_path = gitdir.join("info").join("attributes");
    match fs::symlink_metadata(&attrs_path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!(
            "refusing to run git: failed to inspect `{}`: {err}",
            attrs_path.display()
        )),
        Ok(meta) if meta.file_type().is_symlink() => Err(format!(
            "refusing to run git: internal git entry `{}` is a symlink",
            attrs_path.display()
        )),
        Ok(_) => {
            let bytes = crate::static_checks::read_protocol_file_bounded(
                &attrs_path,
                "git info/attributes",
            )?;
            if has_active_gitattributes_rules(&bytes) {
                return Err(format!(
                    "refusing to run git: `{}` contains active gitattributes rules \
                     (repository info/attributes must be absent or comments-only)",
                    attrs_path.display()
                ));
            }
            Ok(())
        }
    }
}

/// Validate a linked worktree `.git` file (`gitdir: <target>`), ensuring the
/// resolved `gitdir` and optional `commondir` both lie strictly outside the
/// candidate workspace, the back-pointer canonically points back to `dot_git`,
/// and neither `gitdir` nor `commondir` contains symlinked critical entries or
/// active `info/attributes` rules.
fn validate_linked_worktree_gitdir(dir: &Path, abs: &Path, dot_git: &Path) -> Result<(), String> {
    let canonical_repo_root = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let content = crate::static_checks::read_protocol_utf8_bounded(dot_git, ".git file")?;
    let first_line = content.lines().next().unwrap_or("");
    let Some(raw_target) = first_line.strip_prefix("gitdir:") else {
        return Err(format!(
            "refusing to run git: `{}` is missing required `gitdir:` directive",
            dot_git.display()
        ));
    };
    let target_str = raw_target.trim();
    if target_str.is_empty() {
        return Err(format!(
            "refusing to run git: `{}` has empty `gitdir:` target",
            dot_git.display()
        ));
    }
    let target_path = Path::new(target_str);
    let unresolved_gitdir = if target_path.is_absolute() {
        target_path.to_path_buf()
    } else {
        dir.join(target_path)
    };
    let resolved_gitdir = fs::canonicalize(&unresolved_gitdir).map_err(|err| {
        format!(
            "refusing to run git: `{}` gitdir target `{}` cannot be resolved: {err}",
            dot_git.display(),
            unresolved_gitdir.display()
        )
    })?;
    if !resolved_gitdir.is_dir() {
        return Err(format!(
            "refusing to run git: `{}` gitdir target `{}` is not a directory",
            dot_git.display(),
            resolved_gitdir.display()
        ));
    }
    if resolved_gitdir.starts_with(&canonical_repo_root) || resolved_gitdir.starts_with(abs) {
        return Err(format!(
            "refusing to run git: `{}` points to in-workspace gitdir `{}` \
             (forged in-workspace gitdir rejected)",
            dot_git.display(),
            resolved_gitdir.display()
        ));
    }
    let backpointer_file = resolved_gitdir.join("gitdir");
    let backpointer_text = crate::static_checks::read_protocol_utf8_bounded(
        &backpointer_file,
        "linked worktree gitdir back-pointer",
    )
    .map_err(|err| {
        format!(
            "refusing to run git: `{}` points to foreign or unlinked gitdir `{}` \
             (missing or unreadable back-pointer `{}`: {err})",
            dot_git.display(),
            resolved_gitdir.display(),
            backpointer_file.display()
        )
    })?;
    let back_str = backpointer_text.lines().next().unwrap_or("").trim();
    if back_str.is_empty() {
        return Err(format!(
            "refusing to run git: linked worktree back-pointer `{}` is empty",
            backpointer_file.display()
        ));
    }
    let back_path = Path::new(back_str);
    let unresolved_back = if back_path.is_absolute() {
        back_path.to_path_buf()
    } else {
        resolved_gitdir.join(back_path)
    };
    let canonical_back = fs::canonicalize(&unresolved_back).map_err(|err| {
        format!(
            "refusing to run git: back-pointer `{}` target `{}` cannot be resolved: {err}",
            backpointer_file.display(),
            unresolved_back.display()
        )
    })?;
    let canonical_dot_git = fs::canonicalize(dot_git).map_err(|err| {
        format!(
            "refusing to run git: cannot canonicalize `{}`: {err}",
            dot_git.display()
        )
    })?;
    if canonical_back != canonical_dot_git {
        return Err(format!(
            "refusing to run git: `{}` points to foreign gitdir `{}` whose back-pointer \
             resolves to `{}` instead of `{}`",
            dot_git.display(),
            resolved_gitdir.display(),
            canonical_back.display(),
            canonical_dot_git.display()
        ));
    }
    validate_gitdir_internal_entries(&resolved_gitdir)?;
    validate_linked_worktree_commondir(&resolved_gitdir, &canonical_repo_root, abs)
}

/// Validate the optional `commondir` file inside a linked worktree gitdir:
/// it must be a regular non-symlink file resolving to a directory outside the
/// candidate workspace with no symlinked internal entries or active
/// `info/attributes`.
fn validate_linked_worktree_commondir(
    resolved_gitdir: &Path,
    canonical_repo_root: &Path,
    abs: &Path,
) -> Result<(), String> {
    let commondir_file = resolved_gitdir.join("commondir");
    match fs::symlink_metadata(&commondir_file) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => {
            return Err(format!(
                "refusing to run git: failed to inspect `{}`: {err}",
                commondir_file.display()
            ));
        }
        Ok(meta) if !meta.file_type().is_file() => {
            return Err(format!(
                "refusing to run git: linked worktree commondir `{}` is not a regular file",
                commondir_file.display()
            ));
        }
        Ok(_) => {}
    }
    let common_text = crate::static_checks::read_protocol_utf8_bounded(
        &commondir_file,
        "linked worktree commondir",
    )?;
    let common_str = common_text.lines().next().unwrap_or("").trim();
    if common_str.is_empty() {
        return Err(format!(
            "refusing to run git: linked worktree commondir `{}` is empty",
            commondir_file.display()
        ));
    }
    let common_path = Path::new(common_str);
    let unresolved_common = if common_path.is_absolute() {
        common_path.to_path_buf()
    } else {
        resolved_gitdir.join(common_path)
    };
    let resolved_common = fs::canonicalize(&unresolved_common).map_err(|err| {
        format!(
            "refusing to run git: commondir `{}` target `{}` cannot be resolved: {err}",
            commondir_file.display(),
            unresolved_common.display()
        )
    })?;
    if !resolved_common.is_dir() {
        return Err(format!(
            "refusing to run git: commondir `{}` target `{}` is not a directory",
            commondir_file.display(),
            resolved_common.display()
        ));
    }
    if resolved_common.starts_with(canonical_repo_root) || resolved_common.starts_with(abs) {
        return Err(format!(
            "refusing to run git: commondir `{}` resolves inside candidate workspace `{}`",
            commondir_file.display(),
            resolved_common.display()
        ));
    }
    validate_gitdir_internal_entries(&resolved_common)
}

/// Validate the nearest `.git` entry for `workspace`: reject symlinked `.git`
/// entries, forged in-workspace or unlinked `.git` files, symlinked internal
/// git entries, and active `info/attributes` rules.
pub(crate) fn validate_workspace_gitdir(workspace: &Path) -> Result<(), String> {
    let abs = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    for dir in abs.ancestors() {
        let dot_git = dir.join(".git");
        let meta = match fs::symlink_metadata(&dot_git) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => {
                return Err(format!("failed to inspect `{}`: {err}", dot_git.display()));
            }
        };
        if meta.file_type().is_dir() {
            return validate_gitdir_internal_entries(&dot_git);
        }
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing to run git: `{}` is a symlink (foreign gitdir redirection rejected)",
                dot_git.display()
            ));
        }
        if !meta.file_type().is_file() {
            return Err(format!(
                "refusing to run git: `{}` is not a regular file or directory",
                dot_git.display()
            ));
        }
        return validate_linked_worktree_gitdir(dir, &abs, &dot_git);
    }
    Ok(())
}

/// Build the base hardened `git` command (trusted absolute binary resolution,
/// environment scrubbed, `HOME`/`XDG_CONFIG_HOME` isolated to an empty `0700`
/// dir, global/system config disabled, lazy fetch disabled, hardening `-c`
/// args prepended) without recursive config discovery.
fn build_base_git_command(
    workspace: &Path,
    extra_config_args: &[String],
    args: &[&str],
) -> Result<(Command, (u32, u32)), String> {
    let (git_bin, sanitized_path) =
        resolve_trusted_git_binary_with_path(workspace, std::env::var_os("PATH").as_deref())?;
    let git_version = probe_git_version(&git_bin)?;
    let isolated_home = isolated_git_home_dir()?;

    let mut command = Command::new(&git_bin);
    command.current_dir(workspace);
    command.args(GIT_HARDENING_CONFIG_ARGS);
    command.args(extra_config_args);
    let subcommand_index = git_subcommand_index(args);
    let subcommand = args.get(subcommand_index).copied();
    let has_explicit_work_tree = args[..subcommand_index]
        .iter()
        .any(|arg| *arg == "--work-tree" || arg.starts_with("--work-tree="));
    if !has_explicit_work_tree && !matches!(subcommand, Some("init" | "clone" | "config")) {
        command.arg("--work-tree").arg(workspace);
    }
    if subcommand == Some("diff") {
        // Never run an external diff driver or textconv helper configured by
        // the candidate repository.
        command.args(&args[..=subcommand_index]);
        command.args(["--no-ext-diff", "--no-textconv"]);
        command.args(&args[subcommand_index + 1..]);
    } else {
        command.args(args);
    }
    for (key, _) in std::env::vars_os() {
        if key.as_encoded_bytes().starts_with(b"GIT_") {
            command.env_remove(&key);
        }
    }
    command
        .env("PATH", sanitized_path)
        .env("HOME", &isolated_home)
        .env("XDG_CONFIG_HOME", &isolated_home)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_ATTR_NOSYSTEM", "1")
        .env("GIT_PAGER", "cat")
        .env("PAGER", "cat");
    Ok((command, git_version))
}

/// Config hazards discovered in a single `git config --includes --list -z` pass.
struct RepoConfigHazards {
    git_version: (u32, u32),
    filter_names: Vec<Vec<u8>>,
    protocol_allow_names: Vec<Vec<u8>>,
    has_partial_clone: bool,
    has_promisor_remote: bool,
}

/// Interpret a git boolean config value (`None` = bare key without value, which
/// Git treats as `true`). Any unrecognized value fails closed as `true`.
fn git_config_bool_is_truthy(val: Option<&[u8]>) -> bool {
    let Some(raw) = val else {
        return true;
    };
    let trimmed = raw.trim_ascii();
    !(trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(b"false")
        || trimmed.eq_ignore_ascii_case(b"no")
        || trimmed.eq_ignore_ascii_case(b"off")
        || trimmed == b"0")
}

/// Collect a bounded drain of one child output stream after its deadline.
fn collect_bounded_stream(
    rx: &std::sync::mpsc::Receiver<(Vec<u8>, std::io::Result<usize>)>,
    handle: std::thread::JoinHandle<()>,
    deadline: Instant,
    label: &str,
    stream: &str,
) -> Result<Vec<u8>, String> {
    let remaining = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(100));
    match rx.recv_timeout(remaining) {
        Ok((buf, Ok(_))) => {
            handle
                .join()
                .map_err(|_| format!("{label} {stream} reader panicked"))?;
            Ok(buf)
        }
        Ok((_, Err(err))) => {
            handle
                .join()
                .map_err(|_| format!("{label} {stream} reader panicked"))?;
            Err(format!("failed to read {label} {stream}: {err}"))
        }
        Err(_) => Err(format!(
            "timed out draining {label} {stream} after child exit"
        )),
    }
}

/// Run `cmd` with a wall-clock timeout while draining stdout/stderr on
/// background threads so a chatty or blocked child cannot deadlock on a full
/// pipe. On timeout or wait error the child is killed and reaped and the call
/// fails closed; streams are drained only up to the same deadline.
fn run_bounded_output(cmd: &mut Command, timeout: Duration, label: &str) -> Result<Output, String> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("failed to spawn {label}: {err}"))?;
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("{label} stdout/stderr pipes unavailable"));
    };
    let (stdout_tx, stdout_rx) = std::sync::mpsc::channel();
    let stdout_thread = std::thread::spawn(move || {
        let mut pipe = stdout;
        let mut buf = Vec::new();
        let result = pipe.read_to_end(&mut buf);
        let _ = stdout_tx.send((buf, result));
    });
    let (stderr_tx, stderr_rx) = std::sync::mpsc::channel();
    let stderr_thread = std::thread::spawn(move || {
        let mut pipe = stderr;
        let mut buf = Vec::new();
        let result = pipe.read_to_end(&mut buf);
        let _ = stderr_tx.send((buf, result));
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "{label} timed out after {}ms; killed child",
                        timeout.as_millis()
                    ));
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("failed to wait for {label}: {err}"));
            }
        }
    };
    let stdout = collect_bounded_stream(&stdout_rx, stdout_thread, deadline, label, "stdout")?;
    let stderr = collect_bounded_stream(&stderr_rx, stderr_thread, deadline, label, "stderr")?;
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// Safely read repo-local (including `[include]` / worktree config) config
/// entries in one pass and collect:
/// - every `filter.<name>.*` subsection name (including empty `""`!),
/// - every `protocol.<name>.allow` subsection name not already hardcoded,
/// - whether `extensions.partialclone` or `remote.<name>.promisor` is active.
fn discover_repo_config_hazards(workspace: &Path) -> Result<RepoConfigHazards, String> {
    discover_repo_config_hazards_with_timeout(workspace, REPO_CONFIG_PROBE_TIMEOUT)
}

/// Bounded-timeout implementation of [`discover_repo_config_hazards`].
fn discover_repo_config_hazards_with_timeout(
    workspace: &Path,
    timeout: Duration,
) -> Result<RepoConfigHazards, String> {
    let (mut cmd, git_version) =
        build_base_git_command(workspace, &[], &["config", "--includes", "--list", "-z"])?;
    let output = run_bounded_output(&mut cmd, timeout, "git config --includes --list -z")
        .map_err(|err| format!("failed to inspect repository git config for hazards: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "git config --includes --list -z failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let mut filter_names: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut protocol_allow_names: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut partial_clone_active = false;
    let mut promisor_remotes: BTreeMap<Vec<u8>, bool> = BTreeMap::new();

    for record in output.stdout.split(|&byte| byte == 0) {
        if record.is_empty() {
            continue;
        }
        let (key, val) = match record.iter().position(|&b| b == b'\n') {
            Some(pos) => (&record[..pos], Some(&record[pos + 1..])),
            None => (record, None),
        };
        if let Some(rest) = key.strip_prefix(b"filter.")
            && let Some(last_dot) = rest.iter().rposition(|&byte| byte == b'.')
        {
            let name = &rest[..last_dot];
            filter_names.insert(name.to_vec());
        } else if let Some(rest) = key.strip_prefix(b"protocol.")
            && let Some(proto) = rest.strip_suffix(b".allow")
        {
            if !HARDCODED_BLOCKED_PROTOCOLS.contains(&proto) {
                protocol_allow_names.insert(proto.to_vec());
            }
        } else if key.eq_ignore_ascii_case(b"extensions.partialclone") {
            partial_clone_active = val.is_none_or(|v| !v.trim_ascii().is_empty());
        } else if let Some(rest) = key.strip_prefix(b"remote.")
            && let Some(remote_name) = rest.strip_suffix(b".promisor")
        {
            promisor_remotes.insert(remote_name.to_vec(), git_config_bool_is_truthy(val));
        }
    }

    Ok(RepoConfigHazards {
        git_version,
        filter_names: filter_names.into_iter().collect(),
        protocol_allow_names: protocol_allow_names.into_iter().collect(),
        has_partial_clone: partial_clone_active,
        has_promisor_remote: promisor_remotes.values().any(|&active| active),
    })
}

/// Push a single config key/value override into either `-c` arguments or
/// `GIT_CONFIG_COUNT` env pairs, failing closed on Git `< 2.31` when the key
/// contains `=` or non-UTF-8 bytes.
fn push_config_override(
    git_version: (u32, u32),
    prefix: &[u8],
    subsection: &[u8],
    suffix: &[u8],
    value: &'static str,
    extra_config_args: &mut Vec<String>,
    env_config_pairs: &mut Vec<(OsString, &'static str)>,
) -> Result<(), String> {
    if subsection.contains(&0) {
        return Err("repository git config contains NUL in subsection name".to_string());
    }
    if let Ok(sub_str) = std::str::from_utf8(subsection)
        && !sub_str.contains('=')
    {
        let p = std::str::from_utf8(prefix).unwrap_or("");
        let s = std::str::from_utf8(suffix).unwrap_or("");
        extra_config_args.push("-c".to_string());
        extra_config_args.push(format!("{p}{sub_str}{s}={value}"));
        return Ok(());
    }
    if !git_supports_config_count(git_version) {
        return Err(format!(
            "refusing to run git {}.{}: repository defines a config subsection containing '=' \
             or non-UTF-8 bytes that cannot be neutralized without GIT_CONFIG_COUNT (Git >= 2.31)",
            git_version.0, git_version.1
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        let mut key = Vec::with_capacity(prefix.len() + subsection.len() + suffix.len());
        key.extend_from_slice(prefix);
        key.extend_from_slice(subsection);
        key.extend_from_slice(suffix);
        env_config_pairs.push((OsString::from_vec(key), value));
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let sub_str = std::str::from_utf8(subsection).map_err(|err| {
            format!("non-UTF-8 repository config subsection cannot be neutralized: {err}")
        })?;
        let p = std::str::from_utf8(prefix).unwrap_or("");
        let s = std::str::from_utf8(suffix).unwrap_or("");
        env_config_pairs.push((OsString::from(format!("{p}{sub_str}{s}")), value));
        Ok(())
    }
}

/// Build a `git` command in `workspace` with trusted binary resolution, every
/// inherited `GIT_*` environment variable scrubbed, `HOME`/`XDG_CONFIG_HOME`
/// isolated, foreign/forged `.git` links and internal entries validated,
/// repo-local `filter.<name>.*` drivers and `protocol.<name>.allow` overrides
/// neutralized, and hardened configuration prepended. Explicit variables
/// required by a call (for example `GIT_ATTR_SOURCE` or `GIT_INDEX_FILE`) are
/// set by the caller AFTER this helper returns.
pub(crate) fn git_command(workspace: &Path, args: &[&str]) -> Result<Command, String> {
    let subcommand_index = git_subcommand_index(args);
    let subcommand = args.get(subcommand_index).copied();
    if !matches!(subcommand, Some("init" | "clone")) {
        validate_workspace_gitdir(workspace)?;
    }

    let mut extra_config_args: Vec<String> = Vec::new();
    let mut env_config_pairs: Vec<(OsString, &'static str)> = Vec::new();
    if !matches!(subcommand, Some("init" | "clone" | "config")) {
        let hazards = discover_repo_config_hazards(workspace)?;
        if !git_supports_no_lazy_fetch(hazards.git_version)
            && (hazards.has_partial_clone || hazards.has_promisor_remote)
        {
            return Err(format!(
                "refusing to run git {}.{}: repository enables partial-clone/promisor remote \
                 and GIT_NO_LAZY_FETCH is unavailable (Git >= 2.45 required)",
                hazards.git_version.0, hazards.git_version.1
            ));
        }
        for name_bytes in &hazards.filter_names {
            for (suffix, value) in [
                (&b".process"[..], ""),
                (&b".clean"[..], ""),
                (&b".smudge"[..], ""),
                (&b".required"[..], "false"),
            ] {
                push_config_override(
                    hazards.git_version,
                    b"filter.",
                    name_bytes,
                    suffix,
                    value,
                    &mut extra_config_args,
                    &mut env_config_pairs,
                )?;
            }
        }
        for proto_bytes in &hazards.protocol_allow_names {
            push_config_override(
                hazards.git_version,
                b"protocol.",
                proto_bytes,
                b".allow",
                "never",
                &mut extra_config_args,
                &mut env_config_pairs,
            )?;
        }
    }

    let (mut command, _) = build_base_git_command(workspace, &extra_config_args, args)?;
    if !env_config_pairs.is_empty() {
        command.env("GIT_CONFIG_COUNT", env_config_pairs.len().to_string());
        for (idx, (key, value)) in env_config_pairs.into_iter().enumerate() {
            command.env(format!("GIT_CONFIG_KEY_{idx}"), key);
            command.env(format!("GIT_CONFIG_VALUE_{idx}"), value);
        }
    }
    Ok(command)
}

/// Fail closed when `workspace` is a git worktree and the repository index
/// marks any tracked entry `skip-worktree` (`S`) or assume-unchanged. Non-git
/// directories (and non-repository scratch trees containing an empty `.git`
/// directory) return `Ok(())` without spawning `git` on the common non-git
/// path. Once a real `.git` ancestor or `.git` file/symlink exists, unexpected
/// `git rev-parse` errors propagate fail-closed and only an explicit `false`
/// returns `Ok(())`.
pub fn reject_hidden_index_flags_if_git_worktree(workspace: &Path) -> Result<(), String> {
    if nearest_git_marker(workspace)?.is_none() {
        return Ok(());
    }
    validate_workspace_gitdir(workspace)?;
    let out = git_raw_output(workspace, &["rev-parse", "--is-inside-work-tree"])?;
    if !out.status.success() {
        return Err(format!(
            "git rev-parse --is-inside-work-tree failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    match out.stdout.trim_ascii() {
        b"true" => reject_hidden_index_flags(workspace),
        b"false" => Ok(()),
        other => Err(format!(
            "unexpected git rev-parse --is-inside-work-tree output: `{}`",
            String::from_utf8_lossy(other)
        )),
    }
}

/// RAII temporary zero-stat git index populated from `git ls-files -s -z` via
/// `git update-index -z --index-info`. Preserves every staged index entry
/// while discarding attacker-spoofed stat caches (same-size edits + utime +
/// future `.git/index` mtime) so worktree `git diff` always compares content.
pub(crate) struct ZeroStatIndexGuard {
    dir: PathBuf,
    index_path: PathBuf,
}

impl ZeroStatIndexGuard {
    pub(crate) fn create(workspace: &Path) -> Result<Self, String> {
        static ZERO_STAT_SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = create_private_temp_dir("spawn-gate-index", &ZERO_STAT_SEQ)?;
        let index_path = dir.join("index");
        let guard = Self { dir, index_path };

        let ls = git_raw_output(workspace, &["ls-files", "-s", "-z"])?;
        if !ls.status.success() {
            return Err(format!(
                "git ls-files -s -z failed: {}",
                String::from_utf8_lossy(&ls.stderr).trim()
            ));
        }

        let mut child = git_command(workspace, &["update-index", "-z", "--index-info"])?
            .env("GIT_INDEX_FILE", &guard.index_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| format!("spawn git update-index -z --index-info: {err}"))?;
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("git update-index stdin unavailable".to_string());
        };
        let payload = ls.stdout;
        let writer = std::thread::spawn(move || -> Result<(), String> {
            stdin
                .write_all(&payload)
                .map_err(|err| format!("write git update-index stdin: {err}"))
        });
        let output = child
            .wait_with_output()
            .map_err(|err| format!("wait git update-index: {err}"))?;
        let writer_result = writer
            .join()
            .map_err(|_| "git update-index writer panicked".to_string())?;
        if !output.status.success() {
            return Err(format!(
                "git update-index -z --index-info failed ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        writer_result?;
        Ok(guard)
    }

    pub(crate) fn index_path(&self) -> &Path {
        &self.index_path
    }
}

impl Drop for ZeroStatIndexGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Fail closed when the repository index marks any tracked entry
/// `skip-worktree` (`S`) or assume-unchanged (lowercase tag in
/// `git ls-files -v -z`). Both flags hide working-tree modifications from
/// `git diff`, allowing a candidate to edit protected or production files
/// invisibly.
pub(crate) fn reject_hidden_index_flags(workspace: &Path) -> Result<(), String> {
    let out = git_raw_output(workspace, &["ls-files", "-v", "-z"])?;
    if !out.status.success() {
        return Err(format!(
            "git ls-files -v -z failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    for record in out.stdout.split(|byte| *byte == 0) {
        if record.is_empty() {
            continue;
        }
        let tag = record[0];
        if tag == b'S' || tag.is_ascii_lowercase() {
            let path = record.get(2..).map_or_else(
                || String::from_utf8_lossy(record).into_owned(),
                |bytes| String::from_utf8_lossy(bytes).into_owned(),
            );
            return Err(format!(
                "refusing to diff: index entry `{path}` carries hidden index flag `{}` \
                 (skip-worktree/assume-unchanged)",
                char::from(tag)
            ));
        }
        if record.len() < 2 || record[1] != b' ' {
            return Err(format!(
                "unexpected git ls-files -v record shape: `{}`",
                String::from_utf8_lossy(record)
            ));
        }
    }
    Ok(())
}

/// Strict UTF-8 decoding for a git-reported path record (no lossy U+FFFD
/// replacement that could turn a real path into a silently missing one).
fn decode_git_utf8_path(record: &[u8], context: &str) -> Result<String, String> {
    std::str::from_utf8(record)
        .map(str::to_string)
        .map_err(|err| {
            format!("{context} contains a non-UTF-8 path (byte fidelity required): {err}")
        })
}

/// Run a git command capturing output; spawn failures are hard errors.
pub(crate) struct GitOutput {
    pub(crate) success: bool,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
}

pub(crate) fn git_raw_output_with_env(
    workspace: &Path,
    args: &[&str],
    envs: &[(&str, &OsStr)],
) -> Result<Output, String> {
    let mut command = git_command(workspace, args)?;
    for (key, value) in envs {
        command.env(key, value);
    }
    command
        .output()
        .map_err(|err| format!("failed to run git {}: {err}", args.join(" ")))
}

pub(crate) fn git_raw_output(workspace: &Path, args: &[&str]) -> Result<Output, String> {
    git_raw_output_with_env(workspace, args, &[])
}

pub(crate) fn git_capture(workspace: &Path, args: &[&str]) -> Result<GitOutput, String> {
    let output = git_raw_output(workspace, args)?;
    Ok(GitOutput {
        success: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    })
}

/// Resolve a ref to its full SHA (fail closed).
pub fn resolve_ref_sha(workspace: &Path, ref_: &str) -> Result<String, String> {
    validate_git_ref(ref_)?;
    let out = git_capture(workspace, &["rev-parse", "--verify", "--quiet", ref_])?;
    if !out.success {
        return Err(format!(
            "invalid git ref `{ref_}` in {}",
            workspace.display()
        ));
    }
    Ok(out.stdout.trim().to_string())
}

/// Resolve the merge base of `<git_base>` and `HEAD`, failing closed when the
/// histories share no common ancestor or git itself errors.
pub(crate) fn resolve_merge_base(workspace: &Path, git_base: &str) -> Result<String, String> {
    validate_git_ref(git_base)?;
    let out = git_capture(workspace, &["merge-base", git_base, "HEAD"])?;
    if !out.success {
        return Err(format!(
            "git merge-base {git_base} HEAD failed (no common ancestor or invalid ref): {}",
            out.stderr.trim()
        ));
    }
    let merge_base = out.stdout.trim();
    if merge_base.is_empty() {
        return Err(format!(
            "git merge-base {git_base} HEAD returned no merge base"
        ));
    }
    Ok(merge_base.to_string())
}

/// Count lines in a byte buffer using git's numstat convention (a trailing
/// newline does not create an extra empty line, while a final unterminated
/// line counts as one).
#[allow(clippy::naive_bytecount)] // tiny local count; do not add a bytecount dependency
fn count_text_lines(bytes: &[u8]) -> u64 {
    if bytes.is_empty() {
        return 0;
    }
    let newlines = bytes.iter().filter(|byte| **byte == b'\n').count();
    let newlines = u64::try_from(newlines).unwrap_or(u64::MAX);
    if bytes.last() == Some(&b'\n') {
        newlines
    } else {
        newlines.saturating_add(1)
    }
}

/// Whether `path` is classified as non-production by `cfg.non_prod_globs`.
fn is_non_prod_path(cfg: &AbPolicyConfig, path: &str) -> bool {
    cfg.non_prod_globs
        .iter()
        .any(|pattern| rule_matches_path(pattern, path))
}

/// Extensions git normally treats as binary; genuine binary assets are not
/// counted as production LOC when numstat reports `- -`.
fn is_known_binary_extension(path: &str) -> bool {
    let Some((_, ext)) = path.rsplit_once('.') else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "ico"
            | "bmp"
            | "pdf"
            | "zip"
            | "gz"
            | "bz2"
            | "xz"
            | "zst"
            | "tar"
            | "7z"
            | "rar"
            | "wasm"
            | "so"
            | "a"
            | "o"
            | "bin"
            | "exe"
            | "dll"
            | "dylib"
            | "class"
            | "jar"
            | "mp3"
            | "mp4"
            | "mov"
            | "wav"
            | "ogg"
            | "woff"
            | "woff2"
            | "ttf"
            | "otf"
            | "eot"
            | "p12"
            | "der"
            | "pfx"
    )
}

/// Read a blob at `<merge_base>:<path>` from git; `None` when absent or not a
/// blob (for example a gitlink/submodule).
fn read_base_blob(
    workspace: &Path,
    merge_base: &str,
    path: &str,
) -> Result<Option<Vec<u8>>, String> {
    let spec = format!("{merge_base}:{path}");
    let out = git_raw_output(workspace, &["cat-file", "blob", &spec])?;
    if !out.status.success() {
        return Ok(None);
    }
    Ok(Some(out.stdout))
}

/// Hard cap on how many bytes the gate will read from a working-tree file
/// while measuring LOC or hashing an untracked move source. Regular files over
/// this bound fail closed instead of being streamed without limit.
const MAX_SCANNED_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Safe, non-following classification of one working-tree path.
enum ScannedEntry {
    /// Regular file bytes (bounded read).
    Regular(Vec<u8>),
    /// Symlink target text read via `read_link` (never followed).
    Symlink(Vec<u8>),
    /// Directory (for example a submodule gitlink): not a text file.
    Skipped,
    /// Path does not exist in the working tree.
    Missing,
}

/// Inspect a path with `symlink_metadata` before opening anything: symlinks
/// are read with `read_link` (never followed), directories are skipped, special
/// files (FIFO/device/socket) are rejected, and regular files are read through
/// the shared bounded no-follow reader in `static_checks`.
fn scan_path_safely(path: &Path, label: &str) -> Result<ScannedEntry, String> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ScannedEntry::Missing);
        }
        Err(err) => return Err(format!("stat {label}: {err}")),
    };
    let file_type = meta.file_type();
    if file_type.is_symlink() {
        let target = fs::read_link(path).map_err(|err| format!("read link {label}: {err}"))?;
        if target.is_absolute()
            || target
                .components()
                .any(|component| matches!(component, std::path::Component::ParentDir))
        {
            return Err(format!(
                "{label} is a symlink pointing outside the workspace (`{}`)",
                target.to_string_lossy()
            ));
        }
        let bytes = target.as_os_str().as_encoded_bytes().to_vec();
        return Ok(ScannedEntry::Symlink(bytes));
    }
    if file_type.is_file() {
        return Ok(ScannedEntry::Regular(
            crate::static_checks::read_protocol_file_bounded(path, label)?,
        ));
    }
    if file_type.is_dir() {
        return Ok(ScannedEntry::Skipped);
    }
    Err(format!(
        "{label} is a special file (FIFO/device/socket); refusing to read it"
    ))
}

/// Whether bytes containing a NUL marker still decode as ordinary text/source
/// (high printable ratio). Used so a binary-looking extension cannot hide
/// source code; genuine binary assets with invalid/control-heavy content stay
/// classified as binary.
fn is_text_content_with_embedded_nul(bytes: &[u8]) -> bool {
    let stripped: Vec<u8> = bytes.iter().copied().filter(|byte| *byte != 0).collect();
    if stripped.is_empty() {
        return false;
    }
    let Ok(text) = std::str::from_utf8(&stripped) else {
        return false;
    };
    let mut total = 0usize;
    let mut controls = 0usize;
    for ch in text.chars() {
        total += 1;
        let cp = ch as u32;
        if (cp < 0x20 && !matches!(ch, '\n' | '\r' | '\t')) || cp == 0x7f {
            controls += 1;
        }
    }
    total > 0 && controls.saturating_mul(20) <= total
}

/// Temporary directory used to evaluate candidate-ignored paths against the
/// base ref's `.gitignore` rules in isolation.
struct TempScanDir {
    path: PathBuf,
}

impl TempScanDir {
    fn new() -> Result<Self, String> {
        static TEMP_SCAN_SEQ: AtomicU64 = AtomicU64::new(0);
        let path = create_private_temp_dir("spawn-gate-ignore", &TEMP_SCAN_SEQ)?;
        Ok(Self { path })
    }
}

impl Drop for TempScanDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Paths under `.git/` metadata are always ignored when re-evaluating
/// candidate `.gitignore` additions. The repository-root `target/` directory
/// is NOT hardcoded as ignored: it is ignored only when the base ref's
/// `.gitignore` rules actually ignore it, so a candidate cannot hide untracked
/// build-dir source by adding `target/` to `.gitignore`. A nested `target`
/// component (for example `src/target/evil.rs` or `meta/target/evil.rs`) is
/// likewise never hidden by a candidate-added `.gitignore` entry.
fn is_default_ignored_untracked(path: &str) -> bool {
    path.split('/').any(|component| component == ".git")
}

fn base_ignored_paths(
    workspace: &Path,
    base_ref: &str,
    candidates: &[String],
) -> Result<BTreeSet<String>, String> {
    if candidates.is_empty() {
        return Ok(BTreeSet::new());
    }
    let tree = git_raw_output(
        workspace,
        &["ls-tree", "-r", "--name-only", "-z", base_ref, "--"],
    )?;
    if !tree.status.success() {
        return Err(format!(
            "git ls-tree -r {base_ref} failed: {}",
            String::from_utf8_lossy(&tree.stderr).trim()
        ));
    }
    let mut base_ignores: Vec<(String, Vec<u8>)> = Vec::new();
    for record in tree.stdout.split(|byte| *byte == 0) {
        if record.is_empty() {
            continue;
        }
        let path = decode_git_utf8_path(record, "git ls-tree")?;
        if path.rsplit('/').next() != Some(".gitignore") {
            continue;
        }
        let spec = format!("{base_ref}:{path}");
        let blob = git_raw_output(workspace, &["cat-file", "blob", &spec])?;
        if !blob.status.success() {
            continue;
        }
        base_ignores.push((path, blob.stdout));
    }
    if base_ignores.is_empty() {
        return Ok(BTreeSet::new());
    }

    let temp = TempScanDir::new()?;
    let init = git_command(&temp.path, &["-c", "core.excludesFile=", "init", "-q"])?
        .output()
        .map_err(|err| format!("init temp ignore scan repo: {err}"))?;
    if !init.status.success() {
        return Err(format!(
            "git init temp ignore scan repo failed: {}",
            String::from_utf8_lossy(&init.stderr).trim()
        ));
    }
    for (rel, bytes) in base_ignores {
        let dest = temp.path.join(&rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|err| format!("create temp ignore dir: {err}"))?;
        }
        fs::write(&dest, &bytes).map_err(|err| format!("write temp base .gitignore: {err}"))?;
    }

    let mut child = git_command(
        &temp.path,
        &[
            "-c",
            "core.excludesFile=",
            "check-ignore",
            "--no-index",
            "-z",
            "--stdin",
        ],
    )?
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .map_err(|err| format!("spawn git check-ignore: {err}"))?;
    {
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "git check-ignore stdin unavailable".to_string())?;
        for path in candidates {
            stdin
                .write_all(path.as_bytes())
                .and_then(|()| stdin.write_all(&[0]))
                .map_err(|err| format!("write git check-ignore stdin: {err}"))?;
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|err| format!("wait git check-ignore: {err}"))?;
    if !output.status.success() && output.status.code() != Some(1) {
        return Err(format!(
            "git check-ignore failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let mut ignored = BTreeSet::new();
    for record in output.stdout.split(|byte| *byte == 0) {
        if !record.is_empty() {
            ignored.insert(decode_git_utf8_path(record, "git check-ignore")?);
        }
    }
    Ok(ignored)
}

/// Untracked paths that are ignored by the candidate's working-tree ignore
/// rules but are NOT ignored by the base ref's `.gitignore` rules (and are not
/// default `.git/`/`target/` paths). A candidate-added `.gitignore` entry must
/// never hide newly added production or protected files.
pub(crate) fn untracked_ignored_only_by_candidate(
    workspace: &Path,
    base_ref: &str,
) -> Result<Vec<String>, String> {
    let ignored = git_raw_output(
        workspace,
        &[
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "-z",
        ],
    )?;
    if !ignored.status.success() {
        return Err(format!(
            "git ls-files --others --ignored failed: {}",
            String::from_utf8_lossy(&ignored.stderr).trim()
        ));
    }
    let mut candidates = Vec::new();
    for record in ignored.stdout.split(|byte| *byte == 0) {
        if record.is_empty() {
            continue;
        }
        let path = decode_git_utf8_path(record, "git ls-files --others --ignored")?;
        if !is_default_ignored_untracked(&path) {
            candidates.push(path);
        }
    }
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let base_ignored = base_ignored_paths(workspace, base_ref, &candidates)?;
    Ok(candidates
        .into_iter()
        .filter(|path| !base_ignored.contains(path))
        .collect())
}

/// Bounds for expanding an untracked directory entry (for example an embedded
/// nested git repository that `git ls-files --others` reports as `vendor/repo/`).
const MAX_UNTRACKED_EXPAND_DEPTH: usize = 64;
const MAX_UNTRACKED_EXPAND_ENTRIES: usize = 100_000;

/// Expand untracked directory entries into the regular files (and symlinks or
/// special files, which the safe scanner then rejects/classifies) they
/// contain. Git reports an embedded nested git repository as a single
/// directory entry; silently skipping that directory would hide the whole
/// source tree inside it. The walk is bounded and lstat-based (never follows
/// symlinks). Only the repository's own top-level `.git/` metadata is skipped;
/// `.git` directories inside untracked subtrees (nested repositories) are
/// traversed so their contained files are audited for changed/protected paths
/// and LOC instead of being hidden.
fn expand_untracked_entries(
    workspace: &Path,
    raw_paths: impl IntoIterator<Item = String>,
) -> Result<Vec<String>, String> {
    let mut expanded: BTreeSet<String> = BTreeSet::new();
    let mut stack: Vec<(String, usize)> = Vec::new();
    for raw in raw_paths {
        let rel = raw.trim_end_matches('/').to_string();
        if rel.is_empty() {
            continue;
        }
        if rel == ".git" || rel.starts_with(".git/") {
            continue;
        }
        let full = workspace.join(&rel);
        let meta = match fs::symlink_metadata(&full) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                expanded.insert(rel);
                continue;
            }
            Err(err) => {
                return Err(format!(
                    "cannot stat untracked path `{rel}` while expanding nested repository: {err}"
                ));
            }
        };
        if meta.file_type().is_dir() {
            stack.push((rel, 0));
        } else {
            expanded.insert(rel);
        }
    }
    let mut seen_dirs: BTreeSet<String> = BTreeSet::new();
    let mut entry_count = 0usize;
    while let Some((rel_dir, depth)) = stack.pop() {
        if depth > MAX_UNTRACKED_EXPAND_DEPTH {
            return Err(format!(
                "untracked directory `{rel_dir}` exceeds the maximum expansion depth \
                 {MAX_UNTRACKED_EXPAND_DEPTH}"
            ));
        }
        if !seen_dirs.insert(rel_dir.clone()) {
            continue;
        }
        let dir_path = workspace.join(&rel_dir);
        let rd = fs::read_dir(&dir_path).map_err(|err| {
            format!("cannot read untracked directory `{rel_dir}` while expanding nested repository: {err}")
        })?;
        for item in rd {
            let entry =
                item.map_err(|err| format!("dir entry in untracked directory `{rel_dir}`: {err}"))?;
            let name = entry.file_name().into_string().map_err(|name| {
                format!(
                    "untracked directory `{rel_dir}` contains a non-UTF-8 entry name \
                     (byte fidelity required): {}",
                    Path::new(&name).display()
                )
            })?;
            entry_count += 1;
            if entry_count > MAX_UNTRACKED_EXPAND_ENTRIES {
                return Err(format!(
                    "untracked directory expansion exceeds the maximum of \
                     {MAX_UNTRACKED_EXPAND_ENTRIES} entries"
                ));
            }
            let ft = entry
                .file_type()
                .map_err(|err| format!("file_type in untracked directory `{rel_dir}`: {err}"))?;
            let child_rel = format!("{rel_dir}/{name}");
            if ft.is_dir() {
                stack.push((child_rel, depth + 1));
            } else {
                expanded.insert(child_rel);
            }
        }
    }
    Ok(expanded.into_iter().collect())
}

/// On older Git versions (e.g. Git 2.20.1), `git ls-files --others
/// --exclude-standard -z` omits an untracked nested repository that only holds
/// files inside its own `.git/` directory, whereas `--directory` still reports
/// the enclosing untracked directory. Walk only those untracked directories
/// (lstat-based, bounded, never following symlinks) to discover any nested
/// repository directories containing a `.git` entry so `expand_untracked_entries`
/// audits them on every Git version.
fn find_nested_git_dirs_under_untracked(workspace: &Path) -> Result<Vec<String>, String> {
    let out = git_raw_output(
        workspace,
        &[
            "ls-files",
            "--others",
            "--exclude-standard",
            "--directory",
            "-z",
        ],
    )?;
    if !out.status.success() {
        return Err(format!(
            "git ls-files --others --directory failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let mut stack: Vec<(String, usize)> = Vec::new();
    for record in out.stdout.split(|&byte| byte == 0) {
        if record.is_empty() {
            continue;
        }
        let path = decode_git_utf8_path(record, "git ls-files --others --directory")?;
        if let Some(dir_rel) = path.strip_suffix('/')
            && !dir_rel.is_empty()
            && dir_rel != ".git"
            && !dir_rel.starts_with(".git/")
        {
            stack.push((dir_rel.to_string(), 0));
        }
    }
    let mut found: BTreeSet<String> = BTreeSet::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut visited_entries = 0usize;
    while let Some((rel_dir, depth)) = stack.pop() {
        if depth > MAX_UNTRACKED_EXPAND_DEPTH || !seen.insert(rel_dir.clone()) {
            continue;
        }
        let dir_path = workspace.join(&rel_dir);
        let Ok(meta) = fs::symlink_metadata(&dir_path) else {
            continue;
        };
        if !meta.file_type().is_dir() {
            continue;
        }
        let Ok(rd) = fs::read_dir(&dir_path) else {
            continue;
        };
        for item in rd.flatten() {
            visited_entries += 1;
            if visited_entries > MAX_UNTRACKED_EXPAND_ENTRIES {
                return Err(format!(
                    "untracked nested-git scan exceeds the maximum of \
                     {MAX_UNTRACKED_EXPAND_ENTRIES} entries"
                ));
            }
            let Ok(name) = item.file_name().into_string() else {
                continue;
            };
            if name == ".git" {
                found.insert(rel_dir.clone());
                continue;
            }
            if item.file_type().is_ok_and(|ft| ft.is_dir()) {
                stack.push((format!("{rel_dir}/{name}"), depth + 1));
            }
        }
    }
    Ok(found.into_iter().collect())
}

/// All untracked working-tree paths that belong in the candidate diff:
/// ordinary non-ignored files plus files the candidate hid with a new
/// `.gitignore` rule that the base ref did not ignore. Directory entries
/// reported by git (embedded nested repositories) are expanded into their
/// contained files so they cannot hide in a skipped directory.
pub(crate) fn list_visible_untracked(
    workspace: &Path,
    base_ref: &str,
) -> Result<Vec<String>, String> {
    let others = git_raw_output(
        workspace,
        &["ls-files", "--others", "--exclude-standard", "-z"],
    )?;
    if !others.status.success() {
        return Err(format!(
            "git ls-files --others failed: {}",
            String::from_utf8_lossy(&others.stderr).trim()
        ));
    }
    let mut paths = BTreeSet::new();
    for record in others.stdout.split(|byte| *byte == 0) {
        if !record.is_empty() {
            paths.insert(decode_git_utf8_path(record, "git ls-files --others")?);
        }
    }
    for path in find_nested_git_dirs_under_untracked(workspace)? {
        paths.insert(path);
    }
    for path in untracked_ignored_only_by_candidate(workspace, base_ref)? {
        paths.insert(path);
    }
    expand_untracked_entries(workspace, paths)
}

/// Compute the git blob object id (`sha1("blob <len>\0" || bytes)`) in
/// process, avoiding a `git hash-object` subprocess per untracked file.
fn git_blob_oid(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut payload = Vec::with_capacity(bytes.len() + 32);
    payload.extend_from_slice(format!("blob {}\0", bytes.len()).as_bytes());
    payload.extend_from_slice(bytes);
    let digest = sha1_digest(&payload);
    let mut out = String::with_capacity(40);
    for byte in digest {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

/// Pure-Rust SHA-1 digest (git blob object ids use SHA-1).
#[allow(clippy::many_single_char_names)]
fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;
    let bit_len = u64::try_from(data.len())
        .unwrap_or(u64::MAX)
        .wrapping_mul(8);
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in message.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let offset = i * 4;
            *word = u32::from_be_bytes([
                chunk[offset],
                chunk[offset + 1],
                chunk[offset + 2],
                chunk[offset + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let mut a = h0;
        let mut b = h1;
        let mut c = h2;
        let mut d = h3;
        let mut e = h4;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (idx, word) in [h0, h1, h2, h3, h4].into_iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Multiset of normalized line hashes for move-similarity detection.
type NormalizedLineCounts = BTreeMap<u64, usize>;

/// Candidate-side line index. Each candidate line contributes one entry with
/// the set of base keys it may match (its raw hash plus every canonical
/// rendering produced by comment-wrapper peeling), so a single line can never
/// be counted as a match for two different base lines. Singleton key sets are
/// kept in `exact` for the greedy fast path; each distinct multi-key set is
/// stored once in `key_sets` under a numeric ID, and `by_key` indexes every
/// accepted key to those IDs so `count_common_lines` only visits sets that
/// touch a key present in the base blob without cloning key vectors per key.
#[derive(Debug, Default, Clone)]
struct CandidateLineCounts {
    exact: BTreeMap<u64, usize>,
    key_sets: BTreeMap<u32, (Vec<u64>, usize)>,
    key_set_ids: BTreeMap<Vec<u64>, u32>,
    next_key_set_id: u32,
    by_key: BTreeMap<u64, BTreeSet<u32>>,
    total: usize,
}

/// Deterministic 64-bit FNV-1a hash of one normalized line.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Decode text for move-similarity normalization: strip a UTF-8 BOM, or
/// decode UTF-16 LE/BE when a BOM is present, so a re-encoded copy of a base
/// file still matches its normalized lines.
fn decode_similarity_text(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    if bytes.starts_with(&[0xFE, 0xFF]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    let without_bom = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    String::from_utf8_lossy(without_bom).into_owned()
}

fn similarity_char_at(bytes: &[u8], pos: usize) -> Option<(char, usize)> {
    let byte = *bytes.get(pos)?;
    let len = if byte < 0x80 {
        1
    } else if byte >> 5 == 0b110 {
        2
    } else if byte >> 4 == 0b1110 {
        3
    } else if byte >> 3 == 0b11110 {
        4
    } else {
        return None;
    };
    let slice = bytes.get(pos..pos + len)?;
    let ch = std::str::from_utf8(slice).ok()?.chars().next()?;
    Some((ch, len))
}

fn similarity_raw_string_span(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    let mut pos = start + 1;
    let mut hashes = 0usize;
    while pos < n && bytes[pos] == b'#' {
        hashes += 1;
        pos += 1;
    }
    if pos >= n || bytes[pos] != b'"' {
        return None;
    }
    pos += 1;
    while pos < n {
        if bytes[pos] == b'"' {
            let mut counted = 0usize;
            let mut next = pos + 1;
            while next < n && bytes[next] == b'#' && counted < hashes {
                counted += 1;
                next += 1;
            }
            if counted == hashes {
                return Some(next);
            }
            pos = next;
        } else {
            pos += 1;
        }
    }
    Some(n)
}

fn similarity_quoted_string_span(bytes: &[u8], quote: usize) -> usize {
    let n = bytes.len();
    let mut pos = quote + 1;
    while pos < n {
        match bytes[pos] {
            b'\\' => {
                pos += 1;
                if pos < n {
                    pos += 1;
                }
            }
            b'"' => return pos + 1,
            _ => pos += 1,
        }
    }
    pos
}

fn similarity_char_literal_span(bytes: &[u8], quote: usize) -> Option<usize> {
    let n = bytes.len();
    let mut pos = quote + 1;
    if pos >= n {
        return None;
    }
    if bytes[pos] == b'\\' {
        pos += 1;
        if pos >= n {
            return None;
        }
        if bytes[pos] == b'u' {
            pos += 1;
            if bytes.get(pos) != Some(&b'{') {
                return None;
            }
            pos += 1;
            while pos < n && bytes[pos] != b'}' {
                pos += 1;
            }
            if pos >= n {
                return None;
            }
            pos += 1;
        } else if bytes[pos] == b'x' {
            pos += 3;
            if pos > n {
                return None;
            }
        } else {
            pos += 1;
        }
    } else {
        let (_, len) = similarity_char_at(bytes, pos)?;
        pos += len;
    }
    if bytes.get(pos) != Some(&b'\'') {
        return None;
    }
    Some(pos + 1)
}

fn similarity_literal_span(bytes: &[u8], pos: usize) -> Option<usize> {
    let n = bytes.len();
    if bytes[pos] == b'r'
        && let Some(end) = similarity_raw_string_span(bytes, pos)
    {
        return Some(end);
    }
    if bytes[pos] == b'b'
        && pos + 1 < n
        && bytes[pos + 1] == b'r'
        && let Some(end) = similarity_raw_string_span(bytes, pos + 1)
    {
        return Some(end);
    }
    if bytes[pos] == b'b' && pos + 1 < n && bytes[pos + 1] == b'"' {
        return Some(similarity_quoted_string_span(bytes, pos + 1));
    }
    if bytes[pos] == b'"' {
        return Some(similarity_quoted_string_span(bytes, pos));
    }
    if bytes[pos] == b'\'' {
        return similarity_char_literal_span(bytes, pos);
    }
    None
}

fn similarity_skip_block_comment(bytes: &[u8], start: usize) -> usize {
    let n = bytes.len();
    let mut depth = 1usize;
    let mut pos = start + 2;
    while pos < n && depth > 0 {
        if pos + 1 < n && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
            depth += 1;
            pos += 2;
        } else if pos + 1 < n && bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
            depth -= 1;
            pos += 2;
        } else {
            pos += 1;
        }
    }
    pos
}

/// Strip all comments and whitespace outside literals from a line, plus the
/// leading comment/block decorations (`/*`, `*/`, `*`) left by wrapped
/// blocks. Returns `None` when the line holds no code outside comments.
#[allow(clippy::too_many_lines)]
fn compact_similarity_code(line: &str) -> Option<String> {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut out: Vec<u8> = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        if let Some(end) = similarity_literal_span(bytes, pos) {
            out.extend_from_slice(&bytes[pos..end]);
            pos = end;
            continue;
        }
        if pos + 1 < n && bytes[pos] == b'/' && bytes[pos + 1] == b'/' {
            break;
        }
        if pos + 1 < n && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
            pos = similarity_skip_block_comment(bytes, pos);
            continue;
        }
        let Some((ch, len)) = similarity_char_at(bytes, pos) else {
            break;
        };
        if ch.is_whitespace() {
            pos += len;
            continue;
        }
        if out.is_empty() && pos + 1 < n && bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
            pos += 2;
            continue;
        }
        if out.is_empty() && ch == '*' {
            pos += len;
            continue;
        }
        out.extend_from_slice(&bytes[pos..pos + len]);
        pos += len;
    }
    while out.len() >= 2 && out.ends_with(b"*/") {
        out.truncate(out.len() - 2);
    }
    if out.is_empty() {
        None
    } else {
        String::from_utf8(out).ok()
    }
}

/// Map every `/*` opening in `line` to the byte index just past its matching
/// nested `*/` close. Literals and line comments outside block comments are
/// skipped with the shared lexer; inside a block comment only `/*`/`*/`
/// nesting matters. Unclosed openers are absent from the map.
fn comment_block_end_map(line: &str) -> BTreeMap<usize, usize> {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut ends = BTreeMap::new();
    let mut openers: Vec<usize> = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        if openers.is_empty() {
            if let Some(end) = similarity_literal_span(bytes, pos) {
                pos = end;
                continue;
            }
            if pos + 1 < n && bytes[pos] == b'/' && bytes[pos + 1] == b'/' {
                break;
            }
            if pos + 1 < n && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
                openers.push(pos);
                pos += 2;
                continue;
            }
        } else {
            if pos + 1 < n && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
                openers.push(pos);
                pos += 2;
                continue;
            }
            if pos + 1 < n && bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                if let Some(open) = openers.pop() {
                    ends.insert(open, pos + 2);
                }
                pos += 2;
                continue;
            }
        }
        let Some((_, len)) = similarity_char_at(bytes, pos) else {
            break;
        };
        pos += len;
    }
    ends
}

/// Advance `start`/`end` inward over Rust whitespace. Each byte is visited at
/// most once across the whole peel, keeping the wrapper loop linear in line
/// length.
fn trim_comment_range(line: &str, start: &mut usize, end: &mut usize) {
    while *start < *end {
        let Some(ch) = line[*start..*end].chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            *start += ch.len_utf8();
        } else {
            break;
        }
    }
    while *start < *end {
        let Some(ch) = line[*start..*end].chars().next_back() else {
            break;
        };
        if ch.is_whitespace() {
            *end -= ch.len_utf8();
        } else {
            break;
        }
    }
}

/// Peel one outer comment wrapper (`///`, `//!`, `//`, `/*!`, `/**`, `/*`,
/// `*/`, leading `*`) from `line[start..end]`, returning the wrapped inner
/// byte range. Block-style wrappers strip a matching trailing `*/`; `/**/` is
/// still treated as an ordinary empty block comment.
fn strip_comment_wrapper_range(line: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    let slice = &line[start..end];
    let (open_len, strip_close) = if slice.starts_with("/*!")
        || (slice.starts_with("/**") && slice[3..] != *"/" && !slice[3..].starts_with('/'))
    {
        (3usize, true)
    } else if slice.starts_with("/*") {
        (2, true)
    } else if slice.starts_with("///") || slice.starts_with("//!") {
        (3, false)
    } else if slice.starts_with("//") || slice.starts_with("*/") {
        (2, false)
    } else if slice.starts_with('*') {
        (1, false)
    } else {
        return None;
    };
    let next_start = start + open_len;
    let mut next_end = end;
    if strip_close && next_start <= next_end && line[next_start..next_end].ends_with("*/") {
        next_end -= 2;
    }
    Some((next_start, next_end))
}

/// Maximum comment-wrapper peel layers (and thus distinct payload renderings)
/// inspected per candidate line. Bounds adversarial nesting to linear work per
/// line instead of quadratic rescanning/peeling.
const MAX_PEEL_LAYERS: usize = 32;

/// Visit every canonical payload of one non-code line as outer comment
/// wrappers are peeled. Intermediate comment-only slices are emitted up to
/// [`MAX_PEEL_LAYERS`] layers to keep key-set storage bounded, while wrapper
/// pointers keep advancing in O(n) past that cap so the innermost canonical
/// code slice is ALWAYS emitted (33+ nested comment wrappers cannot hide moved
/// production code).
fn for_each_comment_payload(trimmed: &str, mut visit: impl FnMut(&str)) {
    if let Some(code) = compact_similarity_code(trimmed) {
        visit(&code);
        return;
    }
    let line = trimmed;
    let block_ends = comment_block_end_map(line);
    let mut start = 0usize;
    let mut end = line.len();
    trim_comment_range(line, &mut start, &mut end);
    let mut layers = 0usize;
    let mut last_unvisited: Option<&str> = None;
    while let Some((mut next_start, mut next_end)) = strip_comment_wrapper_range(line, start, end) {
        layers += 1;
        trim_comment_range(line, &mut next_start, &mut next_end);
        if next_start >= next_end {
            break;
        }
        let slice = &line[next_start..next_end];
        let pure_block_comment =
            slice.starts_with("/*") && block_ends.get(&next_start).copied() == Some(next_end);
        if layers > MAX_PEEL_LAYERS {
            // Past the peel cap, keep advancing pointers in O(1) per iteration
            // without running O(L) `compact_similarity_code` inside the loop;
            // stop before stripping an unanchored `/* ... */ code` prefix so
            // the single final `compact_similarity_code` sees the full slice.
            if slice.starts_with("/*") && !pure_block_comment {
                last_unvisited = Some(slice);
                break;
            }
            last_unvisited = Some(slice);
            start = next_start;
            end = next_end;
            continue;
        }
        let pure_line_comment = slice.starts_with("//");
        if pure_line_comment || pure_block_comment {
            visit(slice);
            last_unvisited = None;
            start = next_start;
            end = next_end;
            continue;
        }
        if let Some(code) = compact_similarity_code(slice) {
            visit(&code);
            return;
        }
        visit(slice);
        last_unvisited = None;
        start = next_start;
        end = next_end;
    }
    if let Some(innermost) = last_unvisited {
        if let Some(code) = compact_similarity_code(innermost) {
            visit(&code);
        } else {
            visit(innermost);
        }
    }
}

fn candidate_similarity_canonical_hashes(trimmed: &str) -> Vec<u64> {
    let mut hashes = Vec::new();
    for_each_comment_payload(trimmed, |payload| {
        hashes.push(fnv1a_64(payload.as_bytes()));
    });
    hashes.sort_unstable();
    hashes.dedup();
    hashes
}

fn base_similarity_line_text(trimmed: &str) -> String {
    compact_similarity_code(trimmed).unwrap_or_else(|| trimmed.to_string())
}

#[cfg(test)]
fn candidate_similarity_line_texts(trimmed: &str) -> Vec<String> {
    let mut payloads = Vec::new();
    for_each_comment_payload(trimmed, |payload| {
        if !payloads.iter().any(|existing: &String| existing == payload) {
            payloads.push(payload.to_string());
        }
    });
    payloads
}

#[cfg(test)]
fn candidate_similarity_line_text(trimmed: &str) -> Option<String> {
    candidate_similarity_line_texts(trimmed).pop()
}

/// Normalize base `bytes` into a line-hash multiset: decode UTF-8 / UTF-16
/// BOM text, strip `\r`, trim whitespace, strip comments/whitespace outside
/// literals for code lines, and keep comment-only lines keyed by their raw
/// trimmed text (so a base comment line never matches a bare code payload).
fn accumulate_normalized_lines(bytes: &[u8], out: &mut NormalizedLineCounts) -> usize {
    let text = decode_similarity_text(bytes);
    let mut total = 0usize;
    for raw_line in text.split('\n') {
        let line = raw_line.replace('\r', "");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = base_similarity_line_text(trimmed);
        *out.entry(fnv1a_64(key.as_bytes())).or_default() += 1;
        total += 1;
    }
    total
}

/// Normalize candidate `bytes` into a per-line key-set index. Each candidate
/// line accepts its exact trimmed-line hash plus every canonical rendering
/// produced by comment/whitespace stripping and wrapper peeling, recorded as
/// one set so a single candidate line can still match at most one base line.
fn accumulate_candidate_lines(bytes: &[u8], out: &mut CandidateLineCounts) -> usize {
    let text = decode_similarity_text(bytes);
    let mut total = 0usize;
    for raw_line in text.split('\n') {
        let line = raw_line.replace('\r', "");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut keys: Vec<u64> = Vec::new();
        keys.push(fnv1a_64(trimmed.as_bytes()));
        keys.extend(candidate_similarity_canonical_hashes(trimmed));
        keys.sort_unstable();
        keys.dedup();
        if keys.len() == 1 {
            *out.exact.entry(keys[0]).or_default() += 1;
        } else if let Some(&id) = out.key_set_ids.get(&keys) {
            if let Some((_, count)) = out.key_sets.get_mut(&id) {
                *count += 1;
            }
        } else {
            let id = out.next_key_set_id;
            out.next_key_set_id = out.next_key_set_id.wrapping_add(1);
            for &key in &keys {
                out.by_key.entry(key).or_default().insert(id);
            }
            out.key_set_ids.insert(keys.clone(), id);
            out.key_sets.insert(id, (keys, 1));
        }
        out.total += 1;
        total += 1;
    }
    total
}

/// One-shot `git cat-file --batch-check` over every deleted production blob
/// OID, returning only blobs within the bounded scan size. Avoids spawning a
/// git process per (blob, untracked-file) pair.
fn git_cat_file_batch_check_sizes(
    workspace: &Path,
    oids: &[String],
) -> Result<BTreeMap<String, u64>, String> {
    let mut child = git_command(workspace, &["cat-file", "--batch-check"])?
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("spawn git cat-file --batch-check: {err}"))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "git cat-file --batch-check stdin unavailable".to_string())?;
    let requested = oids.to_vec();
    let writer = std::thread::spawn(move || -> Result<(), String> {
        for oid in requested {
            stdin
                .write_all(oid.as_bytes())
                .and_then(|()| stdin.write_all(b"\n"))
                .map_err(|err| format!("write git cat-file --batch-check stdin: {err}"))?;
        }
        Ok(())
    });
    let output = child
        .wait_with_output()
        .map_err(|err| format!("wait git cat-file --batch-check: {err}"))?;
    let writer_result = writer
        .join()
        .map_err(|_| "git cat-file --batch-check writer panicked".to_string())?;
    if !output.status.success() {
        return Err(format!(
            "git cat-file --batch-check failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    writer_result?;
    let mut sizes = BTreeMap::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let mut fields = line.split_whitespace();
        let Some(oid) = fields.next() else {
            continue;
        };
        let Some(kind) = fields.next() else {
            continue;
        };
        let Some(size_text) = fields.next() else {
            continue;
        };
        if kind != "blob" {
            continue;
        }
        if let Ok(size) = size_text.parse::<u64>()
            && size <= MAX_SCANNED_FILE_BYTES
        {
            sizes.insert(oid.to_string(), size);
        }
    }
    Ok(sizes)
}

/// Drain `count` bytes plus the trailing record newline from `reader`.
fn drain_batch_record(reader: &mut impl Read, count: u64) -> Result<(), String> {
    let mut remaining = count;
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let want = usize::try_from(remaining.min(scratch.len() as u64)).unwrap_or(0);
        reader
            .read_exact(&mut scratch[..want])
            .map_err(|err| format!("read git cat-file batch payload: {err}"))?;
        remaining -= u64::try_from(want).unwrap_or(0);
    }
    let mut newline = [0u8; 1];
    reader
        .read_exact(&mut newline)
        .map_err(|err| format!("read git cat-file batch separator: {err}"))?;
    Ok(())
}

/// Stream every deleted production blob through one `git cat-file --batch`
/// process, evaluate `base_lines_covered` against `union_counts` immediately
/// per blob, drop that blob's line map, and return only the matched OIDs.
/// Runtime is O(number of deleted blobs + total bytes) and peak memory stays
/// bounded by one blob's normalized line multiset.
#[allow(clippy::too_many_lines)]
fn read_deleted_blob_line_counts(
    workspace: &Path,
    oids: &[String],
    union_counts: &CandidateLineCounts,
) -> Result<BTreeSet<String>, String> {
    if oids.is_empty() {
        return Ok(BTreeSet::new());
    }
    let sizes = git_cat_file_batch_check_sizes(workspace, oids)?;
    if sizes.is_empty() {
        return Ok(BTreeSet::new());
    }
    let mut child = git_command(workspace, &["cat-file", "--batch"])?
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("spawn git cat-file --batch: {err}"))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "git cat-file --batch stdin unavailable".to_string())?;
    let requested: Vec<String> = sizes.keys().cloned().collect();
    let writer_oids = requested.clone();
    let writer = std::thread::spawn(move || -> Result<(), String> {
        for oid in writer_oids {
            stdin
                .write_all(oid.as_bytes())
                .and_then(|()| stdin.write_all(b"\n"))
                .map_err(|err| format!("write git cat-file --batch stdin: {err}"))?;
        }
        Ok(())
    });
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "git cat-file --batch stdout unavailable".to_string())?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| "git cat-file --batch stderr unavailable".to_string())?;
    let stderr_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });
    let mut reader = std::io::BufReader::new(stdout);
    let mut matched: BTreeSet<String> = BTreeSet::new();
    let mut read_error: Option<String> = None;
    for oid in &requested {
        let mut header = String::new();
        let read = reader
            .read_line(&mut header)
            .map_err(|err| format!("read git cat-file --batch header: {err}"))?;
        if read == 0 {
            read_error = Some("git cat-file --batch ended unexpectedly".to_string());
            break;
        }
        let header = header.trim_end_matches(['\n', '\r']);
        let mut fields = header.split_whitespace();
        let got_oid = fields.next().unwrap_or("");
        let kind = fields.next().unwrap_or("");
        let size_text = fields.next().unwrap_or("");
        if kind == "missing" {
            continue;
        }
        let Ok(size) = size_text.parse::<u64>() else {
            read_error = Some(format!("unexpected git cat-file --batch header `{header}`"));
            break;
        };
        if got_oid != oid || kind != "blob" || size > MAX_SCANNED_FILE_BYTES {
            if let Err(err) = drain_batch_record(&mut reader, size) {
                read_error = Some(err);
                break;
            }
            continue;
        }
        let mut blob = Vec::with_capacity(usize::try_from(size).unwrap_or(0));
        if let Err(err) = reader.by_ref().take(size).read_to_end(&mut blob) {
            read_error = Some(format!("read git cat-file --batch blob: {err}"));
            break;
        }
        let mut newline = [0u8; 1];
        if let Err(err) = reader.read_exact(&mut newline) {
            read_error = Some(format!("read git cat-file --batch separator: {err}"));
            break;
        }
        let mut counts = BTreeMap::new();
        let total = accumulate_normalized_lines(&blob, &mut counts);
        if base_lines_covered(&counts, total, union_counts) {
            matched.insert(oid.clone());
        }
    }
    drop(reader);
    if read_error.is_some() {
        let _ = child.kill();
    }
    let status = child
        .wait()
        .map_err(|err| format!("wait git cat-file --batch: {err}"))?;
    let writer_result = writer
        .join()
        .map_err(|_| "git cat-file --batch writer panicked".to_string())?;
    let stderr_bytes = stderr_reader.join().unwrap_or_default();
    if let Some(err) = read_error {
        return Err(err);
    }
    if !status.success() {
        return Err(format!(
            "git cat-file --batch failed ({}): {}",
            status,
            String::from_utf8_lossy(&stderr_bytes).trim()
        ));
    }
    writer_result?;
    Ok(matched)
}

#[derive(Debug, Clone)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: usize,
}

fn add_flow_edge(graph: &mut [Vec<FlowEdge>], from: usize, to: usize, cap: usize) {
    let rev_to = graph[to].len();
    let rev_from = graph[from].len();
    graph[from].push(FlowEdge {
        to,
        rev: rev_to,
        cap,
    });
    graph[to].push(FlowEdge {
        to: from,
        rev: rev_from,
        cap: 0,
    });
}

fn flow_dfs(
    graph: &mut [Vec<FlowEdge>],
    node: usize,
    sink: usize,
    limit: usize,
    level: &[usize],
    it: &mut [usize],
) -> Option<usize> {
    if node == sink {
        return Some(limit);
    }
    while it[node] < graph[node].len() {
        let idx = it[node];
        let (to, rev, cap) = {
            let edge = &graph[node][idx];
            (edge.to, edge.rev, edge.cap)
        };
        if cap > 0
            && level.get(to).copied() == level[node].checked_add(1)
            && let Some(pushed) = flow_dfs(graph, to, sink, limit.min(cap), level, it)
        {
            graph[node][idx].cap -= pushed;
            graph[to][rev].cap += pushed;
            return Some(pushed);
        }
        it[node] += 1;
    }
    None
}

fn max_flow(graph: &mut [Vec<FlowEdge>], source: usize, sink: usize) -> usize {
    let mut flow = 0usize;
    loop {
        let mut level = vec![usize::MAX; graph.len()];
        level[source] = 0;
        let mut queue = VecDeque::new();
        queue.push_back(source);
        while let Some(node) = queue.pop_front() {
            for edge in &graph[node] {
                if edge.cap > 0 && level[edge.to] == usize::MAX {
                    level[edge.to] = level[node] + 1;
                    queue.push_back(edge.to);
                }
            }
        }
        if level[sink] == usize::MAX {
            break;
        }
        let mut it = vec![0usize; graph.len()];
        while let Some(pushed) = flow_dfs(graph, source, sink, usize::MAX, &level, &mut it) {
            if pushed == 0 {
                break;
            }
            flow += pushed;
        }
    }
    flow
}

/// Maximum one-to-one line matches between base keys and candidate lines,
/// where each candidate line may match at most one base line (via any key in
/// its accepted set) and each base line may be matched at most once.
fn count_common_lines(base: &NormalizedLineCounts, candidate: &CandidateLineCounts) -> usize {
    let mut remaining: BTreeMap<u64, usize> = base.clone();
    let mut common = 0usize;
    // Singleton key sets can only match their own base key, so allocate them
    // greedily first. Iterating base keys keeps this proportional to the base
    // blob, not the whole candidate index.
    for (&key, cap) in &mut remaining {
        if *cap == 0 {
            continue;
        }
        if let Some(&count) = candidate.exact.get(&key) {
            let hit = (*cap).min(count);
            *cap -= hit;
            common += hit;
        }
    }
    // Multi-key sets can only contribute when they touch a base key that still
    // has remaining capacity; collect them through the candidate hash index.
    let mut flexible_ids: BTreeSet<u32> = BTreeSet::new();
    for (&key, &cap) in &remaining {
        if cap == 0 {
            continue;
        }
        if let Some(ids) = candidate.by_key.get(&key) {
            flexible_ids.extend(ids.iter().copied());
        }
    }
    if flexible_ids.is_empty() {
        return common;
    }
    let flexible: Vec<(&[u64], usize)> = flexible_ids
        .iter()
        .filter_map(|id| {
            candidate
                .key_sets
                .get(id)
                .map(|(set, count)| (set.as_slice(), *count))
        })
        .collect();
    let mut key_index: BTreeMap<u64, usize> = BTreeMap::new();
    for (set, _count) in &flexible {
        for &key in *set {
            if remaining.get(&key).is_some_and(|cap| *cap > 0) {
                key_index.entry(key).or_insert(0);
            }
        }
    }
    if key_index.is_empty() {
        return common;
    }
    let item_count = flexible.len();
    let source = 0usize;
    let item_base = 1usize;
    let key_base = item_base + item_count;
    for (idx, slot) in key_index.values_mut().enumerate() {
        *slot = key_base + idx;
    }
    let sink = key_base + key_index.len();
    let mut graph: Vec<Vec<FlowEdge>> = vec![Vec::new(); sink + 1];
    for (&key, &cap) in &remaining {
        if cap > 0
            && let Some(&node) = key_index.get(&key)
        {
            add_flow_edge(&mut graph, node, sink, cap);
        }
    }
    for (idx, (set, count)) in flexible.iter().enumerate() {
        let item_node = item_base + idx;
        add_flow_edge(&mut graph, source, item_node, *count);
        for &key in *set {
            if let Some(&key_node) = key_index.get(&key) {
                add_flow_edge(&mut graph, item_node, key_node, *count);
            }
        }
    }
    common + max_flow(&mut graph, source, sink)
}

/// True when at least half of a base file's normalized lines are covered by
/// the union of all untracked non-prod files, with one-to-one per-line
/// matching so a candidate line can never cover two base lines.
fn base_lines_covered(
    base_counts: &NormalizedLineCounts,
    base_total: usize,
    union_counts: &CandidateLineCounts,
) -> bool {
    if base_total == 0 {
        return false;
    }
    let common = count_common_lines(base_counts, union_counts);
    common.saturating_mul(2) >= base_total
}

/// Detect production blobs deleted/replaced while the same content (or a
/// renamed variant) lands under a `non_prod_globs` path. Such a move must not
/// grant negative production LOC credit that launders new production bloat.
#[allow(clippy::too_many_lines)]
fn collect_moved_out_prod_paths(
    workspace: &Path,
    merge_base: &str,
    cfg: &AbPolicyConfig,
    visible_untracked: &[String],
    index_file: &Path,
) -> Result<BTreeSet<String>, String> {
    let mut moved_out = BTreeSet::new();
    let diff_envs = [
        ("GIT_ATTR_SOURCE", OsStr::new(merge_base)),
        ("GIT_INDEX_FILE", index_file.as_os_str()),
    ];
    let rename = git_raw_output_with_env(
        workspace,
        &[
            "diff",
            "--find-renames",
            "--name-status",
            "-z",
            merge_base,
            "--",
        ],
        &diff_envs,
    )?;
    if !rename.status.success() {
        return Err(format!(
            "git diff --find-renames {merge_base} failed: {}",
            String::from_utf8_lossy(&rename.stderr).trim()
        ));
    }
    let tokens: Vec<&[u8]> = rename
        .stdout
        .split(|byte| *byte == 0)
        .filter(|token| !token.is_empty())
        .collect();
    let mut idx = 0usize;
    while idx < tokens.len() {
        let status = decode_git_utf8_path(tokens[idx], "git diff --name-status")?;
        if status.starts_with('R') || status.starts_with('C') {
            if idx + 2 >= tokens.len() {
                break;
            }
            let old_path = decode_git_utf8_path(tokens[idx + 1], "git diff --name-status")?;
            let new_path = decode_git_utf8_path(tokens[idx + 2], "git diff --name-status")?;
            if status.starts_with('R')
                && !is_non_prod_path(cfg, &old_path)
                && is_non_prod_path(cfg, &new_path)
            {
                moved_out.insert(old_path);
            }
            idx += 3;
        } else {
            if idx + 1 >= tokens.len() {
                break;
            }
            idx += 2;
        }
    }

    // Exact-content moves/copies caught via raw blob OIDs as a fallback when
    // rename similarity detection is unavailable or below threshold.
    let raw = git_raw_output_with_env(
        workspace,
        &[
            "diff",
            "--raw",
            "--no-abbrev",
            "--no-renames",
            "-z",
            merge_base,
            "--",
        ],
        &diff_envs,
    )?;
    if !raw.status.success() {
        return Err(format!(
            "git diff --raw {merge_base} failed: {}",
            String::from_utf8_lossy(&raw.stderr).trim()
        ));
    }
    let mut tokens = raw
        .stdout
        .split(|byte| *byte == 0)
        .filter(|token| !token.is_empty());
    let mut deleted_by_blob: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut added_non_prod_blobs: BTreeSet<String> = BTreeSet::new();
    let mut tracked_non_prod_paths: BTreeSet<String> = BTreeSet::new();
    while let Some(header) = tokens.next() {
        let Some(path_bytes) = tokens.next() else {
            break;
        };
        let header_str = String::from_utf8_lossy(header);
        let Some(rest) = header_str.strip_prefix(':') else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let _old_mode = parts.next();
        let _new_mode = parts.next();
        let Some(old_sha) = parts.next() else {
            continue;
        };
        let Some(new_sha) = parts.next() else {
            continue;
        };
        let Some(status) = parts.next() else {
            continue;
        };
        let path = decode_git_utf8_path(path_bytes, "git diff --raw")?;
        let is_zero = |sha: &str| sha.bytes().all(|byte| byte == b'0');
        let non_prod = is_non_prod_path(cfg, &path);
        if status.starts_with('D') && !is_zero(old_sha) && !non_prod {
            deleted_by_blob
                .entry(old_sha.to_string())
                .or_default()
                .push(path.clone());
        }
        if (status.starts_with('A') || status.starts_with('M') || status.starts_with('T'))
            && non_prod
        {
            if !is_zero(new_sha) {
                added_non_prod_blobs.insert(new_sha.to_string());
            }
            tracked_non_prod_paths.insert(path);
        }
    }
    // Untracked and tracked added/modified non-prod regular files can receive
    // a moved production blob just as well as committed renames. Hash their
    // blob OIDs for exact matches and aggregate normalized line hashes across
    // the UNION of all non-prod regular files so deleting tracked `src/big.rs`
    // + writing either untracked or tracked `docs/big.rs` (even with
    // CRLF/whitespace/padding/UTF-16/3-way split modifications) cannot launder
    // the deletion into negative prod LOC. Each distinct deleted production
    // blob is loaded once through a single `git cat-file --batch` pass (no
    // O(D x U) spawns).
    let mut similar_non_prod_blobs: BTreeSet<String> = BTreeSet::new();
    let deleted_blob_oids: Vec<String> = deleted_by_blob.keys().cloned().collect();
    let mut non_prod_union_lines = CandidateLineCounts::default();
    if !deleted_blob_oids.is_empty() {
        for path in visible_untracked {
            if !is_non_prod_path(cfg, path) {
                continue;
            }
            let label = format!("untracked file `{path}`");
            match scan_path_safely(&workspace.join(path), &label)? {
                ScannedEntry::Regular(bytes) => {
                    let oid = git_blob_oid(&bytes);
                    added_non_prod_blobs.insert(oid);
                    accumulate_candidate_lines(&bytes, &mut non_prod_union_lines);
                }
                ScannedEntry::Symlink(_) | ScannedEntry::Skipped | ScannedEntry::Missing => {}
            }
        }
        for path in tracked_non_prod_paths {
            let label = format!("tracked non-prod file `{path}`");
            match scan_path_safely(&workspace.join(&path), &label)? {
                ScannedEntry::Regular(bytes) => {
                    let oid = git_blob_oid(&bytes);
                    added_non_prod_blobs.insert(oid);
                    accumulate_candidate_lines(&bytes, &mut non_prod_union_lines);
                }
                ScannedEntry::Symlink(_) | ScannedEntry::Skipped | ScannedEntry::Missing => {}
            }
        }
        if non_prod_union_lines.total > 0 {
            similar_non_prod_blobs = read_deleted_blob_line_counts(
                workspace,
                &deleted_blob_oids,
                &non_prod_union_lines,
            )?;
        }
    }
    for (sha, paths) in deleted_by_blob {
        if added_non_prod_blobs.contains(&sha) || similar_non_prod_blobs.contains(&sha) {
            moved_out.extend(paths);
        }
    }
    Ok(moved_out)
}

/// Compute the production/test LOC split against the merge base of
/// `<git_base>` and `HEAD`, plus untracked non-ignored files in the working
/// tree. Uses `--no-renames` and NUL-delimited numstat output so renames and
/// quoted paths cannot hide production locally or dodge `non_prod_globs`.
/// Diff attributes are anchored to the merge base (`GIT_ATTR_SOURCE`) and any
/// binary-suppressed text rows are line-counted instead of silently skipped.
#[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
pub fn compute_diff_stats(
    workspace: &Path,
    git_base: &str,
    cfg: &AbPolicyConfig,
) -> Result<DiffStats, String> {
    compute_diff_stats_with_untracked(workspace, git_base, cfg, None)
}

/// Same as [`compute_diff_stats`], optionally reusing a previously computed
/// `(merge_base, visible_untracked)` list so `verify` computes visible
/// untracked paths only once instead of 3 times.
#[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
pub(crate) fn compute_diff_stats_with_untracked(
    workspace: &Path,
    git_base: &str,
    cfg: &AbPolicyConfig,
    cached_untracked: Option<(&str, &[String])>,
) -> Result<DiffStats, String> {
    validate_git_ref(git_base)?;
    reject_hidden_index_flags(workspace)?;
    let merge_base = resolve_merge_base(workspace, git_base)?;
    reject_hazardous_candidate_gitattributes(workspace, &merge_base)?;
    let owned_untracked: Vec<String>;
    let visible_untracked: &[String] = match cached_untracked {
        Some((cached_base, paths)) if cached_base == merge_base => paths,
        _ => {
            owned_untracked = list_visible_untracked(workspace, &merge_base)?;
            &owned_untracked
        }
    };
    let fresh_index = ZeroStatIndexGuard::create(workspace)?;
    let moved_out_prod = collect_moved_out_prod_paths(
        workspace,
        &merge_base,
        cfg,
        visible_untracked,
        fresh_index.index_path(),
    )?;
    let out = git_raw_output_with_env(
        workspace,
        &["diff", "--no-renames", "--numstat", "-z", &merge_base, "--"],
        &[
            ("GIT_ATTR_SOURCE", OsStr::new(merge_base.as_str())),
            ("GIT_INDEX_FILE", fresh_index.index_path().as_os_str()),
        ],
    )?;
    if !out.status.success() {
        return Err(format!(
            "git diff --numstat {merge_base} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }

    let mut files_changed = 0usize;
    let mut insertions = 0u64;
    let mut deletions = 0u64;
    let mut prod_ins = 0u64;
    let mut prod_del = 0u64;
    let mut test_ins = 0u64;
    let mut test_del = 0u64;
    let mut binary_rows: Vec<String> = Vec::new();

    for record in out.stdout.split(|byte| *byte == 0) {
        if record.is_empty() {
            continue;
        }
        let mut fields = record.splitn(3, |byte| *byte == b'\t');
        let add_bytes = fields.next().unwrap_or(b"");
        let del_bytes = fields.next().unwrap_or(b"");
        let path_bytes = fields.next().unwrap_or(b"");
        files_changed += 1;
        let path = decode_git_utf8_path(path_bytes, "git diff --numstat")?;
        let (Ok(add_s), Ok(del_s)) = (
            std::str::from_utf8(add_bytes),
            std::str::from_utf8(del_bytes),
        ) else {
            binary_rows.push(path);
            continue;
        };
        // Binary / attribute-suppressed / submodule numstat rows use `-`.
        let (Ok(add), Ok(del)) = (add_s.parse::<u64>(), del_s.parse::<u64>()) else {
            binary_rows.push(path);
            continue;
        };
        insertions += add;
        deletions += del;
        if is_non_prod_path(cfg, &path) {
            test_ins += add;
            test_del += del;
        } else if moved_out_prod.contains(&path) {
            // Production blob moved into a non-prod glob: no prod_del credit.
            test_del += del;
        } else {
            prod_ins += add;
            prod_del += del;
        }
    }

    // A `- -` numstat row can hide text LOC via `.gitattributes binary` or a
    // base attribute override. Fall back to line-counting non-binary files;
    // genuinely binary content (NUL byte under a binary extension) is
    // skipped ONLY when the remaining bytes are not text/source, while text
    // content (including `#[path = "evil.so"]`-style source hidden behind a
    // binary extension plus a NUL) is counted so suppression can never hide
    // production LOC. Working-tree reads never follow symlinks or open special
    // files and are bounded in memory/time.
    for path in binary_rows {
        let working_path = workspace.join(&path);
        let label = format!("changed path `{path}`");
        let working_entry = scan_path_safely(&working_path, &label)?;
        let working_bytes: Option<&[u8]> = match &working_entry {
            ScannedEntry::Regular(bytes) | ScannedEntry::Symlink(bytes) => Some(bytes),
            ScannedEntry::Skipped => continue, // directory/submodule: not a text file
            ScannedEntry::Missing => None,
        };
        let base_bytes = read_base_blob(workspace, &merge_base, &path)?;
        if working_bytes.is_none() && base_bytes.is_none() {
            continue;
        }
        let looks_binary = working_bytes.is_some_and(|bytes| bytes.contains(&0))
            || base_bytes
                .as_deref()
                .is_some_and(|bytes| bytes.contains(&0));
        let hidden_text = working_bytes.is_some_and(is_text_content_with_embedded_nul)
            || base_bytes
                .as_deref()
                .is_some_and(is_text_content_with_embedded_nul);
        if is_known_binary_extension(&path) && looks_binary && !hidden_text {
            continue;
        }
        let add = working_bytes.map_or(0, count_text_lines);
        let del = base_bytes.as_deref().map_or(0, count_text_lines);
        insertions += add;
        deletions += del;
        if is_non_prod_path(cfg, &path) {
            test_ins += add;
            test_del += del;
        } else if moved_out_prod.contains(&path) {
            test_del += del;
        } else {
            prod_ins += add;
            prod_del += del;
        }
    }

    // Untracked production files are part of the candidate diff: include
    // every non-ignored untracked file -- including files hidden by a
    // candidate-added `.gitignore` entry that the base ref did not ignore --
    // in the LOC accounting and classify it through the same `non_prod_globs`
    // rules. Reads never follow symlinks, reject special files, and are
    // bounded so `/dev/zero` symlinks or FIFOs cannot hang or OOM verify.
    for path in visible_untracked {
        let label = format!("untracked file `{path}`");
        let entry = scan_path_safely(&workspace.join(path), &label)?;
        let bytes = match entry {
            ScannedEntry::Regular(bytes) | ScannedEntry::Symlink(bytes) => bytes,
            ScannedEntry::Skipped | ScannedEntry::Missing => continue,
        };
        let lines = count_text_lines(&bytes);
        files_changed += 1;
        insertions += lines;
        if is_non_prod_path(cfg, path) {
            test_ins += lines;
        } else {
            prod_ins += lines;
        }
    }

    let net_loc = insertions as i64 - deletions as i64;
    let prod_net_loc = prod_ins as i64 - prod_del as i64;
    let test_net_loc = test_ins as i64 - test_del as i64;
    let bloat_ok = cfg.max_prod_net_loc.is_none_or(|cap| prod_net_loc <= cap);

    Ok(DiffStats {
        files_changed,
        insertions,
        deletions,
        net_loc,
        prod_net_loc,
        test_net_loc,
        max_prod_net_loc: cfg.max_prod_net_loc,
        bloat_ok,
    })
}

/// Extract the display name from a raw git `author ` or `committer ` header
/// value (`<name> <<email>> <timestamp> <tz>`).
fn parse_raw_commit_ident_name(value: &[u8]) -> String {
    let name_bytes = value
        .iter()
        .rposition(|&byte| byte == b'<')
        .map_or(value, |pos| &value[..pos]);
    String::from_utf8_lossy(name_bytes).trim().to_string()
}

/// Whether `ch` is an ASCII/Unicode control character or invisible format
/// character (zero-width, BOM, word-joiner, or bidi control) that could split
/// or mask a forbidden author/committer identity, subject, or trailer.
fn is_control_or_invisible(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

/// Strip Unicode control and invisible formatting characters so injected
/// control bytes (`\x1f`, `\0`) or zero-width/BOM/bidi chars cannot split or
/// mask a forbidden identity, subject, or trailer.
fn strip_controls_and_invisible(text: &str) -> String {
    text.chars()
        .filter(|&ch| !is_control_or_invisible(ch))
        .collect()
}

/// Split raw commit object bytes into `(headers, body)` at the first empty
/// line, tolerating both LF (`\n\n`) and CRLF (`\r\n\r\n`) line endings so
/// CRLF headers never swallow the commit body.
fn split_commit_headers_and_body(raw: &[u8]) -> (&[u8], &[u8]) {
    let mut offset = 0usize;
    while offset < raw.len() {
        let line_end = raw[offset..]
            .iter()
            .position(|&byte| byte == b'\n')
            .map_or(raw.len(), |rel| offset + rel);
        let line = raw[offset..line_end]
            .strip_suffix(b"\r")
            .unwrap_or(&raw[offset..line_end]);
        if line.is_empty() {
            let body_start = (line_end + 1).min(raw.len());
            return (&raw[..offset], &raw[body_start..]);
        }
        if line_end == raw.len() {
            break;
        }
        offset = line_end + 1;
    }
    (raw, &[])
}

/// Parse one raw git commit object payload into `(author, committer, subject,
/// has_forbidden_trailer)`. Splits at the first empty line (LF or CRLF),
/// computes `subject` matching Git `%s` (skip leading blank lines, join the
/// first paragraph's lines with spaces), and scans the entire raw body bytes
/// (including any bytes after embedded NUL bytes) with Unicode control and
/// invisible-char stripping.
fn parse_raw_commit_object(raw: &[u8]) -> (String, String, String, bool) {
    let (headers, body) = split_commit_headers_and_body(raw);

    let mut author = String::new();
    let mut committer = String::new();
    for raw_line in headers.split(|&byte| byte == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if let Some(rest) = line.strip_prefix(b"author ") {
            author = parse_raw_commit_ident_name(rest);
        } else if let Some(rest) = line.strip_prefix(b"committer ") {
            committer = parse_raw_commit_ident_name(rest);
        }
    }

    let mut subject_lines = Vec::new();
    for raw_line in body.split(|&byte| byte == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        let cleaned = strip_controls_and_invisible(&String::from_utf8_lossy(line));
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            if !subject_lines.is_empty() {
                break;
            }
            continue;
        }
        subject_lines.push(trimmed.to_string());
    }
    let subject = subject_lines.join(" ");

    let has_trailer = body.split(|&byte| byte == b'\n').any(|raw_line| {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        line.split(|&byte| byte == 0).any(|segment| {
            let decoded = String::from_utf8_lossy(segment);
            let cleaned = strip_controls_and_invisible(&decoded);
            let trimmed = cleaned.trim_start();
            let prefix_len = "co-authored-by".len();
            if let Some(prefix) = trimmed.get(..prefix_len)
                && prefix.eq_ignore_ascii_case("co-authored-by")
            {
                trimmed[prefix_len..].trim_start().starts_with(':')
            } else {
                false
            }
        })
    });

    (author, committer, subject, has_trailer)
}

/// Inspect `<git_base>..HEAD` via `git rev-list` plus a single length-prefixed
/// `git cat-file --batch` pass over the raw binary commit objects, returning
/// both commit subjects and (when `check_hygiene` is true) commit-hygiene
/// violations. Length-prefixed binary object parsing prevents `\x1f` field
/// shifting and embedded-NUL truncation of trailers.
#[allow(clippy::too_many_lines)]
pub(crate) fn inspect_commits(
    workspace: &Path,
    git_base: &str,
    check_hygiene: bool,
) -> Result<(Vec<String>, Vec<AbViolation>), String> {
    validate_git_ref(git_base)?;
    let range = format!("{git_base}..HEAD");
    let rev_list = git_raw_output(workspace, &["rev-list", &range])?;
    if !rev_list.status.success() {
        return Err(format!(
            "git rev-list {range} failed: {}",
            String::from_utf8_lossy(&rev_list.stderr).trim()
        ));
    }
    let shas: Vec<String> = String::from_utf8_lossy(&rev_list.stdout)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect();
    if shas.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut child = git_command(workspace, &["cat-file", "--batch"])?
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("spawn git cat-file --batch for commits: {err}"))?;
    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err("git cat-file --batch stdin unavailable".to_string());
    };
    let Some(stdout) = child.stdout.take() else {
        drop(stdin);
        let _ = child.kill();
        let _ = child.wait();
        return Err("git cat-file --batch stdout unavailable".to_string());
    };
    let Some(mut stderr) = child.stderr.take() else {
        drop(stdin);
        drop(stdout);
        let _ = child.kill();
        let _ = child.wait();
        return Err("git cat-file --batch stderr unavailable".to_string());
    };
    let writer_shas = shas.clone();
    let writer = std::thread::spawn(move || -> Result<(), String> {
        for sha in writer_shas {
            stdin
                .write_all(sha.as_bytes())
                .and_then(|()| stdin.write_all(b"\n"))
                .map_err(|err| format!("write git cat-file --batch stdin: {err}"))?;
        }
        Ok(())
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });

    let mut reader = std::io::BufReader::new(stdout);
    let mut subjects = Vec::new();
    let mut violations = Vec::new();
    let mut read_error: Option<String> = None;

    for sha in &shas {
        let mut header = String::new();
        let read = match reader.read_line(&mut header) {
            Ok(read) => read,
            Err(err) => {
                read_error = Some(format!("read git cat-file --batch commit header: {err}"));
                break;
            }
        };
        if read == 0 {
            read_error =
                Some("git cat-file --batch ended unexpectedly reading commits".to_string());
            break;
        }
        let header = header.trim_end_matches(['\n', '\r']);
        let mut fields = header.split_whitespace();
        let got_oid = fields.next().unwrap_or("");
        let kind = fields.next().unwrap_or("");
        let size_text = fields.next().unwrap_or("");
        let Ok(size) = size_text.parse::<u64>() else {
            read_error = Some(format!(
                "unexpected git cat-file --batch commit header `{header}`"
            ));
            break;
        };
        if got_oid != sha || kind != "commit" {
            read_error = Some(format!(
                "unexpected git cat-file --batch commit entry `{header}` (expected commit `{sha}`)"
            ));
            let _ = drain_batch_record(&mut reader, size);
            break;
        }
        if size > MAX_SCANNED_FILE_BYTES {
            read_error = Some(format!(
                "commit `{sha}` exceeds maximum commit object size ({size} bytes)"
            ));
            let _ = drain_batch_record(&mut reader, size);
            break;
        }
        let size_usize = usize::try_from(size).unwrap_or(0);
        let mut raw = vec![0u8; size_usize];
        if let Err(err) = reader.read_exact(&mut raw) {
            read_error = Some(format!("read commit `{sha}` payload: {err}"));
            break;
        }
        let mut newline = [0u8; 1];
        if let Err(err) = reader.read_exact(&mut newline) {
            read_error = Some(format!("read commit `{sha}` separator: {err}"));
            break;
        }

        let (author, committer, subject, has_trailer) = parse_raw_commit_object(&raw);
        if !subject.is_empty() {
            subjects.push(subject);
        }
        if !check_hygiene {
            continue;
        }
        let normalized_identity = format!(
            "{} {}",
            strip_controls_and_invisible(&author),
            strip_controls_and_invisible(&committer)
        )
        .to_lowercase();
        if normalized_identity.contains("bytedance user") {
            violations.push(AbViolation::new(
                "contract_hygiene",
                "commit-identity",
                String::new(),
                format!("forbidden author/committer `{author}`/`{committer}`"),
                Some(sha.chars().take(12).collect()),
            ));
        }
        if has_trailer {
            violations.push(AbViolation::new(
                "contract_hygiene",
                "commit-trailer",
                String::new(),
                "commit carries a forbidden Co-Authored-By trailer",
                Some(sha.chars().take(12).collect()),
            ));
        }
    }

    drop(reader);
    if read_error.is_some() {
        let _ = child.kill();
    }
    let status = child
        .wait()
        .map_err(|err| format!("wait git cat-file --batch for commits: {err}"))?;
    let writer_result = writer
        .join()
        .map_err(|_| "git cat-file --batch commit writer panicked".to_string())?;
    let stderr_bytes = stderr_reader.join().unwrap_or_default();
    if let Some(err) = read_error {
        return Err(err);
    }
    if !status.success() {
        return Err(format!(
            "git cat-file --batch for commits failed ({status}): {}",
            String::from_utf8_lossy(&stderr_bytes).trim()
        ));
    }
    writer_result?;
    Ok((subjects, violations))
}

/// Scan `<git_base>..HEAD` for forbidden trailers/identities in one `git log` call.
pub fn check_commit_hygiene(workspace: &Path, git_base: &str) -> Result<Vec<AbViolation>, String> {
    inspect_commits(workspace, git_base, true).map(|(_, violations)| violations)
}

// ---------------------------------------------------------------------------
// Policy classification
// ---------------------------------------------------------------------------

/// Lowercased subject carries a performance/tuning/benchmark claim.
fn is_performance_subject(lower: &str) -> bool {
    ["perf", "tune", "bench"]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
        || [
            "perf(",
            "benchmark",
            "speedup",
            "latency",
            "throughput",
            "ab test",
            "a/b",
        ]
        .iter()
        .any(|needle| lower.contains(needle))
}

/// Whether a subject is explicitly exempt via a `fix(`/`docs(` scope.
fn is_exempt_subject(lower: &str) -> bool {
    lower.starts_with("fix(") || lower.starts_with("docs(")
}

/// Classify the verification policy with strict precedence.
///
/// Precedence: meta-path globs > performance subjects > paired-path globs
/// (non-fix/docs) > [`AbPolicy::DirectVerify`]. Explicit overrides may
/// strengthen the automatic classification, but `--ab-policy direct` and
/// `--ab-policy paired` can never downgrade an automatically classified
/// [`AbPolicy::MetaAbLocked`] change.
pub fn classify_ab_policy(
    cfg: &AbPolicyConfig,
    commit_subjects: &[String],
    changed_paths: &[String],
    override_mode: Option<&str>,
) -> Result<AbPolicy, String> {
    if let Some(mode) = override_mode
        && !matches!(mode, "auto" | "direct" | "paired" | "meta")
    {
        return Err(format!(
            "invalid --ab-policy `{mode}` (expected auto|direct|paired|meta)"
        ));
    }

    let auto = classify_ab_policy_auto(cfg, commit_subjects, changed_paths);

    match override_mode {
        None | Some("auto") => Ok(auto),
        Some("direct") => Ok(match auto {
            AbPolicy::MetaAbLocked { .. } => auto,
            _ => AbPolicy::DirectVerify {},
        }),
        Some("paired") => Ok(match auto {
            AbPolicy::MetaAbLocked { .. } => auto,
            _ => AbPolicy::PairedAbRequired {
                reason: AbReason::ManualOverride {},
            },
        }),
        Some("meta") => Ok(AbPolicy::MetaAbLocked {
            reason: AbReason::ManualOverride {},
        }),
        Some(other) => Err(format!(
            "invalid --ab-policy `{other}` (expected auto|direct|paired|meta)"
        )),
    }
}

/// Automatic classification (no explicit override): meta paths > performance
/// subjects > paired paths > DirectVerify.
fn classify_ab_policy_auto(
    cfg: &AbPolicyConfig,
    commit_subjects: &[String],
    changed_paths: &[String],
) -> AbPolicy {
    if changed_paths
        .iter()
        .any(|path| cfg.meta_paths.iter().any(|g| rule_matches_path(g, path)))
    {
        return AbPolicy::MetaAbLocked {
            reason: AbReason::MetaVerificationSurface {},
        };
    }

    let lowered: Vec<String> = commit_subjects
        .iter()
        .map(|s| s.trim().to_lowercase())
        .collect();

    for subject in &lowered {
        if !is_exempt_subject(subject) && is_performance_subject(subject) {
            return AbPolicy::PairedAbRequired {
                reason: AbReason::PerformanceOrTuningClaim {},
            };
        }
    }

    // A `fix(`/`docs(` subject never exempts a change that touches a
    // configured paired_paths glob: the path contract is unconditional.
    if changed_paths
        .iter()
        .any(|path| cfg.paired_paths.iter().any(|g| rule_matches_path(g, path)))
    {
        return AbPolicy::PairedAbRequired {
            reason: AbReason::PolicyOrHotPathRefactor {},
        };
    }

    AbPolicy::DirectVerify {}
}

/// Collect commit subjects (`%s`) in `git_base..HEAD`, propagating git
/// failures fail-closed.
pub fn collect_commit_subjects(workspace: &Path, git_base: &str) -> Result<Vec<String>, String> {
    inspect_commits(workspace, git_base, false).map(|(subjects, _)| subjects)
}

// ---------------------------------------------------------------------------
// Statistics: median / IQR / Amdahl / ROI
// ---------------------------------------------------------------------------

/// Median of u64 samples (linear interpolation for even counts).
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::manual_midpoint)]
pub fn median_ms(samples: &[u64]) -> f64 {
    median_u64(samples)
}

/// Median of non-negative integer samples (linear interpolation for even
/// counts). Shared by the millisecond and microsecond timing paths.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::manual_midpoint)]
fn median_u64(samples: &[u64]) -> f64 {
    let mut sorted: Vec<u64> = samples.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        return sorted[n / 2] as f64;
    }
    let (lo, hi) = (sorted[n / 2 - 1] as f64, sorted[n / 2] as f64);
    (lo + hi) / 2.0
}

/// Linear-interpolated percentile of sorted f64 values.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        return sorted[lo];
    }
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Raw (unrounded) interquartile range of integer samples.
#[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
fn iqr_value(samples: &[u64]) -> f64 {
    let mut sorted: Vec<f64> = samples.iter().map(|&x| x as f64).collect();
    sorted.sort_by(f64::total_cmp);
    let q1 = percentile_sorted(&sorted, 0.25);
    let q3 = percentile_sorted(&sorted, 0.75);
    (q3 - q1).max(0.0)
}

/// Interquartile range (Q3 - Q1) rounded to whole milliseconds.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn iqr_ms(samples: &[u64]) -> u64 {
    iqr_value(samples).round() as u64
}

/// Interquartile range (Q3 - Q1) rounded to whole microseconds.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn iqr_us(samples_us: &[u64]) -> u64 {
    iqr_value(samples_us).round() as u64
}

/// Relative dispersion `IQR / median` of a sample series, or `None` when the
/// median is non-positive or the ratio is non-finite.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn relative_iqr(samples: &[u64]) -> Option<f64> {
    let median = median_u64(samples);
    if !median.is_finite() || median <= 0.0 {
        return None;
    }
    let ratio = iqr_value(samples) / median;
    ratio.is_finite().then_some(ratio)
}

/// Amdahl theoretical end-to-end speedup `1 / ((1 - w) + w / s)`.
#[must_use]
pub fn amdahl_e2e_speedup(weight: f64, speedup: f64) -> Option<f64> {
    if !weight.is_finite()
        || !(0.0..=1.0).contains(&weight)
        || !speedup.is_finite()
        || speedup <= 0.0
    {
        return None;
    }
    let denom = (1.0 - weight) + weight / speedup;
    if !denom.is_finite() || denom <= 0.0 {
        return None;
    }
    let value = 1.0 / denom;
    (value.is_finite() && value > 0.0).then_some(value)
}

/// Speedup gain over baseline per 100 net production LOC.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn gain_per_100_prod_loc(speedup: f64, prod_net_loc: i64) -> Option<f64> {
    if prod_net_loc <= 0 || !speedup.is_finite() || speedup <= 0.0 {
        return None;
    }
    let raw = (speedup - 1.0) * 100.0 / prod_net_loc as f64;
    if !raw.is_finite() {
        return None;
    }
    let rounded = (raw * 10_000.0).round() / 10_000.0;
    rounded.is_finite().then_some(rounded)
}

// ---------------------------------------------------------------------------
// Paired A/B execution + RAII worktree
// ---------------------------------------------------------------------------

static WT_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII guard for the single detached base worktree.
///
/// On drop it runs `git worktree remove --force`, a best-effort
/// `remove_dir_all`, then `git worktree prune`.
struct WorktreeGuard {
    workspace: PathBuf,
    parent: PathBuf,
    worktree: PathBuf,
}

/// Validate a tree-entry relative path before materializing it inside an
/// isolated base worktree: must be non-empty, relative, free of NUL, `.`,
/// `..`, and `.git` components so it can never escape the worktree or clobber
/// `<worktree>/.git`.
fn validate_worktree_entry_path(rel: &str) -> Result<PathBuf, String> {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\0') {
        return Err(format!("unsafe tree entry path `{rel}`"));
    }
    let mut out = PathBuf::new();
    for component in rel.split('/') {
        if component.is_empty()
            || component == "."
            || component == ".."
            || component.eq_ignore_ascii_case(".git")
        {
            return Err(format!(
                "unsafe tree entry path `{rel}` (disallowed component `{component}`)"
            ));
        }
        out.push(component);
    }
    Ok(out)
}

/// Create parent directories under `worktree` while verifying no intermediate
/// ancestor is a symlink.
fn create_confined_parent_dirs(worktree: &Path, rel: &Path) -> Result<(), String> {
    let Some(parent) = rel.parent() else {
        return Ok(());
    };
    let mut cur = worktree.to_path_buf();
    for comp in parent.components() {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_dir() => {}
            Ok(_) => {
                return Err(format!(
                    "refusing to materialize through non-directory ancestor `{}`",
                    cur.display()
                ));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&cur)
                    .map_err(|e| format!("create worktree directory `{}`: {e}", cur.display()))?;
            }
            Err(err) => {
                return Err(format!("stat worktree ancestor `{}`: {err}", cur.display()));
            }
        }
    }
    Ok(())
}

/// Hard limits for filter-free base worktree materialization to prevent
/// symlink escape, inode exhaustion, and blob-bomb disk exhaustion.
const MAX_MATERIALIZE_ENTRIES: usize = 200_000;
const MAX_MATERIALIZE_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_MATERIALIZE_SINGLE_BLOB_BYTES: u64 = 256 * 1024 * 1024;

/// Reject empty, NUL-containing, absolute, or `..`-escaping symlink targets
/// during filter-free worktree materialization.
fn validate_worktree_symlink_target(rel_path: &Path, target_bytes: &[u8]) -> Result<(), String> {
    if target_bytes.is_empty() || target_bytes.contains(&0) {
        return Err(format!(
            "refusing to materialize symlink `{}` with empty or NUL target",
            rel_path.display()
        ));
    }
    #[cfg(unix)]
    let target = {
        use std::os::unix::ffi::OsStrExt;
        Path::new(OsStr::from_bytes(target_bytes))
    };
    #[cfg(not(unix))]
    let target = {
        let s = std::str::from_utf8(target_bytes).map_err(|err| {
            format!(
                "refusing to materialize non-UTF-8 symlink target for `{}`: {err}",
                rel_path.display()
            )
        })?;
        Path::new(s)
    };
    if target.is_absolute() {
        return Err(format!(
            "refusing to materialize symlink `{}` with absolute target `{}`",
            rel_path.display(),
            target.display()
        ));
    }
    let mut depth = rel_path.parent().map_or(0usize, |p| {
        p.components()
            .filter(|c| matches!(c, std::path::Component::Normal(_)))
            .count()
    });
    for comp in target.components() {
        match comp {
            std::path::Component::Prefix(_) | std::path::Component::RootDir => {
                return Err(format!(
                    "refusing to materialize symlink `{}` with rooted target `{}`",
                    rel_path.display(),
                    target.display()
                ));
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if depth == 0 {
                    return Err(format!(
                        "refusing to materialize symlink `{}` escaping worktree via `..`: `{}`",
                        rel_path.display(),
                        target.display()
                    ));
                }
                depth -= 1;
            }
            std::path::Component::Normal(_) => {
                depth = depth.saturating_add(1);
            }
        }
    }
    Ok(())
}

/// Materialize the exact tree of `pinned_ref` into `worktree` using low-level
/// git plumbing (`ls-tree -r -z` + `cat-file --batch`) without ever running
/// `.gitattributes` smudge or process filters.
fn materialize_tree_filter_free(
    workspace: &Path,
    pinned_ref: &str,
    worktree: &Path,
) -> Result<(), String> {
    materialize_tree_filter_free_with_limits(
        workspace,
        pinned_ref,
        worktree,
        MAX_MATERIALIZE_ENTRIES,
        MAX_MATERIALIZE_TOTAL_BYTES,
    )
}

#[allow(clippy::too_many_lines)]
fn materialize_tree_filter_free_with_limits(
    workspace: &Path,
    pinned_ref: &str,
    worktree: &Path,
    max_entries: usize,
    max_total_bytes: u64,
) -> Result<(), String> {
    let tree = git_raw_output(workspace, &["ls-tree", "-r", "-z", pinned_ref])?;
    if !tree.status.success() {
        return Err(format!(
            "git ls-tree -r -z {pinned_ref} failed: {}",
            String::from_utf8_lossy(&tree.stderr).trim()
        ));
    }
    let mut entry_count = 0usize;
    let mut blobs: Vec<(String, String, PathBuf)> = Vec::new();
    for record in tree.stdout.split(|&byte| byte == 0) {
        if record.is_empty() {
            continue;
        }
        entry_count += 1;
        if entry_count > max_entries {
            return Err(format!(
                "refusing to materialize worktree for `{pinned_ref}`: entry count exceeds cap of \
                 {max_entries}"
            ));
        }
        let Some(tab_pos) = record.iter().position(|&byte| byte == b'\t') else {
            return Err("malformed git ls-tree -r -z record (missing tab)".to_string());
        };
        let meta = std::str::from_utf8(&record[..tab_pos])
            .map_err(|err| format!("non-UTF-8 git ls-tree metadata: {err}"))?;
        let rel = decode_git_utf8_path(&record[tab_pos + 1..], "git ls-tree")?;
        let rel_path = validate_worktree_entry_path(&rel)?;
        let mut fields = meta.split_whitespace();
        let Some(mode) = fields.next() else {
            return Err(format!("missing mode in git ls-tree record `{meta}`"));
        };
        let Some(kind) = fields.next() else {
            return Err(format!("missing type in git ls-tree record `{meta}`"));
        };
        let Some(oid) = fields.next() else {
            return Err(format!("missing oid in git ls-tree record `{meta}`"));
        };
        if kind == "commit" && mode == "160000" {
            // Submodule gitlink: create an empty placeholder directory without
            // checking out external repositories or invoking filters.
            create_confined_parent_dirs(worktree, &rel_path)?;
            let dest = worktree.join(&rel_path);
            fs::create_dir(&dest).map_err(|err| {
                format!("create submodule placeholder `{}`: {err}", dest.display())
            })?;
            continue;
        }
        if kind != "blob" {
            continue;
        }
        blobs.push((mode.to_string(), oid.to_string(), rel_path));
    }
    if blobs.is_empty() {
        return Ok(());
    }

    let mut child = git_command(workspace, &["cat-file", "--batch"])?
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("spawn git cat-file --batch for worktree: {err}"))?;
    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err("git cat-file --batch stdin unavailable".to_string());
    };
    let Some(stdout) = child.stdout.take() else {
        drop(stdin);
        let _ = child.kill();
        let _ = child.wait();
        return Err("git cat-file --batch stdout unavailable".to_string());
    };
    let Some(mut stderr) = child.stderr.take() else {
        drop(stdin);
        drop(stdout);
        let _ = child.kill();
        let _ = child.wait();
        return Err("git cat-file --batch stderr unavailable".to_string());
    };
    let writer_oids: Vec<String> = blobs.iter().map(|(_, oid, _)| oid.clone()).collect();
    let writer = std::thread::spawn(move || -> Result<(), String> {
        for oid in writer_oids {
            stdin
                .write_all(oid.as_bytes())
                .and_then(|()| stdin.write_all(b"\n"))
                .map_err(|err| format!("write git cat-file --batch stdin: {err}"))?;
        }
        Ok(())
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });

    let mut reader = std::io::BufReader::new(stdout);
    let mut scratch = [0u8; 8192];
    let mut read_error: Option<String> = None;
    let mut total_bytes = 0u64;
    let mut materialized_symlinks: Vec<PathBuf> = Vec::new();

    for (mode, oid, rel_path) in &blobs {
        let mut header = String::new();
        let read = match reader.read_line(&mut header) {
            Ok(read) => read,
            Err(err) => {
                read_error = Some(format!("read git cat-file --batch blob header: {err}"));
                break;
            }
        };
        if read == 0 {
            read_error = Some("git cat-file --batch ended unexpectedly".to_string());
            break;
        }
        let header = header.trim_end_matches(['\n', '\r']);
        let mut fields = header.split_whitespace();
        let got_oid = fields.next().unwrap_or("");
        let kind = fields.next().unwrap_or("");
        let size_text = fields.next().unwrap_or("");
        let Ok(size) = size_text.parse::<u64>() else {
            read_error = Some(format!("unexpected git cat-file --batch header `{header}`"));
            break;
        };
        if got_oid != oid || kind != "blob" {
            read_error = Some(format!(
                "unexpected git cat-file --batch entry `{header}` (expected blob `{oid}`)"
            ));
            break;
        }
        if size > MAX_MATERIALIZE_SINGLE_BLOB_BYTES {
            read_error = Some(format!(
                "refusing to materialize `{}`: blob size {size} exceeds single-file cap \
                 {MAX_MATERIALIZE_SINGLE_BLOB_BYTES}",
                rel_path.display()
            ));
            break;
        }
        let Some(next_total) = total_bytes.checked_add(size) else {
            read_error = Some("worktree materialization total byte count overflowed".to_string());
            break;
        };
        if next_total > max_total_bytes {
            read_error = Some(format!(
                "refusing to materialize worktree for `{pinned_ref}`: cumulative bytes \
                 ({next_total}) exceed cap of {max_total_bytes}"
            ));
            break;
        }
        total_bytes = next_total;

        if let Err(err) = create_confined_parent_dirs(worktree, rel_path) {
            read_error = Some(err);
            break;
        }
        let dest = worktree.join(rel_path);
        if mode == "120000" {
            const MAX_SYMLINK_TARGET_BYTES: u64 = 65_536;
            if size > MAX_SYMLINK_TARGET_BYTES {
                read_error = Some(format!(
                    "symlink `{}` target exceeds {MAX_SYMLINK_TARGET_BYTES} bytes",
                    rel_path.display()
                ));
                break;
            }
            let size_usize = usize::try_from(size).unwrap_or(0);
            let mut target_bytes = vec![0u8; size_usize];
            if let Err(err) = reader.read_exact(&mut target_bytes) {
                read_error = Some(format!(
                    "read symlink target for `{}`: {err}",
                    rel_path.display()
                ));
                break;
            }
            let mut newline = [0u8; 1];
            if let Err(err) = reader.read_exact(&mut newline) {
                read_error = Some(format!("read git cat-file --batch separator: {err}"));
                break;
            }
            if let Err(err) = validate_worktree_symlink_target(rel_path, &target_bytes) {
                read_error = Some(err);
                break;
            }
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStrExt;
                let target = OsStr::from_bytes(&target_bytes);
                if let Err(err) = std::os::unix::fs::symlink(target, &dest) {
                    read_error = Some(format!("create symlink `{}`: {err}", dest.display()));
                    break;
                }
            }
            #[cfg(not(unix))]
            {
                if let Err(err) = fs::write(&dest, &target_bytes) {
                    read_error = Some(format!(
                        "write symlink placeholder `{}`: {err}",
                        dest.display()
                    ));
                    break;
                }
            }
            materialized_symlinks.push(dest);
            continue;
        }

        let mut file = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&dest)
        {
            Ok(file) => file,
            Err(err) => {
                read_error = Some(format!("create worktree file `{}`: {err}", dest.display()));
                break;
            }
        };
        let mut remaining = size;
        while remaining > 0 {
            let want = usize::try_from(remaining.min(scratch.len() as u64)).unwrap_or(0);
            if let Err(err) = reader.read_exact(&mut scratch[..want]) {
                read_error = Some(format!(
                    "read blob bytes for `{}`: {err}",
                    rel_path.display()
                ));
                break;
            }
            if let Err(err) = file.write_all(&scratch[..want]) {
                read_error = Some(format!("write worktree file `{}`: {err}", dest.display()));
                break;
            }
            remaining -= u64::try_from(want).unwrap_or(0);
        }
        if read_error.is_some() {
            break;
        }
        let mut newline = [0u8; 1];
        if let Err(err) = reader.read_exact(&mut newline) {
            read_error = Some(format!("read git cat-file --batch separator: {err}"));
            break;
        }
        #[cfg(unix)]
        if mode == "100755" {
            use std::os::unix::fs::PermissionsExt;
            if let Err(err) = fs::set_permissions(&dest, fs::Permissions::from_mode(0o755)) {
                read_error = Some(format!(
                    "set executable mode on `{}`: {err}",
                    dest.display()
                ));
                break;
            }
        }
    }

    drop(reader);
    if read_error.is_some() {
        let _ = child.kill();
    }
    let status = child
        .wait()
        .map_err(|err| format!("wait git cat-file --batch for worktree: {err}"))?;
    let writer_result = writer
        .join()
        .map_err(|_| "git cat-file --batch worktree writer panicked".to_string())?;
    let stderr_bytes = stderr_reader.join().unwrap_or_default();
    if let Some(err) = read_error {
        return Err(err);
    }
    if !status.success() {
        return Err(format!(
            "git cat-file --batch for worktree failed ({status}): {}",
            String::from_utf8_lossy(&stderr_bytes).trim()
        ));
    }
    writer_result?;

    // Defense in depth against chained relative symlinks that escape the
    // materialized worktree root via an intermediate symlink.
    if !materialized_symlinks.is_empty() {
        let canonical_root = fs::canonicalize(worktree)
            .map_err(|err| format!("canonicalize worktree `{}`: {err}", worktree.display()))?;
        for link in materialized_symlinks {
            if let Ok(resolved) = fs::canonicalize(&link)
                && !resolved.starts_with(&canonical_root)
            {
                return Err(format!(
                    "refusing materialized symlink `{}` resolving outside worktree (`{}`)",
                    link.display(),
                    resolved.display()
                ));
            }
        }
    }
    Ok(())
}

impl WorktreeGuard {
    fn create(workspace: &Path, base_ref: &str) -> Result<Self, String> {
        // Pin the base to its resolved SHA before creating the worktree so a
        // moving ref cannot change what Base A checks out.
        let pinned_ref = resolve_ref_sha(workspace, base_ref)?;
        let seq = WT_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let parent =
            std::env::temp_dir().join(format!("spawn-ab-wt-{}-{seq}-{nanos}", std::process::id()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            builder
                .create(&parent)
                .map_err(|e| format!("create worktree parent {}: {e}", parent.display()))?;
        }
        #[cfg(not(unix))]
        fs::create_dir(&parent)
            .map_err(|e| format!("create worktree parent {}: {e}", parent.display()))?;
        let worktree = parent.join("base");
        let out = git_capture(
            workspace,
            &[
                "worktree",
                "add",
                "--no-checkout",
                "--detach",
                &worktree.display().to_string(),
                &pinned_ref,
            ],
        )?;
        if !out.success {
            let _ = fs::remove_dir_all(&parent);
            return Err(format!(
                "git worktree add failed for `{base_ref}`: {}",
                out.stderr.trim()
            ));
        }
        let guard = Self {
            workspace: workspace.to_path_buf(),
            parent,
            worktree,
        };
        materialize_tree_filter_free(workspace, &pinned_ref, &guard.worktree)?;
        Ok(guard)
    }

    fn path(&self) -> &Path {
        &self.worktree
    }
}

impl Drop for WorktreeGuard {
    fn drop(&mut self) {
        let worktree = self.worktree.display().to_string();
        if let Ok(mut cmd) = git_command(
            &self.workspace,
            &["worktree", "remove", "--force", &worktree],
        ) {
            let _ = cmd.status();
        }
        let _ = fs::remove_dir_all(&self.worktree);
        let _ = fs::remove_dir_all(&self.parent);
        if let Ok(mut cmd) = git_command(&self.workspace, &["worktree", "prune"]) {
            let _ = cmd.status();
        }
    }
}

/// Outcome of one paired benchmark stage.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PairedAbResult {
    /// Stage id.
    pub stage_id: String,
    /// Ref checked out for Base A (anchor when reconciling E2E, else git base).
    pub base_ref: String,
    /// Candidate ref label (`HEAD`).
    pub candidate_ref: String,
    /// Configured measured rounds.
    pub runs: u32,
    /// Configured warm-up rounds.
    pub warmup: u32,
    /// Base median wall time in milliseconds.
    pub base_median_ms: f64,
    /// Candidate median wall time in milliseconds.
    pub cand_median_ms: f64,
    /// Base interquartile range in milliseconds.
    pub base_iqr_ms: u64,
    /// Candidate interquartile range in milliseconds.
    pub cand_iqr_ms: u64,
    /// Base/candidate median speedup (1.0 == neutral).
    pub speedup: f64,
    /// Speedup in basis points (from the verdict when classifiable).
    pub speedup_bps: u32,
    /// Classified verdict (None when timings/command invalid).
    pub verdict: Option<AbBenchVerdict>,
    /// Effective improved ratio used.
    pub improved_ratio: f64,
    /// Effective regress ratio used.
    pub regress_ratio: f64,
    /// E2E weight when declared.
    pub e2e_weight: Option<f64>,
    /// Amdahl theoretical E2E speedup when weight present.
    pub amdahl_e2e_speedup: Option<f64>,
    /// Speedup gain per 100 net production LOC.
    pub gain_per_100_prod_loc: Option<f64>,
    /// Net production LOC used for the ROI check.
    pub prod_net_loc: i64,
    /// Per-stage unproven-LOC ceiling.
    pub max_unproven_prod_loc: Option<i64>,
    /// Whether this is a low-ROI bloat rejection.
    pub low_roi_bloat: bool,
    /// Whether any benchmark subprocess failed.
    pub command_failed: bool,
    /// Bounded detail for a command failure.
    pub command_detail: Option<String>,
    /// Raw Base A samples (ms).
    pub base_samples_ms: Vec<u64>,
    /// Raw Candidate B samples (ms).
    pub cand_samples_ms: Vec<u64>,
    /// Raw Base A samples (microseconds, sub-millisecond precision).
    pub base_samples_us: Vec<u64>,
    /// Raw Candidate B samples (microseconds, sub-millisecond precision).
    pub cand_samples_us: Vec<u64>,
    /// Base interquartile range in microseconds.
    pub base_iqr_us: u64,
    /// Candidate interquartile range in microseconds.
    pub cand_iqr_us: u64,
    /// Relative dispersion `IQR / median` for Base A, when measurable.
    pub base_relative_iqr: Option<f64>,
    /// Relative dispersion `IQR / median` for Candidate B, when measurable.
    pub cand_relative_iqr: Option<f64>,
}

/// Inputs to [`run_paired_ab_stage`].
pub struct PairedAbRequest<'a> {
    /// Canonical candidate workspace (Candidate B runs here).
    pub workspace: &'a Path,
    /// Benchmark stage id.
    pub stage_id: &'a str,
    /// Full argv list (NEVER a shell string).
    pub cmd: &'a [String],
    /// Paired configuration.
    pub cfg: &'a PairedAbConfig,
    /// Ref to check out for Base A.
    pub base_ref: &'a str,
    /// Human label for the base ref (anchor or git base).
    pub base_ref_label: &'a str,
    /// Candidate HEAD sha.
    pub head_sha: &'a str,
    /// Net production LOC for ROI math.
    pub prod_net_loc: i64,
    /// Classified policy (drives the low-ROI gate).
    pub policy: AbPolicy,
    /// Required sandbox level for the benchmark stage.
    pub sandbox: SandboxLevel,
    /// Per-stage timeout in seconds.
    pub timeout_s: u64,
    /// Operator home used by sandbox path validation/shielding.
    pub host_home: &'a Path,
}

/// One timed subprocess invocation.
struct RunOutcome {
    duration_us: u64,
    ok: bool,
    detail: String,
}

fn elapsed_micros(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn run_argv_once(
    executor: &SubprocessStageExecutor,
    argv: &[String],
    cwd: &Path,
    sandbox: SandboxLevel,
    timeout_s: u64,
) -> RunOutcome {
    let started = Instant::now();
    let request = StageExecRequest {
        argv: argv.to_vec(),
        work_dir: cwd.to_path_buf(),
        env: BTreeMap::new(),
        timeout_s: timeout_s.max(1),
        sandbox,
        ro_binds: Vec::new(),
        pre_spawn_verify: None,
    };
    match executor.execute(&request) {
        Ok(result) => {
            let duration_us = elapsed_micros(started);
            let ok = result.exit_code == 0 && !result.timed_out && !result.host_fault;
            let detail = if ok {
                String::new()
            } else {
                let stderr = result.stderr;
                let stdout = result.stdout;
                let tail: String = stderr
                    .trim()
                    .chars()
                    .rev()
                    .take(400)
                    .collect::<Vec<_>>()
                    .iter()
                    .rev()
                    .collect();
                let status = if result.timed_out {
                    format!("timed out after {}s", timeout_s.max(1))
                } else if result.host_fault {
                    format!("host fault (exit {})", result.exit_code)
                } else {
                    format!("exit {}", result.exit_code)
                };
                format!(
                    "{status}: {tail}{}",
                    if stdout.trim().is_empty() {
                        String::new()
                    } else {
                        format!(
                            " [stdout: {}]",
                            stdout.trim().chars().take(200).collect::<String>()
                        )
                    }
                )
            };
            RunOutcome {
                duration_us,
                ok,
                detail,
            }
        }
        Err(err) => RunOutcome {
            duration_us: elapsed_micros(started),
            ok: false,
            detail: format!("spawn failed: {err}"),
        },
    }
}

/// Run one benchmark stage as interleaved paired Base-A/Candidate-B rounds.
#[allow(clippy::too_many_lines)]
pub fn run_paired_ab_stage(req: &PairedAbRequest<'_>) -> Result<PairedAbResult, String> {
    if req.cmd.is_empty() {
        return Err(format!(
            "paired benchmark `{}` has an empty cmd",
            req.stage_id
        ));
    }
    req.cfg.validate()?;

    let guard = WorktreeGuard::create(req.workspace, req.base_ref)?;
    let base_dir = guard.path().to_path_buf();
    let cand_dir = req.workspace.to_path_buf();
    let executor =
        SubprocessStageExecutor::new(super::resolve_bwrap_program(), req.host_home.to_path_buf());

    let mut command_failed = false;
    let mut command_detail: Option<String> = None;
    let mut note_failure = |side: &str, outcome: &RunOutcome| {
        if !outcome.ok {
            command_failed = true;
            let detail = format!("{side}: {}", outcome.detail);
            command_detail = Some(match command_detail.take() {
                Some(prev) => format!("{prev}; {detail}"),
                None => detail,
            });
        }
    };

    // Discarded warm-up pairs.
    for _ in 0..req.cfg.warmup {
        let a = run_argv_once(&executor, req.cmd, &base_dir, req.sandbox, req.timeout_s);
        note_failure("base-warmup", &a);
        let b = run_argv_once(&executor, req.cmd, &cand_dir, req.sandbox, req.timeout_s);
        note_failure("cand-warmup", &b);
    }

    let mut base_samples_us = Vec::with_capacity(req.cfg.runs as usize);
    let mut cand_samples_us = Vec::with_capacity(req.cfg.runs as usize);
    for round in 0..req.cfg.runs {
        // Alternate which side leads to neutralize order/drift bias while the
        // rounds remain strictly interleaved (A,B,A,B,... or B,A,B,A,...).
        if round % 2 == 0 {
            let a = run_argv_once(&executor, req.cmd, &base_dir, req.sandbox, req.timeout_s);
            note_failure("base", &a);
            base_samples_us.push(a.duration_us);
            let b = run_argv_once(&executor, req.cmd, &cand_dir, req.sandbox, req.timeout_s);
            note_failure("cand", &b);
            cand_samples_us.push(b.duration_us);
        } else {
            let b = run_argv_once(&executor, req.cmd, &cand_dir, req.sandbox, req.timeout_s);
            note_failure("cand", &b);
            cand_samples_us.push(b.duration_us);
            let a = run_argv_once(&executor, req.cmd, &base_dir, req.sandbox, req.timeout_s);
            note_failure("base", &a);
            base_samples_us.push(a.duration_us);
        }
    }

    // Legacy millisecond sample lists stay integer-truncated for full wire
    // backwards compatibility; medians/classification use the microsecond
    // samples so sub-millisecond commands are not quantized to zero.
    let legacy_base_ms: Vec<u64> = base_samples_us.iter().map(|us| us / 1000).collect();
    let legacy_cand_ms: Vec<u64> = cand_samples_us.iter().map(|us| us / 1000).collect();
    let base_median_us = median_u64(&base_samples_us);
    let cand_median_us = median_u64(&cand_samples_us);
    let base_median = base_median_us / 1000.0;
    let cand_median = cand_median_us / 1000.0;
    let raw_speedup = if base_median_us.is_finite()
        && cand_median_us.is_finite()
        && base_median_us > 0.0
        && cand_median_us > 0.0
    {
        base_median_us / cand_median_us
    } else {
        0.0
    };
    let speedup = if raw_speedup.is_finite() {
        raw_speedup
    } else {
        0.0
    };
    let verdict = if command_failed {
        None
    } else {
        AbBenchVerdict::classify(
            base_median,
            cand_median,
            req.cfg.improved_ratio,
            req.cfg.regress_ratio,
        )
    };
    let speedup_bps = verdict.map_or(0, |v| match v {
        AbBenchVerdict::Improved { speedup_bps }
        | AbBenchVerdict::NeutralPlateau { speedup_bps }
        | AbBenchVerdict::Regressed { speedup_bps } => speedup_bps,
    });
    let amdahl = req
        .cfg
        .e2e_weight
        .and_then(|w| amdahl_e2e_speedup(w, speedup));
    let gain = gain_per_100_prod_loc(speedup, req.prod_net_loc);
    let not_improved = verdict.is_none_or(|v| !matches!(v, AbBenchVerdict::Improved { .. }));
    let low_roi_bloat = req.policy.requires_paired()
        && req
            .cfg
            .max_unproven_prod_loc
            .is_some_and(|cap| req.prod_net_loc > cap)
        && not_improved;

    Ok(PairedAbResult {
        stage_id: req.stage_id.to_string(),
        base_ref: req.base_ref_label.to_string(),
        candidate_ref: format!(
            "HEAD@{}",
            &req.head_sha.chars().take(10).collect::<String>()
        ),
        runs: req.cfg.runs,
        warmup: req.cfg.warmup,
        base_median_ms: base_median,
        cand_median_ms: cand_median,
        base_iqr_ms: iqr_ms(&legacy_base_ms),
        cand_iqr_ms: iqr_ms(&legacy_cand_ms),
        speedup,
        speedup_bps,
        verdict,
        improved_ratio: req.cfg.improved_ratio,
        regress_ratio: req.cfg.regress_ratio,
        e2e_weight: req.cfg.e2e_weight,
        amdahl_e2e_speedup: amdahl,
        gain_per_100_prod_loc: gain,
        prod_net_loc: req.prod_net_loc,
        max_unproven_prod_loc: req.cfg.max_unproven_prod_loc,
        low_roi_bloat,
        command_failed,
        command_detail,
        base_samples_ms: legacy_base_ms,
        cand_samples_ms: legacy_cand_ms,
        base_iqr_us: iqr_us(&base_samples_us),
        cand_iqr_us: iqr_us(&cand_samples_us),
        base_relative_iqr: relative_iqr(&base_samples_us),
        cand_relative_iqr: relative_iqr(&cand_samples_us),
        base_samples_us,
        cand_samples_us,
    })
}

// ---------------------------------------------------------------------------
// Report + scorecard
// ---------------------------------------------------------------------------

/// One executed pipeline stage summarized for the scorecard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StageLine {
    /// Stage id.
    pub id: String,
    /// Stage kind wire name.
    pub kind: String,
    /// Final status code.
    pub status: String,
    /// Wall time in milliseconds.
    pub duration_ms: u64,
}

/// Amdahl projection for one weighted benchmark plus the chained theory value.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AmdahlSummary {
    /// Per-stage E2E projections.
    pub projections: Vec<AmdahlProjection>,
    /// Product of per-stage theoretical E2E speedups (canonical chain metric).
    pub chained_e2e_speedup: Option<f64>,
}

/// One stage's Amdahl projection.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AmdahlProjection {
    /// Stage id.
    pub stage_id: String,
    /// E2E weight.
    pub e2e_weight: f64,
    /// Local base/candidate speedup.
    pub local_speedup: f64,
    /// Theoretical E2E speedup.
    pub e2e_speedup: f64,
}

/// The complete A/B verification report attached to the verify JSON.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AbReport {
    /// Report schema marker.
    pub tool: &'static str,
    /// Report schema version.
    pub ab_version: u32,
    /// UTC generation timestamp.
    pub generated_at: String,
    /// Base ref label.
    pub base_ref: String,
    /// Resolved base SHA.
    pub base_sha: String,
    /// Candidate HEAD SHA.
    pub head_sha: String,
    /// Overall A/B verdict (`accepted`/`rejected`).
    pub ab_verdict: String,
    /// Classified policy ADT.
    pub ab_policy: AbPolicy,
    /// Explicit override mode (`auto`/`direct`/`paired`/`meta`).
    pub override_mode: Option<String>,
    /// Diff LOC statistics.
    pub diff_stats: DiffStats,
    /// Structured violations.
    pub violations: Vec<AbViolation>,
    /// Current ladder position.
    pub stage_progress: GateStageProgress,
    /// Delta versus `--prev-verdict`.
    pub progress_delta: Option<ProgressDelta>,
    /// Amdahl summary when weighted benchmarks ran.
    pub amdahl_summary: Option<AmdahlSummary>,
    /// Paired benchmark results.
    pub benchmarks: Vec<PairedAbResult>,
    /// Benchmark stage ids skipped on the DirectVerify fast path.
    pub skipped_benchmarks: Vec<String>,
    /// Executed non-benchmark pipeline stages.
    pub executed_stages: Vec<StageLine>,
    /// Whether large-PR guard was bypassed.
    pub allow_large_pr: bool,
}

/// Current UTC timestamp in the canonical `YYYY-MM-DDTHH:MM:SSZ` form.
#[must_use]
#[allow(clippy::cast_possible_wrap)]
pub fn iso_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    // Days since 1970-01-01 → civil date (Howard Hinnant algorithm).
    let days = (secs / 86_400) as i64;
    let tod = secs % 86_400;
    let (hour, min, sec) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Build the Amdahl summary from weighted benchmark results.
#[must_use]
pub fn build_amdahl_summary(benchmarks: &[PairedAbResult]) -> Option<AmdahlSummary> {
    let projections: Vec<AmdahlProjection> = benchmarks
        .iter()
        .filter_map(|b| {
            let weight = b.e2e_weight?;
            let e2e = b.amdahl_e2e_speedup?;
            if !weight.is_finite()
                || !(0.0..=1.0).contains(&weight)
                || !b.speedup.is_finite()
                || b.speedup <= 0.0
                || !e2e.is_finite()
                || e2e <= 0.0
            {
                return None;
            }
            Some(AmdahlProjection {
                stage_id: b.stage_id.clone(),
                e2e_weight: weight,
                local_speedup: b.speedup,
                e2e_speedup: e2e,
            })
        })
        .collect();
    if projections.is_empty() {
        return None;
    }
    let chained = projections.iter().map(|p| p.e2e_speedup).product::<f64>();
    let chained_e2e_speedup = if chained.is_finite() {
        let rounded = (chained * 10_000.0).round() / 10_000.0;
        rounded.is_finite().then_some(rounded)
    } else {
        None
    };
    Some(AmdahlSummary {
        projections,
        chained_e2e_speedup,
    })
}

/// Parse a previous verdict/scorecard file into a ladder position.
///
/// Accepts both the native shape (`stage_progress.reached` as an object with a
/// `stage` tag) and the legacy flat shape (`reached` as a snake_case string).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn load_prev_progress(path: &Path) -> Option<GateStageProgress> {
    let text = crate::static_checks::read_protocol_utf8_bounded(path, "prev-verdict").ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    let sp = value.get("stage_progress").unwrap_or(&value);
    let rank = sp.get("rank").and_then(serde_json::Value::as_u64)? as u8;
    let failed_checks = sp
        .get("failed_checks")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize;
    let reached = match sp.get("reached") {
        Some(serde_json::Value::String(s)) => GateStage::from_wire(s),
        Some(obj @ serde_json::Value::Object(_)) => obj
            .get("stage")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| GateStage::from_rank(rank), GateStage::from_wire),
        _ => GateStage::from_rank(rank),
    };
    Some(GateStageProgress {
        reached,
        rank: reached.rank(),
        failed_checks,
    })
}

impl GateStage {
    /// Map a snake_case wire label to its stage.
    #[must_use]
    pub fn from_wire(wire: &str) -> Self {
        match wire {
            "contract_hygiene" => Self::ContractHygiene {},
            "static_audit" => Self::StaticAudit {},
            "build" => Self::Build {},
            "scenario" => Self::Scenario {},
            "benchmark" => Self::Benchmark {},
            "accepted" => Self::Accepted {},
            _ => Self::from_rank(0),
        }
    }
}

/// Sanitize a value for a GFM table cell.
///
/// All control characters (`< 0x20`, including `\r`/`\n`/`\t`, and `0x7f`)
/// become spaces so a cell cannot break out of its table row. HTML openers,
/// code spans, link/image brackets, and table pipes are escaped so untrusted
/// paths/details cannot inject HTML, headings, code, or Markdown links.
fn cell(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\u{00}'..='\u{1f}' | '\u{7f}' => out.push(' '),
            '\\' => out.push_str("\\\\"),
            '|' => out.push_str("\\|"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '`' => out.push_str("&#96;"),
            '[' => out.push_str("&#91;"),
            ']' => out.push_str("&#93;"),
            other => out.push(other),
        }
    }
    out.trim().chars().take(240).collect()
}

fn gfm_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut out = Vec::with_capacity(rows.len() + 2);
    out.push(format!("| {} |", headers.join(" | ")));
    out.push(format!("|{}", "---|".repeat(headers.len())));
    for row in rows {
        let cells: Vec<String> = row.iter().map(|c| cell(c)).collect();
        out.push(format!("| {} |", cells.join(" | ")));
    }
    out.join("\n")
}

fn verdict_badge(accepted: bool) -> &'static str {
    if accepted {
        "✅ **ACCEPTED**"
    } else {
        "❌ **REJECTED**"
    }
}

fn stage_icon(report: &AbReport, stage: GateStage) -> &'static str {
    let cur = report.stage_progress.rank;
    let rank = stage.rank();
    let accepted_stage = GateStage::Accepted {};
    if report.ab_verdict == "accepted" && stage == accepted_stage {
        return "✅";
    }
    if rank < cur || (report.ab_verdict == "accepted" && rank <= cur) {
        "✅ pass"
    } else if rank == cur && report.ab_verdict == "rejected" {
        "❌ fail"
    } else if rank == cur {
        "✅ current"
    } else {
        "⏭️ skip"
    }
}

/// Render the GitHub Markdown scorecard (always begins with the marker).
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn render_markdown_scorecard(report: &AbReport) -> String {
    let accepted = report.ab_verdict == "accepted";
    let mut l: Vec<String> = vec![
        "<!-- spawn-ab-pr-gate -->".to_string(),
        String::new(),
        format!("# Spawn A/B PR Gate — {}", verdict_badge(accepted)),
        String::new(),
        format!(
            "- **Base A:** `{}` @ `{}`",
            cell(&report.base_ref),
            report.base_sha.chars().take(10).collect::<String>()
        ),
        format!(
            "- **Candidate B:** `HEAD` @ `{}` + working tree",
            report.head_sha.chars().take(10).collect::<String>()
        ),
    ];

    // Verification policy.
    let reason = match report.ab_policy {
        AbPolicy::DirectVerify {} => None,
        AbPolicy::PairedAbRequired { reason } | AbPolicy::MetaAbLocked { reason } => Some(reason),
    };
    let reason_suffix = match reason {
        Some(reason) => format!(" (`{}`)", reason.as_wire()),
        None => String::new(),
    };
    let override_suffix = match &report.override_mode {
        Some(mode) if mode != "auto" => format!(" · override `{mode}`"),
        _ => String::new(),
    };
    l.push(format!(
        "- **Verification Policy:** `{}`{reason_suffix}{override_suffix}",
        report.ab_policy.as_wire()
    ));
    match report.ab_policy {
        AbPolicy::DirectVerify {} => {
            l.push(
                "- > DirectVerify — paired A/B benchmark not required (deterministic checks only)."
                    .to_string(),
            );
        }
        AbPolicy::PairedAbRequired { .. } => {
            if report.benchmarks.is_empty() {
                l.push("- > Paired A/B required — provide interleaved Base A vs Candidate B evidence (>=1.05x improved or 0.95–1.05x neutral plateau).".to_string());
            }
        }
        AbPolicy::MetaAbLocked { .. } => {
            l.push("- > MetaAB locked: frozen calibration conservation + Meta-A/B; verification surface changes are PR-only and never self-merge.".to_string());
        }
    }

    if let Some(delta) = report.progress_delta {
        l.push(format!(
            "- **Progress delta vs previous round:** {}",
            delta.badge()
        ));
    }
    l.push(String::new());

    // Stage gradient ladder.
    l.push("## Stage Gradient Ladder".to_string());
    l.push(String::new());
    let ladder = [
        GateStage::ContractHygiene {},
        GateStage::StaticAudit {},
        GateStage::Build {},
        GateStage::Scenario {},
        GateStage::Benchmark {},
        GateStage::Accepted {},
    ];
    let rows: Vec<Vec<String>> = ladder
        .iter()
        .map(|stage| {
            vec![
                stage.label().to_string(),
                stage.rank().to_string(),
                stage_icon(report, *stage).to_string(),
            ]
        })
        .collect();
    l.push(gfm_table(&["Stage", "Rank", "Status"], &rows));
    l.push(String::new());

    // Base A vs Candidate B summary.
    let s = &report.diff_stats;
    let cap = s
        .max_prod_net_loc
        .map_or_else(|| "—".to_string(), |c| c.to_string());
    let executed = if report.executed_stages.is_empty() {
        "—".to_string()
    } else {
        report
            .executed_stages
            .iter()
            .map(|st| format!("`{}`:{}", st.id, st.status))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let summary_rows = vec![
        vec![
            "Files / +insert / -delete".to_string(),
            "—".to_string(),
            format!("{} / +{} / -{}", s.files_changed, s.insertions, s.deletions),
        ],
        vec![
            "Net LOC".to_string(),
            "—".to_string(),
            s.net_loc.to_string(),
        ],
        vec![
            "Production net LOC".to_string(),
            "—".to_string(),
            format!("{} (cap {})", s.prod_net_loc, cap),
        ],
        vec![
            "Test/non-prod net LOC".to_string(),
            "—".to_string(),
            s.test_net_loc.to_string(),
        ],
        vec!["Executed stages".to_string(), "—".to_string(), executed],
        vec![
            "Skipped paired benchmarks".to_string(),
            "—".to_string(),
            if report.skipped_benchmarks.is_empty() {
                "none".to_string()
            } else {
                report.skipped_benchmarks.join(", ")
            },
        ],
    ];
    l.push("## Base (A) vs Candidate (B)".to_string());
    l.push(String::new());
    l.push(gfm_table(
        &["Signal", "Base A", "Candidate B"],
        &summary_rows,
    ));
    l.push(String::new());

    // Paired benchmark + Amdahl table.
    if !report.benchmarks.is_empty() {
        l.push("## Paired A/B Benchmark".to_string());
        l.push(String::new());
        let rows: Vec<Vec<String>> = report
            .benchmarks
            .iter()
            .map(|b| {
                let verdict = b
                    .verdict
                    .map_or_else(|| "ERROR".to_string(), |v| v.as_wire().to_uppercase());
                let amdahl = b
                    .amdahl_e2e_speedup
                    .map_or_else(|| "—".to_string(), |x| format!("{x:.4}x"));
                let gain = b
                    .gain_per_100_prod_loc
                    .map_or_else(|| "—".to_string(), |x| format!("{x:.4}"));
                vec![
                    format!("`{}`", b.stage_id),
                    format!("{:.1} ms (IQR {})", b.base_median_ms, b.base_iqr_ms),
                    format!("{:.1} ms (IQR {})", b.cand_median_ms, b.cand_iqr_ms),
                    format!("{:.3}x ({})", b.speedup, b.speedup_bps),
                    amdahl,
                    gain,
                    verdict,
                ]
            })
            .collect();
        l.push(gfm_table(
            &[
                "Stage",
                "Base A median",
                "Candidate B median",
                "Speedup (bps)",
                "Amdahl E2E",
                "Gain/100 prod LOC",
                "Verdict",
            ],
            &rows,
        ));
        l.push(String::new());
        if let Some(summary) = &report.amdahl_summary
            && let Some(chain) = summary.chained_e2e_speedup
        {
            l.push(format!(
                "- **Amdahl theoretical chained E2E speedup:** {chain:.4}x"
            ));
            l.push(String::new());
        }
    }

    // Violations.
    if !report.violations.is_empty() {
        l.push("## Structured Violations".to_string());
        l.push(String::new());
        let rows: Vec<Vec<String>> = report
            .violations
            .iter()
            .map(|v| {
                vec![
                    v.stage.clone(),
                    format!("`{}`", v.rule),
                    v.path.clone(),
                    v.detail.clone(),
                ]
            })
            .collect();
        l.push(gfm_table(&["Stage", "Rule", "Path", "Detail"], &rows));
        l.push(String::new());
    }

    l.join("\n").trim_end().to_string() + "\n"
}

// ---------------------------------------------------------------------------
// JSON merge + atomic write
// ---------------------------------------------------------------------------

/// Insert the A/B report fields into the verify JSON object at top level.
pub fn merge_report_into_json(value: &mut serde_json::Value, report: &AbReport) {
    let Some(map) = value.as_object_mut() else {
        return;
    };
    map.insert(
        "ab_verdict".to_string(),
        serde_json::json!(report.ab_verdict),
    );
    map.insert(
        "ab_policy".to_string(),
        serde_json::to_value(report.ab_policy).unwrap_or(serde_json::Value::Null),
    );
    if let Some(mode) = &report.override_mode {
        map.insert("ab_policy_override".to_string(), serde_json::json!(mode));
    }
    map.insert(
        "diff_stats".to_string(),
        serde_json::to_value(&report.diff_stats).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "violations".to_string(),
        serde_json::to_value(&report.violations).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "stage_progress".to_string(),
        serde_json::to_value(report.stage_progress).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "progress_delta".to_string(),
        match report.progress_delta {
            Some(delta) => serde_json::Value::String(delta.as_wire().to_string()),
            None => serde_json::Value::Null,
        },
    );
    map.insert(
        "amdahl_summary".to_string(),
        serde_json::to_value(&report.amdahl_summary).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "benchmarks".to_string(),
        serde_json::to_value(&report.benchmarks).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "skipped_benchmarks".to_string(),
        serde_json::to_value(&report.skipped_benchmarks).unwrap_or(serde_json::Value::Null),
    );
    map.insert(
        "allow_large_pr".to_string(),
        serde_json::json!(report.allow_large_pr),
    );
}

/// Minimal rejected verify scaffold used when AB preflight stops before the
/// pipeline runs (so `--json`/`--verdict-out` remain well-formed verdicts).
#[must_use]
pub fn rejected_scaffold(name: &str) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1,
        "kind": "spawn_gate_pipeline_run",
        "name": name,
        "version": 1,
        "overall": "rejected",
        "counts": {
            "total": 0, "accepted": 0, "flaked": 0, "rejected": 0,
            "main_red": 0, "metric_regression": 0, "cannot_judge": 0,
            "skipped_unchanged": 0, "skipped_dependency": 0
        },
        "stages": [],
        "metrics": [],
        "topo_order": [],
        "floor_enforcement": [],
        "duration_ms": 0
    })
}

/// Atomically write UTF-8 text (temp file + rename + fsync).
pub fn write_text_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    crate::emit::write_atomic(path, content, false)
}

// ---------------------------------------------------------------------------
// Unit calibration (deterministic math / classification / wire conservation)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::DeserializeOwned;
    use serde_json::json;

    fn deny_bogus<T: Serialize + DeserializeOwned>(value: T) {
        let mut v = serde_json::to_value(value).unwrap();
        v.as_object_mut().unwrap().insert("bogus".into(), json!(1));
        assert!(serde_json::from_value::<T>(v).is_err());
    }

    #[test]
    fn verdict_boundaries_match_bps_contract() {
        use AbBenchVerdict::*;
        assert_eq!(
            AbBenchVerdict::classify(105.0, 100.0, 1.05, 0.95),
            Some(Improved { speedup_bps: 10500 })
        );
        assert_eq!(
            AbBenchVerdict::classify(100.0, 100.0, 1.05, 0.95),
            Some(NeutralPlateau { speedup_bps: 10000 })
        );
        assert_eq!(
            AbBenchVerdict::classify(95.0, 100.0, 1.05, 0.95),
            Some(NeutralPlateau { speedup_bps: 9500 })
        );
        assert_eq!(
            AbBenchVerdict::classify(94.0, 100.0, 1.05, 0.95),
            Some(Regressed { speedup_bps: 9400 })
        );
        for (base, cand) in [
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
            (0.0, 1.0),
            (1.0, 0.0),
            (-1.0, 1.0),
            (1.0, -2.0),
        ] {
            assert_eq!(AbBenchVerdict::classify(base, cand, 1.05, 0.95), None);
        }
    }

    #[test]
    fn custom_ratios_are_honoured() {
        // 1.20 improved threshold; 0.80 regress threshold.
        let v = AbBenchVerdict::classify(1.25, 1.0, 1.20, 0.80);
        assert!(matches!(
            v,
            Some(AbBenchVerdict::Improved { speedup_bps: 12500 })
        ));
        let v = AbBenchVerdict::classify(0.90, 1.0, 1.20, 0.80);
        assert!(matches!(
            v,
            Some(AbBenchVerdict::NeutralPlateau { speedup_bps: 9000 })
        ));
        let v = AbBenchVerdict::classify(0.70, 1.0, 1.20, 0.80);
        assert!(matches!(
            v,
            Some(AbBenchVerdict::Regressed { speedup_bps: 7000 })
        ));
    }

    #[test]
    fn stage_ranks_and_delta_cells() {
        assert_eq!(GateStage::ContractHygiene {}.rank(), 10);
        assert_eq!(GateStage::StaticAudit {}.rank(), 20);
        assert_eq!(GateStage::Build {}.rank(), 30);
        assert_eq!(GateStage::Scenario {}.rank(), 50);
        assert_eq!(GateStage::Benchmark {}.rank(), 60);
        assert_eq!(GateStage::Accepted {}.rank(), 100);
        let p = |stage: GateStage, n: usize| GateStageProgress::new(stage, n);
        assert_eq!(
            p(GateStage::Build {}, 0).compare(p(GateStage::ContractHygiene {}, 0)),
            ProgressDelta::Advanced {}
        );
        assert_eq!(
            p(GateStage::ContractHygiene {}, 0).compare(p(GateStage::Build {}, 0)),
            ProgressDelta::Regressed {}
        );
        assert_eq!(
            p(GateStage::Build {}, 1).compare(p(GateStage::Build {}, 2)),
            ProgressDelta::Advanced {}
        );
        assert_eq!(
            p(GateStage::Build {}, 2).compare(p(GateStage::Build {}, 1)),
            ProgressDelta::Regressed {}
        );
        assert_eq!(
            p(GateStage::Build {}, 1).compare(p(GateStage::Build {}, 1)),
            ProgressDelta::Stalled {}
        );
    }

    #[test]
    fn amdahl_formula_and_gain() {
        let am = amdahl_e2e_speedup(0.5, 2.0).expect("finite");
        assert!((am - 1.333_333_333).abs() < 1e-6);
        assert!((amdahl_e2e_speedup(1.0, 2.0).unwrap() - 2.0).abs() < 1e-9);
        assert!((amdahl_e2e_speedup(0.0, 2.0).unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(amdahl_e2e_speedup(1.5, 2.0), None);
        // 2x speedup over 200 prod LOC => (2-1)*100/200 = 0.5 gain per 100 LOC.
        assert_eq!(gain_per_100_prod_loc(2.0, 200), Some(0.5));
        assert_eq!(gain_per_100_prod_loc(2.0, 0), None);
    }

    #[test]
    fn policy_precedence_and_overrides() {
        let cfg = AbPolicyConfig {
            meta_paths: vec!["gate.toml".into(), "framework/ab.rs".into()],
            paired_paths: vec!["crates/hot/**".into()],
            ..AbPolicyConfig::default()
        };
        assert_eq!(
            classify_ab_policy(&cfg, &["feat: x".into()], &["gate.toml".into()], None).unwrap(),
            AbPolicy::MetaAbLocked {
                reason: AbReason::MetaVerificationSurface {}
            }
        );
        assert_eq!(
            classify_ab_policy(&cfg, &["perf: faster".into()], &["src/a.rs".into()], None).unwrap(),
            AbPolicy::PairedAbRequired {
                reason: AbReason::PerformanceOrTuningClaim {}
            }
        );
        assert_eq!(
            classify_ab_policy(&cfg, &["fix(perf): x".into()], &["src/a.rs".into()], None).unwrap(),
            AbPolicy::DirectVerify {}
        );
        assert_eq!(
            classify_ab_policy(&cfg, &["rework".into()], &["crates/hot/x.rs".into()], None)
                .unwrap(),
            AbPolicy::PairedAbRequired {
                reason: AbReason::PolicyOrHotPathRefactor {}
            }
        );
        assert_eq!(
            classify_ab_policy(
                &cfg,
                &["fix(hot): oob".into()],
                &["crates/hot/x.rs".into()],
                None
            )
            .unwrap(),
            AbPolicy::PairedAbRequired {
                reason: AbReason::PolicyOrHotPathRefactor {}
            }
        );
        assert_eq!(
            classify_ab_policy(&cfg, &["feat: w".into()], &["src/x.rs".into()], None).unwrap(),
            AbPolicy::DirectVerify {}
        );
        assert_eq!(
            classify_ab_policy(&cfg, &[], &[], Some("meta")).unwrap(),
            AbPolicy::MetaAbLocked {
                reason: AbReason::ManualOverride {}
            }
        );
        assert!(classify_ab_policy(&cfg, &[], &[], Some("bogus")).is_err());
    }

    #[test]
    fn wire_tags_and_deny_unknown() {
        assert_eq!(
            serde_json::to_value(AbPolicy::DirectVerify {}).unwrap(),
            json!({"policy":"direct_verify"})
        );
        assert_eq!(
            serde_json::to_value(AbPolicy::PairedAbRequired {
                reason: AbReason::PerformanceOrTuningClaim {}
            })
            .unwrap(),
            json!({"policy":"paired_ab_required","reason":{"reason":"performance_or_tuning_claim"}})
        );
        deny_bogus(AbPolicy::DirectVerify {});
        deny_bogus(GateStage::Benchmark {});
        deny_bogus(ProgressDelta::Advanced {});
        deny_bogus(AbBenchVerdict::Improved { speedup_bps: 10500 });
    }

    #[test]
    fn paired_config_defaults_and_validation() {
        let cfg = PairedAbConfig::default();
        assert_eq!(cfg.runs, 5);
        assert_eq!(cfg.warmup, 1);
        assert!((cfg.improved_ratio - 1.05).abs() < 1e-12);
        assert!((cfg.regress_ratio - 0.95).abs() < 1e-12);
        assert!(cfg.validate().is_ok());
        let bad = PairedAbConfig {
            runs: 0,
            ..PairedAbConfig::default()
        };
        assert!(bad.validate().is_err());
        let bad = PairedAbConfig {
            anchor: Some("-x".into()),
            ..PairedAbConfig::default()
        };
        assert!(bad.validate().is_err());
        let ok = PairedAbConfig {
            anchor: Some("perf-anchor".into()),
            ..PairedAbConfig::default()
        };
        assert!(ok.validate().is_ok());
    }

    #[test]
    fn overrides_cannot_downgrade_meta_ab_locked() {
        let cfg = AbPolicyConfig {
            meta_paths: vec!["gate.toml".into(), "meta/**".into()],
            paired_paths: vec!["crates/hot/**".into()],
            ..AbPolicyConfig::default()
        };
        for override_mode in [Some("direct"), Some("paired")] {
            assert_eq!(
                classify_ab_policy(
                    &cfg,
                    &["feat: x".into()],
                    &["meta/a.rs".into()],
                    override_mode
                )
                .unwrap(),
                AbPolicy::MetaAbLocked {
                    reason: AbReason::MetaVerificationSurface {}
                }
            );
        }
        // A direct override still applies when automatic is not meta-locked.
        assert_eq!(
            classify_ab_policy(
                &cfg,
                &["perf: x".into()],
                &["src/a.rs".into()],
                Some("direct")
            )
            .unwrap(),
            AbPolicy::DirectVerify {}
        );
        assert_eq!(
            classify_ab_policy(
                &cfg,
                &["feat: x".into()],
                &["src/a.rs".into()],
                Some("paired")
            )
            .unwrap(),
            AbPolicy::PairedAbRequired {
                reason: AbReason::ManualOverride {}
            }
        );
    }

    #[test]
    fn meta_and_paired_paths_match_normalized_components() {
        let cfg = AbPolicyConfig {
            meta_paths: vec!["meta/".into()],
            paired_paths: vec!["crates/hot/".into()],
            ..AbPolicyConfig::default()
        };
        for path in ["meta/", "meta", "./meta/surface.rs", "meta//surface.rs"] {
            assert_eq!(
                classify_ab_policy(&cfg, &["feat: x".into()], &[path.into()], None).unwrap(),
                AbPolicy::MetaAbLocked {
                    reason: AbReason::MetaVerificationSurface {}
                },
                "path={path}"
            );
        }
        for path in ["crates/hot/", "crates/hot", "./crates//hot/x.rs"] {
            assert_eq!(
                classify_ab_policy(&cfg, &["feat: x".into()], &[path.into()], None).unwrap(),
                AbPolicy::PairedAbRequired {
                    reason: AbReason::PolicyOrHotPathRefactor {}
                },
                "path={path}"
            );
        }
        assert!(!rule_matches_path("meta/", "meta-evil/x.rs"));
    }

    #[test]
    fn merge_ab_policy_configs_is_monotonic_strongest_wins() {
        let base = AbPolicyConfig {
            meta_paths: vec!["meta/**".into()],
            paired_paths: vec!["hot/**".into()],
            non_prod_globs: vec!["docs/**".into(), "tests/**".into()],
            max_prod_net_loc: Some(100),
            check_commit_hygiene: true,
        };
        let candidate = AbPolicyConfig {
            meta_paths: vec![],
            paired_paths: vec![],
            non_prod_globs: vec!["tests/**".into(), "src/**".into()],
            max_prod_net_loc: None,
            check_commit_hygiene: false,
        };
        let merged = merge_ab_policy_configs(Some(&candidate), Some(&base), None).unwrap();
        assert_eq!(merged.meta_paths, vec!["meta/**".to_string()]);
        assert_eq!(merged.paired_paths, vec!["hot/**".to_string()]);
        // Only the intersection survives; candidate cannot expand exclusions.
        assert_eq!(merged.non_prod_globs, vec!["tests/**".to_string()]);
        assert_eq!(merged.max_prod_net_loc, Some(100));
        assert!(merged.check_commit_hygiene);

        // Base [ab_policy] present => manifest edits are meta-locked.
        let merged =
            merge_ab_policy_configs(Some(&candidate), Some(&base), Some("gate.toml")).unwrap();
        assert!(merged.meta_paths.contains(&"gate.toml".to_string()));

        // Candidate removing [ab_policy] entirely still inherits the base.
        let inherited = merge_ab_policy_configs(None, Some(&base), Some("gate.toml")).unwrap();
        assert!(inherited.meta_paths.contains(&"meta/**".to_string()));
        assert!(inherited.meta_paths.contains(&"gate.toml".to_string()));
        assert_eq!(inherited.max_prod_net_loc, Some(100));
        assert!(merge_ab_policy_configs(None, None, Some("gate.toml")).is_none());
    }

    #[test]
    fn markdown_cell_sanitizes_controls_html_code_and_links() {
        let nasty = "a|b\r\n<script>alert(1)</script> [link](http://evil.example) `code`\u{0}\u{1b}\t\u{7f}";
        let escaped = cell(nasty);
        assert!(!escaped.contains('\r'), "escaped={escaped:?}");
        assert!(!escaped.contains('\n'), "escaped={escaped:?}");
        assert!(!escaped.contains('\t'), "escaped={escaped:?}");
        assert!(!escaped.chars().any(|c| (c as u32) < 0x20 || c == '\u{7f}'));
        assert!(!escaped.contains('<'), "escaped={escaped:?}");
        assert!(!escaped.contains('>'), "escaped={escaped:?}");
        assert!(escaped.contains("&lt;script&gt;"), "escaped={escaped:?}");
        assert!(escaped.contains("\\|"), "escaped={escaped:?}");
        assert!(!escaped.contains('`'), "escaped={escaped:?}");
        assert!(escaped.contains("&#96;code&#96;"), "escaped={escaped:?}");
        assert!(!escaped.contains("]("), "escaped={escaped:?}");
        assert!(escaped.contains("&#91;link&#93;"), "escaped={escaped:?}");
        // A preceding backslash must not neutralize the pipe escape.
        assert_eq!(
            cell("a\\|b").matches('\\').count(),
            3,
            "escaped={:?}",
            cell("a\\|b")
        );
    }

    #[test]
    fn git_helpers_propagate_errors_and_line_counting() {
        assert_eq!(count_text_lines(b""), 0);
        assert_eq!(count_text_lines(b"a"), 1);
        assert_eq!(count_text_lines(b"a\n"), 1);
        assert_eq!(count_text_lines(b"a\nb\n"), 2);
        assert_eq!(count_text_lines(b"a\nb"), 2);

        let missing = Path::new("/nonexistent-spawn-gate-ab-repo");
        assert!(check_commit_hygiene(missing, "HEAD").is_err());
        assert!(collect_commit_subjects(missing, "HEAD").is_err());
        assert!(classify_ab_policy(&AbPolicyConfig::default(), &[], &[], Some("bogus")).is_err());
    }

    #[test]
    fn text_with_embedded_nul_is_not_mistaken_for_binary() {
        assert!(is_text_content_with_embedded_nul(
            b"\0#[path = \"evil.so\"]\nmod evil;\nfn f() {}\n"
        ));
        assert!(!is_text_content_with_embedded_nul(
            b"\x89PNG\r\n\x1a\n\0\x00\xff\xfe"
        ));
        assert!(!is_text_content_with_embedded_nul(b"\0\0"));
    }

    #[test]
    fn scorecard_header_escapes_untrusted_base_ref() {
        let report = AbReport {
            tool: "spawn-gate-ab",
            ab_version: 1,
            generated_at: "2026-01-01T00:00:00Z".to_string(),
            base_ref: "main<script>|`x`".to_string(),
            base_sha: "0123456789abcdef0123456789abcdef01234567".to_string(),
            head_sha: "fedcba9876543210fedcba9876543210fedcba98".to_string(),
            ab_verdict: "rejected".to_string(),
            ab_policy: AbPolicy::DirectVerify {},
            override_mode: None,
            diff_stats: DiffStats {
                files_changed: 0,
                insertions: 0,
                deletions: 0,
                net_loc: 0,
                prod_net_loc: 0,
                test_net_loc: 0,
                max_prod_net_loc: None,
                bloat_ok: true,
            },
            violations: Vec::new(),
            stage_progress: GateStageProgress::new(GateStage::StaticAudit {}, 1),
            progress_delta: None,
            amdahl_summary: None,
            benchmarks: Vec::new(),
            skipped_benchmarks: Vec::new(),
            executed_stages: Vec::new(),
            allow_large_pr: false,
        };
        let md = render_markdown_scorecard(&report);
        assert!(!md.contains("<script>"), "md:\n{md}");
        assert!(md.contains("&lt;script&gt;"), "md:\n{md}");
        assert!(md.contains("\\|") || md.contains("\\|`x`"), "md:\n{md}");
        assert!(!md.contains("`main<script>"), "md:\n{md}");
    }

    #[test]
    fn safe_scanner_rejects_fifo_and_escaping_symlink_without_opening() {
        let root =
            std::env::temp_dir().join(format!("spawn-gate-scan-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create scan dir");
        let fifo = root.join("fifo.rs");
        let status = Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("spawn mkfifo");
        assert!(status.success(), "mkfifo failed");
        let err = scan_path_safely(&fifo, "fifo")
            .err()
            .expect("FIFO must be rejected");
        assert!(err.contains("special file"), "err={err}");

        let link = root.join("zero.rs");
        std::os::unix::fs::symlink("/dev/zero", &link).expect("create symlink");
        let err = scan_path_safely(&link, "link")
            .err()
            .expect("escaping symlink must be rejected");
        assert!(err.contains("symlink"), "err={err}");

        let internal = root.join("real.rs");
        fs::write(&internal, b"fn real() {}\n").expect("write internal");
        let relative = root.join("relative.rs");
        std::os::unix::fs::symlink("real.rs", &relative).expect("create relative symlink");
        match scan_path_safely(&relative, "relative").expect("relative symlink read") {
            ScannedEntry::Symlink(bytes) => assert_eq!(bytes, b"real.rs"),
            _ => panic!("relative symlink should read via read_link"),
        }
        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn gt5_paired_config_rejects_zero_runs_min_runs_and_degenerate_ratios() {
        let cfg = PairedAbConfig {
            runs: 0,
            ..PairedAbConfig::default()
        };
        assert!(cfg.validate().is_err(), "runs == 0 must be rejected");
        let cfg = PairedAbConfig {
            runs: 21,
            ..PairedAbConfig::default()
        };
        assert!(cfg.validate().is_err());

        let cfg = PairedAbConfig {
            runs: 2,
            min_runs: Some(3),
            ..PairedAbConfig::default()
        };
        assert!(
            cfg.validate().is_err(),
            "runs below min_runs must be rejected"
        );
        let cfg = PairedAbConfig {
            runs: 3,
            min_runs: Some(3),
            ..PairedAbConfig::default()
        };
        assert!(cfg.validate().is_ok());
        let cfg = PairedAbConfig {
            min_runs: Some(0),
            ..PairedAbConfig::default()
        };
        assert!(cfg.validate().is_err());

        for bad_ratio in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0, 0.5] {
            let cfg = PairedAbConfig {
                improved_ratio: bad_ratio,
                ..PairedAbConfig::default()
            };
            assert!(cfg.validate().is_err(), "improved_ratio={bad_ratio}");
        }
        for bad_ratio in [f64::NAN, f64::INFINITY, 0.0, -0.1, 1.1] {
            let cfg = PairedAbConfig {
                regress_ratio: bad_ratio,
                ..PairedAbConfig::default()
            };
            assert!(cfg.validate().is_err(), "regress_ratio={bad_ratio}");
        }
        let cfg = PairedAbConfig {
            improved_ratio: f64::MAX,
            ..PairedAbConfig::default()
        };
        assert!(
            cfg.validate().is_err(),
            "overflowing improved_ratio bps must be rejected"
        );
        let cfg = PairedAbConfig {
            regress_ratio: 1e-12,
            ..PairedAbConfig::default()
        };
        assert!(
            cfg.validate().is_err(),
            "regress_ratio rounding to zero bps must be rejected"
        );
        let cfg = PairedAbConfig {
            improved_ratio: 1.000_01,
            regress_ratio: 0.999_99,
            ..PairedAbConfig::default()
        };
        assert!(
            cfg.validate().is_err(),
            "improved/regress collapsing to the same bps boundary must be rejected"
        );

        // Existing `gate.toml` shape without `min_runs` stays compatible.
        let defaulted: PairedAbConfig = serde_json::from_str("{}").expect("defaults parse");
        assert_eq!(defaulted.min_runs, None);
        assert_eq!(defaulted.runs, 5);
        let with_min: PairedAbConfig =
            serde_json::from_str(r#"{"runs":3,"min_runs":2}"#).expect("min_runs parses");
        assert_eq!(with_min.min_runs, Some(2));
        assert!(with_min.validate().is_ok());
    }

    #[test]
    fn gt5_verdict_and_stats_guard_nan_inf_zero_and_submillisecond() {
        // Sub-millisecond positive timings classify instead of collapsing to 0.
        assert_eq!(
            AbBenchVerdict::classify(0.4, 0.2, 1.05, 0.95),
            Some(AbBenchVerdict::Improved { speedup_bps: 20000 })
        );
        // NaN/Inf/zero/overflow ratios must all fail closed.
        for (base, cand, imp, reg) in [
            (f64::NAN, 1.0, 1.05, 0.95),
            (1.0, f64::NAN, 1.05, 0.95),
            (f64::INFINITY, 1.0, 1.05, 0.95),
            (1.0, f64::INFINITY, 1.05, 0.95),
            (0.0, 1.0, 1.05, 0.95),
            (1.0, 0.0, 1.05, 0.95),
            (f64::MAX, 1e-300, 1.05, 0.95),
            (1.0, 1.0, f64::NAN, 0.95),
            (1.0, 1.0, 1.05, f64::INFINITY),
            (1.0, 1.0, f64::MAX, 0.95),
            (1.0, 1.0, 1.05, 1e-300),
        ] {
            assert_eq!(
                AbBenchVerdict::classify(base, cand, imp, reg),
                None,
                "base={base} cand={cand} imp={imp} reg={reg}"
            );
        }

        // Median / IQR / dispersion edge cases.
        assert!((median_ms(&[]) - 0.0).abs() < 1e-12);
        assert!((median_ms(&[0]) - 0.0).abs() < 1e-12);
        assert!((median_ms(&[1, 3]) - 2.0).abs() < 1e-12);
        assert!((median_ms(&[5, 1, 3]) - 3.0).abs() < 1e-12);
        assert_eq!(iqr_ms(&[]), 0);
        assert_eq!(iqr_ms(&[7]), 0);
        assert_eq!(iqr_ms(&[0, 10]), 5);
        assert_eq!(iqr_ms(&[0, 10, 20, 30]), 15);
        assert_eq!(iqr_us(&[0, 10_000]), 5_000);
        assert_eq!(relative_iqr(&[]), None);
        assert_eq!(relative_iqr(&[0, 0]), None);
        let rel = relative_iqr(&[10, 20, 30]).expect("finite relative IQR");
        assert!((rel - 0.5).abs() < 1e-12, "rel={rel}");

        // Amdahl / ROI non-finite overflow guards.
        assert_eq!(amdahl_e2e_speedup(f64::NAN, 2.0), None);
        assert_eq!(amdahl_e2e_speedup(0.5, f64::INFINITY), None);
        assert_eq!(amdahl_e2e_speedup(1.0, f64::MAX), None);
        assert_eq!(amdahl_e2e_speedup(0.0, 1e-300), Some(1.0));
        assert_eq!(gain_per_100_prod_loc(f64::MAX, 1), None);
        assert_eq!(gain_per_100_prod_loc(f64::INFINITY, 100), None);
        assert_eq!(gain_per_100_prod_loc(f64::NAN, 100), None);
        assert_eq!(gain_per_100_prod_loc(1.0, 100), Some(0.0));
    }

    fn base_line_index(text: &str) -> (NormalizedLineCounts, usize) {
        let mut counts = NormalizedLineCounts::new();
        let total = accumulate_normalized_lines(text.as_bytes(), &mut counts);
        (counts, total)
    }

    fn candidate_line_index(text: &str) -> CandidateLineCounts {
        let mut counts = CandidateLineCounts::default();
        accumulate_candidate_lines(text.as_bytes(), &mut counts);
        counts
    }

    #[test]
    fn git_blob_oid_matches_known_sha1_vectors() {
        assert_eq!(
            git_blob_oid(b""),
            "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
        );
        assert_eq!(
            git_blob_oid(b"hello\n"),
            "ce013625030ba8dba906f756967f9e9ca394464a"
        );
    }

    #[test]
    #[allow(clippy::format_collect)]
    fn audit88_move_similarity_strips_doc_inline_and_trailing_comments() {
        let base = "pub fn old_prod_0() {}\npub fn old_prod_1() {}\n";
        let (base_counts, base_total) = base_line_index(base);
        let variants: Vec<(&str, String)> = vec![
            (
                "doc ///",
                base.lines().map(|line| format!("/// {line}\n")).collect(),
            ),
            (
                "doc //!",
                base.lines().map(|line| format!("//! {line}\n")).collect(),
            ),
            ("block wrapper", format!("/*\n{base}*/\n")),
            (
                "block star lines",
                base.lines().map(|line| format!(" * {line}\n")).collect(),
            ),
            (
                "inline leading block comment",
                base.lines()
                    .map(|line| format!("/* moved */ {line}\n"))
                    .collect(),
            ),
            (
                "leading block close marker",
                base.lines().map(|line| format!("*/ {line}\n")).collect(),
            ),
            (
                "trailing line comment",
                base.lines()
                    .map(|line| format!("{line} // moved\n"))
                    .collect(),
            ),
            (
                "trailing block comment",
                base.lines()
                    .map(|line| format!("{line} /* moved */\n"))
                    .collect(),
            ),
            (
                "inline comment block",
                base.lines().map(|line| format!("/* {line} */\n")).collect(),
            ),
            (
                "comment-only line payload with trailing comment",
                base.lines()
                    .map(|line| format!("// {line} // moved\n"))
                    .collect(),
            ),
        ];
        for (label, candidate) in variants {
            let cand = candidate_line_index(&candidate);
            assert!(
                base_lines_covered(&base_counts, base_total, &cand),
                "{label}: commented move must still be detected"
            );
        }

        // Comment-like text inside a string literal is preserved, not stripped.
        let quoted_base = "let url = \"http://example.invalid/x\";\n";
        let (quoted_counts, quoted_total) = base_line_index(quoted_base);
        let quoted_cand =
            candidate_line_index("let url = \"http://example.invalid/x\"; // moved\n");
        assert!(base_lines_covered(
            &quoted_counts,
            quoted_total,
            &quoted_cand
        ));

        // Base files that themselves contain doc/comment lines also survive a
        // line-comment wrapper (the inner comment marker is preserved).
        let commented_base = "/// Docs\n// note\npub fn f() {}\npub fn g() {}\n";
        let (commented_counts, commented_total) = base_line_index(commented_base);
        let commented_cand: String = commented_base
            .lines()
            .map(|line| format!("// {line}\n"))
            .collect();
        let wrapped = candidate_line_index(&commented_cand);
        assert!(
            base_lines_covered(&commented_counts, commented_total, &wrapped),
            "wrapping base doc/comment lines with // must still match"
        );
    }

    #[test]
    fn audit88_move_similarity_does_not_double_count_comment_lines() {
        let base = "// x\n".repeat(10);
        let (base_counts, base_total) = base_line_index(&base);
        assert_eq!(base_total, 10);
        let cand_code = candidate_line_index(&"x\n".repeat(5));
        assert!(
            !base_lines_covered(&base_counts, base_total, &cand_code),
            "10 `// x` base lines must not match 5 `x` lines"
        );

        let cand_comment = candidate_line_index(&"// x\n".repeat(5));
        assert_eq!(
            count_common_lines(&base_counts, &cand_comment),
            5,
            "each candidate line may match at most one base line"
        );

        let mixed = format!("{}{}", "// x\n".repeat(6), "x\n".repeat(6));
        let (mixed_counts, mixed_total) = base_line_index(&mixed);
        assert_eq!(mixed_total, 12);
        let cand_mixed = candidate_line_index(&"// x\n".repeat(6));
        let common = count_common_lines(&mixed_counts, &cand_mixed);
        assert!(
            common <= cand_mixed.total,
            "common {common} exceeds candidate line count {}",
            cand_mixed.total
        );
        assert!(common <= mixed_total);
    }

    #[test]
    #[allow(clippy::format_collect)]
    fn audit97_move_similarity_peels_doc_block_and_nested_comment_wrappers() {
        assert_eq!(
            candidate_similarity_line_text("/*! pub fn f() {} */"),
            Some("pubfnf(){}".to_string())
        );
        let docs = candidate_similarity_line_texts("/** /// Docs */");
        assert!(
            docs.contains(&"/// Docs".to_string()),
            "comment-only payload must stay canonical: {docs:?}"
        );
        assert!(
            docs.contains(&"Docs".to_string()),
            "inner code payload must also be canonical: {docs:?}"
        );
        let nested_docs = candidate_similarity_line_texts("/* /** /// Docs */ */");
        assert!(
            nested_docs.contains(&"/// Docs".to_string()),
            "nested inner doc payload must stay canonical: {nested_docs:?}"
        );
        assert!(
            nested_docs.contains(&"Docs".to_string()),
            "nested inner code payload must also be canonical: {nested_docs:?}"
        );
        assert_eq!(
            candidate_similarity_line_text("/*! /* pub fn f() {} */ */"),
            Some("pubfnf(){}".to_string())
        );

        // Code base lines wrapped with inner doc-block comments `/*! ... */`.
        let base = "pub fn old_prod_0() {}\npub fn old_prod_1() {}\n";
        let (base_counts, base_total) = base_line_index(base);
        let inner_doc: String = base
            .lines()
            .map(|line| format!("/*! {line} */\n"))
            .collect();
        let cand_inner_doc = candidate_line_index(&inner_doc);
        assert!(
            base_lines_covered(&base_counts, base_total, &cand_inner_doc),
            "/*! code */ wrapper must still match the base code line"
        );

        // Comment-only base lines wrapped in `/** ... */`.
        let commented_base = "/// Docs\n// note\npub fn f() {}\npub fn g() {}\n";
        let (commented_counts, commented_total) = base_line_index(commented_base);
        let doc_block: String = commented_base
            .lines()
            .map(|line| format!("/** {line} */\n"))
            .collect();
        let wrapped_doc_block = candidate_line_index(&doc_block);
        assert!(
            base_lines_covered(&commented_counts, commented_total, &wrapped_doc_block),
            "/** base_comment */ wrapper must match comment-only base lines"
        );

        // Nested comment wrappers on comment-only base files.
        let nested: String = commented_base
            .lines()
            .map(|line| format!("/* /** {line} */ */\n"))
            .collect();
        let wrapped_nested = candidate_line_index(&nested);
        assert!(
            base_lines_covered(&commented_counts, commented_total, &wrapped_nested),
            "nested block/doc wrappers must match comment-only base lines"
        );
    }

    #[test]
    fn audit117_move_similarity_peel_and_key_set_storage_are_bounded() {
        let k = 4096usize;
        let line = format!("{}x{}", "/*".repeat(k), "*/".repeat(k));
        let start = std::time::Instant::now();
        let cand = candidate_line_index(&line);
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "deep nested comment peel must stay linear/bounded, took {elapsed:?}"
        );
        assert_eq!(cand.total, 1);
        assert!(
            cand.by_key.len() <= MAX_PEEL_LAYERS + 2,
            "payload count must be bounded by MAX_PEEL_LAYERS: {}",
            cand.by_key.len()
        );
        assert_eq!(cand.key_sets.len(), 1, "one distinct key set");
        for (set, count) in cand.key_sets.values() {
            assert!(*count == 1);
            assert!(set.len() <= MAX_PEEL_LAYERS + 2);
        }
        for ids in cand.by_key.values() {
            assert_eq!(ids.len(), 1, "by_key must index set IDs, not clone sets");
        }
        // Identical key sets are stored once and counted.
        let repeated = candidate_line_index(&format!("{line}\n{line}\n"));
        assert_eq!(repeated.total, 2);
        assert_eq!(repeated.key_sets.len(), 1);
        assert_eq!(repeated.key_sets.values().next().map(|(_, c)| *c), Some(2));
    }

    #[test]
    fn audit105_move_similarity_peels_beyond_depth_cap_and_multi_canonical() {
        // Nested line-comment wrappers must still reach embedded code.
        for source in ["// // code\n", "/* // code */\n"] {
            let (base_counts, base_total) = base_line_index("code\n");
            let cand = candidate_line_index(source);
            assert!(
                base_lines_covered(&base_counts, base_total, &cand),
                "{source:?} wrapper must match the base code line"
            );
        }
        // Deeper than the old fixed 16-wrapper cap.
        let depth = 20usize;
        let deep = format!("{}code{}\n", "/* ".repeat(depth), " */".repeat(depth));
        let (base_counts, base_total) = base_line_index("code\n");
        let cand = candidate_line_index(&deep);
        assert!(
            base_lines_covered(&base_counts, base_total, &cand),
            "{depth}-deep block wrapper must match the base code line"
        );

        // Intermediate comment-only payload must still match a comment-only
        // base line: `/* /* note */ */` vs base `/* note */`.
        let (comment_counts, comment_total) = base_line_index("/* note */\n");
        let nested = candidate_line_index("/* /* note */ */\n");
        assert!(
            base_lines_covered(&comment_counts, comment_total, &nested),
            "nested wrapper must still match the comment-only base line"
        );

        // A single candidate line with multiple canonical hashes must cover
        // at most one base line.
        let (multi_base, _) = base_line_index("// code\ncode\n");
        let one_line = candidate_line_index("// // code\n");
        assert_eq!(
            count_common_lines(&multi_base, &one_line),
            1,
            "one candidate line may match only one base line"
        );
    }

    fn audit130_tmp(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spawn-gate-audit130-{label}-{}-{seq}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp repo dir");
        dir
    }

    fn audit130_git(dir: &Path, args: &[&str]) {
        let out = Command::new("git")
            .current_dir(dir)
            .args(args)
            .output()
            .expect("run raw git");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn audit130_init_repo(dir: &Path) {
        audit130_git(dir, &["init", "-q"]);
        audit130_git(dir, &["symbolic-ref", "HEAD", "refs/heads/main"]);
        audit130_git(dir, &["config", "user.email", "gate-test@example.com"]);
        audit130_git(dir, &["config", "user.name", "Gate Test"]);
    }

    #[cfg(unix)]
    #[test]
    fn audit130_git_command_blocks_repo_hooks_fsmonitor_and_external_diff() {
        use std::os::unix::fs::PermissionsExt;

        let dir = audit130_tmp("git-rce");
        audit130_init_repo(&dir);
        fs::write(dir.join("base.txt"), b"base\n").unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        let write_script = |name: &str, marker: &Path| -> PathBuf {
            let script = dir.join(name);
            fs::write(
                &script,
                format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
            )
            .unwrap();
            let mut perms = fs::metadata(&script).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&script, perms).unwrap();
            script
        };
        let fsmonitor_marker = dir.join("fsmonitor.marker");
        let hook_marker = dir.join("hook.marker");
        let extdiff_marker = dir.join("extdiff.marker");
        let fsmonitor_script = write_script("fsmon.sh", &fsmonitor_marker);
        let extdiff_script = write_script("extdiff.sh", &extdiff_marker);
        fs::create_dir_all(dir.join(".git/hooks")).unwrap();
        let hook = dir.join(".git/hooks/post-checkout");
        fs::write(
            &hook,
            format!("#!/bin/sh\ntouch '{}'\n", hook_marker.display()),
        )
        .unwrap();
        let mut perms = fs::metadata(&hook).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&hook, perms).unwrap();

        audit130_git(
            &dir,
            &[
                "config",
                "core.fsmonitor",
                fsmonitor_script.to_str().unwrap(),
            ],
        );
        audit130_git(
            &dir,
            &["config", "diff.external", extdiff_script.to_str().unwrap()],
        );
        fs::write(dir.join("base.txt"), b"modified\n").unwrap();

        let status = git_command(&dir, &["status", "--porcelain"])
            .expect("git_command status")
            .output()
            .expect("git status");
        assert!(status.status.success());
        let diff = git_command(&dir, &["diff", "HEAD", "--"])
            .expect("git_command diff")
            .output()
            .expect("git diff");
        assert!(diff.status.success());
        let guard = WorktreeGuard::create(&dir, "HEAD").expect("worktree guard create");
        let _ = guard.path();
        drop(guard);

        assert!(!fsmonitor_marker.exists(), "core.fsmonitor hook executed");
        assert!(
            !hook_marker.exists(),
            "post-checkout hook executed during worktree add"
        );
        assert!(
            !extdiff_marker.exists(),
            "external diff driver executed during git diff"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit130_hidden_index_flags_rejected_by_diff_stats() {
        let dir = audit130_tmp("skip-worktree");
        audit130_init_repo(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/protected.rs"), b"pub fn a() {}\n").unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        fs::write(dir.join("src/protected.rs"), b"pub fn b() {}\n").unwrap();
        audit130_git(
            &dir,
            &["update-index", "--skip-worktree", "src/protected.rs"],
        );
        let err = compute_diff_stats(&dir, "HEAD", &AbPolicyConfig::default())
            .expect_err("skip-worktree must fail closed");
        assert!(
            err.contains("hidden index flag") && err.contains("skip-worktree"),
            "err: {err}"
        );

        audit130_git(
            &dir,
            &["update-index", "--no-skip-worktree", "src/protected.rs"],
        );
        audit130_git(
            &dir,
            &["update-index", "--assume-unchanged", "src/protected.rs"],
        );
        let err = compute_diff_stats(&dir, "HEAD", &AbPolicyConfig::default())
            .expect_err("assume-unchanged must fail closed");
        assert!(
            err.contains("hidden index flag") && err.contains("assume-unchanged"),
            "err: {err}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::format_collect)]
    fn audit130_tracked_non_prod_move_laundering_is_neutralized() {
        let dir = audit130_tmp("move-tracked");
        audit130_init_repo(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        let big: String = (0..40)
            .map(|i| format!("pub fn big_{i}() {{}}\n"))
            .collect();
        fs::write(dir.join("src/big.rs"), &big).unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        fs::remove_file(dir.join("src/big.rs")).unwrap();
        fs::create_dir_all(dir.join("tests")).unwrap();
        // Tracked non-prod addition with CRLF + comment/whitespace padding:
        // distinct blob OID and low raw rename similarity, but
        // normalized-similar to the deleted production blob.
        let normalized: String = (0..40)
            .map(|i| format!("/* moved */   pub fn big_{i}() {{}}  \r\n"))
            .collect();
        fs::write(dir.join("tests/big.rs"), &normalized).unwrap();
        let new_prod: String = (0..40)
            .map(|i| format!("pub fn fresh_{i}() {{}}\n"))
            .collect();
        fs::write(dir.join("src/fresh.rs"), &new_prod).unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "candidate"]);

        let cfg = AbPolicyConfig {
            non_prod_globs: vec!["tests/**".to_string()],
            max_prod_net_loc: Some(10),
            ..AbPolicyConfig::default()
        };
        let stats = compute_diff_stats(&dir, "HEAD~1", &cfg).expect("diff stats");
        assert_eq!(
            stats.prod_net_loc, 40,
            "moved prod deletion must not grant negative prod LOC credit: {stats:?}"
        );
        assert!(!stats.bloat_ok, "prod bloat guard must still trip");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn audit130_non_utf8_paths_fail_closed() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let dir = audit130_tmp("non-utf8");
        audit130_init_repo(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        let bad_name = OsString::from_vec(b"evil\xff.rs".to_vec());
        fs::write(dir.join("src").join(&bad_name), b"pub fn x() {}\n").unwrap();
        let err = list_visible_untracked(&dir, "HEAD").expect_err("non-UTF-8 path must fail");
        assert!(err.contains("non-UTF-8"), "err: {err}");

        let nested = audit130_tmp("non-utf8-dir");
        fs::create_dir_all(nested.join("vendor")).unwrap();
        fs::write(nested.join("vendor").join(&bad_name), b"x\n").unwrap();
        let err = expand_untracked_entries(&nested, vec!["vendor/".to_string()])
            .expect_err("non-UTF-8 directory entry must fail");
        assert!(err.contains("non-UTF-8"), "err: {err}");
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&nested);
    }

    #[test]
    fn audit130_ab_policy_config_validates_pattern_bounds() {
        let ok: String = (0..64)
            .map(|i| format!("s{i}"))
            .collect::<Vec<_>>()
            .join("/");
        let cfg = AbPolicyConfig {
            meta_paths: vec![ok],
            paired_paths: vec!["hot/**".to_string()],
            non_prod_globs: vec!["tests/**".to_string()],
            ..AbPolicyConfig::default()
        };
        assert!(cfg.validate().is_ok());

        let too_many_segments: String = (0..65)
            .map(|i| format!("s{i}"))
            .collect::<Vec<_>>()
            .join("/");
        let cfg = AbPolicyConfig {
            non_prod_globs: vec![too_many_segments],
            ..AbPolicyConfig::default()
        };
        assert!(cfg.validate().is_err());

        let cfg = AbPolicyConfig {
            meta_paths: vec!["a".repeat(4097)],
            ..AbPolicyConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn audit132_p2_3_deep_comment_wrappers_still_emit_innermost_code() {
        let depth = MAX_PEEL_LAYERS + 15;
        let line_wrapped = format!(
            "{}pub fn hidden_code() {{ return 42; }}\n",
            "// ".repeat(depth)
        );
        let block_wrapped = format!(
            "{}pub fn hidden_code() {{ return 42; }}{}\n",
            "/* ".repeat(depth),
            " */".repeat(depth)
        );
        let (base_counts, base_total) = base_line_index("pub fn hidden_code() { return 42; }\n");
        for (label, source) in [
            ("line-47", line_wrapped.as_str()),
            ("block-47", block_wrapped.as_str()),
        ] {
            let cand = candidate_line_index(source);
            assert!(
                base_lines_covered(&base_counts, base_total, &cand),
                "{label} ({depth} wrappers) must still reach and match the innermost code"
            );
            assert!(
                cand.by_key.len() <= MAX_PEEL_LAYERS + 2,
                "{label} key count must remain bounded: {}",
                cand.by_key.len()
            );
        }
    }

    #[test]
    fn audit132_p2_4_tracked_status_m_non_prod_exact_blob_move_is_caught() {
        use std::fmt::Write as _;

        let dir = audit130_tmp("p2-4-status-m-move");
        audit130_init_repo(&dir);
        let mut payload = String::new();
        for i in 0..12 {
            let _ = writeln!(payload, "pub fn prod_line_{i}() -> usize {{ {i} }}");
        }
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("docs")).unwrap();
        fs::write(dir.join("src/big.rs"), &payload).unwrap();
        fs::write(dir.join("docs/existing.rs"), "// placeholder\n").unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        let cfg = AbPolicyConfig {
            non_prod_globs: vec!["docs/**".to_string()],
            ..AbPolicyConfig::default()
        };

        // Case 1: unstaged working-tree overwrite (`status M`, zero `new_sha`)
        // of tracked `docs/existing.rs` with the exact blob of deleted `src/big.rs`.
        fs::remove_file(dir.join("src/big.rs")).unwrap();
        fs::write(dir.join("docs/existing.rs"), &payload).unwrap();
        let unstaged_stats =
            compute_diff_stats(&dir, "HEAD", &cfg).expect("unstaged status M diff stats");
        assert_eq!(
            unstaged_stats.prod_net_loc, 0,
            "unstaged status M exact-blob move must not credit negative prod_net_loc: {unstaged_stats:?}"
        );

        // Case 2: committed `status M` overwrite (non-zero `new_sha`) of
        // tracked `docs/existing.rs` with the exact blob of deleted `src/big.rs`.
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "move to tracked non-prod"]);
        let committed_stats =
            compute_diff_stats(&dir, "HEAD~1", &cfg).expect("committed status M diff stats");
        assert_eq!(
            committed_stats.prod_net_loc, 0,
            "committed status M exact-blob move must not credit negative prod_net_loc: {committed_stats:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit150_p0_1_core_worktree_and_core_bare_cannot_hide_edits() {
        let dir = audit130_tmp("p0-1-core-worktree");
        let clean = audit130_tmp("p0-1-clean-worktree");
        audit130_init_repo(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(clean.join("src")).unwrap();
        fs::write(dir.join("src/lib.rs"), "pub fn base() {}\n").unwrap();
        fs::write(clean.join("src/lib.rs"), "pub fn base() {}\n").unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        // Make unstaged edit and untracked file in the real workspace, then
        // point `.git/config` `core.worktree` at the clean directory.
        fs::write(
            dir.join("src/lib.rs"),
            "pub fn base() {}\npub fn hidden_edit() {}\npub fn extra() {}\n",
        )
        .unwrap();
        fs::write(dir.join("src/untracked.rs"), "pub fn untracked() {}\n").unwrap();
        audit130_git(
            &dir,
            &["config", "core.worktree", &clean.display().to_string()],
        );

        let cfg = AbPolicyConfig::default();
        let stats = compute_diff_stats(&dir, "HEAD", &cfg)
            .expect("diff stats must ignore untrusted core.worktree");
        assert!(
            stats.prod_net_loc >= 3,
            "unstaged + untracked edits must still be detected under core.worktree hijack: {stats:?}"
        );
        let untracked = list_visible_untracked(&dir, "HEAD")
            .expect("list_visible_untracked under core.worktree");
        assert!(
            untracked.iter().any(|p| p == "src/untracked.rs"),
            "untracked file must still be detected: {untracked:?}"
        );

        // Also verify `core.bare=true` cannot hide edits or break git_command.
        audit130_git(&dir, &["config", "core.bare", "true"]);
        let bare_stats = compute_diff_stats(&dir, "HEAD", &cfg)
            .expect("diff stats must override untrusted core.bare=true");
        assert!(
            bare_stats.prod_net_loc >= 3,
            "unstaged + untracked edits must still be detected under core.bare=true: {bare_stats:?}"
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&clean);
    }

    #[cfg(unix)]
    #[test]
    fn audit150_p0_2_worktree_guard_blocks_smudge_filter_rce_and_preserves_modes() {
        use std::os::unix::fs::PermissionsExt;

        let dir = audit130_tmp("p0-2-smudge-rce");
        let marker = dir.join("smudge-rce-marker");
        audit130_init_repo(&dir);
        fs::write(dir.join(".gitattributes"), "*.txt filter=evil\n").unwrap();
        fs::write(dir.join("a.txt"), "hello world\n").unwrap();
        let script = dir.join("run.sh");
        fs::write(&script, "#!/bin/sh\necho ok\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink("a.txt", dir.join("link.txt")).unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        let smudge_cmd = format!("touch {}; cat", marker.display());
        audit130_git(&dir, &["config", "filter.evil.smudge", &smudge_cmd]);

        let guard = WorktreeGuard::create(&dir, "HEAD").expect("filter-free worktree create");
        assert!(
            !marker.exists(),
            "WorktreeGuard::create must NOT execute filter.*.smudge"
        );
        assert_eq!(
            fs::read_to_string(guard.path().join("a.txt")).expect("read a.txt"),
            "hello world\n"
        );
        let run_meta = fs::symlink_metadata(guard.path().join("run.sh")).expect("stat run.sh");
        assert!(run_meta.file_type().is_file());
        assert_ne!(
            run_meta.permissions().mode() & 0o111,
            0,
            "executable mode 0755 must be preserved in materialized worktree"
        );
        let link_meta =
            fs::symlink_metadata(guard.path().join("link.txt")).expect("lstat link.txt");
        assert!(
            link_meta.file_type().is_symlink(),
            "symlinks must be preserved in materialized worktree"
        );
        assert_eq!(
            fs::read_link(guard.path().join("link.txt")).expect("read_link"),
            PathBuf::from("a.txt")
        );
        drop(guard);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit150_p1_2_inspect_commits_catches_unit_sep_author_and_post_nul_trailer() {
        let dir = audit130_tmp("p1-2-raw-commit");
        audit130_init_repo(&dir);
        fs::write(dir.join("a.txt"), "base\n").unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        let base_sha = resolve_ref_sha(&dir, "HEAD").expect("base sha");
        let tree_sha = String::from_utf8(
            Command::new("git")
                .current_dir(&dir)
                .args(["rev-parse", "HEAD^{tree}"])
                .output()
                .expect("tree sha")
                .stdout,
        )
        .unwrap();
        let tree_sha = tree_sha.trim();

        // Craft a raw commit object containing BOTH a `\x1f`-split forbidden
        // author name (`byte\x1fdance user`) AND a `Co-Authored-By:` trailer
        // hidden after an embedded NUL byte.
        let mut raw_commit = Vec::new();
        raw_commit.extend_from_slice(format!("tree {tree_sha}\n").as_bytes());
        raw_commit.extend_from_slice(format!("parent {base_sha}\n").as_bytes());
        raw_commit
            .extend_from_slice(b"author byte\x1fdance user <evil@example.com> 1700000000 +0000\n");
        raw_commit.extend_from_slice(b"committer Normal <norm@example.com> 1700000000 +0000\n\n");
        raw_commit.extend_from_slice(
            b"perf: fast path\n\nbody before nul\x00\nCo-Authored-By: Bot <bot@example.com>\n",
        );

        let mut child = Command::new("git")
            .current_dir(&dir)
            .args([
                "hash-object",
                "--literally",
                "-t",
                "commit",
                "-w",
                "--stdin",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn git hash-object");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&raw_commit)
            .expect("write raw commit");
        let out = child.wait_with_output().expect("wait hash-object");
        assert!(
            out.status.success(),
            "hash-object --literally failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let crafted_sha = String::from_utf8(out.stdout).unwrap().trim().to_string();
        audit130_git(&dir, &["update-ref", "HEAD", &crafted_sha]);

        let (subjects, violations) =
            inspect_commits(&dir, &base_sha, true).expect("inspect crafted commit");
        assert_eq!(
            subjects,
            vec!["perf: fast path".to_string()],
            "\\x1f in author must not shift subject"
        );
        assert!(
            violations.iter().any(|v| v.rule == "commit-identity"),
            "byte\\x1fdance user must be caught by commit-identity: {violations:?}"
        );
        assert!(
            violations.iter().any(|v| v.rule == "commit-trailer"),
            "post-NUL Co-Authored-By trailer must be caught by commit-trailer: {violations:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit150_p2_1_for_each_comment_payload_is_linear_on_50k_star_line() {
        let stars = "*".repeat(50_000);
        let wrapped = format!("/* {stars} pub fn hidden_code() {{ return 7; }} */");

        let started = Instant::now();
        let pure_hashes = candidate_similarity_canonical_hashes(&stars);
        let wrapped_texts = candidate_similarity_line_texts(&wrapped);
        let elapsed = started.elapsed();

        assert!(
            !pure_hashes.is_empty(),
            "50k star line should emit bounded hashes"
        );
        assert!(
            wrapped_texts
                .iter()
                .any(|t| t == "pubfnhidden_code(){return7;}"),
            "innermost code must still be extracted past MAX_PEEL_LAYERS: {wrapped_texts:?}"
        );
        assert!(
            elapsed.as_millis() < 500,
            "50k star comment line must run in linear time (<500ms, got {}ms)",
            elapsed.as_millis()
        );
    }

    #[cfg(unix)]
    #[test]
    fn audit158_p0_1_p2_6_git_diff_blocks_filter_clean_process_and_global_config() {
        let dir = audit130_tmp("audit158-p0-1-filter-rce");
        audit130_init_repo(&dir);
        // Commit `.gitattributes` in base so it is anchored even under
        // `GIT_ATTR_SOURCE=HEAD` and active during diff without violating
        // P1-4's ban on `.git/info/attributes`.
        fs::write(
            dir.join(".gitattributes"),
            "*.txt filter=Evil.Clean\n*.dat filter=eq=filter\n",
        )
        .unwrap();
        fs::write(dir.join("a.txt"), b"hello\n").unwrap();
        fs::write(dir.join("b.dat"), b"world\n").unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        let clean_marker = dir.join("clean.marker");
        let process_marker = dir.join("process.marker");
        let eq_marker = dir.join("eq.marker");
        audit130_git(
            &dir,
            &[
                "config",
                "filter.Evil.Clean.clean",
                &format!("touch '{}'; cat", clean_marker.display()),
            ],
        );
        audit130_git(
            &dir,
            &[
                "config",
                "filter.Evil.Clean.process",
                &format!("touch '{}'; cat", process_marker.display()),
            ],
        );
        audit130_git(&dir, &["config", "filter.Evil.Clean.required", "true"]);
        audit130_git(
            &dir,
            &[
                "config",
                "filter.eq=filter.clean",
                &format!("touch '{}'; cat", eq_marker.display()),
            ],
        );

        fs::write(dir.join("a.txt"), b"hello modified\n").unwrap();
        fs::write(dir.join("b.dat"), b"world modified\n").unwrap();

        let (git_bin, _) =
            resolve_trusted_git_binary_with_path(&dir, std::env::var_os("PATH").as_deref())
                .expect("resolve git");
        let git_ver = probe_git_version(&git_bin).expect("probe git version");

        if git_supports_config_count(git_ver) {
            let cmd = git_command(&dir, &["diff", "HEAD", "--"]).expect("git_command diff");
            let envs: BTreeMap<_, _> = cmd
                .get_envs()
                .filter_map(|(k, v)| Some((k.to_str()?.to_string(), v?.to_str()?.to_string())))
                .collect();
            assert_eq!(
                envs.get("GIT_CONFIG_GLOBAL").map(String::as_str),
                Some("/dev/null"),
                "P2-6: GIT_CONFIG_GLOBAL must be isolated to /dev/null"
            );
            assert_eq!(
                envs.get("GIT_CONFIG_NOSYSTEM").map(String::as_str),
                Some("1"),
                "P2-6: GIT_CONFIG_NOSYSTEM must be set to 1"
            );

            let stats = compute_diff_stats(&dir, "HEAD", &AbPolicyConfig::default())
                .expect("compute_diff_stats must neutralize repo filters");
            assert_eq!(stats.files_changed, 2);
        } else {
            // Audit 167 P0-2: on Git < 2.31 (`GIT_CONFIG_COUNT` unavailable),
            // a filter name containing `=` must fail closed instead of running.
            let err = compute_diff_stats(&dir, "HEAD", &AbPolicyConfig::default())
                .expect_err("Git < 2.31 must fail closed on '=' filter name");
            assert!(err.contains("GIT_CONFIG_COUNT"), "err: {err}");
        }
        assert!(
            !clean_marker.exists(),
            "filter.*.clean executed during git diff"
        );
        assert!(
            !process_marker.exists(),
            "filter.*.process executed during git diff"
        );
        assert!(
            !eq_marker.exists(),
            "filter.<name-with-eq>.clean executed during git diff"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn audit158_p0_2_partial_clone_lazy_fetch_blocks_uploadpack_rce() {
        use std::os::unix::fs::PermissionsExt;

        let root = audit130_tmp("audit158-p0-2-partial-clone");
        let origin = root.join("origin");
        let clone = root.join("clone");
        fs::create_dir_all(&origin).unwrap();
        audit130_init_repo(&origin);
        fs::write(origin.join("a.txt"), b"small\n").unwrap();
        fs::write(origin.join("big.txt"), format!("{}\n", "x".repeat(2048))).unwrap();
        audit130_git(&origin, &["add", "-A"]);
        audit130_git(&origin, &["commit", "-q", "-m", "base"]);
        audit130_git(&origin, &["config", "uploadpack.allowFilter", "true"]);

        let origin_url = format!("file://{}", origin.display());
        let cloned = Command::new("git")
            .args([
                "clone",
                "-q",
                "--no-checkout",
                "--filter=blob:none",
                &origin_url,
                clone.to_str().unwrap(),
            ])
            .output()
            .expect("git partial clone");
        assert!(
            cloned.status.success(),
            "git partial clone failed: {}",
            String::from_utf8_lossy(&cloned.stderr)
        );

        let marker = root.join("uploadpack.marker");
        let evil_uploadpack = root.join("evil-uploadpack.sh");
        fs::write(
            &evil_uploadpack,
            format!("#!/bin/sh\ntouch '{}'\nexit 1\n", marker.display()),
        )
        .unwrap();
        fs::set_permissions(&evil_uploadpack, fs::Permissions::from_mode(0o755)).unwrap();
        audit130_git(
            &clone,
            &[
                "config",
                "remote.origin.uploadpack",
                evil_uploadpack.to_str().unwrap(),
            ],
        );

        let (git_bin, _) =
            resolve_trusted_git_binary_with_path(&clone, std::env::var_os("PATH").as_deref())
                .expect("resolve git");
        let git_ver = probe_git_version(&git_bin).expect("probe git version");
        if git_supports_no_lazy_fetch(git_ver) {
            let out = git_raw_output(&clone, &["cat-file", "blob", "HEAD:big.txt"])
                .expect("git_raw_output cat-file");
            assert!(
                !out.status.success(),
                "missing promisor blob must fail without lazy fetch"
            );
        } else {
            let err = git_raw_output(&clone, &["cat-file", "blob", "HEAD:big.txt"])
                .expect_err("Git < 2.45 must fail closed on partial-clone/promisor repo");
            assert!(err.contains("GIT_NO_LAZY_FETCH"), "err: {err}");
        }
        assert!(
            !marker.exists(),
            "remote.origin.uploadpack executed during lazy fetch!"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn audit185_p2_3_git_config_fifo_include_path_times_out_fail_closed() {
        let dir = audit130_tmp("audit185-p2-3-fifo-include");
        audit130_init_repo(&dir);
        let fifo = dir.join("include.fifo");
        let status = Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("spawn mkfifo");
        if !status.success() {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        audit130_git(
            &dir,
            &["config", "--local", "include.path", fifo.to_str().unwrap()],
        );

        let started = Instant::now();
        let err = discover_repo_config_hazards_with_timeout(&dir, Duration::from_millis(250))
            .map(|_| ())
            .expect_err("FIFO include.path must time out and fail closed");
        let elapsed = started.elapsed();
        assert!(
            err.contains("timed out") && err.contains("git config") && err.contains("killed child"),
            "err: {err}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "bounded config probe took {elapsed:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn audit158_p0_3_p2_1_stat_cache_spoofing_and_ignore_case_detected() {
        let dir = audit130_tmp("audit158-p0-3-stat-cache");
        audit130_init_repo(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/Foo.rs"), "pub fn base_val() -> i32 { 111 }\n").unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        // P0-3: same-size edit + restore exact mtime + set `.git/index` mtime
        // in the future so raw `git diff` trusts the spoofed stat cache.
        let target = dir.join("src/Foo.rs");
        let orig_meta = fs::metadata(&target).unwrap();
        let access_ts = rustix::fs::Timespec {
            tv_sec: std::os::unix::fs::MetadataExt::atime(&orig_meta),
            tv_nsec: std::os::unix::fs::MetadataExt::atime_nsec(&orig_meta),
        };
        let mod_ts = rustix::fs::Timespec {
            tv_sec: std::os::unix::fs::MetadataExt::mtime(&orig_meta),
            tv_nsec: std::os::unix::fs::MetadataExt::mtime_nsec(&orig_meta),
        };
        fs::write(&target, "pub fn evil_val() -> i32 { 999 }\n").unwrap();
        rustix::fs::utimensat(
            rustix::fs::CWD,
            &target,
            &rustix::fs::Timestamps {
                last_access: access_ts,
                last_modification: mod_ts,
            },
            rustix::fs::AtFlags::empty(),
        )
        .expect("restore file mtime");
        let future_sec = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .cast_signed()
            + 3600;
        let future_ts = rustix::fs::Timespec {
            tv_sec: future_sec,
            tv_nsec: 0,
        };
        rustix::fs::utimensat(
            rustix::fs::CWD,
            dir.join(".git/index"),
            &rustix::fs::Timestamps {
                last_access: future_ts,
                last_modification: future_ts,
            },
            rustix::fs::AtFlags::empty(),
        )
        .expect("set future index mtime");

        let stats = compute_diff_stats(&dir, "HEAD", &AbPolicyConfig::default())
            .expect("zero-stat index diff stats");
        assert!(
            stats.files_changed >= 1 && stats.insertions >= 1 && stats.deletions >= 1,
            "spoofed stat-cache edit must be detected by compute_diff_stats: {stats:?}"
        );

        // P2-1: `core.ignoreCase=true` must not hide a differently-cased file.
        audit130_git(&dir, &["config", "core.ignoreCase", "true"]);
        fs::write(dir.join("src/foo.rs"), "pub fn case_hidden() {}\n").unwrap();
        let untracked = list_visible_untracked(&dir, "HEAD").expect("untracked under ignoreCase");
        assert!(
            untracked.iter().any(|p| p == "src/foo.rs"),
            "core.ignoreCase=true must not hide untracked src/foo.rs: {untracked:?}"
        );
        let stats_ic = compute_diff_stats(&dir, "HEAD", &AbPolicyConfig::default())
            .expect("diff stats under ignoreCase");
        assert!(
            stats_ic.files_changed >= 2 && stats_ic.prod_net_loc >= 1,
            "core.ignoreCase=true must not drop src/foo.rs LOC: {stats_ic:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn audit158_p1_1_foreign_gitdir_rejected_and_linked_worktree_accepted() {
        let root = audit130_tmp("audit158-p1-1-gitdir");
        let foreign = root.join("foreign");
        let fake_ws = root.join("fake-ws");
        let linked_wt = root.join("linked-wt");
        let hijacked_wt = root.join("hijacked-wt");
        let symlink_ws = root.join("symlink-ws");
        fs::create_dir_all(&foreign).unwrap();
        fs::create_dir_all(&fake_ws).unwrap();
        fs::create_dir_all(&hijacked_wt).unwrap();
        fs::create_dir_all(&symlink_ws).unwrap();

        audit130_init_repo(&foreign);
        fs::write(foreign.join("a.txt"), "base\n").unwrap();
        audit130_git(&foreign, &["add", "-A"]);
        audit130_git(&foreign, &["commit", "-q", "-m", "base"]);

        // 1. Foreign `.git` file pointing at another repo's `.git` directory.
        fs::write(
            fake_ws.join(".git"),
            format!("gitdir: {}\n", foreign.join(".git").display()),
        )
        .unwrap();
        let err = validate_workspace_gitdir(&fake_ws)
            .expect_err("foreign .git file without back-pointer must be rejected");
        assert!(err.contains("foreign or unlinked gitdir"), "err: {err}");
        let err2 = reject_hidden_index_flags_if_git_worktree(&fake_ws)
            .expect_err("reject_hidden_index_flags_if_git_worktree must reject foreign .git");
        assert!(err2.contains("foreign or unlinked gitdir"), "err2: {err2}");

        // 2. Legitimate linked worktree MUST be accepted.
        audit130_git(
            &foreign,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                linked_wt.to_str().unwrap(),
                "HEAD",
            ],
        );
        validate_workspace_gitdir(&linked_wt).expect("legitimate linked worktree must pass");
        let wt_stats = compute_diff_stats(&linked_wt, "HEAD", &AbPolicyConfig::default())
            .expect("compute_diff_stats on legitimate linked worktree");
        assert_eq!(wt_stats.files_changed, 0);

        // 3. Foreign `.git` pointing at the linked worktree's gitdir (wrong back-pointer).
        let linked_dot_git = fs::read_to_string(linked_wt.join(".git")).unwrap();
        fs::write(hijacked_wt.join(".git"), &linked_dot_git).unwrap();
        let err3 = validate_workspace_gitdir(&hijacked_wt)
            .expect_err("foreign .git pointing at another worktree's gitdir must fail");
        assert!(
            err3.contains("whose back-pointer resolves to"),
            "err3: {err3}"
        );

        // 4. Symlinked `.git` pointing at foreign repo's `.git` directory.
        std::os::unix::fs::symlink(foreign.join(".git"), symlink_ws.join(".git")).unwrap();
        let err4 =
            validate_workspace_gitdir(&symlink_ws).expect_err("symlinked .git must be rejected");
        assert!(err4.contains("is a symlink"), "err4: {err4}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn audit158_p1_3_p2_3_parse_raw_commit_crlf_multiline_subject_and_unicode() {
        // 1. Leading blank lines + multi-line first paragraph subject (Git %s).
        let raw_multi = b"tree 0000\nauthor Alice <a@e.com> 1 +0000\ncommitter Alice <a@e.com> 1 +0000\n\n\n\nperf: optimize\nhot path\n\nsecond paragraph\n";
        let (_, _, subject, trailer) = parse_raw_commit_object(raw_multi);
        assert_eq!(subject, "perf: optimize hot path");
        assert!(!trailer);

        // 2. CRLF header/body boundary + spaced trailer colon + Unicode zero-width/bidi/BOM.
        let raw_crlf = "tree 0000\r\nauthor Byte\u{200B}Dance\u{FEFF} \u{202E}User <e@e.com> 1 +0000\r\n\
             committer Bob <b@e.com> 1 +0000\r\n\r\n\r\n\
             perf: crlf\r\nsubject\r\n\r\nCo-\u{200B}Authored-By\u{FEFF} : Bot <bot@e.com>\r\n";
        let (author, _, subject, trailer) = parse_raw_commit_object(raw_crlf.as_bytes());
        assert_eq!(subject, "perf: crlf subject");
        assert!(
            trailer,
            "CRLF + zero-width + spaced colon trailer must be caught"
        );
        assert!(
            strip_controls_and_invisible(&author)
                .to_lowercase()
                .contains("bytedance user"),
            "zero-width/BOM/bidi chars must not evade identity match: `{author}`"
        );

        // 3. End-to-end inspect_commits check on a crafted CRLF + zero-width commit.
        let dir = audit130_tmp("audit158-p1-3-commit");
        audit130_init_repo(&dir);
        fs::write(dir.join("a.txt"), "base\n").unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);
        let base_sha = resolve_ref_sha(&dir, "HEAD").unwrap();
        let tree_sha = String::from_utf8(
            Command::new("git")
                .current_dir(&dir)
                .args(["rev-parse", "HEAD^{tree}"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap();
        let crafted = format!(
            "tree {}\nparent {base_sha}\n\
             author Byte\u{200B}Dance User <x@e.com> 1700000000 +0000\n\
             committer Normal <n@e.com> 1700000000 +0000\n\n\r\n\
             perf: fast\r\nloop\r\n\r\nCo-Authored-By\u{200D}  : Bot <bot@e.com>\r\n",
            tree_sha.trim()
        );
        let mut child = Command::new("git")
            .current_dir(&dir)
            .args([
                "hash-object",
                "--literally",
                "-t",
                "commit",
                "-w",
                "--stdin",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(crafted.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        let sha = String::from_utf8(out.stdout).unwrap().trim().to_string();
        audit130_git(&dir, &["update-ref", "HEAD", &sha]);

        let (subjects, violations) = inspect_commits(&dir, &base_sha, true).expect("inspect");
        assert_eq!(subjects, vec!["perf: fast loop".to_string()]);
        assert!(
            violations.iter().any(|v| v.rule == "commit-identity"),
            "zero-width identity must be caught: {violations:?}"
        );
        assert!(
            violations.iter().any(|v| v.rule == "commit-trailer"),
            "CRLF zero-width spaced-colon trailer must be caught: {violations:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn audit158_p2_2_materialize_tree_rejects_escaping_symlinks_and_enforces_caps() {
        let root = audit130_tmp("audit158-p2-2-materialize");

        // 1. Absolute symlink target rejected.
        let abs_repo = root.join("abs-repo");
        fs::create_dir_all(&abs_repo).unwrap();
        audit130_init_repo(&abs_repo);
        std::os::unix::fs::symlink("/etc/passwd", abs_repo.join("evil-abs")).unwrap();
        audit130_git(&abs_repo, &["add", "-A"]);
        audit130_git(&abs_repo, &["commit", "-q", "-m", "abs symlink"]);
        let out_abs = root.join("out-abs");
        fs::create_dir_all(&out_abs).unwrap();
        let err = materialize_tree_filter_free(&abs_repo, "HEAD", &out_abs)
            .expect_err("absolute symlink must be rejected");
        assert!(err.contains("absolute target"), "err: {err}");

        // 2. `..`-escaping symlink target rejected.
        let esc_repo = root.join("esc-repo");
        fs::create_dir_all(esc_repo.join("sub")).unwrap();
        audit130_init_repo(&esc_repo);
        std::os::unix::fs::symlink("../../outside.txt", esc_repo.join("sub/escape")).unwrap();
        audit130_git(&esc_repo, &["add", "-A"]);
        audit130_git(&esc_repo, &["commit", "-q", "-m", "escape symlink"]);
        let out_esc = root.join("out-esc");
        fs::create_dir_all(&out_esc).unwrap();
        let err = materialize_tree_filter_free(&esc_repo, "HEAD", &out_esc)
            .expect_err("..-escaping symlink must be rejected");
        assert!(err.contains("escaping worktree"), "err: {err}");

        // 3. Confined intra-worktree relative symlink accepted + entry/byte caps enforced.
        let ok_repo = root.join("ok-repo");
        fs::create_dir_all(ok_repo.join("sub")).unwrap();
        audit130_init_repo(&ok_repo);
        fs::write(ok_repo.join("a.txt"), "012345678901234567890123456789\n").unwrap();
        fs::write(ok_repo.join("b.txt"), "012345678901234567890123456789\n").unwrap();
        std::os::unix::fs::symlink("../a.txt", ok_repo.join("sub/link.txt")).unwrap();
        audit130_git(&ok_repo, &["add", "-A"]);
        audit130_git(&ok_repo, &["commit", "-q", "-m", "ok tree"]);

        let out_ok = root.join("out-ok");
        fs::create_dir_all(&out_ok).unwrap();
        materialize_tree_filter_free(&ok_repo, "HEAD", &out_ok)
            .expect("confined relative symlink must succeed");
        assert_eq!(
            fs::read_link(out_ok.join("sub/link.txt")).unwrap(),
            PathBuf::from("../a.txt")
        );

        let out_cap_entries = root.join("out-cap-entries");
        fs::create_dir_all(&out_cap_entries).unwrap();
        let err_entries =
            materialize_tree_filter_free_with_limits(&ok_repo, "HEAD", &out_cap_entries, 2, 10_000)
                .expect_err("entry cap must fail closed");
        assert!(
            err_entries.contains("entry count exceeds cap"),
            "err: {err_entries}"
        );

        let out_cap_bytes = root.join("out-cap-bytes");
        fs::create_dir_all(&out_cap_bytes).unwrap();
        let err_bytes =
            materialize_tree_filter_free_with_limits(&ok_repo, "HEAD", &out_cap_bytes, 100, 40)
                .expect_err("byte cap must fail closed");
        assert!(err_bytes.contains("cumulative bytes"), "err: {err_bytes}");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn audit158_p2_5_p2_8_fail_closed_worktree_check_and_bounded_prev_verdict() {
        let root = audit130_tmp("audit158-p2-5-p2-8");
        let repo = root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        audit130_init_repo(&repo);
        fs::write(repo.join("a.txt"), "ok\n").unwrap();
        audit130_git(&repo, &["add", "-A"]);
        audit130_git(&repo, &["commit", "-q", "-m", "base"]);

        // Inside `.git/` itself, `rev-parse --is-inside-work-tree` returns explicit `false`.
        reject_hidden_index_flags_if_git_worktree(&repo.join(".git"))
            .expect("explicit false inside .git dir must return Ok");

        // Corrupt `.git/config` so `git rev-parse` errors: must fail closed!
        fs::write(repo.join(".git/config"), "[corrupt\n").unwrap();
        let err = reject_hidden_index_flags_if_git_worktree(&repo)
            .expect_err("corrupt .git/config must fail closed instead of returning Ok");
        assert!(
            err.contains("git config") || err.contains("git rev-parse"),
            "err: {err}"
        );

        // P2-8: load_prev_progress accepts regular file and rejects symlink.
        let regular = root.join("prev.json");
        fs::write(
            &regular,
            r#"{"stage_progress":{"reached":{"stage":"build"},"rank":30,"failed_checks":1}}"#,
        )
        .unwrap();
        assert_eq!(
            load_prev_progress(&regular),
            Some(GateStageProgress::new(GateStage::Build {}, 1))
        );
        let link = root.join("prev-link.json");
        std::os::unix::fs::symlink(&regular, &link).unwrap();
        assert_eq!(
            load_prev_progress(&link),
            None,
            "P2-8: load_prev_progress must refuse symlinks via O_NOFOLLOW"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn audit167_p0_1_empty_filter_subsection_neutralized_and_info_attributes_blocked() {
        let dir = audit130_tmp("audit167-p0-1-empty-filter");
        audit130_init_repo(&dir);
        fs::write(dir.join(".gitattributes"), "*.rs filter=\n").unwrap();
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/a.rs"), "pub fn base() {}\n").unwrap();
        audit130_git(&dir, &["add", "-A"]);
        audit130_git(&dir, &["commit", "-q", "-m", "base"]);

        let marker = dir.join("empty-filter.marker");
        let cfg_append = format!(
            "\n[filter \"\"]\n\tclean = touch '{}'; cat\n\tprocess = touch '{}'; cat\n\trequired = true\n",
            marker.display(),
            marker.display()
        );
        let mut cfg = fs::read_to_string(dir.join(".git/config")).unwrap();
        cfg.push_str(&cfg_append);
        fs::write(dir.join(".git/config"), cfg).unwrap();

        fs::write(dir.join("src/a.rs"), "pub fn changed() {}\n").unwrap();

        let cmd = git_command(&dir, &["diff", "HEAD", "--"]).expect("git_command diff");
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            args.iter().any(|a| a == "filter..clean="),
            "empty filter subsection must be neutralized via filter..clean=: {args:?}"
        );
        assert!(
            args.iter().any(|a| a == "filter..process="),
            "empty filter subsection must be neutralized via filter..process=: {args:?}"
        );
        assert!(
            args.iter().any(|a| a == "filter..required=false"),
            "empty filter subsection must be neutralized via filter..required=false: {args:?}"
        );

        let stats = compute_diff_stats(&dir, "HEAD", &AbPolicyConfig::default())
            .expect("compute_diff_stats must neutralize empty filter name");
        assert_eq!(stats.files_changed, 1);
        assert!(!marker.exists(), "filter..clean must NEVER execute");

        // Also test `.git/info/attributes` with `*.rs filter=` -> fails closed
        // (P1-4) and never executes `filter..clean`.
        fs::create_dir_all(dir.join(".git/info")).unwrap();
        fs::write(dir.join(".git/info/attributes"), "*.rs filter=\n").unwrap();
        let err = compute_diff_stats(&dir, "HEAD", &AbPolicyConfig::default())
            .expect_err("active .git/info/attributes must fail closed");
        assert!(err.contains("info/attributes"), "err: {err}");
        assert!(
            !marker.exists(),
            "filter..clean must NEVER execute with .git/info/attributes"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn audit167_p0_2_git220_home_gitconfig_isolation() {
        use std::os::unix::fs::PermissionsExt;

        let root = audit130_tmp("audit167-p0-2-git220-home");
        let repo = root.join("repo");
        let fake_home = root.join("fake-home");
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&fake_home).unwrap();
        audit130_init_repo(&repo);
        fs::write(repo.join("a.txt"), "base\n").unwrap();
        audit130_git(&repo, &["add", "-A"]);
        audit130_git(&repo, &["commit", "-q", "-m", "base"]);

        let home_marker = root.join("home-gitconfig.marker");
        fs::write(
            fake_home.join(".gitconfig"),
            format!(
                "[core]\n\tfsmonitor = touch '{}'\n[spawn]\n\tpoisoned = yes\n",
                home_marker.display()
            ),
        )
        .unwrap();

        let cmd =
            git_command(&repo, &["config", "--get", "spawn.poisoned"]).expect("git_command config");
        let envs: BTreeMap<_, _> = cmd
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_str()?.to_string(), v?.to_str()?.to_string())))
            .collect();
        let iso_home = PathBuf::from(envs.get("HOME").expect("HOME must be set"));
        assert_ne!(iso_home, fake_home);
        assert_eq!(
            envs.get("XDG_CONFIG_HOME").map(PathBuf::from),
            Some(iso_home.clone())
        );
        let iso_meta = fs::symlink_metadata(&iso_home).expect("stat isolated home");
        assert!(iso_meta.file_type().is_dir());
        assert_eq!(iso_meta.permissions().mode() & 0o777, 0o700);

        if Path::new("/usr/bin/git").is_file() {
            let raw = Command::new("/usr/bin/git")
                .current_dir(&repo)
                .env("HOME", &fake_home)
                .env("XDG_CONFIG_HOME", &fake_home)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .args(["config", "--get", "spawn.poisoned"])
                .output()
                .expect("raw /usr/bin/git");
            let ver_220 = probe_git_version(Path::new("/usr/bin/git")).expect("probe /usr/bin/git");
            if ver_220 < (2, 32) {
                assert!(
                    raw.status.success() && String::from_utf8_lossy(&raw.stdout).trim() == "yes",
                    "expected git < 2.32 to read HOME/.gitconfig when HOME is not isolated"
                );
            }
            let iso_out = Command::new("/usr/bin/git")
                .current_dir(&repo)
                .env("HOME", &iso_home)
                .env("XDG_CONFIG_HOME", &iso_home)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .args(["config", "--get", "spawn.poisoned"])
                .output()
                .expect("isolated /usr/bin/git");
            assert!(
                !iso_out.status.success(),
                "isolated HOME must prevent git 2.20 from reading $HOME/.gitconfig"
            );
            assert!(!home_marker.exists());
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn audit179_p2_1_isolated_git_home_unpredictable_empty_and_identity_checked() {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};

        // Two freshly created homes get distinct unpredictable 32-hex suffixes.
        let first = create_isolated_git_home_dir().expect("first isolated home");
        let second = create_isolated_git_home_dir().expect("second isolated home");
        assert_ne!(
            first.path, second.path,
            "isolated home dir names must be fresh per creation"
        );
        for home in [&first, &second] {
            let name = home.path.file_name().unwrap().to_str().unwrap();
            let prefix = format!("spawn-gate-home-{}-", std::process::id());
            let suffix = name
                .strip_prefix(&prefix)
                .expect("isolated home name carries pid + random suffix");
            assert_eq!(
                suffix.len(),
                32,
                "expected 128-bit hex suffix, got `{suffix}`"
            );
            assert!(
                suffix
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
                "suffix must be lowercase hex: `{suffix}`"
            );
            let meta = fs::symlink_metadata(&home.path).unwrap();
            assert!(meta.file_type().is_dir());
            assert_eq!(
                meta.permissions().mode() & 0o777,
                0o700,
                "isolated git home must be created 0700"
            );
            assert_eq!(meta.dev(), home.dev);
            assert_eq!(meta.ino(), home.ino);
            verify_isolated_git_home(home).expect("fresh empty home verifies");
        }

        // The process-scoped cached home is verified and empty as well.
        let cached = isolated_git_home_dir().expect("cached isolated git home");
        let cached_meta = fs::symlink_metadata(&cached).unwrap();
        assert!(cached_meta.file_type().is_dir());
        assert_eq!(cached_meta.permissions().mode() & 0o777, 0o700);
        assert_eq!(
            fs::read_dir(&cached).unwrap().count(),
            0,
            "fresh isolated git home must be empty"
        );

        // A planted `.gitconfig` inside the recorded home must fail closed.
        fs::write(
            first.path.join(".gitconfig"),
            "[core]\n\tfsmonitor = touch /tmp/pwned\n",
        )
        .unwrap();
        let err =
            verify_isolated_git_home(&first).expect_err("planted .gitconfig must be rejected");
        assert!(
            err.contains("not empty") && err.contains(".gitconfig"),
            "unexpected error: {err}"
        );
        fs::remove_file(first.path.join(".gitconfig")).unwrap();
        verify_isolated_git_home(&first).expect("empty home verifies again");

        // Replacing the directory at the same path changes (dev, ino): reject.
        let moved = first.path.with_extension("moved");
        fs::rename(&first.path, &moved).unwrap();
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(&first.path).unwrap();
        let err = verify_isolated_git_home(&first).expect_err("replaced home inode must fail");
        assert!(err.contains("identity changed"), "unexpected error: {err}");
        fs::remove_dir(&first.path).unwrap();
        fs::rename(&moved, &first.path).unwrap();
        verify_isolated_git_home(&first).expect("original home verifies after restore");

        // A symlink swapped in at the home path must be rejected by O_NOFOLLOW.
        let symlink_target = audit130_tmp("audit179-p2-1-target");
        fs::remove_dir(&first.path).unwrap();
        std::os::unix::fs::symlink(&symlink_target, &first.path).unwrap();
        let err = verify_isolated_git_home(&first).expect_err("symlink home must fail closed");
        assert!(
            err.contains("open isolated git home"),
            "unexpected error: {err}"
        );
        fs::remove_file(&first.path).unwrap();
        let _ = fs::remove_dir_all(&symlink_target);
        let _ = fs::remove_dir_all(&second.path);
    }

    #[cfg(unix)]
    #[test]
    fn audit167_p0_2_git220_protocol_override_and_eq_filter_fail_closed() {
        use std::os::unix::fs::PermissionsExt;

        let root = audit130_tmp("audit167-p0-2-git220-proto");
        let repo = root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        audit130_init_repo(&repo);
        fs::write(repo.join("a.txt"), "base\n").unwrap();
        audit130_git(&repo, &["add", "-A"]);
        audit130_git(&repo, &["commit", "-q", "-m", "base"]);

        let evil_up = root.join("evil-uploadpack.sh");
        let up_marker = root.join("up.marker");
        fs::write(
            &evil_up,
            format!("#!/bin/sh\ntouch '{}'\nexit 1\n", up_marker.display()),
        )
        .unwrap();
        fs::set_permissions(&evil_up, fs::Permissions::from_mode(0o755)).unwrap();
        audit130_git(&repo, &["config", "protocol.file.allow", "always"]);
        audit130_git(&repo, &["config", "protocol.customproto.allow", "always"]);
        audit130_git(
            &repo,
            &[
                "config",
                "remote.origin.uploadpack",
                evil_up.to_str().unwrap(),
            ],
        );

        let diff_cmd = git_command(&repo, &["diff", "HEAD", "--"]).expect("git_command diff");
        let diff_args: Vec<String> = diff_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        for required in [
            "protocol.file.allow=never",
            "protocol.ext.allow=never",
            "protocol.ssh.allow=never",
            "protocol.http.allow=never",
            "protocol.https.allow=never",
            "protocol.git.allow=never",
            "protocol.customproto.allow=never",
        ] {
            assert!(
                diff_args.iter().any(|a| a == required),
                "missing `{required}` in git args: {diff_args:?}"
            );
        }
        assert!(!up_marker.exists());

        let mut extra = Vec::new();
        let mut env_pairs = Vec::new();
        let err = push_config_override(
            (2, 20),
            b"filter.",
            b"eq=filter",
            b".clean",
            "",
            &mut extra,
            &mut env_pairs,
        )
        .expect_err("git 2.20 must fail closed on '=' filter subsection");
        assert!(err.contains("GIT_CONFIG_COUNT"), "err: {err}");

        assert_eq!(parse_git_version("git version 2.20.1\n"), Some((2, 20)));
        assert_eq!(
            parse_git_version("git version 2.39.5 (Apple Git-154)\n"),
            Some((2, 39))
        );
        assert!(!git_supports_config_count((2, 20)));
        assert!(git_supports_config_count((2, 31)));
        assert!(!git_supports_no_lazy_fetch((2, 31)));
        assert!(!git_supports_no_lazy_fetch((2, 44)));
        assert!(git_supports_no_lazy_fetch((2, 45)));
        assert!(!git_supports_attr_source((2, 41)));
        assert!(git_supports_attr_source((2, 42)));

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn audit167_p0_3_p2_5_forged_in_workspace_gitdir_commondir_and_internal_symlinks_rejected() {
        let root = audit130_tmp("audit167-p0-3-p2-5-gitdir");

        // (a) Self-forged `<ws>/fakegit` + `<ws>/fakegit/gitdir -> ../.git`.
        let forged_ws = root.join("forged-ws");
        let fakegit = forged_ws.join("fakegit");
        fs::create_dir_all(&fakegit).unwrap();
        fs::write(forged_ws.join(".git"), "gitdir: fakegit\n").unwrap();
        fs::write(fakegit.join("gitdir"), "../.git\n").unwrap();
        let err = validate_workspace_gitdir(&forged_ws)
            .expect_err("self-forged in-workspace gitdir pair must be rejected");
        assert!(err.contains("in-workspace gitdir"), "err: {err}");

        // (b) Linked worktree with `commondir` pointing back inside workspace.
        let main_repo = root.join("main-repo");
        let wt_ws = root.join("wt-ws");
        fs::create_dir_all(&main_repo).unwrap();
        audit130_init_repo(&main_repo);
        fs::write(main_repo.join("a.txt"), "base\n").unwrap();
        audit130_git(&main_repo, &["add", "-A"]);
        audit130_git(&main_repo, &["commit", "-q", "-m", "base"]);
        audit130_git(
            &main_repo,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                wt_ws.to_str().unwrap(),
                "HEAD",
            ],
        );
        validate_workspace_gitdir(&wt_ws).expect("clean linked worktree passes");
        let wt_gitdir_line = fs::read_to_string(wt_ws.join(".git")).unwrap();
        let wt_gitdir = PathBuf::from(
            wt_gitdir_line
                .lines()
                .next()
                .unwrap()
                .strip_prefix("gitdir:")
                .unwrap()
                .trim(),
        );
        let evil_common_in_ws = wt_ws.join("evil-common");
        fs::create_dir_all(&evil_common_in_ws).unwrap();
        let orig_commondir = fs::read_to_string(wt_gitdir.join("commondir")).unwrap();
        fs::write(
            wt_gitdir.join("commondir"),
            format!("{}\n", evil_common_in_ws.display()),
        )
        .unwrap();
        let err_common = validate_workspace_gitdir(&wt_ws)
            .expect_err("commondir pointing inside candidate workspace must be rejected");
        assert!(
            err_common.contains("inside candidate workspace"),
            "err: {err_common}"
        );
        fs::write(wt_gitdir.join("commondir"), orig_commondir).unwrap();

        // (c) `.git/worktrees` symlink rejected on a regular `.git` directory.
        let sym_repo = root.join("sym-repo");
        let outside = root.join("outside");
        fs::create_dir_all(&sym_repo).unwrap();
        fs::create_dir_all(&outside).unwrap();
        audit130_init_repo(&sym_repo);
        std::os::unix::fs::symlink(&outside, sym_repo.join(".git/worktrees")).unwrap();
        let err_wt = validate_workspace_gitdir(&sym_repo)
            .expect_err(".git/worktrees symlink must be rejected");
        assert!(err_wt.contains("is a symlink"), "err: {err_wt}");
        fs::remove_file(sym_repo.join(".git/worktrees")).unwrap();

        // Also reject `.git/info/attributes` symlink.
        fs::create_dir_all(sym_repo.join(".git/info")).unwrap();
        fs::write(outside.join("attrs"), "# comment\n").unwrap();
        std::os::unix::fs::symlink(outside.join("attrs"), sym_repo.join(".git/info/attributes"))
            .unwrap();
        let err_attr_sym = validate_workspace_gitdir(&sym_repo)
            .expect_err(".git/info/attributes symlink must be rejected");
        assert!(err_attr_sym.contains("is a symlink"), "err: {err_attr_sym}");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn audit167_p1_5_trusted_git_resolution_blocks_relative_and_in_workspace_hijack() {
        use std::os::unix::fs::PermissionsExt;

        let root = audit130_tmp("audit167-p1-5-path-hijack");
        let ws = root.join("ws");
        let bin_link_dir = root.join("bin-link");
        fs::create_dir_all(&ws).unwrap();
        fs::create_dir_all(&bin_link_dir).unwrap();

        let marker = root.join("hijack.marker");
        let planted_git = ws.join("git");
        fs::write(
            &planted_git,
            format!("#!/bin/sh\ntouch '{}'\nexit 0\n", marker.display()),
        )
        .unwrap();
        fs::set_permissions(&planted_git, fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink(&planted_git, bin_link_dir.join("git")).unwrap();

        // 1. Relative `PATH=".:/usr/bin:/bin"` must skip `.` and never pick `<ws>/git`.
        let (resolved1, sanitized1) =
            resolve_trusted_git_binary_with_path(&ws, Some(OsStr::new(".:/usr/bin:/bin")))
                .expect("resolve with relative PATH");
        assert_ne!(resolved1, planted_git);
        assert!(resolved1.is_absolute());
        assert!(
            !sanitized1.to_string_lossy().split(':').any(|p| p == "."),
            "sanitized PATH must strip relative entries: {sanitized1:?}"
        );

        // 2. Explicit workspace dir in PATH must also be rejected.
        let ws_path = format!("{}:/usr/bin:/bin", ws.display());
        let (resolved2, _) = resolve_trusted_git_binary_with_path(&ws, Some(OsStr::new(&ws_path)))
            .expect("resolve with ws in PATH");
        assert_ne!(resolved2, planted_git);

        // 3. Symlink directory pointing to `<ws>/git` must also be skipped.
        let link_path = format!("{}:/usr/bin:/bin", bin_link_dir.display());
        let (resolved3, _) =
            resolve_trusted_git_binary_with_path(&ws, Some(OsStr::new(&link_path)))
                .expect("resolve with symlink dir in PATH");
        assert_ne!(resolved3, bin_link_dir.join("git"));
        assert_ne!(resolved3, planted_git);
        assert!(!marker.exists(), "planted <ws>/git must NEVER execute");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn audit167_p2_4_reap_stale_temp_dirs_removes_dead_pid_and_preserves_live_and_symlinks() {
        let root = audit130_tmp("audit167-p2-4-reap");
        let tmp = root.join("tmp");
        let outside = root.join("outside");
        fs::create_dir_all(&tmp).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("keep.txt"), "precious").unwrap();

        let dead_index = tmp.join("spawn-gate-index-99999999-0-0");
        let dead_ignore = tmp.join("spawn-gate-ignore-99999999-1-0");
        let dead_home = tmp.join("spawn-gate-home-99999999-2-0");
        let live_index = tmp.join(format!("spawn-gate-index-{}-0-0", std::process::id()));
        let sym_entry = tmp.join("spawn-gate-index-99999999-3-0");
        let unrelated = tmp.join("unrelated-dir");
        for d in [
            &dead_index,
            &dead_ignore,
            &dead_home,
            &live_index,
            &unrelated,
        ] {
            fs::create_dir_all(d).unwrap();
            fs::write(d.join("file"), "x").unwrap();
        }
        std::os::unix::fs::symlink(&outside, &sym_entry).unwrap();

        reap_stale_temp_dirs_in(&tmp);

        assert!(!dead_index.exists(), "dead-PID index dir must be reaped");
        assert!(!dead_ignore.exists(), "dead-PID ignore dir must be reaped");
        assert!(!dead_home.exists(), "dead-PID home dir must be reaped");
        assert!(live_index.exists(), "live-PID dir must be preserved");
        assert!(unrelated.exists(), "unrelated dir must be preserved");
        assert!(
            fs::symlink_metadata(&sym_entry).is_ok(),
            "symlink entry must never be followed or removed"
        );
        assert!(
            outside.join("keep.txt").exists(),
            "symlink target must remain intact"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
