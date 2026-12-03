//! Composable policy combinators and deterministic stage verdicts.
//!
//! Every combinator is a pure function over the recorded attempt results of a
//! stage (plus an optional baseline metric map), so verdicts are fully
//! reproducible and unit-testable without a process. The six
//! [`StageVerdict`] values map onto the kernel's exit-code contract:
//!
//! * [`StageVerdict::Accepted`] — the stage passed its policy;
//! * [`StageVerdict::Flaked`] — a transient failure was retried into success;
//! * [`StageVerdict::Rejected`] — a hard policy failure (e.g. k-of-n);
//! * [`StageVerdict::MainRed`] — `red_before_green` observed the wrong color;
//! * [`StageVerdict::MetricRegression`] — a metric guard violated its bound;
//! * [`StageVerdict::CannotJudge`] — evidence was missing/ambiguous (host fault
//!   class, CLI exit 6).
//!
//! `quorum` is cross-stage and is evaluated by the DAG scheduler after the
//! referenced stages settle (see [`crate::framework::dag`]).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use serde::Serialize;

use super::ir::PolicyCombinatorIr;
use super::plugin::StageExecResult;

/// Deterministic verdict for one stage after its policy list is evaluated.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StageVerdict {
    /// All applicable policies passed on the observed evidence.
    #[default]
    Accepted,
    /// An early attempt failed but a later retry succeeded (flake recovered).
    Flaked,
    /// A hard combinator rejected the stage (k-of-n, exhausted retries, …).
    Rejected,
    /// `red_before_green` semantics were violated (baseline was green or the
    /// green run failed).
    MainRed,
    /// A metric guard observed a value outside its bound.
    MetricRegression,
    /// The kernel could not judge the stage (missing/ambiguous evidence or
    /// executor/host failure).
    CannotJudge,
}

impl StageVerdict {
    /// Stable wire/code string used in summaries and logs.
    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Flaked => "flaked",
            Self::Rejected => "rejected",
            Self::MainRed => "main_red",
            Self::MetricRegression => "metric_regression",
            Self::CannotJudge => "cannot_judge",
        }
    }

    /// Whether the verdict allows the pipeline to continue past the stage.
    #[must_use]
    pub fn is_passing(self) -> bool {
        matches!(self, Self::Accepted | Self::Flaked)
    }

    /// Severity rank used when combining several combinator verdicts.
    /// Higher is more severe; the ordering MUST match the precedence in
    /// [`combine_verdicts`]: metric regression outranks main-red, which
    /// outranks a plain rejection, which outranks cannot-judge (a host
    /// fault is classified before combinators but a hard failure already
    /// observed on evidence stays the stage verdict), then flaked, then
    /// accepted.
    #[must_use]
    pub fn severity(self) -> u8 {
        match self {
            Self::Accepted => 0,
            Self::Flaked => 1,
            Self::CannotJudge => 2,
            Self::Rejected => 3,
            Self::MainRed => 4,
            Self::MetricRegression => 5,
        }
    }
}

/// Whether an attempt is a host/execution fault that must be classified as
/// [`StageVerdict::CannotJudge`] before any attempt-driving combinator
/// interprets its exit color: a timeout kill, the kernel's cannot-judge
/// exit code `6`, or an executor-detected wrapper/drain integrity fault
/// (`StageExecResult::host_fault`, e.g. a bwrap startup diagnostic or a
/// pipe-drain stall with surviving descendants).
#[must_use]
pub fn attempt_is_host_fault(attempt: &StageExecResult) -> bool {
    attempt.timed_out || attempt.exit_code == 6 || attempt.host_fault
}

/// Human-readable description of the first host fault in an attempt list.
#[must_use]
pub fn first_host_fault(attempts: &[StageExecResult]) -> Option<String> {
    attempts.iter().enumerate().find_map(|(idx, attempt)| {
        if attempt.host_fault && !attempt.timed_out && attempt.exit_code != 6 {
            Some(format!(
                "attempt {} host/wrapper or drain fault (exit_code={})",
                idx + 1,
                attempt.exit_code
            ))
        } else if attempt.timed_out {
            Some(format!(
                "attempt {} timed out after {}ms (exit_code={})",
                idx + 1,
                attempt.duration_ms,
                attempt.exit_code
            ))
        } else if attempt.exit_code == 6 {
            Some(format!(
                "attempt {} exited with cannot-judge code 6",
                idx + 1
            ))
        } else {
            None
        }
    })
}

/// One human/audit-readable policy evaluation line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PolicyReason {
    /// Combinator kind (`pass_k_of_n`, `metric_guard`, …) or `exit_code`.
    pub combinator: String,
    /// Verdict contributed by this combinator.
    pub verdict: StageVerdict,
    /// Deterministic explanation including observed values.
    pub message: String,
}

/// A metric observation extracted from stage output.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MetricObservation {
    /// Metric name.
    pub metric: String,
    /// Parsed finite value.
    pub value: f64,
    /// Where it was found (`metric_line` or `json`).
    pub source: String,
}

/// The complete policy decision for one stage.
#[derive(Debug, Clone, PartialEq, Serialize, Default)]
pub struct PolicyDecision {
    /// Combined stage verdict.
    pub verdict: StageVerdict,
    /// Per-combinator reasons in policy order.
    pub reasons: Vec<PolicyReason>,
    /// Metrics extracted while evaluating guards.
    pub metrics: Vec<MetricObservation>,
}

/// The attempt-loop shape derived from a stage's policy list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptPlan {
    /// Run the action exactly once (no driving combinator).
    Single,
    /// Run exactly `n` attempts and count successes (`pass_k_of_n`).
    PassKOfN(u64),
    /// Run exactly two attempts with red-then-green expectations.
    RedBeforeGreen,
    /// Run at most `1 + max_retries` attempts, stopping at first success.
    RetryOnFlake(u64),
}

impl AttemptPlan {
    /// Maximum number of process attempts the plan may launch.
    #[must_use]
    pub fn max_attempts(self) -> u64 {
        match self {
            Self::Single => 1,
            Self::PassKOfN(n) => n,
            Self::RedBeforeGreen => 2,
            Self::RetryOnFlake(max_retries) => 1 + max_retries,
        }
    }

    /// Whether the loop may stop early once a successful attempt is observed.
    #[must_use]
    pub fn stop_on_success(self) -> bool {
        matches!(self, Self::Single | Self::RetryOnFlake(_))
    }
}

/// Derive the deterministic attempt plan from a stage's policy list.
///
/// IR validation guarantees at most one driving combinator per list.
#[must_use]
pub fn attempt_plan(policies: &[PolicyCombinatorIr]) -> AttemptPlan {
    for combinator in policies {
        match combinator {
            PolicyCombinatorIr::PassKOfN { n, .. } => return AttemptPlan::PassKOfN(*n),
            PolicyCombinatorIr::RedBeforeGreen => return AttemptPlan::RedBeforeGreen,
            PolicyCombinatorIr::RetryOnFlake { max_retries } => {
                return AttemptPlan::RetryOnFlake(*max_retries);
            }
            PolicyCombinatorIr::MetricGuard { .. } | PolicyCombinatorIr::Quorum { .. } => {}
        }
    }
    AttemptPlan::Single
}

/// A recorded attempt is successful iff the process exited zero and did not
/// hit the timeout.
#[must_use]
pub fn attempt_succeeded(attempt: &StageExecResult) -> bool {
    !attempt.timed_out && attempt.exit_code == 0
}

/// Extract a named metric from combined stage stdout.
///
/// Supports three evidence shapes:
/// 1. `METRIC <name> <value>` (bare numeric value);
/// 2. `METRIC <name> <key>=<value>` where `key` equals the requested metric
///    (or the line carries a single key/value pair for the named metric);
/// 3. JSON objects containing `"metric":"<name>","value":<number>`, a direct
///    `"<name>": <number>` field, or a `"metrics": {"<name>": <number>}` map.
///
/// Returns [`MetricExtract::Found`] when exactly one consistent value is
/// observed, [`MetricExtract::Missing`] when no evidence exists, and
/// [`MetricExtract::Ambiguous`] when conflicting values are present.
#[derive(Debug, Clone, PartialEq)]
pub enum MetricExtract {
    /// Exactly one consistent value found.
    Found(MetricObservation),
    /// No metric evidence in the output.
    Missing,
    /// Multiple conflicting values found.
    Ambiguous(Vec<f64>),
}

/// Parse a finite non-NaN f64 from a token.
fn parse_finite_number(token: &str) -> Option<f64> {
    let value: f64 = token.parse().ok()?;
    value.is_finite().then_some(value)
}

/// Look up `metric` inside a parsed JSON value using the supported shapes.
fn json_metric_value(value: &serde_json::Value, metric: &str) -> Option<(f64, String)> {
    let obj = value.as_object()?;
    // Shape: {"metric": "p99_ms", "value": 12.5}
    if obj.get("metric").and_then(serde_json::Value::as_str) == Some(metric)
        && let Some(num) = obj.get("value").and_then(serde_json::Value::as_f64)
        && num.is_finite()
    {
        return Some((num, "json".to_string()));
    }
    // Shape: {"p99_ms": 12.5}
    if let Some(num) = obj.get(metric).and_then(serde_json::Value::as_f64)
        && num.is_finite()
    {
        return Some((num, "json".to_string()));
    }
    // Shape: {"metrics": {"p99_ms": 12.5}}
    if let Some(metrics) = obj.get("metrics").and_then(serde_json::Value::as_object)
        && let Some(num) = metrics.get(metric).and_then(serde_json::Value::as_f64)
        && num.is_finite()
    {
        return Some((num, "json".to_string()));
    }
    None
}

/// Extract all candidate values for `metric` from stdout.
#[must_use]
pub fn extract_metric(metric: &str, stdout: &str) -> MetricExtract {
    let mut candidates: Vec<(f64, String)> = Vec::new();

    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // JSON evidence (only lines that look like objects).
        if trimmed.starts_with('{')
            && trimmed.ends_with('}')
            && let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed)
            && let Some(found) = json_metric_value(&value, metric)
        {
            candidates.push(found);
        }
        // METRIC line grammar.
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.len() >= 3 && tokens[0] == "METRIC" && tokens[1] == metric {
            // Bare form: `METRIC <name> <value>` (the third token is a number
            // rather than a `key=value` pair).
            if !tokens[2].contains('=')
                && let Some(num) = parse_finite_number(tokens[2])
            {
                candidates.push((num, "metric_line".to_string()));
            }
            // Key=value pairs: `METRIC <name> <key>=<value> ...`.
            let mut kv_values: Vec<(String, f64)> = Vec::new();
            for token in &tokens[2..] {
                if let Some((key, raw)) = token.split_once('=')
                    && let Some(num) = parse_finite_number(raw)
                {
                    kv_values.push((key.to_string(), num));
                }
            }
            for (key, num) in &kv_values {
                if key == metric {
                    candidates.push((*num, "metric_line".to_string()));
                }
            }
            // Lenient single-pair form: `METRIC p99_ms ms=42.0` carries the
            // named metric's value under a unit-ish key.
            if kv_values.len() == 1 && !kv_values.iter().any(|(key, _)| key == metric) {
                candidates.push((kv_values[0].1, "metric_line".to_string()));
            }
        }
    }

    if candidates.is_empty() {
        return MetricExtract::Missing;
    }
    // Deduplicate by exact bit pattern so repeated identical observations are
    // consistent; differing values are ambiguous.
    let mut distinct: Vec<f64> = Vec::new();
    for (value, _) in &candidates {
        if !distinct
            .iter()
            .any(|existing| existing.to_bits() == value.to_bits())
        {
            distinct.push(*value);
        }
    }
    if distinct.len() > 1 {
        return MetricExtract::Ambiguous(distinct);
    }
    let (value, source) = candidates
        .into_iter()
        .find(|(v, _)| v.to_bits() == distinct[0].to_bits())
        .expect("at least one candidate");
    MetricExtract::Found(MetricObservation {
        metric: metric.to_string(),
        value,
        source,
    })
}

/// Load optional baseline metrics from a JSON object (`{"name": number}` or
/// `{"metrics": {...}}`) or simple `NAME=VALUE` / `NAME VALUE` lines.
///
/// # Errors
///
/// Returns a human-readable error when the file cannot be read or contains
/// non-finite/non-numeric baseline values.
pub fn load_baseline_metrics(path: Option<&Path>) -> Result<BTreeMap<String, f64>, String> {
    let Some(path) = path else {
        return Ok(BTreeMap::new());
    };
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("read baseline metrics {}: {err}", path.display()))?;
    let mut baselines = BTreeMap::new();

    let trimmed = text.trim();
    if trimmed.starts_with('{') {
        let value: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|err| format!("invalid baseline metrics JSON: {err}"))?;
        let object = if let Some(metrics) = value.get("metrics") {
            metrics
        } else {
            &value
        };
        let Some(map) = object.as_object() else {
            return Err("baseline metrics JSON must be an object".to_string());
        };
        for (key, val) in map {
            let Some(num) = val.as_f64() else {
                return Err(format!("baseline `{key}` must be a number"));
            };
            if !num.is_finite() {
                return Err(format!("baseline `{key}` must be finite"));
            }
            baselines.insert(key.clone(), num);
        }
    } else {
        for (line_no, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (name, raw) = if let Some((name, raw)) = line.split_once('=') {
                (name.trim(), raw.trim())
            } else {
                let mut parts = line.split_whitespace();
                let name = parts.next().unwrap_or("");
                let raw = parts.next().unwrap_or("");
                (name, raw)
            };
            let Some(num) = parse_finite_number(raw) else {
                return Err(format!(
                    "baseline line {} has invalid numeric value for `{name}`: `{raw}`",
                    line_no + 1
                ));
            };
            if name.is_empty() {
                return Err(format!(
                    "baseline line {} has an empty metric name",
                    line_no + 1
                ));
            }
            baselines.insert(name.to_string(), num);
        }
    }
    Ok(baselines)
}

/// Pick the attempt that best represents a stage's evidence: the last
/// successful attempt, falling back to the final attempt.
fn representative_attempt(attempts: &[StageExecResult]) -> Option<&StageExecResult> {
    if let Some(ok) = attempts.iter().rev().find(|a| attempt_succeeded(a)) {
        return Some(ok);
    }
    attempts.last()
}

/// Evaluate a single `metric_guard` combinator.
#[allow(clippy::too_many_lines)] // one arm per operator plus overflow/truncation fail-closed paths
fn evaluate_metric_guard(
    metric: &str,
    op: super::ir::MetricOp,
    threshold_value: f64,
    attempts: &[StageExecResult],
    baseline: &BTreeMap<String, f64>,
) -> (StageVerdict, PolicyReason, Option<MetricObservation>) {
    let Some(representative) = representative_attempt(attempts) else {
        return (
            StageVerdict::CannotJudge,
            PolicyReason {
                combinator: "metric_guard".to_string(),
                verdict: StageVerdict::CannotJudge,
                message: format!("metric `{metric}` has no recorded attempts"),
            },
            None,
        );
    };
    // Truncated evidence (output cap or bounded-drain timeout) is incomplete:
    // a metric guard must never accept on a partial stream.
    if representative.truncated {
        return (
            StageVerdict::CannotJudge,
            PolicyReason {
                combinator: "metric_guard".to_string(),
                verdict: StageVerdict::CannotJudge,
                message: format!(
                    "metric `{metric}` evidence was truncated (output cap or drain timeout); \
                     refusing to judge a metric guard on incomplete output"
                ),
            },
            None,
        );
    }
    let stdout = &representative.stdout;
    let observation = match extract_metric(metric, stdout) {
        MetricExtract::Found(obs) => obs,
        MetricExtract::Missing => {
            return (
                StageVerdict::CannotJudge,
                PolicyReason {
                    combinator: "metric_guard".to_string(),
                    verdict: StageVerdict::CannotJudge,
                    message: format!("metric `{metric}` was not found in stage output"),
                },
                None,
            );
        }
        MetricExtract::Ambiguous(values) => {
            return (
                StageVerdict::CannotJudge,
                PolicyReason {
                    combinator: "metric_guard".to_string(),
                    verdict: StageVerdict::CannotJudge,
                    message: format!("metric `{metric}` has conflicting observations: {values:?}"),
                },
                None,
            );
        }
    };

    let threshold = match op {
        super::ir::MetricOp::Le | super::ir::MetricOp::Ge => threshold_value,
        super::ir::MetricOp::LeBaselineRatio | super::ir::MetricOp::GeBaselineRatio => {
            match baseline.get(metric) {
                Some(base) if base.is_finite() && *base != 0.0 => {
                    let bound = threshold_value * base;
                    // Multiplication of two finite operands can still overflow
                    // to infinity (or produce NaN); fail closed as cannot-judge
                    // instead of comparing against an infinite bound.
                    if !bound.is_finite() {
                        return (
                            StageVerdict::CannotJudge,
                            PolicyReason {
                                combinator: "metric_guard".to_string(),
                                verdict: StageVerdict::CannotJudge,
                                message: format!(
                                    "metric_guard `{}` bound overflow: {} * baseline {} is not \
                                     finite",
                                    op.as_wire(),
                                    threshold_value,
                                    base
                                ),
                            },
                            Some(observation),
                        );
                    }
                    bound
                }
                Some(_) => {
                    return (
                        StageVerdict::CannotJudge,
                        PolicyReason {
                            combinator: "metric_guard".to_string(),
                            verdict: StageVerdict::CannotJudge,
                            message: format!("baseline metric `{metric}` is zero or non-finite"),
                        },
                        Some(observation),
                    );
                }
                None => {
                    return (
                        StageVerdict::CannotJudge,
                        PolicyReason {
                            combinator: "metric_guard".to_string(),
                            verdict: StageVerdict::CannotJudge,
                            message: format!(
                                "metric_guard `{}` requires baseline metric `{metric}` but none \
                                 was provided",
                                op.as_wire()
                            ),
                        },
                        Some(observation),
                    );
                }
            }
        }
    };

    let passed = match op {
        super::ir::MetricOp::Le | super::ir::MetricOp::LeBaselineRatio => {
            observation.value <= threshold
        }
        super::ir::MetricOp::Ge | super::ir::MetricOp::GeBaselineRatio => {
            observation.value >= threshold
        }
    };

    if passed {
        (
            StageVerdict::Accepted,
            PolicyReason {
                combinator: "metric_guard".to_string(),
                verdict: StageVerdict::Accepted,
                message: format!(
                    "metric `{metric}`={} satisfies {} threshold {threshold}",
                    observation.value,
                    op.as_wire()
                ),
            },
            Some(observation),
        )
    } else {
        (
            StageVerdict::MetricRegression,
            PolicyReason {
                combinator: "metric_guard".to_string(),
                verdict: StageVerdict::MetricRegression,
                message: format!(
                    "metric `{metric}`={} violates {} bound {threshold}",
                    observation.value,
                    op.as_wire()
                ),
            },
            Some(observation),
        )
    }
}

/// Combine per-combinator verdicts into the stage verdict using the explicit
/// failure-class precedence described in [`StageVerdict::severity`].
#[must_use]
pub fn combine_verdicts(verdicts: &[StageVerdict]) -> StageVerdict {
    if verdicts
        .iter()
        .any(|v| matches!(v, StageVerdict::MetricRegression))
    {
        return StageVerdict::MetricRegression;
    }
    if verdicts.iter().any(|v| matches!(v, StageVerdict::MainRed)) {
        return StageVerdict::MainRed;
    }
    if verdicts.iter().any(|v| matches!(v, StageVerdict::Rejected)) {
        return StageVerdict::Rejected;
    }
    if verdicts.contains(&StageVerdict::CannotJudge) {
        return StageVerdict::CannotJudge;
    }
    if verdicts.contains(&StageVerdict::Flaked) {
        return StageVerdict::Flaked;
    }
    StageVerdict::Accepted
}

/// Evaluate all policy combinators for one stage against its recorded
/// attempts.
///
/// The attempt-driving combinator owns the attempt budget; metric guards are
/// evaluated over the captured output. `quorum` combinators are evaluated
/// inline by the DAG scheduler at the moment the quorum stage executes (its
/// member records are already settled in earlier waves) and merged into the
/// returned decision by the caller.
#[must_use]
#[allow(clippy::too_many_lines)] // one ordered arm per combinator keeps the verdict table explicit
#[allow(clippy::cast_possible_truncation)] // k/n are validated vote bounds on the 64-bit host
pub fn evaluate_stage_policies(
    policies: &[PolicyCombinatorIr],
    attempts: &[StageExecResult],
    baseline: &BTreeMap<String, f64>,
) -> PolicyDecision {
    let mut reasons: Vec<PolicyReason> = Vec::new();
    let mut metrics: Vec<MetricObservation> = Vec::new();
    let mut verdicts: Vec<StageVerdict> = Vec::new();

    let driver = policies.iter().find(|p| p.drives_attempts());
    match driver {
        Some(PolicyCombinatorIr::PassKOfN { k, n }) => {
            let total = *n as usize;
            let mut passed = 0u64;
            let mut codes = Vec::with_capacity(attempts.len());
            for attempt in attempts.iter().take(total) {
                if attempt_succeeded(attempt) {
                    passed += 1;
                    codes.push("0".to_string());
                } else if attempt.timed_out {
                    codes.push("timeout".to_string());
                } else {
                    codes.push(attempt.exit_code.to_string());
                }
            }
            let tally = format!(
                "passed {passed}/{n} attempts (require k={k}); exit codes [{}]",
                codes.join(", ")
            );
            // Host faults are classified BEFORE vote counting: a timeout or
            // exit-6 attempt is a kernel/host fault, never an ordinary vote.
            if let Some(fault) = first_host_fault(attempts) {
                let verdict = StageVerdict::CannotJudge;
                reasons.push(PolicyReason {
                    combinator: "pass_k_of_n".to_string(),
                    verdict,
                    message: format!("host fault before k-of-n classification: {fault}; {tally}"),
                });
                verdicts.push(verdict);
            } else {
                let verdict = if passed >= *k {
                    StageVerdict::Accepted
                } else {
                    StageVerdict::Rejected
                };
                reasons.push(PolicyReason {
                    combinator: "pass_k_of_n".to_string(),
                    verdict,
                    message: tally,
                });
                verdicts.push(verdict);
            }
        }
        Some(PolicyCombinatorIr::RedBeforeGreen) => {
            let first = attempts.first();
            let second = attempts.get(1);
            let fault = first_host_fault(attempts);
            let verdict = match (first, second) {
                (Some(a), Some(b)) => {
                    // A host fault on either color attempt must never satisfy
                    // the red/green contract: `red_seen` requires a real gate
                    // or test failure verdict.
                    if attempt_is_host_fault(a) || attempt_is_host_fault(b) {
                        StageVerdict::CannotJudge
                    } else {
                        let first_red = !attempt_succeeded(a);
                        let second_green = attempt_succeeded(b);
                        if !first_red {
                            StageVerdict::MainRed
                        } else if !second_green {
                            StageVerdict::Rejected
                        } else {
                            StageVerdict::Accepted
                        }
                    }
                }
                _ => StageVerdict::CannotJudge,
            };
            let mut detail = match (first, second) {
                (Some(a), Some(b)) => format!(
                    "attempt1 exit={} timed_out={}; attempt2 exit={} timed_out={}",
                    a.exit_code, a.timed_out, b.exit_code, b.timed_out
                ),
                _ => "red_before_green requires two recorded attempts".to_string(),
            };
            if let Some(fault) = &fault {
                let _ = write!(detail, "; host fault: {fault}");
            }
            reasons.push(PolicyReason {
                combinator: "red_before_green".to_string(),
                verdict,
                message: detail,
            });
            verdicts.push(verdict);
        }
        Some(PolicyCombinatorIr::RetryOnFlake { max_retries }) => {
            // Host faults precede retry semantics: a timeout/exit-6 is not a
            // flaky gate failure that a retry may paper over into success.
            if let Some(fault) = first_host_fault(attempts) {
                let verdict = StageVerdict::CannotJudge;
                reasons.push(PolicyReason {
                    combinator: "retry_on_flake".to_string(),
                    verdict,
                    message: format!(
                        "host fault before retry classification (max_retries={max_retries}): {fault}"
                    ),
                });
                verdicts.push(verdict);
            } else {
                let first_ok = attempts.first().is_some_and(attempt_succeeded);
                if first_ok {
                    reasons.push(PolicyReason {
                        combinator: "retry_on_flake".to_string(),
                        verdict: StageVerdict::Accepted,
                        message: "first attempt succeeded; no retry needed".to_string(),
                    });
                    verdicts.push(StageVerdict::Accepted);
                } else {
                    let recovered_at = attempts
                        .iter()
                        .enumerate()
                        .skip(1)
                        .find(|(_, a)| attempt_succeeded(a))
                        .map(|(idx, _)| idx + 1);
                    if let Some(attempt_no) = recovered_at {
                        reasons.push(PolicyReason {
                            combinator: "retry_on_flake".to_string(),
                            verdict: StageVerdict::Flaked,
                            message: format!(
                                "first attempt failed; recovered on attempt {attempt_no} \
                                 (max_retries={max_retries})"
                            ),
                        });
                        verdicts.push(StageVerdict::Flaked);
                    } else {
                        let codes: Vec<String> = attempts
                            .iter()
                            .map(|a| {
                                if a.timed_out {
                                    "timeout".to_string()
                                } else {
                                    a.exit_code.to_string()
                                }
                            })
                            .collect();
                        reasons.push(PolicyReason {
                            combinator: "retry_on_flake".to_string(),
                            verdict: StageVerdict::Rejected,
                            message: format!(
                                "all {} attempts failed after max_retries={max_retries}; \
                                 exit codes [{}]",
                                attempts.len(),
                                codes.join(", ")
                            ),
                        });
                        verdicts.push(StageVerdict::Rejected);
                    }
                }
            }
        }
        Some(PolicyCombinatorIr::MetricGuard { .. } | PolicyCombinatorIr::Quorum { .. }) => {
            // `drives_attempts()` is false for these; unreachable as `driver`.
            let verdict = match attempts.first() {
                Some(a) if attempt_succeeded(a) => StageVerdict::Accepted,
                Some(a) if attempt_is_host_fault(a) => StageVerdict::CannotJudge,
                Some(_) => StageVerdict::Rejected,
                None => StageVerdict::CannotJudge,
            };
            verdicts.push(verdict);
        }
        None => {
            let verdict = match attempts.first() {
                Some(a) if attempt_succeeded(a) => StageVerdict::Accepted,
                // Timeout AND the cannot-judge exit code 6 both classify as
                // CannotJudge (CLI exit 6), never as a plain Rejected (exit 1).
                Some(a) if attempt_is_host_fault(a) => StageVerdict::CannotJudge,
                Some(_) => StageVerdict::Rejected,
                None => StageVerdict::CannotJudge,
            };
            let message = match attempts.first() {
                Some(a) if attempt_succeeded(a) => {
                    format!("single attempt exited 0 in {}ms", a.duration_ms)
                }
                Some(a) if a.timed_out => {
                    format!("single attempt timed out after {}ms", a.duration_ms)
                }
                Some(a) if a.exit_code == 6 => {
                    "single attempt exited with cannot-judge code 6".to_string()
                }
                Some(a) => format!("single attempt exited with code {}", a.exit_code),
                None => "no attempts were recorded".to_string(),
            };
            reasons.push(PolicyReason {
                combinator: "exit_code".to_string(),
                verdict,
                message,
            });
            verdicts.push(verdict);
        }
    }

    for combinator in policies {
        if let PolicyCombinatorIr::MetricGuard { metric, op, value } = combinator {
            let (verdict, reason, observation) =
                evaluate_metric_guard(metric, *op, *value, attempts, baseline);
            reasons.push(reason);
            verdicts.push(verdict);
            if let Some(obs) = observation {
                metrics.push(obs);
            }
        }
    }

    let mut decision = PolicyDecision {
        verdict: combine_verdicts(&verdicts),
        reasons,
        metrics,
    };

    // Final fail-closed gate: a host fault in any recorded attempt can never
    // be absorbed into any other stage verdict — not Accepted/Flaked by a
    // recovering driver, not Rejected/MainRed/MetricRegression by a
    // combinator that interpreted the fault's exit color. Host faults are
    // classified BEFORE the whole policy chain (the DAG short-circuits too);
    // this keeps the pure policy evaluator airtight for library callers.
    if let Some(fault) = first_host_fault(attempts)
        && decision.verdict != StageVerdict::CannotJudge
    {
        let previous = decision.verdict.code();
        decision.verdict = StageVerdict::CannotJudge;
        decision.reasons.push(PolicyReason {
            combinator: "host_fault".to_string(),
            verdict: StageVerdict::CannotJudge,
            message: format!(
                "stage evidence contains a host fault; overriding prior combinator verdict \
                 `{previous}` with cannot_judge: {fault}"
            ),
        });
    }

    decision
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::ir::MetricOp;

    fn result(code: i32, stdout: &str) -> StageExecResult {
        StageExecResult {
            exit_code: code,
            stdout: stdout.to_string(),
            stderr: String::new(),
            duration_ms: 1,
            timed_out: false,
            truncated: false,
            host_fault: false,
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "float mismatch: expected {expected}, got {actual}"
        );
    }

    #[test]
    fn pass_k_of_n_counts() {
        let policies = vec![PolicyCombinatorIr::PassKOfN { k: 3, n: 3 }];
        let ok = vec![result(0, ""), result(0, ""), result(0, "")];
        assert_eq!(
            evaluate_stage_policies(&policies, &ok, &BTreeMap::new()).verdict,
            StageVerdict::Accepted
        );
        let two_ok = vec![result(0, ""), result(1, ""), result(0, "")];
        assert_eq!(
            evaluate_stage_policies(&policies, &two_ok, &BTreeMap::new()).verdict,
            StageVerdict::Rejected
        );
        let plan = attempt_plan(&policies);
        assert_eq!(plan.max_attempts(), 3);
    }

    #[test]
    fn red_before_green_colors() {
        let policies = vec![PolicyCombinatorIr::RedBeforeGreen];
        let right = vec![result(1, "red"), result(0, "green")];
        assert_eq!(
            evaluate_stage_policies(&policies, &right, &BTreeMap::new()).verdict,
            StageVerdict::Accepted
        );
        let first_green = vec![result(0, ""), result(0, "")];
        assert_eq!(
            evaluate_stage_policies(&policies, &first_green, &BTreeMap::new()).verdict,
            StageVerdict::MainRed
        );
        let green_missing = vec![result(1, ""), result(1, "")];
        assert_eq!(
            evaluate_stage_policies(&policies, &green_missing, &BTreeMap::new()).verdict,
            StageVerdict::Rejected
        );
    }

    #[test]
    fn retry_flake_recovers_or_rejects() {
        let policies = vec![PolicyCombinatorIr::RetryOnFlake { max_retries: 2 }];
        let recovered = vec![result(1, "boom"), result(0, "ok")];
        let decision = evaluate_stage_policies(&policies, &recovered, &BTreeMap::new());
        assert_eq!(decision.verdict, StageVerdict::Flaked);
        let exhausted = vec![result(1, ""), result(2, ""), result(3, "")];
        assert_eq!(
            evaluate_stage_policies(&policies, &exhausted, &BTreeMap::new()).verdict,
            StageVerdict::Rejected
        );
        let first_ok = vec![result(0, "")];
        assert_eq!(
            evaluate_stage_policies(&policies, &first_ok, &BTreeMap::new()).verdict,
            StageVerdict::Accepted
        );
    }

    #[test]
    fn metric_parsing_shapes_and_guards() {
        let out = "noise\nMETRIC p99_ms 12.5\n";
        match extract_metric("p99_ms", out) {
            MetricExtract::Found(obs) => assert_close(obs.value, 12.5),
            other => panic!("expected found, got {other:?}"),
        }
        let kv = "METRIC p99_ms ms=42.0\n";
        match extract_metric("p99_ms", kv) {
            MetricExtract::Found(obs) => assert_close(obs.value, 42.0),
            other => panic!("expected kv found, got {other:?}"),
        }
        let json = r#"{"metric":"p99_ms","value":7.5}"#;
        match extract_metric("p99_ms", json) {
            MetricExtract::Found(obs) => assert_close(obs.value, 7.5),
            other => panic!("expected json found, got {other:?}"),
        }
        assert_eq!(
            extract_metric("nope", "METRIC p99_ms 1\n"),
            MetricExtract::Missing
        );
        assert!(matches!(
            extract_metric("p99_ms", "METRIC p99_ms 1\nMETRIC p99_ms 2\n"),
            MetricExtract::Ambiguous(_)
        ));

        let guard = vec![PolicyCombinatorIr::MetricGuard {
            metric: "p99_ms".to_string(),
            op: MetricOp::Le,
            value: 10.0,
        }];
        let pass = vec![result(0, "METRIC p99_ms 9.0\n")];
        assert_eq!(
            evaluate_stage_policies(&guard, &pass, &BTreeMap::new()).verdict,
            StageVerdict::Accepted
        );
        let regress = vec![result(0, "METRIC p99_ms 11.0\n")];
        assert_eq!(
            evaluate_stage_policies(&guard, &regress, &BTreeMap::new()).verdict,
            StageVerdict::MetricRegression
        );
        let missing = vec![result(0, "no metrics\n")];
        assert_eq!(
            evaluate_stage_policies(&guard, &missing, &BTreeMap::new()).verdict,
            StageVerdict::CannotJudge
        );

        let ratio = vec![PolicyCombinatorIr::MetricGuard {
            metric: "p99_ms".to_string(),
            op: MetricOp::LeBaselineRatio,
            value: 1.05,
        }];
        let mut baseline = BTreeMap::new();
        baseline.insert("p99_ms".to_string(), 100.0);
        let within = vec![result(0, "METRIC p99_ms 104\n")];
        assert_eq!(
            evaluate_stage_policies(&ratio, &within, &baseline).verdict,
            StageVerdict::Accepted
        );
        let over = vec![result(0, "METRIC p99_ms 106\n")];
        assert_eq!(
            evaluate_stage_policies(&ratio, &over, &baseline).verdict,
            StageVerdict::MetricRegression
        );
        let no_baseline = vec![result(0, "METRIC p99_ms 100\n")];
        assert_eq!(
            evaluate_stage_policies(&ratio, &no_baseline, &BTreeMap::new()).verdict,
            StageVerdict::CannotJudge
        );
    }

    #[test]
    fn baseline_file_parses_json_and_lines() {
        let dir = std::env::temp_dir().join(format!(
            "w4-policy-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let json_path = dir.join("b.json");
        std::fs::write(&json_path, r#"{"metrics": {"p99_ms": 120.5}}"#).unwrap();
        let loaded = load_baseline_metrics(Some(&json_path)).unwrap();
        assert_close(loaded["p99_ms"], 120.5);
        let line_path = dir.join("b.txt");
        std::fs::write(&line_path, "p99_ms=100\n# comment\nqps 50\n").unwrap();
        let loaded = load_baseline_metrics(Some(&line_path)).unwrap();
        assert_close(loaded["p99_ms"], 100.0);
        assert_close(loaded["qps"], 50.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn severity_order_matches_combine_precedence() {
        // Rank order must be strictly increasing along the combine precedence.
        let order = [
            StageVerdict::Accepted,
            StageVerdict::Flaked,
            StageVerdict::CannotJudge,
            StageVerdict::Rejected,
            StageVerdict::MainRed,
            StageVerdict::MetricRegression,
        ];
        for window in order.windows(2) {
            assert!(
                window[0].severity() < window[1].severity(),
                "{:?} should rank below {:?}",
                window[0],
                window[1]
            );
        }
        assert_eq!(
            combine_verdicts(&[StageVerdict::CannotJudge, StageVerdict::Rejected]),
            StageVerdict::Rejected
        );
        assert_eq!(
            combine_verdicts(&[StageVerdict::Rejected, StageVerdict::MainRed]),
            StageVerdict::MainRed
        );
        assert_eq!(
            combine_verdicts(&[StageVerdict::MainRed, StageVerdict::MetricRegression]),
            StageVerdict::MetricRegression
        );
        assert_eq!(
            combine_verdicts(&[StageVerdict::Flaked, StageVerdict::CannotJudge]),
            StageVerdict::CannotJudge
        );
    }

    #[test]
    fn exit_code_six_and_timeout_are_host_faults() {
        assert!(attempt_is_host_fault(&result(6, "")));
        let mut timed = result(137, "");
        timed.timed_out = true;
        assert!(attempt_is_host_fault(&timed));
        assert!(!attempt_is_host_fault(&result(1, "")));
        assert!(!attempt_is_host_fault(&result(0, "")));
    }

    #[test]
    fn no_driver_exit_six_is_cannot_judge_not_rejected() {
        let decision = evaluate_stage_policies(&[], &[result(6, "judge fault")], &BTreeMap::new());
        assert_eq!(decision.verdict, StageVerdict::CannotJudge);
        assert!(decision.reasons[0].message.contains("code 6"));
    }

    #[test]
    fn red_before_green_host_fault_never_counts_as_red() {
        let policies = vec![PolicyCombinatorIr::RedBeforeGreen];
        // Attempt 1 times out (host fault), attempt 2 is green: the timeout
        // must NOT satisfy the required red -> CannotJudge.
        let mut first_timeout = result(137, "");
        first_timeout.timed_out = true;
        let decision = evaluate_stage_policies(
            &policies,
            &[first_timeout, result(0, "green")],
            &BTreeMap::new(),
        );
        assert_eq!(decision.verdict, StageVerdict::CannotJudge);
        assert!(decision.reasons[0].message.contains("host fault"));

        // Genuine red on attempt 1 but exit-6 host fault on attempt 2.
        let decision2 = evaluate_stage_policies(
            &policies,
            &[result(1, "red"), result(6, "")],
            &BTreeMap::new(),
        );
        assert_eq!(decision2.verdict, StageVerdict::CannotJudge);
    }

    #[test]
    fn pass_k_of_n_host_fault_forces_cannot_judge() {
        let policies = vec![PolicyCombinatorIr::PassKOfN { k: 2, n: 3 }];
        let mut fault = result(137, "");
        fault.timed_out = true;
        // Two successful votes plus one timeout: host fault dominates.
        let attempts = vec![result(0, ""), fault, result(0, "")];
        let decision = evaluate_stage_policies(&policies, &attempts, &BTreeMap::new());
        assert_eq!(decision.verdict, StageVerdict::CannotJudge);
    }

    #[test]
    fn retry_host_fault_is_cannot_judge_even_if_later_attempt_passes() {
        let policies = vec![PolicyCombinatorIr::RetryOnFlake { max_retries: 2 }];
        let mut fault = result(137, "");
        fault.timed_out = true;
        let decision = evaluate_stage_policies(
            &policies,
            &[fault, result(0, "recovered")],
            &BTreeMap::new(),
        );
        assert_eq!(decision.verdict, StageVerdict::CannotJudge);
    }

    #[test]
    fn metric_ratio_overflow_and_truncation_fail_closed() {
        let guard = vec![PolicyCombinatorIr::MetricGuard {
            metric: "m".to_string(),
            op: MetricOp::LeBaselineRatio,
            value: 1e308,
        }];
        let mut baseline = BTreeMap::new();
        baseline.insert("m".to_string(), 1e308);
        let decision = evaluate_stage_policies(&guard, &[result(0, "METRIC m 1\n")], &baseline);
        assert_eq!(decision.verdict, StageVerdict::CannotJudge);
        assert!(
            decision
                .reasons
                .iter()
                .any(|r| r.message.contains("overflow"))
        );

        let truncated = StageExecResult {
            exit_code: 0,
            stdout: "METRIC m 1\n".to_string(),
            stderr: String::new(),
            duration_ms: 1,
            timed_out: false,
            truncated: true,
            host_fault: false,
        };
        let absolute = vec![PolicyCombinatorIr::MetricGuard {
            metric: "m".to_string(),
            op: MetricOp::Le,
            value: 10.0,
        }];
        let decision2 = evaluate_stage_policies(&absolute, &[truncated], &BTreeMap::new());
        assert_eq!(decision2.verdict, StageVerdict::CannotJudge);
        assert!(
            decision2
                .reasons
                .iter()
                .any(|r| r.message.contains("truncated"))
        );
    }
}
