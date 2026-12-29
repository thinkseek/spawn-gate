//! Canonical Gate Pipeline IR v1 (`GatePipelineIr`).
//!
//! This module is the Rust side of the shared JSON contract emitted by
//! `spawn-dsl pipeline compile` (Wave 4 Track 4A). The schema is versioned
//! (`schema_version == 1`) and every parse is fail-closed: unknown fields,
//! missing fields, malformed identifiers/paths, out-of-range bounds, and DAG
//! ordering/cycle violations all produce a structured [`IrError`] instead of
//! a partially-valid pipeline.
//!
//! The typed enums [`StageActionIr`] and [`PolicyCombinatorIr`] use the
//! flat externally-tagged JSON shapes from the contract
//! (`{"kind":"command","argv":[...]}` and
//! `{"kind":"pass_k_of_n","k":3,"n":3}`); deserialization goes through
//! private raw DTOs so validation errors carry the stage/plugin context.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::ab::{AbPolicyConfig, PairedAbConfig};

/// The only accepted pipeline schema version.
pub const PIPELINE_SCHEMA_VERSION: u64 = 1;

/// The only accepted pipeline document `version` (the IR contract is v1).
pub const PIPELINE_DOC_VERSION: u64 = 1;

/// Maximum `n` (and `k`) accepted by `pass_k_of_n` (deterministic DoS bound).
pub const MAX_PASS_N: u64 = 16;

/// Maximum `max_retries` accepted by `retry_on_flake` (total attempts <= 17).
pub const MAX_RETRY_ATTEMPTS: u64 = 16;

/// Maximum combinators attached to a single stage/policy chain.
pub const MAX_STAGE_COMBINATORS: usize = 32;

/// Maximum total combinator entries across every stage chain and named policy
/// bundle in one IR document (expanded policy surface bound).
pub const MAX_TOTAL_EXPANDED_COMBINATORS: usize = 256;

/// Maximum identifier length in **bytes** (the contract counts wire bytes).
pub const MAX_IDENTIFIER_BYTES: usize = 64;

/// Errors produced while parsing or validating a [`GatePipelineIr`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum IrError {
    /// The JSON document could not be parsed or did not match the DTO shape.
    #[error("invalid pipeline IR JSON: {0}")]
    Json(String),
    /// `schema_version` was not [`PIPELINE_SCHEMA_VERSION`].
    #[error("schema_version must be {PIPELINE_SCHEMA_VERSION} (got {0})")]
    SchemaVersion(u64),
    /// A named field failed semantic validation.
    #[error("invalid field `{field}`: {detail}")]
    Field {
        /// Dotted/contextual field name.
        field: String,
        /// Human-readable reason.
        detail: String,
    },
    /// An identifier (stage/plugin/policy/metric name) was empty or used
    /// characters outside the conservative identifier grammar.
    #[error("invalid identifier `{value}`: {reason}")]
    Identifier {
        /// The offending identifier.
        value: String,
        /// Why it was rejected.
        reason: String,
    },
    /// A path/glob string contained traversal, absolute-root, NUL, or
    /// control bytes.
    #[error("unsafe path/glob `{value}`: {reason}")]
    UnsafePath {
        /// The offending path string.
        value: String,
        /// Why it was rejected.
        reason: String,
    },
    /// The stage graph or `topo_order` was inconsistent or cyclic.
    #[error("invalid pipeline DAG: {0}")]
    Dag(String),
    /// A numeric bound (k/n/timeout/retries/metric value) was out of range.
    #[error("invalid bound in `{context}`: {detail}")]
    Bound {
        /// Combinator/stage context.
        context: String,
        /// Why the bound was rejected.
        detail: String,
    },
}

/// Sandbox strength level shared by the trust floor and individual stages.
///
/// Ordering is monotonic: [`SandboxLevel::None`] is weakest,
/// [`SandboxLevel::Build`] is the build-profile confinement, and
/// [`SandboxLevel::Strict`] is the strongest platform default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxLevel {
    /// No sandbox (direct confined subprocess in a temp work directory).
    None,
    /// Build-profile bwrap confinement.
    Build,
    /// Strict scenario-profile bwrap confinement.
    Strict,
}

impl SandboxLevel {
    /// Canonical wire spelling.
    #[must_use]
    pub fn as_wire(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Build => "build",
            Self::None => "none",
        }
    }

    /// Monotonic strength rank (larger = stronger confinement).
    #[must_use]
    pub fn strength(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Build => 1,
            Self::Strict => 2,
        }
    }
}

impl fmt::Display for SandboxLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_wire())
    }
}

/// Stage workload category from the IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageKind {
    /// Static analysis / AST / protected-path audit.
    StaticAudit,
    /// Compilation/build stage.
    Build,
    /// Black-box scenario stage.
    Scenario,
    /// Benchmark/measurement stage.
    Benchmark,
    /// Judge/verdict stage.
    Judge,
}

impl StageKind {
    /// Canonical wire spelling.
    #[must_use]
    pub fn as_wire(self) -> &'static str {
        match self {
            Self::StaticAudit => "static_audit",
            Self::Build => "build",
            Self::Scenario => "scenario",
            Self::Benchmark => "benchmark",
            Self::Judge => "judge",
        }
    }
}

/// Stage scheduling preference within a topological wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Concurrency {
    /// Run concurrently with sibling stages in the same wave.
    Parallel,
    /// Run one at a time in topological order.
    Serial,
}

impl Concurrency {
    /// Canonical wire spelling.
    #[must_use]
    pub fn as_wire(self) -> &'static str {
        match self {
            Self::Parallel => "parallel",
            Self::Serial => "serial",
        }
    }
}

/// Plugin execution kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginKind {
    /// Directly executable entrypoint (shebang/binary, execute bit required).
    Executable,
    /// Shell `GateSpec` script interpreted by `sh`.
    GateSpec,
    /// Typed external HTTP judge endpoint (validated, not subprocess-run).
    HttpJudge,
}

impl PluginKind {
    /// Canonical wire spelling.
    #[must_use]
    pub fn as_wire(self) -> &'static str {
        match self {
            Self::Executable => "executable",
            Self::GateSpec => "gate_spec",
            Self::HttpJudge => "http_judge",
        }
    }
}

/// Comparison operator for the `metric_guard` combinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricOp {
    /// Measured value must be `<= value * baseline[metric]`.
    LeBaselineRatio,
    /// Measured value must be `>= value * baseline[metric]`.
    GeBaselineRatio,
    /// Measured value must be `<= value` (absolute threshold).
    Le,
    /// Measured value must be `>= value` (absolute threshold).
    Ge,
}

impl MetricOp {
    /// Canonical wire spelling.
    #[must_use]
    pub fn as_wire(self) -> &'static str {
        match self {
            Self::LeBaselineRatio => "le_baseline_ratio",
            Self::GeBaselineRatio => "ge_baseline_ratio",
            Self::Le => "le",
            Self::Ge => "ge",
        }
    }

    /// Whether this operator needs a baseline metric entry.
    #[must_use]
    pub fn needs_baseline(self) -> bool {
        matches!(self, Self::LeBaselineRatio | Self::GeBaselineRatio)
    }
}

/// Project-declared trust floor inside the pipeline IR.
///
/// The platform overlay ([`crate::framework::trust::PlatformTrustFloor`])
/// can only be strengthened by these values; the merge enforces monotonicity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrustFloorIr {
    /// Repo-relative protected paths/globs the project declares.
    pub protected_paths: Vec<String>,
    /// Minimum sandbox strength every stage must meet.
    pub min_sandbox: SandboxLevel,
    /// Whether static audit is required (must stay `true` under a strict floor).
    pub require_static_audit: bool,
    /// Whether empty test suites are forbidden.
    pub forbid_empty_tests: bool,
    /// Maximum allowed stage/pipeline timeout in seconds.
    pub max_timeout_s: u64,
}

/// One project plugin declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginDefIr {
    /// Unique plugin name referenced by `plugin` actions.
    pub name: String,
    /// Plugin kind.
    pub kind: PluginKind,
    /// Relative entrypoint inside `--plugin-dir`, or an HTTP(S) URL for
    /// [`PluginKind::HttpJudge`].
    pub entrypoint: String,
    /// Declared capability labels (informational/auditing).
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Optional pinned SHA-256 (lower/upper hex) of the entrypoint contents.
    pub sha256: Option<String>,
}

/// A stage action: builtin kernel action, raw argv command, scenario script,
/// or a registered plugin invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageActionIr {
    /// A kernel-provided builtin (`name`, e.g. `pass`, `fail`,
    /// `static_audit`).
    Builtin {
        /// Builtin name.
        name: String,
    },
    /// Direct subprocess argv (program + arguments).
    Command {
        /// Full argv vector; `argv[0]` is the program.
        argv: Vec<String>,
    },
    /// A scenario script path relative to the IR file's directory.
    Scenario {
        /// Relative scenario path.
        path: String,
    },
    /// Invoke a registered plugin by name with extra arguments.
    Plugin {
        /// Plugin name from [`GatePipelineIr::plugins`].
        plugin: String,
        /// Arguments forwarded to the plugin.
        args: Vec<String>,
    },
}

/// One composable policy combinator attached to a stage or named policy set.
#[derive(Debug, Clone, PartialEq)]
pub enum PolicyCombinatorIr {
    /// Run the action `n` times; at least `k` runs must succeed.
    PassKOfN {
        /// Required successful runs.
        k: u64,
        /// Total runs.
        n: u64,
    },
    /// Expect a red (failing) first run followed by a green (passing) run.
    RedBeforeGreen,
    /// Retry a flaky action up to `max_retries` after the first attempt.
    RetryOnFlake {
        /// Maximum retry attempts (total attempts = 1 + `max_retries`).
        max_retries: u64,
    },
    /// Guard a parsed metric against an absolute or baseline-ratio bound.
    MetricGuard {
        /// Metric name to extract.
        metric: String,
        /// Comparison operator.
        op: MetricOp,
        /// Threshold or ratio multiplier (must be finite).
        value: f64,
    },
    /// Cross-stage quorum: at least `required` of `stages` must pass.
    Quorum {
        /// Required passing referenced stages.
        required: u64,
        /// Referenced stage ids.
        stages: Vec<String>,
    },
}

impl PolicyCombinatorIr {
    /// Wire kind name.
    #[must_use]
    pub fn kind_wire(&self) -> &'static str {
        match self {
            Self::PassKOfN { .. } => "pass_k_of_n",
            Self::RedBeforeGreen => "red_before_green",
            Self::RetryOnFlake { .. } => "retry_on_flake",
            Self::MetricGuard { .. } => "metric_guard",
            Self::Quorum { .. } => "quorum",
        }
    }

    /// Whether this combinator drives the stage attempt loop.
    #[must_use]
    pub fn drives_attempts(&self) -> bool {
        matches!(
            self,
            Self::PassKOfN { .. } | Self::RedBeforeGreen | Self::RetryOnFlake { .. }
        )
    }

    /// Validate the combinator's internal bounds and references.
    ///
    /// Quorum topology (ordering/dependency edges) is validated separately
    /// with the owning stage context via [`validate_quorum_topology`].
    pub fn validate(&self, stage_ids: &BTreeSet<String>) -> Result<(), IrError> {
        match self {
            Self::PassKOfN { k, n } => {
                if *n < 1 || *n > MAX_PASS_N {
                    return Err(IrError::Bound {
                        context: "pass_k_of_n".to_string(),
                        detail: format!("n must satisfy 1 <= n <= {MAX_PASS_N} (got {n})"),
                    });
                }
                if *k < 1 || *k > *n {
                    return Err(IrError::Bound {
                        context: "pass_k_of_n".to_string(),
                        detail: format!("require 1 <= k <= n, got k={k} n={n}"),
                    });
                }
            }
            Self::RetryOnFlake { max_retries } => {
                if *max_retries < 1 || *max_retries > MAX_RETRY_ATTEMPTS {
                    return Err(IrError::Bound {
                        context: "retry_on_flake".to_string(),
                        detail: format!(
                            "max_retries must satisfy 1 <= max_retries <= {MAX_RETRY_ATTEMPTS} \
                             (got {max_retries})"
                        ),
                    });
                }
            }
            Self::MetricGuard { metric, value, op } => {
                validate_identifier(metric, "metric name")?;
                if !value.is_finite() {
                    return Err(IrError::Bound {
                        context: "metric_guard".to_string(),
                        detail: "value must be finite".to_string(),
                    });
                }
                if op.needs_baseline() && *value <= 0.0 {
                    return Err(IrError::Bound {
                        context: "metric_guard".to_string(),
                        detail: "baseline-ratio value must be a positive multiplier".to_string(),
                    });
                }
            }
            Self::Quorum { required, stages } => {
                if *required == 0 {
                    return Err(IrError::Bound {
                        context: "quorum".to_string(),
                        detail: "required must be >= 1".to_string(),
                    });
                }
                if stages.is_empty() {
                    return Err(IrError::Field {
                        field: "quorum.stages".to_string(),
                        detail: "quorum must name at least one stage".to_string(),
                    });
                }
                if stages.len() as u64 > MAX_PASS_N {
                    return Err(IrError::Bound {
                        context: "quorum".to_string(),
                        detail: format!(
                            "quorum may reference at most {MAX_PASS_N} stages (got {})",
                            stages.len()
                        ),
                    });
                }
                let mut distinct: BTreeSet<&str> = BTreeSet::new();
                for id in stages {
                    validate_identifier(id, "quorum stage reference")?;
                    if !distinct.insert(id.as_str()) {
                        return Err(IrError::Field {
                            field: "quorum.stages".to_string(),
                            detail: format!("quorum stages must be distinct; duplicate `{id}`"),
                        });
                    }
                    if !stage_ids.contains(id) {
                        return Err(IrError::Field {
                            field: "quorum.stages".to_string(),
                            detail: format!("quorum references unknown stage `{id}`"),
                        });
                    }
                }
                if *required > stages.len() as u64 {
                    return Err(IrError::Bound {
                        context: "quorum".to_string(),
                        detail: format!(
                            "required ({required}) cannot exceed the number of stages ({})",
                            stages.len()
                        ),
                    });
                }
            }
            Self::RedBeforeGreen => {}
        }
        Ok(())
    }
}

/// One pipeline stage definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageDefIr {
    /// Unique stage id.
    pub id: String,
    /// Stage workload kind.
    pub kind: StageKind,
    /// Stage ids that must settle before this stage runs.
    pub depends_on: Vec<String>,
    /// Glob patterns over changed paths; empty means always run.
    pub when_changed: Vec<String>,
    /// Required sandbox level for this stage.
    pub sandbox: SandboxLevel,
    /// Per-stage timeout in seconds (must be > 0 and within the floor).
    pub timeout_s: u64,
    /// Scheduling concurrency preference.
    pub concurrency: Concurrency,
    /// Cache input paths/globs bound into the stage cache key.
    pub cache_inputs: Vec<String>,
    /// Explicit environment variables forwarded to the stage process.
    pub env: BTreeMap<String, String>,
    /// The action to execute.
    pub action: StageActionIr,
    /// Inline policy combinators evaluated for this stage.
    pub policy: Vec<PolicyCombinatorIr>,
    /// Optional native paired A/B configuration (benchmark `cmd` stages only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_ab: Option<PairedAbConfig>,
}

/// The complete validated Gate Pipeline IR v1 document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatePipelineIr {
    /// Schema version (always [`PIPELINE_SCHEMA_VERSION`]).
    pub schema_version: u64,
    /// Pipeline name.
    pub name: String,
    /// Pipeline document version.
    pub version: u64,
    /// Project trust floor declaration.
    pub trust_floor: TrustFloorIr,
    /// Declared plugins.
    pub plugins: Vec<PluginDefIr>,
    /// Named policy combinator bundles (compiled output may inline them).
    pub policies: BTreeMap<String, Vec<PolicyCombinatorIr>>,
    /// Stage definitions (declaration order; scheduling uses `topo_order`).
    pub stages: Vec<StageDefIr>,
    /// Canonical topological stage order.
    pub topo_order: Vec<String>,
    /// Optional declarative A/B verification policy (`[ab_policy]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ab_policy: Option<AbPolicyConfig>,
}

// ---------------------------------------------------------------------------
// Strict deserialization of the flat tagged enums via raw DTOs
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Strict deserialization of the flat tagged enums via per-variant DTOs.
//
// Each wire variant is parsed into its own `#[serde(deny_unknown_fields)]`
// DTO, so a field belonging to a *different* variant (e.g. `argv` on a
// `builtin` action or `k` on `red_before_green`) is rejected instead of
// being silently swallowed. `args` on a `plugin` action is required and
// must be a JSON array (never null/missing).
// ---------------------------------------------------------------------------

/// Extract the `kind` tag from a JSON object without consuming the value.
fn extract_kind(value: &serde_json::Value, what: &str) -> Result<String, IrError> {
    let obj = value
        .as_object()
        .ok_or_else(|| IrError::Json(format!("{what} must be a JSON object")))?;
    match obj.get("kind") {
        Some(serde_json::Value::String(kind)) if !kind.is_empty() => Ok(kind.clone()),
        Some(_) => Err(IrError::Field {
            field: format!("{what}.kind"),
            detail: "`kind` must be a non-empty string".to_string(),
        }),
        None => Err(IrError::Field {
            field: format!("{what}.kind"),
            detail: "missing required `kind` tag".to_string(),
        }),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `kind` is part of the strict per-variant wire shape; the tag is matched before DTO parse
struct BuiltinActionDto {
    kind: String,
    name: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `kind` is part of the strict per-variant wire shape; the tag is matched before DTO parse
struct CommandActionDto {
    kind: String,
    argv: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `kind` is part of the strict per-variant wire shape; the tag is matched before DTO parse
struct ScenarioActionDto {
    kind: String,
    path: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `kind` is part of the strict per-variant wire shape; the tag is matched before DTO parse
struct PluginActionDto {
    kind: String,
    plugin: String,
    args: Vec<String>,
}

impl<'de> Deserialize<'de> for StageActionIr {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        Self::from_value(&value).map_err(serde::de::Error::custom)
    }
}

impl StageActionIr {
    /// Parse a raw JSON action value with strict per-variant field sets.
    pub(crate) fn from_value(value: &serde_json::Value) -> Result<Self, IrError> {
        let kind = extract_kind(value, "action")?;
        match kind.as_str() {
            "builtin" => {
                let dto: BuiltinActionDto = serde_json::from_value(value.clone())
                    .map_err(|err| IrError::Json(format!("invalid builtin action: {err}")))?;
                if dto.name.is_empty() {
                    return Err(IrError::Field {
                        field: "action.name".to_string(),
                        detail: "builtin action requires a non-empty `name`".to_string(),
                    });
                }
                Ok(Self::Builtin { name: dto.name })
            }
            "command" => {
                let dto: CommandActionDto = serde_json::from_value(value.clone())
                    .map_err(|err| IrError::Json(format!("invalid command action: {err}")))?;
                if dto.argv.is_empty() {
                    return Err(IrError::Field {
                        field: "action.argv".to_string(),
                        detail: "command argv must be non-empty".to_string(),
                    });
                }
                for arg in &dto.argv {
                    if arg.contains('\0') {
                        return Err(IrError::Field {
                            field: "action.argv".to_string(),
                            detail: "argv elements must not contain NUL bytes".to_string(),
                        });
                    }
                }
                Ok(Self::Command { argv: dto.argv })
            }
            "scenario" => {
                let dto: ScenarioActionDto = serde_json::from_value(value.clone())
                    .map_err(|err| IrError::Json(format!("invalid scenario action: {err}")))?;
                if dto.path.is_empty() {
                    return Err(IrError::Field {
                        field: "action.path".to_string(),
                        detail: "scenario action requires a non-empty `path`".to_string(),
                    });
                }
                validate_relative_safe_path(&dto.path)?;
                Ok(Self::Scenario { path: dto.path })
            }
            "plugin" => {
                let dto: PluginActionDto = serde_json::from_value(value.clone())
                    .map_err(|err| IrError::Json(format!("invalid plugin action: {err}")))?;
                if dto.plugin.is_empty() {
                    return Err(IrError::Field {
                        field: "action.plugin".to_string(),
                        detail: "plugin action requires a non-empty `plugin` name".to_string(),
                    });
                }
                for arg in &dto.args {
                    if arg.contains('\0') {
                        return Err(IrError::Field {
                            field: "action.args".to_string(),
                            detail: "plugin args must not contain NUL bytes".to_string(),
                        });
                    }
                }
                Ok(Self::Plugin {
                    plugin: dto.plugin,
                    args: dto.args,
                })
            }
            other => Err(IrError::Field {
                field: "action.kind".to_string(),
                detail: format!(
                    "expected `builtin`, `command`, `scenario`, or `plugin`, got `{other}`"
                ),
            }),
        }
    }
}

impl Serialize for StageActionIr {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serde_json::Map::new();
        match self {
            Self::Builtin { name } => {
                map.insert("kind".to_string(), serde_json::json!("builtin"));
                map.insert("name".to_string(), serde_json::json!(name));
            }
            Self::Command { argv } => {
                map.insert("kind".to_string(), serde_json::json!("command"));
                map.insert("argv".to_string(), serde_json::json!(argv));
            }
            Self::Scenario { path } => {
                map.insert("kind".to_string(), serde_json::json!("scenario"));
                map.insert("path".to_string(), serde_json::json!(path));
            }
            Self::Plugin { plugin, args } => {
                map.insert("kind".to_string(), serde_json::json!("plugin"));
                map.insert("plugin".to_string(), serde_json::json!(plugin));
                map.insert("args".to_string(), serde_json::json!(args));
            }
        }
        map.serialize(serializer)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `kind` is part of the strict per-variant wire shape; the tag is matched before DTO parse
struct PassKOfNDto {
    kind: String,
    k: u64,
    n: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `kind` is part of the strict per-variant wire shape; the tag is matched before DTO parse
struct RedBeforeGreenDto {
    kind: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `kind` is part of the strict per-variant wire shape; the tag is matched before DTO parse
struct RetryOnFlakeDto {
    kind: String,
    max_retries: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `kind` is part of the strict per-variant wire shape; the tag is matched before DTO parse
struct MetricGuardDto {
    kind: String,
    metric: String,
    op: String,
    value: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // `kind` is part of the strict per-variant wire shape; the tag is matched before DTO parse
struct QuorumDto {
    kind: String,
    required: u64,
    stages: Vec<String>,
}

impl<'de> Deserialize<'de> for PolicyCombinatorIr {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        Self::from_value(&value).map_err(serde::de::Error::custom)
    }
}

impl PolicyCombinatorIr {
    /// Parse a raw JSON combinator value with strict per-variant field sets.
    pub(crate) fn from_value(value: &serde_json::Value) -> Result<Self, IrError> {
        let kind = extract_kind(value, "policy")?;
        match kind.as_str() {
            "pass_k_of_n" => {
                let dto: PassKOfNDto = serde_json::from_value(value.clone())
                    .map_err(|err| IrError::Json(format!("invalid pass_k_of_n policy: {err}")))?;
                Ok(Self::PassKOfN { k: dto.k, n: dto.n })
            }
            "red_before_green" => {
                let _dto: RedBeforeGreenDto =
                    serde_json::from_value(value.clone()).map_err(|err| {
                        IrError::Json(format!("invalid red_before_green policy: {err}"))
                    })?;
                Ok(Self::RedBeforeGreen)
            }
            "retry_on_flake" => {
                let dto: RetryOnFlakeDto =
                    serde_json::from_value(value.clone()).map_err(|err| {
                        IrError::Json(format!("invalid retry_on_flake policy: {err}"))
                    })?;
                Ok(Self::RetryOnFlake {
                    max_retries: dto.max_retries,
                })
            }
            "metric_guard" => {
                let dto: MetricGuardDto = serde_json::from_value(value.clone())
                    .map_err(|err| IrError::Json(format!("invalid metric_guard policy: {err}")))?;
                if dto.metric.is_empty() {
                    return Err(IrError::Field {
                        field: "policy.metric".to_string(),
                        detail: "metric_guard requires a non-empty `metric`".to_string(),
                    });
                }
                let op = match dto.op.as_str() {
                    "le_baseline_ratio" => MetricOp::LeBaselineRatio,
                    "ge_baseline_ratio" => MetricOp::GeBaselineRatio,
                    "le" => MetricOp::Le,
                    "ge" => MetricOp::Ge,
                    other => {
                        return Err(IrError::Field {
                            field: "policy.op".to_string(),
                            detail: format!(
                                "expected `le_baseline_ratio`, `ge_baseline_ratio`, `le`, or \
                                 `ge`, got `{other}`"
                            ),
                        });
                    }
                };
                // `value` is required by the strict DTO; serde_json rejects
                // non-finite tokens such as NaN/Infinity at parse time.
                Ok(Self::MetricGuard {
                    metric: dto.metric,
                    op,
                    value: dto.value,
                })
            }
            "quorum" => {
                let dto: QuorumDto = serde_json::from_value(value.clone())
                    .map_err(|err| IrError::Json(format!("invalid quorum policy: {err}")))?;
                Ok(Self::Quorum {
                    required: dto.required,
                    stages: dto.stages,
                })
            }
            other => Err(IrError::Field {
                field: "policy.kind".to_string(),
                detail: format!(
                    "expected one of pass_k_of_n, red_before_green, retry_on_flake, \
                     metric_guard, quorum; got `{other}`"
                ),
            }),
        }
    }
}

impl Serialize for PolicyCombinatorIr {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serde_json::Map::new();
        map.insert("kind".to_string(), serde_json::json!(self.kind_wire()));
        match self {
            Self::PassKOfN { k, n } => {
                map.insert("k".to_string(), serde_json::json!(k));
                map.insert("n".to_string(), serde_json::json!(n));
            }
            Self::RedBeforeGreen => {}
            Self::RetryOnFlake { max_retries } => {
                map.insert("max_retries".to_string(), serde_json::json!(max_retries));
            }
            Self::MetricGuard { metric, op, value } => {
                map.insert("metric".to_string(), serde_json::json!(metric));
                map.insert("op".to_string(), serde_json::json!(op.as_wire()));
                map.insert("value".to_string(), serde_json::json!(value));
            }
            Self::Quorum { required, stages } => {
                map.insert("required".to_string(), serde_json::json!(required));
                map.insert("stages".to_string(), serde_json::json!(stages));
            }
        }
        map.serialize(serializer)
    }
}

// ---------------------------------------------------------------------------
// Shared validators
// ---------------------------------------------------------------------------

/// Strict identifier grammar aligned with the PR #476 (`spawn-dsl` pipeline)
/// contract: 1..=64 **bytes**, the first byte must be an ASCII letter or
/// digit, and every remaining byte must be an ASCII letter, digit, `_`, or
/// `-`. In particular `.` and `:` are NOT legal identifier characters (they
/// remain legal only in capability/builtin token hygiene where the DSL allows
/// them). Every named entity — top-level pipeline `name`, stage `id`, plugin
/// `name`, policy map key, metric `name`, and quorum stage reference — passes
/// this single rule.
pub fn validate_identifier(value: &str, what: &str) -> Result<(), IrError> {
    if value.is_empty() {
        return Err(IrError::Identifier {
            value: value.to_string(),
            reason: format!("{what} is empty"),
        });
    }
    if value.len() > MAX_IDENTIFIER_BYTES {
        return Err(IrError::Identifier {
            value: value.to_string(),
            reason: format!(
                "{what} is {} bytes but the identifier limit is {MAX_IDENTIFIER_BYTES} bytes",
                value.len()
            ),
        });
    }
    let mut bytes = value.bytes();
    let Some(first) = bytes.next() else {
        return Err(IrError::Identifier {
            value: value.to_string(),
            reason: format!("{what} is empty"),
        });
    };
    if !first.is_ascii_alphanumeric() {
        return Err(IrError::Identifier {
            value: value.to_string(),
            reason: format!(
                "{what} must start with an ASCII letter or digit (leading `_`/`-`/`.`/`:` \
                 is not allowed)"
            ),
        });
    }
    if !bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err(IrError::Identifier {
            value: value.to_string(),
            reason: format!(
                "{what} may contain only ASCII letters, digits, `_`, and `-` \
                 (`.` and `:` are not allowed) and must be at most \
                 {MAX_IDENTIFIER_BYTES} bytes"
            ),
        });
    }
    Ok(())
}

/// Hard upper bound on any repo-relative path or glob declared in the IR,
/// manifest, protected-path rules, or A/B policy configuration.
pub const MAX_RELATIVE_PATH_BYTES: usize = 4096;
/// Hard upper bound on the number of `/`-separated components in a
/// repo-relative path or glob.
pub const MAX_RELATIVE_PATH_SEGMENTS: usize = 64;

/// Validate a repo-relative path or glob string: no NUL/control/DEL bytes,
/// no leading `/` (absolute), no literal `..` path component, at most
/// [`MAX_RELATIVE_PATH_BYTES`] bytes, and at most
/// [`MAX_RELATIVE_PATH_SEGMENTS`] non-empty path components. Glob
/// metacharacters (`*`, `?`) are permitted.
pub fn validate_relative_safe_path(value: &str) -> Result<(), IrError> {
    if value.is_empty() {
        return Err(IrError::UnsafePath {
            value: value.to_string(),
            reason: "path is empty".to_string(),
        });
    }
    if value.len() > MAX_RELATIVE_PATH_BYTES {
        return Err(IrError::UnsafePath {
            value: value.to_string(),
            reason: format!(
                "path is {} bytes, exceeding the {MAX_RELATIVE_PATH_BYTES} byte bound",
                value.len()
            ),
        });
    }
    if value.contains('\0') || value.chars().any(|c| (c as u32) < 0x20 || c == '\u{7f}') {
        return Err(IrError::UnsafePath {
            value: value.to_string(),
            reason: "path contains NUL or control bytes".to_string(),
        });
    }
    if value.starts_with('/') {
        return Err(IrError::UnsafePath {
            value: value.to_string(),
            reason: "absolute paths are not allowed in the IR".to_string(),
        });
    }
    let mut segments = 0usize;
    for component in value.split('/') {
        if component == ".." {
            return Err(IrError::UnsafePath {
                value: value.to_string(),
                reason: "path contains a `..` traversal component".to_string(),
            });
        }
        if !component.is_empty() {
            segments += 1;
            if segments > MAX_RELATIVE_PATH_SEGMENTS {
                return Err(IrError::UnsafePath {
                    value: value.to_string(),
                    reason: format!("path exceeds the {MAX_RELATIVE_PATH_SEGMENTS} segment bound"),
                });
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared http_judge endpoint validation (plan + run + registry)
// ---------------------------------------------------------------------------

/// Validate an `http_judge` endpoint URL with the strict Round-3 contract
/// shared by `pipeline-plan`, `pipeline-run` (IR validation) and the plugin
/// registry load.
///
/// Rules (fail-closed):
/// * only `http`/`https` schemes (case-insensitive); no whitespace/control;
/// * no userinfo (`user:pass@host`);
/// * bracketed IPv6 literals must be well-formed with no garbage after `]`
///   (e.g. `[::1]foo` is rejected); optional port must be `1..=65535`;
/// * IPv6 literals: reject loopback/unspecified/link-local/ULA/multicast,
///   and UNCONDITIONALLY reject every IPv4-mapped (`::ffff:0:0/96`) and
///   IPv4-compatible (`::0.0.0.0/96`) spelling even when the embedded IPv4 is
///   public/documentation-only (e.g. `[::ffff:192.0.2.10]`);
/// * IPv4 hosts: ONLY the strict canonical dotted-quad decimal form (four
///   octets `0..=255`, no leading zeros) is range-classified; every
///   obfuscated/non-canonical spelling (single decimal integer, leading-zero
///   octal, `0x` hex, shortened 2/3-part forms) is rejected outright;
/// * DNS hosts must be strict RFC 1123 names: total `1..=253` bytes,
///   dot-separated labels of `1..=63` bytes using `[A-Za-z0-9-]` with no
///   leading/trailing `-`; `localhost` and `*.localhost` are forbidden.
///
/// Returns `Ok(())` for permitted endpoints (RFC1918 LAN literals and
/// ordinary DNS names such as `https://judge.spawn.internal/...` pass).
pub fn validate_http_judge_url(endpoint: &str) -> Result<(), String> {
    let reject = |reason: &str| Err(reason.to_string());

    if endpoint.is_empty()
        || endpoint.contains(' ')
        || endpoint.chars().any(|c| (c as u32) < 0x20 || c == '\u{7f}')
    {
        return reject(
            "http_judge endpoint must be non-empty and free of whitespace/control bytes",
        );
    }
    let Some((scheme, rest)) = endpoint.split_once("://") else {
        return reject("missing `http://` or `https://` scheme");
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return reject(&format!("scheme `{scheme}` is not http or https"));
    }
    // Authority ends at the first path/query/fragment delimiter. The
    // authority is kept verbatim (including any terminal `.`); root-dot
    // structure is validated inside `classify_judge_host` AFTER host/port and
    // IPv6-bracket splitting so that `192.0.2.10.` and `[::1].` are not
    // silently normalized into accepted literals.
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return reject("missing host");
    }
    if authority.contains('@') {
        return reject("userinfo credentials (`user@host`) are not allowed");
    }

    // Split host and optional port, honoring bracketed IPv6 literals and
    // rejecting malformed bracket suffixes such as `[::1]foo`.
    let (host_raw, port_raw): (&str, Option<&str>) =
        if let Some(inside_bracket) = authority.strip_prefix('[') {
            let Some((ipv6, tail)) = inside_bracket.split_once(']') else {
                return reject("malformed bracketed IPv6 host: missing closing `]`");
            };
            if tail.is_empty() {
                (ipv6, None)
            } else if let Some(port) = tail.strip_prefix(':') {
                if port.is_empty() {
                    return reject("empty port after IPv6 bracket");
                }
                (ipv6, Some(port))
            } else {
                return reject("garbage after IPv6 bracket: expected `:port` or end of authority");
            }
        } else {
            match authority.rsplit_once(':') {
                Some((host, port)) if !port.is_empty() && !port.contains(':') => (host, Some(port)),
                _ => (authority, None),
            }
        };
    if let Some(port) = port_raw
        && (!port.bytes().all(|b| b.is_ascii_digit())
            || port.parse::<u16>().map_or(true, |p| p == 0))
    {
        return reject(&format!("invalid port `{port}` (expected 1..=65535)"));
    }

    classify_judge_host(host_raw)
}

/// Classify a parsed http_judge host against the SSRF/authority contract.
fn classify_judge_host(host: &str) -> Result<(), String> {
    // Round 4 R4 parity with PR #476: validate the trailing-dot/label
    // structure and obtain the root-dot-stripped lowercase spelling plus the
    // root-dot flag. The terminal dot must NOT be stripped before IP-literal
    // classification (that normalization turned `192.0.2.10.` into the accepted
    // canonical `192.0.2.10`).
    let (lower, had_root_dot) = normalize_judge_host_dot(host)?;
    if lower == "localhost" || lower.ends_with(".localhost") {
        return Err("`localhost` names are forbidden for http_judge".to_string());
    }

    // IPv6 literal (brackets already stripped by the caller).
    if lower.contains(':') {
        let addr = lower
            .parse::<std::net::Ipv6Addr>()
            .map_err(|_| format!("invalid IPv6 literal host `{host}`"))?;
        let o = addr.octets();
        // IPv4-mapped `::ffff:0:0/96` and IPv4-compatible `::0.0.0.0/96`.
        let is_mapped_v4 = o[0..10] == [0u8; 10] && o[10] == 0xff && o[11] == 0xff;
        let is_compat_v4 = o[0..12] == [0u8; 12];
        if is_mapped_v4 || is_compat_v4 {
            return Err(format!(
                "IPv4-mapped/compatible IPv6 literal `{host}` is rejected unconditionally; \
                 use a canonical dotted-quad IPv4 literal instead"
            ));
        }
        if addr.is_loopback() {
            return Err("IPv6 loopback `::1` is forbidden".to_string());
        }
        if addr.is_unspecified() {
            return Err("IPv6 unspecified address `::` is forbidden".to_string());
        }
        if o[0] == 0xff {
            return Err("IPv6 multicast range `ff00::/8` is forbidden".to_string());
        }
        if o[0] == 0xfe && (o[1] & 0xc0) == 0x80 {
            return Err("IPv6 link-local range `fe80::/10` is forbidden".to_string());
        }
        if (o[0] & 0xfe) == 0xfc {
            return Err("IPv6 unique-local range `fc00::/7` is forbidden".to_string());
        }
        return Ok(());
    }

    // A single root trailing dot on a numeric IPv4 spelling
    // (`192.0.2.10.`, `127.0.0.1.`, `0300.0000.0002.0012.`) is a
    // non-canonical IP literal, never an FQDN. Reject before canonical
    // normalization so the root dot cannot turn an obfuscated/blocked literal
    // into an accepted DNS name.
    if had_root_dot && (parse_canonical_ipv4(&lower).is_some() || looks_numeric_ip_literal(&lower))
    {
        return Err(format!(
            "root-dot form of numeric IPv4 literal `{host}` is non-canonical and rejected; \
             a single terminal `.` is legal only on an FQDN DNS name"
        ));
    }

    // IPv4: strict canonical dotted-quad only; everything else numeric is an
    // obfuscated literal and is rejected before range classification.
    if let Some(octets) = parse_canonical_ipv4(&lower) {
        return classify_canonical_ipv4(octets);
    }
    if looks_numeric_ip_literal(&lower) {
        return Err(format!(
            "non-canonical/obfuscated IPv4 literal `{host}` is rejected; only the strict \
             four-octet decimal dotted-quad form (no leading zeros) is accepted"
        ));
    }

    validate_rfc1123_dns_name(&lower)
}

/// Lowercase a judge host and validate its dot structure. Returns the
/// root-dot-stripped spelling and `true` when the original host carried
/// exactly one terminal `.` (the DNS root label). Exactly one trailing dot
/// is legal only as the root label of an FQDN (`judge.spawn.internal.`);
/// two or more terminal dots (`192.0.2.10..`), a bare root (`.`), a leading
/// dot (`.internal`), or any empty interior label (`foo..bar`) are rejected.
fn normalize_judge_host_dot(host: &str) -> Result<(String, bool), String> {
    let lower = host.to_ascii_lowercase();
    if lower.is_empty() {
        return Err("empty host".to_string());
    }
    if let Some(trimmed) = lower.strip_suffix('.') {
        if trimmed.is_empty() || trimmed.ends_with('.') || trimmed.split('.').any(str::is_empty) {
            return Err(format!(
                "invalid DNS host `{host}` (empty dot-label, multiple/leading trailing dots, \
                 or empty interior label)"
            ));
        }
        return Ok((trimmed.to_string(), true));
    }
    if lower.split('.').any(str::is_empty) {
        return Err(format!("invalid DNS host `{host}` (empty dot-label)"));
    }
    Ok((lower, false))
}

/// Whether a single dot-separated label is an `inet_aton` numeric component
/// under the exact Round 4 label rule:
///
/// * a non-empty run of ASCII decimal digits (the decimal / leading-zero
///   octal spelling), or
/// * a `0x`/`0X` prefix whose remainder is empty or consists solely of ASCII
///   hex digits (the hex spelling). A `0x` prefix followed by non-hex word
///   characters such as `0xteam` or `0xjudge` is an ordinary DNS label, not
///   a numeric IP component.
fn is_numeric_ip_component(label: &str) -> bool {
    if label.is_empty() {
        return false;
    }
    if label.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if let Some(rest) = label
        .strip_prefix("0x")
        .or_else(|| label.strip_prefix("0X"))
    {
        return rest.is_empty() || rest.bytes().all(|b| b.is_ascii_hexdigit());
    }
    false
}

/// Exact `inet_aton` / WHATWG numeric-label classification for a host. The
/// host is an attempted numeric IPv4 literal ONLY when EVERY dot-separated
/// label is a numeric component (a single decimal/hex integer
/// (`3221225994`, `0xc000020a`), dotted decimal/octal/hex forms
/// (`0300.0000.0002.0012`, `0xc0.0x00.0x02.0x0a`), or shortened 2/3-part
/// forms (`192.0.522`, `127.1`)), OR when the last non-empty label (the TLD
/// position) is a numeric component — the final component carries the
/// high-order bits in shortened forms such as `foo.123` / `foo.0x1`.
///
/// This per-label rule replaces the previous whole-host hex-charset heuristic
/// that false-rejected ordinary DNS names containing hex letters without a
/// well-formed numeric component (`abc1.cafe`, `dead1.beef`).
fn looks_numeric_ip_literal(host: &str) -> bool {
    if host.is_empty() {
        return false;
    }
    let labels: Vec<&str> = host.split('.').collect();
    if labels.iter().copied().all(is_numeric_ip_component) {
        return true;
    }
    labels
        .iter()
        .copied()
        .rev()
        .find(|label| !label.is_empty())
        .is_some_and(is_numeric_ip_component)
}

/// Parse a strict canonical IPv4 dotted-quad: exactly four decimal octets
/// (`0..=255`) with no leading zeros (a lone `0` is canonical).
fn parse_canonical_ipv4(host: &str) -> Option<[u8; 4]> {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.len() != 4 {
        return None;
    }
    let mut octets = [0u8; 4];
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if part.len() > 1 && part.starts_with('0') {
            return None;
        }
        octets[i] = part.parse::<u8>().ok()?;
    }
    Some(octets)
}

/// Classify a canonical IPv4 address against the SSRF denylist.
fn classify_canonical_ipv4(o: [u8; 4]) -> Result<(), String> {
    if o[0] == 127 {
        return Err(format!(
            "IPv4 loopback range `127.0.0.0/8` literal `{}.{}.{}.{}`",
            o[0], o[1], o[2], o[3]
        ));
    }
    if o[0] == 0 {
        return Err(format!(
            "IPv4 unspecified/this-network range `0.0.0.0/8` literal `{}.{}.{}.{}`",
            o[0], o[1], o[2], o[3]
        ));
    }
    if o[0] == 169 && o[1] == 254 {
        return Err("IPv4 link-local range `169.254.0.0/16` is forbidden".to_string());
    }
    if (224..=239).contains(&o[0]) {
        return Err("IPv4 multicast range `224.0.0.0/4` is forbidden".to_string());
    }
    if o == [255, 255, 255, 255] {
        return Err("limited broadcast address `255.255.255.255` is forbidden".to_string());
    }
    Ok(())
}

/// Strict RFC 1123 DNS hostname syntax: total length `1..=253` bytes;
/// dot-separated labels of `1..=63` bytes consisting of ASCII letters, digits
/// and `-`, with no leading or trailing `-`.
fn validate_rfc1123_dns_name(host: &str) -> Result<(), String> {
    if host.len() > 253 {
        return Err(format!("DNS host `{host}` exceeds 253 bytes"));
    }
    for label in host.split('.') {
        if label.is_empty() {
            return Err(format!("DNS host `{host}` has an empty label"));
        }
        if label.len() > 63 {
            return Err(format!("DNS label `{label}` exceeds 63 bytes"));
        }
        let mut bytes = label.bytes();
        let first = bytes.next().unwrap_or(0);
        let last = label.bytes().last().unwrap_or(0);
        if first == b'-' || last == b'-' {
            return Err(format!(
                "DNS label `{label}` must not start or end with `-`"
            ));
        }
        if !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err(format!(
                "DNS host `{host}` contains characters outside `[A-Za-z0-9-]` labels"
            ));
        }
    }
    Ok(())
}

/// Parse and fully validate a Gate Pipeline IR v1 JSON document.
///
/// # Errors
///
/// Returns [`IrError`] on any JSON shape mismatch or semantic validation
/// failure (fail-closed).
pub fn parse_pipeline_ir(json_text: &str) -> Result<GatePipelineIr, IrError> {
    let ir: GatePipelineIr =
        serde_json::from_str(json_text).map_err(|err| IrError::Json(err.to_string()))?;
    validate_pipeline(&ir)?;
    Ok(ir)
}

#[allow(clippy::too_many_lines)] // ordered validation passes mirror the IR contract sections
pub(crate) fn validate_pipeline(ir: &GatePipelineIr) -> Result<(), IrError> {
    if ir.schema_version != PIPELINE_SCHEMA_VERSION {
        return Err(IrError::SchemaVersion(ir.schema_version));
    }
    if ir.version != PIPELINE_DOC_VERSION {
        return Err(IrError::Field {
            field: "version".to_string(),
            detail: format!(
                "pipeline document version must be {PIPELINE_DOC_VERSION} (got {})",
                ir.version
            ),
        });
    }
    validate_identifier(&ir.name, "pipeline name")?;
    if let Some(ab_policy) = &ir.ab_policy {
        ab_policy.validate().map_err(|detail| IrError::Field {
            field: "ab_policy".to_string(),
            detail,
        })?;
    }
    if ir.trust_floor.max_timeout_s == 0 {
        return Err(IrError::Bound {
            context: "trust_floor.max_timeout_s".to_string(),
            detail: "max_timeout_s must be > 0".to_string(),
        });
    }
    for path in &ir.trust_floor.protected_paths {
        // Negation exceptions are forbidden in the unified v1 contract: the
        // merged protected set is monotonic and every rule only adds
        // restrictions. The trust layer independently rejects `!` too.
        if path.starts_with('!') {
            return Err(IrError::UnsafePath {
                value: path.clone(),
                reason: "`!`-prefixed negation rules are not allowed in protected_paths; \
                         project rules may only add restrictions"
                    .to_string(),
            });
        }
        validate_relative_safe_path(path)?;
    }
    if ir.stages.is_empty() {
        return Err(IrError::Field {
            field: "stages".to_string(),
            detail: "pipeline must declare at least one stage".to_string(),
        });
    }

    // Plugins: unique ids, valid sha pins, safe file entrypoints.
    let mut plugin_names: BTreeSet<&str> = BTreeSet::new();
    for plugin in &ir.plugins {
        validate_identifier(&plugin.name, "plugin name")?;
        if !plugin_names.insert(plugin.name.as_str()) {
            return Err(IrError::Field {
                field: "plugins".to_string(),
                detail: format!("duplicate plugin name `{}`", plugin.name),
            });
        }
        for cap in &plugin.capabilities {
            if cap.is_empty() || cap.contains('\0') {
                return Err(IrError::Field {
                    field: format!("plugins.{}.capabilities", plugin.name),
                    detail: "capability labels must be non-empty and NUL-free".to_string(),
                });
            }
        }
        if let Some(sha) = &plugin.sha256
            && (sha.len() != 64 || !sha.chars().all(|c| c.is_ascii_hexdigit()))
        {
            return Err(IrError::Field {
                field: format!("plugins.{}.sha256", plugin.name),
                detail: "pinned sha256 must be exactly 64 hex characters".to_string(),
            });
        }
        if plugin.kind == PluginKind::HttpJudge {
            // The URL/SSRF contract is validated at IR parse time so
            // `pipeline-plan` rejects invalid HTTP judges exactly like
            // `pipeline-run` (the registry load re-checks as defense in
            // depth). A local SHA pin is meaningless for a remote endpoint
            // and must never be silently ignored.
            if plugin.sha256.is_some() {
                return Err(IrError::Field {
                    field: format!("plugins.{}.sha256", plugin.name),
                    detail: "http_judge plugins cannot carry a local sha256 pin".to_string(),
                });
            }
            validate_http_judge_url(&plugin.entrypoint).map_err(|detail| IrError::Field {
                field: format!("plugins.{}.entrypoint", plugin.name),
                detail,
            })?;
        } else {
            validate_relative_safe_path(&plugin.entrypoint)?;
        }
    }

    // Named policy bundles are validated after stage ids are collected so
    // `quorum` can reference any stage in the document.
    let mut stage_ids: BTreeSet<String> = BTreeSet::new();
    for stage in &ir.stages {
        validate_identifier(&stage.id, "stage id")?;
        if !stage_ids.insert(stage.id.clone()) {
            return Err(IrError::Field {
                field: "stages".to_string(),
                detail: format!("duplicate stage id `{}`", stage.id),
            });
        }
        if stage.timeout_s == 0 {
            return Err(IrError::Bound {
                context: format!("stage `{}` timeout_s", stage.id),
                detail: "timeout_s must be > 0".to_string(),
            });
        }
        for key in stage.env.keys() {
            if key.is_empty() || key.contains('\0') || key.contains('=') {
                return Err(IrError::Field {
                    field: format!("stages.{}.env", stage.id),
                    detail: "environment keys must be non-empty, NUL-free, and contain no `=`"
                        .to_string(),
                });
            }
        }
        for value in stage.env.values() {
            if value.contains('\0') {
                return Err(IrError::Field {
                    field: format!("stages.{}.env", stage.id),
                    detail: "environment values must not contain NUL bytes".to_string(),
                });
            }
        }
        for pattern in &stage.when_changed {
            validate_relative_safe_path(pattern)?;
        }
        for input in &stage.cache_inputs {
            validate_relative_safe_path(input)?;
        }
        for dep in &stage.depends_on {
            if dep == &stage.id {
                return Err(IrError::Dag(format!(
                    "stage `{}` depends on itself",
                    stage.id
                )));
            }
        }
        match &stage.action {
            StageActionIr::Plugin { plugin, .. } => {
                validate_identifier(plugin, "action plugin reference")?;
                if !plugin_names.contains(plugin.as_str()) {
                    return Err(IrError::Field {
                        field: format!("stages.{}.action.plugin", stage.id),
                        detail: format!("action references undeclared plugin `{plugin}`"),
                    });
                }
            }
            StageActionIr::Scenario { .. }
            | StageActionIr::Command { .. }
            | StageActionIr::Builtin { .. } => {}
        }
    }
    // Dependency references must resolve (stage_ids is now complete).
    for stage in &ir.stages {
        for dep in &stage.depends_on {
            if !stage_ids.contains(dep) {
                return Err(IrError::Dag(format!(
                    "stage `{}` depends on unknown stage `{dep}`",
                    stage.id
                )));
            }
        }
    }
    // A paired_ab stage is removed from the ordinary DAG and driven only by
    // the paired A/B runner; a retained (non-paired) stage depending on it
    // would silently lose its prerequisite evidence, so reject that topology
    // fail-closed at IR validation time.
    let paired_ids: BTreeSet<&str> = ir
        .stages
        .iter()
        .filter(|stage| stage.paired_ab.is_some())
        .map(|stage| stage.id.as_str())
        .collect();
    for stage in &ir.stages {
        if stage.paired_ab.is_some() {
            continue;
        }
        for dep in &stage.depends_on {
            if paired_ids.contains(dep.as_str()) {
                return Err(IrError::Dag(format!(
                    "non-paired stage `{}` depends on paired_ab stage `{dep}`; \
                     paired_ab stages cannot have non-paired dependents",
                    stage.id
                )));
            }
        }
    }
    // Second pass: policy combinators with the complete stage id set.
    let mut total_combinators = 0usize;
    for (policy_name, combinators) in &ir.policies {
        validate_identifier(policy_name, "policy name")?;
        validate_policy_list(combinators, &stage_ids)?;
        total_combinators += combinators.len();
    }
    for stage in &ir.stages {
        validate_policy_list(&stage.policy, &stage_ids)?;
        total_combinators += stage.policy.len();
    }
    if total_combinators > MAX_TOTAL_EXPANDED_COMBINATORS {
        return Err(IrError::Bound {
            context: "policies".to_string(),
            detail: format!(
                "total combinator count {total_combinators} exceeds the per-IR cap \
                 {MAX_TOTAL_EXPANDED_COMBINATORS}"
            ),
        });
    }

    validate_topo_order(ir, &stage_ids)?;
    validate_quorum_topology(ir)?;
    Ok(())
}

/// Validate a combinator list: chain size, bounds/references plus the
/// at-most-one attempt-driving rule that keeps multi-combinator semantics
/// deterministic under the locked single-driver v1 contract.
fn validate_policy_list(
    combinators: &[PolicyCombinatorIr],
    stage_ids: &BTreeSet<String>,
) -> Result<(), IrError> {
    if combinators.len() > MAX_STAGE_COMBINATORS {
        return Err(IrError::Bound {
            context: "policy".to_string(),
            detail: format!(
                "a stage/policy chain may contain at most {MAX_STAGE_COMBINATORS} combinators \
                 (got {})",
                combinators.len()
            ),
        });
    }
    let mut drivers = 0usize;
    for combinator in combinators {
        combinator.validate(stage_ids)?;
        if combinator.drives_attempts() {
            drivers += 1;
        }
    }
    if drivers > 1 {
        return Err(IrError::Field {
            field: "policy".to_string(),
            detail: "a stage/policy list may contain at most one attempt-driving \
                     combinator (pass_k_of_n, red_before_green, retry_on_flake) \
                     under the locked IR v1 single-driver contract"
                .to_string(),
        });
    }
    Ok(())
}

/// Validate every stage-owned `quorum` combinator's topology: members must
/// be distinct (already checked in [`PolicyCombinatorIr::validate`]), must
/// not be the quorum stage itself, must precede it in `topo_order`, and
/// must be direct or transitive `depends_on` prerequisites of it. This makes
/// inline quorum settlement deterministic and prevents forward references.
fn validate_quorum_topology(ir: &GatePipelineIr) -> Result<(), IrError> {
    let position: BTreeMap<&str, usize> = ir
        .topo_order
        .iter()
        .enumerate()
        .map(|(index, id)| (id.as_str(), index))
        .collect();
    for stage in &ir.stages {
        // Collect the transitive dependency closure of the owning stage.
        let mut transitive: BTreeSet<&str> = BTreeSet::new();
        let mut stack: Vec<&str> = stage.depends_on.iter().map(String::as_str).collect();
        while let Some(dep_id) = stack.pop() {
            if !transitive.insert(dep_id) {
                continue;
            }
            if let Some(dep_stage) = ir.stages.iter().find(|s| s.id == dep_id) {
                for parent in &dep_stage.depends_on {
                    stack.push(parent.as_str());
                }
            }
        }
        let owner_pos = position[stage.id.as_str()];
        for combinator in &stage.policy {
            let PolicyCombinatorIr::Quorum {
                stages: members, ..
            } = combinator
            else {
                continue;
            };
            for member in members {
                if member == &stage.id {
                    return Err(IrError::Dag(format!(
                        "quorum on stage `{}` references itself as a member",
                        stage.id
                    )));
                }
                let member_pos = position[member.as_str()];
                if member_pos >= owner_pos {
                    return Err(IrError::Dag(format!(
                        "quorum member `{member}` must precede quorum stage `{}` in topo_order \
                         (member at {member_pos}, owner at {owner_pos})",
                        stage.id
                    )));
                }
                if !transitive.contains(member.as_str()) {
                    return Err(IrError::Dag(format!(
                        "quorum member `{member}` is not a direct or transitive depends_on \
                         prerequisite of quorum stage `{}`",
                        stage.id
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Verify `topo_order` is a permutation of the stage ids and respects every
/// `depends_on` edge. A valid ordering of all edges proves the graph is a
/// DAG with zero cycles.
fn validate_topo_order(ir: &GatePipelineIr, stage_ids: &BTreeSet<String>) -> Result<(), IrError> {
    if ir.topo_order.len() != ir.stages.len() {
        return Err(IrError::Dag(format!(
            "topo_order has {} entries but stages has {}",
            ir.topo_order.len(),
            ir.stages.len()
        )));
    }
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    for (index, id) in ir.topo_order.iter().enumerate() {
        if !stage_ids.contains(id.as_str()) {
            return Err(IrError::Dag(format!(
                "topo_order references unknown stage `{id}`"
            )));
        }
        if seen.insert(id.as_str(), index).is_some() {
            return Err(IrError::Dag(format!(
                "topo_order contains duplicate stage `{id}`"
            )));
        }
    }
    for stage in &ir.stages {
        let stage_pos = seen[stage.id.as_str()];
        for dep in &stage.depends_on {
            let dep_pos = seen[dep.as_str()];
            if dep_pos >= stage_pos {
                return Err(IrError::Dag(format!(
                    "topo_order violates edge `{dep}` -> `{}`: dependency appears at \
                     position {dep_pos} but stage at {stage_pos}",
                    stage.id
                )));
            }
        }
    }
    Ok(())
}

/// Convenience: parse an IR from a file path.
///
/// # Errors
///
/// Returns a human-readable error string for CLI boundaries.
pub fn parse_pipeline_ir_file(path: &Path) -> Result<GatePipelineIr, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("read IR file {}: {err}", path.display()))?;
    parse_pipeline_ir(&text).map_err(|err| err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANONICAL: &str = r#"{
      "schema_version": 1,
      "name": "canonical",
      "version": 1,
      "trust_floor": {
        "protected_paths": ["scripts/rsi/gate.sh"],
        "min_sandbox": "strict",
        "require_static_audit": true,
        "forbid_empty_tests": true,
        "max_timeout_s": 3600
      },
      "plugins": [
        {"name": "sh-plugin", "kind": "executable", "entrypoint": "run.sh",
         "capabilities": ["echo"], "sha256": null}
      ],
      "policies": {
        "p3": [{"kind": "pass_k_of_n", "k": 3, "n": 3}]
      },
      "stages": [
        {"id": "a", "kind": "build", "depends_on": [], "when_changed": ["src/**"],
         "sandbox": "strict", "timeout_s": 600, "concurrency": "serial",
         "cache_inputs": ["Cargo.toml"], "env": {"K": "V"},
         "action": {"kind": "command", "argv": ["sh", "-c", "true"]},
         "policy": [{"kind": "pass_k_of_n", "k": 3, "n": 3}]},
        {"id": "b", "kind": "judge", "depends_on": ["a"], "when_changed": [],
         "sandbox": "none", "timeout_s": 30, "concurrency": "parallel",
         "cache_inputs": [], "env": {},
         "action": {"kind": "plugin", "plugin": "sh-plugin", "args": ["x"]},
         "policy": [{"kind": "metric_guard", "metric": "p99_ms", "op": "le", "value": 1.05}]}
      ],
      "topo_order": ["a", "b"]
    }"#;

    #[test]
    fn canonical_contract_parses() {
        let ir = parse_pipeline_ir(CANONICAL).expect("canonical IR valid");
        assert_eq!(ir.schema_version, 1);
        assert_eq!(ir.name, "canonical");
        assert_eq!(ir.stages.len(), 2);
        assert_eq!(ir.topo_order, vec!["a", "b"]);
        assert_eq!(ir.plugins[0].kind, PluginKind::Executable);
        match &ir.stages[1].action {
            StageActionIr::Plugin { plugin, args } => {
                assert_eq!(plugin, "sh-plugin");
                assert_eq!(args, &["x"]);
            }
            other => panic!("expected plugin action, got {other:?}"),
        }
        match &ir.stages[0].policy[0] {
            PolicyCombinatorIr::PassKOfN { k, n } => {
                assert_eq!((*k, *n), (3, 3));
            }
            other => panic!("expected pass_k_of_n, got {other:?}"),
        }
        // Canonical re-serialization keeps the flat wire shape.
        let again = serde_json::to_string(&ir).expect("serialize");
        let value: serde_json::Value = serde_json::from_str(&again).expect("reparse");
        assert_eq!(value["stages"][0]["policy"][0]["kind"], "pass_k_of_n");
        assert_eq!(value["stages"][1]["action"]["kind"], "plugin");
    }

    #[test]
    fn rejects_bad_schema_and_bounds() {
        let mut bad = CANONICAL.to_string();
        bad = bad.replace("\"schema_version\": 1", "\"schema_version\": 2");
        assert!(matches!(
            parse_pipeline_ir(&bad),
            Err(IrError::SchemaVersion(2))
        ));

        let bad_k = CANONICAL.replace("\"k\": 3, \"n\": 3", "\"k\": 4, \"n\": 3");
        assert!(parse_pipeline_ir(&bad_k).is_err());

        let bad_timeout = CANONICAL.replace("\"timeout_s\": 600", "\"timeout_s\": 0");
        assert!(parse_pipeline_ir(&bad_timeout).is_err());
    }

    #[test]
    fn rejects_traversal_and_bad_topo() {
        let traversal = CANONICAL.replace(
            "\"entrypoint\": \"run.sh\"",
            "\"entrypoint\": \"../run.sh\"",
        );
        assert!(parse_pipeline_ir(&traversal).is_err());

        let cycle_order = CANONICAL.replace(
            "\"topo_order\": [\"a\", \"b\"]",
            "\"topo_order\": [\"b\", \"a\"]",
        );
        assert!(parse_pipeline_ir(&cycle_order).is_err());

        let unknown_field = CANONICAL.replace(
            "\"name\": \"canonical\"",
            "\"name\": \"canonical\", \"bogus\": 1",
        );
        assert!(parse_pipeline_ir(&unknown_field).is_err());
    }

    // -- R2 strict v1 contract -------------------------------------------------

    fn minimal_doc(stage_json: &str, topo: &str) -> String {
        format!(
            r#"{{
              "schema_version": 1, "name": "t", "version": 1,
              "trust_floor": {{"protected_paths": [], "min_sandbox": "none",
                "require_static_audit": false, "forbid_empty_tests": false, "max_timeout_s": 100}},
              "plugins": [], "policies": {{}},
              "stages": [{stage_json}],
              "topo_order": [{topo}]
            }}"#
        )
    }

    fn one_stage(action: &str, policy: &str) -> String {
        format!(
            r#"{{"id":"s","kind":"build","depends_on":[],"when_changed":[],
               "sandbox":"none","timeout_s":5,"concurrency":"serial",
               "cache_inputs":[],"env":{{}},"action":{action},"policy":{policy}}}"#
        )
    }

    #[test]
    fn version_one_and_nonempty_stages_required() {
        let mut bad_version = CANONICAL.to_string();
        bad_version = bad_version.replace("\"version\": 1", "\"version\": 2");
        assert!(matches!(
            parse_pipeline_ir(&bad_version),
            Err(IrError::Field { .. })
        ));

        let empty = minimal_doc("", "");
        assert!(parse_pipeline_ir(&empty).is_err());
    }

    #[test]
    fn identifier_capped_at_64_bytes_and_alnum_start() {
        let long_id = "a".repeat(65);
        let doc = minimal_doc(
            &one_stage(r#"{"kind":"builtin","name":"ok"}"#, "[]")
                .replace("\"id\":\"s\"", &format!("\"id\":\"{long_id}\"")),
            &format!("\"{long_id}\""),
        );
        assert!(parse_pipeline_ir(&doc).is_err());

        let bad_start = one_stage(r#"{"kind":"builtin","name":"ok"}"#, "[]")
            .replace("\"id\":\"s\"", "\"id\":\"-bad\"");
        let doc = minimal_doc(&bad_start, "\"-bad\"");
        assert!(parse_pipeline_ir(&doc).is_err());
    }

    #[test]
    fn shared_bounds_are_locked() {
        // n > 16 rejected.
        let doc = minimal_doc(
            &one_stage(
                r#"{"kind":"builtin","name":"ok"}"#,
                r#"[{"kind":"pass_k_of_n","k":1,"n":17}]"#,
            ),
            "\"s\"",
        );
        assert!(parse_pipeline_ir(&doc).is_err());
        // k=0 rejected.
        let doc = minimal_doc(
            &one_stage(
                r#"{"kind":"builtin","name":"ok"}"#,
                r#"[{"kind":"pass_k_of_n","k":0,"n":3}]"#,
            ),
            "\"s\"",
        );
        assert!(parse_pipeline_ir(&doc).is_err());
        // max_retries must be 1..=16.
        for retries in [0u64, 17] {
            let doc = minimal_doc(
                &one_stage(
                    r#"{"kind":"builtin","name":"ok"}"#,
                    &format!(r#"[{{"kind":"retry_on_flake","max_retries":{retries}}}]"#),
                ),
                "\"s\"",
            );
            assert!(parse_pipeline_ir(&doc).is_err(), "retries={retries}");
        }
        // Chain longer than 32 rejected.
        let chain: String = (0..33)
            .map(|_| r#"{"kind":"metric_guard","metric":"m","op":"le","value":1}"#)
            .collect::<Vec<_>>()
            .join(",");
        let doc = minimal_doc(
            &one_stage(r#"{"kind":"builtin","name":"ok"}"#, &format!("[{chain}]")),
            "\"s\"",
        );
        assert!(parse_pipeline_ir(&doc).is_err());
    }

    #[test]
    fn single_attempt_driver_per_chain_is_enforced() {
        let doc = minimal_doc(
            &one_stage(
                r#"{"kind":"builtin","name":"ok"}"#,
                r#"[{"kind":"pass_k_of_n","k":1,"n":1},
                   {"kind":"retry_on_flake","max_retries":1}]"#,
            ),
            "\"s\"",
        );
        let err = parse_pipeline_ir(&doc).unwrap_err();
        assert!(err.to_string().contains("at most one attempt-driving"));

        // One driver plus non-driver metric guards is the locked shape.
        let ok = minimal_doc(
            &one_stage(
                r#"{"kind":"builtin","name":"ok"}"#,
                r#"[{"kind":"pass_k_of_n","k":3,"n":3},
                   {"kind":"metric_guard","metric":"t","op":"ge","value":0.9}]"#,
            ),
            "\"s\"",
        );
        assert!(parse_pipeline_ir(&ok).is_ok());
    }

    #[test]
    fn strict_per_variant_dtos_reject_cross_variant_fields() {
        // builtin carrying argv (a command-only field).
        let doc = minimal_doc(
            &one_stage(r#"{"kind":"builtin","name":"ok","argv":["sh"]}"#, "[]"),
            "\"s\"",
        );
        assert!(parse_pipeline_ir(&doc).is_err());

        // red_before_green carrying k.
        let doc = minimal_doc(
            &one_stage(
                r#"{"kind":"builtin","name":"ok"}"#,
                r#"[{"kind":"red_before_green","k":1}]"#,
            ),
            "\"s\"",
        );
        assert!(parse_pipeline_ir(&doc).is_err());

        // pass_k_of_n carrying max_retries.
        let doc = minimal_doc(
            &one_stage(
                r#"{"kind":"builtin","name":"ok"}"#,
                r#"[{"kind":"pass_k_of_n","k":1,"n":1,"max_retries":2}]"#,
            ),
            "\"s\"",
        );
        assert!(parse_pipeline_ir(&doc).is_err());

        // plugin action requires present, non-null args.
        let missing_args = minimal_doc(
            &one_stage(r#"{"kind":"plugin","plugin":"p"}"#, "[]"),
            "\"s\"",
        );
        assert!(parse_pipeline_ir(&missing_args).is_err());
        let null_args = minimal_doc(
            &one_stage(r#"{"kind":"plugin","plugin":"p","args":null}"#, "[]"),
            "\"s\"",
        );
        assert!(parse_pipeline_ir(&null_args).is_err());
        // Empty args array is valid (present).
        let empty_args = minimal_doc(
            &one_stage(r#"{"kind":"plugin","plugin":"p","args":[]}"#, "[]"),
            "\"s\"",
        );
        // Plugin `p` is undeclared -> semantic error, but NOT a DTO error.
        let err = parse_pipeline_ir(&empty_args).unwrap_err();
        assert!(err.to_string().contains("undeclared plugin"));
    }

    #[test]
    fn negation_protected_paths_rejected_at_ir_layer() {
        let doc = CANONICAL.replace(
            "\"protected_paths\": [\"scripts/rsi/gate.sh\"]",
            "\"protected_paths\": [\"!scripts/rsi/\"]",
        );
        let err = parse_pipeline_ir(&doc).unwrap_err();
        assert!(matches!(err, IrError::UnsafePath { .. }), "got {err:?}");
    }

    fn quorum_doc(stages: &str, topo: &str) -> String {
        format!(
            r#"{{
              "schema_version": 1, "name": "q", "version": 1,
              "trust_floor": {{"protected_paths": [], "min_sandbox": "none",
                "require_static_audit": false, "forbid_empty_tests": false, "max_timeout_s": 100}},
              "plugins": [], "policies": {{}},
              "stages": [{stages}],
              "topo_order": [{topo}]
            }}"#
        )
    }

    #[test]
    fn quorum_topology_requires_order_and_dependency_edge() {
        let worker = r#"{"id":"w","kind":"build","depends_on":[],"when_changed":[],
            "sandbox":"none","timeout_s":5,"concurrency":"serial","cache_inputs":[],
            "env":{},"action":{"kind":"builtin","name":"pass"},"policy":[]}"#;
        // q names w but does not depend on w -> rejected.
        let q_missing_edge = r#"{"id":"q","kind":"judge","depends_on":[],"when_changed":[],
            "sandbox":"none","timeout_s":5,"concurrency":"serial","cache_inputs":[],
            "env":{},"action":{"kind":"builtin","name":"pass"},
            "policy":[{"kind":"quorum","required":1,"stages":["w"]}]}"#;
        let doc = quorum_doc(&format!("{worker},{q_missing_edge}"), "\"w\",\"q\"");
        assert!(parse_pipeline_ir(&doc).is_err());

        // q depends on w and w precedes q -> accepted.
        let q_direct_edge = q_missing_edge.replace("\"depends_on\":[]", "\"depends_on\":[\"w\"]");
        let doc = quorum_doc(&format!("{worker},{q_direct_edge}"), "\"w\",\"q\"");
        assert!(parse_pipeline_ir(&doc).is_ok());

        // Transitive prerequisite (q -> mid -> w) is accepted.
        let mid = r#"{"id":"mid","kind":"build","depends_on":["w"],"when_changed":[],
            "sandbox":"none","timeout_s":5,"concurrency":"serial","cache_inputs":[],
            "env":{},"action":{"kind":"builtin","name":"pass"},"policy":[]}"#;
        let q_transitive_edge =
            q_missing_edge.replace("\"depends_on\":[]", "\"depends_on\":[\"mid\"]");
        let doc = quorum_doc(
            &format!("{worker},{mid},{q_transitive_edge}"),
            "\"w\",\"mid\",\"q\"",
        );
        assert!(parse_pipeline_ir(&doc).is_ok());

        // Self-reference rejected.
        let q_self = r#"{"id":"q","kind":"judge","depends_on":["q"],"when_changed":[],
            "sandbox":"none","timeout_s":5,"concurrency":"serial","cache_inputs":[],
            "env":{},"action":{"kind":"builtin","name":"pass"},
            "policy":[{"kind":"quorum","required":1,"stages":["q"]}]}"#;
        let doc = quorum_doc(q_self, "\"q\"");
        assert!(parse_pipeline_ir(&doc).is_err());

        // Duplicate quorum members rejected.
        let q_dup = r#"{"id":"q","kind":"judge","depends_on":["w"],"when_changed":[],
            "sandbox":"none","timeout_s":5,"concurrency":"serial","cache_inputs":[],
            "env":{},"action":{"kind":"builtin","name":"pass"},
            "policy":[{"kind":"quorum","required":1,"stages":["w","w"]}]}"#;
        let doc = quorum_doc(&format!("{worker},{q_dup}"), "\"w\",\"q\"");
        assert!(parse_pipeline_ir(&doc).is_err());
    }

    #[test]
    fn r4_http_judge_trailing_dot_and_exact_numeric_label_matrix() {
        // Round 4 parity with PR #476 R4 (`r4_http_judge_trailing_dot_and_
        // exact_numeric_label_rule`): every obfuscated/root-dot numeric
        // spelling MUST be rejected at IR validation (rc2 at the CLI).
        let reject = [
            // Root trailing dot on canonical / obfuscated IPv4 literals.
            "http://192.0.2.10./judge",
            "http://127.0.0.1./judge",
            "http://0300.0000.0002.0012./judge",
            // Shortened inet_aton forms with a numeric TLD label.
            "http://judge.123/judge",
            "http://foo.0x1/judge",
            // Single-integer / leading-zero octal / hex IPv4 spellings.
            "http://3221225994/judge",
            "http://0300.0000.0002.0012/judge",
            "http://0xc000020a/judge",
            // Root dot after an IPv6 bracket is a malformed bracket tail.
            "http://[::1]./judge",
            // IPv4-mapped / IPv4-compatible IPv6 embeddings.
            "http://[::ffff:192.0.2.10]/judge",
            "http://[::192.0.2.10]/judge",
            // Dot-structure violations introduced by the R4 hardening.
            "http://192.0.2.10../judge",
            "http://../judge",
            "http://.internal.example/judge",
            "http://foo..bar.example/judge",
            "http://[::1]../judge",
        ];
        for endpoint in reject {
            assert!(
                validate_http_judge_url(endpoint).is_err(),
                "R4 matrix: expected rejection for `{endpoint}`"
            );
        }

        // Ordinary DNS names (including hex-letter labels without a valid
        // numeric component) and a single root dot on a real FQDN MUST pass.
        let accept = [
            "https://abc1.cafe/judge",
            "https://dead1.beef/judge",
            "https://judge.spawn.internal./v1/ok",
            "https://judge.0xteam./v1/ok",
            "https://0xjudge/v1/ok",
            // Canonical public/documentation and LAN literals still pass.
            "http://192.0.2.10/judge",
            "http://10.20.30.40:8080/judge",
            "https://judge.spawn.internal/v1/bundle-size",
            // A root-dot FQDN with an explicit port.
            "https://judge.spawn.internal.:8443/v1/ok",
        ];
        for endpoint in accept {
            assert!(
                validate_http_judge_url(endpoint).is_ok(),
                "R4 matrix: expected acceptance for `{endpoint}`: {:?}",
                validate_http_judge_url(endpoint).err()
            );
        }
    }

    #[test]
    fn r4_numeric_ip_component_and_dot_normalization_units() {
        // Exact per-label predicate.
        assert!(is_numeric_ip_component("123"));
        assert!(is_numeric_ip_component("0"));
        assert!(is_numeric_ip_component("0x1"));
        assert!(is_numeric_ip_component("0Xc000020a"));
        assert!(is_numeric_ip_component("0x"));
        assert!(!is_numeric_ip_component(""));
        // Hex-prefixed labels with non-hex remainder are ordinary DNS words.
        assert!(!is_numeric_ip_component("0xteam"));
        assert!(!is_numeric_ip_component("0xjudge"));
        assert!(!is_numeric_ip_component("abc1"));
        assert!(!is_numeric_ip_component("cafe"));
        assert!(!is_numeric_ip_component("dead1"));
        assert!(!is_numeric_ip_component("x1"));

        // Host-level classification.
        assert!(looks_numeric_ip_literal("3221225994"));
        assert!(looks_numeric_ip_literal("0xc000020a"));
        assert!(looks_numeric_ip_literal("0300.0000.0002.0012"));
        assert!(looks_numeric_ip_literal("judge.123"));
        assert!(looks_numeric_ip_literal("foo.0x1"));
        assert!(looks_numeric_ip_literal("127.1"));
        assert!(!looks_numeric_ip_literal("abc1.cafe"));
        assert!(!looks_numeric_ip_literal("dead1.beef"));
        assert!(!looks_numeric_ip_literal("judge.0xteam"));
        assert!(!looks_numeric_ip_literal("0xjudge"));
        assert!(!looks_numeric_ip_literal("judge.spawn.internal"));

        // Dot normalization returns the stripped spelling + root-dot flag.
        let (dns, root_dot) = normalize_judge_host_dot("JUDGE.SPAWN.INTERNAL.").unwrap();
        assert_eq!(dns, "judge.spawn.internal");
        assert!(root_dot);
        let (dns, root_dot) = normalize_judge_host_dot("abc1.cafe").unwrap();
        assert_eq!(dns, "abc1.cafe");
        assert!(!root_dot);
        // A single-label FQDN with one root dot is structurally legal.
        let (dns, root_dot) = normalize_judge_host_dot("a.").unwrap();
        assert_eq!(dns, "a");
        assert!(root_dot);
        for bad in ["", ".", "..", "a..b", ".a", "a.."] {
            assert!(
                normalize_judge_host_dot(bad).is_err(),
                "expected dot-structure rejection for `{bad}`"
            );
        }
    }
}
