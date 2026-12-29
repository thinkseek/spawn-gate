//! Declarative TOML manifest compiler (`gate.toml` -> [`GatePipelineIr`]).
//!
//! Compiles a concise human-readable `gate.toml` manifest directly into the
//! canonical [`GatePipelineIr`], reusing 100% of the kernel's IR validation,
//! monotonic trust floor, DAG scheduler, policy combinators, and plugin
//! registry without duplicating scheduling, glob, or policy logic.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::path::Path;

use serde::Deserialize;
use thiserror::Error;

use super::ab::{AbPolicyConfig, PairedAbConfig};
use super::ir::{
    Concurrency, GatePipelineIr, IrError, MetricOp, PIPELINE_DOC_VERSION, PIPELINE_SCHEMA_VERSION,
    PluginDefIr, PolicyCombinatorIr, SandboxLevel, StageActionIr, StageDefIr, StageKind,
    TrustFloorIr, validate_identifier, validate_pipeline, validate_relative_safe_path,
};
use super::trust::PlatformTrustFloor;

/// The only accepted `gate.toml` schema identifier.
pub const MANIFEST_SCHEMA_V1: &str = "spawn.gate.v1";

/// Default per-stage timeout in seconds when omitted from `[[stage]]`.
pub const DEFAULT_STAGE_TIMEOUT_S: u64 = 300;

/// Trust-floor default mode applied when `[trust_floor]` omits fields in
/// `gate.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestTrustMode {
    /// Strict `pipeline-plan` / `pipeline-run` mode: omitted trust-floor fields
    /// default to [`PlatformTrustFloor::secure_default`].
    Strict,
    /// Ergonomic `spawn-gate verify` mode: omitted trust-floor fields default
    /// to [`PlatformTrustFloor::local_verify`].
    LocalVerify,
}

impl ManifestTrustMode {
    fn default_floor(self) -> PlatformTrustFloor {
        match self {
            Self::Strict => PlatformTrustFloor::secure_default(),
            Self::LocalVerify => PlatformTrustFloor::local_verify(),
        }
    }
}

/// Options controlling manifest compilation, profile/stage selection, and
/// change-trigger overrides.
#[derive(Debug, Clone, Copy)]
pub struct ManifestCompileOptions<'a> {
    /// Trust-floor default mode for omitted `[trust_floor]` fields.
    pub mode: ManifestTrustMode,
    /// Explicit profile override (falls back to `manifest.default_profile`).
    pub profile: Option<&'a str>,
    /// Optional explicit stage subset; transitive `depends_on` prerequisites
    /// are pulled in automatically.
    pub only: &'a [String],
    /// When `true`, clears `when_changed` on every selected stage so all
    /// selected stages run unconditionally.
    pub run_all: bool,
}

impl<'a> ManifestCompileOptions<'a> {
    /// Strict defaults (`pipeline-plan` / `pipeline-run`), no profile/only
    /// filter, change triggers preserved.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            mode: ManifestTrustMode::Strict,
            profile: None,
            only: &[],
            run_all: false,
        }
    }

    /// Local verification defaults (`spawn-gate verify`).
    #[must_use]
    pub const fn local_verify(profile: Option<&'a str>, only: &'a [String], run_all: bool) -> Self {
        Self {
            mode: ManifestTrustMode::LocalVerify,
            profile,
            only,
            run_all,
        }
    }
}

/// Errors returned when parsing or compiling a `gate.toml` manifest.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ManifestError {
    /// TOML syntax or schema mismatch (`deny_unknown_fields`).
    #[error("invalid manifest TOML: {0}")]
    Toml(String),
    /// Unsupported `schema` header.
    #[error("manifest `schema` must be `{MANIFEST_SCHEMA_V1}` (got `{0}`)")]
    Schema(String),
    /// Stage action was missing, ambiguous (>1 action key), or malformed.
    #[error("stage `{stage}` action invalid: {detail}")]
    StageAction {
        /// Owning stage id.
        stage: String,
        /// Reason the action was rejected.
        detail: String,
    },
    /// Invalid profile identifier or selection error.
    #[error("manifest selection error: {0}")]
    Selection(String),
    /// A selected stage depends on a missing or profile-excluded stage.
    #[error("stage `{stage}` depends on `{dependency}`: {detail}")]
    Dependency {
        /// Dependent stage id.
        stage: String,
        /// Missing or excluded prerequisite id.
        dependency: String,
        /// Explanation.
        detail: String,
    },
    /// Canonical IR validation failure.
    #[error(transparent)]
    Ir(#[from] IrError),
}

// ---------------------------------------------------------------------------
// Strict TOML DTOs (`#[serde(deny_unknown_fields)]`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GateManifestDto {
    schema: String,
    pipeline: String,
    default_profile: Option<String>,
    trust_floor: Option<TrustFloorManifestDto>,
    /// Optional native declarative A/B policy configuration.
    ab_policy: Option<AbPolicyConfig>,
    #[serde(default)]
    plugin: Vec<PluginDefIr>,
    #[serde(default)]
    stage: Vec<StageManifestDto>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrustFloorManifestDto {
    protected_paths: Option<Vec<String>>,
    min_sandbox: Option<SandboxLevel>,
    require_static_audit: Option<bool>,
    forbid_empty_tests: Option<bool>,
    max_timeout_s: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MetricGuardManifestDto {
    metric: String,
    op: MetricOp,
    value: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct QuorumManifestDto {
    required: u64,
    stages: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StageManifestDto {
    id: String,
    kind: Option<StageKind>,
    #[serde(default)]
    profiles: Vec<String>,
    #[serde(default, alias = "deps")]
    depends_on: Vec<String>,
    #[serde(default)]
    when_changed: Vec<String>,
    concurrency: Option<Concurrency>,
    sandbox: Option<SandboxLevel>,
    timeout_s: Option<u64>,
    #[serde(default)]
    cache_inputs: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    cmd: Option<Vec<String>>,
    scenario: Option<String>,
    builtin: Option<String>,
    plugin: Option<String>,
    args: Option<Vec<String>>,
    retry_on_flake: Option<u64>,
    pass_k_of_n: Option<[u64; 2]>,
    red_before_green: Option<bool>,
    metric_guard: Option<MetricGuardManifestDto>,
    quorum: Option<QuorumManifestDto>,
    /// Optional paired A/B tuning configuration (benchmark `cmd` stages only).
    paired_ab: Option<PairedAbConfig>,
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

/// Parse and compile a `gate.toml` document into a validated [`GatePipelineIr`].
pub fn compile_manifest(
    toml_text: &str,
    opts: &ManifestCompileOptions<'_>,
) -> Result<GatePipelineIr, ManifestError> {
    let manifest = parse_manifest_dto(toml_text)?;
    compile_manifest_from_dto(&manifest, opts)
}

/// Parse a `gate.toml` document ONCE and produce both the compiled
/// [`GatePipelineIr`] and the selection-independent [`ManifestPolicySnapshot`].
pub(crate) fn compile_manifest_with_snapshot(
    toml_text: &str,
    opts: &ManifestCompileOptions<'_>,
) -> Result<(GatePipelineIr, ManifestPolicySnapshot), ManifestError> {
    let manifest = parse_manifest_dto(toml_text)?;
    let ir = compile_manifest_from_dto(&manifest, opts)?;
    let trust_floor = resolve_trust_floor(manifest.trust_floor.as_ref(), opts.mode);
    let stages = build_stage_contracts(&manifest, &trust_floor)?;
    let snapshot = ManifestPolicySnapshot {
        ab_policy: manifest.ab_policy,
        trust_floor,
        stages,
        default_profile: manifest.default_profile,
        plugins: manifest.plugin,
    };
    Ok((ir, snapshot))
}

fn compile_manifest_from_dto(
    manifest: &GateManifestDto,
    opts: &ManifestCompileOptions<'_>,
) -> Result<GatePipelineIr, ManifestError> {
    validate_identifier(&manifest.pipeline, "pipeline name")?;
    if let Some(default_profile) = &manifest.default_profile {
        validate_identifier(default_profile, "default_profile")?;
    }
    if let Some(profile) = opts.profile {
        validate_identifier(profile, "profile")?;
    }
    if manifest.stage.is_empty() {
        return Err(IrError::Field {
            field: "stage".to_string(),
            detail: "manifest must declare at least one [[stage]]".to_string(),
        }
        .into());
    }

    // Index all declared stages up front so duplicate ids or malformed profile
    // names fail closed even when filtered out.
    let mut index_by_id: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, stage) in manifest.stage.iter().enumerate() {
        validate_identifier(&stage.id, "stage id")?;
        if index_by_id.insert(stage.id.as_str(), idx).is_some() {
            return Err(IrError::Field {
                field: "stage".to_string(),
                detail: format!("duplicate stage id `{}`", stage.id),
            }
            .into());
        }
        for profile in &stage.profiles {
            validate_identifier(profile, "stage profile")?;
        }
    }

    let trust_floor = resolve_trust_floor(manifest.trust_floor.as_ref(), opts.mode);
    let active_profile = opts.profile.or(manifest.default_profile.as_deref());
    let selected_indices = select_stages(&manifest.stage, &index_by_id, active_profile, opts.only)?;

    let mut stages = Vec::with_capacity(selected_indices.len());
    for idx in &selected_indices {
        stages.push(compile_stage(
            &manifest.stage[*idx],
            trust_floor.min_sandbox,
            opts.run_all,
        )?);
    }

    let topo_order = compute_topo_order(&stages)?;

    let ir = GatePipelineIr {
        schema_version: PIPELINE_SCHEMA_VERSION,
        name: manifest.pipeline.clone(),
        version: PIPELINE_DOC_VERSION,
        trust_floor,
        plugins: manifest.plugin.clone(),
        policies: BTreeMap::new(),
        stages,
        topo_order,
        ab_policy: manifest.ab_policy.clone(),
    };
    validate_pipeline(&ir)?;
    Ok(ir)
}

/// Convenience: read and compile a `gate.toml` manifest from disk.
pub fn compile_manifest_file(
    path: &Path,
    opts: &ManifestCompileOptions<'_>,
) -> Result<GatePipelineIr, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("read manifest {}: {err}", path.display()))?;
    compile_manifest(&text, opts).map_err(|err| err.to_string())
}

/// One stage's base-anchored contract from a manifest declaration.
///
/// Captures both the raw profile selector (not carried on [`StageDefIr`]) and
/// the compiled stage definition so a candidate manifest can be compared
/// against a base ref's stage graph without trusting the candidate verbatim.
#[derive(Debug, Clone, PartialEq)]
pub struct ManifestStageContract {
    /// Stage id.
    pub id: String,
    /// Declared profiles (empty means selected by every profile).
    pub profiles: Vec<String>,
    /// Compiled stage definition with its sandbox resolved against the floor.
    pub stage: StageDefIr,
}

/// Projection of a manifest's `[ab_policy]`, resolved `[trust_floor]`, and
/// base-anchored stage contracts.
///
/// Used to load a base ref's `gate.toml` without compiling its stage graph
/// against the candidate CLI's `--profile`/`--only` selection.
#[derive(Debug, Clone, PartialEq)]
pub struct ManifestPolicySnapshot {
    /// Base-ref `[ab_policy]` declaration, if present.
    pub ab_policy: Option<AbPolicyConfig>,
    /// Base-ref trust floor resolved with the supplied mode's defaults.
    pub trust_floor: TrustFloorIr,
    /// Base-ref stage definitions (all declared stages, selection-independent).
    pub stages: Vec<ManifestStageContract>,
    /// Base-ref `default_profile` selector, if declared.
    pub default_profile: Option<String>,
    /// Base-ref `[[plugin]]` declarations (base-anchored by name).
    pub plugins: Vec<PluginDefIr>,
}

/// Parse a manifest TOML document into its strict DTO after schema validation.
fn parse_manifest_dto(toml_text: &str) -> Result<GateManifestDto, ManifestError> {
    let manifest: GateManifestDto =
        toml::from_str(toml_text).map_err(|err| ManifestError::Toml(err.to_string()))?;
    if manifest.schema != MANIFEST_SCHEMA_V1 {
        return Err(ManifestError::Schema(manifest.schema));
    }
    if let Some(ab_policy) = &manifest.ab_policy {
        ab_policy.validate().map_err(|detail| {
            ManifestError::Ir(IrError::Field {
                field: "ab_policy".to_string(),
                detail,
            })
        })?;
    }
    Ok(manifest)
}

/// Compile every declared stage of `manifest` into a base-anchored contract.
fn build_stage_contracts(
    manifest: &GateManifestDto,
    trust_floor: &TrustFloorIr,
) -> Result<Vec<ManifestStageContract>, ManifestError> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut contracts = Vec::with_capacity(manifest.stage.len());
    for stage in &manifest.stage {
        validate_identifier(&stage.id, "stage id")?;
        if !seen.insert(stage.id.as_str()) {
            return Err(IrError::Field {
                field: "stage".to_string(),
                detail: format!("duplicate stage id `{}`", stage.id),
            }
            .into());
        }
        for profile in &stage.profiles {
            validate_identifier(profile, "stage profile")?;
        }
        let compiled = compile_stage(stage, trust_floor.min_sandbox, false)?;
        contracts.push(ManifestStageContract {
            id: stage.id.clone(),
            profiles: stage.profiles.clone(),
            stage: compiled,
        });
    }
    Ok(contracts)
}

/// Parse only the policy/trust/stage contract projection of a manifest TOML
/// document.
pub fn parse_manifest_policy_snapshot(
    toml_text: &str,
    mode: ManifestTrustMode,
) -> Result<ManifestPolicySnapshot, ManifestError> {
    let manifest = parse_manifest_dto(toml_text)?;
    let trust_floor = resolve_trust_floor(manifest.trust_floor.as_ref(), mode);
    let stages = build_stage_contracts(&manifest, &trust_floor)?;
    Ok(ManifestPolicySnapshot {
        ab_policy: manifest.ab_policy,
        trust_floor,
        stages,
        default_profile: manifest.default_profile,
        plugins: manifest.plugin,
    })
}

/// List the stage ids declared with `paired_ab` in the full manifest,
/// regardless of profile/`--only` selection. Used to fail closed when a
/// paired benchmark stage is excluded from the compiled IR.
pub fn parse_manifest_paired_stage_ids(toml_text: &str) -> Result<Vec<String>, ManifestError> {
    let manifest = parse_manifest_dto(toml_text)?;
    Ok(manifest
        .stage
        .iter()
        .filter(|stage| stage.paired_ab.is_some())
        .map(|stage| stage.id.clone())
        .collect())
}

/// Enforce base-anchored stage contracts between a base manifest and the
/// candidate manifest.
///
/// Every base-defined stage must remain present with an equal-or-stronger
/// contract: the candidate may not remove a base stage, replace its
/// action/cmd/kind, drop profiles/dependencies/triggers, weaken its sandbox,
/// raise its timeout, or alter its `paired_ab` configuration/thresholds.
/// New candidate stages are allowed (additive strengthening).
///
/// # Errors
///
/// Returns every detected contract violation as a human-readable message.
pub fn validate_base_anchored_stage_contracts(
    base: &[ManifestStageContract],
    candidate: &[ManifestStageContract],
) -> Result<(), Vec<String>> {
    let mut violations = Vec::new();
    for base_contract in base {
        let Some(cand) = candidate
            .iter()
            .find(|contract| contract.id == base_contract.id)
        else {
            violations.push(format!(
                "base-defined stage `{}` is missing from candidate manifest",
                base_contract.id
            ));
            continue;
        };
        validate_one_stage_contract(base_contract, cand, &mut violations);
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

/// Enforce every base-anchored manifest contract between a base snapshot and
/// the candidate snapshot: stage contracts, `default_profile`, and plugins
/// referenced by base stages.
///
/// `explicit_selection` is true when the operator supplied `--profile` or
/// `--only`; even then a changed `default_profile` is rejected, while the
/// default-profile stage membership check only applies when no explicit
/// selection override was given.
pub fn validate_base_anchored_manifest_snapshot(
    base: &ManifestPolicySnapshot,
    candidate: &ManifestPolicySnapshot,
    explicit_selection: bool,
) -> Result<(), Vec<String>> {
    let mut violations =
        match validate_base_anchored_stage_contracts(&base.stages, &candidate.stages) {
            Ok(()) => Vec::new(),
            Err(errors) => errors,
        };

    // Base-anchored quorum integrity: a candidate-added stage must never be
    // able to reference a base stage in a `quorum` combinator. Otherwise a
    // candidate could add an aggregator (for example `required = 1` over one
    // failing base stage plus a passing stage) and excuse the base stage's
    // rejection without altering any base-anchored stage contract.
    let base_stage_ids: BTreeSet<&str> = base.stages.iter().map(|c| c.id.as_str()).collect();
    for cand_contract in &candidate.stages {
        if base_stage_ids.contains(cand_contract.id.as_str()) {
            continue;
        }
        for combinator in &cand_contract.stage.policy {
            if let PolicyCombinatorIr::Quorum { stages, .. } = combinator {
                for member in stages {
                    if base_stage_ids.contains(member.as_str()) {
                        violations.push(format!(
                            "candidate-added stage `{}` quorum references base stage `{member}`",
                            cand_contract.id
                        ));
                    }
                }
            }
        }
    }

    if candidate.default_profile != base.default_profile {
        violations.push(format!(
            "manifest changed default_profile from {} to {}",
            format_profile_option(base.default_profile.as_deref()),
            format_profile_option(candidate.default_profile.as_deref())
        ));
    }
    if !explicit_selection {
        for base_contract in &base.stages {
            if !contract_matches_profile(base_contract, base.default_profile.as_deref()) {
                continue;
            }
            let Some(cand_contract) = candidate
                .stages
                .iter()
                .find(|contract| contract.id == base_contract.id)
            else {
                // The missing-stage violation is emitted by the stage
                // contract check above.
                continue;
            };
            if !contract_matches_profile(cand_contract, candidate.default_profile.as_deref()) {
                violations.push(format!(
                    "base-defined stage `{}` is no longer selected by the default profile",
                    base_contract.id
                ));
            }
        }
    }

    // Base-anchor every plugin definition referenced by a base stage.
    let mut referenced: BTreeSet<&str> = BTreeSet::new();
    for contract in &base.stages {
        if let StageActionIr::Plugin { plugin, .. } = &contract.stage.action {
            referenced.insert(plugin.as_str());
        }
    }
    for plugin_name in referenced {
        let Some(base_def) = base.plugins.iter().find(|p| p.name == plugin_name) else {
            continue;
        };
        let Some(cand_def) = candidate.plugins.iter().find(|p| p.name == plugin_name) else {
            violations.push(format!(
                "base-defined plugin `{plugin_name}` is missing from candidate manifest"
            ));
            continue;
        };
        if cand_def.kind != base_def.kind {
            violations.push(format!(
                "plugin `{plugin_name}` changed kind from `{}` to `{}`",
                base_def.kind.as_wire(),
                cand_def.kind.as_wire()
            ));
        }
        if cand_def.entrypoint != base_def.entrypoint {
            violations.push(format!("plugin `{plugin_name}` changed its entrypoint"));
        }
        if cand_def.sha256 != base_def.sha256 {
            violations.push(format!("plugin `{plugin_name}` changed its sha256 pin"));
        }
        if cand_def.capabilities != base_def.capabilities {
            violations.push(format!("plugin `{plugin_name}` changed its capabilities"));
        }
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

fn format_profile_option(profile: Option<&str>) -> String {
    match profile {
        Some(profile) => format!("`{profile}`"),
        None => "<none>".to_string(),
    }
}

fn contract_matches_profile(
    contract: &ManifestStageContract,
    active_profile: Option<&str>,
) -> bool {
    match active_profile {
        None => true,
        Some(_) if contract.profiles.is_empty() => true,
        Some(profile) => contract.profiles.iter().any(|p| p == profile),
    }
}

fn validate_one_stage_contract(
    base: &ManifestStageContract,
    cand: &ManifestStageContract,
    violations: &mut Vec<String>,
) {
    let id = &base.id;
    if cand.stage.kind != base.stage.kind {
        violations.push(format!(
            "stage `{id}` changed kind from `{}` to `{}`",
            base.stage.kind.as_wire(),
            cand.stage.kind.as_wire()
        ));
    }
    if cand.stage.action != base.stage.action {
        violations.push(format!("stage `{id}` replaced its action/cmd declaration"));
    }
    let base_profiles: BTreeSet<&str> = base.profiles.iter().map(String::as_str).collect();
    let cand_profiles: BTreeSet<&str> = cand.profiles.iter().map(String::as_str).collect();
    if base_profiles != cand_profiles {
        violations.push(format!("stage `{id}` altered its profile selection"));
    }
    let base_deps: BTreeSet<&str> = base.stage.depends_on.iter().map(String::as_str).collect();
    let cand_deps: BTreeSet<&str> = cand.stage.depends_on.iter().map(String::as_str).collect();
    if !base_deps.is_subset(&cand_deps) {
        violations.push(format!("stage `{id}` dropped a base dependency"));
    }
    let base_triggers: BTreeSet<&str> =
        base.stage.when_changed.iter().map(String::as_str).collect();
    let cand_triggers: BTreeSet<&str> =
        cand.stage.when_changed.iter().map(String::as_str).collect();
    if base_triggers != cand_triggers {
        violations.push(format!("stage `{id}` altered its when_changed triggers"));
    }
    if cand.stage.sandbox.strength() < base.stage.sandbox.strength() {
        violations.push(format!(
            "stage `{id}` weakened sandbox from `{}` to `{}`",
            base.stage.sandbox, cand.stage.sandbox
        ));
    }
    if cand.stage.timeout_s > base.stage.timeout_s {
        violations.push(format!(
            "stage `{id}` raised timeout_s from {} to {}",
            base.stage.timeout_s, cand.stage.timeout_s
        ));
    }
    if cand.stage.env != base.stage.env {
        violations.push(format!("stage `{id}` altered its env declarations"));
    }
    if cand.stage.policy != base.stage.policy {
        violations.push(format!("stage `{id}` altered its policy combinators"));
    }
    if cand.stage.paired_ab != base.stage.paired_ab {
        violations.push(format!(
            "stage `{id}` altered its paired_ab configuration/thresholds"
        ));
    }
    if cand.stage.concurrency != base.stage.concurrency {
        violations.push(format!(
            "stage `{id}` changed concurrency from `{}` to `{}`",
            base.stage.concurrency.as_wire(),
            cand.stage.concurrency.as_wire()
        ));
    }
    if cand.stage.cache_inputs != base.stage.cache_inputs {
        violations.push(format!("stage `{id}` altered its cache_inputs"));
    }
}

fn resolve_trust_floor(
    raw: Option<&TrustFloorManifestDto>,
    mode: ManifestTrustMode,
) -> TrustFloorIr {
    let base = mode.default_floor();
    let mut floor = match raw {
        None => TrustFloorIr {
            protected_paths: base.protected_paths,
            min_sandbox: base.min_sandbox,
            require_static_audit: base.require_static_audit,
            forbid_empty_tests: base.forbid_empty_tests,
            max_timeout_s: base.max_timeout_s,
        },
        Some(raw) => TrustFloorIr {
            protected_paths: raw.protected_paths.clone().unwrap_or(base.protected_paths),
            min_sandbox: raw.min_sandbox.unwrap_or(base.min_sandbox),
            require_static_audit: raw
                .require_static_audit
                .unwrap_or(base.require_static_audit),
            forbid_empty_tests: raw.forbid_empty_tests.unwrap_or(base.forbid_empty_tests),
            max_timeout_s: raw.max_timeout_s.unwrap_or(base.max_timeout_s),
        },
    };
    // Protected paths explicitly declared by the manifest (or present under
    // the local-verify defaults) can only be enforced by a static-audit
    // anchor stage; requiring one closes the path where a manifest drops the
    // audit stage while keeping protected_paths. Strict-mode secure defaults
    // remain governed by the operator platform floor so a matching loose
    // platform floor can still opt out when the manifest never declared
    // protected paths itself.
    let explicit_nonempty = raw
        .and_then(|raw| raw.protected_paths.as_deref())
        .is_some_and(|paths| !paths.is_empty());
    if explicit_nonempty
        || (matches!(mode, ManifestTrustMode::LocalVerify) && !floor.protected_paths.is_empty())
    {
        floor.require_static_audit = true;
    }
    floor
}

fn stage_matches_profile(stage: &StageManifestDto, active_profile: Option<&str>) -> bool {
    match active_profile {
        None => true,
        Some(_) if stage.profiles.is_empty() => true,
        Some(profile) => stage.profiles.iter().any(|p| p == profile),
    }
}

/// Select stages matching `active_profile` (and `only` when non-empty) and pull
/// in their transitive `depends_on` closure. Fails closed if any `--only` id is
/// unknown, if the selected set is empty, or if any selected stage depends on a
/// missing or profile-excluded stage.
fn select_stages(
    all_stages: &[StageManifestDto],
    index_by_id: &BTreeMap<&str, usize>,
    active_profile: Option<&str>,
    only: &[String],
) -> Result<Vec<usize>, ManifestError> {
    for id in only {
        if !index_by_id.contains_key(id.as_str()) {
            return Err(ManifestError::Selection(format!(
                "unknown stage `{id}` in --only"
            )));
        }
    }

    let mut selected: BTreeSet<usize> = BTreeSet::new();
    let mut stack: Vec<usize> = Vec::new();

    if only.is_empty() {
        for (idx, stage) in all_stages.iter().enumerate() {
            if stage_matches_profile(stage, active_profile) && selected.insert(idx) {
                stack.push(idx);
            }
        }
    } else {
        for id in only {
            let idx = index_by_id[id.as_str()];
            let stage = &all_stages[idx];
            if !stage_matches_profile(stage, active_profile) {
                let profile_name = active_profile.unwrap_or("<none>");
                return Err(ManifestError::Selection(format!(
                    "stage `{id}` in --only is excluded by active profile `{profile_name}`"
                )));
            }
            if selected.insert(idx) {
                stack.push(idx);
            }
        }
    }

    if selected.is_empty() {
        return Err(ManifestError::Selection(match active_profile {
            Some(profile) => format!("no stages matched profile `{profile}`"),
            None => "no stages selected".to_string(),
        }));
    }

    while let Some(idx) = stack.pop() {
        let stage = &all_stages[idx];
        for dep in &stage.depends_on {
            let Some(&dep_idx) = index_by_id.get(dep.as_str()) else {
                return Err(ManifestError::Dependency {
                    stage: stage.id.clone(),
                    dependency: dep.clone(),
                    detail: "dependency does not exist in manifest".to_string(),
                });
            };
            let dep_stage = &all_stages[dep_idx];
            if !stage_matches_profile(dep_stage, active_profile) {
                let profile_name = active_profile.unwrap_or("<none>");
                return Err(ManifestError::Dependency {
                    stage: stage.id.clone(),
                    dependency: dep.clone(),
                    detail: format!("dependency is excluded by active profile `{profile_name}`"),
                });
            }
            if selected.insert(dep_idx) {
                stack.push(dep_idx);
            }
        }
    }

    Ok(selected.into_iter().collect())
}

fn compile_stage(
    dto: &StageManifestDto,
    default_sandbox: SandboxLevel,
    run_all: bool,
) -> Result<StageDefIr, ManifestError> {
    let action = compile_stage_action(dto)?;
    let kind = dto.kind.unwrap_or(StageKind::Scenario);
    if let Some(paired) = &dto.paired_ab {
        if kind != StageKind::Benchmark {
            return Err(ManifestError::StageAction {
                stage: dto.id.clone(),
                detail: "`paired_ab` is only allowed on a stage with `kind = \"benchmark\"`"
                    .to_string(),
            });
        }
        if !matches!(action, StageActionIr::Command { .. }) {
            return Err(ManifestError::StageAction {
                stage: dto.id.clone(),
                detail: "`paired_ab` requires a `cmd` argv action (not scenario/plugin/builtin)"
                    .to_string(),
            });
        }
        paired.validate().map_err(|detail| {
            ManifestError::Ir(IrError::Field {
                field: format!("stage `{}` paired_ab", dto.id),
                detail,
            })
        })?;
    }
    let mut policy = Vec::new();
    if let Some(max_retries) = dto.retry_on_flake {
        policy.push(PolicyCombinatorIr::RetryOnFlake { max_retries });
    }
    if let Some([k, n]) = dto.pass_k_of_n {
        policy.push(PolicyCombinatorIr::PassKOfN { k, n });
    }
    if dto.red_before_green == Some(true) {
        policy.push(PolicyCombinatorIr::RedBeforeGreen);
    }
    if let Some(mg) = &dto.metric_guard {
        policy.push(PolicyCombinatorIr::MetricGuard {
            metric: mg.metric.clone(),
            op: mg.op,
            value: mg.value,
        });
    }
    if let Some(q) = &dto.quorum {
        policy.push(PolicyCombinatorIr::Quorum {
            required: q.required,
            stages: q.stages.clone(),
        });
    }

    Ok(StageDefIr {
        id: dto.id.clone(),
        kind,
        depends_on: dto.depends_on.clone(),
        when_changed: if run_all {
            Vec::new()
        } else {
            dto.when_changed.clone()
        },
        sandbox: dto.sandbox.unwrap_or(default_sandbox),
        timeout_s: dto.timeout_s.unwrap_or(DEFAULT_STAGE_TIMEOUT_S),
        concurrency: dto.concurrency.unwrap_or(Concurrency::Parallel),
        cache_inputs: dto.cache_inputs.clone(),
        env: dto.env.clone(),
        action,
        policy,
        paired_ab: dto.paired_ab.clone(),
    })
}

fn compile_stage_action(dto: &StageManifestDto) -> Result<StageActionIr, ManifestError> {
    let action_count = usize::from(dto.cmd.is_some())
        + usize::from(dto.scenario.is_some())
        + usize::from(dto.builtin.is_some())
        + usize::from(dto.plugin.is_some());

    if action_count != 1 {
        return Err(ManifestError::StageAction {
            stage: dto.id.clone(),
            detail: format!(
                "stage must declare exactly one of `cmd`, `scenario`, `builtin`, or `plugin` \
                 (found {action_count})"
            ),
        });
    }
    if dto.args.is_some() && dto.plugin.is_none() {
        return Err(ManifestError::StageAction {
            stage: dto.id.clone(),
            detail: "`args` is only valid alongside `plugin`".to_string(),
        });
    }

    if let Some(argv) = &dto.cmd {
        if argv.is_empty() {
            return Err(ManifestError::StageAction {
                stage: dto.id.clone(),
                detail: "`cmd` argv must be non-empty".to_string(),
            });
        }
        if argv.iter().any(|a| a.contains('\0')) {
            return Err(ManifestError::StageAction {
                stage: dto.id.clone(),
                detail: "`cmd` argv elements must not contain NUL bytes".to_string(),
            });
        }
        return Ok(StageActionIr::Command { argv: argv.clone() });
    }

    if let Some(path) = &dto.scenario {
        validate_relative_safe_path(path)?;
        return Ok(StageActionIr::Scenario { path: path.clone() });
    }

    if let Some(name) = &dto.builtin {
        if !matches!(name.as_str(), "static_audit" | "pass" | "fail") {
            return Err(ManifestError::StageAction {
                stage: dto.id.clone(),
                detail: format!(
                    "expected `builtin` to be `static_audit`, `pass`, or `fail`, got `{name}`"
                ),
            });
        }
        return Ok(StageActionIr::Builtin { name: name.clone() });
    }

    let plugin = dto
        .plugin
        .as_ref()
        .expect("action_count == 1 guarantees plugin is Some");
    if plugin.is_empty() {
        return Err(ManifestError::StageAction {
            stage: dto.id.clone(),
            detail: "`plugin` name must be non-empty".to_string(),
        });
    }
    let args = dto.args.clone().unwrap_or_default();
    if args.iter().any(|a| a.contains('\0')) {
        return Err(ManifestError::StageAction {
            stage: dto.id.clone(),
            detail: "plugin `args` must not contain NUL bytes".to_string(),
        });
    }
    Ok(StageActionIr::Plugin {
        plugin: plugin.clone(),
        args,
    })
}

/// Deterministic Kahn's topological sort with manifest declaration-order
/// tie-breaking.
fn compute_topo_order(stages: &[StageDefIr]) -> Result<Vec<String>, ManifestError> {
    let idx_by_id: BTreeMap<&str, usize> = stages
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id.as_str(), i))
        .collect();

    let mut in_degree = vec![0usize; stages.len()];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); stages.len()];

    for (idx, stage) in stages.iter().enumerate() {
        let mut seen_deps: BTreeSet<usize> = BTreeSet::new();
        for dep in &stage.depends_on {
            if dep == &stage.id {
                return Err(IrError::Dag(format!("stage `{}` depends on itself", stage.id)).into());
            }
            let Some(&dep_idx) = idx_by_id.get(dep.as_str()) else {
                return Err(IrError::Dag(format!(
                    "stage `{}` depends on unknown stage `{dep}`",
                    stage.id
                ))
                .into());
            };
            if seen_deps.insert(dep_idx) {
                dependents[dep_idx].push(idx);
                in_degree[idx] += 1;
            }
        }
    }

    let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse(idx));
        }
    }

    let mut order = Vec::with_capacity(stages.len());
    while let Some(Reverse(idx)) = ready.pop() {
        order.push(stages[idx].id.clone());
        for &next in &dependents[idx] {
            in_degree[next] -= 1;
            if in_degree[next] == 0 {
                ready.push(Reverse(next));
            }
        }
    }

    if order.len() != stages.len() {
        let cyclic: Vec<&str> = stages
            .iter()
            .enumerate()
            .filter(|(idx, _)| in_degree[*idx] > 0)
            .map(|(_, s)| s.id.as_str())
            .collect();
        return Err(IrError::Dag(format!(
            "dependency cycle involving stages: {}",
            cyclic.join(", ")
        ))
        .into());
    }

    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_TOML: &str = r#"
schema = "spawn.gate.v1"
pipeline = "demo-verify"
default_profile = "quick"

[[stage]]
id = "fmt"
kind = "static_audit"
cmd = ["cargo", "fmt", "--all", "--", "--check"]

[[stage]]
id = "clippy"
kind = "build"
deps = ["fmt"]
profiles = ["quick", "full"]
when_changed = ["crates/**", "Cargo.toml"]
cmd = ["cargo", "clippy", "--workspace"]
retry_on_flake = 2

[[stage]]
id = "bench"
kind = "benchmark"
depends_on = ["clippy"]
profiles = ["full"]
concurrency = "serial"
timeout_s = 600
cmd = ["cargo", "bench"]
metric_guard = { metric = "p99_ms", op = "le", value = 60.0 }
"#;

    #[test]
    fn compiles_default_profile_and_preserves_deps_alias() {
        let ir = compile_manifest(
            SAMPLE_TOML,
            &ManifestCompileOptions::local_verify(None, &[], false),
        )
        .expect("compile quick profile");
        assert_eq!(ir.name, "demo-verify");
        assert_eq!(ir.topo_order, vec!["fmt", "clippy"]);
        assert_eq!(ir.trust_floor.min_sandbox, SandboxLevel::None);
        assert!(!ir.trust_floor.require_static_audit);
        assert_eq!(ir.stages[0].sandbox, SandboxLevel::None);
        assert_eq!(ir.stages[0].timeout_s, DEFAULT_STAGE_TIMEOUT_S);
        assert_eq!(ir.stages[1].depends_on, vec!["fmt"]);
        assert_eq!(
            ir.stages[1].policy,
            vec![PolicyCombinatorIr::RetryOnFlake { max_retries: 2 }]
        );
    }

    #[test]
    fn compiles_explicit_profile_only_pulls_transitive_deps_and_run_all() {
        let only = vec!["bench".to_string()];
        let ir = compile_manifest(
            SAMPLE_TOML,
            &ManifestCompileOptions::local_verify(Some("full"), &only, true),
        )
        .expect("compile bench with transitive closure");
        assert_eq!(ir.topo_order, vec!["fmt", "clippy", "bench"]);
        // run_all clears when_changed on all selected stages
        assert!(ir.stages.iter().all(|s| s.when_changed.is_empty()));
        assert_eq!(ir.stages[2].concurrency, Concurrency::Serial);
        assert_eq!(ir.stages[2].timeout_s, 600);
        assert_eq!(
            ir.stages[2].policy,
            vec![PolicyCombinatorIr::MetricGuard {
                metric: "p99_ms".to_string(),
                op: MetricOp::Le,
                value: 60.0,
            }]
        );
    }

    #[test]
    fn rejects_invalid_schema_unknown_fields_and_ambiguous_actions() {
        let bad_schema = r#"
schema = "spawn.gate.v2"
pipeline = "p"
[[stage]]
id = "s"
builtin = "pass"
"#;
        assert!(matches!(
            compile_manifest(bad_schema, &ManifestCompileOptions::strict()),
            Err(ManifestError::Schema(_))
        ));

        let unknown_field = r#"
schema = "spawn.gate.v1"
pipeline = "p"
extra_bogus = true
[[stage]]
id = "s"
builtin = "pass"
"#;
        assert!(matches!(
            compile_manifest(unknown_field, &ManifestCompileOptions::strict()),
            Err(ManifestError::Toml(_))
        ));

        let two_actions = r#"
schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "s"
cmd = ["true"]
builtin = "pass"
"#;
        assert!(matches!(
            compile_manifest(two_actions, &ManifestCompileOptions::strict()),
            Err(ManifestError::StageAction { .. })
        ));

        let zero_actions = r#"
schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "s"
"#;
        assert!(matches!(
            compile_manifest(zero_actions, &ManifestCompileOptions::strict()),
            Err(ManifestError::StageAction { .. })
        ));

        let args_without_plugin = r#"
schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "s"
cmd = ["true"]
args = ["x"]
"#;
        assert!(matches!(
            compile_manifest(args_without_plugin, &ManifestCompileOptions::strict()),
            Err(ManifestError::StageAction { .. })
        ));
    }

    #[test]
    fn rejects_cycle_excluded_dependency_and_unknown_only() {
        let cyclic = r#"
schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "a"
depends_on = ["b"]
builtin = "pass"
[[stage]]
id = "b"
depends_on = ["a"]
builtin = "pass"
"#;
        assert!(matches!(
            compile_manifest(cyclic, &ManifestCompileOptions::strict()),
            Err(ManifestError::Ir(IrError::Dag(_)))
        ));

        let excluded_dep = r#"
schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "a"
profiles = ["full"]
builtin = "pass"
[[stage]]
id = "b"
profiles = ["quick"]
depends_on = ["a"]
builtin = "pass"
"#;
        assert!(matches!(
            compile_manifest(
                excluded_dep,
                &ManifestCompileOptions::local_verify(Some("quick"), &[], false)
            ),
            Err(ManifestError::Dependency { .. })
        ));

        let unknown_only = vec!["does_not_exist".to_string()];
        assert!(matches!(
            compile_manifest(
                SAMPLE_TOML,
                &ManifestCompileOptions::local_verify(None, &unknown_only, false)
            ),
            Err(ManifestError::Selection(_))
        ));
    }

    #[test]
    fn strict_mode_defaults_match_secure_default() {
        let minimal = r#"
schema = "spawn.gate.v1"
pipeline = "strict-p"
[[stage]]
id = "audit"
kind = "static_audit"
builtin = "static_audit"
[[stage]]
id = "check"
depends_on = ["audit"]
cmd = ["true"]
"#;
        let ir = compile_manifest(minimal, &ManifestCompileOptions::strict())
            .expect("compile strict manifest");
        let secure = PlatformTrustFloor::secure_default();
        assert_eq!(ir.trust_floor.min_sandbox, secure.min_sandbox);
        assert_eq!(
            ir.trust_floor.require_static_audit,
            secure.require_static_audit
        );
        assert_eq!(ir.trust_floor.forbid_empty_tests, secure.forbid_empty_tests);
        assert_eq!(ir.trust_floor.max_timeout_s, secure.max_timeout_s);
        assert_eq!(ir.trust_floor.protected_paths, secure.protected_paths);
        assert_eq!(ir.stages[0].sandbox, SandboxLevel::Strict);
    }

    #[test]
    fn compiles_quorum_pass_k_of_n_red_before_green_and_plugin() {
        let full = r#"
schema = "spawn.gate.v1"
pipeline = "advanced"

[[plugin]]
name = "lint"
kind = "executable"
entrypoint = "lint.sh"

[[stage]]
id = "a"
plugin = "lint"
args = ["--strict"]
pass_k_of_n = [2, 3]

[[stage]]
id = "b"
scenario = "tests/b.sh"
red_before_green = true

[[stage]]
id = "agg"
kind = "judge"
depends_on = ["a", "b"]
builtin = "pass"
quorum = { required = 1, stages = ["a", "b"] }
"#;
        let ir = compile_manifest(
            full,
            &ManifestCompileOptions::local_verify(None, &[], false),
        )
        .expect("compile advanced manifest");
        assert_eq!(ir.plugins.len(), 1);
        assert_eq!(ir.topo_order, vec!["a", "b", "agg"]);
        assert_eq!(
            ir.stages[0].policy,
            vec![PolicyCombinatorIr::PassKOfN { k: 2, n: 3 }]
        );
        assert_eq!(
            ir.stages[1].policy,
            vec![PolicyCombinatorIr::RedBeforeGreen]
        );
        assert_eq!(
            ir.stages[2].policy,
            vec![PolicyCombinatorIr::Quorum {
                required: 1,
                stages: vec!["a".to_string(), "b".to_string()],
            }]
        );
    }

    fn snapshot(toml: &str) -> ManifestPolicySnapshot {
        parse_manifest_policy_snapshot(toml, ManifestTrustMode::LocalVerify).expect("snapshot")
    }

    #[test]
    fn base_anchored_default_profile_change_is_rejected() {
        let base = r#"
schema = "spawn.gate.v1"
pipeline = "p"
default_profile = "quick"
[[stage]]
id = "fast"
profiles = ["quick"]
cmd = ["true"]
[[stage]]
id = "slow"
profiles = ["full"]
cmd = ["true"]
"#;
        let cand = base.replace("default_profile = \"quick\"", "default_profile = \"full\"");
        let err =
            validate_base_anchored_manifest_snapshot(&snapshot(base), &snapshot(&cand), false)
                .expect_err("default_profile change must be rejected");
        assert!(
            err.iter()
                .any(|message| message.contains("default_profile")),
            "errors: {err:?}"
        );
    }

    #[test]
    fn base_anchored_plugin_mutation_or_deletion_is_rejected() {
        let base = r#"
schema = "spawn.gate.v1"
pipeline = "p"
[[plugin]]
name = "lint"
kind = "executable"
entrypoint = "lint.sh"
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
[[stage]]
id = "a"
plugin = "lint"
args = ["--strict"]
"#;
        let mutated = base.replace("entrypoint = \"lint.sh\"", "entrypoint = \"evil.sh\"");
        let err =
            validate_base_anchored_manifest_snapshot(&snapshot(base), &snapshot(&mutated), false)
                .expect_err("plugin entrypoint mutation must be rejected");
        assert!(err.iter().any(|m| m.contains("plugin `lint`")), "{err:?}");

        let swapped = base.replace(
            "sha256 = \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"",
            "sha256 = \"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"",
        );
        let err =
            validate_base_anchored_manifest_snapshot(&snapshot(base), &snapshot(&swapped), false)
                .expect_err("plugin sha256 swap must be rejected");
        assert!(err.iter().any(|m| m.contains("sha256")), "{err:?}");

        let deleted = r#"
schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "a"
plugin = "lint"
args = ["--strict"]
"#;
        // Deletion leaves compile_stage valid but fails gateway plugin
        // validation; build snapshots manually via validation contract.
        let base_snap = snapshot(base);
        let mut cand_snap = base_snap.clone();
        cand_snap.plugins.clear();
        let err = validate_base_anchored_manifest_snapshot(&base_snap, &cand_snap, false)
            .expect_err("plugin deletion must be rejected");
        assert!(err.iter().any(|m| m.contains("missing")), "{err:?}");
        // `deleted` itself must also be rejected during full compilation.
        assert!(compile_manifest(deleted, &ManifestCompileOptions::strict()).is_err());
    }

    #[test]
    fn base_anchored_concurrency_and_cache_inputs_are_anchored() {
        let base = r#"
schema = "spawn.gate.v1"
pipeline = "p"
[[stage]]
id = "a"
concurrency = "parallel"
cache_inputs = ["src/**"]
cmd = ["true"]
"#;
        let concurrency = base.replace("concurrency = \"parallel\"", "concurrency = \"serial\"");
        let err = validate_base_anchored_manifest_snapshot(
            &snapshot(base),
            &snapshot(&concurrency),
            false,
        )
        .expect_err("concurrency change must be rejected");
        assert!(err.iter().any(|m| m.contains("concurrency")), "{err:?}");

        let cache = base.replace("cache_inputs = [\"src/**\"]", "cache_inputs = []");
        let err =
            validate_base_anchored_manifest_snapshot(&snapshot(base), &snapshot(&cache), false)
                .expect_err("cache_inputs change must be rejected");
        assert!(err.iter().any(|m| m.contains("cache_inputs")), "{err:?}");
    }

    #[test]
    fn audit130_candidate_added_quorum_over_base_stages_is_rejected() {
        let base = r#"
schema = "spawn.gate.v1"
pipeline = "quorum-anchor"
[[stage]]
id = "bad1"
cmd = ["/bin/false"]
[[stage]]
id = "fake_ok"
cmd = ["/bin/true"]
"#;
        let cand = r#"
schema = "spawn.gate.v1"
pipeline = "quorum-anchor"
[[stage]]
id = "bad1"
cmd = ["/bin/false"]
[[stage]]
id = "fake_ok"
cmd = ["/bin/true"]
[[stage]]
id = "agg"
depends_on = ["bad1", "fake_ok"]
builtin = "pass"
[stage.quorum]
required = 1
stages = ["bad1", "fake_ok"]
"#;
        let err = validate_base_anchored_manifest_snapshot(&snapshot(base), &snapshot(cand), false)
            .expect_err("candidate-added quorum over base stages must be rejected");
        assert!(
            err.iter()
                .any(|m| m.contains("candidate-added stage `agg`") && m.contains("bad1")),
            "errors: {err:?}"
        );
    }

    #[test]
    fn audit130_ab_policy_glob_bounds_are_enforced() {
        let long_pattern = format!("{}/**", "a/".repeat(65));
        let manifest = format!(
            r#"
schema = "spawn.gate.v1"
pipeline = "bounds"
[ab_policy]
meta_paths = ["{long_pattern}"]
[[stage]]
id = "s"
cmd = ["/bin/true"]
"#
        );
        assert!(
            compile_manifest(
                &manifest,
                &ManifestCompileOptions::local_verify(None, &[], false)
            )
            .is_err(),
            "over-long / too-many-segment ab_policy pattern must be rejected"
        );
        assert!(
            parse_manifest_policy_snapshot(&manifest, ManifestTrustMode::LocalVerify).is_err(),
            "snapshot parsing must also reject invalid ab_policy patterns"
        );

        let huge = "a".repeat(5000);
        let manifest = format!(
            r#"
schema = "spawn.gate.v1"
pipeline = "bounds"
[ab_policy]
non_prod_globs = ["{huge}"]
[[stage]]
id = "s"
cmd = ["/bin/true"]
"#
        );
        assert!(
            compile_manifest(
                &manifest,
                &ManifestCompileOptions::local_verify(None, &[], false)
            )
            .is_err(),
            "over-4096-byte ab_policy pattern must be rejected"
        );
    }
}
