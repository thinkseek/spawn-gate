//! Monotonic two-layer trust overlay.
//!
//! The **platform trust floor** ([`PlatformTrustFloor`]) is the kernel's
//! secure baseline (shipped with `spawn-gate`). A project IR carries its own
//! [`TrustFloorIr`] declaration. [`merge_trust_overlay`] combines them under
//! a strict monotonicity rule: the project layer may only *strengthen* the
//! platform floor — add protected paths (as a superset/union), raise the
//! minimum sandbox level, turn audits/tests requirements on, and tighten the
//! timeout ceiling. Any weakening, any attempt to remove a platform-protected
//! path, or any unsafe plugin/path declaration fails closed with a structured
//! [`TrustViolation`].
//!
//! The merged [`EffectiveTrustFloor`] is what the DAG executor enforces and
//! what feeds the deterministic stage cache key.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::ir::{GatePipelineIr, SandboxLevel, StageActionIr, StageKind, TrustFloorIr};

/// Secure default protected path prefixes shipped with the platform floor.
///
/// These cover the gate kernel itself, the sandbox/check crates it trusts,
/// the legacy gate orchestration script, the docs registry, and the workspace
/// manifests/lockfile. Projects may add more; they may never remove these.
pub const DEFAULT_PROTECTED_PATHS: &[&str] = &[
    "scripts/rsi/gate.sh",
    "scripts/rsi/",
    "scripts/check-docs.py",
    "crates/spawn-gate/",
    "crates/spawn-sandbox/",
    "crates/spawn-check/",
    "crates/spawn-cli/",
    "crates/spawn-dsl/",
    "deploy/",
    "docs/feature-map/registry.json",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
];

/// Secure default maximum timeout for any pipeline stage (seconds).
pub const DEFAULT_MAX_TIMEOUT_S: u64 = 3600;

/// Structured trust-overlay violation. Every variant carries a stable
/// snake_case `code` so callers (and the CLI exit mapping) can branch on the
/// exact failure without parsing display text.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TrustViolation {
    /// The project floor lowered the minimum sandbox below the platform floor.
    #[error(
        "trust monotonicity violation `sandbox_weakened`: project min_sandbox \
         {project} is weaker than platform floor {platform}"
    )]
    SandboxWeakened {
        /// Platform-required level.
        platform: SandboxLevel,
        /// Project-declared level.
        project: SandboxLevel,
    },
    /// The project disabled the required static audit.
    #[error(
        "trust monotonicity violation `static_audit_disabled`: platform floor \
         requires require_static_audit=true"
    )]
    StaticAuditDisabled,
    /// The project allowed empty test suites.
    #[error(
        "trust monotonicity violation `empty_tests_allowed`: platform floor \
         requires forbid_empty_tests=true"
    )]
    EmptyTestsAllowed,
    /// The project raised the timeout ceiling above the platform maximum.
    #[error(
        "trust monotonicity violation `timeout_ceiling_exceeded`: project \
         max_timeout_s={project} exceeds platform maximum {platform}"
    )]
    TimeoutCeilingExceeded {
        /// Platform ceiling.
        platform: u64,
        /// Project ceiling.
        project: u64,
    },
    /// A project protected path is unsafe (traversal/absolute/control bytes).
    #[error(
        "trust violation `unsafe_protected_path`: path `{path}` is not a safe repo-relative path"
    )]
    UnsafeProtectedPath {
        /// The offending path.
        path: String,
    },
    /// The project overlay tried to narrow/remove a platform-protected path.
    #[error(
        "trust monotonicity violation `platform_path_removed`: platform-protected \
         path `{path}` is not covered by the project protected set"
    )]
    PlatformPathRemoved {
        /// The platform path that must remain protected.
        path: String,
    },
    /// A stage timeout exceeds the effective ceiling.
    #[error(
        "trust violation `stage_timeout_too_large`: stage `{stage}` timeout_s={timeout} \
         exceeds effective max_timeout_s={max}"
    )]
    StageTimeoutTooLarge {
        /// Stage id.
        stage: String,
        /// Declared stage timeout.
        timeout: u64,
        /// Effective ceiling.
        max: u64,
    },
    /// A stage sandbox is weaker than the effective floor.
    #[error(
        "trust violation `stage_sandbox_too_weak`: stage `{stage}` sandbox {stage_sandbox} \
         is weaker than effective min_sandbox {floor}"
    )]
    StageSandboxTooWeak {
        /// Stage id.
        stage: String,
        /// Stage sandbox level.
        stage_sandbox: SandboxLevel,
        /// Effective floor level.
        floor: SandboxLevel,
    },
    /// The effective floor requires a kernel `static_audit` builtin stage but
    /// the IR does not declare an unconditional one with unconditional
    /// transitive prerequisites.
    #[error("trust violation `required_static_audit_missing`: {detail}")]
    RequiredStaticAuditMissing {
        /// Human-readable explanation.
        detail: String,
    },
    /// The effective floor forbids empty test suites but the IR declares no
    /// verification stage (`scenario`/`benchmark`/`judge`).
    #[error("trust violation `required_verification_missing`: {detail}")]
    RequiredVerificationMissing {
        /// Human-readable explanation.
        detail: String,
    },
}

impl TrustViolation {
    /// Stable machine-readable violation code.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::SandboxWeakened { .. } => "sandbox_weakened",
            Self::StaticAuditDisabled => "static_audit_disabled",
            Self::EmptyTestsAllowed => "empty_tests_allowed",
            Self::TimeoutCeilingExceeded { .. } => "timeout_ceiling_exceeded",
            Self::UnsafeProtectedPath { .. } => "unsafe_protected_path",
            Self::PlatformPathRemoved { .. } => "platform_path_removed",
            Self::StageTimeoutTooLarge { .. } => "stage_timeout_too_large",
            Self::StageSandboxTooWeak { .. } => "stage_sandbox_too_weak",
            Self::RequiredStaticAuditMissing { .. } => "required_static_audit_missing",
            Self::RequiredVerificationMissing { .. } => "required_verification_missing",
        }
    }
}

/// The platform-side trust floor.
///
/// Serialization is used by `pipeline-plan --trust-floor <file>` overrides
/// and by the plan summary. When no file is supplied the secure defaults are
/// used. A custom platform floor may only *raise* the built-in baseline? No —
/// the platform file is operator-controlled and replaces the defaults; the
/// monotonic overlay rule applies between this platform floor and the
/// project IR. The built-in constants remain the fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlatformTrustFloor {
    /// Protected path prefixes/rules enforced for every pipeline.
    pub protected_paths: Vec<String>,
    /// Minimum sandbox strength for every stage.
    pub min_sandbox: SandboxLevel,
    /// Whether a static audit stage/step is required.
    pub require_static_audit: bool,
    /// Whether empty test suites are forbidden.
    pub forbid_empty_tests: bool,
    /// Maximum timeout ceiling in seconds.
    pub max_timeout_s: u64,
}

impl Default for PlatformTrustFloor {
    fn default() -> Self {
        Self::secure_default()
    }
}

impl PlatformTrustFloor {
    /// The kernel's secure baseline floor.
    #[must_use]
    pub fn secure_default() -> Self {
        Self {
            protected_paths: DEFAULT_PROTECTED_PATHS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            min_sandbox: SandboxLevel::Strict,
            require_static_audit: true,
            forbid_empty_tests: true,
            max_timeout_s: DEFAULT_MAX_TIMEOUT_S,
        }
    }

    /// Relaxed local-verification floor used exclusively by `spawn-gate verify`
    /// when no explicit `--trust-floor` file is supplied.
    #[must_use]
    pub fn local_verify() -> Self {
        Self {
            protected_paths: Vec::new(),
            min_sandbox: SandboxLevel::None,
            require_static_audit: false,
            forbid_empty_tests: false,
            max_timeout_s: DEFAULT_MAX_TIMEOUT_S,
        }
    }

    /// Validate an operator-supplied platform floor (safe paths, positive
    /// bound).
    pub fn validate(&self) -> Result<(), TrustViolation> {
        if self.max_timeout_s == 0 {
            return Err(TrustViolation::TimeoutCeilingExceeded {
                platform: 0,
                project: 0,
            });
        }
        for path in &self.protected_paths {
            validate_floor_path(path)?;
        }
        Ok(())
    }
}

/// The merged, enforced effective floor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EffectiveTrustFloor {
    /// Union of platform and project protected paths (sorted, deduplicated).
    pub protected_paths: Vec<String>,
    /// Strongest of platform/project minimum sandbox.
    pub min_sandbox: SandboxLevel,
    /// Logical OR of audit requirements (enabled if either layer requires it).
    pub require_static_audit: bool,
    /// Logical OR of empty-test prohibitions (enabled if either layer requires it).
    pub forbid_empty_tests: bool,
    /// Tightest timeout ceiling (minimum of platform/project).
    pub max_timeout_s: u64,
    /// Which layers contributed each protected path, for audit output.
    pub protected_path_sources: BTreeSet<String>,
}

impl EffectiveTrustFloor {
    /// Check a stage's declared sandbox/timeout against this floor.
    pub fn check_stage(
        &self,
        stage_id: &str,
        sandbox: SandboxLevel,
        timeout_s: u64,
    ) -> Result<(), TrustViolation> {
        if sandbox.strength() < self.min_sandbox.strength() {
            return Err(TrustViolation::StageSandboxTooWeak {
                stage: stage_id.to_string(),
                stage_sandbox: sandbox,
                floor: self.min_sandbox,
            });
        }
        if timeout_s > self.max_timeout_s {
            return Err(TrustViolation::StageTimeoutTooLarge {
                stage: stage_id.to_string(),
                timeout: timeout_s,
                max: self.max_timeout_s,
            });
        }
        Ok(())
    }
}

/// The result of a successful monotonic merge: the effective floor plus the
/// validated pipeline (unchanged IR, since all strengthening is expressed in
/// the floor).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectivePipeline {
    /// Merged enforced floor.
    pub floor: EffectiveTrustFloor,
}

/// Validate a protected path string used in either floor layer.
///
/// Negation entries (`!prefix`, the legacy `ProtectedRules` exception
/// syntax) are rejected: the unified v1 protected set is monotonic and a
/// project layer must never be able to cancel an operator rule.
fn validate_floor_path(path: &str) -> Result<(), TrustViolation> {
    if path.is_empty()
        || path.starts_with('!')
        || path.contains('\0')
        || path.chars().any(|c| (c as u32) < 0x20 || c == '\u{7f}')
        || path.starts_with('/')
    {
        return Err(TrustViolation::UnsafeProtectedPath {
            path: path.to_string(),
        });
    }
    for component in path.split('/') {
        if component == ".." {
            return Err(TrustViolation::UnsafeProtectedPath {
                path: path.to_string(),
            });
        }
    }
    Ok(())
}

/// Combine two project trust-floor declarations by taking the strictly
/// stronger bound from each layer (union of protected paths, strongest
/// sandbox, enabled requirements, tightest timeout ceiling).
#[must_use]
pub fn merge_trust_floor_strongest(a: &TrustFloorIr, b: &TrustFloorIr) -> TrustFloorIr {
    let protected_paths: Vec<String> = a
        .protected_paths
        .iter()
        .chain(b.protected_paths.iter())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    TrustFloorIr {
        protected_paths: protected_paths.clone(),
        min_sandbox: std::cmp::max(a.min_sandbox, b.min_sandbox),
        require_static_audit: a.require_static_audit
            || b.require_static_audit
            || !protected_paths.is_empty(),
        forbid_empty_tests: a.forbid_empty_tests || b.forbid_empty_tests,
        max_timeout_s: std::cmp::min(a.max_timeout_s, b.max_timeout_s),
    }
}

/// Merge the platform floor with the project IR trust declaration under the
/// monotonic strengthening rule.
///
/// # Errors
///
/// Returns the first structured [`TrustViolation`] encountered; the caller
/// must treat any error as a fail-closed pipeline rejection (exit code 1 for
/// a trust rejection, distinct from a runtime cannot-judge).
pub fn merge_trust_overlay(
    platform: &PlatformTrustFloor,
    project: &TrustFloorIr,
) -> Result<EffectivePipeline, TrustViolation> {
    platform.validate()?;
    for path in &project.protected_paths {
        validate_floor_path(path)?;
    }

    // 1. Sandbox may only strengthen.
    if project.min_sandbox.strength() < platform.min_sandbox.strength() {
        return Err(TrustViolation::SandboxWeakened {
            platform: platform.min_sandbox,
            project: project.min_sandbox,
        });
    }

    // 2. Audit / empty-test requirements may only turn on, never off.
    if platform.require_static_audit && !project.require_static_audit {
        return Err(TrustViolation::StaticAuditDisabled);
    }
    if platform.forbid_empty_tests && !project.forbid_empty_tests {
        return Err(TrustViolation::EmptyTestsAllowed);
    }

    // 3. Timeout ceiling may only tighten (project ceiling <= platform).
    if project.max_timeout_s == 0 {
        return Err(TrustViolation::TimeoutCeilingExceeded {
            platform: platform.max_timeout_s,
            project: 0,
        });
    }
    if project.max_timeout_s > platform.max_timeout_s {
        return Err(TrustViolation::TimeoutCeilingExceeded {
            platform: platform.max_timeout_s,
            project: project.max_timeout_s,
        });
    }

    // 4. Protected paths: union, and every platform path must remain covered.
    //    Coverage means exact equality or a platform directory prefix
    //    (`scripts/rsi/` covers `scripts/rsi/gate.sh`).
    let mut merged: BTreeSet<String> = BTreeSet::new();
    for path in &platform.protected_paths {
        merged.insert(path.clone());
    }
    for path in &project.protected_paths {
        merged.insert(path.clone());
    }
    for platform_path in &platform.protected_paths {
        let covered = merged
            .iter()
            .any(|candidate| path_covers(candidate, platform_path));
        if !covered {
            return Err(TrustViolation::PlatformPathRemoved {
                path: platform_path.clone(),
            });
        }
    }

    let effective = EffectiveTrustFloor {
        protected_paths: merged.iter().cloned().collect(),
        min_sandbox: std::cmp::max(platform.min_sandbox, project.min_sandbox),
        require_static_audit: platform.require_static_audit || project.require_static_audit,
        forbid_empty_tests: platform.forbid_empty_tests || project.forbid_empty_tests,
        max_timeout_s: std::cmp::min(platform.max_timeout_s, project.max_timeout_s),
        protected_path_sources: merged,
    };

    Ok(EffectivePipeline { floor: effective })
}

/// Return `true` when a protected rule `rule` covers `target`: exact match,
/// or `rule` is a directory prefix ending in `/` (or a prefix boundary where
/// `rule` itself has no trailing slash but equals a path component prefix).
#[must_use]
pub fn path_covers(rule: &str, target: &str) -> bool {
    if rule == target {
        return true;
    }
    if let Some(dir) = rule.strip_suffix('/') {
        return target.starts_with(&format!("{dir}/"));
    }
    // A rule without trailing slash is treated as a path prefix on component
    // boundaries: `crates/spawn-gate` covers `crates/spawn-gate/src/lib.rs`.
    target.starts_with(&format!("{rule}/"))
}

/// A stage counts as the mandatory kernel static-audit anchor when it is a
/// `static_audit`-kind stage whose action is the builtin `static_audit`,
/// it has no change-trigger globs (it always runs), and every transitive
/// `depends_on` prerequisite is likewise unconditional.
#[must_use]
pub fn is_required_static_audit_stage(ir: &GatePipelineIr, stage: &super::ir::StageDefIr) -> bool {
    if stage.kind != StageKind::StaticAudit {
        return false;
    }
    if !matches!(&stage.action, StageActionIr::Builtin { name } if name == "static_audit") {
        return false;
    }
    if !stage.when_changed.is_empty() {
        return false;
    }
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut stack: Vec<&str> = stage.depends_on.iter().map(String::as_str).collect();
    while let Some(dep_id) = stack.pop() {
        if !seen.insert(dep_id) {
            continue;
        }
        let Some(dep) = ir.stages.iter().find(|s| s.id == dep_id) else {
            // Unresolved dependencies are rejected by IR validation; fail
            // the anchor predicate rather than assuming unconditional.
            return false;
        };
        if !dep.when_changed.is_empty() {
            return false;
        }
        for parent in &dep.depends_on {
            stack.push(parent.as_str());
        }
    }
    true
}

/// Ids of every stage satisfying the mandatory static-audit anchor shape.
#[must_use]
pub fn qualifying_static_audit_stages(ir: &GatePipelineIr) -> Vec<String> {
    ir.stages
        .iter()
        .filter(|stage| is_required_static_audit_stage(ir, stage))
        .map(|stage| stage.id.clone())
        .collect()
}

/// Ids of verification stages (`scenario`/`benchmark`/`judge`).
#[must_use]
pub fn verification_stage_ids(ir: &GatePipelineIr) -> Vec<String> {
    ir.stages
        .iter()
        .filter(|stage| {
            matches!(
                stage.kind,
                StageKind::Scenario | StageKind::Benchmark | StageKind::Judge
            )
        })
        .map(|stage| stage.id.clone())
        .collect()
}

/// Enforce the effective floor's *structural* stage-contract requirements.
///
/// This runs identically in `pipeline-plan` and `pipeline-run` (before
/// execution): change-trigger skips can never bypass a floor requirement.
///
/// # Errors
///
/// Returns the first [`TrustViolation`] describing the missing anchor.
pub fn validate_floor_contract(
    ir: &GatePipelineIr,
    floor: &EffectiveTrustFloor,
) -> Result<(), TrustViolation> {
    if floor.require_static_audit && qualifying_static_audit_stages(ir).is_empty() {
        return Err(TrustViolation::RequiredStaticAuditMissing {
            detail: "effective floor requires an unconditional `static_audit` stage with \
                     `action: {\"kind\":\"builtin\",\"name\":\"static_audit\"}` and only \
                     unconditional transitive dependencies"
                .to_string(),
        });
    }
    if floor.forbid_empty_tests && verification_stage_ids(ir).is_empty() {
        return Err(TrustViolation::RequiredVerificationMissing {
            detail: "effective floor forbids empty test suites but the pipeline declares no \
                     `scenario`, `benchmark`, or `judge` stage"
                .to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::ir::SandboxLevel;

    fn project_floor() -> TrustFloorIr {
        TrustFloorIr {
            protected_paths: vec!["services/billing/".to_string()],
            min_sandbox: SandboxLevel::Strict,
            require_static_audit: true,
            forbid_empty_tests: true,
            max_timeout_s: 1800,
        }
    }

    #[test]
    fn strengthening_overlay_merges_union_and_tightens() {
        let platform = PlatformTrustFloor::secure_default();
        let merged = merge_trust_overlay(&platform, &project_floor()).expect("merge ok");
        let floor = &merged.floor;
        assert_eq!(floor.min_sandbox, SandboxLevel::Strict);
        assert_eq!(floor.max_timeout_s, 1800);
        assert!(
            floor
                .protected_paths
                .contains(&"services/billing/".to_string())
        );
        assert!(
            floor
                .protected_paths
                .contains(&"scripts/rsi/gate.sh".to_string())
        );
        assert!(
            floor
                .protected_paths
                .contains(&"crates/spawn-gate/".to_string())
        );
    }

    #[test]
    fn weakening_sandbox_fails_with_exact_violation() {
        let platform = PlatformTrustFloor::secure_default();
        let mut project = project_floor();
        project.min_sandbox = SandboxLevel::Build;
        let err = merge_trust_overlay(&platform, &project).unwrap_err();
        assert_eq!(err.code(), "sandbox_weakened");
        assert!(matches!(
            err,
            TrustViolation::SandboxWeakened {
                platform: SandboxLevel::Strict,
                project: SandboxLevel::Build,
            }
        ));
    }

    #[test]
    fn disabling_audit_or_empty_tests_fails() {
        let platform = PlatformTrustFloor::secure_default();
        let mut project = project_floor();
        project.require_static_audit = false;
        assert_eq!(
            merge_trust_overlay(&platform, &project).unwrap_err().code(),
            "static_audit_disabled"
        );
        let mut project = project_floor();
        project.forbid_empty_tests = false;
        assert_eq!(
            merge_trust_overlay(&platform, &project).unwrap_err().code(),
            "empty_tests_allowed"
        );
    }

    #[test]
    fn timeout_ceiling_cannot_exceed_platform() {
        let platform = PlatformTrustFloor::secure_default();
        let mut project = project_floor();
        project.max_timeout_s = 7200;
        let err = merge_trust_overlay(&platform, &project).unwrap_err();
        assert_eq!(err.code(), "timeout_ceiling_exceeded");
    }

    #[test]
    fn union_always_retains_platform_paths_and_traversal_fails() {
        // Merge unions both layers, so platform paths can never be removed by
        // a project overlay.
        let mut custom_platform = PlatformTrustFloor::secure_default();
        custom_platform.protected_paths = vec!["keep/".to_string()];
        let project = TrustFloorIr {
            protected_paths: vec!["other/".to_string()],
            ..project_floor()
        };
        assert!(merge_trust_overlay(&custom_platform, &project).is_ok());
        let merged = merge_trust_overlay(&custom_platform, &project).unwrap();
        assert!(merged.floor.protected_paths.contains(&"keep/".to_string()));
        assert!(merged.floor.protected_paths.contains(&"other/".to_string()));

        // Direct unsafe project path is rejected.
        let bad = TrustFloorIr {
            protected_paths: vec!["../escape".to_string()],
            ..project_floor()
        };
        assert_eq!(
            merge_trust_overlay(&PlatformTrustFloor::secure_default(), &bad)
                .unwrap_err()
                .code(),
            "unsafe_protected_path"
        );
    }

    #[test]
    fn stage_checks_enforce_effective_floor() {
        let merged =
            merge_trust_overlay(&PlatformTrustFloor::secure_default(), &project_floor()).unwrap();
        assert!(
            merged
                .floor
                .check_stage("s", SandboxLevel::Strict, 600)
                .is_ok()
        );
        assert_eq!(
            merged
                .floor
                .check_stage("s", SandboxLevel::Build, 600)
                .unwrap_err()
                .code(),
            "stage_sandbox_too_weak"
        );
        assert_eq!(
            merged
                .floor
                .check_stage("s", SandboxLevel::Strict, 1900)
                .unwrap_err()
                .code(),
            "stage_timeout_too_large"
        );
    }

    #[test]
    fn path_covers_prefix_semantics() {
        assert!(path_covers("scripts/rsi/", "scripts/rsi/gate.sh"));
        assert!(path_covers(
            "crates/spawn-gate",
            "crates/spawn-gate/src/lib.rs"
        ));
        assert!(!path_covers(
            "crates/spawn-gate",
            "crates/spawn-cli/src/lib.rs"
        ));
        assert!(path_covers("a/b", "a/b"));
        assert!(!path_covers("a/b/", "a/b"));
    }

    #[test]
    fn negation_entries_rejected_in_operator_and_project_layers() {
        // Operator floor carrying a `!` exception fails validation.
        let mut operator = PlatformTrustFloor::secure_default();
        operator.protected_paths = vec!["!scripts/rsi/".to_string()];
        assert_eq!(
            operator.validate().unwrap_err().code(),
            "unsafe_protected_path"
        );

        // Project floor carrying `!` is rejected by the merge even when the
        // operator floor is permissive.
        let operator = PlatformTrustFloor {
            protected_paths: vec![],
            min_sandbox: SandboxLevel::None,
            require_static_audit: false,
            forbid_empty_tests: false,
            max_timeout_s: 3600,
        };
        let project = TrustFloorIr {
            protected_paths: vec!["!crates/".to_string()],
            min_sandbox: SandboxLevel::None,
            require_static_audit: false,
            forbid_empty_tests: false,
            max_timeout_s: 3600,
        };
        assert_eq!(
            merge_trust_overlay(&operator, &project).unwrap_err().code(),
            "unsafe_protected_path"
        );
    }

    #[test]
    fn floor_contract_requires_anchor_and_verification_stage() {
        use crate::framework::ir::parse_pipeline_ir;

        let floor_json = r#"{"protected_paths": [], "min_sandbox": "none",
            "require_static_audit": true, "forbid_empty_tests": true, "max_timeout_s": 100}"#;
        let strict_doc = format!(
            r#"{{
              "schema_version": 1, "name": "c", "version": 1,
              "trust_floor": {floor_json},
              "plugins": [], "policies": {{}},
              "stages": [
                {{"id": "build", "kind": "build", "depends_on": [], "when_changed": [],
                 "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
                 "cache_inputs": [], "env": {{}},
                 "action": {{"kind": "builtin", "name": "pass"}}, "policy": []}}
              ],
              "topo_order": ["build"]
            }}"#
        );
        let ir = parse_pipeline_ir(&strict_doc).expect("strict doc parses");
        let platform = PlatformTrustFloor {
            protected_paths: vec![],
            min_sandbox: SandboxLevel::None,
            require_static_audit: true,
            forbid_empty_tests: true,
            max_timeout_s: 100,
        };
        let effective = merge_trust_overlay(&platform, &ir.trust_floor).unwrap();
        // No kernel static_audit anchor and no verification stage.
        let err = validate_floor_contract(&ir, &effective.floor).unwrap_err();
        assert_eq!(err.code(), "required_static_audit_missing");

        // Add the anchor plus a scenario verification stage.
        let anchored_doc = format!(
            r#"{{
              "schema_version": 1, "name": "c2", "version": 1,
              "trust_floor": {floor_json},
              "plugins": [], "policies": {{}},
              "stages": [
                {{"id": "audit", "kind": "static_audit", "depends_on": [], "when_changed": [],
                 "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
                 "cache_inputs": [], "env": {{}},
                 "action": {{"kind": "builtin", "name": "static_audit"}}, "policy": []}},
                {{"id": "tests", "kind": "scenario", "depends_on": ["audit"], "when_changed": [],
                 "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
                 "cache_inputs": [], "env": {{}},
                 "action": {{"kind": "builtin", "name": "pass"}}, "policy": []}},
                {{"id": "build", "kind": "build", "depends_on": ["tests"], "when_changed": [],
                 "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
                 "cache_inputs": [], "env": {{}},
                 "action": {{"kind": "builtin", "name": "pass"}}, "policy": []}}
              ],
              "topo_order": ["audit", "tests", "build"]
            }}"#
        );
        let ir2 = parse_pipeline_ir(&anchored_doc).expect("anchored doc parses");
        let effective2 = merge_trust_overlay(&platform, &ir2.trust_floor).unwrap();
        validate_floor_contract(&ir2, &effective2.floor).expect("contract satisfied");
        assert_eq!(
            qualifying_static_audit_stages(&ir2),
            vec!["audit".to_string()]
        );
        assert_eq!(verification_stage_ids(&ir2), vec!["tests".to_string()]);
    }

    #[test]
    fn audit_anchor_requires_unconditional_transitive_deps() {
        use crate::framework::ir::parse_pipeline_ir;
        // The audit stage itself is unconditional but depends on a stage with
        // when_changed globs -> not a valid anchor.
        let doc = r#"{
          "schema_version": 1, "name": "a", "version": 1,
          "trust_floor": {"protected_paths": [], "min_sandbox": "none",
            "require_static_audit": false, "forbid_empty_tests": false, "max_timeout_s": 100},
          "plugins": [], "policies": {},
          "stages": [
            {"id": "pre", "kind": "build", "depends_on": [], "when_changed": ["src/**"],
             "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
             "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "pass"}, "policy": []},
            {"id": "audit", "kind": "static_audit", "depends_on": ["pre"], "when_changed": [],
             "sandbox": "none", "timeout_s": 5, "concurrency": "serial",
             "cache_inputs": [], "env": {},
             "action": {"kind": "builtin", "name": "static_audit"}, "policy": []}
          ],
          "topo_order": ["pre", "audit"]
        }"#;
        let ir = parse_pipeline_ir(doc).expect("parses");
        assert!(qualifying_static_audit_stages(&ir).is_empty());
    }
}
