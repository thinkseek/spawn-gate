//! Typed Rust implementation of Spawn's black-box gate (`#386`).
//!
//! Replaces the shell state machine in `scripts/rsi/gate.sh` with strongly
//! typed protected-path policy evaluation, AST/lint static checks via
//! `spawn-check`, unified sandbox planning via `spawn-sandbox`, deterministic
//! SHA-256 base cache keys, and v1 JSON verdicts compatible with
//! `crates/spawn-cli/src/gate/decision.rs`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cache;
pub mod cargo_targets;
pub mod emit;
pub mod failures;
pub mod framework;
pub mod protected;
pub mod run_spec;
pub mod runner;
pub mod static_checks;
pub mod verdict;

pub use framework::{
    AttemptRecord, GatePipelineIr, IrError, MANIFEST_SCHEMA_V1, ManifestCompileOptions,
    ManifestError, ManifestTrustMode, PipelineOverall, PipelinePlan, PipelineRunOutcome,
    PlatformTrustFloor, PluginError, PluginRegistry, StageExecRequest, StageExecResult,
    StageExecutor, StageRecord, StageStatus, SubprocessStageExecutor, TrustViolation, build_plan,
    cmd_pipeline_plan, cmd_pipeline_run, cmd_verify, compile_manifest, compile_manifest_file,
    glob_match, load_changed_lines, load_changed_nul, merge_trust_overlay, parse_pipeline_ir,
    run_pipeline, validate_floor_contract,
};

pub use cache::{BASE_CACHE_KEY_PREFIX, BaseCacheKey, BaseCacheKeyInputs};
pub use cargo_targets::{
    CrateTarget, CrateTargetKind, discover_crate_root_paths, discover_crate_targets,
    explicit_file_is_crate_root,
};
pub use emit::{cmd_emit_verdict, cmd_load_sensitive_record};
pub use failures::cmd_classify_failures;
pub use protected::{
    ProtectedError, ProtectedRules, ProtectedViolation, check_protected_and_build,
};
pub use run_spec::{ExecutorConfig, RunSpec, cmd_run};
pub use runner::{
    BaseCacheResult, CacheFingerprints, GateOutcome, GateRequest, ProcessExecutor, RunOutcome,
    RunTree, SCENARIO_DRAIN_GRACE, SCENARIO_POST_ACK_TIMEOUT, STARTUP_ACK_DEADLINE,
    ScenarioExecutor, ScenarioHeader, ScenarioKind, ScenarioSpec, StartupAck,
    build_scenario_profile, build_scenario_profile_with_fhs, gate_base_cache_key,
    run_acked_prepared_launch, run_acked_prepared_launch_with_timeouts, run_gate,
    validate_scenario_basename,
};
pub use static_checks::{
    StaticCheckInput, StaticCheckStage, StaticRejection, TouchedEntry, audit_touched_entries,
    confine_relative, parse_touched_diff, parse_touched_tsv, read_protocol_file_bounded,
    read_protocol_utf8_bounded, run_static_checks,
};
pub use verdict::{
    CannotJudgeFact, EXIT_BASE_DISAGREES, EXIT_HOST_FAULT, EXIT_NO_ROOM, EXIT_OK, GateFact,
    GateVerdict, HostFaultFact, LoadSensitiveEntry, NoRoomFact, RedFailure, VerdictKind,
    extract_metric_line,
};
