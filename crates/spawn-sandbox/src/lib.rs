//! Unified sandbox profiles, isolation policies, cgroups v2 resource limits,
//! and pluggable execution backends (`bwrap` and microVM) for Spawn (`#388`).
//!
//! Pure configuration, validation, and plan generation with zero `unsafe` and
//! zero networking sockets. Credential bind validation also honors the
//! standard `XDG_CONFIG_HOME` / `GH_CONFIG_DIR` / `CLOUDSDK_CONFIG` /
//! `AZURE_CONFIG_DIR` roots read from the process environment.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod backend;
pub mod bwrap;
pub mod isolation;
pub mod limits;
pub mod microvm;
pub mod profile;

pub use backend::{
    AuditedDir, AuditedSourceKind, ExecutionPlan, PinnedMount, PinnedMountKind, PreparedLaunch,
    SandboxBackend, SandboxError, build_fd_guarded_command, verify_pinned_mounts_list,
};
pub use bwrap::{BwrapBackend, emit_mount_args, emit_mount_args_os};
pub use isolation::{
    IsolationPolicy, LandlockPolicy, LandlockRule, NetworkPolicy, SeccompProfile, SocketMaskPolicy,
    UserNamespacePolicy,
};
pub use limits::{
    CgroupV2Plan, ResourceLimits, format_cpu_quota_percent_exact, remint_scope_unit,
    unique_scope_name, validate_cpu_bandwidth,
};
pub use microvm::{
    FirecrackerConfigBundle, MicroVmBackend, MicroVmConfig, RootfsMode, VmHypervisor,
};
pub use profile::{
    ALLOWLISTABLE_NEUTRAL_TOKEN_KEYS, DEFAULT_FHS_ROOTS, EnvPolicy, MountSpec, SandboxKind,
    SandboxProfile, default_fhs_roots, is_generic_token_env, is_mandatory_secret_env,
    normalize_abs_path, validate_approved_toolchain_path, validate_host_home,
    validate_pg_socket_path, validate_workspace_path,
};
