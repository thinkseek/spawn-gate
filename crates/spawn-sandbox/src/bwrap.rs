//! Bubblewrap (`bwrap`) backend planner with optional `systemd-run` cgroup v2 wrapper.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{FileTypeExt, MetadataExt};

use crate::backend::{
    AuditedDir, AuditedSourceKind, ExecutionPlan, PinnedMount, PinnedMountKind, SandboxBackend,
    SandboxError,
};
use crate::isolation::{NetworkPolicy, SeccompProfile};
use crate::profile::{
    MountSpec, SandboxProfile, audit_gate_bind_source_with_mode, canonicalize_lenient,
    normalize_abs_path, resolve_link_target, validate_trusted_ancestor_chain,
    validate_unix_socket_source,
};

/// Environment variable names permitted in [`BwrapBackend::systemd_user_env`].
///
/// These are exactly the variables the outer `systemd-run --user --scope`
/// launcher needs to locate and talk to the per-user systemd bus. No secret
/// or arbitrary environment key may be injected through this tier.
const SYSTEMD_USER_ENV_KEYS: &[&str] = &["XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "PATH"];

/// Bubblewrap (`bwrap`) backend unifying `engine_view`, `sandbox.sh`, and `gate.sh`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BwrapBackend {
    /// Path to `bwrap` executable.
    pub bwrap_program: PathBuf,
    /// Optional path to `systemd-run` when cgroup v2 limits or delegation are active.
    pub systemd_run_program: PathBuf,
    /// Wrap the bwrap argv in `systemd-run --user --scope` when a cgroup plan
    /// exists. When `false`, any requested resource limit is rejected fail-closed
    /// because plain bwrap cannot enforce cgroup v2 properties.
    pub systemd_scope: bool,
    /// Environment handed ONLY to the outer `systemd-run` launcher when a
    /// cgroup plan is compiled (so `systemd-run --user` can reach the user
    /// bus). Keys are restricted to the private `SYSTEMD_USER_ENV_KEYS`
    /// allowlist; values are native [`OsString`] and must not contain NUL. The
    /// inner bwrap workload gets `--unsetenv` for the two bus keys unless the
    /// profile sets them.
    pub systemd_user_env: BTreeMap<String, OsString>,
    /// Optional `keyctl` program used to isolate the sandboxed workload in a
    /// fresh session keyring (SG-2). `None` (the default) leaves the host
    /// keyring inheritance untouched so portable plans never depend on a
    /// `keyctl` binary that may be absent from musl/CI images. When set, every
    /// non-Engine workload is prefixed with `keyctl session - <command...>`.
    pub keyctl_program: Option<PathBuf>,
}

impl Default for BwrapBackend {
    fn default() -> Self {
        Self {
            bwrap_program: PathBuf::from("bwrap"),
            systemd_run_program: PathBuf::from("systemd-run"),
            systemd_scope: true,
            systemd_user_env: BTreeMap::new(),
            keyctl_program: None,
        }
    }
}

impl BwrapBackend {
    /// Set the outer `systemd-run --user` connection environment.
    ///
    /// See [`BwrapBackend::systemd_user_env`] for the key allowlist and the
    /// inner-sandbox unsetenv contract. The map is validated at plan time by
    /// the private `validate_systemd_user_env` helper.
    #[must_use]
    pub fn with_systemd_user_env(mut self, env: BTreeMap<String, OsString>) -> Self {
        self.systemd_user_env = env;
        self
    }

    /// Configure the optional `keyctl` binary used to join a fresh session
    /// keyring for non-Engine workloads (SG-2).
    #[must_use]
    pub fn with_keyctl_program(mut self, program: impl Into<PathBuf>) -> Self {
        self.keyctl_program = Some(program.into());
        self
    }

    /// Validate [`BwrapBackend::systemd_user_env`]: every key must be one of
    /// [`SYSTEMD_USER_ENV_KEYS`] and every value must be NUL-free.
    fn validate_systemd_user_env(&self) -> Result<(), SandboxError> {
        for (key, value) in &self.systemd_user_env {
            if !SYSTEMD_USER_ENV_KEYS.iter().any(|allowed| allowed == key) {
                return Err(SandboxError::InvalidPath {
                    path: key.clone(),
                    reason: format!(
                        "systemd_user_env key `{key}` is not allowed; only {} may be passed to \
                         the outer systemd-run launcher",
                        SYSTEMD_USER_ENV_KEYS.join(", ")
                    ),
                });
            }
            if value.as_os_str().as_encoded_bytes().contains(&0) {
                return Err(SandboxError::SecretEnvLeak { key: key.clone() });
            }
        }
        Ok(())
    }
}

impl SandboxBackend for BwrapBackend {
    fn name(&self) -> &'static str {
        "bwrap"
    }

    #[allow(clippy::too_many_lines)] // R6 systemd wrap/cgroup + mount contract grew the planner state machine
    fn plan(&self, profile: &SandboxProfile) -> Result<ExecutionPlan, SandboxError> {
        if profile.command.is_empty() {
            return Err(SandboxError::BackendValidation(
                "sandbox command cannot be empty".to_string(),
            ));
        }
        // `LimitNOFILE=` is a systemd *service* property: `systemd-run
        // --user --scope` rejects it for transient scopes, and plain bwrap
        // has no rlimit flag for RLIMIT_NOFILE. Fail closed before compiling
        // anything instead of silently dropping the requested descriptor cap.
        if profile.limits.nofile_limit.is_some() {
            return Err(SandboxError::UnsupportedOnHost(
                "ResourceLimits.nofile_limit is not enforceable by the bwrap \
                 backend: `systemd-run --scope` rejects `LimitNOFILE=` (a \
                 .service-only property) and bwrap cannot set RLIMIT_NOFILE; \
                 remove nofile_limit or enforce the descriptor limit in the \
                 process launcher"
                    .to_string(),
            ));
        }
        // P2-2 (Codex R3): named cgroup subtree delegation is not provisioned
        // by this planner. Reject before emitting any argv rather than
        // producing a `Delegate=yes` property for a subtree that does not
        // exist. `ResourceLimits::compile_cgroup_plan` applies the same rule.
        if let Some(subtree) = &profile.limits.delegate_cgroup_subtree {
            return Err(SandboxError::UnsupportedOnHost(format!(
                "named cgroup subtree delegation (`delegate_cgroup_subtree = \
                 Some({subtree:?})`) is not implemented: the planner cannot \
                 provision the delegated subtree; remove the delegate request \
                 or use a backend that creates and delegates the cgroup"
            )));
        }
        // P2-2 (Codex R4): the outer systemd-run connection env is a strict
        // key allowlist; validate it before compiling anything.
        self.validate_systemd_user_env()?;
        if let Some(keyctl) = &self.keyctl_program
            && (keyctl.as_os_str().is_empty() || keyctl.as_os_str().as_encoded_bytes().contains(&0))
        {
            return Err(SandboxError::BackendValidation(
                "keyctl_program must be a non-empty NUL-free program path".to_string(),
            ));
        }
        let workdir = match &profile.workdir {
            Some(dir) => Some(normalize_abs_path(dir)?),
            None => None,
        };
        profile.env.validate()?;
        ensure_isolation_supported(profile)?;

        let has_writable = profile
            .mounts
            .iter()
            .any(|m| matches!(m, MountSpec::RwBind { .. } | MountSpec::Tmpfs { .. }));
        if !has_writable {
            return Err(SandboxError::MissingWritableRoot);
        }

        // Compile the cgroup plan early so the env tiering and the scope
        // wrapper decision are known while emitting argv. Plain bwrap has no
        // cgroup enforcement; a limit field without the systemd scope wrapper
        // must fail closed rather than silently ignore it.
        if !self.systemd_scope && profile.limits.has_any_limit() {
            return Err(SandboxError::UnsupportedOnHost(
                "resource limits require the systemd-run scope wrapper \
                 (BwrapBackend.systemd_scope = true); direct bwrap cannot enforce cgroup limits"
                    .to_string(),
            ));
        }
        let cgroup = profile.limits.compile_cgroup_plan(&profile.name)?;
        // P2-2: the validated systemd user-bus env reaches ONLY the outer
        // launcher (ExecutionPlan.env is applied with env_clear to the
        // top-level Command). Without a cgroup wrapper there is no
        // systemd-run and the plan env stays empty.
        let plan_env = if cgroup.is_some() {
            self.systemd_user_env.clone()
        } else {
            BTreeMap::new()
        };

        // Mount-order/layout contract evaluated as a sequential stream state
        // machine FIRST: it works from the RAW destination spellings and
        // resolves `..` left-to-right after earlier symlink aliases expand
        // (Codex R6 P1-2), so a bind at `/a/../shield` through `/a ->
        // /dst/child` is adjudicated against the kernel-order form
        // `/dst/shield` before emission's strict lexical `..` guard. The
        // check is a pure profile validation and does not depend on the
        // emitted words.
        validate_final_mount_layout(&profile.mounts)?;

        // Native OsString argv end-to-end: paths with arbitrary (non-UTF-8)
        // bytes are never rounded through `to_string_lossy` in argv construction.
        // Emission also validates and records identity pins for MaskFile and
        // UnixSocketBind sources.
        let mut bwrap_args = Vec::new();
        let mut pinned_mounts = emit_mount_args_os(&profile.mounts, &mut bwrap_args)?;

        // Host-socket masking: refuse inherited-network + mask (abstract
        // sockets), refuse wholesale root binds, enforce the allow list for
        // typed socket pins, classify every generic source before walking,
        // and recursively audit every directory tree for unallowlisted
        // sockets. Returns the audited directory records for launch re-check.
        let audited_dirs = enforce_socket_mask(profile)?;
        // P1-2: gate profiles may be mutated after the preset constructor
        // ran; repeat the full credential/symlink/source audit on every
        // final non-FHS generic bind.
        audit_gate_mount_sources(profile)?;

        append_isolation_args(profile, &mut bwrap_args);
        if profile.env.clear_env {
            bwrap_args.push(OsString::from("--clearenv"));
        }
        for key in &profile.env.unset_vars {
            bwrap_args.push(OsString::from("--unsetenv"));
            bwrap_args.push(OsString::from(key));
        }
        // Codex R5 P2-1: every variable carried in the OUTER systemd-run
        // connection environment (`plan_env`, the validated allowlisted map
        // handed to the top-level launcher via `ExecutionPlan.env`) must be
        // stripped from the inner bwrap workload unless the profile itself
        // explicitly unsets or sets that key. The R4 block only hardcoded the
        // two D-Bus bus keys, so any additional outer key (for example the
        // host user's `PATH`) could reach the sandboxed process through
        // environment inheritance. `BTreeMap` iteration is sorted, making the
        // emitted argv deterministic. When the profile sets `clear_env`, the
        // `--clearenv` word above already removes every inherited variable.
        if cgroup.is_some() && !profile.env.clear_env {
            for key in plan_env.keys() {
                let already_unset = profile.env.unset_vars.iter().any(|k| k == key);
                let explicitly_set = profile.env.vars.contains_key(key);
                if already_unset || explicitly_set {
                    continue;
                }
                bwrap_args.push(OsString::from("--unsetenv"));
                bwrap_args.push(OsString::from(key));
            }
        }
        for (key, val) in &profile.env.vars {
            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from(key));
            bwrap_args.push(val.clone());
        }
        if let Some(dir) = &workdir {
            bwrap_args.push(OsString::from("--chdir"));
            bwrap_args.push(dir.as_os_str().to_owned());
        }
        bwrap_args.push(OsString::from("--"));
        let is_engine = matches!(profile.kind, crate::profile::SandboxKind::Engine { .. });
        if let Some(keyctl) = &self.keyctl_program
            && !is_engine
        {
            // SG-2: join a fresh session keyring before exec'ing the workload.
            bwrap_args.push(keyctl.as_os_str().to_owned());
            bwrap_args.push(OsString::from("session"));
            bwrap_args.push(OsString::from("-"));
        }
        bwrap_args.extend(profile.command.iter().cloned().map(OsString::from));

        let (program, argv) = wrap_with_systemd(
            self,
            cgroup.as_ref(),
            &plan_env,
            bwrap_args,
            &mut pinned_mounts,
        )?;

        Ok(ExecutionPlan {
            program,
            argv,
            env: plan_env,
            workdir: profile.workdir.clone(),
            cgroup,
            // Every requested control is either compiled into argv above or
            // rejected by `ensure_isolation_supported` / the mount enforcement
            // passes; there are no notes-only enforcement claims.
            notes: Vec::new(),
            pinned_mounts,
            audited_dirs,
        })
    }
}

/// Reject isolation requests that this planner cannot compile into real
/// bwrap enforcement.
///
/// The bwrap argv stream emitted here covers PID namespace, parent-death
/// signaling, user namespace mapping, terminal-session isolation
/// (`--new-session`), and network namespace mode. Host Unix-socket masking is
/// compiled by [`enforce_socket_mask`] (FHS root set, shield ordering, socket
/// audit and pinned socket binds). Landlock rules, seccomp-BPF profiles, and
/// `PR_SET_DUMPABLE` are NOT emitted by this planner; accepting them would
/// produce a plan that looks isolated while the control is absent, so the
/// plan fails closed with [`SandboxError::UnsupportedOnHost`].
fn ensure_isolation_supported(profile: &SandboxProfile) -> Result<(), SandboxError> {
    let isolation = &profile.isolation;
    // SG-4: GateBuild/GateScenario profiles are the gate's security boundary.
    // Refuse any profile that disables a mandatory isolation control instead
    // of silently planning a weaker sandbox after post-construction mutation.
    let is_gate = matches!(
        profile.kind,
        crate::profile::SandboxKind::GateBuild | crate::profile::SandboxKind::GateScenario
    );
    if is_gate {
        if !isolation.unshare_pid {
            return Err(SandboxError::UnsupportedOnHost(format!(
                "gate profile `{}` disables required isolation flag `unshare_pid` \
                 (PID namespace isolation is mandatory for GateBuild/GateScenario)",
                profile.name
            )));
        }
        if !isolation.die_with_parent {
            return Err(SandboxError::UnsupportedOnHost(format!(
                "gate profile `{}` disables required isolation flag `die_with_parent`",
                profile.name
            )));
        }
        if !isolation.new_session {
            return Err(SandboxError::UnsupportedOnHost(format!(
                "gate profile `{}` disables required isolation flag `new_session`",
                profile.name
            )));
        }
        if isolation.network == NetworkPolicy::Inherited {
            return Err(SandboxError::UnsupportedOnHost(format!(
                "gate profile `{}` requests NetworkPolicy::Inherited; GateBuild/GateScenario \
                 require a private network namespace",
                profile.name
            )));
        }
        if matches!(
            isolation.userns,
            crate::isolation::UserNamespacePolicy::Disabled
        ) {
            return Err(SandboxError::UnsupportedOnHost(format!(
                "gate profile `{}` disables required user-namespace isolation \
                 (userns must not be Disabled)",
                profile.name
            )));
        }
        if !isolation.socket_mask.mask_host_sockets {
            return Err(SandboxError::UnsupportedOnHost(format!(
                "gate profile `{}` disables required isolation flag `mask_host_sockets`",
                profile.name
            )));
        }
    }
    if isolation.landlock.enabled {
        return Err(SandboxError::UnsupportedOnHost(
            "Landlock rules are not compiled into the bwrap plan; use a backend \
             that applies Landlock or disable `landlock.enabled`"
                .to_string(),
        ));
    }
    if isolation.seccomp != SeccompProfile::Disabled {
        return Err(SandboxError::UnsupportedOnHost(format!(
            "seccomp profile `{:?}` is not compiled into the bwrap plan; bwrap \
             does not emit a seccomp-BPF filter from this planner",
            isolation.seccomp
        )));
    }
    if isolation.undumpable {
        return Err(SandboxError::UnsupportedOnHost(
            "non-dumpable (`PR_SET_DUMPABLE=0`) is not compiled into the bwrap \
             plan; disable `undumpable` or use a backend that sets it"
                .to_string(),
        ));
    }
    if isolation.network == NetworkPolicy::HostLoopbackRelayOnly {
        return Err(SandboxError::UnsupportedOnHost(
            "HostLoopbackRelayOnly network mode is not compiled into the bwrap \
             plan (the relay is a host-side policy, not a bwrap flag); use \
             LoopbackOnly or Inherited"
                .to_string(),
        ));
    }
    Ok(())
}

/// Validate and serialize `mounts` into native bubblewrap CLI arguments
/// ([`OsString`], so non-UTF-8 paths are preserved byte-for-byte).
///
/// Every path is lexically normalized through
/// [`crate::profile::normalize_abs_path`] so equivalent spellings
/// (`//`, `/./`, `/foo//bar`) cannot bypass root checks. Writable binds onto
/// the normalized root `/` are refused. [`MountSpec::MaskFile`] sources are
/// validated by [`validate_mask_file_checked`] and
/// [`MountSpec::UnixSocketBind`] sources by the private
/// `validate_unix_socket_source` helper; both produce an identity-pinned
/// [`PinnedMount`] that [`ExecutionPlan::verify_pinned_mounts`] re-checks
/// before launch.
///
/// Returns the pins in mount order (one per MaskFile/UnixSocketBind).
#[allow(clippy::too_many_lines)] // mount-kind stream with identity pins and R6 colliding slots
pub fn emit_mount_args_os(
    mounts: &[MountSpec],
    args: &mut Vec<OsString>,
) -> Result<Vec<PinnedMount>, SandboxError> {
    let mut pins = Vec::new();
    for mount in mounts {
        match mount {
            MountSpec::RoBind { src, dst } => {
                let s = normalize_abs_path(src)?;
                let d = normalize_abs_path(dst)?;
                args.push(OsString::from("--ro-bind"));
                args.push(s.into_os_string());
                args.push(d.into_os_string());
            }
            MountSpec::RoBindTry { src, dst } => {
                let s = normalize_abs_path(src)?;
                let d = normalize_abs_path(dst)?;
                args.push(OsString::from("--ro-bind-try"));
                args.push(s.into_os_string());
                args.push(d.into_os_string());
            }
            MountSpec::RwBind { src, dst } => {
                let s = normalize_abs_path(src)?;
                let d = normalize_abs_path(dst)?;
                if d.as_os_str() == "/" {
                    return Err(SandboxError::InvalidPath {
                        path: "/".to_string(),
                        reason: "refusing writable mount of `/` root (normalized destination)"
                            .to_string(),
                    });
                }
                args.push(OsString::from("--bind"));
                args.push(s.into_os_string());
                args.push(d.into_os_string());
            }
            MountSpec::Dir { dst } => {
                let d = normalize_abs_path(dst)?;
                args.push(OsString::from("--dir"));
                args.push(d.into_os_string());
            }
            MountSpec::RemountRo { dst } => {
                let d = normalize_abs_path(dst)?;
                args.push(OsString::from("--remount-ro"));
                args.push(d.into_os_string());
            }
            MountSpec::Tmpfs { dst, size_bytes } => {
                let d = normalize_abs_path(dst)?;
                if let Some(sz) = size_bytes {
                    args.push(OsString::from("--size"));
                    args.push(OsString::from(sz.to_string()));
                }
                args.push(OsString::from("--tmpfs"));
                args.push(d.into_os_string());
            }
            MountSpec::MaskFile { empty_file, dst } => {
                let (empty, metadata) = validate_mask_file_checked(empty_file)?;
                let d = normalize_abs_path(dst)?;
                // Record the exact index of this triple's `--ro-bind` token in
                // the emitted vector so launch can splice THIS slot even when
                // an earlier generic bind shares the same `(src, dst)` pair
                // (Codex R6 P1-1).
                let slot = args.len();
                args.push(OsString::from("--ro-bind"));
                args.push(empty.as_os_str().to_owned());
                args.push(d.as_os_str().to_owned());
                pins.push(pin_from_metadata(
                    PinnedMountKind::MaskFile,
                    &empty,
                    &d,
                    &metadata,
                    Some(slot),
                ));
            }
            MountSpec::UnixSocketBind { src, dst } => {
                let (s, metadata) = validate_unix_socket_source(src)?;
                let d = normalize_abs_path(dst)?;
                let slot = args.len();
                args.push(OsString::from("--ro-bind"));
                args.push(s.as_os_str().to_owned());
                args.push(d.as_os_str().to_owned());
                pins.push(pin_from_metadata(
                    PinnedMountKind::UnixSocket,
                    &s,
                    &d,
                    &metadata,
                    Some(slot),
                ));
            }
            MountSpec::Dev => {
                args.push(OsString::from("--dev"));
                args.push(OsString::from("/dev"));
            }
            MountSpec::Proc => {
                args.push(OsString::from("--proc"));
                args.push(OsString::from("/proc"));
            }
            MountSpec::Symlink { target, link } => {
                let target_bytes = target.as_os_str().as_encoded_bytes();
                if target_bytes.is_empty() || target_bytes.contains(&0) {
                    return Err(SandboxError::InvalidPath {
                        path: target.to_string_lossy().into_owned(),
                        reason: "symlink target is empty or contains a NUL byte".to_string(),
                    });
                }
                let l = normalize_abs_path(link)?;
                args.push(OsString::from("--symlink"));
                // Push the raw target OsString: relative targets and
                // non-UTF-8 byte sequences must reach bwrap unchanged.
                args.push(target.as_os_str().to_owned());
                args.push(l.into_os_string());
            }
        }
    }
    Ok(pins)
}

/// Validate and serialize `mounts` into bubblewrap CLI flag pairs as UTF-8
/// [`String`]s.
///
/// This is the String-view entry point used by callers that still speak
/// `Vec<String>` (the spawn-host `Plan` words and its existing test modules).
/// The [`BwrapBackend`] planner itself uses the OsString-native
/// [`emit_mount_args_os`] core so non-UTF-8 paths survive planning; the
/// identity pins produced by the core are discarded here because the String
/// word stream is the legacy engine-view path whose launch is executed by
/// `BwrapView::wrap`. Every emitted argument must be valid UTF-8 for this
/// wrapper; a non-UTF-8 argument fails with [`SandboxError::InvalidPath`]
/// rather than being lossily corrupted.
pub fn emit_mount_args(
    mounts: &[MountSpec],
    bwrap_args: &mut Vec<String>,
) -> Result<(), SandboxError> {
    let mut os_args = Vec::new();
    emit_mount_args_os(mounts, &mut os_args)?;
    for arg in os_args {
        bwrap_args.push(arg.into_string().map_err(|raw| {
            SandboxError::InvalidPath {
                path: raw.to_string_lossy().into_owned(),
                reason: "bwrap argument is not valid UTF-8; use the OsString-native \
                     BwrapBackend plan for non-UTF-8 paths"
                    .to_string(),
            }
        })?);
    }
    Ok(())
}

/// Build an identity pin from source metadata (Unix `dev`/`ino`/`uid`/`mode`).
///
/// `argv_index` is the exact index of the pin's `--ro-bind` token in the
/// argument vector passed to [`emit_mount_args_os`]; callers that prepend a
/// wrapper prefix must shift it accordingly.
fn pin_from_metadata(
    kind: PinnedMountKind,
    src: &Path,
    dst: &Path,
    metadata: &std::fs::Metadata,
    argv_index: Option<usize>,
) -> PinnedMount {
    #[cfg(unix)]
    {
        PinnedMount {
            kind,
            src: src.to_path_buf(),
            dst: dst.to_path_buf(),
            dev: metadata.dev(),
            ino: metadata.ino(),
            uid: metadata.uid(),
            mode: metadata.mode(),
            argv_index,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = metadata;
        PinnedMount {
            kind,
            src: src.to_path_buf(),
            dst: dst.to_path_buf(),
            dev: 0,
            ino: 0,
            uid: 0,
            mode: 0,
            argv_index,
        }
    }
}

/// Validate the empty regular file used to shadow a secret file via
/// `--ro-bind empty_file dst`.
///
/// This is the String-path convenience wrapper over
/// [`validate_mask_file_checked`]; it returns only the normalized source path.
pub fn validate_empty_mask_file(empty_file: &Path) -> Result<PathBuf, SandboxError> {
    validate_mask_file_checked(empty_file).map(|(normalized, _)| normalized)
}

/// Strictly validate a MaskFile source and return its normalized path plus
/// metadata for identity pinning.
///
/// The file must:
/// - be an absolute lexical path (normalized, no `..`/NUL);
/// - not be `/` or `/dev/null` (which is a character device and would make the
///   mask silently read as EOF in a way that diverges from a real empty file);
/// - exist and be a regular file according to `symlink_metadata` (so symlinks,
///   directories, FIFOs, and devices are rejected without following links);
/// - have length zero;
/// - have permission bits exactly `0o444` (read-only for everyone, no owner
///   write and no setuid/setgid/sticky bits in the low nine bits);
/// - pass the shared private `validate_trusted_ancestor_chain` (real
///   directory ancestors, no symlink components, sound ownership and mode).
pub fn validate_mask_file_checked(
    empty_file: &Path,
) -> Result<(PathBuf, std::fs::Metadata), SandboxError> {
    let normalized = normalize_abs_path(empty_file)?;
    let rendered = normalized.to_string_lossy().into_owned();
    if normalized == Path::new("/") || normalized == Path::new("/dev/null") {
        return Err(SandboxError::InvalidPath {
            path: rendered,
            reason: "MaskFile must use a real 0444 empty regular file, never /dev/null".to_string(),
        });
    }
    let metadata =
        std::fs::symlink_metadata(&normalized).map_err(|error| SandboxError::InvalidPath {
            path: rendered.clone(),
            reason: format!("mask empty file cannot be stat'd with symlink_metadata: {error}"),
        })?;
    if !metadata.file_type().is_file() {
        return Err(SandboxError::InvalidPath {
            path: rendered,
            reason: "mask empty file must be a regular non-symlink file (symlinks, directories, \
                     FIFOs, and devices are rejected)"
                .to_string(),
        });
    }
    if metadata.len() != 0 {
        return Err(SandboxError::InvalidPath {
            path: rendered,
            reason: "mask empty file must be zero bytes".to_string(),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mode = metadata.mode();
        // R5 P2-3: test the full permission mask so setuid/setgid/sticky
        // bits (e.g. mode 0o4444) are rejected instead of being truncated to
        // the low nine bits and mistaken for 0o444.
        if mode & 0o7777 != 0o444 {
            return Err(SandboxError::InvalidPath {
                path: rendered,
                reason: format!(
                    "mask empty file must have permission bits exactly 0o444, got {:04o}; \
                     modes such as 0o400/0o555/0o4444 or any writable/setuid bit are rejected",
                    mode & 0o7777
                ),
            });
        }
    }
    validate_trusted_ancestor_chain(&normalized, &metadata)?;
    Ok((normalized, metadata))
}

/// One non-root `MountSpec::Tmpfs` shield recorded while walking the mount
/// stream in order.
///
/// `lex` is the lexical destination spelling used in diagnostics; `forms`
/// holds every spelling that later binds must be checked against: the lexical
/// path, its lenient-canonical form, and all bounded multi-hop alias-rewritten
/// forms through earlier `Symlink` mounts (Codex R5 P1-2). A shield whose own
/// destination traverses an earlier alias (e.g. `Tmpfs /a/cred` after
/// `Symlink /a -> /b`) is therefore matched under its effective `/b/cred`
/// spelling too.
struct LayoutShield {
    idx: usize,
    lex: PathBuf,
    forms: Vec<PathBuf>,
}

/// One earlier `MountSpec::Symlink` alias.
///
/// `link` is the strict normalized absolute link spelling (the emit layer
/// rejects `..` in link paths); `link_forms` is that link expanded through
/// still-earlier aliases (a later alias may be created under a path that
/// traverses an earlier symlink). `target` is the lexically folded absolute
/// target used in diagnostics; `raw_target` is the DECLARED target bytes,
/// which may be relative and may contain `..` that must be folded only after
/// preceding alias components expand (Codex R6 P1-2).
struct LayoutAlias {
    idx: usize,
    link: PathBuf,
    link_forms: BTreeSet<PathBuf>,
    target: PathBuf,
    raw_target: PathBuf,
}

/// Directional shield predicate for a single root spelling: `form` equals the
/// shield root or is a component-wise ancestor of it (a later bind stacking at
/// an ancestor would hide the earlier shield). A descendant form is the
/// intended stacking shape and does not match.
fn form_covers_root(form: &Path, root: &Path) -> bool {
    form == root || root.starts_with(form)
}

/// Whether `form` matches any recorded spelling of `shield` under the
/// directional shield predicate.
fn form_covers_shield(form: &Path, shield: &LayoutShield) -> bool {
    shield.forms.iter().any(|root| form_covers_root(form, root))
}

/// Validate a RAW sandbox path spelling for the layout state machine
/// (Codex R6 P1-2): non-empty, NUL-free, absolute. Unlike
/// [`normalize_abs_path`] this deliberately accepts `..` components so they
/// can be folded LEFT-TO-RIGHT after earlier symlink aliases expand, matching
/// the kernel's resolution order inside the bwrap namespace.
fn validate_raw_absolute_sandbox_path(raw: &Path) -> Result<(), SandboxError> {
    let bytes = raw.as_os_str().as_encoded_bytes();
    if bytes.is_empty() {
        return Err(SandboxError::InvalidPath {
            path: String::new(),
            reason: "sandbox path is empty".to_string(),
        });
    }
    if bytes.contains(&0) {
        return Err(SandboxError::InvalidPath {
            path: raw.to_string_lossy().into_owned(),
            reason: "sandbox path contains a NUL byte".to_string(),
        });
    }
    if !raw.is_absolute() {
        return Err(SandboxError::InvalidPath {
            path: raw.to_string_lossy().into_owned(),
            reason: "sandbox path must be absolute".to_string(),
        });
    }
    Ok(())
}

/// Maximum number of alias hops expanded for one path spelling
/// (Codex R5 P1-2 / R6 P1-2). The per-walk active-link set makes alias cycles
/// terminate regardless; the hop bound is defense-in-depth against
/// pathological alias chains.
const ALIAS_REWRITE_MAX_HOPS: usize = 40;

/// Build a clean absolute [`PathBuf`] from a stack of normal component names.
fn stack_to_path(stack: &[OsString]) -> PathBuf {
    let mut path = PathBuf::from("/");
    for part in stack {
        path.push(Path::new(part));
    }
    path
}

/// One step in the explicit left-to-right component resolution stream
/// (Codex R7 P1-1).
#[derive(Clone)]
enum WalkStep<'a> {
    /// A path component to push, fold (`..`), or expand through an alias.
    Component(std::path::Component<'a>),
    /// Remove the named alias link from the branch's scoped cycle-guard set
    /// once that alias's target expansion has been fully walked. The guard
    /// therefore scopes ONLY to the target expansion, not to the outer tail
    /// that follows the expanded link.
    PopActive(PathBuf),
}

/// One branch of the step-stream walk: the unprocessed suffix of the stream,
/// the resolved component stack, the scoped active-link set, and the hop count.
#[derive(Clone)]
struct WalkState<'a> {
    steps: Vec<WalkStep<'a>>,
    stack: Vec<OsString>,
    active: BTreeSet<PathBuf>,
    hops: usize,
}

/// Apply one alias expansion at stream index `index` in `state`: pop the
/// matched link frame from the stack (the target resolves against the link
/// parent), insert the link into the scoped active set, bump the hop count,
/// and replace the matched component step with the raw target components
/// followed by a [`WalkStep::PopActive`] marker. The original tail after the
/// matched component stays in the stream and is processed after the marker.
fn apply_alias_expansion<'a>(state: &mut WalkState<'a>, index: usize, alias: &'a LayoutAlias) {
    state.stack.pop();
    state.active.insert(alias.link.clone());
    state.hops += 1;
    let mut replacement: Vec<WalkStep<'a>> = alias
        .raw_target
        .components()
        .map(WalkStep::Component)
        .collect();
    replacement.push(WalkStep::PopActive(alias.link.clone()));
    state.steps.splice(index..=index, replacement);
}

/// Left-to-right POSIX component walker with declared alias expansion
/// (Codex R6 P1-2; R7 P1-1 scoped cycle guard and explicit step stream).
///
/// `seq` is the component sequence currently being resolved; `stack` is the
/// already-resolved prefix as normal component names (empty means root; the
/// anchor helper seeds it from a relative link's parent). When a pushed normal
/// component's current prefix matches an alias link (under any of its
/// precomputed effective forms), the link component is replaced by the alias's
/// raw target: an absolute target restarts at root (its RootDir component
/// clears the stack), a relative target resolves against the seeded parent
/// stack. The target components are followed by a `PopActive(link)` marker so
/// the cycle guard is released as soon as the target expansion finishes; the
/// remaining outer tail is then walked with the guard no longer covering the
/// link (a later spelling of the same link in the tail may expand again, as
/// in `/sub/../sub/secret` with `/sub -> /real`).
///
/// Each component may match several aliases; the first expansion is applied
/// in place to the current state and every additional match clones the
/// pre-expansion state onto a worklist (active sets are cloned only for such
/// branching). `active` is the set of alias links currently inside a target
/// expansion on this branch; `hops` enforces
/// [`ALIAS_REWRITE_MAX_HOPS`]. Terminal resolved paths are collected in `out`.
fn walk_sandbox_components<'a>(
    seq: &[std::path::Component<'a>],
    stack: Vec<OsString>,
    aliases: &'a [LayoutAlias],
    hops: usize,
    active: &BTreeSet<PathBuf>,
    out: &mut BTreeSet<PathBuf>,
) {
    let initial_steps: Vec<WalkStep<'a>> = seq.iter().copied().map(WalkStep::Component).collect();
    let mut work: Vec<WalkState<'a>> = vec![WalkState {
        steps: initial_steps,
        stack,
        active: active.clone(),
        hops,
    }];
    while let Some(mut state) = work.pop() {
        let mut i = 0;
        while i < state.steps.len() {
            let Some(step) = state.steps.get(i).cloned() else {
                break;
            };
            match step {
                WalkStep::PopActive(link) => {
                    state.active.remove(&link);
                    i += 1;
                }
                WalkStep::Component(component) => match component {
                    std::path::Component::RootDir | std::path::Component::Prefix(_) => {
                        state.stack.clear();
                        i += 1;
                    }
                    std::path::Component::CurDir => {
                        // `.` is a no-op.
                        i += 1;
                    }
                    std::path::Component::ParentDir => {
                        // Pop the resolved stack: if a preceding symlink
                        // component was expanded, the stack already holds the
                        // TARGET's components.
                        state.stack.pop();
                        i += 1;
                    }
                    std::path::Component::Normal(name) => {
                        state.stack.push(name.to_owned());
                        let current = stack_to_path(&state.stack);
                        let expandable: Vec<&LayoutAlias> = aliases
                            .iter()
                            .filter(|alias| alias.link_forms.contains(&current))
                            .filter(|alias| {
                                state.hops < ALIAS_REWRITE_MAX_HOPS
                                    && !state.active.contains(&alias.link)
                            })
                            .collect();
                        if expandable.is_empty() {
                            // No expandable match (or every match is cycle/hop
                            // blocked): keep the literal component and continue.
                            i += 1;
                            continue;
                        }
                        // Branch over every match after the first by cloning
                        // the pre-expansion state onto the worklist.
                        for &alias in expandable.iter().skip(1) {
                            let mut child = state.clone();
                            apply_alias_expansion(&mut child, i, alias);
                            work.push(child);
                        }
                        // Apply the first expansion to the current state and
                        // resume at the first inserted target component (same
                        // index); the splice grew the stream in place.
                        apply_alias_expansion(&mut state, i, expandable[0]);
                    }
                },
            }
        }
        out.insert(stack_to_path(&state.stack));
    }
}

/// Resolve a RAW sandbox path through the declared earlier `Symlink` alias
/// table with kernel-order left-to-right semantics (Codex R6 P1-2; R7 P1-1).
///
/// Returns every distinct effective path form reachable through alias
/// expansion (the unexpanded lexical fold is the terminal form when no alias
/// matches). The result is sorted via [`BTreeSet`].
fn resolve_sandbox_path_through_aliases<'a>(
    raw: &'a Path,
    aliases: &'a [LayoutAlias],
) -> BTreeSet<PathBuf> {
    let seq: Vec<std::path::Component<'a>> = raw.components().collect();
    let mut out = BTreeSet::new();
    walk_sandbox_components(&seq, Vec::new(), aliases, 0, &BTreeSet::new(), &mut out);
    out
}

/// Compute every effective target form of one alias for the anchor rule
/// (Codex R7 P1-1).
///
/// The lexical resolved target (`alias.target`, which already anchors a
/// relative declared target at the link parent) is ALWAYS included. The raw
/// declared target is NEVER inserted as a bare spelling: a relative raw
/// target such as `run` or `../run` must be anchored at each effective link
/// parent form (`/opt/app/current -> run` means `/opt/app/run`, never the
/// root-anchored `/run` that the old code produced and then falsely matched
/// the `/run` runtime shield). Absolute raw targets are walked through the
/// full alias table from the root; relative raw targets are walked with the
/// component stack seeded from each link parent and the alias's own link
/// pre-seeded in the scoped cycle guard.
fn alias_anchor_target_forms(alias: &LayoutAlias, aliases: &[LayoutAlias]) -> BTreeSet<PathBuf> {
    let mut forms: BTreeSet<PathBuf> = BTreeSet::new();
    forms.insert(alias.target.clone());
    if alias.raw_target.is_absolute() {
        forms.extend(resolve_sandbox_path_through_aliases(
            &alias.raw_target,
            aliases,
        ));
        return forms;
    }
    let mut seed_parents: BTreeSet<PathBuf> = alias
        .link_forms
        .iter()
        .map(|form| {
            form.parent()
                .unwrap_or_else(|| Path::new("/"))
                .to_path_buf()
        })
        .collect();
    if !alias.link_forms.contains(&alias.link) {
        seed_parents.insert(
            alias
                .link
                .parent()
                .unwrap_or_else(|| Path::new("/"))
                .to_path_buf(),
        );
    }
    let seq: Vec<std::path::Component<'_>> = alias.raw_target.components().collect();
    let guard = BTreeSet::from([alias.link.clone()]);
    for parent in seed_parents {
        let stack: Vec<OsString> = parent
            .components()
            .filter_map(|component| match component {
                std::path::Component::Normal(name) => Some(name.to_owned()),
                _ => None,
            })
            .collect();
        let mut walked = BTreeSet::new();
        walk_sandbox_components(&seq, stack, aliases, 0, &guard, &mut walked);
        forms.extend(walked);
    }
    forms
}

/// All spelling forms a shield/bind destination must be checked under:
/// the strict normalized lexical form (when the spelling has no `..`), its
/// lenient-canonical form, and every raw alias-expanded kernel-order form.
fn layout_path_forms(raw: &Path, aliases: &[LayoutAlias]) -> BTreeSet<PathBuf> {
    let mut forms = resolve_sandbox_path_through_aliases(raw, aliases);
    if let Ok(normalized) = normalize_abs_path(raw) {
        forms.insert(normalized.clone());
        if let Some(canon) = canonicalize_lenient(&normalized) {
            forms.insert(canon);
        }
    }
    forms
}

/// Validate the mount ordering contract as a SEQUENTIAL stream state machine
/// (Codex R4 P1-1; R6 P1-2 raw kernel-order alias resolution).
///
/// The stream is evaluated mount-by-mount so earlier `Symlink` aliases and
/// earlier Tmpfs shields are both visible to every later generic bind:
///
/// - Every non-root Tmpfs destination is recorded as a shield in lexical,
///   lenient-canonical, and raw alias-expanded form.
/// - Every earlier Symlink is recorded in an alias table carrying its raw
///   target (with `..` preserved) and its lexical target.
/// - For each later generic bind (`RoBind`/`RoBindTry`/`RwBind`):
///   1. Its destination is walked raw through the alias table left-to-right
///      (so `..` after an expanded alias pops the target stack); every form
///      must not equal or be an ancestor of an earlier shield.
///   2. Its SOURCE is checked lexically and canonically against the same
///      directional shield predicate: binding `/var` after a `/var/run`
///      shield (or `/run` under `/opt/leaked`) would import protected host
///      runtime sockets at the new destination.
///   3. Anchor rule: a later bind destination that equals or is an ancestor of
///      an earlier Symlink's LINK path whose resolved target reaches a runtime
///      socket root or an earlier shield is rejected (the `/mnt` bind over
///      the earlier `/mnt/r -> /run` alias anchor).
///
/// Descendant stacking (a workspace under `/tmp/...` after the `/tmp` shield,
/// a PG socket file under `/run/...`) is the intended shape and passes.
fn validate_final_mount_layout(mounts: &[MountSpec]) -> Result<(), SandboxError> {
    let mut shields: Vec<LayoutShield> = Vec::new();
    let mut aliases: Vec<LayoutAlias> = Vec::new();

    for (idx, mount) in mounts.iter().enumerate() {
        match mount {
            MountSpec::Tmpfs { dst, .. } => {
                validate_raw_absolute_sandbox_path(dst)?;
                let forms = layout_path_forms(dst, &aliases);
                let is_root = normalize_abs_path(dst)
                    .map_or_else(|_| dst.as_os_str() == "/", |d| d.as_os_str() == "/");
                if !is_root {
                    let lex = normalize_abs_path(dst)
                        .unwrap_or_else(|_| forms.iter().next().cloned().unwrap_or(dst.clone()));
                    shields.push(LayoutShield {
                        idx,
                        lex,
                        forms: forms.into_iter().collect(),
                    });
                }
            }
            MountSpec::Symlink { target, link } => {
                let link_norm = normalize_abs_path(link)?;
                let target_resolved = resolve_link_target(&link_norm, target);
                // Expand the link spelling through aliases EARLIER than this
                // Symlink only; the new alias is not visible to itself.
                let link_forms = resolve_sandbox_path_through_aliases(&link_norm, &aliases);
                aliases.push(LayoutAlias {
                    idx,
                    link: link_norm,
                    link_forms,
                    target: target_resolved,
                    raw_target: target.clone(),
                });
            }
            MountSpec::RoBind { src, dst }
            | MountSpec::RoBindTry { src, dst }
            | MountSpec::RwBind { src, dst } => {
                validate_generic_bind_layout(idx, src, dst, &shields, &aliases)?;
            }
            // Dev/Proc/Dir/RemountRo/MaskFile/UnixSocketBind do not introduce
            // generic source/destination trees subject to this state check;
            // typed pins carry their own identity validation.
            _ => {}
        }
    }
    Ok(())
}

/// Per-generic-bind step of the sequential layout state machine: validate the
/// source strictly, build the RAW kernel-order destination forms, then run
/// the destination-shield, source-shield, and alias-anchor predicates.
fn validate_generic_bind_layout(
    idx: usize,
    src: &Path,
    dst: &Path,
    shields: &[LayoutShield],
    aliases: &[LayoutAlias],
) -> Result<(), SandboxError> {
    let src_norm = normalize_abs_path(src)?;
    let src_canon = canonicalize_lenient(&src_norm).unwrap_or_else(|| src_norm.clone());
    validate_raw_absolute_sandbox_path(dst)?;
    let dst_forms = layout_path_forms(dst, aliases);
    let dst_norm = normalize_abs_path(dst).unwrap_or_else(|_| {
        dst_forms
            .iter()
            .next()
            .cloned()
            .unwrap_or_else(|| dst.to_path_buf())
    });
    let dst_forms_vec: Vec<PathBuf> = dst_forms.into_iter().collect();

    check_destination_against_shields(idx, &dst_norm, &dst_forms_vec, shields)?;
    check_source_against_shields(idx, &src_norm, &src_canon, &dst_norm, shields)?;
    check_alias_anchor(idx, &dst_norm, &dst_forms_vec, aliases, shields)?;
    Ok(())
}

/// Reject a generic bind whose destination (in any spelling) equals or is an
/// ancestor of an earlier non-root Tmpfs shield.
fn check_destination_against_shields(
    idx: usize,
    dst_norm: &Path,
    dst_forms: &[PathBuf],
    shields: &[LayoutShield],
) -> Result<(), SandboxError> {
    for form in dst_forms {
        for shield in shields {
            if form_covers_shield(form, shield) {
                return Err(SandboxError::InvalidPath {
                    path: dst_norm.to_string_lossy().into_owned(),
                    reason: format!(
                        "mount at index {idx} destination form `{}` equals or is an \
                         ancestor of the earlier non-root Tmpfs shield at index {} \
                         (`{}`); a later bind over a shield root or through a \
                         symlink alias would defeat runtime/home shielding",
                        form.display(),
                        shield.idx,
                        shield.lex.display()
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Reject a generic bind whose SOURCE equals or is an ancestor of an earlier
/// shield root: binding a shielded host root at another destination would
/// re-expose its sockets/credentials.
fn check_source_against_shields(
    idx: usize,
    src_norm: &Path,
    src_canon: &Path,
    dst_norm: &Path,
    shields: &[LayoutShield],
) -> Result<(), SandboxError> {
    for form in [src_norm, src_canon] {
        for shield in shields {
            if form_covers_shield(form, shield) {
                return Err(SandboxError::InvalidPath {
                    path: src_norm.to_string_lossy().into_owned(),
                    reason: format!(
                        "mount at index {idx} source `{}` (destination `{}`) equals or \
                         is an ancestor of the earlier Tmpfs shield at index {} \
                         (`{}`); binding a shielded host root at another destination \
                         would re-expose its sockets/credentials",
                        form.display(),
                        dst_norm.display(),
                        shield.idx,
                        shield.lex.display()
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Anchor rule: a later bind destination that equals or is an ancestor of an
/// earlier Symlink's LINK path whose resolved target reaches a runtime
/// socket root or an earlier shield is rejected (the `/mnt` bind over the
/// earlier `/mnt/r -> /run` alias anchor).
///
/// Codex R5 P1-2: the alias target is itself expanded through the full
/// alias table (e.g. `/a -> /b`, `/b -> /run` makes the `/a` anchor reach
/// `/run`), and every recorded shield spelling is considered. Codex R6 P1-2:
/// the raw target is walked left-to-right so `..` inside a chained target
/// folds after preceding alias expansion, and the bind's raw destination forms
/// are matched against the link's effective forms.
fn check_alias_anchor(
    idx: usize,
    dst_norm: &Path,
    dst_forms: &[PathBuf],
    aliases: &[LayoutAlias],
    shields: &[LayoutShield],
) -> Result<(), SandboxError> {
    for alias in aliases {
        let covers_alias_link = dst_forms.iter().any(|form| {
            alias
                .link_forms
                .iter()
                .any(|link_form| form == link_form || link_form.starts_with(form))
        }) || alias.link == dst_norm
            || alias.link.starts_with(dst_norm);
        if !covers_alias_link {
            continue;
        }
        let target_forms = alias_anchor_target_forms(alias, aliases);
        let alias_protected = target_forms.iter().any(|target| {
            crate::profile::runtime_shield_covering(target).is_some()
                || shields.iter().any(|shield| {
                    // The target overlaps a shield in either directional
                    // spelling: the alias target may equal/ancestor a shield
                    // spelling, or the shield's lexical root may lie inside
                    // the alias target (the R4 synthetic-shield clause).
                    form_covers_shield(target, shield) || form_covers_root(&shield.lex, target)
                })
        });
        if alias_protected {
            return Err(SandboxError::InvalidPath {
                path: dst_norm.to_string_lossy().into_owned(),
                reason: format!(
                    "mount at index {idx} destination `{}` stacks over the earlier \
                     Symlink alias at index {} (`{}` -> `{}`) whose resolved \
                     target reaches a protected runtime/shield root; reorder the bind \
                     before the symlink or point the alias chain at a non-protected path",
                    dst_norm.display(),
                    alias.idx,
                    alias.link.display(),
                    alias.target.display()
                ),
            });
        }
    }
    Ok(())
}

/// The eight immutable FHS root trees that gate profiles bind via
/// `--ro-bind-try` (including `/etc`). Every one of them is audited by the
/// socket pass with the shared directory-identity dedup set; none is skipped.
/// They are not recorded as [`AuditedDir`] launch re-checks because their
/// identity is the host's own OS root set and the gate preset never mutates
/// them; caller-controlled trees (workspace, toolchains, custom binds) are
/// recorded.
const FHS_AUDIT_ROOTS: &[&str] = &[
    "/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32", "/libx32", "/etc",
];

/// A directory bind collected for the socket audit, with normalized host and
/// sandbox destinations and its position in the mount list (used to decide
/// whether a later shield or mask covers a discovered socket).
struct DirBind {
    idx: usize,
    src: PathBuf,
    dst: PathBuf,
    /// Normalized destinations of `Tmpfs` mounts emitted BEFORE this bind,
    /// captured in the same single pass that collects the bind (Audit 141
    /// P0-3: replaces a per-bind rescan of the preceding mount list).
    shield_roots: Vec<PathBuf>,
}

/// Whether `path` is `/etc` or a component-wise descendant of `/etc`
/// (`/etc2` is not a match because [`Path::starts_with`] is component-wise).
fn is_etc_subtree(path: &Path) -> bool {
    path == Path::new("/etc") || path.starts_with(Path::new("/etc"))
}

/// Enforce [`crate::isolation::SocketMaskPolicy::mask_host_sockets`] for a
/// planned profile and return the audited non-FHS directory records used by
/// [`ExecutionPlan::verify_pinned_mounts`] before launch.
///
/// Contract (Codex R4 P1-3/P2-1; R6 P1-4):
/// - `mask_host_sockets = false` on a non-gate profile records nothing.
/// - `mask_host_sockets = false` on a `GateBuild`/`GateScenario` profile
///   STILL records every non-FHS-exempt generic bind with
///   `check_sockets: false`, so launch-time identity and credential rechecks
///   run even though no socket walk was performed at plan time.
/// - Masking combined with [`NetworkPolicy::Inherited`] fails with
///   [`SandboxError::UnsupportedOnHost`]: path audits cannot cover host
///   ABSTRACT Unix sockets reachable through the shared network namespace.
/// - A wholesale `RoBind { /, / }` is rejected (the gate model uses the FHS
///   root set plus explicit shields).
/// - The `allow_sockets` list applies ONLY to explicit
///   [`MountSpec::UnixSocketBind`] pins, checked in lexical and canonical
///   spelling. Sockets discovered inside generic binds are never
///   allow-bypassed; they are accepted only when a LATER Tmpfs covers an
///   ancestor destination or a later MaskFile sits at the exact destination.
/// - Every generic bind source is classified with `symlink_metadata` BEFORE
///   `read_dir`: socket/symlink-to-socket sources are rejected, regular files
///   and symlinks-to-files/dangling links/special nodes all receive rich
///   launch records, and real directories (or symlinks to them) are
///   recursively audited with an active-ancestor identity stack so distinct
///   non-ancestor exposures of the same `(dev, ino)` are each walked and
///   adjudicated (Codex R6 P1-3). All eight FHS roots are audited; `/etc`
///   uses the strict EACCES dot-probe rule implemented in
///   [`audit_tree_sockets`].
fn enforce_socket_mask(profile: &SandboxProfile) -> Result<Vec<AuditedDir>, SandboxError> {
    let mask_on = profile.isolation.socket_mask.mask_host_sockets;
    let is_gate = matches!(
        profile.kind,
        crate::profile::SandboxKind::GateBuild | crate::profile::SandboxKind::GateScenario
    );
    if !mask_on && !is_gate {
        return Ok(Vec::new());
    }

    if mask_on {
        if profile.isolation.network == NetworkPolicy::Inherited {
            return Err(SandboxError::UnsupportedOnHost(
                "mask_host_sockets cannot be combined with NetworkPolicy::Inherited: host abstract \
                 Unix-domain sockets (for example `@/tmp/...` or the per-user D-Bus abstract socket) \
                 remain reachable through the shared network namespace and cannot be masked by mount \
                 audits; use NetworkPolicy::LoopbackOnly (`--unshare-net`) or disable \
                 mask_host_sockets"
                    .to_string(),
            ));
        }

        for mount in &profile.mounts {
            if let MountSpec::RoBind { src, dst } = mount {
                let src_norm = normalize_abs_path(src)?;
                let dst_norm = normalize_abs_path(dst)?;
                if src_norm.as_os_str() == "/" && dst_norm.as_os_str() == "/" {
                    return Err(SandboxError::UnsupportedOnHost(
                        "host socket masking cannot be combined with a wholesale `--ro-bind / /`; \
                         use the eight FHS RoBindTry roots (/usr /bin /sbin /lib /lib64 /lib32 \
                         /libx32 /etc) with explicit /tmp /var/tmp /run /var/run and home shields, \
                         or mount the specific socket via MountSpec::UnixSocketBind"
                            .to_string(),
                    ));
                }
            }
        }

        // Allow list in both lexical and lenient-canonical spellings so alias
        // spellings cannot bypass the typed-pin identity check.
        let mut allow_lex: BTreeSet<PathBuf> = BTreeSet::new();
        let mut allow_canon: BTreeSet<PathBuf> = BTreeSet::new();
        for path in &profile.isolation.socket_mask.allow_sockets {
            let norm = normalize_abs_path(path)?;
            allow_lex.insert(norm.clone());
            allow_canon.insert(canonicalize_lenient(&norm).unwrap_or_else(|| norm.clone()));
        }

        for mount in &profile.mounts {
            if let MountSpec::UnixSocketBind { src, .. } = mount {
                let src_norm = normalize_abs_path(src)?;
                let src_canon = canonicalize_lenient(&src_norm).unwrap_or_else(|| src_norm.clone());
                let allowed = allow_lex.contains(&src_norm)
                    || allow_lex.contains(&src_canon)
                    || allow_canon.contains(&src_norm)
                    || allow_canon.contains(&src_canon);
                if !allowed {
                    return Err(SandboxError::BackendValidation(format!(
                        "UnixSocketBind source `{}` is not listed in socket_mask.allow_sockets while \
                         mask_host_sockets is enabled; add the exact socket path to the allow list",
                        src_norm.display()
                    )));
                }
            }
        }
    }

    let mut dir_binds = Vec::new();
    let mut earlier_shields: Vec<PathBuf> = Vec::new();
    for (idx, mount) in profile.mounts.iter().enumerate() {
        if let MountSpec::Tmpfs { dst, .. } = mount {
            if let Ok(normalized) = normalize_abs_path(dst) {
                earlier_shields.push(normalized);
            }
            continue;
        }
        let (MountSpec::RoBind { src, dst }
        | MountSpec::RoBindTry { src, dst }
        | MountSpec::RwBind { src, dst }) = mount
        else {
            continue;
        };
        dir_binds.push(DirBind {
            idx,
            src: normalize_abs_path(src)?,
            dst: normalize_abs_path(dst)?,
            shield_roots: earlier_shields.clone(),
        });
    }

    // Codex R5 P1-3: the directory-identity tracker is PER BIND. Each
    // generic bind independently walks its own source tree, adjudicates socket
    // coverage under its OWN destination, and stores the FULL set of
    // discovered sockets on its record. Codex R6 P1-3: the tracker is the
    // active-ancestor stack of the DFS event walk (insert on enter, remove on
    // exit), so the same `(dev, ino)` exposed through two non-ancestor paths
    // (submounts / hard-linked directory trees) is walked under every path.
    // Codex R7 P1-2: identity is the mount-aware triple `(mnt_id, dev, ino)`;
    // an ancestor bind of a directory onto its own descendant shares dev:ino
    // with the root frame but has a distinct mnt_id, so the anchor exposure
    // is walked instead of being collapsed into the root frame. Codex R8
    // P1-1: a missing Linux mount id on a repeated `(dev, ino)` fails closed
    // in the shared `ActiveAncestorDirs` helper.
    let mut audited_dirs = Vec::new();
    for bind in &dir_binds {
        let mut active_ancestors = ActiveAncestorDirs::new();
        if let Some(record) = audit_one_generic_bind(profile, bind, &mut active_ancestors, mask_on)?
        {
            audited_dirs.push(record);
        }
    }
    Ok(audited_dirs)
}

/// Classification of one generic bind source for the socket audit and the
/// rich launch record (Codex R5 P1-4; R6 P1-4 adds file/dangling/special
/// classes so no bind source is silently dropped from launch verification).
enum GenericBindSource {
    /// `symlink_metadata` returned `NotFound`: the source is absent.
    Missing,
    /// A non-symlink regular file with its pinned `(dev, ino)`.
    RegularFile { dev: u64, ino: u64 },
    /// A real directory with its pinned `(dev, ino)`; the walk root is the
    /// source path itself.
    Directory { dev: u64, ino: u64 },
    /// A symlink to a directory: the raw `read_link` target, the followed
    /// target `(dev, ino)`, and the canonical walk root.
    SymlinkToDir {
        link_target: PathBuf,
        target_dev: u64,
        target_ino: u64,
        walk_root: PathBuf,
    },
    /// A symlink to a regular file: the raw target spelling and the followed
    /// file identity (Codex R6 P1-4).
    SymlinkToFile {
        link_target: PathBuf,
        target_dev: u64,
        target_ino: u64,
    },
    /// A symlink whose target is absent (Codex R6 P1-4).
    DanglingSymlink { link_target: PathBuf },
    /// A non-socket special node (FIFO / char / block device) or a symlink to
    /// one. `category` is the stable token from [`special_node_category`],
    /// prefixed with `symlink_to_` for link sources; `dev`/`ino` are the
    /// lstat identity of the node itself for direct nodes and the FOLLOWED
    /// target identity for symlinks.
    SpecialNode {
        category: String,
        dev: u64,
        ino: u64,
    },
}

/// Stable category token for a non-socket special file type.
#[cfg(unix)]
fn special_node_category(file_type: std::fs::FileType) -> &'static str {
    use std::os::unix::fs::FileTypeExt;
    if file_type.is_fifo() {
        "fifo"
    } else if file_type.is_char_device() {
        "char_device"
    } else if file_type.is_block_device() {
        "block_device"
    } else {
        "special"
    }
}

/// Stable category token for a non-socket special file type (non-Unix builds
/// have no FIFO/device distinctions).
#[cfg(not(unix))]
fn special_node_category(_file_type: std::fs::FileType) -> &'static str {
    "special"
}

/// Whether a generic bind has the narrow Codex R5 P1-5 FHS exemption shape:
/// a strict or try read-only bind whose normalized source and destination
/// are the SAME path and that path is exactly one of the eight FHS audit
/// roots.
///
/// A `RwBind` of an FHS root and any relocated (`src != dst`) read-only FHS
/// bind are NOT exempt: they must run the full gate credential/source audit
/// and receive an [`AuditedDir`] record.
fn fhs_canonical_same_path_exempt(mount: &MountSpec, src_norm: &Path, dst_norm: &Path) -> bool {
    matches!(
        mount,
        MountSpec::RoBind { .. } | MountSpec::RoBindTry { .. }
    ) && src_norm == dst_norm
        && FHS_AUDIT_ROOTS
            .iter()
            .any(|root| src_norm == Path::new(root))
}

/// Classify and audit one generic bind, adjudicate every socket found in its
/// tree under THIS bind's destination, and return the rich [`AuditedDir`]
/// record for every non-exempt bind (Codex R5 P1-4; R6 P1-3/P1-4/P1-5).
///
/// `active_ancestors` is the per-bind DFS active-identity tracker used by
/// [`audit_tree_sockets`]. `socket_audit` is `false` for gate profiles whose
/// `mask_host_sockets` is disabled: classification and launch records are
/// still produced, but no socket walk/coverage adjudication runs.
#[allow(clippy::too_many_lines)] // one bind's ordered classify/adjudicate/record audit sequence
fn audit_one_generic_bind(
    profile: &SandboxProfile,
    bind: &DirBind,
    active_ancestors: &mut ActiveAncestorDirs,
    socket_audit: bool,
) -> Result<Option<AuditedDir>, SandboxError> {
    let class = classify_generic_bind_source(bind)?;
    let is_gate = matches!(
        profile.kind,
        crate::profile::SandboxKind::GateBuild | crate::profile::SandboxKind::GateScenario
    );
    let fhs_exempt = profile
        .mounts
        .get(bind.idx)
        .is_some_and(|mount| fhs_canonical_same_path_exempt(mount, &bind.src, &bind.dst));
    let shield_roots = bind.shield_roots.clone();
    // Codex R6 P1-5: the `.cargo/bin` carve-out belongs to read-only
    // toolchain binds only; a writable RwBind record always carries false.
    let allow_cargo_exception = matches!(
        profile.mounts.get(bind.idx),
        Some(MountSpec::RoBind { .. } | MountSpec::RoBindTry { .. })
    );

    // Walk the tree only for directory classes when socket auditing is on,
    // using this bind's OWN active-ancestor set (the caller creates a fresh
    // set per bind, R5 P1-3 / R6 P1-3).
    let (sockets, walk_root): (Vec<PathBuf>, Option<PathBuf>) = if socket_audit {
        match &class {
            GenericBindSource::Directory { .. } => {
                let sockets =
                    audit_tree_sockets(&bind.src, is_etc_subtree(&bind.src), active_ancestors)?;
                (sockets, Some(bind.src.clone()))
            }
            GenericBindSource::SymlinkToDir { walk_root, .. } => {
                let sockets =
                    audit_tree_sockets(walk_root, is_etc_subtree(&bind.src), active_ancestors)?;
                (sockets, Some(walk_root.clone()))
            }
            _ => (Vec::new(), None),
        }
    } else {
        (Vec::new(), None)
    };

    // Adjudicate socket coverage under this bind's own destination.
    if let Some(walk_root) = &walk_root {
        for host_socket in &sockets {
            let relative = host_socket
                .strip_prefix(walk_root)
                .unwrap_or_else(|_| Path::new(""));
            let sandbox_socket = bind.dst.join(relative);
            let sandbox_norm =
                normalize_abs_path(&sandbox_socket).unwrap_or(sandbox_socket.clone());
            if socket_covered_by_later_mount(profile, bind.idx, &sandbox_norm) {
                continue;
            }
            return Err(SandboxError::BackendValidation(format!(
                "Unix socket `{}` found inside generic mounted tree `{}` (sandbox path `{}`); \
                 host-socket masking is enabled. Mount the socket via MountSpec::UnixSocketBind with \
                 an allow-list entry, add a later Tmpfs over its parent directory, or add a MaskFile \
                 over the socket destination",
                host_socket.display(),
                bind.src.display(),
                sandbox_norm.display()
            )));
        }
    }

    if fhs_exempt {
        // Canonical same-path FHS root binds are the host OS root set: the
        // socket walk and coverage adjudication above still run when masking
        // is on, but no launch record is stored (R5 P1-5 narrows this
        // exemption).
        return Ok(None);
    }

    let record = match class {
        GenericBindSource::Missing => AuditedDir {
            src: bind.src.clone(),
            dst: bind.dst.clone(),
            kind: AuditedSourceKind::Missing,
            dev: 0,
            ino: 0,
            is_gate,
            known_sockets: Vec::new(),
            shield_roots,
            approved_root: None,
            check_sockets: socket_audit,
            allow_cargo_exception: Some(allow_cargo_exception),
        },
        GenericBindSource::RegularFile { dev, ino } => AuditedDir {
            src: bind.src.clone(),
            dst: bind.dst.clone(),
            kind: AuditedSourceKind::RegularFile { dev, ino },
            dev,
            ino,
            is_gate,
            known_sockets: Vec::new(),
            shield_roots,
            approved_root: None,
            check_sockets: socket_audit,
            allow_cargo_exception: Some(allow_cargo_exception),
        },
        GenericBindSource::Directory { dev, ino } => {
            let approved_root = canonicalize_lenient(&bind.src).unwrap_or_else(|| bind.src.clone());
            AuditedDir {
                src: bind.src.clone(),
                dst: bind.dst.clone(),
                kind: AuditedSourceKind::Directory { dev, ino },
                dev,
                ino,
                is_gate,
                known_sockets: sockets,
                shield_roots,
                approved_root: Some(approved_root),
                check_sockets: socket_audit,
                allow_cargo_exception: Some(allow_cargo_exception),
            }
        }
        GenericBindSource::SymlinkToDir {
            link_target,
            target_dev,
            target_ino,
            walk_root,
        } => AuditedDir {
            src: bind.src.clone(),
            dst: bind.dst.clone(),
            kind: AuditedSourceKind::SymlinkToDir {
                link_target,
                target_dev,
                target_ino,
            },
            dev: target_dev,
            ino: target_ino,
            is_gate,
            known_sockets: sockets,
            shield_roots,
            approved_root: Some(walk_root),
            check_sockets: socket_audit,
            allow_cargo_exception: Some(allow_cargo_exception),
        },
        GenericBindSource::SymlinkToFile {
            link_target,
            target_dev,
            target_ino,
        } => AuditedDir {
            src: bind.src.clone(),
            dst: bind.dst.clone(),
            kind: AuditedSourceKind::SymlinkToFile {
                link_target,
                target_dev,
                target_ino,
            },
            dev: target_dev,
            ino: target_ino,
            is_gate,
            known_sockets: Vec::new(),
            shield_roots,
            approved_root: None,
            check_sockets: false,
            allow_cargo_exception: Some(allow_cargo_exception),
        },
        GenericBindSource::DanglingSymlink { link_target } => AuditedDir {
            src: bind.src.clone(),
            dst: bind.dst.clone(),
            kind: AuditedSourceKind::DanglingSymlink { link_target },
            dev: 0,
            ino: 0,
            is_gate,
            known_sockets: Vec::new(),
            shield_roots,
            approved_root: None,
            check_sockets: false,
            allow_cargo_exception: Some(allow_cargo_exception),
        },
        GenericBindSource::SpecialNode { category, dev, ino } => AuditedDir {
            src: bind.src.clone(),
            dst: bind.dst.clone(),
            kind: AuditedSourceKind::SpecialNode { category },
            dev,
            ino,
            is_gate,
            known_sockets: Vec::new(),
            shield_roots,
            approved_root: None,
            check_sockets: false,
            allow_cargo_exception: Some(allow_cargo_exception),
        },
    };
    Ok(Some(record))
}

/// Stat a generic bind source and classify it for the socket audit and the
/// launch record (Codex R5 P1-4; R6 P1-4).
///
/// Socket sources (direct or via a symlink) are rejected with the typed-pin
/// guidance. Missing sources, regular files, real directories, and
/// symlinks-to-directories are returned as their rich classes; symlinks to
/// regular files, dangling symlinks, and FIFO/device nodes (including
/// symlinks to them) are returned as the R6 rich classes so every generic
/// bind gets a launch verification record.
#[allow(clippy::too_many_lines)] // R6 P1-2/P1-4 source classification across alias/symlink/rich-kind branches
fn classify_generic_bind_source(bind: &DirBind) -> Result<GenericBindSource, SandboxError> {
    let lstat = match std::fs::symlink_metadata(&bind.src) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(GenericBindSource::Missing);
        }
        Err(error) => {
            return Err(SandboxError::InvalidPath {
                path: bind.src.to_string_lossy().into_owned(),
                reason: format!("cannot stat generic bind source before socket audit: {error}"),
            });
        }
    };

    #[cfg(unix)]
    if lstat.file_type().is_socket() {
        return Err(SandboxError::BackendValidation(format!(
            "generic bind source `{}` (destination `{}`) is a Unix domain socket; mount it \
             through MountSpec::UnixSocketBind with an allow-listed, identity-pinned socket \
             instead of a generic directory/file bind",
            bind.src.display(),
            bind.dst.display()
        )));
    }

    if lstat.file_type().is_file() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            return Ok(GenericBindSource::RegularFile {
                dev: lstat.dev(),
                ino: lstat.ino(),
            });
        }
        #[cfg(not(unix))]
        {
            let _ = lstat;
            return Ok(GenericBindSource::RegularFile { dev: 0, ino: 0 });
        }
    }
    if lstat.file_type().is_symlink() {
        let link_target = std::fs::read_link(&bind.src).unwrap_or_else(|_| PathBuf::new());
        return match std::fs::metadata(&bind.src) {
            Ok(target) => {
                #[cfg(unix)]
                if target.file_type().is_socket() {
                    return Err(SandboxError::BackendValidation(format!(
                        "generic bind source `{}` is a symlink to a Unix domain socket; mount \
                         the socket through MountSpec::UnixSocketBind instead",
                        bind.src.display()
                    )));
                }
                if target.file_type().is_dir() {
                    let walk_root =
                        canonicalize_lenient(&bind.src).unwrap_or_else(|| bind.src.clone());
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        return Ok(GenericBindSource::SymlinkToDir {
                            link_target,
                            target_dev: target.dev(),
                            target_ino: target.ino(),
                            walk_root,
                        });
                    }
                    #[cfg(not(unix))]
                    {
                        return Ok(GenericBindSource::SymlinkToDir {
                            link_target,
                            target_dev: 0,
                            target_ino: 0,
                            walk_root,
                        });
                    }
                }
                if target.file_type().is_file() {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        return Ok(GenericBindSource::SymlinkToFile {
                            link_target,
                            target_dev: target.dev(),
                            target_ino: target.ino(),
                        });
                    }
                    #[cfg(not(unix))]
                    {
                        return Ok(GenericBindSource::SymlinkToFile {
                            link_target,
                            target_dev: 0,
                            target_ino: 0,
                        });
                    }
                }
                // Symlink to a FIFO / char / block special node: record it
                // with a stable category instead of silently dropping it
                // (Codex R6 P1-4).
                let category = format!("symlink_to_{}", special_node_category(target.file_type()));
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    Ok(GenericBindSource::SpecialNode {
                        category,
                        dev: target.dev(),
                        ino: target.ino(),
                    })
                }
                #[cfg(not(unix))]
                {
                    let _ = category;
                    Ok(GenericBindSource::SpecialNode {
                        category: "symlink_to_special".to_string(),
                        dev: 0,
                        ino: 0,
                    })
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                // Dangling symlink: the link exists but its target is absent.
                Ok(GenericBindSource::DanglingSymlink { link_target })
            }
            Err(error) => Err(SandboxError::InvalidPath {
                path: bind.src.to_string_lossy().into_owned(),
                reason: format!("cannot follow generic bind symlink source: {error}"),
            }),
        };
    }
    if lstat.file_type().is_dir() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            return Ok(GenericBindSource::Directory {
                dev: lstat.dev(),
                ino: lstat.ino(),
            });
        }
        #[cfg(not(unix))]
        {
            return Ok(GenericBindSource::Directory { dev: 0, ino: 0 });
        }
    }
    // FIFO, block/char device, ...: record the special node with its own
    // lstat identity and stable category (Codex R6 P1-4).
    let category = special_node_category(lstat.file_type()).to_string();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(GenericBindSource::SpecialNode {
            category,
            dev: lstat.dev(),
            ino: lstat.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        let _ = category;
        Ok(GenericBindSource::SpecialNode {
            category: "special".to_string(),
            dev: 0,
            ino: 0,
        })
    }
}

/// Re-verify one [`AuditedDir`] immediately before launch (Codex R4
/// P1-2/P1-3; R5 P1-4 generalized kinds; R6 P1-4/P2-2 adds file,
/// dangling, special-node and legacy records and gates the socket walk on
/// [`AuditedDir::check_sockets`]).
///
/// The check is dispatched on [`AuditedSourceKind`]:
/// - [`AuditedSourceKind::Missing`]: the source must still be absent
///   (`lstat` returns `NotFound`); a reappeared path aborts launch.
/// - [`AuditedSourceKind::RegularFile`]: the source must still be a
///   non-symlink regular file with the recorded `(dev, ino)`; gate trees
///   additionally re-run the credential leaf-name check with the record's
///   cargo flag.
/// - [`AuditedSourceKind::Directory`]: the source must still be a directory
///   with the same `(dev, ino)` identity (an inode swap or rename is
///   rejected). Gate trees get the full recursive credential re-scan with
///   the record's order-aware shield roots and approved root. When
///   `check_sockets` is set, the socket walk is then repeated with a fresh
///   active-ancestor stack; every socket found now must be one of the
///   `known_sockets` recorded at plan time.
/// - [`AuditedSourceKind::SymlinkToDir`]: the link itself must still be a
///   symlink with the exact recorded `read_link` target, and the followed
///   directory must keep the recorded target `(dev, ino)`; the resolved
///   target is re-scanned for credentials and (when enabled) fresh sockets.
/// - [`AuditedSourceKind::SymlinkToFile`]: the link spelling and the
///   followed regular-file identity must be unchanged.
/// - [`AuditedSourceKind::DanglingSymlink`]: the link spelling is unchanged
///   and its target is still absent.
/// - [`AuditedSourceKind::SpecialNode`]: the node category (and identity for
///   direct nodes / followed identity for symlinks) is unchanged.
/// - [`AuditedSourceKind::LegacyDirectory`]: pre-R5 records verify against
///   the top-level [`AuditedDir::dev`]/[`AuditedDir::ino`].
#[allow(clippy::too_many_lines)] // one recorded source's ordered re-verification branches
pub(crate) fn verify_audited_dir(
    dir: &AuditedDir,
    allow_cargo_exception: bool,
) -> Result<(), SandboxError> {
    let host_home = crate::profile::host_home_from_shield_roots(&dir.shield_roots);
    match &dir.kind {
        AuditedSourceKind::Missing => match std::fs::symlink_metadata(&dir.src) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Ok(metadata) => Err(SandboxError::BackendValidation(format!(
                "audited mount source `{}` (destination `{}`) was missing at planning but \
                     now exists (file type {:?}); refusing launch",
                dir.src.display(),
                dir.dst.display(),
                metadata.file_type()
            ))),
            Err(error) => Err(SandboxError::InvalidPath {
                path: dir.src.to_string_lossy().into_owned(),
                reason: format!("audited missing source cannot be stat'd before launch: {error}"),
            }),
        },
        AuditedSourceKind::RegularFile { dev, ino } => {
            let metadata =
                std::fs::symlink_metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!(
                        "audited regular-file source cannot be stat'd before launch: {error}"
                    ),
                })?;
            if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
                return Err(SandboxError::BackendValidation(format!(
                    "audited mount source `{}` (destination `{}`) is no longer a regular file; \
                     refusing launch",
                    dir.src.display(),
                    dir.dst.display()
                )));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if metadata.dev() != *dev || metadata.ino() != *ino {
                    return Err(SandboxError::BackendValidation(format!(
                        "audited regular file `{}` identity changed since planning (planned \
                         dev={dev} ino={ino}; now dev={} ino={}); refusing launch",
                        dir.src.display(),
                        metadata.dev(),
                        metadata.ino()
                    )));
                }
            }
            if dir.is_gate
                && let Some(secret_name) = crate::profile::gate_credential_name_hit(
                    &dir.src,
                    allow_cargo_exception,
                    host_home.as_deref(),
                )
            {
                return Err(SandboxError::BackendValidation(format!(
                    "gate bind source `{}` (destination `{}`) now contains a credential \
                     entry named `{secret_name}`; refusing launch",
                    dir.src.display(),
                    dir.dst.display()
                )));
            }
            Ok(())
        }
        AuditedSourceKind::Directory { dev, ino } => {
            let metadata =
                std::fs::symlink_metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!("audited mount source cannot be stat'd before launch: {error}"),
                })?;
            if !metadata.file_type().is_dir() {
                return Err(SandboxError::BackendValidation(format!(
                    "audited mount source `{}` (destination `{}`) is no longer a directory; \
                     refusing launch",
                    dir.src.display(),
                    dir.dst.display()
                )));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if metadata.dev() != *dev || metadata.ino() != *ino {
                    return Err(SandboxError::BackendValidation(format!(
                        "audited mount directory `{}` identity changed since planning (planned \
                         dev={dev} ino={ino}; now dev={} ino={}); refusing launch",
                        dir.src.display(),
                        metadata.dev(),
                        metadata.ino()
                    )));
                }
            }
            if dir.is_gate {
                crate::profile::rescan_directory_credentials(
                    &dir.src,
                    &dir.shield_roots,
                    dir.approved_root.as_deref(),
                    allow_cargo_exception,
                    host_home.as_deref(),
                )?;
            }
            if dir.check_sockets {
                verify_known_sockets(&dir.src, &dir.known_sockets, &dir.src, dir.is_gate)?;
            }
            Ok(())
        }
        AuditedSourceKind::SymlinkToDir {
            link_target,
            target_dev,
            target_ino,
        } => {
            let link_metadata =
                std::fs::symlink_metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!(
                        "audited symlink source cannot be lstat'd before launch: {error}"
                    ),
                })?;
            if !link_metadata.file_type().is_symlink() {
                return Err(SandboxError::BackendValidation(format!(
                    "audited mount source `{}` (destination `{}`) is no longer a symlink; \
                     refusing launch",
                    dir.src.display(),
                    dir.dst.display()
                )));
            }
            let current_target =
                std::fs::read_link(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!("cannot read audited symlink target before launch: {error}"),
                })?;
            if &current_target != link_target {
                return Err(SandboxError::BackendValidation(format!(
                    "audited symlink `{}` target changed since planning (planned `{}`; now \
                     `{}`); refusing launch",
                    dir.src.display(),
                    link_target.display(),
                    current_target.display()
                )));
            }
            let target_metadata =
                std::fs::metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!("cannot follow audited symlink target before launch: {error}"),
                })?;
            if !target_metadata.file_type().is_dir() {
                return Err(SandboxError::BackendValidation(format!(
                    "audited symlink `{}` target is no longer a directory; refusing launch",
                    dir.src.display()
                )));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if target_metadata.dev() != *target_dev || target_metadata.ino() != *target_ino {
                    return Err(SandboxError::BackendValidation(format!(
                        "audited symlink target of `{}` identity changed since planning \
                         (planned dev={target_dev} ino={target_ino}; now dev={} ino={}); \
                         refusing launch",
                        dir.src.display(),
                        target_metadata.dev(),
                        target_metadata.ino()
                    )));
                }
            }
            let resolved = canonicalize_lenient(&dir.src).unwrap_or_else(|| dir.src.clone());
            if dir.is_gate {
                crate::profile::rescan_directory_credentials(
                    &resolved,
                    &dir.shield_roots,
                    dir.approved_root.as_deref().or(Some(&resolved)),
                    allow_cargo_exception,
                    host_home.as_deref(),
                )?;
            }
            if dir.check_sockets {
                verify_known_sockets(&resolved, &dir.known_sockets, &resolved, dir.is_gate)?;
            }
            Ok(())
        }
        AuditedSourceKind::SymlinkToFile {
            link_target,
            target_dev,
            target_ino,
        } => {
            let link_metadata =
                std::fs::symlink_metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!(
                        "audited symlink-to-file source cannot be lstat'd before launch: {error}"
                    ),
                })?;
            if !link_metadata.file_type().is_symlink() {
                return Err(SandboxError::BackendValidation(format!(
                    "audited mount source `{}` (destination `{}`) is no longer a symlink; \
                     refusing launch",
                    dir.src.display(),
                    dir.dst.display()
                )));
            }
            let current_target =
                std::fs::read_link(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!("cannot read audited symlink target before launch: {error}"),
                })?;
            if &current_target != link_target {
                return Err(SandboxError::BackendValidation(format!(
                    "audited symlink `{}` target changed since planning (planned `{}`; now \
                     `{}`); refusing launch",
                    dir.src.display(),
                    link_target.display(),
                    current_target.display()
                )));
            }
            let target_metadata =
                std::fs::metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!(
                        "cannot follow audited symlink-to-file target before launch: {error}"
                    ),
                })?;
            if !target_metadata.file_type().is_file() {
                return Err(SandboxError::BackendValidation(format!(
                    "audited symlink `{}` target is no longer a regular file; refusing launch",
                    dir.src.display()
                )));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if target_metadata.dev() != *target_dev || target_metadata.ino() != *target_ino {
                    return Err(SandboxError::BackendValidation(format!(
                        "audited symlink-to-file target of `{}` identity changed since planning \
                         (planned dev={target_dev} ino={target_ino}; now dev={} ino={}); \
                         refusing launch",
                        dir.src.display(),
                        target_metadata.dev(),
                        target_metadata.ino()
                    )));
                }
            }
            if dir.is_gate
                && let Some(secret_name) = crate::profile::gate_credential_name_hit(
                    &dir.src,
                    allow_cargo_exception,
                    host_home.as_deref(),
                )
            {
                return Err(SandboxError::BackendValidation(format!(
                    "gate bind symlink source `{}` (destination `{}`) now matches a credential \
                     entry named `{secret_name}`; refusing launch",
                    dir.src.display(),
                    dir.dst.display()
                )));
            }
            Ok(())
        }
        AuditedSourceKind::DanglingSymlink { link_target } => {
            let link_metadata =
                std::fs::symlink_metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!(
                        "audited dangling symlink source cannot be lstat'd before launch: {error}"
                    ),
                })?;
            if !link_metadata.file_type().is_symlink() {
                return Err(SandboxError::BackendValidation(format!(
                    "audited mount source `{}` (destination `{}`) is no longer a symlink; \
                     refusing launch",
                    dir.src.display(),
                    dir.dst.display()
                )));
            }
            let current_target =
                std::fs::read_link(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!(
                        "cannot read audited dangling symlink target before launch: {error}"
                    ),
                })?;
            if &current_target != link_target {
                return Err(SandboxError::BackendValidation(format!(
                    "audited dangling symlink `{}` target spelling changed since planning \
                     (planned `{}`; now `{}`); refusing launch",
                    dir.src.display(),
                    link_target.display(),
                    current_target.display()
                )));
            }
            match std::fs::metadata(&dir.src) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Ok(metadata) => Err(SandboxError::BackendValidation(format!(
                    "audited dangling symlink `{}` target now exists (file type {:?}); refusing \
                     launch",
                    dir.src.display(),
                    metadata.file_type()
                ))),
                Err(error) => Err(SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!("cannot follow audited dangling symlink target: {error}"),
                }),
            }
        }
        AuditedSourceKind::SpecialNode { category } => {
            let metadata =
                std::fs::symlink_metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!(
                        "audited special-node source cannot be stat'd before launch: {error}"
                    ),
                })?;
            if let Some(suffix) = category.strip_prefix("symlink_to_") {
                if !metadata.file_type().is_symlink() {
                    return Err(SandboxError::BackendValidation(format!(
                        "audited mount source `{}` (destination `{}`) is no longer a symlink; \
                         refusing launch",
                        dir.src.display(),
                        dir.dst.display()
                    )));
                }
                let target =
                    std::fs::metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                        path: dir.src.to_string_lossy().into_owned(),
                        reason: format!(
                            "cannot follow audited special-node symlink target: {error}"
                        ),
                    })?;
                let current = special_node_category(target.file_type());
                if current != suffix {
                    return Err(SandboxError::BackendValidation(format!(
                        "audited special-node symlink `{}` target category changed since planning \
                         (planned `{category}`; now `symlink_to_{current}`); refusing launch",
                        dir.src.display()
                    )));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if target.dev() != dir.dev || target.ino() != dir.ino {
                        return Err(SandboxError::BackendValidation(format!(
                            "audited special-node symlink target of `{}` identity changed since \
                             planning (planned dev={} ino={}; now dev={} ino={}); refusing launch",
                            dir.src.display(),
                            dir.dev,
                            dir.ino,
                            target.dev(),
                            target.ino()
                        )));
                    }
                }
            } else {
                let current = special_node_category(metadata.file_type());
                if current != category.as_str() {
                    return Err(SandboxError::BackendValidation(format!(
                        "audited special node `{}` category changed since planning (planned \
                         `{category}`; now `{current}`); refusing launch",
                        dir.src.display()
                    )));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if metadata.dev() != dir.dev || metadata.ino() != dir.ino {
                        return Err(SandboxError::BackendValidation(format!(
                            "audited special node `{}` identity changed since planning (planned \
                             dev={} ino={}; now dev={} ino={}); refusing launch",
                            dir.src.display(),
                            dir.dev,
                            dir.ino,
                            metadata.dev(),
                            metadata.ino()
                        )));
                    }
                }
            }
            if dir.is_gate
                && let Some(secret_name) = crate::profile::gate_credential_name_hit(
                    &dir.src,
                    allow_cargo_exception,
                    host_home.as_deref(),
                )
            {
                return Err(SandboxError::BackendValidation(format!(
                    "gate bind source `{}` (destination `{}`) now matches a credential entry \
                     named `{secret_name}`; refusing launch",
                    dir.src.display(),
                    dir.dst.display()
                )));
            }
            Ok(())
        }
        AuditedSourceKind::LegacyDirectory => {
            // Codex R6 P2-2: records serialized before R5 carry top-level
            // dev/ino and no `kind`; verify against those fields.
            let metadata =
                std::fs::symlink_metadata(&dir.src).map_err(|error| SandboxError::InvalidPath {
                    path: dir.src.to_string_lossy().into_owned(),
                    reason: format!(
                        "audited legacy directory source cannot be stat'd before launch: {error}"
                    ),
                })?;
            if !metadata.file_type().is_dir() {
                return Err(SandboxError::BackendValidation(format!(
                    "audited mount source `{}` (destination `{}`) is no longer a directory; \
                     refusing launch",
                    dir.src.display(),
                    dir.dst.display()
                )));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if metadata.dev() != dir.dev || metadata.ino() != dir.ino {
                    return Err(SandboxError::BackendValidation(format!(
                        "audited legacy directory `{}` identity changed since planning (recorded \
                         dev={} ino={}; now dev={} ino={}); refusing launch",
                        dir.src.display(),
                        dir.dev,
                        dir.ino,
                        metadata.dev(),
                        metadata.ino()
                    )));
                }
            }
            if dir.is_gate {
                crate::profile::rescan_directory_credentials(
                    &dir.src,
                    &dir.shield_roots,
                    dir.approved_root.as_deref(),
                    allow_cargo_exception,
                    host_home.as_deref(),
                )?;
            }
            if dir.check_sockets {
                verify_known_sockets(&dir.src, &dir.known_sockets, &dir.src, dir.is_gate)?;
            }
            Ok(())
        }
    }
}

/// Re-walk `walk_root` with a fresh dedup set and reject any socket that was
/// not recorded in `known_sockets` at plan time. `etc_subtree` follows the
/// same permission policy as the planning walk.
fn verify_known_sockets(
    walk_root: &Path,
    known_sockets: &[PathBuf],
    identity_root: &Path,
    is_gate: bool,
) -> Result<(), SandboxError> {
    let _ = is_gate;
    let mut visited = ActiveAncestorDirs::new();
    let current_sockets =
        audit_tree_sockets(walk_root, is_etc_subtree(identity_root), &mut visited)?;
    for socket in current_sockets {
        if !known_sockets.iter().any(|known| known == &socket) {
            return Err(SandboxError::BackendValidation(format!(
                "new Unix socket `{}` appeared in audited mount tree `{}` after planning; \
                 refusing launch (re-plan the profile to audit, cover, or pin it)",
                socket.display(),
                identity_root.display()
            )));
        }
    }
    Ok(())
}

/// Repeat the full gate bind-source credential/symlink/source audit on the
/// FINAL mount stream (Codex R4 P1-2; R5 P1-5 narrows the FHS exemption).
///
/// The gate preset constructors audit their own inputs, but callers may
/// mutate `profile.mounts` after construction or build a profile literal;
/// [`BwrapBackend::plan`] therefore runs
/// [`audit_gate_bind_source`](crate::profile::audit_gate_bind_source) for
/// every generic bind of `GateBuild`/`GateScenario`. The ONLY exemption is
/// the narrow canonical same-path read-only FHS shape — `RoBind`/`RoBindTry`
/// with normalized `src == dst` equal to one of the eight
/// [`FHS_AUDIT_ROOTS`] (the host OS root trees covered by the socket pass and
/// the layout state machine). A `RwBind` of an FHS root and any relocated
/// FHS bind (`src != dst`, e.g. a scratch copy mounted at `/etc-copy`) run
/// the full audit and receive an [`AuditedDir`] record.
///
/// The shield list passed to each audit is ORDER-AWARE: only non-root Tmpfs
/// destinations emitted BEFORE that bind can be defeated by the bind's
/// source/destination. A Tmpfs or MaskFile emitted LATER stacks over the
/// earlier bind and is the accepted cover pattern (see
/// [`socket_covered_by_later_mount`] and the sequential
/// [`validate_final_mount_layout`] state machine); rejecting an earlier tree
/// because a later shield covers one of its sub-paths would break the
/// bind-tree-then-cover ordering the socket audit explicitly supports.
fn audit_gate_mount_sources(profile: &SandboxProfile) -> Result<(), SandboxError> {
    if !matches!(
        profile.kind,
        crate::profile::SandboxKind::GateBuild | crate::profile::SandboxKind::GateScenario
    ) {
        return Ok(());
    }
    let host_home = crate::profile::gate_profile_host_home(profile);
    let mut shields: Vec<PathBuf> = Vec::new();
    for mount in &profile.mounts {
        if let MountSpec::Tmpfs { dst, .. } = mount {
            if let Ok(normalized) = normalize_abs_path(dst) {
                shields.push(normalized);
            }
            continue;
        }
        let (MountSpec::RoBind { src, dst }
        | MountSpec::RoBindTry { src, dst }
        | MountSpec::RwBind { src, dst }) = mount
        else {
            continue;
        };
        let src_norm = normalize_abs_path(src)?;
        let dst_norm = normalize_abs_path(dst)?;
        if fhs_canonical_same_path_exempt(mount, &src_norm, &dst_norm) {
            continue;
        }
        // Codex R6 P1-5: the `.cargo/bin` carve-out is available to
        // read-only binds only; a writable RwBind is audited with the strict
        // cargo policy even if its source spelling mentions `.cargo`.
        let allow_cargo_exception = matches!(
            mount,
            MountSpec::RoBind { .. } | MountSpec::RoBindTry { .. }
        );
        // Codex R7 P2-5: `RoBindTry` tolerates a DANGLING symlink source (the
        // bind is try-semantics and launch verification re-checks the pin); a
        // strict `RoBind` dangling symlink still fails closed.
        let is_try = matches!(mount, MountSpec::RoBindTry { .. });
        audit_gate_bind_source_with_mode(
            src,
            dst,
            &shields,
            host_home.as_deref(),
            allow_cargo_exception,
            is_try,
        )?;
    }
    Ok(())
}

/// Whether the socket at `sandbox_socket` (as it would appear through the bind
/// at `bind_idx`) is hidden by a mount emitted LATER in the same stream: a
/// Tmpfs whose normalized destination equals the socket path or one of its
/// ancestor directories, or a MaskFile whose destination is exactly the socket
/// path (the empty file bind stacks over the socket node).
fn socket_covered_by_later_mount(
    profile: &SandboxProfile,
    bind_idx: usize,
    sandbox_socket: &Path,
) -> bool {
    for (idx, mount) in profile.mounts.iter().enumerate() {
        if idx <= bind_idx {
            continue;
        }
        match mount {
            MountSpec::Tmpfs { dst, .. } => {
                if let Ok(shield) = normalize_abs_path(dst)
                    && (sandbox_socket == shield || sandbox_socket.starts_with(&shield))
                {
                    return true;
                }
            }
            MountSpec::MaskFile { dst, .. } => {
                if let Ok(mask_dst) = normalize_abs_path(dst)
                    && mask_dst == sandbox_socket
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Decision from [`ActiveAncestorDirs::enter`] for one walked directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AncestorEnter {
    /// The directory is a new active frame (or a proven distinct bind-mount
    /// alias of an active `(dev, ino)`); its mount id was pushed and the
    /// caller must schedule an [`ActiveAncestorDirs::exit`] on leave.
    Proceed,
    /// The repeated `(dev, ino)` carries a mount id equal to an active frame:
    /// a proven same-mount cycle (submount loop); the branch must be skipped
    /// and NO exit is scheduled (nothing was pushed for this Enter).
    CycleSkip,
}

/// Lazy Linux mount-id slot for one active directory frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MountIdSlot {
    /// Not probed yet; the probe runs only on an identity collision.
    Unresolved,
    /// Resolved verdict (the inner `None` means no mount-id source existed).
    Resolved(Option<u64>),
}

/// One active directory frame: its path (used for lazy Linux mount-id
/// resolution on an identity collision) and the cached mount-id verdict.
#[derive(Debug)]
struct ActiveAncestorFrame {
    path: PathBuf,
    /// Lazy mount-id slot (Audit 141 P0-3).
    mount_id: MountIdSlot,
}

/// DFS active-ancestor tracker shared by the socket walk
/// ([`audit_tree_sockets`]) and the credential-tree walk
/// (`profile::scan_tree_for_secret_entries`); Codex R8 P1-1, Audit 141 P0-3.
///
/// The map is keyed by `(st_dev, st_ino)`; each key holds the stack of
/// currently-active ancestor frames sharing that `(dev, ino)`. Mount ids are
/// resolved lazily: [`Self::enter_path`] records only `(dev, ino, path)` for a
/// fresh identity and invokes [`linux_directory_mount_id`] only when the
/// identity collides with an active ancestor, so ordinary directory trees pay
/// no `statx(MNT_ID)` / `/proc/self/fdinfo` probe per subdirectory while
/// bind-mount loop detection is unchanged. A `None` mount id means the kernel
/// mount identity could not be obtained.
///
/// Adjudication on Enter for a repeated `(dev, ino)`:
/// * current `Some(m)` and an active frame already holds `Some(m)` ->
///   [`AncestorEnter::CycleSkip`] (proven same-mount cycle);
/// * current `Some(m)` and EVERY active frame is a known `Some(prev)` with
///   `prev != m` -> a distinct bind mount of the same `(dev, ino)` (e.g. an
///   ancestor bind aliased onto a descendant): push and [`AncestorEnter::Proceed`];
/// * on Linux, if the current mount id or any active frame is `None`, the
///   topology is ambiguous between a same-mount cycle and a distinct
///   non-recursive ancestor-bind exposure -> fail closed with
///   [`SandboxError::BackendValidation`].
///
/// On non-Linux the identity helper synthesizes `Some(0)`, so `(dev, ino)`
/// cycle breaking is preserved without a Linux mount-id source.
#[derive(Debug, Default)]
pub(crate) struct ActiveAncestorDirs {
    active: BTreeMap<(u64, u64), Vec<ActiveAncestorFrame>>,
}

impl ActiveAncestorDirs {
    /// Create an empty active-ancestor tracker.
    pub(crate) fn new() -> Self {
        Self {
            active: BTreeMap::new(),
        }
    }

    /// Record entering a directory with kernel identity `(mnt_id, dev, ino)`.
    ///
    /// Callers that already hold the mount id (for example the credential
    /// walk in `profile.rs`) keep this eager entry point; socket walkers use
    /// [`Self::enter_path`] to resolve mount ids lazily.
    pub(crate) fn enter(
        &mut self,
        mnt_id: Option<u64>,
        dev: u64,
        ino: u64,
    ) -> Result<AncestorEnter, SandboxError> {
        self.enter_frame(PathBuf::new(), MountIdSlot::Resolved(mnt_id), dev, ino)
    }

    /// Record entering the directory at `path` with identity `(dev, ino)`,
    /// resolving its Linux mount id lazily only on a repeated identity.
    pub(crate) fn enter_path(
        &mut self,
        path: &Path,
        dev: u64,
        ino: u64,
    ) -> Result<AncestorEnter, SandboxError> {
        self.enter_frame(path.to_path_buf(), MountIdSlot::Unresolved, dev, ino)
    }

    fn enter_frame(
        &mut self,
        path: PathBuf,
        resolved_mnt_id: MountIdSlot,
        dev: u64,
        ino: u64,
    ) -> Result<AncestorEnter, SandboxError> {
        let key = (dev, ino);
        let Some(stack) = self.active.get_mut(&key) else {
            // First active directory with this (dev, ino): no mount-id probe.
            self.active.insert(
                key,
                vec![ActiveAncestorFrame {
                    path,
                    mount_id: resolved_mnt_id,
                }],
            );
            return Ok(AncestorEnter::Proceed);
        };
        // Repeated (dev, ino): resolve the current and every active frame's
        // mount id lazily now, caching the active frames' verdicts.
        let mnt_id = match resolved_mnt_id {
            MountIdSlot::Resolved(mnt_id) => mnt_id,
            MountIdSlot::Unresolved => linux_directory_mount_id(&path),
        };
        for frame in stack.iter_mut() {
            if matches!(frame.mount_id, MountIdSlot::Unresolved) {
                frame.mount_id = MountIdSlot::Resolved(linux_directory_mount_id(&frame.path));
            }
        }
        let active_ids: Vec<Option<u64>> = stack
            .iter()
            .map(|frame| match frame.mount_id {
                MountIdSlot::Resolved(mnt_id) => mnt_id,
                MountIdSlot::Unresolved => None,
            })
            .collect();
        if let Some(m) = mnt_id {
            if active_ids.contains(&Some(m)) {
                // A frame with the SAME mount id is already an active
                // ancestor: a proven same-mount cycle.
                return Ok(AncestorEnter::CycleSkip);
            }
            if active_ids
                .iter()
                .all(|active| matches!(active, Some(prev) if *prev != m))
            {
                // Every active frame is a KNOWN, DISTINCT mount id: this is a
                // distinct bind mount sharing (dev, ino), not a cycle.
                stack.push(ActiveAncestorFrame {
                    path,
                    mount_id: MountIdSlot::Resolved(Some(m)),
                });
                return Ok(AncestorEnter::Proceed);
            }
        }
        // Ambiguous repeated (dev, ino): the current mount id is unknown or
        // an active frame's mount id is unknown. On Linux we cannot prove
        // whether this is a same-mount cycle or a distinct ancestor-bind
        // exposure; fail closed (Codex R8 P1-1).
        #[cfg(target_os = "linux")]
        {
            Err(SandboxError::BackendValidation(format!(
                "cannot adjudicate repeated directory identity (st_dev={dev}, st_ino={ino}) \
                 among active ancestors: a Linux mount id is unavailable for the current or an \
                 active directory; refusing to walk a potentially cyclic or ancestor-bind \
                 topology without a proven mount identity"
            )))
        }
        // Non-Linux production identities are always `Some(0)`; a `None` here
        // is unreachable from the real stat path. Terminate conservatively as
        // a cycle skip so the walk cannot loop.
        #[cfg(not(target_os = "linux"))]
        {
            Ok(AncestorEnter::CycleSkip)
        }
    }

    /// Remove the most recent active frame for `(dev, ino)` (DFS leave).
    pub(crate) fn exit(&mut self, dev: u64, ino: u64) {
        let key = (dev, ino);
        if let Some(stack) = self.active.get_mut(&key) {
            stack.pop();
            if stack.is_empty() {
                self.active.remove(&key);
            }
        }
    }
}

/// One event of the explicit-stack socket walk (Codex R6 P1-3; R8 P1-1
/// depth bound and shared active-ancestor tracker).
enum SocketWalkEvent {
    /// Enter a directory at the given depth from the walk root (root = 0):
    /// stat it, adjudicate the active-ancestor identity, and enumerate entries.
    Enter { path: PathBuf, depth: usize },
    /// Leave a directory whose kernel identity was inserted on enter; pop the
    /// matching `(dev, ino)` stack frame so a later NON-ancestor exposure of
    /// the same identity (a sibling submount or a second bind of the same tree)
    /// is walked again under its own path.
    Exit { dev: u64, ino: u64 },
}

/// Recursively walk `root` with an explicit event stack (never following
/// symlink directories) and return the host paths of every Unix domain
/// socket inode.
///
/// `active` is the DFS active-ancestor tracker shared with the credential
/// tree walk: each entered directory is adjudicated by
/// [`ActiveAncestorDirs::enter`] against `(mnt_id, st_dev, st_ino)` and its
/// frame is removed on Exit, so true ancestor cycles (a directory reached
/// again through a submount loop) are broken while distinct non-ancestor
/// paths to the same identity within one bind are ALL visited under every
/// exposed sandbox path (Codex R6 P1-3). The mount id disambiguates bind
/// mounts that share `(dev, ino)` (Codex R7 P1-2, e.g. an ancestor bind of a
/// directory onto its own descendant); when the Linux mount id is unavailable
/// for a repeated `(dev, ino)` the walk fails closed (Codex R8 P1-1).
/// Depth is bounded by [`crate::profile::MAX_AUDIT_TREE_DEPTH`] (256),
/// matching the credential scan.
/// The returned list is sorted and de-duplicated by path.
///
/// Permission-denied handling (Codex R4 P1-3/P2-1):
/// - Inside an `/etc` subtree, a `read_dir` `PermissionDenied` is tolerated
///   ONLY when the dot probe `symlink_metadata(current.join("."))` also
///   returns `PermissionDenied` (the kernel cannot traverse the directory at
///   all, e.g. a root-owned `0o700` directory). If the dot probe succeeds —
///   the directory is searchable (`x`) but not readable (`r`), e.g. a
///   `0o701` agent-plugin directory — the audit FAILS CLOSED: such a
///   directory can hide socket entries from `read_dir` while remaining
///   traversable by the sandbox workload.
/// - Outside `/etc`, every `PermissionDenied` fails closed.
///
/// A missing root or directory is skipped; any other stat/read error fails.
fn audit_tree_sockets(
    root: &Path,
    etc_subtree: bool,
    active: &mut ActiveAncestorDirs,
) -> Result<Vec<PathBuf>, SandboxError> {
    let mut found = Vec::new();
    let mut stack: Vec<SocketWalkEvent> = vec![SocketWalkEvent::Enter {
        path: root.to_path_buf(),
        depth: 0,
    }];
    while let Some(event) = stack.pop() {
        match event {
            SocketWalkEvent::Exit { dev, ino } => {
                active.exit(dev, ino);
            }
            SocketWalkEvent::Enter {
                path: current,
                depth,
            } => {
                if depth > crate::profile::MAX_AUDIT_TREE_DEPTH {
                    return Err(SandboxError::BackendValidation(format!(
                        "socket audit tree `{}` exceeds maximum depth {}; refusing to walk a \
                         potentially cyclic bind-mount topology",
                        current.display(),
                        crate::profile::MAX_AUDIT_TREE_DEPTH
                    )));
                }
                let identity = audit_directory_identity_lazy(&current)?;
                if let Some((dev, ino)) = identity {
                    match active.enter_path(&current, dev, ino)? {
                        AncestorEnter::Proceed => {
                            stack.push(SocketWalkEvent::Exit { dev, ino });
                        }
                        AncestorEnter::CycleSkip => {
                            // Same mount identity is already an active ancestor:
                            // a real cycle (submount loop / directory hard-link
                            // loop); skip this branch. No Exit event is pushed
                            // because this Enter did not insert a frame.
                            continue;
                        }
                    }
                }
                let entries = match std::fs::read_dir(&current) {
                    Ok(entries) => entries,
                    Err(error) => {
                        // `Ok(())` means the directory must be skipped (missing or
                        // un-traversable /etc subtree); any other outcome is fatal.
                        // The pushed Exit event still fires and releases the
                        // active frame.
                        audit_read_dir_error(&current, &error, etc_subtree)?;
                        continue;
                    }
                };
                for entry in entries {
                    audit_socket_entry(entry, &current, depth, &mut found, &mut stack)?;
                }
            }
        }
    }
    found.sort();
    found.dedup();
    Ok(found)
}

/// `statx(STATX_MNT_ID)` support has not been probed yet.
#[cfg(target_os = "linux")]
const STATX_MNT_ID_UNKNOWN: u8 = 0;
/// Cached verdict: `statx(STATX_MNT_ID)` reports `stx_mnt_id`.
#[cfg(target_os = "linux")]
const STATX_MNT_ID_SUPPORTED: u8 = 1;
/// Cached verdict: kernel ignores or rejects `STATX_MNT_ID`; skip the probe.
#[cfg(target_os = "linux")]
const STATX_MNT_ID_UNSUPPORTED: u8 = 2;
#[cfg(target_os = "linux")]
static STATX_MNT_ID_SUPPORT: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(STATX_MNT_ID_UNKNOWN);

/// Probe `statx(STATX_MNT_ID)` for `path`, caching kernel support so a kernel
/// without `STATX_MNT_ID` (Linux 5.4) only attempts it once process-wide.
#[cfg(target_os = "linux")]
fn statx_directory_mount_id(path: &Path) -> Option<u64> {
    use std::sync::atomic::Ordering;
    if STATX_MNT_ID_SUPPORT.load(Ordering::Relaxed) == STATX_MNT_ID_UNSUPPORTED {
        return None;
    }
    match rustix::fs::statx(
        rustix::fs::CWD,
        path,
        rustix::fs::AtFlags::SYMLINK_NOFOLLOW,
        rustix::fs::StatxFlags::BASIC_STATS | rustix::fs::StatxFlags::MNT_ID,
    ) {
        Ok(stx) => {
            if stx.stx_mask & rustix::fs::StatxFlags::MNT_ID.bits() != 0 {
                STATX_MNT_ID_SUPPORT.store(STATX_MNT_ID_SUPPORTED, Ordering::Relaxed);
                Some(stx.stx_mnt_id)
            } else {
                // The kernel accepted statx but ignored the unknown MNT_ID
                // request (for example 5.4): stop probing per directory.
                STATX_MNT_ID_SUPPORT.store(STATX_MNT_ID_UNSUPPORTED, Ordering::Relaxed);
                None
            }
        }
        Err(rustix::io::Errno::NOSYS | rustix::io::Errno::INVAL) => {
            STATX_MNT_ID_SUPPORT.store(STATX_MNT_ID_UNSUPPORTED, Ordering::Relaxed);
            None
        }
        Err(_) => None,
    }
}

/// Read the Linux mount ID of the mount that backs `path` (Codex R7 P1-2;
/// R8 P1-1 makes absence explicit; Audit 141 P0-3 caches `STATX_MNT_ID`
/// support so Linux 5.4 does not pay a failing `statx` probe per directory).
///
/// The preferred path is `statx(STATX_MNT_ID)` (kernel >= 5.8); when the
/// kernel/`statx` mask does not report the mount id (for example kernel
/// 5.4.143 on the gate host, where `STATX_MNT_ID` is unknown), fall back to an
/// `O_PATH|O_NOFOLLOW` open and parse `mnt_id:` from `/proc/self/fdinfo/<fd>`.
/// The fallback uses only safe rustix wrappers (the crate forbids `unsafe`).
/// Returns `Some(id)` when EITHER source yields a mount id; returns `None`
/// when neither does. Callers (`ActiveAncestorDirs`) resolve this lazily only
/// on a repeated `(dev, ino)` and fail closed when the mount identity is
/// unknown rather than collapsing distinct bind mounts onto a synthetic `0`.
#[cfg(target_os = "linux")]
pub(crate) fn linux_directory_mount_id(path: &Path) -> Option<u64> {
    if let Some(mount_id) = statx_directory_mount_id(path) {
        return Some(mount_id);
    }
    if let Ok(fd) = rustix::fs::open(
        path,
        rustix::fs::OFlags::PATH | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    ) {
        use std::os::fd::AsRawFd;
        let raw_fd = fd.as_raw_fd();
        if let Ok(fdinfo) = std::fs::read_to_string(format!("/proc/self/fdinfo/{raw_fd}")) {
            for line in fdinfo.lines() {
                if let Some(value) = line.strip_prefix("mnt_id:")
                    && let Ok(mount_id) = value.trim().parse::<u64>()
                {
                    return Some(mount_id);
                }
            }
        }
    }
    None
}

/// Non-Linux platforms have no Linux mount-id source; synthesize `Some(0)`
/// so the shared tracker still breaks cycles on `(dev, ino)` without requiring
/// a Linux mount id (Codex R8 P1-1).
#[cfg(not(target_os = "linux"))]
pub(crate) fn linux_directory_mount_id(_path: &Path) -> Option<u64> {
    Some(0)
}

/// Stat a walked directory and return its `(st_dev, st_ino)` identity
/// WITHOUT resolving the Linux mount id (Audit 141 P0-3).
///
/// [`ActiveAncestorDirs::enter_path`] resolves the mount id lazily only when
/// this identity collides with an active ancestor, so ordinary directory
/// trees avoid the per-subdirectory `statx(MNT_ID)` / `/proc/self/fdinfo`
/// probe entirely. Returns `None` when the path is missing, is not a
/// directory, or the platform has no kernel identity tracking (non-Unix).
pub(crate) fn audit_directory_identity_lazy(
    current: &Path,
) -> Result<Option<(u64, u64)>, SandboxError> {
    match std::fs::symlink_metadata(current) {
        Ok(metadata) => {
            if !metadata.file_type().is_dir() {
                return Ok(None);
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                Ok(Some((metadata.dev(), metadata.ino())))
            }
            #[cfg(not(unix))]
            {
                let _ = metadata;
                Ok(None)
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(SandboxError::InvalidPath {
            path: current.to_string_lossy().into_owned(),
            reason: format!("cannot stat audited directory for sockets: {error}"),
        }),
    }
}

/// Stat a walked directory and return its kernel identity triple
/// `(mnt_id, st_dev, st_ino)` (Codex R7 P1-2; R8 P1-1 `mnt_id` is
/// `Option<u64>`).
///
/// The mount id distinguishes bind mounts that share the same `(dev, ino)`
/// (an ancestor bind of a directory onto its own descendant, or a sibling
/// bind of one tree). `mnt_id` is `None` on Linux when neither `statx` nor
/// `/proc/self/fdinfo` yields one; the shared active-ancestor tracker then
/// fails closed if that identity repeats among active ancestors. Returns
/// `None` for the whole identity when the path is missing, is not a directory,
/// or the platform has no kernel identity tracking (non-Unix); the caller then
/// walks the directory without active-cycle tracking.
///
/// This eager form is kept for the credential walk in `profile.rs`;
/// callers that can defer the mount-id probe should pair
/// [`audit_directory_identity_lazy`] with
/// [`ActiveAncestorDirs::enter_path`].
pub(crate) fn audit_directory_identity(
    current: &Path,
) -> Result<Option<(Option<u64>, u64, u64)>, SandboxError> {
    match audit_directory_identity_lazy(current)? {
        Some((dev, ino)) => Ok(Some((linux_directory_mount_id(current), dev, ino))),
        None => Ok(None),
    }
}

/// Adjudicate a `read_dir` failure for the socket walk.
///
/// Returns `Ok(())` when the directory should be skipped (missing, or an
/// `/etc` subtree entry that is neither readable nor searchable); returns
/// `Err` for every fail-closed condition, including the searchable-but-
/// unreadable `/etc` probe mismatch.
fn audit_read_dir_error(
    current: &Path,
    error: &std::io::Error,
    etc_subtree: bool,
) -> Result<(), SandboxError> {
    if error.kind() == std::io::ErrorKind::NotFound {
        return Ok(());
    }
    if error.kind() != std::io::ErrorKind::PermissionDenied {
        return Err(SandboxError::InvalidPath {
            path: current.to_string_lossy().into_owned(),
            reason: format!("cannot audit mounted tree for Unix sockets: {error}"),
        });
    }
    if etc_subtree {
        match std::fs::symlink_metadata(current.join(".")) {
            Err(probe) if probe.kind() == std::io::ErrorKind::PermissionDenied => {
                // No search permission either: the directory can neither be
                // enumerated nor traversed; tolerate the defensive /etc audit.
                return Ok(());
            }
            Ok(_) => {
                return Err(SandboxError::BackendValidation(format!(
                    "directory `{}` is unreadable but searchable (read_dir denied, \
                     dot-stat succeeded) inside the audited /etc tree; a searchable \
                     non-readable directory can hide Unix sockets and must be made \
                     readable or explicitly shielded before planning",
                    current.display()
                )));
            }
            Err(probe) => {
                return Err(SandboxError::InvalidPath {
                    path: current.to_string_lossy().into_owned(),
                    reason: format!(
                        "permission-denied read_dir followed by an unexpected dot-probe \
                         error: {probe}"
                    ),
                });
            }
        }
    }
    Err(SandboxError::BackendValidation(format!(
        "cannot read directory `{}` while auditing a mounted tree for Unix sockets: \
         permission denied; make the tree readable or bind a narrower sub-path",
        current.display()
    )))
}

/// Classify one directory entry: record socket inodes (including best-effort
/// symlinks-to-sockets) and push real subdirectories onto the walk event
/// stack at `parent_depth + 1`.
fn audit_socket_entry(
    entry: std::io::Result<std::fs::DirEntry>,
    current: &Path,
    parent_depth: usize,
    found: &mut Vec<PathBuf>,
    stack: &mut Vec<SocketWalkEvent>,
) -> Result<(), SandboxError> {
    let entry = entry.map_err(|error| SandboxError::InvalidPath {
        path: current.to_string_lossy().into_owned(),
        reason: format!("cannot read a directory entry while auditing sockets: {error}"),
    })?;
    let path = entry.path();
    let file_type = entry
        .file_type()
        .map_err(|error| SandboxError::InvalidPath {
            path: path.to_string_lossy().into_owned(),
            reason: format!("cannot stat a directory entry while auditing sockets: {error}"),
        })?;
    if file_type_is_socket(file_type) {
        found.push(path);
        return Ok(());
    }
    if file_type.is_symlink() {
        // Best-effort detection of a symlink to a socket; never descend.
        if let Ok(metadata) = std::fs::metadata(&path)
            && file_type_is_socket(metadata.file_type())
        {
            found.push(path);
        }
        return Ok(());
    }
    if file_type.is_dir() {
        stack.push(SocketWalkEvent::Enter {
            path,
            depth: parent_depth + 1,
        });
    }
    Ok(())
}

/// Whether a filesystem type is a Unix domain socket (false on non-Unix).
#[cfg(unix)]
fn file_type_is_socket(file_type: std::fs::FileType) -> bool {
    file_type.is_socket()
}

/// Whether a filesystem type is a Unix domain socket (false on non-Unix).
#[cfg(not(unix))]
fn file_type_is_socket(_file_type: std::fs::FileType) -> bool {
    false
}

/// Append the isolation flags this planner actually enforces, as native args.
fn append_isolation_args(profile: &SandboxProfile, args: &mut Vec<OsString>) {
    if profile.isolation.die_with_parent {
        args.push(OsString::from("--die-with-parent"));
    }
    if profile.isolation.unshare_pid {
        args.push(OsString::from("--unshare-pid"));
    }
    if profile.isolation.new_session {
        // `bwrap --new-session` calls setsid(2) and detaches the sandbox from
        // the controlling terminal, blocking the legacy TIOCSTI terminal
        // injection ioctl. Gate presets enable it; the interactive Herdr
        // engine view opts out to preserve foreground process-group parity.
        args.push(OsString::from("--new-session"));
    }
    match profile.isolation.network {
        NetworkPolicy::LoopbackOnly | NetworkPolicy::HostLoopbackRelayOnly => {
            args.push(OsString::from("--unshare-net"));
        }
        NetworkPolicy::Inherited => {}
    }
    if let crate::isolation::UserNamespacePolicy::UnprivilegedMap {
        inside_uid,
        inside_gid,
    } = profile.isolation.userns
    {
        args.extend([
            OsString::from("--unshare-user"),
            OsString::from("--uid"),
            OsString::from(inside_uid.to_string()),
            OsString::from("--gid"),
            OsString::from(inside_gid.to_string()),
        ]);
    }
    // SG-1: host SysV IPC, UTS hostname/domain, and cgroup namespaces are
    // isolated for every non-Engine (Gate/Tool/DeployBuild) workload. The
    // interactive Engine view keeps sharing the host IPC/UTS/cgroup context
    // for its native spawn-host launch parity.
    let is_engine = matches!(profile.kind, crate::profile::SandboxKind::Engine { .. });
    if !is_engine {
        args.extend([
            OsString::from("--unshare-ipc"),
            OsString::from("--unshare-uts"),
            OsString::from("--unshare-cgroup-try"),
        ]);
    }
}

/// Build the pure `systemd-run --user --scope` prefix for a compiled cgroup
/// plan (Codex R5 P1-6).
///
/// When `expand_environment` is `true` the prefix includes
/// `--expand-environment=no` immediately after `--scope`. That flag exists
/// only on systemd >= 254; older hosts (for example the n252 verification
/// host with systemd 241) reject the unknown option and every scoped launch
/// would fail. The caller decides the boolean via
/// [`probe_systemd_major_version`] and the
/// [`SYSTEMD_MIN_EXPAND_ENVIRONMENT`] gate.
///
/// The returned vector ends with the literal `--` separator; the caller
/// appends the `bwrap` program and its argv.
fn systemd_scope_prefix(
    cg: &crate::limits::CgroupV2Plan,
    expand_environment: bool,
) -> Vec<OsString> {
    let mut prefix = vec![OsString::from("--user"), OsString::from("--scope")];
    if expand_environment {
        prefix.push(OsString::from("--expand-environment=no"));
    }
    prefix.push(OsString::from("--unit"));
    prefix.push(OsString::from(cg.scope_name.clone()));
    if let Some(slice) = &cg.slice {
        prefix.push(OsString::from(format!("--slice={slice}")));
    }
    for (k, v) in &cg.properties {
        // Always use the long `--property=KEY=VAL` form; the short `-p=`
        // spelling is accepted by systemd-run but is inconsistent and
        // was the source of a contract assertion mismatch.
        prefix.push(OsString::from(format!("--property={k}={v}")));
    }
    prefix.push(OsString::from("--"));
    prefix
}

/// Identity key for a probed launcher path (Codex R6 P2-1; R8 P2-1 adds the
/// validated environment map).
///
/// The probe cache must invalidate when the program at a path is replaced
/// (same path, new inode/mtime), so entries are keyed by the path plus its
/// `(dev, ino, mtime_nanos)` identity rather than the path spelling alone.
/// Codex R8 P2-1 additionally keys by the exact `plan_env` handed to the
/// probe: a wrapper script at a stable path may resolve a helper through
/// `PATH`, so the same program identity probed with `PATH=/empty` and with
/// `PATH=<helper-dir>` must be two distinct cache entries and re-probe.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ProbeCacheKey {
    /// Program path the probe ran against.
    path: PathBuf,
    /// `st_dev` of the program inode (zero when the path cannot be stat'd).
    dev: u64,
    /// `st_ino` of the program inode (zero when unstat-able).
    ino: u64,
    /// Modification time in nanoseconds since the Unix epoch.
    mtime_nanos: u128,
    /// Exact validated environment map used for the probe (R8 P2-1).
    env: BTreeMap<String, OsString>,
}

impl ProbeCacheKey {
    /// Build the identity key for an existing regular program using FOLLOWING
    /// metadata (Codex R7 P2-2), together with the probe environment (R8
    /// P2-1).
    ///
    /// Returns `None` when the path cannot be stat'd or is not a regular
    /// file. Callers must never synthesize a zero-identity `(0, 0, 0)` key
    /// for a bare/unresolvable launcher: the old `for_path` did that for a
    /// relative word such as `"systemd-run"` (whose `symlink_metadata` is
    /// resolved against the test/process CWD and usually fails), after which
    /// the probe spawned the bare word through the AMBIENT `PATH` and cached
    /// a key that no real resolved program could share.
    fn try_for_path(path: &Path, plan_env: &BTreeMap<String, OsString>) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let env = plan_env.clone();
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Some(Self {
                path: path.to_path_buf(),
                dev: meta.dev(),
                ino: meta.ino(),
                mtime_nanos: u128::try_from(meta.mtime().max(0)).unwrap_or(0) * 1_000_000_000
                    + u128::try_from(meta.mtime_nsec().max(0)).unwrap_or(0),
                env,
            })
        }
        #[cfg(not(unix))]
        {
            let mtime_nanos = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            Some(Self {
                path: path.to_path_buf(),
                dev: 0,
                ino: 0,
                mtime_nanos,
                env,
            })
        }
    }
}

/// Minimum systemd major version supporting the `CPUQuotaPeriodSec=` scope
/// property (Codex R11 F6 version gate).
const SYSTEMD_MIN_CPU_QUOTA_PERIOD_SEC: u32 = 242;
/// Minimum systemd major version supporting the `RuntimeMaxSec=` scope
/// property (Codex R11 F6 version gate).
const SYSTEMD_MIN_SCOPE_RUNTIME_MAX_SEC: u32 = 244;
/// Minimum systemd major version supporting the `--expand-environment=no`
/// `systemd-run` flag (Codex R5 P1-6).
const SYSTEMD_MIN_EXPAND_ENVIRONMENT: u32 = 254;

/// Cache of `systemd-run` major-version probes keyed by the program's kernel
/// identity and the exact probe environment. Each distinct
/// `(program inode, env)` is probed at most once per process; a failed or
/// unparseable probe is cached as `None` so a missing/broken launcher does not
/// add a subprocess to every plan. Codex R11 F6 replaces the old boolean
/// expand-flag cache with the parsed major version so ALL version gates
/// (CPUQuotaPeriodSec, RuntimeMaxSec, expand-environment) share one probe.
static SYSTEMD_VERSION_PROBE_CACHE: OnceLock<Mutex<BTreeMap<ProbeCacheKey, Option<u32>>>> =
    OnceLock::new();

/// Probe the major version of `program`'s `systemd-run` and return it.
///
/// Runs `<program> --version` with a CLEARED process environment populated
/// only from the validated `plan_env` map (Codex R7 P2-2: the probe must use
/// the same allowlisted environment the launcher will receive, so a stub
/// discovered through a plan-provided `PATH` is exercised deterministically
/// and the ambient process environment never influences the result).
/// Parses the major version from the first line's second whitespace token
/// (`systemd 255.4-1` → `255`; `systemd 241 (241)` → `241`; the major is the
/// digits before the first `.`). A completed probe with a nonzero exit or
/// unparseable output yields `None`; a transient spawn failure also yields
/// `None` to the caller but is not cached (Codex R12 P1-3).
/// Authoritative results are cached per program identity + env for the
/// lifetime of the process.
///
/// The uncached probe retries transient spawn errors (`ETXTBSY`/`EAGAIN`,
/// classified via typed `rustix` errno constants) up to 8 attempts with a
/// `1ms * attempt` backoff (Codex R11 F6): the n252 verification host exhibits
/// a write+immediate-exec burst race that can make the first `execve` of a
/// freshly written stub fail with `Text file busy`. The retry happens strictly
/// before the result is classified; nonzero exits and parse failures are never
/// retried and are cached as authoritative `None`.
///
/// A program word that cannot be stat'd as a regular file via
/// [`ProbeCacheKey::try_for_path`] yields `None` immediately WITHOUT spawning
/// and WITHOUT inserting a cache entry: a bare unresolved word must never be
/// probed through the ambient `PATH` under a zero identity key.
/// Outcome of an uncached `systemd-run --version` probe (Codex R12 P1-3).
///
/// A completed child process — regardless of exit status or output parse — is
/// authoritative and may be cached (including `None` for a broken or
/// unparseable launcher). A spawn failure that survives the bounded
/// transient-error retry (for example `ETXTBSY` while a stub is held open for
/// writing) is [`SystemdProbeOutcome::Transient`] and MUST NOT be inserted into
/// the probe cache: the same program can become probeable moments later with
/// an unchanged cache key, so caching the failure would pin a false `None` for
/// the whole process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SystemdProbeOutcome {
    Authoritative(Option<u32>),
    Transient,
}

/// Classify a `Command::output` spawn error as a transient busy/resource
/// condition worth retrying (Codex R12 P2 portability). Uses the typed
/// `rustix` errno constants so the codes resolve correctly on Linux
/// (`ETXTBSY` 26 / `EAGAIN` 11) and Darwin (`ETXTBSY` 26 / `EAGAIN` 35)
/// instead of hardcoded numeric matches. `WouldBlock` is transient on every
/// platform; the raw-errno arm is Unix-only.
fn is_transient_spawn_error(error: &std::io::Error) -> bool {
    if error.kind() == std::io::ErrorKind::WouldBlock {
        return true;
    }
    #[cfg(unix)]
    {
        matches!(
            error.raw_os_error(),
            Some(code)
                if code == rustix::io::Errno::TXTBSY.raw_os_error()
                    || code == rustix::io::Errno::AGAIN.raw_os_error()
        )
    }
    #[cfg(not(unix))]
    {
        false
    }
}

pub(crate) fn probe_systemd_major_version(
    program: &Path,
    plan_env: &BTreeMap<String, OsString>,
) -> Option<u32> {
    let key = ProbeCacheKey::try_for_path(program, plan_env)?;
    let cache = SYSTEMD_VERSION_PROBE_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(known) = cache.lock()
        && let Some(major) = known.get(&key)
    {
        return *major;
    }
    match probe_systemd_major_version_uncached(program, plan_env) {
        SystemdProbeOutcome::Authoritative(major) => {
            if let Ok(mut known) = cache.lock() {
                known.insert(key, major);
            }
            major
        }
        SystemdProbeOutcome::Transient => {
            // A transient spawn failure is deliberately not cached; the next
            // plan invocation re-probes the same identity key.
            None
        }
    }
}

/// Parse the systemd major version from `systemd-run --version` output.
///
/// The first line normally starts with `systemd` followed by the version
/// token (`255.4-1`, `241`, `255~rc1`); the major is the leading decimal
/// run before the first `.` or non-digit. Returns `None` when the line shape
/// is unexpected or the major is not a valid `u32`.
fn parse_systemd_major_version(stdout: &[u8]) -> Option<u32> {
    let text = String::from_utf8_lossy(stdout);
    let first_line = text.lines().next().unwrap_or("");
    let mut tokens = first_line.split_whitespace();
    let _program_name = tokens.next();
    let version_token = tokens.next()?;
    let major_str: String = version_token
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    if major_str.is_empty() {
        return None;
    }
    major_str.parse::<u32>().ok()
}

/// Parse the authenticated sentinel stderr line emitted by the trusted
/// fd-guard trampoline when `exec` of the target program fails, returning the
/// POSIX errno only when the per-launch token matches and errno > 0
/// (Audit 116 P1-7).
fn parse_trampoline_exec_errno(stderr: &[u8], token: &str) -> Option<i32> {
    let prefix = format!("SPAWN_TRAMPOLINE_EXEC_ERR={token}:");
    let text = String::from_utf8_lossy(stderr);
    text.lines().rev().find_map(|line| {
        let value = line.trim_end_matches(['\n', '\r']).strip_prefix(&prefix)?;
        let errno = value.trim().parse::<i32>().ok()?;
        (errno > 0).then_some(errno)
    })
}

/// Whether stderr carries the authenticated `FD_ERR` sentinel for `token`.
fn has_trampoline_fd_err(stderr: &[u8], token: &str) -> bool {
    let needle = format!("SPAWN_TRAMPOLINE_FD_ERR={token}:no_fd_source");
    let text = String::from_utf8_lossy(stderr);
    text.lines()
        .any(|line| line.trim_end_matches(['\n', '\r']) == needle)
}

/// Uncached version probe with the bounded transient-spawn retry.
///
/// A completed child yields [`SystemdProbeOutcome::Authoritative`] with the
/// parsed major (or `None` for a nonzero exit / unparseable output); a spawn
/// error that is not retryable or persists through all attempts yields
/// [`SystemdProbeOutcome::Transient`].
fn probe_systemd_major_version_uncached(
    program: &Path,
    plan_env: &BTreeMap<String, OsString>,
) -> SystemdProbeOutcome {
    const MAX_ATTEMPTS: u32 = 8;
    let mut attempt = 0u32;
    loop {
        // Audit 86 P2-5: route the probe through the same trusted fd-guard
        // trampoline as launches so inherited non-stdio FDs > 2 are not leaked
        // to the spawned launcher. A trampoline exec failure reports errno via
        // a sentinel stderr line so spawn-error semantics (missing/ETXTBSY)
        // remain distinguishable from an authoritative nonzero probe exit.
        let spawn_result = match crate::backend::build_fd_guarded_command(
            program,
            &[OsString::from("--version")],
            plan_env,
        ) {
            Ok(guarded) => {
                let trampoline_token = guarded.trampoline_token().map(str::to_owned);
                let mut command = guarded.into_command();
                let output = command.output();
                match output {
                    Ok(output) => {
                        let sentinel = trampoline_token.as_deref().and_then(|token| {
                            match output.status.code() {
                                Some(127) => parse_trampoline_exec_errno(&output.stderr, token)
                                    .map(|errno| Err(std::io::Error::from_raw_os_error(errno))),
                                Some(126) if has_trampoline_fd_err(&output.stderr, token) => {
                                    Some(Err(std::io::Error::other(
                                        "fd-guard trampoline failed to prepare descriptor state",
                                    )))
                                }
                                _ => None,
                            }
                        });
                        sentinel.unwrap_or(Ok(output))
                    }
                    Err(err) => Err(err),
                }
            }
            Err(err) => Err(std::io::Error::other(err.to_string())),
        };
        match spawn_result {
            Ok(output) => {
                // A completed process (any exit status) is authoritative: do
                // not retry nonzero exits or unparseable output.
                let major = if output.status.success() {
                    parse_systemd_major_version(&output.stdout)
                } else {
                    None
                };
                return SystemdProbeOutcome::Authoritative(major);
            }
            Err(error) => {
                let retryable = is_transient_spawn_error(&error);
                attempt += 1;
                if retryable && attempt < MAX_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(u64::from(attempt)));
                    continue;
                }
                return SystemdProbeOutcome::Transient;
            }
        }
    }
}

/// Resolve a bare program word by walking a byte-split `PATH`-style directory
/// list, returning the canonicalized first regular executable file.
#[cfg(unix)]
fn resolve_bare_name_in_byte_dirs<'a>(
    program: &Path,
    mut dirs: impl Iterator<Item = &'a [u8]>,
) -> Option<PathBuf> {
    dirs.find_map(|dir_bytes| {
        if dir_bytes.is_empty() {
            // An empty PATH component is skipped (it must never mean CWD for
            // the validated planner env).
            return None;
        }
        let dir = Path::new(OsStr::from_bytes(dir_bytes));
        let candidate = dir.join(program);
        if let Ok(metadata) = std::fs::metadata(&candidate)
            && metadata.is_file()
            && metadata.mode() & 0o111 != 0
        {
            return Some(std::fs::canonicalize(&candidate).unwrap_or(candidate));
        }
        None
    })
}

/// Hardcoded fallback default `PATH` for a bare launcher when the validated
/// plan env omits `PATH` entirely (Codex R8 P1-2). It mirrors the historical
/// libc `_PATH_DEFPATH` and is a compile-time constant: production code never
/// reads the process environment (the env-boundary guard ratchets
/// `std::env`).
#[allow(dead_code)] // named by the cross-platform wrapper; consumed by the Unix resolver
const BARE_PROGRAM_DEFPATH_DIRS: [&[u8]; 2] = [b"/bin", b"/usr/bin"];

/// Resolve a configured launcher name against the validated outer
/// environment's `PATH` (Codex R6 P2-1; R8 P1-2 defpath fallback).
///
/// This is the production entry point: an omitted `PATH` falls back to the
/// hardcoded [`BARE_PROGRAM_DEFPATH_DIRS`] (`/bin`, `/usr/bin`). The
/// injectable variant [`resolve_program_in_env_path_with_defpath`] shares the
/// exact same semantics with a test-supplied defpath list (Codex R9 F4).
pub(crate) fn resolve_program_in_env_path(
    program: &Path,
    plan_env: &BTreeMap<String, OsString>,
) -> Option<PathBuf> {
    resolve_program_in_env_path_with_defpath(program, plan_env, &BARE_PROGRAM_DEFPATH_DIRS)
}

/// Resolve a bare program word with an injectable hardcoded fallback directory
/// list (Codex R9 F4).
///
/// The planner never reads the process environment (the env-boundary guard
/// forbids production `std::env` lookups); the only `PATH` consulted is the
/// allowlisted [`BwrapBackend::systemd_user_env`] map that is handed to the
/// top-level launcher via [`ExecutionPlan::env`].
///
/// - A program word containing a path component separator is used as-is and
///   canonicalized when it exists. If canonicalization fails, an ABSOLUTE
///   word keeps its raw path (the spawn attempt then fails with ENOENT); a
///   RELATIVE multi-component spelling (`./systemd-run`, `bin/systemd-run`,
///   `../systemd-run`) resolves to `None` (Codex R10 F3): relative launchers
///   must never be handed to the cleared-env trampoline/`Command` under
///   ambient cwd semantics, and the backend launch guard rejects them even
///   when a plan `PATH` is present.
/// - A bare name with an explicit `PATH` entry in `plan_env` (including an
///   empty string) is looked up LEFT-TO-RIGHT in that value ALONE: the
///   validated env is authoritative and `PATH=""` / `PATH="/empty"` must not
///   fall back to `defpath_dirs`.
/// - A bare name with NO `PATH` key in `plan_env` is searched in
///   `defpath_dirs` left-to-right (production passes
///   [`BARE_PROGRAM_DEFPATH_DIRS`]); the first entry that is a regular file
///   with any execute bit set wins and is canonicalized so the
///   [`std::process::Command`] and the version probe hit the exact same inode.
///
/// Returns `None` when no usable executable is found; the caller then keeps
/// the configured program word (preserving the R5/R7 fallback behavior and
/// letting the launch guard reject an unresolved scoped bare launcher).
#[cfg(unix)]
pub(crate) fn resolve_program_in_env_path_with_defpath(
    program: &Path,
    plan_env: &BTreeMap<String, OsString>,
    defpath_dirs: &[&[u8]],
) -> Option<PathBuf> {
    if program.components().count() > 1 {
        // Codex R10 F3: a missing relative multi-component launcher
        // (`./systemd-run`, `bin/systemd-run`, `../systemd-run`) is
        // unresolved (`None`), not echoed as a relative path that a
        // cleared-env spawn would interpret against the ambient cwd. A
        // missing ABSOLUTE word is still returned verbatim so the spawn
        // failure surfaces as ENOENT at launch.
        return match std::fs::canonicalize(program) {
            Ok(canonical) => Some(canonical),
            Err(_) if program.is_absolute() => Some(program.to_path_buf()),
            Err(_) => None,
        };
    }
    match plan_env.get("PATH") {
        Some(path_value) => resolve_bare_name_in_byte_dirs(
            program,
            path_value.as_encoded_bytes().split(|&byte| byte == b':'),
        ),
        None => resolve_bare_name_in_byte_dirs(program, defpath_dirs.iter().copied()),
    }
}

/// Non-Unix counterpart of [`resolve_program_in_env_path_with_defpath`]: the
/// byte-dir walker and the byte defpath grammar are Unix-only, so on other
/// platforms an explicit `PATH` is the only search list and the injected
/// defpath is ignored (production targets Linux).
#[cfg(not(unix))]
pub(crate) fn resolve_program_in_env_path_with_defpath(
    program: &Path,
    plan_env: &BTreeMap<String, OsString>,
    _defpath_dirs: &[&[u8]],
) -> Option<PathBuf> {
    if program.components().count() > 1 {
        // Codex R10 F3: same absolute-vs-relative fail-closed distinction as
        // the Unix resolver.
        return match std::fs::canonicalize(program) {
            Ok(canonical) => Some(canonical),
            Err(_) if program.is_absolute() => Some(program.to_path_buf()),
            Err(_) => None,
        };
    }
    let path_value = plan_env.get("PATH")?;
    for dir in path_value.to_string_lossy().split(':') {
        if dir.is_empty() {
            continue;
        }
        let candidate = PathBuf::from(dir).join(program);
        if std::fs::metadata(&candidate).is_ok_and(|meta| meta.is_file()) {
            return Some(std::fs::canonicalize(&candidate).unwrap_or(candidate));
        }
    }
    None
}

/// Shift every recorded pin `argv_index` by the systemd prefix offset
/// (`prefix.len() + 1`: the prefix words plus the appended bwrap program
/// word), saturating at `usize::MAX`.
fn shift_pinned_indices(pinned_mounts: &mut [PinnedMount], pin_offset: usize) {
    for pin in pinned_mounts.iter_mut() {
        if let Some(index) = pin.argv_index.as_mut() {
            *index = index.saturating_add(pin_offset);
        }
    }
}

/// Fail-closed version gate for one cgroup property (Codex R11 F6).
///
/// `required` is the minimum systemd major that understands the property;
/// `major` is the probed major (`None` when the launcher could not be
/// resolved/probed). A missing or too-old version returns
/// [`SandboxError::UnsupportedOnHost`] naming both the requirement and the
/// detected version.
fn ensure_systemd_property_version(
    property: &str,
    required: u32,
    major: Option<u32>,
) -> Result<(), SandboxError> {
    if major.is_some_and(|detected| detected >= required) {
        return Ok(());
    }
    let detected = match major {
        Some(detected) => format!("systemd {detected}"),
        None => "an unprobed or unparseable systemd version".to_string(),
    };
    Err(SandboxError::UnsupportedOnHost(format!(
        "cgroup property `{property}` requires systemd >= {required}, but the resolved \
         systemd-run reports {detected}; refusing to emit a scope property the host \
         systemd would reject"
    )))
}

/// Wrap a native bwrap argv stream in `systemd-run --user --scope` when a
/// cgroup plan is active.
///
/// The resolved host `systemd-run` is probed once for its major version
/// (Codex R11 F6) and that single value drives three gates:
///
/// * `CPUQuotaPeriodSec=` requires systemd >= 242;
/// * `RuntimeMaxSec=` requires systemd >= 244;
/// * `--expand-environment=no` is emitted only on systemd >= 254 (Codex R5
///   P1-6); on older systemd the flag is omitted so scoped launches keep
///   working.
///
/// A gated property on a host whose version is too old or unprobed fails the
/// whole plan with [`SandboxError::UnsupportedOnHost`] rather than emitting
/// options the host `systemd-run` would reject at launch. The configured
/// launcher name is resolved through the validated outer `PATH` first
/// (Codex R6 P2-1); the returned program is the resolved absolute path so
/// the launch `Command` and the capability probe share one inode. When the
/// word cannot be resolved to an existing regular file through `plan_env`,
/// the raw configured word is returned with `major = None` and NO ambient
/// `PATH` probe (Codex R7 P2-2); the same property gates still apply
/// fail-closed.
///
/// Pin `argv_index` values recorded against the inner bwrap vector are
/// shifted by `prefix.len() + 1` (the prefix words plus the bwrap program
/// word) so [`crate::backend::ExecutionPlan::prepare_launch`] splices the
/// exact mask slot in the wrapped argv (Codex R6 P1-1).
fn wrap_with_systemd(
    backend: &BwrapBackend,
    cgroup: Option<&crate::limits::CgroupV2Plan>,
    plan_env: &BTreeMap<String, OsString>,
    bwrap_args: Vec<OsString>,
    pinned_mounts: &mut [PinnedMount],
) -> Result<(PathBuf, Vec<OsString>), SandboxError> {
    let Some(cg) = cgroup else {
        return Ok((backend.bwrap_program.clone(), bwrap_args));
    };

    // Resolve the launcher and probe its major version. An unresolved word
    // keeps the raw configured spelling and a `None` version (never an
    // ambient-PATH probe under a zero identity).
    let (program, major) = match resolve_program_in_env_path(&backend.systemd_run_program, plan_env)
    {
        Some(resolved_program) => {
            let major = probe_systemd_major_version(&resolved_program, plan_env);
            (resolved_program, major)
        }
        None => (backend.systemd_run_program.clone(), None),
    };

    // Codex R11 F6: version-gated scope properties fail closed BEFORE the
    // prefix is built.
    for (key, _value) in &cg.properties {
        if key == "CPUQuotaPeriodSec" {
            ensure_systemd_property_version(key, SYSTEMD_MIN_CPU_QUOTA_PERIOD_SEC, major)?;
        } else if key == "RuntimeMaxSec" {
            ensure_systemd_property_version(key, SYSTEMD_MIN_SCOPE_RUNTIME_MAX_SEC, major)?;
        }
    }

    let expand = major.is_some_and(|detected| detected >= SYSTEMD_MIN_EXPAND_ENVIRONMENT);
    let mut wrapped = systemd_scope_prefix(cg, expand);
    let pin_offset = wrapped.len() + 1;
    shift_pinned_indices(pinned_mounts, pin_offset);
    wrapped.push(backend.bwrap_program.as_os_str().to_owned());
    wrapped.extend(bwrap_args);
    Ok((program, wrapped))
}

/// Shared scaffolding for the inline `bwrap` unit suites (lossless slimming).
/// These helpers only deduplicate repeated scratch-tree, version-stub,
/// argv-string, probe-cache and version-parse mechanics; every named test
/// keeps its own scenario, fixtures, comments and assertions in the modules
/// below. No production code lives here.
#[cfg(all(test, unix))]
mod m_slim_support {
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::fmt::Write as _;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{ProbeCacheKey, SYSTEMD_VERSION_PROBE_CACHE};

    /// Process-wide ordinal for unique scratch/temp names across the inline
    /// suites; each caller still tags its names with its R-round prefix.
    static SCRATCH_NEXT: AtomicU64 = AtomicU64::new(0);

    /// Create a unique `n252-pr410-<tag>-<label>-<pid>-<ordinal>` scratch
    /// directory with mode `0700`. The caller owns removal (or wraps the path
    /// in a `remove_dir_all` Drop guard).
    pub(super) fn unique_scratch_dir(tag: &str, label: &str) -> PathBuf {
        let ordinal = SCRATCH_NEXT.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("n252-pr410-{tag}-{label}-{pid}-{ordinal}"));
        fs::create_dir_all(&root).expect("create shared scratch dir");
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700))
            .expect("chmod shared scratch 0700");
        root
    }

    /// A unique nonexistent temp path with the same naming convention as
    /// [`unique_scratch_dir`] (used by missing-launcher probes).
    pub(super) fn unique_temp_path(tag: &str) -> PathBuf {
        let ordinal = SCRATCH_NEXT.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        std::env::temp_dir().join(format!("n252-pr410-{tag}-{pid}-{ordinal}"))
    }

    /// Write a shell stub at `program` that prints `version_line` as its first
    /// `--version` line. `mode` is the permission bits (e.g. `0o755` or
    /// `0o644`); `exit_code` appends an explicit `exit <code>` line for
    /// failure-shape stubs (`None` ends the script after `printf`, whose
    /// status is zero).
    pub(super) fn write_version_stub(
        program: &Path,
        version_line: &str,
        mode: u32,
        exit_code: Option<i32>,
    ) {
        if let Some(parent) = program.parent() {
            fs::create_dir_all(parent).expect("create stub parent");
        }
        let mut script = format!("#!/bin/sh\nprintf '%s\\n' '{version_line}'\n");
        if let Some(code) = exit_code {
            let _ = writeln!(script, "exit {code}");
        }
        fs::write(program, script).expect("write version stub");
        fs::set_permissions(program, fs::Permissions::from_mode(mode)).expect("chmod version stub");
    }

    /// Convert wrapped argv `OsString` words to lossy strings for assertions.
    pub(super) fn argv_strings(wrapped: &[OsString]) -> Vec<String> {
        wrapped
            .iter()
            .map(|word| word.to_string_lossy().into_owned())
            .collect()
    }

    /// The process-wide systemd version probe cache, initialized on first use.
    pub(super) fn probe_cache() -> &'static Mutex<BTreeMap<ProbeCacheKey, Option<u32>>> {
        SYSTEMD_VERSION_PROBE_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    /// Assert no probe-cache key carries `path`; on failure list the matching
    /// keys so the diagnostic matches the original inline checks.
    pub(super) fn assert_cache_has_no_path(path: &Path, context: &str) {
        let guard = probe_cache().lock().expect("probe cache lock");
        assert!(
            !guard.keys().any(|key| key.path == path),
            "{context}: unexpected cache entry for {}: {:?}",
            path.display(),
            guard
                .keys()
                .filter(|key| key.path == path)
                .collect::<Vec<_>>()
        );
    }

    /// Assert the cache verdict for the first key carrying `path` equals
    /// `expected`. The outer `Option` is entry presence; `expected = None`
    /// means an entry caching a failed/unparseable probe verdict.
    pub(super) fn assert_cache_verdict(path: &Path, expected: Option<u32>, context: &str) {
        let guard = probe_cache().lock().expect("probe cache lock");
        let cached = guard
            .iter()
            .find(|(key, _)| key.path == path)
            .map(|(_, value)| *value);
        assert_eq!(
            cached,
            Some(expected),
            "{context}: cache verdict for {}",
            path.display()
        );
    }

    /// Count cache keys whose path equals `path` (the R8 P2-1 env-key test
    /// expects one key per distinct plan environment).
    pub(super) fn cache_key_count_for_path(path: &Path) -> usize {
        let guard = probe_cache().lock().expect("probe cache lock");
        guard.keys().filter(|key| key.path == path).count()
    }

    /// Collect the cached verdicts of every key whose path equals `path`.
    pub(super) fn cache_verdicts_for_path(path: &Path) -> Vec<Option<u32>> {
        let guard = probe_cache().lock().expect("probe cache lock");
        guard
            .iter()
            .filter(|(key, _)| key.path == path)
            .map(|(_, value)| *value)
            .collect()
    }
}

#[cfg(all(test, unix))]
mod r4_bwrap_audit_tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::m_slim_support::{self, argv_strings};
    use super::{ActiveAncestorDirs, AncestorEnter, audit_tree_sockets};

    static R4_INLINE_NEXT: AtomicU64 = AtomicU64::new(0);

    fn r4_inline_scratch(label: &str) -> PathBuf {
        m_slim_support::unique_scratch_dir("r4-inline", label)
    }

    /// Build a scratch root containing one child directory chmod'ed to `mode`,
    /// and arm a [`R4ModeRestore`] that resets the child to `0o700` when the
    /// guard is dropped so the tree can always be removed. The caller keeps the
    /// guard alive through the audit, then drops it and removes the root in
    /// the original cleanup order.
    fn r4_mode_fixture(label: &str, child: &str, mode: u32) -> (PathBuf, PathBuf, R4ModeRestore) {
        let root = r4_inline_scratch(label);
        let fixture = root.join(child);
        fs::create_dir_all(&fixture).expect("create mode fixture dir");
        fs::set_permissions(&fixture, fs::Permissions::from_mode(mode))
            .expect("chmod mode fixture");
        let restore = R4ModeRestore {
            path: fixture.clone(),
            mode: 0o700,
        };
        (root, fixture, restore)
    }

    /// Assert one `ActiveAncestorDirs::enter` returns the expected verdict.
    fn r4_assert_enter(
        tracker: &mut ActiveAncestorDirs,
        mount_id: Option<u64>,
        dev: u64,
        ino: u64,
        expected: AncestorEnter,
        context: &str,
    ) {
        let actual = tracker
            .enter(mount_id, dev, ino)
            .unwrap_or_else(|error| panic!("{context}: enter failed: {error}"));
        assert_eq!(actual, expected, "{context}");
    }

    /// Assert a repeated identity with an ambiguous mount id fails closed with
    /// the shared `mount id is unavailable` diagnostic.
    fn r4_assert_enter_unavailable(
        tracker: &mut ActiveAncestorDirs,
        mount_id: Option<u64>,
        dev: u64,
        ino: u64,
    ) {
        let error = tracker
            .enter(mount_id, dev, ino)
            .expect_err("unknown mount id on a repeated identity must fail closed");
        let message = error.to_string();
        assert!(
            message.contains("mount id is unavailable"),
            "unexpected error message: {message}"
        );
    }

    /// Restore a fixture directory's mode before Drop removes the tree.
    struct R4ModeRestore {
        path: PathBuf,
        mode: u32,
    }

    impl Drop for R4ModeRestore {
        fn drop(&mut self) {
            let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(self.mode));
        }
    }

    /// RAII `remove_dir_all` guard for a scratch tree (Codex R9 F5). The guard
    /// is installed BEFORE the fixture tree is created so a panic while
    /// building a deep chain cannot leak hundreds of directories.
    struct R4RemoveDirGuard {
        path: PathBuf,
    }

    impl Drop for R4RemoveDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn etc_searchable_unreadable_dir_fails_closed() {
        // Codex R4 P1-3 strict /etc rule: a 0o111 directory is searchable
        // (the dot probe succeeds) but read_dir is denied; such a directory
        // can hide socket entries and must fail the audit.
        let (root, _locked, restore) = r4_mode_fixture("etc-0111", "locked", 0o111);

        let mut visited = ActiveAncestorDirs::new();
        let err = audit_tree_sockets(&root, true, &mut visited)
            .expect_err("searchable-but-unreadable /etc subtree must fail closed");
        let message = err.to_string();
        assert!(message.contains("searchable"), "{message}");
        assert!(message.contains("locked"), "{message}");

        drop(restore);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn etc_unsearchable_dir_with_failed_dot_probe_is_tolerated() {
        // A 0o000 directory blocks both read_dir and the dot probe (no search
        // bit); the kernel cannot traverse it for anyone without CAP_DAC_OVERRIDE,
        // so the defensive /etc audit tolerates it and returns no sockets.
        let (root, _denied, restore) = r4_mode_fixture("etc-000", "denied", 0o000);

        let mut visited = ActiveAncestorDirs::new();
        let sockets = audit_tree_sockets(&root, true, &mut visited)
            .expect("a fully unsearchable /etc directory is tolerated");
        assert!(sockets.is_empty(), "{sockets:?}");

        drop(restore);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r8_p1_1_tracker_first_identity_and_exit_reuse() {
        // Codex R8 P1-1: the first Enter for a fresh (dev, ino) always
        // proceeds and records its mount id; after the matching Exit removes
        // the frame the same identity may be entered again (a non-ancestor
        // re-exposure of the tree under another path).
        let mut tracker = ActiveAncestorDirs::new();
        r4_assert_enter(
            &mut tracker,
            Some(100),
            1,
            200,
            AncestorEnter::Proceed,
            "first enter",
        );
        tracker.exit(1, 200);
        r4_assert_enter(
            &mut tracker,
            Some(100),
            1,
            200,
            AncestorEnter::Proceed,
            "re-enter after exit",
        );
        tracker.exit(1, 200);
    }

    #[test]
    fn r8_p1_1_tracker_matching_mount_id_is_cycle_skip() {
        // Codex R8 P1-1: a repeated (dev, ino) whose current mount id equals
        // an ACTIVE frame's mount id is a proven same-mount cycle ->
        // CycleSkip, and the skip pushes no frame (so one Exit pops the outer
        // frame and removes the key).
        let mut tracker = ActiveAncestorDirs::new();
        r4_assert_enter(
            &mut tracker,
            Some(42),
            7,
            99,
            AncestorEnter::Proceed,
            "first same-mount enter",
        );
        r4_assert_enter(
            &mut tracker,
            Some(42),
            7,
            99,
            AncestorEnter::CycleSkip,
            "matching active mount id",
        );
        tracker.exit(7, 99);
        r4_assert_enter(
            &mut tracker,
            Some(42),
            7,
            99,
            AncestorEnter::Proceed,
            "enter after cycle-skip frame pop",
        );
        tracker.exit(7, 99);
    }

    #[test]
    fn r8_p1_1_tracker_distinct_mount_ids_proceed_as_bind_alias() {
        // Codex R8 P1-1: the same (dev, ino) reached through a DIFFERENT
        // active mount id is a distinct bind mount (e.g. an ancestor bind
        // aliased onto a descendant), not a cycle -> each distinct id pushes
        // a Proceed frame; a later repeat of an already-active id skips.
        let mut tracker = ActiveAncestorDirs::new();
        r4_assert_enter(
            &mut tracker,
            Some(100),
            5,
            500,
            AncestorEnter::Proceed,
            "mount id 100",
        );
        r4_assert_enter(
            &mut tracker,
            Some(200),
            5,
            500,
            AncestorEnter::Proceed,
            "mount id 200 distinct bind",
        );
        r4_assert_enter(
            &mut tracker,
            Some(300),
            5,
            500,
            AncestorEnter::Proceed,
            "mount id 300 distinct bind",
        );
        r4_assert_enter(
            &mut tracker,
            Some(200),
            5,
            500,
            AncestorEnter::CycleSkip,
            "repeat of active mount 200",
        );
        // Three Proceed frames were pushed; LIFO exits release them all.
        tracker.exit(5, 500);
        tracker.exit(5, 500);
        tracker.exit(5, 500);
        r4_assert_enter(
            &mut tracker,
            Some(100),
            5,
            500,
            AncestorEnter::Proceed,
            "re-enter after LIFO exits",
        );
        tracker.exit(5, 500);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn r8_p1_1_tracker_none_current_mount_id_fails_closed_on_linux() {
        // Codex R8 P1-1: on Linux a repeated (dev, ino) whose CURRENT mount
        // id is unknown (None) while an active frame has a known id is
        // ambiguous between a same-mount cycle and a distinct ancestor-bind
        // exposure -> BackendValidation, never a silent walk.
        let mut tracker = ActiveAncestorDirs::new();
        r4_assert_enter(
            &mut tracker,
            Some(100),
            1,
            2,
            AncestorEnter::Proceed,
            "known active frame",
        );
        r4_assert_enter_unavailable(&mut tracker, None, 1, 2);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn r8_p1_1_tracker_none_active_frame_mount_id_fails_closed_on_linux() {
        // Codex R8 P1-1 (the other direction): an active frame whose mount id
        // is None (identity unreadable at first enter) plus a known current
        // id must also fail closed rather than assume the distinct bind path.
        let mut tracker = ActiveAncestorDirs::new();
        // A fresh key always inserts whatever mount id it was given, including
        // None (the real walk only reaches the tracker after identity stat).
        r4_assert_enter(
            &mut tracker,
            None,
            3,
            4,
            AncestorEnter::Proceed,
            "fresh None-mount frame",
        );
        r4_assert_enter_unavailable(&mut tracker, Some(55), 3, 4);
    }

    #[test]
    fn audit141_p0_3_lazy_enter_path_resolves_mount_id_only_on_collision() {
        use std::os::unix::fs::MetadataExt;

        // Audit 141 P0-3: a fresh identity records only (dev, ino, path) and
        // defers the Linux mount-id probe; the first repeated identity
        // resolves it lazily and still detects the same-mount ancestor cycle
        // exactly like the eager tracker did.
        let root = m_slim_support::unique_scratch_dir("a141", "lazy");
        let _guard = R4RemoveDirGuard { path: root.clone() };
        fs::create_dir_all(&root).expect("create lazy scratch root");
        let meta = fs::symlink_metadata(&root).expect("lstat scratch root");
        let (dev, ino) = (meta.dev(), meta.ino());

        let mut tracker = ActiveAncestorDirs::new();
        assert_eq!(
            tracker
                .enter_path(&root, dev, ino)
                .expect("first lazy enter"),
            AncestorEnter::Proceed
        );
        assert!(
            tracker
                .active
                .get(&(dev, ino))
                .expect("active frame")
                .iter()
                .all(|frame| matches!(frame.mount_id, super::MountIdSlot::Unresolved)),
            "fresh enter_path must defer linux_directory_mount_id"
        );

        assert_eq!(
            tracker
                .enter_path(&root, dev, ino)
                .expect("colliding lazy enter"),
            AncestorEnter::CycleSkip
        );
        let resolved = tracker
            .active
            .get(&(dev, ino))
            .expect("active frame")
            .first()
            .expect("frame")
            .mount_id;
        let super::MountIdSlot::Resolved(resolved) = resolved else {
            panic!("mount id must resolve on collision");
        };
        assert_eq!(resolved, super::linux_directory_mount_id(&root));

        let child = root.join("child");
        fs::create_dir(&child).expect("create child dir");
        let child_meta = fs::symlink_metadata(&child).expect("lstat child");
        assert_eq!(
            tracker
                .enter_path(&child, child_meta.dev(), child_meta.ino())
                .expect("child enter"),
            AncestorEnter::Proceed
        );
        tracker.exit(child_meta.dev(), child_meta.ino());
        tracker.exit(dev, ino);
        assert_eq!(
            tracker
                .enter_path(&root, dev, ino)
                .expect("re-enter after exit"),
            AncestorEnter::Proceed
        );
        tracker.exit(dev, ino);
    }

    #[test]
    fn r8_p1_1_socket_walk_rejects_tree_beyond_shared_depth_cap() {
        // Codex R8 P1-1 / R9 F5: the socket walk carries an explicit depth
        // (root 0, child +1) and fails closed at `depth > MAX_AUDIT_TREE_DEPTH`
        // (256), the SAME constant the credential scan uses. Build a chain of
        // MAX+2 (258) real nested directories; the directory at depth 257 trips
        // the bound before enumeration.
        //
        // Portability (R9 F5): use a SHORT scratch name (`s8d-<pid>-<ord>`)
        // directly under `std::env::temp_dir()` and ONE-BYTE segment names
        // (`a`) created with plain `fs::create_dir`. The old fixture used the
        // long `n252-pr410-r4-inline-r8-depth-...` prefix plus `d{index:03}`
        // segments and `create_dir_all`, which grows to ~1400 bytes and fails
        // with ENAMETOOLONG while BUILDING the tree on macOS (PATH_MAX 1024)
        // around depth ~180. The short form stays ~550-600 bytes even on macOS.
        let ordinal = R4_INLINE_NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("s8d-{}-{ordinal}", std::process::id()));
        // RAII cleanup is armed BEFORE any creation so a build panic leaks
        // nothing.
        let _guard = R4RemoveDirGuard { path: root.clone() };
        fs::create_dir_all(&root).expect("create short depth-cap scratch root");
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700))
            .expect("chmod depth scratch 0700");

        let mut chain = root.clone();
        for _ in 0..(crate::profile::MAX_AUDIT_TREE_DEPTH + 2) {
            chain.push("a");
            fs::create_dir(&chain).expect("create one-byte nested depth segment");
        }
        let err = audit_tree_sockets(&root, false, &mut ActiveAncestorDirs::new())
            .expect_err("nesting beyond MAX_AUDIT_TREE_DEPTH must fail closed");
        let message = err.to_string();
        assert!(
            message.contains("exceeds maximum depth"),
            "expected depth-cap error, got: {message}"
        );
        assert!(
            message.contains(&crate::profile::MAX_AUDIT_TREE_DEPTH.to_string()),
            "error must name the shared cap: {message}"
        );
        // The R4RemoveDirGuard drops the whole short tree at scope end.
    }

    fn r5_cg_plan() -> crate::limits::CgroupV2Plan {
        crate::limits::CgroupV2Plan {
            scope_name: "r5-inline-scope-123".to_string(),
            properties: vec![
                ("MemoryMax".to_string(), "512M".to_string()),
                ("CPUQuota".to_string(), "200%".to_string()),
            ],
            delegated: false,
            slice: Some("spawn-r5.slice".to_string()),
        }
    }

    #[test]
    fn r5_p1_6_systemd_scope_prefix_ordering_both_expand_modes() {
        // Codex R5 P1-6: the pure prefix must place --expand-environment=no
        // immediately after --scope exactly when the host probe says the
        // systemd-run is >= 254; the flag is absent on older systemd.
        let cg = r5_cg_plan();

        let expanded = super::systemd_scope_prefix(&cg, true);
        let expanded_str = argv_strings(&expanded);
        assert_eq!(
            expanded_str,
            vec![
                "--user",
                "--scope",
                "--expand-environment=no",
                "--unit",
                "r5-inline-scope-123",
                "--slice=spawn-r5.slice",
                "--property=MemoryMax=512M",
                "--property=CPUQuota=200%",
                "--",
            ]
        );

        let legacy = super::systemd_scope_prefix(&cg, false);
        let legacy_str = argv_strings(&legacy);
        assert_eq!(
            legacy_str,
            vec![
                "--user",
                "--scope",
                "--unit",
                "r5-inline-scope-123",
                "--slice=spawn-r5.slice",
                "--property=MemoryMax=512M",
                "--property=CPUQuota=200%",
                "--",
            ]
        );
        assert!(
            !legacy_str.iter().any(|w| w.contains("expand-environment")),
            "legacy prefix must not carry the unknown flag: {legacy_str:?}"
        );
    }

    /// Write an executable fake `systemd-run` that prints the given version
    /// line and exits with `code`.
    fn r5_fake_systemd_run(label: &str, version_line: &str, code: i32) -> PathBuf {
        let root = r4_inline_scratch(&format!("p1-6-{label}"));
        let program = root.join("systemd-run");
        m_slim_support::write_version_stub(&program, version_line, 0o755, Some(code));
        program
    }

    #[test]
    fn r5_p1_6_expand_probe_parses_major_version_and_caches() {
        // Codex R5 P1-6 / R11 F6: the probe now returns the parsed major
        // version (`Some(255/254/253/241)`) and `None` for spawn/exit/parse
        // failures or a missing program. Each fake program has a unique path
        // so the process-wide cache cannot cross cases.
        let empty_env = BTreeMap::new();
        // (label, --version line, stub exit code, expected major verdict).
        let cases: &[(&str, &str, i32, Option<u32>)] = &[
            ("v255", "systemd 255.4-1", 0, Some(255)),
            ("v254", "systemd 254", 0, Some(254)),
            ("v253", "systemd 253.7", 0, Some(253)),
            ("v241", "systemd 241 (241-1)", 0, Some(241)),
            ("bad", "not-a-version-line", 0, None),
            ("fail", "systemd 255", 1, None),
        ];
        let mut programs = Vec::with_capacity(cases.len());
        for &(label, version_line, code, expected) in cases {
            let program = r5_fake_systemd_run(label, version_line, code);
            assert_eq!(
                super::probe_systemd_major_version(&program, &empty_env),
                expected,
                "probe for stub `{label}` (`{version_line}`, exit {code}) must report {expected:?}"
            );
            programs.push(program);
        }
        // Cached result is stable on a second call.
        assert_eq!(
            super::probe_systemd_major_version(&programs[0], &empty_env),
            Some(255)
        );

        let missing = m_slim_support::unique_temp_path("r5-no-such-systemd-run");
        assert_eq!(
            super::probe_systemd_major_version(&missing, &empty_env),
            None
        );

        for program in &programs {
            let _ = fs::remove_dir_all(program.parent().expect("fake parent"));
        }
    }
}

/// Codex R6 P2-1 inline coverage for the validated-`PATH` launcher resolver and
/// the same-path probe-cache re-keying that makes a replaced `systemd-run`
/// re-probe instead of reusing a stale capability verdict.
#[cfg(all(test, unix))]
mod r6_p2_1_resolution_tests {
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::fs;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::{Path, PathBuf};

    use super::m_slim_support::{
        self, argv_strings, assert_cache_has_no_path, cache_key_count_for_path,
        cache_verdicts_for_path,
    };
    use super::{
        probe_systemd_major_version, resolve_program_in_env_path,
        resolve_program_in_env_path_with_defpath,
    };

    fn r6_resolve_scratch(label: &str) -> PathBuf {
        m_slim_support::unique_scratch_dir("r6-inline-resolve", label)
    }

    /// Write a fake launcher script at `path` with the given permission mode.
    fn r6_write_stub(path: &Path, version_line: &str, mode: u32) {
        m_slim_support::write_version_stub(path, version_line, mode, None);
    }

    fn r6_path_env(entries: &[&Path]) -> BTreeMap<String, OsString> {
        let value = entries
            .iter()
            .map(|dir| dir.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(":");
        BTreeMap::from([("PATH".to_string(), OsString::from(value))])
    }

    /// Build a `BwrapBackend` whose configured systemd-run launcher is `program`.
    fn r6_backend(program: &Path) -> super::BwrapBackend {
        super::BwrapBackend {
            systemd_run_program: program.to_path_buf(),
            ..super::BwrapBackend::default()
        }
    }

    /// An empty-property cgroup scope plan (the R7 P2-2 wrap tests).
    fn r6_empty_scope(scope: &str) -> crate::limits::CgroupV2Plan {
        crate::limits::CgroupV2Plan {
            scope_name: scope.to_string(),
            properties: Vec::new(),
            delegated: false,
            slice: None,
        }
    }

    /// Call `wrap_with_systemd` with the caller-supplied bwrap argument vector.
    fn r6_wrap(
        backend: &super::BwrapBackend,
        cg: &crate::limits::CgroupV2Plan,
        env: &BTreeMap<String, OsString>,
        pins: &mut [super::PinnedMount],
        bwrap_args: Vec<OsString>,
    ) -> Result<(PathBuf, Vec<OsString>), super::SandboxError> {
        super::wrap_with_systemd(backend, Some(cg), env, bwrap_args, pins)
    }

    #[test]
    fn r6_p2_1_resolve_bare_name_walks_path_left_to_right_and_skips_non_executable() {
        // Codex R6 P2-1: a bare `systemd-run` word is resolved ONLY against
        // the planner-provided allowlisted PATH (never the process env), in
        // left-to-right order; a regular file without any execute bit is
        // skipped and the first executable regular file wins, canonicalized.
        let root = r6_resolve_scratch("order");
        let dir_zero = root.join("dir-zero");
        let dir_a = root.join("dir-a");
        let dir_b = root.join("dir-b");
        fs::create_dir_all(&dir_zero).expect("dir zero");
        fs::create_dir_all(&dir_a).expect("dir a");
        fs::create_dir_all(&dir_b).expect("dir b");

        let non_exec = dir_zero.join("systemd-run");
        r6_write_stub(&non_exec, "systemd 241", 0o644);
        let winner_a = dir_a.join("systemd-run");
        r6_write_stub(&winner_a, "systemd 241 (241-1)", 0o755);
        let winner_b = dir_b.join("systemd-run");
        r6_write_stub(&winner_b, "systemd 255.4-1", 0o755);

        let env = r6_path_env(&[&dir_zero, &dir_a, &dir_b]);
        let resolved = resolve_program_in_env_path(Path::new("systemd-run"), &env);
        let expected_a = fs::canonicalize(&winner_a).expect("canonicalize winner a");
        let canonical_b = fs::canonicalize(&winner_b).expect("canonical winner b");
        assert_eq!(resolved, Some(expected_a.clone()));
        assert_ne!(resolved, Some(canonical_b));
        assert_ne!(
            resolved,
            Some(fs::canonicalize(&non_exec).expect("canonical non-exec"))
        );

        // Empty PATH components (leading / doubled / trailing colon) are
        // skipped rather than treated as the current directory.
        let env_empty_components = BTreeMap::from([(
            "PATH".to_string(),
            OsString::from(format!("::{}:{}:", dir_a.display(), dir_b.display())),
        )]);
        assert_eq!(
            resolve_program_in_env_path(Path::new("systemd-run"), &env_empty_components),
            Some(expected_a)
        );

        // A non-executable earlier entry is skipped even when followed by an
        // empty component and then the executable winner.
        let env_skip = BTreeMap::from([(
            "PATH".to_string(),
            OsString::from(format!("{}::{}", dir_zero.display(), dir_a.display())),
        )]);
        assert_eq!(
            resolve_program_in_env_path(Path::new("systemd-run"), &env_skip),
            Some(fs::canonicalize(&winner_a).expect("canonicalize winner a again"))
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r6_p2_1_resolve_without_usable_path_returns_none() {
        // Codex R6 P2-1 / R8 P1-2: an EXPLICIT empty/colon-only/missing/
        // non-executable PATH yields None because the validated env is the
        // exclusive search list. With the PATH key OMITTED, R8 falls back to
        // the hardcoded `/bin:/usr/bin` defpath; a bare name absent from both
        // still yields None (the real `systemd-run` defpath hit is covered by
        // `r8_p1_2_omitted_path_resolves_defpath_systemd_run`).
        let no_path = BTreeMap::new();
        assert_eq!(
            resolve_program_in_env_path(Path::new("n252-r8-no-defpath-launcher"), &no_path),
            None
        );

        let empty_path = BTreeMap::from([("PATH".to_string(), OsString::new())]);
        assert_eq!(
            resolve_program_in_env_path(Path::new("systemd-run"), &empty_path),
            None
        );

        let colon_only = BTreeMap::from([("PATH".to_string(), OsString::from(":::"))]);
        assert_eq!(
            resolve_program_in_env_path(Path::new("systemd-run"), &colon_only),
            None
        );

        let root = r6_resolve_scratch("none");
        let missing_dir = root.join("no-such-dir");
        let env_missing_dirs = r6_path_env(&[&missing_dir, &root.join("also-missing")]);
        assert_eq!(
            resolve_program_in_env_path(Path::new("systemd-run"), &env_missing_dirs),
            None
        );

        // A PATH directory that only holds a non-executable `systemd-run`.
        let locked_dir = root.join("non-exec-only");
        fs::create_dir_all(&locked_dir).expect("locked dir");
        let stub = locked_dir.join("systemd-run");
        r6_write_stub(&stub, "systemd 255", 0o600);
        let env_non_exec = r6_path_env(&[&locked_dir]);
        assert_eq!(
            resolve_program_in_env_path(Path::new("systemd-run"), &env_non_exec),
            None
        );

        // A bare name that does not exist anywhere on PATH.
        let env_one_dir = r6_path_env(&[&locked_dir]);
        assert_eq!(
            resolve_program_in_env_path(Path::new("totally-other-launcher"), &env_one_dir),
            None
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r6_p2_1_resolve_multi_component_word_is_used_as_is_and_ignores_path() {
        // Codex R6 P2-1: any program word containing a path separator is not
        // looked up on PATH; an existing word is canonicalized so Command and
        // the probe share one inode, while a missing word keeps the raw input
        // for the caller's fallback/spawn error path.
        let root = r6_resolve_scratch("multi");
        let abs_dir = root.join("abs");
        let existing = abs_dir.join("systemd-run");
        r6_write_stub(&existing, "systemd 255", 0o755);

        // Even with a PATH that contains a same-named executable, the
        // multi-component word wins verbatim.
        let path_dir = root.join("path-entry");
        fs::create_dir_all(&path_dir).expect("path entry dir");
        let path_launcher = path_dir.join("systemd-run");
        r6_write_stub(&path_launcher, "systemd 241", 0o755);
        let env = r6_path_env(&[&path_dir]);

        let resolved = resolve_program_in_env_path(&existing, &env);
        assert_eq!(
            resolved,
            Some(fs::canonicalize(&existing).expect("canonical existing"))
        );
        assert_ne!(
            resolved,
            Some(fs::canonicalize(&path_launcher).expect("canonical path launcher"))
        );

        let missing = root.join("gone").join("systemd-run");
        let resolved_missing = resolve_program_in_env_path(&missing, &env);
        // Codex R10 F3: a missing ABSOLUTE word is still echoed verbatim so
        // the spawn path reports ENOENT.
        assert_eq!(resolved_missing, Some(missing.clone()));

        // Codex R10 F3: a missing RELATIVE multi-component word
        // (`./systemd-run` style) is unresolved (`None`), never echoed as a
        // relative path that a cleared-env spawn would resolve against the
        // ambient cwd. PATH is present but must not be consulted for a
        // separator-bearing word.
        let relative = Path::new("./r6-p2-1-relative-systemd-run");
        let resolved_relative = resolve_program_in_env_path(relative, &env);
        assert_eq!(resolved_relative, None);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r10_f3_relative_scoped_launcher_spellings_resolve_to_none() {
        // Codex R10 F3: every relative multi-component spelling of a
        // systemd-run launcher must be unresolved by the planner resolver,
        // for both an explicit PATH and no PATH key. The backend launch guard
        // independently rejects the same spellings in both builders.
        let root = r6_resolve_scratch("r10-f3-rel");
        let env_with_path = r6_path_env(&[&root]);
        let empty_env = BTreeMap::new();
        for spelling in [
            "./systemd-run",
            "bin/systemd-run",
            "./bin/systemd-run",
            "../systemd-run",
            "subdir/../systemd-run",
        ] {
            let word = Path::new(spelling);
            assert_eq!(
                resolve_program_in_env_path(word, &env_with_path),
                None,
                "relative spelling {spelling:?} with PATH must be None"
            );
            assert_eq!(
                resolve_program_in_env_path(word, &empty_env),
                None,
                "relative spelling {spelling:?} without PATH must be None"
            );
        }
        // An absolute missing launcher keeps its raw path (ENOENT at spawn).
        let absolute_missing = root.join("absent-systemd-run");
        assert_eq!(
            resolve_program_in_env_path(&absolute_missing, &env_with_path),
            Some(absolute_missing.clone())
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r6_p2_1_probe_cache_rekeys_when_same_path_is_replaced() {
        // Codex R6 P2-1 / R11 F6: the capability cache is keyed by (path,
        // dev, ino, mtime) and stores the parsed major version
        // (`Option<u32>`). A v241 stub at a stable path is cached as
        // `Some(241)`; replacing the very same path with a v255 stub (new
        // inode and a later mtime) must re-probe and flip the verdict to
        // `Some(255)`, instead of serving the stale cached value.
        let root = r6_resolve_scratch("rekey");
        let probe_dir = root.join("probe");
        fs::create_dir_all(&probe_dir).expect("probe dir");
        let program = probe_dir.join("systemd-run");

        r6_write_stub(&program, "systemd 241 (241-1)", 0o755);
        let empty_env = BTreeMap::new();
        assert_eq!(
            probe_systemd_major_version(&program, &empty_env),
            Some(241),
            "v241 stub must probe as major 241"
        );
        // Second call is served from the identity-keyed cache.
        assert_eq!(probe_systemd_major_version(&program, &empty_env), Some(241));

        // Replace the file at the identical path with a newer capable stub.
        fs::remove_file(&program).expect("remove v241 stub");
        std::thread::sleep(std::time::Duration::from_millis(25));
        r6_write_stub(&program, "systemd 255.4-1", 0o755);

        assert_eq!(
            probe_systemd_major_version(&program, &empty_env),
            Some(255),
            "replaced same-path v255 stub must re-probe and report major 255"
        );
        assert_eq!(
            probe_systemd_major_version(&program, &empty_env),
            Some(255),
            "new identity verdict must be cached and stable"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r7_p2_2_bare_unresolvable_systemd_run_probes_nothing_and_keeps_raw_word() {
        // Codex R7 P2-2 (updated by R8 P1-2): a bare `"systemd-run"` with an
        // EXPLICIT empty validated `PATH` cannot be resolved — R8 makes an
        // explicit `PATH` (even empty) the exclusive search list, so the
        // hardcoded `/bin:/usr/bin` defpath is NOT consulted. The old code
        // synthesized a zero identity cache key from the failed
        // `symlink_metadata` and then spawned the bare word through the
        // AMBIENT process PATH (which on a developer/CI host often contains a
        // real systemd-run), producing a cached verdict under a bogus key and
        // an expand flag the planner did not earn from the validated env. The
        // contract now:
        //   * the version probe returns `None` immediately (no stat-able
        //     program, so no cache entry is inserted);
        //   * the process-wide cache gains NO key whose path is the bare word;
        //   * `wrap_with_systemd` returns the raw bare word as program and
        //     emits the scope prefix WITHOUT `--expand-environment=no`.
        // (When the PATH key is entirely omitted, R8 P1-2 instead resolves the
        // bare word through the hardcoded defpath — covered by the R8 tests.)
        let backend = r6_backend(Path::new("systemd-run"));
        let cg = r6_empty_scope("r7-bare-unresolvable");
        let empty_env = BTreeMap::from([("PATH".to_string(), OsString::new())]);
        assert_eq!(
            probe_systemd_major_version(Path::new("systemd-run"), &empty_env),
            None,
            "bare unresolvable word must short-circuit to None"
        );

        assert_cache_has_no_path(
            Path::new("systemd-run"),
            "no zero-identity cache key may be inserted for the bare word",
        );

        let mut pins: Vec<super::PinnedMount> = Vec::new();
        let (program, wrapped) = r6_wrap(
            &backend,
            &cg,
            &empty_env,
            &mut pins,
            vec![OsString::from("--version")],
        )
        .expect("empty-property scope wrap must succeed");
        assert_eq!(program, PathBuf::from("systemd-run"));
        let words = argv_strings(&wrapped);
        assert!(
            !words.iter().any(|word| word.contains("expand-environment")),
            "unresolvable bare launcher must not carry the expand flag: {words:?}"
        );
        // The raw configured `systemd-run` word is the RETURNED OUTER PROGRAM
        // (asserted above), not an argv element. The wrapped stream is the
        // systemd scope prefix, its separator, the configured inner bwrap
        // program word (`BwrapBackend::default().bwrap_program` = `"bwrap"`),
        // and the caller's bwrap args.
        let first_dashdash = words
            .iter()
            .position(|word| word == "--")
            .expect("systemd prefix must end with `--`");
        assert_eq!(
            words[first_dashdash + 1],
            "bwrap",
            "the inner bwrap program word follows the systemd separator: {words:?}"
        );
        assert_eq!(
            words[first_dashdash + 2..],
            vec!["--version"],
            "caller bwrap args follow the inner program word: {words:?}"
        );
        assert!(
            !words.iter().any(|word| word == "systemd-run"),
            "the bare outer program word must not be duplicated inside argv: {words:?}"
        );
    }

    #[test]
    fn r7_p2_2_bare_name_resolves_through_plan_path_and_probes_with_plan_env() {
        // Codex R7 P2-2 positive counterpart: when the validated plan env
        // supplies a PATH whose first entry holds an executable v255 stub,
        // the bare configured word resolves to the canonical stub, the probe
        // runs with `env_clear()` + the plan env (the stub's `#!/bin/sh`
        // shebang needs no ambient PATH), and `wrap_with_systemd` returns
        // the canonical program with `--expand-environment=no` in the prefix.
        let root = r6_resolve_scratch("r7-bare-path");
        let bin_dir = root.join("bin");
        fs::create_dir_all(&bin_dir).expect("bin dir");
        let stub = bin_dir.join("systemd-run");
        r6_write_stub(&stub, "systemd 255.4-1", 0o755);
        let env = r6_path_env(&[&bin_dir]);

        let backend = r6_backend(Path::new("systemd-run"));
        let cg = r6_empty_scope("r7-bare-resolved");

        let resolved = resolve_program_in_env_path(Path::new("systemd-run"), &env)
            .expect("bare name must resolve through plan PATH");
        assert_eq!(resolved, fs::canonicalize(&stub).expect("canonical stub"));
        assert_eq!(
            probe_systemd_major_version(&resolved, &env),
            Some(255),
            "plan-env probe of v255 stub must report major 255"
        );

        let mut pins: Vec<super::PinnedMount> = Vec::new();
        let (program, wrapped) = r6_wrap(
            &backend,
            &cg,
            &env,
            &mut pins,
            vec![
                OsString::from("--bind"),
                OsString::from("/a"),
                OsString::from("/b"),
            ],
        )
        .expect("v255 empty-property scope wrap must succeed");
        assert_eq!(
            program,
            fs::canonicalize(&stub).expect("canonical stub program")
        );
        let words = argv_strings(&wrapped);
        assert!(
            words.iter().any(|word| word == "--expand-environment=no"),
            "resolved v255 launcher must emit the expand flag: {words:?}"
        );
        // The inner bwrap program word follows the systemd prefix.
        let bwrap_pos = words
            .iter()
            .position(|word| word == backend.bwrap_program.to_string_lossy().as_ref())
            .expect("bwrap program word present");
        assert!(
            words[bwrap_pos + 1..].iter().any(|word| word == "--bind"),
            "bwrap args must follow the bwrap program word: {words:?}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r8_p1_2_omitted_path_resolves_defpath_systemd_run_and_matches_probe() {
        // Codex R8 P1-2 / R9 F4: when plan_env has NO PATH key, a bare
        // `systemd-run` resolves through the hardcoded `/bin:/usr/bin`
        // defpath to the first existing executable candidate, canonicalized,
        // and the cached capability verdict equals the major version parsed
        // directly from that same binary's `--version`.
        //
        // Skip-safe on hosts without systemd-run (e.g. macOS CI or a minimal
        // container): if neither defpath candidate is an executable regular
        // file, the resolver must return `None` and the test returns cleanly
        // instead of panicking on `.expect`.
        let empty_env = BTreeMap::new();
        let candidate = [
            Path::new("/bin/systemd-run"),
            Path::new("/usr/bin/systemd-run"),
        ]
        .into_iter()
        .find(|path| {
            fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.mode() & 0o111 != 0)
        });
        let Some(candidate) = candidate else {
            eprintln!(
                "skipping r8_p1_2 defpath systemd-run host test: no executable regular \
                 systemd-run under /bin or /usr/bin"
            );
            return;
        };

        let resolved = resolve_program_in_env_path(Path::new("systemd-run"), &empty_env)
            .expect("omitted PATH must resolve the existing defpath systemd-run");
        // Exact equality with the canonical form of the FIRST existing
        // candidate; do NOT assert the canonical path stays under `/bin` or
        // `/usr/bin` (usrmerge hosts canonicalize `/bin` to `/usr/bin`, and
        // the defpath order is what selects the candidate).
        let expected = fs::canonicalize(candidate).expect("canonicalize the defpath candidate");
        assert_eq!(
            resolved, expected,
            "resolver must return the canonicalized first existing defpath candidate"
        );
        // Codex R10 F7: no `ends_with("systemd-run")` assertion here — the
        // canonicalize equality above already proves identity, and a
        // distinct-basename external target (see r9_f4) must not be forced to
        // end with the lookup name.

        let output = std::process::Command::new(&resolved)
            .arg("--version")
            .env_clear()
            .output()
            .expect("run the real resolved systemd-run --version");
        assert!(
            output.status.success(),
            "real systemd-run --version must succeed"
        );
        let major = super::parse_systemd_major_version(&output.stdout)
            .expect("parse the systemd major version from --version");
        assert_eq!(
            probe_systemd_major_version(&resolved, &empty_env),
            Some(major),
            "probe major must match the real systemd major {major}"
        );
    }

    #[test]
    fn r9_f4_custom_defpath_falls_through_non_exec_a_to_symlink_b_external_target() {
        // Codex R9 F4: the injectable defpath list must (a) skip a
        // non-executable `systemd-run` in defpath_a and fall through to
        // defpath_b, (b) return the CANONICAL target of defpath_b's symlink
        // even though that target lives in an external directory outside both
        // defpath entries, and (c) let the version probe accurately classify
        // a v255 stub reached through that canonical target. An explicit PATH
        // (empty, missing, or naming only the non-exec dir) stays exclusive
        // and never falls back to the injected defpath list.
        use std::os::unix::ffi::OsStrExt;

        let root = r6_resolve_scratch("r9-f4-defpath");
        let defpath_a = root.join("defpath-a");
        let defpath_b = root.join("defpath-b");
        let external = root.join("external-targets");
        fs::create_dir_all(&defpath_a).expect("create defpath-a");
        fs::create_dir_all(&defpath_b).expect("create defpath-b");
        fs::create_dir_all(&external).expect("create external target dir");

        // defpath_a holds a NON-executable systemd-run: the resolver must
        // skip it (the any-execute-bit contract) and continue to defpath_b.
        let non_exec_a = defpath_a.join("systemd-run");
        r6_write_stub(&non_exec_a, "systemd 241", 0o644);

        // The winner is a v255 stub in an EXTERNAL directory that is not one
        // of the defpath entries; defpath_b contains only a symlink to it.
        // Codex R10 F7: the real target has a DISTINCT basename
        // (`custom-systemd-launcher-v255`) so the test proves the resolver
        // returns the canonical target inode rather than anything derived
        // from the lookup name `systemd-run`.
        let external_stub = external.join("custom-systemd-launcher-v255");
        r6_write_stub(&external_stub, "systemd 255.0", 0o755);
        let link_b = defpath_b.join("systemd-run");
        std::os::unix::fs::symlink(&external_stub, &link_b)
            .expect("symlink defpath_b/systemd-run -> external custom-systemd-launcher-v255");

        let defpaths: [&[u8]; 2] = [
            defpath_a.as_os_str().as_bytes(),
            defpath_b.as_os_str().as_bytes(),
        ];
        let omitted_path = BTreeMap::new();
        let resolved = resolve_program_in_env_path_with_defpath(
            Path::new("systemd-run"),
            &omitted_path,
            &defpaths,
        )
        .expect("omitted PATH must fall through defpath_a to the defpath_b symlink");
        let expected_canonical =
            fs::canonicalize(&external_stub).expect("canonicalize the external v255 stub");
        assert_eq!(
            resolved, expected_canonical,
            "resolver must return the canonical EXTERNAL target rather than the defpath_b link"
        );
        assert!(
            !resolved.starts_with(&defpath_a) && !resolved.starts_with(&defpath_b),
            "canonical target must live outside both defpath directories: {resolved:?}"
        );

        // The cached capability probe runs the canonical stub (env-cleared;
        // the `#!/bin/sh` shebang is absolute and `printf` is a dash builtin)
        // and parses major 255.
        assert_eq!(
            probe_systemd_major_version(&resolved, &omitted_path),
            Some(255),
            "the v255 stub reached via the canonical external target must probe major 255"
        );

        // Explicit PATH states are exclusive: none may fall back to the
        // injected defpath list (which contains the winning symlink).
        let empty_path = BTreeMap::from([("PATH".to_string(), OsString::new())]);
        assert_eq!(
            resolve_program_in_env_path_with_defpath(
                Path::new("systemd-run"),
                &empty_path,
                &defpaths,
            ),
            None,
            "PATH=\"\" must not fall back to the injected defpath"
        );

        let missing_dir = root.join("r9-f4-missing-path");
        let missing_path =
            BTreeMap::from([("PATH".to_string(), OsString::from(missing_dir.as_os_str()))]);
        assert_eq!(
            resolve_program_in_env_path_with_defpath(
                Path::new("systemd-run"),
                &missing_path,
                &defpaths,
            ),
            None,
            "PATH=/missing must not fall back to the injected defpath"
        );

        // An explicit PATH naming defpath_a alone stops at its non-executable
        // entry; the exclusive list never continues left-to-right into b.
        let only_a = r6_path_env(&[&defpath_a]);
        assert_eq!(
            resolve_program_in_env_path_with_defpath(Path::new("systemd-run"), &only_a, &defpaths,),
            None,
            "explicit PATH=defpath_a must not fall through to defpath_b"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r8_p1_2_explicit_path_empty_or_missing_dir_never_uses_defpath() {
        // Codex R8 P1-2: an explicit PATH key is the exclusive search list.
        // `PATH=""` and `PATH="/nonexistent-r8-path-empty"` must NOT resolve
        // the real `/usr/bin/systemd-run` (no defpath fallback), and the bare
        // word must not create a probe-cache entry.
        for path_value in ["", "/nonexistent-r8-path-empty"] {
            let env = BTreeMap::from([("PATH".to_string(), OsString::from(path_value))]);
            assert_eq!(
                resolve_program_in_env_path(Path::new("systemd-run"), &env),
                None,
                "explicit PATH={path_value:?} must be the exclusive search list"
            );
            assert_eq!(
                probe_systemd_major_version(Path::new("systemd-run"), &env),
                None,
                "bare systemd-run under an exclusive non-usable PATH must short-circuit None"
            );
        }
        assert_cache_has_no_path(
            Path::new("systemd-run"),
            "no cache key may be inserted for the unresolved bare word",
        );
    }

    #[test]
    fn r8_p2_1_probe_cache_key_rekeys_when_plan_env_changes_wrapper_helper() {
        // Codex R8 P2-1: a FIXED wrapper path (same dev/ino/mtime) execs a
        // helper resolved through the probe's PATH. With `PATH=<empty-dir>`
        // the helper is absent so the wrapper exits non-zero and the verdict
        // is false; with `PATH=<helper-dir>` the SAME wrapper finds the
        // v255 helper and the verdict is true. Because ProbeCacheKey includes
        // the exact env map, the second call is a cache miss and re-probes;
        // an env-free key would have served the cached `false`.
        let root = r6_resolve_scratch("env-key");
        let wrapper_dir = root.join("wrapper-bin");
        let empty_dir = root.join("empty-path");
        let helper_dir = root.join("helper-bin");
        fs::create_dir_all(&wrapper_dir).expect("wrapper dir");
        fs::create_dir_all(&empty_dir).expect("empty path dir");
        fs::create_dir_all(&helper_dir).expect("helper dir");

        let helper = helper_dir.join("n252-r8-helper");
        r6_write_stub(&helper, "systemd 255.4-1", 0o755);

        let wrapper = wrapper_dir.join("systemd-run");
        let wrapper_script = "#!/bin/sh\nexec n252-r8-helper \"$@\"\n";
        fs::write(&wrapper, wrapper_script).expect("write env-sensitive wrapper");
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755))
            .expect("chmod wrapper executable");

        let env_no_helper = r6_path_env(&[&empty_dir]);
        assert_eq!(
            probe_systemd_major_version(&wrapper, &env_no_helper),
            None,
            "wrapper without a PATH-found helper must probe None (exit nonzero)"
        );

        let env_with_helper = r6_path_env(&[&helper_dir]);
        assert_eq!(
            probe_systemd_major_version(&wrapper, &env_with_helper),
            Some(255),
            "same wrapper with the helper dir on PATH must re-probe major 255 (env is a cache key)"
        );

        // The cache must hold TWO distinct keys for the identical wrapper
        // path (one per env map), carrying the two different version verdicts.
        assert_eq!(
            cache_key_count_for_path(&wrapper),
            2,
            "one cache entry per distinct plan_env for the same wrapper path"
        );
        let verdicts = cache_verdicts_for_path(&wrapper);
        assert!(
            verdicts.contains(&None) && verdicts.contains(&Some(255)),
            "the two env keys must carry the None and Some(255) verdicts: {verdicts:?}"
        );

        let _ = fs::remove_dir_all(&root);
    }
}

/// Codex R7 P1-1 alias parent-anchoring and scoped cycle-guard coverage.
#[cfg(all(test, unix))]
mod r7_alias_scope_tests {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    use super::{
        LayoutAlias, alias_anchor_target_forms, check_alias_anchor,
        resolve_sandbox_path_through_aliases,
    };

    /// Build a layout alias with explicit precomputed fields.
    fn r7_alias(
        idx: usize,
        link: &str,
        raw_target: &str,
        target: &str,
        link_forms: &[&str],
    ) -> LayoutAlias {
        LayoutAlias {
            idx,
            link: PathBuf::from(link),
            link_forms: link_forms.iter().map(PathBuf::from).collect(),
            target: PathBuf::from(target),
            raw_target: PathBuf::from(raw_target),
        }
    }

    fn set_of(paths: &[&str]) -> BTreeSet<PathBuf> {
        paths.iter().map(PathBuf::from).collect()
    }

    /// Run the alias anchor gate for a single-link alias whose configured
    /// link path is `link` (the R7 Case 1/2 tests share this call shape).
    fn r7_anchor_gate(alias: &LayoutAlias, link: &str) -> Result<(), super::SandboxError> {
        check_alias_anchor(
            0,
            Path::new(link),
            &[PathBuf::from(link)],
            std::slice::from_ref(alias),
            &[],
        )
    }

    #[test]
    fn r7_p1_1_relative_target_anchors_at_link_parent_only() {
        // Case 1: `/opt/app/current -> run`. The relative target `run` must
        // anchor at the LINK PARENT (`/opt/app/run`), never at the root
        // (`/run`). The old root-anchoring produced `/run`, which the
        // `/run` runtime-socket shield then falsely rejected as a protected
        // alias target.
        let alias = r7_alias(
            0,
            "/opt/app/current",
            "run",
            "/opt/app/run",
            &["/opt/app/current"],
        );
        let forms = alias_anchor_target_forms(&alias, std::slice::from_ref(&alias));
        assert_eq!(
            forms,
            set_of(&["/opt/app/run"]),
            "relative target must anchor at the link parent: {forms:?}"
        );
        assert!(
            !forms.contains(Path::new("/run")),
            "bare root-anchored `/run` must never be a target form: {forms:?}"
        );

        // The anchor gate must therefore accept a destination stacking over
        // the alias link (no protected target).
        r7_anchor_gate(&alias, "/opt/app/current")
            .expect("`/opt/app/current -> run` must not be rejected as a /run shield alias");
    }

    #[test]
    fn r7_p1_1_parentdir_relative_target_resolves_under_var_run() {
        // Case 2: `/var/app/current -> ../run` folds (after anchoring at the
        // link parent `/var/app`) to `/var/run`, which IS a runtime socket
        // root and must be rejected by the anchor gate.
        let alias = r7_alias(
            0,
            "/var/app/current",
            "../run",
            "/var/run",
            &["/var/app/current"],
        );
        let forms = alias_anchor_target_forms(&alias, std::slice::from_ref(&alias));
        assert!(
            forms.contains(Path::new("/var/run")),
            "`../run` anchored at `/var/app` must fold to `/var/run`: {forms:?}"
        );
        assert_eq!(
            crate::profile::runtime_shield_covering(Path::new("/var/run")),
            Some("/var/run")
        );
        let err = r7_anchor_gate(&alias, "/var/app/current")
            .expect_err("alias reaching `/var/run` must fail the anchor gate");
        let message = err.to_string();
        assert!(
            message.contains("protected runtime/shield root") || message.contains("/var/run"),
            "unexpected anchor error: {message}"
        );
    }

    #[test]
    fn r7_p1_1_scoped_guard_releases_after_target_expansion() {
        // Case 3: `/sub -> /real` walked on `/sub/../sub/secret`. Both
        // `/sub` spellings must expand: the first expansion's scoped guard
        // is released by its PopActive marker before the outer `..` and the
        // second `/sub` are processed, so the clean terminal is
        // `/real/secret` (not the cycle-blocked literal `/sub/secret`).
        let alias = r7_alias(0, "/sub", "/real", "/real", &["/sub"]);
        let resolved = resolve_sandbox_path_through_aliases(
            Path::new("/sub/../sub/secret"),
            std::slice::from_ref(&alias),
        );
        assert_eq!(
            resolved,
            set_of(&["/real/secret"]),
            "both `/sub` occurrences expand with scoped guard release: {resolved:?}"
        );
        assert!(
            !resolved.contains(Path::new("/sub/secret")),
            "the second `/sub` must not be left literal: {resolved:?}"
        );
    }

    #[test]
    fn r7_p1_1_alias_chain_through_trailing_link_terminates_clean() {
        // Case 4: chain `/a -> /b/c` and `/b/c/d -> /a`, walked on `/a/d`.
        // The trailing `d` resolves through the second alias back to `/a`,
        // then through the first to the clean directory `/b/c`; the scoped
        // guards make the nested re-expansion terminate.
        let a = r7_alias(0, "/a", "/b/c", "/b/c", &["/a"]);
        let bcd = r7_alias(1, "/b/c/d", "/a", "/a", &["/b/c/d"]);
        let aliases = [a, bcd];
        let resolved = resolve_sandbox_path_through_aliases(Path::new("/a/d"), &aliases);
        assert_eq!(
            resolved,
            set_of(&["/b/c"]),
            "chain must settle at the clean `/b/c` target: {resolved:?}"
        );
    }

    #[test]
    fn r7_p1_1_true_alias_cycle_terminates() {
        // Case 5: a genuine cycle `/a -> /b`, `/b -> /a` must terminate via
        // the active-ancestor scoped guard (and the 40-hop bound). The
        // re-entered link is left literal and the walk yields `/a`.
        let a = r7_alias(0, "/a", "/b", "/b", &["/a"]);
        let b = r7_alias(1, "/b", "/a", "/a", &["/b"]);
        let aliases = [a, b];
        let resolved = resolve_sandbox_path_through_aliases(Path::new("/a"), &aliases);
        assert!(
            resolved.contains(Path::new("/a")),
            "cyclic walk must terminate and keep the blocked spelling: {resolved:?}"
        );
        assert!(
            resolved.len() <= 2,
            "cycle must not fan out into an explosion of forms: {resolved:?}"
        );
    }
}

/// Codex R11 F6: the unified major-version probe drives the systemd property
/// gates (`CPUQuotaPeriodSec` >= 242, `RuntimeMaxSec` >= 244) and the
/// `--expand-environment=no` flag (>= 254). These tests exercise
/// `wrap_with_systemd` directly against version-stamped stubs plus a
/// skip-safe check of the real host `systemd-run`.
#[cfg(all(test, unix))]
mod r11_systemd_gate_tests {
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::m_slim_support::{self, assert_cache_has_no_path, assert_cache_verdict};
    // The shared argv-word converter keeps the module's historical local name.
    use super::m_slim_support::argv_strings as r11_words;
    use super::{
        BwrapBackend, PinnedMount, PinnedMountKind, SandboxError, shift_pinned_indices,
        wrap_with_systemd,
    };
    use crate::limits::CgroupV2Plan;

    /// RAII scratch tree removed at test end even on panic.
    struct R11GateScratch {
        root: PathBuf,
    }

    impl Drop for R11GateScratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn r11_gate_scratch(label: &str) -> R11GateScratch {
        R11GateScratch {
            root: m_slim_support::unique_scratch_dir("r11-gate", label),
        }
    }

    /// Write an executable `systemd-run` stub that prints `version_line` as
    /// its first `--version` line. The production probe's bounded
    /// ETXTBSY/EAGAIN retry covers the host write+exec burst race.
    fn r11_version_stub(dir: &Path, version_line: &str) -> PathBuf {
        let program = dir.join("systemd-run");
        m_slim_support::write_version_stub(&program, version_line, 0o755, None);
        program
    }

    /// Build a pinned MaskFile mount with the common `0o444` mode and zero uid.
    fn r11_mask_pin(
        src: PathBuf,
        dst: PathBuf,
        dev: u64,
        ino: u64,
        argv_index: Option<usize>,
    ) -> PinnedMount {
        PinnedMount {
            kind: PinnedMountKind::MaskFile,
            src,
            dst,
            dev,
            ino,
            uid: 0,
            mode: 0o444,
            argv_index,
        }
    }

    fn r11_cg(scope: &str, properties: &[(&str, &str)]) -> CgroupV2Plan {
        CgroupV2Plan {
            scope_name: scope.to_string(),
            properties: properties
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
            delegated: false,
            slice: None,
        }
    }

    fn r11_backend(program: &Path) -> BwrapBackend {
        BwrapBackend {
            systemd_run_program: program.to_path_buf(),
            ..BwrapBackend::default()
        }
    }

    fn r11_wrap(
        backend: &BwrapBackend,
        cg: &CgroupV2Plan,
        env: &BTreeMap<String, OsString>,
        pins: &mut [PinnedMount],
    ) -> Result<(PathBuf, Vec<OsString>), SandboxError> {
        wrap_with_systemd(
            backend,
            Some(cg),
            env,
            vec![OsString::from("--version")],
            pins,
        )
    }

    fn r11_assert_unsupported(err: &SandboxError, property: &str, required: u32, detected: &str) {
        assert!(
            matches!(err, SandboxError::UnsupportedOnHost(_)),
            "expected UnsupportedOnHost, got {err:?}"
        );
        let message = err.to_string();
        assert!(
            message.contains(property),
            "error must name property `{property}`: {message}"
        );
        assert!(
            message.contains(&format!("systemd >= {required}")),
            "error must name requirement {required}: {message}"
        );
        assert!(
            message.contains(detected),
            "error must name detected version `{detected}`: {message}"
        );
    }

    /// Expected `--expand-environment=no` treatment for a version-matrix row.
    #[derive(Debug, Clone, Copy)]
    enum R11ExpandExpect {
        /// No wrapped word may contain the `expand-environment` substring
        /// (the original v241/v242 assertion shape).
        AbsentContains,
        /// The exact flag word must be absent (the original v244 shape).
        AbsentExact,
        /// The exact flag word must be present (the original v254 shape).
        PresentExact,
    }

    /// Outcome of one version-gating matrix row: a closed fail naming the
    /// property/requirement/detected version, or a successful wrap with the
    /// stated expand-flag expectation.
    #[derive(Debug, Clone, Copy)]
    enum R11MatrixOutcome {
        Reject {
            property: &'static str,
            required: u32,
            detected: &'static str,
        },
        Ok(R11ExpandExpect),
    }

    /// Assert one `--property=<key>=<value>` word is present.
    fn r11_assert_property_word(words: &[String], key: &str, value: &str) {
        let needle = format!("--property={key}={value}");
        assert!(
            words.contains(&needle),
            "missing property word `{needle}`: {words:?}"
        );
    }

    /// Assert the expand-flag treatment encoded by `expect`; `tag` is the
    /// short version label used in diagnostics (e.g. `"241"`).
    fn r11_assert_expand(words: &[String], expect: R11ExpandExpect, tag: &str) {
        match expect {
            R11ExpandExpect::AbsentContains => assert!(
                !words.iter().any(|word| word.contains("expand-environment")),
                "systemd {tag} must not receive --expand-environment=no: {words:?}"
            ),
            R11ExpandExpect::AbsentExact => assert!(
                !words.iter().any(|word| word == "--expand-environment=no"),
                "systemd {tag} (< 254) must not emit the expand flag: {words:?}"
            ),
            R11ExpandExpect::PresentExact => assert!(
                words.iter().any(|word| word == "--expand-environment=no"),
                "systemd {tag} must emit --expand-environment=no: {words:?}"
            ),
        }
    }

    /// The shared `r11_wrap` call always appends the inner `bwrap` program
    /// word and the single `--version` argument after the systemd prefix's
    /// `--` separator.
    fn r11_assert_bwrap_tail(words: &[String]) {
        let dashdash = words
            .iter()
            .position(|word| word == "--")
            .expect("prefix ends with --");
        assert_eq!(words[dashdash + 1], "bwrap");
        assert_eq!(words[dashdash + 2], "--version");
    }

    /// Shared body for the R11 F6 version-gating matrix rows: build the
    /// version-stamped stub and cgroup plan, wrap, and apply the row's exact
    /// reject/accept expectations (the same assertions as the original named
    /// tests).
    fn r11_run_matrix_row(
        label: &str,
        version_line: &str,
        tag: &str,
        scope: &str,
        properties: &[(&str, &str)],
        outcome: R11MatrixOutcome,
        expect_message: &str,
    ) {
        let scratch = r11_gate_scratch(label);
        let stub = r11_version_stub(&scratch.root.join("bin"), version_line);
        let backend = r11_backend(&stub);
        let env = BTreeMap::new();
        let cg = r11_cg(scope, properties);
        let mut pins = Vec::new();
        match outcome {
            R11MatrixOutcome::Reject {
                property,
                required,
                detected,
            } => {
                let err = r11_wrap(&backend, &cg, &env, &mut pins).expect_err(expect_message);
                r11_assert_unsupported(&err, property, required, detected);
            }
            R11MatrixOutcome::Ok(expand) => {
                let (program, wrapped) =
                    r11_wrap(&backend, &cg, &env, &mut pins).expect(expect_message);
                assert_eq!(program, fs::canonicalize(&stub).expect("canonical stub"));
                let words = r11_words(&wrapped);
                for (key, value) in properties {
                    r11_assert_property_word(&words, key, value);
                }
                r11_assert_expand(&words, expand, tag);
                r11_assert_bwrap_tail(&words);
            }
        }
    }

    /// Emit one named `#[test]` per R11 F6 matrix row. Each row is one
    /// coherent data case `name => (label, version line, tag, scope,
    /// properties, outcome, expect message)`; the shared runner body stays
    /// normally formatted in `r11_run_matrix_row`.
    macro_rules! r11_version_matrix {
        (
            $(
                $name:ident => (
                    $label:literal, $version:literal, $tag:literal, $scope:literal,
                    $props:expr, $outcome:expr, $expect:literal $(,)?
                );
            )*
        ) => {
            $(
                #[test]
                fn $name() {
                    r11_run_matrix_row(
                        $label,
                        $version,
                        $tag,
                        $scope,
                        $props,
                        $outcome,
                        $expect,
                    );
                }
            )*
        };
    }

    r11_version_matrix! {
        r11_f6_v241_ungated_properties_wrap_ok_without_expand_flag => (
            "v241-ungated", "systemd 241 (241)", "241", "r11-f6-v241-ungated",
            &[("MemoryMax", "100M"), ("TasksMax", "10")],
            R11MatrixOutcome::Ok(R11ExpandExpect::AbsentContains),
            "ungated properties on systemd 241 must wrap",
        );
        r11_f6_v241_cpu_quota_period_rejected_naming_242_and_241 => (
            "v241-cpu-period", "systemd 241 (241)", "241", "r11-f6-v241-cpu-period",
            &[("CPUQuotaPeriodSec", "100000us")],
            R11MatrixOutcome::Reject { property: "CPUQuotaPeriodSec", required: 242, detected: "systemd 241" },
            "CPUQuotaPeriodSec on systemd 241 must fail closed",
        );
        r11_f6_v241_runtime_max_rejected_naming_244_and_241 => (
            "v241-wall", "systemd 241 (241)", "241", "r11-f6-v241-wall",
            &[("RuntimeMaxSec", "3600s")],
            R11MatrixOutcome::Reject { property: "RuntimeMaxSec", required: 244, detected: "systemd 241" },
            "RuntimeMaxSec on systemd 241 must fail closed",
        );
        r11_f6_v243_runtime_max_still_rejected => (
            "v243-wall", "systemd 243.7", "243", "r11-f6-v243-wall",
            &[("RuntimeMaxSec", "3600s")],
            R11MatrixOutcome::Reject { property: "RuntimeMaxSec", required: 244, detected: "systemd 243" },
            "RuntimeMaxSec on systemd 243 must fail (needs 244)",
        );
        r11_f6_v244_both_gated_properties_ok_without_expand_flag => (
            "v244", "systemd 244", "244", "r11-f6-v244-both",
            &[("CPUQuotaPeriodSec", "100000us"), ("RuntimeMaxSec", "3600s")],
            R11MatrixOutcome::Ok(R11ExpandExpect::AbsentExact),
            "both gated properties on systemd 244 must be accepted",
        );
        r11_f6_v254_both_gated_properties_ok_with_expand_flag => (
            "v254", "systemd 254", "254", "r11-f6-v254-both",
            &[("CPUQuotaPeriodSec", "100000us"), ("RuntimeMaxSec", "3600s")],
            R11MatrixOutcome::Ok(R11ExpandExpect::PresentExact),
            "both gated properties on systemd 254 must be accepted",
        );
    }

    #[test]
    fn r11_f6_v242_cpu_period_ok_but_runtime_max_rejected() {
        let scratch = r11_gate_scratch("v242");
        let stub = r11_version_stub(&scratch.root.join("bin"), "systemd 242");
        let backend = r11_backend(&stub);
        let env = BTreeMap::new();

        // Phase 1: CPUQuotaPeriodSec (gate introduced in systemd 242) is
        // accepted and emitted as a property word; the 254-only expand flag
        // must still be absent by substring.
        let cpu_cg = r11_cg("r11-f6-v242-cpu", &[("CPUQuotaPeriodSec", "100000us")]);
        let mut pins = Vec::new();
        let (_program, wrapped) = r11_wrap(&backend, &cpu_cg, &env, &mut pins)
            .expect("CPUQuotaPeriodSec on systemd 242 must be accepted");
        let words = r11_words(&wrapped);
        r11_assert_property_word(&words, "CPUQuotaPeriodSec", "100000us");
        r11_assert_expand(&words, R11ExpandExpect::AbsentContains, "242");

        // Phase 2: RuntimeMaxSec needs 244, so the same v242 stub must fail
        // closed naming requirement 244 and the detected `systemd 242`.
        let wall_cg = r11_cg("r11-f6-v242-wall", &[("RuntimeMaxSec", "3600s")]);
        let mut pins = Vec::new();
        let err = r11_wrap(&backend, &wall_cg, &env, &mut pins)
            .expect_err("RuntimeMaxSec on systemd 242 must still fail (needs 244)");
        r11_assert_unsupported(&err, "RuntimeMaxSec", 244, "systemd 242");
    }

    #[test]
    fn r11_f6_missing_absolute_launcher_with_gated_property_fails_closed_and_uncached() {
        let scratch = r11_gate_scratch("missing-abs");
        let missing = scratch.root.join("absent-systemd-run");
        let backend = r11_backend(&missing);
        let env = BTreeMap::new();
        let cg = r11_cg("r11-f6-missing", &[("CPUQuotaPeriodSec", "100000us")]);
        let mut pins = Vec::new();
        let err = r11_wrap(&backend, &cg, &env, &mut pins)
            .expect_err("a missing absolute launcher with a gated property must fail");
        r11_assert_unsupported(&err, "CPUQuotaPeriodSec", 242, "unprobed or unparseable");

        // `try_for_path` short-circuits before cache insertion: no key for
        // the un-stat-able path may exist.
        assert_cache_has_no_path(&missing, "missing launcher must not get a cache entry");
    }

    #[test]
    fn r11_f6_unparseable_stub_with_gated_property_fails_closed() {
        let scratch = r11_gate_scratch("bad-output");
        let stub = r11_version_stub(&scratch.root.join("bin"), "not-a-version-line");
        let backend = r11_backend(&stub);
        let env = BTreeMap::new();
        let cg = r11_cg("r11-f6-bad-output", &[("RuntimeMaxSec", "3600s")]);
        let mut pins = Vec::new();
        let err = r11_wrap(&backend, &cg, &env, &mut pins)
            .expect_err("an unparseable version with a gated property must fail");
        r11_assert_unsupported(&err, "RuntimeMaxSec", 244, "unprobed or unparseable");

        // The unparseable verdict is cached as `None` for the stub identity.
        assert_cache_verdict(&stub, None, "unparseable probe must cache None");
    }

    #[test]
    fn r12_p1_transient_spawn_failure_is_not_cached_and_reprobes_after_release() {
        // Codex R12 P1-3 regression: a TRANSIENT spawn failure must not be
        // inserted into SYSTEMD_VERSION_PROBE_CACHE. Hold a v255 stub open for
        // writing: on Linux the kernel denies execve of a file with an active
        // writer with ETXTBSY (deterministic, unlike the write+exec race), so
        // all 8 bounded retries exhaust and the probe is Transient. The first
        // gated wrap fails closed as "unprobed or unparseable" and leaves no
        // cache key. Closing the writer leaves the file identity/mtime unchanged
        // (the cache key is identical) but the next wrap re-probes, succeeds,
        // and caches Authoritative(Some(255)) — with no cache clearing.
        let scratch = r11_gate_scratch("r12-transient");
        let stub = r11_version_stub(&scratch.root.join("bin"), "systemd 255.4-1");
        let canonical_stub = fs::canonicalize(&stub).expect("canonical stub path");
        let backend = r11_backend(&stub);
        let env = BTreeMap::new();
        let cg = r11_cg("r12-p1-transient", &[("RuntimeMaxSec", "3600s")]);
        let mut pins = Vec::new();

        let writer = fs::OpenOptions::new()
            .write(true)
            .open(&stub)
            .expect("hold the v255 stub open for writing");

        let err = r11_wrap(&backend, &cg, &env, &mut pins)
            .expect_err("RuntimeMaxSec gate must fail while the stub is un-spawnable");
        r11_assert_unsupported(&err, "RuntimeMaxSec", 244, "unprobed or unparseable");

        assert_cache_has_no_path(
            &canonical_stub,
            "a transient spawn failure must not be cached",
        );
        drop(writer);

        let (_program, wrapped) = r11_wrap(&backend, &cg, &env, &mut pins)
            .expect("the v255 stub must wrap RuntimeMaxSec after the writer is released");
        let words = r11_words(&wrapped);
        r11_assert_property_word(&words, "RuntimeMaxSec", "3600s");
        assert_cache_verdict(
            &canonical_stub,
            Some(255),
            "the recovered authoritative v255 probe must be cached",
        );
        println!("R12_P1_TRANSIENT_CACHE_OK");
    }

    #[test]
    fn r11_f6_wrap_shifts_pinned_argv_indices_by_prefix_offset() {
        let scratch = r11_gate_scratch("pin-shift");
        let stub = r11_version_stub(&scratch.root.join("bin"), "systemd 241 (241)");
        let backend = r11_backend(&stub);
        let env = BTreeMap::new();
        let cg = r11_cg("r11-f6-pin-shift", &[]);
        let mut pins = vec![r11_mask_pin(
            scratch.root.join("mask"),
            PathBuf::from("/etc/secret"),
            1,
            2,
            Some(7),
        )];
        let (_program, wrapped) = r11_wrap(&backend, &cg, &env, &mut pins)
            .expect("empty-property wrap with a pin must succeed");
        // bwrap_args is the single `--version` word, so the prefix offset is
        // `wrapped.len() - 1` (prefix words + the bwrap program word).
        let offset = wrapped.len() - 1;
        assert_eq!(
            pins[0].argv_index,
            Some(7 + offset),
            "pin index must shift by the systemd prefix offset {offset}"
        );

        // The standalone shift helper saturates at usize::MAX.
        let mut overflow = vec![r11_mask_pin(
            PathBuf::from("/x"),
            PathBuf::from("/y"),
            0,
            0,
            Some(usize::MAX),
        )];
        shift_pinned_indices(&mut overflow, 8);
        assert_eq!(overflow[0].argv_index, Some(usize::MAX));
    }

    #[test]
    fn r11_f6_real_host_systemd_241_gates_cpu_and_wall_but_allows_ungated() {
        // Skip-safe: this proof is specific to the n252 host's systemd 241.
        // On a host with a newer systemd the gate expectations differ, so the
        // test returns cleanly instead of asserting the 241 verdicts.
        let real = Path::new("/usr/bin/systemd-run");
        let output = match std::process::Command::new(real)
            .arg("--version")
            .env_clear()
            .output()
        {
            Ok(output) if output.status.success() => output,
            _ => {
                eprintln!(
                    "skipping r11_f6_real_host_systemd_241: /usr/bin/systemd-run unavailable"
                );
                return;
            }
        };
        let major = super::parse_systemd_major_version(&output.stdout);
        if major != Some(241) {
            eprintln!(
                "skipping r11_f6_real_host_systemd_241: host systemd major is {major:?}, not 241"
            );
            return;
        }

        let backend = r11_backend(real);
        let env = BTreeMap::new();

        let cpu_cg = r11_cg("r11-f6-real-241-cpu", &[("CPUQuotaPeriodSec", "100000us")]);
        let mut pins = Vec::new();
        let err = r11_wrap(&backend, &cpu_cg, &env, &mut pins)
            .expect_err("real systemd 241 must reject CPUQuotaPeriodSec");
        r11_assert_unsupported(&err, "CPUQuotaPeriodSec", 242, "systemd 241");

        let wall_cg = r11_cg("r11-f6-real-241-wall", &[("RuntimeMaxSec", "3600s")]);
        let mut pins = Vec::new();
        let err = r11_wrap(&backend, &wall_cg, &env, &mut pins)
            .expect_err("real systemd 241 must reject RuntimeMaxSec");
        r11_assert_unsupported(&err, "RuntimeMaxSec", 244, "systemd 241");

        let plain_cg = r11_cg("r11-f6-real-241-plain", &[("MemoryMax", "100M")]);
        let mut pins = Vec::new();
        let (_program, wrapped) = r11_wrap(&backend, &plain_cg, &env, &mut pins)
            .expect("real systemd 241 must accept ungated MemoryMax");
        let words = r11_words(&wrapped);
        assert!(
            !words.iter().any(|word| word == "--expand-environment=no"),
            "real systemd 241 must omit the expand flag: {words:?}"
        );
    }
}

#[cfg(all(test, unix))]
mod r5_p1_5_exemption_predicate_tests {
    // Exhaustive truth table for the Codex R5 P1-5 narrow FHS exemption
    // shape. The integration test `r5_p1_5_canonical_same_path_etc_robind_try_
    // is_the_only_exempt_shape` pins the plan-level argv/record consequence;
    // this module owns the predicate contract itself so it stays hermetic on
    // hosts whose real `/etc` tree contains searchable-but-unreadable dirs.
    use std::path::{Path, PathBuf};

    use crate::profile::{MountSpec, normalize_abs_path};

    use super::{FHS_AUDIT_ROOTS, fhs_canonical_same_path_exempt};

    fn normalized(lexical: &str) -> std::path::PathBuf {
        normalize_abs_path(Path::new(lexical)).expect("absolute fixture path normalizes")
    }

    #[test]
    fn every_canonical_fhs_root_is_exempt_for_both_read_only_shapes() {
        for root in FHS_AUDIT_ROOTS {
            let path = normalized(root);
            let binds = [
                MountSpec::RoBind {
                    src: path.clone(),
                    dst: path.clone(),
                },
                MountSpec::RoBindTry {
                    src: path.clone(),
                    dst: path.clone(),
                },
            ];
            for mount in &binds {
                assert!(
                    fhs_canonical_same_path_exempt(mount, &path, &path),
                    "canonical same-path {root} must be exempt for {mount:?}"
                );
            }
        }
        assert_eq!(FHS_AUDIT_ROOTS.len(), 8);
    }

    /// Mount shapes exercised by the negative exemption rows.
    #[derive(Debug, Clone, Copy)]
    enum ExemptionShape {
        RoBind,
        RoBindTry,
        RwBind,
    }

    impl ExemptionShape {
        /// Build the corresponding [`MountSpec`] with the row's src/dst.
        fn mount(self, src: PathBuf, dst: PathBuf) -> MountSpec {
            match self {
                ExemptionShape::RoBind => MountSpec::RoBind { src, dst },
                ExemptionShape::RoBindTry => MountSpec::RoBindTry { src, dst },
                ExemptionShape::RwBind => MountSpec::RwBind { src, dst },
            }
        }
    }

    /// Run one predicate row over every requested mount shape and assert the
    /// exact exemption verdict. `lexical_src`/`lexical_dst` go through the
    /// same absolute-path normalization as the original fixtures.
    fn assert_exemption_row(
        lexical_src: &str,
        lexical_dst: &str,
        shapes: &[ExemptionShape],
        expected: bool,
    ) {
        let src = normalized(lexical_src);
        let dst = normalized(lexical_dst);
        for shape in shapes {
            let mount = shape.mount(src.clone(), dst.clone());
            assert_eq!(
                fhs_canonical_same_path_exempt(&mount, &src, &dst),
                expected,
                "exemption row src={lexical_src} dst={lexical_dst} shape={shape:?} \
                 expected={expected} mount={mount:?}"
            );
        }
    }

    #[test]
    fn read_write_bind_of_fhs_root_is_not_exempt() {
        // A writable bind of a canonical FHS root never qualifies for the
        // read-only narrow exemption.
        assert_exemption_row("/etc", "/etc", &[ExemptionShape::RwBind], false);
    }

    #[test]
    fn relocated_read_only_fhs_bind_is_not_exempt() {
        // Relocation breaks the canonical same-path identity, so both
        // read-only bind shapes must run the full socket audit.
        assert_exemption_row(
            "/etc",
            "/sandbox/etc",
            &[ExemptionShape::RoBind, ExemptionShape::RoBindTry],
            false,
        );
    }

    #[test]
    fn same_path_non_fhs_root_is_not_exempt() {
        // Same-path alone is insufficient: the root must be one of the eight
        // canonical FHS audit roots.
        assert_exemption_row(
            "/opt/spawn-agent",
            "/opt/spawn-agent",
            &[ExemptionShape::RoBindTry],
            false,
        );
    }

    #[test]
    fn component_prefix_lookalike_etc2_is_not_exempt() {
        // Path equality is component-wise: `/etc2` must not match `/etc`.
        assert_exemption_row("/etc2", "/etc2", &[ExemptionShape::RoBindTry], false);
    }
}

#[cfg(all(test, unix))]
mod audit101_bwrap_probe_tests {
    use super::m_slim_support;
    use super::{has_trampoline_fd_err, parse_trampoline_exec_errno, probe_systemd_major_version};
    use std::collections::BTreeMap;
    use std::fs;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn p1_10_parse_trampoline_exec_errno_sentinel() {
        assert_eq!(
            parse_trampoline_exec_errno(b"prefix\nSPAWN_TRAMPOLINE_EXEC_ERR=tok:2\n", "tok"),
            Some(2)
        );
        assert_eq!(
            parse_trampoline_exec_errno(b"SPAWN_TRAMPOLINE_EXEC_ERR=tok:13\n", "tok"),
            Some(13)
        );
        assert_eq!(parse_trampoline_exec_errno(b"plain error\n", "tok"), None);
        // Unauthenticated/wrong-token/zero-errno lines are rejected.
        assert_eq!(
            parse_trampoline_exec_errno(b"SPAWN_TRAMPOLINE_EXEC_ERR=2\n", "tok"),
            None
        );
        assert_eq!(
            parse_trampoline_exec_errno(b"SPAWN_TRAMPOLINE_EXEC_ERR=other:2\n", "tok"),
            None
        );
        assert_eq!(
            parse_trampoline_exec_errno(b"SPAWN_TRAMPOLINE_EXEC_ERR=tok:0\n", "tok"),
            None
        );
        assert!(has_trampoline_fd_err(
            b"SPAWN_TRAMPOLINE_FD_ERR=tok:no_fd_source\n",
            "tok"
        ));
        assert!(!has_trampoline_fd_err(
            b"SPAWN_TRAMPOLINE_FD_ERR=other:no_fd_source\n",
            "tok"
        ));
    }

    #[test]
    fn p1_10_authenticated_enoent_sentinel_probe_is_transient_and_uncached() {
        // Force the real fd-guard trampoline by holding an inherited fd > 2;
        // a missing absolute program makes the trampoline emit its
        // token-authenticated ENOENT sentinel on exit 127.
        let fd = fs::File::open("/etc/hostname").expect("open fixture file");
        let inherited = rustix::io::dup(&fd).expect("dup inherited fd");
        assert!(inherited.as_raw_fd() > 2);
        let root = m_slim_support::unique_scratch_dir("a101", "enobt");
        let missing = root.join("missing-systemd-run");
        let env = BTreeMap::new();
        assert_eq!(
            probe_systemd_major_version(&missing, &env),
            None,
            "authenticated ENOENT sentinel must be transient (None)"
        );
        m_slim_support::assert_cache_has_no_path(
            &missing,
            "ENOENT sentinel must not insert a cached Authoritative(None)",
        );
        drop(inherited);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn p1_7_forged_guest_sentinel_is_not_treated_as_trampoline_failure() {
        let fd = fs::File::open("/etc/hostname").expect("open fixture file");
        let inherited = rustix::io::dup(&fd).expect("dup inherited fd");
        assert!(inherited.as_raw_fd() > 2);
        let root = m_slim_support::unique_scratch_dir("a101", "forged");
        let stub = root.join("systemd-run");
        fs::write(
            &stub,
            "#!/bin/sh\nprintf 'SPAWN_TRAMPOLINE_EXEC_ERR=2\n' >&2\nexit 0\n",
        )
        .expect("write forged-sentinel stub");
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).expect("chmod stub");
        let env = BTreeMap::new();
        // Exit 0 guest output is authoritative (not a transient spawn error).
        assert_eq!(probe_systemd_major_version(&stub, &env), None);
        m_slim_support::assert_cache_verdict(
            &stub,
            None,
            "forged guest sentinel with exit 0 must be cached authoritative output",
        );
        drop(inherited);
        let _ = fs::remove_dir_all(&root);
    }
}
