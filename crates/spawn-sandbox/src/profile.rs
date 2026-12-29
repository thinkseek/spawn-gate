//! Sandbox profiles, mount specs, environment policies, and Spawn presets.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::backend::SandboxError;
use crate::isolation::{
    IsolationPolicy, LandlockPolicy, NetworkPolicy, SeccompProfile, SocketMaskPolicy,
    UserNamespacePolicy,
};
use crate::limits::ResourceLimits;

/// Workload category configured by a [`SandboxProfile`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SandboxKind {
    /// Interactive AI agent engine view (`agy`, `claude`, `codex`).
    Engine {
        /// Registered driver id.
        engine_id: String,
    },
    /// Gate build phase (`cargo build` / `vite build` of untrusted candidate).
    GateBuild,
    /// Gate black-box scenario execution.
    GateScenario,
    /// Deployment build sandbox (`scripts/sandbox.sh` replacement).
    DeployBuild,
}

/// One filesystem mount or masking entry inside the sandbox.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum MountSpec {
    /// Read-only bind mount (`--ro-bind src dst`).
    RoBind {
        /// Host path.
        src: PathBuf,
        /// Container path.
        dst: PathBuf,
    },
    /// Best-effort read-only bind mount (`--ro-bind-try src dst`).
    RoBindTry {
        /// Host path.
        src: PathBuf,
        /// Container path.
        dst: PathBuf,
    },
    /// Read-write bind mount (`--bind src dst`).
    RwBind {
        /// Host path.
        src: PathBuf,
        /// Container path.
        dst: PathBuf,
    },
    /// Ensure a directory exists inside the sandbox (`--dir dst`).
    Dir {
        /// Container directory path.
        dst: PathBuf,
    },
    /// Remount an existing sandbox mount read-only (`--remount-ro dst`).
    RemountRo {
        /// Container mount path to remount read-only.
        dst: PathBuf,
    },
    /// Empty private tmpfs (`--tmpfs dst`).
    Tmpfs {
        /// Container path.
        dst: PathBuf,
        /// Optional size cap in bytes (`--size`).
        size_bytes: Option<u64>,
    },
    /// Mask a host secret file with a private 0444 empty file (`--ro-bind empty_file dst`).
    MaskFile {
        /// Empty host regular file (never `/dev/null`).
        empty_file: PathBuf,
        /// Host secret file path to shadow.
        dst: PathBuf,
    },
    /// Allowlisted host Unix-domain socket bind (`--ro-bind src dst`).
    ///
    /// Unlike a generic read-only bind, the source must be a real Unix socket
    /// whose full ancestor chain is trusted (real directories, no symlinks,
    /// sound ownership/mode); the planner records a [`crate::backend::PinnedMount`]
    /// identity pin and re-verifies it before launch. This is the only way a
    /// host socket may reach a gate scenario when host-socket masking is on.
    UnixSocketBind {
        /// Host socket path (a real `S_IFSOCK` inode, identity-pinned).
        src: PathBuf,
        /// Target path inside the sandbox (typically the same absolute path).
        dst: PathBuf,
    },
    /// Private `/dev` (`--dev /dev`).
    Dev,
    /// Private `/proc` (`--proc /proc`).
    Proc,
    /// Symbolic link inside sandbox (`--symlink target link`).
    Symlink {
        /// Symlink target as raw path bytes (may be relative or non-UTF-8).
        target: PathBuf,
        /// Symlink destination inside sandbox.
        link: PathBuf,
    },
}

/// Environment whitelist and explicit overrides forwarded into the sandbox.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct EnvPolicy {
    /// Start from a cleared environment (`--clearenv`).
    pub clear_env: bool,
    /// Explicit key-value variables set inside the sandbox (`--setenv`).
    ///
    /// Values are native [`OsString`] so path-valued variables (for example
    /// `TMPDIR` or `RUSTUP_HOME` pointing at a tree whose name contains
    /// non-UTF-8 bytes) survive planning byte-for-byte; keys remain UTF-8
    /// environment names.
    pub vars: BTreeMap<String, OsString>,
    /// Variables explicitly removed from the sandbox (`--unsetenv`).
    #[serde(default)]
    pub unset_vars: Vec<String>,
    /// Keys explicitly permitted even if they match the generic `*TOKEN*`
    /// pattern (for example a non-secret `BUILD_TRACE_TOKEN` used as a
    /// label). This override can NEVER bypass the mandatory secret rules
    /// (database URLs, provider API keys, `*_SECRET` / `*_SECRET_*` such as
    /// `AWS_SECRET_ACCESS_KEY`, `*_AUTH_TOKEN` such as
    /// `ANTHROPIC_AUTH_TOKEN`, `SPAWN_SERVE_TOKEN`, the named provider
    /// tokens `GITHUB_TOKEN`/`GH_TOKEN`/`GITLAB_TOKEN`/`NPM_TOKEN`/
    /// `CARGO_REGISTRY_TOKEN`, the `*_SESSION_TOKEN`/`*_ACCESS_TOKEN`/
    /// `*_REFRESH_TOKEN`/`*_BEARER_TOKEN`/`*_API_TOKEN`/`*_PRIVATE_KEY`
    /// families, `*_PASSWORD`, `PGPASSWORD`); those are rejected before
    /// this set is consulted.
    pub explicit_safe_keys: BTreeSet<String>,
}

impl EnvPolicy {
    /// Validate that no secret or control-character-injected environment variable passes.
    ///
    /// Secret detection is two-tier:
    /// 1. Mandatory credential names ([`is_mandatory_secret_env`]) are always
    ///    rejected, regardless of [`EnvPolicy::explicit_safe_keys`].
    /// 2. Generic token-shaped names ([`is_generic_token_env`]) are rejected
    ///    unless the key is explicitly allow-listed.
    pub fn validate(&self) -> Result<(), SandboxError> {
        for key in &self.unset_vars {
            if key.is_empty() || key.contains('\0') || key.contains('=') {
                return Err(SandboxError::SecretEnvLeak { key: key.clone() });
            }
        }
        for (key, value) in &self.vars {
            if key.is_empty()
                || key.contains('\0')
                || key.contains('=')
                || value.as_os_str().as_encoded_bytes().contains(&0)
            {
                return Err(SandboxError::SecretEnvLeak { key: key.clone() });
            }
            // Mandatory rules run first and are un-bypassable: an explicit
            // safe-key entry must never smuggle a database URL or API key.
            if is_mandatory_secret_env(key) {
                return Err(SandboxError::SecretEnvLeak { key: key.clone() });
            }
            if is_generic_token_env(key) && !self.explicit_safe_keys.contains(key) {
                return Err(SandboxError::SecretEnvLeak { key: key.clone() });
            }
        }
        Ok(())
    }
}

/// Neutral non-credential token environment variables permitted to opt in
/// through [`EnvPolicy::explicit_safe_keys`]. Every other `*TOKEN*` name is
/// treated as a credential by [`is_mandatory_secret_env`] and cannot be
/// allowlisted.
pub const ALLOWLISTABLE_NEUTRAL_TOKEN_KEYS: &[&str] =
    &["BUILD_TRACE_TOKEN", "CI_TRACE_TOKEN", "SPAN_TRACE_TOKEN"];

/// Mandatory secret environment-name rules that no caller may override.
///
/// Covers database connection URLs (including the Spawn test database URL),
/// provider API keys, generic secret/password suffixes and infixes (so
/// `AWS_SECRET_ACCESS_KEY` matches `*_SECRET_*` as well as `MY_APP_SECRET`
/// matching `*_SECRET`), auth-token credential names (`ANTHROPIC_AUTH_TOKEN`
/// and every `*_AUTH_TOKEN`), the Spawn control-plane serve token,
/// PostgreSQL's password variable, the named CI/registry provider tokens
/// (`GITHUB_TOKEN`, `GH_TOKEN`, `GH_ENTERPRISE_TOKEN`, `GITLAB_TOKEN`,
/// `NPM_TOKEN`, `CARGO_REGISTRY_TOKEN`), and the credential-bearing token
/// suffix families (`*_SESSION_TOKEN` such as `AWS_SESSION_TOKEN`,
/// `*_ACCESS_TOKEN`, `*_REFRESH_TOKEN`, `*_BEARER_TOKEN`, `*_API_TOKEN`,
/// and `*_PRIVATE_KEY`). Matching is case-insensitive on the upper-cased
/// name. Because [`EnvPolicy::validate`] evaluates this tier before the
/// generic `*TOKEN*` / `explicit_safe_keys` tier, an entry in
/// [`EnvPolicy::explicit_safe_keys`] can never smuggle any of these through.
pub fn is_mandatory_secret_env(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    upper.contains("DATABASE_URL")
        || upper.ends_with("_API_KEY")
        // `*_SECRET` (e.g. `MY_APP_SECRET`) and `*_SECRET_*`
        // (e.g. `AWS_SECRET_ACCESS_KEY`, `SPAWN_VIEWER_SECRET_KEY`).
        || upper.contains("_SECRET")
        || upper.ends_with("_PASSWORD")
        || upper.contains("PGPASSWORD")
        // Credential-bearing auth tokens are mandatory even though they are
        // also generic `*TOKEN*` names: `ANTHROPIC_AUTH_TOKEN`,
        // `OPENAI_AUTH_TOKEN`, ...
        || upper.contains("AUTH_TOKEN")
        // The Spawn serve/control-plane token is a mandatory credential name.
        || upper == "SPAWN_SERVE_TOKEN"
        // P1-6 (Codex R3): named provider/CI/registry tokens are never
        // allowlistable through the generic token tier.
        || matches!(
            upper.as_str(),
            "GITHUB_TOKEN"
                | "GH_TOKEN"
                | "GH_ENTERPRISE_TOKEN"
                | "GITLAB_TOKEN"
                | "NPM_TOKEN"
                | "CARGO_REGISTRY_TOKEN"
        )
        // Credential-bearing token suffix families (case-insensitive).
        || upper.ends_with("_SESSION_TOKEN")
        || upper.ends_with("_ACCESS_TOKEN")
        || upper.ends_with("_REFRESH_TOKEN")
        || upper.ends_with("_BEARER_TOKEN")
        || upper.ends_with("_API_TOKEN")
        || upper.ends_with("_PRIVATE_KEY")
        // P1-5 (Codex R4): EVERY other `*TOKEN*` name is a mandatory credential
        // (HF_TOKEN, SLACK_BOT_TOKEN, ...); only the three named neutral trace
        // labels stay in the generic default-deny/allowlistable tier.
        || (upper.contains("TOKEN")
            && !ALLOWLISTABLE_NEUTRAL_TOKEN_KEYS.contains(&upper.as_str()))
}

/// Generic token-shaped names that are denied by default but may be explicitly
/// allow-listed when the value is known to be non-secret.
///
/// This tier is intentionally narrow in practice: every real provider
/// credential name (for example `GITHUB_TOKEN`, `GH_TOKEN`,
/// `AWS_SESSION_TOKEN`, or any `*_ACCESS_TOKEN`) is classified mandatory by
/// [`is_mandatory_secret_env`] and therefore CANNOT be allow-listed. The only
/// intended allowlistable fixture is a neutral build/trace label such as
/// `BUILD_TRACE_TOKEN`, whose value is a non-secret correlation identifier.
pub fn is_generic_token_env(key: &str) -> bool {
    key.to_ascii_uppercase().contains("TOKEN")
}

/// Append `entry` to `entries` unless an identical path is already present
/// (order-preserving deduplication by native [`OsStr`] bytes).
///
/// Codex R7 P2-7: an entry whose native bytes contain a colon is dropped.
/// `gate_build_path` joins entries with `:` into a single `PATH` value, so a
/// discovered rustup toolchain directory whose NAME contains `:` (for example
/// `rustup/toolchains/custom:debug/bin`, which can arise from a custom
/// toolchain label) would otherwise be split by every `PATH` consumer into two
/// bogus directories (`.../toolchains/custom` and `debug/bin`). Such an
/// entry cannot be represented in a colon-separated `PATH` and is omitted
/// rather than emitted corrupted; colon-free siblings such as
/// `toolchains/clean/bin` are still added by the glob. Explicit
/// caller-approved colon-bearing paths are rejected earlier by
/// `validate_approved_toolchain_path`.
fn append_path_entry(entries: &mut Vec<OsString>, entry: PathBuf) {
    if entry.as_os_str().as_encoded_bytes().contains(&b':') {
        return;
    }
    let entry_os = entry.into_os_string();
    if !entries
        .iter()
        .any(|existing| existing.as_os_str() == entry_os.as_os_str())
    {
        entries.push(entry_os);
    }
}

/// Build the deterministic `PATH` value for a [`SandboxProfile::gate_build`]
/// profile (Codex R5 P2-5).
///
/// For every approved toolchain path it adds:
/// - the path itself when its file name is exactly `bin` (an approved
///   `.cargo/bin` or toolchain `bin` directory);
/// - its parent directory when the approved path is an exact executable
///   inside a `bin` directory (for example approving
///   `.../.cargo/bin/cargo` exposes `.../.cargo/bin`);
/// - `<path>/bin` when the approved path is an existing directory containing
///   a `bin` subdirectory (`<dir>/bin`).
///
/// It then adds the pinned `rustup_home/bin` shim directory and every
/// existing `rustup_home/toolchains/*/bin` directory (sorted for
/// determinism), and finally the fixed system fallback
/// `/usr/local/bin:/usr/bin:/bin`. Missing directories are skipped so
/// synthetic fixture paths never produce nonexistent entries; duplicates are
/// removed while preserving first-seen order. Non-UTF-8 path bytes survive
/// via [`OsString`] joining with `:`.
pub(crate) fn gate_build_path(approved: &[PathBuf], rustup_home: &Path) -> OsString {
    let mut entries: Vec<OsString> = Vec::new();
    for path in approved {
        if path.file_name().is_some_and(|name| name == "bin") {
            append_path_entry(&mut entries, path.clone());
        }
        if let Some(parent) = path.parent()
            && parent.file_name().is_some_and(|name| name == "bin")
        {
            append_path_entry(&mut entries, parent.to_path_buf());
        }
        if path.is_dir() {
            let nested_bin = path.join("bin");
            if nested_bin.is_dir() {
                append_path_entry(&mut entries, nested_bin);
            }
        }
    }
    let rustup_bin = rustup_home.join("bin");
    if rustup_bin.is_dir() {
        append_path_entry(&mut entries, rustup_bin);
    }
    let toolchains_dir = rustup_home.join("toolchains");
    if let Ok(read_dir) = std::fs::read_dir(&toolchains_dir) {
        let mut toolchain_bins: Vec<PathBuf> = read_dir
            .flatten()
            .map(|entry| entry.path().join("bin"))
            .filter(|bin| bin.is_dir())
            .collect();
        toolchain_bins.sort();
        for bin in toolchain_bins {
            append_path_entry(&mut entries, bin);
        }
    }
    for fallback in ["/usr/local/bin", "/usr/bin", "/bin"] {
        append_path_entry(&mut entries, PathBuf::from(fallback));
    }
    let mut path_value = OsString::new();
    for (index, entry) in entries.iter().enumerate() {
        if index > 0 {
            path_value.push(":");
        }
        path_value.push(entry);
    }
    path_value
}

/// Complete declarative sandbox profile compiled by any [`SandboxBackend`](crate::SandboxBackend).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxProfile {
    /// Workload category.
    pub kind: SandboxKind,
    /// Scope/profile label.
    pub name: String,
    /// Working directory inside the sandbox (`--chdir`).
    ///
    /// `None` means the backend must not emit `--chdir` at all (the bwrap
    /// default `/` is then used); this is required for the host health probe,
    /// whose pre-refactor argv never changed directory.
    pub workdir: Option<PathBuf>,
    /// Ordered mount and masking specifications.
    pub mounts: Vec<MountSpec>,
    /// Environment policy.
    pub env: EnvPolicy,
    /// Isolation policy.
    pub isolation: IsolationPolicy,
    /// Resource limits.
    pub limits: ResourceLimits,
    /// Executable + arguments run inside the sandbox.
    pub command: Vec<String>,
}

impl SandboxProfile {
    /// Build a gate build profile (`scripts/rsi/gate.sh` & `scripts/sandbox.sh` unified).
    ///
    /// `host_home` is the operator's real `$HOME`. A private tmpfs is mounted
    /// over the lexically normalized home BEFORE any toolchain bind, so
    /// absolute-path reads of the real home (credentials, shell history,
    /// cloud/CLI config) cannot reach the candidate build. Only paths
    /// explicitly listed in `approved_toolchain_paths`, plus the pinned
    /// `rustup_home_ro` and `cargo_registry_ro` toolchain inputs, are
    /// restored as read-only binds AFTER the shield; every restored path is
    /// validated as an absolute lexical path that does not cross a known
    /// secret-store component.
    ///
    /// The preset only requests isolation flags the [`crate::bwrap::BwrapBackend`]
    /// actually compiles into argv (PID namespace, parent-death signal, user
    /// map, loopback net). Landlock, seccomp, host-socket masking, and
    /// non-dumpability are NOT silently claimed here: requesting them makes
    /// `BwrapBackend::plan` fail closed with
    /// [`SandboxError::UnsupportedOnHost`] until a backend enforces them.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::InvalidPath`] when `host_home` or any approved
    /// toolchain path is not an absolute lexical path, is `/`, contains `..`,
    /// or names a known secret store/file.
    pub fn gate_build(
        tree_rw: &Path,
        host_home: &Path,
        approved_toolchain_paths: &[PathBuf],
        cargo_registry_ro: &Path,
        rustup_home_ro: &Path,
        command: Vec<String>,
    ) -> Result<Self, SandboxError> {
        Self::gate_build_with_fhs(
            &default_fhs_roots(),
            tree_rw,
            host_home,
            approved_toolchain_paths,
            cargo_registry_ro,
            rustup_home_ro,
            command,
        )
    }

    /// Build a gate build profile with an explicit FHS root set.
    ///
    /// This is the test/alternative-layout entry point for
    /// [`SandboxProfile::gate_build`]: pass controlled synthetic root trees
    /// (one directory per FHS root, e.g. `…/fhs/usr`, `…/fhs/etc`) so the
    /// plan-time recursive socket audit is fully host-independent. Pass
    /// [`default_fhs_roots`] (or the empty slice, which the caller maps to the
    /// defaults) for the production eight-root layout.
    ///
    /// All other validation and mount ordering is identical to
    /// [`SandboxProfile::gate_build`].
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::InvalidPath`] when an FHS root, `host_home`,
    /// any approved toolchain path, or the workspace is not an absolute
    /// lexical path, is `/`, contains `..`, or names a known secret store/file.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_build_with_fhs(
        fhs_roots: &[PathBuf],
        tree_rw: &Path,
        host_home: &Path,
        approved_toolchain_paths: &[PathBuf],
        cargo_registry_ro: &Path,
        rustup_home_ro: &Path,
        command: Vec<String>,
    ) -> Result<Self, SandboxError> {
        let home = validate_host_home(host_home)?;
        let tree = validate_workspace_path(tree_rw, &home)?;
        let mut approved = Vec::with_capacity(approved_toolchain_paths.len());
        for path in approved_toolchain_paths {
            approved.push(validate_approved_toolchain_path(path, &home)?);
        }
        let rustup_home = validate_approved_toolchain_path(rustup_home_ro, &home)?;
        let cargo_registry = validate_approved_toolchain_path(cargo_registry_ro, &home)?;

        let mut vars = BTreeMap::new();
        // The sandbox HOME is a fresh private directory, never the shielded
        // host home; toolchain variables point at the approved read-only binds.
        vars.insert("HOME".to_string(), OsString::from("/tmp/spawn-home"));
        vars.insert("TMPDIR".to_string(), OsString::from("/tmp"));
        vars.insert("CARGO_HOME".to_string(), OsString::from("/tmp/cargo-home"));
        vars.insert("CARGO_NET_OFFLINE".to_string(), OsString::from("true"));
        // Native OsString: a non-UTF-8 rustup home must reach the sandbox
        // without a lossy `display().to_string()` round-trip (P2-3).
        vars.insert(
            "RUSTUP_HOME".to_string(),
            rustup_home.clone().into_os_string(),
        );
        vars.insert("LANG".to_string(), OsString::from("C.UTF-8"));
        // Codex R5 P2-5: `EnvPolicy::clear_env` below removes the inherited
        // PATH, so without an explicit deterministic PATH the bare `cargo`
        // invoked by gate commands cannot resolve on rustup-only hosts (where
        // cargo lives in `~/.cargo/bin` or a rustup toolchain `bin`). Build
        // PATH from the approved toolchain directories plus the pinned rustup
        // home and the fixed system fallback, deduplicated in order.
        vars.insert("PATH".to_string(), gate_build_path(&approved, &rustup_home));

        let mut mounts = fhs_read_only_mounts_for(fhs_roots)?;
        mounts.push(MountSpec::Dev);
        mounts.push(MountSpec::Proc);
        // Private tmpfs shields over every host runtime directory that
        // can carry pathname Unix sockets or stray temp files. All four
        // are emitted BEFORE the workspace, approved-toolchain, and
        // pg-socket binds; a later bind of a subdirectory (for example a
        // workspace under `/tmp` or the one PG socket file) stacks on the
        // empty shield and re-exposes only that path. `/var/run` is a
        // symlink to `/run` on typical Linux hosts and is shielded by
        // name as well.
        mounts.push(MountSpec::Tmpfs {
            dst: PathBuf::from("/tmp"),
            size_bytes: None,
        });
        mounts.push(MountSpec::Tmpfs {
            dst: PathBuf::from("/var/tmp"),
            size_bytes: None,
        });
        mounts.push(MountSpec::Tmpfs {
            dst: PathBuf::from("/run"),
            size_bytes: None,
        });
        mounts.push(MountSpec::Tmpfs {
            dst: PathBuf::from("/var/run"),
            size_bytes: None,
        });
        // Shield the real host home first; every home-restoring bind
        // below is stacked on top of this private tmpfs.
        mounts.push(MountSpec::Tmpfs {
            dst: home.clone(),
            size_bytes: None,
        });
        for path in &approved {
            mounts.push(MountSpec::RoBind {
                src: path.clone(),
                dst: path.clone(),
            });
        }
        mounts.push(MountSpec::RoBind {
            src: rustup_home.clone(),
            dst: rustup_home,
        });
        mounts.push(MountSpec::RoBind {
            src: cargo_registry,
            dst: PathBuf::from("/tmp/cargo-home/registry"),
        });
        mounts.push(MountSpec::RwBind {
            src: tree.clone(),
            dst: tree.clone(),
        });

        // Gate builds get real host-socket masking: the planner audits every
        // mounted tree for unallowlisted sockets and refuses wholesale `/`
        // binds, while the FHS read-only set below supplies the system dirs
        // without exposing `/run`/`/tmp`/`/var` sockets.
        let mut isolation = enforced_bwrap_isolation(NetworkPolicy::LoopbackOnly);
        isolation.socket_mask = SocketMaskPolicy {
            mask_host_sockets: true,
            allow_sockets: Vec::new(),
        };

        Ok(Self {
            kind: SandboxKind::GateBuild,
            name: "spawn-gate-build".to_string(),
            workdir: Some(tree),
            mounts,
            env: EnvPolicy {
                clear_env: true,
                vars,
                unset_vars: Vec::new(),
                explicit_safe_keys: BTreeSet::new(),
            },
            isolation,
            limits: ResourceLimits::default(),
            command,
        })
    }

    /// Build a gate black-box scenario profile, optionally exposing only the
    /// test database Unix socket and delegating a cgroup subtree (objective 029).
    ///
    /// As with [`SandboxProfile::gate_build`], `host_home` is shielded by a
    /// private tmpfs before any explicitly approved toolchain read-only bind.
    /// The PostgreSQL socket (when provided) is bound afterwards as the sole
    /// host socket reachable from the scenario.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::InvalidPath`] for an invalid `host_home`,
    /// approved path, workspace, or PG socket path.
    pub fn gate_scenario(
        tree_rw: &Path,
        host_home: &Path,
        approved_toolchain_paths: &[PathBuf],
        pg_socket: Option<&Path>,
        delegate_cgroup_subtree: Option<String>,
        command: Vec<String>,
    ) -> Result<Self, SandboxError> {
        Self::gate_scenario_with_fhs(
            &default_fhs_roots(),
            tree_rw,
            host_home,
            approved_toolchain_paths,
            pg_socket,
            delegate_cgroup_subtree,
            command,
        )
    }

    /// Build a gate scenario profile with an explicit FHS root set.
    ///
    /// Test/alternative-layout counterpart of [`SandboxProfile::gate_scenario`];
    /// see [`SandboxProfile::gate_build_with_fhs`] for the fixture contract.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::InvalidPath`] for an invalid FHS root,
    /// `host_home`, approved path, workspace, or PG socket path.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_scenario_with_fhs(
        fhs_roots: &[PathBuf],
        tree_rw: &Path,
        host_home: &Path,
        approved_toolchain_paths: &[PathBuf],
        pg_socket: Option<&Path>,
        delegate_cgroup_subtree: Option<String>,
        command: Vec<String>,
    ) -> Result<Self, SandboxError> {
        let home = validate_host_home(host_home)?;
        let tree = validate_workspace_path(tree_rw, &home)?;
        let approved: Vec<PathBuf> = approved_toolchain_paths
            .iter()
            .map(|path| validate_approved_toolchain_path(path, &home))
            .collect::<Result<Vec<_>, _>>()?;
        let pg_socket = pg_socket.map(validate_pg_socket_path).transpose()?;

        let mut mounts = fhs_read_only_mounts_for(fhs_roots)?;
        mounts.push(MountSpec::Dev);
        mounts.push(MountSpec::Proc);
        // Runtime-directory shields (see `gate_build`): hide every host
        // pathname Unix socket under `/tmp`, `/var/tmp`, `/run`, and
        // `/var/run` before any workspace/toolchain/PG bind restores a
        // single sub-path.
        mounts.push(MountSpec::Tmpfs {
            dst: PathBuf::from("/tmp"),
            size_bytes: None,
        });
        mounts.push(MountSpec::Tmpfs {
            dst: PathBuf::from("/var/tmp"),
            size_bytes: None,
        });
        mounts.push(MountSpec::Tmpfs {
            dst: PathBuf::from("/run"),
            size_bytes: None,
        });
        mounts.push(MountSpec::Tmpfs {
            dst: PathBuf::from("/var/run"),
            size_bytes: None,
        });
        // Shield the real host home before any approved home restore.
        mounts.push(MountSpec::Tmpfs {
            dst: home,
            size_bytes: None,
        });
        for normalized in &approved {
            mounts.push(MountSpec::RoBind {
                src: normalized.clone(),
                dst: normalized.clone(),
            });
        }
        mounts.push(MountSpec::RwBind {
            src: tree.clone(),
            dst: tree.clone(),
        });
        if let Some(sock) = &pg_socket {
            // Typed, identity-pinned socket bind; the planner re-validates
            // the socket and its trusted ancestor chain at plan time.
            mounts.push(MountSpec::UnixSocketBind {
                src: sock.clone(),
                dst: sock.clone(),
            });
        }

        let mut vars = BTreeMap::new();
        vars.insert("HOME".to_string(), OsString::from("/tmp/spawn-home"));
        vars.insert("TMPDIR".to_string(), OsString::from("/tmp"));
        vars.insert("LC_ALL".to_string(), OsString::from("C"));

        let mut isolation = enforced_bwrap_isolation(NetworkPolicy::LoopbackOnly);
        isolation.socket_mask = SocketMaskPolicy {
            mask_host_sockets: true,
            allow_sockets: pg_socket.iter().cloned().collect(),
        };

        Ok(Self {
            kind: SandboxKind::GateScenario,
            name: "spawn-gate-scenario".to_string(),
            workdir: Some(tree),
            mounts,
            env: EnvPolicy {
                clear_env: true,
                vars,
                unset_vars: Vec::new(),
                explicit_safe_keys: BTreeSet::new(),
            },
            isolation,
            limits: ResourceLimits {
                delegate_cgroup_subtree,
                ..ResourceLimits::default()
            },
            command,
        })
    }

    /// Build a live agent engine view profile (`engine_view` replacement / unification).
    pub fn engine_view(
        engine_id: impl Into<String>,
        workspace_rw: &Path,
        masked_dirs: &[PathBuf],
        masked_files: &[(PathBuf, PathBuf)],
        command: Vec<String>,
    ) -> Self {
        let mut mounts = vec![
            MountSpec::RoBind {
                src: PathBuf::from("/"),
                dst: PathBuf::from("/"),
            },
            MountSpec::Dev,
            MountSpec::Proc,
        ];
        for dir in masked_dirs {
            mounts.push(MountSpec::Tmpfs {
                dst: dir.clone(),
                size_bytes: None,
            });
        }
        for (empty_file, secret_file) in masked_files {
            mounts.push(MountSpec::MaskFile {
                empty_file: empty_file.clone(),
                dst: secret_file.clone(),
            });
        }
        mounts.push(MountSpec::RwBind {
            src: workspace_rw.to_path_buf(),
            dst: workspace_rw.to_path_buf(),
        });

        let mut vars = BTreeMap::new();
        vars.insert("TMPDIR".to_string(), OsString::from("/tmp"));
        vars.insert("TERM".to_string(), OsString::from("xterm-256color"));

        Self {
            kind: SandboxKind::Engine {
                engine_id: engine_id.into(),
            },
            name: "spawn-engine-view".to_string(),
            workdir: Some(workspace_rw.to_path_buf()),
            mounts,
            env: EnvPolicy {
                clear_env: true,
                vars,
                unset_vars: Vec::new(),
                explicit_safe_keys: BTreeSet::new(),
            },
            // The engine view's native planner (spawn-host `BwrapView`) emits
            // the actual mask/bind stream; this unified profile is planned by
            // `BwrapBackend` for tests and alternative backends, so only
            // argv-enforceable flags are requested here. Strict controls are
            // exercised through explicit profiles in regression tests and make
            // the backend fail closed when requested.
            // The interactive Herdr pane must stay in its foreground process
            // group, so the engine view never requests `--new-session` (the
            // native spawn-host planner does not emit it either).
            isolation: {
                let mut isolation = enforced_bwrap_isolation(NetworkPolicy::Inherited);
                isolation.new_session = false;
                isolation
            },
            limits: ResourceLimits::default(),
            command,
        }
    }

    /// Build the minimal `/bin/true` probe profile used by `BwrapView::check`
    /// health checks.
    ///
    /// The probe carries **no working directory** (`workdir == None`) so the
    /// planner emits no `--chdir`; the restored native probe argv matches the
    /// pre-refactor host probe exactly (root bind, `/dev`, `/proc`, PID
    /// namespace flags, `/tmp` tmpfs, and a writable probe directory bind).
    pub fn probe_profile(probe_dir_rw: &Path) -> Self {
        Self {
            kind: SandboxKind::DeployBuild,
            name: "spawn-bwrap-probe".to_string(),
            workdir: None,
            mounts: vec![
                MountSpec::RoBind {
                    src: PathBuf::from("/"),
                    dst: PathBuf::from("/"),
                },
                MountSpec::Dev,
                MountSpec::Proc,
                MountSpec::Tmpfs {
                    dst: PathBuf::from("/tmp"),
                    size_bytes: None,
                },
                MountSpec::RwBind {
                    src: probe_dir_rw.to_path_buf(),
                    dst: probe_dir_rw.to_path_buf(),
                },
            ],
            env: EnvPolicy::default(),
            isolation: IsolationPolicy {
                unshare_pid: true,
                die_with_parent: true,
                userns: UserNamespacePolicy::Disabled,
                network: NetworkPolicy::Inherited,
                seccomp: SeccompProfile::Disabled,
                socket_mask: SocketMaskPolicy::default(),
                landlock: LandlockPolicy::default(),
                undumpable: false,
                // The host probe mirrors the interactive engine view, which
                // must stay in the pane's foreground process group.
                new_session: false,
            },
            limits: ResourceLimits::default(),
            command: vec!["/bin/true".to_string()],
        }
    }
}

/// Isolation policy containing exactly the controls the current
/// [`crate::bwrap::BwrapBackend`] compiles into bwrap argv: PID namespace,
/// parent-death signal, and the chosen network namespace mode. Landlock,
/// seccomp, host-socket masking, and non-dumpability are left off because
/// the planner does not emit enforcement for them; requesting them on a
/// profile passed to `BwrapBackend::plan` is rejected fail-closed.
fn enforced_bwrap_isolation(network: NetworkPolicy) -> IsolationPolicy {
    IsolationPolicy {
        unshare_pid: true,
        die_with_parent: true,
        userns: UserNamespacePolicy::UnprivilegedMap {
            inside_uid: 1000,
            inside_gid: 1000,
        },
        network,
        seccomp: SeccompProfile::Disabled,
        socket_mask: SocketMaskPolicy::default(),
        landlock: LandlockPolicy::default(),
        undumpable: false,
        // Gate/build/scenario presets run detached from any interactive
        // terminal and get the TIOCSTI-hardening `--new-session` flag.
        new_session: true,
    }
}

/// The eight immutable FHS root trees bind-mounted read-only into gate
/// sandboxes instead of a wholesale `--ro-bind / /`.
///
/// Binding only the standard OS trees gives the workload a usable `/usr`,
/// `/bin`, `/sbin`, `/lib*`, and `/etc` while leaving `/tmp`, `/var/tmp`,
/// `/run`, `/var/run`, `/home`, and the process/pseudo filesystems out of the
/// read-only root so they can be replaced by explicit shields or tmpfs.
///
/// These are the production defaults for the released `spawn-gate` binary.
/// Tests and alternative root layouts pass controlled synthetic trees through
/// [`SandboxProfile::gate_build_with_fhs`] /
/// [`SandboxProfile::gate_scenario_with_fhs`] so plan-time recursive socket
/// audits never depend on the host's real `/usr`/`/etc` contents or
/// permissions.
pub const DEFAULT_FHS_ROOTS: &[&str] = &[
    "/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32", "/libx32", "/etc",
];

/// The production [`DEFAULT_FHS_ROOTS`] as owned absolute paths.
#[must_use]
pub fn default_fhs_roots() -> Vec<PathBuf> {
    DEFAULT_FHS_ROOTS.iter().map(PathBuf::from).collect()
}

/// Build the read-only FHS mount set for an explicit root list.
///
/// Every root is emitted as a same-path `RoBindTry` triple (bwrap tolerates a
/// root that is absent at launch). The roots are lexically normalized first so
/// spellings such as a trailing slash or `//` cannot diverge between the mount
/// source/destination and the planner's audit classification.
///
/// # Errors
///
/// Returns [`SandboxError::InvalidPath`] when any root is empty, relative,
/// contains a NUL byte, or contains a lexical `..` component.
pub(crate) fn fhs_read_only_mounts_for(
    fhs_roots: &[PathBuf],
) -> Result<Vec<MountSpec>, SandboxError> {
    fhs_roots
        .iter()
        .map(|root| {
            let normalized = normalize_abs_path(root)?;
            Ok(MountSpec::RoBindTry {
                src: normalized.clone(),
                dst: normalized,
            })
        })
        .collect()
}

/// Lexically normalize an absolute sandbox path without touching the filesystem.
///
/// The normalization is purely lexical and shared by every mount destination
/// and working-directory check so that spellings such as `//`, `/./`,
/// `/foo//bar`, and trailing slashes cannot smuggle a path past a comparison
/// against `/`. It rejects empty/NUL-containing paths, relative paths, and any
/// `..` component (lexical `..` would otherwise escape the intended root).
///
/// Returns the normalized absolute [`PathBuf`] (for `/` the result is `/`).
pub fn normalize_abs_path(path: &Path) -> Result<PathBuf, SandboxError> {
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(SandboxError::InvalidPath {
            path: String::new(),
            reason: "path is empty".to_string(),
        });
    }
    if raw.contains(&0) {
        return Err(SandboxError::InvalidPath {
            path: path.to_string_lossy().into_owned(),
            reason: "path contains a NUL byte".to_string(),
        });
    }
    if !path.is_absolute() {
        return Err(SandboxError::InvalidPath {
            path: path.to_string_lossy().into_owned(),
            reason: "sandbox path must be absolute".to_string(),
        });
    }
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::RootDir => normalized.push(Path::new("/")),
            std::path::Component::CurDir => {
                // Collapse `.` components.
            }
            std::path::Component::ParentDir => {
                return Err(SandboxError::InvalidPath {
                    path: path.to_string_lossy().into_owned(),
                    reason: "sandbox path must not contain '..' components".to_string(),
                });
            }
            std::path::Component::Normal(part) => normalized.push(Path::new(part)),
            std::path::Component::Prefix(_) => {
                // Unix targets have no prefixes; on non-Unix the absolute
                // check above already accepted a Windows prefix, which this
                // crate does not support for sandbox paths.
                return Err(SandboxError::InvalidPath {
                    path: path.to_string_lossy().into_owned(),
                    reason: "unsupported path prefix".to_string(),
                });
            }
        }
    }
    if normalized.as_os_str().is_empty() {
        normalized.push(Path::new("/"));
    }
    Ok(normalized)
}

/// Path components that denote credential stores/directories which must never
/// be restored through a home-shield exception. Matching is component-wise and
/// case-sensitive (the conventional on-disk names are lower-case).
const SECRET_STORE_COMPONENTS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".gpg",
    ".aws",
    ".kube",
    ".docker",
    ".azure",
    ".gem",
    ".bundle",
    ".terraform.d",
    ".password-store",
    ".1password",
    ".claude",
    ".codex",
    ".pip",
    "keyrings",
    "gnupg",
];

/// Entry names that denote secret material even when the parent is a generic
/// location (for example `~/.cargo/credentials.toml`, `~/.claude.json`, or a
/// workspace directory that happens to contain `.pgpass`).
///
/// These are matched against EVERY path component, so a credential leaf nested
/// under a toolchain root (`.cargo/credentials`, `.cargo/credentials.toml`)
/// is caught without blanket-denying the non-secret `.cargo/registry` cache
/// that the gate build explicitly restores.
const SECRET_ENTRY_NAMES: &[&str] = &[
    ".claude.json",
    ".git-credentials",
    ".pgpass",
    ".netrc",
    "netrc",
    "_netrc",
    ".npmrc",
    ".pypirc",
    ".yarnrc.yml",
    ".yarnrc",
    ".curlrc",
    ".wgetrc",
    ".terraformrc",
    ".vault-token",
    ".s3cfg",
    ".my.cnf",
    ".mylogin.cnf",
    ".rclone.conf",
    ".boto",
    "credentials",
    "credentials.toml",
    "auth.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "id_ed25519_sk",
    "id_ecdsa_sk",
    "id_ed25519_sk_rk",
    "id_ecdsa_sk_rk",
    "id_xmss",
    ".env",
    "spawn.env",
];

/// Whole runtime directories that may carry pathname Unix sockets. A
/// `pg_socket` value must name the socket FILE inside one of these, never the
/// directory itself.
const RUNTIME_SOCKET_ROOTS: &[&str] = &["/run", "/var/run", "/tmp", "/var/tmp"];

/// Build an [`SandboxError::InvalidPath`] with a rendered (lossy) path; error
/// strings are the one place a String API is required.
fn invalid_path(path: &Path, reason: impl std::fmt::Display) -> SandboxError {
    SandboxError::InvalidPath {
        path: path.to_string_lossy().into_owned(),
        reason: reason.to_string(),
    }
}

/// Scan state for the explicit `.cargo` exception inside [`secret_entry_hit_with_roots`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CargoScan {
    /// The `.cargo` component was the most recent normal component; the next
    /// normal component is its direct child.
    AtRoot,
    /// The path is below `.cargo/registry`; ordinary component name checks
    /// still apply to every deeper component.
    InsideRegistry,
    /// The path is below `.cargo/bin` (the approved Cargo/Rust toolchain
    /// shim directory, Codex R5 P2-5); ordinary component name checks still
    /// apply to every deeper component, so `.cargo/bin/credentials` is denied.
    InsideBin,
}

/// Return the denied credential entry name found as any normal path
/// component.
///
/// Besides the static secret-store/file component lists, `.cargo` gets an
/// explicit state machine: the `.cargo` directory itself and every direct
/// child other than `registry` and `bin` (notably `credentials`,
/// `credentials.toml`, `config.toml`, and `env`) are denied, while the
/// `registry` cache tree and the `bin` shim directory are allowed ONLY when
/// `allow_cargo_registry` is set and their components are still matched
/// against the credential file names (so a `registry/.../credentials` or
/// `bin/credentials` leaf is still caught). With `allow_cargo_registry ==
/// false` every `.cargo` tree is credential-bearing (Codex R6 P1-5: writable
/// workspace binds never receive the carve-out).
/// Alternative credential-store locations selected by operator environment
/// variables plus the canonicalized spellings of default home credential
/// roots. Bind validation must deny these roots (and their credential
/// children) just like their default `~/.config/...` and `~/...` locations,
/// including when a symlinked root resolves to a different real path.
#[derive(Debug, Default, Clone)]
struct CredentialEnvRoots {
    /// Lexical and canonicalized spellings of `XDG_CONFIG_HOME`.
    xdg_config_home: Vec<PathBuf>,
    /// Lexical and canonicalized spellings of `XDG_DATA_HOME`.
    xdg_data_home: Vec<PathBuf>,
    /// Lexical and canonicalized spellings of `GH_CONFIG_DIR`.
    gh_config_dir: Vec<PathBuf>,
    /// Lexical and canonicalized spellings of `CLOUDSDK_CONFIG`.
    cloudsdk_config: Vec<PathBuf>,
    /// Lexical and canonicalized spellings of `AZURE_CONFIG_DIR`.
    azure_config_dir: Vec<PathBuf>,
    /// Environment-selected credential file/directory overrides (for example
    /// `RCLONE_CONFIG`, `AWS_SHARED_CREDENTIALS_FILE`, or the colon-separated
    /// `KUBECONFIG` list), paired with the variable name used in diagnostics.
    env_credential_paths: Vec<(&'static str, Vec<PathBuf>)>,
    /// Lexical and canonicalized spellings of a custom `CARGO_HOME` override.
    /// Unlike the blanket single-path overrides, Cargo keeps its approved
    /// `registry`/`bin` carve-outs while `config.toml` and `credentials*` (and
    /// any other direct child) stay denied.
    cargo_home_roots: Vec<PathBuf>,
    /// Lexical and canonicalized spellings of every known credential child
    /// directory under `XDG_CONFIG_HOME` / `~/.config` (`gh`, `gcloud`, `hub`,
    /// `rclone`, `pip`, `doctl`, `heroku`), paired with the denied label.
    config_credential_roots: Vec<(PathBuf, &'static str)>,
    /// Lexical and canonicalized spellings of the default `~/.config` root
    /// (matched only for known credential subdirectories such as `gh`).
    default_config_home: Vec<PathBuf>,
    /// Lexical and canonicalized spellings of default home credential
    /// stores/files (for example `~/.ssh`, `~/.aws`, `~/.kube`), paired with
    /// the denied component label.
    default_home_roots: Vec<(PathBuf, &'static str)>,
    /// True when `host_home` was omitted (`include_process_home == true`),
    /// `HOME` was unset/empty/relative, and UID passwd home resolution also
    /// failed (e.g. NSS/LDAP/container UID). Every path check fails closed in
    /// this state rather than silently leaving `default_home_roots` empty.
    unresolved_process_home: bool,
}

/// Known credential child directories under an XDG/default config root:
/// `(child name, XDG_CONFIG_HOME label, .config label)`.
const CONFIG_CREDENTIAL_CHILDREN: &[(&str, &str, &str)] = &[
    ("gh", "XDG_CONFIG_HOME/gh", ".config/gh"),
    ("gcloud", "XDG_CONFIG_HOME/gcloud", ".config/gcloud"),
    ("hub", "XDG_CONFIG_HOME/hub", ".config/hub"),
    ("rclone", "XDG_CONFIG_HOME/rclone", ".config/rclone"),
    ("pip", "XDG_CONFIG_HOME/pip", ".config/pip"),
    ("doctl", "XDG_CONFIG_HOME/doctl", ".config/doctl"),
    ("heroku", "XDG_CONFIG_HOME/heroku", ".config/heroku"),
    (
        "containers",
        "XDG_CONFIG_HOME/containers",
        ".config/containers",
    ),
    ("helm", "XDG_CONFIG_HOME/helm", ".config/helm"),
];

/// Known credential child directories under an XDG data root / default
/// `~/.local/share`: `(child name, XDG_DATA_HOME label, .local/share label)`.
const DATA_CREDENTIAL_CHILDREN: &[(&str, &str, &str)] = &[
    (
        "keyrings",
        "XDG_DATA_HOME/keyrings",
        ".local/share/keyrings",
    ),
    ("gnupg", "XDG_DATA_HOME/gnupg", ".local/share/gnupg"),
    ("gpg", "XDG_DATA_HOME/gpg", ".local/share/gpg"),
    (
        "password-store",
        "XDG_DATA_HOME/password-store",
        ".local/share/password-store",
    ),
    ("sops", "XDG_DATA_HOME/sops", ".local/share/sops"),
    ("age", "XDG_DATA_HOME/age", ".local/share/age"),
    (
        "1password",
        "XDG_DATA_HOME/1password",
        ".local/share/1password",
    ),
];

/// Single-path credential environment overrides (files or directories).
const CREDENTIAL_ENV_PATH_VARS: &[&str] = &[
    "RCLONE_CONFIG",
    "PIP_CONFIG_FILE",
    "AWS_SHARED_CREDENTIALS_FILE",
    "AWS_CONFIG_FILE",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "DOCKER_CONFIG",
    "BOTO_CONFIG",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GNUPGHOME",
    "NETRC",
    "NPM_CONFIG_USERCONFIG",
    "PGPASSFILE",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "CURL_HOME",
    "WGETRC",
    "SSH_AUTH_SOCK",
    "YARN_RC_FILENAME",
    "NPM_CONFIG_GLOBALCONFIG",
    "HUB_CONFIG",
    "DOCKER_CERT_PATH",
    "REGISTRY_AUTH_FILE",
    "KRB5CCNAME",
    "GLAB_CONFIG_DIR",
    "HELM_CONFIG_HOME",
];

fn lexical_normalize_absolute(path: &Path) -> Option<PathBuf> {
    if path.as_os_str().is_empty() {
        return None;
    }
    if path.as_os_str().as_encoded_bytes().contains(&0) {
        return None;
    }
    if !path.is_absolute() {
        return None;
    }
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::RootDir => normalized.push(Path::new("/")),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    return None;
                }
            }
            std::path::Component::Normal(value) => normalized.push(value),
            std::path::Component::Prefix(_) => return None,
        }
    }
    if normalized.as_os_str().is_empty() {
        normalized.push(Path::new("/"));
    }
    Some(normalized)
}

/// Resolve the current process UID's home directory without any `unsafe` code
/// or ambient `$HOME` read: parse the real UID from `/proc/self/status` and
/// look it up in `/etc/passwd`. Used as a fail-closed fallback when
/// `include_process_home` is active but the supplied `HOME` lookup is unset,
/// empty, or non-absolute (for example `env -i`), so default home credential
/// roots (`~/.ssh`, `~/.aws`, `~/.config/gh`, ...) are still denied without
/// consulting the process environment. Returns `None` when the lookup is
/// unavailable, malformed, or yields a non-absolute home path.
fn current_uid_home_dir() -> Option<PathBuf> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let uid = status.lines().find_map(|line| {
        let rest = line.strip_prefix("Uid:")?;
        rest.split_whitespace().next()?.parse::<u32>().ok()
    })?;
    let passwd = std::fs::read_to_string("/etc/passwd").ok()?;
    passwd_home_for_uid(&passwd, uid)
}

/// `KRB5CCNAME` prefixes path-valued credential caches with `FILE:` or
/// `DIR:`; strip that scheme before path normalization so the real cache path
/// is denied.
fn strip_krb5ccname_prefix(raw: Option<OsString>) -> Option<OsString> {
    let raw = raw?;
    let Some(text) = raw.to_str() else {
        return Some(raw);
    };
    if let Some(rest) = text
        .strip_prefix("FILE:")
        .or_else(|| text.strip_prefix("DIR:"))
    {
        return Some(OsString::from(rest));
    }
    Some(raw)
}

/// Return the normalized absolute home directory for `uid` from `/etc/passwd`
/// contents. Empty, relative, or unnormalizable home fields are skipped so a
/// malformed/duplicate matching-UID line never short-circuits a later valid
/// entry.
fn passwd_home_for_uid(passwd: &str, uid: u32) -> Option<PathBuf> {
    for line in passwd.lines() {
        let mut fields = line.split(':');
        let Some(_name) = fields.next() else {
            continue;
        };
        let Some(_password) = fields.next() else {
            continue;
        };
        let Some(uid_field) = fields.next() else {
            continue;
        };
        let Some(_gid) = fields.next() else {
            continue;
        };
        let Some(_gecos) = fields.next() else {
            continue;
        };
        let Some(home) = fields.next() else {
            continue;
        };
        if uid_field.parse::<u32>().ok() == Some(uid)
            && let Some(normalized) = lexical_normalize_absolute(Path::new(home))
        {
            return Some(normalized);
        }
    }
    None
}

fn push_spelling(out: &mut Vec<PathBuf>, path: &Path) {
    if !out.iter().any(|existing| existing == path) {
        out.push(path.to_path_buf());
    }
    if let Some(canonical) = canonicalize_lenient(path)
        && !out.iter().any(|existing| existing == &canonical)
    {
        out.push(canonical);
    }
}

fn env_root_spellings_from(raw: Option<&std::ffi::OsStr>, cwd: &Path) -> Vec<PathBuf> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    if raw.is_empty() {
        return Vec::new();
    }
    let path = PathBuf::from(raw);
    let absolute = if path.is_absolute() {
        path
    } else {
        cwd.join(path)
    };
    let Some(normalized) = lexical_normalize_absolute(&absolute) else {
        return Vec::new();
    };
    let mut spellings = Vec::new();
    push_spelling(&mut spellings, &normalized);
    spellings
}

/// Split a colon/path-list environment value (`KUBECONFIG`) into normalized
/// path spellings.
fn env_list_spellings_from(raw: Option<&std::ffi::OsStr>, cwd: &Path) -> Vec<PathBuf> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    let mut spellings = Vec::new();
    for part in std::env::split_paths(raw) {
        for spelling in env_root_spellings_from(Some(part.as_os_str()), cwd) {
            if !spellings.iter().any(|existing| existing == &spelling) {
                spellings.push(spelling);
            }
        }
    }
    spellings
}

fn add_config_credential_children(
    config_roots: &[PathBuf],
    env_root: bool,
    out: &mut Vec<(PathBuf, &'static str)>,
) {
    for root in config_roots {
        for (child, env_label, default_label) in CONFIG_CREDENTIAL_CHILDREN {
            let path = root.join(child);
            let mut spellings = Vec::new();
            push_spelling(&mut spellings, &path);
            let label = if env_root { *env_label } else { *default_label };
            for spelling in spellings {
                if !out.iter().any(|(existing, _)| existing == &spelling) {
                    out.push((spelling, label));
                }
            }
        }
    }
}

fn add_data_credential_children(
    data_roots: &[PathBuf],
    env_root: bool,
    out: &mut Vec<(PathBuf, &'static str)>,
) {
    for root in data_roots {
        for (child, env_label, default_label) in DATA_CREDENTIAL_CHILDREN {
            let path = root.join(child);
            let mut spellings = Vec::new();
            push_spelling(&mut spellings, &path);
            let label = if env_root { *env_label } else { *default_label };
            for spelling in spellings {
                if !out.iter().any(|(existing, _)| existing == &spelling) {
                    out.push((spelling, label));
                }
            }
        }
    }
}

fn default_home_credential_parts(home: &Path) -> (Vec<PathBuf>, Vec<(PathBuf, &'static str)>) {
    let mut config_home = Vec::new();
    push_spelling(&mut config_home, &home.join(".config"));
    let mut roots = Vec::new();
    for name in SECRET_STORE_COMPONENTS
        .iter()
        .chain(SECRET_ENTRY_NAMES.iter())
    {
        let path = home.join(name);
        let mut spellings = Vec::new();
        push_spelling(&mut spellings, &path);
        for spelling in spellings {
            if !roots.iter().any(|(existing, _)| existing == &spelling) {
                roots.push((spelling, *name));
            }
        }
    }
    // Canonical spellings of every known credential child directory under
    // `~/.config`: a symlinked child (`~/.config/gh -> /srv/ghcfg`) exposes
    // its real target and must stay denied.
    for (child, _, default_label) in CONFIG_CREDENTIAL_CHILDREN {
        let path = home.join(".config").join(child);
        let mut spellings = Vec::new();
        push_spelling(&mut spellings, &path);
        for spelling in spellings {
            if !roots.iter().any(|(existing, _)| existing == &spelling) {
                roots.push((spelling, default_label));
            }
        }
    }
    // Canonical spellings of credential children under `~/.local/share`.
    add_data_credential_children(&[home.join(".local/share")], false, &mut roots);
    (config_home, roots)
}

impl CredentialEnvRoots {
    fn from_env_for_home(home: &Path) -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
        Self::from_env_lookup(Some(home), false, &|name| std::env::var_os(name), &cwd)
    }

    fn from_env_without_home() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
        Self::from_env_lookup(None, true, &|name| std::env::var_os(name), &cwd)
    }

    fn from_env_lookup(
        home: Option<&Path>,
        include_process_home: bool,
        env_get: &dyn Fn(&str) -> Option<std::ffi::OsString>,
        cwd: &Path,
    ) -> Self {
        Self::from_env_lookup_with_uid_home(
            home,
            include_process_home,
            env_get,
            cwd,
            &current_uid_home_dir,
        )
    }

    fn from_env_lookup_with_uid_home(
        home: Option<&Path>,
        include_process_home: bool,
        env_get: &dyn Fn(&str) -> Option<std::ffi::OsString>,
        cwd: &Path,
        uid_home: &dyn Fn() -> Option<PathBuf>,
    ) -> Self {
        let env_paths = |name: &str| -> Vec<PathBuf> {
            let mut raw = env_get(name);
            if name == "KRB5CCNAME" {
                raw = strip_krb5ccname_prefix(raw);
            }
            env_root_spellings_from(raw.as_deref(), cwd)
        };
        let mut roots = Self {
            xdg_config_home: env_paths("XDG_CONFIG_HOME"),
            xdg_data_home: env_paths("XDG_DATA_HOME"),
            gh_config_dir: env_paths("GH_CONFIG_DIR"),
            cloudsdk_config: env_paths("CLOUDSDK_CONFIG"),
            azure_config_dir: env_paths("AZURE_CONFIG_DIR"),
            env_credential_paths: Vec::new(),
            cargo_home_roots: env_paths("CARGO_HOME"),
            config_credential_roots: Vec::new(),
            default_config_home: Vec::new(),
            default_home_roots: Vec::new(),
            unresolved_process_home: false,
        };
        for name in CREDENTIAL_ENV_PATH_VARS {
            let paths = env_paths(name);
            if !paths.is_empty() {
                roots.env_credential_paths.push((name, paths));
            }
        }
        let kubecfg_raw = env_get("KUBECONFIG");
        let kubecfg = env_list_spellings_from(kubecfg_raw.as_deref(), cwd);
        if !kubecfg.is_empty() {
            roots.env_credential_paths.push(("KUBECONFIG", kubecfg));
        }
        add_config_credential_children(
            &roots.xdg_config_home,
            true,
            &mut roots.config_credential_roots,
        );
        add_data_credential_children(
            &roots.xdg_data_home,
            true,
            &mut roots.config_credential_roots,
        );
        let effective_home = if let Some(home) = home {
            // A relative explicit home is never usable: falling back to it
            // would create relative credential roots that match nothing.
            lexical_normalize_absolute(home)
        } else if include_process_home {
            env_get("HOME")
                .filter(|raw| !raw.is_empty())
                .and_then(|raw| lexical_normalize_absolute(Path::new(raw.as_os_str())))
                .or_else(uid_home)
        } else {
            None
        };
        if let Some(home) = effective_home {
            let (config_home, home_roots) = default_home_credential_parts(&home);
            add_config_credential_children(&config_home, false, &mut roots.config_credential_roots);
            roots.default_config_home = config_home;
            roots.default_home_roots = home_roots;
        } else if include_process_home {
            roots.unresolved_process_home = true;
        }
        roots
    }

    fn hit(&self, path: &Path, allow_cargo_registry: bool) -> Option<&'static str> {
        fn at_or_under(roots: &[PathBuf], path: &Path) -> bool {
            roots
                .iter()
                .any(|root| path == root || path.starts_with(root))
        }
        if self.unresolved_process_home {
            return Some("<unresolved-host-home>");
        }
        if let Some(label) =
            cargo_home_credential_hit(&self.cargo_home_roots, path, allow_cargo_registry)
        {
            return Some(label);
        }
        if at_or_under(&self.gh_config_dir, path) {
            return Some("GH_CONFIG_DIR");
        }
        if at_or_under(&self.cloudsdk_config, path) {
            return Some("CLOUDSDK_CONFIG");
        }
        if at_or_under(&self.azure_config_dir, path) {
            return Some("AZURE_CONFIG_DIR");
        }
        for (label, roots) in &self.env_credential_paths {
            if at_or_under(roots, path) {
                return Some(label);
            }
        }
        if let Some(label) = xdg_config_child_hit(&self.xdg_config_home, path, true) {
            return Some(label);
        }
        if let Some(label) = xdg_data_child_hit(&self.xdg_data_home, path, true) {
            return Some(label);
        }
        for (root, label) in &self.config_credential_roots {
            if path == root || path.starts_with(root) {
                return Some(label);
            }
        }
        if let Some(label) = xdg_config_child_hit(&self.default_config_home, path, false) {
            return Some(label);
        }
        for (root, label) in &self.default_home_roots {
            if path == root || path.starts_with(root) {
                return Some(label);
            }
        }
        None
    }
}

/// Match a path beneath one of the XDG config roots against the credential
/// subdirectories carried by those roots. `env_root` selects the
/// `XDG_CONFIG_HOME/...` vs `.config/...` label spelling.
fn xdg_config_child_hit(roots: &[PathBuf], path: &Path, env_root: bool) -> Option<&'static str> {
    for root in roots {
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        let Some(std::path::Component::Normal(first)) = relative.components().next() else {
            continue;
        };
        let first = first.to_string_lossy();
        if let Some((_, env_label, default_label)) = CONFIG_CREDENTIAL_CHILDREN
            .iter()
            .find(|(child, _, _)| *child == first.as_ref())
        {
            return Some(if env_root { env_label } else { default_label });
        }
    }
    None
}

/// Match a path beneath one of the XDG data roots against the credential
/// subdirectories carried by those roots.
fn xdg_data_child_hit(roots: &[PathBuf], path: &Path, env_root: bool) -> Option<&'static str> {
    for root in roots {
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        let Some(std::path::Component::Normal(first)) = relative.components().next() else {
            continue;
        };
        let first = first.to_string_lossy();
        if let Some((_, env_label, default_label)) = DATA_CREDENTIAL_CHILDREN
            .iter()
            .find(|(child, _, _)| *child == first.as_ref())
        {
            return Some(if env_root { env_label } else { default_label });
        }
    }
    None
}

fn secret_entry_component_label(name: &str) -> Option<&'static str> {
    if let Some(label) = SECRET_STORE_COMPONENTS
        .iter()
        .chain(SECRET_ENTRY_NAMES.iter())
        .find(|denied| name == **denied)
    {
        return Some(*label);
    }
    // `id_*_sk_rk*`: any security-key resident key file (with optional
    // suffix, e.g. `.pub` or a custom label) is secret material.
    if name.starts_with("id_") && name.contains("_sk_rk") {
        return Some("id_*_sk_rk*");
    }
    None
}

/// Apply the `.cargo`-equivalent state machine to a custom `CARGO_HOME`
/// override: the root itself and every direct child other than `registry` /
/// `bin` (notably `config.toml`, `config`, `credentials`, `credentials.toml`)
/// are denied; the approved `registry` / `bin` subtrees pass through to the
/// ordinary component-name scan so secret leaf names are still caught.
fn cargo_home_credential_hit(
    roots: &[PathBuf],
    path: &Path,
    allow_cargo_registry: bool,
) -> Option<&'static str> {
    for root in roots {
        if path == root {
            return Some("CARGO_HOME");
        }
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        let Some(std::path::Component::Normal(first)) = relative.components().next() else {
            continue;
        };
        let first = first.to_string_lossy();
        if allow_cargo_registry && (first == "registry" || first == "bin") {
            continue;
        }
        return Some("CARGO_HOME/<non-registry>");
    }
    None
}

fn secret_entry_hit_with_roots(
    path: &Path,
    allow_cargo_registry: bool,
    env_roots: &CredentialEnvRoots,
) -> Option<&'static str> {
    if let Some(hit) = env_roots.hit(path, allow_cargo_registry) {
        return Some(hit);
    }
    let mut cargo: Option<CargoScan> = None;
    let mut after_dot_config = false;
    for component in path.components() {
        let std::path::Component::Normal(name) = component else {
            continue;
        };
        let name = name.to_string_lossy();
        if after_dot_config {
            match name.as_ref() {
                "gh" => return Some(".config/gh"),
                "gcloud" => return Some(".config/gcloud"),
                "hub" => return Some(".config/hub"),
                "rclone" => return Some(".config/rclone"),
                "pip" => return Some(".config/pip"),
                "doctl" => return Some(".config/doctl"),
                "heroku" => return Some(".config/heroku"),
                _ => {}
            }
        }
        after_dot_config = name.as_ref() == ".config";
        if name.as_ref().starts_with(".env.") {
            return Some(".env.*");
        }
        if cargo == Some(CargoScan::AtRoot) {
            if name.as_ref() == "registry" && allow_cargo_registry {
                cargo = Some(CargoScan::InsideRegistry);
                continue;
            }
            // R5 P2-5: `.cargo/bin` holds the cargo/rustc shims the gate PATH
            // exposes; it is a toolchain directory, not a credential store.
            if name.as_ref() == "bin" && allow_cargo_registry {
                cargo = Some(CargoScan::InsideBin);
                continue;
            }
            return Some(".cargo/<non-registry>");
        }
        if name.as_ref() == ".cargo" {
            cargo = Some(CargoScan::AtRoot);
            continue;
        }
        if let Some(denied) = secret_entry_component_label(name.as_ref()) {
            return Some(denied);
        }
    }
    // The path ends at the `.cargo` component itself.
    if cargo == Some(CargoScan::AtRoot) {
        return Some(".cargo");
    }
    None
}

/// R5 P1-4 launch re-check for a regular-file gate bind: return the matched
/// credential entry name when the pinned file's own path is a credential
/// leaf (for example a `.pgpass` or `id_rsa` file). The `.cargo`
/// `registry`/`bin` carve-outs follow the record's
/// [`crate::backend::AuditedDir::allow_cargo_exception`] flag (Codex R6
/// P1-5): writable binds scan with the strict policy.
pub(crate) fn gate_credential_name_hit(
    path: &Path,
    allow_cargo_exception: bool,
    host_home: Option<&Path>,
) -> Option<&'static str> {
    let env_roots = credential_env_roots_for_home(host_home);
    secret_entry_hit_with_roots(path, allow_cargo_exception, &env_roots)
}

/// Build the credential environment roots for an explicit validated host home
/// (never reading the process `$HOME` when a caller supplied one); `None`
/// consults environment-selected credential overrides and falls back to the
/// process `$HOME` — or, when `$HOME` is unset or empty, the current UID's
/// passwd home directory — so default home credential roots stay denied.
fn credential_env_roots_for_home(host_home: Option<&Path>) -> CredentialEnvRoots {
    match host_home {
        Some(home) => CredentialEnvRoots::from_env_for_home(home),
        None => CredentialEnvRoots::from_env_without_home(),
    }
}

/// Return the validated host-home shield destination from ordered Tmpfs
/// shield roots (runtime roots filtered out), used to recover the explicit
/// home for launch-time credential rescans of serialized plan records.
pub(crate) fn host_home_from_shield_roots(shield_roots: &[PathBuf]) -> Option<PathBuf> {
    shield_roots
        .iter()
        .find(|root| !is_runtime_shield_path(root) && root.as_path() != Path::new("/"))
        .cloned()
}

fn is_runtime_shield_path(path: &Path) -> bool {
    RUNTIME_SOCKET_ROOTS.iter().any(|root| {
        let lexical = Path::new(root);
        path == lexical || std::fs::canonicalize(lexical).is_ok_and(|canonical| path == canonical)
    })
}

/// Recover the validated host-home shield destination from a gate profile's
/// ordered Tmpfs mounts (the first non-runtime, non-root Tmpfs destination).
pub(crate) fn gate_profile_host_home(profile: &SandboxProfile) -> Option<PathBuf> {
    profile.mounts.iter().find_map(|mount| match mount {
        MountSpec::Tmpfs { dst, .. } => normalize_abs_path(dst)
            .ok()
            .filter(|path| !is_runtime_shield_path(path) && path.as_path() != Path::new("/")),
        _ => None,
    })
}

/// `candidate` is the shield root itself or an ancestor of `host_home`
/// (component-wise lexical check: for `host_home = /home/u`, candidates
/// `/home/u`, `/home`, and `/` all match).
fn is_home_or_ancestor(candidate: &Path, host_home: &Path) -> bool {
    candidate == host_home || host_home.starts_with(candidate)
}

/// Canonicalize the longest existing prefix of `path` and re-append the
/// non-existent tail components lexically.
///
/// This resolves symlinked parents even when the final leaf is missing (for
/// example a workspace path beneath a symlink that aliases the host home, or
/// a synthetic `/home/owner/.cargo/registry` where `/home/owner` does not
/// exist). Returns `None` only when no absolute prefix can be resolved.
pub(crate) fn canonicalize_lenient(path: &Path) -> Option<PathBuf> {
    let mut existing = path.to_path_buf();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match std::fs::canonicalize(&existing) {
            Ok(canonical) => {
                let mut resolved = canonical;
                for part in tail.into_iter().rev() {
                    resolved.push(part);
                }
                return Some(resolved);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let name = existing.file_name()?;
                tail.push(name.to_owned());
                existing = existing.parent()?.to_path_buf();
            }
            Err(_) => return None,
        }
    }
}

/// Lexically collapse `.`/`..` in a symlink target joined to its link's
/// parent, producing a clean absolute path. Unlike [`normalize_abs_path`]
/// this accepts `..` components (they are normal in symlink targets) and
/// resolves them against the link directory.
///
/// This is the LEXICAL spelling only; security checks that must match the
/// kernel's resolution order use [`resolve_symlink_target_kernel_order`].
pub(crate) fn resolve_link_target(link: &Path, target: &Path) -> PathBuf {
    let joined = if target.is_absolute() {
        target.to_path_buf()
    } else {
        link.parent().unwrap_or_else(|| Path::new("/")).join(target)
    };
    let mut resolved = PathBuf::new();
    for component in joined.components() {
        match component {
            std::path::Component::RootDir => resolved.push(Path::new("/")),
            std::path::Component::CurDir | std::path::Component::Prefix(_) => {}
            std::path::Component::ParentDir => {
                resolved.pop();
            }
            std::path::Component::Normal(name) => resolved.push(Path::new(name)),
        }
    }
    if resolved.as_os_str().is_empty() {
        resolved.push(Path::new("/"));
    }
    resolved
}

/// One component of a symlink-target resolution stream.
#[derive(Debug)]
enum KernelStep {
    /// The filesystem root (`/` or a Windows prefix, mapped to `/` on Unix).
    Root,
    /// A `.` component (no-op).
    Cur,
    /// A `..` component (pop the current resolved directory).
    Parent,
    /// A normal path component with raw bytes.
    Normal(OsString),
}

/// Expand a path's components into the resolution step stream.
fn kernel_steps(path: &Path) -> VecDeque<KernelStep> {
    let mut steps = VecDeque::new();
    for component in path.components() {
        match component {
            std::path::Component::RootDir | std::path::Component::Prefix(_) => {
                steps.push_back(KernelStep::Root);
            }
            std::path::Component::CurDir => steps.push_back(KernelStep::Cur),
            std::path::Component::ParentDir => steps.push_back(KernelStep::Parent),
            std::path::Component::Normal(name) => {
                steps.push_back(KernelStep::Normal(name.to_os_string()));
            }
        }
    }
    steps
}

/// Resolve a symlink target in exact kernel path-resolution order.
///
/// The older `resolve_link_target` helper collapses every `..` lexically
/// BEFORE resolving preceding symlinks, which can disagree with the kernel
/// when a target is shaped like `sublink/../../etc` and `sublink` is itself a
/// symlink to a deeper directory. This walker processes components left to
/// right and resolves a symlink AT EACH STEP (expanding its target stream
/// before the remaining components) before applying any later `..`. Symlink
/// expansion is capped at 40 hops (the kernel `ELOOP` scale); exceeding it
/// fails closed with [`SandboxError::InvalidPath`].
///
/// Missing intermediate components are kept lexically (the returned path is
/// still suitable for lexical/lenient-canonical checks); stat errors other
/// than `NotFound` fail closed.
pub fn resolve_symlink_target_kernel_order(
    link: &Path,
    target: &Path,
) -> Result<PathBuf, SandboxError> {
    let mut steps = kernel_steps(target);
    let mut current = if target.is_absolute() {
        PathBuf::from("/")
    } else {
        let parent = link.parent().unwrap_or_else(|| Path::new("/"));
        canonicalize_lenient(parent).unwrap_or_else(|| parent.to_path_buf())
    };
    let mut hops = 0u32;
    while let Some(step) = steps.pop_front() {
        match step {
            KernelStep::Root => current = PathBuf::from("/"),
            KernelStep::Cur => {}
            KernelStep::Parent => {
                current.pop();
            }
            KernelStep::Normal(name) => {
                let candidate = current.join(&name);
                match std::fs::symlink_metadata(&candidate) {
                    Ok(metadata) if metadata.file_type().is_symlink() => {
                        hops += 1;
                        if hops > 40 {
                            return Err(invalid_path(
                                link,
                                "symlink resolution depth limit (40) exceeded while resolving \
                                 target in kernel order",
                            ));
                        }
                        let link_target = std::fs::read_link(&candidate).map_err(|error| {
                            invalid_path(
                                link,
                                format!(
                                    "cannot read symlink `{}` while resolving target in kernel \
                                     order: {error}",
                                    candidate.display()
                                ),
                            )
                        })?;
                        // A relative replacement target resolves against
                        // `current`, the symlink's parent directory, which is
                        // the resolved directory of the preceding components.
                        // Prepend the replacement steps in order ahead of the
                        // still-unprocessed tail.
                        let replacement = kernel_steps(&link_target);
                        for replacement_step in replacement.into_iter().rev() {
                            steps.push_front(replacement_step);
                        }
                    }
                    Ok(_) => {
                        current = candidate;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        // The component does not exist yet; keep the lexical
                        // path so downstream checks can still reason about it.
                        current = candidate;
                    }
                    Err(error) => {
                        return Err(invalid_path(
                            &candidate,
                            format!(
                                "cannot stat path while resolving symlink target in kernel order: {error}"
                            ),
                        ));
                    }
                }
            }
        }
    }
    if current.as_os_str().is_empty() {
        current.push(Path::new("/"));
    }
    Ok(current)
}

/// Whether `a` and `b` are the same path or one is a component-wise ancestor
/// of the other (bidirectional containment).
fn paths_overlap(a: &Path, b: &Path) -> bool {
    a == b || a.starts_with(b) || b.starts_with(a)
}

/// Roots a symlink inside a mounted tree must not point at or into: the
/// operator home in both lexical and lenient-canonical form, and every
/// runtime socket root (`/run`, `/var/run`, `/tmp`, `/var/tmp`) in both
/// spellings (for example `/var/run` is a symlink to `/run`).
fn protected_roots(host_home: &Path, canonical_home: &Path) -> Vec<PathBuf> {
    let mut roots = vec![host_home.to_path_buf(), canonical_home.to_path_buf()];
    for root in RUNTIME_SOCKET_ROOTS {
        let lexical = PathBuf::from(root);
        roots.push(lexical.clone());
        roots.push(std::fs::canonicalize(&lexical).unwrap_or(lexical));
    }
    roots
}

/// Validate a symlink encountered during the recursive credential audit:
/// its target must not name a denied credential entry and must not resolve
/// (raw, lexically, in kernel order, or via lenient canonicalization) into
/// or above any protected root supplied by the caller (the operator home in
/// lexical/canonical form and every runtime socket shield in both spellings,
/// plus any explicit mount shield).
///
/// Codex R5 P2-4: `approved_root` is the canonical root of the approved bind
/// tree being scanned. A symlink whose ABSOLUTE resolved form stays
/// component-wise inside `canonicalize_lenient(approved_root)` is an internal
/// link (for example `ws/link -> ws/subdir` where the workspace itself lives
/// under the protected `/tmp` root) and the protected-root overlap rejection is
/// skipped for that candidate. The credential-name checks run for every
/// candidate regardless, so an internal link to `ws/.ssh/id_rsa` or
/// `ws/.cargo/credentials` is still rejected; a target that escapes the
/// approved root into a protected/shielded root is still rejected.
fn check_symlink_target_safe_roots(
    link: &Path,
    roots: &[PathBuf],
    allow_cargo_registry: bool,
    approved_root: Option<&Path>,
    env_roots: &CredentialEnvRoots,
) -> Result<(), SandboxError> {
    let target = std::fs::read_link(link).map_err(|error| {
        invalid_path(
            link,
            format!("cannot read symlink target while auditing credentials: {error}"),
        )
    })?;
    let lexical = resolve_link_target(link, &target);
    let kernel = resolve_symlink_target_kernel_order(link, &target)?;
    let canonical = canonicalize_lenient(&lexical).unwrap_or_else(|| lexical.clone());
    let kernel_canonical = canonicalize_lenient(&kernel).unwrap_or_else(|| kernel.clone());
    // The canonical approved root is computed once; callers normally pass an
    // already-canonical root, but lenient canonicalization makes the bypass
    // robust to symlinked temp parents (e.g. `/tmp -> /private/tmp`).
    let approved_canonical = approved_root
        .and_then(canonicalize_lenient)
        .or_else(|| approved_root.map(Path::to_path_buf));
    // The raw target is checked too so a credential component spelled in a
    // relative target is caught even when an intermediate component is
    // missing; the absolute resolved forms carry the containment checks.
    let candidates: [&Path; 5] = [
        target.as_path(),
        &lexical,
        &kernel,
        &canonical,
        &kernel_canonical,
    ];
    for candidate in candidates {
        if let Some(denied) =
            secret_entry_hit_with_roots(candidate, allow_cargo_registry, env_roots)
        {
            return Err(invalid_path(
                link,
                format!(
                    "symlink `{}` points at denied credential entry '{denied}' \
                     (target resolves to `{}`)",
                    link.display(),
                    candidate.display()
                ),
            ));
        }
        // R5 P2-4: an absolute candidate whose lenient-canonical form is
        // inside the approved bind root is an internal symlink; do not apply
        // the protected-root overlap rule to it. Relative candidates never
        // carry an absolute containment answer and keep the lexical check.
        let inside_approved = match &approved_canonical {
            Some(approved) if candidate.is_absolute() => {
                let resolved =
                    canonicalize_lenient(candidate).unwrap_or_else(|| candidate.to_path_buf());
                resolved == *approved || resolved.starts_with(approved)
            }
            _ => false,
        };
        for root in roots {
            if paths_overlap(candidate, root) && !inside_approved {
                return Err(invalid_path(
                    link,
                    format!(
                        "symlink `{}` escapes into protected root `{}` (target \
                         resolves to `{}`); replace the link or choose a different \
                         mounted root",
                        link.display(),
                        root.display(),
                        candidate.display()
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Maximum directory depth the credential tree walk descends (Codex R7
/// P1-2; shared with the socket walk in `bwrap.rs` via this `pub(crate)`
/// constant, Codex R8 P1-1). The `(dev, ino)` active-ancestor stacks of
/// [`crate::bwrap::ActiveAncestorDirs`] break bind-mount cycles (an ancestor
/// bind of a directory onto its own descendant makes the tree re-entrant), and
/// this absolute cap is defense-in-depth against pathological or adversarial
/// deep trees. Exceeding it fails closed.
pub(crate) const MAX_AUDIT_TREE_DEPTH: usize = 256;

/// One event of the credential-tree explicit-stack walk.
enum SecretWalkEvent {
    /// Enter a directory at the given depth from the scan root.
    Enter { path: PathBuf, depth: usize },
    /// Leave a directory whose kernel identity was inserted on enter; pop the
    /// matching `(dev, ino)` stack frame in the shared active-ancestor tracker.
    Exit { dev: u64, ino: u64 },
}

/// Recursively audit an existing directory tree for credential entries.
///
/// The walk is explicit-stack and never follows symlinks: every entry's type
/// comes from [`std::fs::DirEntry::file_type`] (the directory entry's own
/// `d_type`), symlinks are validated by
/// [`check_symlink_target_safe_roots`] against `roots` and not descended, and
/// real subdirectories are pushed onto the stack. Every visited entry path is
/// run through [`secret_entry_hit_with_cargo`] (with the caller's cargo
/// carve-out flag), so a credential store or file nested at
/// any depth (for example `toolchain/root/.ssh/id_rsa` or
/// `tree/nested/.pgpass`) is caught. Any unreadable directory or entry fails
/// closed. Returns the offending entry path when one is found.
///
/// Cycle safety (Codex R7 P1-2; R8 P1-1 fail-closed mount identity): each
/// entered directory is identified by `(mnt_id, st_dev, st_ino)` via
/// [`crate::bwrap::audit_directory_identity`] and adjudicated by the shared
/// [`crate::bwrap::ActiveAncestorDirs`] DFS stack (insert on Enter, remove on
/// Exit). A re-entrant bind topology — e.g. a bind of `root` onto
/// `root/sub/anchor`, which shares `(dev, ino)` but has a distinct `mnt_id` at
/// the alias and then loops on the same mount id deeper — therefore
/// terminates: the re-entered identity with a matching mount id is already an
/// active ancestor and that branch is skipped, while distinct mount aliases of
/// the same tree are still scanned under their own paths. When the Linux mount
/// id cannot be read for a repeated `(dev, ino)` (current or active frame is
/// `None`), the topology is ambiguous between a same-mount cycle and a
/// distinct ancestor-bind exposure and the walk FAILS CLOSED. Depth is bounded
/// by [`MAX_AUDIT_TREE_DEPTH`].
///
/// `approved_root` is threaded to the symlink validator (Codex R5 P2-4); pass
/// `None` when the scan has no single approved bind root (the strict legacy
/// behavior).
fn scan_tree_for_secret_entries(
    dir: &Path,
    roots: &[PathBuf],
    allow_cargo_registry: bool,
    approved_root: Option<&Path>,
    env_roots: &CredentialEnvRoots,
) -> Result<Option<PathBuf>, SandboxError> {
    let mut active_ancestors = crate::bwrap::ActiveAncestorDirs::new();
    let mut stack: Vec<SecretWalkEvent> = vec![SecretWalkEvent::Enter {
        path: dir.to_path_buf(),
        depth: 0,
    }];
    while let Some(event) = stack.pop() {
        match event {
            SecretWalkEvent::Exit { dev, ino } => {
                active_ancestors.exit(dev, ino);
            }
            SecretWalkEvent::Enter {
                path: current,
                depth,
            } => {
                if depth > MAX_AUDIT_TREE_DEPTH {
                    return Err(invalid_path(
                        &current,
                        format!(
                            "credential audit tree exceeds maximum depth \
                             {MAX_AUDIT_TREE_DEPTH}; refusing to walk a potentially cyclic \
                             bind-mount topology"
                        ),
                    ));
                }
                let identity = crate::bwrap::audit_directory_identity(&current)?;
                if let Some((mnt_id, dev, ino)) = identity {
                    match active_ancestors.enter(mnt_id, dev, ino)? {
                        crate::bwrap::AncestorEnter::Proceed => {
                            stack.push(SecretWalkEvent::Exit { dev, ino });
                        }
                        crate::bwrap::AncestorEnter::CycleSkip => {
                            // Proven same-mount cycle: skip this branch (no
                            // Exit was pushed because this Enter did not push).
                            continue;
                        }
                    }
                }
                let entries = std::fs::read_dir(&current).map_err(|error| {
                    invalid_path(
                        &current,
                        format!("cannot read host directory to audit credential entries: {error}"),
                    )
                })?;
                for entry in entries {
                    let entry = entry.map_err(|error| {
                        invalid_path(
                            &current,
                            format!(
                                "cannot read a directory entry while auditing credentials: {error}"
                            ),
                        )
                    })?;
                    let path = entry.path();
                    if secret_entry_hit_with_roots(&path, allow_cargo_registry, env_roots).is_some()
                    {
                        return Ok(Some(path));
                    }
                    let file_type = entry.file_type().map_err(|error| {
                        invalid_path(
                            &path,
                            format!(
                                "cannot stat directory entry while auditing credentials: {error}"
                            ),
                        )
                    })?;
                    if file_type.is_symlink() {
                        check_symlink_target_safe_roots(
                            &path,
                            roots,
                            allow_cargo_registry,
                            approved_root,
                            env_roots,
                        )?;
                        continue;
                    }
                    if file_type.is_dir() {
                        stack.push(SecretWalkEvent::Enter {
                            path,
                            depth: depth + 1,
                        });
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Shared fail-closed validation for every host path that is bind-mounted
/// after the home shield: the gate workspace and each explicitly approved
/// toolchain/SDK path.
///
/// Four layers are applied:
/// 1. Lexical normalization (absolute, no `..`/NUL) plus rejection of the
///    host home itself and any lexical ancestor of it (`/`, `/home`, ...)
///    and of any runtime socket shield root or ancestor that would cover
///    `/tmp`, `/var/tmp`, `/run`, or `/var/run` (`/`, `/var`, ...).
/// 2. Lexical denial of every known credential-store component/file name
///    (works for synthetic paths that do not exist on disk), including the
///    explicit `.cargo` state machine.
/// 3. Real-path resolution via [`canonicalize_lenient`]: reject symlink aliases
///    whose canonical target equals the canonical host home, is an ancestor of
///    it, covers a canonical runtime shield, or traverses a denied credential
///    entry.
/// 4. For an existing directory, recursively audit every depth for credential
///    stores/files and validate every symlink target (non-following walk).
///
/// `role` is the caller-facing noun used in error messages.
///
/// `allow_cargo_exception` controls the explicit `.cargo/registry` and
/// `.cargo/bin` carve-outs (Codex R6 P1-5): read-only approved toolchain
/// binds pass `true`; the writable gate workspace (`tree_rw`) passes
/// `false`, so a writable tree rooted at `~/.cargo/bin` is rejected as a
/// credential/toolchain directory rather than granted the shim exception.
fn validate_host_mapped_path(
    path: &Path,
    host_home: &Path,
    role: &str,
    allow_cargo_exception: bool,
) -> Result<PathBuf, SandboxError> {
    let normalized_home = normalize_abs_path(host_home)?;
    let env_roots = CredentialEnvRoots::from_env_for_home(&normalized_home);
    validate_host_mapped_path_with_roots(
        path,
        &normalized_home,
        role,
        allow_cargo_exception,
        &env_roots,
    )
}

fn validate_host_mapped_path_with_roots(
    path: &Path,
    host_home: &Path,
    role: &str,
    allow_cargo_exception: bool,
    env_roots: &CredentialEnvRoots,
) -> Result<PathBuf, SandboxError> {
    let normalized = normalize_abs_path(path)?;
    let home = normalize_abs_path(host_home)?;

    if is_home_or_ancestor(&normalized, &home) {
        return Err(invalid_path(
            &normalized,
            format!(
                "{role} must not be the host home itself or an ancestor of it \
                 (such as `/` or `/home`): mounting it would expose the whole \
                 home credential store through the sandbox"
            ),
        ));
    }
    if let Some(shield) = runtime_shield_covering(&normalized) {
        return Err(invalid_path(
            &normalized,
            format!(
                "{role} `{}` covers the runtime socket shield `{shield}` (it is \
                 the shield root or an ancestor of it); bind only a specific \
                 sub-path so the `/tmp`/`/run`/... tmpfs shields stay intact",
                normalized.display()
            ),
        ));
    }
    if let Some(denied) = secret_entry_hit_with_roots(&normalized, allow_cargo_exception, env_roots)
    {
        return Err(invalid_path(
            &normalized,
            format!("{role} crosses denied credential entry '{denied}'"),
        ));
    }

    let home_resolved = canonicalize_lenient(&home).unwrap_or_else(|| home.clone());
    let protected = protected_roots(&home, &home_resolved);
    if let Some(candidate_resolved) = canonicalize_lenient(&normalized) {
        if candidate_resolved == home_resolved || home_resolved.starts_with(&candidate_resolved) {
            return Err(invalid_path(
                &normalized,
                format!(
                    "{role} resolves to the host home or an ancestor of it \
                     (symlink alias or bind mount?); canonical candidate `{}` \
                     vs canonical host home `{}`",
                    candidate_resolved.display(),
                    home_resolved.display()
                ),
            ));
        }
        if let Some(shield) = runtime_shield_covering(&candidate_resolved) {
            return Err(invalid_path(
                &normalized,
                format!(
                    "{role} resolves to a path covering runtime socket shield \
                     `{shield}` (canonical candidate `{}`); a symlink alias must \
                     not re-expose `/run`/`/tmp` sockets",
                    candidate_resolved.display()
                ),
            ));
        }
        if let Some(denied) =
            secret_entry_hit_with_roots(&candidate_resolved, allow_cargo_exception, env_roots)
        {
            return Err(invalid_path(
                &normalized,
                format!(
                    "{role} resolves through denied credential entry '{denied}' \
                     (canonical path `{}`)",
                    candidate_resolved.display()
                ),
            ));
        }
        if std::fs::metadata(&candidate_resolved).is_ok_and(|metadata| metadata.is_dir())
            && let Some(secret_entry) = scan_tree_for_secret_entries(
                &candidate_resolved,
                &protected,
                allow_cargo_exception,
                Some(&candidate_resolved),
                env_roots,
            )?
        {
            return Err(invalid_path(
                &normalized,
                format!(
                    "{role} directory tree contains a protected credential \
                     entry `{}` at some depth; move the credential store out of \
                     the mounted tree or choose a different {role} root",
                    secret_entry.display()
                ),
            ));
        }
    }
    Ok(normalized)
}

/// Return the runtime shield root that `candidate` equals or is an ancestor
/// of (component-wise), e.g. candidate `/var` covers shield `/var/run`, and
/// candidate `/` covers every shield. Returns `None` for a descendant such
/// as `/tmp/gate/candidate`, which may be bound as a stacked sub-path.
///
/// Each shield is checked in BOTH its lexical spelling and its
/// `canonicalize`d form, so alias spellings such as `/var/run -> /run`
/// (or a macOS-style `/private/tmp`) cannot bypass the covering check.
///
/// `pub(crate)` because the sequential mount-layout state machine in
/// [`crate::bwrap::validate_final_mount_layout`] applies the same runtime-root
/// covering predicate to earlier Symlink alias targets (Codex R4 P1-1).
pub(crate) fn runtime_shield_covering(candidate: &Path) -> Option<&'static str> {
    for root in RUNTIME_SOCKET_ROOTS {
        let lexical = Path::new(root);
        let canonical = std::fs::canonicalize(lexical).unwrap_or_else(|_| lexical.to_path_buf());
        if candidate == lexical
            || lexical.starts_with(candidate)
            || candidate == canonical.as_path()
            || canonical.starts_with(candidate)
        {
            return Some(root);
        }
    }
    None
}

/// Validate the gate workspace (the read-write candidate tree) before it is
/// bind-mounted after the home and runtime shields.
///
/// See the private `validate_host_mapped_path` helper for the full
/// lexical/real-path/entry checks. The writable workspace never receives
/// the `.cargo/registry`/`.cargo/bin` carve-outs (Codex R6 P1-5): a writable
/// mount rooted at `~/.cargo/bin` (or any `.cargo` tree) must fail closed.
pub fn validate_workspace_path(
    workspace: &Path,
    host_home: &Path,
) -> Result<PathBuf, SandboxError> {
    validate_host_mapped_path(workspace, host_home, "workspace", false)
}

/// Validate an explicit toolchain/SDK path approved for a read-only bind
/// through the `host_home` tmpfs shield.
///
/// The path must be absolute and lexically normalized, must not be the shield
/// root itself or an ancestor of it, must not lexically or canonically point
/// at a known credential store/secret file (including symlink aliases), and
/// an existing directory must not directly contain credential entries.
/// Approval is explicit per path; nothing under the real home is restored
/// implicitly. The read-only toolchain context keeps the `.cargo`
/// `registry`/`bin` carve-outs (Codex R5 P2-5 / R6 P1-5).
///
/// A colon byte is rejected (Codex R6 P2-5): [`SandboxProfile::gate_build`]
/// joins every approved toolchain directory into the colon-separated
/// deterministic `PATH`, so a path containing `:` would split into two bogus
/// entries.
pub fn validate_approved_toolchain_path(
    path: &Path,
    host_home: &Path,
) -> Result<PathBuf, SandboxError> {
    if path.as_os_str().as_encoded_bytes().contains(&b':') {
        return Err(SandboxError::InvalidPath {
            path: path.display().to_string(),
            reason: "approved toolchain path must not contain ':' because the gate PATH is \
                     built by joining approved toolchain directories with ':'"
                .to_string(),
        });
    }
    validate_host_mapped_path(path, host_home, "approved toolchain path", true)
}

/// Build the protected-root list for a final gate bind-source audit: the four
/// runtime socket roots in both lexical and canonical spelling, plus every
/// explicit mount shield destination (`shields`, normalized lexical and
/// lenient-canonical forms).
fn gate_audit_protected_roots(shields: &[PathBuf]) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for root in RUNTIME_SOCKET_ROOTS {
        let lexical = PathBuf::from(root);
        roots.push(lexical.clone());
        roots.push(std::fs::canonicalize(&lexical).unwrap_or(lexical));
    }
    for shield in shields {
        if let Ok(normalized) = normalize_abs_path(shield) {
            roots.push(normalized.clone());
            roots.push(canonicalize_lenient(&normalized).unwrap_or(normalized));
        }
    }
    roots
}

/// Build the "directory tree contains a credential entry" error.
fn credential_tree_error(root: &Path, hit: &Path) -> SandboxError {
    invalid_path(
        root,
        format!(
            "bind source directory tree contains a protected credential entry `{}` at some depth; \
             move the credential store out of the mounted tree or choose a different source",
            hit.display()
        ),
    )
}

/// Audit ONE final gate-profile generic bind source (`RoBind`/`RoBindTry`/
/// `RwBind`) at plan time.
///
/// The preset constructors validate their own inputs, but callers may mutate
/// `profile.mounts` afterwards (or build a profile literal), so
/// [`crate::bwrap::BwrapBackend::plan`] repeats the full audit on every
/// non-FHS generic bind of `GateBuild`/`GateScenario`:
///
/// 1. The normalized lexical and lenient-canonical source forms must not name
///    a credential entry and must not COVER a protected shield root (the
///    source equals a shield or is an ancestor of it; a descendant such as
///    `/tmp/gate/candidate` stacked on the `/tmp` shield is the intended
///    shape and passes).
/// 2. The source is classified with `symlink_metadata` BEFORE any directory
///    walk (P2-1): a missing source is accepted (best-effort/`RoBindTry`
///    semantics; strict binds are enforced by bwrap), a socket source is
///    rejected (it must use [`MountSpec::UnixSocketBind`]), a regular file
///    needs no tree walk, and a real directory (or a symlink to one) gets
///    the non-following recursive credential + kernel-order symlink audit.
///
/// `shields` are the normalized non-root Tmpfs destinations already present
/// in the mount stream. `check_cargo_exception` enables the
/// `.cargo/registry` cache carve-out for the preset toolchain binds.
///
/// `is_try` mirrors bwrap's `--ro-bind-try` semantics: when the bind source
/// is a symlink whose target does not exist at PLAN time, the link itself is
/// still a valid mount source for `--ro-bind-try` (bwrap skips the bind when
/// the source is absent inside the namespace setup). Planning records the
/// `DanglingSymlink` classification via `classify_generic_bind_source`, and
/// `verify_pinned_mounts` re-checks the source at launch time, so a target
/// that appears later is still gated. A dangling link whose lexical target
/// crosses a protected runtime root is STILL rejected here by
/// `check_symlink_target_safe_roots` (the safe-roots check runs first and is
/// mode-independent); only an otherwise-safe dangling target is tolerated.
#[allow(clippy::too_many_lines)] // one gate bind's ordered source/credential/shield checks
pub(crate) fn audit_gate_bind_source_with_mode(
    src: &Path,
    dst: &Path,
    shields: &[PathBuf],
    host_home: Option<&Path>,
    check_cargo_exception: bool,
    is_try: bool,
) -> Result<(), SandboxError> {
    let src_norm = normalize_abs_path(src)?;
    let dst_norm = normalize_abs_path(dst)?;
    let roots = gate_audit_protected_roots(shields);
    let src_canon = canonicalize_lenient(&src_norm).unwrap_or_else(|| src_norm.clone());
    // R5 P2-4: the canonical bind source is the approved root for internal
    // symlink containment; for a symlink-to-directory this follows the link
    // to the same `target_resolved` used for the tree scan below.
    let approved_root = src_canon.clone();
    let env_roots = credential_env_roots_for_home(host_home);

    for form in [&src_norm, &src_canon] {
        if let Some(denied) = secret_entry_hit_with_roots(form, check_cargo_exception, &env_roots) {
            return Err(invalid_path(
                form,
                format!(
                    "gate bind source `{}` (destination `{}`) crosses denied credential entry \
                     '{denied}'",
                    src_norm.display(),
                    dst_norm.display()
                ),
            ));
        }
        // Directional cover check against the runtime roots (lex + canon).
        if let Some(shield) = runtime_shield_covering(form) {
            return Err(invalid_path(
                &src_norm,
                format!(
                    "gate bind source `{}` (destination `{}`) covers runtime socket shield \
                     `{shield}`; bind only a specific sub-path so the tmpfs shields stay intact",
                    src_norm.display(),
                    dst_norm.display()
                ),
            ));
        }
        // Directional cover check against caller-supplied stream shields.
        for root in &roots {
            if form == root.as_path() || root.starts_with(form) {
                return Err(invalid_path(
                    &src_norm,
                    format!(
                        "gate bind source `{}` (destination `{}`) equals or is an ancestor of \
                         an earlier mount shield `{}`; mounting it would defeat the shield",
                        src_norm.display(),
                        dst_norm.display(),
                        root.display()
                    ),
                ));
            }
        }
    }

    match std::fs::symlink_metadata(&src_norm) {
        Ok(metadata) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileTypeExt;
                if metadata.file_type().is_socket() {
                    return Err(invalid_path(
                        &src_norm,
                        "gate generic bind source is a Unix domain socket; mount it through \
                         MountSpec::UnixSocketBind with an allow-listed, identity-pinned socket \
                         instead of a generic directory/file bind",
                    ));
                }
            }
            if metadata.file_type().is_symlink() {
                // Codex R6 P2-4: the bind source ITSELF is a symlink. Passing
                // `Some(&approved_root)` (the lenient-canonical form of this
                // very link, i.e. its followed target) made the containment
                // check compare the target against itself and bypass every
                // protected-root rejection. The top-level link is therefore
                // audited with NO approved root; only symlinks encountered
                // INSIDE the verified target tree get `Some(&target_resolved)`
                // below.
                check_symlink_target_safe_roots(
                    &src_norm,
                    &roots,
                    check_cargo_exception,
                    None,
                    &env_roots,
                )?;
                // Classify the link target without descending the link itself.
                match std::fs::metadata(&src_norm) {
                    Ok(target_meta) if target_meta.is_dir() => {
                        let target_resolved =
                            canonicalize_lenient(&src_norm).unwrap_or_else(|| src_norm.clone());
                        if let Some(hit) = scan_tree_for_secret_entries(
                            &target_resolved,
                            &roots,
                            check_cargo_exception,
                            Some(&target_resolved),
                            &env_roots,
                        )? {
                            return Err(credential_tree_error(&src_norm, &hit));
                        }
                    }
                    Ok(_) => {
                        // Regular file, socket, FIFO or device target: the
                        // socket audit pass handles socket classification.
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound && is_try => {
                        // Codex R7 P2-5: `--ro-bind-try` on a symlink whose
                        // target is currently absent is tolerated at plan
                        // time once the lexical safe-roots check above has
                        // passed. The planner classifies the source as
                        // `DanglingSymlink` and `verify_pinned_mounts`
                        // re-audits at launch; strict `RoBind` (is_try=false)
                        // keeps failing closed below.
                        return Ok(());
                    }
                    Err(error) => {
                        return Err(invalid_path(
                            &src_norm,
                            format!("cannot follow gate bind symlink target: {error}"),
                        ));
                    }
                }
            } else if metadata.file_type().is_dir()
                && let Some(hit) = scan_tree_for_secret_entries(
                    &src_norm,
                    &roots,
                    check_cargo_exception,
                    Some(&approved_root),
                    &env_roots,
                )?
            {
                return Err(credential_tree_error(&src_norm, &hit));
            }
            // Regular files, FIFOs and devices are accepted as ordinary binds.
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            // The source does not exist at plan time (a synthetic gate path
            // provisioned later, or a best-effort bind): nothing to audit.
        }
        Err(error) => {
            return Err(invalid_path(
                &src_norm,
                format!("cannot stat gate bind source while auditing credentials: {error}"),
            ));
        }
    }
    Ok(())
}

/// Re-run the recursive credential audit for an audited gate directory at
/// launch time.
///
/// A credential entry (`.pgpass`, `.ssh/id_rsa`, ...) planted inside an
/// audited mount tree between [`SandboxBackend::plan`] and
/// [`crate::backend::ExecutionPlan::prepare_launch`] must refuse the launch
/// rather than carry the secret into the sandbox.
///
/// Codex R5 P1-4/P2-4: `shield_roots` are the order-aware earlier Tmpfs
/// destinations recorded on the [`crate::backend::AuditedDir`] (the R4
/// implementation dropped them and rebuilt an empty shield set), and
/// `approved_root` preserves the internal-symlink containment carve-out used
/// at plan time.
///
/// Codex R6 P1-5: `allow_cargo_exception` is the record's
/// [`crate::backend::AuditedDir::allow_cargo_exception`] flag — `true` only
/// for read-only toolchain binds; writable workspace rescans run with the
/// strict `.cargo` policy.
pub(crate) fn rescan_directory_credentials(
    src: &Path,
    shield_roots: &[PathBuf],
    approved_root: Option<&Path>,
    allow_cargo_exception: bool,
    host_home: Option<&Path>,
) -> Result<(), SandboxError> {
    let roots = gate_audit_protected_roots(shield_roots);
    let env_roots = credential_env_roots_for_home(host_home);
    if env_roots.unresolved_process_home {
        return Err(invalid_path(
            src,
            "cannot verify credential roots: host_home is unset and process HOME/UID passwd lookup failed",
        ));
    }
    if let Some(hit) = scan_tree_for_secret_entries(
        src,
        &roots,
        allow_cargo_exception,
        approved_root,
        &env_roots,
    )? {
        return Err(invalid_path(
            src,
            format!(
                "credential entry `{}` appeared in audited mount tree `{}` after planning; \
                 refusing launch",
                hit.display(),
                src.display()
            ),
        ));
    }
    Ok(())
}

/// Validate the optional PostgreSQL Unix-domain socket path exposed after the
/// `/run`, `/var/run`, `/tmp`, and `/var/tmp` tmpfs shields.
///
/// This is a thin wrapper over the private `validate_unix_socket_source`
/// helper; the path must exist at plan time, be a real Unix socket, and pass
/// the shared trusted ancestor chain. Missing paths fail closed (the gate
/// provisions PostgreSQL before planning the scenario).
pub fn validate_pg_socket_path(pg_socket: &Path) -> Result<PathBuf, SandboxError> {
    validate_unix_socket_source(pg_socket).map(|(normalized, _)| normalized)
}

/// Strict validation for a host Unix socket explicitly bind-mounted into a
/// gate scenario (`MountSpec::UnixSocketBind`, including the PostgreSQL
/// socket).
///
/// The source must:
/// - be an absolute lexically normalized path with no NUL/`..`;
/// - not be `/` or one of the runtime socket roots (`/run`, `/var/run`,
///   `/tmp`, `/var/tmp`) either lexically or after lenient canonicalization
///   (this catches the `/var/run -> /run` alias);
/// - exist and be a real `S_IFSOCK` inode according to `symlink_metadata`
///   (symlinks, regular files, directories, and FIFOs fail closed; a missing
///   socket is an error rather than a deferred launch failure);
/// - pass [`validate_trusted_ancestor_chain`].
///
/// Returns the normalized path and the source metadata (used to record the
/// identity pin in the execution plan).
pub(crate) fn validate_unix_socket_source(
    path: &Path,
) -> Result<(PathBuf, std::fs::Metadata), SandboxError> {
    let normalized = normalize_abs_path(path)?;
    for root in RUNTIME_SOCKET_ROOTS {
        let root_path = normalize_abs_path(Path::new(root))?;
        if normalized == root_path {
            return Err(invalid_path(
                &normalized,
                format!(
                    "UnixSocketBind source must name the socket file, not the whole runtime directory `{root}`"
                ),
            ));
        }
    }
    if let Some(resolved) = canonicalize_lenient(&normalized) {
        if resolved.as_os_str() == "/" {
            return Err(invalid_path(
                &normalized,
                "UnixSocketBind source must not resolve to the filesystem root `/`",
            ));
        }
        for root in RUNTIME_SOCKET_ROOTS {
            let root_canonical =
                std::fs::canonicalize(Path::new(root)).unwrap_or_else(|_| PathBuf::from(root));
            if resolved == root_canonical {
                return Err(invalid_path(
                    &normalized,
                    format!(
                        "UnixSocketBind source resolves to the whole runtime directory `{root}`"
                    ),
                ));
            }
        }
    }
    let metadata = std::fs::symlink_metadata(&normalized).map_err(|error| {
        invalid_path(
            &normalized,
            format!(
                "UnixSocketBind source cannot be stat'd with symlink_metadata; the socket must \
                 exist at plan time: {error}"
            ),
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if !metadata.file_type().is_socket() {
            return Err(invalid_path(
                &normalized,
                "UnixSocketBind source must be a real Unix domain socket (symlinks, regular \
                 files, directories and FIFOs are rejected)"
                    .to_string(),
            ));
        }
    }
    #[cfg(not(unix))]
    {
        let _ = metadata;
        return Err(SandboxError::UnsupportedOnHost(
            "Unix socket validation is only supported on Unix hosts".to_string(),
        ));
    }
    validate_trusted_ancestor_chain(&normalized, &metadata)?;
    Ok((normalized, metadata))
}

/// Validate the full trusted ancestor chain of a pinned mount source
/// ([`crate::backend::PinnedMountKind::MaskFile`] or
/// [`crate::backend::PinnedMountKind::UnixSocket`]).
///
/// Every ancestor from the leaf's immediate parent up to `/` must:
/// - be a real directory according to `symlink_metadata` (a symlink in any
///   ancestor component is rejected without following it);
/// - have a canonical path equal to its lexical path (no symlink aliases);
/// - for the immediate parent: be owned by root or by the leaf's owner, and
///   have no group/other write bits (`mode & 0o022 == 0`);
/// - for every higher ancestor: be owned by root or the leaf's owner, and
///   have no group/other write bits (`mode & 0o022 == 0`), unless it is a
///   root-owned sticky directory (the `/tmp` pattern:
///   `uid == 0 && mode & 0o1000 != 0`), where the sticky bit prevents
///   deletion/rename of another user's entries even though the directory is
///   world-writable.
///
/// The leaf metadata supplies the leaf owner uid. All failures are
/// [`SandboxError::InvalidPath`] so callers fail closed before emitting the
/// mount.
pub(crate) fn validate_trusted_ancestor_chain(
    leaf: &Path,
    leaf_meta: &std::fs::Metadata,
) -> Result<(), SandboxError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let leaf_uid = leaf_meta.uid();
        let mut current = leaf
            .parent()
            .map_or_else(|| PathBuf::from("/"), Path::to_path_buf);
        let mut immediate = true;
        loop {
            let metadata = std::fs::symlink_metadata(&current).map_err(|error| {
                invalid_path(
                    &current,
                    format!("trusted ancestor chain cannot stat directory: {error}"),
                )
            })?;
            if !metadata.file_type().is_dir() {
                return Err(invalid_path(
                    &current,
                    "ancestor in the trusted chain is not a real directory (a symlink component?)",
                ));
            }
            let canonical = std::fs::canonicalize(&current).map_err(|error| {
                invalid_path(
                    &current,
                    format!("trusted ancestor chain cannot canonicalize directory: {error}"),
                )
            })?;
            if canonical != current {
                return Err(invalid_path(
                    &current,
                    format!(
                        "ancestor path contains a symlink component: lexical `{}` but canonical `{}`",
                        current.display(),
                        canonical.display()
                    ),
                ));
            }
            if immediate {
                if metadata.uid() != 0 && metadata.uid() != leaf_uid {
                    return Err(invalid_path(
                        &current,
                        format!(
                            "immediate parent of the pinned source must be owned by root or the \
                             source owner (parent uid={}, source uid={leaf_uid})",
                            metadata.uid()
                        ),
                    ));
                }
                if metadata.mode() & 0o022 != 0 {
                    return Err(invalid_path(
                        &current,
                        format!(
                            "immediate parent of the pinned source is group/other-writable \
                             (mode {:04o}); an attacker could swap the mount source",
                            metadata.mode() & 0o7777
                        ),
                    ));
                }
            } else if metadata.uid() != 0 && metadata.uid() != leaf_uid {
                return Err(invalid_path(
                    &current,
                    format!(
                        "ancestor directory must be owned by root or the source owner \
                         (uid={}, source uid={leaf_uid})",
                        metadata.uid()
                    ),
                ));
            } else if metadata.mode() & 0o022 != 0
                && !(metadata.uid() == 0 && metadata.mode() & 0o1000 != 0)
            {
                return Err(invalid_path(
                    &current,
                    format!(
                        "ancestor directory is group/other-writable (mode {:04o}) without the \
                         root-owned sticky bit (the /tmp pattern); refuse the pinned mount source",
                        metadata.mode() & 0o7777
                    ),
                ));
            }
            immediate = false;
            if current.as_os_str() == "/" {
                break;
            }
            let Some(parent) = current.parent() else {
                break;
            };
            current = parent.to_path_buf();
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (leaf, leaf_meta);
        Err(SandboxError::UnsupportedOnHost(
            "trusted ancestor chain validation is only supported on Unix hosts".to_string(),
        ))
    }
}

/// Validate the explicit host home that is shielded with a private tmpfs.
///
/// The home must be an absolute, lexically normalized path other than `/`
/// (shielding `/` would hide the entire host root from the sandbox).
pub fn validate_host_home(host_home: &Path) -> Result<PathBuf, SandboxError> {
    let normalized = normalize_abs_path(host_home)?;
    if normalized.as_os_str() == "/" {
        return Err(SandboxError::InvalidPath {
            path: "/".to_string(),
            reason: "host_home must not be the filesystem root".to_string(),
        });
    }
    Ok(normalized)
}

#[cfg(all(test, unix))]
mod r4_profile_shield_tests {
    use std::path::Path;

    use super::runtime_shield_covering;

    #[test]
    fn runtime_shield_covering_checks_lexical_ancestors_and_aliases() {
        // `/var` is a component-wise lexical ancestor of the `/var/run`
        // shield spelling; `/var/run` itself aliases `/run` on systemd hosts.
        assert_eq!(runtime_shield_covering(Path::new("/var")), Some("/var/run"));
        assert_eq!(
            runtime_shield_covering(Path::new("/var/run")),
            Some("/var/run")
        );
        assert_eq!(runtime_shield_covering(Path::new("/run")), Some("/run"));
        // Descendant sub-paths of a shield are the intended stacking shape
        // and must NOT be reported as covering the shield root.
        assert_eq!(
            runtime_shield_covering(Path::new("/tmp/gate/candidate")),
            None
        );
        assert_eq!(runtime_shield_covering(Path::new("/opt/ok")), None);
    }
}

/// Codex R7 P2-5/P2-7 inline coverage for the `RoBindTry` dangling-symlink
/// mode split and the colon-byte `PATH` entry guard.
#[cfg(all(test, unix))]
mod r7_profile_tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{audit_gate_bind_source_with_mode, gate_build_path};

    static R7_PROFILE_NEXT: AtomicU64 = AtomicU64::new(0);

    /// Create a fresh fixture directory under `/dev/shm`.
    ///
    /// The F7 safe-target cases need the dangling symlink TARGET to lie
    /// outside `RUNTIME_SOCKET_ROOTS` (`/run`, `/var/run`, `/tmp`,
    /// `/var/tmp`): `check_symlink_target_safe_roots` applies bidirectional
    /// overlap against those roots for every symlink target candidate, so a
    /// fixture under `/tmp` pointing at a sibling under `/tmp` is correctly
    /// rejected as escaping into a runtime root. `/dev/shm` is a standard
    /// Linux scratch tmpfs outside that set and is available both directly
    /// and inside the faithful bwrap runner (which supplies a working
    /// `--dev /dev` device tmpfs).
    fn r7_safe_scratch(label: &str) -> Option<PathBuf> {
        let ordinal = R7_PROFILE_NEXT.fetch_add(1, Ordering::Relaxed);
        let root = PathBuf::from(format!(
            "/dev/shm/n252-pr410-r7-profile-{label}-{}-{ordinal}",
            std::process::id()
        ));
        fs::create_dir_all(&root).ok()?;
        let _ = fs::set_permissions(&root, fs::Permissions::from_mode(0o700));
        Some(root)
    }

    #[test]
    fn r7_p2_7_colon_named_rustup_toolchain_bin_is_excluded_from_path() {
        // Codex R7 P2-7: a discovered rustup toolchain directory whose name
        // contains a colon (`toolchains/custom:debug/bin`) cannot be encoded
        // in the colon-joined PATH and must be dropped whole; the colon-free
        // sibling (`toolchains/clean/bin`) is still appended by the glob.
        let ordinal = R7_PROFILE_NEXT.fetch_add(1, Ordering::Relaxed);
        let rustup_home = std::env::temp_dir().join(format!(
            "n252-pr410-r7-rustup-{}-{ordinal}",
            std::process::id()
        ));
        let colon_bin = rustup_home.join("toolchains/custom:debug/bin");
        let clean_bin = rustup_home.join("toolchains/clean/bin");
        fs::create_dir_all(&colon_bin).expect("create colon-named toolchain bin");
        fs::create_dir_all(&clean_bin).expect("create clean toolchain bin");

        let path = gate_build_path(&[], &rustup_home);
        let text = path.to_string_lossy().into_owned();
        let segments: Vec<&str> = text.split(':').collect();
        let clean_segment = clean_bin.to_string_lossy().into_owned();
        assert!(
            !text.contains("custom:debug"),
            "colon-named toolchain entry must be omitted, got PATH={text}"
        );
        assert!(
            segments.contains(&clean_segment.as_str()),
            "colon-free toolchain bin must be present as one intact segment: {segments:?}"
        );
        // The corrupted split halves must not appear as standalone entries.
        assert!(
            !segments
                .iter()
                .any(|segment| segment.ends_with("/toolchains/custom")),
            "colon entry must not be split into a bogus `custom` segment: {segments:?}"
        );
        assert!(
            !segments
                .iter()
                .any(|segment| *segment == "debug/bin" || segment.ends_with("/debug/bin")),
            "colon entry must not be split into a bogus `debug/bin` segment: {segments:?}"
        );

        // An explicitly approved colon-bearing `bin` path is likewise dropped
        // at the PATH builder (the validator rejects it earlier in production).
        let approved_colon = PathBuf::from("/data00/rustup/toolchains/custom:debug/bin");
        let path_with_approved = gate_build_path(&[approved_colon], &rustup_home);
        assert!(
            !path_with_approved
                .to_string_lossy()
                .contains("custom:debug"),
            "approved colon path must not be emitted into PATH"
        );

        let _ = fs::remove_dir_all(&rustup_home);
    }

    #[test]
    fn r7_p2_5_ro_bind_try_dangling_safe_target_is_accepted() {
        // Codex R7 P2-5: a `RoBindTry` source that is itself a symlink to a
        // currently-absent target in a safe root passes the plan-time audit;
        // the mode-independent safe-roots check has already succeeded.
        let Some(root) = r7_safe_scratch("try-ok") else {
            eprintln!("R7 profile F7 unit: /dev/shm fixture unavailable; skipping");
            return;
        };
        let link = root.join("dangling-link");
        std::os::unix::fs::symlink(Path::new("absent-target"), &link)
            .expect("create dangling relative symlink");
        let dst = Path::new("/r7-profile-p2-5-try-dst");

        audit_gate_bind_source_with_mode(
            &link,
            dst,
            &[],
            Some(Path::new("/home/owner")),
            false,
            true,
        )
        .expect("RoBindTry dangling symlink with safe target must be tolerated");

        // Strict mode (is_try=false) fails closed on the same link.
        let err = audit_gate_bind_source_with_mode(
            &link,
            dst,
            &[],
            Some(Path::new("/home/owner")),
            false,
            false,
        )
        .expect_err("strict RoBind dangling symlink must be rejected");
        let message = err.to_string();
        assert!(
            message.contains("cannot follow gate bind symlink target"),
            "unexpected strict-mode error: {message}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r7_p2_5_ro_bind_try_dangling_into_run_is_rejected_by_safe_roots() {
        // Codex R7 P2-5: the dangling tolerance is NOT a protected-root
        // bypass. A RoBindTry link whose lexical target sits under `/run`
        // (even though the target does not exist yet) is rejected by
        // `check_symlink_target_safe_roots` BEFORE the dangling arm.
        let Some(root) = r7_safe_scratch("try-run") else {
            eprintln!("R7 profile F7 unit: /dev/shm fixture unavailable; skipping");
            return;
        };
        let nonce = R7_PROFILE_NEXT.fetch_add(1, Ordering::Relaxed);
        let protected_target = format!(
            "/run/n252-pr410-r7-p2-5-protected-{}-{nonce}",
            std::process::id()
        );
        let link = root.join("link-to-run");
        std::os::unix::fs::symlink(Path::new(&protected_target), &link)
            .expect("create symlink toward /run");
        let dst = Path::new("/r7-profile-p2-5-run-dst");

        let err = audit_gate_bind_source_with_mode(
            &link,
            dst,
            &[],
            Some(Path::new("/home/owner")),
            false,
            true,
        )
        .expect_err("RoBindTry dangling link into /run must still be rejected");
        let message = err.to_string();
        assert!(
            message.contains("protected root") || message.contains("/run"),
            "expected protected-root rejection, got: {message}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn r7_p2_5_strict_ro_bind_dangling_safe_target_is_rejected() {
        // Codex R7 P2-5: strict `RoBind` (and the default wrapper) keep the
        // fail-closed behavior for a dangling symlink even when the target is
        // in a safe root.
        let Some(root) = r7_safe_scratch("strict") else {
            eprintln!("R7 profile F7 unit: /dev/shm fixture unavailable; skipping");
            return;
        };
        let link = root.join("strict-dangling");
        let target = root.join("never-exists-target");
        std::os::unix::fs::symlink(&target, &link).expect("create absolute dangling symlink");
        let dst = Path::new("/r7-profile-p2-5-strict-dst");

        let err = audit_gate_bind_source_with_mode(
            &link,
            dst,
            &[],
            Some(Path::new("/home/owner")),
            false,
            false,
        )
        .expect_err("strict-mode dangling symlink must fail");
        assert!(
            err.to_string()
                .contains("cannot follow gate bind symlink target"),
            "{}",
            err
        );
        let _ = fs::remove_dir_all(&root);
    }
}

#[cfg(all(test, unix))]
mod audit57_credential_tests {
    use std::path::{Path, PathBuf};

    use super::{
        CredentialEnvRoots, default_home_credential_parts, env_root_spellings_from,
        secret_entry_hit_with_roots, validate_host_mapped_path_with_roots,
    };

    #[test]
    fn audit57_added_credential_stores_and_entries_are_denied() {
        let roots = CredentialEnvRoots::default();
        let cases: &[(&str, &str)] = &[
            ("/home/owner/.bundle/config", ".bundle"),
            ("/home/owner/.yarnrc.yml", ".yarnrc.yml"),
            ("/home/owner/.terraformrc", ".terraformrc"),
            (
                "/home/owner/.terraform.d/credentials.tfrc.json",
                ".terraform.d",
            ),
            ("/home/owner/.config/hub", ".config/hub"),
            ("/home/owner/.ssh/id_ed25519_sk", ".ssh"),
            ("/work/id_ed25519_sk", "id_ed25519_sk"),
            ("/work/id_ecdsa_sk", "id_ecdsa_sk"),
            ("/work/id_xmss", "id_xmss"),
            ("/home/owner/.vault-token", ".vault-token"),
            ("/home/owner/.s3cfg", ".s3cfg"),
            ("/home/owner/.my.cnf", ".my.cnf"),
            ("/home/owner/.boto", ".boto"),
            ("/home/owner/_netrc", "_netrc"),
            ("/work/id_ed25519_sk_rk", "id_ed25519_sk_rk"),
            ("/work/id_ecdsa_sk_rk", "id_ecdsa_sk_rk"),
            ("/home/owner/.config/rclone/rclone.conf", ".config/rclone"),
            ("/home/owner/.config/pip/pip.conf", ".config/pip"),
            ("/home/owner/.config/doctl/config.yaml", ".config/doctl"),
            ("/home/owner/.config/heroku/config.json", ".config/heroku"),
        ];
        for (path, expected) in cases {
            assert_eq!(
                secret_entry_hit_with_roots(Path::new(path), true, &roots),
                Some(*expected),
                "path {path} must be denied as {expected}"
            );
        }
    }

    #[test]
    fn audit57_env_credential_roots_are_denied() {
        let roots = CredentialEnvRoots {
            xdg_config_home: vec![PathBuf::from("/custom/xdg")],
            gh_config_dir: vec![PathBuf::from("/custom/ghcfg")],
            cloudsdk_config: vec![PathBuf::from("/custom/gcloud")],
            azure_config_dir: vec![PathBuf::from("/custom/azure")],
            ..CredentialEnvRoots::default()
        };
        let cases: &[(&str, &str)] = &[
            ("/custom/xdg/gh/hosts.yml", "XDG_CONFIG_HOME/gh"),
            (
                "/custom/xdg/gcloud/credentials.db",
                "XDG_CONFIG_HOME/gcloud",
            ),
            ("/custom/xdg/hub", "XDG_CONFIG_HOME/hub"),
            ("/custom/xdg/rclone/rclone.conf", "XDG_CONFIG_HOME/rclone"),
            ("/custom/xdg/pip/pip.conf", "XDG_CONFIG_HOME/pip"),
            ("/custom/xdg/doctl/config.yaml", "XDG_CONFIG_HOME/doctl"),
            ("/custom/xdg/heroku/config.json", "XDG_CONFIG_HOME/heroku"),
            ("/custom/ghcfg/hosts.yml", "GH_CONFIG_DIR"),
            ("/custom/ghcfg", "GH_CONFIG_DIR"),
            ("/custom/gcloud/credentials.db", "CLOUDSDK_CONFIG"),
            ("/custom/azure/msal_token_cache.json", "AZURE_CONFIG_DIR"),
        ];
        for (path, expected) in cases {
            assert_eq!(
                secret_entry_hit_with_roots(Path::new(path), false, &roots),
                Some(*expected),
                "path {path} must be denied as {expected}"
            );
        }
        assert_eq!(
            secret_entry_hit_with_roots(Path::new("/custom/xdg/nvim/init.lua"), false, &roots),
            None,
            "unrelated XDG config paths must stay allowed"
        );

        let home = Path::new("/home/owner");
        for (path, needle) in [
            ("/custom/xdg/gh/hosts.yml", "XDG_CONFIG_HOME/gh"),
            ("/custom/ghcfg/hosts.yml", "GH_CONFIG_DIR"),
            ("/custom/gcloud/credentials.db", "CLOUDSDK_CONFIG"),
            ("/custom/azure/msal_token_cache.json", "AZURE_CONFIG_DIR"),
        ] {
            let err = validate_host_mapped_path_with_roots(
                Path::new(path),
                home,
                "workspace",
                false,
                &roots,
            )
            .expect_err("env credential root must be rejected by bind validation");
            assert!(
                err.to_string().contains(needle),
                "error for {path} must name {needle}: {err}"
            );
        }
    }

    #[test]
    fn audit70_relative_env_and_symlinked_home_credential_roots_are_canonicalized() {
        let root =
            std::env::temp_dir().join(format!("spawn-sandbox-a70-cred-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cwd = root.join("cwd");
        let real_xdg = root.join("real-xdg");
        let home = root.join("home");
        let home_aws = root.join("home-aws-target");
        let home_config = root.join("home-config-target");
        std::fs::create_dir_all(cwd.join("relative-xdg/gh")).unwrap();
        std::fs::create_dir_all(real_xdg.join("gh")).unwrap();
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(home_config.join("gh")).unwrap();
        std::fs::create_dir_all(home_aws.join("nested")).unwrap();
        std::os::unix::fs::symlink(&real_xdg, cwd.join("relative-xdg-link")).unwrap();
        std::os::unix::fs::symlink(&home_config, home.join(".config")).unwrap();
        std::os::unix::fs::symlink(&home_aws, home.join(".aws")).unwrap();

        let relative_spellings =
            env_root_spellings_from(Some(std::ffi::OsStr::new("relative-xdg-link")), &cwd);
        assert!(
            relative_spellings.contains(&cwd.join("relative-xdg-link")),
            "lexical spelling missing: {relative_spellings:?}"
        );
        assert!(
            relative_spellings.contains(&real_xdg),
            "canonical spelling missing: {relative_spellings:?}"
        );
        let mut roots = CredentialEnvRoots {
            xdg_config_home: relative_spellings,
            ..CredentialEnvRoots::default()
        };
        assert_eq!(
            secret_entry_hit_with_roots(&real_xdg.join("gh/hosts.yml"), false, &roots),
            Some("XDG_CONFIG_HOME/gh"),
            "canonical symlinked XDG root must be denied"
        );

        let (config_home, home_roots) = default_home_credential_parts(&home);
        roots.default_config_home = config_home;
        roots.default_home_roots = home_roots;
        assert_eq!(
            secret_entry_hit_with_roots(&home_config.join("gh/hosts.yml"), false, &roots),
            Some(".config/gh"),
            "symlinked ~/.config target must be denied"
        );
        assert_eq!(
            secret_entry_hit_with_roots(&home_aws.join("nested/credentials"), false, &roots),
            Some(".aws"),
            "symlinked ~/.aws target must be denied"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(all(test, unix))]
mod audit81_credential_tests {
    use std::ffi::{OsStr, OsString};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{
        CredentialEnvRoots, audit_gate_bind_source_with_mode, credential_env_roots_for_home,
        env_list_spellings_from, host_home_from_shield_roots, rescan_directory_credentials,
        secret_entry_hit_with_roots, validate_workspace_path,
    };

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn scratch(label: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spawn-sandbox-a81-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn audit81_host_home_drives_default_config_child_roots() {
        let root = scratch("host-home");
        let home = root.join("home");
        let target = root.join("ghcfg-real");
        std::fs::create_dir_all(home.join(".config")).unwrap();
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("hosts.yml"), "github.com: token\n").unwrap();
        std::os::unix::fs::symlink(&target, home.join(".config/gh")).unwrap();

        let roots =
            CredentialEnvRoots::from_env_lookup(Some(&home), false, &|_| None, Path::new("/"));
        assert_eq!(
            secret_entry_hit_with_roots(&target.join("hosts.yml"), false, &roots),
            Some(".config/gh"),
            "canonical target of symlinked ~/.config/gh must be denied"
        );
        let roots_public = CredentialEnvRoots::from_env_for_home(&home);
        assert!(
            secret_entry_hit_with_roots(&target.join("hosts.yml"), false, &roots_public).is_some(),
            "from_env_for_home must record the child canonical root"
        );

        let err = validate_workspace_path(&target, &home)
            .expect_err("validate_workspace_path must use host_home, not process $HOME");
        assert!(
            err.to_string().contains(".config/gh"),
            "unexpected validation error: {err}"
        );

        let err = audit_gate_bind_source_with_mode(
            &target,
            Path::new("/audit81-dst"),
            &[],
            Some(&home),
            false,
            false,
        )
        .expect_err("audit_gate_bind_source_with_mode must use the supplied host_home");
        assert!(
            err.to_string().contains(".config/gh"),
            "unexpected bind audit error: {err}"
        );

        let err = rescan_directory_credentials(&target, &[], None, false, Some(&home))
            .expect_err("rescan_directory_credentials must use the supplied host_home");
        assert!(
            err.to_string().contains(".config/gh") || err.to_string().contains("credential"),
            "unexpected rescan error: {err}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn audit81_xdg_config_children_record_canonical_symlink_targets() {
        let root = scratch("xdg-child");
        let xdg = root.join("xdg");
        let target = root.join("xdg-gh-real");
        std::fs::create_dir_all(&xdg).unwrap();
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("hosts.yml"), "github.com: token\n").unwrap();
        std::os::unix::fs::symlink(&target, xdg.join("gh")).unwrap();

        let xdg_for_lookup = xdg.clone();
        let lookup = move |name: &str| -> Option<OsString> {
            if name == "XDG_CONFIG_HOME" {
                Some(OsString::from(xdg_for_lookup.as_os_str()))
            } else {
                None
            }
        };
        let roots = CredentialEnvRoots::from_env_lookup(None, false, &lookup, Path::new("/"));
        assert_eq!(
            secret_entry_hit_with_roots(&target.join("hosts.yml"), false, &roots),
            Some("XDG_CONFIG_HOME/gh"),
            "canonical target of symlinked $XDG_CONFIG_HOME/gh must be denied"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn audit81_additional_stores_and_env_overrides_are_denied() {
        let roots = CredentialEnvRoots::default();
        let cases: &[(&str, &str)] = &[
            ("/home/owner/.pip/pip.conf", ".pip"),
            ("/home/owner/.rclone.conf", ".rclone.conf"),
            ("/home/owner/.mylogin.cnf", ".mylogin.cnf"),
            ("/work/id_custom_sk_rk.pub", "id_*_sk_rk*"),
            ("/work/id_ed25519_sk_rk_extra", "id_*_sk_rk*"),
        ];
        for (path, expected) in cases {
            assert_eq!(
                secret_entry_hit_with_roots(Path::new(path), true, &roots),
                Some(*expected),
                "path {path} must be denied as {expected}"
            );
        }

        let lookup = |name: &str| -> Option<OsString> {
            match name {
                "RCLONE_CONFIG" => Some(OsString::from("/srv/rclone-data/config.ini")),
                "PIP_CONFIG_FILE" => Some(OsString::from("/srv/pip-data/cfg.ini")),
                "AWS_SHARED_CREDENTIALS_FILE" => Some(OsString::from("/srv/aws-shared/creds")),
                "AWS_CONFIG_FILE" => Some(OsString::from("/srv/aws-cfg/config")),
                "KUBECONFIG" => Some(OsString::from("/srv/kube-a.yml:/srv/kube-b.yml")),
                "DOCKER_CONFIG" => Some(OsString::from("/srv/docker-data")),
                "BOTO_CONFIG" => Some(OsString::from("/srv/boto-data/cfg")),
                "GOOGLE_APPLICATION_CREDENTIALS" => Some(OsString::from("/srv/gcp-data/key.json")),
                _ => None,
            }
        };
        let env_roots = CredentialEnvRoots::from_env_lookup(
            Some(Path::new("/home/owner")),
            false,
            &lookup,
            Path::new("/"),
        );
        let env_cases: &[(&str, &str)] = &[
            ("/srv/rclone-data/config.ini", "RCLONE_CONFIG"),
            ("/srv/pip-data/cfg.ini", "PIP_CONFIG_FILE"),
            ("/srv/aws-shared/creds", "AWS_SHARED_CREDENTIALS_FILE"),
            ("/srv/aws-cfg/config", "AWS_CONFIG_FILE"),
            ("/srv/kube-a.yml", "KUBECONFIG"),
            ("/srv/kube-b.yml", "KUBECONFIG"),
            ("/srv/docker-data/config.json", "DOCKER_CONFIG"),
            ("/srv/boto-data/cfg", "BOTO_CONFIG"),
            ("/srv/gcp-data/key.json", "GOOGLE_APPLICATION_CREDENTIALS"),
        ];
        for (path, expected) in env_cases {
            assert_eq!(
                secret_entry_hit_with_roots(Path::new(path), false, &env_roots),
                Some(*expected),
                "env override path {path} must be denied as {expected}"
            );
        }
        assert_eq!(
            secret_entry_hit_with_roots(Path::new("/srv/unrelated/file"), false, &env_roots),
            None,
            "unrelated env paths must stay allowed"
        );

        let spellings = env_list_spellings_from(
            Some(OsStr::new("relative-kube:/abs-kube")),
            Path::new("/work"),
        );
        assert!(spellings.contains(&PathBuf::from("/work/relative-kube")));
        assert!(spellings.contains(&PathBuf::from("/abs-kube")));
    }

    #[test]
    fn audit88_empty_shield_roots_falls_back_to_process_home_credentials() {
        let shields: Vec<PathBuf> = Vec::new();
        let host_home = host_home_from_shield_roots(&shields);
        assert_eq!(host_home, None, "empty shield roots yield no explicit home");

        // The mock lookup proves the `include_process_home` branch becomes
        // live for `host_home = None` (it used to be dead code).
        let lookup = |name: &str| -> Option<OsString> {
            if name == "HOME" {
                Some(OsString::from("/mock/home"))
            } else {
                None
            }
        };
        let mock_roots = CredentialEnvRoots::from_env_lookup(None, true, &lookup, Path::new("/"));
        assert!(
            mock_roots
                .default_home_roots
                .iter()
                .any(|(path, _)| path == Path::new("/mock/home/.ssh")),
            "include_process_home must record process HOME credential roots: {:?}",
            mock_roots.default_home_roots
        );

        if std::env::var_os("HOME").is_some_and(|value| !value.is_empty()) {
            let roots = credential_env_roots_for_home(host_home.as_deref());
            assert!(
                !roots.default_home_roots.is_empty(),
                "host_home=None fallback must include process $HOME credential roots"
            );
            assert!(
                roots
                    .default_home_roots
                    .iter()
                    .any(|(path, _)| path.ends_with(".ssh")),
                "process $HOME .ssh root missing: {:?}",
                roots.default_home_roots
            );
        }
    }

    #[test]
    fn audit88_xdg_data_children_and_new_env_path_vars_are_denied() {
        let root = scratch("xdg-data-children");
        let xdg_data = root.join("xdg-data");
        let keyrings_real = root.join("keyrings-real");
        let gnupg_real = root.join("gnupg-real");
        std::fs::create_dir_all(&xdg_data).unwrap();
        std::fs::create_dir_all(&keyrings_real).unwrap();
        std::fs::create_dir_all(&gnupg_real).unwrap();
        std::fs::write(keyrings_real.join("login.keyring"), b"secret").unwrap();
        std::fs::write(gnupg_real.join("pubring.kbx"), b"secret").unwrap();
        std::os::unix::fs::symlink(&keyrings_real, xdg_data.join("keyrings")).unwrap();
        std::os::unix::fs::symlink(&gnupg_real, xdg_data.join("gnupg")).unwrap();

        let xdg_data_for_lookup = xdg_data.clone();
        let lookup = move |name: &str| -> Option<OsString> {
            match name {
                "XDG_DATA_HOME" => Some(OsString::from(xdg_data_for_lookup.as_os_str())),
                "GNUPGHOME" => Some(OsString::from("/srv/gnupg-home")),
                "NETRC" => Some(OsString::from("/srv/netrc-file")),
                "NPM_CONFIG_USERCONFIG" => Some(OsString::from("/srv/npmrc")),
                _ => None,
            }
        };
        let roots = CredentialEnvRoots::from_env_lookup(
            Some(Path::new("/home/owner")),
            false,
            &lookup,
            Path::new("/"),
        );
        let cases: Vec<(PathBuf, &str)> = vec![
            (
                xdg_data.join("keyrings/login.keyring"),
                "XDG_DATA_HOME/keyrings",
            ),
            (
                keyrings_real.join("login.keyring"),
                "XDG_DATA_HOME/keyrings",
            ),
            (gnupg_real.join("pubring.kbx"), "XDG_DATA_HOME/gnupg"),
            (
                PathBuf::from("/srv/gnupg-home/private-keys-v1.d/key"),
                "GNUPGHOME",
            ),
            (PathBuf::from("/srv/gnupg-home"), "GNUPGHOME"),
            (PathBuf::from("/srv/netrc-file"), "NETRC"),
            (PathBuf::from("/srv/npmrc"), "NPM_CONFIG_USERCONFIG"),
        ];
        for (path, expected) in &cases {
            assert_eq!(
                secret_entry_hit_with_roots(path, false, &roots),
                Some(*expected),
                "path {} must be denied as {expected}",
                path.display()
            );
        }

        // Default `~/.local/share/<child>` symlink targets are also denied.
        let home = root.join("home");
        let default_keyrings = root.join("default-keyrings-real");
        std::fs::create_dir_all(home.join(".local/share")).unwrap();
        std::fs::create_dir_all(&default_keyrings).unwrap();
        std::os::unix::fs::symlink(&default_keyrings, home.join(".local/share/keyrings")).unwrap();
        let default_roots =
            CredentialEnvRoots::from_env_lookup(Some(&home), false, &|_| None, Path::new("/"));
        assert_eq!(
            secret_entry_hit_with_roots(
                &default_keyrings.join("login.keyring"),
                false,
                &default_roots
            ),
            Some(".local/share/keyrings"),
            "canonical target of ~/.local/share/keyrings must be denied"
        );
        assert_eq!(
            secret_entry_hit_with_roots(
                &home.join(".local/share/keyrings/login.keyring"),
                false,
                &default_roots
            ),
            Some(".local/share/keyrings"),
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(all(test, unix))]
mod audit97_profile_tests {
    use std::ffi::OsString;
    use std::path::Path;

    use super::{
        CredentialEnvRoots, current_uid_home_dir, passwd_home_for_uid, secret_entry_hit_with_roots,
    };

    #[test]
    fn audit97_added_credential_env_path_vars_are_denied() {
        let lookup = |name: &str| -> Option<OsString> {
            match name {
                "PGPASSFILE" => Some(OsString::from("/srv/pgpass")),
                "GIT_CONFIG_GLOBAL" => Some(OsString::from("/srv/gitconfig")),
                "GIT_CONFIG_SYSTEM" => Some(OsString::from("/srv/git-system-config")),
                "CURL_HOME" => Some(OsString::from("/srv/curl-home")),
                "WGETRC" => Some(OsString::from("/srv/wgetrc")),
                "SSH_AUTH_SOCK" => Some(OsString::from("/srv/ssh-agent/sock")),
                "AWS_WEB_IDENTITY_TOKEN_FILE" => Some(OsString::from("/srv/aws-web/token")),
                _ => None,
            }
        };
        let roots = CredentialEnvRoots::from_env_lookup(
            Some(Path::new("/home/owner")),
            false,
            &lookup,
            Path::new("/"),
        );
        for (path, expected) in [
            ("/srv/pgpass", "PGPASSFILE"),
            ("/srv/gitconfig", "GIT_CONFIG_GLOBAL"),
            ("/srv/git-system-config", "GIT_CONFIG_SYSTEM"),
            ("/srv/curl-home", "CURL_HOME"),
            ("/srv/wgetrc", "WGETRC"),
            ("/srv/ssh-agent/sock", "SSH_AUTH_SOCK"),
            ("/srv/aws-web/token", "AWS_WEB_IDENTITY_TOKEN_FILE"),
        ] {
            assert_eq!(
                secret_entry_hit_with_roots(Path::new(path), false, &roots),
                Some(expected),
                "path {path} must be denied as {expected}"
            );
        }
    }

    #[test]
    fn audit97_custom_cargo_home_keeps_registry_bin_carve_out_but_denies_config_and_credentials() {
        let lookup = |name: &str| -> Option<OsString> {
            if name == "CARGO_HOME" {
                Some(OsString::from("/custom/cargo-home"))
            } else {
                None
            }
        };
        let roots = CredentialEnvRoots::from_env_lookup(
            Some(Path::new("/home/owner")),
            false,
            &lookup,
            Path::new("/"),
        );
        for denied in [
            "/custom/cargo-home",
            "/custom/cargo-home/config.toml",
            "/custom/cargo-home/config",
            "/custom/cargo-home/credentials",
            "/custom/cargo-home/credentials.toml",
            "/custom/cargo-home/env",
        ] {
            assert!(
                secret_entry_hit_with_roots(Path::new(denied), true, &roots).is_some(),
                "custom CARGO_HOME path {denied} must be denied"
            );
        }
        assert_eq!(
            secret_entry_hit_with_roots(
                Path::new("/custom/cargo-home/registry/cache/crate"),
                true,
                &roots
            ),
            None,
            "approved registry cache under custom CARGO_HOME must stay allowed"
        );
        assert_eq!(
            secret_entry_hit_with_roots(Path::new("/custom/cargo-home/bin/cargo"), true, &roots),
            None,
            "approved bin shim under custom CARGO_HOME must stay allowed"
        );
        assert_eq!(
            secret_entry_hit_with_roots(
                Path::new("/custom/cargo-home/registry/cache/credentials"),
                true,
                &roots
            ),
            Some("credentials"),
            "secret leaf under the registry carve-out must still be denied"
        );
        assert!(
            secret_entry_hit_with_roots(
                Path::new("/custom/cargo-home/registry/cache/crate"),
                false,
                &roots
            )
            .is_some(),
            "strict writable policy must deny the registry carve-out under custom CARGO_HOME"
        );
        assert_eq!(
            secret_entry_hit_with_roots(Path::new("/srv/unrelated/file"), false, &roots),
            None
        );
    }

    #[test]
    fn audit97_relative_home_never_produces_relative_roots() {
        let explicit = CredentialEnvRoots::from_env_lookup(
            Some(Path::new("relative/home")),
            false,
            &|_| None,
            Path::new("/work"),
        );
        assert!(
            explicit.default_home_roots.is_empty(),
            "relative explicit home must not create credential roots: {:?}",
            explicit.default_home_roots
        );
        assert!(explicit.default_config_home.is_empty());

        let rel_lookup = |name: &str| -> Option<OsString> {
            if name == "HOME" {
                Some(OsString::from("relative-home"))
            } else {
                None
            }
        };
        let process_relative =
            CredentialEnvRoots::from_env_lookup(None, true, &rel_lookup, Path::new("/work"));
        assert!(
            process_relative
                .default_home_roots
                .iter()
                .all(|(path, _)| path.is_absolute()),
            "relative process HOME must not create relative roots: {:?}",
            process_relative.default_home_roots
        );
        assert!(
            !process_relative.default_home_roots.iter().any(|(path, _)| {
                path.starts_with(Path::new("/work"))
                    || path.to_string_lossy().contains("relative-home")
            }),
            "relative process HOME must not be joined to cwd: {:?}",
            process_relative.default_home_roots
        );
    }

    #[test]
    fn audit97_empty_or_unset_home_falls_back_to_uid_passwd_home() {
        let uid_home = current_uid_home_dir();
        for label in ["empty", "unset"] {
            let lookup = |name: &str| -> Option<OsString> {
                if label == "empty" && name == "HOME" {
                    Some(OsString::from(""))
                } else {
                    None
                }
            };
            let roots =
                CredentialEnvRoots::from_env_lookup(None, true, &lookup, Path::new("/work"));
            if let Some(uid_home) = &uid_home {
                assert!(
                    roots
                        .default_home_roots
                        .iter()
                        .any(|(path, _)| *path == uid_home.join(".ssh")),
                    "uid passwd home .ssh root missing for HOME={label}: {:?}",
                    roots.default_home_roots
                );
                assert!(
                    roots
                        .default_home_roots
                        .iter()
                        .any(|(path, _)| *path == uid_home.join(".aws")),
                    "uid passwd home .aws root missing: {:?}",
                    roots.default_home_roots
                );
                assert!(
                    roots
                        .default_config_home
                        .contains(&uid_home.join(".config")),
                    "uid passwd home .config root missing"
                );
                assert!(
                    roots
                        .config_credential_roots
                        .iter()
                        .any(|(path, label)| *path == uid_home.join(".config/gh")
                            && *label == ".config/gh"),
                    "uid passwd home .config/gh root missing: {:?}",
                    roots.config_credential_roots
                );
                assert_eq!(
                    secret_entry_hit_with_roots(
                        &uid_home.join(".config/gh/hosts.yml"),
                        false,
                        &roots
                    ),
                    Some(".config/gh")
                );
                assert_eq!(
                    secret_entry_hit_with_roots(&uid_home.join(".ssh/id_rsa"), false, &roots),
                    Some(".ssh")
                );
            } else {
                assert!(roots.default_home_roots.is_empty());
                assert!(roots.unresolved_process_home);
                assert_eq!(
                    secret_entry_hit_with_roots(Path::new("/srv/any/path"), false, &roots),
                    Some("<unresolved-host-home>")
                );
            }
        }
        if let Some(uid_home) = uid_home {
            assert!(
                uid_home.is_absolute(),
                "resolved UID home must be absolute: {}",
                uid_home.display()
            );
            assert!(
                uid_home.as_path() != Path::new("/"),
                "resolved UID home must not be /"
            );
        }
    }

    #[test]
    fn passwd_lookup_skips_non_absolute_duplicate_uid_entries() {
        let passwd = "\
alice:x:1000:1000:Alice:relative/home:/bin/sh\n\
bob:x:1001:1001:Bob:/home/bob:/bin/sh\n\
alice2:x:1000:1000:Alice Duplicate:/srv/real-alice:/bin/sh\n";
        assert_eq!(
            passwd_home_for_uid(passwd, 1000),
            Some(std::path::PathBuf::from("/srv/real-alice")),
            "a non-absolute matching UID line must not abort the /etc/passwd scan"
        );
        assert_eq!(
            passwd_home_for_uid(passwd, 1001),
            Some(std::path::PathBuf::from("/home/bob"))
        );
        assert_eq!(passwd_home_for_uid(passwd, 4242), None);
    }
}

#[cfg(all(test, unix))]
mod audit117_profile_tests {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    use super::{
        CredentialEnvRoots, current_uid_home_dir, passwd_home_for_uid, secret_entry_hit_with_roots,
    };

    fn expected_uid_home_from_passwd() -> Option<PathBuf> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let uid = status.lines().find_map(|line| {
            let rest = line.strip_prefix("Uid:")?;
            rest.split_whitespace().next()?.parse::<u32>().ok()
        })?;
        let passwd = std::fs::read_to_string("/etc/passwd").ok()?;
        passwd_home_for_uid(&passwd, uid)
    }

    #[test]
    fn audit117_new_credential_env_vars_are_denied() {
        let lookup = |name: &str| -> Option<OsString> {
            match name {
                "YARN_RC_FILENAME" => Some(OsString::from("/srv/yarnrc")),
                "NPM_CONFIG_GLOBALCONFIG" => Some(OsString::from("/srv/npm-global")),
                "HUB_CONFIG" => Some(OsString::from("/srv/hub-config")),
                "DOCKER_CERT_PATH" => Some(OsString::from("/srv/docker-certs")),
                "REGISTRY_AUTH_FILE" => Some(OsString::from("/srv/registry-auth.json")),
                "KRB5CCNAME" => Some(OsString::from("FILE:/srv/krb5cc")),
                "GLAB_CONFIG_DIR" => Some(OsString::from("/srv/glab")),
                "HELM_CONFIG_HOME" => Some(OsString::from("/srv/helm")),
                _ => None,
            }
        };
        let roots = CredentialEnvRoots::from_env_lookup(
            Some(Path::new("/home/owner")),
            false,
            &lookup,
            Path::new("/work"),
        );
        for (path, expected) in [
            ("/srv/yarnrc", "YARN_RC_FILENAME"),
            ("/srv/npm-global", "NPM_CONFIG_GLOBALCONFIG"),
            ("/srv/hub-config", "HUB_CONFIG"),
            ("/srv/docker-certs/cert.pem", "DOCKER_CERT_PATH"),
            ("/srv/registry-auth.json", "REGISTRY_AUTH_FILE"),
            ("/srv/krb5cc/ticket", "KRB5CCNAME"),
            ("/srv/glab/config.yml", "GLAB_CONFIG_DIR"),
            ("/srv/helm/repositories.yaml", "HELM_CONFIG_HOME"),
        ] {
            assert_eq!(
                secret_entry_hit_with_roots(Path::new(path), false, &roots),
                Some(expected),
                "path {path} must be denied as {expected}"
            );
        }
        assert_eq!(
            secret_entry_hit_with_roots(Path::new("/work/FILE:/srv/krb5cc"), false, &roots),
            None,
            "KRB5CCNAME FILE: prefix must be stripped before normalization"
        );

        let dir_lookup = |name: &str| -> Option<OsString> {
            if name == "KRB5CCNAME" {
                Some(OsString::from("DIR:/srv/krb5dir"))
            } else {
                None
            }
        };
        let dir_roots = CredentialEnvRoots::from_env_lookup(
            Some(Path::new("/home/owner")),
            false,
            &dir_lookup,
            Path::new("/work"),
        );
        assert_eq!(
            secret_entry_hit_with_roots(Path::new("/srv/krb5dir/sub/ticket"), false, &dir_roots),
            Some("KRB5CCNAME"),
            "KRB5CCNAME DIR: prefix must be stripped before normalization"
        );
        assert_eq!(
            secret_entry_hit_with_roots(
                Path::new("/work/DIR:/srv/krb5dir/sub/ticket"),
                false,
                &dir_roots
            ),
            None
        );
        assert_eq!(
            secret_entry_hit_with_roots(Path::new("/srv/unrelated/file"), false, &roots),
            None
        );
    }

    #[test]
    fn audit117_secret_entry_names_and_config_children_are_denied() {
        let defaults = CredentialEnvRoots::default();
        for name in [".curlrc", ".wgetrc", ".yarnrc"] {
            assert_eq!(
                secret_entry_hit_with_roots(
                    Path::new(&format!("/home/owner/{name}")),
                    false,
                    &defaults
                ),
                Some(name),
                "secret entry {name} must be denied"
            );
        }

        let roots = CredentialEnvRoots::from_env_lookup(
            Some(Path::new("/home/owner")),
            false,
            &|_| None,
            Path::new("/"),
        );
        for (path, expected) in [
            (
                "/home/owner/.config/containers/auth.json",
                ".config/containers",
            ),
            (
                "/home/owner/.config/containers/certs.d/registry/ca.crt",
                ".config/containers",
            ),
            ("/home/owner/.config/helm/repositories.yaml", ".config/helm"),
        ] {
            assert_eq!(
                secret_entry_hit_with_roots(Path::new(path), false, &roots),
                Some(expected),
                "default config child {path} must be denied"
            );
        }

        let xdg_lookup = |name: &str| -> Option<OsString> {
            if name == "XDG_CONFIG_HOME" {
                Some(OsString::from("/srv/xdg"))
            } else {
                None
            }
        };
        let xdg_roots = CredentialEnvRoots::from_env_lookup(
            Some(Path::new("/home/owner")),
            false,
            &xdg_lookup,
            Path::new("/"),
        );
        for (path, expected) in [
            (
                "/srv/xdg/containers/auth.json",
                "XDG_CONFIG_HOME/containers",
            ),
            ("/srv/xdg/helm/repositories.yaml", "XDG_CONFIG_HOME/helm"),
        ] {
            assert_eq!(
                secret_entry_hit_with_roots(Path::new(path), false, &xdg_roots),
                Some(expected),
                "XDG config child {path} must be denied"
            );
        }
    }

    #[test]
    fn audit117_current_uid_home_dir_ignores_ambient_home() {
        if std::env::var_os("SPAWN_GATE_AUDIT117_UID_CHILD").is_some() {
            let expected = expected_uid_home_from_passwd();
            assert_eq!(
                current_uid_home_dir(),
                expected,
                "UID home must come from /proc/self/status + /etc/passwd"
            );
            let ambient = std::env::var_os("HOME").map(PathBuf::from);
            assert!(ambient.is_some(), "child must set an ambient fake HOME");
            assert_ne!(
                ambient, expected,
                "current_uid_home_dir must not read ambient $HOME"
            );
            let roots =
                CredentialEnvRoots::from_env_lookup(None, true, &|_| None, Path::new("/work"));
            if let Some(home) = expected {
                assert!(
                    roots
                        .default_home_roots
                        .iter()
                        .any(|(path, _)| *path == home.join(".ssh")),
                    "passwd-home credential roots missing: {:?}",
                    roots.default_home_roots
                );
                assert!(
                    roots
                        .default_home_roots
                        .iter()
                        .all(|(path, _)| !path.starts_with(Path::new("/audit117-ambient"))),
                    "ambient HOME root leaked: {:?}",
                    roots.default_home_roots
                );
            } else {
                assert!(roots.default_home_roots.is_empty());
                assert!(roots.unresolved_process_home);
            }
            return;
        }
        let exe = std::env::current_exe().expect("current test executable");
        let fake_home = format!("/audit117-ambient-home-{}", std::process::id());
        let output = std::process::Command::new(exe)
            .arg("audit117_current_uid_home_dir_ignores_ambient_home")
            .arg("--nocapture")
            .env("HOME", &fake_home)
            .env("SPAWN_GATE_AUDIT117_UID_CHILD", "1")
            .output()
            .expect("spawn child uid-home test");
        assert!(
            output.status.success(),
            "child uid-home test failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn audit132_unresolved_process_home_fails_closed() {
        for (label, home_val) in [
            ("unset", None),
            ("empty", Some(OsString::from(""))),
            ("relative", Some(OsString::from("relative/home"))),
        ] {
            let lookup = |name: &str| -> Option<OsString> {
                if name == "HOME" {
                    home_val.clone()
                } else {
                    None
                }
            };
            let roots = CredentialEnvRoots::from_env_lookup_with_uid_home(
                None,
                true,
                &lookup,
                Path::new("/work"),
                &|| None,
            );
            assert!(
                roots.unresolved_process_home,
                "HOME={label} with failed UID lookup must mark unresolved_process_home"
            );
            assert_eq!(
                secret_entry_hit_with_roots(Path::new("/srv/benign/file"), false, &roots),
                Some("<unresolved-host-home>"),
                "HOME={label} with failed UID lookup must fail closed on any path"
            );
        }

        // An explicit validated host_home does not trigger the fail-closed
        // process-home flag even if UID lookup would return None.
        let explicit = CredentialEnvRoots::from_env_lookup_with_uid_home(
            Some(Path::new("/home/owner")),
            false,
            &|_| None,
            Path::new("/work"),
            &|| None,
        );
        assert!(!explicit.unresolved_process_home);
        assert_eq!(
            secret_entry_hit_with_roots(Path::new("/srv/benign/file"), false, &explicit),
            None
        );
    }
}
