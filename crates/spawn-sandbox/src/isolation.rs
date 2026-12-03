//! Isolation policies: user namespaces, network, Landlock, seccomp, and Unix-socket masking.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Linux user namespace UID/GID mapping policy (`docs/rsi.md` §4 same-UID mitigation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum UserNamespacePolicy {
    /// Keep host UID/GID inside the sandbox.
    #[default]
    Disabled,
    /// Map the invoking host UID/GID to an unprivileged inside UID/GID via `--unshare-user`.
    UnprivilegedMap {
        /// UID visible inside the sandbox.
        inside_uid: u32,
        /// GID visible inside the sandbox.
        inside_gid: u32,
    },
}

/// Network namespace isolation policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NetworkPolicy {
    /// New network namespace with loopback only (`--unshare-net`).
    #[default]
    LoopbackOnly,
    /// Loopback-only namespace plus controlled host loopback relay port (e.g. model relay).
    HostLoopbackRelayOnly,
    /// Inherit host network namespace (e.g., interactive engines needing external APIs).
    Inherited,
}

/// One filesystem path rule for Linux Landlock LSM enforcement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "access", content = "path", rename_all = "snake_case")]
pub enum LandlockRule {
    /// Read-only directory or file access.
    PathReadOnly(PathBuf),
    /// Read-write directory or file access.
    PathReadWrite(PathBuf),
    /// Executable read+execute directory or binary access.
    PathExecute(PathBuf),
}

/// Landlock policy summarizing filesystem rules enforced inside the sandbox.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct LandlockPolicy {
    /// Whether Landlock enforcement is enabled on supported Linux kernels.
    pub enabled: bool,
    /// Least-privilege path rules.
    pub rules: Vec<LandlockRule>,
}

/// Seccomp-BPF syscall restriction level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SeccompProfile {
    /// No seccomp filter applied.
    Disabled,
    /// Standard build profile (blocks kernel module loading, kexec, reboot, ptrace, bpf).
    #[default]
    DefaultBuild,
    /// Strict scenario/engine profile (also blocks nested unshare/mount/setns/pivot_root).
    StrictScenario,
}

impl SeccompProfile {
    /// Syscall names denied by this profile.
    pub fn denied_syscalls(self) -> &'static [&'static str] {
        match self {
            Self::Disabled => &[],
            Self::DefaultBuild => &[
                "bpf",
                "finit_module",
                "init_module",
                "kexec_file_load",
                "kexec_load",
                "ptrace",
                "reboot",
            ],
            Self::StrictScenario => &[
                "bpf",
                "finit_module",
                "init_module",
                "kexec_file_load",
                "kexec_load",
                "mount",
                "pivot_root",
                "ptrace",
                "reboot",
                "setns",
                "umount2",
                "unshare",
            ],
        }
    }
}

/// Host Unix-domain socket masking policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct SocketMaskPolicy {
    /// Mask every discovered connectable host Unix socket via empty tmpfs/file bind.
    pub mask_host_sockets: bool,
    /// Explicitly allowed Unix socket paths (e.g., gate test Postgres `.s.PGSQL.<port>`).
    pub allow_sockets: Vec<PathBuf>,
}

/// Combined isolation policy across namespaces, LSMs, sockets, and dumpability.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct IsolationPolicy {
    /// Run inside a dedicated PID namespace (`--unshare-pid`).
    pub unshare_pid: bool,
    /// Terminate sandboxed leader when the parent process exits (`--die-with-parent`).
    pub die_with_parent: bool,
    /// User namespace policy.
    pub userns: UserNamespacePolicy,
    /// Network namespace policy.
    pub network: NetworkPolicy,
    /// Landlock filesystem rules.
    pub landlock: LandlockPolicy,
    /// Seccomp-BPF filter profile.
    pub seccomp: SeccompProfile,
    /// Host Unix socket masking policy.
    pub socket_mask: SocketMaskPolicy,
    /// Make sandboxed child non-dumpable (`PR_SET_DUMPABLE=0`).
    pub undumpable: bool,
    /// Isolate the terminal session via `bwrap --new-session` (which calls
    /// `setsid(2)` and blocks the legacy `TIOCSTI` terminal-injection ioctl).
    ///
    /// Gate presets enable this; the interactive Herdr engine view deliberately
    /// leaves it off so the engine stays in the pane's foreground process group
    /// (see `spawn-host/src/engine_view/launch.rs` module docs).
    #[serde(default = "default_true")]
    pub new_session: bool,
}

/// Serde default for [`IsolationPolicy::new_session`]: session isolation on
/// unless a profile explicitly opts out.
fn default_true() -> bool {
    true
}

impl Default for IsolationPolicy {
    fn default() -> Self {
        Self {
            unshare_pid: true,
            die_with_parent: true,
            userns: UserNamespacePolicy::Disabled,
            network: NetworkPolicy::LoopbackOnly,
            landlock: LandlockPolicy::default(),
            seccomp: SeccompProfile::DefaultBuild,
            socket_mask: SocketMaskPolicy::default(),
            undumpable: true,
            new_session: true,
        }
    }
}
