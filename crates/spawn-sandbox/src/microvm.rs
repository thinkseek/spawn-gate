//! MicroVM backend contract for Firecracker (Linux) and Virtualization.framework (macOS).
//!
//! The planner currently produces and validates the Firecracker configuration
//! bundle (machine/drive/boot/vsock JSON plus the typed guest command), but it
//! does NOT yet materialize the config file or perform the guest-command
//! handoff. [`MicroVmBackend::plan`] therefore fails closed with
//! [`SandboxError::UnsupportedOnHost`] instead of returning an argv that no
//! launcher can execute. The config builder is unit-tested so the eventual
//! launcher wiring has a stable, correct contract.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::backend::{ExecutionPlan, SandboxBackend, SandboxError};
use crate::isolation::NetworkPolicy;
use crate::profile::{SandboxProfile, normalize_abs_path};

/// Require a filesystem path to be valid UTF-8 before embedding it in the
/// Firecracker JSON config. Non-UTF-8 paths are a clean
/// [`SandboxError::InvalidPath`] here rather than being lossily rendered or
/// reaching `serde_json` with an ambiguous representation.
fn require_utf8_path<'a>(path: &'a Path, field: &str) -> Result<&'a str, SandboxError> {
    path.to_str().ok_or_else(|| SandboxError::InvalidPath {
        path: path.to_string_lossy().into_owned(),
        reason: format!("{field} must be valid UTF-8 for the Firecracker JSON config"),
    })
}

/// Validate the sandbox profile name before embedding it in the Firecracker
/// config path (`/tmp/<name>.vm.json`). Rejects empty names, path separators,
/// NUL bytes, `..` traversal, and leading dots (SG-5).
fn validate_profile_name(name: &str) -> Result<(), SandboxError> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.contains("..")
        || name.starts_with('.')
    {
        return Err(SandboxError::BackendValidation(format!(
            "microVM profile name `{name}` is invalid: must be non-empty, contain no \
             `/`, `\\`, or NUL bytes, no `..` traversal, and no leading `.`"
        )));
    }
    Ok(())
}

/// Supported hypervisor engines for [`MicroVmBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VmHypervisor {
    /// Linux KVM Firecracker microVM.
    Firecracker,
    /// macOS Apple Virtualization.framework runner.
    AppleVirtualization,
}

/// Rootfs copy-on-write snapshot mode inside a microVM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RootfsMode {
    /// Read-only base rootfs paired with an ephemeral CoW overlay disk.
    #[default]
    ReadOnlyWithCowOverlay,
    /// Restore directly from a pre-warmed memory/disk microVM snapshot.
    SnapshotRestore,
}

/// Configuration for [`MicroVmBackend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroVmConfig {
    /// Hypervisor kind.
    pub hypervisor: VmHypervisor,
    /// Path to hypervisor launcher binary.
    pub launcher: PathBuf,
    /// Path to uncompressed/compressed guest Linux kernel image.
    pub kernel_image: PathBuf,
    /// Path to base read-only rootfs image.
    pub rootfs_image: PathBuf,
    /// Optional microVM snapshot directory when `rootfs_mode == SnapshotRestore`.
    pub snapshot_dir: Option<PathBuf>,
    /// Rootfs mode.
    pub rootfs_mode: RootfsMode,
    /// Guest vCPU count.
    pub vcpus: u8,
    /// Guest RAM allocation in MiB.
    pub mem_mib: u32,
    /// Guest vsock CID (>= 3).
    pub vsock_cid: u32,
    /// Host Unix-domain socket path for the Firecracker vsock device
    /// (`vsock.uds_path`); the host-side relay connects here.
    pub vsock_uds_path: PathBuf,
}

/// The materialized Firecracker handoff bundle.
///
/// The config JSON is the payload that must be written to
/// [`FirecrackerConfigBundle::config_path`] before launching Firecracker with
/// `--config-file`; [`FirecrackerConfigBundle::guest_command`] is the typed
/// command executed inside the guest (it is deliberately NOT embedded as a
/// top-level `"command"` key in the Firecracker config, which Firecracker does
/// not understand).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirecrackerConfigBundle {
    /// Absolute path where the config JSON must be materialized.
    pub config_path: PathBuf,
    /// Firecracker machine configuration JSON (vsock carries `uds_path`).
    pub config: serde_json::Value,
    /// Command + arguments handed to the guest init agent.
    pub guest_command: Vec<String>,
}

/// MicroVM backend planning Firecracker or Apple Virtualization.framework launches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroVmBackend {
    /// Hypervisor and guest image configuration.
    pub config: MicroVmConfig,
}

impl MicroVmBackend {
    /// Build the validated Firecracker configuration bundle for `profile`.
    ///
    /// The vsock device is emitted with the required `vsock_id`, `guest_cid`,
    /// and host `uds_path`; the guest command is carried separately in the
    /// bundle rather than as a bogus top-level config key.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError`] when the backend config or profile environment
    /// is invalid, or when the vsock UDS path is not an absolute lexical path.
    pub fn build_firecracker_config(
        &self,
        profile: &SandboxProfile,
    ) -> Result<FirecrackerConfigBundle, SandboxError> {
        self.validate_config()?;
        validate_profile_name(&profile.name)?;
        profile.env.validate()?;
        if let Some(workdir) = &profile.workdir {
            let _ = normalize_abs_path(workdir)?;
        }
        let uds_path = normalize_abs_path(&self.config.vsock_uds_path)?;
        // Validate every Path input as strict UTF-8 BEFORE constructing the
        // JSON value so a non-UTF-8 path yields a clean typed error.
        let kernel_image = require_utf8_path(&self.config.kernel_image, "kernel_image")?;
        let rootfs_image = require_utf8_path(&self.config.rootfs_image, "rootfs_image")?;
        let uds_path_str = require_utf8_path(&uds_path, "vsock_uds_path")?;
        let boot_args = format!(
            "console=ttyS0 reboot=k panic=1 pci=off init=/sbin/spawn-vm-init spawn.net={}",
            match profile.isolation.network {
                NetworkPolicy::LoopbackOnly => "none",
                NetworkPolicy::HostLoopbackRelayOnly => "vsock-relay",
                NetworkPolicy::Inherited => "tap",
            }
        );
        let config_path = PathBuf::from(format!("/tmp/{}.vm.json", profile.name));
        let config = serde_json::json!({
            "boot-source": {
                "kernel_image_path": kernel_image,
                "boot_args": boot_args,
            },
            "drives": [
                {
                    "drive_id": "rootfs",
                    "path_on_host": rootfs_image,
                    "is_root_device": true,
                    "is_read_only": self.config.rootfs_mode == RootfsMode::ReadOnlyWithCowOverlay,
                }
            ],
            "machine-config": {
                "vcpu_count": self.config.vcpus,
                "mem_size_mib": self.config.mem_mib,
                "smt": false,
            },
            "vsock": {
                "vsock_id": "1",
                "guest_cid": self.config.vsock_cid,
                "uds_path": uds_path_str,
            },
        });
        Ok(FirecrackerConfigBundle {
            config_path,
            config,
            guest_command: profile.command.clone(),
        })
    }

    fn validate_config(&self) -> Result<(), SandboxError> {
        if self.config.vcpus == 0 {
            return Err(SandboxError::InvalidLimits(
                "vcpus must be >= 1".to_string(),
            ));
        }
        if self.config.mem_mib < 128 {
            return Err(SandboxError::InvalidLimits(
                "mem_mib must be >= 128 MiB".to_string(),
            ));
        }
        if self.config.vsock_cid < 3 {
            return Err(SandboxError::BackendValidation(
                "vsock_cid must be >= 3 (0/1/2 are reserved)".to_string(),
            ));
        }
        let _ = normalize_abs_path(&self.config.kernel_image)?;
        let _ = normalize_abs_path(&self.config.rootfs_image)?;
        let _ = normalize_abs_path(&self.config.vsock_uds_path)?;
        if self.config.rootfs_mode == RootfsMode::SnapshotRestore {
            let Some(snap) = &self.config.snapshot_dir else {
                return Err(SandboxError::BackendValidation(
                    "SnapshotRestore mode requires snapshot_dir".to_string(),
                ));
            };
            let _ = normalize_abs_path(snap)?;
        }
        Ok(())
    }
}

impl SandboxBackend for MicroVmBackend {
    fn name(&self) -> &'static str {
        match self.config.hypervisor {
            VmHypervisor::Firecracker => "firecracker",
            VmHypervisor::AppleVirtualization => "apple-vz",
        }
    }

    fn plan(&self, _profile: &SandboxProfile) -> Result<ExecutionPlan, SandboxError> {
        // R2 P2-3: the microVM launcher wiring (materialize the config file,
        // start Firecracker/Apple VZ, hand the guest command over vsock) is
        // not implemented. Return the backend-contract error FIRST, before any
        // command/config/profile validation, so callers can never observe a
        // validation error from this planner and mistake it for a launchable
        // plan. The config bundle builder remains independently tested for the
        // eventual launcher wiring.
        Err(match self.config.hypervisor {
            VmHypervisor::Firecracker => SandboxError::UnsupportedOnHost(
                "Firecracker backend cannot launch yet: the config-file \
                 materialization and guest-command vsock handoff are not \
                 implemented; use BwrapBackend"
                    .to_string(),
            ),
            VmHypervisor::AppleVirtualization => SandboxError::UnsupportedOnHost(
                "Apple Virtualization backend cannot launch yet: the \
                 config-file and guest-command handoff are not implemented; \
                 use BwrapBackend"
                    .to_string(),
            ),
        })
    }
}
