//! Cgroups v2 resource limits and delegation plans (`#388` / objective 029).

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::backend::SandboxError;

/// Process-wide sequence counter making transient systemd scope unit names
/// unique across repeated compilations of the same profile name (Codex R5
/// P2-2).
static SCOPE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Build a unique, systemd-unit-safe transient scope name from `base`.
///
/// Characters outside the systemd unit safe alphabet
/// `[A-Za-z0-9._:-]` are replaced with `_`; the base is truncated to 64
/// Unicode characters on a char boundary (never splitting a multi-byte
/// character); the returned name is `{sanitized}-{pid}-{sequence}` so two
/// compilations in the same process (or concurrent processes) never request
/// the same `systemd-run --unit` name. An empty sanitized base falls back to
/// the `spawn-scope` prefix.
pub fn unique_scope_name(base: &str) -> String {
    let sanitized: String = base
        .chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let prefix = if sanitized.is_empty() {
        "spawn-scope"
    } else {
        sanitized.as_str()
    };
    let sequence = SCOPE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{sequence}", std::process::id())
}

/// Process-wide sequence counter for PER-LAUNCH scope unit reminting
/// (Codex R6 P2-3). The compiled [`CgroupV2Plan::scope_name`] is produced once
/// by [`unique_scope_name`] and stays stable for plan assertions; every
/// `prepare_launch`/`build_command` clone rewrites `--unit` through
/// [`remint_scope_unit`] so two launches of one [`crate::backend::ExecutionPlan`]
/// never collide on a transient systemd scope name.
static LAUNCH_UNIT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Mint a fresh per-launch systemd unit name derived from the compiled scope
/// name `compiled`.
///
/// The result is `{compiled}-l{pid}-{sequence}`: it keeps the compiled name
/// as a prefix (so tests and logs can correlate a launch unit with its plan)
/// and adds a process id plus a process-wide monotonic sequence, making every
/// remint distinct within and across processes. The compiled name is already
/// sanitized and length-capped, so the suffix keeps the unit well under the
/// systemd unit-name limit.
pub fn remint_scope_unit(compiled: &str) -> String {
    let sequence = LAUNCH_UNIT_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{compiled}-l{}-{sequence}", std::process::id())
}

/// Resource limits enforced on a sandboxed workload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ResourceLimits {
    /// Hard memory ceiling (`MemoryMax` in cgroups v2), in bytes.
    pub memory_max_bytes: Option<u64>,
    /// CPU bandwidth limit as `(quota_us, period_us)` (`cpu.max`).
    pub cpu_quota_us: Option<(u64, u64)>,
    /// Maximum number of tasks/threads (`pids.max` / `TasksMax`).
    pub pids_max: Option<u32>,
    /// Open file descriptor soft/hard limit (`RLIMIT_NOFILE` / `LimitNOFILE`).
    pub nofile_limit: Option<u64>,
    /// Wall-clock timeout in seconds enforced by the runner (`RuntimeMaxSec`).
    pub wall_timeout_secs: Option<u64>,
    /// Optional cgroup v2 subtree name that would be delegated into the
    /// sandbox (`Delegate=yes`). Named subtree provisioning is not implemented
    /// by the bwrap/systemd planner yet, so any `Some(..)` value makes
    /// [`ResourceLimits::compile_cgroup_plan`] and `BwrapBackend::plan` fail
    /// closed with [`SandboxError::UnsupportedOnHost`] rather than emitting a
    /// `Delegate=yes` property for a subtree that is never created.
    pub delegate_cgroup_subtree: Option<String>,
    /// Optional systemd slice unit to place the scope in (`--slice=<name>`),
    /// e.g. `spawn-gate.slice`.
    pub cgroup_slice: Option<String>,
}

/// Validated cgroup v2 scope properties rendered for `systemd-run --user --scope`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CgroupV2Plan {
    /// Systemd unit/scope name.
    pub scope_name: String,
    /// Key-value properties passed as `--property=KEY=VAL`.
    pub properties: Vec<(String, String)>,
    /// Whether subtree delegation is requested (`Delegate=yes`).
    pub delegated: bool,
    /// Optional slice unit passed as `--slice=<name>`.
    pub slice: Option<String>,
}

impl ResourceLimits {
    /// Whether any cgroup/limit field is set.
    ///
    /// The bwrap backend uses this to fail closed when the systemd scope
    /// wrapper is disabled: plain bwrap cannot enforce any of these fields.
    pub fn has_any_limit(&self) -> bool {
        self.memory_max_bytes.is_some()
            || self.cpu_quota_us.is_some()
            || self.pids_max.is_some()
            || self.nofile_limit.is_some()
            || self.wall_timeout_secs.is_some()
            || self.delegate_cgroup_subtree.is_some()
            || self.cgroup_slice.is_some()
    }

    /// Validate limits and compile a [`CgroupV2Plan`] if any cgroup property or
    /// slice is active.
    pub fn compile_cgroup_plan(
        &self,
        scope_name: &str,
    ) -> Result<Option<CgroupV2Plan>, SandboxError> {
        // P2-2 (Codex R3): named cgroup subtree delegation requires the
        // planner to create/provision the subtree and hand it to the scope;
        // emitting `Delegate=yes` alone would claim a delegation that does
        // not exist. Fail closed in BOTH the cgroup compiler and the bwrap
        // backend (which checks this before wrapping).
        if let Some(subtree) = &self.delegate_cgroup_subtree {
            return Err(SandboxError::UnsupportedOnHost(format!(
                "named cgroup subtree delegation (`delegate_cgroup_subtree = \
                 Some({subtree:?})`) is not implemented: the planner cannot \
                 provision the delegated subtree; remove the delegate request \
                 or use a backend that creates and delegates the cgroup"
            )));
        }
        if let Some(mem) = self.memory_max_bytes
            && mem == 0
        {
            return Err(SandboxError::InvalidLimits(
                "memory_max_bytes must be > 0".to_string(),
            ));
        }
        if let Some((quota, period)) = self.cpu_quota_us {
            // Validate the Linux cpu.max enforceable range and exact 0.01%
            // precision up front; the emission block below renders the same
            // strict formatter. An inexact ratio fails closed instead of being
            // truncated/rounded into a silently different budget.
            validate_cpu_bandwidth(quota, period)?;
        }
        if let Some(pids) = self.pids_max
            && pids == 0
        {
            return Err(SandboxError::InvalidLimits(
                "pids_max must be > 0".to_string(),
            ));
        }
        if let Some(nofile) = self.nofile_limit
            && nofile == 0
        {
            return Err(SandboxError::InvalidLimits(
                "nofile_limit must be > 0".to_string(),
            ));
        }
        if let Some(timeout) = self.wall_timeout_secs
            && timeout == 0
        {
            return Err(SandboxError::InvalidLimits(
                "wall_timeout_secs must be > 0".to_string(),
            ));
        }
        if let Some(slice) = &self.cgroup_slice
            && (slice.is_empty()
                || slice.contains('\0')
                || slice.contains('/')
                || slice.contains(".."))
        {
            return Err(SandboxError::InvalidLimits(format!(
                "invalid cgroup_slice `{slice}` (expected a slice unit name such as \
                 `spawn-gate.slice`, no path separators)"
            )));
        }

        let mut properties = Vec::new();
        if let Some(mem) = self.memory_max_bytes {
            properties.push(("MemoryMax".to_string(), mem.to_string()));
        }
        if let Some((quota, period)) = self.cpu_quota_us {
            // Exact two-decimal CPUQuota (e.g. 12_340/100_000 -> "12.34%");
            // the validation pass above already rejected out-of-range or
            // fractional-basis-point ratios, so this cannot fail here.
            properties.push((
                "CPUQuota".to_string(),
                format_cpu_quota_percent_exact(quota, period)?,
            ));
            // Pin the quota period so the percentage is unambiguous and the
            // kernel cgroup period matches the planner's arithmetic.
            properties.push(("CPUQuotaPeriodSec".to_string(), format!("{period}us")));
        }
        if let Some(pids) = self.pids_max {
            properties.push(("TasksMax".to_string(), pids.to_string()));
        }
        // NOTE: `nofile_limit` is intentionally NOT emitted as
        // `--property=LimitNOFILE=` here. `LimitNOFILE` is a `.service`
        // property and `systemd-run --user --scope` rejects it for transient
        // scopes; `BwrapBackend::plan` fails closed with
        // `UnsupportedOnHost` whenever `nofile_limit` is requested.
        if let Some(timeout) = self.wall_timeout_secs {
            properties.push(("RuntimeMaxSec".to_string(), timeout.to_string()));
        }
        // Delegation is rejected at the top of this function; every plan that
        // reaches construction therefore carries `delegated == false`.
        if properties.is_empty() && self.cgroup_slice.is_none() {
            return Ok(None);
        }

        Ok(Some(CgroupV2Plan {
            // R5 P2-2: unique per compilation so repeated/concurrent runs do
            // not collide on a transient `systemd-run --unit` scope name.
            scope_name: unique_scope_name(scope_name),
            properties,
            delegated: false,
            slice: self.cgroup_slice.clone(),
        }))
    }
}

/// Minimum `cpu.max` period accepted by the planner (1 ms), matching the
/// Linux cgroup v2 enforceable period floor.
pub const CPU_PERIOD_MIN_US: u64 = 1_000;
/// Maximum `cpu.max` period accepted by the planner (1 s), the Linux ceiling.
pub const CPU_PERIOD_MAX_US: u64 = 1_000_000;
/// Minimum CPU quota accepted by the planner (1 ms of CPU time per period).
pub const CPU_QUOTA_MIN_US: u64 = 1_000;
/// Maximum CPU quota accepted by the planner, in microseconds per period.
///
/// This is the fail-closed ceiling for `cpu.max` quota values: quotas above
/// it are rejected by [`validate_cpu_bandwidth`] so a malformed or hostile
/// limit cannot drive the exact percentage arithmetic into an unbounded
/// multi-core budget. The value is the Codex R3-mandated bound
/// (`17_592_186_044` µs).
pub const CPU_QUOTA_MAX_US: u64 = 17_592_186_044;
/// Maximum exact basis-point count rendered by
/// [`format_cpu_quota_percent_exact`] (`i32::MAX`, about 21.47 million
/// percent at `0.01%` precision). A ratio whose exact basis-point count
/// exceeds this fixed-width ceiling is rejected instead of being truncated.
pub const CPU_QUOTA_MAX_BASIS_POINTS: u32 = i32::MAX as u32;

/// Validate the Linux `cpu.max` bandwidth pair against the enforceable range.
///
/// `period_us` must lie in `1_000..=1_000_000` (1 ms .. 1 s) and
/// `quota_us` must be at least `1_000` (1 ms) and at most
/// [`CPU_QUOTA_MAX_US`]. Zero or out-of-range values fail closed with
/// [`SandboxError::InvalidLimits`] instead of being passed to `systemd-run`
/// or the kernel.
pub fn validate_cpu_bandwidth(quota_us: u64, period_us: u64) -> Result<(), SandboxError> {
    if !(CPU_PERIOD_MIN_US..=CPU_PERIOD_MAX_US).contains(&period_us) {
        return Err(SandboxError::InvalidLimits(format!(
            "cpu_period_us must be in {CPU_PERIOD_MIN_US}..={CPU_PERIOD_MAX_US} \
             (the Linux cpu.max period range of 1 ms..1 s), got {period_us}"
        )));
    }
    if quota_us < CPU_QUOTA_MIN_US {
        return Err(SandboxError::InvalidLimits(format!(
            "cpu_quota_us must be >= {CPU_QUOTA_MIN_US} (at least 1 ms of CPU \
             time per period), got {quota_us}"
        )));
    }
    if quota_us > CPU_QUOTA_MAX_US {
        return Err(SandboxError::InvalidLimits(format!(
            "cpu_quota_us must be <= {CPU_QUOTA_MAX_US} (the planner's exact \
             basis-point ceiling), got {quota_us}"
        )));
    }
    Ok(())
}

/// Format `quota_us / period_us * 100` as an exact `CPUQuota=` percentage at
/// `0.01%` (basis-point) precision.
///
/// The ratio is accepted only when `(quota * 10_000)` is divisible by
/// `period`; the resulting basis points render as exactly two decimal digits
/// (`100_000/100_000 => "100.00%"`, `50_000/100_000 => "50.00%"`,
/// `12_340/100_000 => "12.34%"`). A ratio that would need a fractional
/// basis point (`12_345/100_000` -> `12.345%`) is rejected rather than
/// truncated or rounded, which could silently change the enforced budget.
/// Out-of-range periods/quotas are rejected by [`validate_cpu_bandwidth`].
pub fn format_cpu_quota_percent_exact(
    quota_us: u64,
    period_us: u64,
) -> Result<String, SandboxError> {
    validate_cpu_bandwidth(quota_us, period_us)?;
    // basis points of a percent: percent * 100 = quota/period * 10_000.
    let scaled = u128::from(quota_us).saturating_mul(10_000);
    let period = u128::from(period_us);
    if !scaled.is_multiple_of(period) {
        return Err(SandboxError::InvalidLimits(format!(
            "cpu quota {quota_us}/{period_us} is not exact to 0.01% precision: \
             quota*10000={scaled} is not divisible by period {period_us}; choose \
             a ratio yielding an exact two-decimal CPUQuota"
        )));
    }
    let basis_points = scaled / period;
    if basis_points > u128::from(CPU_QUOTA_MAX_BASIS_POINTS) {
        return Err(SandboxError::InvalidLimits(format!(
            "cpu quota {quota_us}/{period_us} renders {basis_points} basis points, \
             above the fixed ceiling {CPU_QUOTA_MAX_BASIS_POINTS}; refuse the \
             unbounded multi-core budget"
        )));
    }
    // Format in u128: a large-but-valid quota must not truncate through a
    // `as u64` cast, and `Display` renders the whole part exactly.
    Ok(format!("{}.{:02}%", basis_points / 100, basis_points % 100))
}

#[cfg(test)]
mod tests {
    use super::{
        CPU_QUOTA_MAX_BASIS_POINTS, CPU_QUOTA_MAX_US, format_cpu_quota_percent_exact,
        validate_cpu_bandwidth,
    };
    use crate::backend::SandboxError;

    #[test]
    fn cpu_quota_formats_exact_two_decimal_percentages() {
        assert_eq!(
            format_cpu_quota_percent_exact(100_000, 100_000).unwrap(),
            "100.00%"
        );
        assert_eq!(
            format_cpu_quota_percent_exact(50_000, 100_000).unwrap(),
            "50.00%"
        );
        assert_eq!(
            format_cpu_quota_percent_exact(12_340, 100_000).unwrap(),
            "12.34%"
        );
        assert_eq!(
            format_cpu_quota_percent_exact(5_000, 100_000).unwrap(),
            "5.00%"
        );
        // One millisecond of a one-second period is exactly 0.10%.
        assert_eq!(
            format_cpu_quota_percent_exact(1_000, 1_000_000).unwrap(),
            "0.10%"
        );
        // Quota above the period is a multi-core quota (200%).
        assert_eq!(
            format_cpu_quota_percent_exact(200_000, 100_000).unwrap(),
            "200.00%"
        );
    }

    #[test]
    fn cpu_quota_rejects_inexact_basis_point_ratios() {
        // 12_345/100_000 = 12.345% -> 1234.5 basis points.
        let err = format_cpu_quota_percent_exact(12_345, 100_000)
            .expect_err("fractional basis-point ratio must fail closed");
        assert!(matches!(err, SandboxError::InvalidLimits(_)), "{err:?}");
    }

    #[test]
    fn cpu_bandwidth_rejects_out_of_range_period_and_quota() {
        // Period below 1 ms.
        assert!(matches!(
            validate_cpu_bandwidth(1_000, 500),
            Err(SandboxError::InvalidLimits(_))
        ));
        // Period above 1 s.
        assert!(matches!(
            validate_cpu_bandwidth(1_000, 2_000_000),
            Err(SandboxError::InvalidLimits(_))
        ));
        // Quota below 1 ms.
        assert!(matches!(
            validate_cpu_bandwidth(250, 100_000),
            Err(SandboxError::InvalidLimits(_))
        ));
        assert!(matches!(
            format_cpu_quota_percent_exact(250, 100_000),
            Err(SandboxError::InvalidLimits(_))
        ));
        // Boundaries are accepted.
        assert!(validate_cpu_bandwidth(1_000, 1_000).is_ok());
        assert!(validate_cpu_bandwidth(1_000, 1_000_000).is_ok());
        assert!(validate_cpu_bandwidth(1_000_000, 1_000_000).is_ok());
    }

    #[test]
    fn cpu_quota_ceiling_rejects_u64_max_and_one_over() {
        // `u64::MAX` is far above the mandated quota ceiling.
        assert!(matches!(
            validate_cpu_bandwidth(u64::MAX, 100_000),
            Err(SandboxError::InvalidLimits(_))
        ));
        assert!(matches!(
            format_cpu_quota_percent_exact(u64::MAX, 100_000),
            Err(SandboxError::InvalidLimits(_))
        ));
        // Exactly one microsecond over the ceiling is rejected.
        assert!(matches!(
            validate_cpu_bandwidth(CPU_QUOTA_MAX_US + 1, 100_000),
            Err(SandboxError::InvalidLimits(_))
        ));
        assert!(matches!(
            format_cpu_quota_percent_exact(CPU_QUOTA_MAX_US + 1, 100_000),
            Err(SandboxError::InvalidLimits(_))
        ));
        // The ceiling value itself passes bandwidth validation.
        assert!(validate_cpu_bandwidth(CPU_QUOTA_MAX_US, 1_000_000).is_ok());
    }

    #[test]
    fn cpu_quota_basis_points_above_i32_max_are_rejected() {
        // (CPU_QUOTA_MAX_US, 1_000) is exactly divisible and yields
        // 175_921_860_440 basis points, far above the i32::MAX ceiling.
        let basis = u128::from(CPU_QUOTA_MAX_US) * 10_000 / 1_000;
        assert_eq!(basis, 175_921_860_440);
        assert!(basis > u128::from(CPU_QUOTA_MAX_BASIS_POINTS));
        let err = format_cpu_quota_percent_exact(CPU_QUOTA_MAX_US, 1_000)
            .expect_err("basis points above i32::MAX must fail closed");
        assert!(matches!(err, SandboxError::InvalidLimits(_)), "{err:?}");
    }

    #[test]
    fn delegate_cgroup_subtree_compilation_fails_closed() {
        let limits = super::ResourceLimits {
            delegate_cgroup_subtree: Some("spawn-029".to_string()),
            ..super::ResourceLimits::default()
        };
        let err = limits
            .compile_cgroup_plan("spawn-gate-scenario")
            .expect_err("named delegation is unimplemented and must be rejected");
        assert!(matches!(err, SandboxError::UnsupportedOnHost(_)), "{err:?}");
    }

    #[test]
    fn r5_p2_2_unique_scope_name_is_sanitized_capped_and_distinct() {
        // Unsafe characters (spaces, slashes, punctuation outside the unit
        // alphabet) become underscores; the safe prefix is preserved.
        let name_a = super::unique_scope_name("r5 scope/name!");
        assert!(
            name_a.starts_with("r5_scope_name_-"),
            "sanitized prefix expected, got {name_a:?}"
        );
        for ch in name_a.chars() {
            assert!(
                ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | ':' | '-'),
                "scope name contains unit-unsafe char {ch:?} in {name_a:?}"
            );
        }
        // Two calls with the same base differ (pid is shared, seq advances).
        let name_b = super::unique_scope_name("r5 scope/name!");
        assert_ne!(name_a, name_b, "scope names must be unique per compilation");
        // The suffix shape is `<sanitized>-<pid>-<seq>`; the pid segment is
        // delimited by dashes on both sides.
        let pid = std::process::id().to_string();
        assert!(
            name_a.contains(&format!("-{pid}-")),
            "expected `-<pid>-<seq>` suffix in {name_a:?}"
        );
        let seq_part = name_a.rsplit('-').next().expect("seq component");
        assert!(seq_part.chars().all(|c| c.is_ascii_digit()));

        // A base longer than 64 chars is truncated on a char boundary; the
        // full rendered name stays well under the systemd 256-char limit.
        let long_base = "a".repeat(120);
        let long_name = super::unique_scope_name(&long_base);
        let prefix = long_name
            .split('-')
            .next()
            .expect("sanitized prefix before first dash");
        assert_eq!(prefix.chars().count(), 64, "base must cap at 64 chars");
        assert!(long_name.chars().count() <= 64 + 1 + 10 + 1 + 20);

        // Non-ASCII and unsafe bytes are sanitized without panicking and the
        // char-boundary cap never splits a multibyte character.
        let unicode_name = super::unique_scope_name("spawn-é—名前");
        assert!(unicode_name.starts_with("spawn-"), "{unicode_name:?}");
        assert!(
            unicode_name.chars().all(|c| c.is_ascii()
                && (c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '-'))),
            "non-ASCII base must be fully sanitized: {unicode_name:?}"
        );

        // compile_cgroup_plan wires the unique name into the plan.
        let limits = super::ResourceLimits {
            pids_max: Some(64),
            ..super::ResourceLimits::default()
        };
        let plan = limits
            .compile_cgroup_plan("r5-compile-base")
            .expect("pids limit compiles a cgroup plan")
            .expect("a limit yields Some(plan)");
        assert!(
            plan.scope_name.starts_with("r5-compile-base-"),
            "{:?}",
            plan.scope_name
        );
        let again = limits
            .compile_cgroup_plan("r5-compile-base")
            .expect("second compile")
            .expect("second plan");
        assert_ne!(plan.scope_name, again.scope_name);
    }
}
