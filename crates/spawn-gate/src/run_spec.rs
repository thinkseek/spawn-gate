//! `spawn-gate run --spec <file|->` — drive the full typed gate state
//! machine ([`run_gate`]) with a serde JSON spec bundling a [`GateRequest`]
//! and the [`ProcessExecutor`] filesystem/backend configuration.
//!
//! This is the engine-entry seam for the Phase 2 cut-over: the shell
//! `gate.sh` still owns orchestration and delegates only keying, verdict
//! rendering and failure classification in this track; `run --spec` gives
//! the Rust engine a single deserializable entry point so the complete
//! state machine (including the real bwrap [`ProcessExecutor`]) can be
//! exercised end-to-end from the CLI and later wired as the shell's
//! replacement without changing the engine.
//!
//! The spec shape is:
//!
//! ```json
//! {
//!   "request": { "base_commit": "...", "candidate_commit": "...", ... },
//!   "executor": { "base_dir": "/path/base", "candidate_dir": "/path/cand",
//!                 "scenarios_dir": "/path/scenarios", "host_home": "/path/home",
//!                 "bwrap_program": "/home/tiger/.local/bin/bwrap" }
//! }
//! ```
//!
//! The command prints every `GateOutcome::log_lines` line (the final line is
//! the v1 JSON fact), optionally writes that exact fact line atomically to
//! `--verdict-out`, and exits with `GateOutcome::exit_code` (`0`, `4` or
//! `6`; bare scenario exit 5 is normalized to a schema-valid cannot-judge
//! exit 6 inside the engine). Spec parse/JSON errors and invalid scenario
//! basenames exit `2`; a failed verdict-file write exits `3`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::fs;
use std::io::Read as _;
use std::path::PathBuf;
use std::process::ExitCode;

use serde::{Deserialize, Serialize};
use spawn_sandbox::BwrapBackend;

use crate::emit::write_verdict_atomic;
use crate::runner::{GateRequest, ProcessExecutor, run_gate};

/// Executor configuration deserialized from the spec's `executor` object.
///
/// All paths are supplied by the caller (the shell/controller layer owns
/// the work directory layout); `bwrap_program` defaults to the bare word
/// `bwrap` for library parity, but CLI callers must supply an absolute path
/// because [`spawn_sandbox::PreparedLaunch`] clears the child environment
/// and therefore does not PATH-resolve the program.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutorConfig {
    /// Baseline tree directory (sandbox read-write bind root for base runs).
    pub base_dir: PathBuf,
    /// Candidate tree directory (sandbox read-write bind root for candidate runs).
    pub candidate_dir: PathBuf,
    /// Read-only controller scenarios directory.
    pub scenarios_dir: PathBuf,
    /// Optional test Postgres socket path exposed to scenarios.
    #[serde(default)]
    pub pg_socket: Option<PathBuf>,
    /// Host home root shielded by a private tmpfs inside the profile.
    pub host_home: PathBuf,
    /// Approved read-only toolchain paths bind-mounted into the sandbox.
    #[serde(default)]
    pub approved_toolchain_paths: Vec<PathBuf>,
    /// Absolute path to the `bwrap` executable.
    #[serde(default = "default_bwrap_program")]
    pub bwrap_program: PathBuf,
    /// Path to `systemd-run` used for cgroup-scoped plans.
    #[serde(default = "default_systemd_run_program")]
    pub systemd_run_program: PathBuf,
    /// Whether to wrap bwrap in `systemd-run --user --scope`.
    #[serde(default = "default_systemd_scope")]
    pub systemd_scope: bool,
}

fn default_bwrap_program() -> PathBuf {
    PathBuf::from("bwrap")
}

fn default_systemd_run_program() -> PathBuf {
    PathBuf::from("systemd-run")
}

fn default_systemd_scope() -> bool {
    true
}

impl ExecutorConfig {
    /// Build the concrete [`ProcessExecutor`] from this DTO. The
    /// `systemd_user_env` allowlist stays empty: spec-driven runs inherit no
    /// outer systemd environment beyond what the backend itself probes.
    #[must_use]
    pub fn build_executor(&self) -> ProcessExecutor {
        let backend = BwrapBackend {
            bwrap_program: self.bwrap_program.clone(),
            systemd_run_program: self.systemd_run_program.clone(),
            systemd_scope: self.systemd_scope,
            systemd_user_env: BTreeMap::new(),
            keyctl_program: None,
        };
        ProcessExecutor {
            base_dir: self.base_dir.clone(),
            candidate_dir: self.candidate_dir.clone(),
            scenarios_dir: self.scenarios_dir.clone(),
            pg_socket: self.pg_socket.clone(),
            host_home: self.host_home.clone(),
            approved_toolchain_paths: self.approved_toolchain_paths.clone(),
            // Spec-driven production runs use the built-in eight FHS roots.
            fhs_roots: Vec::new(),
            backend,
        }
    }
}

/// Top-level `run --spec` document: the gate request plus executor config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSpec {
    /// Complete typed gate input bundle.
    pub request: GateRequest,
    /// Process/sandbox executor configuration.
    pub executor: ExecutorConfig,
}

/// Parsed `run` CLI options.
struct RunCliOpts {
    spec_path: String,
    verdict_out: Option<PathBuf>,
}

fn parse_run_args(args: &[String]) -> Result<RunCliOpts, String> {
    let mut spec_path = None;
    let mut verdict_out = None;
    let mut idx = 0usize;
    while idx < args.len() {
        let flag = args[idx].as_str();
        match flag {
            "--spec" => {
                let value = args
                    .get(idx + 1)
                    .ok_or_else(|| "--spec requires a file path or `-`".to_string())?;
                spec_path = Some(value.clone());
                idx += 2;
            }
            "--verdict-out" => {
                let value = args
                    .get(idx + 1)
                    .ok_or_else(|| "--verdict-out requires a path".to_string())?;
                verdict_out = Some(PathBuf::from(value));
                idx += 2;
            }
            other => return Err(format!("unknown run flag `{other}`")),
        }
    }
    let spec_path = spec_path.ok_or_else(|| "run requires --spec <file|->".to_string())?;
    Ok(RunCliOpts {
        spec_path,
        verdict_out,
    })
}

fn read_spec_text(path: &str) -> Result<String, String> {
    if path == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|err| format!("read spec from stdin: {err}"))?;
        Ok(buf)
    } else {
        fs::read_to_string(path).map_err(|err| format!("read spec `{path}`: {err}"))
    }
}

/// `spawn-gate run --spec <file|-> [--verdict-out <path>]` entrypoint.
pub fn cmd_run(args: &[String]) -> ExitCode {
    let opts = match parse_run_args(args) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("run: {err}");
            eprintln!("usage: spawn-gate run --spec <file|-> [--verdict-out <path>]");
            return ExitCode::from(2);
        }
    };
    let spec_text = match read_spec_text(&opts.spec_path) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("run: {err}");
            return ExitCode::from(2);
        }
    };
    let spec: RunSpec = match serde_json::from_str(&spec_text) {
        Ok(spec) => spec,
        Err(err) => {
            eprintln!("run: invalid spec JSON: {err}");
            return ExitCode::from(2);
        }
    };

    // Validate every scenario basename UP FRONT (P1-4): an invalid/empty
    // name must be a clean usage error (rc 2) before any executor/sandbox
    // work, rather than surfacing as an invalid host-fault fact or a raw
    // executor error deep in the state machine.
    let mut invalid_name = None;
    if let Some(task) = &spec.request.task_scenario
        && let Err(err) = crate::runner::validate_scenario_basename(&task.name)
    {
        invalid_name = Some(err);
    }
    if invalid_name.is_none() {
        for scenario in &spec.request.regression_scenarios {
            if let Err(err) = crate::runner::validate_scenario_basename(&scenario.name) {
                invalid_name = Some(err);
                break;
            }
        }
    }
    if let Some(err) = invalid_name {
        eprintln!("run: invalid scenario name: {err}");
        return ExitCode::from(2);
    }

    let mut executor = spec.executor.build_executor();
    let outcome = run_gate(&spec.request, &mut executor);

    // Every log line (including the terminal v1 JSON fact line) goes to
    // stdout in order, mirroring the shell gate's streamed `| ...` output.
    for line in &outcome.log_lines {
        println!("{line}");
    }

    if let Some(out) = &opts.verdict_out {
        if let Some(fact) = &outcome.fact {
            let line = fact.to_json_line();
            if let Err(err) = write_verdict_atomic(out, &line) {
                // P1-2: a failed verdict write is an infrastructure failure.
                // The fact line is already on stdout, but the destination is
                // missing/stale, so exiting 0 would let spawn-cli read an
                // old accepted verdict. Exit 3 (distinct from usage 2 and
                // the gate's own 4/6 terminals).
                eprintln!("run: cannot write verdict to {}: {err}", out.display());
                return ExitCode::from(3);
            }
        } else {
            // EXIT_BASE_DISAGREES (4) deliberately carries no fact, exactly
            // like gate.sh's base-disagreement abort; no verdict file is
            // written.
            eprintln!(
                "run: gate exited {} without a verdict fact; --verdict-out not written",
                outcome.exit_code
            );
        }
    }

    ExitCode::from(u8::try_from(outcome.exit_code).unwrap_or(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn executor_config_defaults_point_at_bare_bwrap() {
        let cfg: ExecutorConfig = serde_json::from_str(
            r#"{"base_dir":"/b","candidate_dir":"/c","scenarios_dir":"/s","host_home":"/h"}"#,
        )
        .expect("minimal executor config parses");
        assert_eq!(cfg.bwrap_program, PathBuf::from("bwrap"));
        assert!(cfg.systemd_scope);
        assert_eq!(cfg.approved_toolchain_paths.len(), 0);
        assert!(cfg.pg_socket.is_none());
        let exec = cfg.build_executor();
        assert_eq!(exec.base_dir, PathBuf::from("/b"));
        assert_eq!(exec.scenarios_dir, PathBuf::from("/s"));
        assert_eq!(exec.backend.bwrap_program, PathBuf::from("bwrap"));
    }

    #[test]
    fn run_spec_round_trips_full_request() {
        let spec = RunSpec {
            request: GateRequest {
                base_commit: "base-sha".to_string(),
                candidate_commit: "cand-sha".to_string(),
                protected_rules_text: Some("# protected\n".to_string()),
                changed_paths: vec!["crates/x/src/lib.rs".to_string()],
                cargo_manifests: Vec::new(),
                rust_sources: Vec::new(),
                task_scenario: None,
                regression_scenarios: Vec::new(),
                base_cache: BTreeMap::new(),
                cache_fingerprints: crate::runner::CacheFingerprints::default(),
                base_check: None,
            },
            executor: ExecutorConfig {
                base_dir: PathBuf::from("/b"),
                candidate_dir: PathBuf::from("/c"),
                scenarios_dir: PathBuf::from("/s"),
                pg_socket: None,
                host_home: PathBuf::from("/h"),
                approved_toolchain_paths: Vec::new(),
                bwrap_program: PathBuf::from("/home/tiger/.local/bin/bwrap"),
                systemd_run_program: PathBuf::from("/usr/bin/systemd-run"),
                systemd_scope: false,
            },
        };
        let json = serde_json::to_string(&spec).expect("serialize spec");
        let back: RunSpec = serde_json::from_str(&json).expect("deserialize spec");
        assert_eq!(back.request.base_commit, "base-sha");
        assert_eq!(back.request.candidate_commit, "cand-sha");
        assert_eq!(
            back.executor.bwrap_program,
            PathBuf::from("/home/tiger/.local/bin/bwrap")
        );
        assert!(!back.executor.systemd_scope);
    }
}
