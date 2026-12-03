//! End-to-end tests for the Wave 4 Track 4B Dynamic Gate Runtime Kernel.
//!
//! Coverage (all through the real `spawn-gate pipeline-plan` /
//! `spawn-gate pipeline-run` binaries plus a small amount of library API):
//!
//! 1. Canonical IR v1 fixtures parse and strict validation rejects bad
//!    schema/bounds/unknown fields/traversal/cycles (also covered by the
//!    framework unit tests).
//! 2. Monotonic two-layer trust overlay: exact [`TrustViolation`] variants at
//!    library level and stable `[code]` exit-1 diagnostics at CLI level.
//! 3. Deterministic DAG behavior: glob skip/trigger (LF and NUL protocols),
//!    failed-upstream halt propagation, and neutral skip not blocking
//!    dependents.
//! 4. All five composable policy combinators with exact verdicts and exit
//!    codes: `pass_k_of_n`, `red_before_green`, `retry_on_flake`,
//!    `metric_guard` (absolute + baseline ratio + missing/ambiguous
//!    cannot-judge), and cross-stage `quorum` post-pass.
//! 5. Real temporary plugin directories: SHA-verified POSIX-sh and absolute
//!    shebang Python plugins executed through `pipeline-run`, immediate
//!    hot-swap reflection, library `reload_if_changed`, tampered SHA pin
//!    rejection, symlink-escape rejection, `..` traversal rejection at IR
//!    validation, missing execute bit, and HTTP-judge SSRF validation with
//!    local cannot-judge behavior.
//!
//! A final test runs a real `strict` bwrap stage when the host sandbox plan
//! succeeds and self-skips with a loud marker on the known N252 FHS-audit
//! block (same preflight convention as `run_spec_cli.rs`).

#![allow(missing_docs)]
#![allow(clippy::too_many_lines)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use spawn_gate::framework::plugin::{PluginRegistry, sha256_file, validate_http_judge_endpoint};
use spawn_gate::framework::{
    EffectiveTrustFloor, PlatformTrustFloor, SandboxLevel, SubprocessStageExecutor, TrustFloorIr,
    TrustViolation, merge_trust_overlay, parse_pipeline_ir, run_pipeline as run_pipeline_kernel,
};
use spawn_sandbox::{BwrapBackend, SandboxBackend, SandboxError, SandboxProfile};

static SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Test harness
// ---------------------------------------------------------------------------

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("spawn-w4-dyn-{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn mkdir(&self, rel: &str) -> PathBuf {
        let p = self.path.join(rel);
        fs::create_dir_all(&p).expect("create dir");
        p
    }

    fn write_str(&self, rel: &str, content: &str) -> PathBuf {
        self.write_bytes(rel, content.as_bytes())
    }

    fn write_bytes(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&p, bytes).expect("write file");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct CliOutput {
    code: i32,
    stdout: String,
    stderr: String,
}

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_spawn-gate"))
}

fn run_bin(args: &[String]) -> CliOutput {
    let output = Command::new(bin_path())
        .args(args)
        .env_remove("SPAWN_GATE_VERDICT")
        .output()
        .expect("run spawn-gate binary");
    CliOutput {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn run_pipeline(ir: &Path, extra: &[String]) -> CliOutput {
    let mut args = vec![
        "pipeline-run".to_string(),
        "--ir".to_string(),
        ir.display().to_string(),
    ];
    args.extend(extra.iter().cloned());
    run_bin(&args)
}

fn plan_pipeline(ir: &Path, extra: &[String]) -> CliOutput {
    let mut args = vec![
        "pipeline-plan".to_string(),
        "--ir".to_string(),
        ir.display().to_string(),
    ];
    args.extend(extra.iter().cloned());
    run_bin(&args)
}

/// Run `pipeline-run` with additional environment overrides (the child
/// otherwise inherits the test process environment).
fn run_pipeline_env(ir: &Path, extra: &[String], envs: &[(&str, &str)]) -> CliOutput {
    let mut args = vec![
        "pipeline-run".to_string(),
        "--ir".to_string(),
        ir.display().to_string(),
    ];
    args.extend(extra.iter().cloned());
    let output = Command::new(bin_path())
        .args(&args)
        .env_remove("SPAWN_GATE_VERDICT")
        .envs(envs.iter().map(|(k, v)| (k, v)))
        .output()
        .expect("run spawn-gate binary with env");
    CliOutput {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// Inline `--flag=value` argument for path-valued flags.
fn flag(name: &str, value: &Path) -> String {
    format!("{name}={}", value.display())
}

fn parse_json_output(out: &CliOutput) -> Value {
    serde_json::from_str(&out.stdout)
        .unwrap_or_else(|err| panic!("stdout must be JSON: {err}\nstdout={}", out.stdout))
}

fn stage_json<'a>(out: &'a Value, id: &str) -> &'a Value {
    out.get("stages")
        .and_then(Value::as_array)
        .and_then(|stages| {
            stages
                .iter()
                .find(|stage| stage.get("id").and_then(Value::as_str) == Some(id))
        })
        .unwrap_or_else(|| panic!("stage `{id}` not found in outcome: {out}"))
}

fn text<'a>(stage: &'a Value, key: &str) -> &'a str {
    stage.get(key).and_then(Value::as_str).unwrap_or_default()
}

fn metric_value(out: &Value, name: &str) -> f64 {
    out.get("metrics")
        .and_then(Value::as_array)
        .and_then(|metrics| {
            metrics
                .iter()
                .find(|m| m.get("metric").and_then(Value::as_str) == Some(name))
        })
        .and_then(|m| m.get("value"))
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("metric `{name}` not found in outcome: {out}"))
}

fn set_executable(path: &Path) {
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod 755");
}

// ---------------------------------------------------------------------------
// IR / floor fixture builders
// ---------------------------------------------------------------------------

fn floor_json(
    sandbox: &str,
    audit: bool,
    empty_tests: bool,
    timeout_s: u64,
    paths: &[&str],
) -> Value {
    json!({
        "protected_paths": paths,
        "min_sandbox": sandbox,
        "require_static_audit": audit,
        "forbid_empty_tests": empty_tests,
        "max_timeout_s": timeout_s,
    })
}

/// Permissive operator/project floor used by the reliable direct-execution
/// E2E tests on the polluted N252 host (the secure default platform floor is
/// strict and is exercised separately by the trust tests).
fn loose_floor() -> Value {
    floor_json("none", false, false, 3600, &[])
}

fn write_json_file(tmp: &TempDir, rel: &str, value: &Value) -> PathBuf {
    tmp.write_str(
        rel,
        &serde_json::to_string_pretty(value).expect("serialize fixture"),
    )
}

fn write_loose_platform(tmp: &TempDir) -> PathBuf {
    write_json_file(tmp, "platform-loose.json", &loose_floor())
}

fn write_ir(tmp: &TempDir, rel: &str, ir: &Value) -> PathBuf {
    write_json_file(tmp, rel, ir)
}

// Test fixture builders take owned JSON values so call sites can pass fresh
// `json!` documents directly; the values are embedded into the returned IR.
#[allow(clippy::needless_pass_by_value)]
fn base_ir(
    name: &str,
    floor: Value,
    plugins: Vec<Value>,
    stages: Vec<Value>,
    topo: &[&str],
) -> Value {
    json!({
        "schema_version": 1,
        "name": name,
        "version": 1,
        "trust_floor": floor,
        "plugins": plugins,
        "policies": {},
        "stages": stages,
        "topo_order": topo,
    })
}

#[allow(clippy::too_many_arguments)] // one parameter per canonical StageDef field
#[allow(clippy::needless_pass_by_value)] // owned action/policy JSON embedded in the fixture
fn stage(
    id: &str,
    kind: &str,
    depends_on: &[&str],
    when_changed: &[&str],
    sandbox: &str,
    timeout_s: u64,
    action: Value,
    policy: Vec<Value>,
) -> Value {
    json!({
        "id": id,
        "kind": kind,
        "depends_on": depends_on,
        "when_changed": when_changed,
        "sandbox": sandbox,
        "timeout_s": timeout_s,
        "concurrency": "serial",
        "cache_inputs": [],
        "env": {},
        "action": action,
        "policy": policy,
    })
}

fn command_action(argv: &[&str]) -> Value {
    json!({ "kind": "command", "argv": argv })
}

fn builtin_action(name: &str) -> Value {
    json!({ "kind": "builtin", "name": name })
}

fn plugin_action(plugin: &str, args: &[&str]) -> Value {
    json!({ "kind": "plugin", "plugin": plugin, "args": args })
}

fn guard(metric: &str, op: &str, value: f64) -> Value {
    json!({ "kind": "metric_guard", "metric": metric, "op": op, "value": value })
}

fn plugin_def(name: &str, kind: &str, entrypoint: &str, sha256: Option<&str>) -> Value {
    json!({
        "name": name,
        "kind": kind,
        "entrypoint": entrypoint,
        "capabilities": [],
        "sha256": sha256,
    })
}

fn plugin_stage(id: &str, plugin: &str, args: &[&str], policy: Vec<Value>) -> Value {
    stage(
        id,
        "benchmark",
        &[],
        &[],
        "none",
        30,
        plugin_action(plugin, args),
        policy,
    )
}

fn plugin_pipeline_ir(name: &str, plugins: &[Value], stages: &[Value], topo: &[&str]) -> Value {
    base_ir(name, loose_floor(), plugins.to_vec(), stages.to_vec(), topo)
}

// ---------------------------------------------------------------------------
// Group 1: CLI contract, help, usage errors, canonical fixture / strict parse
// ---------------------------------------------------------------------------

#[test]
fn cli_help_and_argument_errors() {
    let help_plan = run_bin(&["pipeline-plan".to_string(), "--help".to_string()]);
    assert_eq!(help_plan.code, 0);
    assert!(help_plan.stdout.contains("pipeline-plan --ir"));
    assert!(help_plan.stdout.contains("Exit codes: 0 passed"));

    let help_run = run_bin(&["pipeline-run".to_string(), "-h".to_string()]);
    assert_eq!(help_run.code, 0);
    assert!(help_run.stdout.contains("pipeline-run --ir"));

    let no_ir = run_bin(&["pipeline-plan".to_string()]);
    assert_eq!(no_ir.code, 2);
    assert!(no_ir.stderr.contains("missing required --ir"));

    let unknown = run_bin(&["pipeline-run".to_string(), "--bogus".to_string()]);
    assert_eq!(unknown.code, 2);
    assert!(unknown.stderr.contains("unknown pipeline flag"));

    let missing_value = run_bin(&["pipeline-plan".to_string(), "--ir".to_string()]);
    assert_eq!(missing_value.code, 2);
    assert!(missing_value.stderr.contains("requires a value"));

    let tmp = TempDir::new("cli-errors");

    let missing_file = run_pipeline(&tmp.path().join("nope.json"), &[]);
    assert_eq!(missing_file.code, 2);
    assert!(missing_file.stderr.contains("read IR file"));

    let bad_json = tmp.write_str("bad.json", "{ not json");
    let bad_out = run_pipeline(&bad_json, &[]);
    assert_eq!(bad_out.code, 2);
    assert!(bad_out.stderr.contains("invalid pipeline IR JSON"));

    let mut schema_ir = base_ir("bad-schema", loose_floor(), vec![], vec![], &[]);
    schema_ir["schema_version"] = json!(2);
    let schema_path = write_ir(&tmp, "schema2.json", &schema_ir);
    let schema_out = run_pipeline(&schema_path, &[]);
    assert_eq!(schema_out.code, 2);
    assert!(schema_out.stderr.contains("schema_version must be 1"));

    // Declaring plugins without --plugin-dir is a setup error (after the
    // trust overlay merges, so supply the permissive platform floor).
    let platform = write_loose_platform(&tmp);
    let needs_plugin = plugin_pipeline_ir(
        "needs-plugin",
        &[plugin_def("p", "executable", "p.sh", None)],
        &[plugin_stage("s", "p", &[], vec![])],
        &["s"],
    );
    let needs_path = write_ir(&tmp, "needs-plugin.json", &needs_plugin);
    let no_plugin_dir_out = run_pipeline(&needs_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(no_plugin_dir_out.code, 2);
    assert!(no_plugin_dir_out.stderr.contains("--plugin-dir"));
}

#[test]
fn plan_emits_contract_json_and_rejects_strict_documents() {
    let tmp = TempDir::new("plan-contract");
    let platform = write_loose_platform(&tmp);

    let ir = base_ir(
        "plan-canonical",
        loose_floor(),
        vec![plugin_def("sh-plugin", "executable", "run.sh", None)],
        vec![
            stage(
                "a",
                "build",
                &[],
                &["src/**"],
                "strict",
                600,
                command_action(&["sh", "-c", "true"]),
                vec![json!({"kind": "pass_k_of_n", "k": 3, "n": 3})],
            ),
            stage(
                "b",
                "judge",
                &["a"],
                &[],
                "none",
                30,
                plugin_action("sh-plugin", &["x"]),
                vec![guard("p99_ms", "le", 1.05)],
            ),
        ],
        &["a", "b"],
    );
    let ir_path = write_ir(&tmp, "canonical.json", &ir);

    let out = plan_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 0, "stderr={}", out.stderr);
    let plan = parse_json_output(&out);
    assert_eq!(plan["kind"], "spawn_gate_pipeline_plan");
    assert_eq!(plan["schema_version"], 1);
    assert_eq!(plan["name"], "plan-canonical");
    assert_eq!(plan["version"], 1);
    assert_eq!(plan["topo_order"], json!(["a", "b"]));
    assert_eq!(plan["waves"], json!([["a"], ["b"]]));
    assert_eq!(plan["trust_floor"]["min_sandbox"], "none");
    assert_eq!(plan["plugins"][0]["name"], "sh-plugin");

    let plan_a = stage_json(&plan, "a");
    assert_eq!(plan_a["would_run"], false);
    assert_eq!(plan_a["matched_changed"], json!([]));
    assert_eq!(plan_a["policy_kinds"], json!(["pass_k_of_n"]));
    assert_eq!(plan_a["sandbox"], "strict");
    let plan_b = stage_json(&plan, "b");
    assert_eq!(plan_b["would_run"], true);
    assert_eq!(plan_b["policy_kinds"], json!(["metric_guard"]));

    // Supplying line-mode changed paths matching `src/**` flips would_run
    // and records the matched paths deterministically.
    let changed = tmp.write_str("changed-src.txt", "src/main.rs\n");
    let triggered = plan_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed", &changed),
        ],
    );
    assert_eq!(triggered.code, 0, "stderr={}", triggered.stderr);
    let triggered_plan = parse_json_output(&triggered);
    assert_eq!(stage_json(&triggered_plan, "a")["would_run"], true);
    assert_eq!(
        stage_json(&triggered_plan, "a")["matched_changed"],
        json!(["src/main.rs"])
    );

    // Unknown top-level field is denied.
    let mut unknown = ir.clone();
    unknown["bogus"] = json!(1);
    let unknown_path = write_ir(&tmp, "unknown.json", &unknown);
    let unknown_out = plan_pipeline(&unknown_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(unknown_out.code, 2);
    assert!(
        unknown_out.stderr.contains("invalid pipeline IR JSON")
            && unknown_out.stderr.contains("unknown field"),
        "stderr={}",
        unknown_out.stderr
    );

    // Traversal plugin entrypoint fails semantic validation.
    let mut traversal = ir.clone();
    traversal["plugins"][0]["entrypoint"] = json!("../run.sh");
    let traversal_path = write_ir(&tmp, "traversal.json", &traversal);
    let traversal_out = plan_pipeline(&traversal_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(traversal_out.code, 2);
    assert!(
        traversal_out.stderr.contains("unsafe path"),
        "stderr={}",
        traversal_out.stderr
    );

    // topo_order contradicting dependencies is rejected.
    let mut cycle = ir.clone();
    cycle["topo_order"] = json!(["b", "a"]);
    let cycle_path = write_ir(&tmp, "cycle.json", &cycle);
    let cycle_out = plan_pipeline(&cycle_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(cycle_out.code, 2);
    assert!(
        cycle_out.stderr.contains("invalid pipeline DAG"),
        "stderr={}",
        cycle_out.stderr
    );
}

// ---------------------------------------------------------------------------
// Group 2: monotonic two-layer trust overlay
// ---------------------------------------------------------------------------

#[test]
fn trust_monotonic_enforcement_exact_violations() {
    // Library level: the shipped secure platform floor is strict; a loose
    // project overlay is the exact SandboxWeakened variant.
    let platform = PlatformTrustFloor::secure_default();
    let loose_project: TrustFloorIr =
        serde_json::from_value(loose_floor()).expect("loose floor deserializes");
    let violation = merge_trust_overlay(&platform, &loose_project)
        .expect_err("loose project must weaken the strict platform floor");
    assert!(matches!(
        violation,
        TrustViolation::SandboxWeakened {
            platform: SandboxLevel::Strict,
            project: SandboxLevel::None,
        }
    ));
    assert_eq!(violation.code(), "sandbox_weakened");

    // A strengthening project merges: sandbox stays strict, timeout tightens
    // to the project ceiling, and platform paths survive the union.
    let strict_project: TrustFloorIr =
        serde_json::from_value(floor_json("strict", true, true, 600, &["proj/"]))
            .expect("strict floor deserializes");
    let merged = merge_trust_overlay(&platform, &strict_project).expect("strengthening merges");
    assert_eq!(merged.floor.min_sandbox, SandboxLevel::Strict);
    assert_eq!(merged.floor.max_timeout_s, 600);
    assert!(merged.floor.protected_paths.contains(&"proj/".to_string()));
    assert!(
        merged
            .floor
            .protected_paths
            .contains(&"Cargo.lock".to_string())
    );
    assert!(merged.floor.require_static_audit);
    assert!(merged.floor.forbid_empty_tests);

    let tmp = TempDir::new("trust-monotonic");

    // CLI (a): no platform file -> secure default strict vs loose project.
    // The IR carries one unconditional pass stage so it passes the v1
    // non-empty-stages parse gate; the overlay merge fails first.
    let weak_ir = base_ir(
        "trust-weak",
        loose_floor(),
        vec![],
        vec![stage(
            "x",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        )],
        &["x"],
    );
    let weak_path = write_ir(&tmp, "weak.json", &weak_ir);
    let weak_out = plan_pipeline(&weak_path, &[]);
    assert_eq!(weak_out.code, 1);
    assert!(
        weak_out.stderr.contains("[sandbox_weakened]"),
        "stderr={}",
        weak_out.stderr
    );

    // CLI (b): platform requires static audit; project turns it off.
    let audit_platform = write_json_file(
        &tmp,
        "platform-audit.json",
        &floor_json("none", true, false, 3600, &[]),
    );
    let no_audit_ir = base_ir(
        "trust-audit",
        floor_json("none", false, false, 3600, &[]),
        vec![],
        vec![stage(
            "x",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        )],
        &["x"],
    );
    let no_audit_path = write_ir(&tmp, "no-audit.json", &no_audit_ir);
    let audit_out = plan_pipeline(&no_audit_path, &[flag("--trust-floor", &audit_platform)]);
    assert_eq!(audit_out.code, 1);
    assert!(
        audit_out.stderr.contains("[static_audit_disabled]"),
        "stderr={}",
        audit_out.stderr
    );

    // CLI (c): project timeout ceiling above the platform ceiling.
    let timeout_platform = write_json_file(
        &tmp,
        "platform-timeout.json",
        &floor_json("none", false, false, 60, &[]),
    );
    let timeout_ir = base_ir(
        "trust-timeout",
        floor_json("none", false, false, 3600, &[]),
        vec![],
        vec![stage(
            "x",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        )],
        &["x"],
    );
    let timeout_path = write_ir(&tmp, "timeout.json", &timeout_ir);
    let timeout_out = plan_pipeline(&timeout_path, &[flag("--trust-floor", &timeout_platform)]);
    assert_eq!(timeout_out.code, 1);
    assert!(
        timeout_out.stderr.contains("[timeout_ceiling_exceeded]"),
        "stderr={}",
        timeout_out.stderr
    );

    // CLI (d): an unsafe project protected path is rejected by strict IR
    // validation at parse time (rc2, `unsafe path`). The trust merge layer
    // independently defends in depth with TrustViolation::UnsafeProtectedPath.
    let loose_platform = write_loose_platform(&tmp);
    let bad_path_ir = base_ir(
        "trust-path",
        floor_json("none", false, false, 3600, &["../escape"]),
        vec![],
        vec![],
        &[],
    );
    let bad_path_doc = write_ir(&tmp, "bad-path.json", &bad_path_ir);
    let bad_path_out = plan_pipeline(&bad_path_doc, &[flag("--trust-floor", &loose_platform)]);
    assert_eq!(bad_path_out.code, 2);
    assert!(
        bad_path_out.stderr.contains("unsafe path"),
        "stderr={}",
        bad_path_out.stderr
    );
    let bad_floor: TrustFloorIr =
        serde_json::from_value(floor_json("none", false, false, 3600, &["../escape"]))
            .expect("bad floor shape still deserializes");
    let unsafe_violation = merge_trust_overlay(&PlatformTrustFloor::secure_default(), &bad_floor)
        .expect_err("trust merge must reject traversal protected paths");
    assert!(matches!(
        unsafe_violation,
        TrustViolation::UnsafeProtectedPath { .. }
    ));
    assert_eq!(unsafe_violation.code(), "unsafe_protected_path");

    // CLI (e): a stage weaker than the effective floor is rejected at plan.
    let strict_platform = write_json_file(
        &tmp,
        "platform-strict.json",
        &floor_json("strict", true, true, 3600, &[]),
    );
    let stage_weak_ir = base_ir(
        "stage-weak",
        floor_json("strict", true, true, 3600, &[]),
        vec![],
        vec![stage(
            "w",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        )],
        &["w"],
    );
    let stage_weak_path = write_ir(&tmp, "stage-weak.json", &stage_weak_ir);
    let stage_weak_out =
        plan_pipeline(&stage_weak_path, &[flag("--trust-floor", &strict_platform)]);
    assert_eq!(stage_weak_out.code, 1);
    assert!(
        stage_weak_out.stderr.contains("[stage_sandbox_too_weak]"),
        "stderr={}",
        stage_weak_out.stderr
    );
}

// ---------------------------------------------------------------------------
// Group 3: DAG glob scheduling and halt propagation
// ---------------------------------------------------------------------------

#[test]
fn dag_glob_skip_and_trigger() {
    let tmp = TempDir::new("dag-glob");
    let platform = write_loose_platform(&tmp);
    let ir = base_ir(
        "glob-pipeline",
        loose_floor(),
        vec![],
        vec![stage(
            "g",
            "build",
            &[],
            &["src/**"],
            "none",
            30,
            command_action(&["sh", "-c", "echo GLOB_RAN_MARKER"]),
            vec![],
        )],
        &["g"],
    );
    let ir_path = write_ir(&tmp, "glob.json", &ir);

    // No glob match -> neutral skip, pipeline still passes. Line-mode file
    // with LF delimiters exercises the `--changed` protocol.
    let docs_changed = tmp.write_str("changed-docs.txt", "docs/readme.md\n");
    let skip_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed", &docs_changed),
        ],
    );
    assert_eq!(skip_out.code, 0, "stderr={}", skip_out.stderr);
    let skip_plan = parse_json_output(&skip_out);
    assert_eq!(skip_plan["overall"], "passed");
    let skipped = stage_json(&skip_plan, "g");
    assert_eq!(skipped["status"], "skipped_unchanged");
    assert_eq!(skipped["stdout_preview"], "");
    assert_eq!(skip_plan["counts"]["skipped_unchanged"], 1);

    // A matching deep path triggers the stage and captures its output.
    let src_changed = tmp.write_str("changed-src.txt", "src/a/b/main.rs\n");
    let run_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed", &src_changed),
        ],
    );
    assert_eq!(run_out.code, 0, "stderr={}", run_out.stderr);
    let run_plan = parse_json_output(&run_out);
    let ran = stage_json(&run_plan, "g");
    assert_eq!(ran["status"], "accepted");
    assert!(text(ran, "stdout_preview").contains("GLOB_RAN_MARKER"));
    assert_eq!(ran["matched_changed"], json!(["src/a/b/main.rs"]));
    assert_eq!(ran["attempts"][0]["exit_code"], 0);

    // NUL-delimited protocol with two paths: only the matching one is kept.
    let nul_changed = tmp.write_bytes("changed.nul", b"docs/x.md\0src/lib.rs\0");
    let nul_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &nul_changed),
        ],
    );
    assert_eq!(nul_out.code, 0, "stderr={}", nul_out.stderr);
    let nul_plan = parse_json_output(&nul_out);
    assert_eq!(
        stage_json(&nul_plan, "g")["matched_changed"],
        json!(["src/lib.rs"])
    );
}

#[test]
fn dag_failed_upstream_halts_and_propagates() {
    let tmp = TempDir::new("dag-halt");
    let platform = write_loose_platform(&tmp);
    let ir = base_ir(
        "halt-pipeline",
        loose_floor(),
        vec![],
        vec![
            stage(
                "up",
                "build",
                &[],
                &[],
                "none",
                30,
                command_action(&["sh", "-c", "echo UP_OUT; echo UP_ERR_MARKER >&2; exit 1"]),
                vec![],
            ),
            stage(
                "down",
                "judge",
                &["up"],
                &[],
                "none",
                30,
                command_action(&["sh", "-c", "echo DOWN_RAN_MARKER"]),
                vec![],
            ),
        ],
        &["up", "down"],
    );
    let ir_path = write_ir(&tmp, "halt.json", &ir);

    let out = run_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 1, "stdout={}", out.stdout);
    let plan = parse_json_output(&out);
    assert_eq!(plan["overall"], "rejected");

    let up = stage_json(&plan, "up");
    assert_eq!(up["status"], "rejected");
    assert_eq!(up["exit_code"], 1);
    assert!(text(up, "stderr_preview").contains("UP_ERR_MARKER"));

    let down = stage_json(&plan, "down");
    assert_eq!(down["status"], "skipped_dependency");
    assert_eq!(
        down["attempts"].as_array().expect("attempts array").len(),
        0
    );
    assert!(
        down["reason"]
            .as_str()
            .unwrap_or("")
            .contains("upstream stage `up`"),
        "reason={}",
        down["reason"]
    );
    assert_eq!(plan["counts"]["rejected"], 1);
    assert_eq!(plan["counts"]["skipped_dependency"], 1);
}

#[test]
fn dag_skipped_unchanged_does_not_block_dependent() {
    let tmp = TempDir::new("dag-skip-neutral");
    let platform = write_loose_platform(&tmp);
    let ir = base_ir(
        "neutral-skip",
        loose_floor(),
        vec![],
        vec![
            stage(
                "up",
                "build",
                &[],
                &["never/**"],
                "none",
                30,
                builtin_action("pass"),
                vec![],
            ),
            stage(
                "down",
                "build",
                &["up"],
                &[],
                "none",
                30,
                command_action(&["sh", "-c", "echo DOWN_OK_MARKER"]),
                vec![],
            ),
        ],
        &["up", "down"],
    );
    let ir_path = write_ir(&tmp, "neutral.json", &ir);
    let changed = tmp.write_str("changed.txt", "docs/notes.md\n");

    let out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed", &changed),
        ],
    );
    assert_eq!(out.code, 0, "stderr={}", out.stderr);
    let plan = parse_json_output(&out);
    assert_eq!(plan["overall"], "passed");
    assert_eq!(stage_json(&plan, "up")["status"], "skipped_unchanged");
    let down = stage_json(&plan, "down");
    assert_eq!(down["status"], "accepted");
    assert!(text(down, "stdout_preview").contains("DOWN_OK_MARKER"));
    assert_eq!(plan["counts"]["skipped_unchanged"], 1);
    assert_eq!(plan["counts"]["accepted"], 1);
}

// ---------------------------------------------------------------------------
// Group 4: the five composable policy combinators
// ---------------------------------------------------------------------------

const ATTEMPT_BRANCH_SCRIPT: &str = r#"if [ "$SPAWN_GATE_ATTEMPT" = "1" ]; then echo "attempt-one-red"; exit 1; fi; echo "attempt-$SPAWN_GATE_ATTEMPT-green""#;

#[test]
fn policy_pass_k_of_n_counts_attempts() {
    let tmp = TempDir::new("policy-passk");
    let platform = write_loose_platform(&tmp);

    // k=2 n=3 with the first attempt red and the next two green: accepted.
    let accept_ir = base_ir(
        "passk-accept",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", ATTEMPT_BRANCH_SCRIPT]),
            vec![json!({"kind": "pass_k_of_n", "k": 2, "n": 3})],
        )],
        &["s"],
    );
    let accept_path = write_ir(&tmp, "passk-accept.json", &accept_ir);
    let accept_out = run_pipeline(&accept_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(accept_out.code, 0, "stderr={}", accept_out.stderr);
    let accept_plan = parse_json_output(&accept_out);
    let s = stage_json(&accept_plan, "s");
    assert_eq!(s["status"], "accepted");
    let codes: Vec<i32> = s["attempts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| i32::try_from(a["exit_code"].as_i64().unwrap()).unwrap())
        .collect();
    assert_eq!(codes, vec![1, 0, 0]);
    assert!(s["reason"].as_str().unwrap_or("").contains("passed 2/3"));

    // k=3 n=3 against the same script: only two successes -> rejected.
    let reject_ir = base_ir(
        "passk-reject",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", ATTEMPT_BRANCH_SCRIPT]),
            vec![json!({"kind": "pass_k_of_n", "k": 3, "n": 3})],
        )],
        &["s"],
    );
    let reject_path = write_ir(&tmp, "passk-reject.json", &reject_ir);
    let reject_out = run_pipeline(&reject_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(reject_out.code, 1);
    let reject_plan = parse_json_output(&reject_out);
    assert_eq!(stage_json(&reject_plan, "s")["status"], "rejected");
    assert_eq!(reject_plan["overall"], "rejected");
}

#[test]
fn policy_red_before_green_colors() {
    let tmp = TempDir::new("policy-rbg");
    let platform = write_loose_platform(&tmp);

    let red_then_green = r#"if [ "$SPAWN_GATE_ATTEMPT" = "1" ]; then echo red-first; exit 1; fi; echo green-second; exit 0"#;
    let ok_ir = base_ir(
        "rbg-ok",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", red_then_green]),
            vec![json!({"kind": "red_before_green"})],
        )],
        &["s"],
    );
    let ok_path = write_ir(&tmp, "rbg-ok.json", &ok_ir);
    let ok_out = run_pipeline(&ok_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(ok_out.code, 0, "stderr={}", ok_out.stderr);
    let ok_plan = parse_json_output(&ok_out);
    let s = stage_json(&ok_plan, "s");
    assert_eq!(s["status"], "accepted");
    assert_eq!(s["attempts"].as_array().unwrap().len(), 2);

    // First attempt already green -> main_red violation.
    let first_green = "echo green-on-attempt-one; exit 0";
    let main_red_ir = base_ir(
        "rbg-mainred",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", first_green]),
            vec![json!({"kind": "red_before_green"})],
        )],
        &["s"],
    );
    let main_red_path = write_ir(&tmp, "rbg-mainred.json", &main_red_ir);
    let main_red_out = run_pipeline(&main_red_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(main_red_out.code, 1);
    let main_red_plan = parse_json_output(&main_red_out);
    assert_eq!(stage_json(&main_red_plan, "s")["status"], "main_red");

    // Both attempts red -> plain rejection.
    let always_red = "echo always-red; exit 1";
    let red_ir = base_ir(
        "rbg-red",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", always_red]),
            vec![json!({"kind": "red_before_green"})],
        )],
        &["s"],
    );
    let red_path = write_ir(&tmp, "rbg-red.json", &red_ir);
    let red_out = run_pipeline(&red_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(red_out.code, 1);
    assert_eq!(
        stage_json(&parse_json_output(&red_out), "s")["status"],
        "rejected"
    );
}

#[test]
fn policy_retry_on_flake_recovers_or_exhausts() {
    let tmp = TempDir::new("policy-retry");
    let platform = write_loose_platform(&tmp);

    // Fails attempt 1, recovers on attempt 2 -> flaked but pipeline passes.
    let recover_script = r#"if [ "$SPAWN_GATE_ATTEMPT" = "1" ]; then echo flaky-red; exit 1; fi; echo recovered; exit 0"#;
    let recover_ir = base_ir(
        "retry-recover",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", recover_script]),
            vec![json!({"kind": "retry_on_flake", "max_retries": 2})],
        )],
        &["s"],
    );
    let recover_path = write_ir(&tmp, "retry-recover.json", &recover_ir);
    let recover_out = run_pipeline(&recover_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(recover_out.code, 0, "stderr={}", recover_out.stderr);
    let recover_plan = parse_json_output(&recover_out);
    let s = stage_json(&recover_plan, "s");
    assert_eq!(s["status"], "flaked");
    assert_eq!(s["attempts"].as_array().unwrap().len(), 2);
    assert!(
        s["reason"]
            .as_str()
            .unwrap_or("")
            .contains("recovered on attempt 2")
    );
    assert_eq!(recover_plan["overall"], "passed");
    assert_eq!(recover_plan["counts"]["flaked"], 1);

    // Every attempt fails within max_retries=1 (budget 2) -> rejected.
    let exhaust_ir = base_ir(
        "retry-exhaust",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", "echo boom; exit 1"]),
            vec![json!({"kind": "retry_on_flake", "max_retries": 1})],
        )],
        &["s"],
    );
    let exhaust_path = write_ir(&tmp, "retry-exhaust.json", &exhaust_ir);
    let exhaust_out = run_pipeline(&exhaust_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(exhaust_out.code, 1);
    let exhaust_plan = parse_json_output(&exhaust_out);
    let exhausted = stage_json(&exhaust_plan, "s");
    assert_eq!(exhausted["status"], "rejected");
    assert_eq!(exhausted["attempts"].as_array().unwrap().len(), 2);
    assert!(
        exhausted["reason"]
            .as_str()
            .unwrap_or("")
            .contains("all 2 attempts failed")
    );

    // First attempt green -> accepted with a single attempt (no retries).
    let first_ok_ir = base_ir(
        "retry-firstok",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", "echo first-ok; exit 0"]),
            vec![json!({"kind": "retry_on_flake", "max_retries": 2})],
        )],
        &["s"],
    );
    let first_ok_path = write_ir(&tmp, "retry-firstok.json", &first_ok_ir);
    let first_ok_out = run_pipeline(&first_ok_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(first_ok_out.code, 0, "stderr={}", first_ok_out.stderr);
    let first_ok_plan = parse_json_output(&first_ok_out);
    let first = stage_json(&first_ok_plan, "s");
    assert_eq!(first["status"], "accepted");
    assert_eq!(first["attempts"].as_array().unwrap().len(), 1);
}

fn run_metric_case(
    tmp: &TempDir,
    label: &str,
    script: &str,
    policy: Value,
    baseline_content: Option<&str>,
) -> CliOutput {
    let platform = write_loose_platform(tmp);
    let ir = base_ir(
        &format!("metric-{label}"),
        loose_floor(),
        vec![],
        vec![stage(
            "m",
            "benchmark",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", script]),
            vec![policy],
        )],
        &["m"],
    );
    let ir_path = write_ir(tmp, &format!("metric-{label}.json"), &ir);
    let mut extra = vec![flag("--trust-floor", &platform)];
    if let Some(content) = baseline_content {
        let baseline = tmp.write_str(&format!("baseline-{label}"), content);
        extra.push(flag("--baseline-metrics", &baseline));
    }
    run_pipeline(&ir_path, &extra)
}

#[test]
fn policy_metric_guards_absolute_ratio_and_cannot_judge() {
    // Absolute `le` pass with a METRIC line.
    let pass = run_metric_case(
        &tmp_fresh("metric-pass"),
        "pass",
        "echo 'METRIC p99_ms 12.5'",
        guard("p99_ms", "le", 20.0),
        None,
    );
    assert_eq!(pass.code, 0, "stderr={}", pass.stderr);
    let pass_plan = parse_json_output(&pass);
    assert_eq!(stage_json(&pass_plan, "m")["status"], "accepted");
    assert!((metric_value(&pass_plan, "p99_ms") - 12.5).abs() < 1e-9);
    assert_eq!(pass_plan["metrics"][0]["source"], json!("metric_line"));

    // Absolute bound regression -> metric_regression + exit 1.
    let regress = run_metric_case(
        &tmp_fresh("metric-regress"),
        "regress",
        "echo 'METRIC p99_ms 99'",
        guard("p99_ms", "le", 20.0),
        None,
    );
    assert_eq!(regress.code, 1);
    let regress_plan = parse_json_output(&regress);
    assert_eq!(
        stage_json(&regress_plan, "m")["status"],
        "metric_regression"
    );
    assert_eq!(regress_plan["overall"], "rejected");

    // Baseline ratio pass (104 <= 100 * 1.05).
    let ratio_pass = run_metric_case(
        &tmp_fresh("metric-ratio-pass"),
        "ratio-pass",
        "echo 'METRIC p99_ms 104'",
        guard("p99_ms", "le_baseline_ratio", 1.05),
        Some(r#"{"p99_ms": 100}"#),
    );
    assert_eq!(ratio_pass.code, 0, "stderr={}", ratio_pass.stderr);
    assert_eq!(
        stage_json(&parse_json_output(&ratio_pass), "m")["status"],
        "accepted"
    );

    // Baseline ratio regression (106 > 105).
    let ratio_fail = run_metric_case(
        &tmp_fresh("metric-ratio-fail"),
        "ratio-fail",
        "echo 'METRIC p99_ms 106'",
        guard("p99_ms", "le_baseline_ratio", 1.05),
        Some(r#"{"p99_ms": 100}"#),
    );
    assert_eq!(ratio_fail.code, 1);
    assert_eq!(
        stage_json(&parse_json_output(&ratio_fail), "m")["status"],
        "metric_regression"
    );

    // Missing metric evidence -> cannot_judge + exit 6.
    let missing = run_metric_case(
        &tmp_fresh("metric-missing"),
        "missing",
        "echo no metric evidence here",
        guard("p99_ms", "le", 20.0),
        None,
    );
    assert_eq!(missing.code, 6, "stderr={}", missing.stderr);
    let missing_plan = parse_json_output(&missing);
    assert_eq!(stage_json(&missing_plan, "m")["status"], "cannot_judge");
    assert_eq!(missing_plan["overall"], "cannot_judge");

    // Ratio guard without the named baseline key -> cannot_judge.
    let no_baseline = run_metric_case(
        &tmp_fresh("metric-no-baseline"),
        "no-baseline",
        "echo 'METRIC p99_ms 100'",
        guard("p99_ms", "le_baseline_ratio", 1.05),
        Some(r#"{"other_metric": 1}"#),
    );
    assert_eq!(no_baseline.code, 6);
    assert_eq!(
        stage_json(&parse_json_output(&no_baseline), "m")["status"],
        "cannot_judge"
    );

    // Line-format baseline file (`NAME=VALUE`) is accepted via the CLI.
    let line_baseline = run_metric_case(
        &tmp_fresh("metric-line-baseline"),
        "line-baseline",
        "echo 'METRIC p99_ms 104'",
        guard("p99_ms", "le_baseline_ratio", 1.05),
        Some("p99_ms=100\n# a comment\n"),
    );
    assert_eq!(line_baseline.code, 0, "stderr={}", line_baseline.stderr);

    // Ambiguous distinct observations -> cannot_judge.
    let ambiguous = run_metric_case(
        &tmp_fresh("metric-ambiguous"),
        "ambiguous",
        "echo 'METRIC p99_ms 1'; echo 'METRIC p99_ms 2'",
        guard("p99_ms", "le", 100.0),
        None,
    );
    assert_eq!(ambiguous.code, 6);
    assert_eq!(
        stage_json(&parse_json_output(&ambiguous), "m")["status"],
        "cannot_judge"
    );
}

/// Each metric sub-case gets its own TempDir so labels never collide.
fn tmp_fresh(label: &str) -> TempDir {
    TempDir::new(label)
}

#[test]
fn policy_quorum_post_pass() {
    let tmp = TempDir::new("policy-quorum");
    let platform = write_loose_platform(&tmp);

    let workers = |fail_id: Option<&str>| -> Vec<Value> {
        ["w1", "w2", "w3"]
            .iter()
            .map(|id| {
                if Some(*id) == fail_id {
                    stage(
                        id,
                        "build",
                        &[],
                        &[],
                        "none",
                        30,
                        command_action(&["sh", "-c", "echo worker-failed; exit 1"]),
                        vec![],
                    )
                } else {
                    stage(
                        id,
                        "build",
                        &[],
                        &[],
                        "none",
                        30,
                        builtin_action("pass"),
                        vec![],
                    )
                }
            })
            .collect()
    };

    // All three workers pass; quorum 3/3 on `q` -> pipeline passes and the
    // quorum reason is recorded as accepted.
    let mut ok_stages = workers(None);
    ok_stages.push(stage(
        "q",
        "judge",
        &["w1", "w2", "w3"],
        &[],
        "none",
        30,
        builtin_action("pass"),
        vec![json!({"kind": "quorum", "required": 3, "stages": ["w1", "w2", "w3"]})],
    ));
    let ok_ir = base_ir(
        "quorum-ok",
        loose_floor(),
        vec![],
        ok_stages,
        &["w1", "w2", "w3", "q"],
    );
    let ok_path = write_ir(&tmp, "quorum-ok.json", &ok_ir);
    let ok_out = run_pipeline(&ok_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(ok_out.code, 0, "stderr={}", ok_out.stderr);
    let ok_plan = parse_json_output(&ok_out);
    assert_eq!(ok_plan["overall"], "passed");
    let q_ok = stage_json(&ok_plan, "q");
    assert_eq!(q_ok["status"], "accepted");
    assert!(q_ok["reasons"].as_array().unwrap().iter().any(|r| {
        r["combinator"] == "quorum" && r["message"].as_str().unwrap_or("").contains("quorum 3/3")
    }));

    // w2 fails but quorum requires only 2/3: the inline quorum settles the
    // dissent — `q` is Accepted with an accepted quorum reason and the whole
    // pipeline is Accepted (exit 0), while w2's true `rejected` outcome is
    // preserved in its stage record and counts.
    let mut partial_stages = workers(Some("w2"));
    partial_stages.push(stage(
        "q",
        "judge",
        &["w1", "w2", "w3"],
        &[],
        "none",
        30,
        builtin_action("pass"),
        vec![json!({"kind": "quorum", "required": 2, "stages": ["w1", "w2", "w3"]})],
    ));
    let partial_ir = base_ir(
        "quorum-partial",
        loose_floor(),
        vec![],
        partial_stages,
        &["w1", "w2", "w3", "q"],
    );
    let partial_path = write_ir(&tmp, "quorum-partial.json", &partial_ir);
    let partial_out = run_pipeline(&partial_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(
        partial_out.code, 0,
        "settled 2/3 quorum must pass the pipeline; stderr={}",
        partial_out.stderr
    );
    let partial_plan = parse_json_output(&partial_out);
    assert_eq!(partial_plan["overall"], "passed");
    assert_eq!(stage_json(&partial_plan, "w2")["status"], "rejected");
    assert_eq!(partial_plan["counts"]["rejected"], 1);
    assert_eq!(
        partial_plan["floor_enforcement"],
        json!([]),
        "loose floor has no enforcement findings"
    );
    let q_partial = stage_json(&partial_plan, "q");
    assert_eq!(q_partial["status"], "accepted");
    assert!(q_partial["reasons"].as_array().unwrap().iter().any(|r| {
        r["combinator"] == "quorum"
            && r["verdict"] == "accepted"
            && r["message"].as_str().unwrap_or("").contains("quorum 2/3")
    }));

    // Quorum requires 3/3 while w2 fails: `q` is downgraded to rejected.
    let mut failed_quorum_stages = workers(Some("w2"));
    failed_quorum_stages.push(stage(
        "q",
        "judge",
        &["w1", "w2", "w3"],
        &[],
        "none",
        30,
        builtin_action("pass"),
        vec![json!({"kind": "quorum", "required": 3, "stages": ["w1", "w2", "w3"]})],
    ));
    let failed_quorum_ir = base_ir(
        "quorum-failed",
        loose_floor(),
        vec![],
        failed_quorum_stages,
        &["w1", "w2", "w3", "q"],
    );
    let failed_quorum_path = write_ir(&tmp, "quorum-failed.json", &failed_quorum_ir);
    let failed_quorum_out = run_pipeline(&failed_quorum_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(failed_quorum_out.code, 1);
    let failed_quorum_plan = parse_json_output(&failed_quorum_out);
    let q_failed = stage_json(&failed_quorum_plan, "q");
    assert_eq!(q_failed["status"], "rejected");
    assert!(
        q_failed["reason"]
            .as_str()
            .unwrap_or("")
            .contains("quorum 2/3")
    );
}

// ---------------------------------------------------------------------------
// Group 5: plugin registry E2E, hot reload, pins, confinement
// ---------------------------------------------------------------------------

const SH_PLUGIN_V1: &str = r#"#!/bin/sh
printf 'sh-plugin-v1 args:[%s] attempt:%s\n' "$*" "$SPAWN_GATE_ATTEMPT"
echo "METRIC sh_metric 1"
"#;

const SH_PLUGIN_V2: &str = r#"#!/bin/sh
echo 'sh-plugin-v2-swapped'
echo "METRIC sh_metric 3"
"#;

const SH_PLUGIN_V3: &str = r"#!/bin/sh
echo 'sh-plugin-v3-reloaded'
";

const PY_PLUGIN_V1: &str = r"#!/usr/bin/python3
import sys
print('py-plugin-v1 args:', sys.argv[1:])
print('METRIC py_metric 2')
";

#[test]
fn plugin_sh_and_python_e2e_hot_reload_and_sha_pins() {
    let tmp = TempDir::new("plugin-e2e");
    let plugins = tmp.mkdir("plugins");

    let sh_path = tmp.write_bytes("plugins/echo.sh", SH_PLUGIN_V1.as_bytes());
    set_executable(&sh_path);
    let py_path = tmp.write_bytes("plugins/pyplug.py", PY_PLUGIN_V1.as_bytes());
    set_executable(&py_path);

    let sha_sh_v1 = sha256_file(&sh_path).expect("sha sh v1");
    let sha_py_v1 = sha256_file(&py_path).expect("sha py v1");
    assert_eq!(sha_sh_v1.len(), 64);
    assert_eq!(sha_py_v1.len(), 64);

    let platform = write_loose_platform(&tmp);

    // Unpinned registry: real POSIX-sh and absolute-shebang Python plugins
    // executed by the binary through the direct confined executor.
    let ir = plugin_pipeline_ir(
        "plugin-hot",
        &[
            plugin_def("sh-plugin", "executable", "echo.sh", None),
            plugin_def("py-plugin", "executable", "pyplug.py", None),
        ],
        &[
            plugin_stage(
                "psh",
                "sh-plugin",
                &["hello", "world"],
                vec![guard("sh_metric", "le", 10.0)],
            ),
            plugin_stage(
                "ppy",
                "py-plugin",
                &["py-arg"],
                vec![guard("py_metric", "le", 10.0)],
            ),
        ],
        &["psh", "ppy"],
    );
    let ir_path = write_ir(&tmp, "plugin-hot.json", &ir);

    let out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &plugins),
        ],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    assert_eq!(plan["overall"], "passed");

    let psh = stage_json(&plan, "psh");
    assert_eq!(psh["status"], "accepted");
    assert!(
        text(psh, "stdout_preview").contains("sh-plugin-v1"),
        "preview={}",
        psh["stdout_preview"]
    );
    assert!(text(psh, "stdout_preview").contains("args:[hello world]"));
    assert!(text(psh, "stdout_preview").contains("attempt:1"));
    assert!((metric_value(&plan, "sh_metric") - 1.0).abs() < 1e-9);

    let ppy = stage_json(&plan, "ppy");
    assert_eq!(ppy["status"], "accepted");
    assert!(
        text(ppy, "stdout_preview").contains("py-plugin-v1"),
        "preview={}",
        ppy["stdout_preview"]
    );
    assert!(text(ppy, "stdout_preview").contains("py-arg"));
    assert!((metric_value(&plan, "py_metric") - 2.0).abs() < 1e-9);

    // Hot swap the shell plugin between CLI invocations: the fresh registry
    // per `pipeline-run` reflects the new contents immediately.
    fs::write(&sh_path, SH_PLUGIN_V2.as_bytes()).expect("swap v2");
    set_executable(&sh_path);
    let sha_sh_v2 = sha256_file(&sh_path).expect("sha sh v2");

    let swapped = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &plugins),
        ],
    );
    assert_eq!(swapped.code, 0, "stderr={}", swapped.stderr);
    let swapped_plan = parse_json_output(&swapped);
    let psh_v2 = stage_json(&swapped_plan, "psh");
    assert!(text(psh_v2, "stdout_preview").contains("sh-plugin-v2-swapped"));
    assert!(!text(psh_v2, "stdout_preview").contains("sh-plugin-v1"));
    assert!((metric_value(&swapped_plan, "sh_metric") - 3.0).abs() < 1e-9);

    // Library hot-reload API: snapshot fingerprint changes and the new SHA is
    // served; an unchanged reload reports false.
    let parsed =
        parse_pipeline_ir(&serde_json::to_string(&ir).expect("serialize ir")).expect("parse ir");
    let mut registry =
        PluginRegistry::load_from_dir(&plugins, &parsed.plugins).expect("load registry at v2");
    assert_eq!(
        registry.get("sh-plugin").and_then(|p| p.sha256.clone()),
        Some(sha_sh_v2.clone())
    );

    fs::write(&sh_path, SH_PLUGIN_V3.as_bytes()).expect("swap v3");
    set_executable(&sh_path);
    let sha_sh_v3 = sha256_file(&sh_path).expect("sha sh v3");
    assert!(registry.reload_if_changed().expect("reload v3"));
    assert_eq!(
        registry.get("sh-plugin").and_then(|p| p.sha256.clone()),
        Some(sha_sh_v3.clone())
    );
    assert!(!registry.reload_if_changed().expect("reload unchanged"));

    // A stale SHA pin against tampered contents is rejected at registry load
    // with exit 1 and no outcome JSON on stdout.
    let pinned_ir = plugin_pipeline_ir(
        "plugin-pinned",
        &[plugin_def(
            "sh-plugin",
            "executable",
            "echo.sh",
            Some(&sha_sh_v2),
        )],
        &[plugin_stage("psh", "sh-plugin", &[], vec![])],
        &["psh"],
    );
    let pinned_path = write_ir(&tmp, "plugin-pinned.json", &pinned_ir);
    let tampered = run_pipeline(
        &pinned_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &plugins),
        ],
    );
    assert_eq!(tampered.code, 1);
    assert!(
        tampered.stderr.contains("sha256 mismatch"),
        "stderr={}",
        tampered.stderr
    );
    assert!(tampered.stdout.is_empty());

    // A failed hot reload (pin no longer matches) wraps Reload and leaves the
    // previously loaded registry snapshot intact.
    let good_pin_ir = plugin_pipeline_ir(
        "plugin-good-pin",
        &[plugin_def(
            "sh-plugin",
            "executable",
            "echo.sh",
            Some(&sha_sh_v3),
        )],
        &[plugin_stage("psh", "sh-plugin", &[], vec![])],
        &["psh"],
    );
    let good_parsed =
        parse_pipeline_ir(&serde_json::to_string(&good_pin_ir).expect("serialize good ir"))
            .expect("parse good ir");
    let mut pinned_registry =
        PluginRegistry::load_from_dir(&plugins, &good_parsed.plugins).expect("load pinned v3");
    assert_eq!(
        pinned_registry
            .get("sh-plugin")
            .and_then(|p| p.sha256.clone()),
        Some(sha_sh_v3.clone())
    );
    fs::write(&sh_path, b"#!/bin/sh\necho tampered-after-pin\n").expect("tamper v4");
    set_executable(&sh_path);
    let reload_error = pinned_registry
        .reload_if_changed()
        .expect_err("tampered reload must fail");
    assert!(matches!(
        reload_error,
        spawn_gate::framework::PluginError::Reload { .. }
    ));
    assert_eq!(
        pinned_registry
            .get("sh-plugin")
            .and_then(|p| p.sha256.clone()),
        Some(sha_sh_v3.clone())
    );
}

#[test]
fn plugin_confinement_symlink_traversal_and_exec_bit() {
    let tmp = TempDir::new("plugin-confinement");
    let platform = write_loose_platform(&tmp);

    // Symlink escaping the plugin directory -> Escape (CLI rc1 + library).
    let escape_dir = tmp.mkdir("escape-dir");
    let link_path = escape_dir.join("evil.sh");
    std::os::unix::fs::symlink("/etc/hostname", &link_path).expect("create symlink");
    let symlink_pipeline = plugin_pipeline_ir(
        "escape",
        &[plugin_def("evil", "executable", "evil.sh", None)],
        &[plugin_stage("s", "evil", &[], vec![])],
        &["s"],
    );
    let escape_path = write_ir(&tmp, "escape.json", &symlink_pipeline);
    let escape_out = run_pipeline(
        &escape_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &escape_dir),
        ],
    );
    assert_eq!(escape_out.code, 1);
    assert!(
        escape_out.stderr.contains("escapes plugin directory"),
        "stderr={}",
        escape_out.stderr
    );
    let escape_parsed =
        parse_pipeline_ir(&serde_json::to_string(&symlink_pipeline).expect("serialize escape ir"))
            .expect("parse escape ir");
    let escape_error = PluginRegistry::load_from_dir(&escape_dir, &escape_parsed.plugins)
        .expect_err("symlink escape must be rejected");
    assert!(matches!(
        escape_error,
        spawn_gate::framework::PluginError::Escape { .. }
    ));

    // A literal `..` entrypoint is rejected by IR validation (rc2) before the
    // registry is ever consulted.
    let traversal_ir = plugin_pipeline_ir(
        "traversal-plugin",
        &[plugin_def("t", "executable", "../outside.sh", None)],
        &[plugin_stage("s", "t", &[], vec![])],
        &["s"],
    );
    let traversal_path = write_ir(&tmp, "traversal-plugin.json", &traversal_ir);
    let traversal_out = run_pipeline(
        &traversal_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &escape_dir),
        ],
    );
    assert_eq!(traversal_out.code, 2);
    assert!(
        traversal_out.stderr.contains("unsafe path"),
        "stderr={}",
        traversal_out.stderr
    );

    // Regular file without any execute bit -> NotExecutable rc1.
    let noexec_dir = tmp.mkdir("noexec-dir");
    let noexec_path = noexec_dir.join("noexec.sh");
    fs::write(&noexec_path, b"#!/bin/sh\necho hi\n").expect("write noexec");
    fs::set_permissions(&noexec_path, fs::Permissions::from_mode(0o644)).expect("chmod 644");
    let noexec_pipeline = plugin_pipeline_ir(
        "noexec",
        &[plugin_def("ne", "executable", "noexec.sh", None)],
        &[plugin_stage("s", "ne", &[], vec![])],
        &["s"],
    );
    let noexec_path_doc = write_ir(&tmp, "noexec.json", &noexec_pipeline);
    let noexec_out = run_pipeline(
        &noexec_path_doc,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &noexec_dir),
        ],
    );
    assert_eq!(noexec_out.code, 1);
    assert!(
        noexec_out.stderr.contains("not executable"),
        "stderr={}",
        noexec_out.stderr
    );

    // Missing plugin directory -> DirectoryUnreadable maps to exit 2.
    let missing_dir = tmp.path().join("does-not-exist");
    let missing_out = run_pipeline(
        &escape_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &missing_dir),
        ],
    );
    assert_eq!(missing_out.code, 2);
    assert!(
        missing_out.stderr.contains("not readable"),
        "stderr={}",
        missing_out.stderr
    );
}

#[test]
fn http_judge_ssrf_validation_and_local_cannot_judge() {
    // Valid endpoints pass the scheme/SSRF validator; loopback/metadata/
    // non-HTTP schemes are rejected.
    assert!(validate_http_judge_endpoint("j", "https://judge.example.com/hook").is_ok());
    assert!(validate_http_judge_endpoint("j", "http://10.0.0.5:9000/j").is_ok());
    for bad in [
        "http://127.0.0.1:9/j",
        "http://localhost:9/j",
        "http://[::1]/j",
        "http://169.254.169.254/latest/meta-data",
        "ftp://example.com/",
        "not-a-url",
    ] {
        assert!(
            validate_http_judge_endpoint("j", bad).is_err(),
            "expected SSRF rejection for {bad}"
        );
    }

    let tmp = TempDir::new("http-judge");
    let platform = write_loose_platform(&tmp);
    let plugin_dir = tmp.mkdir("plugins");

    // A valid public HTTPS judge declaration loads (no filesystem entrypoint)
    // but the local runtime does not perform HTTP judging: the stage is
    // CannotJudge and the pipeline exits 6.
    let ok_ir = plugin_pipeline_ir(
        "http-ok",
        &[json!({
            "name": "judge",
            "kind": "http_judge",
            "entrypoint": "https://judge.example.com/v1",
            "capabilities": ["judge"],
            "sha256": null,
        })],
        &[plugin_stage("j", "judge", &[], vec![])],
        &["j"],
    );
    let ok_path = write_ir(&tmp, "http-ok.json", &ok_ir);
    let ok_out = run_pipeline(
        &ok_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &plugin_dir),
        ],
    );
    assert_eq!(ok_out.code, 6, "stderr={}", ok_out.stderr);
    let ok_plan = parse_json_output(&ok_out);
    assert_eq!(ok_plan["overall"], "cannot_judge");
    let judge = stage_json(&ok_plan, "j");
    assert_eq!(judge["status"], "cannot_judge");
    assert!(
        judge["reason"]
            .as_str()
            .unwrap_or("")
            .contains("http_judge"),
        "reason={}",
        judge["reason"]
    );

    // An SSRF endpoint is rejected at the shared IR validation boundary
    // (rc2) for pipeline-run before the registry is consulted; the registry
    // layer keeps the same validator as defense in depth (covered by unit
    // tests and the r3 SSRF CLI test).
    let bad_ir = plugin_pipeline_ir(
        "http-bad",
        &[json!({
            "name": "judge",
            "kind": "http_judge",
            "entrypoint": "http://localhost:9000",
            "capabilities": [],
            "sha256": null,
        })],
        &[plugin_stage("j", "judge", &[], vec![])],
        &["j"],
    );
    let bad_path = write_ir(&tmp, "http-bad.json", &bad_ir);
    let bad_out = run_pipeline(
        &bad_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &plugin_dir),
        ],
    );
    assert_eq!(bad_out.code, 2, "stderr={}", bad_out.stderr);
    assert!(
        bad_out
            .stderr
            .contains("invalid field `plugins.judge.entrypoint`")
            && bad_out.stderr.contains("localhost"),
        "stderr={}",
        bad_out.stderr
    );
}

// ---------------------------------------------------------------------------
// Verdict output contract and the static_audit builtin
// ---------------------------------------------------------------------------

#[test]
fn verdict_out_bytes_match_stdout_and_write_failure_exits_3() {
    let tmp = TempDir::new("verdict-out");
    let platform = write_loose_platform(&tmp);
    let ir = base_ir(
        "verdict-pipe",
        loose_floor(),
        vec![],
        vec![stage(
            "ok",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        )],
        &["ok"],
    );
    let ir_path = write_ir(&tmp, "verdict.json", &ir);
    let verdict_path = tmp.path().join("verdict-file.json");

    let out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--verdict-out", &verdict_path),
        ],
    );
    assert_eq!(out.code, 0, "stderr={}", out.stderr);
    let verdict_bytes = fs::read(&verdict_path).expect("verdict file written");
    // write_verdict_atomic writes the same pretty JSON plus one trailing
    // newline that println! also emits, so the bytes are identical to stdout.
    assert_eq!(verdict_bytes, out.stdout.as_bytes());
    let verdict: Value = serde_json::from_slice(&verdict_bytes).expect("verdict JSON");
    assert_eq!(verdict["kind"], "spawn_gate_pipeline_run");
    assert_eq!(verdict["overall"], "passed");

    // Destination whose parent is a regular file -> atomic write fails -> 3.
    let blocker = tmp.write_str("blocker-file", "i am a regular file\n");
    let bad_verdict = blocker.join("verdict.json");
    let bad_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--verdict-out", &bad_verdict),
        ],
    );
    assert_eq!(bad_out.code, 3);
    assert!(
        bad_out.stderr.contains("failed to write verdict-out"),
        "stderr={}",
        bad_out.stderr
    );
}

#[test]
fn static_audit_builtin_enforces_effective_protected_paths() {
    let tmp = TempDir::new("static-audit");
    let platform = write_loose_platform(&tmp);
    let floor = floor_json("none", false, false, 3600, &["scripts/rsi/gate.sh"]);
    let ir = base_ir(
        "audit-pipe",
        floor,
        vec![],
        vec![stage(
            "audit",
            "static_audit",
            &[],
            &[],
            "none",
            30,
            builtin_action("static_audit"),
            vec![],
        )],
        &["audit"],
    );
    let ir_path = write_ir(&tmp, "audit.json", &ir);

    let protected_changed = tmp.write_bytes("changed-protected.nul", b"scripts/rsi/gate.sh\0");
    let violation_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &protected_changed),
        ],
    );
    assert_eq!(violation_out.code, 1, "stderr={}", violation_out.stderr);
    let violation_plan = parse_json_output(&violation_out);
    let audit = stage_json(&violation_plan, "audit");
    assert_eq!(audit["status"], "rejected");
    assert!(text(audit, "stdout_preview").contains("static_audit"));
    assert!(text(audit, "stdout_preview").contains("scripts/rsi/gate.sh"));

    let clean_changed = tmp.write_bytes("changed-clean.nul", b"src/main.rs\0");
    let clean_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &clean_changed),
        ],
    );
    assert_eq!(clean_out.code, 0, "stderr={}", clean_out.stderr);
    let clean_plan = parse_json_output(&clean_out);
    let clean_audit = stage_json(&clean_plan, "audit");
    assert_eq!(clean_audit["status"], "accepted");
    assert!(text(clean_audit, "stdout_preview").contains("clear of the effective trust floor"));
}

// ---------------------------------------------------------------------------
// Optional real-bwrap strict sandbox probe (self-skips on the known host
// FHS-audit block; mirrors tests/run_spec_cli.rs preflight convention)
// ---------------------------------------------------------------------------

fn find_bwrap() -> Option<PathBuf> {
    for candidate in [
        "/home/tiger/.local/bin/bwrap",
        "/usr/local/bin/bwrap",
        "/usr/bin/bwrap",
        "/bin/bwrap",
    ] {
        let path = Path::new(candidate);
        if path.is_file() {
            return Some(path.to_path_buf());
        }
    }
    None
}

fn is_unreadable_fhs_audit_block(detail: &str) -> bool {
    detail.contains("while auditing a mounted tree for Unix sockets")
        && detail.contains("permission denied")
}

/// Preflight the exact bwrap plan the CLI executor builds. `None` means real
/// sandbox execution is possible; `Some(reason)` is the known host pollution
/// block (test self-skips). Any other planning error is a real regression.
fn live_sandbox_block_reason() -> Option<String> {
    let bwrap = find_bwrap()?;
    let tmp = TempDir::new("bwrap-preflight");
    let tree = tmp.mkdir("tree");
    let home = tmp.mkdir("home");
    let profile = SandboxProfile::gate_scenario(
        &tree,
        &home,
        &[],
        None,
        None,
        vec!["sh".to_string(), "probe.sh".to_string()],
    )
    .expect("preflight profile validates");
    let backend = BwrapBackend {
        bwrap_program: bwrap,
        systemd_scope: false,
        ..BwrapBackend::default()
    };
    match backend.plan(&profile) {
        Ok(_) => None,
        Err(SandboxError::BackendValidation(detail)) if is_unreadable_fhs_audit_block(&detail) => {
            Some(detail)
        }
        Err(other) => panic!("unexpected preflight bwrap plan error: {other}"),
    }
}

#[test]
fn strict_sandbox_stage_runs_under_bwrap_or_self_skips() {
    if let Some(block) = live_sandbox_block_reason() {
        eprintln!("DYNAMIC_FRAMEWORK_LIVE_SKIP: bwrap plan blocked on this host: {block}");
        return;
    }

    let tmp = TempDir::new("bwrap-live");
    // The IR floor matches the built-in secure platform default (strict +
    // audits on + 3600s), so no --trust-floor override is needed. The v1
    // floor contract requires an unconditional kernel static_audit anchor
    // and a verification stage; an explicitly empty changed file supplies
    // the change set (zero paths) so the audit fails closed only when no
    // changed flag is present.
    let floor = floor_json("strict", true, true, 3600, &[]);
    let empty_changed = tmp.write_bytes("changed-empty.nul", b"");
    let ir = base_ir(
        "bwrap-live",
        floor,
        vec![],
        vec![
            stage(
                "kernel-audit",
                "static_audit",
                &[],
                &[],
                "strict",
                60,
                builtin_action("static_audit"),
                vec![],
            ),
            stage(
                "strict-one",
                "scenario",
                &["kernel-audit"],
                &[],
                "strict",
                60,
                command_action(&["sh", "-c", "echo BWRAP_DYNAMIC_OK; uname -s"]),
                vec![],
            ),
        ],
        &["kernel-audit", "strict-one"],
    );
    let ir_path = write_ir(&tmp, "bwrap.json", &ir);

    let out = run_pipeline(
        &ir_path,
        &[
            flag("--workspace", tmp.path()),
            flag("--changed-nul", &empty_changed),
        ],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let audit_record = stage_json(&plan, "kernel-audit");
    assert_eq!(audit_record["status"], "accepted");
    let stage_record = stage_json(&plan, "strict-one");
    assert_eq!(stage_record["status"], "accepted");
    assert!(
        text(stage_record, "stdout_preview").contains("BWRAP_DYNAMIC_OK"),
        "preview={}",
        stage_record["stdout_preview"]
    );
}

// ===========================================================================
// Round 2 (R2): Codex High P1 / Seed QA P1-P2 regression coverage
// ===========================================================================

/// Strict floor JSON with the audit + empty-test anchors turned on.
fn strict_anchor_floor(paths: &[&str]) -> Value {
    floor_json("none", true, true, 3600, paths)
}

#[test]
fn r2_cli_strict_dto_and_bounds_rejections() {
    let tmp = TempDir::new("r2-strict-dto");
    let platform = write_loose_platform(&tmp);

    // version != 1 -> parse error rc2.
    let mut bad_version = base_ir("r2-ver", loose_floor(), vec![], vec![], &[]);
    bad_version["version"] = json!(2);
    // Give it a stage so the version check (which runs before empty-stages)
    // is the first semantic failure.
    bad_version["stages"] = json!([stage(
        "s",
        "build",
        &[],
        &[],
        "none",
        5,
        builtin_action("pass"),
        vec![]
    )]);
    bad_version["topo_order"] = json!(["s"]);
    let p = write_ir(&tmp, "version2.json", &bad_version);
    let out = plan_pipeline(&p, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 2);
    assert!(
        out.stderr.contains("version must be 1"),
        "stderr={}",
        out.stderr
    );

    // Cross-variant field swallowing: builtin with argv -> rc2.
    let cross = base_ir(
        "r2-cross",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            5,
            json!({"kind": "builtin", "name": "ok", "argv": ["sh"]}),
            vec![],
        )],
        &["s"],
    );
    let p = write_ir(&tmp, "cross.json", &cross);
    let out = plan_pipeline(&p, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 2);
    assert!(
        out.stderr.contains("invalid builtin action"),
        "stderr={}",
        out.stderr
    );

    // red_before_green carrying k -> rc2 (strict per-variant DTO).
    let rbg_extra = base_ir(
        "r2-rbg-extra",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            5,
            builtin_action("pass"),
            vec![json!({"kind": "red_before_green", "k": 1})],
        )],
        &["s"],
    );
    let p = write_ir(&tmp, "rbg-extra.json", &rbg_extra);
    let out = plan_pipeline(&p, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 2);
    assert!(
        out.stderr.contains("invalid red_before_green policy"),
        "stderr={}",
        out.stderr
    );

    // plugin action without args -> rc2 (args required, present).
    let no_args = base_ir(
        "r2-no-args",
        loose_floor(),
        vec![plugin_def("p", "executable", "p.sh", None)],
        vec![stage(
            "s",
            "benchmark",
            &[],
            &[],
            "none",
            5,
            json!({"kind": "plugin", "plugin": "p"}),
            vec![],
        )],
        &["s"],
    );
    let p = write_ir(&tmp, "no-args.json", &no_args);
    let out = plan_pipeline(&p, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 2);
    assert!(
        out.stderr.contains("invalid plugin action"),
        "stderr={}",
        out.stderr
    );

    // Multi-driver chain (the R1 cross-crate mismatch shape) -> rc2.
    let multi_driver = base_ir(
        "r2-multi-driver",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "scenario",
            &[],
            &[],
            "none",
            5,
            command_action(&["sh", "-c", "true"]),
            vec![
                json!({"kind": "pass_k_of_n", "k": 3, "n": 3}),
                json!({"kind": "retry_on_flake", "max_retries": 1}),
            ],
        )],
        &["s"],
    );
    let p = write_ir(&tmp, "multi-driver.json", &multi_driver);
    let out = plan_pipeline(&p, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 2);
    assert!(
        out.stderr.contains("at most one attempt-driving"),
        "stderr={}",
        out.stderr
    );

    // `!` negation in project protected_paths -> rc2 at IR validation.
    let neg = base_ir(
        "r2-neg",
        floor_json("none", false, false, 3600, &["!scripts/rsi/"]),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            5,
            builtin_action("pass"),
            vec![],
        )],
        &["s"],
    );
    let p = write_ir(&tmp, "neg.json", &neg);
    let out = plan_pipeline(&p, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 2);
    assert!(
        out.stderr.contains("`!`-prefixed negation"),
        "stderr={}",
        out.stderr
    );

    // Quorum topology: member not a dependency -> rc2.
    let q_bad_topo = base_ir(
        "r2-q-topo",
        loose_floor(),
        vec![],
        vec![
            stage(
                "w",
                "build",
                &[],
                &[],
                "none",
                5,
                builtin_action("pass"),
                vec![],
            ),
            stage(
                "q",
                "judge",
                &[],
                &[],
                "none",
                5,
                builtin_action("pass"),
                vec![json!({"kind": "quorum", "required": 1, "stages": ["w"]})],
            ),
        ],
        &["w", "q"],
    );
    let p = write_ir(&tmp, "q-topo.json", &q_bad_topo);
    let out = plan_pipeline(&p, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 2);
    assert!(
        out.stderr.contains("not a direct or transitive depends_on"),
        "stderr={}",
        out.stderr
    );
}

#[test]
fn r2_floor_contract_missing_anchors_exit_1_in_plan_and_run() {
    let tmp = TempDir::new("r2-floor-anchors");
    // Strict effective floor supplied by the operator platform; the project
    // floor is also strict but the IR has only a build stage.
    let platform = write_json_file(&tmp, "strict-platform.json", &strict_anchor_floor(&[]));
    let ir = base_ir(
        "missing-anchors",
        strict_anchor_floor(&[]),
        vec![],
        vec![stage(
            "build-only",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        )],
        &["build-only"],
    );
    let ir_path = write_ir(&tmp, "missing.json", &ir);

    let plan_out = plan_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(plan_out.code, 1, "stderr={}", plan_out.stderr);
    assert!(
        plan_out.stderr.contains("[required_static_audit_missing]"),
        "stderr={}",
        plan_out.stderr
    );

    let run_out = run_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(run_out.code, 1, "stderr={}", run_out.stderr);
    assert!(
        run_out.stderr.contains("[required_static_audit_missing]"),
        "stderr={}",
        run_out.stderr
    );

    // A floor requiring empty-test prohibition but with no verification kind
    // reports the verification variant (audit anchor present).
    let audit_only_floor = floor_json("none", true, true, 3600, &[]);
    let ir2 = base_ir(
        "missing-verify",
        audit_only_floor.clone(),
        vec![],
        vec![stage(
            "kernel-audit",
            "static_audit",
            &[],
            &[],
            "none",
            30,
            builtin_action("static_audit"),
            vec![],
        )],
        &["kernel-audit"],
    );
    let ir2_path = write_ir(&tmp, "missing-verify.json", &ir2);
    let out2 = plan_pipeline(&ir2_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(out2.code, 1);
    assert!(
        out2.stderr.contains("[required_verification_missing]"),
        "stderr={}",
        out2.stderr
    );
}

#[test]
fn r2_static_audit_requires_explicit_changed_input() {
    let tmp = TempDir::new("r2-audit-changed");
    let platform = write_json_file(&tmp, "strict-platform.json", &strict_anchor_floor(&[]));
    let ir = base_ir(
        "audit-changed",
        strict_anchor_floor(&[]),
        vec![],
        vec![
            stage(
                "kernel-audit",
                "static_audit",
                &[],
                &[],
                "none",
                30,
                builtin_action("static_audit"),
                vec![],
            ),
            stage(
                "verify-tests",
                "scenario",
                &["kernel-audit"],
                &[],
                "none",
                30,
                command_action(&["sh", "-c", "echo R2_VERIFY_RAN; exit 0"]),
                vec![],
            ),
        ],
        &["kernel-audit", "verify-tests"],
    );
    let ir_path = write_ir(&tmp, "audit-changed.json", &ir);

    // R3 P1-1: the SHARED pre-flight boundary rejects the missing change
    // input UP FRONT in BOTH pipeline-plan and pipeline-run with exit 6
    // (CannotJudge), before any stage executes and before any JSON outcome
    // is printed.
    for (label, out) in [
        (
            "plan",
            plan_pipeline(&ir_path, &[flag("--trust-floor", &platform)]),
        ),
        (
            "run",
            run_pipeline(&ir_path, &[flag("--trust-floor", &platform)]),
        ),
    ] {
        assert_eq!(out.code, 6, "{label}: stderr={}", out.stderr);
        assert!(
            out.stderr.contains("change list") || out.stderr.contains("--changed"),
            "{label} stderr={}",
            out.stderr
        );
        assert!(
            out.stdout.is_empty(),
            "{label} must not emit a JSON plan/outcome on pre-flight rejection"
        );
    }

    // An explicitly supplied EMPTY changed file is allowed (zero paths).
    let empty = tmp.write_bytes("changed-empty.nul", b"");
    let with_empty = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &empty),
        ],
    );
    assert_eq!(
        with_empty.code, 0,
        "stderr={}\nstdout={}",
        with_empty.stderr, with_empty.stdout
    );
    let ok_plan = parse_json_output(&with_empty);
    assert_eq!(ok_plan["overall"], "passed");
    assert_eq!(stage_json(&ok_plan, "kernel-audit")["status"], "accepted");
    assert_eq!(stage_json(&ok_plan, "verify-tests")["status"], "accepted");
    assert_eq!(ok_plan["floor_enforcement"], json!([]));

    // Plan with the explicit empty file passes the same boundary.
    let plan_empty = plan_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &empty),
        ],
    );
    assert_eq!(plan_empty.code, 0, "stderr={}", plan_empty.stderr);
    let plan_json = parse_json_output(&plan_empty);
    assert_eq!(plan_json["kind"], "spawn_gate_pipeline_plan");
}

#[test]
fn r2_empty_tests_forbidden_after_execution() {
    let tmp = TempDir::new("r2-empty-tests");
    let platform = write_json_file(&tmp, "strict-platform.json", &strict_anchor_floor(&[]));

    // The verification stage exists structurally but its when_changed glob
    // never matches the supplied change set, so it is SkippedUnchanged and
    // zero verification stages execute -> Rejected `empty_tests_forbidden`.
    let mut stages = vec![stage(
        "kernel-audit",
        "static_audit",
        &[],
        &[],
        "none",
        30,
        builtin_action("static_audit"),
        vec![],
    )];
    stages.push(stage(
        "verify-tests",
        "scenario",
        &["kernel-audit"],
        &["never-matches/**"],
        "none",
        30,
        command_action(&["sh", "-c", "echo SHOULD_NOT_RUN"]),
        vec![],
    ));
    let ir = base_ir(
        "empty-tests-runtime",
        strict_anchor_floor(&[]),
        vec![],
        stages,
        &["kernel-audit", "verify-tests"],
    );
    let ir_path = write_ir(&tmp, "empty-tests.json", &ir);
    let changed = tmp.write_bytes("changed.nul", b"docs/readme.md\0");

    // Plan only enforces the structural anchor (the verify stage exists), so
    // plan succeeds and reports would_run=false for the verify stage.
    let plan_out = plan_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &changed),
        ],
    );
    assert_eq!(plan_out.code, 0, "stderr={}", plan_out.stderr);
    let plan_json = parse_json_output(&plan_out);
    assert_eq!(stage_json(&plan_json, "verify-tests")["would_run"], false);

    // Run: the audit executes/accepts but the verification stage skips.
    let run_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &changed),
        ],
    );
    assert_eq!(run_out.code, 1, "stderr={}", run_out.stderr);
    let run_plan = parse_json_output(&run_out);
    assert_eq!(run_plan["overall"], "rejected");
    assert_eq!(
        stage_json(&run_plan, "verify-tests")["status"],
        "skipped_unchanged"
    );
    let enforcement = run_plan["floor_enforcement"].as_array().expect("array");
    assert!(
        enforcement
            .iter()
            .any(|f| f.as_str().unwrap_or("").contains("empty_tests_forbidden")),
        "floor_enforcement={enforcement:?}"
    );
    assert!(
        run_out.stderr.contains("empty_tests_forbidden"),
        "stderr={}",
        run_out.stderr
    );
}

#[test]
fn r2_protected_matcher_component_boundaries_and_traversal() {
    let tmp = TempDir::new("r2-protected-match");
    let platform = write_loose_platform(&tmp);

    // Rule `crates/spawn-gate` (no trailing slash) uses component-boundary
    // prefix semantics: the real crate tree is protected, a sibling
    // `crates/spawn-gate-evil` is not.
    let floor = floor_json("none", false, false, 3600, &["crates/spawn-gate"]);
    let ir = base_ir(
        "protected-boundary",
        floor,
        vec![],
        vec![stage(
            "audit",
            "static_audit",
            &[],
            &[],
            "none",
            30,
            builtin_action("static_audit"),
            vec![],
        )],
        &["audit"],
    );
    let ir_path = write_ir(&tmp, "boundary.json", &ir);

    let hit = tmp.write_bytes("hit.nul", b"crates/spawn-gate/src/lib.rs\0");
    let hit_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &hit),
        ],
    );
    assert_eq!(hit_out.code, 1, "stderr={}", hit_out.stderr);
    let hit_plan = parse_json_output(&hit_out);
    assert_eq!(stage_json(&hit_plan, "audit")["status"], "rejected");
    assert!(
        text(stage_json(&hit_plan, "audit"), "stdout_preview")
            .contains("crates/spawn-gate/src/lib.rs")
    );

    let sibling = tmp.write_bytes("sibling.nul", b"crates/spawn-gate-evil/src/lib.rs\0");
    let sibling_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &sibling),
        ],
    );
    assert_eq!(sibling_out.code, 0, "stderr={}", sibling_out.stderr);

    // Segment-glob rule `crates/**/Cargo.toml` matches nested manifests.
    let glob_floor = floor_json("none", false, false, 3600, &["crates/**/Cargo.toml"]);
    let glob_ir = base_ir(
        "protected-glob",
        glob_floor,
        vec![],
        vec![stage(
            "audit",
            "static_audit",
            &[],
            &[],
            "none",
            30,
            builtin_action("static_audit"),
            vec![],
        )],
        &["audit"],
    );
    let glob_path = write_ir(&tmp, "glob.json", &glob_ir);
    let glob_hit = tmp.write_bytes("glob-hit.nul", b"crates/spawn-gate/Cargo.toml\0");
    let glob_out = run_pipeline(
        &glob_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &glob_hit),
        ],
    );
    assert_eq!(glob_out.code, 1, "stderr={}", glob_out.stderr);

    // Traversal candidate reaches the direct matcher and fails closed as a
    // stage rejection (exit 1), not a host fault.
    let trav = tmp.write_bytes("trav.nul", b"../etc/passwd\0");
    let trav_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &trav),
        ],
    );
    assert_eq!(trav_out.code, 1, "stderr={}", trav_out.stderr);
    let trav_plan = parse_json_output(&trav_out);
    let audit = stage_json(&trav_plan, "audit");
    assert_eq!(audit["status"], "rejected");
    assert!(
        text(audit, "stdout_preview").contains("unsafe changed path"),
        "preview={}",
        audit["stdout_preview"]
    );

    // A CR byte inside a NUL record is rejected by the strict loader (rc2).
    let cr = tmp.write_bytes("cr.nul", b"src/a\r.rs\0");
    let cr_out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--changed-nul", &cr)],
    );
    assert_eq!(cr_out.code, 2);
    assert!(
        cr_out.stderr.contains("forbidden ASCII control byte"),
        "stderr={}",
        cr_out.stderr
    );
}

#[test]
fn r2_plugin_executes_from_immutable_snapshot_and_gate_spec_runs() {
    let tmp = TempDir::new("r2-snapshot-e2e");
    let plugins = tmp.mkdir("plugins");
    let platform = write_loose_platform(&tmp);

    // Executable plugin prints its own argv[0]: it must be the sealed
    // snapshot path under the registry's private snapshot root.
    let self_path = tmp.write_bytes("plugins/self.sh", b"#!/bin/sh\necho \"SELF_ARGV0=$0\"\n");
    set_executable(&self_path);

    // GateSpec plugin (no execute bit required; interpreted by `sh`) with a
    // `.gate` entrypoint, sealed mode 0400 and executed via `sh <snapshot>`.
    let gate_path = tmp.write_bytes(
        "plugins/queue.gate",
        b"#!/bin/sh\necho GATE_SPEC_SNAPSHOT_RAN args:$*\n",
    );
    fs::set_permissions(&gate_path, fs::Permissions::from_mode(0o644)).unwrap();

    let ir = plugin_pipeline_ir(
        "r2-snap",
        &[
            plugin_def("self", "executable", "self.sh", None),
            plugin_def("qgate", "gate_spec", "queue.gate", None),
        ],
        &[
            plugin_stage("pself", "self", &["x"], vec![]),
            plugin_stage("pqgate", "qgate", &["--queue", "core"], vec![]),
        ],
        &["pself", "pqgate"],
    );
    let ir_path = write_ir(&tmp, "snap.json", &ir);
    let out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &plugins),
        ],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let self_stage = stage_json(&plan, "pself");
    let preview = text(self_stage, "stdout_preview");
    // R3 P1-10: a `#!/bin/sh` executable plugin runs from the sealed
    // snapshot bytes via the dot-trampoline, but its exact `$0` is the
    // LOGICAL source path (`<plugin-dir>/self.sh`), so `$(dirname "$0")`
    // resolves sibling files in --plugin-dir.
    let logical_self = fs::canonicalize(&self_path).expect("canonical self path");
    assert!(
        preview.contains("SELF_ARGV0=") && preview.contains(&logical_self.display().to_string()),
        "expected `$0` to be the logical plugin path {}, preview={preview}",
        logical_self.display()
    );
    // `$0` must NOT be the private sealed snapshot path.
    assert!(
        !preview.contains("spawn-w4-plugin-snap"),
        "`$0` must be the logical path, not the snapshot: preview={preview}"
    );
    assert_eq!(self_stage["status"], "accepted");

    let gate_stage = stage_json(&plan, "pqgate");
    assert_eq!(gate_stage["status"], "accepted");
    let gate_preview = text(gate_stage, "stdout_preview");
    assert!(
        gate_preview.contains("GATE_SPEC_SNAPSHOT_RAN"),
        "preview={gate_preview}"
    );
    assert!(gate_preview.contains("--queue core") || gate_preview.contains("args:--queue core"));
}

#[test]
fn r2_ssrf_obfuscated_endpoints_rejected_at_cli() {
    let tmp = TempDir::new("r2-ssrf-cli");
    let platform = write_loose_platform(&tmp);
    let plugin_dir = tmp.mkdir("plugins");
    // R3 P1-6: every one of these is rejected by the SHARED IR validator
    // (parse time), so BOTH pipeline-plan and pipeline-run fail with rc2 and
    // the structured `invalid field plugins.judge.entrypoint` diagnostic.
    let bad_endpoints = [
        "http://2130706433/j",
        "http://3221225994/j",
        "http://0177.0.0.1/j",
        "http://0300.0.0.10/j",
        "http://0x7f000001/j",
        "http://0xc000020a/j",
        "http://127.1/j",
        "http://192.0.522/j",
        "http://[::ffff:127.0.0.1]/j",
        "http://[::ffff:7f00:1]/j",
        "http://[::ffff:192.0.2.10]/j",
        "http://[::127.0.0.1]/j",
        "http://[::192.0.2.10]/j",
        "http://[fe80::1]/j",
        "http://[fc00::1]/j",
        "http://[::1]foo/j",
        "http://[::1]:8080extra/j",
        "http://-bad.example/j",
        "http://bad-.example/j",
        "http://exa_mple.com/j",
        "http://user:pw@127.0.0.1/j",
    ];
    for (idx, endpoint) in bad_endpoints.iter().enumerate() {
        let ir = plugin_pipeline_ir(
            &format!("ssrf-bad-{idx}"),
            &[json!({
                "name": "judge",
                "kind": "http_judge",
                "entrypoint": endpoint,
                "capabilities": [],
                "sha256": null,
            })],
            &[plugin_stage("j", "judge", &[], vec![])],
            &["j"],
        );
        let ir_path = write_ir(&tmp, &format!("ssrf-{idx}.json"), &ir);
        let plan_out = plan_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
        assert_eq!(
            plan_out.code, 2,
            "plan must reject {endpoint} at IR validation: stderr={}",
            plan_out.stderr
        );
        assert!(
            plan_out
                .stderr
                .contains("invalid field `plugins.judge.entrypoint`"),
            "endpoint {endpoint}: stderr={}",
            plan_out.stderr
        );
        // pipeline-run shares the same parse boundary (no registry load).
        let run_out = run_pipeline(
            &ir_path,
            &[
                flag("--trust-floor", &platform),
                flag("--plugin-dir", &plugin_dir),
            ],
        );
        assert_eq!(
            run_out.code, 2,
            "run must reject {endpoint} at IR validation: stderr={}",
            run_out.stderr
        );
    }

    // An http_judge carrying a sha256 pin is rejected at IR validation too.
    let pinned_ir = plugin_pipeline_ir(
        "ssrf-pinned",
        &[json!({
            "name": "judge",
            "kind": "http_judge",
            "entrypoint": "https://judge.example.com/v1",
            "capabilities": [],
            "sha256": "9b216e59aafb7bc9e58ccd8fd345c13120c431ae76ac97028759d3f7fb9f4e3d",
        })],
        &[plugin_stage("j", "judge", &[], vec![])],
        &["j"],
    );
    let pinned_path = write_ir(&tmp, "ssrf-pinned.json", &pinned_ir);
    let pinned_out = plan_pipeline(&pinned_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(pinned_out.code, 2, "stderr={}", pinned_out.stderr);
    assert!(
        pinned_out
            .stderr
            .contains("cannot carry a local sha256 pin"),
        "stderr={}",
        pinned_out.stderr
    );

    // A public DNS judge and a private LAN IPv4 literal still pass IR and
    // registry loading; the local runtime records the http_judge
    // CannotJudge placeholder (exit 6).
    let ok_ir = plugin_pipeline_ir(
        "ssrf-ok",
        &[json!({
            "name": "judge",
            "kind": "http_judge",
            "entrypoint": "http://10.20.30.40:8080/judge",
            "capabilities": [],
            "sha256": null,
        })],
        &[plugin_stage("j", "judge", &[], vec![])],
        &["j"],
    );
    let ok_path = write_ir(&tmp, "ssrf-ok.json", &ok_ir);
    let ok_plan = plan_pipeline(&ok_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(
        ok_plan.code, 0,
        "valid LAN endpoint must plan: {}",
        ok_plan.stderr
    );
    let ok_out = run_pipeline(
        &ok_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &plugin_dir),
        ],
    );
    assert_eq!(
        ok_out.code, 6,
        "private LAN endpoint should load: {}",
        ok_out.stderr
    );
}

#[test]
fn r2_timeout_kills_process_group_and_bounds_wall() {
    let tmp = TempDir::new("r2-timeout-pg");
    let platform = write_loose_platform(&tmp);
    // The script backgrounds a `sleep 5` grandchild that inherits the pipe
    // and the process group; timeout_s=1 must kill the whole group and the
    // capture must return well under the 2.5s bound.
    let ir = base_ir(
        "timeout-pg",
        loose_floor(),
        vec![],
        vec![stage(
            "slow",
            "build",
            &[],
            &[],
            "none",
            1,
            command_action(&["sh", "-c", "sleep 5 & echo GRANDCHILD_MARKER; wait"]),
            vec![],
        )],
        &["slow"],
    );
    let ir_path = write_ir(&tmp, "timeout-pg.json", &ir);

    let started = std::time::Instant::now();
    let out = run_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
    let elapsed = started.elapsed();
    assert_eq!(out.code, 6, "stderr={}\nstdout={}", out.stderr, out.stdout);
    assert!(
        elapsed.as_secs_f64() < 2.5,
        "capture took {elapsed:?}, process-group/drain bound violated"
    );
    let plan = parse_json_output(&out);
    let slow = stage_json(&plan, "slow");
    assert_eq!(slow["status"], "cannot_judge");
    assert_eq!(slow["timed_out"], true);
    assert_eq!(slow["exit_code"], 137);
    let attempt = &slow["attempts"][0];
    assert_eq!(attempt["timed_out"], true);
    assert_eq!(attempt["exit_code"], 137);
    assert!(
        text(slow, "stdout_preview").contains("GRANDCHILD_MARKER"),
        "preview={}",
        slow["stdout_preview"]
    );
}

#[test]
fn r2_exit_code_six_and_red_green_host_fault_classification() {
    let tmp = TempDir::new("r2-host-fault");
    let platform = write_loose_platform(&tmp);

    // No driver: explicit exit 6 -> CannotJudge exit 6 (not Rejected exit 1).
    let exit6 = base_ir(
        "exit6",
        loose_floor(),
        vec![],
        vec![stage(
            "j",
            "judge",
            &[],
            &[],
            "none",
            10,
            command_action(&["sh", "-c", "echo cannot-judge-detail; exit 6"]),
            vec![],
        )],
        &["j"],
    );
    let exit6_path = write_ir(&tmp, "exit6.json", &exit6);
    let out6 = run_pipeline(&exit6_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(out6.code, 6, "stderr={}", out6.stderr);
    let plan6 = parse_json_output(&out6);
    assert_eq!(stage_json(&plan6, "j")["status"], "cannot_judge");

    // red_before_green with attempt 1 timing out (host fault) and attempt 2
    // green must be CannotJudge, never an Accepted red-then-green.
    let rbg_script = r#"if [ "$SPAWN_GATE_ATTEMPT" = "1" ]; then sleep 5; fi; echo green-$SPAWN_GATE_ATTEMPT; exit 0"#;
    let rbg = base_ir(
        "rbg-fault",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "scenario",
            &[],
            &[],
            "none",
            1,
            command_action(&["sh", "-c", rbg_script]),
            vec![json!({"kind": "red_before_green"})],
        )],
        &["s"],
    );
    let rbg_path = write_ir(&tmp, "rbg-fault.json", &rbg);
    let started = std::time::Instant::now();
    let out_rbg = run_pipeline(&rbg_path, &[flag("--trust-floor", &platform)]);
    assert!(started.elapsed().as_secs_f64() < 4.0);
    assert_eq!(
        out_rbg.code, 6,
        "stderr={}\nstdout={}",
        out_rbg.stderr, out_rbg.stdout
    );
    let rbg_plan = parse_json_output(&out_rbg);
    let s = stage_json(&rbg_plan, "s");
    assert_eq!(s["status"], "cannot_judge");
    assert_eq!(s["timed_out"], true);
    // R3 P1-8: the timeout is classified as a host fault BEFORE the
    // red_before_green chain, so the stage record carries the dag host_fault
    // reason (the pure policy evaluator's own red/green host-fault teeth are
    // covered by framework unit tests).
    assert!(
        s["reasons"].as_array().unwrap().iter().any(|r| {
            r["combinator"] == "host_fault"
                && r["verdict"] == "cannot_judge"
                && r["message"].as_str().unwrap_or("").contains("fault")
        }),
        "reasons={}",
        s["reasons"]
    );
}

#[test]
fn r2_truncated_metric_evidence_fails_closed() {
    let tmp = TempDir::new("r2-trunc-metric");
    let platform = write_loose_platform(&tmp);
    // Emit the metric line FIRST (so extraction finds it) then >256 KiB of
    // output; the capture cap marks the result truncated and the metric guard
    // must refuse acceptance -> CannotJudge exit 6.
    let script = "echo 'METRIC trunc_m 1'; head -c 300000 /dev/zero | tr '\\0' 'x'";
    let ir = base_ir(
        "trunc-metric",
        loose_floor(),
        vec![],
        vec![stage(
            "m",
            "benchmark",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", script]),
            vec![guard("trunc_m", "le", 10.0)],
        )],
        &["m"],
    );
    let ir_path = write_ir(&tmp, "trunc.json", &ir);
    let out = run_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 6, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let m = stage_json(&plan, "m");
    assert_eq!(m["status"], "cannot_judge");
    assert!(
        m["reasons"].as_array().unwrap().iter().any(|r| {
            r["combinator"] == "metric_guard"
                && r["verdict"] == "cannot_judge"
                && r["message"].as_str().unwrap_or("").contains("truncated")
        }),
        "reasons={}",
        m["reasons"]
    );
}

#[test]
fn r2_workspace_root_scenario_cwd_cache_glob_and_confinement() {
    let tmp = TempDir::new("r2-workspace");
    let platform = write_loose_platform(&tmp);
    let ws = tmp.mkdir("ws");
    // Repo-relative scenario script inside the canonical workspace.
    let scenario = ws.join("scripts/run-scenario.sh");
    fs::create_dir_all(scenario.parent().unwrap()).unwrap();
    fs::write(&scenario, b"#!/bin/sh\necho SCENARIO_WS_OK; pwd\n").unwrap();
    set_executable(&scenario);
    // A cache-input manifest matched by a glob.
    let manifest = ws.join("crates/spawn-gate/Cargo.toml");
    fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    fs::write(&manifest, b"[package]\nname = \"v1\"\n").unwrap();

    // The IR lives OUTSIDE the workspace (in tmp root); scenario paths must
    // resolve against --workspace, not the IR directory.
    let ir = base_ir(
        "ws-pipeline",
        loose_floor(),
        vec![],
        vec![stage(
            "sc",
            "scenario",
            &[],
            &[],
            "none",
            30,
            json!({"kind": "scenario", "path": "scripts/run-scenario.sh"}),
            vec![],
        )],
        &["sc"],
    );
    let ir_path = write_ir(&tmp, "ws-ir.json", &ir);

    let out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let sc = stage_json(&plan, "sc");
    assert_eq!(sc["status"], "accepted");
    let preview = text(sc, "stdout_preview");
    assert!(preview.contains("SCENARIO_WS_OK"), "preview={preview}");
    // Direct execution cwd is the canonical workspace.
    assert!(
        preview.contains(&ws.display().to_string()),
        "scenario pwd should be workspace {}, preview={preview}",
        ws.display()
    );
    let key_v1 = text(sc, "cache_key");
    assert_eq!(key_v1.len(), 64);

    // Modifying a file matched by the cache glob changes the cache key.
    let mut cache_ir = ir.clone();
    cache_ir["stages"][0]["cache_inputs"] = json!(["crates/**/Cargo.toml"]);
    let cache_path = write_ir(&tmp, "ws-cache.json", &cache_ir);
    let cache_out1 = run_pipeline(
        &cache_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(cache_out1.code, 0, "stderr={}", cache_out1.stderr);
    let cache_plan1 = parse_json_output(&cache_out1);
    let key_before = text(stage_json(&cache_plan1, "sc"), "cache_key");
    fs::write(&manifest, b"[package]\nname = \"v2-changed\"\n").unwrap();
    let cache_out2 = run_pipeline(
        &cache_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(cache_out2.code, 0, "stderr={}", cache_out2.stderr);
    let cache_plan2 = parse_json_output(&cache_out2);
    let key_after = text(stage_json(&cache_plan2, "sc"), "cache_key");
    assert_ne!(
        key_before, key_after,
        "glob-matched file bytes must feed the cache key"
    );

    // An explicit missing workspace is a setup error rc2.
    let missing_ws = tmp.path().join("no-such-workspace");
    let bad_ws_out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--workspace", &missing_ws),
        ],
    );
    assert_eq!(bad_ws_out.code, 2);
    assert!(
        bad_ws_out.stderr.contains("canonicalize workspace"),
        "stderr={}",
        bad_ws_out.stderr
    );

    // A scenario symlink escaping the workspace is confined/rejected at
    // resolution -> stage CannotJudge exit 6.
    let link = ws.join("escape.sh");
    std::os::unix::fs::symlink("/etc/hostname", &link).unwrap();
    let escape_ir = base_ir(
        "ws-escape",
        loose_floor(),
        vec![],
        vec![stage(
            "sc",
            "scenario",
            &[],
            &[],
            "none",
            30,
            json!({"kind": "scenario", "path": "escape.sh"}),
            vec![],
        )],
        &["sc"],
    );
    let escape_path = write_ir(&tmp, "ws-escape.json", &escape_ir);
    let escape_out = run_pipeline(
        &escape_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(escape_out.code, 6, "stderr={}", escape_out.stderr);
    let escape_plan = parse_json_output(&escape_out);
    let esc_stage = stage_json(&escape_plan, "sc");
    assert_eq!(esc_stage["status"], "cannot_judge");
    // R3 P1-5: scenarios are confined-opened and sealed through the same
    // flow as plugins; the symlink escape is rejected at sealing/resolution.
    let reason_text = text(esc_stage, "reason");
    let all_reasons_text = esc_stage["reasons"]
        .as_array()
        .map(|rs| {
            rs.iter()
                .filter_map(|r| r["message"].as_str())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    assert!(
        reason_text.contains("escapes canonical workspace")
            || reason_text.contains("escapes plugin directory")
            || all_reasons_text.contains("escapes canonical workspace")
            || all_reasons_text.contains("escapes plugin directory"),
        "reason={reason_text} reasons={all_reasons_text}"
    );
}

#[test]
fn r2_quorum_inline_downstream_nested_and_failure_threshold() {
    let tmp = TempDir::new("r2-quorum-inline");
    let platform = write_loose_platform(&tmp);

    // Case A: 2/3 pass with required=2 settles the failing w2; a downstream
    // stage `d` depending on q runs and observes q's accepted verdict.
    let mut stages = vec![
        stage(
            "w1",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "w2",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", "echo worker-failed; exit 1"]),
            vec![],
        ),
        stage(
            "w3",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "q",
            "judge",
            &["w1", "w2", "w3"],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![json!({"kind": "quorum", "required": 2, "stages": ["w1", "w2", "w3"]})],
        ),
        stage(
            "d",
            "judge",
            &["q"],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", "echo DOWNSTREAM_SETTLED_MARKER"]),
            vec![],
        ),
    ];
    let ir = base_ir(
        "quorum-inline-downstream",
        loose_floor(),
        vec![],
        stages.clone(),
        &["w1", "w2", "w3", "q", "d"],
    );
    let ir_path = write_ir(&tmp, "q-down.json", &ir);
    let out = run_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    assert_eq!(plan["overall"], "passed");
    assert_eq!(stage_json(&plan, "w2")["status"], "rejected");
    assert_eq!(stage_json(&plan, "q")["status"], "accepted");
    let d = stage_json(&plan, "d");
    assert_eq!(d["status"], "accepted");
    assert!(text(d, "stdout_preview").contains("DOWNSTREAM_SETTLED_MARKER"));

    // Case B: only 1/3 pass with required=2 -> quorum rejects q -> exit 1.
    stages = vec![
        stage(
            "w1",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "w2",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", "exit 1"]),
            vec![],
        ),
        stage(
            "w3",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", "exit 1"]),
            vec![],
        ),
        stage(
            "q",
            "judge",
            &["w1", "w2", "w3"],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![json!({"kind": "quorum", "required": 2, "stages": ["w1", "w2", "w3"]})],
        ),
    ];
    let ir_b = base_ir(
        "quorum-inline-fail",
        loose_floor(),
        vec![],
        stages,
        &["w1", "w2", "w3", "q"],
    );
    let path_b = write_ir(&tmp, "q-fail.json", &ir_b);
    let out_b = run_pipeline(&path_b, &[flag("--trust-floor", &platform)]);
    assert_eq!(out_b.code, 1);
    let plan_b = parse_json_output(&out_b);
    assert_eq!(plan_b["overall"], "rejected");
    assert_eq!(stage_json(&plan_b, "q")["status"], "rejected");

    // Case C: nested quorum. q1 settles a 1/2 split (required 1) and is
    // Accepted; q2's quorum names q1 and b1 (both pass) and its inline
    // message observes `q1=accepted`.
    let nested = vec![
        stage(
            "a1",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "a2",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", "exit 1"]),
            vec![],
        ),
        stage(
            "q1",
            "judge",
            &["a1", "a2"],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![json!({"kind": "quorum", "required": 1, "stages": ["a1", "a2"]})],
        ),
        stage(
            "b1",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "q2",
            "judge",
            &["q1", "b1"],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![json!({"kind": "quorum", "required": 2, "stages": ["q1", "b1"]})],
        ),
    ];
    let ir_c = base_ir(
        "quorum-nested",
        loose_floor(),
        vec![],
        nested,
        &["a1", "a2", "q1", "b1", "q2"],
    );
    let path_c = write_ir(&tmp, "q-nested.json", &ir_c);
    let out_c = run_pipeline(&path_c, &[flag("--trust-floor", &platform)]);
    assert_eq!(
        out_c.code, 0,
        "stderr={}\nstdout={}",
        out_c.stderr, out_c.stdout
    );
    let plan_c = parse_json_output(&out_c);
    assert_eq!(stage_json(&plan_c, "q1")["status"], "accepted");
    let q2 = stage_json(&plan_c, "q2");
    assert_eq!(q2["status"], "accepted");
    assert!(
        q2["reasons"].as_array().unwrap().iter().any(|r| {
            r["combinator"] == "quorum"
                && r["message"].as_str().unwrap_or("").contains("q1=accepted")
                && r["message"].as_str().unwrap_or("").contains("quorum 2/2")
        }),
        "q2 reasons={}",
        q2["reasons"]
    );
}

/// The three Track 4A goldens, reconciled to the locked single-driver v1
/// contract (one attempt-driving combinator per chain; metric guards and
/// quorum remain non-driving). Wire field shapes are exactly those emitted by
/// `spawn-dsl pipeline compile`; the kernel must parse and plan them.
const LOCKED_SPAWN_RUST: &str = r#"{
  "schema_version": 1,
  "name": "spawn-rust-workspace",
  "version": 1,
  "trust_floor": {
    "protected_paths": [
      "crates/",
      "Cargo.toml",
      "Cargo.lock",
      "rust-toolchain.toml",
      "deploy/"
    ],
    "min_sandbox": "strict",
    "require_static_audit": true,
    "forbid_empty_tests": true,
    "max_timeout_s": 3600
  },
  "plugins": [
    {
      "name": "rust-clippy-runner",
      "kind": "executable",
      "entrypoint": "rsi/scenarios/check-clippy.sh",
      "capabilities": [
        "clippy",
        "rustfmt",
        "cargo"
      ],
      "sha256": "c4752128bc1086419fde550ca63841e0abec0dbe6b07231bcdb67a49af085ca3"
    },
    {
      "name": "rust-queue-gate-spec",
      "kind": "gate_spec",
      "entrypoint": "specs/generated/gates/040-queue-core.sh",
      "capabilities": [
        "scenario",
        "queue-core",
        "blackbox"
      ],
      "sha256": "9b216e59aafb7bc9e58ccd8fd345c13120c431ae76ac97028759d3f7fb9f4e3d"
    },
    {
      "name": "rust-latency-bench-probe",
      "kind": "executable",
      "entrypoint": "specs/pipelines/plugins/rust-latency-bench.sh",
      "capabilities": [
        "cargo",
        "bench",
        "metric"
      ],
      "sha256": "2cf64c5a33e00e6c627d6966fef0985d43147678ab06c915782d671329dfb727"
    }
  ],
  "policies": {
    "rust_audit_policy": [
      {
        "kind": "pass_k_of_n",
        "k": 1,
        "n": 1
      }
    ],
    "rust_latency_policy": [
      {
        "kind": "metric_guard",
        "metric": "p99_ms",
        "op": "le_baseline_ratio",
        "value": 1.1
      }
    ],
    "rust_red_green_policy": [
      {
        "kind": "red_before_green"
      }
    ],
    "rust_test_policy": [
      {
        "kind": "pass_k_of_n",
        "k": 3,
        "n": 3
      },
      {
        "kind": "metric_guard",
        "metric": "rust_test_count",
        "op": "ge_baseline_ratio",
        "value": 0.98
      }
    ]
  },
  "stages": [
    {
      "id": "rust-static-audit",
      "kind": "static_audit",
      "depends_on": [],
      "when_changed": [],
      "sandbox": "strict",
      "timeout_s": 300,
      "concurrency": "serial",
      "cache_inputs": [],
      "env": {},
      "action": {
        "kind": "builtin",
        "name": "static_audit"
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "rust-clippy",
      "kind": "scenario",
      "depends_on": [
        "rust-static-audit"
      ],
      "when_changed": [
        "crates/**/*.rs",
        "crates/**/Cargo.toml",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml"
      ],
      "sandbox": "strict",
      "timeout_s": 900,
      "concurrency": "serial",
      "cache_inputs": [
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "crates/**/Cargo.toml"
      ],
      "env": {
        "CARGO_TARGET_DIR": "target",
        "RUSTUP_TOOLCHAIN": "1.95.0"
      },
      "action": {
        "kind": "plugin",
        "plugin": "rust-clippy-runner",
        "args": [
          "--workspace",
          "--all-targets"
        ]
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "rust-build",
      "kind": "build",
      "depends_on": [
        "rust-clippy"
      ],
      "when_changed": [
        "crates/**/*.rs",
        "crates/**/Cargo.toml",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml"
      ],
      "sandbox": "strict",
      "timeout_s": 1200,
      "concurrency": "serial",
      "cache_inputs": [
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "crates/**/Cargo.toml"
      ],
      "env": {
        "CARGO_TARGET_DIR": "target",
        "RUSTUP_TOOLCHAIN": "1.95.0"
      },
      "action": {
        "kind": "command",
        "argv": [
          "cargo",
          "build",
          "--workspace",
          "--offline",
          "--locked"
        ]
      },
      "policy": []
    },
    {
      "id": "rust-cargo-tests",
      "kind": "scenario",
      "depends_on": [
        "rust-build"
      ],
      "when_changed": [
        "crates/**/*.rs",
        "crates/**/Cargo.toml",
        "Cargo.toml",
        "Cargo.lock"
      ],
      "sandbox": "strict",
      "timeout_s": 1800,
      "concurrency": "serial",
      "cache_inputs": [
        "Cargo.lock",
        "crates/**/Cargo.toml"
      ],
      "env": {
        "CARGO_TARGET_DIR": "target",
        "RUSTUP_TOOLCHAIN": "1.95.0"
      },
      "action": {
        "kind": "command",
        "argv": [
          "cargo",
          "test",
          "--workspace",
          "--offline",
          "--locked",
          "--",
          "--test-threads=1"
        ]
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 3,
          "n": 3
        },
        {
          "kind": "metric_guard",
          "metric": "rust_test_count",
          "op": "ge_baseline_ratio",
          "value": 0.98
        }
      ]
    },
    {
      "id": "rust-queue-core",
      "kind": "scenario",
      "depends_on": [
        "rust-cargo-tests"
      ],
      "when_changed": [
        "crates/spawn-core/**/*.rs",
        "crates/spawn-cli/**/*.rs",
        "specs/gates/040-queue-core.gate",
        "specs/generated/gates/040-queue-core.sh"
      ],
      "sandbox": "strict",
      "timeout_s": 900,
      "concurrency": "serial",
      "cache_inputs": [],
      "env": {},
      "action": {
        "kind": "plugin",
        "plugin": "rust-queue-gate-spec",
        "args": [
          "--queue",
          "core"
        ]
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "rust-red-green",
      "kind": "scenario",
      "depends_on": [
        "rust-cargo-tests"
      ],
      "when_changed": [
        "crates/**/*.rs",
        "scripts/rsi/failed-tests.awk"
      ],
      "sandbox": "strict",
      "timeout_s": 900,
      "concurrency": "serial",
      "cache_inputs": [],
      "env": {},
      "action": {
        "kind": "scenario",
        "path": "rsi/scenarios/check-tests.sh"
      },
      "policy": [
        {
          "kind": "red_before_green"
        }
      ]
    },
    {
      "id": "rust-latency-bench",
      "kind": "benchmark",
      "depends_on": [
        "rust-cargo-tests"
      ],
      "when_changed": [
        "crates/spawn-core/**/*.rs",
        "crates/spawn-dsl/**/*.rs"
      ],
      "sandbox": "strict",
      "timeout_s": 1200,
      "concurrency": "serial",
      "cache_inputs": [
        "Cargo.lock"
      ],
      "env": {
        "RUSTUP_TOOLCHAIN": "1.95.0"
      },
      "action": {
        "kind": "plugin",
        "plugin": "rust-latency-bench-probe",
        "args": []
      },
      "policy": [
        {
          "kind": "metric_guard",
          "metric": "p99_ms",
          "op": "le_baseline_ratio",
          "value": 1.1
        }
      ]
    }
  ],
  "topo_order": [
    "rust-static-audit",
    "rust-clippy",
    "rust-build",
    "rust-cargo-tests",
    "rust-latency-bench",
    "rust-queue-core",
    "rust-red-green"
  ]
}"#;

const LOCKED_WEB_FRONTEND: &str = r#"{
  "schema_version": 1,
  "name": "web-frontend-gate",
  "version": 1,
  "trust_floor": {
    "protected_paths": [
      "web/",
      "web/package.json",
      "web/pnpm-lock.yaml",
      "web/pnpm-workspace.yaml"
    ],
    "min_sandbox": "build",
    "require_static_audit": true,
    "forbid_empty_tests": true,
    "max_timeout_s": 1800
  },
  "plugins": [
    {
      "name": "web-node-toolchain",
      "kind": "executable",
      "entrypoint": "rsi/scenarios/check-web.sh",
      "capabilities": [
        "node",
        "pnpm",
        "tsc",
        "vite",
        "vitest"
      ],
      "sha256": "5b71bca50c1782fe4df9e816a18641d86eff8804d50d001c41041f4c16792845"
    },
    {
      "name": "web-bundle-judge",
      "kind": "http_judge",
      "entrypoint": "https://judge.spawn.internal/v1/bundle-size",
      "capabilities": [
        "bundle-size",
        "gzip",
        "judge"
      ],
      "sha256": null
    }
  ],
  "policies": {
    "web_bundle_policy": [
      {
        "kind": "metric_guard",
        "metric": "vite_bundle_kb",
        "op": "le_baseline_ratio",
        "value": 1.05
      }
    ],
    "web_test_policy": [
      {
        "kind": "retry_on_flake",
        "max_retries": 1
      }
    ],
    "web_typecheck_policy": [
      {
        "kind": "pass_k_of_n",
        "k": 1,
        "n": 1
      }
    ]
  },
  "stages": [
    {
      "id": "web-static-audit",
      "kind": "static_audit",
      "depends_on": [],
      "when_changed": [],
      "sandbox": "build",
      "timeout_s": 300,
      "concurrency": "serial",
      "cache_inputs": [],
      "env": {},
      "action": {
        "kind": "builtin",
        "name": "static_audit"
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "web-typecheck",
      "kind": "scenario",
      "depends_on": [
        "web-static-audit"
      ],
      "when_changed": [
        "web/src/**/*.ts",
        "web/src/**/*.tsx",
        "web/src/**/*.css",
        "web/package.json",
        "web/pnpm-lock.yaml",
        "web/tsconfig.json"
      ],
      "sandbox": "build",
      "timeout_s": 600,
      "concurrency": "serial",
      "cache_inputs": [
        "web/package.json",
        "web/pnpm-lock.yaml",
        "web/tsconfig.json",
        "web/vite.config.ts"
      ],
      "env": {
        "CI": "true",
        "NODE_ENV": "production"
      },
      "action": {
        "kind": "command",
        "argv": [
          "pnpm",
          "--dir",
          "web",
          "exec",
          "tsc",
          "--noEmit"
        ]
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "web-unit-tests",
      "kind": "scenario",
      "depends_on": [
        "web-typecheck"
      ],
      "when_changed": [
        "web/src/**/*.ts",
        "web/src/**/*.tsx",
        "web/test/**/*.ts"
      ],
      "sandbox": "build",
      "timeout_s": 900,
      "concurrency": "parallel",
      "cache_inputs": [
        "web/package.json",
        "web/pnpm-lock.yaml"
      ],
      "env": {
        "CI": "true"
      },
      "action": {
        "kind": "command",
        "argv": [
          "pnpm",
          "--dir",
          "web",
          "test",
          "--",
          "run"
        ]
      },
      "policy": [
        {
          "kind": "retry_on_flake",
          "max_retries": 1
        }
      ]
    },
    {
      "id": "web-build-bundle",
      "kind": "build",
      "depends_on": [
        "web-typecheck"
      ],
      "when_changed": [
        "web/src/**",
        "web/package.json",
        "web/pnpm-lock.yaml",
        "web/vite.config.ts"
      ],
      "sandbox": "build",
      "timeout_s": 900,
      "concurrency": "serial",
      "cache_inputs": [
        "web/package.json",
        "web/pnpm-lock.yaml",
        "web/vite.config.ts"
      ],
      "env": {
        "NODE_ENV": "production"
      },
      "action": {
        "kind": "command",
        "argv": [
          "pnpm",
          "--dir",
          "web",
          "run",
          "build"
        ]
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "web-toolchain-gate",
      "kind": "scenario",
      "depends_on": [
        "web-unit-tests",
        "web-build-bundle"
      ],
      "when_changed": [
        "web/**",
        "rsi/scenarios/check-web.sh"
      ],
      "sandbox": "build",
      "timeout_s": 900,
      "concurrency": "serial",
      "cache_inputs": [],
      "env": {},
      "action": {
        "kind": "plugin",
        "plugin": "web-node-toolchain",
        "args": []
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "web-bundle-size-judge",
      "kind": "judge",
      "depends_on": [
        "web-build-bundle",
        "web-toolchain-gate"
      ],
      "when_changed": [
        "web/dist/**",
        "web/vite.config.ts"
      ],
      "sandbox": "build",
      "timeout_s": 300,
      "concurrency": "serial",
      "cache_inputs": [],
      "env": {},
      "action": {
        "kind": "plugin",
        "plugin": "web-bundle-judge",
        "args": [
          "--metric",
          "vite_bundle_kb",
          "--max-ratio",
          "1.05"
        ]
      },
      "policy": [
        {
          "kind": "metric_guard",
          "metric": "vite_bundle_kb",
          "op": "le_baseline_ratio",
          "value": 1.05
        }
      ]
    }
  ],
  "topo_order": [
    "web-static-audit",
    "web-typecheck",
    "web-build-bundle",
    "web-unit-tests",
    "web-toolchain-gate",
    "web-bundle-size-judge"
  ]
}"#;

const LOCKED_POLYGLOT_SERVICE: &str = r#"{
  "schema_version": 1,
  "name": "polyglot-hot-reload-quorum",
  "version": 1,
  "trust_floor": {
    "protected_paths": [
      "services/",
      "deploy/",
      "Cargo.toml",
      "go.mod",
      "requirements.txt",
      "pyproject.toml"
    ],
    "min_sandbox": "build",
    "require_static_audit": false,
    "forbid_empty_tests": true,
    "max_timeout_s": 2400
  },
  "plugins": [
    {
      "name": "py-hot-reload",
      "kind": "executable",
      "entrypoint": "specs/pipelines/plugins/py-hot-reload.sh",
      "capabilities": [
        "python3",
        "hot-reload",
        "watch"
      ],
      "sha256": "cf43e3d47a1538c215195916f64df9cd53cfda9f4d31db7645bb29a01b21ad22"
    },
    {
      "name": "go-hot-reload",
      "kind": "executable",
      "entrypoint": "specs/pipelines/plugins/go-hot-reload.sh",
      "capabilities": [
        "go",
        "hot-reload",
        "watch"
      ],
      "sha256": "12d91e57eed822c2f613fbdc70157d1ad7ab1889e063329380c588b445547982"
    },
    {
      "name": "rust-hot-reload",
      "kind": "executable",
      "entrypoint": "specs/pipelines/plugins/rust-hot-reload.sh",
      "capabilities": [
        "cargo",
        "rust",
        "hot-reload",
        "watch"
      ],
      "sha256": "b39886f69e573c2df81196e8a6385a2f83dc5f15d58c631e266e81aa05712264"
    },
    {
      "name": "poly-quorum-judge",
      "kind": "http_judge",
      "entrypoint": "https://judge.spawn.internal/v1/polyglot-quorum",
      "capabilities": [
        "http",
        "quorum",
        "judge"
      ],
      "sha256": null
    }
  ],
  "policies": {
    "poly_quorum_policy": [
      {
        "kind": "quorum",
        "required": 2,
        "stages": [
          "py-hot-reload",
          "go-hot-reload",
          "rust-hot-reload"
        ]
      },
      {
        "kind": "metric_guard",
        "metric": "hot_reload_p99_ms",
        "op": "le",
        "value": 250.0
      },
      {
        "kind": "metric_guard",
        "metric": "judge_coverage",
        "op": "ge",
        "value": 0.95
      }
    ]
  },
  "stages": [
    {
      "id": "py-hot-reload",
      "kind": "scenario",
      "depends_on": [],
      "when_changed": [
        "services/python/**",
        "pyproject.toml",
        "requirements.txt"
      ],
      "sandbox": "build",
      "timeout_s": 600,
      "concurrency": "parallel",
      "cache_inputs": [
        "requirements.txt",
        "pyproject.toml"
      ],
      "env": {
        "HOT_RELOAD": "1"
      },
      "action": {
        "kind": "plugin",
        "plugin": "py-hot-reload",
        "args": [
          "--watch",
          "services/python"
        ]
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "go-hot-reload",
      "kind": "scenario",
      "depends_on": [],
      "when_changed": [
        "services/go/**",
        "go.mod",
        "go.sum"
      ],
      "sandbox": "build",
      "timeout_s": 600,
      "concurrency": "parallel",
      "cache_inputs": [
        "go.mod",
        "go.sum"
      ],
      "env": {
        "HOT_RELOAD": "1"
      },
      "action": {
        "kind": "plugin",
        "plugin": "go-hot-reload",
        "args": [
          "--watch",
          "services/go"
        ]
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "rust-hot-reload",
      "kind": "scenario",
      "depends_on": [],
      "when_changed": [
        "services/rust/**",
        "Cargo.toml",
        "Cargo.lock"
      ],
      "sandbox": "build",
      "timeout_s": 600,
      "concurrency": "parallel",
      "cache_inputs": [
        "Cargo.toml",
        "Cargo.lock"
      ],
      "env": {
        "HOT_RELOAD": "1"
      },
      "action": {
        "kind": "plugin",
        "plugin": "rust-hot-reload",
        "args": [
          "--watch",
          "services/rust"
        ]
      },
      "policy": [
        {
          "kind": "pass_k_of_n",
          "k": 1,
          "n": 1
        }
      ]
    },
    {
      "id": "quorum-judge",
      "kind": "judge",
      "depends_on": [
        "py-hot-reload",
        "go-hot-reload",
        "rust-hot-reload"
      ],
      "when_changed": [
        "services/**",
        "specs/pipelines/polyglot-service.pipeline"
      ],
      "sandbox": "strict",
      "timeout_s": 600,
      "concurrency": "serial",
      "cache_inputs": [],
      "env": {},
      "action": {
        "kind": "plugin",
        "plugin": "poly-quorum-judge",
        "args": [
          "--required",
          "2"
        ]
      },
      "policy": [
        {
          "kind": "quorum",
          "required": 2,
          "stages": [
            "py-hot-reload",
            "go-hot-reload",
            "rust-hot-reload"
          ]
        },
        {
          "kind": "metric_guard",
          "metric": "hot_reload_p99_ms",
          "op": "le",
          "value": 250.0
        },
        {
          "kind": "metric_guard",
          "metric": "judge_coverage",
          "op": "ge",
          "value": 0.95
        }
      ]
    }
  ],
  "topo_order": [
    "go-hot-reload",
    "py-hot-reload",
    "rust-hot-reload",
    "quorum-judge"
  ]
}"#;

#[test]
fn r2_cross_crate_locked_v1_fixtures_parse_and_plan() {
    // Library parse: all three locked fixtures satisfy the strict v1 contract.
    for (label, doc) in [
        ("spawn-rust", LOCKED_SPAWN_RUST),
        ("web-frontend", LOCKED_WEB_FRONTEND),
        ("polyglot-service", LOCKED_POLYGLOT_SERVICE),
    ] {
        let ir = parse_pipeline_ir(doc)
            .unwrap_or_else(|err| panic!("{label} locked fixture must parse: {err}"));
        assert_eq!(ir.schema_version, 1);
        assert_eq!(ir.version, 1);
        // Every stage chain has at most one attempt driver.
        for stage in &ir.stages {
            let drivers = stage.policy.iter().filter(|p| p.drives_attempts()).count();
            assert!(
                drivers <= 1,
                "{label}/{stage_id} has {drivers} drivers",
                stage_id = stage.id
            );
        }
    }

    // P2-2: the embedded fixtures are the exact PR #476 R3 generated
    // goldens (`specs/generated/pipelines/*.ir.json` @06236976); lock the
    // R3 contract markers so a future drift cannot silently revert them.
    let rust = parse_pipeline_ir(LOCKED_SPAWN_RUST).expect("rust golden parses");
    let rust_plugins: BTreeMap<&str, &str> = rust
        .plugins
        .iter()
        .map(|p| (p.name.as_str(), p.sha256.as_deref().unwrap_or("")))
        .collect();
    assert_eq!(
        rust_plugins["rust-queue-gate-spec"],
        "9b216e59aafb7bc9e58ccd8fd345c13120c431ae76ac97028759d3f7fb9f4e3d"
    );
    assert_eq!(
        rust_plugins["rust-latency-bench-probe"],
        "2cf64c5a33e00e6c627d6966fef0985d43147678ab06c915782d671329dfb727"
    );
    assert!(rust.stages.iter().any(|s| s.id == "rust-latency-bench"
        && matches!(&s.action, spawn_gate::framework::StageActionIr::Plugin { plugin, .. }
                if plugin == "rust-latency-bench-probe")));
    let web = parse_pipeline_ir(LOCKED_WEB_FRONTEND).expect("web golden parses");
    assert!(web.plugins.iter().any(|p| p.name == "web-bundle-judge"
        && p.kind == spawn_gate::framework::PluginKind::HttpJudge
        && p.entrypoint == "https://judge.spawn.internal/v1/bundle-size"));
    let poly = parse_pipeline_ir(LOCKED_POLYGLOT_SERVICE).expect("poly golden parses");
    assert!(
        poly.plugins.iter().any(|p| p.name == "poly-quorum-judge"
            && p.kind == spawn_gate::framework::PluginKind::HttpJudge)
    );
    assert_eq!(
        poly.topo_order,
        vec![
            "go-hot-reload",
            "py-hot-reload",
            "rust-hot-reload",
            "quorum-judge"
        ]
    );

    // The exact R1 offending multi-driver shapes emitted by the 4A goldens
    // are now rejected by the locked kernel contract.
    let r1_rust_tests = r#"{"kind":"pass_k_of_n","k":3,"n":3}"#;
    let r1_retry = r#"{"kind":"retry_on_flake","max_retries":1}"#;
    let bad = format!(
        r#"{{"schema_version":1,"name":"bad","version":1,
          "trust_floor":{{"protected_paths":[],"min_sandbox":"none","require_static_audit":false,"forbid_empty_tests":false,"max_timeout_s":100}},
          "plugins":[],"policies":{{}},
          "stages":[{{"id":"s","kind":"scenario","depends_on":[],"when_changed":[],
            "sandbox":"none","timeout_s":5,"concurrency":"serial","cache_inputs":[],"env":{{}},
            "action":{{"kind":"command","argv":["true"]}},
            "policy":[{r1_rust_tests},{r1_retry}]}}],
          "topo_order":["s"]}}"#
    );
    assert!(
        parse_pipeline_ir(&bad).is_err(),
        "R1 multi-driver shape must stay rejected"
    );

    // CLI plan on the three R3 goldens with a permissive operator floor
    // (the fixtures' own floors are preserved in the IR; the loose platform
    // only relaxes the operator baseline for this shape-parity run). The
    // spawn-rust golden keeps require_static_audit=true, so the shared
    // pre-flight boundary requires an explicit change input; an empty NUL
    // file supplies zero paths and counts as provided.
    let tmp = TempDir::new("r2-parity-fixtures");
    let platform = write_loose_platform(&tmp);
    let empty_changed = tmp.write_bytes("changed-empty.nul", b"");
    for (label, doc) in [
        ("spawn-rust", LOCKED_SPAWN_RUST),
        ("web-frontend", LOCKED_WEB_FRONTEND),
        ("polyglot-service", LOCKED_POLYGLOT_SERVICE),
    ] {
        let path = write_str_fixture(&tmp, &format!("{label}.json"), doc);
        let out = plan_pipeline(
            &path,
            &[
                flag("--trust-floor", &platform),
                flag("--changed-nul", &empty_changed),
            ],
        );
        assert_eq!(out.code, 0, "{label} plan failed: stderr={}", out.stderr);
        let plan = parse_json_output(&out);
        assert_eq!(plan["kind"], "spawn_gate_pipeline_plan");
        assert_eq!(plan["schema_version"], 1);
    }

    // The polyglot quorum topology is valid (members are direct deps and
    // precede the judge); its plan lists the quorum policy kind.
    let poly_path = write_str_fixture(&tmp, "poly.json", LOCKED_POLYGLOT_SERVICE);
    let poly_out = plan_pipeline(
        &poly_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &empty_changed),
        ],
    );
    let poly_plan = parse_json_output(&poly_out);
    let judge = stage_json(&poly_plan, "quorum-judge");
    assert_eq!(
        judge["policy_kinds"],
        json!(["quorum", "metric_guard", "metric_guard"])
    );
}

/// Write a raw JSON fixture string into a TempDir (the harness helper takes
/// `serde_json::Value`; this keeps the const fixtures verbatim).
fn write_str_fixture(tmp: &TempDir, rel: &str, content: &str) -> PathBuf {
    tmp.write_bytes(rel, content.as_bytes())
}

// ===========================================================================
// Round 3 (R3): Codex High R2 P1/P2 closure regression coverage
// ===========================================================================

/// Serialize a builder-built IR value and parse it through the strict kernel
/// parser (used by the identifier-parity library cases).
fn parse_built_ir(ir: &Value) -> Result<spawn_gate::framework::GatePipelineIr, String> {
    let text = serde_json::to_string(ir).map_err(|e| e.to_string())?;
    parse_pipeline_ir(&text).map_err(|e| e.to_string())
}

#[test]
fn r3_identifier_grammar_strict_parity_with_dsl() {
    // The aligned grammar is 1..=64 bytes, ASCII alnum first, then
    // [A-Za-z0-9_-] only — `.` and `:` are rejected on EVERY identifier.
    let dotted_stage = base_ir(
        "r3-ident",
        loose_floor(),
        vec![],
        vec![stage(
            "bad.id",
            "build",
            &[],
            &[],
            "none",
            5,
            builtin_action("pass"),
            vec![],
        )],
        &["bad.id"],
    );
    let err = parse_built_ir(&dotted_stage).unwrap_err();
    assert!(err.contains("invalid identifier"), "got {err}");

    let colon_name = base_ir(
        "my:pipeline",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            5,
            builtin_action("pass"),
            vec![],
        )],
        &["s"],
    );
    assert!(
        parse_built_ir(&colon_name)
            .unwrap_err()
            .contains("invalid identifier")
    );

    let dotted_plugin = base_ir(
        "r3-ident-plugin",
        loose_floor(),
        vec![plugin_def("a:b", "executable", "p.sh", None)],
        vec![plugin_stage("s", "a:b", &[], vec![])],
        &["s"],
    );
    assert!(
        parse_built_ir(&dotted_plugin)
            .unwrap_err()
            .contains("invalid identifier")
    );

    let dotted_metric = base_ir(
        "r3-ident-metric",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "benchmark",
            &[],
            &[],
            "none",
            5,
            command_action(&["true"]),
            vec![guard("m.n", "le", 1.0)],
        )],
        &["s"],
    );
    assert!(
        parse_built_ir(&dotted_metric)
            .unwrap_err()
            .contains("invalid identifier")
    );

    let dotted_policy_key = base_ir(
        "r3-ident-policy",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            5,
            builtin_action("pass"),
            vec![],
        )],
        &["s"],
    );
    let mut dotted_policy_key = dotted_policy_key;
    dotted_policy_key["policies"] = json!({"p.x": [{"kind": "pass_k_of_n", "k": 1, "n": 1}]});
    assert!(
        parse_built_ir(&dotted_policy_key)
            .unwrap_err()
            .contains("invalid identifier")
    );

    // Quorum references are identifier-checked too.
    let dotted_quorum = base_ir(
        "r3-ident-quorum",
        loose_floor(),
        vec![],
        vec![
            stage(
                "w",
                "build",
                &[],
                &[],
                "none",
                5,
                builtin_action("pass"),
                vec![],
            ),
            stage(
                "q",
                "judge",
                &["w"],
                &[],
                "none",
                5,
                builtin_action("pass"),
                vec![json!({"kind": "quorum", "required": 1, "stages": ["w.x"]})],
            ),
        ],
        &["w", "q"],
    );
    assert!(
        parse_built_ir(&dotted_quorum)
            .unwrap_err()
            .contains("invalid identifier")
    );

    // A 64-byte identifier is accepted; 65 rejected (byte count).
    let ok64 = "a".repeat(64);
    let doc64 = base_ir(
        "r3-ident-64",
        loose_floor(),
        vec![],
        vec![stage(
            &ok64,
            "build",
            &[],
            &[],
            "none",
            5,
            builtin_action("pass"),
            vec![],
        )],
        &[&ok64],
    );
    assert!(parse_built_ir(&doc64).is_ok());
    let bad65 = "a".repeat(65);
    let doc65 = base_ir(
        "r3-ident-65",
        loose_floor(),
        vec![],
        vec![stage(
            &bad65,
            "build",
            &[],
            &[],
            "none",
            5,
            builtin_action("pass"),
            vec![],
        )],
        &[&bad65],
    );
    assert!(parse_built_ir(&doc65).unwrap_err().contains("64"));

    // CLI plan boundary also rejects the dotted stage id with rc2.
    let tmp = TempDir::new("r3-ident-cli");
    let platform = write_loose_platform(&tmp);
    let path = write_ir(&tmp, "dotted.json", &dotted_stage);
    let out = plan_pipeline(&path, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 2, "stderr={}", out.stderr);
    assert!(
        out.stderr.contains("invalid identifier"),
        "stderr={}",
        out.stderr
    );
}

#[test]
fn r3_normalized_path_matching_canonical_components() {
    let tmp = TempDir::new("r3-normalize-match");
    let platform = write_loose_platform(&tmp);
    let floor = floor_json("none", false, false, 3600, &["crates/spawn-gate"]);
    let ir = base_ir(
        "normalized-match",
        floor,
        vec![],
        vec![stage(
            "audit",
            "static_audit",
            &[],
            &[],
            "none",
            30,
            builtin_action("static_audit"),
            vec![],
        )],
        &["audit"],
    );
    let ir_path = write_ir(&tmp, "norm.json", &ir);

    // `./` and doubled-slash spellings normalize to the protected component
    // rule and must still be flagged.
    for (label, bytes) in [
        ("dot-slash", b"./crates/spawn-gate/src/lib.rs\0".as_slice()),
        (
            "double-slash",
            b"crates//spawn-gate/src/lib.rs\0".as_slice(),
        ),
        (
            "dot-component",
            b"crates/./spawn-gate/src/lib.rs\0".as_slice(),
        ),
    ] {
        let changed = tmp.write_bytes(&format!("{label}.nul"), bytes);
        let out = run_pipeline(
            &ir_path,
            &[
                flag("--trust-floor", &platform),
                flag("--changed-nul", &changed),
            ],
        );
        assert_eq!(
            out.code, 1,
            "{label}: stderr={}\nstdout={}",
            out.stderr, out.stdout
        );
        let plan = parse_json_output(&out);
        assert_eq!(stage_json(&plan, "audit")["status"], "rejected", "{label}");
    }

    // Glob rules match against normalized candidates too.
    let glob_floor = floor_json("none", false, false, 3600, &["crates/**/Cargo.toml"]);
    let glob_ir = base_ir(
        "normalized-glob",
        glob_floor,
        vec![],
        vec![stage(
            "audit",
            "static_audit",
            &[],
            &[],
            "none",
            30,
            builtin_action("static_audit"),
            vec![],
        )],
        &["audit"],
    );
    let glob_path = write_ir(&tmp, "glob-norm.json", &glob_ir);
    let glob_changed = tmp.write_bytes("glob-dot.nul", b"./crates/spawn-gate/Cargo.toml\0");
    let glob_out = run_pipeline(
        &glob_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &glob_changed),
        ],
    );
    assert_eq!(glob_out.code, 1, "stderr={}", glob_out.stderr);

    // Built-in cache-dir guard applies to normalized `./node_modules/...`.
    let bare_floor = floor_json("none", false, false, 3600, &[]);
    let bare_ir = base_ir(
        "normalized-guards",
        bare_floor,
        vec![],
        vec![stage(
            "audit",
            "static_audit",
            &[],
            &[],
            "none",
            30,
            builtin_action("static_audit"),
            vec![],
        )],
        &["audit"],
    );
    let bare_path = write_ir(&tmp, "guards.json", &bare_ir);
    let planted = tmp.write_bytes("planted.nul", b"./node_modules/pkg/index.js\0");
    let planted_out = run_pipeline(
        &bare_path,
        &[
            flag("--trust-floor", &platform),
            flag("--changed-nul", &planted),
        ],
    );
    assert_eq!(planted_out.code, 1, "stderr={}", planted_out.stderr);
    let planted_plan = parse_json_output(&planted_out);
    assert!(
        text(stage_json(&planted_plan, "audit"), "stdout_preview").contains("node_modules"),
        "preview={}",
        stage_json(&planted_plan, "audit")["stdout_preview"]
    );
}

#[test]
fn r3_cache_walk_read_error_fails_closed() {
    let tmp = TempDir::new("r3-cache-failclosed");
    let platform = write_loose_platform(&tmp);
    let ws = tmp.mkdir("ws");
    let locked = ws.join("locked-dir");
    fs::create_dir_all(&locked).unwrap();
    fs::write(locked.join("secret.txt"), b"x").unwrap();
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
    // Root bypasses DAC; skip the teeth on root hosts.
    if fs::read_dir(&locked).is_ok() {
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();
        eprintln!("R3_CACHE_WALK_SKIP: running as root; mode-000 dir does not block read_dir");
        return;
    }

    let ir = base_ir(
        "cache-fail-closed",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        )],
        &["s"],
    );
    // The cache_inputs glob forces a full workspace walk (the walker visits
    // every directory before glob expansion).
    let mut ir = ir;
    ir["stages"][0]["cache_inputs"] = json!(["*.toml"]);
    let ir_path = write_ir(&tmp, "cache-fail.json", &ir);

    let out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(out.code, 6, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let s = stage_json(&plan, "s");
    assert_eq!(s["status"], "cannot_judge");
    let reasons = s["reasons"].as_array().unwrap();
    assert!(
        reasons.iter().any(|r| {
            r["message"]
                .as_str()
                .unwrap_or("")
                .contains("read workspace directory")
        }),
        "reasons={}",
        s["reasons"]
    );

    // Restore permissions so TempDir cleanup can remove the tree.
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();
}

#[test]
fn r3_sh_plugin_logical_zero_sibling_and_in_run_source_tamper() {
    let tmp = TempDir::new("r3-zero-tamper-plugin");
    let plugins = tmp.mkdir("plugins");
    let platform = write_loose_platform(&tmp);

    // The sealed plugin inspects `$(dirname "$0")` to read a sibling marker
    // in --plugin-dir and reports its exact `$0`.
    let dircheck = plugins.join("dircheck.sh");
    fs::write(
        &dircheck,
        b"#!/bin/sh\nmarker=\"$(dirname \"$0\")/marker.txt\"\n\
          echo \"DIRCHECK_RAN_V1 argv0=$0 marker=$(cat \"$marker\" 2>/dev/null)\"\n",
    )
    .unwrap();
    set_executable(&dircheck);
    fs::write(plugins.join("marker.txt"), b"SIBLING_MARKER_42\n").unwrap();

    // An earlier stage rewrites the MUTABLE source script mid-run (the
    // registry sealed v1 at load); the later plugin stage must still run
    // the sealed bytes and keep the logical `$0`.
    let tamper_cmd = format!(
        "printf '%s\\n' '#!/bin/sh' 'echo TAMPERED_SOURCE_RAN' > '{src}'; chmod 755 '{src}'",
        src = dircheck.display()
    );
    let tamper_argv = ["sh", "-c", tamper_cmd.as_str()];
    let ir = base_ir(
        "r3-zero-tamper",
        loose_floor(),
        vec![plugin_def("dircheck", "executable", "dircheck.sh", None)],
        vec![
            stage(
                "tamper-source",
                "build",
                &[],
                &[],
                "none",
                30,
                command_action(&tamper_argv),
                vec![],
            ),
            stage(
                "dircheck",
                "benchmark",
                &["tamper-source"],
                &[],
                "none",
                30,
                plugin_action("dircheck", &[]),
                vec![],
            ),
        ],
        &["tamper-source", "dircheck"],
    );
    let ir_path = write_ir(&tmp, "zero-tamper.json", &ir);
    let out = run_pipeline(
        &ir_path,
        &[
            flag("--trust-floor", &platform),
            flag("--plugin-dir", &plugins),
        ],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    assert_eq!(plan["overall"], "passed");
    assert_eq!(stage_json(&plan, "tamper-source")["status"], "accepted");
    let dc = stage_json(&plan, "dircheck");
    assert_eq!(dc["status"], "accepted", "reasons={}", dc["reasons"]);
    let preview = text(dc, "stdout_preview");
    assert!(preview.contains("DIRCHECK_RAN_V1"), "preview={preview}");
    assert!(
        preview.contains("SIBLING_MARKER_42"),
        "sibling marker must be read via dirname($0): preview={preview}"
    );
    let logical = fs::canonicalize(&dircheck).unwrap();
    assert!(
        preview.contains(&logical.display().to_string()),
        "`$0` must equal the logical plugin path {}: preview={preview}",
        logical.display()
    );
    assert!(
        !preview.contains("TAMPERED_SOURCE_RAN"),
        "mid-run source modification must not alter sealed execution: preview={preview}"
    );
}

#[test]
fn r3_scenario_logical_zero_reads_sibling_marker() {
    let tmp = TempDir::new("r3-scenario-zero");
    let platform = write_loose_platform(&tmp);
    let ws = tmp.mkdir("ws");
    let scenario_dir = ws.join("rsi/scenarios");
    fs::create_dir_all(&scenario_dir).unwrap();
    let script = scenario_dir.join("check-web-like.sh");
    fs::write(
        &script,
        b"#!/bin/sh\nreviewed=\"$(dirname \"$0\")/web-dependencies-reviewed\"\n\
          echo \"SCENARIO_ZERO_OK $0\"\ncat \"$reviewed\"\n",
    )
    .unwrap();
    set_executable(&script);
    fs::write(
        scenario_dir.join("web-dependencies-reviewed"),
        b"REVIEWED_MARKER_7\n",
    )
    .unwrap();

    let ir = base_ir(
        "r3-scenario-zero",
        loose_floor(),
        vec![],
        vec![stage(
            "sc",
            "scenario",
            &[],
            &[],
            "none",
            30,
            json!({"kind": "scenario", "path": "rsi/scenarios/check-web-like.sh"}),
            vec![],
        )],
        &["sc"],
    );
    let ir_path = write_ir(&tmp, "scenario-zero.json", &ir);
    let out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let sc = stage_json(&plan, "sc");
    assert_eq!(sc["status"], "accepted", "reasons={}", sc["reasons"]);
    let preview = text(sc, "stdout_preview");
    assert!(preview.contains("SCENARIO_ZERO_OK"), "preview={preview}");
    assert!(preview.contains("REVIEWED_MARKER_7"), "preview={preview}");
    let logical = fs::canonicalize(&script).unwrap();
    assert!(
        preview.contains(&logical.display().to_string()),
        "scenario `$0` must be the logical workspace path {}: preview={preview}",
        logical.display()
    );
}

#[test]
fn r3_sandbox_logical_file_bind_preserves_zero_or_self_skips() {
    if let Some(block) = live_sandbox_block_reason() {
        eprintln!("R3_SANDBOX_ZERO_LIVE_SKIP: bwrap plan blocked on this host: {block}");
        return;
    }
    let tmp = TempDir::new("r3-sb-zero");
    let platform = write_loose_platform(&tmp);
    let ws = tmp.mkdir("ws");
    let scenario_dir = ws.join("rsi/scenarios");
    fs::create_dir_all(&scenario_dir).unwrap();
    let script = scenario_dir.join("check-sb.sh");
    fs::write(
        &script,
        b"#!/bin/sh\necho \"SB_ZERO_OK $0\"\ncat \"$(dirname \"$0\")/marker.txt\"\n",
    )
    .unwrap();
    set_executable(&script);
    fs::write(scenario_dir.join("marker.txt"), b"SB_MARKER_9\n").unwrap();

    let ir = base_ir(
        "r3-sb-zero",
        loose_floor(),
        vec![],
        vec![stage(
            "sb",
            "scenario",
            &[],
            &[],
            "strict",
            60,
            json!({"kind": "scenario", "path": "rsi/scenarios/check-sb.sh"}),
            vec![],
        )],
        &["sb"],
    );
    let ir_path = write_ir(&tmp, "sb-zero.json", &ir);
    let out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let sb = stage_json(&plan, "sb");
    assert_eq!(sb["status"], "accepted", "reasons={}", sb["reasons"]);
    let preview = text(sb, "stdout_preview");
    assert!(preview.contains("SB_ZERO_OK"), "preview={preview}");
    assert!(preview.contains("SB_MARKER_9"), "preview={preview}");
    assert!(
        preview.contains("rsi/scenarios/check-sb.sh"),
        "bwrap `$0` must be the logical path: preview={preview}"
    );
}

#[test]
fn r3_quorum_never_excuses_main_red_or_skipped_dependency() {
    let tmp = TempDir::new("r3-quorum-guard");
    let platform = write_loose_platform(&tmp);

    // Case A: a MainRed member under an otherwise-2/3 accepted quorum is
    // NEVER excused -> pipeline rejected exit 1; the owner q stays Accepted.
    let main_red_script = r#"if [ "$SPAWN_GATE_ATTEMPT" = "1" ]; then exit 0; fi; exit 1"#;
    let stages_a = vec![
        stage(
            "w1",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "w2",
            "scenario",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", main_red_script]),
            vec![json!({"kind": "red_before_green"})],
        ),
        stage(
            "w3",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "q",
            "judge",
            &["w1", "w2", "w3"],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![json!({"kind": "quorum", "required": 2, "stages": ["w1", "w2", "w3"]})],
        ),
    ];
    let ir_a = base_ir(
        "r3-quorum-mainred",
        loose_floor(),
        vec![],
        stages_a,
        &["w1", "w2", "w3", "q"],
    );
    let path_a = write_ir(&tmp, "q-mainred.json", &ir_a);
    let out_a = run_pipeline(&path_a, &[flag("--trust-floor", &platform)]);
    assert_eq!(
        out_a.code, 1,
        "stderr={}\nstdout={}",
        out_a.stderr, out_a.stdout
    );
    let plan_a = parse_json_output(&out_a);
    assert_eq!(plan_a["overall"], "rejected");
    assert_eq!(stage_json(&plan_a, "w2")["status"], "main_red");
    assert_eq!(stage_json(&plan_a, "q")["status"], "accepted");

    // Case B: a quorum member that is SkippedDependency (its own upstream
    // failed) is counted by the accepted owner's tally as non-passing but
    // must NOT be excused at aggregation -> rejected exit 1.
    let stages_b = vec![
        stage(
            "u",
            "build",
            &[],
            &[],
            "none",
            30,
            command_action(&["sh", "-c", "exit 1"]),
            vec![],
        ),
        stage(
            "w1",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "w3",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "m",
            "build",
            &["u"],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        ),
        stage(
            "q",
            "judge",
            &["m", "w1", "w3"],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![json!({"kind": "quorum", "required": 2, "stages": ["m", "w1", "w3"]})],
        ),
    ];
    let ir_b = base_ir(
        "r3-quorum-skipdep",
        loose_floor(),
        vec![],
        stages_b,
        &["u", "w1", "w3", "m", "q"],
    );
    let path_b = write_ir(&tmp, "q-skipdep.json", &ir_b);
    let out_b = run_pipeline(&path_b, &[flag("--trust-floor", &platform)]);
    assert_eq!(
        out_b.code, 1,
        "stderr={}\nstdout={}",
        out_b.stderr, out_b.stdout
    );
    let plan_b = parse_json_output(&out_b);
    assert_eq!(plan_b["overall"], "rejected");
    assert_eq!(stage_json(&plan_b, "m")["status"], "skipped_dependency");
    assert_eq!(stage_json(&plan_b, "q")["status"], "accepted");
}

#[test]
fn r3_quorum_trust_violation_member_never_excused_library() {
    // Library-level teeth for the StageRecord.trust_floor_violation guard:
    // run_pipeline directly (the CLI preflight would reject the whole
    // pipeline first); the weak-sandbox member w2 is a trust rejection with
    // the flag set and an accepted 2/3 quorum owner must not excuse it.
    let tmp = TempDir::new("r3-quorum-trust");
    let ir_value = base_ir(
        "r3-quorum-trust",
        loose_floor(),
        vec![],
        vec![
            stage(
                "w1",
                "build",
                &[],
                &[],
                "strict",
                30,
                builtin_action("pass"),
                vec![],
            ),
            stage(
                "w2",
                "build",
                &[],
                &[],
                "none",
                30,
                builtin_action("pass"),
                vec![],
            ),
            stage(
                "w3",
                "build",
                &[],
                &[],
                "strict",
                30,
                builtin_action("pass"),
                vec![],
            ),
            stage(
                "q",
                "judge",
                &["w1", "w2", "w3"],
                &[],
                "strict",
                30,
                builtin_action("pass"),
                vec![json!({"kind": "quorum", "required": 2, "stages": ["w1", "w2", "w3"]})],
            ),
        ],
        &["w1", "w2", "w3", "q"],
    );
    let ir = parse_built_ir(&ir_value).expect("IR parses");
    let floor = EffectiveTrustFloor {
        protected_paths: vec![],
        min_sandbox: SandboxLevel::Strict,
        require_static_audit: false,
        forbid_empty_tests: false,
        max_timeout_s: 3600,
        protected_path_sources: BTreeSet::new(),
    };
    let registry = PluginRegistry::empty();
    let executor =
        SubprocessStageExecutor::new(PathBuf::from("bwrap"), PathBuf::from("/home/tiger"));
    let baseline = BTreeMap::new();
    let outcome = run_pipeline_kernel(
        &ir,
        &floor,
        &registry,
        &executor,
        &[],
        false,
        &baseline,
        tmp.path(),
    );
    assert_eq!(
        outcome.overall,
        spawn_gate::framework::PipelineOverall::Rejected,
        "trust-violation member must keep the pipeline rejected"
    );
    let value = serde_json::to_value(&outcome).expect("serialize outcome");
    let w2 = stage_json(&value, "w2");
    assert_eq!(w2["status"], "rejected");
    assert_eq!(w2["trust_floor_violation"], true);
    assert_eq!(stage_json(&value, "q")["status"], "accepted");
}

#[test]
fn r3_drain_stalled_descendant_forces_cannot_judge_even_on_leader_exit_zero() {
    let tmp = TempDir::new("r3-drain-stall");
    let platform = write_loose_platform(&tmp);
    // The leader exits 0 immediately, but a setsid-detached grandchild escapes
    // the process-group kill and keeps the pipe write end open past the bounded
    // drain grace. The stage must be CannotJudge/timed_out despite exit 0.
    let script = "echo DRAIN_MARKER; /usr/bin/setsid sh -c 'exec sleep 30' & echo LEADER_DONE";
    let ir = base_ir(
        "r3-drain-stall",
        loose_floor(),
        vec![],
        vec![stage(
            "slow",
            "build",
            &[],
            &[],
            "none",
            10,
            command_action(&["sh", "-c", script]),
            vec![],
        )],
        &["slow"],
    );
    let ir_path = write_ir(&tmp, "drain-stall.json", &ir);
    let started = std::time::Instant::now();
    let out = run_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
    let elapsed = started.elapsed();
    assert_eq!(out.code, 6, "stderr={}\nstdout={}", out.stderr, out.stdout);
    assert!(
        elapsed.as_secs_f64() < 6.0,
        "drain-stall bound violated: {elapsed:?}"
    );
    let plan = parse_json_output(&out);
    let slow = stage_json(&plan, "slow");
    assert_eq!(slow["status"], "cannot_judge");
    assert_eq!(slow["timed_out"], true);
    // The leader's own exit code was 0 — the host fault comes from the stall.
    assert_eq!(slow["exit_code"], 0);
    assert_eq!(slow["attempts"][0]["timed_out"], true);
    assert!(
        text(slow, "stdout_preview").contains("DRAIN_MARKER"),
        "preview={}",
        slow["stdout_preview"]
    );
}

#[test]
fn r3_sandbox_wrapper_startup_failure_classified_host_fault() {
    let tmp = TempDir::new("r3-wrapper-fault");
    let platform = write_loose_platform(&tmp);
    let ws = tmp.mkdir("ws");
    // Fake bwrap launcher: emits a wrapper diagnostic and exits 1 before the
    // guest command runs.
    let fake_bwrap = tmp.write_str(
        "fake-bwrap.sh",
        "#!/bin/sh\necho 'bwrap: simulated wrapper startup failure before guest' >&2\nexit 1\n",
    );
    set_executable(&fake_bwrap);

    let ir = base_ir(
        "r3-wrapper-fault",
        loose_floor(),
        vec![],
        vec![stage(
            "w",
            "build",
            &[],
            &[],
            "strict",
            10,
            command_action(&["sh", "-c", "echo GUEST_MUST_NOT_RUN"]),
            vec![],
        )],
        &["w"],
    );
    let ir_path = write_ir(&tmp, "wrapper-fault.json", &ir);
    let out = run_pipeline_env(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
        &[("SPAWN_GATE_BWRAP", &fake_bwrap.display().to_string())],
    );
    assert_eq!(out.code, 6, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let w = stage_json(&plan, "w");
    assert_eq!(w["status"], "cannot_judge");
    let reasons = w["reasons"].as_array().unwrap();
    assert!(
        reasons.iter().any(|r| {
            r["verdict"] == "cannot_judge"
                && (r["combinator"] == "host_fault" || r["combinator"] == "executor")
        }),
        "reasons={}",
        w["reasons"]
    );
}

#[test]
fn r3_exit_six_with_passing_metric_guard_is_still_cannot_judge() {
    let tmp = TempDir::new("r3-exit6-metric");
    let platform = write_loose_platform(&tmp);
    // The script emits a perfectly passing metric but exits 6 (kernel
    // cannot-judge class); the host-fault boundary must dominate the guard.
    let script = "echo 'METRIC r3_m 1'; exit 6";
    let ir = base_ir(
        "r3-exit6-metric",
        loose_floor(),
        vec![],
        vec![stage(
            "m",
            "benchmark",
            &[],
            &[],
            "none",
            10,
            command_action(&["sh", "-c", script]),
            vec![guard("r3_m", "le", 10.0)],
        )],
        &["m"],
    );
    let ir_path = write_ir(&tmp, "exit6-metric.json", &ir);
    let out = run_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
    assert_eq!(out.code, 6, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let m = stage_json(&plan, "m");
    assert_eq!(m["status"], "cannot_judge");
    assert!(
        m["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| { r["combinator"] == "host_fault" && r["verdict"] == "cannot_judge" }),
        "reasons={}",
        m["reasons"]
    );
}

// ---------------------------------------------------------------------------
// Round 4 (PR #477 R4): Codex R3 P1 fixes + exact PR #476 R4 http_judge parity
// ---------------------------------------------------------------------------

#[test]
fn r4_http_judge_r4_parity_cli() {
    let tmp = TempDir::new("r4-http-parity");
    let platform = write_loose_platform(&tmp);

    // Fix 1: exact parity with PR #476 R4 `http_judge` validation. Every one
    // of these spellings (trailing-dot numeric roots, exact per-label numeric
    // components, inet_aton obfuscations, IPv6 mapped/compat + bracket dot)
    // must fail at IR parse with the stable entrypoint field diagnostic rc2.
    let reject_endpoints = [
        "http://192.0.2.10./judge",
        "http://127.0.0.1./judge",
        "http://0300.0000.0002.0012./judge",
        "http://judge.123/judge",
        "http://foo.0x1/judge",
        "http://3221225994/judge",
        "http://0300.0000.0002.0012/judge",
        "http://0xc000020a/judge",
        "http://[::1]./judge",
        "http://[::ffff:192.0.2.10]/judge",
        "http://[::192.0.2.10]/judge",
    ];
    for (idx, endpoint) in reject_endpoints.iter().enumerate() {
        let ir = plugin_pipeline_ir(
            &format!("r4-ssrf-bad-{idx}"),
            &[plugin_def("judge", "http_judge", endpoint, None)],
            &[plugin_stage("j", "judge", &[], vec![])],
            &["j"],
        );
        let ir_path = write_ir(&tmp, &format!("r4-ssrf-bad-{idx}.json"), &ir);
        let out = plan_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
        assert_eq!(
            out.code, 2,
            "R4 parity: {endpoint} must be rejected at IR validation: stderr={}",
            out.stderr
        );
        assert!(
            out.stderr
                .contains("invalid field `plugins.judge.entrypoint`"),
            "R4 parity: {endpoint} must carry the entrypoint field diagnostic: stderr={}",
            out.stderr
        );
    }

    // The mandated DNS/FQDN spellings — ordinary hex-ish labels that are NOT
    // numeric under the exact per-label rule, a root dot on a real DNS name,
    // and `0x`-prefixed labels whose remainder is not all-hex — must pass IR
    // validation and plan successfully (rc0).
    let accept_endpoints = [
        "https://abc1.cafe/judge",
        "https://dead1.beef/judge",
        "https://judge.spawn.internal./v1/ok",
        "https://judge.0xteam./v1/ok",
        "https://0xjudge/v1/ok",
    ];
    for (idx, endpoint) in accept_endpoints.iter().enumerate() {
        let ir = plugin_pipeline_ir(
            &format!("r4-ssrf-ok-{idx}"),
            &[plugin_def("judge", "http_judge", endpoint, None)],
            &[plugin_stage("j", "judge", &[], vec![])],
            &["j"],
        );
        let ir_path = write_ir(&tmp, &format!("r4-ssrf-ok-{idx}.json"), &ir);
        let out = plan_pipeline(&ir_path, &[flag("--trust-floor", &platform)]);
        assert_eq!(
            out.code, 0,
            "R4 parity: {endpoint} must be accepted as a DNS/FQDN judge: stderr={}\nstdout={}",
            out.stderr, out.stdout
        );
    }
}

#[test]
fn r4_terminal_cache_guard_components_fail_static_audit() {
    let tmp = TempDir::new("r4-terminal-guard");
    let platform = write_loose_platform(&tmp);
    let bare_floor = floor_json("none", false, false, 3600, &[]);
    let ir = base_ir(
        "r4-terminal-guards",
        bare_floor,
        vec![],
        vec![stage(
            "audit",
            "static_audit",
            &[],
            &[],
            "none",
            30,
            builtin_action("static_audit"),
            vec![],
        )],
        &["audit"],
    );
    let ir_path = write_ir(&tmp, "terminal-guards.json", &ir);

    // Fix 2: the build/cache guards match the directory component at EVERY
    // normalized depth INCLUDING the terminal component itself. Each spelling
    // must produce the same static_audit rejection (rc1 / stage rejected) and
    // echo the matched path, exactly like a path beneath the tree.
    let cases: [(&str, &[u8]); 6] = [
        ("nested-cargo", b"nested/.cargo\0"),
        ("nested-target", b"nested/target\0"),
        ("nested-node-modules", b"nested/node_modules\0"),
        ("terminal-cargo", b".cargo\0"),
        ("terminal-target", b"target\0"),
        ("terminal-node-modules", b"node_modules\0"),
    ];
    for (label, bytes) in cases {
        let changed = tmp.write_bytes(&format!("{label}.nul"), bytes);
        let out = run_pipeline(
            &ir_path,
            &[
                flag("--trust-floor", &platform),
                flag("--changed-nul", &changed),
            ],
        );
        assert_eq!(
            out.code, 1,
            "{label}: terminal guard must reject rc1: stderr={}\nstdout={}",
            out.stderr, out.stdout
        );
        let plan = parse_json_output(&out);
        let audit = stage_json(&plan, "audit");
        assert_eq!(audit["status"], "rejected", "{label}: stage={audit}");
        let echoed = String::from_utf8_lossy(bytes)
            .trim_end_matches('\0')
            .to_string();
        let preview = text(audit, "stdout_preview");
        assert!(
            preview.contains(&echoed),
            "{label}: audit preview must echo the matched terminal path `{echoed}`: preview={preview}"
        );
    }
}

#[test]
fn r4_duplicate_scenario_stages_share_sealed_snapshot() {
    let tmp = TempDir::new("r4-dup-scenario");
    let platform = write_loose_platform(&tmp);
    let ws = tmp.mkdir("ws");
    let shared = ws.join("scripts/shared.sh");
    fs::create_dir_all(shared.parent().unwrap()).unwrap();
    fs::write(&shared, b"#!/bin/sh\necho SHARED_SCENARIO_RAN\n").unwrap();
    set_executable(&shared);

    // Fix 5: two stages reference the EXACT same scenario source. The vault
    // dedups sealed entries by (canonical source path, SHA-256) and reuses the
    // SealedRef instead of a second `create_new` AlreadyExists failure; both
    // stages must run the sealed bytes and pass.
    let scenario_action = json!({"kind": "scenario", "path": "scripts/shared.sh"});
    let ir = base_ir(
        "r4-dup-scenario",
        loose_floor(),
        vec![],
        vec![
            stage(
                "a",
                "scenario",
                &[],
                &[],
                "none",
                30,
                scenario_action.clone(),
                vec![],
            ),
            stage(
                "b",
                "scenario",
                &["a"],
                &[],
                "none",
                30,
                scenario_action,
                vec![],
            ),
        ],
        &["a", "b"],
    );
    let ir_path = write_ir(&tmp, "dup-scenario.json", &ir);
    let out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    assert_eq!(plan["overall"], "passed", "plan={plan}");
    for id in ["a", "b"] {
        let st = stage_json(&plan, id);
        assert_eq!(st["status"], "accepted", "{id}: reasons={}", st["reasons"]);
        let preview = text(st, "stdout_preview");
        assert!(
            preview.contains("SHARED_SCENARIO_RAN"),
            "{id}: preview={preview}"
        );
    }
}

#[test]
fn r4_empty_cache_inputs_skips_walk_past_chmod000() {
    let tmp = TempDir::new("r4-empty-cache");
    let platform = write_loose_platform(&tmp);
    let ws = tmp.mkdir("ws");
    let locked = ws.join("locked-dir");
    fs::create_dir_all(&locked).unwrap();
    fs::write(locked.join("secret.txt"), b"x").unwrap();
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
    // Root bypasses DAC; skip the teeth on root hosts (same convention as the
    // R3 cache-walk fail-closed test).
    if fs::read_dir(&locked).is_ok() {
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();
        eprintln!("R4_EMPTY_CACHE_SKIP: running as root; mode-000 dir does not block read_dir");
        return;
    }

    // Fix 6: the `stage()` helper defaults `cache_inputs` to `[]`. The explicit
    // empty contract must return the deterministic empty cache key immediately
    // and NEVER walk the workspace tree, so the unrelated chmod-000 directory
    // cannot fail the stage.
    let ir = base_ir(
        "r4-empty-cache",
        loose_floor(),
        vec![],
        vec![stage(
            "s",
            "build",
            &[],
            &[],
            "none",
            30,
            builtin_action("pass"),
            vec![],
        )],
        &["s"],
    );
    let ir_path = write_ir(&tmp, "empty-cache.json", &ir);
    let out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    // The subprocess has exited; restore DAC before any assertion so TempDir
    // cleanup can remove the tree even if an assertion panics.
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();

    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let s = stage_json(&plan, "s");
    assert_eq!(s["status"], "accepted", "reasons={}", s["reasons"]);
}

#[test]
fn r4_sh_x_shebang_logical_zero_sibling_marker() {
    let tmp = TempDir::new("r4-sh-x-shebang");
    let platform = write_loose_platform(&tmp);
    let ws = tmp.mkdir("ws");
    let scripts = ws.join("scripts");
    fs::create_dir_all(&scripts).unwrap();
    // Fix 9: the standard POSIX single-letter flag `-x` on the shebang must be
    // accepted and forwarded through the dot-trampoline while `$0` remains the
    // logical scenario path, so `$(dirname "$0")` resolves the sibling marker.
    let check = scripts.join("check-x.sh");
    fs::write(
        &check,
        b"#!/bin/sh -x\nmarker=\"$(dirname \"$0\")/marker.txt\"\necho SH_X_FLAG_RAN\ncat \"$marker\"\n",
    )
    .unwrap();
    set_executable(&check);
    fs::write(scripts.join("marker.txt"), b"SH_X_MARKER_OK\n").unwrap();

    let ir = base_ir(
        "r4-sh-x",
        loose_floor(),
        vec![],
        vec![stage(
            "x",
            "scenario",
            &[],
            &[],
            "none",
            30,
            json!({"kind": "scenario", "path": "scripts/check-x.sh"}),
            vec![],
        )],
        &["x"],
    );
    let ir_path = write_ir(&tmp, "sh-x.json", &ir);
    let out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let x = stage_json(&plan, "x");
    assert_eq!(x["status"], "accepted", "reasons={}", x["reasons"]);
    let preview = text(x, "stdout_preview");
    assert!(preview.contains("SH_X_FLAG_RAN"), "preview={preview}");
    assert!(
        preview.contains("SH_X_MARKER_OK"),
        "`#!/bin/sh -x` must preserve logical `$0` and read the sibling marker: preview={preview}"
    );
}

#[test]
fn r4_wrapper_host_fault_with_empty_tests_floor_records_finding() {
    let tmp = TempDir::new("r4-wrapper-empty-tests");
    let empty_tests_floor = floor_json("none", false, true, 3600, &[]);
    let platform = write_json_file(&tmp, "platform-empty-tests.json", &empty_tests_floor);
    let ws = tmp.mkdir("ws");
    // Fake bwrap launcher: emits a wrapper diagnostic and exits 1 before the
    // guest command runs (same teeth as the R3 wrapper test).
    let fake_bwrap = tmp.write_str(
        "fake-bwrap-r4.sh",
        "#!/bin/sh\necho 'bwrap: simulated wrapper startup failure before guest' >&2\nexit 1\n",
    );
    set_executable(&fake_bwrap);

    // Fix 7: a wrapper pre-guest failure is an executor host fault and must NOT
    // count as a real verification attempt for `forbid_empty_tests`. The stage
    // settles CannotJudge (rc6; the host fault dominates aggregation) while the
    // post-exec floor enforcement records `empty_tests_forbidden`.
    let ir = base_ir(
        "r4-wrapper-empty-tests",
        empty_tests_floor,
        vec![],
        vec![stage(
            "w",
            "judge",
            &[],
            &[],
            "strict",
            10,
            command_action(&["sh", "-c", "echo GUEST_MUST_NOT_RUN"]),
            vec![],
        )],
        &["w"],
    );
    let ir_path = write_ir(&tmp, "wrapper-empty.json", &ir);
    let out = run_pipeline_env(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
        &[("SPAWN_GATE_BWRAP", &fake_bwrap.display().to_string())],
    );
    assert_eq!(out.code, 6, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    let findings = plan["floor_enforcement"]
        .as_array()
        .unwrap_or_else(|| panic!("floor_enforcement must be an array: {plan}"));
    assert!(
        findings
            .iter()
            .any(|f| f.as_str().unwrap_or("").contains("empty_tests_forbidden")),
        "host-fault-only judge attempt must trip empty_tests_forbidden: {findings:?}"
    );
    let w = stage_json(&plan, "w");
    assert_eq!(w["status"], "cannot_judge");
    // The pre-guest sandbox failure is recorded in one of two wire shapes:
    //  * an `executor` reason with zero attempts when sandbox PLANNING fails
    //    before spawn (on this N252 host the FHS mount-tree socket audit hits
    //    the known unreadable `/usr/local/tao/agent` block first, so the fake
    //    wrapper is never reached); or
    //  * a `host_fault` AttemptRecord (combinator `host_fault`) when the fake
    //    wrapper's `bwrap:` diagnostic is captured and the narrowed detector
    //    flags it.
    // In BOTH shapes Fix 7's invariant holds: no attempt counts as a real guest
    // execution, which is exactly why the `empty_tests_forbidden` finding above
    // is recorded. The detector's narrow prefix/exit-0 rules are unit-tested
    // directly in `framework::plugin::tests`.
    let attempts = w["attempts"].as_array().unwrap();
    let has_real_guest_attempt = attempts
        .iter()
        .any(|a| a["host_fault"] == false && a["timed_out"] == false);
    assert!(
        !has_real_guest_attempt,
        "a pre-guest wrapper/launch fault must never look like a real guest attempt: {attempts:?}"
    );
    let reasons = w["reasons"].as_array().unwrap();
    assert!(
        reasons.iter().any(|r| {
            r["verdict"] == "cannot_judge"
                && (r["combinator"] == "executor" || r["combinator"] == "host_fault")
        }),
        "reasons={}",
        w["reasons"]
    );
}

// ---------------------------------------------------------------------------
// Round 5 surgical fixes: shebang `-n` false-green, alias dedup logical path,
// sealed-ref FIFO pre-open, post-read identity, marker line anchor.
// ---------------------------------------------------------------------------

#[test]
fn r5_alias_dedup_preserves_caller_logical_path_for_sibling_reads() {
    let tmp = TempDir::new("r5-alias-logical");
    let platform = write_loose_platform(&tmp);
    let ws = tmp.mkdir("ws");

    // One shared physical target script reads a sibling relative to `$0`.
    let shared_dir = ws.join("shared");
    fs::create_dir_all(&shared_dir).unwrap();
    let target = shared_dir.join("target.sh");
    fs::write(
        &target,
        b"#!/bin/sh\nsib=\"$(dirname \"$0\")/sibling.txt\"\n\
          printf 'ALIAS_SIBLING_READ=%s\\n' \"$(cat \"$sib\")\"\n",
    )
    .unwrap();
    set_executable(&target);

    // Two confined aliases in distinct logical directories, each with its own
    // sibling file. Both symlinks resolve to the same canonical target, so
    // the scenario vault dedups them to one sealed inode.
    let dir_a = ws.join("dir_a");
    let dir_b = ws.join("dir_b");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();
    fs::write(dir_a.join("sibling.txt"), b"SIBLING_FROM_DIR_A\n").unwrap();
    fs::write(dir_b.join("sibling.txt"), b"SIBLING_FROM_DIR_B\n").unwrap();
    std::os::unix::fs::symlink("../shared/target.sh", dir_a.join("run.sh")).unwrap();
    std::os::unix::fs::symlink("../shared/target.sh", dir_b.join("run.sh")).unwrap();

    let ir = base_ir(
        "r5-alias-dedup-logical",
        loose_floor(),
        vec![],
        vec![
            stage(
                "alias-a",
                "scenario",
                &[],
                &[],
                "none",
                30,
                json!({"kind": "scenario", "path": "dir_a/run.sh"}),
                vec![],
            ),
            stage(
                "alias-b",
                "scenario",
                &[],
                &[],
                "none",
                30,
                json!({"kind": "scenario", "path": "dir_b/run.sh"}),
                vec![],
            ),
        ],
        &["alias-a", "alias-b"],
    );
    let ir_path = write_ir(&tmp, "r5-alias.json", &ir);

    let out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_eq!(out.code, 0, "stderr={}\nstdout={}", out.stderr, out.stdout);
    let plan = parse_json_output(&out);
    assert_eq!(plan["overall"], "passed", "plan={plan}");

    let stage_a = stage_json(&plan, "alias-a");
    assert_eq!(stage_a["status"], "accepted", "stage_a={stage_a}");
    let preview_a = text(stage_a, "stdout_preview");
    assert!(
        preview_a.contains("ALIAS_SIBLING_READ=SIBLING_FROM_DIR_A"),
        "Stage A must read dir_a/sibling.txt via its own logical $0; preview={preview_a}"
    );
    assert!(
        !preview_a.contains("SIBLING_FROM_DIR_B"),
        "Stage A must not read dir_b's sibling; preview={preview_a}"
    );

    let stage_b = stage_json(&plan, "alias-b");
    assert_eq!(stage_b["status"], "accepted", "stage_b={stage_b}");
    let preview_b = text(stage_b, "stdout_preview");
    assert!(
        preview_b.contains("ALIAS_SIBLING_READ=SIBLING_FROM_DIR_B"),
        "Stage B must read dir_b/sibling.txt via its own logical $0 after dedup; \
         preview={preview_b}"
    );
    assert!(
        !preview_b.contains("SIBLING_FROM_DIR_A"),
        "Stage B must not inherit the first caller's dir_a logical path; preview={preview_b}"
    );
}

#[test]
fn r5_sh_n_syntax_invalid_scenario_never_false_greens() {
    let tmp = TempDir::new("r5-sh-n-syntax");
    // Round 5 Fix 1 is exercised under a floor that forbids empty tests.
    let floor = floor_json("none", false, true, 30, &[]);
    let platform = write_json_file(&tmp, "platform-r5-n.json", &floor);
    let ws = tmp.mkdir("ws");

    // A `#!/bin/sh -n` script with a genuine syntax error (unterminated if).
    // After the R5 allowlist fix the parser rejects `-n` for the dot
    // trampoline and the sealed snapshot is executed directly, so the kernel
    // runs `/bin/sh -n <snapshot>` which reports the syntax error and exits 2.
    // Before the fix the `-n` flag was forwarded to the outer trampoline; the
    // parser unit test pins the allowlist change, while this E2E pins the
    // end-to-end fail-closed property for the syntax-invalid case.
    let scenario = ws.join("syntax-bad-n.sh");
    fs::write(
        &scenario,
        b"#!/bin/sh -n\nif true; then\n  echo R5_N_BODY_MUST_NOT_RUN\n",
    )
    .unwrap();
    set_executable(&scenario);

    let ir = base_ir(
        "r5-sh-n-syntax-invalid",
        floor,
        vec![],
        vec![stage(
            "n-bad",
            "scenario",
            &[],
            &[],
            "none",
            30,
            json!({"kind": "scenario", "path": "syntax-bad-n.sh"}),
            vec![],
        )],
        &["n-bad"],
    );
    let ir_path = write_ir(&tmp, "r5-sh-n.json", &ir);

    let out = run_pipeline(
        &ir_path,
        &[flag("--trust-floor", &platform), flag("--workspace", &ws)],
    );
    assert_ne!(
        out.code, 0,
        "syntax-invalid `#!/bin/sh -n` scenario must not exit the pipeline green; \
         stdout={}",
        out.stdout
    );
    assert_eq!(
        out.code, 1,
        "rejected pipeline maps to rc1; stderr={}",
        out.stderr
    );
    let plan = parse_json_output(&out);
    assert_eq!(plan["overall"], "rejected", "plan={plan}");
    let stage = stage_json(&plan, "n-bad");
    assert_ne!(
        stage["status"], "accepted",
        "syntax-invalid `-n` scenario must never be Accepted; stage={stage}"
    );
    assert_eq!(stage["status"], "rejected", "stage={stage}");
    let stderr_preview = text(stage, "stderr_preview");
    assert!(
        stderr_preview.contains("Syntax error"),
        "the sealed `/bin/sh -n` run must surface the dash syntax error; \
         stderr_preview={stderr_preview}"
    );
    let stdout_preview = text(stage, "stdout_preview");
    assert!(
        !stdout_preview.contains("R5_N_BODY_MUST_NOT_RUN"),
        "the broken script body must not execute; stdout_preview={stdout_preview}"
    );
    // The genuine guest attempt satisfies forbid_empty_tests (it really ran
    // and produced a parse failure), so no empty_tests_forbidden finding is
    // expected; the rejection is the red stage itself.
    let findings = plan["floor_enforcement"].as_array();
    assert!(
        findings.is_none_or(|fs| !fs
            .iter()
            .any(|f| f.as_str().unwrap_or("").contains("empty_tests_forbidden"))),
        "a real syntax-failing guest attempt is not an empty test set: {findings:?}"
    );
}
