//! P1 fact-contract parity regression for PR #473 Round 2.
//!
//! The production reader of every `run --spec` terminal line lives in
//! `spawn-cli`'s private binary module (`crates/spawn-cli/src/gate/`):
//! `facts::no_room`, `facts::host_fact` with its `validator_defect` /
//! `host_fault` / `main_red` / `cannot_judge` readers, `decision::decide`
//! exit gating, `names::{is_check_name,is_scenario_name,script_names}`,
//! `failure::SandboxTree::parse` and `disagree::base_disagrees`. That crate
//! is a bin-only crate with a private `mod gate`, so this test carries a
//! line-faithful port of those rules and drives the REAL `run_gate` state
//! machine (with a self-contained scripted executor) across every terminal
//! outcome the engine can emit.
//!
//! The central assertion of every matrix case is that the serialized fact
//! line classifies under the ported reader exactly as the typed `GateFact`
//! variant and exit code imply — i.e. no engine terminal degrades to
//! `Aborted` in the real integrator because its JSON shape violates the
//! v1 contract (the R1 P1-3/P1-4 defects: evidence-less `no_room` and
//! `on:"candidate"` host faults). The raw-shape controls at the end pin the
//! port's teeth against the exact invalid shapes the R1 review found.

#![allow(missing_docs)]
// The three matrix tests are deliberately long table-driven walks of every
// engine terminal; splitting them would scatter the parity assertions.
#![allow(clippy::too_many_lines)]

use std::collections::{BTreeMap, VecDeque};

use serde_json::Value;
use spawn_gate::{
    BaseCacheResult, CacheFingerprints, GateFact, GateRequest, RunOutcome, RunTree,
    ScenarioExecutor, ScenarioHeader, ScenarioKind, ScenarioSpec, VerdictKind, gate_base_cache_key,
    run_gate,
};

// ---------------------------------------------------------------------------
// Scripted executor (self-contained copy of the gate_engine harness: each
// `(tree, scenario)` key gets FIFO code/stdout/stderr/error queues and every
// invocation is recorded).
// ---------------------------------------------------------------------------

struct ScriptedExec {
    replies: BTreeMap<(bool, String), VecDeque<i32>>,
    stdouts: BTreeMap<(bool, String), VecDeque<String>>,
    errors: BTreeMap<(bool, String), VecDeque<String>>,
    calls: Vec<(bool, String)>,
}

impl ScriptedExec {
    fn new() -> Self {
        Self {
            replies: BTreeMap::new(),
            stdouts: BTreeMap::new(),
            errors: BTreeMap::new(),
            calls: Vec::new(),
        }
    }

    fn push(&mut self, tree: RunTree, scenario: &str, code: i32, stdout: &str) {
        let key = (matches!(tree, RunTree::Candidate), scenario.to_string());
        self.replies.entry(key.clone()).or_default().push_back(code);
        self.stdouts
            .entry(key)
            .or_default()
            .push_back(stdout.to_string());
    }

    fn push_error(&mut self, tree: RunTree, scenario: &str, message: &str) {
        let key = (matches!(tree, RunTree::Candidate), scenario.to_string());
        self.errors
            .entry(key)
            .or_default()
            .push_back(message.to_string());
    }
}

impl ScenarioExecutor for ScriptedExec {
    fn run(&mut self, tree: RunTree, scenario: &str) -> Result<RunOutcome, String> {
        let key = (matches!(tree, RunTree::Candidate), scenario.to_string());
        self.calls.push(key.clone());
        if let Some(queue) = self.errors.get_mut(&key)
            && let Some(message) = queue.pop_front()
        {
            return Err(message);
        }
        let code = self
            .replies
            .get_mut(&key)
            .and_then(VecDeque::pop_front)
            .unwrap_or(0);
        let stdout = self
            .stdouts
            .get_mut(&key)
            .and_then(VecDeque::pop_front)
            .unwrap_or_default();
        Ok(RunOutcome {
            exit_code: code,
            stdout,
            stderr: String::new(),
            duration_ms: 12,
        })
    }
}

// ---------------------------------------------------------------------------
// Request builders (mirror gate_engine's canonical base request).
// ---------------------------------------------------------------------------

const BASE_SHA: &str = "1111111111111111111111111111111111111111";
const CAND_SHA: &str = "2222222222222222222222222222222222222222";
const PROTECTED_RULES: &str = "rsi/\nscripts/\nweb/\n!web/src/\n!web/test/\nrust-toolchain.toml\n";

fn spec(name: &str, kind: ScenarioKind) -> ScenarioSpec {
    ScenarioSpec {
        name: name.to_string(),
        kind,
        header: ScenarioHeader::default(),
        quarantined: false,
    }
}

fn request(
    task: Option<ScenarioSpec>,
    regressions: Vec<ScenarioSpec>,
    base_check: Option<&str>,
) -> GateRequest {
    GateRequest {
        base_commit: BASE_SHA.to_string(),
        candidate_commit: CAND_SHA.to_string(),
        protected_rules_text: Some(PROTECTED_RULES.to_string()),
        changed_paths: vec![
            "crates/spawn-core/src/lib.rs".to_string(),
            "web/src/App.tsx".to_string(),
        ],
        cargo_manifests: Vec::new(),
        rust_sources: Vec::new(),
        task_scenario: task,
        regression_scenarios: regressions,
        base_cache: BTreeMap::new(),
        cache_fingerprints: CacheFingerprints::default(),
        base_check: base_check.map(str::to_string),
    }
}

/// Task-only request driving the `180.sh` task matrix.
fn task_req() -> GateRequest {
    request(Some(spec("180.sh", ScenarioKind::Task)), Vec::new(), None)
}

/// Single Check scenario request (the name is configurable so the main_red
/// terminal can use a production-realistic `check-<name>.sh` file name).
fn check_req(name: &str, base_check: Option<&str>) -> GateRequest {
    request(None, vec![spec(name, ScenarioKind::Check)], base_check)
}

/// Single Objective scenario request (`001.sh`, uncached base classification).
fn objective_req(name: &str) -> GateRequest {
    request(None, vec![spec(name, ScenarioKind::Objective)], None)
}

/// Objective request whose full-key base cache records `Solved` (the base
/// passed and the candidate flow still runs) or `Unsolved` (reused, zero
/// calls).
fn cached_objective_req(name: &str, result: BaseCacheResult) -> GateRequest {
    let mut req = objective_req(name);
    req.cache_fingerprints = CacheFingerprints {
        gate_key: "test-gate-key".to_string(),
        toolchain_key: "test-toolchain".to_string(),
        scenarios_key: "test-scenarios".to_string(),
        binds_key: "test-binds".to_string(),
        scenario_bytes: BTreeMap::from([(name.to_string(), b"#!/bin/sh\nexit 0\n".to_vec())]),
        runs_alone: BTreeMap::new(),
        depends_on: BTreeMap::new(),
    };
    let key = gate_base_cache_key(&req, name);
    req.base_cache.insert(key, result);
    req
}

// ---------------------------------------------------------------------------
// Faithful port of spawn-cli's gate reader contract.
// ---------------------------------------------------------------------------

/// The `decide` outcome class a real `spawn` integrator would record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    NoRoom,
    BaseDisagrees,
    ValidatorDefect,
    HostFault,
    MainRed,
    CannotJudge,
    Accepted,
    Rejected,
    Aborted,
}

/// Port of `gate/names.rs::is_check_name`.
fn is_check_name(name: &str) -> bool {
    name.strip_prefix("check-")
        .and_then(|rest| rest.strip_suffix(".sh"))
        .is_some_and(|stem| !stem.is_empty())
        && name.len() <= 100
        && !name.contains('/')
}

/// Port of `gate/names.rs::is_scenario_name`.
fn is_scenario_name(name: &str) -> bool {
    name.strip_suffix(".sh").is_some_and(|stem| {
        !stem.is_empty()
            && stem
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    }) && name.len() <= 100
        && !is_check_name(name)
}

/// Port of `gate/failure.rs::SandboxTree::parse`.
fn parse_tree(text: &str) -> Option<&'static str> {
    match text {
        "candidate" => Some("candidate"),
        "base" => Some("base"),
        "gate" => Some("gate"),
        _ => None,
    }
}

/// Port of `gate/names.rs::script_names`.
fn script_names(value: &Value, key: &str) -> Vec<String> {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(|names| {
            names
                .iter()
                .filter_map(Value::as_str)
                .filter(|name| is_scenario_name(name) || is_check_name(name))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Port of `gate/facts.rs::no_room`: returns the accepted shortfall shape.
fn port_no_room(file: &str) -> Option<&'static str> {
    let line = file.trim();
    if line.contains('\n') {
        return None;
    }
    let value: Value = serde_json::from_str(line).ok()?;
    if value.get("no_room").and_then(Value::as_bool) != Some(true) || value.get("verdict").is_some()
    {
        return None;
    }
    if value.get("check").and_then(Value::as_str) == Some("host scenario slot") {
        value.get("waited_ms")?.as_u64()?;
        value.get("budget")?.as_u64()?;
        return Some("slot");
    }
    value.get("free_kb")?.as_u64()?;
    value.get("min_gb")?.as_u64()?;
    let tmpdir = value.get("tmpdir")?.as_str()?;
    (!tmpdir.is_empty()).then_some("disk")
}

/// Port of `gate/facts.rs::host_fact` precedence
/// (`validator_defect` -> `host_fault` -> `main_red` -> `cannot_judge`).
fn port_host_fact_class(file: &str) -> Option<Class> {
    let line = file.trim();
    if line.contains('\n') {
        return None;
    }
    let value: Value = serde_json::from_str(line).ok()?;

    // validator_defect (facts.rs::validator_defect)
    if value.get("host_fault").and_then(Value::as_bool) == Some(true)
        && value.get("verdict").is_none()
        && value.get("on").and_then(Value::as_str) == Some("candidate and base")
        && value.get("evidence").and_then(Value::as_str) == Some("validator_defect")
        && !script_names(&value, "validator_defects").is_empty()
        && value
            .get("scenario")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
    {
        return Some(Class::ValidatorDefect);
    }

    // host_fault (facts.rs::host_fault) + main_red (facts.rs::main_red)
    if value.get("host_fault").and_then(Value::as_bool) == Some(true)
        && value.get("verdict").is_none()
        && let Some(scenario) = value
            .get("scenario")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    {
        let tree = value
            .get("tree")
            .and_then(Value::as_str)
            .and_then(parse_tree);
        let on = value.get("on").and_then(Value::as_str);
        let on_valid = match on {
            Some("base" | "candidate and base") => true,
            Some("sandbox") => {
                value.get("evidence").and_then(Value::as_str) == Some("sandbox_never_started")
                    && tree.is_some()
            }
            Some("test server") => {
                value.get("evidence").and_then(Value::as_str) == Some("test_server_never_started")
                    && matches!(tree, Some("gate" | "candidate"))
            }
            _ => false,
        };
        if on_valid {
            return Some(Class::HostFault);
        }
        if on == Some("main")
            && is_check_name(scenario)
            && value
                .get("failures")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter().any(|failure| {
                        failure
                            .get("test")
                            .and_then(Value::as_str)
                            .is_some_and(|test| !test.trim().is_empty())
                    })
                })
        {
            return Some(Class::MainRed);
        }
    }

    // cannot_judge (facts.rs::cannot_judge)
    if value.get("cannot_judge").and_then(Value::as_bool) == Some(true)
        && value.get("verdict").is_none()
        && value
            .get("scenario")
            .and_then(Value::as_str)
            .is_some_and(|scenario| {
                !scenario.is_empty() && !scenario.contains(|c: char| c.is_whitespace() || c == '|')
            })
    {
        return Some(Class::CannotJudge);
    }

    None
}

/// Port of `gate/disagree.rs::base_disagrees` tail parser.
fn port_base_disagrees(stdout: &str) -> bool {
    const BASE_RUNS_LINE: &str = "| base runs:";
    const GATE_TIME_LINE: &str = "| gate time:";
    const BASE_EXITED_TAIL: &str = " exited 1, then 0 on the base";
    const BASE_EXITED_SAID: &str = ": a harness error, not a verdict; the gate aborts";
    const BASE_STAGE_HEAD: &str = "| stage gate aborted ";
    const BASE_STAGE_SAID: &str = " again (unsolved needs two runs that agree)";

    let mut lines: Vec<&str> = stdout.lines().collect();
    while lines.last().is_some_and(|line| line.trim().is_empty()) {
        lines.pop();
    }
    while let Some(line) = lines.last() {
        if line.starts_with(BASE_RUNS_LINE) || line.starts_with(GATE_TIME_LINE) {
            lines.pop();
        } else {
            break;
        }
    }
    let Some(stage) = lines.pop() else {
        return false;
    };
    let Some(exited) = lines.pop() else {
        return false;
    };
    let Some(name) = exited
        .strip_prefix("| ")
        .and_then(|s| s.strip_suffix(BASE_EXITED_SAID))
        .and_then(|s| s.strip_suffix(BASE_EXITED_TAIL))
    else {
        return false;
    };
    if name.is_empty() || name.chars().any(|c| c.is_whitespace() || c == '|') {
        return false;
    }
    let Some((millis, rest)) = stage
        .strip_prefix(BASE_STAGE_HEAD)
        .and_then(|s| s.split_once("ms "))
    else {
        return false;
    };
    if millis.is_empty() || !millis.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Some(staged) = rest
        .strip_prefix("base: ")
        .and_then(|s| s.strip_suffix(BASE_STAGE_SAID))
    else {
        return false;
    };
    staged == name
}

/// Port of `gate/decision.rs::decide` exit/fact gating (the record/log
/// enrichment and reason suffixes are irrelevant to the outcome class).
fn port_decide(exit: i32, stdout: &str, verdict: Option<&str>) -> Class {
    // unread_version: a present non-v1 `v` aborts.
    if let Some(line) = verdict.map(str::trim)
        && let Ok(value) = serde_json::from_str::<Value>(line)
        && let Some(version) = value.get("v")
        && version != &serde_json::json!(1)
    {
        return Class::Aborted;
    }
    if exit == 5 && verdict.is_some_and(|line| port_no_room(line).is_some()) {
        return Class::NoRoom;
    }
    if exit == 4 && port_base_disagrees(stdout) {
        return Class::BaseDisagrees;
    }
    if exit == 6 {
        return verdict
            .and_then(port_host_fact_class)
            .unwrap_or(Class::Aborted);
    }
    if exit != 0 {
        return Class::Aborted;
    }
    let Some(line) = verdict
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.contains('\n'))
    else {
        return Class::Aborted;
    };
    let Ok(value) = serde_json::from_str::<Value>(line) else {
        return Class::Aborted;
    };
    match value.get("verdict").and_then(Value::as_str) {
        Some("accepted") => Class::Accepted,
        Some("rejected") => Class::Rejected,
        _ => Class::Aborted,
    }
}

// ---------------------------------------------------------------------------
// Matrix runner + assertions.
// ---------------------------------------------------------------------------

struct Ran {
    exit: i32,
    line: Option<String>,
    stdout: String,
    class: Class,
    typed: &'static str,
    base_calls: usize,
    cand_calls: usize,
}

fn run_parity(req: &GateRequest, mut exec: ScriptedExec) -> Ran {
    let out = run_gate(req, &mut exec);
    let typed = match &out.fact {
        None => "none",
        Some(GateFact::Verdict(v)) => match v.verdict {
            VerdictKind::Accepted => "accepted",
            VerdictKind::Rejected => "rejected",
        },
        Some(GateFact::HostFault(_)) => "host_fault",
        Some(GateFact::CannotJudge(_)) => "cannot",
        Some(GateFact::NoRoom(_)) => "no_room",
    };
    let line = out.fact.as_ref().map(GateFact::to_json_line);
    let stdout = out.log_lines.join("\n");
    let class = port_decide(out.exit_code, &stdout, line.as_deref());
    Ran {
        exit: out.exit_code,
        line,
        stdout,
        class,
        typed,
        base_calls: exec.calls.iter().filter(|(c, _)| !*c).count(),
        cand_calls: exec.calls.iter().filter(|(c, _)| *c).count(),
    }
}

/// Run one matrix case and assert the ported reader class plus agreement
/// with the typed fact variant. Returns the result for field assertions.
fn assert_case(label: &str, req: &GateRequest, exec: ScriptedExec, expected: Class) -> Ran {
    let ran = run_parity(req, exec);
    assert_eq!(
        ran.class, expected,
        "[{label}] reader class mismatch: expected {expected:?}, got {:?} (exit={}, line={:?})",
        ran.class, ran.exit, ran.line
    );
    let expected_typed = match expected {
        Class::Accepted => "accepted",
        Class::Rejected => "rejected",
        Class::ValidatorDefect | Class::HostFault | Class::MainRed => "host_fault",
        Class::CannotJudge => "cannot",
        Class::NoRoom => "no_room",
        Class::BaseDisagrees => "none",
        Class::Aborted => "aborted",
    };
    assert_eq!(
        ran.typed, expected_typed,
        "[{label}] typed fact variant disagrees with ported reader class"
    );
    if let Some(line) = &ran.line {
        assert!(
            !line.contains('\n'),
            "[{label}] fact line must be one JSON line"
        );
        serde_json::from_str::<Value>(line)
            .unwrap_or_else(|err| panic!("[{label}] fact line is not JSON: {err}: {line}"));
    }
    ran
}

fn line<'a>(ran: &'a Ran, label: &str) -> &'a str {
    ran.line
        .as_deref()
        .unwrap_or_else(|| panic!("[{label}] expected a fact line"))
}

// ---------------------------------------------------------------------------
// Task (`180.sh`) matrix.
// ---------------------------------------------------------------------------

#[test]
fn parity_task_outcomes_all_readable() {
    // T1: base red twice (agreement), candidate 3/3 with one METRIC -> accepted.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(
        RunTree::Candidate,
        "180.sh",
        0,
        "ok\nMETRIC gate_ms ms=42.5\n",
    );
    exec.push(RunTree::Candidate, "180.sh", 0, "ok\n");
    exec.push(RunTree::Candidate, "180.sh", 0, "ok\n");
    let ran = assert_case("T1 accepted 3of3", &task_req(), exec, Class::Accepted);
    let l = line(&ran, "T1");
    assert!(l.contains("\"verdict\":\"accepted\""), "{l}");
    assert!(l.contains("METRIC gate_ms ms=42.5"), "{l}");
    assert_eq!(ran.base_calls, 2);
    assert_eq!(ran.cand_calls, 3);

    // T2: first candidate run exits 1 -> rejected immediately.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Candidate, "180.sh", 1, "");
    let ran = assert_case(
        "T2 cand first 1 rejected",
        &task_req(),
        exec,
        Class::Rejected,
    );
    assert!(line(&ran, "T2").contains("scenario fails on the candidate"));
    assert_eq!(ran.cand_calls, 1);

    // T3: candidate 0 then 1 -> unstable rejection with the (0,1) label.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Candidate, "180.sh", 0, "");
    exec.push(RunTree::Candidate, "180.sh", 1, "");
    let ran = assert_case(
        "T3 cand 0,1 unstable rejected",
        &task_req(),
        exec,
        Class::Rejected,
    );
    let l = line(&ran, "T3");
    assert!(l.contains("unstable on the candidate (0,1)"), "{l}");

    // T4: candidate 0 then bare exit 5 stays a schema-valid Rejected verdict
    // (the task 3-of-3 loop treats any non-zero as a candidate vote); only
    // BASE-side bare 5 is normalized to CannotJudge (P1-3 boundary).
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Candidate, "180.sh", 0, "");
    exec.push(RunTree::Candidate, "180.sh", 5, "");
    let ran = assert_case(
        "T4 cand 0,5 rejected verdict",
        &task_req(),
        exec,
        Class::Rejected,
    );
    let l = line(&ran, "T4");
    assert!(l.contains("(0,5)"), "{l}");
    assert!(!l.contains("\"no_room\":true"), "{l}");

    // T5/T7/T10: first base code rows.
    for (code, expected, runs_fragment) in [
        (5, Class::CannotJudge, "\"runs\":\"5\""),
        (6, Class::CannotJudge, "\"runs\":\"6\""),
        (2, Class::HostFault, "\"runs\":\"2\""),
        (127, Class::HostFault, "\"runs\":\"127\""),
    ] {
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, "180.sh", code, "");
        let label = format!("T5/7/10 base first {code}");
        let ran = assert_case(&label, &task_req(), exec, expected);
        let l = line(&ran, &label);
        assert!(l.contains(runs_fragment), "[{label}] {l}");
        assert_eq!(ran.cand_calls, 0, "[{label}] no candidate calls");
        if code == 5 {
            assert!(l.contains("\"cannot_judge\":true"), "{l}");
            assert!(!l.contains("\"no_room\":true"), "{l}");
            assert!(l.contains("exit 5"), "{l}");
        }
        if code == 2 || code == 127 {
            assert!(l.contains("\"on\":\"base\""), "{l}");
            assert!(l.contains("\"tree\":\"base\""), "{l}");
        }
    }

    // T6/T8: base pair 1,<second>.
    for (second, expected, runs) in [
        (5, Class::CannotJudge, "1,5"),
        (6, Class::CannotJudge, "1,6"),
        (2, Class::HostFault, "1,2"),
        (127, Class::HostFault, "1,127"),
    ] {
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, "180.sh", 1, "");
        exec.push(RunTree::Base, "180.sh", second, "");
        let label = format!("T6/8 base pair 1,{second}");
        let ran = assert_case(&label, &task_req(), exec, expected);
        let l = line(&ran, &label);
        assert!(l.contains(&format!("\"runs\":\"{runs}\"")), "[{label}] {l}");
    }

    // T9: base 1 then 0 -> exit 4 base self-disagreement, no fact.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 0, "");
    let ran = assert_case(
        "T9 base 1,0 disagrees",
        &task_req(),
        exec,
        Class::BaseDisagrees,
    );
    assert!(ran.line.is_none(), "exit 4 must carry no fact");
    assert_eq!(ran.exit, 4);
    assert!(ran.stdout_contains("exited 1, then 0 on the base"));

    // T11: base executor error (with or without sentinel text) -> valid
    // sandbox fact, tree=base.
    for message in [
        "sandbox_never_started: marker missing",
        "bwrap: creating namespace failed: Operation not permitted",
    ] {
        let mut exec = ScriptedExec::new();
        exec.push_error(RunTree::Base, "180.sh", message);
        let label = format!("T11 base sandbox error: {message}");
        let ran = assert_case(&label, &task_req(), exec, Class::HostFault);
        let l = line(&ran, &label);
        assert!(l.contains("\"on\":\"sandbox\""), "[{label}] {l}");
        assert!(
            l.contains("\"evidence\":\"sandbox_never_started\""),
            "[{label}] {l}"
        );
        assert!(l.contains("\"tree\":\"base\""), "[{label}] {l}");
        assert!(
            l.contains(message),
            "[{label}] reason must preserve error: {l}"
        );
        assert_eq!(ran.base_calls, 1);
        assert_eq!(ran.cand_calls, 0);
    }

    // T12: base agrees red, then the candidate sandbox never starts ->
    // sandbox fact tree=candidate.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push_error(
        RunTree::Candidate,
        "180.sh",
        "sandbox_never_started: spawn failed",
    );
    let ran = assert_case(
        "T12 candidate sandbox error",
        &task_req(),
        exec,
        Class::HostFault,
    );
    let l = line(&ran, "T12");
    assert!(l.contains("\"on\":\"sandbox\""), "{l}");
    assert!(l.contains("\"tree\":\"candidate\""), "{l}");
    assert!(l.contains("\"runs\":\"1\""), "{l}");
    assert_eq!(ran.base_calls, 2);
    assert_eq!(ran.cand_calls, 1);
}

// Small helper so assertions can scan the joined stdout.
impl Ran {
    fn stdout_contains(&self, needle: &str) -> bool {
        self.stdout.contains(needle)
    }
}

// ---------------------------------------------------------------------------
// Check scenario matrix (`check-tests.sh` / configurable name).
// ---------------------------------------------------------------------------

#[test]
fn parity_check_outcomes_all_readable() {
    const N: &str = "check-tests.sh";

    // C1: first candidate run passes -> accepted.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Candidate, N, 0, "");
    let ran = assert_case(
        "C1 check first 0 accepted",
        &check_req(N, None),
        exec,
        Class::Accepted,
    );
    assert!(line(&ran, "C1").contains("\"passed\":[\"check-tests.sh\"]"));
    assert_eq!(ran.cand_calls, 1);
    assert_eq!(ran.base_calls, 0);

    // C2: 1 then 0 -> flake accepted, no base run.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Candidate, N, 1, "");
    exec.push(RunTree::Candidate, N, 0, "");
    let ran = assert_case(
        "C2 check 1,0 flake",
        &check_req(N, None),
        exec,
        Class::Accepted,
    );
    let l = line(&ran, "C2");
    assert!(l.contains("\"flakes\":[\"check-tests.sh\"]"), "{l}");
    assert_eq!(ran.base_calls, 0);

    // C3-C6: first-run non-vote codes route to CannotJudge (P1-3/P1-4).
    for (code, runs) in [(2, "2"), (127, "127"), (5, "5"), (6, "6")] {
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Candidate, N, code, "");
        let label = format!("C3-6 check first code {code}");
        let ran = assert_case(&label, &check_req(N, None), exec, Class::CannotJudge);
        let l = line(&ran, &label);
        assert!(l.contains(&format!("\"runs\":\"{runs}\"")), "[{label}] {l}");
        assert!(l.contains("\"cannot_judge\":true"), "[{label}] {l}");
        assert!(!l.contains("\"on\":\"candidate\""), "[{label}] {l}");
        assert_eq!(ran.base_calls, 0, "[{label}] no base calls");
    }

    // C7: pair 1,5 -> CannotJudge with the full pair label.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Candidate, N, 1, "");
    exec.push(RunTree::Candidate, N, 5, "");
    let ran = assert_case(
        "C7 check pair 1,5",
        &check_req(N, None),
        exec,
        Class::CannotJudge,
    );
    assert!(line(&ran, "C7").contains("\"runs\":\"1,5\""));

    // C8: pair 1,1 with disjoint FAILED names -> test-by-test flake accepted,
    // zero base calls (the shell `apart` branch).
    let mut exec = ScriptedExec::new();
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED test_a: first-run failure\n",
    );
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED test_b: second-run failure\n",
    );
    let ran = assert_case(
        "C8 disjoint markers apart flake",
        &check_req(N, None),
        exec,
        Class::Accepted,
    );
    let l = line(&ran, "C8");
    assert!(l.contains("\"flakes\":[\"check-tests.sh\"]"), "{l}");
    assert_eq!(ran.base_calls, 0);
    assert!(ran.stdout_contains("no test failed in both runs"));

    // C9: shared candidate markers + base confirmation exits 0 -> exact
    // regression rejection at exit 0.
    let mut exec = ScriptedExec::new();
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED shared_test: candidate one\n",
    );
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED shared_test: candidate two\n",
    );
    exec.push(RunTree::Base, N, 0, "");
    let ran = assert_case(
        "C9 shared pair base 0 rejected",
        &check_req(N, None),
        exec,
        Class::Rejected,
    );
    assert!(line(&ran, "C9").contains("regression: check-tests.sh fails on the candidate"));
    assert_eq!(ran.base_calls, 1);

    // C10/C11: shared pair + base3 code 5 / 2.
    for (base_code, expected, runs, fragment) in [
        (5, Class::CannotJudge, "1,1,5", "\"cannot_judge\":true"),
        (
            2,
            Class::HostFault,
            "1,1,2",
            "\"on\":\"candidate and base\"",
        ),
    ] {
        let mut exec = ScriptedExec::new();
        exec.push(
            RunTree::Candidate,
            N,
            1,
            "FAILED shared_test: candidate one\n",
        );
        exec.push(
            RunTree::Candidate,
            N,
            1,
            "FAILED shared_test: candidate two\n",
        );
        exec.push(RunTree::Base, N, base_code, "");
        let label = format!("C10-11 shared pair base3 {base_code}");
        let ran = assert_case(&label, &check_req(N, None), exec, expected);
        let l = line(&ran, &label);
        assert!(l.contains(&format!("\"runs\":\"{runs}\"")), "[{label}] {l}");
        assert!(l.contains(fragment), "[{label}] {l}");
    }

    // C12: full double-base main_red with a production-realistic check name
    // -> the ported reader classifies `on:"main"` + named failures as
    // MainRed (this is the shape spawn-cli's main_red reader accepts).
    let mut exec = ScriptedExec::new();
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED shared_candidate_test: candidate run one\nFAILED other_candidate_test: extra\n",
    );
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED shared_candidate_test: candidate run two\n",
    );
    exec.push(
        RunTree::Base,
        N,
        1,
        "FAILED main_red_test: base run three failure\n",
    );
    exec.push(
        RunTree::Base,
        N,
        1,
        "FAILED main_red_test: base run four failure\n",
    );
    let req = check_req(N, Some(N));
    let ran = assert_case("C12 main_red check name", &req, exec, Class::MainRed);
    let l = line(&ran, "C12");
    assert!(l.contains("\"host_fault\":true"), "{l}");
    assert!(l.contains("\"on\":\"main\""), "{l}");
    assert!(l.contains("\"runs\":\"1,1,1,1\""), "{l}");
    assert!(l.contains("\"test\":\"main_red_test\""), "{l}");
    assert!(l.contains("\"message\":\"base run three failure\""), "{l}");
    assert!(l.contains("\"base_check\":\"check-tests.sh\""), "{l}");
    assert_eq!(ran.base_calls, 2);
    assert_eq!(ran.cand_calls, 2);

    // C13: base3 red with a named failure, base4 exits 5 -> unstable base
    // CannotJudge with the full 1,1,1,5 label.
    let mut exec = ScriptedExec::new();
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED shared_test: candidate one\n",
    );
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED shared_test: candidate two\n",
    );
    exec.push(RunTree::Base, N, 1, "FAILED base_only_test: three\n");
    exec.push(RunTree::Base, N, 5, "");
    let ran = assert_case(
        "C13 base3 1 base4 5",
        &check_req(N, None),
        exec,
        Class::CannotJudge,
    );
    let l = line(&ran, "C13");
    assert!(l.contains("\"runs\":\"1,1,1,5\""), "{l}");

    // C14: first candidate sandbox launch error -> sandbox/candidate fact.
    let mut exec = ScriptedExec::new();
    exec.push_error(RunTree::Candidate, N, "bwrap: execvp bwrap: No such file");
    let ran = assert_case(
        "C14 candidate sandbox error",
        &check_req(N, None),
        exec,
        Class::HostFault,
    );
    let l = line(&ran, "C14");
    assert!(l.contains("\"on\":\"sandbox\""), "{l}");
    assert!(l.contains("\"evidence\":\"sandbox_never_started\""), "{l}");
    assert!(l.contains("\"tree\":\"candidate\""), "{l}");

    // C15: shared candidate pair reaches base3, then the BASE sandbox fails
    // to start -> sandbox/base fact carrying the 1,1,3 label.
    let mut exec = ScriptedExec::new();
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED shared_test: candidate one\n",
    );
    exec.push(
        RunTree::Candidate,
        N,
        1,
        "FAILED shared_test: candidate two\n",
    );
    exec.push_error(RunTree::Base, N, "sandbox_never_started: plan rejected");
    let ran = assert_case(
        "C15 base3 sandbox error",
        &check_req(N, None),
        exec,
        Class::HostFault,
    );
    let l = line(&ran, "C15");
    assert!(l.contains("\"on\":\"sandbox\""), "{l}");
    assert!(l.contains("\"tree\":\"base\""), "{l}");
    assert!(l.contains("\"runs\":\"1,1,3\""), "{l}");
}

// ---------------------------------------------------------------------------
// Objective (`001.sh`) matrix.
// ---------------------------------------------------------------------------

#[test]
fn parity_objective_outcomes_all_readable() {
    const O: &str = "001.sh";

    // O1: base first run passes (solved) -> candidate first pass accepted.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, O, 0, "");
    exec.push(RunTree::Candidate, O, 0, "");
    let ran = assert_case(
        "O1 base0 cand0 accepted",
        &objective_req(O),
        exec,
        Class::Accepted,
    );
    assert!(line(&ran, "O1").contains("\"passed\":[\"001.sh\"]"));

    // O2: base red twice agreeing -> unsolved on main -> reused, no candidate.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, O, 1, "");
    exec.push(RunTree::Base, O, 1, "");
    let ran = assert_case(
        "O2 base 1,1 unsolved reused",
        &objective_req(O),
        exec,
        Class::Accepted,
    );
    let l = line(&ran, "O2");
    assert!(l.contains("\"reused\":[\"001.sh\"]"), "{l}");
    assert_eq!(ran.cand_calls, 0);

    // O3: base 1 then 0 -> exit 4 disagreement.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, O, 1, "");
    exec.push(RunTree::Base, O, 0, "");
    let ran = assert_case(
        "O3 base 1,0 disagrees",
        &objective_req(O),
        exec,
        Class::BaseDisagrees,
    );
    assert!(ran.line.is_none());
    assert!(ran.stdout_contains("exited 1, then 0 on the base"));

    // O4-O7: uncached base first-code rows.
    for (code, expected, runs) in [
        (5, Class::CannotJudge, "5"),
        (6, Class::CannotJudge, "6"),
        (2, Class::HostFault, "2"),
        (127, Class::HostFault, "127"),
    ] {
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, O, code, "");
        let label = format!("O4-7 objective base first {code}");
        let ran = assert_case(&label, &objective_req(O), exec, expected);
        let l = line(&ran, &label);
        assert!(l.contains(&format!("\"runs\":\"{runs}\"")), "[{label}] {l}");
        if code == 5 {
            assert!(l.contains("\"cannot_judge\":true"), "{l}");
            assert!(!l.contains("\"no_room\":true"), "{l}");
        }
        if code == 2 || code == 127 {
            assert!(l.contains("\"on\":\"base\""), "{l}");
        }
    }

    // O5b: base pair 1,5.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, O, 1, "");
    exec.push(RunTree::Base, O, 5, "");
    let ran = assert_case("O5b base 1,5", &objective_req(O), exec, Class::CannotJudge);
    assert!(line(&ran, "O5b").contains("\"runs\":\"1,5\""));

    // O8: base sandbox error -> sandbox/base fact.
    let mut exec = ScriptedExec::new();
    exec.push_error(RunTree::Base, O, "bwrap: permission denied");
    let ran = assert_case(
        "O8 base sandbox error",
        &objective_req(O),
        exec,
        Class::HostFault,
    );
    let l = line(&ran, "O8");
    assert!(
        l.contains("\"on\":\"sandbox\"") && l.contains("\"tree\":\"base\""),
        "{l}"
    );

    // O9-O11: base solved (one base 0), candidate first-run non-vote codes.
    for (code, runs) in [(2, "2"), (127, "127"), (5, "5"), (6, "6")] {
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, O, 0, "");
        exec.push(RunTree::Candidate, O, code, "");
        let label = format!("O9-11 cand first {code}");
        let ran = assert_case(&label, &objective_req(O), exec, Class::CannotJudge);
        let l = line(&ran, &label);
        assert!(l.contains(&format!("\"runs\":\"{runs}\"")), "[{label}] {l}");
        assert!(!l.contains("\"on\":\"candidate\""), "[{label}] {l}");
    }

    // O12-O15: candidate pair 1,0; late base b3=0,b4=0 unlocks the decisive
    // third candidate run. Base queue order: classification 0, b3 0, b4 0.
    for (third_code, expected, runs, fragment) in [
        (0, Class::CannotJudge, "1,0,0", "\"cannot_judge\":true"),
        (
            1,
            Class::Rejected,
            "1,0,1",
            "two of three candidate runs failed (1,0,1)",
        ),
        (5, Class::CannotJudge, "1,0,5", "\"cannot_judge\":true"),
        (2, Class::CannotJudge, "1,0,2", "\"cannot_judge\":true"),
        (127, Class::CannotJudge, "1,0,127", "\"cannot_judge\":true"),
    ] {
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, O, 0, ""); // base classification: solved
        exec.push(RunTree::Base, O, 0, ""); // late b3
        exec.push(RunTree::Base, O, 0, ""); // late b4
        exec.push(RunTree::Candidate, O, 1, ""); // first
        exec.push(RunTree::Candidate, O, 0, ""); // second
        exec.push(RunTree::Candidate, O, third_code, ""); // decisive third
        let label = format!("O12-15 third cand {third_code}");
        let ran = assert_case(&label, &objective_req(O), exec, expected);
        let l = line(&ran, &label);
        // CannotJudge facts carry a structured `runs` key; the code-1 row is
        // a Rejected Verdict whose chronological label lives in `reason`.
        if expected == Class::CannotJudge {
            assert!(l.contains(&format!("\"runs\":\"{runs}\"")), "[{label}] {l}");
        }
        assert!(l.contains(fragment), "[{label}] {l}");
        assert_eq!(ran.base_calls, 3, "[{label}]");
        assert_eq!(ran.cand_calls, 3, "[{label}]");
    }

    // O16: candidate 1,0; late b3 exits 1 -> validator defect 1,0,1 (no b4,
    // no third candidate run).
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, O, 0, ""); // classification
    exec.push(RunTree::Base, O, 1, ""); // b3 defect
    exec.push(RunTree::Candidate, O, 1, "");
    exec.push(RunTree::Candidate, O, 0, "");
    let ran = assert_case(
        "O16 late b3=1 defect 1,0,1",
        &objective_req(O),
        exec,
        Class::ValidatorDefect,
    );
    let l = line(&ran, "O16");
    assert!(l.contains("\"on\":\"candidate and base\""), "{l}");
    assert!(l.contains("\"evidence\":\"validator_defect\""), "{l}");
    assert!(l.contains("\"validator_defects\":[\"001.sh\"]"), "{l}");
    assert!(l.contains("\"runs\":\"1,0,1\""), "{l}");
    assert_eq!(ran.base_calls, 2);
    assert_eq!(ran.cand_calls, 2);

    // O17: b3=0, b4=1 -> late defect labelled 1,0,0,1.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, O, 0, ""); // classification
    exec.push(RunTree::Base, O, 0, ""); // b3
    exec.push(RunTree::Base, O, 1, ""); // b4 defect
    exec.push(RunTree::Candidate, O, 1, "");
    exec.push(RunTree::Candidate, O, 0, "");
    let ran = assert_case(
        "O17 b4=1 defect 1,0,0,1",
        &objective_req(O),
        exec,
        Class::ValidatorDefect,
    );
    assert!(line(&ran, "O17").contains("\"runs\":\"1,0,0,1\""));

    // O18: b3=0, b4=5 -> CannotJudge 1,0,0,5.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, O, 0, "");
    exec.push(RunTree::Base, O, 0, "");
    exec.push(RunTree::Base, O, 5, "");
    exec.push(RunTree::Candidate, O, 1, "");
    exec.push(RunTree::Candidate, O, 0, "");
    let ran = assert_case(
        "O18 b4=5 cannot 1,0,0,5",
        &objective_req(O),
        exec,
        Class::CannotJudge,
    );
    assert!(line(&ran, "O18").contains("\"runs\":\"1,0,0,5\""));

    // O19: b3=5 -> CannotJudge 1,0,5.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, O, 0, "");
    exec.push(RunTree::Base, O, 5, "");
    exec.push(RunTree::Candidate, O, 1, "");
    exec.push(RunTree::Candidate, O, 0, "");
    let ran = assert_case(
        "O19 b3=5 cannot 1,0,5",
        &objective_req(O),
        exec,
        Class::CannotJudge,
    );
    assert!(line(&ran, "O19").contains("\"runs\":\"1,0,5\""));

    // O20: candidate pair 1,1; late base b3=b4=0 -> exact regression reject,
    // no third candidate run.
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, O, 0, ""); // classification
    exec.push(RunTree::Base, O, 0, ""); // b3
    exec.push(RunTree::Base, O, 0, ""); // b4
    exec.push(RunTree::Candidate, O, 1, "");
    exec.push(RunTree::Candidate, O, 1, "");
    let ran = assert_case(
        "O20 pair 1,1 late base pass rejected",
        &objective_req(O),
        exec,
        Class::Rejected,
    );
    assert!(line(&ran, "O20").contains("regression: 001.sh fails on the candidate"));
    assert_eq!(ran.cand_calls, 2);

    // O21: cached Solved disposition skips the base phase; the candidate
    // first run defaults to pass -> accepted with `passed`.
    let req = cached_objective_req(O, BaseCacheResult::Solved);
    let exec = ScriptedExec::new();
    let ran = assert_case("O21 cached solved", &req, exec, Class::Accepted);
    let l = line(&ran, "O21");
    assert!(l.contains("\"passed\":[\"001.sh\"]"), "{l}");
    assert_eq!(ran.base_calls, 0);
    assert_eq!(ran.cand_calls, 1);

    // O22: cached Unsolved -> reused, zero calls.
    let req = cached_objective_req(O, BaseCacheResult::Unsolved);
    let exec = ScriptedExec::new();
    let ran = assert_case("O22 cached unsolved reused", &req, exec, Class::Accepted);
    assert!(line(&ran, "O22").contains("\"reused\":[\"001.sh\"]"));
    assert_eq!(ran.base_calls + ran.cand_calls, 0);
}

// ---------------------------------------------------------------------------
// Raw-shape teeth: the ported reader must accept every valid contract shape
// and reject the exact invalid shapes the R1 P1 findings produced.
// ---------------------------------------------------------------------------

#[test]
fn parity_reader_accepts_valid_contract_shapes() {
    // Measured slot no-room (shell `slot_no_room` emit path).
    let slot = r#"{"v":1,"no_room":true,"check":"host scenario slot","waited_ms":120,"budget":60000,"scenario":"180.sh","base":"b","candidate":"c"}"#;
    assert_eq!(port_no_room(slot), Some("slot"));
    assert_eq!(port_decide(5, "", Some(slot)), Class::NoRoom);

    // Measured disk no-room (shell disk preflight emit path).
    let disk =
        r#"{"v":1,"no_room":true,"free_kb":1048576,"min_gb":2,"tmpdir":"/home/tiger/w3g2.abc"}"#;
    assert_eq!(port_no_room(disk), Some("disk"));
    assert_eq!(port_decide(5, "", Some(disk)), Class::NoRoom);

    // Sandbox facts for every accepted tree.
    for (tree, expected_class) in [
        ("base", Class::HostFault),
        ("candidate", Class::HostFault),
        ("gate", Class::HostFault),
    ] {
        let line = format!(
            r#"{{"v":1,"host_fault":true,"scenario":"001.sh","on":"sandbox","runs":"1","reason":"never started","evidence":"sandbox_never_started","tree":"{tree}","base":"b","candidate":"c"}}"#
        );
        assert_eq!(port_host_fact_class(&line), Some(expected_class), "{line}");
        assert_eq!(port_decide(6, "", Some(&line)), expected_class);
    }

    // `test server` facts accept tree gate/candidate only.
    for tree in ["gate", "candidate"] {
        let line = format!(
            r#"{{"v":1,"host_fault":true,"scenario":"001.sh","on":"test server","runs":"1","reason":"server","evidence":"test_server_never_started","tree":"{tree}"}}"#
        );
        assert_eq!(
            port_host_fact_class(&line),
            Some(Class::HostFault),
            "{line}"
        );
    }

    // Plain base / candidate-and-base host faults need no evidence.
    let base =
        r#"{"v":1,"host_fault":true,"scenario":"180.sh","on":"base","runs":"2","reason":"x"}"#;
    assert_eq!(port_host_fact_class(base), Some(Class::HostFault));
    let both = r#"{"v":1,"host_fault":true,"scenario":"001.sh","on":"candidate and base","runs":"1,1,2","reason":"x"}"#;
    assert_eq!(port_host_fact_class(both), Some(Class::HostFault));

    // Validator defect with a non-empty name list.
    let defect = r#"{"v":1,"host_fault":true,"scenario":"001.sh","on":"candidate and base","runs":"1,0,1","reason":"d","evidence":"validator_defect","validator_defects":["001.sh"]}"#;
    assert_eq!(port_host_fact_class(defect), Some(Class::ValidatorDefect));
    assert_eq!(port_decide(6, "", Some(defect)), Class::ValidatorDefect);

    // Main red with a check name and a named failure.
    let main_red = r#"{"v":1,"host_fault":true,"scenario":"check-tests.sh","on":"main","runs":"1,1,1,1","reason":"r","failures":[{"test":"main_red_test","message":"m"}]}"#;
    assert_eq!(port_host_fact_class(main_red), Some(Class::MainRed));
    assert_eq!(port_decide(6, "", Some(main_red)), Class::MainRed);

    // Valid cannot-judge.
    let cj = r#"{"v":1,"cannot_judge":true,"scenario":"001.sh","runs":"5","reason":"no evidence"}"#;
    assert_eq!(port_host_fact_class(cj), Some(Class::CannotJudge));
    assert_eq!(port_decide(6, "", Some(cj)), Class::CannotJudge);

    // Verdicts at exit 0.
    let accepted = r#"{"v":1,"verdict":"accepted","base":"b","candidate":"c"}"#;
    assert_eq!(port_decide(0, "", Some(accepted)), Class::Accepted);
    let rejected =
        r#"{"v":1,"verdict":"rejected","reason":"regression: 001.sh fails on the candidate"}"#;
    assert_eq!(port_decide(0, "", Some(rejected)), Class::Rejected);

    // Exit 4 with the exact two-line base-disagreement stdout tail.
    let disagree_stdout = "| 180.sh exited 1, then 0 on the base: a harness error, not a verdict; the gate aborts\n| stage gate aborted 12ms base: 180.sh again (unsolved needs two runs that agree)";
    assert!(port_base_disagrees(disagree_stdout));
    assert_eq!(port_decide(4, disagree_stdout, None), Class::BaseDisagrees);
}

#[test]
fn parity_reader_rejects_invalid_shapes_that_degrade_to_aborted() {
    // R1 P1-3: evidence-less bare NoRoom (the old engine constructor shape).
    let bare_no_room = r#"{"v":1,"no_room":true,"scenario":"001.sh"}"#;
    assert_eq!(port_no_room(bare_no_room), None);
    // exit 5 with an unreadable no-room fact falls through to Aborted.
    assert_eq!(port_decide(5, "", Some(bare_no_room)), Class::Aborted);

    // Slot shape missing measured fields.
    let slot_missing = r#"{"v":1,"no_room":true,"check":"host scenario slot","waited_ms":10}"#;
    assert_eq!(port_no_room(slot_missing), None);

    // Disk shape with an empty tmpdir.
    let disk_empty = r#"{"v":1,"no_room":true,"free_kb":1,"min_gb":1,"tmpdir":""}"#;
    assert_eq!(port_no_room(disk_empty), None);

    // A multi-line "file" is never a single fact.
    assert_eq!(port_no_room("{\"v\":1,\"no_room\":true}\n{\"x\":1}"), None);

    // A no_room line that also carries a verdict is not a no-room fact.
    let with_verdict =
        r#"{"v":1,"no_room":true,"verdict":"rejected","free_kb":1,"min_gb":1,"tmpdir":"/t"}"#;
    assert_eq!(port_no_room(with_verdict), None);

    // R1 P1-4: the old invalid `on:"candidate"` host fault.
    let on_candidate = r#"{"v":1,"host_fault":true,"scenario":"001.sh","on":"candidate","runs":"2","reason":"harness code"}"#;
    assert_eq!(port_host_fact_class(on_candidate), None);
    assert_eq!(port_decide(6, "", Some(on_candidate)), Class::Aborted);

    // `on:"sandbox"` without the sentinel / with a bad or missing tree.
    let sandbox_no_evidence =
        r#"{"v":1,"host_fault":true,"scenario":"001.sh","on":"sandbox","runs":"1","tree":"base"}"#;
    assert_eq!(port_host_fact_class(sandbox_no_evidence), None);
    let sandbox_bad_tree = r#"{"v":1,"host_fault":true,"scenario":"001.sh","on":"sandbox","runs":"1","evidence":"sandbox_never_started","tree":"cand"}"#;
    assert_eq!(port_host_fact_class(sandbox_bad_tree), None);
    let sandbox_no_tree = r#"{"v":1,"host_fault":true,"scenario":"001.sh","on":"sandbox","runs":"1","evidence":"sandbox_never_started"}"#;
    assert_eq!(port_host_fact_class(sandbox_no_tree), None);

    // `on:"test server"` only accepts tree gate/candidate.
    let test_server_base = r#"{"v":1,"host_fault":true,"scenario":"001.sh","on":"test server","runs":"1","evidence":"test_server_never_started","tree":"base"}"#;
    assert_eq!(port_host_fact_class(test_server_base), None);
    let test_server_wrong_evidence = r#"{"v":1,"host_fault":true,"scenario":"001.sh","on":"test server","runs":"1","evidence":"sandbox_never_started","tree":"gate"}"#;
    assert_eq!(port_host_fact_class(test_server_wrong_evidence), None);

    // `on:"main"` with a non-check scenario name is NOT a main_red fact
    // (the reader requires `check-<name>.sh`); it has no cannot_judge key
    // either, so decide degrades to Aborted. This is the teeth control for
    // the engine's unit fixture that names the scenario `001.sh` while
    // carrying `on:"main"`.
    let main_non_check = r#"{"v":1,"host_fault":true,"scenario":"001.sh","on":"main","runs":"1,1,1,1","failures":[{"test":"x","message":"y"}]}"#;
    assert_eq!(port_host_fact_class(main_non_check), None);
    assert_eq!(port_decide(6, "", Some(main_non_check)), Class::Aborted);

    // `on:"main"` with a check name but no named failures is not main_red.
    let main_no_failures = r#"{"v":1,"host_fault":true,"scenario":"check-tests.sh","on":"main","runs":"1,1,1,1","failures":[]}"#;
    assert_eq!(port_host_fact_class(main_no_failures), None);

    // Cannot-judge with empty / whitespace / pipe scenario names.
    for bad_scenario in ["", "has space.sh", "a|b.sh"] {
        let line =
            format!(r#"{{"v":1,"cannot_judge":true,"scenario":"{bad_scenario}","runs":"5"}}"#);
        assert_eq!(port_host_fact_class(&line), None, "{line}");
    }

    // Unknown fact version aborts (version gate).
    let v2 = r#"{"v":2,"verdict":"accepted"}"#;
    assert_eq!(port_decide(0, "", Some(v2)), Class::Aborted);

    // Exit 6 with non-JSON / unknown shape aborts; exit 3 (classifier or
    // verdict-write infrastructure failure) with no fact aborts.
    assert_eq!(port_decide(6, "", Some("not json")), Class::Aborted);
    assert_eq!(port_decide(3, "", None), Class::Aborted);
    assert_eq!(port_decide(2, "", None), Class::Aborted);

    // Exit 4 without the strict disagreement tail is an abort.
    assert_eq!(
        port_decide(4, "| something else happened\n", None),
        Class::Aborted
    );
}
