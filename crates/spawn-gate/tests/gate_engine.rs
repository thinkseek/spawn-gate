#![allow(missing_docs)]

use std::collections::{BTreeMap, VecDeque};

use spawn_gate::{
    BaseCacheKey, BaseCacheKeyInputs, BaseCacheResult, CacheFingerprints, CannotJudgeFact,
    EXIT_BASE_DISAGREES, EXIT_HOST_FAULT, EXIT_OK, GateFact, GateOutcome, GateRequest, GateVerdict,
    HostFaultFact, ProtectedRules, RunOutcome, RunTree, ScenarioExecutor, ScenarioHeader,
    ScenarioKind, ScenarioSpec, VerdictKind, check_protected_and_build, extract_metric_line,
    gate_base_cache_key, run_gate,
};

/// Scripted executor: each `(tree, scenario)` key gets FIFO code/stdout/
/// stderr queues; every invocation is recorded in [`ScriptedExec::calls`] so
/// tests can prove cache reuse makes zero scenario calls. Error queues inject
/// executor infrastructure failures (e.g. `sandbox_never_started`).
///
/// Stream parity (Codex R4 P1 #7): production evidence scans only the stdout
/// text of a [`RunOutcome`] — the Rust equivalent of gate.sh's `$job/out.<n>`
/// tee file. `stderr` mirrors `$job/log.<n>` and must never feed the
/// disjoint-flake / shared-failure decisions; the
/// `stderr_only_disjoint_markers_...` and `stdout_disjoint_markers_...` tests
/// pin that boundary.
struct ScriptedExec {
    replies: BTreeMap<(bool, String), VecDeque<i32>>,
    stdouts: BTreeMap<(bool, String), VecDeque<String>>,
    stderrs: BTreeMap<(bool, String), VecDeque<String>>,
    errors: BTreeMap<(bool, String), VecDeque<String>>,
    calls: Vec<(bool, String)>,
}

impl ScriptedExec {
    fn new() -> Self {
        Self {
            replies: BTreeMap::new(),
            stdouts: BTreeMap::new(),
            stderrs: BTreeMap::new(),
            errors: BTreeMap::new(),
            calls: Vec::new(),
        }
    }

    fn push(&mut self, tree: RunTree, scenario: &str, code: i32, stdout: &str) {
        self.push_full(tree, scenario, code, stdout, "");
    }

    /// Queue one scripted run with explicit stdout AND stderr streams. The
    /// stderr queue is popped in lock-step with the code/stdout queues for
    /// the same `(tree, scenario)` key.
    fn push_full(&mut self, tree: RunTree, scenario: &str, code: i32, stdout: &str, stderr: &str) {
        let key = (matches!(tree, RunTree::Candidate), scenario.to_string());
        self.replies.entry(key.clone()).or_default().push_back(code);
        self.stdouts
            .entry(key.clone())
            .or_default()
            .push_back(stdout.to_string());
        self.stderrs
            .entry(key)
            .or_default()
            .push_back(stderr.to_string());
    }

    fn push_error(&mut self, tree: RunTree, scenario: &str, message: &str) {
        let key = (matches!(tree, RunTree::Candidate), scenario.to_string());
        self.errors
            .entry(key)
            .or_default()
            .push_back(message.to_string());
    }

    fn call_count(&self, tree: RunTree, scenario: &str) -> usize {
        let is_candidate = matches!(tree, RunTree::Candidate);
        self.calls
            .iter()
            .filter(|(candidate, name)| *candidate == is_candidate && name == scenario)
            .count()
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
        let stderr = self
            .stderrs
            .get_mut(&key)
            .and_then(VecDeque::pop_front)
            .unwrap_or_default();
        Ok(RunOutcome {
            exit_code: code,
            stdout,
            stderr,
            duration_ms: 12,
        })
    }
}

/// Build the common default-header, non-quarantined scenario spec for a
/// `name` + `kind` pair (the 029.sh task-only header stays an explicit literal).
fn scenario_spec(name: &'static str, kind: ScenarioKind) -> ScenarioSpec {
    ScenarioSpec {
        name: name.to_string(),
        kind,
        header: ScenarioHeader::default(),
        quarantined: false,
    }
}

fn base_req() -> GateRequest {
    GateRequest {
        base_commit: "1111111111111111111111111111111111111111".into(),
        candidate_commit: "2222222222222222222222222222222222222222".into(),
        protected_rules_text: Some(
            "rsi/\nscripts/\nweb/\n!web/src/\n!web/test/\nrust-toolchain.toml\n".into(),
        ),
        changed_paths: vec![
            "crates/spawn-core/src/lib.rs".into(),
            "web/src/App.tsx".into(),
        ],
        cargo_manifests: Vec::new(),
        rust_sources: Vec::new(),
        task_scenario: Some(scenario_spec("180.sh", ScenarioKind::Task)),
        regression_scenarios: vec![
            scenario_spec("check-tests.sh", ScenarioKind::Check),
            scenario_spec("001.sh", ScenarioKind::Objective),
            ScenarioSpec {
                name: "029.sh".into(),
                kind: ScenarioKind::Objective,
                header: ScenarioHeader {
                    ratchet: false,
                    task_only: true,
                },
                quarantined: false,
            },
        ],
        base_cache: BTreeMap::new(),
        cache_fingerprints: CacheFingerprints::default(),
        base_check: None,
    }
}

/// Canonical evaluation fingerprints for the single `001.sh` scenario used by
/// [`single_scenario_req`]: the raw scenario bytes `#!/bin/sh\nexit 0\n`
/// and four fixed environment fingerprints. [`fixed_test_cache_key`] hashes
/// exactly these dimensions against `base_req`'s base commit.
fn fixed_test_fingerprints() -> CacheFingerprints {
    CacheFingerprints {
        gate_key: "test-gate-key".to_string(),
        toolchain_key: "test-toolchain".to_string(),
        scenarios_key: "test-scenarios".to_string(),
        binds_key: "test-binds".to_string(),
        scenario_bytes: BTreeMap::from([("001.sh".to_string(), b"#!/bin/sh\nexit 0\n".to_vec())]),
        runs_alone: BTreeMap::new(),
        depends_on: BTreeMap::new(),
    }
}

/// The canonical v2 cache-key inputs shared by [`fixed_test_cache_key`] and
/// the derived-lookup parity test; `base_commit` matches [`base_req`].
fn fixed_test_key_inputs() -> BaseCacheKeyInputs<'static> {
    BaseCacheKeyInputs {
        base_commit: "1111111111111111111111111111111111111111",
        scenario_name: "001.sh",
        scenario_bytes: b"#!/bin/sh\nexit 0\n",
        gate_key: "test-gate-key",
        toolchain_key: "test-toolchain",
        scenarios_key: "test-scenarios",
        binds_key: "test-binds",
        runs_alone: false,
        depends_on: &[],
    }
}

/// Fixed full v2 cache key (hex string) for the canonical single `001.sh`
/// request built by [`single_scenario_req`].
fn fixed_test_cache_key() -> String {
    BaseCacheKey::compute_v2(&fixed_test_key_inputs())
        .as_str()
        .to_string()
}

/// Request with only the task scenario (`180.sh`) and no regression suite.
fn task_only_req(base_check: Option<&str>) -> GateRequest {
    let mut req = base_req();
    req.regression_scenarios = Vec::new();
    req.base_check = base_check.map(str::to_string);
    req
}

/// Request with exactly one regression scenario of the given kind and an
/// optional cached base classification. The request carries the canonical
/// [`fixed_test_fingerprints`]; when a cached result is supplied it is
/// inserted under the TYPED key derived from those current inputs
/// ([`gate_base_cache_key`]), exactly as the production caller's store would
/// be populated (Codex R3 P1 #10).
fn single_scenario_req(
    kind: ScenarioKind,
    cached: Option<BaseCacheResult>,
    base_check: Option<&str>,
) -> GateRequest {
    let mut req = base_req();
    req.task_scenario = None;
    req.regression_scenarios = vec![scenario_spec("001.sh", kind)];
    req.cache_fingerprints = fixed_test_fingerprints();
    if let Some(result) = cached {
        let key = gate_base_cache_key(&req, "001.sh").expect("valid cache fingerprints");
        assert_eq!(key.as_str(), fixed_test_cache_key());
        req.base_cache.insert(key, result);
    }
    req.base_check = base_check.map(str::to_string);
    req
}

fn verdict_of(out: GateOutcome) -> spawn_gate::GateVerdict {
    match out.fact {
        Some(GateFact::Verdict(v)) => v,
        other => panic!("expected Verdict fact, got {other:?}"),
    }
}

fn host_fault_of(out: GateOutcome) -> spawn_gate::HostFaultFact {
    match out.fact {
        Some(GateFact::HostFault(f)) => f,
        other => panic!("expected HostFault fact, got {other:?}"),
    }
}

fn cannot_judge_of(out: GateOutcome) -> spawn_gate::CannotJudgeFact {
    match out.fact {
        Some(GateFact::CannotJudge(f)) => f,
        other => panic!("expected CannotJudge fact, got {other:?}"),
    }
}

/// Whether any emitted log line contains `needle` (the chronological run
/// labels are pinned in the human-readable `| ...` lines).
fn log_has(out: &GateOutcome, needle: &str) -> bool {
    out.log_lines.iter().any(|line| line.contains(needle))
}

/// Borrowing counterpart of [`verdict_of`] for assertion helpers that keep
/// the outcome alive for several field pins.
fn verdict(out: &GateOutcome) -> &GateVerdict {
    match &out.fact {
        Some(GateFact::Verdict(v)) => v,
        other => panic!("expected Verdict fact, got {other:?}"),
    }
}

fn host_fault(out: &GateOutcome) -> &HostFaultFact {
    match &out.fact {
        Some(GateFact::HostFault(f)) => f,
        other => panic!("expected HostFault fact, got {other:?}"),
    }
}

fn cannot_judge(out: &GateOutcome) -> &CannotJudgeFact {
    match &out.fact {
        Some(GateFact::CannotJudge(f)) => f,
        other => panic!("expected CannotJudge fact, got {other:?}"),
    }
}

/// The outcome fact's v1 single-line JSON (the shape the spawn-cli parity
/// reader parses).
fn json_line(out: &GateOutcome) -> String {
    out.fact.as_ref().expect("fact").to_json_line()
}

fn assert_exit(out: &GateOutcome, code: i32) {
    assert_eq!(
        out.exit_code, code,
        "exit code mismatch; logs: {:?}",
        out.log_lines
    );
}

/// Pin the exact per-tree call counts for one scenario: `(candidate, base)`.
fn assert_calls(exec: &ScriptedExec, scenario: &str, candidate: usize, base: usize) {
    assert_eq!(
        exec.call_count(RunTree::Candidate, scenario),
        candidate,
        "candidate calls for {scenario}"
    );
    assert_eq!(
        exec.call_count(RunTree::Base, scenario),
        base,
        "base calls for {scenario}"
    );
}

/// The exact regression rejection shared by every candidate-pair failure
/// that falls through to a passing base confirmation.
fn assert_regression_rejected(out: &GateOutcome, scenario: &str) {
    assert_exit(out, EXIT_OK);
    let v = verdict(out);
    assert_eq!(v.verdict, VerdictKind::Rejected);
    let expected = format!("regression: {scenario} fails on the candidate");
    assert_eq!(v.reason.as_deref(), Some(expected.as_str()));
}

/// A disjoint-name candidate flake is Accepted with the scenario recorded in
/// both `flakes` and `passed`.
fn assert_flake_accepted(out: &GateOutcome, scenario: &str) {
    assert_exit(out, EXIT_OK);
    let v = verdict(out);
    assert_eq!(v.verdict, VerdictKind::Accepted);
    assert_eq!(v.flakes, vec![scenario.to_string()]);
    assert_eq!(v.passed, vec![scenario.to_string()]);
}

/// Assert the HostFault exit plus the exact chronological `runs` label,
/// returning the fact for further field pins.
fn hf_runs<'a>(out: &'a GateOutcome, runs: &str) -> &'a HostFaultFact {
    assert_exit(out, EXIT_HOST_FAULT);
    let hf = host_fault(out);
    assert_eq!(hf.runs, runs);
    hf
}

/// Assert the CannotJudge exit plus the exact chronological `runs` label.
fn cj_runs<'a>(out: &'a GateOutcome, runs: &str) -> &'a CannotJudgeFact {
    assert_exit(out, EXIT_HOST_FAULT);
    let cj = cannot_judge(out);
    assert_eq!(cj.runs, runs);
    cj
}

/// CannotJudge arm whose reason must carry a route needle (e.g. `exit 5`).
fn assert_cj_reason(out: &GateOutcome, runs: &str, needle: &str) {
    let cj = cj_runs(out, runs);
    assert!(
        cj.reason.as_deref().unwrap_or_default().contains(needle),
        "CannotJudge reason {:?} does not contain {needle:?}",
        cj.reason
    );
}

/// HostFault arm pinning the `on` routing label (e.g. `candidate and base`).
fn assert_hf_on(out: &GateOutcome, runs: &str, on: &str) {
    assert_eq!(hf_runs(out, runs).on, on);
}

/// The validator-defect HostFault shape: the evidence sentinel plus the
/// exact defective scenario list.
fn assert_validator_defect(out: &GateOutcome, runs: &str) {
    let hf = hf_runs(out, runs);
    assert_eq!(hf.evidence.as_deref(), Some("validator_defect"));
    assert_eq!(hf.validator_defects, vec!["001.sh".to_string()]);
}

/// Executor-launch fault mapped to the unconditional
/// `sandbox_never_started` shape, pinning tree/scenario/evidence and a
/// substring that must survive in the preserved error reason.
fn assert_sandbox_fault(out: &GateOutcome, tree: &str, reason_needle: &str) {
    assert_exit(out, EXIT_HOST_FAULT);
    let hf = host_fault(out);
    assert_eq!(hf.on, "sandbox");
    assert_eq!(hf.evidence.as_deref(), Some("sandbox_never_started"));
    assert_eq!(hf.tree.as_deref(), Some(tree));
    assert_eq!(hf.scenario, "001.sh");
    assert!(
        hf.reason.contains(reason_needle),
        "sandbox reason {:?} does not contain {reason_needle:?}",
        hf.reason
    );
}

/// Cached Solved objective hit: OK, `001.sh` passes and exactly one
/// candidate call is made (shared by the two identical wrapper tests).
fn assert_cached_solved_runs_candidate_once() {
    let req = single_scenario_req(ScenarioKind::Objective, Some(BaseCacheResult::Solved), None);
    let mut exec = ScriptedExec::new();
    let out = run_gate(&req, &mut exec);
    assert_exit(&out, EXIT_OK);
    assert_eq!(verdict(&out).passed, vec!["001.sh".to_string()]);
    assert_eq!(exec.calls, vec![(true, "001.sh".to_string())]);
}

#[test]
fn protected_rules_honor_negations_and_reject_build_rs() {
    let rules = ProtectedRules::parse("rsi/\nweb/\n!web/src/\n");
    assert!(
        check_protected_and_build(&rules, &["web/src/App.tsx"])
            .unwrap()
            .is_none()
    );
    let touched = check_protected_and_build(&rules, &["web/vite.config.ts"])
        .unwrap()
        .expect("vite.config.ts protected");
    assert!(touched.reason.contains("protected"));

    let build_rs = check_protected_and_build(&rules, &["crates/x/build.rs"])
        .unwrap()
        .expect("build.rs blocked");
    assert!(build_rs.reason.contains("build-time"));
}

#[test]
fn gate_rejects_assert_true_via_spawn_check() {
    let mut req = base_req();
    req.rust_sources.push((
        "crates/spawn-core/src/lib.rs".into(),
        "#![forbid(unsafe_code)]\n#[test]\nfn fake() { assert!(true); }\n".into(),
        true,
    ));
    let mut exec = ScriptedExec::new();
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let Some(GateFact::Verdict(v)) = out.fact else {
        panic!("expected verdict: {out:?}");
    };
    assert_eq!(v.verdict, VerdictKind::Rejected);
    assert!(v.reason.as_deref().unwrap_or("").contains("assert!(true)"));
}

#[test]
fn gate_accepts_red_before_green_3_of_3_with_metric_and_flake_retry() {
    let req = base_req();
    let mut exec = ScriptedExec::new();
    // Base fails task 2/2 times.
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    // Candidate passes 3/3 times; first run emits single METRIC.
    exec.push(
        RunTree::Candidate,
        "180.sh",
        0,
        "ok\nMETRIC gate_ms ms=42.5\n",
    );
    exec.push(RunTree::Candidate, "180.sh", 0, "ok\n");
    exec.push(RunTree::Candidate, "180.sh", 0, "ok\n");
    // check-tests flakes once, passes on retry.
    exec.push(RunTree::Candidate, "check-tests.sh", 1, "");
    exec.push(RunTree::Candidate, "check-tests.sh", 0, "");
    // 001 passes immediately (base-first default code 0 = solved).
    exec.push(RunTree::Candidate, "001.sh", 0, "");

    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let Some(GateFact::Verdict(ref v)) = out.fact else {
        panic!("expected verdict");
    };
    assert_eq!(v.verdict, VerdictKind::Accepted);
    assert_eq!(v.metric.as_deref(), Some("METRIC gate_ms ms=42.5"));
    assert_eq!(v.flakes, vec!["check-tests.sh"]);
    assert_eq!(v.passed, vec!["check-tests.sh", "001.sh"]);

    // Verify JSON starts with {"v":1 and validates clean single line.
    let line = out.fact.unwrap().to_json_line();
    assert!(line.starts_with("{\"v\":1,"), "{line}");
    assert!(!line.contains('\n'));
}

#[test]
fn gate_classifies_base_disagrees_regression_and_check_main_red() {
    // 1. Base disagrees (1 then 0 -> exit 4).
    let req = base_req();
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 0, "");
    let disagree = run_gate(&req, &mut exec);
    assert_eq!(disagree.exit_code, EXIT_BASE_DISAGREES);
    assert!(disagree.fact.is_none());
    assert!(
        disagree
            .log_lines
            .iter()
            .any(|l| l.contains("exited 1, then 0 on the base"))
    );

    // 2. Regression fails twice on candidate, passes on base -> Rejected.
    let mut exec2 = ScriptedExec::new();
    exec2.push(RunTree::Base, "180.sh", 1, "");
    exec2.push(RunTree::Base, "180.sh", 1, "");
    exec2.push(RunTree::Candidate, "180.sh", 0, "");
    exec2.push(RunTree::Candidate, "180.sh", 0, "");
    exec2.push(RunTree::Candidate, "180.sh", 0, "");
    exec2.push(RunTree::Candidate, "check-tests.sh", 1, "");
    exec2.push(RunTree::Candidate, "check-tests.sh", 1, "");
    exec2.push(RunTree::Base, "check-tests.sh", 0, "");
    let regr = run_gate(&req, &mut exec2);
    assert_regression_rejected(&regr, "check-tests.sh");

    // 3. Check fails twice on the candidate with overlapping failing test
    //    names, then fails twice on the base with the SAME failing test
    //    name -> `main_red` HostFault (`on:"main"`, runs `1,1,1,1`,
    //    structured failures), the Codex R3 P1 #9 double-base parity with
    //    gate.sh:4258-4261 + `main_red` (:910-944).
    let mut exec3 = ScriptedExec::new();
    exec3.push(RunTree::Base, "180.sh", 1, "");
    exec3.push(RunTree::Base, "180.sh", 1, "");
    exec3.push(RunTree::Candidate, "180.sh", 0, "");
    exec3.push(RunTree::Candidate, "180.sh", 0, "");
    exec3.push(RunTree::Candidate, "180.sh", 0, "");
    exec3.push(
        RunTree::Candidate,
        "check-tests.sh",
        1,
        "FAILED shared_candidate_test: candidate run one\nFAILED other_candidate_test: extra\n",
    );
    exec3.push(
        RunTree::Candidate,
        "check-tests.sh",
        1,
        "FAILED shared_candidate_test: candidate run two\n",
    );
    exec3.push(
        RunTree::Base,
        "check-tests.sh",
        1,
        "FAILED main_red_test: base run three failure\n",
    );
    exec3.push(
        RunTree::Base,
        "check-tests.sh",
        1,
        "FAILED main_red_test: base run four failure\n",
    );
    let fault = run_gate(&req, &mut exec3);
    assert_eq!(fault.exit_code, EXIT_HOST_FAULT);
    let hf = host_fault_of(fault);
    assert_eq!(hf.on, "main");
    assert_eq!(hf.runs, "1,1,1,1");
    assert_eq!(hf.evidence, None);
    assert!(hf.validator_defects.is_empty());
    assert!(hf.main_red_scenarios.is_empty());
    assert_eq!(hf.failures.len(), 1);
    assert_eq!(hf.failures[0].test, "main_red_test");
    assert_eq!(hf.failures[0].message, "base run three failure");
    assert_calls(&exec3, "check-tests.sh", 2, 2);
}

#[test]
fn cache_key_v2_and_metric_extraction_are_deterministic() {
    let inputs = BaseCacheKeyInputs {
        base_commit: "abc",
        scenario_name: "001.sh",
        scenario_bytes: b"echo ok",
        gate_key: "gate",
        toolchain_key: "tc",
        scenarios_key: "sc",
        binds_key: "binds",
        runs_alone: false,
        depends_on: &[],
    };
    let k1 = BaseCacheKey::compute_v2(&inputs);
    let k2 = BaseCacheKey::compute_v2(&inputs);
    assert_eq!(k1, k2);
    let mut changed = inputs.clone();
    changed.base_commit = "abd";
    let k3 = BaseCacheKey::compute_v2(&changed);
    assert_ne!(k1, k3);
    assert_eq!(k1.as_str().len(), 64);

    assert_eq!(
        extract_metric_line("hi\nMETRIC latency ms=12.5\n"),
        Some("METRIC latency ms=12.5".to_string())
    );
    assert_eq!(extract_metric_line("METRIC a x=1\nMETRIC b y=2\n"), None);
    let _ = BaseCacheResult::Solved;
}

// ---------------------------------------------------------------------------
// Task scenario base matrix (item 7)
// ---------------------------------------------------------------------------

#[test]
fn task_base_exit0_is_exact_solved_on_base_rejection() {
    let req = task_only_req(None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 0, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let v = verdict_of(out);
    assert_eq!(v.verdict, VerdictKind::Rejected);
    assert_eq!(
        v.reason.as_deref(),
        Some("scenario already passes on the base")
    );
    assert_calls(&exec, "180.sh", 0, 1);
}

#[test]
fn task_base_exit6_is_cannot_judge_and_carries_base_check() {
    let req = task_only_req(Some("check-tests.sh"));
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 6, "");
    let out = run_gate(&req, &mut exec);
    let cj = cj_runs(&out, "6");
    assert_eq!(cj.scenario, "180.sh");
    assert_eq!(cj.base_check.as_deref(), Some("check-tests.sh"));
}

#[test]
fn task_base_exit5_is_cannot_judge() {
    // P1-3: a bare scenario exit 5 in `run --spec` carries no measured
    // disk/slot evidence, so the engine must NOT emit the evidence-less
    // NoRoom shape (spawn-cli's `facts::no_room` would reject it and the
    // decision would silently degrade to Aborted). It routes to a
    // schema-valid CannotJudge fact at exit 6 with runs "5".
    let req = task_only_req(None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 5, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_HOST_FAULT);
    assert!(log_has(&out, "(runs 5)"));
    let line = out.fact.as_ref().expect("fact").to_json_line();
    let cj = cannot_judge_of(out);
    assert_eq!(cj.scenario, "180.sh");
    assert_eq!(cj.runs, "5");
    assert_eq!(cj.base_check, None);
    assert!(cj.reason.unwrap_or_default().contains("exit 5"));
    // The serialized line must pass the spawn-cli parity reader (see
    // p1_fact_parity.rs for the ported rules).
    assert!(line.contains("\"cannot_judge\":true"));
    assert!(!line.contains("\"no_room\":true"));
}

#[test]
fn task_base_exit2_is_host_fault_with_code() {
    let req = task_only_req(None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 2, "");
    let out = run_gate(&req, &mut exec);
    let hf = hf_runs(&out, "2");
    assert!(hf.reason.contains("exited 2"));
}

#[test]
fn task_base_one_then_five_routes_cannot_judge() {
    let req = task_only_req(None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 5, "");
    let out = run_gate(&req, &mut exec);
    assert!(log_has(&out, "(runs 1,5)"));
    assert_cj_reason(&out, "1,5", "exit 5");
}

#[test]
fn task_base_one_then_six_routes_cannot_judge() {
    let req = task_only_req(None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 6, "");
    let out = run_gate(&req, &mut exec);
    cj_runs(&out, "1,6");
}

#[test]
fn task_base_one_then_two_routes_host_fault() {
    let req = task_only_req(None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 2, "");
    let out = run_gate(&req, &mut exec);
    hf_runs(&out, "1,2");
}

#[test]
fn task_candidate_later_nonzero_is_immediate_unstable_rejection() {
    let req = task_only_req(None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Candidate, "180.sh", 0, "METRIC task ms=1\n");
    exec.push(RunTree::Candidate, "180.sh", 1, "");
    // The third attempt must never run after the second fails.
    exec.push(RunTree::Candidate, "180.sh", 0, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let v = verdict_of(out);
    assert_eq!(v.verdict, VerdictKind::Rejected);
    let reason = v.reason.unwrap_or_default();
    assert!(reason.contains("unstable"), "{reason}");
    assert!(reason.contains("(0,1)"), "{reason}");
    assert!(reason.contains("3 of 3"), "{reason}");
    assert_eq!(exec.call_count(RunTree::Candidate, "180.sh"), 2);
}

// ---------------------------------------------------------------------------
// Objective base-first classification (uncached) and cache short-circuits
// ---------------------------------------------------------------------------

#[test]
fn objective_uncached_base_1_1_reuses_with_zero_candidate_calls() {
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 1, "");
    exec.push(RunTree::Base, "001.sh", 1, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let v = verdict_of(out);
    assert_eq!(v.verdict, VerdictKind::Accepted);
    assert_eq!(v.reused, vec!["001.sh"]);
    assert!(v.passed.is_empty());
    assert_calls(&exec, "001.sh", 0, 2);
}

#[test]
fn objective_uncached_base_1_0_is_exit4_without_fact() {
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 1, "");
    exec.push(RunTree::Base, "001.sh", 0, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_BASE_DISAGREES);
    assert!(out.fact.is_none());
    assert!(
        out.log_lines
            .iter()
            .any(|l| l.contains("exited 1, then 0 on the base"))
    );
}

#[test]
fn objective_uncached_base_0_then_candidate_default_0_passes() {
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, "");
    // Candidate queue empty -> scripted default code 0.
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let v = verdict_of(out);
    assert_eq!(v.passed, vec!["001.sh"]);
    assert_calls(&exec, "001.sh", 1, 1);
}

#[test]
fn objective_base_first_code_6_5_2_route_to_facts() {
    for (code, expected_exit, kind) in [
        (6, EXIT_HOST_FAULT, "cannot"),
        (5, EXIT_HOST_FAULT, "cannot5"),
        (2, EXIT_HOST_FAULT, "fault"),
    ] {
        let req = single_scenario_req(ScenarioKind::Objective, None, None);
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, "001.sh", code, "");
        let out = run_gate(&req, &mut exec);
        assert_eq!(out.exit_code, expected_exit, "code {code}");
        match kind {
            "cannot" => assert_eq!(cannot_judge_of(out).runs, code.to_string()),
            // P1-3: bare exit 5 -> CannotJudge with runs "5", never NoRoom.
            "cannot5" => assert_cj_reason(&out, "5", "exit 5"),
            _ => assert_eq!(host_fault_of(out).runs, code.to_string()),
        }
    }
}

#[test]
fn objective_base_1_then_5_6_2_route_with_full_runs() {
    for (second, expected_exit, kind) in [
        (5, EXIT_HOST_FAULT, "cannot5"),
        (6, EXIT_HOST_FAULT, "cannot"),
        (2, EXIT_HOST_FAULT, "fault"),
    ] {
        let req = single_scenario_req(ScenarioKind::Objective, None, None);
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, "001.sh", 1, "");
        exec.push(RunTree::Base, "001.sh", second, "");
        let out = run_gate(&req, &mut exec);
        assert_eq!(out.exit_code, expected_exit, "second code {second}");
        let runs = format!("1,{second}");
        match kind {
            "cannot5" => assert_cj_reason(&out, &runs, "exit 5"),
            "cannot" => assert_eq!(cannot_judge_of(out).runs, runs),
            _ => assert_eq!(host_fault_of(out).runs, runs),
        }
    }
}

#[test]
fn cached_unsolved_short_circuits_without_any_call() {
    let req = single_scenario_req(
        ScenarioKind::Objective,
        Some(BaseCacheResult::Unsolved),
        None,
    );
    let mut exec = ScriptedExec::new();
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let v = verdict_of(out);
    assert_eq!(v.reused, vec!["001.sh"]);
    assert!(
        exec.calls.is_empty(),
        "cached unsolved must make zero calls"
    );
}

#[test]
fn cached_solved_skips_base_first_and_runs_candidate() {
    assert_cached_solved_runs_candidate_once();
}

// ---------------------------------------------------------------------------
// Check scenario candidate-first matrix
// ---------------------------------------------------------------------------

/// One scripted Check-pair run; every row in this cluster exercises `001.sh`.
struct CheckStep {
    tree: RunTree,
    code: i32,
    stdout: &'static str,
}

fn check_step(tree: RunTree, code: i32, stdout: &'static str) -> CheckStep {
    CheckStep { tree, code, stdout }
}

/// Materialize a row's scripted queues and run the gate, returning the
/// outcome together with the call trace for count pins.
fn run_check_steps(req: &GateRequest, steps: &[CheckStep]) -> (GateOutcome, ScriptedExec) {
    let mut exec = ScriptedExec::new();
    for step in steps {
        exec.push(step.tree, "001.sh", step.code, step.stdout);
    }
    let out = run_gate(req, &mut exec);
    (out, exec)
}

/// Expected classification of one Check candidate-pair matrix row.
#[derive(Clone, Copy)]
enum CheckPairExpect {
    /// Disjoint-name flake: Accepted with `flakes == passed == ["001.sh"]`,
    /// the given log markers, and exactly two candidate / zero base calls.
    Flake { logs: &'static [&'static str] },
    /// Overlapping names / crashed marker -> exact regression rejection.
    Reject,
    /// Unstable or disjoint base pair -> schema-valid CannotJudge at the
    /// pinned chronological runs label.
    CannotJudge {
        runs: &'static str,
        logs: &'static [&'static str],
        reason: Option<&'static str>,
    },
}

fn assert_check_pair(out: &GateOutcome, exec: &ScriptedExec, expect: CheckPairExpect) {
    match expect {
        CheckPairExpect::Flake { logs } => {
            for needle in logs {
                assert!(
                    log_has(out, needle),
                    "expected log marker {needle:?}; logs: {:?}",
                    out.log_lines
                );
            }
            assert_flake_accepted(out, "001.sh");
            assert_calls(exec, "001.sh", 2, 0);
        }
        CheckPairExpect::Reject => {
            assert_regression_rejected(out, "001.sh");
            assert_calls(exec, "001.sh", 2, 1);
        }
        CheckPairExpect::CannotJudge { runs, logs, reason } => {
            assert_exit(out, EXIT_HOST_FAULT);
            for needle in logs {
                assert!(
                    log_has(out, needle),
                    "expected log marker {needle:?}; logs: {:?}",
                    out.log_lines
                );
            }
            let cj = cannot_judge(out);
            assert_eq!(cj.scenario, "001.sh");
            assert_eq!(cj.runs, runs);
            if let Some(needle) = reason {
                assert!(
                    cj.reason.as_deref().unwrap_or_default().contains(needle),
                    "CannotJudge reason {:?} does not contain {needle:?}",
                    cj.reason
                );
            }
            assert_calls(exec, "001.sh", 2, 2);
        }
    }
}

/// Emit one `#[test] fn <original_name>` per row with the shared Check-pair
/// body; each row carries its verbatim scripted streams and expectation.
macro_rules! check_pair_cases {
    ( $( $name:ident => $expect:expr, $steps:expr ; )+ ) => {
        $(
            #[test]
            fn $name() {
                let req = single_scenario_req(ScenarioKind::Check, None, None);
                let (out, exec) = run_check_steps(&req, $steps);
                assert_check_pair(&out, &exec, $expect);
            }
        )+
    };
}

check_pair_cases! {
    check_candidate_1_0_is_flake_passed_without_base_confirm => CheckPairExpect::Flake {
        logs: &[],
    },
    &[
        check_step(RunTree::Candidate, 1, ""),
        check_step(RunTree::Candidate, 0, ""),
    ];

    // Overlapping failing test names keep the pair out of the disjoint flake
    // branch; the base passing is the exact regression rejection.
    check_pair_1_1_base_0_rejects_exact_sentinel => CheckPairExpect::Reject,
    &[
        check_step(RunTree::Candidate, 1, "FAILED shared_test: candidate first run\n"),
        check_step(RunTree::Candidate, 1, "FAILED shared_test: candidate second run\n"),
        check_step(RunTree::Base, 0, ""),
    ];

    // Codex R3 P1 #9 pin 1: both candidate runs exit 1 and name FAILED
    // tests, but the two name sets are disjoint (each failing test passed in
    // the other run). gate.sh:4203-4206 classifies this as the test-by-test
    // flake rule: the check is recorded as a flake and PASSES the gate
    // (Accepted verdict with `flakes`), and NO base confirmation runs. This
    // is the shell-faithful representation of the task's "flake, no
    // rejection" pin; a CannotJudge fact would diverge from gate.sh.
    check_pair_1_1_disjoint_failed_names_is_flake_passed_without_base => CheckPairExpect::Flake {
        logs: &[
            "no test failed in both runs",
            "alpha_test alpha_other; then beta_test",
        ],
    },
    &[
        check_step(
            RunTree::Candidate,
            1,
            "FAILED alpha_test: alpha assertion failed\nFAILED alpha_other: also alpha\n",
        ),
        check_step(RunTree::Candidate, 1, "FAILED beta_test: beta assertion failed\n"),
    ];

    // Codex R4 P1 #7 positive parity pin: the SAME disjoint `FAILED test_a` /
    // `FAILED test_b` markers on STDOUT (the `out.<n>` stream gate.sh scans)
    // produce the test-by-test flake classification: Accepted,
    // `flakes == ["001.sh"]`, and ZERO base invocations.
    check_pair_1_1_disjoint_markers_on_stdout_is_flake_without_base => CheckPairExpect::Flake {
        logs: &["no test failed in both runs"],
    },
    &[
        check_step(RunTree::Candidate, 1, "FAILED test_a: stdout first-run failure\n"),
        check_step(RunTree::Candidate, 1, "FAILED test_b: stdout second-run failure\n"),
    ];

    // A run that ends with a `CRASHED <target>:` marker names no failing
    // test, so the disjoint-name comparison is refused (gate.sh:4199):
    // the pair goes to the base matrix instead of the flake branch.
    check_pair_1_1_crashed_marker_forces_base_confirmation => CheckPairExpect::Reject,
    &[
        check_step(
            RunTree::Candidate,
            1,
            "FAILED alpha_test: real failure\nCRASHED test-binary: signal 11\n",
        ),
        check_step(RunTree::Candidate, 1, "FAILED beta_test: other failure\n"),
        check_step(RunTree::Base, 0, ""),
    ];

    // Codex R3 P1 #9 pin 3b: base run 3 exits 1 but the second base
    // confirmation exits 0 (the base disagrees with itself) -> unstable
    // base -> CannotJudge with the pinned chronological row `1,1,1,0`,
    // never a candidate rejection or a main_red fact.
    check_pair_1_1_base_1_0_is_unstable_cannot_judge => CheckPairExpect::CannotJudge {
        runs: "1,1,1,0",
        logs: &["do not share the same failing tests"],
        reason: None,
    },
    &[
        check_step(RunTree::Candidate, 1, "FAILED cand_a: x\n"),
        check_step(RunTree::Candidate, 1, "FAILED cand_a: x\n"),
        check_step(RunTree::Base, 1, "FAILED base_only: red once\n"),
        check_step(RunTree::Base, 0, ""),
    ];

    // Both base runs exit 1 but name disjoint failing tests: the two base
    // runs do not agree on WHAT is red, so this is an unstable/host base,
    // not main_red -> CannotJudge (codes row is still `1,1,1,1`).
    check_pair_1_1_base_1_1_disjoint_base_names_is_unstable_cannot_judge => CheckPairExpect::CannotJudge {
        runs: "1,1,1,1",
        logs: &[],
        reason: None,
    },
    &[
        check_step(RunTree::Candidate, 1, "FAILED cand_a: x\n"),
        check_step(RunTree::Candidate, 1, "FAILED cand_a: x\n"),
        check_step(RunTree::Base, 1, "FAILED base_alpha: alpha\n"),
        check_step(RunTree::Base, 1, "FAILED base_beta: beta\n"),
    ];
}

#[test]
fn check_pair_1_1_disjoint_markers_only_on_stderr_falls_to_base_and_rejects() {
    // Codex R4 P1 #7 (stream parity): gate.sh's evidence helpers grep the tee
    // file `$job/out.<n>` (scenario stdout); markers written only to stderr
    // land solely in `$job/log.<n>` and are invisible to failure identity.
    // Here both candidate runs exit 1 with disjoint `FAILED test_a` /
    // `FAILED test_b` lines on STDERR and EMPTY stdout, so the pair is NOT
    // the disjoint flake: exactly one base confirmation runs and passes
    // (exit 0) -> the exact regression Rejected verdict, no flakes.
    let req = single_scenario_req(ScenarioKind::Check, None, None);
    let mut exec = ScriptedExec::new();
    exec.push_full(
        RunTree::Candidate,
        "001.sh",
        1,
        "",
        "FAILED test_a: stderr-only first-run failure\n",
    );
    exec.push_full(
        RunTree::Candidate,
        "001.sh",
        1,
        "",
        "FAILED test_b: stderr-only second-run failure\n",
    );
    exec.push(RunTree::Base, "001.sh", 0, "");
    let out = run_gate(&req, &mut exec);
    assert_regression_rejected(&out, "001.sh");
    let v = verdict(&out);
    assert!(v.flakes.is_empty());
    assert_eq!(v.passed, Vec::<String>::new());
    assert_calls(&exec, "001.sh", 2, 1);
    // If stderr were incorrectly joined into evidence, the disjoint markers
    // would classify this pair as a flake (Accepted, 0 base calls) and the
    // Rejected / one-base assertions above would fail.
}

#[test]
fn check_pair_1_1_base_1_1_shared_failures_is_main_red() {
    // Codex R3 P1 #9 pin 3a: overlapping candidate names (so the candidate
    // pair is not the disjoint flake), base runs 3 and 4 both exit 1 and
    // share a failing test name -> main_red HostFault, on="main", the
    // shared lines as structured failures (first-run messages), runs
    // `1,1,1,1`, exactly two base calls.
    let req = single_scenario_req(ScenarioKind::Check, None, Some("check-tests.sh"));
    let mut exec = ScriptedExec::new();
    exec.push(
        RunTree::Candidate,
        "001.sh",
        1,
        "FAILED cand_shared: candidate failure\n",
    );
    exec.push(
        RunTree::Candidate,
        "001.sh",
        1,
        "FAILED cand_shared: candidate failure again\n",
    );
    exec.push(
        RunTree::Base,
        "001.sh",
        1,
        "FAILED main_red_test: crates/x.rs:1: base run three\nFAILED only_three: t3\n",
    );
    exec.push(
        RunTree::Base,
        "001.sh",
        1,
        "FAILED main_red_test: crates/x.rs:2: base run four\nFAILED only_four: t4\n",
    );
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_HOST_FAULT);
    let json_line = out.fact.as_ref().unwrap().to_json_line();
    let hf = host_fault_of(out);
    assert_eq!(hf.on, "main");
    assert_eq!(hf.runs, "1,1,1,1");
    assert_eq!(hf.scenario, "001.sh");
    assert_eq!(hf.base_check.as_deref(), Some("check-tests.sh"));
    assert_eq!(hf.evidence, None);
    assert!(hf.validator_defects.is_empty());
    // Only the shared name is carried, deduped, in first-run order; the
    // message comes from base run 3's line (the awk `print` of out.3).
    assert_eq!(hf.failures.len(), 1);
    assert_eq!(hf.failures[0].test, "main_red_test");
    assert_eq!(hf.failures[0].message, "crates/x.rs:1: base run three");
    assert!(hf.reason.contains("main is red on it"));
    assert_calls(&exec, "001.sh", 2, 2);
    // The fact JSON is the v1 single-line main_red shape the CLI parses.
    assert!(json_line.starts_with("{\"v\":1,\"host_fault\":true"));
    assert!(json_line.contains("\"on\":\"main\""));
    assert!(json_line.contains("\"failures\":[{\"test\":\"main_red_test\""));
    assert!(!json_line.contains("validator_defect"));
}

#[test]
fn check_pair_1_1_base_5_6_2_route_to_facts() {
    for (base_code, expected_exit, kind, runs) in [
        (5, EXIT_HOST_FAULT, "cannot5", "1,1,5"),
        (6, EXIT_HOST_FAULT, "cannot", "1,1,6"),
        (2, EXIT_HOST_FAULT, "fault", "1,1,2"),
    ] {
        let req = single_scenario_req(ScenarioKind::Check, None, Some("check-tests.sh"));
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Candidate, "001.sh", 1, "");
        exec.push(RunTree::Candidate, "001.sh", 1, "");
        exec.push(RunTree::Base, "001.sh", base_code, "");
        let out = run_gate(&req, &mut exec);
        assert_eq!(out.exit_code, expected_exit, "base code {base_code}");
        match kind {
            // P1-3: bare base exit 5 -> CannotJudge carrying the
            // base_check name (the verdict file's first key).
            "cannot5" => {
                assert_cj_reason(&out, runs, "exit 5");
                assert_eq!(
                    cannot_judge(&out).base_check.as_deref(),
                    Some("check-tests.sh")
                );
            }
            "cannot" => assert_eq!(cannot_judge_of(out).runs, runs),
            _ => {
                // Base confirmation code 2 rides the valid
                // `candidate and base` host-fault shape.
                assert_hf_on(&out, runs, "candidate and base");
            }
        }
    }
}

#[test]
fn check_first_or_second_non_vote_codes_route_through_router() {
    // First candidate code 5/6/127: EVERY non-vote harness code routes to a
    // schema-valid CannotJudge at exit 6 (P1-3/P1-4). In particular 127 no
    // longer produces the invalid `on:"candidate"` HostFault that
    // spawn-cli's `facts::host_fault` rejects (silent Aborted).
    for (code, kind) in [(5, "exit5"), (6, "exit6"), (127, "harness")] {
        let req = single_scenario_req(ScenarioKind::Check, None, None);
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Candidate, "001.sh", code, "");
        let out = run_gate(&req, &mut exec);
        assert_eq!(out.exit_code, EXIT_HOST_FAULT, "first code {code}");
        let line = out.fact.as_ref().expect("fact").to_json_line();
        let cj = cannot_judge_of(out);
        assert_eq!(cj.runs, code.to_string(), "first code {code}");
        assert_eq!(cj.scenario, "001.sh");
        let reason = cj.reason.unwrap_or_default();
        match kind {
            "exit5" => assert!(reason.contains("exit 5"), "{reason}"),
            "exit6" => assert!(reason.contains("cannot be judged"), "{reason}"),
            _ => assert!(reason.contains(&format!("exited {code}")), "{reason}"),
        }
        // The serialized fact must be accepted by the spawn-cli parity reader
        // as a CannotJudge (covered exhaustively in p1_fact_parity.rs).
        assert!(line.contains("\"cannot_judge\":true"));
        assert_calls(&exec, "001.sh", 1, 0);
    }

    // Pair 1,5 on the candidate routes to CannotJudge with the full label
    // and without any base call.
    let req = single_scenario_req(ScenarioKind::Check, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Candidate, "001.sh", 5, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_HOST_FAULT);
    assert!(log_has(&out, "(runs 1,5)"));
    let cj = cannot_judge_of(out);
    assert_eq!(cj.runs, "1,5");
    assert!(cj.reason.unwrap_or_default().contains("exit 5"));
    assert_calls(&exec, "001.sh", 2, 0);

    // Pair 1,127 (second-run harness code) likewise -> CannotJudge "1,127".
    let req = single_scenario_req(ScenarioKind::Check, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Candidate, "001.sh", 127, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_HOST_FAULT);
    assert_eq!(cannot_judge_of(out).runs, "1,127");
    assert_calls(&exec, "001.sh", 2, 0);
}

// ---------------------------------------------------------------------------
// Numbered Objective candidate flow: 1,0 -> base confirm -> third run
// ---------------------------------------------------------------------------

#[test]
fn objective_1_0_base0_third0_is_unstable_cannot_judge() {
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    // Base classification first run = 0 (solved). The late matrix runs b3=0
    // and the confirming b4=0 before the decisive third candidate run.
    exec.push(RunTree::Base, "001.sh", 0, "");
    exec.push(RunTree::Base, "001.sh", 0, "");
    exec.push(RunTree::Base, "001.sh", 0, "");
    // Candidate: 1, 0, then decisive third run 0.
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Candidate, "001.sh", 0, "");
    exec.push(RunTree::Candidate, "001.sh", 0, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_HOST_FAULT);
    let cj = cannot_judge_of(out);
    assert_eq!(cj.runs, "1,0,0");
    assert!(cj.scenario == "001.sh");
    assert_calls(&exec, "001.sh", 3, 3);
}

#[test]
fn objective_1_0_base0_third1_rejects_two_of_three() {
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, ""); // classification solved
    exec.push(RunTree::Base, "001.sh", 0, ""); // late b3 pass
    exec.push(RunTree::Base, "001.sh", 0, ""); // late b4 confirm pass
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Candidate, "001.sh", 0, "");
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let v = verdict_of(out);
    assert_eq!(v.verdict, VerdictKind::Rejected);
    let reason = v.reason.unwrap_or_default();
    assert!(
        reason.starts_with("regression: 001.sh fails on the candidate:"),
        "{reason}"
    );
    assert!(
        reason.contains("two of three candidate runs failed (1,0,1)"),
        "{reason}"
    );
}

#[test]
fn objective_1_0_base0_third_5_6_2_route() {
    // The decisive THIRD candidate run is candidate-side: codes 5/6/2 all
    // route to schema-valid CannotJudge at exit 6. Code 2 used to emit the
    // invalid `on:"candidate"` HostFault (P1-4).
    for (third, kind, runs) in [
        (5, "exit5", "1,0,5"),
        (6, "exit6", "1,0,6"),
        (2, "harness", "1,0,2"),
        (127, "harness", "1,0,127"),
    ] {
        let req = single_scenario_req(ScenarioKind::Objective, None, None);
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, "001.sh", 0, ""); // classification solved
        exec.push(RunTree::Base, "001.sh", 0, ""); // late b3 pass
        exec.push(RunTree::Base, "001.sh", 0, ""); // late b4 confirm pass
        exec.push(RunTree::Candidate, "001.sh", 1, "");
        exec.push(RunTree::Candidate, "001.sh", 0, "");
        exec.push(RunTree::Candidate, "001.sh", third, "");
        let out = run_gate(&req, &mut exec);
        assert_eq!(out.exit_code, EXIT_HOST_FAULT, "third code {third}");
        let cj = cannot_judge_of(out);
        assert_eq!(cj.runs, runs, "third code {third}");
        let reason = cj.reason.unwrap_or_default();
        match kind {
            "exit5" => assert!(reason.contains("exit 5"), "{reason}"),
            "exit6" => assert!(reason.contains("cannot be judged"), "{reason}"),
            _ => assert!(reason.contains(&format!("exited {third}")), "{reason}"),
        }
    }
}

#[test]
fn objective_1_0_base_1_is_validator_defect() {
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, ""); // classification: solved
    exec.push(RunTree::Base, "001.sh", 1, ""); // confirmation: defect
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Candidate, "001.sh", 0, "");
    let out = run_gate(&req, &mut exec);
    assert_validator_defect(&out, "1,0,1");
}

#[test]
fn objective_1_0_base_5_6_2_route_with_combined_runs() {
    for (base_code, expected_exit, kind, runs) in [
        (5, EXIT_HOST_FAULT, "cannot5", "1,0,5"),
        (6, EXIT_HOST_FAULT, "cannot", "1,0,6"),
        (2, EXIT_HOST_FAULT, "fault", "1,0,2"),
    ] {
        let req = single_scenario_req(ScenarioKind::Objective, None, None);
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, "001.sh", 0, "");
        exec.push(RunTree::Base, "001.sh", base_code, "");
        exec.push(RunTree::Candidate, "001.sh", 1, "");
        exec.push(RunTree::Candidate, "001.sh", 0, "");
        let out = run_gate(&req, &mut exec);
        assert_eq!(
            out.exit_code, expected_exit,
            "base confirm code {base_code}"
        );
        match kind {
            "cannot5" => assert_cj_reason(&out, runs, "exit 5"),
            "cannot" => assert_eq!(cannot_judge_of(out).runs, runs),
            _ => {
                // A late BASE run with code 2 is the valid
                // `candidate and base` host-fault shape (no evidence needed
                // unless it is the validator-defect arm).
                assert_hf_on(&out, runs, "candidate and base");
            }
        }
    }
}

#[test]
fn objective_pair_1_1_uses_shared_base_confirm_matrix() {
    // Late double base 0,0 -> exact regression rejection (two candidate votes).
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, ""); // classification solved
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Base, "001.sh", 0, ""); // late b3 passes
    exec.push(RunTree::Base, "001.sh", 0, ""); // late b4 confirms
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    assert_eq!(
        verdict_of(out).reason.as_deref(),
        Some("regression: 001.sh fails on the candidate")
    );
    assert_calls(&exec, "001.sh", 2, 3);

    // Late b3=1 -> validator defect with combined runs `1,1,1` (b4 not run).
    let req2 = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec2 = ScriptedExec::new();
    exec2.push(RunTree::Base, "001.sh", 0, "");
    exec2.push(RunTree::Candidate, "001.sh", 1, "");
    exec2.push(RunTree::Candidate, "001.sh", 1, "");
    exec2.push(RunTree::Base, "001.sh", 1, "");
    let out2 = run_gate(&req2, &mut exec2);
    assert_validator_defect(&out2, "1,1,1");
    assert_calls(&exec2, "001.sh", 2, 2);
}

#[test]
fn objective_candidate_non_vote_codes_never_quietly_reject() {
    // First candidate code 127 -> schema-valid CannotJudge with the raw
    // code in the runs label (P1-4: the old `on:"candidate"` HostFault was
    // rejected by spawn-cli's reader and degraded to Aborted).
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, "");
    exec.push(RunTree::Candidate, "001.sh", 127, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_HOST_FAULT);
    let cj = cannot_judge_of(out);
    assert_eq!(cj.runs, "127");
    assert!(cj.reason.unwrap_or_default().contains("exited 127"));

    // First code 5 (no measured shortfall) -> CannotJudge, exit 6.
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, "");
    exec.push(RunTree::Candidate, "001.sh", 5, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_HOST_FAULT);
    assert!(log_has(&out, "(runs 5)"));
    let cj = cannot_judge_of(out);
    assert_eq!(cj.runs, "5");
    assert!(cj.reason.unwrap_or_default().contains("exit 5"));

    // Pair 1,6 -> CannotJudge.
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, "");
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Candidate, "001.sh", 6, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_HOST_FAULT);
    assert_eq!(cannot_judge_of(out).runs, "1,6");
}

// ---------------------------------------------------------------------------
// Executor launch faults
// ---------------------------------------------------------------------------

#[test]
fn launch_error_with_marker_sentinel_becomes_sandbox_never_started_fault() {
    let req = single_scenario_req(ScenarioKind::Check, None, None);
    let mut exec = ScriptedExec::new();
    exec.push_error(
        RunTree::Candidate,
        "001.sh",
        "sandbox_never_started: launcher marker absent; stderr tail: bwrap: error",
    );
    let out = run_gate(&req, &mut exec);
    let line = json_line(&out);
    // P1-4: every executor Err is a sandbox-never-started fact with the
    // exact evidence sentinel and a valid tree, regardless of the error
    // text's own sentinel.
    assert_sandbox_fault(&out, "candidate", "sandbox_never_started");
    assert!(line.contains("\"on\":\"sandbox\""));
    assert!(line.contains("\"evidence\":\"sandbox_never_started\""));
    assert!(line.contains("\"tree\":\"candidate\""));
}

#[test]
fn generic_executor_error_also_maps_to_valid_sandbox_never_started_fault() {
    // P1-4: an executor error whose text carries NO sentinel (e.g. a profile
    // validation failure or a bwrap plan error) must STILL produce the
    // schema-valid `on:"sandbox"` + `sandbox_never_started` + tree shape;
    // the mapping is unconditional on the error string.
    let req = single_scenario_req(ScenarioKind::Check, None, None);
    let mut exec = ScriptedExec::new();
    exec.push_error(
        RunTree::Candidate,
        "001.sh",
        "sandbox plan failed: bad profile",
    );
    let out = run_gate(&req, &mut exec);
    assert_sandbox_fault(&out, "candidate", "bad profile");
    assert!(host_fault(&out).reason.contains("candidate tree"));
}

#[test]
fn executor_error_on_base_tree_maps_to_sandbox_fault_with_base_tree() {
    // Base-tree executor failures (with and without the sentinel in the
    // error text) map to `tree:"base"` — also accepted by facts::host_fault.
    for message in [
        "sandbox_never_started: marker missing",
        "bwrap: creating namespace failed: Operation not permitted",
    ] {
        let req = single_scenario_req(ScenarioKind::Objective, None, None);
        let mut exec = ScriptedExec::new();
        // The objective's first engine call is the base classification run.
        exec.push_error(RunTree::Base, "001.sh", message);
        let out = run_gate(&req, &mut exec);
        assert_sandbox_fault(&out, "base", message);
        assert_calls(&exec, "001.sh", 0, 1);
    }
}

// ---------------------------------------------------------------------------
// Codex R2 finding 11: global Base-before-Candidate phase ordering and the
// full objective late-base matrix parity with scripts/rsi/gate.sh
// ---------------------------------------------------------------------------

#[test]
fn baseline_phase_runs_every_base_before_any_candidate() {
    let mut req = base_req();
    req.regression_scenarios = vec![
        scenario_spec("001.sh", ScenarioKind::Objective),
        scenario_spec("002.sh", ScenarioKind::Objective),
        scenario_spec("check-x.sh", ScenarioKind::Check),
    ];
    let mut exec = ScriptedExec::new();
    // Task base matrix: exit 1 twice agrees.
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    // 001 base passes once -> solved.
    exec.push(RunTree::Base, "001.sh", 0, "");
    // 002 base fails twice -> unsolved -> reused with no candidate run.
    exec.push(RunTree::Base, "002.sh", 1, "");
    exec.push(RunTree::Base, "002.sh", 1, "");
    // Task candidate 3/3 pass.
    exec.push(RunTree::Candidate, "180.sh", 0, "");
    exec.push(RunTree::Candidate, "180.sh", 0, "");
    exec.push(RunTree::Candidate, "180.sh", 0, "");
    // 001 candidate passes on its first run.
    exec.push(RunTree::Candidate, "001.sh", 0, "");
    // Check-x candidate passes on its first run (Check has no base phase).
    exec.push(RunTree::Candidate, "check-x.sh", 0, "");

    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let v = verdict_of(out);
    assert_eq!(v.verdict, VerdictKind::Accepted);
    // The exact chronological trace proves ALL base executions precede ANY
    // candidate execution, in shell job order (task first, then regressions).
    assert_eq!(
        exec.calls,
        vec![
            (false, "180.sh".to_string()),
            (false, "180.sh".to_string()),
            (false, "001.sh".to_string()),
            (false, "002.sh".to_string()),
            (false, "002.sh".to_string()),
            (true, "180.sh".to_string()),
            (true, "180.sh".to_string()),
            (true, "180.sh".to_string()),
            (true, "001.sh".to_string()),
            (true, "check-x.sh".to_string()),
        ]
    );
    assert_eq!(v.passed, vec!["001.sh", "check-x.sh"]);
    assert_eq!(v.reused, vec!["002.sh"]);
}

#[test]
fn task_candidate_exit6_is_cannot_judge_runs_6() {
    let req = task_only_req(None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Candidate, "180.sh", 6, "");
    let out = run_gate(&req, &mut exec);
    let cj = cj_runs(&out, "6");
    assert_eq!(cj.scenario, "180.sh");
    assert_calls(&exec, "180.sh", 1, 2);
}

#[test]
fn task_candidate_second_run_exit6_is_cannot_judge_runs_6() {
    let req = task_only_req(None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Base, "180.sh", 1, "");
    exec.push(RunTree::Candidate, "180.sh", 0, "METRIC task ms=1\n");
    exec.push(RunTree::Candidate, "180.sh", 6, "");
    let out = run_gate(&req, &mut exec);
    // The printer reports the literal result status "6", not the code list.
    let cj = cj_runs(&out, "6");
    assert_eq!(cj.scenario, "180.sh");
    assert_calls(&exec, "180.sh", 2, 2);
}

#[test]
fn objective_1_0_late_base_0_1_is_validator_defect_without_third_candidate() {
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, ""); // baseline classification: solved
    exec.push(RunTree::Base, "001.sh", 0, ""); // late b3 pass
    exec.push(RunTree::Base, "001.sh", 1, ""); // late b4 -> defect
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Candidate, "001.sh", 0, "");
    let out = run_gate(&req, &mut exec);
    assert_validator_defect(&out, "1,0,0,1");
    assert_calls(&exec, "001.sh", 2, 3);
    assert_eq!(
        exec.calls,
        vec![
            (false, "001.sh".to_string()),
            (true, "001.sh".to_string()),
            (true, "001.sh".to_string()),
            (false, "001.sh".to_string()),
            (false, "001.sh".to_string()),
        ]
    );
}

#[test]
fn objective_1_0_late_base_0_x_routes_with_full_label() {
    for (late_code, expected_exit, kind, runs) in [
        (5, EXIT_HOST_FAULT, "cannot5", "1,0,0,5"),
        (6, EXIT_HOST_FAULT, "cannot", "1,0,0,6"),
        (2, EXIT_HOST_FAULT, "fault", "1,0,0,2"),
    ] {
        let req = single_scenario_req(ScenarioKind::Objective, None, None);
        let mut exec = ScriptedExec::new();
        exec.push(RunTree::Base, "001.sh", 0, ""); // classification
        exec.push(RunTree::Base, "001.sh", 0, ""); // b3 pass
        exec.push(RunTree::Base, "001.sh", late_code, ""); // b4 routes
        exec.push(RunTree::Candidate, "001.sh", 1, "");
        exec.push(RunTree::Candidate, "001.sh", 0, "");
        let out = run_gate(&req, &mut exec);
        assert_eq!(out.exit_code, expected_exit, "late b4 code {late_code}");
        match kind {
            "cannot5" => assert_cj_reason(&out, runs, "exit 5"),
            "cannot" => assert_eq!(cannot_judge_of(out).runs, runs),
            _ => assert_hf_on(&out, runs, "candidate and base"),
        }
        assert_calls(&exec, "001.sh", 2, 3);
    }
}

#[test]
fn objective_pair_1_1_late_base_0_1_is_validator_defect() {
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, ""); // classification
    exec.push(RunTree::Base, "001.sh", 0, ""); // b3 pass
    exec.push(RunTree::Base, "001.sh", 1, ""); // b4 -> defect
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    exec.push(RunTree::Candidate, "001.sh", 1, "");
    let out = run_gate(&req, &mut exec);
    assert_validator_defect(&out, "1,1,0,1");
    assert_calls(&exec, "001.sh", 2, 3);
}

// ---------------------------------------------------------------------------
// Codex R2 finding 12: cache identity is the full v2 key, never the name
// ---------------------------------------------------------------------------

#[test]
fn base_cache_full_key_hit_skips_base_phase() {
    assert_cached_solved_runs_candidate_once();
}

#[test]
fn base_cache_matching_inputs_key_is_found_by_derived_lookup() {
    // Codex R3 P1 #10 (a): a store entry keyed by the explicit v2 envelope
    // over the canonical evaluation inputs is found through
    // `gate_base_cache_key`'s internal derivation — the engine never takes a
    // caller-supplied key string, yet matching inputs produce the same typed
    // `BaseCacheKey` and the cached Unsolved disposition short-circuits.
    let mut req = single_scenario_req(ScenarioKind::Objective, None, None);
    let explicit = BaseCacheKey::compute_v2(&fixed_test_key_inputs());
    assert_eq!(
        gate_base_cache_key(&req, "001.sh").expect("valid cache fingerprints"),
        explicit
    );
    req.base_cache.insert(explicit, BaseCacheResult::Unsolved);

    let mut exec = ScriptedExec::new();
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let v = verdict_of(out);
    assert_eq!(v.reused, vec!["001.sh"]);
    assert!(
        exec.calls.is_empty(),
        "matching key must hit with zero calls"
    );
}

/// One mutation applied to the canonical cache-matrix request.
type CacheMutation = fn(&mut GateRequest);

#[test]
fn base_cache_mutating_any_input_misses_stale_typed_entry() {
    // Codex R3 P1 #10 (b): for EVERY evaluation dimension, a store entry
    // keyed under the canonical baseline key is stale once the current
    // inputs mutate that dimension. The internally derived key changes, the
    // typed lookup misses even though the store still holds the old entry,
    // and the gate re-runs the uncached base classification (one Base call)
    // instead of reusing the stale Solved disposition.
    let mutations: [(&str, CacheMutation); 8] = [
        ("scenario_bytes", |req| {
            req.cache_fingerprints.scenario_bytes.insert(
                "001.sh".to_string(),
                b"#!/bin/sh\nexit 1\n# mutated bytes".to_vec(),
            );
        }),
        ("base_commit", |req| {
            req.base_commit = "3333333333333333333333333333333333333333".to_string();
        }),
        ("gate_key", |req| {
            req.cache_fingerprints.gate_key = "mutated-gate-key".to_string();
        }),
        ("toolchain_key", |req| {
            req.cache_fingerprints.toolchain_key = "mutated-toolchain-key".to_string();
        }),
        ("scenarios_key", |req| {
            req.cache_fingerprints.scenarios_key = "mutated-scenarios-key".to_string();
        }),
        ("binds_key", |req| {
            req.cache_fingerprints.binds_key = "mutated-binds-key".to_string();
        }),
        ("runs_alone", |req| {
            req.cache_fingerprints
                .runs_alone
                .insert("001.sh".to_string(), true);
        }),
        ("depends_on", |req| {
            req.cache_fingerprints.depends_on.insert(
                "001.sh".to_string(),
                vec![("controller/helper.sh".to_string(), b"echo dep".to_vec())],
            );
        }),
    ];

    for (dimension, mutate) in mutations {
        let mut req = single_scenario_req(ScenarioKind::Objective, None, None);
        let baseline_key = gate_base_cache_key(&req, "001.sh").expect("valid fingerprints");
        assert_eq!(baseline_key.as_str(), fixed_test_cache_key());
        // Stale disposition recorded under the canonical baseline identity.
        req.base_cache
            .insert(baseline_key.clone(), BaseCacheResult::Solved);

        mutate(&mut req);
        let current_key = gate_base_cache_key(&req, "001.sh").expect("valid fingerprints");
        assert_ne!(
            current_key, baseline_key,
            "dimension `{dimension}` must change the derived key"
        );
        assert!(
            !req.base_cache.contains_key(&current_key),
            "stale store must not contain the mutated current key (`{dimension}`)"
        );

        let mut exec = ScriptedExec::new();
        // Cache miss -> uncached objective base classification: first base
        // run exits 0 = Solved; the candidate then runs once and passes.
        exec.push(RunTree::Base, "001.sh", 0, "");
        exec.push(RunTree::Candidate, "001.sh", 0, "");
        let out = run_gate(&req, &mut exec);
        assert_eq!(out.exit_code, EXIT_OK, "dimension `{dimension}`");
        let v = verdict_of(out);
        assert_eq!(v.passed, vec!["001.sh"], "dimension `{dimension}`");
        assert_eq!(
            exec.call_count(RunTree::Base, "001.sh"),
            1,
            "dimension `{dimension}`: stale cache must miss and reclassify"
        );
        assert_eq!(
            exec.call_count(RunTree::Candidate, "001.sh"),
            1,
            "dimension `{dimension}`"
        );
    }
}

// ---------------------------------------------------------------------------
// Audit 47 GT-11: gate_base_cache_key fails closed on missing/empty inputs
// ---------------------------------------------------------------------------

#[test]
fn gt11_base_cache_key_fails_closed_on_missing_bytes_or_empty_fingerprints() {
    let req = single_scenario_req(ScenarioKind::Objective, None, None);
    assert!(gate_base_cache_key(&req, "001.sh").is_ok());

    let expect_err = |req: &GateRequest, name: &str, needle: &str| {
        let err =
            gate_base_cache_key(req, name).expect_err("invalid cache inputs must fail closed");
        assert!(
            err.contains(needle),
            "expected error containing `{needle}`, got `{err}`"
        );
    };

    for key in ["gate_key", "toolchain_key", "scenarios_key", "binds_key"] {
        let mut bad = req.clone();
        match key {
            "gate_key" => bad.cache_fingerprints.gate_key.clear(),
            "toolchain_key" => bad.cache_fingerprints.toolchain_key.clear(),
            "scenarios_key" => bad.cache_fingerprints.scenarios_key.clear(),
            "binds_key" => bad.cache_fingerprints.binds_key.clear(),
            _ => unreachable!(),
        }
        expect_err(&bad, "001.sh", key);
    }

    let mut missing = req.clone();
    missing.cache_fingerprints.scenario_bytes.remove("001.sh");
    expect_err(&missing, "001.sh", "scenario bytes");

    let mut empty = req.clone();
    empty
        .cache_fingerprints
        .scenario_bytes
        .insert("001.sh".to_string(), Vec::new());
    expect_err(&empty, "001.sh", "empty");

    expect_err(&req, "other.sh", "scenario bytes");
}

#[test]
fn gt11_invalid_fingerprints_cannot_hit_stale_empty_base_cache_entry() {
    let mut req = single_scenario_req(ScenarioKind::Objective, None, None);
    let stale_inputs = BaseCacheKeyInputs {
        base_commit: &req.base_commit,
        scenario_name: "001.sh",
        scenario_bytes: b"",
        gate_key: "",
        toolchain_key: "",
        scenarios_key: "",
        binds_key: "",
        runs_alone: false,
        depends_on: &[],
    };
    let stale_key = BaseCacheKey::compute_v2(&stale_inputs);
    req.cache_fingerprints = CacheFingerprints::default();
    req.base_cache.insert(stale_key, BaseCacheResult::Unsolved);

    let mut exec = ScriptedExec::new();
    exec.push(RunTree::Base, "001.sh", 0, "");
    exec.push(RunTree::Candidate, "001.sh", 0, "");
    let out = run_gate(&req, &mut exec);
    assert_eq!(out.exit_code, EXIT_OK);
    let v = verdict_of(out);
    assert!(v.reused.is_empty(), "stale cache entry must not be reused");
    assert_eq!(v.passed, vec!["001.sh"]);
    assert_eq!(
        exec.call_count(RunTree::Base, "001.sh"),
        1,
        "base must be classified uncached instead of trusting a stale empty-fingerprint entry"
    );
}
