//! Contract tests for the v1 gate verdict/fact JSON schema.
//!
//! The shapes and exit-code mapping here are pinned against the readers in
//! `crates/spawn-cli/src/gate/facts.rs` and the constants in
//! `crates/spawn-cli/src/gate/mod.rs` (`NO_ROOM_EXIT = 5`,
//! `HOST_FAULT_EXIT = 6`, `BASE_DISAGREES_EXIT = 4`) and
//! `crates/spawn-cli/src/gate/decision.rs` (`FACT_VERSION = 1`,
//! `CHECK_TESTS_REGRESSION = "regression: check-tests.sh fails on the candidate"`).
//! `spawn-gate` must emit exactly the lines those readers accept.

#![allow(missing_docs)]

use spawn_gate::{
    CannotJudgeFact, EXIT_BASE_DISAGREES, EXIT_HOST_FAULT, EXIT_NO_ROOM, EXIT_OK, GateFact,
    GateVerdict, HostFaultFact, LoadSensitiveEntry, NoRoomFact, RedFailure, VerdictKind,
};

const SENTINEL: &str = "regression: check-tests.sh fails on the candidate";
const BASE_SHA: &str = "1111111111111111111111111111111111111111";
const CAND_SHA: &str = "2222222222222222222222222222222222222222";

fn rejected_verdict() -> GateVerdict {
    GateVerdict {
        v: 1,
        verdict: VerdictKind::Rejected,
        reason: Some(SENTINEL.to_string()),
        metric: None,
        flakes: vec![],
        passed: vec!["check-tests.sh".to_string()],
        reused: vec![],
        validator_defects: vec![],
        quarantined: vec![],
        base_check: None,
        main_red_scenarios: vec![],
        base: BASE_SHA.to_string(),
        candidate: CAND_SHA.to_string(),
    }
}

fn parse_fact(line: &str) -> GateFact {
    serde_json::from_str(line).expect("our own fact must deserialize")
}

/// Pin the shared v1 line contract: exactly one line, leading version key,
/// the fact's exit-code mapping and `v == 1` as a generic JSON value.
fn assert_v1_line(line: &str, expected_exit: i32) -> GateFact {
    assert!(
        !line.contains('\n'),
        "fact line must be single-line: {line}"
    );
    assert!(
        line.starts_with("{\"v\":1,"),
        "fact line must lead with the version key: {line}"
    );
    let fact = parse_fact(line);
    assert_eq!(fact.exit_code(), expected_exit);
    let value: serde_json::Value = serde_json::from_str(line).expect("json value");
    assert_eq!(value["v"], 1);
    fact
}

fn as_verdict(fact: GateFact) -> GateVerdict {
    match fact {
        GateFact::Verdict(v) => v,
        other => panic!("expected Verdict, got {other:?}"),
    }
}

fn as_host_fault(fact: GateFact) -> HostFaultFact {
    match fact {
        GateFact::HostFault(f) => f,
        other => panic!("expected HostFault, got {other:?}"),
    }
}

fn as_cannot_judge(fact: GateFact) -> CannotJudgeFact {
    match fact {
        GateFact::CannotJudge(f) => f,
        other => panic!("expected CannotJudge, got {other:?}"),
    }
}

fn as_no_room(fact: GateFact) -> NoRoomFact {
    match fact {
        GateFact::NoRoom(f) => f,
        other => panic!("expected NoRoom, got {other:?}"),
    }
}

#[test]
fn exit_code_constants_match_spawn_cli_contract() {
    // Literal parity with spawn-cli/src/gate/mod.rs:132-143.
    assert_eq!(EXIT_OK, 0);
    assert_eq!(EXIT_BASE_DISAGREES, 4);
    assert_eq!(EXIT_NO_ROOM, 5);
    assert_eq!(EXIT_HOST_FAULT, 6);
}

#[test]
fn every_fact_serializes_as_one_v1_line() {
    let facts: Vec<GateFact> = vec![
        GateFact::Verdict(rejected_verdict()),
        GateFact::HostFault(HostFaultFact {
            v: 1,
            host_fault: true,
            scenario: "check-tests.sh".to_string(),
            on: "candidate and base".to_string(),
            runs: "1,1".to_string(),
            reason: SENTINEL.to_string(),
            evidence: Some("validator_defect".to_string()),
            tree: Some("candidate".to_string()),
            validator_defects: vec!["check-tests.sh".to_string()],
            base_check: None,
            main_red_scenarios: vec![],
            failures: vec![],
            base: BASE_SHA.to_string(),
            candidate: CAND_SHA.to_string(),
        }),
        GateFact::CannotJudge(CannotJudgeFact {
            v: 1,
            cannot_judge: true,
            scenario: "001.sh".to_string(),
            runs: "2".to_string(),
            prerequisite: None,
            reason: None,
            load_sensitive: vec![LoadSensitiveEntry {
                scenario: "002.sh".to_string(),
                ..LoadSensitiveEntry::default()
            }],
            base_check: None,
            main_red_scenarios: vec![],
            base: BASE_SHA.to_string(),
            candidate: CAND_SHA.to_string(),
        }),
        GateFact::NoRoom(NoRoomFact {
            v: 1,
            no_room: true,
            check: None,
            free_kb: Some(1024),
            min_gb: Some(20),
            tmpdir: Some("/var/tmp/spawn".to_string()),
            waited_ms: None,
            budget: None,
            scenario: None,
            base_check: None,
            main_red_scenarios: vec![],
            base: None,
            candidate: None,
        }),
    ];

    let expected_exits = [0, 6, 6, 5];
    for (fact, expected_exit) in facts.iter().zip(expected_exits) {
        let line = fact.to_json_line();
        assert_v1_line(&line, expected_exit);

        // The line must parse back into the same typed fact.
        let roundtrip = parse_fact(&line);
        assert_eq!(&roundtrip, fact);
    }
}

#[test]
fn rejected_sentinel_line_matches_decision_contract() {
    let line = GateFact::Verdict(rejected_verdict()).to_json_line();
    let value: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(value["verdict"], "rejected");
    assert_eq!(value["reason"], SENTINEL);
    // decision.rs matches verdict.reason by exact equality against the
    // verbatim integrate::host sentinel.
    assert_eq!(
        value["reason"].as_str().unwrap(),
        "regression: check-tests.sh fails on the candidate"
    );

    let v = as_verdict(parse_fact(&line));
    assert_eq!(v.verdict, VerdictKind::Rejected);
    assert_eq!(v.reason.as_deref(), Some(SENTINEL));
    assert_eq!(v.base, BASE_SHA);
    assert_eq!(v.candidate, CAND_SHA);
}

#[test]
fn shell_shaped_validator_defect_is_readable() {
    // Exact shape accepted by spawn-cli facts.rs `validator_defect`:
    // host_fault=true, no verdict key, on="candidate and base",
    // evidence="validator_defect", non-empty validator_defects.
    let line = format!(
        r#"{{"v":1,"host_fault":true,"scenario":"check-tests.sh","on":"candidate and base","runs":"1,1","reason":"{SENTINEL}","evidence":"validator_defect","tree":"candidate","validator_defects":["check-tests.sh"],"base":"{BASE_SHA}","candidate":"{CAND_SHA}"}}"#
    );
    let value: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(value["host_fault"], true);
    assert!(value.get("verdict").is_none());
    assert_eq!(value["on"], "candidate and base");
    assert_eq!(value["evidence"], "validator_defect");
    assert_eq!(value["validator_defects"][0], "check-tests.sh");

    let fact = parse_fact(&line);
    assert_eq!(fact.exit_code(), EXIT_HOST_FAULT);
    let f = as_host_fault(fact);
    assert_eq!(f.on, "candidate and base");
    assert_eq!(f.evidence.as_deref(), Some("validator_defect"));
    assert_eq!(f.validator_defects, vec!["check-tests.sh".to_string()]);
}

#[test]
fn shell_shaped_main_red_carries_named_failures() {
    // facts.rs `main_red`: host_fault + on="main" + check-style scenario +
    // at least one {"test","message"} failure.
    let line = r#"{"v":1,"host_fault":true,"scenario":"check-schema-upgrade.sh","on":"main","runs":"1","reason":"main is already red","failures":[{"test":"test_schema_roundtrip","message":"assertion failed at schema.sql:42"}],"base":"1111111111111111111111111111111111111111","candidate":"2222222222222222222222222222222222222222"}"#;
    let fact = parse_fact(line);
    assert_eq!(fact.exit_code(), EXIT_HOST_FAULT);
    let f = as_host_fault(fact);
    assert_eq!(f.on, "main");
    assert_eq!(f.failures.len(), 1);
    assert_eq!(
        f.failures[0],
        RedFailure {
            test: "test_schema_roundtrip".to_string(),
            message: "assertion failed at schema.sql:42".to_string(),
        }
    );
}

#[test]
fn shell_shaped_cannot_judge_ignores_unknown_base_candidate() {
    // The shell-written cannot-judge line may carry extra base/candidate
    // keys; serde ignores unknown fields and load_sensitive entries keep
    // only their scenario.
    let line = r#"{"v":1,"cannot_judge":true,"scenario":"001-task.sh","runs":"2","load_sensitive":[{"scenario":"002-load.sh"},{"scenario":"003-load.sh"}],"base":"aaa","candidate":"bbb"}"#;
    let fact = parse_fact(line);
    assert_eq!(fact.exit_code(), EXIT_HOST_FAULT);
    let f = as_cannot_judge(fact);
    assert_eq!(f.scenario, "001-task.sh");
    assert_eq!(
        f.load_sensitive,
        vec![
            LoadSensitiveEntry {
                scenario: "002-load.sh".to_string(),
                ..LoadSensitiveEntry::default()
            },
            LoadSensitiveEntry {
                scenario: "003-load.sh".to_string(),
                ..LoadSensitiveEntry::default()
            }
        ]
    );
}

#[test]
fn shell_shaped_no_room_disk_and_slot() {
    // facts.rs `no_room` disk shape.
    let disk = r#"{"v":1,"no_room":true,"free_kb":1024,"min_gb":20,"tmpdir":"/var/tmp/spawn"}"#;
    let disk_fact = parse_fact(disk);
    assert_eq!(disk_fact.exit_code(), EXIT_NO_ROOM);
    let f = as_no_room(disk_fact);
    assert_eq!(f.free_kb, Some(1024));
    assert_eq!(f.min_gb, Some(20));
    assert_eq!(f.tmpdir.as_deref(), Some("/var/tmp/spawn"));
    assert!(f.check.is_none());

    // Slot-wait shape: check == "host scenario slot" with waited_ms/budget.
    let slot =
        r#"{"v":1,"no_room":true,"check":"host scenario slot","waited_ms":30000,"budget":60000}"#;
    let slot_fact = parse_fact(slot);
    assert_eq!(slot_fact.exit_code(), EXIT_NO_ROOM);
    let f = as_no_room(slot_fact);
    assert_eq!(f.check.as_deref(), Some("host scenario slot"));
    assert_eq!(f.waited_ms, Some(30000));
    assert_eq!(f.budget, Some(60000));
    assert!(f.free_kb.is_none());
}

#[test]
fn accepted_verdict_minimal_shape() {
    let line = r#"{"v":1,"verdict":"accepted","base":"abc","candidate":"def"}"#;
    let v = as_verdict(parse_fact(line));
    assert_eq!(v.verdict, VerdictKind::Accepted);
    assert_eq!(v.base, "abc");
    assert_eq!(v.candidate, "def");
    assert!(v.reason.is_none());
}

#[test]
fn base_check_roundtrips_on_all_fact_kinds_and_omits_when_absent() {
    // The recovered SPAWN_GATE_BASE_CHECK name must appear on every fact
    // emitted while a check scenario runs, and old shell lines without the
    // field must still deserialize to None.
    let with_check = CannotJudgeFact {
        v: 1,
        cannot_judge: true,
        scenario: "check-tests.sh".to_string(),
        runs: "6".to_string(),
        prerequisite: None,
        reason: None,
        load_sensitive: vec![],
        base_check: Some("check-tests.sh".to_string()),
        main_red_scenarios: vec![],
        base: BASE_SHA.to_string(),
        candidate: CAND_SHA.to_string(),
    };
    let line = GateFact::CannotJudge(with_check.clone()).to_json_line();
    let value: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(value["base_check"], "check-tests.sh");
    let f = as_cannot_judge(parse_fact(&line));
    assert_eq!(f.base_check.as_deref(), Some("check-tests.sh"));

    let no_room = NoRoomFact {
        v: 1,
        no_room: true,
        check: None,
        free_kb: None,
        min_gb: None,
        tmpdir: None,
        waited_ms: None,
        budget: None,
        scenario: None,
        base_check: Some("check-tests.sh".to_string()),
        main_red_scenarios: vec![],
        base: Some(BASE_SHA.to_string()),
        candidate: Some(CAND_SHA.to_string()),
    };
    let line = GateFact::NoRoom(no_room).to_json_line();
    assert!(line.contains("\"base_check\":\"check-tests.sh\""));

    let host = HostFaultFact {
        v: 1,
        host_fault: true,
        scenario: "check-tests.sh".to_string(),
        on: "candidate and base".to_string(),
        runs: "1,1".to_string(),
        reason: SENTINEL.to_string(),
        evidence: Some("validator_defect".to_string()),
        tree: None,
        validator_defects: vec!["check-tests.sh".to_string()],
        base_check: Some("check-tests.sh".to_string()),
        main_red_scenarios: vec![],
        failures: vec![],
        base: BASE_SHA.to_string(),
        candidate: CAND_SHA.to_string(),
    };
    let line = GateFact::HostFault(host).to_json_line();
    assert!(line.contains("\"base_check\":\"check-tests.sh\""));

    // Shell-shaped line without base_check still parses to None.
    let legacy = r#"{"v":1,"cannot_judge":true,"scenario":"check-tests.sh","runs":"6"}"#;
    let f = as_cannot_judge(parse_fact(legacy));
    assert!(f.base_check.is_none());
}
