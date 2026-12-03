//! Exact v1 JSON facts and verdict writer compatible with
//! `crates/spawn-cli/src/gate/decision.rs` and `facts.rs`.

use serde::{Deserialize, Serialize};

/// Clean verdict exit status (accepted or rejected).
pub const EXIT_OK: i32 = 0;

/// Base disagreed with itself across two runs (exited 1, then 0).
pub const EXIT_BASE_DISAGREES: i32 = 4;

/// Host lacked disk room or scenario slot capacity.
pub const EXIT_NO_ROOM: i32 = 5;

/// Host/harness fault, validator defect, red main, or cannot-judge outcome.
pub const EXIT_HOST_FAULT: i32 = 6;

/// Verdict polarity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerdictKind {
    /// Candidate passed all checks and scenarios.
    Accepted,
    /// Candidate failed a policy check, task scenario, or regression.
    Rejected,
}

/// Failing test inside a `main_red` host-fault record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedFailure {
    /// Failing test name.
    pub test: String,
    /// Failure message.
    pub message: String,
}

/// One load-sensitive scenario record embedded in a `cannot_judge` fact.
///
/// The field order is the exact order of the JSON object written by
/// `gate.sh`'s `solo_run` (`{"scenario","runs","base","solo_ms","base_ms"}`)
/// and produced by `spawn-gate load-sensitive-record`; serde serializes
/// struct fields in declaration order, so reordering would break byte
/// parity with the shell line. All fields except `scenario` default so
/// legacy shell lines carrying only `{"scenario":"…"}` still parse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct LoadSensitiveEntry {
    /// Scenario file name.
    pub scenario: String,
    /// Run summary under load and alone (the shell `runs` expansion).
    #[serde(default)]
    pub runs: String,
    /// Base run summary (the shell `base` expansion).
    #[serde(default)]
    pub base: String,
    /// Candidate solo run elapsed milliseconds.
    #[serde(default)]
    pub solo_ms: u64,
    /// Base run elapsed milliseconds, one per base run.
    #[serde(default)]
    pub base_ms: Vec<u64>,
}

/// Apply the character-deletion half of the legacy `json_string` shell rule
/// (`tr -d '\000-\010\013-\037'`) before serde performs RFC 8259 escaping.
///
/// The shell pipeline deletes U+0000–U+0008 and U+000B–U+001F (which keeps
/// TAB `0x09` and LF `0x0A`), then `sed`/`awk` escape `\`, `"`, TAB and LF.
/// Feeding the filtered string to serde_json yields the identical JSON body:
/// serde escapes `"`/`\`/TAB/LF the same way and preserves UTF-8 and DEL
/// (`U+007F`) exactly as the byte-oriented shell pipeline did.
pub fn shell_json_safe(input: &str) -> String {
    input
        .chars()
        .filter(|c| {
            let code = *c as u32;
            code > 0x08 && !(0x0B..=0x1F).contains(&code)
        })
        .collect()
}

/// Terminal v1 verdict JSON line (`"v":1,"verdict":"accepted"|"rejected",...`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateVerdict {
    /// Fact schema version (always `1`).
    pub v: u64,
    /// Accepted or rejected.
    pub verdict: VerdictKind,
    /// Human-readable rejection or summary reason.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Single `METRIC` stdout line captured from the task scenario.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,
    /// Regressions that failed once and passed on candidate retry.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flakes: Vec<String>,
    /// Regressions executed on candidate that passed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub passed: Vec<String>,
    /// Regressions skipped because cached base results were reused.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reused: Vec<String>,
    /// Regressions failing on both candidate and base (validator defect).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub validator_defects: Vec<String>,
    /// Regressions skipped due to owner quarantine.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quarantined: Vec<String>,
    /// Base check that recovered if `SPAWN_GATE_BASE_CHECK` was set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_check: Option<String>,
    /// Unsolved scenarios that were already red on `main`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub main_red_scenarios: Vec<String>,
    /// Baseline commit SHA.
    pub base: String,
    /// Candidate commit SHA.
    pub candidate: String,
}

/// Host fault or validator defect JSON line (`exit 6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostFaultFact {
    /// Fact schema version (always `1`).
    pub v: u64,
    /// Always `true`.
    pub host_fault: bool,
    /// Scenario file name.
    pub scenario: String,
    /// Phase where it failed (`base`, `candidate and base`, `sandbox`, `test server`, `main`).
    pub on: String,
    /// Recorded run exit summary (e.g., `"1,0"` or `"2"`).
    pub runs: String,
    /// Explanation.
    pub reason: String,
    /// Named failing tests when `on == "main"`.
    ///
    /// Declared immediately after `reason` (and skipped when empty) so the
    /// serialized order matches `gate.sh main_red`:
    /// `…,"reason":…,"failures":[…],"base_check":…,…`. Generic host faults
    /// leave this empty and the key is omitted, so their next key is
    /// `evidence` exactly as in `gate.sh host_fault`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<RedFailure>,
    /// Optional structured evidence sentinel (`validator_defect`, `sandbox_never_started`, ...).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    /// Optional failing sandbox tree (`gate` | `candidate`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tree: Option<String>,
    /// Scenarios flagged as validator defects.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub validator_defects: Vec<String>,
    /// Optional recovered base check.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_check: Option<String>,
    /// Optional scenarios already red on main.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub main_red_scenarios: Vec<String>,
    /// Baseline commit SHA.
    pub base: String,
    /// Candidate commit SHA.
    pub candidate: String,
}

/// Cannot-judge JSON line (`exit 6`).
///
/// Field order matches `gate.sh cannot_judge` byte-for-byte:
/// `v,cannot_judge,scenario,runs,prerequisite?,reason?,load_sensitive?,
/// base_check?,main_red_scenarios?,base,candidate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CannotJudgeFact {
    /// Fact schema version (always `1`).
    pub v: u64,
    /// Always `true`.
    pub cannot_judge: bool,
    /// Scenario name.
    pub scenario: String,
    /// Run codes observed.
    pub runs: String,
    /// Optional prerequisite the host lacks (the shell `$3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prerequisite: Option<String>,
    /// Why the gate itself cannot judge (the shell `$4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Load-sensitive scenarios encountered (raw shell JSON objects).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub load_sensitive: Vec<LoadSensitiveEntry>,
    /// Recovered base check name when the fact was produced while running a
    /// `check` scenario with `SPAWN_GATE_BASE_CHECK` set (for example
    /// `check-tests.sh`). Omitted from JSON when absent so older consumers
    /// keep parsing the fact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_check: Option<String>,
    /// Scenarios already red on `main` accumulated during this gate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub main_red_scenarios: Vec<String>,
    /// Baseline commit SHA (always emitted by the cutover CLI; defaulted for
    /// legacy shell lines that omitted it).
    #[serde(default)]
    pub base: String,
    /// Candidate commit SHA (see [`Self::base`]).
    #[serde(default)]
    pub candidate: String,
}

/// No-room JSON line (`exit 5`).
///
/// Two shell shapes share this type. The disk preflight line
/// (`gate.sh` disk-room case) is `v,no_room,free_kb,min_gb,tmpdir` with no
/// commits; the slot-wait line (`slot_no_room`) is
/// `v,no_room,check,waited_ms,budget,scenario,base_check?,
/// main_red_scenarios?,base,candidate`. Fields are ordered so each shape
/// serializes in its exact shell order once absent fields are skipped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoRoomFact {
    /// Fact schema version (always `1`).
    pub v: u64,
    /// Always `true`.
    pub no_room: bool,
    /// Available KiB on disk (disk preflight shape).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_kb: Option<u64>,
    /// Configured minimum GiB (disk preflight shape).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_gb: Option<u64>,
    /// Measured directory (disk preflight shape).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tmpdir: Option<String>,
    /// Optional check name (`"host scenario slot"` for the slot shape).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<String>,
    /// Milliseconds waited for scenario slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waited_ms: Option<u64>,
    /// Slot wait budget in milliseconds (`$gate_slots` in the shell line).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<u64>,
    /// Scenario basename that gave up waiting for a slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<String>,
    /// Recovered base check name when the no-room fact was produced while
    /// running a `check` scenario with `SPAWN_GATE_BASE_CHECK` set. Omitted
    /// from JSON when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_check: Option<String>,
    /// Scenarios already red on `main` accumulated during this gate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub main_red_scenarios: Vec<String>,
    /// Baseline commit SHA (slot shape only; `None` for the disk line).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    /// Candidate commit SHA (slot shape only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate: Option<String>,
}

/// Unified typed gate fact written to `SPAWN_GATE_VERDICT`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GateFact {
    /// Normal accepted or rejected verdict (`exit 0`).
    Verdict(GateVerdict),
    /// Host or validator fault (`exit 6`).
    HostFault(HostFaultFact),
    /// Host cannot judge scenario (`exit 6`).
    CannotJudge(CannotJudgeFact),
    /// Insufficient room (`exit 5`).
    NoRoom(NoRoomFact),
}

impl GateFact {
    /// Process exit code associated with this fact (`0`, `5`, or `6`).
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::Verdict(_) => EXIT_OK,
            Self::HostFault(_) | Self::CannotJudge(_) => EXIT_HOST_FAULT,
            Self::NoRoom(_) => EXIT_NO_ROOM,
        }
    }

    /// Serialize this fact as a single-line JSON object starting with `"v":1`.
    pub fn to_json_line(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{\"v\":1}".to_string())
    }
}

/// Extract the `METRIC` line from task-scenario stdout (`^METRIC [A-Za-z0-9_]+( [a-z]+=[0-9.]+)*$`).
///
/// Matches `scripts/rsi/gate.sh`: returns `Some` iff **exactly one** valid `METRIC`
/// line appears on stdout (multiple lines mean candidate code could have forged one).
pub fn extract_metric_line(stdout: &str) -> Option<String> {
    let mut matches = stdout.lines().filter(|line| is_valid_metric_line(line));
    let first = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    Some(first.to_string())
}

fn is_valid_metric_line(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("METRIC ") else {
        return false;
    };
    let mut parts = rest.split(' ');
    let Some(name) = parts.next() else {
        return false;
    };
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return false;
    }
    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return false;
        };
        if k.is_empty()
            || !k.bytes().all(|b| b.is_ascii_lowercase())
            || v.is_empty()
            || !v.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        {
            return false;
        }
    }
    true
}
