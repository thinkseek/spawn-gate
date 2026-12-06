//! Failure-line classifiers shared by the Rust gate engine ([`crate::runner`])
//! and the shell cutover (`scripts/rsi/gate.sh` calls
//! `spawn-gate classify-failures …`).
//!
//! Every function here is a line-oriented port of the `awk`/`grep` helpers in
//! `gate.sh` (`new_failures`, `crashed_lines`, `shared_failed`,
//! `failed_names`), including the exact output framing:
//!
//! - `names` prints space-joined test names with **no trailing newline**
//!   (the shell `printf` has no `\n`);
//! - `crashed` prints full matching lines, first-seen deduped, LF-framed;
//! - `new` prints bare test names (plus `(no FAILED line)` markers),
//!   globally first-seen deduped and LF-framed;
//! - `shared` writes the verbatim first-run `FAILED` lines whose test also
//!   failed in the second run to a destination file and exits `0` iff that
//!   file is non-empty (the shell `[ -s "$3" ]`).
//!
//! Field splitting mirrors awk's default `FS`: runs of ASCII spaces and tabs
//! separate fields with leading/trailing runs ignored; carriage returns and
//! other control/Unicode whitespace are **not** separators. Records are
//! split on `\n` only, so a trailing `\r` from CRLF input stays part of
//! the record exactly as awk's `$0` keeps it, and the verbatim `shared` /
//! `crashed` output preserves that CR before the LF framing (issue #475).
//! The verdict emitter's `shell_json_safe` deletes the control character
//! when the line is later serialized.
//!
//! Exit-code contract (the shell cut-over treats anything other than the
//! documented codes as a fail-closed infrastructure abort):
//!
//! - `0` — success. For `shared`, the intersection was non-empty and the
//!   destination was written; for `new`/`crashed`/`names` the output was
//!   produced.
//! - `1` — `shared` only: the two runs have a valid, empty intersection
//!   (genuinely disjoint failures → a flake, not a main-red). The empty
//!   destination is still created.
//! - `2` — CLI usage/parse error (wrong subcommand or argument count).
//! - `3` — infrastructure I/O error: an input log cannot be read or the
//!   `shared` destination cannot be created/written. Callers MUST abort the
//!   gate instead of treating empty output as "no failures".
//!
//! Logs are read as raw bytes and decoded with [`String::from_utf8_lossy`]:
//! scenario logs may contain arbitrary bytes (test binaries print them), and
//! non-UTF-8 content must never turn a classification into an I/O failure.
//! The ASCII markers (`FAILED `, `CRASHED `) and test tokens survive lossy
//! decoding unchanged; invalid bytes become U+FFFD inside message text.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fs;
use std::io::Write as _;
use std::process::ExitCode;

use crate::verdict::RedFailure;

/// Split log text into awk-style records: `\n` is the record separator
/// (awk's default `RS`). Unlike [`str::lines`], a trailing `\r` of a CRLF
/// record is kept as part of the record, exactly as awk's `$0` retains it;
/// the empty record after a final terminating `\n` never matches a marker.
fn awk_records(text: &str) -> impl Iterator<Item = &str> {
    text.split('\n')
}

/// Awk default-`FS` field split: runs of ASCII spaces and tabs separate
/// fields and leading/trailing runs are ignored. This deliberately does not
/// use [`str::split_whitespace`], which also splits on CR, vertical tab,
/// form feed and Unicode whitespace and would diverge from the legacy awk
/// helpers (issue #475).
fn awk_fields(line: &str) -> impl Iterator<Item = &str> {
    line.split([' ', '\t']).filter(|field| !field.is_empty())
}

/// Whether the output contains a line beginning with the `FAILED ` marker
/// (gate.sh: `grep -q '^FAILED '`).
pub fn has_failed_marker(text: &str) -> bool {
    awk_records(text).any(|line| line.starts_with("FAILED "))
}

/// Whether the output contains a line beginning with the `CRASHED ` marker
/// (`grep -q '^CRASHED '`): a crashed/killed test binary names no failing
/// test, so two such runs cannot be compared by identity.
pub fn has_crashed_marker(text: &str) -> bool {
    awk_records(text).any(|line| line.starts_with("CRASHED "))
}

/// Extract the awk `$2` test token from a `FAILED <test>[:] …` line, applying
/// `sub(/:$/, "", t)` (strip one trailing colon). Returns `None` when the
/// line's first awk field is not `FAILED` or there is no second token.
pub fn failed_test_token(line: &str) -> Option<String> {
    let mut fields = awk_fields(line);
    if fields.next() != Some("FAILED") {
        return None;
    }
    let token = fields.next()?;
    Some(token.strip_suffix(':').unwrap_or(token).to_string())
}

/// Parse one `FAILED <test>: <message>` evidence line.
///
/// Mirrors the awk field rule (`$2` with a trailing `:` stripped) and the
/// `main_red` parameter expansion (`${line#FAILED }`, then
/// `${rest%%: *}` / `${rest#*: }`, with an empty message when no `": "`
/// separator exists). Returns `None` for lines that are not `FAILED`
/// records or carry no test token.
pub fn parse_failed_line(line: &str) -> Option<RedFailure> {
    let test = failed_test_token(line)?;
    let rest = line.strip_prefix("FAILED ").unwrap_or(line);
    let message = match rest.split_once(": ") {
        Some((_test_part, message)) => message.to_string(),
        None => String::new(),
    };
    Some(RedFailure { test, message })
}

/// The first at most `limit` failing test names in line order, space-joined
/// — the Rust equivalent of `failed_names` (awk `if (n++ < 5) printf …`).
/// The returned string has no trailing separator or newline.
pub fn failed_names_preview(text: &str, limit: usize) -> String {
    let mut names = Vec::new();
    for line in awk_records(text) {
        if let Some(failure) = parse_failed_line(line)
            && names.len() < limit
        {
            names.push(failure.test);
        }
    }
    names.join(" ")
}

/// Build the set of failing test names named by a red-baseline output
/// (the awk `FNR == NR` pass over `$new_red` / `"$2"`).
fn red_test_set(text: &str) -> std::collections::HashSet<String> {
    awk_records(text).filter_map(failed_test_token).collect()
}

/// Port of `shared_failed <first> <second> <dest>` core: the full parsed
/// `FAILED` lines from `first` whose test name also appears in `second`,
/// emitted in `first` order with each shared name deduplicated (the awk
/// `said` guard). The returned [`RedFailure`]s carry the messages from the
/// FIRST run's lines — exactly what `main_red` serializes from
/// `$job/main-red`, the awk output of the first file's matching `$0`.
pub fn shared_failed_lines(first: &str, second: &str) -> Vec<RedFailure> {
    let seen = red_test_set(second);
    let mut said = std::collections::HashSet::new();
    let mut shared = Vec::new();
    for line in awk_records(first) {
        if let Some(failure) = parse_failed_line(line)
            && seen.contains(&failure.test)
            && said.insert(failure.test.clone())
        {
            shared.push(failure);
        }
    }
    shared
}

/// The verbatim first-run lines selected by [`shared_failed_lines`]
/// semantics: awk `print` emits `$0` unchanged because only the local `t`
/// variable is assigned. One entry per selected line, in first-run order,
/// deduped by shared test name. CRLF records keep their trailing CR.
pub fn shared_raw_lines(first: &str, second: &str) -> Vec<String> {
    let seen = red_test_set(second);
    let mut said = std::collections::HashSet::new();
    let mut shared = Vec::new();
    for line in awk_records(first) {
        if let Some(test) = failed_test_token(line)
            && seen.contains(&test)
            && said.insert(test)
        {
            shared.push(line.to_string());
        }
    }
    shared
}

/// Port of the `new_failures` pipeline for one red baseline and any number
/// of candidate outputs.
///
/// For each output without a `^FAILED ` line the marker `(no FAILED line)`
/// is appended; otherwise every `FAILED` test token absent from the red
/// baseline is appended (duplicates inside one output preserved, as awk
/// prints per matching line). The whole concatenated stream is then
/// first-seen deduped (`awk '!seen[$0]++'`) and LF-framed by awk `print`.
pub fn new_failure_output(red_text: &str, out_texts: &[String]) -> String {
    let red = red_test_set(red_text);
    let mut stream: Vec<String> = Vec::new();
    for out in out_texts {
        if !has_failed_marker(out) {
            stream.push("(no FAILED line)".to_string());
            continue;
        }
        for line in awk_records(out) {
            if let Some(test) = failed_test_token(line)
                && !red.contains(&test)
            {
                stream.push(test);
            }
        }
    }
    dedup_lines_lf(&stream)
}

/// Port of `crashed_lines`: full `^CRASHED ` lines from every output in
/// argument order, first-seen deduped by exact line, LF-framed. CRLF input
/// keeps its trailing CR in the emitted line, matching awk `print $0`.
pub fn crashed_output(out_texts: &[String]) -> String {
    let mut stream: Vec<String> = Vec::new();
    for out in out_texts {
        for line in awk_records(out) {
            if line.starts_with("CRASHED ") {
                stream.push(line.to_string());
            }
        }
    }
    dedup_lines_lf(&stream)
}

/// First-seen dedup of lines followed by the awk-style LF framing: every
/// retained line gets a trailing newline; an empty stream is zero bytes.
fn dedup_lines_lf(lines: &[String]) -> String {
    let mut seen = std::collections::HashSet::new();
    let mut out = String::new();
    for line in lines {
        if seen.insert(line.clone()) {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Read a scenario log as raw bytes and decode it lossily.
///
/// A log is evidence text produced by arbitrary test binaries and may contain
/// non-UTF-8 bytes; such bytes are replaced with U+FFFD rather than failing
/// the classification. Only an actual filesystem I/O error (missing file,
/// permission denied, …) is an error, and the CLI maps that to exit `3`.
fn read_log_lossy(path: &str) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|err| format!("cannot read `{path}`: {err}"))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// `spawn-gate classify-failures <new|crashed|names|shared> …` entrypoint.
///
/// Exit codes: `0` success (for `shared`, also when the destination is
/// non-empty); `1` when `shared` finds no common failure (the shell
/// `[ -s "$3" ]` result — a valid empty intersection); `2` for usage errors;
/// `3` for infrastructure I/O errors (unreadable input, unwritable
/// destination).
#[allow(clippy::too_many_lines)]
pub fn cmd_classify_failures(args: &[String]) -> ExitCode {
    let Some(sub) = args.first().map(String::as_str) else {
        eprintln!(
            "usage: spawn-gate classify-failures new <main-red> <out>... | crashed <out>... | names <out> | shared <first> <second> <dest>"
        );
        return ExitCode::from(2);
    };
    let rest = &args[1..];
    match sub {
        "new" => {
            let Some((red_path, out_paths)) = rest.split_first() else {
                eprintln!("classify-failures new requires <main-red> <out>...");
                return ExitCode::from(2);
            };
            let red_text = match read_log_lossy(red_path) {
                Ok(text) => text,
                Err(err) => {
                    eprintln!("classify-failures new: {err}");
                    return ExitCode::from(3);
                }
            };
            let mut out_texts = Vec::with_capacity(out_paths.len());
            for path in out_paths {
                match read_log_lossy(path) {
                    Ok(text) => out_texts.push(text),
                    Err(err) => {
                        eprintln!("classify-failures new: {err}");
                        return ExitCode::from(3);
                    }
                }
            }
            print!("{}", new_failure_output(&red_text, &out_texts));
            ExitCode::SUCCESS
        }
        "crashed" => {
            if rest.is_empty() {
                eprintln!("classify-failures crashed requires at least one <out>");
                return ExitCode::from(2);
            }
            let mut out_texts = Vec::with_capacity(rest.len());
            for path in rest {
                match read_log_lossy(path) {
                    Ok(text) => out_texts.push(text),
                    Err(err) => {
                        eprintln!("classify-failures crashed: {err}");
                        return ExitCode::from(3);
                    }
                }
            }
            print!("{}", crashed_output(&out_texts));
            ExitCode::SUCCESS
        }
        "names" => {
            let Some(path) = rest.first() else {
                eprintln!("classify-failures names requires <out>");
                return ExitCode::from(2);
            };
            if rest.len() != 1 {
                eprintln!("classify-failures names takes exactly one <out>");
                return ExitCode::from(2);
            }
            let text = match read_log_lossy(path) {
                Ok(text) => text,
                Err(err) => {
                    eprintln!("classify-failures names: {err}");
                    return ExitCode::from(3);
                }
            };
            // No trailing newline: the shell helper's `printf` emits none and
            // command substitution would strip one anyway.
            print!("{}", failed_names_preview(&text, 5));
            ExitCode::SUCCESS
        }
        "shared" => {
            if rest.len() != 3 {
                eprintln!("classify-failures shared requires <first> <second> <dest>");
                return ExitCode::from(2);
            }
            let (first_path, second_path, dest_path) = (&rest[0], &rest[1], &rest[2]);
            let first = match read_log_lossy(first_path) {
                Ok(text) => text,
                Err(err) => {
                    eprintln!("classify-failures shared: {err}");
                    return ExitCode::from(3);
                }
            };
            let second = match read_log_lossy(second_path) {
                Ok(text) => text,
                Err(err) => {
                    eprintln!("classify-failures shared: {err}");
                    return ExitCode::from(3);
                }
            };
            let lines = shared_raw_lines(&first, &second);
            let mut dest = match fs::File::create(dest_path) {
                Ok(file) => file,
                Err(err) => {
                    eprintln!("classify-failures shared: cannot create `{dest_path}`: {err}");
                    return ExitCode::from(3);
                }
            };
            for line in &lines {
                if let Err(err) = writeln!(dest, "{line}") {
                    eprintln!("classify-failures shared: write `{dest_path}`: {err}");
                    return ExitCode::from(3);
                }
            }
            if lines.is_empty() {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        other => {
            eprintln!(
                "classify-failures: unknown subcommand `{other}` (expected new|crashed|names|shared)"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_and_line_parsing_match_awk_rules() {
        assert_eq!(
            failed_test_token("FAILED test_schema: assertion failed").as_deref(),
            Some("test_schema")
        );
        assert_eq!(
            failed_test_token("FAILED weird:name: x").as_deref(),
            // awk `$2` is the whitespace field `weird:name:`; the port strips
            // exactly one trailing colon, yielding `weird:name`.
            Some("weird:name")
        );
        // A token without the colon-space separator keeps the whole token.
        let f = parse_failed_line("FAILED test_name:message").unwrap();
        assert_eq!(f.test, "test_name:message");
        assert_eq!(f.message, "");
        let f = parse_failed_line("FAILED t:  two spaces").unwrap();
        assert_eq!(f.test, "t");
        assert_eq!(f.message, " two spaces");
        assert!(parse_failed_line("other line").is_none());
    }

    #[test]
    fn names_preview_is_first_five_space_joined_no_trailing() {
        let out = "noise\nFAILED a: m1\nFAILED b: m2\nFAILED c: m3\n\
                   FAILED d: m4\nFAILED e: m5\nFAILED f: m6\n";
        assert_eq!(failed_names_preview(out, 5), "a b c d e");
        assert!(!failed_names_preview(out, 5).ends_with('\n'));
    }

    #[test]
    fn shared_uses_second_as_baseline_and_first_raw_lines() {
        let first = "FAILED alpha: first message\nFAILED beta: b1\nFAILED alpha: duplicate\n";
        let second = "FAILED alpha: base msg\nFAILED gamma: g\n";
        let raw = shared_raw_lines(first, second);
        assert_eq!(raw, vec!["FAILED alpha: first message"]);
        let parsed = shared_failed_lines(first, second);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].test, "alpha");
        assert_eq!(parsed[0].message, "first message");
    }

    #[test]
    fn new_output_markers_and_global_dedup() {
        let red = "FAILED main_only: x\nFAILED shared_t: y\n";
        let out1 = "FAILED shared_t: candidate\nFAILED new_one: z\nFAILED new_one: dup\n";
        let out2 = "no markers here\n";
        let out3 = "FAILED new_one: z\n";
        // Per-output awk emits bare tokens (duplicates included); the final
        // `awk '!seen[$0]++'` dedups the whole concatenated stream.
        let got = new_failure_output(red, &[out1.into(), out2.into(), out3.into()]);
        assert_eq!(got, "new_one\n(no FAILED line)\n");
        assert_eq!(new_failure_output(red, &[out1.into()]), "new_one\n");
        // Every candidate failure is main's own -> empty stream (zero bytes).
        let all_red = "FAILED shared_t: candidate\nFAILED main_only: other\n";
        assert_eq!(new_failure_output(red, &[all_red.into()]), "");
    }

    #[test]
    fn crashed_dedups_full_lines() {
        let out1 = "CRASHED /tmp/t1: signal 6\nCRASHED /tmp/t2: abort\n";
        let out2 = "CRASHED /tmp/t1: signal 6\nother\n";
        assert_eq!(
            crashed_output(&[out1.into(), out2.into()]),
            "CRASHED /tmp/t1: signal 6\nCRASHED /tmp/t2: abort\n"
        );
    }

    #[test]
    fn token_splits_only_spaces_and_tabs_like_awk_default_fs() {
        // Tabs and runs of spaces are awk blanks; leading blanks are skipped.
        assert_eq!(
            failed_test_token("FAILED\ttabbed_test: boom").as_deref(),
            Some("tabbed_test")
        );
        assert_eq!(
            failed_test_token("FAILED   spaced_test: boom").as_deref(),
            Some("spaced_test")
        );
        assert_eq!(
            failed_test_token("  FAILED leading_test: boom").as_deref(),
            Some("leading_test")
        );
        // A vertical tab is not an awk blank: it stays inside `$2`.
        assert_eq!(
            failed_test_token("FAILED vt\x0btest: x").as_deref(),
            Some("vt\x0btest")
        );
        // A trailing CR from CRLF is record content, not whitespace to
        // trim: with no `: ` separator it rides along in the token exactly
        // as awk's `$2` carries it.
        assert_eq!(
            failed_test_token("FAILED crlf_test\r").as_deref(),
            Some("crlf_test\r")
        );
        // With a message present the CR sits at the end of `$0`/message and
        // the test token is still clean.
        let f = parse_failed_line("FAILED crlf_test: assertion\r").unwrap();
        assert_eq!(f.test, "crlf_test");
        assert_eq!(f.message, "assertion\r");
    }

    #[test]
    fn verbatim_shared_and_crashed_output_preserve_cr() {
        let first = "FAILED alpha: first message\r\nFAILED beta: b1\r\n";
        let second = "FAILED alpha: base msg\r\nFAILED gamma: g\r\n";
        // The selected verbatim first-run record keeps its CR; the CLI adds
        // the LF framing when writing the destination.
        assert_eq!(
            shared_raw_lines(first, second),
            vec!["FAILED alpha: first message\r"]
        );
        let parsed = shared_failed_lines(first, second);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].test, "alpha");
        assert_eq!(parsed[0].message, "first message\r");

        let crashed = crashed_output(&["CRASHED /tmp/t1: signal 6\r\n".into()]);
        assert_eq!(crashed, "CRASHED /tmp/t1: signal 6\r\n");
    }

    #[test]
    fn shared_crlf_intersection_matches_on_cr_suffixed_tokens() {
        // Both runs are CRLF and the FAILED lines carry no `: ` message:
        // awk's `$2` includes the CR on both sides, so the intersection
        // selects the line; the Rust scan uses the same raw records.
        let first = "FAILED crlf_only\r\n";
        let second = "FAILED crlf_only\r\n";
        assert_eq!(shared_raw_lines(first, second), vec!["FAILED crlf_only\r"]);
        assert_eq!(shared_failed_lines(first, second).len(), 1);
    }
}
