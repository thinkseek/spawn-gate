//! Deterministic SHA-256 base cache key computation matching the dimensions
//! of `objective_key` in `scripts/rsi/gate.sh`.
//!
//! Both the shell-compatible and native keys use explicit u64-LE length
//! prefixes for every field so that field boundaries cannot be confused by
//! embedded newlines, `--` separators, or NUL bytes, and use distinct domain
//! labels so objective/listing and v1/v2 keys can never collide.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Domain label for the v2 key envelope.
pub const BASE_CACHE_KEY_PREFIX: &str = "spawn-gate-base-v2";

/// Every input that decides a cached baseline scenario result.
///
/// All borrowed so the CLI and the runner can pass file bytes without
/// copying; the key itself is an owned hex string.
#[derive(Debug, Clone)]
pub struct BaseCacheKeyInputs<'a> {
    /// Base commit SHA (the shell `base <commit>` line).
    pub base_commit: &'a str,
    /// Canonical scenario file name (for example `001-objective.sh`).
    pub scenario_name: &'a str,
    /// Scenario script bytes (the shell hashes the scenario blob; for a
    /// committed scenario that is exactly the file's raw bytes).
    pub scenario_bytes: &'a [u8],
    /// Fingerprint of the gate script and the URL parser it sources
    /// (`gate_key`).
    pub gate_key: &'a str,
    /// Toolchain fingerprint (`toolchain_key`).
    pub toolchain_key: &'a str,
    /// Fingerprint of the scenarios directory contents (`scenarios_key`).
    pub scenarios_key: &'a str,
    /// Fingerprint of the sandbox bind specification (`binds_key`).
    pub binds_key: &'a str,
    /// Whether the scenario declares it must run alone (the shell emits a
    /// `runs alone` line when `runs_alone "$scenario"` succeeds).
    pub runs_alone: bool,
    /// Controller files the scenario depends on, as `(name, bytes)` pairs.
    /// The pairs are sorted by `(name, bytes)` internally, so callers may pass
    /// them in any order, including duplicate names with different bytes.
    pub depends_on: &'a [(&'a str, &'a [u8])],
}

/// SHA-256 digest keying one `(base commit, scenario, environment)` baseline
/// result. The inner string is the 64-character lowercase hex digest.
///
/// `Ord`/`PartialOrd` order the hex strings lexicographically so the key can
/// be the typed key of a `BTreeMap` cache store (Codex R3 P1 #10).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BaseCacheKey(String);

impl BaseCacheKey {
    /// Compute the deterministic lowercase hex v2 key for the given inputs.
    pub fn compute_v2(inputs: &BaseCacheKeyInputs<'_>) -> Self {
        let mut hasher = Sha256::new();
        hash_field(&mut hasher, BASE_CACHE_KEY_PREFIX.as_bytes());

        hash_field(&mut hasher, b"base");
        hash_field(&mut hasher, inputs.base_commit.as_bytes());

        hash_field(&mut hasher, b"scenario");
        hash_field(&mut hasher, inputs.scenario_name.as_bytes());
        hash_field(&mut hasher, inputs.scenario_bytes);

        hash_field(&mut hasher, b"gate");
        hash_field(&mut hasher, inputs.gate_key.as_bytes());

        hash_field(&mut hasher, b"toolchain");
        hash_field(&mut hasher, inputs.toolchain_key.as_bytes());

        hash_field(&mut hasher, b"scenarios");
        hash_field(&mut hasher, inputs.scenarios_key.as_bytes());

        hash_field(&mut hasher, b"binds");
        hash_field(&mut hasher, inputs.binds_key.as_bytes());

        hash_field(&mut hasher, b"runs-alone");
        hash_field(&mut hasher, if inputs.runs_alone { b"1" } else { b"0" });

        // Normalize dependency order: the shell walks declared needs in
        // scenario order and then sorts the missing list, while the key
        // envelope itself appends `depends_on` output in filesystem order;
        // the Rust contract makes the key independent of caller ordering.
        let mut deps: Vec<(&str, &[u8])> = inputs.depends_on.to_vec();
        deps.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)));
        hash_field(&mut hasher, b"depends-on");
        hash_field(&mut hasher, &(deps.len() as u64).to_le_bytes());
        for (name, bytes) in deps {
            hash_field(&mut hasher, name.as_bytes());
            hash_field(&mut hasher, bytes);
        }

        Self(encode_hex(&hasher.finalize()))
    }

    /// Borrow the 64-character lowercase hex digest string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Append one length-prefixed field: the u64-LE byte length followed by the
/// raw bytes. Length prefixes make the encoding unambiguous even when field
/// contents contain separators or NUL bytes.
fn hash_field(hasher: &mut Sha256, bytes: &[u8]) {
    let len = bytes.len() as u64;
    hasher.update(len.to_le_bytes());
    hasher.update(bytes);
}

/// Encode a byte slice as lowercase hexadecimal.
pub(crate) fn encode_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Lowercase hex SHA-256 of arbitrary bytes — the Rust equivalent of
/// `sha256sum | cut -d' ' -f1` over the legacy length-free envelope stream.
pub fn sha256_hex(bytes: &[u8]) -> String {
    encode_hex(&Sha256::digest(bytes))
}

/// Append one u64-LE length-prefixed byte string to an envelope stream.
fn push_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

/// Build the `objective_key` envelope byte stream hashed with SHA-256
/// (GT-4 hardened v2 format).
///
/// Every field is independently u64-LE length-prefixed after the domain label
/// `spawn-gate-objective-shell-v2`, so embedded newlines, spaces, `--`
/// separators, or `runs alone` lines inside any input can never shift field
/// boundaries or collide with another input combination.
#[allow(clippy::too_many_arguments)]
pub fn build_objective_shell_envelope(
    base: &str,
    scenario_blob: &str,
    gate_key: &str,
    toolchain_key: &str,
    scenarios_key: &str,
    binds_key: &str,
    runs_alone: bool,
    depends_bytes: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(256 + depends_bytes.len());
    push_len_prefixed(&mut out, b"spawn-gate-objective-shell-v2");
    for field in [
        base.as_bytes(),
        scenario_blob.as_bytes(),
        gate_key.as_bytes(),
        toolchain_key.as_bytes(),
        scenarios_key.as_bytes(),
        binds_key.as_bytes(),
    ] {
        push_len_prefixed(&mut out, field);
    }
    out.push(u8::from(runs_alone));
    push_len_prefixed(&mut out, depends_bytes);
    out
}

/// Build the `listing_key` envelope byte stream hashed with SHA-256
/// (GT-4 hardened v2 format).
///
/// Every field (including `cargo_args` and `libtest_args` separately) is
/// u64-LE length-prefixed after the domain label
/// `spawn-gate-listing-shell-v2`, eliminating the legacy
/// `cargo <args> -- <libtest-args>` separator ambiguity.
pub fn build_listing_shell_envelope(
    base: &str,
    tree: &str,
    lock: &str,
    cargo_args: &str,
    libtest_args: &str,
    gate_key: &str,
    probe_bytes: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(256 + probe_bytes.len());
    push_len_prefixed(&mut out, b"spawn-gate-listing-shell-v2");
    for field in [
        base.as_bytes(),
        tree.as_bytes(),
        lock.as_bytes(),
        cargo_args.as_bytes(),
        libtest_args.as_bytes(),
        gate_key.as_bytes(),
    ] {
        push_len_prefixed(&mut out, field);
    }
    push_len_prefixed(&mut out, probe_bytes);
    out
}

/// Parsed flags for `spawn-gate cache-key --shell <objective|listing> …`.
#[derive(Debug, Default)]
struct ShellCacheKeyArgs {
    base: Option<String>,
    scenario_blob: Option<String>,
    gate_key: Option<String>,
    toolchain_key: Option<String>,
    scenarios_key: Option<String>,
    binds_key: Option<String>,
    runs_alone: bool,
    deps_file: Option<PathBuf>,
    tree: Option<String>,
    lock: Option<String>,
    cargo_args: Option<String>,
    libtest_args: Option<String>,
    probe_file: Option<PathBuf>,
}

fn parse_shell_cache_key_args(args: &[String]) -> Result<ShellCacheKeyArgs, String> {
    let mut opts = ShellCacheKeyArgs::default();
    let mut idx = 0usize;
    while idx < args.len() {
        let flag = args[idx].as_str();
        if flag == "--runs-alone" {
            opts.runs_alone = true;
            idx += 1;
            continue;
        }
        let value = args
            .get(idx + 1)
            .ok_or_else(|| format!("{flag} requires a value"))?;
        match flag {
            "--base" => opts.base = Some(value.clone()),
            "--scenario-blob" => opts.scenario_blob = Some(value.clone()),
            "--gate-key" => opts.gate_key = Some(value.clone()),
            "--toolchain-key" => opts.toolchain_key = Some(value.clone()),
            "--scenarios-key" => opts.scenarios_key = Some(value.clone()),
            "--binds-key" => opts.binds_key = Some(value.clone()),
            "--deps-file" => opts.deps_file = Some(PathBuf::from(value)),
            "--tree" => opts.tree = Some(value.clone()),
            "--lock" => opts.lock = Some(value.clone()),
            "--cargo-args" => opts.cargo_args = Some(value.clone()),
            "--libtest-args" => opts.libtest_args = Some(value.clone()),
            "--probe-file" => opts.probe_file = Some(PathBuf::from(value)),
            other => return Err(format!("unknown cache-key --shell flag `{other}`")),
        }
        idx += 2;
    }
    Ok(opts)
}

fn require_flag<'a>(value: Option<&'a String>, flag: &str) -> Result<&'a str, String> {
    value
        .map(String::as_str)
        .ok_or_else(|| format!("cache-key --shell requires {flag}"))
}

/// Validate the direct `cache-key --shell` string arguments at the CLI
/// boundary (issue #475).
///
/// The legacy envelope is a line-oriented byte stream (`key value\n`), so
/// any interpolated argument carrying a CR or LF could inject extra envelope
/// lines and make two distinct argument sets hash to the same key. The
/// shell callers pass git object ids and controlled key strings that never
/// contain line breaks. For the objective mode `--scenario-blob` is the
/// scenario file's git blob id (`git hash-object`): a 40-hex SHA-1 id (or
/// 64-hex SHA-256), so malformed hex is rejected rather than keying a cache
/// entry under an unintended envelope.
fn validate_shell_cli_args(mode: &str, opts: &ShellCacheKeyArgs) -> Result<(), String> {
    let string_values: [(&str, Option<&str>); 10] = [
        ("--base", opts.base.as_deref()),
        ("--scenario-blob", opts.scenario_blob.as_deref()),
        ("--gate-key", opts.gate_key.as_deref()),
        ("--toolchain-key", opts.toolchain_key.as_deref()),
        ("--scenarios-key", opts.scenarios_key.as_deref()),
        ("--binds-key", opts.binds_key.as_deref()),
        ("--tree", opts.tree.as_deref()),
        ("--lock", opts.lock.as_deref()),
        ("--cargo-args", opts.cargo_args.as_deref()),
        ("--libtest-args", opts.libtest_args.as_deref()),
    ];
    for (flag, value) in string_values {
        if let Some(value) = value
            && (value.contains('\n') || value.contains('\r'))
        {
            return Err(format!(
                "cache-key --shell: {flag} must not contain a line break (CR/LF)"
            ));
        }
    }
    if mode == "objective"
        && let Some(blob) = opts.scenario_blob.as_deref()
    {
        let valid_blob_len = blob.len() == 40 || blob.len() == 64;
        if !valid_blob_len || !blob.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "cache-key --shell: --scenario-blob must be a 40- or 64-character \
                 hexadecimal git blob id, got `{blob}`"
            ));
        }
    }
    Ok(())
}

/// `spawn-gate cache-key --shell objective|listing …`: reproduce the legacy
/// length-free shell envelope and print its SHA-256 hex. This is the
/// byte-compatible keying path used by the cut-over `gate.sh`; the v2
/// length-prefixed [`BaseCacheKey::compute_v2`] path is unchanged.
#[allow(clippy::too_many_lines)]
pub fn cmd_shell_cache_key(args: &[String]) -> ExitCode {
    let mode = match args.first().map(String::as_str) {
        Some("objective" | "listing") => args[0].as_str(),
        Some(other) => {
            eprintln!("cache-key --shell: mode must be `objective` or `listing`, got `{other}`");
            return ExitCode::from(2);
        }
        None => {
            eprintln!("usage: spawn-gate cache-key --shell <objective|listing> [flags]");
            return ExitCode::from(2);
        }
    };
    let opts = match parse_shell_cache_key_args(&args[1..]) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("cache-key --shell: {err}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = validate_shell_cli_args(mode, &opts) {
        eprintln!("{err}");
        return ExitCode::from(2);
    }

    let envelope = match mode {
        "objective" => {
            let base = match require_flag(opts.base.as_ref(), "--base") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let scenario_blob = match require_flag(opts.scenario_blob.as_ref(), "--scenario-blob") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let gate_key = match require_flag(opts.gate_key.as_ref(), "--gate-key") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let toolchain_key = match require_flag(opts.toolchain_key.as_ref(), "--toolchain-key") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let scenarios_key = match require_flag(opts.scenarios_key.as_ref(), "--scenarios-key") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let binds_key = match require_flag(opts.binds_key.as_ref(), "--binds-key") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let deps_bytes = match &opts.deps_file {
                Some(path) => match fs::read(path) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        eprintln!(
                            "cache-key --shell: read deps file {}: {err}",
                            path.display()
                        );
                        return ExitCode::from(2);
                    }
                },
                None => Vec::new(),
            };
            build_objective_shell_envelope(
                base,
                scenario_blob,
                gate_key,
                toolchain_key,
                scenarios_key,
                binds_key,
                opts.runs_alone,
                &deps_bytes,
            )
        }
        "listing" => {
            let base = match require_flag(opts.base.as_ref(), "--base") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let tree = match require_flag(opts.tree.as_ref(), "--tree") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let lock = match require_flag(opts.lock.as_ref(), "--lock") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let cargo_args = match require_flag(opts.cargo_args.as_ref(), "--cargo-args") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let libtest_args = match require_flag(opts.libtest_args.as_ref(), "--libtest-args") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let gate_key = match require_flag(opts.gate_key.as_ref(), "--gate-key") {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let probe_bytes = match &opts.probe_file {
                Some(path) => match fs::read(path) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        eprintln!(
                            "cache-key --shell: read probe file {}: {err}",
                            path.display()
                        );
                        return ExitCode::from(2);
                    }
                },
                None => Vec::new(),
            };
            build_listing_shell_envelope(
                base,
                tree,
                lock,
                cargo_args,
                libtest_args,
                gate_key,
                &probe_bytes,
            )
        }
        _ => unreachable!("mode validated above"),
    };

    println!("{}", sha256_hex(&envelope));
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_inputs() -> BaseCacheKeyInputs<'static> {
        BaseCacheKeyInputs {
            base_commit: "0123456789abcdef0123456789abcdef01234567",
            scenario_name: "001-objective.sh",
            scenario_bytes: b"#!/bin/sh\nexit 1\n",
            gate_key: "gate-blob-sha",
            toolchain_key: "rustc-1.95.0",
            scenarios_key: "scenarios-dir-sha",
            binds_key: "binds-spec-sha",
            runs_alone: false,
            depends_on: &[("controller/helper.sh", b"echo helper")],
        }
    }

    #[test]
    fn key_is_deterministic_64_lower_hex() {
        let k1 = BaseCacheKey::compute_v2(&base_inputs());
        let k2 = BaseCacheKey::compute_v2(&base_inputs());
        assert_eq!(k1.as_str(), k2.as_str());
        assert_eq!(k1.as_str().len(), 64);
        assert!(k1.as_str().chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(k1.as_str(), k1.as_str().to_lowercase());
    }

    #[test]
    fn every_dimension_changes_the_key() {
        let baseline = BaseCacheKey::compute_v2(&base_inputs());
        let mut changed: Vec<(&str, BaseCacheKey)> = Vec::new();

        let mut i = base_inputs();
        i.base_commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        changed.push(("base_commit", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.scenario_name = "002-other.sh";
        changed.push(("scenario_name", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.scenario_bytes = b"#!/bin/sh\nexit 0\n";
        changed.push(("scenario_bytes", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.gate_key = "other-gate";
        changed.push(("gate_key", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.toolchain_key = "rustc-1.94.0";
        changed.push(("toolchain_key", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.scenarios_key = "other-scenarios";
        changed.push(("scenarios_key", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.binds_key = "other-binds";
        changed.push(("binds_key", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.runs_alone = true;
        changed.push(("runs_alone", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.depends_on = &[("controller/helper.sh", b"echo changed")];
        changed.push(("dep_bytes", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.depends_on = &[("controller/other.sh", b"echo helper")];
        changed.push(("dep_name", BaseCacheKey::compute_v2(&i)));

        let mut i = base_inputs();
        i.depends_on = &[
            ("controller/helper.sh", b"echo helper"),
            ("controller/extra.sh", b"echo extra"),
        ];
        changed.push(("dep_added", BaseCacheKey::compute_v2(&i)));

        for (name, key) in &changed {
            assert_ne!(
                key.as_str(),
                baseline.as_str(),
                "dimension `{name}` must change the cache key"
            );
        }
        // All perturbed keys are mutually distinct as well.
        for a in 0..changed.len() {
            for b in (a + 1)..changed.len() {
                assert_ne!(
                    changed[a].1.as_str(),
                    changed[b].1.as_str(),
                    "dimensions {} and {} collided",
                    changed[a].0,
                    changed[b].0
                );
            }
        }
    }

    #[test]
    fn depends_on_order_is_normalized() {
        let deps_ab: &[(&str, &[u8])] = &[
            ("controller/a.sh", b"a-bytes"),
            ("controller/b.sh", b"b-bytes"),
        ];
        let deps_ba: &[(&str, &[u8])] = &[
            ("controller/b.sh", b"b-bytes"),
            ("controller/a.sh", b"a-bytes"),
        ];
        let mut i_ab = base_inputs();
        i_ab.depends_on = deps_ab;
        let mut i_ba = base_inputs();
        i_ba.depends_on = deps_ba;
        let k_ab = BaseCacheKey::compute_v2(&i_ab);
        let k_ba = BaseCacheKey::compute_v2(&i_ba);
        assert_eq!(k_ab.as_str(), k_ba.as_str());

        // Same names with swapped bytes are a different key.
        let deps_swap: &[(&str, &[u8])] = &[
            ("controller/a.sh", b"b-bytes"),
            ("controller/b.sh", b"a-bytes"),
        ];
        let mut i_swap = base_inputs();
        i_swap.depends_on = deps_swap;
        let k_swap = BaseCacheKey::compute_v2(&i_swap);
        assert_ne!(k_ab.as_str(), k_swap.as_str());
    }

    #[test]
    fn length_prefixes_keep_boundaries_unambiguous() {
        // Two fields whose contents could run together without length
        // prefixes must still hash differently.
        let mut k1_input = base_inputs();
        k1_input.scenario_name = "ab";
        k1_input.scenario_bytes = b"c";
        let k1 = BaseCacheKey::compute_v2(&k1_input);

        let mut k2_input = base_inputs();
        k2_input.scenario_name = "a";
        k2_input.scenario_bytes = b"bc";
        let k2 = BaseCacheKey::compute_v2(&k2_input);
        assert_ne!(k1.as_str(), k2.as_str());
    }

    fn rep(ch: char, n: usize) -> String {
        std::iter::repeat_n(ch, n).collect()
    }

    /// Golden vectors captured from the LIVE shell reference builders
    /// (`/data01/spawn-w3-gate-p2-work/parity/gen-key-vectors.sh`,
    /// `key-vectors.tsv`): the SHA-256 of the exact length-free envelope
    /// `gate.sh` hashes in `objective_key`/`listing_key`. These pin the
    /// Rust `--shell` path to byte-exact legacy keys.
    #[test]
    fn shell_objective_golden_vectors_match_live_shell() {
        let ones = rep('1', 40);
        let twos = rep('2', 40);
        let aas = rep('a', 40);
        let cc40 = rep('c', 40);
        let b36 = rep('b', 36);
        let c36 = rep('c', 36);
        let d40 = rep('d', 40);
        let d36 = rep('d', 36);
        let ees = rep('e', 40);
        let ffs = rep('f', 40);
        let a_bind = rep('a', 40);

        // obj-basic: no runs-alone, empty deps. The composite gate key in
        // gen-key-vectors.sh uses 36-char b/c runs and a 40-char d run.
        let env = build_objective_shell_envelope(
            &ones,
            &aas,
            &format!("gate {b36} gate-bin-lib {c36} gate-bin-sha256 {d40}"),
            "rustc-1.95.0-x86_64-unknown-linux-gnu",
            &ees,
            "none",
            false,
            b"",
        );
        assert_eq!(
            sha256_hex(&env),
            "e730757ce26e0d988833cc9dddb0c2601e29ed73c3a120a2271c96409a79c475"
        );

        // obj-alone-deps: runs alone + sorted depends_on lines.
        let deps = format!(
            "{ones} controller/helper.sh\n{twos} rsi/pg-url.sh\nmissing controller/gone.sh\n"
        );
        let env = build_objective_shell_envelope(
            &twos,
            &cc40,
            &format!("gate {d36}"),
            "toolchain-fingerprint-xyz",
            &ffs,
            &a_bind,
            true,
            deps.as_bytes(),
        );
        assert_eq!(
            sha256_hex(&env),
            "80e36f3d104d8388f02e1f943db9eacfb7825492b50bdb241a6c4a65b052f9c6"
        );

        // obj-dash-commit: the solved-key seed call passes literal base `-`.
        let env = build_objective_shell_envelope(
            "-",
            &cc40,
            &format!("gate {d36}"),
            "toolchain-fingerprint-xyz",
            &ffs,
            &a_bind,
            false,
            deps.as_bytes(),
        );
        assert_eq!(
            sha256_hex(&env),
            "284800b473d0ed565a55ca2010e72cf8134506b50e31282500c9fce2d7426def"
        );
    }

    #[test]
    fn shell_listing_golden_vectors_match_live_shell() {
        let ones = rep('1', 40);
        let twos = rep('2', 40);
        let threes = rep('3', 40);
        let fours = rep('4', 40);
        let fives = rep('5', 40);
        let b36 = rep('b', 36);
        let d36 = rep('d', 36);
        let probe = "rustc 1.95.0 (abcdef0 2026-11-01)\n\
                     rustc: 0\n\
                     cargo 1.95.0 (xyz)\n\
                     cargo: 0\n\
                     PATH=/usr/bin:/bin\n\
                     HOME=/home/tiger\n\
                     LANG=C.UTF-8\n";

        let env = build_listing_shell_envelope(
            &ones,
            &threes,
            &fours,
            "test --quiet --workspace",
            "--list --format terse",
            &format!("gate {b36} gate-bin-sha256 {d36}"),
            probe.as_bytes(),
        );
        assert_eq!(
            sha256_hex(&env),
            "d6a8a193f6c8b5c81d16e914a8f3e780b18e44da4eeb87b9c95ff03689f0a5e3"
        );

        let env = build_listing_shell_envelope(
            &twos,
            &fives,
            "none",
            "test --quiet --workspace",
            "--list --format terse",
            "gate z",
            probe.as_bytes(),
        );
        assert_eq!(
            sha256_hex(&env),
            "bcc809c89a8bdeaca2cf7ad366243338a528a05d2266292d70a5e991dc779548"
        );
    }

    #[test]
    fn gt4_shell_envelopes_are_collision_free() {
        // Objective: runs_alone + deps boundary cannot be forged by deps text.
        let obj_a =
            build_objective_shell_envelope("b", "c", "g", "t", "s", "k", false, b"runs alone\nX");
        let obj_b = build_objective_shell_envelope("b", "c", "g", "t", "s", "k", true, b"X");
        assert_ne!(sha256_hex(&obj_a), sha256_hex(&obj_b));

        // Embedded line breaks in any field cannot forge another field.
        let obj_nl = build_objective_shell_envelope("b\ngate", "c", "g", "t", "s", "k", false, b"");
        let obj_plain =
            build_objective_shell_envelope("b", "c", "g", "t", "s", "k", false, b"gate");
        assert_ne!(sha256_hex(&obj_nl), sha256_hex(&obj_plain));

        // Listing: the legacy `-- ` separator ambiguity is gone.
        let list_left = build_listing_shell_envelope("b", "t", "l", "a -- b", "c", "g", b"");
        let list_right = build_listing_shell_envelope("b", "t", "l", "a", "b -- c", "g", b"");
        assert_ne!(sha256_hex(&list_left), sha256_hex(&list_right));
        let list_probe = build_listing_shell_envelope("b", "t", "l", "a", "b", "g", b"x");
        let list_gate = build_listing_shell_envelope("b", "t", "l", "a", "b", "gx", b"");
        assert_ne!(sha256_hex(&list_probe), sha256_hex(&list_gate));
    }

    #[test]
    fn objective_shell_rejects_empty_scenario_blob() {
        // Audit 67 P2-8: an empty `--scenario-blob` must fail closed in
        // objective mode instead of bypassing hex-shape validation.
        let opts = ShellCacheKeyArgs {
            base: Some("0".repeat(40)),
            scenario_blob: Some(String::new()),
            ..ShellCacheKeyArgs::default()
        };
        let err = validate_shell_cli_args("objective", &opts)
            .expect_err("empty scenario blob must be rejected");
        assert!(err.contains("--scenario-blob"), "{err}");
        // Listing mode does not use --scenario-blob and accepts an empty value.
        assert!(validate_shell_cli_args("listing", &opts).is_ok());
        // A well-formed 40-hex blob id is still accepted.
        let ok_opts = ShellCacheKeyArgs {
            base: Some("0".repeat(40)),
            scenario_blob: Some("a".repeat(40)),
            ..ShellCacheKeyArgs::default()
        };
        assert!(validate_shell_cli_args("objective", &ok_opts).is_ok());
    }

    #[test]
    fn gt10_duplicate_dependency_names_sort_by_name_and_bytes() {
        let deps_a: &[(&str, &[u8])] = &[("dup.sh", b"aaa"), ("dup.sh", b"bbb")];
        let deps_b: &[(&str, &[u8])] = &[("dup.sh", b"bbb"), ("dup.sh", b"aaa")];
        let mut i1 = base_inputs();
        i1.depends_on = deps_a;
        let mut i2 = base_inputs();
        i2.depends_on = deps_b;
        assert_eq!(
            BaseCacheKey::compute_v2(&i1).as_str(),
            BaseCacheKey::compute_v2(&i2).as_str(),
            "duplicate dependency names must be order-independent"
        );
    }
}
