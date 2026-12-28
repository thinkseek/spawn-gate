//! Protected-path, build-output, and build-time code checks (`rsi/scenarios/protected`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::framework::dag::{normalize_rel_components, rule_matches_path};

/// Error parsing or evaluating a `protected` policy file.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ProtectedError {
    /// A changed diff path contained an embedded newline or carriage return.
    #[error("changed path contains newline or carriage return")]
    NewlineInPath,
    /// A changed diff path contained a control byte (`< 0x20` or `0x7f`).
    #[error("changed path contains a control character")]
    ControlCharInPath,
}

/// Reason a candidate diff was rejected before running scenarios.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtectedViolation {
    /// Rejecting rule category.
    pub reason: String,
    /// Offending repository paths.
    pub paths: Vec<String>,
}

/// Parsed rules from `rsi/scenarios/protected`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProtectedRules {
    /// Protected path prefixes (e.g., `rsi/`, `scripts/`).
    pub prefixes: Vec<String>,
    /// Explicit `!` negation exceptions (e.g., `!web/src/`).
    pub exceptions: Vec<String>,
}

impl ProtectedRules {
    /// Parse a `protected` policy file (`#` comments, blank lines, `!prefix` exceptions).
    pub fn parse(text: &str) -> Self {
        let mut prefixes = Vec::new();
        let mut exceptions = Vec::new();
        for raw in text.lines() {
            let line = raw.trim_end_matches('\r');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(exc) = line.strip_prefix('!') {
                exceptions.push(exc.to_string());
            } else {
                prefixes.push(line.to_string());
            }
        }
        Self {
            prefixes,
            exceptions,
        }
    }

    /// True if `path` is protected by these rules. Both rules and paths are
    /// normalized into canonical component form before matching, so spellings
    /// like `./scripts/rsi/gate.sh` or `scripts//rsi/gate.sh` cannot bypass a
    /// protected prefix.
    pub fn is_protected(&self, path: &str) -> bool {
        // Fail closed: an unnormalizable path (control bytes, traversal,
        // absolute root, empty) can never be proven unprotected.
        if normalize_rel_components(path).is_none() {
            return true;
        }
        if self
            .exceptions
            .iter()
            .any(|exc| rule_matches_path(exc, path))
        {
            return false;
        }
        self.prefixes
            .iter()
            .any(|prefix| rule_matches_path(prefix, path))
    }
}

/// Validate changed paths against `protected`, `node_modules/`/`target/`,
/// and `build.rs`/`.cargo/` rules.
pub fn check_protected_and_build(
    rules: &ProtectedRules,
    changed_paths: &[&str],
) -> Result<Option<ProtectedViolation>, ProtectedError> {
    for &path in changed_paths {
        if path.contains('\n') || path.contains('\r') {
            return Err(ProtectedError::NewlineInPath);
        }
        if path.chars().any(|c| (c as u32) < 0x20 || c == '\u{7f}') {
            return Err(ProtectedError::ControlCharInPath);
        }
    }

    let touched: Vec<String> = changed_paths
        .iter()
        .copied()
        .filter(|p| rules.is_protected(p))
        .map(str::to_string)
        .collect();
    if !touched.is_empty() {
        return Ok(Some(ProtectedViolation {
            reason: "candidate touches protected paths".to_string(),
            paths: touched,
        }));
    }

    let build_time: Vec<String> = changed_paths
        .iter()
        .copied()
        .filter(|p| is_build_script_or_cargo_config(p))
        .map(str::to_string)
        .collect();
    if !build_time.is_empty() {
        return Ok(Some(ProtectedViolation {
            reason: "candidate adds build-time code (build.rs or .cargo/)".to_string(),
            paths: build_time,
        }));
    }

    let planted: Vec<String> = changed_paths
        .iter()
        .copied()
        .filter(|p| is_planted_cache_dir(p))
        .map(str::to_string)
        .collect();
    if !planted.is_empty() {
        return Ok(Some(ProtectedViolation {
            reason: "candidate changes a path under node_modules/ or target/".to_string(),
            paths: planted,
        }));
    }

    Ok(None)
}

/// Shared component-exact build-time-code guard: `build.rs` as the final
/// normalized component, or a `.cargo` directory component at any depth
/// (including the terminal component itself).
pub(crate) fn is_build_script_or_cargo_config(path: &str) -> bool {
    let Some(components) = normalize_rel_components(path) else {
        return true;
    };
    components.last().is_some_and(|last| *last == "build.rs") || components.contains(&".cargo")
}

/// Shared component-exact planted-cache-dir guard: a `node_modules` or
/// `target` component at any depth, including the terminal component itself.
pub(crate) fn is_planted_cache_dir(path: &str) -> bool {
    let Some(components) = normalize_rel_components(path) else {
        return true;
    };
    components.contains(&"node_modules") || components.contains(&"target")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protected_rules_normalize_rules_and_paths() {
        let rules = ProtectedRules::parse("./scripts/rsi/gate.sh\nscripts//rsi/\n!./web/src/\n");
        for path in [
            "scripts/rsi/gate.sh",
            "./scripts/rsi/gate.sh",
            "scripts//rsi/gate.sh",
            "scripts/./rsi/other.sh",
        ] {
            assert!(rules.is_protected(path), "path={path}");
        }
        // Normalized exception still cancels the normalized prefix.
        assert!(!rules.is_protected("web/src/App.tsx"));
        assert!(!rules.is_protected("./web//src/App.tsx"));
    }

    #[test]
    fn build_and_cache_guards_are_component_exact_with_normalization() {
        for path in [
            ".cargo",
            "a/.cargo",
            "a/.cargo/config.toml",
            "./a/.cargo/config.toml",
            "build.rs",
            "a/b/build.rs",
            "./build.rs",
        ] {
            assert!(is_build_script_or_cargo_config(path), "path={path}");
        }
        for path in ["cargo-config.toml", "mybuild.rs", "build.rs.bak"] {
            assert!(!is_build_script_or_cargo_config(path), "path={path}");
        }
        for path in [
            "node_modules",
            "target",
            "a/node_modules",
            "a/target",
            "a/target/debug/foo",
            "./a/target/debug/foo",
        ] {
            assert!(is_planted_cache_dir(path), "path={path}");
        }
        for path in [
            "target.rs",
            "src/target.rs",
            "my-target-dir/x",
            "node_modules_backup/x",
        ] {
            assert!(!is_planted_cache_dir(path), "path={path}");
        }

        let rules = ProtectedRules::default();
        for path in [".cargo", "a/.cargo", "target", "a/target"] {
            let violation = check_protected_and_build(&rules, &[path])
                .expect("guard runs")
                .expect("must reject");
            assert_eq!(violation.paths, vec![path.to_string()]);
        }
        let rules = ProtectedRules::parse("scripts/rsi/gate.sh\n");
        for path in [
            "scripts/rsi/gate.sh",
            "./scripts/rsi/gate.sh",
            "scripts//rsi/gate.sh",
        ] {
            let violation = check_protected_and_build(&rules, &[path])
                .expect("check runs")
                .expect("must reject protected path");
            assert_eq!(violation.reason, "candidate touches protected paths");
        }
    }

    #[test]
    fn control_bytes_fail_closed_everywhere() {
        let rules = ProtectedRules::parse("scripts/rsi/\n");
        for path in [
            "scripts/rsi/evil\t.sh",
            "\u{7f}",
            "scripts/rsi/\u{01}evil.sh",
            "scripts/\u{0b}rsi/evil.sh",
            "src/evil\u{1b}.rs",
        ] {
            assert!(rules.is_protected(path), "path={path:?}");
            assert!(is_build_script_or_cargo_config(path), "path={path:?}");
            assert!(is_planted_cache_dir(path), "path={path:?}");
            assert!(
                check_protected_and_build(&rules, &[path]).is_err(),
                "check must reject control bytes for path={path:?}"
            );
            assert!(
                check_protected_and_build(&ProtectedRules::default(), &[path]).is_err(),
                "unconditional guard must reject control bytes for path={path:?}"
            );
        }
        assert!(matches!(
            check_protected_and_build(&rules, &["scripts/rsi/evil\t.sh"]),
            Err(ProtectedError::ControlCharInPath)
        ));
        assert!(matches!(
            check_protected_and_build(&rules, &["scripts/rsi/evil\n.sh"]),
            Err(ProtectedError::NewlineInPath)
        ));
    }
}
