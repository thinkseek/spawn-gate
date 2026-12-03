//! Protected-path, build-output, and build-time code checks (`rsi/scenarios/protected`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Error parsing or evaluating a `protected` policy file.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ProtectedError {
    /// A changed diff path contained an embedded newline or carriage return.
    #[error("changed path contains newline or carriage return")]
    NewlineInPath,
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

    /// True if `path` is protected by these rules (matches `scripts/rsi/gate.sh` AWK semantics).
    pub fn is_protected(&self, path: &str) -> bool {
        if self.exceptions.iter().any(|exc| path.starts_with(exc)) {
            return false;
        }
        self.prefixes.iter().any(|prefix| path.starts_with(prefix))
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

fn is_build_script_or_cargo_config(path: &str) -> bool {
    path == "build.rs"
        || path.ends_with("/build.rs")
        || path.starts_with(".cargo/")
        || path.contains("/.cargo/")
}

fn is_planted_cache_dir(path: &str) -> bool {
    path.starts_with("node_modules/")
        || path.contains("/node_modules/")
        || path.starts_with("target/")
        || path.contains("/target/")
}
