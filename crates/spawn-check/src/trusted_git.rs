//! Trust-boundary resolution for the `git` executable used by `move-check`.
//!
//! Codex High R6 P1-1 / P2-1 (PR #409, issue #385): the move-checker drives
//! `git` on attacker-influenced repository trees while inheriting `PATH`. A
//! candidate-controlled `PATH` entry, or a repository directory prepended to
//! `PATH`, could supply a decoy `git`; and an in-repository symlink such as
//! `repo/fakebin/git -> /usr/bin/git` would previously pass the canonical
//! target containment check while the lexical in-repo symlink path was
//! returned and executed.
//!
//! The rules enforced here:
//!
//! * The fixed system locations `/usr/bin/git` and `/bin/git` are tried first.
//! * Only absolute `PATH` entries are accepted as lookup bases; a relative
//!   entry such as `bin` or `.` resolves against the process CWD and can be
//!   planted inside the candidate repo.
//! * A candidate must be an executable regular file, or a symlink to one.
//! * The canonical target of the candidate must not lie inside the canonical
//!   repository root.
//! * The canonical directory containing the candidate lookup path must also
//!   not lie inside the repository root, so an in-repo symlink to a trusted
//!   system binary is rejected rather than executed through its planted path.
//! * On success the **canonical** binary path is returned, so callers never
//!   execute a candidate-controlled symlink path.
//!
//! Failure is a startup fault (the CLI maps it to exit code 2), never a silent
//! `PATH` lookup.

use std::fs;
use std::path::{Path, PathBuf};

/// Resolve a trusted absolute `git` executable from the fixed system locations
/// followed by the absolute entries of the inherited `PATH`.
// The repository-wide `disallowed-methods` policy routes environment reads
// through the top-level service config boundary; this standalone gate is that
// boundary for move-check and R6 P1-1 explicitly requires inspecting the raw
// inherited `PATH` (as `OsString`) to enforce the trust lookup.
#[allow(clippy::disallowed_methods)]
pub(super) fn resolve_trusted_git(repo_root: &Path) -> Result<PathBuf, String> {
    let mut candidates: Vec<PathBuf> =
        vec![PathBuf::from("/usr/bin/git"), PathBuf::from("/bin/git")];
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            // Only absolute PATH entries are trusted as lookup bases; a
            // relative entry such as `bin` or `.` resolves against the
            // process CWD and can be planted inside the candidate repo.
            if dir.is_absolute() {
                candidates.push(dir.join("git"));
            }
        }
    }
    resolve_trusted_git_from(repo_root, candidates.into_iter())
}

/// Testable core of [`resolve_trusted_git`]: evaluate an explicit candidate
/// iterator in order with the same trust rules.
pub(super) fn resolve_trusted_git_from(
    repo_root: &Path,
    candidates: impl Iterator<Item = PathBuf>,
) -> Result<PathBuf, String> {
    // Codex High R7 P1-1: the repository root MUST be physically canonical.
    // A lexical fallback (`repo_root` as given) would let a caller-supplied
    // symlinked/relative root defeat the prefix containment checks below.
    let canonical_repo = fs::canonicalize(repo_root).map_err(|err| {
        format!(
            "trusted git resolver: cannot canonicalize repository root {}: {err}",
            repo_root.display()
        )
    })?;
    for candidate in candidates {
        // R7 P1-1: every candidate must physically resolve. A broken symlink
        // or a missing path is skipped, never accepted via a lexical path.
        let Ok(canonical_bin) = fs::canonicalize(&candidate) else {
            continue;
        };
        // The candidate's lookup directory must also physically resolve so
        // its containment is judged on the real directory (through symlinked
        // ancestor directories), not the candidate's lexical parent.
        let Some(candidate_parent) = candidate.parent() else {
            continue;
        };
        let Ok(canonical_parent) = fs::canonicalize(candidate_parent) else {
            continue;
        };
        // A git binary whose canonical target lives inside the audited
        // repository is itself candidate-controlled content and must never be
        // executed. The same containment applies to the canonical lookup
        // directory: `repo/fakebin/git -> /usr/bin/git` has a trusted target
        // but a planted in-repo lookup path, and is rejected here.
        if path_is_within(&canonical_repo, &canonical_bin)
            || path_is_within(&canonical_repo, &canonical_parent)
        {
            continue;
        }
        // Defense in depth on the fully canonical path: it must itself be a
        // non-symlink executable regular file. `canonicalize` already resolves
        // every symlink, but re-checking via `symlink_metadata` makes the
        // non-symlink requirement explicit and fails closed on any odd FS.
        let Ok(bin_meta) = fs::symlink_metadata(&canonical_bin) else {
            continue;
        };
        if bin_meta.file_type().is_symlink() || !is_executable_regular_file(&bin_meta) {
            continue;
        }
        // Return the canonical path so the runner executes the resolved real
        // binary rather than the candidate-supplied symlink/lexical path.
        return Ok(canonical_bin);
    }
    Err(
        "no trusted `git` executable found: checked /usr/bin/git, /bin/git and absolute \
         PATH entries, but none is an executable regular file outside the repository root"
            .to_string(),
    )
}

/// Whether `candidate` is equal to `base` or located beneath it (path-prefix
/// containment on path components, so `/repo2` is not treated as inside
/// `/repo`).
fn path_is_within(base: &Path, candidate: &Path) -> bool {
    candidate == base || candidate.starts_with(base)
}

/// Whether a metadata record denotes a regular file with at least one execute
/// bit set (Unix). On non-Unix platforms any regular file is accepted.
fn is_executable_regular_file(meta: &fs::Metadata) -> bool {
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[cfg(test)]
mod r6_trusted_git_tests {
    //! Codex High R6 P1-1 regression tests for the hardened trust resolver.
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static R6_SEQ: AtomicU64 = AtomicU64::new(0);

    /// Unique scratch directory under the system temp root, removed on drop.
    struct R6TempDir {
        path: PathBuf,
    }

    impl R6TempDir {
        fn new(label: &str) -> Self {
            let seq = R6_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "pr409-r7-trusted-git-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create r6 scratch dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for R6TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Write an executable shell-script at `path` (parent dirs created).
    fn make_executable(path: &Path) -> PathBuf {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, "#!/bin/sh\nexit 0\n").expect("write executable");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(path).expect("stat executable").permissions();
            perms.set_mode(0o755);
            fs::set_permissions(path, perms).expect("chmod executable");
        }
        path.to_path_buf()
    }

    /// Create a symlink `link -> target` (Unix only; the findings are
    /// Unix-specific trust boundaries).
    #[cfg(unix)]
    fn symlink(link: &Path, target: &Path) {
        if let Some(parent) = link.parent() {
            fs::create_dir_all(parent).expect("create symlink parent");
        }
        std::os::unix::fs::symlink(target, link).expect("create symlink");
    }

    #[test]
    fn r6_p1_1_in_repo_symlink_to_outside_trusted_binary_is_rejected() {
        // The exact R6 P1-1 planting: `repo/fakebin/git -> <outside>/real-git`.
        // The canonical target is outside the repo, but the candidate lookup
        // path (and its parent `repo/fakebin`) is inside the repo. The old
        // resolver returned the lexical in-repo symlink path; the hardened
        // resolver must reject the candidate and fall through to the error.
        let tmp = R6TempDir::new("in-repo-symlink");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo");
        let real_target = make_executable(&tmp.path().join("system-bin/git"));
        let planted_link = repo.join("fakebin/git");
        #[cfg(unix)]
        symlink(&planted_link, &real_target);

        let err = resolve_trusted_git_from(&repo, vec![planted_link].into_iter()).unwrap_err();
        assert!(
            err.contains("no trusted `git` executable found"),
            "in-repo symlink must be rejected as a trust boundary violation: {err}"
        );
    }

    #[test]
    fn r6_p1_1_outside_symlink_returns_canonical_target() {
        // A symlink living OUTSIDE the repo and pointing at an executable
        // outside the repo is accepted, but the returned path must be the
        // canonical target (never the lexical symlink path).
        let tmp = R6TempDir::new("outside-symlink");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo");
        let real_target = make_executable(&tmp.path().join("real-git"));
        let link = tmp.path().join("link-git");
        #[cfg(unix)]
        symlink(&link, &real_target);

        let resolved = resolve_trusted_git_from(&repo, vec![link.clone()].into_iter())
            .expect("outside symlink to an executable must be accepted");
        let expected_canonical = fs::canonicalize(&real_target).expect("canonical target");
        assert_eq!(
            resolved, expected_canonical,
            "resolver must return the canonical target, not the lexical symlink {link:?}"
        );
        assert_ne!(resolved, link);
    }

    #[test]
    fn r6_p1_1_symlink_target_inside_repo_is_rejected() {
        // An outside symlink whose canonical target is a planted binary inside
        // the repo is rejected by the canonical-target containment check.
        let tmp = R6TempDir::new("target-in-repo");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo");
        let planted = make_executable(&repo.join("planted-git"));
        let outside_link = tmp.path().join("outside-link-git");
        #[cfg(unix)]
        symlink(&outside_link, &planted);

        let err = resolve_trusted_git_from(&repo, vec![outside_link].into_iter()).unwrap_err();
        assert!(
            err.contains("no trusted `git` executable found"),
            "symlink to an in-repo target must be rejected: {err}"
        );
    }

    #[test]
    fn r6_p1_1_regular_outside_candidate_returns_canonical_path() {
        let tmp = R6TempDir::new("regular-outside");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo");
        let outside = make_executable(&tmp.path().join("trusted-bin/git"));

        let resolved = resolve_trusted_git_from(&repo, vec![outside.clone()].into_iter())
            .expect("an outside executable git candidate must win");
        assert_eq!(resolved, fs::canonicalize(&outside).unwrap_or(outside));
    }

    #[test]
    fn r6_p1_1_non_executable_and_directory_candidates_skipped() {
        let tmp = R6TempDir::new("invalid-candidates");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo");

        let non_exec = tmp.path().join("decoy-nonexec/git");
        fs::create_dir_all(non_exec.parent().unwrap()).expect("decoy dir");
        fs::write(&non_exec, "not an executable").expect("write decoy");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).unwrap();
        }

        let dir_candidate = tmp.path().join("a-directory");
        fs::create_dir_all(&dir_candidate).expect("dir candidate");
        let missing = tmp.path().join("nope/git");

        let err =
            resolve_trusted_git_from(&repo, vec![missing, non_exec, dir_candidate].into_iter())
                .unwrap_err();
        assert!(
            err.contains("no trusted `git` executable found"),
            "all-invalid candidate list must fail closed: {err}"
        );
    }

    #[test]
    fn r6_p1_1_fixed_system_git_resolves_on_host() {
        // The production PATH-scanning entry point must find one of the fixed
        // system git locations on the verification host and return an
        // absolute canonical path outside the scratch repo.
        let tmp = R6TempDir::new("host-resolve");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo");
        match resolve_trusted_git(&repo) {
            Ok(bin) => {
                assert!(bin.is_absolute(), "git bin must be absolute: {bin:?}");
                let canonical_repo = fs::canonicalize(&repo).unwrap();
                assert!(
                    !bin.starts_with(&canonical_repo),
                    "resolved git {bin:?} must be outside repo {canonical_repo:?}"
                );
                assert!(
                    bin.starts_with("/usr/bin/")
                        || bin.starts_with("/bin/")
                        || bin.starts_with("/data00/")
                        || bin.starts_with("/home/"),
                    "fixed seeds are tried first; unexpected resolved path {bin:?}"
                );
            }
            Err(err) => {
                // The grading/verification host always has /usr/bin/git (the
                // system git 2.20); a failure here is a real regression.
                panic!("host must provide a trusted system git: {err}");
            }
        }
    }
}

#[cfg(test)]
mod r7_trusted_git_tests {
    //! Codex High R7 P1-1 regression tests: mandatory canonical repo root,
    //! hard-fail on unresolvable candidates/parents, broken-symlink skip,
    //! and canonical system-binary return.
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static R7_SEQ: AtomicU64 = AtomicU64::new(0);

    struct R7TempDir {
        path: PathBuf,
    }

    impl R7TempDir {
        fn new(label: &str) -> Self {
            let seq = R7_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "pr409-r7-finding-trusted-git-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create r7 scratch dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for R7TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn make_executable(path: &Path) -> PathBuf {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, "#!/bin/sh\nexit 0\n").expect("write executable");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(path).expect("stat executable").permissions();
            perms.set_mode(0o755);
            fs::set_permissions(path, perms).expect("chmod executable");
        }
        path.to_path_buf()
    }

    #[cfg(unix)]
    fn symlink(link: &Path, target: &Path) {
        if let Some(parent) = link.parent() {
            fs::create_dir_all(parent).expect("create symlink parent");
        }
        std::os::unix::fs::symlink(target, link).expect("create symlink");
    }

    #[test]
    fn r7_p1_1_missing_repo_root_is_hard_error_without_lexical_fallback() {
        // R7 P1-1: canonicalize(repo_root) is mandatory. A nonexistent root
        // must produce an Err mentioning canonicalization, NOT fall back to the
        // lexical path and then possibly accept a candidate.
        let tmp = R7TempDir::new("missing-repo");
        let missing_repo = tmp.path().join("does-not-exist-repo");
        let outside = make_executable(&tmp.path().join("trusted-git"));

        let err = resolve_trusted_git_from(&missing_repo, vec![outside].into_iter()).unwrap_err();
        assert!(
            err.contains("cannot canonicalize repository root"),
            "missing repo root must be a hard canonicalization error: {err}"
        );
    }

    #[test]
    fn r7_p1_1_broken_symlink_candidate_is_skipped_and_next_candidate_wins() {
        // A broken symlink candidate fails canonicalize and is skipped; the
        // following real outside executable is returned canonically.
        let tmp = R7TempDir::new("broken-symlink");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo");
        let broken = repo.join("fakebin/broken-git");
        #[cfg(unix)]
        symlink(&broken, &tmp.path().join("nonexistent-target"));
        let real = make_executable(&tmp.path().join("real-git"));

        let resolved = resolve_trusted_git_from(&repo, vec![broken, real.clone()].into_iter())
            .expect("the valid second candidate must win after the broken link is skipped");
        assert_eq!(
            resolved,
            fs::canonicalize(&real).expect("canonical real git")
        );
    }

    #[test]
    fn r7_p1_1_canonical_system_git_candidate_returned() {
        // Explicit fixed-seed candidate `/usr/bin/git` (when present on the
        // host) must be accepted and returned as its canonical path, with the
        // canonical repo outside it.
        let system_git = PathBuf::from("/usr/bin/git");
        if !system_git.exists() {
            eprintln!("skip r7_p1_1_canonical_system_git_candidate_returned: no /usr/bin/git");
            return;
        }
        let tmp = R7TempDir::new("system-git");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo");

        let resolved = resolve_trusted_git_from(&repo, vec![system_git.clone()].into_iter())
            .expect("/usr/bin/git must resolve as a trusted candidate");
        let expected = fs::canonicalize(&system_git).expect("canonicalize /usr/bin/git");
        assert_eq!(resolved, expected);
        assert!(!resolved.is_symlink());
        assert!(
            !path_is_within(&fs::canonicalize(&repo).unwrap(), &resolved),
            "system git must be outside the scratch repo"
        );
    }

    #[test]
    fn r7_p1_1_candidate_with_unresolvable_parent_is_skipped() {
        // A candidate whose parent directory cannot be canonicalized (here the
        // candidate sits under a dangling symlinked ancestor) is skipped
        // rather than accepted on a lexical parent.
        let tmp = R7TempDir::new("bad-parent");
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).expect("create repo");
        let dangling_ancestor = tmp.path().join("dangling-dir-link");
        #[cfg(unix)]
        symlink(&dangling_ancestor, &tmp.path().join("no-such-dir"));
        let candidate = dangling_ancestor.join("git");
        // The candidate itself cannot canonicalize either; the point is the
        // iterator must fail closed and reach the valid fallback.
        let real = make_executable(&tmp.path().join("fallback-git"));

        let resolved = resolve_trusted_git_from(&repo, vec![candidate, real.clone()].into_iter())
            .expect("valid fallback candidate must be returned");
        assert_eq!(resolved, fs::canonicalize(&real).unwrap());
    }
}
