#![allow(missing_docs)]

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(unix)]
use std::os::unix::ffi::OsStringExt;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};
#[cfg(unix)]
use std::os::unix::net::UnixListener;

use spawn_sandbox::{
    AuditedDir, AuditedSourceKind, BwrapBackend, EnvPolicy, IsolationPolicy, LandlockPolicy,
    MicroVmBackend, MicroVmConfig, MountSpec, NetworkPolicy, PinnedMount, PinnedMountKind,
    PreparedLaunch, ResourceLimits, RootfsMode, SandboxBackend, SandboxError, SandboxKind,
    SandboxProfile, SeccompProfile, SocketMaskPolicy, UserNamespacePolicy, VmHypervisor,
    is_generic_token_env, is_mandatory_secret_env, normalize_abs_path,
    validate_approved_toolchain_path, validate_host_home, validate_pg_socket_path,
    validate_workspace_path, verify_pinned_mounts_list,
};

/// Monotonic counter for unique R2 regression scratch directories.
static R2_SCRATCH_NEXT: AtomicU64 = AtomicU64::new(0);

/// Stringify an [`OsString`] argv slice for substring/window assertions
/// (test-only; lossy is fine because all fixtures use UTF-8 paths).
fn os_strings(args: &[OsString]) -> Vec<String> {
    args.iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect()
}

/// Select the shortest trustworthy canonical temp root for R2/R3 fixture
/// trees and Unix-domain-socket scratch.
///
/// A `sockaddr_un` `sun_path` is only 108 bytes on Linux (the socket tests
/// enforce a stricter `< 100` budget with margin for the NUL terminator). The
/// locked ADR-012 CI contract runs the workspace suite under `umask 0077` and
/// a >=90-byte `TMPDIR`; rooting socket scratch under that deep ambient
/// spelling makes even the compact `sp-s-<pid>-<ordinal>` directory overflow
/// `SUN_LEN`, so `UnixListener::bind` panics with "path must be shorter than
/// SUN_LEN". Fixture scratch therefore prefers the canonical system `/tmp` (a
/// real directory on Linux; canonicalization also resolves macOS `/tmp` to
/// `/private/tmp`) and only falls back to the ambient temp directory on hosts
/// that do not provide `/tmp`. The result is always canonical spelling so the
/// confined-open `canonicalize(...).starts_with(base)` containment checks see
/// the same root the planner canonicalizes.
fn r2_short_temp_root() -> PathBuf {
    let candidate = if Path::new("/tmp").is_dir() {
        PathBuf::from("/tmp")
    } else {
        std::env::temp_dir()
    };
    std::fs::canonicalize(&candidate).unwrap_or(candidate)
}

/// Mix monotonic time, pid, retry attempt and a stack address into a compact
/// unpredictable entropy value for exclusive scratch names. The security
/// boundary is atomic exclusive `mkdir` (see [`r2_create_exclusive_0700`]);
/// this suffix only makes name squatting impractical and collisions rare.
#[allow(clippy::cast_possible_truncation)] // only the low 32 entropy bits are needed
fn r2_scratch_entropy(attempt: u64) -> u32 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let stack_marker = 0u8;
    let mut hasher = DefaultHasher::new();
    nanos.hash(&mut hasher);
    std::process::id().hash(&mut hasher);
    attempt.hash(&mut hasher);
    (std::ptr::addr_of!(stack_marker) as usize).hash(&mut hasher);
    hasher.finish() as u32
}

/// Atomically create a fresh `0o700` directory at
/// `root/<base_name>-<entropy8>` and wrap it immediately in an RAII
/// [`R2Scratch`] guard.
///
/// This is the shared-`/tmp` safe creation primitive for every R2/R3 fixture
/// tree and socket scratch: it uses exclusive `DirBuilder::create` (the
/// `mkdir(2)` equivalent with `O_EXCL`), so a predictable name can never be
/// reused or hijacked by a pre-existing directory or symlink. On
/// `AlreadyExists` (the candidate exists as a directory *or* a symlink) it
/// retries with fresh entropy; every other error panics fail-closed. The RAII
/// guard is constructed immediately upon `mkdir` success before verifying mode
/// `0o700` via `symlink_metadata` and `set_permissions`, so even a panic during
/// permission verification/repair removes the directory on unwind.
/// `create_dir_all` is never used for shared-`/tmp` scratch.
fn r2_create_exclusive_0700(root: &Path, base_name: &str) -> R2Scratch {
    let mut attempt = 0u64;
    loop {
        let entropy = r2_scratch_entropy(attempt);
        let dir = root.join(format!("{base_name}-{entropy:08x}"));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        match builder.create(&dir) {
            Ok(()) => {
                // Construct RAII cleanup owner immediately before any fallible checks.
                let guard = R2Scratch { dir };
                #[cfg(unix)]
                {
                    let metadata = std::fs::symlink_metadata(&guard.dir)
                        .expect("symlink_metadata on the freshly created scratch dir");
                    assert!(
                        metadata.file_type().is_dir(),
                        "exclusive scratch path is not a directory: {}",
                        guard.dir.display()
                    );
                    let mode = metadata.permissions().mode() & 0o777;
                    if mode != 0o700 {
                        std::fs::set_permissions(&guard.dir, PermissionsExt::from_mode(0o700))
                            .expect("force mode 0o700 on exclusive scratch dir");
                    }
                }
                return guard;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                attempt += 1;
                assert!(
                    attempt < 64,
                    "exclusive scratch name kept colliding under {} after 64 retries",
                    root.display()
                );
            }
            Err(error) => panic!(
                "exclusive 0o700 scratch create failed at {}: {error}",
                dir.display()
            ),
        }
    }
}

/// RAII owner of an exclusively-created labeled R2/R3 fixture tree. The whole
/// tree is removed on [`Drop`] (best effort), including when a test panics
/// after creation; the [`Deref`] to [`Path`] (plus the [`AsRef`] impl)
/// exposes the directory for joins and `&Path` arguments.
struct R2Scratch {
    dir: PathBuf,
}

impl R2Scratch {
    /// Create `n252-p2-r2-<label>-<pid>-<ordinal>-<entropy8>` exclusively
    /// under the short canonical temp root and own it immediately.
    fn new(label: &str) -> Self {
        let ordinal = R2_SCRATCH_NEXT.fetch_add(1, Ordering::Relaxed);
        let root = r2_short_temp_root();
        let base_name = format!("n252-p2-r2-{label}-{}-{ordinal}", std::process::id());
        r2_create_exclusive_0700(&root, &base_name)
    }
}

impl AsRef<Path> for R2Scratch {
    fn as_ref(&self) -> &Path {
        &self.dir
    }
}

impl std::ops::Deref for R2Scratch {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.dir
    }
}

impl std::fmt::Debug for R2Scratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("R2Scratch").field("dir", &self.dir).finish()
    }
}

impl Drop for R2Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Create and return an RAII-owned unique short-lived scratch directory
/// under the canonical short temp root for R2/R3 filesystem regression
/// fixtures.
///
/// The directory is created atomically and exclusively with mode `0o700`
/// (see [`r2_create_exclusive_0700`]); the returned [`R2Scratch`] removes
/// the whole tree on normal scope exit and on panic. The root is the same
/// short canonical selector used by [`R2SocketScratch::new`]: socket
/// fixtures nested in a labeled R2 tree (for example
/// `n252-p2-r2-<label>-<pid>-<ord>-<entropy>/sockets/pg.sock`) stay inside
/// the `sun_path` budget even when the ambient `TMPDIR` is the deep
/// ADR-012 hardened CI path.
fn r2_scratch(label: &str) -> R2Scratch {
    R2Scratch::new(label)
}

/// RAII owner of a compact `sp-s-<pid>-<ordinal>-<entropy8>` Unix-socket
/// scratch directory. The directory is created exclusively with mode `0o700`
/// and the guard exists before any socket is bound or fixture file written;
/// the whole tree is removed on [`Drop`], including during unwinding from a
/// bind/length-guard panic.
struct R2SocketScratch {
    scratch: R2Scratch,
}

impl R2SocketScratch {
    /// Create the exclusive socket scratch directory under `base` (the
    /// audited mounted tree for in-tree socket tests) or under the short
    /// canonical `/tmp` selector when `base` is `None`.
    fn new(base: Option<&Path>) -> Self {
        let ordinal = R2_SCRATCH_NEXT.fetch_add(1, Ordering::Relaxed);
        let root = match base {
            Some(base) => base.to_path_buf(),
            None => r2_short_temp_root(),
        };
        let base_name = format!("sp-s-{}-{ordinal}", std::process::id());
        let scratch = r2_create_exclusive_0700(&root, &base_name);
        R2SocketScratch { scratch }
    }

    fn dir(&self) -> &Path {
        &self.scratch
    }
}

/// Bind a Unix listener at `path` after asserting the path fits the Linux
/// sun_path budget (`< 100` bytes, leaving margin for the NUL terminator and
/// platform headers). The length assertion turns a future long-path regression
/// into a clear test panic instead of an opaque bind error.
#[cfg(unix)]
fn r2_bind_short_socket(path: &Path) -> UnixListener {
    let len = path.as_os_str().as_encoded_bytes().len();
    assert!(
        len < 100,
        "unix socket path {} is {len} bytes, must stay under 100 for sun_path",
        path.display()
    );
    UnixListener::bind(path).unwrap_or_else(|error| {
        panic!(
            "bind short unix socket at {} (len={len}): {error}",
            path.display()
        )
    })
}

/// Create a short socket path inside a fresh exclusive `R2SocketScratch`
/// directory and bind it via [`r2_bind_short_socket`]. The third tuple element
/// is the RAII scratch guard (created before the bind) that removes the
/// directory tree on drop, including when the bind panics.
#[cfg(unix)]
fn r2_short_socket(label_file: &str) -> (PathBuf, UnixListener, R2SocketScratch) {
    let scratch = R2SocketScratch::new(None);
    let path = scratch.dir().join(label_file);
    let listener = r2_bind_short_socket(&path);
    (path, listener, scratch)
}

/// Assert an argv slice contains the exact native argument `expected`.
fn argv_has(argv: &[OsString], expected: &str) -> bool {
    argv.iter().any(|arg| arg == OsStr::new(expected))
}

/// Codex R12 P2: test-side portable classification of a spawn error as a
/// transient busy/resource condition. Mirrors the production
/// `is_transient_spawn_error` in `spawn_sandbox::bwrap`: typed `rustix` errno
/// constants give the right codes on Linux (`ETXTBSY` 26 / `EAGAIN` 11) and
/// Darwin (`ETXTBSY` 26 / `EAGAIN` 35); `WouldBlock` is transient everywhere
/// and the raw-errno arm is Unix-only.
fn r12_is_transient_spawn_error(error: &std::io::Error) -> bool {
    if error.kind() == std::io::ErrorKind::WouldBlock {
        return true;
    }
    #[cfg(unix)]
    {
        matches!(
            error.raw_os_error(),
            Some(code)
                if code == rustix::io::Errno::TXTBSY.raw_os_error()
                    || code == rustix::io::Errno::AGAIN.raw_os_error()
        )
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Codex R7 P2-3 / R11 F8: dynamically decide whether the given
/// `systemd-run` binary, probed with the EXACT validated plan environment
/// (`.env_clear().envs(env)`), is new enough (major >= 254) to accept
/// `--expand-environment=no`.
///
/// The R6 tests hardcoded the host's systemd 241 answer (`flag absent`); the
/// R7 gate matrix also runs on newer hosts and inside the faithful runner, so
/// assertions about the flag must derive the expectation from the launcher's
/// `--version` output using the same parse rule as the production probe
/// (`probe_systemd_major_version`). The bounded transient-spawn retry
/// (`r12_is_transient_spawn_error`, typed `rustix` ETXTBSY/EAGAIN codes)
/// mirrors the production uncached probe so a freshly written version stub
/// hit by the n252 write+exec burst race does not produce a false expectation.
/// A missing/unexecutable binary, nonzero exit, or unparseable version yields
/// `false` (the planner also omits the flag when its probe fails).
fn r7_expected_expand_flag(program: &Path, env: &BTreeMap<String, OsString>) -> bool {
    const MAX_ATTEMPTS: u32 = 8;
    let mut attempt = 0u32;
    loop {
        match std::process::Command::new(program)
            .arg("--version")
            .env_clear()
            .envs(env.iter())
            .output()
        {
            Ok(output) => {
                if !output.status.success() {
                    return false;
                }
                let text = String::from_utf8_lossy(&output.stdout);
                let first_line = text.lines().next().unwrap_or("");
                let mut tokens = first_line.split_whitespace();
                let _program_name = tokens.next();
                let Some(version_token) = tokens.next() else {
                    return false;
                };
                let major_str: String = version_token
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect();
                return matches!(major_str.parse::<u32>(), Ok(major) if major >= 254);
            }
            Err(error) => {
                let retryable = r12_is_transient_spawn_error(&error);
                attempt += 1;
                if retryable && attempt < MAX_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(u64::from(attempt)));
                    continue;
                }
                return false;
            }
        }
    }
}

/// Codex R8 P1-2: test-side mirror of the production omitted-`PATH` defpath
/// rule in `spawn_sandbox::bwrap::resolve_program_in_env_path`
/// (`BARE_PROGRAM_DEFPATH_DIRS = ["/bin", "/usr/bin"]`).
///
/// The default [`BwrapBackend`] carries an empty outer `systemd_user_env`
/// (no `PATH` key), so a bare configured `systemd-run` is resolved through
/// the hardcoded defpath to the first executable regular file, canonicalized.
/// Returns `None` when no defpath launcher exists; the planner then keeps the
/// raw bare configured word (and the R8 launch guard refuses a cgroup-scoped
/// unresolved bare launcher). Keeping this mirror in the integration crate
/// (which cannot see the `pub(crate)` resolver) pins the exact contract.
fn r8_defpath_systemd_run() -> Option<PathBuf> {
    for dir in [Path::new("/bin"), Path::new("/usr/bin")] {
        let candidate = dir.join("systemd-run");
        let Ok(meta) = std::fs::metadata(&candidate) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o111 == 0 {
                continue;
            }
        }
        return Some(std::fs::canonicalize(&candidate).unwrap_or(candidate));
    }
    None
}

/// Assert that a default-backend cgroup plan's outer program follows the R8
/// defpath resolution contract for the bare `systemd-run` configured word.
///
/// Codex R11 F7: only canonical identity and absoluteness are asserted here.
/// The resolved target may carry a distinct basename (an alias-tolerant
/// external launcher reached through a defpath symlink), so a
/// `file_name() == "systemd-run"` equality would be a false failure.
fn assert_r8_default_systemd_program(program: &Path) {
    match r8_defpath_systemd_run() {
        Some(resolved) => {
            assert_eq!(
                program, resolved,
                "bare systemd-run with no plan PATH must resolve via /bin:/usr/bin defpath"
            );
            assert!(
                program.is_absolute(),
                "resolved launcher must be absolute: {}",
                program.display()
            );
        }
        None => assert_eq!(
            program,
            Path::new("systemd-run"),
            "without a defpath launcher the raw configured bare word is retained"
        ),
    }
}

/// Codex R11 F7: test-side mirror of the production bare-word resolver when
/// the validated plan env carries an EXPLICIT `PATH` (even empty): the PATH
/// value is the exclusive search list, empty components are skipped, and the
/// first executable regular `systemd-run` is returned canonicalized.
fn r11_resolve_bare_systemd_run_in_env(env: &BTreeMap<String, OsString>) -> Option<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let path_value = env.get("PATH")?;
        for dir in path_value.to_string_lossy().split(':') {
            if dir.is_empty() {
                continue;
            }
            let candidate = PathBuf::from(dir).join("systemd-run");
            if std::fs::metadata(&candidate)
                .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
            {
                return Some(std::fs::canonicalize(&candidate).unwrap_or(candidate));
            }
        }
        None
    }
    #[cfg(not(unix))]
    {
        let _ = env;
        None
    }
}

/// Codex R11 F3: test-side mirror of the NO-`PATH` defpath arm of
/// `resolve_program_in_env_path` (`BARE_PROGRAM_DEFPATH_DIRS = ["/bin",
/// "/usr/bin"]`): a bare word with an empty plan env is searched left-to-right
/// in those two directories only (never `/usr/local/bin` or the ambient
/// `PATH`), first executable regular file wins and is canonicalized.
#[cfg(unix)]
fn r11_resolve_defpath_word(word: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    for dir in [Path::new("/bin"), Path::new("/usr/bin")] {
        let candidate = dir.join(word);
        if std::fs::metadata(&candidate)
            .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        {
            return Some(std::fs::canonicalize(&candidate).unwrap_or(candidate));
        }
    }
    None
}

/// Codex R11 F6/F7: build a backend whose outer `systemd-run` is an absolute
/// executable stub reporting `systemd 255.4-1`, so the version-gated scope
/// properties (`CPUQuotaPeriodSec` >= 242, `RuntimeMaxSec` >= 244) and the
/// `--expand-environment=no` flag (>= 254) are accepted deterministically
/// regardless of the host's real systemd version (the n252 verification host
/// ships systemd 241, which correctly rejects the gated properties). Returns
/// the backend and the scratch root the caller removes at test end. The stub
/// word is absolute, so the planner's multi-component resolver canonicalizes
/// it and the production probe runs the stub with the validated plan env; the
/// probe's bounded ETXTBSY/EAGAIN retry covers the fresh-write exec race.
#[cfg(unix)]
fn r11_v255_backend(label: &str) -> (BwrapBackend, PathBuf) {
    let ordinal = R2_SCRATCH_NEXT.fetch_add(1, Ordering::Relaxed);
    let root = std::fs::canonicalize(std::env::temp_dir())
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!(
            "n252-pr410-r11-plan-{label}-{}-{ordinal}",
            std::process::id()
        ));
    std::fs::create_dir_all(&root).expect("create r11 v255 backend scratch");
    std::fs::set_permissions(&root, PermissionsExt::from_mode(0o700))
        .expect("chmod 0700 r11 v255 scratch");
    let stub_dir = root.join("bin");
    std::fs::create_dir_all(&stub_dir).expect("create r11 stub dir");
    let stub = stub_dir.join("systemd-run");
    let script = "#!/bin/sh\nprintf '%s\\n' 'systemd 255.4-1'\n";
    std::fs::write(&stub, script).expect("write r11 v255 systemd-run stub");
    std::fs::set_permissions(&stub, PermissionsExt::from_mode(0o755))
        .expect("chmod 0755 r11 v255 stub");
    let backend = BwrapBackend {
        systemd_run_program: stub.clone(),
        ..BwrapBackend::default()
    };
    (backend, root)
}

/// Codex R11 F1: normalize the mask-trampoline `Command` shape of a prepared
/// launch and return `(interpreter_basename, script, esc_prefix, k, target_program)`.
///
/// The two production layouts are:
///   Perl:   `<abs-perl>   -e <script> <esc_prefix> <k> <prog> <target_args...>`
///   Python: `<abs-python> -I -S -c <script> <esc_prefix> <k>
///           <allowed_count> <key...> <prog> <target_args...>`
///
/// The interpreter is always an absolute trusted path (never PATH-resolved by
/// the parent), and the returned `k` is the decimal mask count. For Python the
/// program index is derived from the count of allowlisted plan keys (Codex R12
/// P1-2).
#[cfg(unix)]
fn r11_trampoline_parts(prepared: &PreparedLaunch) -> (String, String, String, String, PathBuf) {
    let command = prepared.command();
    let interpreter = Path::new(command.get_program());
    let name = interpreter
        .file_name()
        .and_then(|name| name.to_str())
        .expect("mask trampoline interpreter has a file name")
        .to_owned();
    assert!(
        interpreter.is_absolute(),
        "mask trampoline interpreter must be an absolute trusted path: {}",
        interpreter.display()
    );
    let args: Vec<OsString> = command.get_args().map(OsStr::to_owned).collect();
    let (script_idx, esc_idx, k_idx, prog_idx) = match name.as_str() {
        "perl" => {
            assert_eq!(
                args[0].to_string_lossy(),
                "-e",
                "Perl trampoline uses `-e <script>`: {args:?}"
            );
            (1usize, 2usize, 3usize, 4usize)
        }
        "python3" => {
            assert_eq!(
                args[0].to_string_lossy(),
                "-I",
                "Python trampoline `-I`: {args:?}"
            );
            assert_eq!(
                args[1].to_string_lossy(),
                "-S",
                "Python trampoline `-S`: {args:?}"
            );
            assert_eq!(
                args[2].to_string_lossy(),
                "-c",
                "Python trampoline `-c`: {args:?}"
            );
            // New R12 framing: args[3]=script, [4]=esc_prefix, [5]=k,
            // [6]=allowed_count, [7..7+count]=key names, then prog.
            let allowed_count: usize = args[6]
                .to_string_lossy()
                .parse()
                .expect("Python trampoline allowed_count is a decimal usize");
            for key_index in 0..allowed_count {
                let key_arg = &args[7 + key_index];
                assert!(
                    !key_arg.to_string_lossy().is_empty(),
                    "Python trampoline allowlist key names are non-empty: {args:?}"
                );
            }
            (3usize, 4usize, 5usize, 7 + allowed_count)
        }
        other => panic!("unexpected mask trampoline interpreter basename: {other}"),
    };
    let script = args[script_idx].to_string_lossy().into_owned();
    let esc_prefix = args[esc_idx].to_string_lossy().into_owned();
    let k = args[k_idx].to_string_lossy().into_owned();
    let target_program = PathBuf::from(&args[prog_idx]);
    assert!(
        esc_prefix.starts_with("__SPAWN_SANDBOX_ENV_ESC_"),
        "escape prefix uses the prescribed pigeonhole form: {esc_prefix}"
    );
    (name, script, esc_prefix, k, target_program)
}

/// Assert the extracted R11 trampoline script contains the prescribed
/// per-fd `/dev/null` synthesis, CLOEXEC clearing, env restoration and exec
/// contract for the selected interpreter, and that the R10 shared-shell
/// `exec 3</dev/null` shape is gone.
#[cfg(unix)]
fn r11_assert_trampoline_script(name: &str, script: &str) {
    match name {
        "perl" => {
            assert!(
                script.contains("for my $fd (3 .. 3 + $k - 1)"),
                "Perl trampoline must synthesize fds 3..3+k-1: {script}"
            );
            assert!(
                script.contains("POSIX::open(\"/dev/null\", O_RDONLY)"),
                "Perl trampoline opens /dev/null per fd: {script}"
            );
            assert!(
                script.contains("S_ISCHR($st[2])"),
                "Perl trampoline verifies the synthesized fd is a character device: {script}"
            );
            assert!(
                script.contains("POSIX::dup2($o, $fd)"),
                "Perl trampoline aligns each opened fd to its deterministic target: {script}"
            );
            assert!(
                script.contains("fcntl($fh, F_SETFD, 0)"),
                "Perl trampoline clears FD_CLOEXEC so the fd survives exec: {script}"
            );
            assert!(
                script.contains("index($_, $esc_prefix) == 0"),
                "Perl trampoline restores escaped environment keys: {script}"
            );
            assert!(
                script.contains("length($prog)")
                    && script.contains("SPAWN_TRAMPOLINE_EXEC_ERR=2\\n"),
                "Perl trampoline emits the ENOENT sentinel and exits 127 for an empty target program: {script}"
            );
            assert!(
                script.contains("exec { $prog } $prog, @ARGV"),
                "Perl trampoline execs the resolved target with the spliced argv: {script}"
            );
        }
        "python3" => {
            assert!(
                script.contains("for fd in range(3, 3 + k):"),
                "Python trampoline must synthesize fds 3..3+k-1: {script}"
            );
            assert!(
                script.contains("os.fstat(o)") && script.contains("stat.S_ISCHR(st.st_mode)"),
                "Python trampoline verifies the synthesized fd is a character device: {script}"
            );
            assert!(
                script.contains("os.dup2(o, fd)"),
                "Python trampoline aligns each opened fd to its deterministic target: {script}"
            );
            assert!(
                script.contains("os.set_inheritable(fd, True)"),
                "Python trampoline marks each fd inheritable across exec: {script}"
            );
            assert!(
                script.contains("key.startswith(prefix_b)"),
                "Python trampoline restores escaped environment bytes: {script}"
            );
            assert!(
                script.contains("if not prog:") && script.contains("os._exit(127)"),
                "Python trampoline exits 127 for an empty target program: {script}"
            );
            assert!(
                script.contains("allowed_count")
                    && script.contains("allowed_keys")
                    && script
                        .contains("sys.argv[arg_index].encode(\"utf-8\", \"surrogateescape\")"),
                "Python trampoline parses the count+key allowlist framing: {script}"
            );
            assert!(
                script.contains(
                    "clean_env = {key: value for key, value in os.environb.items() if key in allowed_keys}"
                )
                    && script.contains("os.execve(prog, [prog] + args, clean_env)"),
                "Python trampoline execs the resolved target with the allowlist-filtered env: {script}"
            );
        }
        _ => panic!("trampoline kind was matched by r11_trampoline_parts"),
    }
    assert!(
        !script.contains("exec 3</dev/null"),
        "the R10 shared `/bin/sh` redirection shape must be gone: {script}"
    );
}

/// Index of the first `argv` window equal to `[flag, value]`.
fn pair_index(argv: &[OsString], flag: &str, value: &str) -> Option<usize> {
    argv.windows(2)
        .position(|w| w[0] == OsStr::new(flag) && w[1] == OsStr::new(value))
}

/// Index of the first `argv` window equal to `[flag, a, b]`.
fn triple_index(argv: &[OsString], flag: &str, a: &str, b: &str) -> Option<usize> {
    argv.windows(3)
        .position(|w| w[0] == OsStr::new(flag) && w[1] == OsStr::new(a) && w[2] == OsStr::new(b))
}

/// Whether an argv window exactly equals the given UTF-8 words.
fn window_eq(window: &[OsString], expected: &[&str]) -> bool {
    window.len() == expected.len()
        && window
            .iter()
            .zip(expected)
            .all(|(arg, word)| arg == OsStr::new(word))
}

// ---------------------------------------------------------------------------
// Slimming toolkit (Assignment A): small shared fixture/assertion helpers that
// replace repeated inline setup and substring sequences. Every helper keeps
// the original success/failure condition; the exact asserted substrings stay
// as data at each call site/row so no diagnostic contract is weakened.
// ---------------------------------------------------------------------------

/// Create a directory tree (including all parents), panicking with the path.
fn fs_mkdir_all(path: &Path) {
    std::fs::create_dir_all(path)
        .unwrap_or_else(|e| panic!("create_dir_all {} failed: {e}", path.display()));
}

/// Write `bytes` to `path`, creating parent directories as needed.
fn fs_write_bytes(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs_mkdir_all(parent);
    }
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("write {} failed: {e}", path.display()));
}

/// Set a raw Unix permission mode on `path`.
#[cfg(unix)]
fn fs_chmod(path: &Path, mode: u32) {
    std::fs::set_permissions(path, PermissionsExt::from_mode(mode))
        .unwrap_or_else(|e| panic!("chmod {mode:o} {} failed: {e}", path.display()));
}

/// Create a symbolic link `dst -> src`.
#[cfg(unix)]
fn fs_symlink(src: &Path, dst: &Path) {
    std::os::unix::fs::symlink(src, dst)
        .unwrap_or_else(|e| panic!("symlink {} -> {} failed: {e}", dst.display(), src.display()));
}

/// Assert `text` contains every needle (the original per-substring asserts,
/// factored so each test keeps its full needle list as data).
fn assert_text_contains(text: &str, needles: &[&str]) {
    for needle in needles {
        assert!(
            text.contains(needle),
            "expected substring `{needle}` in text: {text}"
        );
    }
}

/// Assert `text` contains none of the needles.
fn assert_text_absent(text: &str, needles: &[&str]) {
    for needle in needles {
        assert!(
            !text.contains(needle),
            "unexpected substring `{needle}` in text: {text}"
        );
    }
}

/// Assert a plan error is the fail-closed `UnsupportedOnHost` variant.
fn assert_unsupported_on_host(error: &SandboxError) {
    assert!(
        matches!(error, SandboxError::UnsupportedOnHost(_)),
        "expected UnsupportedOnHost, got {error:?}"
    );
}

/// Assert a plan error is the `InvalidLimits` variant.
fn assert_invalid_limits(error: &SandboxError) {
    assert!(
        matches!(error, SandboxError::InvalidLimits(_)),
        "expected InvalidLimits, got {error:?}"
    );
}

/// Plan `profile` with the default backend and assert the mandatory-secret
/// tier rejected it with `SecretEnvLeak { key: expected_key }` (the exact
/// un-bypassable contract shared by every secret-key row).
fn assert_secret_env_leak(profile: &SandboxProfile, expected_key: &str) {
    let error = BwrapBackend::default().plan(profile).expect_err(&format!(
        "{expected_key} must be blocked even when allow-listed"
    ));
    match error {
        SandboxError::SecretEnvLeak { key: leaked } => assert_eq!(leaked, expected_key),
        other => panic!("expected SecretEnvLeak for {expected_key}, got {other:?}"),
    }
}

/// Assert a Display error's text contains every needle.
fn assert_err_contains<E: std::fmt::Display>(error: &E, needles: &[&str]) {
    assert_text_contains(&error.to_string(), needles);
}

/// The explicit direct (no systemd scope) bwrap backend used by the
/// limit-fail-closed tests: bare program words and an empty outer env.
fn direct_bwrap_backend() -> BwrapBackend {
    BwrapBackend {
        bwrap_program: PathBuf::from("bwrap"),
        systemd_run_program: PathBuf::from("systemd-run"),
        systemd_scope: false,
        systemd_user_env: BTreeMap::default(),
        keyctl_program: None,
    }
}

/// Find the spliced `--perms 0444 --ro-bind-data <fd> <dst>` five-token
/// window in prepared target args (R11 F1 ordinal-fd coordinate).
fn find_ro_bind_data_window<'a>(args: &'a [OsString], dst: &str) -> Option<&'a [OsString]> {
    args.windows(5).find(|w| {
        w[0] == OsStr::new("--perms")
            && w[1] == OsStr::new("0444")
            && w[2] == OsStr::new("--ro-bind-data")
            && w[4] == OsStr::new(dst)
    })
}

/// The five canonical real FHS same-path RoBind triples plus `Dev`/`Proc`
/// used by the real-bwrap mask proof workloads so absolute helpers resolve
/// through the full chain exactly as in production launches.
fn r5_real_fhs_mounts() -> Vec<MountSpec> {
    ["/usr", "/lib", "/lib64", "/bin", "/etc"]
        .into_iter()
        .map(|tree| MountSpec::RoBind {
            src: PathBuf::from(tree),
            dst: PathBuf::from(tree),
        })
        .chain([MountSpec::Dev, MountSpec::Proc])
        .collect()
}

/// Unlink a `TempMaskFile` host path and replace it with `marker`, then prove
/// the replacement is really readable byte-identical (the swap teeth shared by
/// every real-mask tamper sequence).
fn r5_replace_mask_marker(mask: &TempMaskFile, marker: &str) {
    std::fs::remove_file(mask.path()).expect("unlink the pinned host mask path");
    fs_write_bytes(mask.path(), marker.as_bytes());
    assert_eq!(
        std::fs::read_to_string(mask.path()).expect("replacement readable"),
        marker,
        "the host path really carries the replacement marker"
    );
}

/// Assert the shared single-mask real-exec proof lines: the tagged nonce
/// echo, `mode=444` / `size=0` / `regular empty file`, `BYTES:\n0`,
/// `WRITE=DENIED`, and absence of the host replacement-marker token.
fn r5_assert_single_mask_proof(stdout: &str, nonce_echo: &str, marker_token: &str) {
    assert_text_contains(
        stdout,
        &[
            nonce_echo,
            "mode=444",
            "size=0",
            "regular empty file",
            "BYTES:\n0",
            "WRITE=DENIED",
        ],
    );
    assert_text_absent(stdout, &[marker_token]);
}

/// Run a minimal real bwrap smoke (`--ro-bind / / /bin/true`) that exercises
/// the same user-namespace creation and uid-map setup as every flagship
/// workload. Resolving the binary is not enough: on Ubuntu 24.04 GitHub
/// runners the AppArmor default `kernel.apparmor_restrict_unprivileged_userns=1`
/// makes bwrap fail with `bwrap: setting up uid map: Permission denied` even
/// though `/usr/bin/bwrap` exists and is executable. Returns `true` only when
/// the host can actually create a bwrap sandbox; on failure it prints the
/// loud skip diagnostic (including bwrap's stderr) and returns `false`, so
/// callers take the suite's runtime-skip path instead of panicking inside a
/// flagship workload. This is a capability gate, never an `#[ignore]`.
fn r5_bwrap_runtime_capable(bwrap: &Path, skip_tag: &str) -> bool {
    let probe = std::process::Command::new(bwrap)
        .args(["--ro-bind", "/", "/", "/bin/true"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .output();
    match probe {
        Ok(out) if out.status.success() => true,
        Ok(out) => {
            eprintln!(
                "{skip_tag}_SKIP: bwrap runtime capability probe failed status={} stderr={}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            );
            false
        }
        Err(error) => {
            eprintln!("{skip_tag}_SKIP: bwrap runtime probe spawn failed: {error}");
            false
        }
    }
}

/// Deterministic tooth for [`r5_bwrap_runtime_capable`]: two executable fake
/// bwrap programs reproduce the CI uid-map denial shape and a healthy host.
/// The denial fake must be classified as incapable (so the flagship tests
/// loud-skip on locked-down hosts) while the zero-exit fake passes.
#[cfg(unix)]
#[test]
fn r5_bwrap_runtime_probe_gate_recognizes_uid_map_denial() {
    let dir = r2_scratch("bwrap-probe");
    let denied = dir.join("bwrap-uid-map-denied");
    fs_write_bytes(
        &denied,
        b"#!/bin/sh\necho 'bwrap: setting up uid map: Permission denied' >&2\nexit 1\n",
    );
    fs_chmod(&denied, 0o755);
    let healthy = dir.join("bwrap-healthy");
    fs_write_bytes(&healthy, b"#!/bin/sh\nexit 0\n");
    fs_chmod(&healthy, 0o755);

    assert!(
        !r5_bwrap_runtime_capable(&denied, "R5_BWRAP_PROBE_DENIED"),
        "uid-map denial probe must classify bwrap as incapable"
    );
    assert!(
        r5_bwrap_runtime_capable(&healthy, "R5_BWRAP_PROBE_OK"),
        "zero-exit probe must classify bwrap as capable"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// systemd-run's transient-scope announcement wording changed across systemd
/// releases: Debian 10 / systemd 237 (N252) prints
/// `Running scope as unit: <unit>.scope`, while Ubuntu 24.04 / systemd 255
/// (GitHub runners) prints `Running as unit: <unit>.scope; invocation ID: …`.
/// Both spellings prove the production chain ran inside the announced scope;
/// the `.scope` suffix anchors the unit identity. CI run 47153476139 exposed
/// the newer wording after the bwrap uid-map probe unblocked the workload.
fn systemd_scope_announced(stderr: &str) -> bool {
    stderr.contains(".scope")
        && (stderr.contains("Running scope as unit") || stderr.contains("Running as unit"))
}

/// Deterministic tooth for [`systemd_scope_announced`]: both real systemd
/// announcement wordings must be recognized, and an unrelated bwrap error
/// must not satisfy the scope-announcement assertion.
#[cfg(unix)]
#[test]
fn systemd_scope_announcement_predicate_accepts_both_wordings() {
    let old_wording = "Running scope as unit: r6-p2-1-production-flagship.scope.";
    let new_wording = "Running as unit: r6-p2-1-production-flagship.scope; \
                       invocation ID: 433634cf70ad4c3b8921ad0c644a3604";
    let unrelated = "bwrap: setting up uid map: Permission denied";
    assert!(
        systemd_scope_announced(old_wording),
        "legacy systemd 237 wording must be recognized"
    );
    assert!(
        systemd_scope_announced(new_wording),
        "systemd 255 wording must be recognized"
    );
    assert!(
        !systemd_scope_announced(unrelated),
        "a bare bwrap error must not count as a scope announcement"
    );
}

/// Resolve the real bwrap binary and prove it can actually set up a sandbox,
/// or emit the suite's loud skip marker and return `None` (same runtime-skip
/// convention as every real-bwrap integration test; never `#[ignore]`).
fn r5_bwrap_or_skip(skip_tag: &str) -> Option<PathBuf> {
    let Some(bwrap) = r5_resolve_bwrap() else {
        eprintln!("{skip_tag}_SKIP: no executable bwrap found");
        return None;
    };
    if !r5_bwrap_runtime_capable(&bwrap, skip_tag) {
        return None;
    }
    Some(bwrap)
}

/// Capability gate for the real systemd-user-bus chain: run a transient
/// `systemd-run --user --scope --collect --unit <prefix>-cap-<nonce> /bin/true`
/// with the shared dynamic session env. Returns `true` when the probe succeeds
/// (and best-effort stops the probe unit); otherwise prints the exact skip
/// diagnostic, cleans up, and returns `false` so the caller returns early.
fn r5_user_systemd_capable(
    systemd_run: &Path,
    user_env: &BTreeMap<String, OsString>,
    skip_tag: &str,
    unit_prefix: &str,
) -> bool {
    let probe_unit = format!("{unit_prefix}-{}", r5_nonce("cap"));
    let cap = std::process::Command::new(systemd_run)
        .args([
            "--user",
            "--scope",
            "--collect",
            "--unit",
            &probe_unit,
            "/bin/true",
        ])
        .env_clear()
        .envs(user_env.iter())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .output();
    match cap {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            eprintln!(
                "{skip_tag}_SKIP: user systemd scope probe failed status={} stderr={}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            );
            r5_best_effort_stop_user_unit(systemd_run, &format!("{probe_unit}.scope"), user_env);
            return false;
        }
        Err(error) => {
            eprintln!("{skip_tag}_SKIP: systemd-run probe spawn failed: {error}");
            return false;
        }
    }
    r5_best_effort_stop_user_unit(systemd_run, &format!("{probe_unit}.scope"), user_env);
    true
}

/// A real temporary zero-byte regular file with mode exactly `0o444`, removed
/// (and its parent scratch directory) on drop. The mode is restored to writable
/// before removal so the Drop cleanup cannot fail on a read-only file.
struct TempMaskFile {
    path: PathBuf,
    dir: PathBuf,
}

impl TempMaskFile {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let ordinal = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp_root =
            std::fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
        let dir = temp_root.join(format!("n252-p2-mask-{}-{ordinal}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create mask scratch dir");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
            .expect("chmod 0700 mask scratch dir");
        let path = dir.join("empty-0444");
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("create empty mask file");
        drop(file);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o444))
            .expect("chmod 0444 mask file");
        Self { path, dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempMaskFile {
    fn drop(&mut self) {
        let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o644));
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_dir(&self.dir);
    }
}

/// The eight FHS root directory names (relative to a synthetic root's `fhs/`
/// directory), in the exact production order of
/// [`spawn_sandbox::DEFAULT_FHS_ROOTS`].
const SYNTH_FHS_NAMES: &[&str] = &[
    "usr", "bin", "sbin", "lib", "lib64", "lib32", "libx32", "etc",
];

/// A controlled, fully host-independent FHS + home + workspace tree for gate
/// profile planning tests.
///
/// The production gate presets bind the eight real FHS roots (`/usr`, `/etc`,
/// …) and the planner recursively audits every mounted tree for Unix sockets
/// and unreadable directories. On polluted hosts those real trees contain
/// root-owned `0711` agent directories (for example `/usr/local/tao/agent`)
/// that the unprivileged test user cannot read, so planning correctly fails
/// closed with EACCES — which is the production security behavior, not a
/// planner bug. Tests that assert argv shape therefore build profiles against
/// a synthetic tree where every root is a small controlled directory. The
/// genuine permission-denied fail-closed path is exercised separately with a
/// dedicated [`SynthFhs`] carrying an explicit `chmod 0111` child
/// (see `gate_build_synthetic_fhs_unreadable_0111_dir_fails_closed`).
struct SynthFhs {
    root: PathBuf,
}

impl SynthFhs {
    /// Create a fresh unique synthetic tree under the OS temp directory.
    fn fresh(label: &str) -> Self {
        let ordinal = R2_SCRATCH_NEXT.fetch_add(1, Ordering::Relaxed);
        let temp_root =
            std::fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
        let root = temp_root.join(format!(
            "spawn-gate-synth-fhs-{label}-{}-{ordinal}",
            std::process::id()
        ));
        let synth = Self { root };
        for dir in synth.all_dirs() {
            std::fs::create_dir_all(&dir).expect("create synthetic FHS directory");
        }
        synth
    }

    /// The process-shared, idempotent fixture tree backing
    /// [`gate_build_fixture`]. A stable path is reused across tests and test
    /// runs; the tree contains only empty controlled directories.
    fn shared() -> &'static SynthFhs {
        static SHARED: std::sync::OnceLock<SynthFhs> = std::sync::OnceLock::new();
        SHARED.get_or_init(|| {
            let temp_root = std::fs::canonicalize(std::env::temp_dir())
                .unwrap_or_else(|_| std::env::temp_dir());
            let synth = SynthFhs {
                root: temp_root.join("spawn-gate-sandbox-plans-shared-fhs"),
            };
            for dir in synth.all_dirs() {
                std::fs::create_dir_all(&dir).expect("create shared synthetic FHS directory");
            }
            synth
        })
    }

    fn all_dirs(&self) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = SYNTH_FHS_NAMES
            .iter()
            .map(|name| self.fhs_root(name))
            .collect();
        dirs.push(self.home());
        dirs.push(self.registry());
        dirs.push(self.rustup());
        dirs.push(self.work());
        dirs
    }

    fn fhs_root(&self, name: &str) -> PathBuf {
        self.root.join("fhs").join(name)
    }

    /// The eight synthetic FHS root paths in production order.
    fn roots(&self) -> Vec<PathBuf> {
        SYNTH_FHS_NAMES
            .iter()
            .map(|name| self.fhs_root(name))
            .collect()
    }

    fn home(&self) -> PathBuf {
        self.root.join("home").join("owner")
    }

    fn registry(&self) -> PathBuf {
        self.home().join(".cargo").join("registry")
    }

    fn rustup(&self) -> PathBuf {
        self.home().join(".rustup")
    }

    fn work(&self) -> PathBuf {
        self.root.join("work").join("candidate")
    }

    /// Build a gate-build profile against this synthetic tree.
    fn gate_build_profile(&self, command: Vec<String>) -> SandboxProfile {
        SandboxProfile::gate_build_with_fhs(
            &self.roots(),
            &self.work(),
            &self.home(),
            &[],
            &self.registry(),
            &self.rustup(),
            command,
        )
        .expect("synthetic gate build profile")
    }

    /// Build a gate-scenario profile against this synthetic tree.
    fn gate_scenario_profile(
        &self,
        pg_socket: Option<&Path>,
        delegate_cgroup_subtree: Option<String>,
        command: Vec<String>,
    ) -> SandboxProfile {
        SandboxProfile::gate_scenario_with_fhs(
            &self.roots(),
            &self.work(),
            &self.home(),
            &[],
            pg_socket,
            delegate_cgroup_subtree,
            command,
        )
        .expect("synthetic gate scenario profile")
    }
}

impl Drop for SynthFhs {
    fn drop(&mut self) {
        // Restore search/read bits on any mode-restricted child so the tree
        // can be removed; the dedicated 0111 test also installs its own guard.
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Restores `0o755` permissions on a path when dropped, so a `chmod 0111`
/// fixture child never blocks [`SynthFhs`] tree removal.
#[cfg(unix)]
struct ModeRestore<'a> {
    path: &'a Path,
}

#[cfg(unix)]
impl Drop for ModeRestore<'_> {
    fn drop(&mut self) {
        let _ = std::fs::set_permissions(self.path, PermissionsExt::from_mode(0o755));
    }
}

fn gate_build_fixture() -> SandboxProfile {
    SynthFhs::shared().gate_build_profile(vec!["cargo".into(), "test".into(), "--workspace".into()])
}

/// Pin the PRODUCTION default FHS contract without walking the host trees:
/// the public default roots are exactly the eight canonical FHS paths and the
/// default gate-build profile emits them as same-path `--ro-bind-try` triples
/// through the pure argv emitter (no filesystem audit).
#[test]
fn gate_build_default_fhs_roots_match_canonical_eight_and_emit_triples() {
    assert_eq!(
        spawn_sandbox::DEFAULT_FHS_ROOTS,
        [
            "/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32", "/libx32", "/etc",
        ]
    );
    let profile = SandboxProfile::gate_build(
        Path::new("/tmp/gate/candidate"),
        Path::new("/home/owner"),
        &[],
        Path::new("/home/owner/.cargo/registry"),
        Path::new("/home/owner/.rustup"),
        vec!["cargo".into(), "test".into()],
    )
    .expect("default gate build profile");
    let mut args: Vec<OsString> = Vec::new();
    spawn_sandbox::emit_mount_args_os(&profile.mounts, &mut args).expect("emit default mount args");
    for root in spawn_sandbox::default_fhs_roots() {
        let root_s = root.to_string_lossy().into_owned();
        assert!(
            triple_index(&args, "--ro-bind-try", &root_s, &root_s).is_some(),
            "default FHS root {root_s} must emit --ro-bind-try {root_s} {root_s}"
        );
    }
    assert!(
        !args
            .windows(3)
            .any(|w| window_eq(w, &["--ro-bind", "/", "/"])),
        "default profile must not carry a wholesale `--ro-bind / /`: {:?}",
        os_strings(&args)
    );
}

/// The security-critical fail-closed permission check is preserved and tested
/// on a CONTROLLED tree: a synthetic FHS root containing a `chmod 0111`
/// directory (searchable but unreadable by the unprivileged test user) makes
/// the plan-time recursive audit fail with the EACCES diagnostic instead of
/// silently skipping the tree.
#[cfg(unix)]
#[test]
fn gate_build_synthetic_fhs_unreadable_0111_dir_fails_closed() {
    let fhs = SynthFhs::fresh("unreadable-0111");
    let denied = fhs.fhs_root("etc").join("agent-boundary-denied");
    std::fs::create_dir_all(&denied).expect("create denied dir");
    std::fs::set_permissions(&denied, PermissionsExt::from_mode(0o111))
        .expect("chmod 0111 denied dir");
    // Restore permissions before the temp tree is removed even on assertion
    // failure.
    let _restore = ModeRestore { path: &denied };

    let profile = fhs.gate_build_profile(vec!["cargo".into(), "test".into()]);
    let backend = BwrapBackend::default();
    let err = backend
        .plan(&profile)
        .expect_err("an unreadable FHS subtree must fail the plan closed");
    let detail = err.to_string();
    assert!(
        detail.contains("permission denied") || detail.contains("Permission denied"),
        "expected an EACCES permission-denied audit error, got: {detail}"
    );
    assert!(
        detail.contains(&denied.display().to_string()),
        "error must name the controlled unreadable directory `{}`: {detail}",
        denied.display()
    );
}

#[test]
fn gate_build_and_scenario_compile_deterministic_bwrap_plans() {
    let fhs = SynthFhs::shared();
    let profile = gate_build_fixture();
    let backend = BwrapBackend::default();
    let plan = backend.plan(&profile).expect("gate build plan");
    assert_eq!(plan.program, Path::new("bwrap"));
    assert!(argv_has(&plan.argv, "--unshare-net"));
    assert!(argv_has(&plan.argv, "--unshare-user"));
    assert!(argv_has(&plan.argv, "--clearenv"));
    // P1-7 (Codex R3): gate presets request `--new-session` (TIOCSTI hardening).
    assert!(
        argv_has(&plan.argv, "--new-session"),
        "gate build argv must carry --new-session: {:?}",
        plan.argv
    );
    // P1-2 (Codex R3): the wholesale `RoBind { /, / }` is replaced by the
    // eight immutable FHS roots as `--ro-bind-try` mounts. In this
    // host-independent fixture the roots are the controlled synthetic trees
    // (same order and same-path shape as the production DEFAULT_FHS_ROOTS;
    // the production literal contract is pinned by
    // `gate_build_default_fhs_roots_match_canonical_eight_and_emit_triples`).
    for root in fhs.roots() {
        let root_s = root.to_string_lossy().into_owned();
        assert!(
            triple_index(&plan.argv, "--ro-bind-try", &root_s, &root_s).is_some(),
            "FHS root {root_s} must be emitted as --ro-bind-try {root_s} {root_s}"
        );
    }
    assert!(
        !plan
            .argv
            .windows(3)
            .any(|w| window_eq(w, &["--ro-bind", "/", "/"])),
        "gate build must not carry a wholesale `--ro-bind / /`: {:?}",
        plan.argv
    );
    // The synthetic fixture carries no MaskFile/UnixSocket pins.
    assert!(plan.pinned_mounts.is_empty());
    let work_s = fhs.work().to_string_lossy().into_owned();
    let tree_bind =
        triple_index(&plan.argv, "--bind", &work_s, &work_s).expect("workspace rw bind emitted");
    assert!(
        tree_bind > pair_index(&plan.argv, "--tmpfs", "/tmp").unwrap(),
        "workspace subdir bind must stack after the /tmp tmpfs shield"
    );

    // P1-2/R2: all four runtime-directory shields are emitted before the home
    // shield and every later sub-path bind. Order: /tmp, /var/tmp, /run,
    // /var/run, then the host home tmpfs. Shield destinations are the fixed
    // production FHS/runtime paths regardless of the synthetic root layout.
    let tmp_shield = pair_index(&plan.argv, "--tmpfs", "/tmp").expect("/tmp shield");
    let var_tmp_shield = pair_index(&plan.argv, "--tmpfs", "/var/tmp").expect("/var/tmp shield");
    let run_shield = pair_index(&plan.argv, "--tmpfs", "/run").expect("/run shield");
    let var_run_shield = pair_index(&plan.argv, "--tmpfs", "/var/run").expect("/var/run shield");
    assert!(tmp_shield < var_tmp_shield);
    assert!(var_tmp_shield < run_shield);
    assert!(run_shield < var_run_shield);

    // P1-2: the host home is shielded with a tmpfs before the toolchain
    // read-only binds are stacked on top, and HOME is the private sandbox home.
    let home_s = fhs.home().to_string_lossy().into_owned();
    let shield = pair_index(&plan.argv, "--tmpfs", &home_s).expect("home tmpfs shield emitted");
    assert!(
        var_run_shield < shield,
        "runtime shields must precede the home shield"
    );
    let rustup_s = fhs.rustup().to_string_lossy().into_owned();
    let rustup_bind = triple_index(&plan.argv, "--ro-bind", &rustup_s, &rustup_s)
        .expect("rustup read-only bind emitted");
    let registry_src_s = fhs.registry().to_string_lossy().into_owned();
    let registry_bind = triple_index(
        &plan.argv,
        "--ro-bind",
        &registry_src_s,
        "/tmp/cargo-home/registry",
    )
    .expect("cargo registry bind emitted");
    assert!(shield < rustup_bind, "home shield must precede rustup bind");
    assert!(
        shield < registry_bind,
        "home shield must precede registry bind"
    );
    assert_eq!(
        triple_index(&plan.argv, "--setenv", "HOME", "/tmp/spawn-home"),
        Some(
            plan.argv
                .windows(3)
                .position(|w| window_eq(w, &["--setenv", "HOME", "/tmp/spawn-home"]))
                .unwrap()
        )
    );
}

#[test]
fn gate_scenario_stacks_runtime_shields_before_limited_systemd_scope() {
    // Codex R11 F6: this scenario emits CPUQuotaPeriodSec (requires systemd
    // >= 242); the n252 host's real systemd is 241 and must fail the gate, so
    // the test pins an absolute v255 stub launcher to exercise the happy path.
    let (backend, scratch) = r11_v255_backend("gate-scenario");
    // P2-2 (Codex R3): the named cgroup-delegation path is rejected
    // everywhere; the scenario happy path carries mutated memory/CPU/PID
    // limits instead and the planner renders exact systemd properties with
    // no `Delegate=yes`.
    let fhs = SynthFhs::fresh("scenario-shields");
    let mut scenario =
        fhs.gate_scenario_profile(None, None, vec!["sh".into(), "rsi/scenarios/029.sh".into()]);
    scenario.limits = ResourceLimits {
        memory_max_bytes: Some(512 * 1024 * 1024),
        cpu_quota_us: Some((12_340, 100_000)),
        pids_max: Some(256),
        ..ResourceLimits::default()
    };
    let s_plan = backend.plan(&scenario).expect("scenario plan");
    // Codex R11 F7: canonical identity against the pinned v255 stub (the
    // planner canonicalizes the absolute configured word).
    let stub = backend.systemd_run_program.clone();
    assert_eq!(s_plan.program, std::fs::canonicalize(&stub).unwrap_or(stub));
    // P1-6: the long `--property=K=V` form is always used (never `-p=K=V`),
    // with the exact basis-point CPU rendering and byte-exact memory.
    for expected in [
        "--property=MemoryMax=536870912",
        "--property=CPUQuota=12.34%",
        "--property=CPUQuotaPeriodSec=100000us",
        "--property=TasksMax=256",
    ] {
        assert!(
            argv_has(&s_plan.argv, expected),
            "missing {expected} in {:?}",
            s_plan.argv
        );
    }
    assert!(
        !s_plan
            .argv
            .iter()
            .any(|a| a.as_encoded_bytes().starts_with(b"-p=")),
        "short -p= properties must not be emitted: {:?}",
        s_plan.argv
    );
    assert!(
        !s_plan
            .argv
            .iter()
            .any(|a| a.to_string_lossy().contains("Delegate")),
        "named cgroup delegation must not emit any Delegate property: {:?}",
        s_plan.argv
    );
    // P1-7: gate scenarios run detached with TIOCSTI-hardening session flags.
    assert!(argv_has(&s_plan.argv, "--new-session"));
    // Shield order: /tmp, /var/tmp, /run, /var/run, then the host home
    // shield; the workspace bind stacks after the /tmp shield.
    let s_tmp_shield = pair_index(&s_plan.argv, "--tmpfs", "/tmp").expect("/tmp shield");
    let s_var_tmp_shield =
        pair_index(&s_plan.argv, "--tmpfs", "/var/tmp").expect("/var/tmp shield");
    let s_run_shield = pair_index(&s_plan.argv, "--tmpfs", "/run").expect("/run shield");
    let s_var_run_shield =
        pair_index(&s_plan.argv, "--tmpfs", "/var/run").expect("/var/run shield");
    let home_s = fhs.home().to_string_lossy().into_owned();
    let s_shield = pair_index(&s_plan.argv, "--tmpfs", &home_s).expect("home shield");
    assert!(s_tmp_shield < s_var_tmp_shield);
    assert!(s_var_tmp_shield < s_run_shield);
    assert!(s_run_shield < s_var_run_shield);
    assert!(s_var_run_shield < s_shield);
    let work_s = fhs.work().to_string_lossy().into_owned();
    let ws_bind =
        triple_index(&s_plan.argv, "--bind", &work_s, &work_s).expect("workspace rw bind emitted");
    assert!(
        s_tmp_shield < ws_bind,
        "workspace bind stacks after /tmp shield"
    );
    // No notes-only enforcement claims survive the fail-closed contract.
    assert!(s_plan.notes.is_empty());
    assert!(s_plan.pinned_mounts.is_empty());
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn sandbox_blocks_secret_env_writable_root_and_dev_null_mask() {
    let mut bad_env = gate_build_fixture();
    bad_env
        .env
        .vars
        .insert("SPAWN_DATABASE_URL".into(), "postgres://secret".into());
    let backend = BwrapBackend::default();
    assert!(matches!(
        backend.plan(&bad_env),
        Err(SandboxError::SecretEnvLeak { .. })
    ));

    let mut bad_root = gate_build_fixture();
    bad_root.mounts.push(MountSpec::RwBind {
        src: PathBuf::from("/"),
        dst: PathBuf::from("/"),
    });
    let err = backend
        .plan(&bad_root)
        .expect_err("writable root bind must be refused");
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");

    // P2-3: the engine fixture uses the codex engine id (the retired sibling
    // engine branding is absent from this crate's contract).
    let engine = SandboxProfile::engine_view(
        "codex",
        Path::new("/tmp/ws/worker"),
        &[PathBuf::from("/home/owner/.claude")],
        &[(
            PathBuf::from("/dev/null"),
            PathBuf::from("/home/owner/.pgpass"),
        )],
        vec!["codex".into()],
    );
    let err = backend
        .plan(&engine)
        .expect_err("/dev/null mask source must be refused");
    match err {
        SandboxError::InvalidPath { path, reason } => {
            assert!(path.contains("/dev/null"), "path={path} reason={reason}");
            assert!(reason.contains("0444") || reason.contains("regular"));
        }
        other => panic!("expected InvalidPath, got {other:?}"),
    }
}

#[test]
fn microvm_backend_fails_closed_but_builds_correct_firecracker_bundle() {
    let mut profile = SandboxProfile::gate_scenario(
        Path::new("/tmp/gate/candidate"),
        Path::new("/home/owner"),
        &[],
        None,
        None,
        vec!["/bin/sh".into(), "-c".into(), "echo ok".into()],
    )
    .expect("scenario profile");
    profile.isolation.userns = UserNamespacePolicy::Disabled;
    profile.isolation.network = NetworkPolicy::HostLoopbackRelayOnly;
    profile.limits = ResourceLimits {
        memory_max_bytes: Some(512 * 1024 * 1024),
        cpu_quota_us: Some((200_000, 100_000)),
        pids_max: Some(256),
        ..ResourceLimits::default()
    };

    let fc = MicroVmBackend {
        config: MicroVmConfig {
            hypervisor: VmHypervisor::Firecracker,
            launcher: PathBuf::from("/usr/local/bin/firecracker"),
            kernel_image: PathBuf::from("/var/lib/spawn/vmlinux"),
            rootfs_image: PathBuf::from("/var/lib/spawn/rootfs.ext4"),
            snapshot_dir: None,
            rootfs_mode: RootfsMode::ReadOnlyWithCowOverlay,
            vcpus: 2,
            mem_mib: 1024,
            vsock_cid: 10,
            vsock_uds_path: PathBuf::from("/tmp/n252-p2-fc/vsock.sock"),
        },
    };
    assert_eq!(fc.name(), "firecracker");

    // P1-7: planning never returns an executable-but-unmaterialized argv.
    let plan_err = fc
        .plan(&profile)
        .expect_err("Firecracker plan must fail closed");
    assert!(
        matches!(plan_err, SandboxError::UnsupportedOnHost(_)),
        "{plan_err:?}"
    );

    // The config bundle itself is correct and tested.
    let bundle: spawn_sandbox::FirecrackerConfigBundle = fc
        .build_firecracker_config(&profile)
        .expect("firecracker config bundle");
    assert_eq!(
        bundle.config_path,
        PathBuf::from("/tmp/spawn-gate-scenario.vm.json")
    );
    assert_eq!(bundle.guest_command, vec!["/bin/sh", "-c", "echo ok"]);
    assert_eq!(bundle.config["machine-config"]["vcpu_count"], 2);
    assert!(
        bundle.config["boot-source"]["boot_args"]
            .as_str()
            .unwrap()
            .contains("spawn.net=vsock-relay")
    );
    // Corrected vsock block carries the host UDS path.
    assert_eq!(bundle.config["vsock"]["vsock_id"], "1");
    assert_eq!(bundle.config["vsock"]["guest_cid"], 10);
    assert_eq!(
        bundle.config["vsock"]["uds_path"],
        "/tmp/n252-p2-fc/vsock.sock"
    );
    // The bogus top-level command key is gone; the command rides the bundle.
    assert!(
        bundle.config.get("command").is_none(),
        "Firecracker config must not carry a top-level command: {}",
        bundle.config
    );

    let vz = MicroVmBackend {
        config: MicroVmConfig {
            hypervisor: VmHypervisor::AppleVirtualization,
            launcher: PathBuf::from("/usr/local/bin/spawn-vz"),
            snapshot_dir: Some(PathBuf::from("/var/lib/spawn/snap")),
            rootfs_mode: RootfsMode::SnapshotRestore,
            ..fc.config.clone()
        },
    };
    assert_eq!(vz.name(), "apple-vz");
    let vz_err = vz
        .plan(&profile)
        .expect_err("Apple VZ plan must fail closed");
    assert!(
        matches!(vz_err, SandboxError::UnsupportedOnHost(_)),
        "{vz_err:?}"
    );

    // Invalid hypervisor config still surfaces as a validation error.
    let bad = MicroVmBackend {
        config: MicroVmConfig {
            vcpus: 0,
            ..fc.config.clone()
        },
    };
    assert!(matches!(
        bad.build_firecracker_config(&profile),
        Err(SandboxError::InvalidLimits(_))
    ));
}

#[test]
fn probe_profile_carries_no_chdir_and_unset_vars_compile() {
    let mut probe = SandboxProfile::probe_profile(Path::new("/tmp/view-priv"));
    probe.env.unset_vars.push("CODEX_HOME".to_string());
    let plan = BwrapBackend::default().plan(&probe).expect("probe plan");
    assert_eq!(plan.program, Path::new("bwrap"));
    assert!(
        plan.argv
            .windows(2)
            .any(|w| window_eq(w, &["--unsetenv", "CODEX_HOME"]))
    );
    assert_eq!(
        triple_index(&plan.argv, "--bind", "/tmp/view-priv", "/tmp/view-priv"),
        Some(
            plan.argv
                .windows(3)
                .position(|w| window_eq(w, &["--bind", "/tmp/view-priv", "/tmp/view-priv"]))
                .unwrap()
        )
    );
    // P2-2: the probe profile has no workdir, so no `--chdir` is emitted.
    assert!(
        !argv_has(&plan.argv, "--chdir"),
        "probe argv must not contain --chdir: {:?}",
        plan.argv
    );
    assert_eq!(
        plan.argv.last().map(OsString::as_os_str),
        Some(OsStr::new("/bin/true"))
    );
    assert_eq!(plan.workdir, None);
}

#[test]
fn emit_mount_args_serializes_mirror_mount_variants() {
    let mounts = vec![
        MountSpec::Dir {
            dst: PathBuf::from("/data"),
        },
        MountSpec::Tmpfs {
            dst: PathBuf::from("/"),
            size_bytes: None,
        },
        MountSpec::RoBindTry {
            src: PathBuf::from("/usr"),
            dst: PathBuf::from("/usr"),
        },
        MountSpec::Symlink {
            target: PathBuf::from("usr/bin"),
            link: PathBuf::from("/bin"),
        },
        MountSpec::RemountRo {
            dst: PathBuf::from("/"),
        },
    ];
    let mut args = Vec::new();
    spawn_sandbox::emit_mount_args(&mounts, &mut args).expect("emit mirror mounts");
    assert_eq!(
        args,
        vec![
            "--dir",
            "/data",
            "--tmpfs",
            "/",
            "--ro-bind-try",
            "/usr",
            "/usr",
            "--symlink",
            "usr/bin",
            "/bin",
            "--remount-ro",
            "/",
        ]
    );
}

// ---------------------------------------------------------------------------
// P1-1: controls the bwrap planner cannot enforce must fail closed, one test
// per requested flag dimension.
// ---------------------------------------------------------------------------

fn plan_probe_with(
    mutate: impl FnOnce(&mut SandboxProfile),
) -> Result<spawn_sandbox::ExecutionPlan, SandboxError> {
    let mut profile = SandboxProfile::probe_profile(Path::new("/tmp/n252-p2-iso-probe"));
    mutate(&mut profile);
    BwrapBackend::default().plan(&profile)
}

// Each row pins one planner-unsupported flag dimension to the same
// fail-closed `UnsupportedOnHost` error; the mutation closure is the row's
// distinct data and is invoked by the shared generated body.
macro_rules! p1_1_unsupported_case {
    ($($name:ident => $mutate:expr, $why:literal;)+) => {
        $(
            #[test]
            fn $name() {
                let err = plan_probe_with($mutate).expect_err($why);
                assert_unsupported_on_host(&err);
            }
        )+
    };
}

p1_1_unsupported_case! {
    p1_1_rejects_landlock_enabled =>
        |p: &mut SandboxProfile| p.isolation.landlock.enabled = true,
        "landlock must be unsupported by the bwrap planner";
    p1_1_rejects_host_socket_masking =>
        |p: &mut SandboxProfile| p.isolation.socket_mask.mask_host_sockets = true,
        "socket masking must be unsupported as a notes-only flag";
    p1_1_rejects_undumpable =>
        |p: &mut SandboxProfile| p.isolation.undumpable = true,
        "undumpable must be unsupported by the bwrap planner";
    p1_1_rejects_host_loopback_relay_network_mode =>
        |p: &mut SandboxProfile| p.isolation.network = NetworkPolicy::HostLoopbackRelayOnly,
        "HostLoopbackRelayOnly must be unsupported by the bwrap planner";
}

#[test]
fn p1_1_rejects_any_non_disabled_seccomp_profile() {
    for profile in [
        spawn_sandbox::SeccompProfile::DefaultBuild,
        spawn_sandbox::SeccompProfile::StrictScenario,
    ] {
        let err = plan_probe_with(|p| p.isolation.seccomp = profile)
            .expect_err("non-disabled seccomp must be unsupported");
        assert!(matches!(err, SandboxError::UnsupportedOnHost(_)), "{err:?}");
    }
    // Disabled seccomp is the compatible default and plans successfully.
    assert!(
        plan_probe_with(|p| p.isolation.seccomp = spawn_sandbox::SeccompProfile::Disabled).is_ok()
    );
}

// ---------------------------------------------------------------------------
// P1-2: host home shield + explicit approved toolchain paths.
// ---------------------------------------------------------------------------

#[test]
fn p1_2_home_tmpfs_shield_precedes_approved_toolchain_binds() {
    let root = std::env::temp_dir().join(format!(
        "n252-p2-home-test-{}-{}",
        std::process::id(),
        std::sync::atomic::AtomicU64::new(0).fetch_add(1, Ordering::Relaxed)
    ));
    let host_home = root.join("home");
    let tree = root.join("candidate");
    let approved_extra = host_home.join("toolchain-bin");
    let rustup = host_home.join(".rustup");
    let registry = host_home.join(".cargo").join("registry");
    for dir in [&host_home, &tree, &approved_extra, &rustup, &registry] {
        std::fs::create_dir_all(dir).expect("create fixture dir");
    }
    // Host-independent FHS roots (the test's own home/toolchain tree above
    // stays the coordinate under assertion).
    let fhs = SynthFhs::fresh("p1-2-home-fhs");

    let profile = SandboxProfile::gate_build_with_fhs(
        &fhs.roots(),
        &tree,
        &host_home,
        std::slice::from_ref(&approved_extra),
        &registry,
        &rustup,
        vec!["cargo".into(), "test".into()],
    )
    .expect("gate build with home shield");
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("plan with shield + approved binds");

    let home_word = host_home.to_string_lossy().into_owned();
    let shield =
        pair_index(&plan.argv, "--tmpfs", &home_word).expect("tmpfs shield over host home");
    let extra_bind = triple_index(
        &plan.argv,
        "--ro-bind",
        &approved_extra.to_string_lossy(),
        &approved_extra.to_string_lossy(),
    )
    .expect("approved extra toolchain bind");
    let rustup_bind = triple_index(
        &plan.argv,
        "--ro-bind",
        &rustup.to_string_lossy(),
        &rustup.to_string_lossy(),
    )
    .expect("approved rustup bind");
    assert!(shield < extra_bind);
    assert!(shield < rustup_bind);
    assert_eq!(
        triple_index(&plan.argv, "--setenv", "HOME", "/tmp/spawn-home"),
        Some(
            plan.argv
                .windows(3)
                .position(|w| window_eq(w, &["--setenv", "HOME", "/tmp/spawn-home"]))
                .unwrap()
        )
    );

    // Scenario constructor applies the same shield contract.
    let scenario = SandboxProfile::gate_scenario_with_fhs(
        &fhs.roots(),
        &tree,
        &host_home,
        std::slice::from_ref(&approved_extra),
        None,
        None,
        vec!["sh".into()],
    )
    .expect("scenario with home shield");
    let s_plan = BwrapBackend::default()
        .plan(&scenario)
        .expect("scenario plan");
    assert!(pair_index(&s_plan.argv, "--tmpfs", &home_word).is_some());
    assert!(
        triple_index(
            &s_plan.argv,
            "--ro-bind",
            &approved_extra.to_string_lossy(),
            &approved_extra.to_string_lossy()
        )
        .is_some()
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn p1_2_rejects_invalid_host_home_and_secret_approved_paths() {
    let tree = Path::new("/tmp/gate/candidate");
    let cmd = vec!["cargo".into()];

    // host_home == `/` is forbidden (shielding root hides the whole host).
    let err = SandboxProfile::gate_build(
        tree,
        Path::new("/"),
        &[],
        Path::new("/home/u/.cargo/registry"),
        Path::new("/home/u/.rustup"),
        cmd.clone(),
    )
    .expect_err("root host home must be rejected");
    assert!(matches!(err, SandboxError::InvalidPath { .. }));

    // Relative host home.
    let err =
        SandboxProfile::gate_scenario(tree, Path::new("home/u"), &[], None, None, cmd.clone())
            .expect_err("relative host home must be rejected");
    assert!(matches!(err, SandboxError::InvalidPath { .. }));

    // `..` in an approved path.
    let err = SandboxProfile::gate_build(
        tree,
        Path::new("/home/u"),
        &[PathBuf::from("/home/u/../etc/toolchain")],
        Path::new("/home/u/.cargo/registry"),
        Path::new("/home/u/.rustup"),
        cmd.clone(),
    )
    .expect_err("parent-dir approved path must be rejected");
    assert!(matches!(err, SandboxError::InvalidPath { .. }));

    // Known secret store components are never approvable.
    for secret in [
        PathBuf::from("/home/u/.ssh"),
        PathBuf::from("/home/u/.aws"),
        PathBuf::from("/home/u/.kube"),
        PathBuf::from("/home/u/.claude"),
        PathBuf::from("/home/u/.codex"),
        PathBuf::from("/home/u/.gnupg"),
    ] {
        let err = validate_approved_toolchain_path(&secret, Path::new("/home/u"))
            .expect_err("secret store must not be approved");
        assert!(
            matches!(err, SandboxError::InvalidPath { .. }),
            "{secret:?}"
        );
    }
    // `.config/gh` is not itself denylisted, but a credential file name is.
    let cred = PathBuf::from("/home/u/toolchain/credentials");
    assert!(validate_approved_toolchain_path(&cred, Path::new("/home/u")).is_err());

    // Approving the shield root itself is rejected.
    assert!(validate_approved_toolchain_path(Path::new("/home/u"), Path::new("/home/u")).is_err());

    // Direct normalizer contract.
    assert_eq!(
        normalize_abs_path(Path::new("//")).unwrap(),
        PathBuf::from("/")
    );
    assert_eq!(
        normalize_abs_path(Path::new("/home/u/./.rustup")).unwrap(),
        PathBuf::from("/home/u/.rustup")
    );
    assert_eq!(
        normalize_abs_path(Path::new("/home/u//.rustup/")).unwrap(),
        PathBuf::from("/home/u/.rustup")
    );
    assert!(normalize_abs_path(Path::new("/home/u/../etc")).is_err());
    assert!(normalize_abs_path(Path::new("relative/path")).is_err());
    assert!(normalize_abs_path(Path::new("")).is_err());
    assert!(validate_host_home(Path::new("/")).is_err());
    assert_eq!(
        validate_host_home(Path::new("/home/u/./")).unwrap(),
        PathBuf::from("/home/u")
    );
}

// ---------------------------------------------------------------------------
// P1-3: lexical normalization on mount destinations + strict MaskFile checks.
// ---------------------------------------------------------------------------

#[test]
fn p1_3_normalizes_mount_destinations_and_refuses_writable_root_spellings() {
    let mut args = Vec::new();
    spawn_sandbox::emit_mount_args(
        &[MountSpec::RwBind {
            src: PathBuf::from("/tmp/ws"),
            dst: PathBuf::from("//"),
        }],
        &mut args,
    )
    .expect_err("RwBind dst `//` normalizes to `/` and must be refused");

    for dst in ["/.", "/./", "/./."] {
        let mut args = Vec::new();
        let err = spawn_sandbox::emit_mount_args(
            &[MountSpec::RwBind {
                src: PathBuf::from("/tmp/ws"),
                dst: PathBuf::from(dst),
            }],
            &mut args,
        )
        .expect_err("writable root spelling must be refused");
        assert!(matches!(err, SandboxError::InvalidPath { .. }), "{dst}");
    }

    // Read-only root bind with a redundant spelling normalizes to `/` and is
    // allowed (the root mirror baseline).
    let mut args = Vec::new();
    spawn_sandbox::emit_mount_args(
        &[MountSpec::RoBind {
            src: PathBuf::from("/"),
            dst: PathBuf::from("//"),
        }],
        &mut args,
    )
    .expect("read-only root bind is allowed");
    assert_eq!(args, vec!["--ro-bind", "/", "/"]);
}

#[test]
fn p1_3_mask_file_accepts_real_0444_empty_regular_file() {
    let mask = TempMaskFile::new();
    let normalized = spawn_sandbox::bwrap::validate_empty_mask_file(mask.path())
        .expect("real 0444 empty file passes strict MaskFile validation");
    assert_eq!(normalized, mask.path().to_path_buf());

    let engine = SandboxProfile::engine_view(
        "codex",
        Path::new("/tmp/ws/worker"),
        &[],
        &[(
            mask.path().to_path_buf(),
            PathBuf::from("/home/owner/.secret"),
        )],
        vec!["codex".into()],
    );
    let plan = BwrapBackend::default()
        .plan(&engine)
        .expect("engine plan with real mask file");
    let mask_word = mask.path().to_string_lossy().into_owned();
    assert_eq!(
        triple_index(&plan.argv, "--ro-bind", &mask_word, "/home/owner/.secret"),
        Some(
            plan.argv
                .windows(3)
                .position(|w| { window_eq(w, &["--ro-bind", &mask_word, "/home/owner/.secret"]) })
                .unwrap()
        )
    );
}

#[test]
fn p1_3_mask_file_rejects_dev_null_symlink_dir_nonempty_and_writable() {
    // /dev/null is a character device and explicitly named.
    assert!(matches!(
        spawn_sandbox::bwrap::validate_empty_mask_file(Path::new("/dev/null")),
        Err(SandboxError::InvalidPath { .. })
    ));

    // Missing file.
    assert!(matches!(
        spawn_sandbox::bwrap::validate_empty_mask_file(Path::new("/tmp/n252-p2-no-such-mask-file")),
        Err(SandboxError::InvalidPath { .. })
    ));

    let scratch = std::env::temp_dir().join(format!(
        "n252-p2-mask-neg-{}-{}",
        std::process::id(),
        std::sync::atomic::AtomicU64::new(0).fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&scratch).unwrap();

    // Directory.
    let dir = scratch.join("a-dir");
    std::fs::create_dir_all(&dir).unwrap();
    assert!(matches!(
        spawn_sandbox::bwrap::validate_empty_mask_file(&dir),
        Err(SandboxError::InvalidPath { .. })
    ));

    // Non-empty regular file (default 0644 but has bytes).
    let nonempty = scratch.join("nonempty");
    std::fs::write(&nonempty, b"not empty").unwrap();
    assert!(matches!(
        spawn_sandbox::bwrap::validate_empty_mask_file(&nonempty),
        Err(SandboxError::InvalidPath { .. })
    ));

    // Empty but writable (0644).
    let writable = scratch.join("writable-empty");
    std::fs::File::create(&writable).unwrap();
    std::fs::set_permissions(&writable, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(matches!(
        spawn_sandbox::bwrap::validate_empty_mask_file(&writable),
        Err(SandboxError::InvalidPath { .. })
    ));

    // Symlink to a sound 0444 empty file: symlink_metadata must reject it.
    let sound = TempMaskFile::new();
    let link = scratch.join("mask-link");
    std::os::unix::fs::symlink(sound.path(), &link).unwrap();
    assert!(matches!(
        spawn_sandbox::bwrap::validate_empty_mask_file(&link),
        Err(SandboxError::InvalidPath { .. })
    ));

    // FIFO (non-regular file type).
    let fifo = scratch.join("mask-fifo");
    let mkfifo = std::process::Command::new("mkfifo").arg(&fifo).status();
    if let Ok(status) = mkfifo
        && status.success()
    {
        assert!(matches!(
            spawn_sandbox::bwrap::validate_empty_mask_file(&fifo),
            Err(SandboxError::InvalidPath { .. })
        ));
    }

    let _ = std::fs::remove_dir_all(&scratch);
}

// ---------------------------------------------------------------------------
// P1-4: mandatory secret rules are un-bypassable; generic TOKEN is tiered.
// ---------------------------------------------------------------------------

#[test]
fn p1_4_mandatory_secret_keys_cannot_be_allowlisted() {
    let mandatory = [
        "DATABASE_URL",
        "SPAWN_DATABASE_URL",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "SPAWN_RELAY_API_KEY",
        "MY_APP_SECRET",
        "SPAWN_VIEWER_SECRET",
        "DB_PASSWORD",
        "PGPASSWORD",
        // R2 P1-4: the three named un-bypassable credential shapes.
        "AWS_SECRET_ACCESS_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "SPAWN_SERVE_TOKEN",
        // R3 P1-6: the six named CI/registry provider tokens and the
        // `*_SESSION_TOKEN` family representative.
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GH_ENTERPRISE_TOKEN",
        "GITLAB_TOKEN",
        "NPM_TOKEN",
        "CARGO_REGISTRY_TOKEN",
        "AWS_SESSION_TOKEN",
        "MY_APP_ACCESS_TOKEN",
        "MY_APP_REFRESH_TOKEN",
        "MY_APP_BEARER_TOKEN",
        "MY_APP_API_TOKEN",
        "MY_APP_PRIVATE_KEY",
        // R4 P1-5: the catch-all `*TOKEN*` tier pins these named provider
        // tokens as mandatory and un-bypassable even without a dedicated arm.
        "HF_TOKEN",
        "SLACK_BOT_TOKEN",
        "SLACK_APP_TOKEN",
    ];
    for key in mandatory {
        assert!(is_mandatory_secret_env(key), "{key} must be mandatory");
        let mut profile = gate_build_fixture();
        profile
            .env
            .vars
            .insert(key.to_string(), "super-secret-value".into());
        // Even an explicit safe-key entry cannot override the mandatory tier.
        profile.env.explicit_safe_keys.insert(key.to_string());
        assert_secret_env_leak(&profile, key);
    }

    // The mandatory classifier itself pins the exact R2 examples, including
    // the `*_SECRET_*` infix shape and the exact serve-token name.
    assert!(is_mandatory_secret_env("AWS_SECRET_ACCESS_KEY"));
    assert!(is_mandatory_secret_env("AWS_SECRET_SESSION_TOKEN"));
    assert!(is_mandatory_secret_env("ANTHROPIC_AUTH_TOKEN"));
    assert!(is_mandatory_secret_env("OPENAI_AUTH_TOKEN"));
    assert!(is_mandatory_secret_env("SPAWN_SERVE_TOKEN"));
    // A neutral trace label with the TOKEN substring is NOT mandatory.
    assert!(!is_mandatory_secret_env("BUILD_TRACE_TOKEN"));
    // R4 P1-5: exactly the three neutral trace-label keys are allowlistable
    // through the generic tier; every other `*TOKEN*` name (including the
    // R4-pinned HF/Slack provider tokens) is mandatory-denied.
    assert_eq!(
        spawn_sandbox::ALLOWLISTABLE_NEUTRAL_TOKEN_KEYS,
        ["BUILD_TRACE_TOKEN", "CI_TRACE_TOKEN", "SPAN_TRACE_TOKEN"]
    );
    for neutral in spawn_sandbox::ALLOWLISTABLE_NEUTRAL_TOKEN_KEYS {
        assert!(
            is_generic_token_env(neutral),
            "{neutral} is a generic token key"
        );
        assert!(
            !is_mandatory_secret_env(neutral),
            "{neutral} is neutral, not mandatory"
        );
    }
    for pinned in ["HF_TOKEN", "SLACK_BOT_TOKEN", "SLACK_APP_TOKEN", "hf_token"] {
        assert!(
            is_mandatory_secret_env(pinned),
            "{pinned} must be mandatory"
        );
    }
    // R3 P1-6: the six named provider/registry tokens and the session-token
    // family are mandatory classifiers (case-insensitive).
    for key in [
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GH_ENTERPRISE_TOKEN",
        "GITLAB_TOKEN",
        "NPM_TOKEN",
        "CARGO_REGISTRY_TOKEN",
        "AWS_SESSION_TOKEN",
        "github_token",
        "HF_TOKEN",
        "SLACK_BOT_TOKEN",
    ] {
        assert!(is_mandatory_secret_env(key), "{key} must be mandatory");
    }
}

#[test]
fn p1_4_generic_token_is_denied_by_default_but_allowlistable() {
    // R3 P1-6: every real provider/CI/registry credential name is now in the
    // mandatory tier and therefore NOT a generic-allowlist candidate.
    assert!(is_generic_token_env("GITHUB_TOKEN"));
    assert!(is_mandatory_secret_env("GITHUB_TOKEN"));
    assert!(is_mandatory_secret_env("SPAWN_SERVE_TOKEN"));

    // The named credential keys are blocked even when inserted into BOTH
    // `vars` and `explicit_safe_keys` (the mandatory tier runs first and is
    // un-bypassable at plan level).
    for key in [
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GH_ENTERPRISE_TOKEN",
        "GITLAB_TOKEN",
        "NPM_TOKEN",
        "CARGO_REGISTRY_TOKEN",
        "AWS_SESSION_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "SPAWN_SERVE_TOKEN",
    ] {
        let mut smuggled = gate_build_fixture();
        smuggled
            .env
            .vars
            .insert(key.to_string(), "credential-value".into());
        smuggled.env.explicit_safe_keys.insert(key.to_string());
        assert_secret_env_leak(&smuggled, key);
    }

    // A neutral build-label token (`BUILD_TRACE_TOKEN`) is generic
    // (`*TOKEN*`) but NOT mandatory: default-deny, then an explicit safe-key
    // entry permits it and the value reaches the argv `--setenv` stream. It
    // is the ONLY allowlistable token fixture in the contract.
    assert!(is_generic_token_env("BUILD_TRACE_TOKEN"));
    assert!(!is_mandatory_secret_env("BUILD_TRACE_TOKEN"));
    let mut trace = gate_build_fixture();
    trace
        .env
        .vars
        .insert("BUILD_TRACE_TOKEN".into(), "build-trace-20261202".into());
    assert!(
        BwrapBackend::default().plan(&trace).is_err(),
        "generic BUILD_TRACE_TOKEN must be denied without an explicit safe key"
    );
    trace
        .env
        .explicit_safe_keys
        .insert("BUILD_TRACE_TOKEN".into());
    let trace_plan = BwrapBackend::default()
        .plan(&trace)
        .expect("allow-listed neutral BUILD_TRACE_TOKEN is permitted");
    assert!(argv_has(&trace_plan.argv, "BUILD_TRACE_TOKEN"));
    assert!(argv_has(&trace_plan.argv, "build-trace-20261202"));
}

// ---------------------------------------------------------------------------
// P2-1 / P1-6: exact CPU percent, full systemd properties, slice, and the
// systemd_scope=false fail-closed gate.
// ---------------------------------------------------------------------------

fn limits_profile() -> SandboxProfile {
    let mut profile = gate_build_fixture();
    profile.limits = ResourceLimits {
        memory_max_bytes: Some(2_000_000_000),
        // 5_000/100_000 = exactly 5.00% at 0.01% basis-point precision.
        cpu_quota_us: Some((5_000, 100_000)),
        pids_max: Some(128),
        // R2 P2-1: nofile_limit is intentionally absent here; BwrapBackend
        // fails closed UnsupportedOnHost whenever it is set (see
        // `p2_1_nofile_limit_fails_closed_even_with_systemd_scope`).
        nofile_limit: None,
        wall_timeout_secs: Some(300),
        delegate_cgroup_subtree: None,
        cgroup_slice: Some("spawn-gate.slice".to_string()),
    };
    profile
}

#[test]
fn p2_1_systemd_wrap_emits_exact_cpu_and_all_properties_and_slice() {
    // Codex R11 F6: limits_profile carries both CPUQuotaPeriodSec (>=242) and
    // RuntimeMaxSec (>=244); pin a v255 stub so the gates pass on the n252
    // host whose real systemd is 241.
    let (backend, scratch) = r11_v255_backend("p2-1-all-props");
    let profile = limits_profile();
    let plan = backend
        .plan(&profile)
        .expect("limited profile plans through systemd scope");
    // Codex R11 F7: canonical identity against the pinned v255 stub.
    let stub = backend.systemd_run_program.clone();
    assert_eq!(plan.program, std::fs::canonicalize(&stub).unwrap_or(stub));
    for expected in [
        "--slice=spawn-gate.slice",
        "--property=MemoryMax=2000000000",
        "--property=CPUQuota=5.00%",
        "--property=CPUQuotaPeriodSec=100000us",
        "--property=TasksMax=128",
        "--property=RuntimeMaxSec=300",
    ] {
        assert!(
            argv_has(&plan.argv, expected),
            "missing {expected} in {:?}",
            plan.argv
        );
    }
    assert!(
        !plan
            .argv
            .iter()
            .any(|a| a.as_encoded_bytes().starts_with(b"-p="))
    );
    // R2 P2-1: LimitNOFILE is never emitted for a scope (systemd-run rejects
    // the service-only property); the nofile field itself is rejected by the
    // backend before planning.
    assert!(
        !plan
            .argv
            .iter()
            .any(|a| a.to_string_lossy().contains("LimitNOFILE")),
        "LimitNOFILE must not appear in the scope argv: {:?}",
        plan.argv
    );
    let cgroup = plan.cgroup.expect("cgroup plan");
    assert_eq!(cgroup.slice.as_deref(), Some("spawn-gate.slice"));
    // v255 also earns the expand-environment flag.
    assert!(
        argv_has(&plan.argv, "--expand-environment=no"),
        "systemd 255 stub must emit --expand-environment=no: {:?}",
        plan.argv
    );
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn p2_1_nofile_limit_fails_closed_even_with_systemd_scope() {
    // The default backend has systemd_scope = true, but LimitNOFILE is a
    // .service property that `systemd-run --scope` rejects; the planner must
    // return UnsupportedOnHost rather than dropping or emitting it.
    let mut profile = gate_build_fixture();
    profile.limits.nofile_limit = Some(65_536);
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("nofile_limit must fail closed on the bwrap backend");
    assert_unsupported_on_host(&err);

    // The direct (no-systemd) backend reports the same contract error.
    let direct = direct_bwrap_backend();
    let err = direct
        .plan(&profile)
        .expect_err("nofile_limit must fail closed on direct bwrap too");
    assert_unsupported_on_host(&err);
}

#[test]
fn p2_2_cpu_quota_renders_exact_basis_point_percentages() {
    // Codex R11 F6: CPUQuotaPeriodSec is a gated property (>= 242); use the
    // pinned v255 stub backend so the rendering assertions are host-independent.
    let (backend, scratch) = r11_v255_backend("cpu-basis");
    // The tightest valid sub-percent ratio in the enforced range:
    // quota=1_000us (1 ms) over period=1_000_000us (1 s) = 0.10%.
    let mut profile = gate_build_fixture();
    profile.limits.cpu_quota_us = Some((1_000, 1_000_000));
    let plan = backend.plan(&profile).expect("exact 0.10% cpu profile");
    assert!(
        argv_has(&plan.argv, "--property=CPUQuota=0.10%"),
        "exact two-decimal 0.10% expected: {:?}",
        plan.argv
    );
    assert!(argv_has(
        &plan.argv,
        "--property=CPUQuotaPeriodSec=1000000us"
    ));
    assert!(!argv_has(&plan.argv, "--property=CPUQuota=0.1%"));
    assert!(!argv_has(&plan.argv, "--property=CPUQuota=1%"));

    // A 12.34% ratio renders with exactly two decimals.
    let mut profile = gate_build_fixture();
    profile.limits.cpu_quota_us = Some((12_340, 100_000));
    let plan = backend.plan(&profile).expect("12.34% cpu profile");
    assert!(argv_has(&plan.argv, "--property=CPUQuota=12.34%"));
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn p2_2_cpu_bandwidth_rejects_inexact_and_out_of_range_ratios_at_plan() {
    let cases: &[(u64, u64)] = &[
        // Fractional basis points: 12_345/100_000 = 12.345%.
        (12_345, 100_000),
        // Quota below the 1 ms floor.
        (250, 100_000),
        // Period below the 1 ms floor.
        (1_000, 500),
        // Period above the 1 s ceiling.
        (1_000, 2_000_000),
        // The old loose-test values are now invalid.
        (500, 100_000),
        (1, 1_000),
    ];
    for (quota, period) in cases {
        let mut profile = gate_build_fixture();
        profile.limits.cpu_quota_us = Some((*quota, *period));
        let err = BwrapBackend::default()
            .plan(&profile)
            .expect_err(&format!("cpu ({quota},{period}) must be rejected"));
        assert!(
            matches!(err, SandboxError::InvalidLimits(_)),
            "cpu ({quota},{period}) expected InvalidLimits, got {err:?}"
        );
    }

    // Boundary values are accepted and render exact percentages. The valid
    // ratios compile CPUQuotaPeriodSec, so the R11 version gate needs the
    // pinned v255 stub (the invalid cases above fail InvalidLimits before
    // the systemd wrap and stay on the default backend).
    let (backend, scratch) = r11_v255_backend("cpu-boundary");
    for (quota, period, expected) in [
        (1_000, 1_000, "100.00%"),
        (1_000_000, 1_000_000, "100.00%"),
        (100_000, 100_000, "100.00%"),
        (50_000, 100_000, "50.00%"),
    ] {
        let mut profile = gate_build_fixture();
        profile.limits.cpu_quota_us = Some((quota, period));
        let plan = backend
            .plan(&profile)
            .unwrap_or_else(|error| panic!("boundary cpu ({quota},{period}) must plan: {error}"));
        assert!(
            argv_has(&plan.argv, &format!("--property=CPUQuota={expected}")),
            "expected CPUQuota={expected} for ({quota},{period}): {:?}",
            plan.argv
        );
    }
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn p2_1_direct_bwrap_with_any_limit_fails_closed() {
    let profile = limits_profile();
    let direct = direct_bwrap_backend();
    let err = direct
        .plan(&profile)
        .expect_err("limits without systemd scope must be rejected");
    assert_unsupported_on_host(&err);

    // A slice alone is a limit field too.
    let mut slice_only = gate_build_fixture();
    slice_only.limits.cgroup_slice = Some("spawn-gate.slice".into());
    assert!(direct.plan(&slice_only).is_err());

    // The same direct backend with no limits plans plain bwrap successfully.
    let probe = SandboxProfile::probe_profile(Path::new("/tmp/n252-p2-direct"));
    let planned = direct.plan(&probe).expect("direct bwrap without limits");
    assert_eq!(planned.program, Path::new("bwrap"));
    assert!(planned.cgroup.is_none());

    // has_any_limit covers every field (one minimal Some value per field).
    assert!(!ResourceLimits::default().has_any_limit());
    let any_limited = [
        ResourceLimits {
            memory_max_bytes: Some(1),
            ..Default::default()
        },
        ResourceLimits {
            cpu_quota_us: Some((1, 1)),
            ..Default::default()
        },
        ResourceLimits {
            pids_max: Some(1),
            ..Default::default()
        },
        ResourceLimits {
            nofile_limit: Some(1),
            ..Default::default()
        },
        ResourceLimits {
            wall_timeout_secs: Some(1),
            ..Default::default()
        },
        ResourceLimits {
            delegate_cgroup_subtree: Some("s".into()),
            ..Default::default()
        },
        ResourceLimits {
            cgroup_slice: Some("s.slice".into()),
            ..Default::default()
        },
    ];
    for limits in &any_limited {
        assert!(
            limits.has_any_limit(),
            "every single-field limit must count"
        );
    }
}

#[test]
fn p2_1_invalid_slice_name_is_rejected() {
    let mut profile = gate_build_fixture();
    profile.limits.cgroup_slice = Some("user/foo.slice".into());
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("slice with path separator must be invalid");
    assert_invalid_limits(&err);
}

// ---------------------------------------------------------------------------
// R2 P1-1: home-shield path validation — ancestor paths, expanded credential
// denylist, real symlink aliases, and immediate-entry directory scans.
// ---------------------------------------------------------------------------

#[test]
fn r2_p1_1_rejects_ancestor_and_home_paths_for_both_mapped_validators() {
    let synthetic_home = Path::new("/home/owner");
    for forbidden in ["/", "/home", "/home/owner"] {
        let path = Path::new(forbidden);
        assert!(
            validate_workspace_path(path, synthetic_home).is_err(),
            "workspace {forbidden} must be rejected"
        );
        assert!(
            validate_approved_toolchain_path(path, synthetic_home).is_err(),
            "approved path {forbidden} must be rejected"
        );
    }

    // Real filesystem fixture: the scratch root is an ancestor of the real home.
    let root = r2_scratch("ancestor");
    let home = root.join("real-home");
    std::fs::create_dir_all(&home).unwrap();
    assert!(validate_workspace_path(&root, &home).is_err());
    assert!(validate_approved_toolchain_path(&root, &home).is_err());
    // The home itself is never a valid mapped root.
    assert!(validate_workspace_path(&home, &home).is_err());
    assert!(validate_approved_toolchain_path(&home, &home).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r2_p1_1_expanded_credential_denylist_is_rejected_lexically() {
    let home = Path::new("/home/owner");
    let denied = [
        "/home/owner/.claude.json",
        "/home/owner/.git-credentials",
        "/home/owner/.pgpass",
        "/home/owner/.netrc",
        "/home/owner/.aws",
        "/home/owner/.aws/credentials",
        "/home/owner/.ssh",
        "/home/owner/.ssh/id_rsa",
        "/home/owner/.gnupg",
        "/home/owner/.kube",
        "/home/owner/.kube/config",
        "/home/owner/.docker",
        "/home/owner/.docker/config.json",
        "/home/owner/.npmrc",
        "/home/owner/.pypirc",
        "/home/owner/.cargo/credentials",
        "/home/owner/.cargo/credentials.toml",
        "/work/spawn.env",
        "/work/.env",
    ];
    for path in denied {
        let p = Path::new(path);
        assert!(
            validate_workspace_path(p, home).is_err(),
            "workspace credential path {path} must be rejected"
        );
        assert!(
            validate_approved_toolchain_path(p, home).is_err(),
            "approved credential path {path} must be rejected"
        );
    }

    // The established non-secret toolchain approvals keep working for BOTH
    // validators, including a synthetic missing home.
    let allowed = [
        "/opt/toolchains/rust",
        "/tmp/gate/candidate",
        "/work/repo",
        "/home/owner/.rustup",
    ];
    for path in allowed {
        let p = Path::new(path);
        assert!(
            validate_workspace_path(p, home).is_ok(),
            "benign workspace path {path} must be accepted"
        );
        assert!(
            validate_approved_toolchain_path(p, home).is_ok(),
            "benign approved path {path} must be accepted"
        );
    }

    // Codex R6 P1-5: the `.cargo/registry` carve-out is read-only-toolchain
    // only. It still validates as an approved toolchain path (the gate binds
    // the cargo registry RoBind), but the writable workspace validator must
    // reject every `.cargo` tree instead of granting the exception.
    let allowed_readonly_cargo = [
        "/home/owner/.cargo/registry",
        "/home/owner/.cargo/registry/index",
    ];
    for path in allowed_readonly_cargo {
        let p = Path::new(path);
        validate_approved_toolchain_path(p, home).unwrap_or_else(|error| {
            panic!("read-only cargo path {path} must be accepted: {error}")
        });
        let err = validate_workspace_path(p, home)
            .expect_err("a writable workspace under .cargo/registry must fail closed (R6 P1-5)");
        assert!(
            err.to_string().contains(".cargo"),
            "strict workspace rejection must name .cargo for {path}: {err}"
        );
    }
}

#[test]
fn audit37_extended_credential_denylist_blocks_modern_cli_stores() {
    let home = Path::new("/home/owner");
    let denied = [
        "/home/owner/.config/gh",
        "/home/owner/.config/gh/hosts.yml",
        "/work/.config/gh/hosts.yml",
        "/home/owner/.config/gcloud",
        "/home/owner/.config/gcloud/credentials.db",
        "/home/owner/.config/gcloud/application_default_credentials.json",
        "/home/owner/.azure",
        "/home/owner/.azure/config",
        "/work/.azure/msal_token_cache.json",
        "/home/owner/.gem",
        "/home/owner/.gem/credentials",
        "/home/owner/.ssh/id_dsa",
        "/work/.env.local",
        "/work/.env.production",
        "/home/owner/.env.staging",
    ];
    for path in denied {
        let p = Path::new(path);
        assert!(
            validate_workspace_path(p, home).is_err(),
            "workspace credential path {path} must be rejected"
        );
        assert!(
            validate_approved_toolchain_path(p, home).is_err(),
            "approved credential path {path} must be rejected"
        );
    }
    for path in [
        "/home/owner/.config",
        "/home/owner/.config/nvim/init.lua",
        "/work/.envrc",
        "/work/src/config.json",
    ] {
        let p = Path::new(path);
        assert!(
            validate_workspace_path(p, home).is_ok(),
            "benign path {path} must be accepted"
        );
    }
}

#[test]
fn r2_p1_1_rejects_real_symlink_aliases_to_home_and_credential_stores() {
    let root = r2_scratch("symlink-alias");
    let home = root.join("real-home");
    std::fs::create_dir_all(&home).unwrap();

    // Alias of the host home itself: lexical checks pass (the alias name is
    // neutral), but canonical resolution equals the canonical home.
    let home_alias = root.join("home-alias");
    std::os::unix::fs::symlink(&home, &home_alias).unwrap();
    let err = validate_workspace_path(&home_alias, &home)
        .expect_err("symlink alias to host home must be rejected");
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");
    assert!(
        validate_approved_toolchain_path(&home_alias, &home).is_err(),
        "approved alias to home must be rejected"
    );

    // Alias of a credential store inside the home: canonical path crosses
    // `.ssh`, which the canonical denylist catches.
    let ssh_store = home.join(".ssh");
    std::fs::create_dir_all(&ssh_store).unwrap();
    let ssh_alias = root.join("ssh-alias");
    std::os::unix::fs::symlink(&ssh_store, &ssh_alias).unwrap();
    let err = validate_workspace_path(&ssh_alias, &home)
        .expect_err("symlink alias to ~/.ssh must be rejected");
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");

    // A workspace directory that directly contains credential entries is
    // rejected by the immediate-entry scan; a clean sibling is accepted.
    let ws_bad = root.join("ws-with-secrets");
    std::fs::create_dir_all(ws_bad.join(".ssh")).unwrap();
    std::fs::write(ws_bad.join(".pgpass"), b"localhost:5432:user:pass").unwrap();
    let err = validate_workspace_path(&ws_bad, &home)
        .expect_err("directory containing .pgpass/.ssh must be rejected");
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");

    let ws_clean = root.join("ws-clean");
    std::fs::create_dir_all(&ws_clean).unwrap();
    std::fs::write(ws_clean.join("Cargo.toml"), b"[package]\nname='x'\n").unwrap();
    validate_workspace_path(&ws_clean, &home).expect("clean workspace directory accepted");

    let _ = std::fs::remove_dir_all(&root);
}

// ---------------------------------------------------------------------------
// R2 P1-2: pg_socket validation against runtime roots and socket file types.
// ---------------------------------------------------------------------------

#[test]
fn r2_p1_2_pg_socket_rejects_runtime_roots_and_non_socket_files() {
    // Whole runtime roots are rejected lexically (including the /var/run
    // spelling that is a symlink to /run on this host).
    for root in ["/run", "/var/run", "/tmp", "/var/tmp"] {
        let err = validate_pg_socket_path(Path::new(root))
            .expect_err(&format!("runtime root {root} must be rejected"));
        assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");
    }

    // R3 P1-3: a synthetic not-yet-created socket path now fails closed (the
    // gate provisions PostgreSQL before planning the scenario; a missing
    // source must not become a deferred bwrap launch failure).
    let missing_root_socket = Path::new("/run/pg-gate/.s.PGSQL.55432");
    assert!(matches!(
        validate_pg_socket_path(missing_root_socket),
        Err(SandboxError::InvalidPath { .. })
    ));

    let scratch = r2_scratch("pg-socket");

    // A symlink alias that canonicalizes to a whole runtime root is rejected.
    let run_alias = scratch.join("run-alias");
    std::os::unix::fs::symlink(Path::new("/run"), &run_alias).unwrap();
    assert!(
        validate_pg_socket_path(&run_alias).is_err(),
        "alias resolving to /run must be rejected"
    );

    // Regular file, directory, and symlink-to-file are not sockets.
    let regular = scratch.join("pg-regular");
    std::fs::write(&regular, b"not a socket").unwrap();
    assert!(validate_pg_socket_path(&regular).is_err());

    let dir = scratch.join("pg-dir");
    std::fs::create_dir_all(&dir).unwrap();
    assert!(validate_pg_socket_path(&dir).is_err());

    let link = scratch.join("pg-link");
    std::os::unix::fs::symlink(&regular, &link).unwrap();
    assert!(validate_pg_socket_path(&link).is_err());

    // A real Unix domain socket passes the type check.
    let socket_path = scratch.join("real.sock");
    let listener = r2_bind_short_socket(&socket_path);
    let normalized =
        validate_pg_socket_path(&socket_path).expect("real Unix socket must be accepted");
    assert_eq!(normalized, socket_path);
    drop(listener);

    // R3 P1-3: a missing leaf under the scratch root is rejected too.
    assert!(matches!(
        validate_pg_socket_path(&scratch.join("not-yet.sock")),
        Err(SandboxError::InvalidPath { .. })
    ));

    let _ = std::fs::remove_dir_all(&scratch);
}

// ---------------------------------------------------------------------------
// R2 P1-3: stricter MaskFile mode/parent checks and non-UTF-8 argv preservation.
// ---------------------------------------------------------------------------

#[test]
fn r2_p1_3_mask_file_requires_exact_0444_and_sound_parent() {
    let scratch = r2_scratch("mask-strict");

    // Exact permission bits 0o444 are required: 0o400 (owner-only read),
    // 0o555 (read+execute), and writable modes are all rejected.
    for mode in [0o400u32, 0o555, 0o644, 0o666, 0o444 | 0o200] {
        let file = scratch.join(format!("mask-mode-{mode:o}"));
        std::fs::File::create(&file).unwrap();
        std::fs::set_permissions(&file, PermissionsExt::from_mode(mode)).unwrap();
        assert!(
            matches!(
                spawn_sandbox::bwrap::validate_empty_mask_file(&file),
                Err(SandboxError::InvalidPath { .. })
            ),
            "mask file mode {mode:o} must be rejected"
        );
    }

    // The canonical 0444 fixture in a 0755 scratch parent passes.
    let sound = scratch.join("sound-0444");
    std::fs::File::create(&sound).unwrap();
    std::fs::set_permissions(&sound, PermissionsExt::from_mode(0o444)).unwrap();
    spawn_sandbox::bwrap::validate_empty_mask_file(&sound)
        .expect("exact 0444 file in a sound parent passes");

    // A world-writable immediate parent is rejected even for a perfect 0444 file.
    let ww_parent = scratch.join("ww-parent");
    std::fs::create_dir_all(&ww_parent).unwrap();
    std::fs::set_permissions(&ww_parent, PermissionsExt::from_mode(0o777)).unwrap();
    let ww_file = ww_parent.join("empty-0444");
    std::fs::File::create(&ww_file).unwrap();
    std::fs::set_permissions(&ww_file, PermissionsExt::from_mode(0o444)).unwrap();
    assert!(matches!(
        spawn_sandbox::bwrap::validate_empty_mask_file(&ww_file),
        Err(SandboxError::InvalidPath { .. })
    ));
    let _ = std::fs::set_permissions(&ww_parent, PermissionsExt::from_mode(0o755));

    // A symlinked parent directory is rejected (canonical mismatch / parent type).
    let real_parent = scratch.join("real-parent");
    std::fs::create_dir_all(&real_parent).unwrap();
    let real_file = real_parent.join("empty-0444");
    std::fs::File::create(&real_file).unwrap();
    std::fs::set_permissions(&real_file, PermissionsExt::from_mode(0o444)).unwrap();
    let link_parent = scratch.join("link-parent");
    std::os::unix::fs::symlink(&real_parent, &link_parent).unwrap();
    let aliased = link_parent.join("empty-0444");
    assert!(matches!(
        spawn_sandbox::bwrap::validate_empty_mask_file(&aliased),
        Err(SandboxError::InvalidPath { .. })
    ));

    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn r2_p1_3_non_utf8_mask_path_is_preserved_as_osstring_in_argv() {
    let scratch = r2_scratch("nonutf8-mask");

    // File name containing a raw non-UTF-8 byte (0xFF).
    let mut raw = scratch.as_os_str().as_encoded_bytes().to_vec();
    raw.push(b'/');
    raw.extend_from_slice(b"mask-\xff-empty");
    let mask_path = PathBuf::from(OsString::from_vec(raw));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&mask_path)
        .expect("create non-UTF8 mask file");
    drop(file);
    std::fs::set_permissions(&mask_path, PermissionsExt::from_mode(0o444))
        .expect("chmod non-UTF8 mask file to 0444");

    let profile = SandboxProfile::engine_view(
        "codex",
        Path::new("/tmp/ws/worker"),
        &[],
        &[(mask_path.clone(), PathBuf::from("/home/owner/.secret"))],
        vec!["codex".into()],
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("plan with a non-UTF8 mask path");

    let mask_bytes = mask_path.as_os_str().as_encoded_bytes();
    let preserved = plan.argv.windows(3).any(|w| {
        w[0] == OsStr::new("--ro-bind")
            && w[1].as_encoded_bytes() == mask_bytes
            && w[2] == OsStr::new("/home/owner/.secret")
    });
    assert!(
        preserved,
        "non-UTF-8 mask path must survive losslessly in argv: {:?}",
        plan.argv
    );

    // The native OsString argv is directly consumable by std::process::Command.
    let mut command = std::process::Command::new(&plan.program);
    command.args(&plan.argv);
    let command_args: Vec<&OsStr> = command.get_args().collect();
    assert!(
        command_args
            .iter()
            .any(|arg| arg.as_encoded_bytes() == mask_bytes),
        "Command must receive the raw non-UTF-8 argument bytes"
    );

    let _ = std::fs::remove_dir_all(&scratch);
}

// ---------------------------------------------------------------------------
// R2 P2-3: MicroVmBackend::plan fails UnsupportedOnHost first; the Firecracker
// bundle helper rejects non-UTF-8 Path inputs with a clean InvalidPath.
// ---------------------------------------------------------------------------

fn r2_firecracker_config() -> MicroVmConfig {
    MicroVmConfig {
        hypervisor: VmHypervisor::Firecracker,
        launcher: PathBuf::from("/usr/local/bin/firecracker"),
        kernel_image: PathBuf::from("/var/lib/spawn/vmlinux"),
        rootfs_image: PathBuf::from("/var/lib/spawn/rootfs.ext4"),
        snapshot_dir: None,
        rootfs_mode: RootfsMode::ReadOnlyWithCowOverlay,
        vcpus: 2,
        mem_mib: 1024,
        vsock_cid: 10,
        vsock_uds_path: PathBuf::from("/tmp/n252-p2-fc/vsock.sock"),
    }
}

#[test]
fn r2_p2_3_microvm_plan_returns_unsupported_before_any_validation() {
    // Empty command would be a BackendValidation error under the old ordering.
    let profile = SandboxProfile::gate_scenario(
        Path::new("/tmp/gate/candidate"),
        Path::new("/home/owner"),
        &[],
        None,
        None,
        vec![],
    )
    .expect("scenario profile with empty command");

    // Invalid config (vcpus == 0) + empty command: plan must still report the
    // backend-contract UnsupportedOnHost error first.
    let invalid_fc = MicroVmBackend {
        config: MicroVmConfig {
            vcpus: 0,
            ..r2_firecracker_config()
        },
    };
    let err = invalid_fc
        .plan(&profile)
        .expect_err("Firecracker plan must fail closed");
    assert!(matches!(err, SandboxError::UnsupportedOnHost(_)), "{err:?}");

    let invalid_vz = MicroVmBackend {
        config: MicroVmConfig {
            hypervisor: VmHypervisor::AppleVirtualization,
            ..invalid_fc.config.clone()
        },
    };
    let err = invalid_vz
        .plan(&profile)
        .expect_err("Apple VZ plan must fail closed first");
    assert!(matches!(err, SandboxError::UnsupportedOnHost(_)), "{err:?}");
}

#[test]
fn r2_p2_3_firecracker_bundle_rejects_non_utf8_paths_with_clean_error() {
    let profile = SandboxProfile::gate_scenario(
        Path::new("/tmp/gate/candidate"),
        Path::new("/home/owner"),
        &[],
        None,
        None,
        vec!["/bin/true".into()],
    )
    .expect("profile");

    let non_utf8_kernel = PathBuf::from(OsString::from_vec(b"/tmp/n252-r2-kernel-\xFF".to_vec()));
    let vm = MicroVmBackend {
        config: MicroVmConfig {
            kernel_image: non_utf8_kernel,
            ..r2_firecracker_config()
        },
    };
    assert!(
        matches!(
            vm.build_firecracker_config(&profile),
            Err(SandboxError::InvalidPath { .. })
        ),
        "non-UTF-8 kernel_image must be a clean InvalidPath"
    );

    let non_utf8_rootfs = PathBuf::from(OsString::from_vec(
        b"/tmp/n252-r2-rootfs-\xFE.ext4".to_vec(),
    ));
    let vm = MicroVmBackend {
        config: MicroVmConfig {
            rootfs_image: non_utf8_rootfs,
            ..r2_firecracker_config()
        },
    };
    assert!(
        matches!(
            vm.build_firecracker_config(&profile),
            Err(SandboxError::InvalidPath { .. })
        ),
        "non-UTF-8 rootfs_image must be a clean InvalidPath"
    );

    let non_utf8_uds = PathBuf::from(OsString::from_vec(b"/tmp/n252-r2-vsock-\xFD.sock".to_vec()));
    let vm = MicroVmBackend {
        config: MicroVmConfig {
            vsock_uds_path: non_utf8_uds,
            ..r2_firecracker_config()
        },
    };
    assert!(
        matches!(
            vm.build_firecracker_config(&profile),
            Err(SandboxError::InvalidPath { .. })
        ),
        "non-UTF-8 vsock_uds_path must be a clean InvalidPath"
    );

    // A fully valid bundle still builds and embeds the UTF-8 path strings.
    let vm = MicroVmBackend {
        config: r2_firecracker_config(),
    };
    let bundle = vm
        .build_firecracker_config(&profile)
        .expect("valid Firecracker bundle builds");
    assert_eq!(
        bundle.config["vsock"]["uds_path"],
        "/tmp/n252-p2-fc/vsock.sock"
    );
}

#[test]
fn sg5_microvm_profile_name_rejects_path_escape_shapes() {
    let profile = SandboxProfile::gate_scenario(
        Path::new("/tmp/gate/candidate"),
        Path::new("/home/owner"),
        &[],
        None,
        None,
        vec!["/bin/true".into()],
    )
    .expect("profile");
    let vm = MicroVmBackend {
        config: r2_firecracker_config(),
    };
    for bad in ["../escape", "a/b", "a\\b", "a\0b", "..", ".hidden", ""] {
        let mut bad_profile = profile.clone();
        bad_profile.name = bad.to_string();
        let err = vm
            .build_firecracker_config(&bad_profile)
            .expect_err(&format!("profile name {bad:?} must be rejected"));
        assert!(
            matches!(err, SandboxError::BackendValidation(_)),
            "{bad:?}: unexpected error {err:?}"
        );
    }
    // A safe name still builds and lands directly under /tmp.
    let mut ok = profile.clone();
    ok.name = "spawn-safe-name".to_string();
    let bundle = vm.build_firecracker_config(&ok).expect("safe name builds");
    assert_eq!(
        bundle.config_path,
        PathBuf::from("/tmp/spawn-safe-name.vm.json")
    );
}

// ---------------------------------------------------------------------------
// R3 Codex High findings: recursive secret scan + `.cargo` state machine,
// shield-covering validators, socket-in-tree audit/coverage, identity pins,
// trusted ancestor chains, delegate fail-closed, and `--new-session` gating.
// ---------------------------------------------------------------------------

/// A real bound Unix domain socket living in a canonical `0o700` exclusive
/// scratch directory. The RAII [`R2SocketScratch`] guard is created and
/// stored *before* `UnixListener::bind`, so a bind/length panic inside
/// [`TempUnixSocket::new`] still unwinds the guard and removes the directory.
/// The listener stays alive until [`TempUnixSocket::close`] or drop; drop
/// closes the listener, unlinks the socket path, and the scratch guard
/// removes the whole directory tree.
struct TempUnixSocket {
    path: PathBuf,
    listener: Option<UnixListener>,
    _scratch: R2SocketScratch,
}

impl TempUnixSocket {
    fn new(label: &str) -> Self {
        // Codex R11 F5: the legacy `n252-pr410-r3-<label>-<pid>-<ord>/pg.sock`
        // form can approach the 104-byte `sockaddr_un.sun_path` budget on a
        // deep TMPDIR; the compact `sp-s-<pid>-<ord>-<entropy>` directory plus
        // a short labeled socket name stays well under it, and
        // `r2_bind_short_socket` turns any future overflow into a clear panic
        // before `bind`. The exclusive 0o700 scratch guard exists before the
        // bind so every failure path is cleaned up by RAII.
        let scratch = R2SocketScratch::new(None);
        let path = scratch.dir().join(format!("{label}.sock"));
        let listener = r2_bind_short_socket(&path);
        Self {
            path,
            listener: Some(listener),
            _scratch: scratch,
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    /// Close the listening socket while leaving the pathname in place so a
    /// test can replace it with another inode.
    fn close(&mut self) {
        self.listener = None;
    }
}

impl Drop for TempUnixSocket {
    fn drop(&mut self) {
        // Dropping the listener here closes the bound socket before the
        // pathname is unlinked and the scratch guard removes the directory.
        self.listener = None;
        let _ = std::fs::remove_file(&self.path);
        // `self._scratch` drops after this `Drop` impl returns and performs
        // `remove_dir_all` on the exclusive scratch directory.
    }
}

#[test]
fn r3_p1_1_recursive_secret_scan_catches_nested_entries_and_cargo_state() {
    let root = r2_scratch("r3-recursive-secrets");
    let home = root.join("home");
    std::fs::create_dir_all(&home).unwrap();

    // A credential store nested two levels below the mapped root is caught by
    // the explicit-stack recursive walk.
    let tree_ssh = root.join("tree-ssh");
    std::fs::create_dir_all(tree_ssh.join("toolchain/.ssh")).unwrap();
    std::fs::write(tree_ssh.join("toolchain/.ssh/id_rsa"), b"fake-key").unwrap();
    assert!(matches!(
        validate_workspace_path(&tree_ssh, &home),
        Err(SandboxError::InvalidPath { .. })
    ));

    // A credential file nested under a generic directory is caught too.
    let tree_pgpass = root.join("tree-pgpass");
    std::fs::create_dir_all(tree_pgpass.join("nested/deep")).unwrap();
    std::fs::write(tree_pgpass.join("nested/deep/.pgpass"), b"localhost:5432:x").unwrap();
    assert!(validate_workspace_path(&tree_pgpass, &home).is_err());

    // `.cargo/credentials.toml` and `.cargo/bin` are denied by the explicit
    // `.cargo` state machine (the `.cargo` entry itself is already denied).
    let cargo_creds = root.join("cargo-creds");
    std::fs::create_dir_all(cargo_creds.join(".cargo")).unwrap();
    std::fs::write(cargo_creds.join(".cargo/credentials.toml"), b"token").unwrap();
    assert!(validate_workspace_path(&cargo_creds, &home).is_err());

    let cargo_bin = root.join("cargo-bin");
    std::fs::create_dir_all(cargo_bin.join(".cargo/bin")).unwrap();
    assert!(validate_workspace_path(&cargo_bin, &home).is_err());

    let cargo_root = root.join("cargo-root");
    std::fs::create_dir_all(cargo_root.join(".cargo")).unwrap();
    assert!(validate_workspace_path(&cargo_root.join(".cargo"), &home).is_err());

    // The `.cargo/registry` cache root is the explicit READ-ONLY toolchain
    // exception: validating the registry root through
    // `validate_approved_toolchain_path` (as gate_build does for
    // cargo_registry_ro) walks the registry tree and accepts the index
    // layout. Codex R6 P1-5 tightens the writable workspace validator: the
    // same `.cargo/registry` path must NOT be accepted as a writable
    // `tree_rw` mount because the cargo carve-out is read-only-only.
    let cargo_registry = root.join("cargo-home/.cargo/registry");
    std::fs::create_dir_all(cargo_registry.join("index/crates.io")).unwrap();
    std::fs::write(cargo_registry.join("index/crates.io/idx"), b"{}").unwrap();
    validate_approved_toolchain_path(&cargo_registry, &home)
        .expect(".cargo/registry tree is the allowed read-only cargo exception");
    let workspace_cargo_err = validate_workspace_path(&cargo_registry, &home)
        .expect_err("a writable workspace rooted under .cargo/registry must fail closed (R6 P1-5)");
    assert!(
        workspace_cargo_err.to_string().contains(".cargo"),
        "the strict workspace rejection must name the .cargo state: {workspace_cargo_err}"
    );

    // A clean nested source tree is accepted.
    let clean = root.join("clean");
    std::fs::create_dir_all(clean.join("src/bin")).unwrap();
    std::fs::write(clean.join("Cargo.toml"), b"[package]\nname='x'\n").unwrap();
    std::fs::write(clean.join("src/bin/main.rs"), b"fn main() {}").unwrap();
    validate_workspace_path(&clean, &home).expect("clean nested tree accepted");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r3_p1_1_rejects_unsafe_symlink_inside_mounted_tree() {
    let root = r2_scratch("r3-symlink-escape");
    let home = root.join("home");
    let ssh_store = home.join(".ssh");
    std::fs::create_dir_all(&ssh_store).unwrap();
    std::fs::write(ssh_store.join("id_rsa"), b"fake-key").unwrap();

    let tree = root.join("tree");
    std::fs::create_dir_all(&tree).unwrap();
    // A symlink inside the mounted tree points at the protected home root.
    std::os::unix::fs::symlink(&home, tree.join("home-link")).unwrap();

    let err = validate_workspace_path(&tree, &home)
        .expect_err("symlink escaping into the protected home must fail closed");
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r3_p1_2_shield_covering_validators_reject_var_and_root() {
    let home = Path::new("/home/owner");
    for forbidden in ["/", "/var", "/var/run", "/run", "/tmp", "/var/tmp"] {
        let path = Path::new(forbidden);
        assert!(
            validate_workspace_path(path, home).is_err(),
            "workspace {forbidden} covers a runtime shield and must be rejected"
        );
        assert!(
            validate_approved_toolchain_path(path, home).is_err(),
            "approved path {forbidden} covers a runtime shield and must be rejected"
        );
    }
    // Descendants of a shield are the legitimate stacked sub-path shape.
    validate_workspace_path(Path::new("/tmp/gate/candidate"), home)
        .expect("descendant /tmp/gate/candidate is an allowed stacked workspace");
    validate_approved_toolchain_path(Path::new("/run/pg-gate"), home)
        .expect("descendant /run/pg-gate is an allowed approved sub-path");
}

#[test]
fn r3_p1_2_socket_in_mounted_tree_rejected_but_later_tmpfs_covers() {
    // Codex R12 P2: use the compact exclusive `R2SocketScratch` root directly
    // (rather than nesting a `r2_scratch("r3-socket-audit")` tree under
    // another `sp-s-...` socket dir) so the `s/pg.sock` path stays within the
    // `sockaddr_un.sun_path` budget on hosts with a long canonical TMPDIR
    // (Darwin's `/private/var/folders/...`), not just Linux. The socket
    // remains inside the audited mounted tree `root`. `root_scratch` is the
    // RAII owner (created before the bind) that removes the tree on drop even
    // on panic; `root` is the stable path used by the profile/mount
    // construction below. The explicit teardown at the end is retained.
    let root_scratch = R2SocketScratch::new(None);
    let root = root_scratch.dir().to_path_buf();
    let sock_dir = root.join("s");
    std::fs::create_dir_all(&sock_dir).expect("create compact socket parent");
    let socket_path = sock_dir.join("pg.sock");
    let listener = r2_bind_short_socket(&socket_path);

    let isolation = gate_isolation(true);
    let base_profile = || SandboxProfile {
        kind: SandboxKind::GateScenario,
        name: "r3-socket-audit".to_string(),
        workdir: Some(root.clone()),
        mounts: vec![MountSpec::RwBind {
            src: root.clone(),
            dst: root.clone(),
        }],
        env: EnvPolicy::default(),
        isolation: isolation.clone(),
        limits: ResourceLimits::default(),
        command: vec!["/bin/true".to_string()],
    };

    let err = BwrapBackend::default()
        .plan(&base_profile())
        .expect_err("unallowlisted socket in a mounted tree must fail the plan");
    assert!(matches!(err, SandboxError::BackendValidation(_)), "{err:?}");
    assert!(
        err.to_string().contains("pg.sock"),
        "error must name the offending socket: {err}"
    );

    // A later Tmpfs over the socket's parent directory hides the socket node.
    let mut covered = base_profile();
    covered.mounts.push(MountSpec::Tmpfs {
        dst: sock_dir.clone(),
        size_bytes: None,
    });
    let plan = BwrapBackend::default()
        .plan(&covered)
        .expect("a later Tmpfs over the socket parent covers the socket");
    assert!(plan.pinned_mounts.is_empty());

    // A later MaskFile at the exact socket destination shadows the socket.
    let mask_file = TempMaskFile::new();
    let mut masked = base_profile();
    masked.mounts.push(MountSpec::MaskFile {
        empty_file: mask_file.path().to_path_buf(),
        dst: socket_path.clone(),
    });
    let plan = BwrapBackend::default()
        .plan(&masked)
        .expect("a later MaskFile at the socket path covers the socket");
    assert_eq!(plan.pinned_mounts.len(), 1);
    assert_eq!(plan.pinned_mounts[0].kind, PinnedMountKind::MaskFile);

    drop(listener);
    let _ = std::fs::remove_file(&socket_path);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r3_p1_3_real_pg_socket_pin_verifies_and_build_command() {
    let sock = TempUnixSocket::new("r3-pg-pin");
    let fhs = SynthFhs::fresh("r3-pg-pin-fhs");
    let scenario = fhs.gate_scenario_profile(
        Some(sock.path()),
        None,
        vec!["sh".into(), "-c".into(), "true".into()],
    );
    let plan = BwrapBackend::default()
        .plan(&scenario)
        .expect("scenario plan with identity-pinned socket");
    assert_eq!(plan.program, Path::new("bwrap"));

    let socket_bytes = sock.path().as_os_str().as_encoded_bytes();
    assert!(
        plan.argv.windows(3).any(|w| {
            w[0] == OsStr::new("--ro-bind")
                && w[1].as_encoded_bytes() == socket_bytes
                && w[2].as_encoded_bytes() == socket_bytes
        }),
        "socket must be emitted as a strict --ro-bind src dst: {:?}",
        plan.argv
    );
    assert_eq!(plan.pinned_mounts.len(), 1);
    let pin = &plan.pinned_mounts[0];
    assert_eq!(pin.kind, PinnedMountKind::UnixSocket);
    assert_eq!(pin.src, sock.path());
    assert_eq!(pin.dst, sock.path());

    plan.verify_pinned_mounts()
        .expect("the live socket pin must verify against the current inode");
    let command = plan
        .build_command()
        .expect("build_command runs verification and constructs the Command");
    let command_args: Vec<&OsStr> = command.get_args().collect();
    assert!(
        command_args
            .iter()
            .any(|arg| arg.as_encoded_bytes() == socket_bytes),
        "Command argv must carry the socket path"
    );
}

#[test]
fn r3_p1_4_untrusted_grandparent_chain_rejected() {
    let root = r2_scratch("r3-chain-grand");

    // A world-writable grandparent without the root-owned sticky bit fails the
    // higher-ancestor rule even though the immediate parent is sound.
    let evil_grand = root.join("evil-grand");
    std::fs::create_dir_all(evil_grand.join("parent")).unwrap();
    std::fs::set_permissions(&evil_grand, PermissionsExt::from_mode(0o777)).unwrap();
    let bad_mask = evil_grand.join("parent/empty-0444");
    let file = std::fs::File::create(&bad_mask).unwrap();
    drop(file);
    std::fs::set_permissions(&bad_mask, PermissionsExt::from_mode(0o444)).unwrap();
    let err = spawn_sandbox::bwrap::validate_empty_mask_file(&bad_mask)
        .expect_err("world-writable non-sticky grandparent must be rejected");
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");
    assert!(
        err.to_string().contains("sticky"),
        "error should cite the sticky rule: {err}"
    );

    // A symlinked grandparent component fails the canonical-equality rule.
    let real_grand = root.join("real-grand");
    std::fs::create_dir_all(real_grand.join("parent")).unwrap();
    let good_mask = real_grand.join("parent/empty-0444");
    std::fs::File::create(&good_mask).unwrap();
    std::fs::set_permissions(&good_mask, PermissionsExt::from_mode(0o444)).unwrap();
    let link_grand = root.join("link-grand");
    std::os::unix::fs::symlink(&real_grand, &link_grand).unwrap();
    let aliased_mask = link_grand.join("parent/empty-0444");
    assert!(
        spawn_sandbox::bwrap::validate_empty_mask_file(&aliased_mask).is_err(),
        "symlinked grandparent must be rejected"
    );

    // The same perfect mask under a sound 0700 grandparent passes.
    let sound_grand = root.join("sound-grand");
    std::fs::create_dir_all(sound_grand.join("parent")).unwrap();
    let sound_mask = sound_grand.join("parent/empty-0444");
    std::fs::File::create(&sound_mask).unwrap();
    std::fs::set_permissions(&sound_mask, PermissionsExt::from_mode(0o444)).unwrap();
    spawn_sandbox::bwrap::validate_empty_mask_file(&sound_mask)
        .expect("mask under a fully sound chain passes");

    let _ = std::fs::set_permissions(&evil_grand, PermissionsExt::from_mode(0o755));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r3_p1_4_mask_inode_swap_fails_verify_and_build_command() {
    let mask = TempMaskFile::new();
    let profile = SandboxProfile::engine_view(
        "codex",
        Path::new("/tmp/ws/worker"),
        &[],
        &[(
            mask.path().to_path_buf(),
            PathBuf::from("/home/owner/.secret"),
        )],
        vec!["codex".into()],
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("engine plan with a MaskFile identity pin");
    assert_eq!(plan.pinned_mounts.len(), 1);
    assert_eq!(plan.pinned_mounts[0].kind, PinnedMountKind::MaskFile);
    plan.verify_pinned_mounts()
        .expect("mask pin verifies before the swap");

    // Swap the pinned inode: a fresh empty 0444 file renamed over the path.
    let replacement = mask.path().parent().unwrap().join("empty-0444-replacement");
    let replacement_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&replacement)
        .unwrap();
    drop(replacement_file);
    std::fs::set_permissions(&replacement, PermissionsExt::from_mode(0o444)).unwrap();
    std::fs::rename(&replacement, mask.path()).expect("rename replacement over pinned mask");

    let verify_err = plan
        .verify_pinned_mounts()
        .expect_err("inode swap must fail pinned-mount verification");
    assert!(
        matches!(verify_err, SandboxError::BackendValidation(_)),
        "{verify_err:?}"
    );
    let build_err = plan
        .build_command()
        .expect_err("build_command must re-verify and refuse the swapped pin");
    assert!(
        matches!(build_err, SandboxError::BackendValidation(_)),
        "{build_err:?}"
    );
}

#[test]
fn r3_p1_4_socket_inode_swap_fails_verify() {
    let mut sock = TempUnixSocket::new("r3-sock-swap");
    let fhs = SynthFhs::fresh("r3-sock-swap-fhs");
    let scenario = fhs.gate_scenario_profile(Some(sock.path()), None, vec!["sh".into()]);
    let plan = BwrapBackend::default()
        .plan(&scenario)
        .expect("socket plan with pin");
    assert_eq!(plan.pinned_mounts.len(), 1);
    plan.verify_pinned_mounts()
        .expect("socket pin verifies before the swap");

    // Replace the listening socket inode with a regular file at the same path.
    let path = sock.path().to_path_buf();
    sock.close();
    std::fs::remove_file(&path).expect("remove the socket path");
    std::fs::write(&path, b"not a socket").expect("place a regular file at the socket path");

    assert!(
        plan.verify_pinned_mounts().is_err(),
        "socket inode/type swap must fail verification"
    );
    assert!(
        plan.build_command().is_err(),
        "build_command must refuse the swapped socket"
    );
}

#[test]
fn r3_p2_2_explicit_delegate_subtree_fails_plan() {
    let mut profile = gate_build_fixture();
    profile.limits.delegate_cgroup_subtree = Some("spawn-r3-delegate".to_string());
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("named cgroup delegation must fail closed at plan time");
    assert!(matches!(err, SandboxError::UnsupportedOnHost(_)), "{err:?}");

    // The cgroup compiler enforces the same contract independently.
    let limits = ResourceLimits {
        delegate_cgroup_subtree: Some("spawn-r3-delegate".to_string()),
        ..ResourceLimits::default()
    };
    assert!(matches!(
        limits.compile_cgroup_plan("spawn-gate-build"),
        Err(SandboxError::UnsupportedOnHost(_))
    ));
}

#[test]
fn r3_p1_7_gate_argv_carries_new_session_but_engine_and_probe_do_not() {
    let gate_plan = BwrapBackend::default()
        .plan(&gate_build_fixture())
        .expect("gate build plan");
    assert!(
        argv_has(&gate_plan.argv, "--new-session"),
        "gate presets must emit --new-session"
    );

    let probe = SandboxProfile::probe_profile(Path::new("/tmp/n252-r3-probe"));
    let probe_plan = BwrapBackend::default().plan(&probe).expect("probe plan");
    assert!(
        !argv_has(&probe_plan.argv, "--new-session"),
        "the host probe mirrors the interactive engine view and must not set a new session"
    );

    let engine = SandboxProfile::engine_view(
        "codex",
        Path::new("/tmp/ws/worker"),
        &[],
        &[],
        vec!["codex".into()],
    );
    let engine_plan = BwrapBackend::default()
        .plan(&engine)
        .expect("engine view plan");
    assert!(
        !argv_has(&engine_plan.argv, "--new-session"),
        "the interactive engine view must keep the pane foreground process group"
    );
}

#[test]
fn sg1_gate_profiles_emit_host_ipc_uts_and_cgroup_namespaces() {
    let gate_plan = BwrapBackend::default()
        .plan(&gate_build_fixture())
        .expect("gate build plan");
    for flag in ["--unshare-ipc", "--unshare-uts", "--unshare-cgroup-try"] {
        assert!(
            argv_has(&gate_plan.argv, flag),
            "gate build argv must carry {flag}: {:?}",
            gate_plan.argv
        );
    }
    // Engine profiles keep host IPC/UTS/cgroup context.
    let engine = SandboxProfile::engine_view(
        "codex",
        Path::new("/tmp/ws/worker-sg1"),
        &[],
        &[],
        vec!["codex".into()],
    );
    let engine_plan = BwrapBackend::default()
        .plan(&engine)
        .expect("engine view plan");
    for flag in ["--unshare-ipc", "--unshare-uts", "--unshare-cgroup-try"] {
        assert!(
            !argv_has(&engine_plan.argv, flag),
            "engine view must not emit {flag}: {:?}",
            engine_plan.argv
        );
    }
}

#[test]
fn sg2_optional_keyctl_wraps_non_engine_workloads_only_when_configured() {
    // Default backend stays portable (no keyctl requirement on musl CI).
    let default_plan = BwrapBackend::default()
        .plan(&gate_build_fixture())
        .expect("default gate plan");
    assert!(
        !default_plan
            .argv
            .iter()
            .any(|arg| arg == OsStr::new("keyctl")),
        "default plans must not require keyctl: {:?}",
        default_plan.argv
    );
    let configured = BwrapBackend::default().with_keyctl_program("/usr/bin/keyctl");
    let plan = configured
        .plan(&gate_build_fixture())
        .expect("configured gate plan");
    let sep = plan
        .argv
        .iter()
        .rposition(|arg| arg == OsStr::new("--"))
        .expect("workload separator");
    let tail: Vec<&str> = plan.argv[sep + 1..]
        .iter()
        .filter_map(|arg| arg.to_str())
        .collect();
    assert_eq!(&tail[..4], ["/usr/bin/keyctl", "session", "-", "cargo"]);
}

#[test]
fn sg4_gate_profiles_fail_closed_when_required_isolation_is_disabled() {
    type Mutator = fn(&mut IsolationPolicy);
    let cases: [(&str, Mutator); 6] = [
        ("unshare_pid", |i| i.unshare_pid = false),
        ("die_with_parent", |i| i.die_with_parent = false),
        ("new_session", |i| i.new_session = false),
        ("network", |i| i.network = NetworkPolicy::Inherited),
        ("userns", |i| i.userns = UserNamespacePolicy::Disabled),
        ("mask_host_sockets", |i| {
            i.socket_mask.mask_host_sockets = false;
        }),
    ];
    for (label, mutate) in cases {
        let mut profile = gate_build_fixture();
        mutate(&mut profile.isolation);
        let err = BwrapBackend::default()
            .plan(&profile)
            .expect_err(&format!("gate profile disabling {label} must fail closed"));
        assert!(
            matches!(err, SandboxError::UnsupportedOnHost(_)),
            "{label}: unexpected error {err:?}"
        );
    }
    // Same fail-closed rule applies to GateScenario.
    let mut scenario = SandboxProfile::gate_scenario(
        Path::new("/tmp/gate/candidate-sg4"),
        Path::new("/home/owner"),
        &[],
        None,
        None,
        vec!["/bin/true".into()],
    )
    .expect("scenario profile");
    scenario.isolation.socket_mask.mask_host_sockets = false;
    let err = BwrapBackend::default()
        .plan(&scenario)
        .expect_err("GateScenario with mask disabled must fail closed");
    assert!(matches!(err, SandboxError::UnsupportedOnHost(_)), "{err:?}");
}

// ===========================================================================
// Codex High R4 (PR #410): sequential mount-layout state machine, kernel-order
// symlink resolution, final gate-bind re-audit, and post-plan mutation checks.
// ===========================================================================

/// R4-compatible isolation literal: only flags the bwrap planner actually
/// compiles (PID + parent-death, no userns map, explicit network mode), with
/// Landlock/seccomp/undumpable disabled so `ensure_isolation_supported` accepts
/// the profile. `mask_host_sockets` selects the recursive socket audit pass.
fn r4_isolation(mask_host_sockets: bool, network: NetworkPolicy) -> IsolationPolicy {
    IsolationPolicy {
        unshare_pid: true,
        die_with_parent: true,
        userns: UserNamespacePolicy::Disabled,
        network,
        landlock: LandlockPolicy::default(),
        seccomp: SeccompProfile::Disabled,
        socket_mask: SocketMaskPolicy {
            mask_host_sockets,
            allow_sockets: Vec::new(),
        },
        undumpable: false,
        new_session: false,
    }
}

/// Gate-compliant isolation policy for GateBuild/GateScenario fixtures that
/// must pass the SG-4 fail-closed checks (PID/parent-death/new-session/user
/// namespace/loopback/mask all enabled).
fn gate_isolation(mask_host_sockets: bool) -> IsolationPolicy {
    IsolationPolicy {
        unshare_pid: true,
        die_with_parent: true,
        userns: UserNamespacePolicy::UnprivilegedMap {
            inside_uid: 1000,
            inside_gid: 1000,
        },
        network: NetworkPolicy::LoopbackOnly,
        landlock: LandlockPolicy::default(),
        seccomp: SeccompProfile::Disabled,
        socket_mask: SocketMaskPolicy {
            mask_host_sockets,
            allow_sockets: Vec::new(),
        },
        undumpable: false,
        new_session: true,
    }
}

/// A minimal Engine-kind profile with the given ordered mounts. The caller
/// must include a writable mount (RwBind/Tmpfs) when planning through
/// [`BwrapBackend`], which requires at least one writable root.
fn r4_engine_profile(
    name: &str,
    mounts: Vec<MountSpec>,
    isolation: IsolationPolicy,
) -> SandboxProfile {
    SandboxProfile {
        kind: SandboxKind::Engine {
            engine_id: "codex".to_string(),
        },
        name: name.to_string(),
        workdir: None,
        mounts,
        env: EnvPolicy::default(),
        isolation,
        limits: ResourceLimits::default(),
        command: vec!["/bin/true".to_string()],
    }
}

#[test]
fn r4_p1_1_symlink_alias_anchor_over_parent_bind_rejected() {
    // Mandated R4 P1-1 case 1: a Symlink alias `/mnt/r -> /run` emitted
    // first, then a generic bind onto the alias's PARENT anchor `/mnt`, must
    // fail the sequential layout state machine: the later bind stacks over
    // the earlier alias whose target reaches the protected `/run` root.
    let profile = r4_engine_profile(
        "r4-p1-1-alias-anchor",
        vec![
            MountSpec::Symlink {
                target: PathBuf::from("/run"),
                link: PathBuf::from("/mnt/r"),
            },
            MountSpec::RoBind {
                src: PathBuf::from("/opt/ok"),
                dst: PathBuf::from("/mnt"),
            },
            // Writable-root requirement only; emitted after the two mounts
            // under test so it is not part of their preceding state.
            MountSpec::Tmpfs {
                dst: PathBuf::from("/tmp/r4-p1-1-alias-writable"),
                size_bytes: None,
            },
        ],
        r4_isolation(false, NetworkPolicy::LoopbackOnly),
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("bind over a protected Symlink alias anchor must fail");
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("Symlink alias"), "{message}");
    assert!(message.contains("stacks over the earlier"), "{message}");
    assert!(
        message.contains("/mnt/r") && message.contains("/run"),
        "{message}"
    );
}

#[test]
fn r4_p1_1_var_source_after_var_run_shield_rejected() {
    // Mandated R4 P1-1 case 2: a `/var/run` Tmpfs shield emitted first, then
    // a bind whose SOURCE is the ancestor `/var` (re-exposing the shielded
    // runtime tree at `/opt/leaked_var`) must fail the source directional
    // check against the earlier shield.
    let profile = r4_engine_profile(
        "r4-p1-1-var-source",
        vec![
            MountSpec::Tmpfs {
                dst: PathBuf::from("/var/run"),
                size_bytes: None,
            },
            MountSpec::RoBind {
                src: PathBuf::from("/var"),
                dst: PathBuf::from("/opt/leaked_var"),
            },
        ],
        r4_isolation(false, NetworkPolicy::LoopbackOnly),
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("binding an ancestor of an earlier Tmpfs shield must fail");
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");
    let message = err.to_string();
    assert!(
        message.contains("ancestor of the earlier Tmpfs shield"),
        "{message}"
    );
    assert!(
        message.contains("/var/run") && message.contains("/var"),
        "{message}"
    );
}

#[cfg(unix)]
#[test]
fn r4_p1_2_kernel_order_symlink_expands_before_parent_components() {
    use spawn_sandbox::profile::resolve_symlink_target_kernel_order;

    let root = r2_scratch("r4-p1-2-kernel-order");
    // `sublink` is a symlink to the deeper real directory `deep/a/b`.
    std::fs::create_dir_all(root.join("deep/a/b")).expect("deep/a/b fixture");
    std::os::unix::fs::symlink(Path::new("deep/a/b"), root.join("sublink"))
        .expect("sublink -> deep/a/b");

    // Kernel path resolution expands `sublink` to `deep/a/b` AT that step
    // before applying the two trailing `..`, yielding `<root>/deep/etc`.
    // A lexical-only collapse would apply `..` to the unexpanded spelling
    // and land outside the scratch root.
    let resolved =
        resolve_symlink_target_kernel_order(&root.join("alias"), Path::new("sublink/../../etc"))
            .expect("kernel-order symlink resolution");
    assert_eq!(resolved, root.join("deep/etc"));

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r4_p1_2_mutated_gate_bind_with_credential_entries_rejected() {
    // A GateBuild-kind literal (or a preset mutated after construction)
    // carrying a caller scratch RwBind that contains a known credential
    // entry must be rejected by the FINAL mount-stream credential re-audit,
    // even with host socket masking disabled.
    for entry in [".pgpass", ".claude.json"] {
        let label = format!("r4-p1-2-mut-{entry}");
        let root = r2_scratch(&label);
        std::fs::write(root.join(entry), b"credential-material").expect("plant credential");
        let profile = SandboxProfile {
            kind: SandboxKind::GateBuild,
            name: label.clone(),
            workdir: None,
            mounts: vec![MountSpec::RwBind {
                src: root.to_path_buf(),
                dst: root.to_path_buf(),
            }],
            env: EnvPolicy::default(),
            isolation: gate_isolation(true),
            limits: ResourceLimits::default(),
            command: vec!["/bin/true".to_string()],
        };
        let err = BwrapBackend::default()
            .plan(&profile)
            .expect_err(&format!("gate bind containing {entry} must be rejected"));
        assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");
        let message = err.to_string();
        assert!(
            message.contains(entry),
            "error must name {entry}: {message}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(unix)]
#[test]
fn r4_p1_2_credential_planted_after_plan_fails_verify_and_prepare() {
    // Plan a clean GateBuild scratch tree with socket masking on: the plan
    // records one `is_gate` AuditedDir. Planting a credential entry AFTER
    // planning must make both `verify_pinned_mounts` and `prepare_launch`
    // fail closed with the post-planning credential diagnostic.
    let root = r2_scratch("r4-p1-2-rescan");
    let profile = SandboxProfile {
        kind: SandboxKind::GateBuild,
        name: "r4-p1-2-rescan".to_string(),
        workdir: None,
        mounts: vec![MountSpec::RwBind {
            src: root.to_path_buf(),
            dst: root.to_path_buf(),
        }],
        env: EnvPolicy::default(),
        isolation: gate_isolation(true),
        limits: ResourceLimits::default(),
        command: vec!["/bin/true".to_string()],
    };
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("clean gate scratch tree plans with one audited dir");
    assert_eq!(plan.audited_dirs.len(), 1, "{:?}", plan.audited_dirs);
    assert!(plan.audited_dirs[0].is_gate);
    assert!(plan.audited_dirs[0].known_sockets.is_empty());

    let planted = root.join(".git-credentials");
    std::fs::write(&planted, b"https://user:secret@example.com\n")
        .expect("plant post-plan credential");

    let verify_err = plan
        .verify_pinned_mounts()
        .expect_err("post-plan credential must fail verification");
    assert!(
        matches!(verify_err, SandboxError::InvalidPath { .. }),
        "{verify_err:?}"
    );
    let verify_msg = verify_err.to_string();
    assert!(verify_msg.contains(".git-credentials"), "{verify_msg}");
    assert!(verify_msg.contains("after planning"), "{verify_msg}");

    let prepare_err = plan
        .prepare_launch()
        .expect_err("prepare_launch must re-run the credential rescan");
    let prepare_msg = prepare_err.to_string();
    assert!(prepare_msg.contains(".git-credentials"), "{prepare_msg}");
    assert!(prepare_msg.contains("after planning"), "{prepare_msg}");

    let _ = std::fs::remove_file(&planted);
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r4_p1_3_regular_file_generic_bind_records_regular_file_and_verifies() {
    // R5 P1-4 contract (supersedes the R4 "no AuditedDir" expectation): a
    // generic bind whose source is an ordinary regular file is classified with
    // symlink_metadata and now gets a rich `AuditedSourceKind::RegularFile`
    // record carrying its pinned (dev, ino); `verify_pinned_mounts` accepts
    // the unchanged file and the argv still carries the plain path triple when
    // the plan is built through `build_command` (FD rewriting only happens in
    // `prepare_launch` for MaskFile pins).
    use std::os::unix::fs::MetadataExt;

    let root = r2_scratch("r4-p1-3-regular-file");
    let file = root.join("notes.txt");
    std::fs::write(&file, b"ordinary build notes\n").expect("write regular file");
    std::fs::set_permissions(&file, PermissionsExt::from_mode(0o644)).expect("chmod file");
    let meta = std::fs::symlink_metadata(&file).expect("lstat regular file");

    let profile = r4_engine_profile(
        "r4-p1-3-regular-file",
        vec![
            MountSpec::Tmpfs {
                dst: PathBuf::from("/tmp/r4-p1-3-file-shield"),
                size_bytes: None,
            },
            MountSpec::RoBind {
                src: file.clone(),
                dst: PathBuf::from("/home/owner/notes.txt"),
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("regular-file generic bind is accepted");
    assert_eq!(plan.audited_dirs.len(), 1, "{:?}", plan.audited_dirs);
    let record = &plan.audited_dirs[0];
    assert_eq!(record.src, file);
    assert_eq!(record.dst, PathBuf::from("/home/owner/notes.txt"));
    assert!(!record.is_gate);
    match &record.kind {
        AuditedSourceKind::RegularFile { dev, ino } => {
            assert_eq!(*dev, meta.dev());
            assert_eq!(*ino, meta.ino());
        }
        other => panic!("expected RegularFile record, got {other:?}"),
    }
    assert_eq!(record.dev, meta.dev());
    assert_eq!(record.ino, meta.ino());
    plan.verify_pinned_mounts()
        .expect("unchanged regular-file record verifies");
    assert!(
        plan.argv.windows(3).any(|w| {
            w[0] == OsStr::new("--ro-bind")
                && w[1] == file.as_os_str()
                && w[2] == OsStr::new("/home/owner/notes.txt")
        }),
        "the regular file bind must be emitted: {:?}",
        plan.argv
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// Restore a directory's permissions on drop so a panic in a permission
/// fixture cannot leave an unreadable/locked scratch tree behind.
struct R4RestoreMode {
    path: PathBuf,
    mode: u32,
}

impl Drop for R4RestoreMode {
    fn drop(&mut self) {
        let _ = std::fs::set_permissions(&self.path, PermissionsExt::from_mode(self.mode));
    }
}

#[cfg(unix)]
#[test]
fn r4_p1_3_searchable_unreadable_0111_dir_outside_etc_fails_closed() {
    // Outside an /etc subtree, a directory that is searchable (0111: execute
    // but no read) makes read_dir fail with EACCES while entries could hide
    // sockets; the audit must fail closed with the permission diagnostic.
    let root = r2_scratch("r4-p1-3-0111-outside-etc");
    let locked = root.join("locked");
    std::fs::create_dir_all(&locked).expect("locked dir");
    std::fs::set_permissions(&locked, PermissionsExt::from_mode(0o111)).expect("chmod 0111");
    let restore = R4RestoreMode {
        path: locked.clone(),
        mode: 0o700,
    };

    let profile = r4_engine_profile(
        "r4-p1-3-0111",
        vec![MountSpec::RwBind {
            src: root.to_path_buf(),
            dst: root.to_path_buf(),
        }],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("searchable-but-unreadable tree outside /etc must fail closed");
    assert!(matches!(err, SandboxError::BackendValidation(_)), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("permission denied"), "{message}");
    assert!(message.contains("locked"), "{message}");

    // Explicit cleanup after the guard restores the mode.
    drop(restore);
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r4_p1_3_inherited_network_with_socket_mask_rejected() {
    // mask_host_sockets cannot combine with NetworkPolicy::Inherited: host
    // ABSTRACT Unix sockets stay reachable through the shared netns and no
    // mount audit can cover them.
    let root = r2_scratch("r4-p1-3-inherited");
    let profile = r4_engine_profile(
        "r4-p1-3-inherited",
        vec![MountSpec::RwBind {
            src: root.to_path_buf(),
            dst: root.to_path_buf(),
        }],
        r4_isolation(true, NetworkPolicy::Inherited),
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("mask + inherited network must be rejected");
    assert!(matches!(err, SandboxError::UnsupportedOnHost(_)), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("abstract"), "{message}");
    assert!(message.contains("mask_host_sockets"), "{message}");
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r4_p1_3_allowlisted_socket_inside_generic_tree_is_still_rejected() {
    // The allow_sockets list only adjudicates explicit UnixSocketBind pins.
    // A live socket discovered inside a generic directory bind is never
    // allow-bypassed; it needs a later cover or a typed pinned bind.
    let root = r2_scratch("r4-p1-3-allow-generic");
    let sock_dir = root.join("sockets");
    std::fs::create_dir_all(&sock_dir).expect("socket dir");
    let socket_path = sock_dir.join("pg.sock");
    let listener = r2_bind_short_socket(&socket_path);

    let mut isolation = r4_isolation(true, NetworkPolicy::LoopbackOnly);
    isolation.socket_mask.allow_sockets = vec![socket_path.clone()];
    let profile = r4_engine_profile(
        "r4-p1-3-allow-generic",
        vec![MountSpec::RwBind {
            src: root.to_path_buf(),
            dst: root.to_path_buf(),
        }],
        isolation,
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("allow list must not bypass sockets in generic trees");
    assert!(matches!(err, SandboxError::BackendValidation(_)), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("pg.sock"), "{message}");
    assert!(message.contains("generic mounted tree"), "{message}");

    drop(listener);
    let _ = std::fs::remove_file(&socket_path);
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r4_p1_3_new_socket_after_plan_caught_by_prepare_launch() {
    // A socket node created in an audited tree AFTER planning is absent from
    // the recorded known_sockets; prepare_launch's re-walk must refuse.
    let root = r2_scratch("r4-p1-3-new-socket");
    let profile = SandboxProfile {
        kind: SandboxKind::GateScenario,
        name: "r4-p1-3-new-socket".to_string(),
        workdir: None,
        mounts: vec![MountSpec::RwBind {
            src: root.to_path_buf(),
            dst: root.to_path_buf(),
        }],
        env: EnvPolicy::default(),
        isolation: gate_isolation(true),
        limits: ResourceLimits::default(),
        command: vec!["/bin/true".to_string()],
    };
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("clean tree plans before the socket appears");
    assert_eq!(plan.audited_dirs.len(), 1);

    let new_socket = root.join("new.sock");
    let listener = r2_bind_short_socket(&new_socket);
    let err = plan
        .prepare_launch()
        .expect_err("a newly appeared socket must abort launch");
    assert!(matches!(err, SandboxError::BackendValidation(_)), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("new Unix socket"), "{message}");
    assert!(message.contains("new.sock"), "{message}");
    assert!(message.contains("after planning"), "{message}");

    drop(listener);
    let _ = std::fs::remove_file(&new_socket);
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r4_p1_4_prepare_launch_opens_mask_fds_and_preserves_identity() {
    use std::os::unix::fs::MetadataExt;

    // The R4 P1-4 contract (updated by Codex R11 F1/F3): the host engine-view
    // path and the unified backend share verify_pinned_mounts_list +
    // PreparedLaunch. prepare_launch re-opens every MaskFile source
    // read-only with O_NOFOLLOW|O_CLOEXEC, fstat's the open descriptor
    // against the planned identity and the empty-0444 contract, then DROPS
    // the verification File — the parent retains zero mask FDs. The slot is
    // spliced to the child-side descriptor form referencing the ordinal-0
    // trampoline fd 3, and the spawned command is the trusted absolute
    // Perl/Python interpreter running the prescribed fd-synthesis script;
    // the bare default `bwrap` word is resolved through the defpath (or maps
    // to an empty 127-program when no system bwrap exists).
    let mask = TempMaskFile::new();
    let secret_dst = PathBuf::from("/home/owner/.secret-r4");
    let profile = SandboxProfile::engine_view(
        "codex",
        Path::new("/tmp/ws/worker-r4"),
        &[],
        &[(mask.path().to_path_buf(), secret_dst.clone())],
        vec!["codex".into()],
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("engine view plan carries the MaskFile pin");
    assert_eq!(plan.pinned_mounts.len(), 1);
    let pin = &plan.pinned_mounts[0];
    assert_eq!(pin.kind, PinnedMountKind::MaskFile);
    assert_eq!(pin.src, mask.path());
    assert_eq!(pin.dst, secret_dst);

    let live_meta = std::fs::symlink_metadata(mask.path()).expect("lstat mask file");
    assert_eq!(pin.dev, live_meta.dev());
    assert_eq!(pin.ino, live_meta.ino());
    assert_eq!(pin.uid, live_meta.uid());
    assert_eq!(pin.mode, live_meta.mode());
    assert_eq!(pin.mode & 0o7777, 0o444);
    assert_eq!(live_meta.len(), 0);

    let prepared = plan
        .prepare_launch()
        .expect("prepare_launch verifies pins and splices the mask slot");
    assert_eq!(prepared.pinned_mask_count(), 1);
    // Codex R11 F3: the parent-facing PreparedLaunch.program() stays the
    // planned native word (`bwrap`, as configured on the default backend);
    // the TRAMPOLINE's target-program argument is the resolved absolute word
    // through the validated (empty) plan env's defpath, or an EMPTY path when
    // no `/bin/bwrap`/`/usr/bin/bwrap` exists (the prescribed script then
    // exits 127 instead of probing the ambient PATH).
    assert_eq!(prepared.program(), Path::new("bwrap"));
    let command = prepared.command();
    let (tramp_kind, script, _esc_prefix, k_arg, tramp_prog) = r11_trampoline_parts(&prepared);
    assert_eq!(k_arg, "1");
    r11_assert_trampoline_script(&tramp_kind, &script);
    let expected_tramp_prog = r11_resolve_defpath_word("bwrap").unwrap_or_default();
    assert_eq!(
        tramp_prog, expected_tramp_prog,
        "bare `bwrap` with an empty plan env must map through the /bin:/usr/bin \
         defpath (or to the empty 127-program when absent); got {tramp_prog:?}"
    );
    if expected_tramp_prog.as_os_str().is_empty() {
        eprintln!(
            "R4_P1_4_F3_EMPTY_PROG: no defpath bwrap on this host; the trampoline \
             receives an empty program and would exit 127 (prepare_launch still Ok)"
        );
    }

    // The native target argv (plan coordinates) carries the rewritten
    // descriptor-passing five-token slot with the ordinal-0 fd token "3".
    let target_args = os_strings(prepared.target_args());
    assert!(
        target_args.windows(5).any(|w| {
            w[0] == "--perms"
                && w[1] == "0444"
                && w[2] == "--ro-bind-data"
                && w[3] == "3"
                && w[4] == secret_dst.to_string_lossy().as_ref()
        }),
        "target argv must carry the ro-bind-data ordinal-fd slot: {target_args:?}"
    );
    // The old path triple must no longer be present for this mask slot.
    assert!(
        !target_args.windows(3).any(|w| {
            w[0] == "--ro-bind"
                && w[1] == mask.path().to_string_lossy().as_ref()
                && w[2] == secret_dst.to_string_lossy().as_ref()
        }),
        "the mask path triple must be rewritten to ro-bind-data: {target_args:?}"
    );
    // prepare_launch applies env_clear plus the plan env; this plan has no
    // cgroup wrapper so the plan env map is empty and the Command carries
    // no explicit environment entries.
    let command_envs: Vec<(OsString, Option<OsString>)> = command
        .get_envs()
        .map(|(key, value)| (key.to_owned(), value.map(OsStr::to_owned)))
        .collect();
    assert!(
        command_envs.is_empty(),
        "cleared command with empty plan env must carry no vars: {command_envs:?}"
    );
}

/// Build an Engine-kind profile with a scratch RwBind and the given env
/// policy; `pids_limit` requests a cgroup v2 plan (TasksMax) so the
/// systemd-run wrapper and outer env tier are compiled.
fn r4_systemd_profile(root: &Path, env: EnvPolicy, pids_limit: bool) -> SandboxProfile {
    SandboxProfile {
        kind: SandboxKind::Engine {
            engine_id: "codex".to_string(),
        },
        name: "r4-p2-2-systemd".to_string(),
        workdir: None,
        mounts: vec![MountSpec::RwBind {
            src: root.to_path_buf(),
            dst: root.to_path_buf(),
        }],
        env,
        isolation: r4_isolation(false, NetworkPolicy::LoopbackOnly),
        limits: if pids_limit {
            ResourceLimits {
                pids_max: Some(128),
                ..ResourceLimits::default()
            }
        } else {
            ResourceLimits::default()
        },
        command: vec!["/bin/true".to_string()],
    }
}

/// Build the allowlisted environment handed to the outer `systemd-run --user`
/// launcher, its capability probe, and the best-effort unit stop helper
/// (Codex R10 F5).
///
/// The session bus coordinates are derived from the CURRENT user/session
/// instead of a hardcoded `/run/user/1000`:
/// * `XDG_RUNTIME_DIR` is the process env value when non-empty, else
///   `/run/user/<uid>` with the real uid from rustix (already a Unix
///   dependency of `spawn-sandbox`);
/// * `DBUS_SESSION_BUS_ADDRESS` is the process env value when non-empty,
///   else `unix:path=<xdg-runtime-dir>/bus`;
/// * `PATH` is the process env value when non-empty, else the deterministic
///   `/usr/local/bin:/usr/bin:/bin`.
///
/// Every caller threads the returned map into BOTH the capability probe
/// `Command` and `r5_best_effort_stop_user_unit` (and into
/// `BwrapBackend::with_systemd_user_env`) so probe, plan, launch, and cleanup
/// all see identical bus env.
#[allow(clippy::disallowed_methods)] // test-only session fixture; the guard bans env reads in production code
fn r4_systemd_user_env() -> BTreeMap<String, OsString> {
    #[cfg(unix)]
    let uid = rustix::process::getuid().as_raw();
    #[cfg(not(unix))]
    let uid = 0u32;
    let xdg_runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| OsString::from(format!("/run/user/{uid}")));
    let dbus_session_bus_address = std::env::var_os("DBUS_SESSION_BUS_ADDRESS")
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| {
            let mut address = OsString::from("unix:path=");
            address.push(&xdg_runtime_dir);
            address.push("/bus");
            address
        });
    let path = std::env::var_os("PATH")
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| OsString::from("/usr/local/bin:/usr/bin:/bin"));
    BTreeMap::from([
        ("XDG_RUNTIME_DIR".to_string(), xdg_runtime_dir),
        (
            "DBUS_SESSION_BUS_ADDRESS".to_string(),
            dbus_session_bus_address,
        ),
        ("PATH".to_string(), path),
    ])
}

#[test]
fn r4_p2_2_systemd_user_env_reaches_outer_only_and_inner_bus_unset() {
    let root = r2_scratch("r4-p2-2-outer");
    let user_env = r4_systemd_user_env();
    let backend = BwrapBackend::default().with_systemd_user_env(user_env.clone());
    let plan = backend
        .plan(&r4_systemd_profile(&root, EnvPolicy::default(), true))
        .expect("a pids limit compiles the systemd-run scope wrapper");

    // Codex R6 P2-1 / R11 F7: the wrapper resolves the bare `systemd-run`
    // word through the plan env's EXPLICIT PATH to the canonical executable
    // so the capability probe and the spawned Command share one inode.
    // Assert canonical identity against a test-side PATH walk of `plan.env`
    // (alias-tolerant: no basename equality).
    let expected_program = r11_resolve_bare_systemd_run_in_env(&plan.env)
        .expect("the user env PATH must name an executable systemd-run on this host");
    assert_eq!(plan.program, expected_program);
    assert!(plan.program.is_absolute());
    assert_eq!(
        plan.env, user_env,
        "the bus env reaches only the outer launcher"
    );
    assert!(argv_has(&plan.argv, "--user"));
    assert!(argv_has(&plan.argv, "--scope"));
    assert!(
        pair_index(&plan.argv, "--unsetenv", "XDG_RUNTIME_DIR").is_some(),
        "inner bwrap must unset XDG_RUNTIME_DIR: {:?}",
        plan.argv
    );
    assert!(
        pair_index(&plan.argv, "--unsetenv", "DBUS_SESSION_BUS_ADDRESS").is_some(),
        "inner bwrap must unset DBUS_SESSION_BUS_ADDRESS: {:?}",
        plan.argv
    );
    // The outer-only values must not be emitted as inner --setenv words.
    assert!(
        !plan
            .argv
            .windows(2)
            .any(|w| w[0] == OsStr::new("--setenv") && w[1] == OsStr::new("XDG_RUNTIME_DIR")),
        "XDG_RUNTIME_DIR must not be set inside the workload"
    );
    assert!(
        !plan
            .argv
            .windows(2)
            .any(|w| w[0] == OsStr::new("--setenv")
                && w[1] == OsStr::new("DBUS_SESSION_BUS_ADDRESS")),
        "DBUS address must not be set inside the workload"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r4_p2_2_no_cgroup_plan_env_empty_and_no_bus_auto_unset() {
    let root = r2_scratch("r4-p2-2-none");
    let backend = BwrapBackend::default().with_systemd_user_env(r4_systemd_user_env());
    let plan = backend
        .plan(&r4_systemd_profile(&root, EnvPolicy::default(), false))
        .expect("plain bwrap plan without cgroup limits");

    assert_eq!(plan.program, PathBuf::from("bwrap"));
    assert!(
        plan.env.is_empty(),
        "the systemd user env map is only attached to a cgroup wrapper plan"
    );
    assert!(pair_index(&plan.argv, "--unsetenv", "XDG_RUNTIME_DIR").is_none());
    assert!(pair_index(&plan.argv, "--unsetenv", "DBUS_SESSION_BUS_ADDRESS").is_none());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r4_p2_2_clear_env_emits_clearenv_and_skips_auto_unset() {
    let root = r2_scratch("r4-p2-2-clear");
    let env = EnvPolicy {
        clear_env: true,
        ..EnvPolicy::default()
    };
    let backend = BwrapBackend::default().with_systemd_user_env(r4_systemd_user_env());
    let plan = backend
        .plan(&r4_systemd_profile(&root, env, true))
        .expect("clearenv profile with cgroup wrapper");

    assert!(argv_has(&plan.argv, "--clearenv"), "{:?}", plan.argv);
    assert!(pair_index(&plan.argv, "--unsetenv", "XDG_RUNTIME_DIR").is_none());
    assert!(pair_index(&plan.argv, "--unsetenv", "DBUS_SESSION_BUS_ADDRESS").is_none());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r4_p2_2_explicit_vars_suppress_auto_unset_for_that_key() {
    let root = r2_scratch("r4-p2-2-explicit");
    let mut env = EnvPolicy::default();
    env.vars.insert(
        "XDG_RUNTIME_DIR".to_string(),
        OsString::from("/run/user/1000-explicit"),
    );
    let backend = BwrapBackend::default().with_systemd_user_env(r4_systemd_user_env());
    let plan = backend
        .plan(&r4_systemd_profile(&root, env, true))
        .expect("explicit XDG var profile plans");

    assert!(
        triple_index(
            &plan.argv,
            "--setenv",
            "XDG_RUNTIME_DIR",
            "/run/user/1000-explicit"
        )
        .is_some(),
        "the explicit value must be emitted: {:?}",
        plan.argv
    );
    assert!(
        pair_index(&plan.argv, "--unsetenv", "XDG_RUNTIME_DIR").is_none(),
        "an explicit --setenv wins over the automatic bus unset"
    );
    assert!(
        pair_index(&plan.argv, "--unsetenv", "DBUS_SESSION_BUS_ADDRESS").is_some(),
        "the other bus key is still auto-unset"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r4_p2_2_systemd_user_env_rejects_disallowed_key_and_nul_value() {
    let root = r2_scratch("r4-p2-2-bad-env");

    let bad_key = BTreeMap::from([("EVIL_TOKEN".to_string(), OsString::from("x"))]);
    let backend = BwrapBackend::default().with_systemd_user_env(bad_key);
    let err = backend
        .plan(&r4_systemd_profile(&root, EnvPolicy::default(), true))
        .expect_err("a non-allowlisted systemd env key must be rejected");
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("not allowed"), "{message}");
    assert!(message.contains("EVIL_TOKEN"), "{message}");

    let nul_value = BTreeMap::from([(
        "PATH".to_string(),
        OsString::from_vec(b"/usr/bin\x00evil".to_vec()),
    )]);
    let backend = BwrapBackend::default().with_systemd_user_env(nul_value);
    let err = backend
        .plan(&r4_systemd_profile(&root, EnvPolicy::default(), true))
        .expect_err("a NUL-containing systemd env value must be rejected");
    assert!(matches!(err, SandboxError::SecretEnvLeak { .. }), "{err:?}");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r4_p2_3_gate_build_preserves_non_utf8_rustup_home_bytes() {
    // P2-3: a rustup home whose directory name contains raw non-UTF-8 bytes
    // must survive gate_build validation and reach the native argv
    // `--setenv RUSTUP_HOME <raw bytes>` unchanged (no lossy String round
    // trip). The bind itself is a descendant of the `/tmp` shield, which is
    // the intended stacked sub-path shape.
    let root = r2_scratch("r4-p2-3-raw-rustup");
    let raw_name = OsString::from_vec(b"rustup-\xff".to_vec());
    let raw_rustup = root.join(PathBuf::from(raw_name));
    std::fs::create_dir_all(&raw_rustup).expect("raw-byte rustup home directory");
    // Controlled synthetic FHS roots keep the recursive audit host-independent;
    // the raw-byte rustup coordinate under test is unchanged.
    let fhs = SynthFhs::fresh("r4-p2-3-fhs");

    let profile = SandboxProfile::gate_build_with_fhs(
        &fhs.roots(),
        Path::new("/tmp/gate/candidate"),
        Path::new("/home/owner"),
        &[],
        Path::new("/home/owner/.cargo/registry"),
        &raw_rustup,
        vec!["cargo".into(), "test".into()],
    )
    .expect("gate_build accepts the raw-byte rustup home");

    let profile_value = profile
        .env
        .vars
        .get("RUSTUP_HOME")
        .expect("RUSTUP_HOME is populated");
    assert_eq!(
        profile_value.as_os_str().as_encoded_bytes(),
        raw_rustup.as_os_str().as_encoded_bytes()
    );

    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("gate plan with the raw-byte rustup home");
    let setenv_window = plan
        .argv
        .windows(3)
        .find(|w| w[0] == OsStr::new("--setenv") && w[1] == OsStr::new("RUSTUP_HOME"))
        .expect("RUSTUP_HOME --setenv window in argv");
    assert_eq!(
        setenv_window[2].as_os_str().as_encoded_bytes(),
        raw_rustup.as_os_str().as_encoded_bytes(),
        "raw RUSTUP_HOME bytes must reach the OsString argv unchanged"
    );

    let _ = std::fs::remove_dir_all(&root);
}

// ===========================================================================
// Codex High R5 regression tests (PR #410 / issue #388).
//
// Every finding P1-1..P1-6 and P2-1..P2-6 has at least one `r5_*` test here;
// the host-side `BwrapView::prepare_launch` real-exec counterpart lives in
// `crates/spawn-host/src/engine_view/tests/engines.rs`.
// ===========================================================================

/// Resolve a real executable `bwrap` for the R5 execution tests.
///
/// Resolution order: `SPAWN_R5_BWRAP` (explicit override), the Codex-bundled
/// bwrap installed on the n252 verification host, then a `PATH` lookup.
/// Returns `None` only on hosts that genuinely have no bwrap; callers then
/// skip the real-exec assertion (on n252 the hard assertions always run).
// Test-only capability resolution intentionally reads override/PATH env vars;
// the workspace disallowed-methods policy targets production config boundaries.
#[allow(clippy::disallowed_methods)]
fn r5_resolve_bwrap() -> Option<PathBuf> {
    #[cfg(unix)]
    fn executable(path: &Path) -> bool {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path)
            .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    fn executable(path: &Path) -> bool {
        path.is_file()
    }

    if let Ok(custom) = std::env::var("SPAWN_R5_BWRAP") {
        let candidate = PathBuf::from(custom);
        if executable(&candidate) {
            return Some(candidate);
        }
    }
    let codex_bwrap = PathBuf::from("/home/tiger/.local/bin/bwrap");
    if executable(&codex_bwrap) {
        return Some(codex_bwrap);
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in path_env.split(':') {
            if dir.is_empty() {
                continue;
            }
            let candidate = PathBuf::from(dir).join("bwrap");
            if executable(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Resolve a real `systemd-run` for the R5 P1-1 systemd FD-inheritance
/// regression. Honors `SPAWN_R5_SYSTEMD_RUN`, then the standard path, then
/// `PATH`. Returns `None` on non-Linux or when no executable is present.
#[cfg(unix)]
#[allow(clippy::disallowed_methods)] // test-only capability/override resolution
fn r5_resolve_systemd_run() -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    fn executable(path: &Path) -> bool {
        std::fs::metadata(path)
            .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
    }
    if let Ok(custom) = std::env::var("SPAWN_R5_SYSTEMD_RUN") {
        let candidate = PathBuf::from(custom);
        if executable(&candidate) {
            return Some(candidate);
        }
    }
    let standard = PathBuf::from("/usr/bin/systemd-run");
    if executable(&standard) {
        return Some(standard);
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in path_env.split(':') {
            if dir.is_empty() {
                continue;
            }
            let candidate = PathBuf::from(dir).join("systemd-run");
            if executable(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Best-effort `systemctl --user stop <unit>` for R5 systemd probe units.
///
/// Codex R10 F5: the stop command runs with the SAME cleared allowlisted
/// session env as the capability probe and the launched scope (the
/// `XDG_RUNTIME_DIR`/`DBUS_SESSION_BUS_ADDRESS` map), so cleanup reaches the
/// same user bus even when the test process ambient env differs.
#[cfg(unix)]
fn r5_best_effort_stop_user_unit(
    systemd_run: &Path,
    unit: &str,
    user_env: &BTreeMap<String, OsString>,
) {
    let systemctl = systemd_run
        .parent()
        .map(|dir| dir.join("systemctl"))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from("systemctl"));
    let _ = std::process::Command::new(systemctl)
        .args(["--user", "stop", unit])
        .env_clear()
        .envs(user_env.iter())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

/// Unique nonce for one R5 execution run (marker strings must not collide
/// across parallel test threads or repeated runs).
fn r5_nonce(label: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!(
        "{label}-{}-{}-{}",
        std::process::id(),
        nanos,
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

#[cfg(unix)]
#[test]
#[allow(clippy::too_many_lines)] // end-to-end FD-pin proof: plan, tamper, real bwrap exec, assertions
fn r5_p1_1_prepared_launch_ro_bind_data_survives_host_path_replace() {
    // Codex R5 P1-1 flagship (updated Codex R11 F1): through the REAL bwrap
    // binary, a mask pin compiled by `ExecutionPlan::prepare_launch` is
    // mounted via `--perms 0444 --ro-bind-data 3 <dst>` from the R11 trusted
    // Perl/Python trampoline's ordinal-0 fd 3 synthesized to `/dev/null` (the
    // MaskFile contract is an empty 0444 regular file, so the materialized
    // mask is byte-identical). The parent holds no mask FD. AFTER
    // prepare_launch returns we unlink the host mask path and replace it with
    // a non-empty secret marker; the sandbox must still see the empty 0444
    // mask, and the post-replace `verify_pinned_mounts` must detect the swap.
    let Some(bwrap) = r5_bwrap_or_skip("R5_P1_1") else {
        return;
    };
    eprintln!("R5_P1_1_REAL_BWRAP={}", bwrap.display());

    let mask = TempMaskFile::new();
    let nonce = r5_nonce("p11");
    let marker = format!("R5-SECRET-REPLACEMENT-{nonce}\n");

    let workload = format!(
        "echo R5_PIN_NONCE={nonce}; \
         /usr/bin/stat -c 'mode=%a size=%s type=%F' /mask; \
         echo BYTES:; /bin/cat /mask | /usr/bin/wc -c; \
         if /bin/sh -c 'echo write-probe > /mask' 2>/dev/null; \
         then echo WRITE=OK_BAD; else echo WRITE=DENIED; fi"
    );
    let mut mounts = r5_real_fhs_mounts();
    mounts.push(MountSpec::Tmpfs {
        dst: PathBuf::from("/tmp"),
        size_bytes: None,
    });
    mounts.push(MountSpec::MaskFile {
        empty_file: mask.path().to_path_buf(),
        dst: PathBuf::from("/mask"),
    });
    let profile = SandboxProfile {
        kind: SandboxKind::Engine {
            engine_id: "codex".to_string(),
        },
        name: "r5-p1-1-fd-pin".to_string(),
        workdir: None,
        mounts,
        env: EnvPolicy::default(),
        isolation: r4_isolation(false, NetworkPolicy::Inherited),
        limits: ResourceLimits::default(),
        command: vec!["/bin/sh".to_string(), "-c".to_string(), workload],
    };
    let backend = BwrapBackend {
        bwrap_program: bwrap.clone(),
        ..BwrapBackend::default()
    };
    let plan = backend
        .plan(&profile)
        .expect("r5 p1-1 flagship plan compiles");
    assert_eq!(plan.program, bwrap);
    assert_eq!(plan.pinned_mounts.len(), 1);
    assert!(
        plan.audited_dirs.is_empty(),
        "socket masking is off for this profile, so no audited records: {:?}",
        plan.audited_dirs
    );
    let pin = &plan.pinned_mounts[0];
    assert_eq!(pin.kind, PinnedMountKind::MaskFile);
    assert_eq!(pin.dst, PathBuf::from("/mask"));

    // Codex R11 F1: prepare_launch verifies the pin and opens its own
    // O_RDONLY|O_NOFOLLOW|O_CLOEXEC verification FD (fstat/identity/0444/
    // empty contract) then drops it; the parent retains no mask FD. The slot
    // is rewritten to `--perms 0444 --ro-bind-data 3 <dst>` and the spawned
    // command is the trusted absolute Perl/Python trampoline whose script
    // synthesizes ordinal fd 3 -> /dev/null.
    let prepared = plan
        .prepare_launch()
        .expect("prepare_launch verifies and splices the mask slot");
    assert_eq!(prepared.pinned_mask_count(), 1);
    let (tramp_kind, tramp_script, _esc, k_arg, tramp_prog) = r11_trampoline_parts(&prepared);
    assert_eq!(k_arg, "1");
    assert_eq!(tramp_prog.as_os_str(), bwrap.as_os_str());
    r11_assert_trampoline_script(&tramp_kind, &tramp_script);
    // Coordinates live in target_args (the spliced native argv); the same
    // window is appended after the trampoline prefix in command args.
    let args: Vec<OsString> = prepared.target_args().to_vec();
    let fd_window = find_ro_bind_data_window(&args, "/mask")
        .expect("rewritten --perms 0444 --ro-bind-data <fd> /mask slot");
    let pinned_fd_token = fd_window[3].clone();
    assert_eq!(
        pinned_fd_token,
        OsStr::new("3"),
        "ordinal-0 trampoline fd 3"
    );
    eprintln!(
        "R5_P1_1_RO_BIND_DATA_FD={} trampoline={tramp_kind}",
        pinned_fd_token.to_string_lossy()
    );

    // Tamper the HOST path only after prepare_launch has completed. The
    // child mask is synthesized from /dev/null via the ordinal fd, so the
    // replacement cannot reach the sandbox; the post-replace verification
    // must still detect the swapped host identity.
    r5_replace_mask_marker(&mask, &marker);
    let recheck = plan.verify_pinned_mounts();
    assert!(
        recheck.is_err(),
        "post-replace identity re-verification must fail closed: {recheck:?}"
    );

    // `output()` attaches stdin=/dev/null and pipes stdout/stderr, then runs
    // the R11 trampoline chain: `<abs-perl> -e <script> <esc> 1 <bwrap> <spliced args>`
    // (or the Python `-I -S -c` mirror).
    let output = prepared
        .output()
        .expect("spawn the FD-pinned real bwrap workload");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    eprintln!("R5_P1_1_STDOUT_BEGIN\n{stdout}R5_P1_1_STDOUT_END");
    eprintln!("R5_P1_1_STDERR_BEGIN\n{stderr}R5_P1_1_STDERR_END");
    assert!(
        output.status.success(),
        "real bwrap workload must succeed; status={} stderr={stderr}",
        output.status
    );
    r5_assert_single_mask_proof(
        &stdout,
        &format!("R5_PIN_NONCE={nonce}"),
        "R5-SECRET-REPLACEMENT",
    );
    eprintln!(
        "R5_P1_1_REAL_BWRAP_PIN_PROOF_OK nonce={nonce} fd={}",
        pinned_fd_token.to_string_lossy()
    );
}

#[cfg(unix)]
#[test]
#[allow(clippy::too_many_lines)] // full systemd-scope + nested bwrap FD-pin chain with capability gate
fn r5_p1_1_systemd_scope_preserves_ro_bind_data_fd_real_exec() {
    // Codex R5 P1-1 item 5 empirical regression (n252 ships systemd 241);
    // Codex R9 F6 rework: a REAL cgroup-scoped plan compiled by
    // `BwrapBackend` (pids_max=64 -> `systemd-run --user --scope` wrapper)
    // carries the pinned mask FD through PreparedLaunch's CLOEXEC serialization
    // window to the nested bwrap, so `--perms 0444 --ro-bind-data <fd> /mask`
    // mounts the verified 0444 0-byte inode even after the host path is
    // unlinked and replaced. The test no longer extracts the bwrap Command
    // and hand-wraps a separate systemd-run (that would bypass the F6 window
    // and the encapsulated FD ownership); it spawns the production
    // `prepared.output()` chain directly. The bounded shell probe
    // (`/tmp/pr410-r5-emp/r5-sd-fd-probe.sh` case A2) proved the chain on
    // n252 and this test locks the behavior into the committed suite.

    let Some(bwrap) = r5_bwrap_or_skip("R5_P1_1_SD") else {
        return;
    };
    let Some(systemd_run) = r5_resolve_systemd_run() else {
        eprintln!("R5_P1_1_SD_SKIP: no executable systemd-run found");
        return;
    };
    eprintln!(
        "R5_P1_1_SD_REAL systemd_run={} bwrap={}",
        systemd_run.display(),
        bwrap.display()
    );

    // Codex R10 F5: one dynamic allowlisted session-env map is shared by the
    // capability probe, the plan/launch backend, and the cleanup stop helper.
    let user_env = r4_systemd_user_env();

    // Capability gate: a reachable user systemd bus is required. On hosts
    // without a user manager the chain is meaningless; skip cleanly.
    if !r5_user_systemd_capable(&systemd_run, &user_env, "R5_P1_1_SD", "pr410r5p11sdcap") {
        return;
    }

    let mask = TempMaskFile::new();
    let nonce = r5_nonce("p11sd");
    let marker = format!("R5-SD-SECRET-REPLACEMENT-{nonce}\n");

    let workload = format!(
        "echo R5_SD_PIN_NONCE={nonce}; \
         /usr/bin/stat -c 'mode=%a size=%s type=%F' /mask; \
         echo BYTES:; /bin/cat /mask | /usr/bin/wc -c; \
         if /bin/sh -c 'echo write-probe > /mask' 2>/dev/null; \
         then echo WRITE=OK_BAD; else echo WRITE=DENIED; fi"
    );
    let mut mounts = r5_real_fhs_mounts();
    mounts.push(MountSpec::Tmpfs {
        dst: PathBuf::from("/tmp"),
        size_bytes: None,
    });
    mounts.push(MountSpec::MaskFile {
        empty_file: mask.path().to_path_buf(),
        dst: PathBuf::from("/mask"),
    });
    let profile = SandboxProfile {
        kind: SandboxKind::Engine {
            engine_id: "codex".to_string(),
        },
        name: "r5-p1-1-sd-fd-pin".to_string(),
        workdir: None,
        mounts,
        env: EnvPolicy::default(),
        isolation: r4_isolation(false, NetworkPolicy::Inherited),
        // R9 F6: request a real cgroup v2 plan (TasksMax=64) so the planner
        // compiles the systemd-run --user --scope wrapper instead of the test
        // hand-building it. The workload spawns only a handful of short-lived
        // processes (stat/cat/wc/one write-probe shell), well under 64 tasks.
        limits: ResourceLimits {
            pids_max: Some(64),
            ..ResourceLimits::default()
        },
        command: vec!["/bin/sh".to_string(), "-c".to_string(), workload],
    };
    let backend = BwrapBackend {
        // Pin BOTH outer programs to the resolved absolute host binaries so
        // the R9 F3 / R10 F3 bare-scoped-launcher guard passes and the FD
        // hand-off is deterministic; the shared dynamic user env gives the
        // env-cleared outer systemd-run its XDG_RUNTIME_DIR / DBUS user-bus
        // address and PATH (the original map stays available for cleanup).
        bwrap_program: bwrap.clone(),
        systemd_run_program: systemd_run.clone(),
        ..BwrapBackend::default().with_systemd_user_env(user_env.clone())
    };
    let plan = backend
        .plan(&profile)
        .expect("r5 p1-1 systemd+cgroup plan compiles");
    assert_eq!(plan.pinned_mounts.len(), 1);
    assert!(
        plan.cgroup.is_some(),
        "pids_max=64 must compile a cgroup/systemd-scope plan"
    );
    assert!(
        plan.program.is_absolute(),
        "the outer systemd-run program must be resolved absolute: {}",
        plan.program.display()
    );
    // Codex R11 F7: canonical identity only — the configured stub/real binary
    // is canonicalized by the planner's multi-component resolver.
    assert_eq!(
        plan.program,
        std::fs::canonicalize(&systemd_run).unwrap_or_else(|_| systemd_run.clone()),
        "plan outer program must be the canonical configured systemd-run"
    );

    // prepare_launch verifies the pin (opening its own O_RDONLY|O_NOFOLLOW|
    // O_CLOEXEC verification FD and dropping it), remints the scope unit,
    // and rewrites the slot to --ro-bind-data referencing the per-ordinal
    // trampoline fd (Codex R11 F1: K=1 -> fd 3 synthesized by the trusted
    // Perl interpreter; the parent retains no mask FD).
    let prepared = plan
        .prepare_launch()
        .expect("prepare_launch verifies and splices the mask slot");
    assert_eq!(prepared.pinned_mask_count(), 1);
    // Codex R11 F1: the production command is the trusted absolute Perl/Python
    // trampoline with k=1 and the canonical systemd-run as its target program.
    let (tramp_kind, tramp_script, _esc, k_arg, tramp_prog) = r11_trampoline_parts(&prepared);
    assert_eq!(k_arg, "1");
    assert_eq!(
        tramp_prog.as_os_str(),
        plan.program.as_os_str(),
        "the trampoline target is the resolved plan systemd-run"
    );
    r11_assert_trampoline_script(&tramp_kind, &tramp_script);
    // Coordinates (reminted unit + spliced FD window) live in target_args.
    let args: Vec<OsString> = prepared.target_args().to_vec();
    // The per-launch reminted scope unit is the one the spawned systemd-run
    // actually creates; capture it for best-effort cleanup.
    let launch_unit = r6_unit_value(&args);
    let fd_window = find_ro_bind_data_window(&args, "/mask")
        .expect("rewritten --perms 0444 --ro-bind-data <fd> /mask slot");
    let pinned_fd_token = fd_window[3].clone();
    assert_eq!(
        pinned_fd_token,
        OsStr::new("3"),
        "the single mask slot must reference the ordinal-0 trampoline fd 3"
    );
    eprintln!(
        "R5_P1_1_SD_RO_BIND_DATA_FD={} LAUNCH_UNIT={launch_unit} trampoline={tramp_kind}",
        pinned_fd_token.to_string_lossy()
    );

    // Tamper the host path only after the descriptor pin exists.
    r5_replace_mask_marker(&mask, &marker);
    assert!(
        plan.verify_pinned_mounts().is_err(),
        "post-replace identity re-verification must fail closed"
    );

    // Codex R11 F1: spawn the PRODUCTION prepared command — the trusted
    // Perl mask trampoline (`/usr/bin/perl -e <script> <esc> 1 <systemd-run>
    // <wrapped argv…>`) synthesizes fd 3 -> /dev/null (the empty-mask
    // contract) with CLOEXEC cleared and execs the planner's own
    // `systemd-run --user --scope ... -- <absolute bwrap> <rewritten args>`
    // chain; the spliced `--ro-bind-data 3` window reaches the nested bwrap
    // through the systemd scope fork/exec. `output()` configures stdin=/dev/null
    // and pipes stdout/stderr.
    // `--expand-environment=no` presence is decided by the planner's >=254
    // probe (omitted on this host's systemd 241).
    let output = prepared
        .output()
        .expect("spawn the production systemd-run scope wrapping the FD-pinned bwrap");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    eprintln!("R5_P1_1_SD_STDOUT_BEGIN\n{stdout}R5_P1_1_SD_STDOUT_END");
    eprintln!("R5_P1_1_SD_STDERR_BEGIN\n{stderr}R5_P1_1_SD_STDERR_END");
    r5_best_effort_stop_user_unit(&systemd_run, &format!("{launch_unit}.scope"), &user_env);

    assert!(
        output.status.success(),
        "systemd scope + FD-pin bwrap workload must succeed; status={} stderr={stderr}",
        output.status
    );
    r5_assert_single_mask_proof(
        &stdout,
        &format!("R5_SD_PIN_NONCE={nonce}"),
        "R5-SD-SECRET-REPLACEMENT",
    );
    eprintln!(
        "R5_P1_1_SYSTEMD_FD_PIN_PROOF_OK nonce={nonce} fd={} systemd={}",
        pinned_fd_token.to_string_lossy(),
        systemd_run.display()
    );
}

#[cfg(unix)]
#[test]
fn r5_p1_2_multi_hop_alias_chain_resolves_bind_destination_to_shield() {
    // Codex R5 P1-2: the chain `/a -> /b`, `/b -> /run` rewrites a bind at
    // `/a/cred` through BOTH hops to `/run/cred`, where an earlier Tmpfs
    // shield lives. The single-hop implementation missed this and planned a
    // bind that would stack over the shield.
    let scratch = r2_scratch("r5-p1-2-chain-src");
    let profile = r4_engine_profile(
        "r5-p1-2-multihop-chain",
        vec![
            MountSpec::Symlink {
                target: PathBuf::from("/b"),
                link: PathBuf::from("/a"),
            },
            MountSpec::Symlink {
                target: PathBuf::from("/run"),
                link: PathBuf::from("/b"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/run/cred"),
                size_bytes: None,
            },
            MountSpec::RoBind {
                src: scratch.to_path_buf(),
                dst: PathBuf::from("/a/cred"),
            },
            // Writable-root requirement only; unique path, no overlap.
            MountSpec::Tmpfs {
                dst: PathBuf::from("/tmp/r5-p1-2-chain-writable"),
                size_bytes: None,
            },
        ],
        r4_isolation(false, NetworkPolicy::LoopbackOnly),
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("multi-hop alias bind onto /run/cred shield must be rejected");
    let message = err.to_string();
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");
    assert!(
        message.contains("/run/cred"),
        "diagnostic must name the multi-hop resolved shield form: {message}"
    );
    assert!(
        message.contains("earlier non-root Tmpfs shield"),
        "diagnostic must identify the shield collision: {message}"
    );
    let _ = std::fs::remove_dir_all(&scratch);
}

#[cfg(unix)]
#[test]
fn r5_p1_2_alias_cycle_terminates_and_unrelated_bind_plans() {
    // Codex R5 P1-2 cycle safety: `/a -> /b` and `/b -> /a` form a cycle;
    // the bounded BFS with a visited set must terminate, and an unrelated
    // bind whose destination never traverses the cycle must plan successfully.
    let scratch = r2_scratch("r5-p1-2-cycle-src");
    let profile = r4_engine_profile(
        "r5-p1-2-alias-cycle",
        vec![
            MountSpec::Symlink {
                target: PathBuf::from("/b"),
                link: PathBuf::from("/a"),
            },
            MountSpec::Symlink {
                target: PathBuf::from("/a"),
                link: PathBuf::from("/b"),
            },
            MountSpec::RoBind {
                src: scratch.to_path_buf(),
                dst: PathBuf::from("/opt/r5-p1-2-unrelated"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/tmp/r5-p1-2-cycle-writable"),
                size_bytes: None,
            },
        ],
        r4_isolation(false, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("a cyclic alias chain must not hang or reject unrelated binds");
    assert!(argv_has(&plan.argv, "--symlink"));
    let _ = std::fs::remove_dir_all(&scratch);
}

#[cfg(unix)]
#[test]
fn r5_p1_3_shared_tree_two_binds_each_keeps_full_sockets_and_coverage() {
    // Codex R5 P1-3 positive: ONE host tree containing a Unix socket is bound
    // at TWO destinations (`/view1`, `/view2`). Each bind gets its OWN
    // per-bind walk/dedup set, so both records carry the full known_sockets
    // list and each socket is adjudicated under its own destination; later
    // Tmpfs mounts cover both sandbox socket paths. Launch verification
    // re-walks and matches the recorded sockets for both records.
    let root = r2_scratch("r5-p1-3-shared-tree");
    let tree = root.join("tree");
    std::fs::create_dir_all(&tree).expect("shared tree dir");
    let socket_path = tree.join("sock");
    let listener = r2_bind_short_socket(&socket_path);

    let profile = r4_engine_profile(
        "r5-p1-3-shared-two-views",
        vec![
            MountSpec::RoBind {
                src: tree.clone(),
                dst: PathBuf::from("/view1"),
            },
            MountSpec::RoBind {
                src: tree.clone(),
                dst: PathBuf::from("/view2"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/view1/sock"),
                size_bytes: None,
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/view2/sock"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("both shared-tree binds with per-destination coverage plan");
    assert_eq!(plan.audited_dirs.len(), 2, "{:?}", plan.audited_dirs);
    for (record, view) in plan.audited_dirs.iter().zip(["/view1", "/view2"]) {
        assert_eq!(record.dst, PathBuf::from(view));
        assert_eq!(
            record.known_sockets,
            vec![socket_path.clone()],
            "the {view} bind must carry the FULL socket list (per-bind visited)"
        );
    }
    plan.verify_pinned_mounts()
        .expect("both records re-verify with their known sockets");

    drop(listener);
    let _ = std::fs::remove_file(&socket_path);
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p1_3_second_view_uncovered_socket_still_rejected_with_its_dst() {
    // Codex R5 P1-3 negative: the same shared tree bound at `/view1` and
    // `/view2`, but only the `/view2/sock` path is covered by a later Tmpfs.
    // The `/view1` bind's socket is uncovered and the error must name the
    // `/view1/sock` sandbox path (the per-bind destination adjudication that
    // the shared-visited bug skipped).
    let root = r2_scratch("r5-p1-3-uncovered-view");
    let tree = root.join("tree");
    std::fs::create_dir_all(&tree).expect("shared tree dir");
    let socket_path = tree.join("sock");
    let listener = r2_bind_short_socket(&socket_path);

    let profile = r4_engine_profile(
        "r5-p1-3-one-view-uncovered",
        vec![
            MountSpec::RoBind {
                src: tree.clone(),
                dst: PathBuf::from("/view1"),
            },
            MountSpec::RoBind {
                src: tree.clone(),
                dst: PathBuf::from("/view2"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/view2/sock"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("the uncovered /view1 socket must fail the audit");
    let message = err.to_string();
    assert!(message.contains("/view1/sock"), "{message}");
    assert!(
        message.contains(&socket_path.display().to_string()),
        "{message}"
    );

    drop(listener);
    let _ = std::fs::remove_file(&socket_path);
    let _ = std::fs::remove_dir_all(&root);
}

/// Build a GateBuild-kind profile literal with the R5 strict socket mask on.
/// Unlike [`SandboxProfile::gate_build`] this uses exactly the supplied mounts
/// (no implicit FHS/home/PATH construction), which lets the R5 tests place
/// fixtures under their own scratch roots.
fn r5_gate_profile(name: &str, mounts: Vec<MountSpec>) -> SandboxProfile {
    SandboxProfile {
        kind: SandboxKind::GateBuild,
        name: name.to_string(),
        workdir: None,
        mounts,
        env: EnvPolicy::default(),
        isolation: gate_isolation(true),
        limits: ResourceLimits::default(),
        command: vec!["/bin/true".to_string()],
    }
}

#[cfg(unix)]
#[test]
#[allow(clippy::too_many_lines)] // one matrix covering all four AuditedSourceKind classifications
fn r5_p1_4_audited_source_kind_matrix_classifies_all_four() {
    // Codex R5 P1-4: every non-exempt generic bind gets a rich record with
    // the correct AuditedSourceKind (Missing / RegularFile / Directory /
    // SymlinkToDir), kernel identity, order-aware shield roots, and approved
    // root; launch verification dispatches on the kind.
    use std::os::unix::fs::MetadataExt;

    let root = r2_scratch("r5-p1-4-matrix");
    let shield_dst = root.join("r5-matrix-shield");
    std::fs::create_dir_all(&shield_dst).expect("shield dir");
    let missing_src = root.join("never-exists-yet");
    let file_src = root.join("notes.txt");
    std::fs::write(&file_src, b"matrix regular file\n").expect("write notes");
    std::fs::set_permissions(&file_src, PermissionsExt::from_mode(0o644)).unwrap();
    let dir_src = root.join("realdir");
    std::fs::create_dir_all(dir_src.join("inside")).expect("real dir tree");
    std::fs::write(dir_src.join("inside/keep.txt"), b"keep").unwrap();
    let link_src = root.join("link-to-dir");
    std::os::unix::fs::symlink("realdir", &link_src).expect("relative symlink to dir");

    let profile = r4_engine_profile(
        "r5-p1-4-kind-matrix",
        vec![
            MountSpec::Tmpfs {
                dst: shield_dst.clone(),
                size_bytes: None,
            },
            MountSpec::RoBindTry {
                src: missing_src.clone(),
                dst: PathBuf::from("/r5-missing"),
            },
            MountSpec::RoBind {
                src: file_src.clone(),
                dst: PathBuf::from("/r5-file"),
            },
            MountSpec::RoBind {
                src: dir_src.clone(),
                dst: PathBuf::from("/r5-dir"),
            },
            MountSpec::RoBind {
                src: link_src.clone(),
                dst: PathBuf::from("/r5-link"),
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("the four-class matrix profile plans");
    assert_eq!(plan.audited_dirs.len(), 4, "{:?}", plan.audited_dirs);

    let by_dst = |dst: &str| {
        plan.audited_dirs
            .iter()
            .find(|d| d.dst == Path::new(dst))
            .unwrap_or_else(|| panic!("record for {dst} in {:?}", plan.audited_dirs))
    };
    let expected_shield = normalize_abs_path(&shield_dst).unwrap();
    for dst in ["/r5-missing", "/r5-file", "/r5-dir", "/r5-link"] {
        let record = by_dst(dst);
        assert_eq!(
            record.shield_roots,
            vec![expected_shield.clone()],
            "shield_roots must carry the earlier Tmpfs for {dst}"
        );
        assert!(
            !record.is_gate,
            "Engine profile records are not gate records"
        );
    }

    let missing = by_dst("/r5-missing");
    assert_eq!(missing.kind, AuditedSourceKind::Missing);
    assert_eq!((missing.dev, missing.ino), (0, 0));

    let file_meta = std::fs::symlink_metadata(&file_src).unwrap();
    let file_record = by_dst("/r5-file");
    assert_eq!(
        file_record.kind,
        AuditedSourceKind::RegularFile {
            dev: file_meta.dev(),
            ino: file_meta.ino(),
        }
    );
    assert_eq!(file_record.dev, file_meta.dev());
    assert_eq!(file_record.ino, file_meta.ino());
    assert_eq!(file_record.approved_root, None);

    let dir_meta = std::fs::symlink_metadata(&dir_src).unwrap();
    let dir_record = by_dst("/r5-dir");
    assert_eq!(
        dir_record.kind,
        AuditedSourceKind::Directory {
            dev: dir_meta.dev(),
            ino: dir_meta.ino(),
        }
    );
    assert_eq!(
        dir_record.approved_root,
        Some(std::fs::canonicalize(&dir_src).unwrap())
    );

    let link_target_meta = std::fs::metadata(&link_src).unwrap();
    let link_record = by_dst("/r5-link");
    assert_eq!(
        link_record.kind,
        AuditedSourceKind::SymlinkToDir {
            link_target: PathBuf::from("realdir"),
            target_dev: link_target_meta.dev(),
            target_ino: link_target_meta.ino(),
        }
    );
    assert_eq!(
        link_record.approved_root,
        Some(std::fs::canonicalize(&dir_src).unwrap()),
        "SymlinkToDir approved root is the followed canonical target"
    );

    plan.verify_pinned_mounts()
        .expect("all four classifications verify while fixtures are unchanged");

    // A Missing source that reappears after planning must fail closed.
    std::fs::write(&missing_src, b"now I exist\n").expect("materialize missing source");
    let err = plan
        .verify_pinned_mounts()
        .expect_err("reappeared Missing source must refuse launch");
    assert!(
        err.to_string()
            .contains("was missing at planning but now exists"),
        "{err}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p1_4_regular_file_inode_swap_detected_at_verify() {
    // Codex R5 P1-4: a RegularFile record pins (dev, ino); renaming the
    // planned inode aside and writing a same-name replacement must be caught
    // at launch verification even though the path and mode look identical.
    use std::os::unix::fs::MetadataExt;

    let root = r2_scratch("r5-p1-4-file-swap");
    let file = root.join("notes.txt");
    std::fs::write(&file, b"original inode content\n").unwrap();
    let original_meta = std::fs::symlink_metadata(&file).unwrap();

    let profile = r4_engine_profile(
        "r5-p1-4-file-swap",
        vec![
            MountSpec::RoBind {
                src: file.clone(),
                dst: PathBuf::from("/r5-swap-file"),
            },
            MountSpec::Tmpfs {
                dst: root.join("writable"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("file bind plans");
    assert_eq!(plan.audited_dirs.len(), 1);
    assert!(matches!(
        plan.audited_dirs[0].kind,
        AuditedSourceKind::RegularFile { .. }
    ));
    plan.verify_pinned_mounts().expect("original file verifies");

    std::fs::rename(&file, root.join("notes.old")).expect("move planned inode aside");
    std::fs::write(&file, b"replacement inode content\n").expect("write replacement");
    let replacement_meta = std::fs::symlink_metadata(&file).unwrap();
    assert_ne!(
        replacement_meta.ino(),
        original_meta.ino(),
        "the replacement must really be a different inode for this test"
    );

    let err = plan
        .verify_pinned_mounts()
        .expect_err("inode-swapped regular file must be rejected");
    let message = err.to_string();
    assert!(
        message.contains("identity changed since planning"),
        "{message}"
    );
    assert!(message.contains("notes.txt"), "{message}");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p1_4_hand_built_gate_regular_pgpass_record_refuses_verify() {
    // Codex R5 P1-4: a hand-built (or deserialized) gate RegularFile record
    // whose pinned source is a credential leaf must be rejected by
    // verify_pinned_mounts through the is_gate credential-name check, even
    // though the kernel identity matches.
    use std::os::unix::fs::MetadataExt;

    let root = r2_scratch("r5-p1-4-pgpass-record");
    let pgpass = root.join(".pgpass");
    std::fs::write(&pgpass, "machine:5432:db:user:secret\n").unwrap();
    let meta = std::fs::symlink_metadata(&pgpass).unwrap();

    let record = AuditedDir {
        src: pgpass.clone(),
        dst: PathBuf::from("/home/owner/.pgpass"),
        kind: AuditedSourceKind::RegularFile {
            dev: meta.dev(),
            ino: meta.ino(),
        },
        dev: meta.dev(),
        ino: meta.ino(),
        is_gate: true,
        known_sockets: Vec::new(),
        shield_roots: Vec::new(),
        approved_root: None,
        check_sockets: true,
        allow_cargo_exception: Some(true),
    };
    let plan = spawn_sandbox::ExecutionPlan {
        program: PathBuf::from("/usr/bin/bwrap"),
        argv: Vec::new(),
        env: BTreeMap::new(),
        workdir: None,
        cgroup: None,
        notes: Vec::new(),
        pinned_mounts: Vec::new(),
        audited_dirs: vec![record],
    };
    let err = plan
        .verify_pinned_mounts()
        .expect_err("a gate .pgpass regular-file record must refuse launch");
    let message = err.to_string();
    assert!(message.contains(".pgpass"), "{message}");
    assert!(message.contains("credential"), "{message}");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p1_4_gate_shield_roots_threaded_to_launch_rescan_escape_rejected() {
    // Codex R5 P1-4: the shield_roots captured at plan time on the record
    // must reach the launch credential re-scan. A clean gate tree plans and
    // verifies; planting a symlink that escapes the approved tree into an
    // earlier Tmpfs shield host root after planning must fail verify with the
    // protected-root escape diagnostic.
    let root = r2_scratch("r5-p1-4-shield-thread");
    let shield = root.join("r5-shield-root");
    std::fs::create_dir_all(&shield).expect("shield host root");
    let tree = root.join("tree");
    std::fs::create_dir_all(&tree).expect("approved gate tree");

    let profile = r5_gate_profile(
        "r5-p1-4-shield-thread",
        vec![
            MountSpec::Tmpfs {
                dst: shield.clone(),
                size_bytes: None,
            },
            MountSpec::RoBind {
                src: tree.clone(),
                dst: PathBuf::from("/r5-gate-tree"),
            },
        ],
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("clean gate tree with an earlier shield plans");
    assert_eq!(plan.audited_dirs.len(), 1);
    let record = &plan.audited_dirs[0];
    assert!(record.is_gate);
    assert_eq!(
        record.shield_roots,
        vec![normalize_abs_path(&shield).unwrap()]
    );
    assert_eq!(
        record.approved_root,
        Some(std::fs::canonicalize(&tree).unwrap())
    );
    plan.verify_pinned_mounts()
        .expect("the clean tree passes the launch re-scan");

    std::os::unix::fs::symlink("../r5-shield-root", tree.join("escape"))
        .expect("plant escaping symlink after planning");
    let err = plan
        .verify_pinned_mounts()
        .expect_err("the planted escape through the threaded shield must fail");
    let message = err.to_string();
    assert!(message.contains("escapes into protected root"), "{message}");
    assert!(message.contains("r5-shield-root"), "{message}");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p1_4_symlink_to_dir_retarget_detected_at_verify() {
    use std::os::unix::fs::MetadataExt;

    // Codex R5 P1-4: a SymlinkToDir record pins the exact raw read_link
    // spelling; repointing the link at a different directory after planning
    // must be rejected before the followed-target identity is even compared.
    let root = r2_scratch("r5-p1-4-link-retarget");
    let dir1 = root.join("dir1");
    let dir2 = root.join("dir2");
    std::fs::create_dir_all(&dir1).unwrap();
    std::fs::create_dir_all(&dir2).unwrap();
    let link = root.join("link-to-dir");
    std::os::unix::fs::symlink("dir1", &link).unwrap();

    let profile = r4_engine_profile(
        "r5-p1-4-retarget",
        vec![
            MountSpec::RoBind {
                src: link.clone(),
                dst: PathBuf::from("/r5-link"),
            },
            MountSpec::Tmpfs {
                dst: root.join("writable"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("symlink-to-dir plans");
    assert_eq!(plan.audited_dirs.len(), 1);
    match &plan.audited_dirs[0].kind {
        AuditedSourceKind::SymlinkToDir {
            link_target,
            target_dev,
            target_ino,
        } => {
            assert_eq!(link_target, &PathBuf::from("dir1"));
            let meta = std::fs::metadata(&dir1).unwrap();
            assert_eq!(*target_dev, meta.dev());
            assert_eq!(*target_ino, meta.ino());
        }
        other => panic!("expected SymlinkToDir record, got {other:?}"),
    }
    plan.verify_pinned_mounts()
        .expect("unchanged symlink-to-dir verifies");

    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink("dir2", &link).unwrap();
    let err = plan
        .verify_pinned_mounts()
        .expect_err("retargeted symlink must be rejected");
    assert!(
        err.to_string().contains("target changed since planning"),
        "{}",
        err
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p1_5_relocated_fhs_style_bind_with_pgpass_rejected() {
    // Codex R5 P1-5: a relocated read-only bind of a scratch "etc-copy" tree
    // (src != dst, and the source is not one of the eight canonical FHS
    // roots) must run the FULL gate credential audit even though its
    // destination name looks FHS-like. A `.pgpass` inside must reject plan.
    let root = r2_scratch("r5-p1-5-etc-copy");
    let etc_copy = root.join("etc-copy");
    std::fs::create_dir_all(&etc_copy).expect("etc-copy tree");
    std::fs::write(etc_copy.join(".pgpass"), "machine:5432:db:user:pw\n").unwrap();

    let profile = r5_gate_profile(
        "r5-p1-5-relocated-etc",
        vec![
            MountSpec::RoBind {
                src: etc_copy.clone(),
                dst: PathBuf::from("/etc-copy"),
            },
            MountSpec::Tmpfs {
                dst: root.join("writable"),
                size_bytes: None,
            },
        ],
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("relocated FHS-style bind carrying .pgpass must be audited and rejected");
    let message = err.to_string();
    assert!(message.contains(".pgpass"), "{message}");
    assert!(
        matches!(
            err,
            SandboxError::InvalidPath { .. } | SandboxError::BackendValidation(_)
        ),
        "{err:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p1_5_rwbind_scratch_tree_with_pgpass_rejected() {
    // Codex R5 P1-5: a RwBind of an arbitrary scratch tree is never exempt
    // (the old predicate only looked at the source FHS component and would
    // have exempted a RwBind of /etc); a credential leaf inside rejects.
    let root = r2_scratch("r5-p1-5-rw-tree");
    let tree = root.join("tree");
    std::fs::create_dir_all(&tree).expect("rw tree");
    std::fs::write(tree.join("id_rsa"), b"-----PRIVATE KEY-----").unwrap();

    let profile = r5_gate_profile(
        "r5-p1-5-rw-pgpass",
        vec![
            MountSpec::RwBind {
                src: tree.clone(),
                dst: PathBuf::from("/r5-rw-tree"),
            },
            MountSpec::Tmpfs {
                dst: root.join("writable"),
                size_bytes: None,
            },
        ],
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("RwBind tree carrying id_rsa must be rejected");
    assert!(err.to_string().contains("id_rsa"), "{}", err);
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p1_5_canonical_same_path_etc_robind_try_is_the_only_exempt_shape() {
    // Codex R5 P1-5 positive: the narrow exemption is exactly
    // RoBind/RoBindTry with normalized src == dst equal to one of the eight
    // FHS roots. The canonical same-path `/etc` RoBindTry plans and produces
    // NO AuditedDir record (the FHS root is still socket-walked when masking
    // is on, but not launch-recorded); the `--ro-bind-try /etc /etc` words
    // are emitted.
    //
    // Hermetic split: the exhaustive shape truth table (all eight roots,
    // RoBind/RoBindTry vs RwBind/relocated/non-FHS look-alikes) lives in the
    // `fhs_canonical_same_path_exempt_truth_table` unit test in bwrap.rs,
    // because the predicate is keyed on the literal canonical host paths.
    // This integration test pins the plan-level consequence with the socket
    // mask OFF so the real host `/etc` tree is never recursively walked: on
    // polluted verification hosts a searchable-but-unreadable `/etc` child
    // correctly fails the strict EACCES dot-probe (that fail-closed path is
    // covered by `gate_build_synthetic_fhs_unreadable_0111_dir_fails_closed`
    // and the r5/r6 audit matrices). With masking off a GateBuild profile
    // still classifies and records every NON-exempt generic bind.
    let root = r2_scratch("r5-p1-5-etc-exempt");
    let profile = r4_engine_profile(
        "r5-p1-5-canonical-etc",
        vec![
            MountSpec::RoBindTry {
                src: PathBuf::from("/etc"),
                dst: PathBuf::from("/etc"),
            },
            MountSpec::Tmpfs {
                dst: root.join("writable"),
                size_bytes: None,
            },
        ],
        r4_isolation(false, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("canonical same-path /etc RoBindTry is accepted");
    assert!(
        pair_index(&plan.argv, "--ro-bind-try", "/etc").is_some(),
        "the /etc try-bind words must be emitted: {:?}",
        plan.argv
    );
    assert!(
        !plan.audited_dirs.iter().any(|d| d.dst == Path::new("/etc")),
        "the exempt FHS root must not get a launch record: {:?}",
        plan.audited_dirs
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p1_6_plan_emits_expand_environment_flag_immediately_after_scope_per_probe() {
    // Codex R5 P1-6 integration: with a cgroup limit the plan is wrapped in
    // `systemd-run --user --scope`; `--expand-environment=no` must be the
    // very next token after `--scope` iff the host systemd-run is major >= 254
    // (the planner probes `<program> --version` and caches the answer). On
    // the n252 verification host systemd is 241, so the flag must be absent.
    let root = r2_scratch("r5-p1-6-expand");
    // Codex R8 P2-2: build the plan FIRST, then derive the expected expand
    // capability by probing the SAME resolved `plan.program` with the SAME
    // validated `plan.env` the planner's own probe used (`.env_clear()` +
    // `.envs(&plan.env)`). The previous ambient `Command::new("systemd-run")`
    // probe could resolve a different binary via the test process PATH and
    // used the ambient environment, so its major version did not necessarily
    // match the verdict cached for the plan.
    let plan = BwrapBackend::default()
        .plan(&r4_systemd_profile(&root, EnvPolicy::default(), true))
        .expect("a pids limit compiles the systemd-run scope wrapper");
    // Codex R6 P2-1 / R8 P1-2 / R11 F7: the default backend's empty outer
    // env has no PATH key, so the bare `systemd-run` resolves through the
    // hardcoded `/bin:/usr/bin` defpath to the canonical absolute binary.
    assert_r8_default_systemd_program(&plan.program);
    // Codex R11 F8: derive the expected expand verdict by probing the SAME
    // resolved `plan.program` with the SAME validated `plan.env` the
    // planner's own probe used (cleared env + the plan map), with the same
    // bounded ETXTBSY/EAGAIN retry as production.
    let expand_supported = r7_expected_expand_flag(&plan.program, &plan.env);
    eprintln!(
        "R5_P1_6_PLAN_PROGRAM={} R5_P1_6_EXPECTED_EXPAND={expand_supported}",
        plan.program.display()
    );

    let scope_pos = plan
        .argv
        .iter()
        .position(|arg| arg == OsStr::new("--scope"))
        .expect("--scope word present");
    let after_scope = &plan.argv[scope_pos + 1..];
    if expand_supported {
        assert_eq!(
            after_scope.first().map(OsString::as_os_str),
            Some(OsStr::new("--expand-environment=no")),
            "new systemd must emit the expand flag immediately after --scope: {:?}",
            plan.argv
        );
        assert_eq!(
            after_scope.get(1).map(OsString::as_os_str),
            Some(OsStr::new("--unit"))
        );
    } else {
        assert_eq!(
            after_scope.first().map(OsString::as_os_str),
            Some(OsStr::new("--unit")),
            "systemd older than 254 must omit --expand-environment=no: {:?}",
            plan.argv
        );
        assert!(
            !plan
                .argv
                .iter()
                .any(|arg| arg == OsStr::new("--expand-environment=no")),
            "old systemd must not receive the unknown flag: {:?}",
            plan.argv
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p2_1_cgroup_plan_unsets_every_outer_env_key_sorted_including_path() {
    // Codex R5 P2-1: the auto-unset block iterates ALL plan_env keys (the
    // validated outer systemd-run environment), not just the two D-Bus keys.
    // The R4 hardcoded block leaked the launcher PATH into the inner bwrap
    // workload. BTreeMap iteration makes the unset pairs sorted.
    let root = r2_scratch("r5-p2-1-unset-all");
    let user_env = r4_systemd_user_env();
    let backend = BwrapBackend::default().with_systemd_user_env(user_env.clone());
    let plan = backend
        .plan(&r4_systemd_profile(&root, EnvPolicy::default(), true))
        .expect("cgroup wrapper plan");

    for key in user_env.keys() {
        assert!(
            pair_index(&plan.argv, "--unsetenv", key).is_some(),
            "every outer plan_env key `{key}` must be stripped from the inner workload: {:?}",
            plan.argv
        );
    }
    // Sorted emission order: DBUS_SESSION_BUS_ADDRESS < PATH < XDG_RUNTIME_DIR.
    let pair_pos = |key: &str| -> usize {
        plan.argv
            .windows(2)
            .position(|w| w[0] == OsStr::new("--unsetenv") && w[1] == OsStr::new(key))
            .unwrap_or_else(|| panic!("--unsetenv {key} missing"))
    };
    let pos_dbus = pair_pos("DBUS_SESSION_BUS_ADDRESS");
    let pos_path = pair_pos("PATH");
    let pos_xdg = pair_pos("XDG_RUNTIME_DIR");
    assert!(
        pos_dbus < pos_path && pos_path < pos_xdg,
        "unset pairs must be sorted"
    );

    // An explicit inner PATH --setenv suppresses the automatic PATH unset
    // (the generic skip condition for profile.env.vars).
    let mut env = EnvPolicy::default();
    env.vars.insert(
        "PATH".to_string(),
        OsString::from("/r5-explicit-bin:/usr/bin:/bin"),
    );
    let plan2 = backend
        .plan(&r4_systemd_profile(&root, env, true))
        .expect("cgroup plan with explicit PATH");
    assert!(
        triple_index(
            &plan2.argv,
            "--setenv",
            "PATH",
            "/r5-explicit-bin:/usr/bin:/bin"
        )
        .is_some(),
        "explicit PATH must be emitted: {:?}",
        plan2.argv
    );
    assert!(
        pair_index(&plan2.argv, "--unsetenv", "PATH").is_none(),
        "an explicitly set key must not also be auto-unset: {:?}",
        plan2.argv
    );
    assert!(
        pair_index(&plan2.argv, "--unsetenv", "XDG_RUNTIME_DIR").is_some(),
        "the other outer keys are still auto-unset: {:?}",
        plan2.argv
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn r5_p2_2_unique_scope_names_distinct_sanitized_and_wired_into_plans() {
    // Codex R5 P2-2: concurrent limited launches sharing a profile name must
    // not collide on `systemd-run --unit`; unique_scope_name sanitizes the
    // base, caps it, and appends pid + process-wide atomic sequence.
    let name_a = spawn_sandbox::unique_scope_name("r5 p2-2/scope.name:ok");
    let name_b = spawn_sandbox::unique_scope_name("r5 p2-2/scope.name:ok");
    assert_ne!(name_a, name_b, "two compilations must yield distinct units");
    let pid = std::process::id();
    assert!(
        name_a.starts_with("r5_p2-2_scope.name:ok-"),
        "sanitization must replace spaces/slashes with '_': {name_a}"
    );
    assert!(
        name_a.contains(&format!("-{pid}-")),
        "the unit name must carry the pid: {name_a}"
    );
    // 64-char capped base + '-' + pid (≤10 digits) + '-' + seq (≤20 digits).
    assert!(
        name_a.len() <= 64 + 1 + 10 + 1 + 20,
        "name too long: {name_a}"
    );
    let spaces = spawn_sandbox::unique_scope_name("   ");
    assert!(
        spaces.starts_with("___-"),
        "whitespace must sanitize to underscores: {spaces}"
    );
    let fallback = spawn_sandbox::unique_scope_name("");
    assert!(
        fallback.starts_with("spawn-scope-"),
        "an empty base gets the fallback prefix: {fallback}"
    );

    // Plan wiring: two successive plans with the SAME profile name carry
    // distinct --unit values.
    let root = r2_scratch("r5-p2-2-units");
    let plan1 = BwrapBackend::default()
        .plan(&r4_systemd_profile(&root, EnvPolicy::default(), true))
        .expect("first cgroup plan");
    let plan2 = BwrapBackend::default()
        .plan(&r4_systemd_profile(&root, EnvPolicy::default(), true))
        .expect("second cgroup plan");
    let unit_of = |plan: &spawn_sandbox::ExecutionPlan| -> String {
        let pos = plan
            .argv
            .iter()
            .position(|a| a == OsStr::new("--unit"))
            .expect("--unit present");
        plan.argv[pos + 1].to_string_lossy().into_owned()
    };
    let unit1 = unit_of(&plan1);
    let unit2 = unit_of(&plan2);
    assert_ne!(
        unit1, unit2,
        "concurrent-equivalent plans must use distinct units"
    );
    assert!(unit1.contains(&format!("-{pid}-")), "{unit1}");
    assert!(unit2.contains(&format!("-{pid}-")), "{unit2}");
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p2_3_mask_mode_04444_rejected_at_plan_with_full_mode_diagnostic() {
    // Codex R5 P2-3: planning validates the FULL permission mask
    // (`mode & 0o7777 == 0o444`), so a 0o4444 file (setuid bit + 0444) is
    // rejected with the rendered `4444` mode instead of being truncated to
    // the low nine bits and accepted as 0444.
    let root = r2_scratch("r5-p2-3-mode-4444");
    let mask = root.join("mask-4444");
    std::fs::File::create(&mask).expect("create empty mask");
    std::fs::set_permissions(&mask, PermissionsExt::from_mode(0o4444))
        .expect("chmod 04444 (setuid + read-only)");
    let _restore = R4RestoreMode {
        path: mask.clone(),
        mode: 0o644,
    };

    let profile = r4_engine_profile(
        "r5-p2-3-mode-4444",
        vec![
            MountSpec::MaskFile {
                empty_file: mask.clone(),
                dst: PathBuf::from("/r5-mask"),
            },
            MountSpec::Tmpfs {
                dst: root.join("writable"),
                size_bytes: None,
            },
        ],
        r4_isolation(false, NetworkPolicy::LoopbackOnly),
    );
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("a 0o4444 mask must be rejected by the full-mask check");
    let message = err.to_string();
    assert!(matches!(err, SandboxError::InvalidPath { .. }), "{err:?}");
    assert!(
        message.contains("4444"),
        "diagnostic must render the full mode: {message}"
    );
    assert!(
        message.contains("0o444"),
        "diagnostic must state the required mode: {message}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p2_3_hand_built_pin_truncated_mode_fails_full_identity_compare() {
    // Codex R5 P2-3 launch-side guard: verify_pinned_mounts_list compares the
    // FULL metadata.mode() against pin.mode (file-type bits included). A pin
    // carrying the pre-R5 truncated spelling `0o444` for a real `0o100444`
    // regular file must fail identity; the correctly captured full mode must
    // pass the identity and empty-0444 contract checks.
    use std::os::unix::fs::MetadataExt;

    let mask = TempMaskFile::new();
    let meta = std::fs::symlink_metadata(mask.path()).expect("mask metadata");
    assert_eq!(meta.mode() & 0o7777, 0o444);

    let truncated = PinnedMount {
        kind: PinnedMountKind::MaskFile,
        src: mask.path().to_path_buf(),
        dst: PathBuf::from("/mask"),
        dev: meta.dev(),
        ino: meta.ino(),
        uid: meta.uid(),
        mode: meta.mode() & 0o777,
        argv_index: None,
    };
    let err = verify_pinned_mounts_list(&[truncated])
        .expect_err("a truncated mode pin must mismatch the full kernel mode");
    assert!(
        err.to_string().contains("identity changed since planning"),
        "{}",
        err
    );

    let full = PinnedMount {
        mode: meta.mode(),
        ..PinnedMount {
            kind: PinnedMountKind::MaskFile,
            src: mask.path().to_path_buf(),
            dst: PathBuf::from("/mask"),
            dev: meta.dev(),
            ino: meta.ino(),
            uid: meta.uid(),
            mode: 0,
            argv_index: None,
        }
    };
    verify_pinned_mounts_list(&[full]).expect("a pin with the exact full captured mode verifies");
}

#[cfg(unix)]
/// R5 P2-4 shared mount shape: one read-only bind of the case's `ws` tree at
/// `/r5-ws` plus a writable Tmpfs under the scratch root (the writable-root
/// requirement). All three P2-4 symlink cases use this identical profile.
fn r5_p2_4_ws_profile(root: &Path, ws: &Path, name: &str) -> SandboxProfile {
    r5_gate_profile(
        name,
        vec![
            MountSpec::RoBind {
                src: ws.to_path_buf(),
                dst: PathBuf::from("/r5-ws"),
            },
            MountSpec::Tmpfs {
                dst: root.join("writable"),
                size_bytes: None,
            },
        ],
    )
}

#[test]
fn r5_p2_4_internal_symlink_staying_inside_approved_root_accepted() {
    // Codex R5 P2-4 positive: a relative symlink inside the approved bind
    // root that resolves to another directory WITHIN that root (ws/link ->
    // ws/subdir) must be accepted at plan time and re-verified at launch; the
    // approved_root containment carve-out prevents the /tmp protected-root
    // overlap rule from rejecting a safe internal link.
    let root = r2_scratch("r5-p2-4-internal-ok");
    let ws = root.join("ws");
    fs_mkdir_all(&ws.join("subdir"));
    fs_write_bytes(&ws.join("subdir/keep.txt"), b"inside\n");
    std::os::unix::fs::symlink("subdir", ws.join("link")).expect("internal relative link");

    let profile = r5_p2_4_ws_profile(&root, &ws, "r5-p2-4-internal");
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("an internal symlink contained in the approved root must plan");
    assert_eq!(plan.audited_dirs.len(), 1);
    assert_eq!(
        plan.audited_dirs[0].approved_root,
        Some(std::fs::canonicalize(&ws).unwrap())
    );
    plan.verify_pinned_mounts()
        .expect("the internal symlink still passes launch re-verification");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p2_4_symlink_escaping_approved_root_into_tmp_rejected_at_plan() {
    // Codex R5 P2-4 negative: a symlink inside the approved tree that points
    // at a sibling OUTSIDE the approved root (and therefore under the
    // protected /tmp runtime shield) must still be rejected.
    let root = r2_scratch("r5-p2-4-escape");
    let ws = root.join("ws");
    fs_mkdir_all(&ws);
    let sibling = root.join("sibling");
    fs_mkdir_all(&sibling);
    fs_symlink(Path::new("../sibling"), &ws.join("escape"));

    let profile = r5_p2_4_ws_profile(&root, &ws, "r5-p2-4-escape");
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("a symlink escaping the approved root into a protected root must fail");
    assert_err_contains(&err, &["escapes into protected root", "sibling"]);

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p2_4_symlink_to_credential_basename_rejected_even_inside_approved() {
    // Codex R5 P2-4: the approved-root carve-out only relaxes the
    // protected-root overlap rule; a symlink whose target spells a forbidden
    // credential entry (`.ssh/id_rsa`) is ALWAYS rejected, even when the link
    // itself sits inside the approved tree and the target is dangling.
    let root = r2_scratch("r5-p2-4-cred-link");
    let ws = root.join("ws");
    fs_mkdir_all(&ws);
    fs_symlink(Path::new(".ssh/id_rsa"), &ws.join("link-to-key"));

    let profile = r5_p2_4_ws_profile(&root, &ws, "r5-p2-4-cred-link");
    let err = BwrapBackend::default()
        .plan(&profile)
        .expect_err("a symlink targeting id_rsa must be rejected regardless of containment");
    assert_err_contains(&err, &["denied credential entry", "id_rsa"]);

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p2_5_approved_cargo_bin_stub_leads_path_and_resolves_bare_cargo() {
    // Codex R5 P2-5 flagship: a real scratch HOME with an approved
    // `.cargo/bin` directory containing an executable `cargo` stub is accepted
    // by `SandboxProfile::gate_build`; the deterministic PATH puts that bin
    // directory FIRST (before the system fallbacks), the plan carries it as
    // `--setenv PATH`, and a bare `cargo` resolved with that PATH executes
    // the stub (proving rustup-only hosts can resolve cargo).
    let root = r2_scratch("r5-p2-5-cargo-bin");
    let home = root.join("home");
    let cargo_bin = home.join(".cargo/bin");
    std::fs::create_dir_all(&cargo_bin).expect(".cargo/bin");
    let nonce = r5_nonce("p25cargo");
    let stub = cargo_bin.join("cargo");
    std::fs::write(&stub, format!("#!/bin/sh\necho R5_CARGO_STUB_{nonce}\n"))
        .expect("write cargo stub");
    std::fs::set_permissions(&stub, PermissionsExt::from_mode(0o755))
        .expect("chmod cargo stub 0755");
    let registry = home.join(".cargo/registry");
    std::fs::create_dir_all(&registry).expect("cargo registry");
    let rustup = root.join("rustup");
    std::fs::create_dir_all(&rustup).expect("rustup home");
    let tree = root.join("workspace");
    std::fs::create_dir_all(&tree).expect("workspace tree");

    // Synthetic eight-root FHS set keeps the plan-time recursive socket
    // audit host-independent; the test's own scratch HOME/cargo stub layout
    // below remains the approved toolchain coordinates under test.
    let fhs = SynthFhs::fresh("r5-p2-5-fhs");
    let profile = SandboxProfile::gate_build_with_fhs(
        &fhs.roots(),
        &tree,
        &home,
        std::slice::from_ref(&cargo_bin),
        &registry,
        &rustup,
        vec!["cargo".to_string(), "--version".to_string()],
    )
    .expect("gate_build accepts an approved .cargo/bin directory");

    let path_value = profile
        .env
        .vars
        .get("PATH")
        .expect("gate_build emits a deterministic PATH")
        .clone();
    let path_str = path_value.to_string_lossy().into_owned();
    let first_entry = path_str.split(':').next().unwrap_or("");
    assert_eq!(
        Path::new(first_entry),
        cargo_bin,
        "PATH must lead with the approved .cargo/bin: {path_str}"
    );
    assert!(
        path_str.contains("/usr/local/bin:/usr/bin:/bin"),
        "PATH must keep the system fallback suffix: {path_str}"
    );
    assert!(
        profile.env.clear_env,
        "gate_build still clears the inherited environment"
    );

    // Shell-level resolution with the emitted PATH: `command -v cargo` must
    // name the approved stub and executing `cargo` must print the nonce.
    // This is the core P2-5 proof and runs on the bare host without any FHS
    // audit environment.
    let resolution = std::process::Command::new("sh")
        .arg("-c")
        .arg("command -v cargo && cargo")
        .env("PATH", &path_value)
        .output()
        .expect("spawn the PATH resolution probe");
    let stdout = String::from_utf8_lossy(&resolution.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&resolution.stderr).into_owned();
    eprintln!("R5_P2_5_RESOLUTION_STDOUT={stdout:?} STDERR={stderr:?}");
    assert!(
        resolution.status.success(),
        "bare cargo resolution/execution must succeed: {stderr}"
    );
    let resolved_path = stdout.lines().next().unwrap_or("");
    assert_eq!(
        Path::new(resolved_path),
        stub,
        "bare `cargo` must resolve to the approved .cargo/bin stub, got {resolved_path}"
    );
    assert!(
        stdout.contains(&format!("R5_CARGO_STUB_{nonce}")),
        "the resolved cargo must be the R5 stub: {stdout}"
    );

    // The OsString PATH reaches the bwrap argv as a --setenv triple. The
    // profile's FHS roots are the controlled synthetic trees above, so the
    // full gate plan (including the socket/credential audits) is deterministic
    // on any verification host regardless of restrictive monitoring dirs in
    // the real `/etc` or `/usr`.
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("the synthetic-FHS gate_build profile plans through the audits");
    assert!(
        plan.argv.windows(3).any(|w| {
            w[0] == OsStr::new("--setenv")
                && w[1] == OsStr::new("PATH")
                && w[2].as_os_str() == path_value.as_os_str()
        }),
        "the exact PATH OsString must be emitted as --setenv PATH: {:?}",
        plan.argv
    );

    let _ = std::fs::remove_dir_all(&root);
}

/// Common scratch layout for the R5 P2-5 cargo approval-rejection cases:
/// `<root>/home/.cargo/bin` + `.cargo/registry`, `<root>/rustup`, `<root>/ws`.
/// Returns `(root_guard, home, cargo_dir, registry, rustup, tree)`; the
/// first element is the RAII [`R2Scratch`] owner that removes the whole tree
/// when the caller's test scope ends (the caller's explicit
/// `remove_dir_all` remains the normal path). The caller adds the
/// case-specific credential/toolchain leaves and picks the approved path.
fn r5_p2_5_cargo_scaffold(label: &str) -> (R2Scratch, PathBuf, PathBuf, PathBuf, PathBuf, PathBuf) {
    let root = r2_scratch(label);
    let home = root.join("home");
    let cargo_dir = home.join(".cargo");
    fs_mkdir_all(&cargo_dir.join("bin"));
    let registry = cargo_dir.join("registry");
    fs_mkdir_all(&registry);
    let rustup = root.join("rustup");
    fs_mkdir_all(&rustup);
    let tree = root.join("ws");
    fs_mkdir_all(&tree);
    (root, home, cargo_dir, registry, rustup, tree)
}

/// Run one R5 P2-5 cargo approval rejection through the real
/// `SandboxProfile::gate_build` and assert the diagnostic names every needle.
fn r5_p2_5_cargo_reject(
    tree: &Path,
    home: &Path,
    approved: &PathBuf,
    registry: &Path,
    rustup: &Path,
    expect: &str,
    needles: &[&str],
) {
    let err = SandboxProfile::gate_build(
        tree,
        home,
        std::slice::from_ref(approved),
        registry,
        rustup,
        vec!["cargo".to_string()],
    )
    .expect_err(expect);
    assert_err_contains(&err, needles);
}

#[cfg(unix)]
#[test]
fn r5_p2_5_cargo_credentials_toml_approved_is_rejected() {
    // Codex R5 P2-5: the `.cargo/bin` carve-out must NOT extend to
    // `.cargo/credentials.toml`; approving that file fails the gate build
    // validation with the credential path in the diagnostic.
    let (root, home, cargo_dir, registry, rustup, tree) =
        r5_p2_5_cargo_scaffold("r5-p2-5-cred-toml");
    let cred = cargo_dir.join("credentials.toml");
    fs_write_bytes(&cred, b"[registry]\ntoken = \"secret\"\n");
    r5_p2_5_cargo_reject(
        &tree,
        &home,
        &cred,
        &registry,
        &rustup,
        "approving .cargo/credentials.toml must be rejected",
        &["credentials.toml"],
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p2_5_cargo_root_dir_approved_is_rejected() {
    // Codex R5 P2-5: approving the `.cargo` root itself (which contains the
    // credential store) stays denied even though its `bin` and `registry`
    // children are carved out.
    let (root, home, cargo_root, registry, rustup, tree) =
        r5_p2_5_cargo_scaffold("r5-p2-5-cargo-root");
    fs_write_bytes(&cargo_root.join("credentials"), b"token\n");
    r5_p2_5_cargo_reject(
        &tree,
        &home,
        &cargo_root,
        &registry,
        &rustup,
        "approving the .cargo root must be rejected",
        &[".cargo"],
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r5_p2_5_cargo_bin_dir_containing_credentials_file_approved_is_rejected() {
    // Codex R5 P2-5: `.cargo/bin` is an allowed toolchain directory, but the
    // recursive credential scan still applies to its contents; a
    // `.cargo/bin/credentials` leaf must reject the approval.
    let (root, home, cargo_dir, registry, rustup, tree) =
        r5_p2_5_cargo_scaffold("r5-p2-5-bin-creds");
    let cargo_bin = cargo_dir.join("bin");
    fs_write_bytes(&cargo_bin.join("cargo"), b"#!/bin/sh\necho cargo\n");
    fs_write_bytes(&cargo_bin.join("credentials"), b"registry-token\n");
    r5_p2_5_cargo_reject(
        &tree,
        &home,
        &cargo_bin,
        &registry,
        &rustup,
        "a .cargo/bin tree containing a credentials file must be rejected",
        &["credentials"],
    );
    let _ = std::fs::remove_dir_all(&root);
}

// ===========================================================================
// Codex High R6 regression suite (PR #410 / issue #388).
//
// Every test below closes one of the eleven R6 findings:
//   P1-1 indexed mask slots (colliding identical (src,dst) pairs; systemd
//        wrapper index shift; descending splice);
//   P1-2 raw kernel-order `..` resolution through earlier symlink aliases;
//   P1-3 dual exposure of one socket inode through non-ancestor paths inside
//        one bound tree (faithful-runner bind fixture);
//   P1-4 rich source kinds + gate mask-off records and launch rechecks;
//   P1-5 `.cargo` strict workspace validation vs read-only toolchain carve-out;
//   P2-1 PATH resolution / systemd version probe (inline unit module);
//   P2-2 pre-R6 JSON `kind` omission (LegacyDirectory) deserialization;
//   P2-3 per-prepare unit reminting;
//   P2-4 top-level symlink into a protected root rejected;
//   P2-5 approved toolchain path with `':'` rejected;
//   P2-6 host exit-file verbatim env (spawn-host engine_view tests).
// The R6 flagship is the real production `BwrapBackend::plan` (real
// ResourceLimits -> systemd wrapper) -> `prepare_launch` -> host path unlink
// -> real `systemd-run` + bwrap FD-pin spawn on n252.
// ===========================================================================

/// R6 P1-1 fixture: a generic `RoBind` and a `MaskFile` sharing the EXACT same
/// `(source, destination)` pair, plus a writable Tmpfs so the backend's
/// writable-root gate passes. The real 0444 empty mask inode is owned by the
/// returned [`TempMaskFile`]; the caller must keep it alive until the prepared
/// launch (or its assertions) are done.
fn r6_collision_fixture(
    label: &str,
    pids_max: Option<u32>,
    command: Vec<String>,
) -> (TempMaskFile, SandboxProfile) {
    let mask = TempMaskFile::new();
    let mask_src = std::fs::canonicalize(mask.path()).expect("canonicalize R6 mask source");
    let dst = PathBuf::from(format!("/r6-p1-1-{label}-mask"));
    let profile = SandboxProfile {
        kind: SandboxKind::Engine {
            engine_id: "codex".to_string(),
        },
        name: format!("r6-p1-1-{label}"),
        workdir: None,
        mounts: vec![
            // First (earlier) identical triple: a plain path bind of the same
            // mask inode. Without indexed slots the rightmost-rewrite fallback
            // is the only thing distinguishing this from the MaskFile slot.
            MountSpec::RoBind {
                src: mask_src.clone(),
                dst: dst.clone(),
            },
            // Second (later) identical triple: the identity-pinned MaskFile.
            MountSpec::MaskFile {
                empty_file: mask_src,
                dst: dst.clone(),
            },
            // Writable-root requirement only; unique sandbox path, no overlap.
            MountSpec::Tmpfs {
                dst: PathBuf::from(format!("/r6-p1-1-{label}-write")),
                size_bytes: None,
            },
        ],
        env: EnvPolicy::default(),
        isolation: r4_isolation(false, NetworkPolicy::LoopbackOnly),
        limits: ResourceLimits {
            pids_max,
            ..ResourceLimits::default()
        },
        command,
    };
    (mask, profile)
}

/// Collect every argv window start whose `--ro-bind <src> <dst>` triple
/// exactly matches the pinned mask pair.
fn r6_pair_positions(argv: &[OsString], pin: &PinnedMount) -> Vec<usize> {
    argv.windows(3)
        .enumerate()
        .filter_map(|(i, w)| {
            (w[0] == OsStr::new("--ro-bind")
                && w[1] == pin.src.as_os_str()
                && w[2] == pin.dst.as_os_str())
            .then_some(i)
        })
        .collect()
}

#[cfg(unix)]
#[test]
fn r6_p1_1_indexed_slot_splice_rewrites_only_second_colliding_pair() {
    // Codex R6 P1-1: when a generic RoBind and a MaskFile emit two identical
    // `--ro-bind <mask> <dst>` triples, the pin's recorded argv_index names
    // the MaskFile (second) slot. prepare_launch splices ONLY that indexed
    // window into the five-token `--perms 0444 --ro-bind-data <fd> <dst>`
    // form; the earlier generic triple stays a plain path bind. Descending
    // index splicing (single pin here) cannot shift the lower window.
    let (_mask, profile) = r6_collision_fixture("plain", None, vec!["/bin/true".to_string()]);
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("plain (no cgroup) plan compiles");
    assert_eq!(
        plan.program,
        PathBuf::from("bwrap"),
        "without a cgroup plan the program is the configured bwrap word"
    );
    assert_eq!(plan.pinned_mounts.len(), 1);
    let pin = &plan.pinned_mounts[0];
    assert_eq!(pin.kind, PinnedMountKind::MaskFile);

    let positions = r6_pair_positions(&plan.argv, pin);
    assert_eq!(
        positions.len(),
        2,
        "the colliding pair must emit two identical triples: {:?}",
        plan.argv
    );
    let first = positions[0];
    let second = positions[1];
    assert!(first < second);
    assert_eq!(
        pin.argv_index,
        Some(second),
        "the pin index must coordinate with the MaskFile (second) triple"
    );

    let prepared = plan
        .prepare_launch()
        .expect("prepare_launch verifies the pin and splices the indexed slot");
    assert_eq!(prepared.pinned_mask_count(), 1);
    // Coordinate assertions use the native target argv (plan coordinates);
    // `prepared.command().get_args()` additionally carries the `/bin/sh -c
    // <script> _ <program>` trampoline prefix.
    let command = prepared.command();
    let args: Vec<OsString> = prepared.target_args().to_vec();

    // The earlier generic RoBind triple is byte-for-byte intact at its index.
    assert!(
        window_eq(
            &args[first..first + 3],
            &[
                "--ro-bind",
                pin.src.to_str().expect("utf8 pin src"),
                pin.dst.to_str().expect("utf8 pin dst"),
            ]
        ),
        "the first colliding triple must not be rewritten: {args:?}"
    );

    // The indexed second slot is now the FD-pinned five-token window referencing
    // the ordinal-0 deterministic trampoline fd 3 (Codex R11 F1; K=1).
    let fd_token = "3".to_string();
    assert!(
        window_eq(
            &args[second..second + 5],
            &[
                "--perms",
                "0444",
                "--ro-bind-data",
                &fd_token,
                pin.dst.to_str().expect("utf8 pin dst"),
            ]
        ),
        "the indexed MaskFile slot must be the --ro-bind-data window: {args:?}"
    );

    // Exactly one plain `--ro-bind` triple for the pair remains (the generic
    // bind); the MaskFile slot is now `--ro-bind-data`.
    let remaining_plain = args
        .windows(3)
        .filter(|w| w[0] == OsStr::new("--ro-bind") && w[2] == pin.dst.as_os_str())
        .count();
    assert_eq!(
        remaining_plain, 1,
        "only the earlier generic triple remains"
    );

    // No cgroup wrapper => the top-level Command gets a cleared, empty env.
    let envs: Vec<(String, String)> = command
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|v| v.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            )
        })
        .collect();
    assert!(
        envs.is_empty(),
        "plain plan env must be empty after env_clear: {envs:?}"
    );
}

#[cfg(unix)]
#[test]
#[allow(clippy::too_many_lines)] // wrapped-argv coordinate + prepare splice + unit remint assertions
fn r6_p1_1_systemd_wrap_shifts_pin_index_into_wrapped_argv() {
    // Codex R6 P1-1 (systemd coordinate): with a pids limit the planner wraps
    // the bwrap stream in `systemd-run --user --scope ... --` and shifts every
    // pin argv_index by `prefix.len() + 1` (prefix words plus the bwrap
    // program word). prepare_launch splices that shifted coordinate directly
    // in the wrapped argv, remints the `--unit`, and hands the three allowlisted
    // outer env vars to the systemd-run Command. This test does not spawn;
    // the real spawn chain is the R6 flagship below.

    let (_mask, profile) = r6_collision_fixture("sdshift", Some(64), vec!["/bin/true".to_string()]);
    let user_env = r4_systemd_user_env();
    // Pin the outer launcher to the real absolute systemd-run so PATH
    // resolution and the version probe are deterministic on n252.
    let backend = BwrapBackend {
        systemd_run_program: PathBuf::from("/usr/bin/systemd-run"),
        ..BwrapBackend::default().with_systemd_user_env(user_env.clone())
    };
    let plan = backend
        .plan(&profile)
        .expect("systemd-wrapped plan with TasksMax compiles");

    assert!(
        plan.program.is_absolute(),
        "outer program is resolved absolute: {}",
        plan.program.display()
    );
    // Codex R11 F7: canonical identity (the pinned absolute word is a real
    // regular file on n252 and canonicalizes to itself). Codex R12 P2: compare
    // canonical paths rather than the literal spelling so a host where the
    // pinned path is a symlink or the planner canonicalizes the outer program
    // still matches.
    let pinned_systemd_run = Path::new("/usr/bin/systemd-run");
    let expected_systemd_run = std::fs::canonicalize(pinned_systemd_run)
        .unwrap_or_else(|_| pinned_systemd_run.to_path_buf());
    assert_eq!(
        plan.program, expected_systemd_run,
        "the pinned systemd-run must resolve to its canonical form"
    );
    let cg = plan
        .cgroup
        .as_ref()
        .expect("pids_max compiles a cgroup plan");
    assert!(
        cg.properties
            .iter()
            .any(|(key, value)| key == "TasksMax" && value == "64"),
        "TasksMax=64 must be compiled: {:?}",
        cg.properties
    );
    assert!(
        argv_has(&plan.argv, "--property=TasksMax=64"),
        "the TasksMax property is a single `--property=K=V` word: {:?}",
        plan.argv
    );
    // Codex R7 P2-3 / R11 F8: the `--expand-environment=no` flag is emitted
    // iff the outer systemd-run program, probed with the EXACT validated plan
    // env (same cleared-env + envs map as production), reports major >= 254.
    // Codex R12 P2: probe the resolved `plan.program` (canonical outer word)
    // rather than the hardcoded literal, matching the production probe target.
    // Derive the expectation from that probe instead of hardcoding the n252
    // host's systemd 241 answer (the gate matrix also runs on newer systemd
    // and inside the faithful runner).
    let expected_expand = r7_expected_expand_flag(&plan.program, &plan.env);
    assert_eq!(
        argv_has(&plan.argv, "--expand-environment=no"),
        expected_expand,
        "expand-flag presence must match the resolved systemd-run version \
         (program={}, expected={expected_expand}): {:?}",
        plan.program.display(),
        plan.argv
    );
    assert_eq!(
        plan.env, user_env,
        "the allowlisted env reaches only the outer launcher"
    );

    // The prefix's trailing `--` is immediately followed by the bwrap program
    // word (the default backend config spells it bare `bwrap`).
    let first_dashdash = plan
        .argv
        .iter()
        .position(|w| w == OsStr::new("--"))
        .expect("systemd prefix separator");
    assert_eq!(
        plan.argv[first_dashdash + 1],
        OsStr::new("bwrap"),
        "the bwrap program word follows the prefix `--`"
    );

    let pin = &plan.pinned_mounts[0];
    assert_eq!(pin.kind, PinnedMountKind::MaskFile);
    // r6_pair_positions returns both colliding windows in ascending order;
    // the MaskFile pin is recorded at the SECOND (later) triple.
    let positions = r6_pair_positions(&plan.argv, pin);
    assert_eq!(
        positions.len(),
        2,
        "wrapped stream keeps both colliding triples"
    );
    let second = *positions.last().expect("two colliding windows");
    assert_eq!(
        pin.argv_index,
        Some(second),
        "the shifted pin index must coordinate with the wrapped argv slot"
    );
    let unit_at = pair_index(&plan.argv, "--unit", &cg.scope_name)
        .expect("compiled scope --unit value present");
    assert!(
        unit_at < second,
        "the systemd prefix precedes the bwrap mount slots"
    );

    let prepared = plan
        .prepare_launch()
        .expect("prepare rewrites the wrapped slot and remints the unit");
    // Codex R11 F1: the parent process holds NO mask fd — prepare only
    // verifies the pin and drops the verification File. The single mask
    // destination is spliced to the per-ordinal child fd token `"3"` and the
    // launch goes through the trusted Perl/Python interpreter trampoline.
    assert_eq!(
        prepared.pinned_mask_count(),
        1,
        "the one MaskFile pin becomes one spliced mask window"
    );
    assert_eq!(
        prepared.program(),
        Path::new("/usr/bin/systemd-run"),
        "the native target program stays the resolved systemd-run"
    );
    let command = prepared.command();
    // Codex R11 F1 argument layouts:
    //   Perl:   <perl>   -e <script> <esc_prefix> <k> <prog> <target_args...>
    //   Python: <python> -I -S -c <script> <esc_prefix> <k>
    //           <allowed_count> <key...> <prog> <target_args...>
    // Codex R12 P1-2: the Python program index is count-derived. The shared
    // `r11_trampoline_parts` parser performs the identical layout/index
    // assertions (including the Python allowlist framing and the esc-prefix
    // pigeonhole) and returns the script pieces.
    let (trampoline_name, script, _esc_prefix, k, target_program) = r11_trampoline_parts(&prepared);
    assert_eq!(k, "1", "K=1 mask pin passes k=1 to the trampoline");
    assert_eq!(
        target_program,
        prepared.program(),
        "the trampoline target program is the native plan program"
    );
    // The spliced native argv lives in plan-argv coordinates on target_args;
    // the trampoline command args add the interpreter-prefix words before it.
    let args: Vec<OsString> = prepared.target_args().to_vec();

    // Codex R6 P2-3: the prepared `--unit` is a fresh per-launch remint of
    // the compiled scope name; the plan's own argv keeps the compiled name.
    let prepared_unit_at = args
        .windows(2)
        .position(|w| w[0] == OsStr::new("--unit"))
        .expect("prepared argv carries --unit");
    let prepared_unit = args[prepared_unit_at + 1].to_string_lossy().into_owned();
    assert_ne!(
        prepared_unit, cg.scope_name,
        "prepare must remint the scope unit"
    );
    assert!(
        prepared_unit.starts_with(&format!("{}-l", cg.scope_name)),
        "reminted unit `{prepared_unit}` must derive from compiled `{}`",
        cg.scope_name
    );

    // The shifted indexed slot is spliced in the wrapped coordinate. Under
    // R11 each MaskFile ordinal gets its OWN deterministic child fd
    // (`3 + ordinal`); with K=1 the single window references token `"3"`.
    let fd_token = "3".to_string();
    assert!(
        window_eq(
            &args[second..second + 5],
            &[
                "--perms",
                "0444",
                "--ro-bind-data",
                &fd_token,
                pin.dst.to_str().expect("utf8 pin dst"),
            ]
        ),
        "the wrapped indexed slot must become the FD window: {args:?}"
    );
    // The trusted interpreter script synthesizes the per-ordinal fd window
    // from /dev/null (the empty-mask contract) with CLOEXEC cleared and
    // restores escaped env keys before exec. The shared R11 trampoline
    // contract asserts the full Perl/Python script shape (including the
    // per-fd char-device/dup2/CLOEXEC checks and the R10 shell-shape removal).
    r11_assert_trampoline_script(&trampoline_name, &script);

    // The outer trampoline Command carries exactly the three allowlisted env
    // vars, compared against the SAME dynamic map threaded into the backend
    // and the capability probes (R10 F5: no hardcoded /run/user/1000).
    let envs: BTreeMap<String, String> = command
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|v| v.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            )
        })
        .collect();
    assert_eq!(
        envs.len(),
        3,
        "only the allowlisted outer env survives env_clear: {envs:?}"
    );
    assert_eq!(
        envs["XDG_RUNTIME_DIR"],
        user_env["XDG_RUNTIME_DIR"].to_string_lossy()
    );
    assert_eq!(
        envs["DBUS_SESSION_BUS_ADDRESS"],
        user_env["DBUS_SESSION_BUS_ADDRESS"].to_string_lossy()
    );
    assert_eq!(envs["PATH"], user_env["PATH"].to_string_lossy());
}

#[cfg(unix)]
/// Shared body for the Codex R6 P1-2 kernel-order `..` resolution cases:
/// build the case's mount list against a fresh scratch dir, plan with the
/// Engine profile + LoopbackOnly isolation, and assert the diagnostic carries
/// every required needle and none of the forbidden ones. Each case keeps its
/// own mount data, rationale comment and `cfg(unix)` gate at the call site.
fn r6_p1_2_run_case(
    name: &str,
    scratch_label: &str,
    build_mounts: impl FnOnce(&Path) -> Vec<MountSpec>,
    expect: &str,
    present: &[&str],
    absent: &[&str],
) {
    let scratch = r2_scratch(scratch_label);
    let profile = r4_engine_profile(
        name,
        build_mounts(&scratch),
        r4_isolation(false, NetworkPolicy::LoopbackOnly),
    );
    let err = BwrapBackend::default().plan(&profile).expect_err(expect);
    let message = err.to_string();
    assert_text_contains(&message, present);
    assert_text_absent(&message, absent);
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn r6_p1_2_case_a_raw_dotdot_through_alias_hits_earlier_shield() {
    // Codex R6 P1-2 case A (brief-mandated): an earlier non-root Tmpfs at
    // `/dst/shield`, a sandbox symlink `/a -> /dst/child`, and a later
    // RoBind at the RAW spelling `/a/../shield`. Kernel-order resolution
    // expands `/a` to `/dst/child` and the following `..` pops the expanded
    // top frame, yielding `/dst/shield`; the order-aware shield check must
    // reject the bind instead of folding the lexical `..` away incorrectly.
    r6_p1_2_run_case(
        "r6-p1-2-case-a",
        "r6-p1-2-a",
        |scratch| {
            vec![
                MountSpec::Tmpfs {
                    dst: PathBuf::from("/dst/shield"),
                    size_bytes: None,
                },
                MountSpec::Symlink {
                    target: PathBuf::from("/dst/child"),
                    link: PathBuf::from("/a"),
                },
                MountSpec::RoBind {
                    src: scratch.to_path_buf(),
                    dst: PathBuf::from("/a/../shield"),
                },
                // Writable-root requirement only; unique path, no overlap.
                MountSpec::Tmpfs {
                    dst: PathBuf::from("/tmp/r6-p1-2-a-writable"),
                    size_bytes: None,
                },
            ]
        },
        "raw /a/../shield through the /a alias must hit the /dst/shield shield",
        &["/dst/shield", "earlier non-root Tmpfs shield"],
        &[],
    );
}

#[cfg(unix)]
#[test]
fn r6_p1_2_case_b_chained_symlink_dotdot_hits_earlier_shield() {
    // Codex R6 P1-2 case B (brief-mandated): a chained alias `/s ->
    // /a/../shield` where `/a -> /dst/child`; a RoBind at `/s` must resolve
    // through BOTH the nested raw `..` inside the alias target and the `/a`
    // expansion to `/dst/shield`, and be rejected by the same shield rule.
    r6_p1_2_run_case(
        "r6-p1-2-case-b",
        "r6-p1-2-b",
        |scratch| {
            vec![
                MountSpec::Tmpfs {
                    dst: PathBuf::from("/dst/shield"),
                    size_bytes: None,
                },
                MountSpec::Symlink {
                    target: PathBuf::from("/dst/child"),
                    link: PathBuf::from("/a"),
                },
                MountSpec::Symlink {
                    target: PathBuf::from("/a/../shield"),
                    link: PathBuf::from("/s"),
                },
                MountSpec::RoBind {
                    src: scratch.to_path_buf(),
                    dst: PathBuf::from("/s"),
                },
                MountSpec::Tmpfs {
                    dst: PathBuf::from("/tmp/r6-p1-2-b-writable"),
                    size_bytes: None,
                },
            ]
        },
        "the chained /s -> /a/../shield alias must resolve onto /dst/shield and be rejected",
        &["/dst/shield", "earlier non-root Tmpfs shield"],
        &[],
    );
}

#[cfg(unix)]
#[test]
fn r6_p1_2_raw_dotdot_non_shield_form_passes_layout_then_lexical_guard() {
    // Contract companion to cases A/B: `/a/../ok` through `/a -> /dst/child`
    // kernel-order resolves to `/dst/ok`, which does NOT overlap the earlier
    // `/dst/shield` Tmpfs, so the order-aware layout pass accepts it. The
    // later native emission still applies the strict lexical `..` guard to
    // bind destinations and fails closed with the dotdot reason. This pins the
    // two-layer contract: the layout walker understands raw dotdot for shield
    // adjudication, while emitted argv never carries a literal `..` path.
    r6_p1_2_run_case(
        "r6-p1-2-positive",
        "r6-p1-2-positive",
        |scratch| {
            vec![
                MountSpec::Tmpfs {
                    dst: PathBuf::from("/dst/shield"),
                    size_bytes: None,
                },
                MountSpec::Symlink {
                    target: PathBuf::from("/dst/child"),
                    link: PathBuf::from("/a"),
                },
                MountSpec::RoBind {
                    src: scratch.to_path_buf(),
                    dst: PathBuf::from("/a/../ok"),
                },
                MountSpec::Tmpfs {
                    dst: PathBuf::from("/tmp/r6-p1-2-pos-writable"),
                    size_bytes: None,
                },
            ]
        },
        "a literal '..' bind destination is still refused at emission",
        &["'..'"],
        &["earlier non-root Tmpfs shield"],
    );
}

#[cfg(unix)]
#[test]
#[allow(clippy::too_many_lines)] // dual-exposure bind proof: fixture identity, socket, two-path audit
fn r6_p1_3_dual_exposure_same_inode_walked_under_both_non_ancestor_paths() {
    // Codex R6 P1-3: inside ONE bound tree the faithful runner bind-mounts
    // `.../r6-p1-3-dual/tree/real` at the non-ancestor sibling
    // `.../r6-p1-3-dual/tree/second` (same dev:ino). A Unix socket created in
    // `real` is thus exposed at two host paths through the single bind of
    // `tree`. The R6 active-ancestor DFS walk (insert on Enter, remove on
    // Exit) must record BOTH exposures and adjudicate each under its own
    // sandbox path; the pre-R6 tree-wide `visited: BTreeSet<(dev,ino)>`
    // skipped the second exposure entirely.
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let dual = PathBuf::from("/tmp/r6-p1-3-dual/tree");
    let real = dual.join("real");
    let second = dual.join("second");

    // Plain-host safety: the dual submount exists only when the test binary
    // runs under /tmp/pr410-r6-faithful/runner.sh. Without the identity the
    // regression is environmental; skip cleanly (the gate always uses runner).
    let (Ok(real_meta), Ok(second_meta)) = (std::fs::metadata(&real), std::fs::metadata(&second))
    else {
        eprintln!("R6_P1_3_SKIP: dual fixture dirs absent (not under the faithful runner)");
        return;
    };
    if real_meta.dev() != second_meta.dev() || real_meta.ino() != second_meta.ino() {
        eprintln!("R6_P1_3_SKIP: `second` is not a bind of `real` (dev/ino differ)");
        return;
    }

    // Clear stale socket entries from earlier runs. The two paths are one
    // inode via the runner bind, so removing through `real` clears both views;
    // the fixture directories themselves are never removed (that would orphan
    // the runner's bind to the old inode).
    if let Ok(entries) = std::fs::read_dir(&real) {
        for entry in entries.flatten() {
            let _ = std::fs::remove_file(entry.path());
        }
    }

    let nonce = r5_nonce("p13dual");
    let sock_name = format!("sock-{nonce}");
    let real_sock = real.join(&sock_name);
    let second_sock = second.join(&sock_name);
    let listener = r2_bind_short_socket(&real_sock);

    // Fixture proof: both path spellings name the same socket inode.
    let real_lstat = std::fs::symlink_metadata(&real_sock).expect("lstat real socket");
    let second_lstat = std::fs::symlink_metadata(&second_sock).expect("lstat second socket");
    assert!(real_lstat.file_type().is_socket(), "real path is a socket");
    assert!(
        second_lstat.file_type().is_socket(),
        "second path is a socket"
    );
    assert_eq!(real_lstat.dev(), second_lstat.dev());
    assert_eq!(real_lstat.ino(), second_lstat.ino());

    // ---- Scenario A: later Tmpfs shields cover BOTH sandbox exposures ----
    let profile_a = r4_engine_profile(
        "r6-p1-3-dual-covered",
        vec![
            MountSpec::RoBind {
                src: dual.clone(),
                dst: PathBuf::from("/r6-p1-3-view"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-3-view/real"),
                size_bytes: None,
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-3-view/second"),
                size_bytes: None,
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/tmp/r6-p1-3-a-write"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan_a = BwrapBackend::default()
        .plan(&profile_a)
        .expect("both socket exposures covered by later Tmpfs => plan Ok");
    let record_a = plan_a
        .audited_dirs
        .iter()
        .find(|d| d.src == dual)
        .expect("exactly one AuditedDir record for the single dual-tree bind");
    assert!(
        record_a.check_sockets,
        "mask-on Engine record runs the socket walk"
    );
    let known: Vec<String> = record_a
        .known_sockets
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    assert!(
        known.contains(&real_sock.to_string_lossy().into_owned()),
        "the `real` exposure must be recorded: {known:?}"
    );
    assert!(
        known.contains(&second_sock.to_string_lossy().into_owned()),
        "the non-ancestor `second` exposure of the SAME inode must also be \
         recorded (R6 P1-3 regression): {known:?}"
    );
    assert_eq!(
        record_a.known_sockets.len(),
        2,
        "every exposed host socket PATH is stored (sorted/dedup by path): {:?}",
        record_a.known_sockets
    );
    plan_a
        .verify_pinned_mounts()
        .expect("launch re-walk re-discovers both recorded sockets and passes");

    // ---- Scenario B: only the `real` exposure is covered; `second` is open ----
    let profile_b = r4_engine_profile(
        "r6-p1-3-dual-uncovered",
        vec![
            MountSpec::RoBind {
                src: dual.clone(),
                dst: PathBuf::from("/r6-p1-3-view-b"),
            },
            // Covers only `/r6-p1-3-view-b/real/sock-*`.
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-3-view-b/real"),
                size_bytes: None,
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/tmp/r6-p1-3-b-write"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let err_b = BwrapBackend::default()
        .plan(&profile_b)
        .expect_err("the uncovered `second` exposure must fail socket adjudication");
    let message_b = err_b.to_string();
    assert!(
        message_b.contains(&second_sock.to_string_lossy().to_string()),
        "the rejection must name the second HOST exposure path: {message_b}"
    );
    assert!(
        message_b.contains("/r6-p1-3-view-b/second/sock-"),
        "the rejection must name the uncovered SANDBOX path: {message_b}"
    );
    assert!(
        !message_b.contains(&real_sock.to_string_lossy().to_string())
            || message_b.contains("second"),
        "the covered `real` exposure is not the adjudicated failure: {message_b}"
    );

    drop(listener);
}

// ---------------------------------------------------------------------------
// R6 P1-4: rich AuditedSourceKind coverage (SymlinkToFile / DanglingSymlink /
// SpecialNode) and the gate mask-OFF record contract plus post-plan tamper
// detection. Every generic bind source must survive classification into a
// launch-verifiable record instead of being silently dropped.
// ---------------------------------------------------------------------------

/// A scratch tree exercising every R6 rich source classification at once.
#[allow(dead_code)] // `root` is the RAII owner retained for scope-end cleanup
struct R6RichTree {
    root: R2Scratch,
    dir_src: PathBuf,
    file_src: PathBuf,
    link_file: PathBuf,
    dangling: PathBuf,
    dangling_target: PathBuf,
    fifo: PathBuf,
    rw_dir: PathBuf,
    dir_dev: u64,
    dir_ino: u64,
    file_dev: u64,
    file_ino: u64,
    fifo_dev: u64,
    fifo_ino: u64,
    rw_dev: u64,
    rw_ino: u64,
}

/// Build the rich-kind fixture tree. The FIFO is created with the system
/// `mkfifo` utility because stable `std` has no `mkfifo` API.
fn r6_rich_tree(label: &str) -> R6RichTree {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let root = r2_scratch(&format!("p14-{label}"));

    let dir_src = root.join("tree-dir");
    std::fs::create_dir_all(dir_src.join("inside")).expect("create rich dir tree");
    std::fs::write(dir_src.join("inside/keep.txt"), b"dir tree content\n").unwrap();

    let file_src = root.join("plain-file.txt");
    std::fs::write(&file_src, b"plain regular file\n").unwrap();
    std::fs::set_permissions(&file_src, PermissionsExt::from_mode(0o644)).unwrap();

    // Relative symlink to the regular file: the raw read_link spelling is the
    // relative word; the followed identity equals `file_src`.
    let link_file = root.join("link-to-file");
    std::os::unix::fs::symlink(Path::new("plain-file.txt"), &link_file)
        .expect("symlink to regular file");

    // Dangling symlink with an ABSOLUTE target that does not exist yet.
    let dangling_target = root.join(format!("absent-target-{}", r5_nonce("p14dang")));
    let dangling = root.join("dangling-link");
    std::os::unix::fs::symlink(&dangling_target, &dangling).expect("dangling symlink");

    // Real FIFO node.
    let fifo = root.join("fifo-node");
    let mkfifo = std::process::Command::new("/usr/bin/mkfifo")
        .arg(&fifo)
        .status()
        .expect("spawn /usr/bin/mkfifo");
    assert!(mkfifo.success(), "/usr/bin/mkfifo failed: {mkfifo:?}");
    assert!(
        std::fs::symlink_metadata(&fifo)
            .unwrap()
            .file_type()
            .is_fifo(),
        "fixture node must be a FIFO"
    );

    let rw_dir = root.join("rw-dir");
    std::fs::create_dir_all(&rw_dir).expect("create rw dir");
    std::fs::write(rw_dir.join("work.txt"), b"writable tree\n").unwrap();

    let dir_meta = std::fs::symlink_metadata(&dir_src).unwrap();
    let file_meta = std::fs::symlink_metadata(&file_src).unwrap();
    let fifo_meta = std::fs::symlink_metadata(&fifo).unwrap();
    let rw_meta = std::fs::symlink_metadata(&rw_dir).unwrap();
    R6RichTree {
        root,
        dir_src,
        file_src,
        link_file,
        dangling,
        dangling_target,
        fifo,
        rw_dir,
        dir_dev: dir_meta.dev(),
        dir_ino: dir_meta.ino(),
        file_dev: file_meta.dev(),
        file_ino: file_meta.ino(),
        fifo_dev: fifo_meta.dev(),
        fifo_ino: fifo_meta.ino(),
        rw_dev: rw_meta.dev(),
        rw_ino: rw_meta.ino(),
    }
}

/// A GateBuild-kind profile with valid SG-4 isolation (mask ON) used by the
/// R6 record/credential/cargo-bind regression fixtures.
fn r6_gate_profile_mask_off(name: &str, mounts: Vec<MountSpec>) -> SandboxProfile {
    SandboxProfile {
        kind: SandboxKind::GateBuild,
        name: name.to_string(),
        workdir: None,
        mounts,
        env: EnvPolicy::default(),
        isolation: gate_isolation(true),
        limits: ResourceLimits::default(),
        command: vec!["/bin/true".to_string()],
    }
}

/// Find the audited record whose normalized host source equals `src`.
fn r6_record_for<'a>(plan: &'a spawn_sandbox::ExecutionPlan, src: &Path) -> &'a AuditedDir {
    let key = normalize_abs_path(src).expect("normalize fixture source");
    plan.audited_dirs
        .iter()
        .find(|d| d.src == key)
        .unwrap_or_else(|| {
            panic!(
                "no AuditedDir record for {}; records: {:?}",
                key.display(),
                plan.audited_dirs
            )
        })
}

#[cfg(unix)]
#[test]
#[allow(clippy::too_many_lines)] // every rich source kind gets a record/identity assertion
fn r6_p1_4_engine_mask_on_records_all_rich_kinds() {
    // Codex R6 P1-4: with the socket mask ON, every generic bind source class
    // gets a rich launch record with the exact kind/identity and the correct
    // check_sockets / allow_cargo_exception contract.
    use std::os::unix::fs::MetadataExt;

    let tree = r6_rich_tree("all-kinds");

    let profile = r4_engine_profile(
        "r6-p1-4-all-rich-kinds",
        vec![
            MountSpec::RoBind {
                src: tree.dir_src.clone(),
                dst: PathBuf::from("/r6-p1-4-dir"),
            },
            MountSpec::RoBind {
                src: tree.file_src.clone(),
                dst: PathBuf::from("/r6-p1-4-file"),
            },
            MountSpec::RoBindTry {
                src: tree.link_file.clone(),
                dst: PathBuf::from("/r6-p1-4-link-file"),
            },
            MountSpec::RoBindTry {
                src: tree.dangling.clone(),
                dst: PathBuf::from("/r6-p1-4-dangling"),
            },
            MountSpec::RoBind {
                src: tree.fifo.clone(),
                dst: PathBuf::from("/r6-p1-4-fifo"),
            },
            MountSpec::RwBind {
                src: tree.rw_dir.clone(),
                dst: PathBuf::from("/r6-p1-4-rw"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-4-write"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("rich-kind profile plans");
    assert_eq!(
        plan.audited_dirs.len(),
        6,
        "one record per generic bind: {:?}",
        plan.audited_dirs
    );

    let dir_rec = r6_record_for(&plan, &tree.dir_src);
    assert_eq!(
        dir_rec.kind,
        AuditedSourceKind::Directory {
            dev: tree.dir_dev,
            ino: tree.dir_ino
        }
    );
    assert!(dir_rec.check_sockets, "real directory runs the socket walk");
    assert_eq!(
        dir_rec.allow_cargo_exception,
        Some(true),
        "RoBind is read-only => cargo flag Some(true)"
    );
    assert!(!dir_rec.is_gate);
    assert!(dir_rec.known_sockets.is_empty());

    let file_rec = r6_record_for(&plan, &tree.file_src);
    assert_eq!(
        file_rec.kind,
        AuditedSourceKind::RegularFile {
            dev: tree.file_dev,
            ino: tree.file_ino
        }
    );
    assert_eq!(file_rec.dev, tree.file_dev);
    assert_eq!(file_rec.ino, tree.file_ino);
    assert_eq!(file_rec.allow_cargo_exception, Some(true));

    let link_rec = r6_record_for(&plan, &tree.link_file);
    let target_meta = std::fs::metadata(&tree.link_file).unwrap();
    assert_eq!(
        link_rec.kind,
        AuditedSourceKind::SymlinkToFile {
            link_target: PathBuf::from("plain-file.txt"),
            target_dev: target_meta.dev(),
            target_ino: target_meta.ino(),
        }
    );
    assert!(
        !link_rec.check_sockets,
        "symlink-to-file has no tree socket walk"
    );
    assert_eq!(
        link_rec.allow_cargo_exception,
        Some(true),
        "RoBindTry is read-only => cargo flag Some(true)"
    );

    let dang_rec = r6_record_for(&plan, &tree.dangling);
    assert_eq!(
        dang_rec.kind,
        AuditedSourceKind::DanglingSymlink {
            link_target: tree.dangling_target.clone()
        }
    );
    assert!(!dang_rec.check_sockets);
    assert_eq!(dang_rec.allow_cargo_exception, Some(true));

    let fifo_rec = r6_record_for(&plan, &tree.fifo);
    assert_eq!(
        fifo_rec.kind,
        AuditedSourceKind::SpecialNode {
            category: "fifo".to_string()
        }
    );
    assert_eq!(fifo_rec.dev, tree.fifo_dev);
    assert_eq!(fifo_rec.ino, tree.fifo_ino);
    assert!(!fifo_rec.check_sockets);
    assert_eq!(fifo_rec.allow_cargo_exception, Some(true));

    let rw_rec = r6_record_for(&plan, &tree.rw_dir);
    assert_eq!(
        rw_rec.kind,
        AuditedSourceKind::Directory {
            dev: tree.rw_dev,
            ino: tree.rw_ino
        }
    );
    assert!(rw_rec.check_sockets);
    assert_eq!(
        rw_rec.allow_cargo_exception,
        Some(false),
        "RwBind must never carry the .cargo read-only exception (R6 P1-5 / R7 P2-6 Option)"
    );

    plan.verify_pinned_mounts()
        .expect("all rich records verify while fixtures are unchanged");
}

#[cfg(unix)]
#[test]
fn r6_p1_4_symlink_to_file_inode_swap_detected() {
    // Codex R6 P1-4: a SymlinkToFile record pins the raw link spelling AND the
    // followed regular-file identity; replacing the target inode via rename
    // (same relative link word) must be rejected at launch verification.
    use std::os::unix::fs::MetadataExt;

    let root = r2_scratch("p14-link-file-swap");
    let target = root.join("real-a.txt");
    std::fs::write(&target, b"original target inode\n").unwrap();
    let link = root.join("link-to-a");
    std::os::unix::fs::symlink(Path::new("real-a.txt"), &link).expect("relative link to file");

    let profile = r4_engine_profile(
        "r6-p1-4-link-file-swap",
        vec![
            MountSpec::RoBindTry {
                src: link.clone(),
                dst: PathBuf::from("/r6-p1-4-swap-link"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-4-swap-write"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("symlink-to-file profile plans");
    assert_eq!(plan.audited_dirs.len(), 1);
    assert!(matches!(
        plan.audited_dirs[0].kind,
        AuditedSourceKind::SymlinkToFile { .. }
    ));
    plan.verify_pinned_mounts()
        .expect("unchanged symlink-to-file verifies");

    // Replace the TARGET inode via rename-over so the link spelling and raw
    // read_link target stay identical but the followed identity changes.
    let replacement = root.join("real-a-new.txt");
    std::fs::write(&replacement, b"replacement target with a different inode\n").unwrap();
    std::fs::rename(&replacement, &target).expect("rename replacement over planned target");
    let now = std::fs::metadata(&link).unwrap();
    let recorded_ino = match &plan.audited_dirs[0].kind {
        AuditedSourceKind::SymlinkToFile { target_ino, .. } => *target_ino,
        _ => panic!("expected SymlinkToFile record"),
    };
    assert_ne!(
        now.ino(),
        recorded_ino,
        "the swap must change the followed inode for this test to have teeth"
    );

    let err = plan
        .verify_pinned_mounts()
        .expect_err("inode-swapped symlink-to-file must be rejected");
    let message = err.to_string();
    assert!(message.contains("symlink-to-file target"), "{message}");
    assert!(
        message.contains("identity changed since planning"),
        "{message}"
    );
}

#[cfg(unix)]
#[test]
fn r6_p1_4_dangling_target_appears_detected() {
    // Codex R6 P1-4: a DanglingSymlink record requires the target to stay
    // absent; materializing it after planning aborts launch.
    let tree = r6_rich_tree("dangling-appears");

    let profile = r4_engine_profile(
        "r6-p1-4-dangling-appears",
        vec![
            MountSpec::RoBindTry {
                src: tree.dangling.clone(),
                dst: PathBuf::from("/r6-p1-4-dang-appear"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-4-dang-write"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("dangling profile plans");
    assert!(matches!(
        plan.audited_dirs[0].kind,
        AuditedSourceKind::DanglingSymlink { .. }
    ));
    plan.verify_pinned_mounts()
        .expect("still-dangling link verifies");

    std::fs::write(&tree.dangling_target, b"the target now exists\n")
        .expect("materialize the formerly dangling target");
    let err = plan
        .verify_pinned_mounts()
        .expect_err("a materialized dangling target must be rejected");
    let message = err.to_string();
    assert!(message.contains("target now exists"), "{message}");
    assert!(message.contains("dangling"), "{message}");
}

#[cfg(unix)]
#[test]
fn r6_p1_4_fifo_category_change_detected() {
    // Codex R6 P1-4: a SpecialNode record pins the stable category token;
    // replacing a FIFO with a plain regular file at the same path is caught.
    let tree = r6_rich_tree("fifo-category");

    let profile = r4_engine_profile(
        "r6-p1-4-fifo-category",
        vec![
            MountSpec::RoBind {
                src: tree.fifo.clone(),
                dst: PathBuf::from("/r6-p1-4-fifo-cat"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-4-fifo-write"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("fifo profile plans");
    assert_eq!(
        plan.audited_dirs[0].kind,
        AuditedSourceKind::SpecialNode {
            category: "fifo".to_string()
        }
    );
    plan.verify_pinned_mounts()
        .expect("unchanged FIFO verifies");

    std::fs::remove_file(&tree.fifo).expect("remove the FIFO node");
    std::fs::write(&tree.fifo, b"now a regular file\n").expect("write regular replacement");

    let err = plan
        .verify_pinned_mounts()
        .expect_err("a category-changed special node must be rejected");
    let message = err.to_string();
    assert!(
        message.contains("category changed since planning"),
        "{message}"
    );
    assert!(message.contains("fifo"), "{message}");
}

#[cfg(unix)]
#[test]
#[allow(clippy::similar_names)] // parallel ro_/rw_ fixture trees and records are intentional read/write pairs
fn r6_p1_4_gate_mask_off_records_without_socket_walk() {
    // Codex R6 P1-4: a Gate profile with mask_host_sockets=false performs no
    // socket walk, but every generic bind is STILL recorded with
    // is_gate=true / check_sockets=false / empty known_sockets so launch
    // identity and credential rechecks run. The cargo exception flag follows
    // the mount kind (RoBind/RoBindTry true, RwBind false).
    use std::os::unix::fs::MetadataExt;

    let root = r2_scratch("p14-gate-mask-off");
    let ro_dir = root.join("gate-ro-tree");
    std::fs::create_dir_all(ro_dir.join("sub")).unwrap();
    std::fs::write(ro_dir.join("sub/keep.txt"), b"ok\n").unwrap();
    let rw_dir = root.join("gate-rw-tree");
    std::fs::create_dir_all(&rw_dir).unwrap();
    std::fs::write(rw_dir.join("work.txt"), b"ok\n").unwrap();
    // A plain regular-file bind (a top-level SYMLINK bind under /tmp is the
    // separate R6 P2-4 rejection case covered by r6_p2_4_*).
    let file_src = root.join("toolchain-file.txt");
    std::fs::write(&file_src, b"tool\n").unwrap();
    let file_meta = std::fs::symlink_metadata(&file_src).unwrap();

    let profile = r6_gate_profile_mask_off(
        "r6-p1-4-gate-mask-off",
        vec![
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-4-g5-shield"),
                size_bytes: None,
            },
            MountSpec::RoBind {
                src: ro_dir.clone(),
                dst: PathBuf::from("/r6-p1-4-g5-ro"),
            },
            MountSpec::RwBind {
                src: rw_dir.clone(),
                dst: PathBuf::from("/r6-p1-4-g5-rw"),
            },
            MountSpec::RoBind {
                src: file_src.clone(),
                dst: PathBuf::from("/r6-p1-4-g5-file"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-4-g5-write"),
                size_bytes: None,
            },
        ],
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("gate mask-off profile plans");
    assert_eq!(
        plan.audited_dirs.len(),
        3,
        "three generic binds recorded: {:?}",
        plan.audited_dirs
    );

    let ro_rec = r6_record_for(&plan, &ro_dir);
    assert!(ro_rec.is_gate);
    assert!(ro_rec.check_sockets, "mask on => socket walk was performed");
    assert!(ro_rec.known_sockets.is_empty());
    assert!(
        ro_rec.allow_cargo_exception == Some(true),
        "RoBind => read-only cargo flag Some(true)"
    );
    assert!(matches!(ro_rec.kind, AuditedSourceKind::Directory { .. }));
    assert_eq!(
        ro_rec.shield_roots,
        vec![PathBuf::from("/r6-p1-4-g5-shield")]
    );

    let rw_rec = r6_record_for(&plan, &rw_dir);
    assert!(rw_rec.is_gate);
    assert!(rw_rec.check_sockets);
    assert!(rw_rec.known_sockets.is_empty());
    assert_eq!(
        rw_rec.allow_cargo_exception,
        Some(false),
        "RwBind => strict cargo policy (R6 P1-5 / R7 P2-6)"
    );

    let file_rec = r6_record_for(&plan, &file_src);
    assert!(file_rec.is_gate);
    assert!(
        file_rec.check_sockets,
        "mask on => directory/file binds carry the socket-walk flag"
    );
    assert!(file_rec.known_sockets.is_empty());
    assert_eq!(file_rec.allow_cargo_exception, Some(true));
    assert_eq!(
        file_rec.kind,
        AuditedSourceKind::RegularFile {
            dev: file_meta.dev(),
            ino: file_meta.ino()
        }
    );

    plan.verify_pinned_mounts()
        .expect("gate mask-off records verify with clean trees");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r6_p1_4_gate_mask_off_credential_planted_after_plan_rejected() {
    // Codex R6 P1-4: even with the socket mask off, a Gate RwBind Directory
    // record re-runs the recursive credential scan at verify time; a
    // credential store planted after planning aborts launch.
    let root = r2_scratch("p14-gate-plant-cred");
    let rw_dir = root.join("gate-workspace");
    std::fs::create_dir_all(&rw_dir).unwrap();
    std::fs::write(rw_dir.join("Cargo.toml"), b"[package]\nname='gate'\n").unwrap();

    let profile = r6_gate_profile_mask_off(
        "r6-p1-4-gate-plant-cred",
        vec![
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-4-g6-shield"),
                size_bytes: None,
            },
            MountSpec::RwBind {
                src: rw_dir.clone(),
                dst: PathBuf::from("/r6-p1-4-g6-ws"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-4-g6-write"),
                size_bytes: None,
            },
        ],
    );
    let plan = BwrapBackend::default()
        .plan(&profile)
        .expect("clean gate workspace plans");
    assert_eq!(plan.audited_dirs.len(), 1);
    plan.verify_pinned_mounts()
        .expect("clean gate workspace verifies before planting");

    // Plant an SSH credential store AFTER planning (the TOCTOU the record
    // re-scan exists to close). The `.ssh` directory entry itself is the
    // first denied component the tree walk reports.
    let ssh_dir = rw_dir.join(".ssh");
    std::fs::create_dir_all(&ssh_dir).unwrap();
    std::fs::write(
        ssh_dir.join("id_rsa"),
        b"-----BEGIN OPENSSH PRIVATE KEY-----\n",
    )
    .expect("plant id_rsa");

    let err = plan
        .verify_pinned_mounts()
        .expect_err("a credential planted after planning must refuse launch");
    let message = err.to_string();
    assert!(message.contains("credential entry"), "{message}");
    assert!(message.contains(".ssh"), "{message}");
    assert!(message.contains("after planning"), "{message}");
}

// ---------------------------------------------------------------------------
// R6 P1-5 / P2-2 / P2-3 / P2-4 / P2-5: cargo tiering, pre-R6 JSON
// compatibility, per-launch unit reminting, top-level symlink shield audit,
// and the colon-in-toolchain-path rejection.
// ---------------------------------------------------------------------------

/// Extract the value of the separate `--unit <value>` argv window.
fn r6_unit_value(args: &[OsString]) -> String {
    args.windows(2)
        .position(|w| w[0] == OsStr::new("--unit"))
        .map(|i| args[i + 1].to_string_lossy().into_owned())
        .expect("argv carries a separate --unit window")
}

#[cfg(unix)]
#[test]
fn r6_p1_5_workspace_validator_rejects_cargo_bin_but_approved_accepts_readonly() {
    // Codex R6 P1-5: the `.cargo/registry`|`.cargo/bin` carve-out exists ONLY
    // for the read-only approved-toolchain validator. The writable workspace
    // validator must reject every `.cargo` tree, while the approved validator
    // accepts the real bin/registry trees and still denies a credential leaf
    // nested inside them.
    let root = r2_scratch("p15-cargo-bin-validator");
    let home = root.join("home");
    let cargo_bin = home.join(".cargo/bin");
    std::fs::create_dir_all(&cargo_bin).unwrap();
    for shim in ["cargo", "rustc", "rustup"] {
        let shim_path = cargo_bin.join(shim);
        std::fs::write(
            &shim_path,
            b"#!/bin/sh\nexec /data00/spawn-toolchain/cargo/bin/cargo \"$@\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&shim_path, PermissionsExt::from_mode(0o755)).unwrap();
    }
    let cargo_registry = home.join(".cargo/registry");
    std::fs::create_dir_all(cargo_registry.join("cache/index")).unwrap();
    std::fs::write(cargo_registry.join("cache/index/foo"), b"index\n").unwrap();

    let approved_bin = validate_approved_toolchain_path(&cargo_bin, &home)
        .expect("approved read-only ~/.cargo/bin (PATH shim dir) is accepted");
    assert!(
        approved_bin.ends_with(Path::new(".cargo/bin")),
        "approved path normalized: {approved_bin:?}"
    );
    validate_approved_toolchain_path(&cargo_registry, &home)
        .expect("approved read-only ~/.cargo/registry (cache carve-out) is accepted");

    let ws_bin_err = validate_workspace_path(&cargo_bin, &home)
        .expect_err("a writable workspace rooted at ~/.cargo/bin must fail closed");
    assert!(ws_bin_err.to_string().contains(".cargo"), "{}", ws_bin_err);
    let ws_reg_err = validate_workspace_path(&cargo_registry, &home)
        .expect_err("a writable workspace under ~/.cargo/registry must fail closed");
    assert!(ws_reg_err.to_string().contains(".cargo"), "{}", ws_reg_err);

    // The carve-out never masks a credential leaf inside the cargo tree.
    std::fs::write(cargo_bin.join("credentials"), b"token\n").unwrap();
    let cred_err = validate_approved_toolchain_path(&cargo_bin, &home)
        .expect_err("~/.cargo/bin/credentials must still be denied with the carve-out");
    assert!(cred_err.to_string().contains("credentials"), "{cred_err}");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
#[allow(clippy::similar_names)] // rw_profile/ro_profile are the rejected-vs-allowed twin plans
fn r6_p1_5_gate_rwbind_cargo_bin_rejected_robind_allowed_with_flag() {
    // Codex R6 P1-5 at the gate planner: the SAME real ~/.cargo/bin tree is
    // rejected as a writable RwBind source (strict cargo policy) but plans as a
    // read-only RoBind with allow_cargo_exception=true on its AuditedDir.
    let root = r2_scratch("p15-gate-cargo-bind");
    let home = root.join("home");
    let cargo_bin = home.join(".cargo/bin");
    std::fs::create_dir_all(&cargo_bin).unwrap();
    let cargo_shim = cargo_bin.join("cargo");
    std::fs::write(&cargo_shim, b"#!/bin/sh\nexec cargo \"$@\"\n").unwrap();
    std::fs::set_permissions(&cargo_shim, PermissionsExt::from_mode(0o755)).unwrap();

    let rw_profile = r6_gate_profile_mask_off(
        "r6-p1-5-cargo-rw",
        vec![
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-5-shield"),
                size_bytes: None,
            },
            MountSpec::RwBind {
                src: cargo_bin.clone(),
                dst: PathBuf::from("/r6-p1-5-cargo-rw"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-5-write-rw"),
                size_bytes: None,
            },
        ],
    );
    let rw_err = BwrapBackend::default()
        .plan(&rw_profile)
        .expect_err("a Gate RwBind rooted at ~/.cargo/bin must be rejected");
    let rw_msg = rw_err.to_string();
    assert!(rw_msg.contains(".cargo"), "{rw_msg}");

    let ro_profile = r6_gate_profile_mask_off(
        "r6-p1-5-cargo-ro",
        vec![
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-5-shield-ro"),
                size_bytes: None,
            },
            MountSpec::RoBind {
                src: cargo_bin.clone(),
                dst: PathBuf::from("/r6-p1-5-cargo-ro"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p1-5-write-ro"),
                size_bytes: None,
            },
        ],
    );
    let plan = BwrapBackend::default()
        .plan(&ro_profile)
        .expect("a Gate RoBind of the approved ~/.cargo/bin tree must plan");
    assert_eq!(plan.audited_dirs.len(), 1);
    let rec = &plan.audited_dirs[0];
    assert!(rec.is_gate);
    assert_eq!(
        rec.allow_cargo_exception,
        Some(true),
        "the RoBind record must carry the read-only cargo exception flag"
    );
    assert!(matches!(rec.kind, AuditedSourceKind::Directory { .. }));
    plan.verify_pinned_mounts()
        .expect("the cargo bin tree verifies while unchanged");

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r6_p2_2_legacy_json_audited_dir_deserializes_and_verifies() {
    // Codex R6 P2-2: a pre-R6 AuditedDir JSON record omits `kind` (and the
    // R6 `check_sockets` bool). It must deserialize to LegacyDirectory with
    // check_sockets defaulting to true and verify against the top-level
    // dev/ino fields; an inode swap must produce the legacy-specific error.
    use std::os::unix::fs::MetadataExt;

    let root = r2_scratch("p22-legacy-json");
    let dir = root.join("legacy-audit-tree");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("keep.txt"), b"legacy tree\n").unwrap();
    let meta = std::fs::symlink_metadata(&dir).unwrap();

    let json = format!(
        r#"{{
  "program": "/usr/bin/bwrap",
  "argv": [],
  "env": {{}},
  "workdir": null,
  "cgroup": null,
  "notes": [],
  "pinned_mounts": [],
  "audited_dirs": [
    {{
      "src": "{src}",
      "dst": "/r6-p2-2-legacy",
      "dev": {dev},
      "ino": {ino},
      "is_gate": false
    }}
  ]
}}"#,
        src = dir.display(),
        dev = meta.dev(),
        ino = meta.ino()
    );
    let plan: spawn_sandbox::ExecutionPlan =
        serde_json::from_str(&json).expect("pre-R6 JSON (no kind/check_sockets) must deserialize");
    assert_eq!(plan.audited_dirs.len(), 1);
    let record = &plan.audited_dirs[0];
    assert_eq!(record.kind, AuditedSourceKind::LegacyDirectory);
    assert!(
        record.check_sockets,
        "omitted check_sockets must default to true for old records"
    );
    assert!(record.known_sockets.is_empty());
    // Codex R7 P2-6: the pre-R6 JSON omits the cargo flag, so it deserializes
    // as `None` and launch verification infers the exception from argv (here
    // argv is empty and is_gate=false, so no cargo scan runs at all).
    assert_eq!(record.allow_cargo_exception, None);

    plan.verify_pinned_mounts()
        .expect("a legacy record verifies against matching top-level dev/ino");

    // Swap the directory inode (rename the planned tree aside, create a new
    // directory at the same path).
    std::fs::rename(&dir, root.join("legacy-audit-tree.old")).unwrap();
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("replacement.txt"), b"new inode\n").unwrap();
    let replacement = std::fs::symlink_metadata(&dir).unwrap();
    assert_ne!(
        replacement.ino(),
        meta.ino(),
        "the swap must change the directory inode"
    );

    let err = plan
        .verify_pinned_mounts()
        .expect_err("a legacy directory identity swap must be rejected");
    let message = err.to_string();
    assert!(message.contains("legacy directory"), "{message}");
    assert!(
        message.contains("identity changed since planning"),
        "{message}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r6_p2_3_one_plan_two_prepares_distinct_units() {
    // Codex R6 P2-3: one compiled ExecutionPlan prepared twice (or built via
    // build_command twice) must yield two DISTINCT per-launch systemd scope
    // units derived from the compiled name, while plan.argv keeps the
    // compiled unit unchanged. Each prepared argv splices its single mask
    // window to the ordinal-0 child fd token 3 synthesized by the R11
    // trusted-interpreter trampoline (the parent holds no mask FD).

    let (_mask, profile) = r6_collision_fixture("p23", Some(64), vec!["/bin/true".to_string()]);
    let backend = BwrapBackend {
        systemd_run_program: PathBuf::from("/usr/bin/systemd-run"),
        ..BwrapBackend::default().with_systemd_user_env(r4_systemd_user_env())
    };
    let plan = backend.plan(&profile).expect("systemd-wrapped plan");
    let compiled_unit = plan
        .cgroup
        .as_ref()
        .expect("pids_max compiles a cgroup plan")
        .scope_name
        .clone();
    let compiled_slot = pair_index(&plan.argv, "--unit", &compiled_unit)
        .expect("compiled --unit window in plan.argv");
    let pin = &plan.pinned_mounts[0];
    let slot = *r6_pair_positions(&plan.argv, pin)
        .last()
        .expect("the MaskFile pin's colliding slot");

    let prepared_one = plan.prepare_launch().expect("first prepare");
    assert_eq!(prepared_one.pinned_mask_count(), 1);
    let args_one: Vec<OsString> = prepared_one.target_args().to_vec();
    let (kind_one, script_one, esc_one, k_one, prog_one) = r11_trampoline_parts(&prepared_one);
    assert_eq!(k_one, "1", "K=1 pin passes k=1");
    assert_eq!(
        prog_one.as_os_str(),
        prepared_one.program().as_os_str(),
        "the trampoline target is the native plan program"
    );
    assert!(!esc_one.is_empty(), "the escape prefix is always supplied");
    let unit_one = r6_unit_value(&args_one);

    let prepared_two = plan.prepare_launch().expect("second prepare");
    assert_eq!(prepared_two.pinned_mask_count(), 1);
    let args_two: Vec<OsString> = prepared_two.target_args().to_vec();
    let (kind_two, script_two, _esc_two, k_two, prog_two) = r11_trampoline_parts(&prepared_two);
    assert_eq!(k_two, "1");
    assert_eq!(prog_two.as_os_str(), prepared_two.program().as_os_str());
    let unit_two = r6_unit_value(&args_two);

    assert_ne!(unit_one, compiled_unit, "first prepare remints the unit");
    assert_ne!(unit_two, compiled_unit, "second prepare remints the unit");
    assert_ne!(
        unit_one, unit_two,
        "two prepares must mint distinct scope units"
    );
    assert!(
        unit_one.starts_with(&format!("{compiled_unit}-l")),
        "remint one derives from the compiled name: {unit_one}"
    );
    assert!(
        unit_two.starts_with(&format!("{compiled_unit}-l")),
        "remint two derives from the compiled name: {unit_two}"
    );

    // The plan's own argv is never mutated: the compiled unit stays put.
    assert_eq!(
        pair_index(&plan.argv, "--unit", &compiled_unit),
        Some(compiled_slot),
        "plan.argv must retain the compiled --unit value and coordinate"
    );

    // Codex R11 F1: each prepare runs the trusted Perl/Python trampoline whose
    // script synthesizes the ordinal fd window (K=1 -> fd 3) from /dev/null;
    // the R10 shared `/bin/sh` `exec 3</dev/null` shape is gone. The spliced
    // window token stays `"3"` because the single pin is ordinal 0.
    r11_assert_trampoline_script(&kind_one, &script_one);
    r11_assert_trampoline_script(&kind_two, &script_two);
    for (args, label) in [(&args_one, "first"), (&args_two, "second")] {
        assert!(
            window_eq(
                &args[slot..slot + 5],
                &[
                    "--perms",
                    "0444",
                    "--ro-bind-data",
                    "3",
                    pin.dst.to_str().expect("utf8 pin dst"),
                ]
            ),
            "{label} prepared slot must use the ordinal-0 fd token 3: {args:?}"
        );
    }

    // build_command performs the same per-build remint without opening FDs.
    let built = plan
        .build_command()
        .expect("build_command verifies and builds");
    let built_args: Vec<OsString> = built.get_args().map(OsStr::to_owned).collect();
    let built_unit = r6_unit_value(&built_args);
    assert_ne!(built_unit, compiled_unit);
    assert_ne!(built_unit, unit_one, "build_command mints yet another unit");
}

#[cfg(unix)]
#[test]
fn r6_p2_4_top_level_symlink_into_shield_rejected() {
    // Codex R6 P2-4: the bind SOURCE itself being a symlink is audited with NO
    // approved-root bypass (the old code passed the link's own followed
    // canonical target as the approved root, comparing the target against
    // itself and skipping every protected-root rejection). Two shapes:
    //   A) a real directory target under the scratch tree (which lives under
    //      the protected `/tmp` runtime shield);
    //   B) a dangling absolute target spelling into an earlier explicit
    //      Tmpfs shield destination.
    let root = r2_scratch("p24-top-level-link");

    // ---- Scenario A: real target under /tmp, top-level link is the bind src
    let target_dir = root.join("shield-inside");
    std::fs::create_dir_all(&target_dir).unwrap();
    std::fs::write(target_dir.join("marker.txt"), b"inside shield tree\n").unwrap();
    let link_a = root.join("top-level-link-a");
    std::os::unix::fs::symlink(&target_dir, &link_a).expect("absolute top-level symlink A");

    let profile_a = r5_gate_profile(
        "r6-p2-4-toplevel-a",
        vec![
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r6-p2-4-shield-a"),
                size_bytes: None,
            },
            MountSpec::RoBind {
                src: link_a.clone(),
                dst: PathBuf::from("/r6-p2-4-view-a"),
            },
            MountSpec::Tmpfs {
                dst: root.join("writable-a"),
                size_bytes: None,
            },
        ],
    );
    let err_a = BwrapBackend::default()
        .plan(&profile_a)
        .expect_err("a top-level symlink source resolving under the protected /tmp root must fail");
    let msg_a = err_a.to_string();
    assert!(msg_a.contains("escapes into protected root"), "{msg_a}");
    assert!(
        msg_a.contains("/tmp"),
        "the rejecting shield must be the /tmp runtime root: {msg_a}"
    );
    assert!(
        msg_a.contains(&target_dir.to_string_lossy().to_string()),
        "the diagnostic must name the resolved target: {msg_a}"
    );

    // ---- Scenario B: dangling link target spelling into the explicit shield
    let link_b = root.join("top-level-link-b");
    let shield_dst = PathBuf::from("/r6-p2-4-shield-b");
    let shield_target = shield_dst.join("inside");
    std::os::unix::fs::symlink(&shield_target, &link_b)
        .expect("top-level symlink B into the explicit shield spelling");

    let profile_b = r5_gate_profile(
        "r6-p2-4-toplevel-b",
        vec![
            MountSpec::Tmpfs {
                dst: shield_dst.clone(),
                size_bytes: None,
            },
            MountSpec::RoBind {
                src: link_b.clone(),
                dst: PathBuf::from("/r6-p2-4-view-b"),
            },
            MountSpec::Tmpfs {
                dst: root.join("writable-b"),
                size_bytes: None,
            },
        ],
    );
    let err_b = BwrapBackend::default()
        .plan(&profile_b)
        .expect_err("a top-level symlink source pointing into an earlier Tmpfs shield must fail");
    let msg_b = err_b.to_string();
    assert!(msg_b.contains("escapes into protected root"), "{msg_b}");
    assert!(
        msg_b.contains("/r6-p2-4-shield-b"),
        "the diagnostic must name the explicit caller shield: {msg_b}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn r6_p2_5_approved_toolchain_colon_rejected() {
    // Codex R6 P2-5: gate_build joins approved toolchain directories with ':'
    // into the deterministic PATH; a colon byte in one path would split it into
    // two bogus entries. The validator rejects the colon BEFORE any filesystem
    // or home checks, and the gate preset constructor propagates the error.
    let colon_path = Path::new("/opt/sdk:local/bin");
    let err = validate_approved_toolchain_path(colon_path, Path::new("/home/owner"))
        .expect_err("a colon-bearing approved toolchain path must be rejected");
    let message = err.to_string();
    assert!(
        message.contains("':'"),
        "the colon diagnostic must quote the separator byte: {message}"
    );
    assert!(message.contains("PATH"), "{message}");

    let gate_err = SandboxProfile::gate_build(
        Path::new("/tmp/gate/candidate"),
        Path::new("/home/owner"),
        &[PathBuf::from("/opt/sdk:local/bin")],
        Path::new("/home/owner/.cargo/registry"),
        Path::new("/home/owner/.rustup"),
        vec!["/bin/true".to_string()],
    )
    .expect_err("gate_build must reject a colon-bearing approved toolchain entry");
    assert!(
        gate_err.to_string().contains("':'"),
        "the gate constructor must surface the colon rejection: {gate_err}"
    );
}

// ---------------------------------------------------------------------------
// Chunk 5 — Codex R6 P2-1 flagship (updated Codex R11 F1): the REAL
// production `BwrapBackend::plan` with real `ResourceLimits` compiles the
// systemd-run wrapper itself; `prepare_launch` verifies the MaskFile pin
// (opening a verification fd that is dropped immediately), remints the scope
// unit, and splices the indexed MaskFile slot to the ordinal-0 deterministic
// child fd token `"3"`. The mask fds are synthesized inside a trusted
// absolute Perl/Python trampoline (the prescribed `3 .. 3+k-1` /
// `range(3, 3+k)` `/dev/null` loop with CLOEXEC cleared and sensitive env
// keys escaped/restored) rather than the R10 shared `/bin/sh` fd-3 script
// (dash 0.5.10 cannot parse multi-digit prefixes). After an unlink+replace
// tamper the spawned production command
// (`<abs-perl> -e <script> <esc> 1 <abs-systemd-run> --user --scope ... -- <abs-bwrap> ...`)
// materializes an empty 0444 regular file at the colliding destination from
// fd 3 -> /dev/null — byte-identical to the contracted empty mask inode —
// shadowing the replacement marker that the earlier generic RoBind sees. The
// parent process never retains a mask descriptor.
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[test]
#[allow(clippy::too_many_lines)] // full production plan -> prepare -> tamper -> real systemd+bwrap exec proof
fn r6_p2_1_production_systemd_fd_pin_real_exec() {
    let Some(bwrap) = r5_bwrap_or_skip("R6_P2_1") else {
        return;
    };
    let Some(systemd_run) = r5_resolve_systemd_run() else {
        eprintln!("R6_P2_1_SKIP: no executable systemd-run found");
        return;
    };
    eprintln!(
        "R6_P2_1_REAL_CHAIN systemd_run={} bwrap={}",
        systemd_run.display(),
        bwrap.display()
    );

    // Capability gate: the production wrapper drives the user systemd bus.
    // On hosts without a reachable user manager the chain is meaningless;
    // skip cleanly rather than fail the suite. The SAME dynamic session env
    // map is threaded into this probe, the production backend, and the
    // cleanup stop (R10 F5).
    let user_env = r4_systemd_user_env();
    if !r5_user_systemd_capable(&systemd_run, &user_env, "R6_P2_1", "pr410r6p21cap") {
        return;
    }

    // Real 0444 empty mask inode. The profile places a generic RoBind of the
    // SAME (source, destination) pair FIRST and the identity-pinned MaskFile
    // SECOND (the R6 P1-1 collision shape), so the end-to-end run proves
    // prepare rewrites only the MaskFile slot while the earlier path bind
    // stays intact underneath the FD pin.
    let mask = TempMaskFile::new();
    let mask_src = std::fs::canonicalize(mask.path()).expect("canonicalize R6 P2-1 mask source");
    let nonce = r5_nonce("p21");
    let marker = format!("R6-P2-1-SECRET-REPLACEMENT-{nonce}\n");
    let dst = PathBuf::from("/r6-p2-1-mask");
    let dst_word = dst.to_string_lossy().into_owned();

    let workload = format!(
        "echo R6_P2_1_PROD_NONCE={nonce}; \
         /usr/bin/stat -c 'mode=%a size=%s type=%F' {dst_word}; \
         echo BYTES:; /bin/cat {dst_word} | /usr/bin/wc -c; \
         if /bin/sh -c 'echo WRITE_PROBE > {dst_word}' 2>/dev/null; \
         then echo WRITE=OK_BAD; else echo WRITE=DENIED; fi; \
         if /bin/grep -q 'R6-P2-1-SECRET' {dst_word} 2>/dev/null; \
         then echo MARKER_LEAK_BAD; else echo MARKER_ABSENT; fi"
    );

    let mut mounts = r5_real_fhs_mounts();
    // Colliding pair: generic path bind first ...
    mounts.push(MountSpec::RoBind {
        src: mask_src.clone(),
        dst: dst.clone(),
    });
    // ... identity-pinned MaskFile second; this slot becomes the
    // --perms 0444 --ro-bind-data <fd> window after prepare_launch.
    mounts.push(MountSpec::MaskFile {
        empty_file: mask_src.clone(),
        dst: dst.clone(),
    });
    // Writable-root requirement; unique path with no overlap.
    mounts.push(MountSpec::Tmpfs {
        dst: PathBuf::from("/r6-p2-1-write"),
        size_bytes: None,
    });
    let profile = SandboxProfile {
        kind: SandboxKind::Engine {
            engine_id: "codex".to_string(),
        },
        name: format!("r6-p2-1-production-flagship-{nonce}"),
        workdir: None,
        mounts,
        env: EnvPolicy::default(),
        isolation: r4_isolation(false, NetworkPolicy::Inherited),
        // Real cgroup limit: the production planner compiles a CgroupV2Plan
        // and IT emits the systemd-run scope wrapper (TasksMax=64). The
        // >=254 --expand-environment=no word is decided by a real version
        // probe of the resolved bare-name binary (R7 P2-3).
        limits: ResourceLimits {
            pids_max: Some(64),
            ..ResourceLimits::default()
        },
        command: vec!["/bin/sh".to_string(), "-c".to_string(), workload],
    };

    // Codex R7 P2-3 flagship: configure the BARE program word
    // `systemd-run` and prepend its own directory to the plan PATH. The
    // planner must resolve the bare word through the validated plan env
    // (never the process PATH), probe expand support with that same env,
    // and return the canonicalized absolute program as plan.program.
    //
    // R10 F5: reuse the SAME dynamic map the capability probe used (moved
    // here after the probe/cleanup borrows); only the PATH entry is extended
    // with the resolved launcher directory.
    let mut user_env = user_env;
    let systemd_dir = systemd_run
        .parent()
        .map_or_else(|| PathBuf::from("/usr/bin"), Path::to_path_buf);
    let prior_path = user_env
        .get("PATH")
        .cloned()
        .unwrap_or_else(|| OsString::from("/usr/local/bin:/usr/bin:/bin"));
    let mut flagship_path = OsString::from(systemd_dir.as_os_str());
    flagship_path.push(":");
    flagship_path.push(&prior_path);
    user_env.insert("PATH".to_string(), flagship_path);
    let backend = BwrapBackend {
        bwrap_program: bwrap.clone(),
        systemd_run_program: PathBuf::from("systemd-run"),
        ..BwrapBackend::default().with_systemd_user_env(user_env.clone())
    };
    let plan = backend
        .plan(&profile)
        .expect("R6 P2-1 production plan with real cgroup limits compiles");

    // ---- Plan-level contract: the PRODUCTION plan is the systemd chain ----
    let expected_sd_program =
        std::fs::canonicalize(&systemd_run).unwrap_or_else(|_| systemd_run.clone());
    assert_eq!(
        plan.program, expected_sd_program,
        "the bare `systemd-run` word must resolve through the plan PATH to the same inode as the resolved probe binary"
    );
    assert_eq!(
        plan.env, user_env,
        "the cleared outer launcher gets exactly the allowlisted env map"
    );
    let plan_args: Vec<OsString> = plan.argv.clone();
    assert!(argv_has(&plan_args, "--user"));
    assert!(argv_has(&plan_args, "--scope"));
    assert!(
        argv_has(&plan_args, "--property=TasksMax=64"),
        "pids_max must compile to TasksMax=64: {plan_args:?}"
    );
    // R7 P2-3 / R11 F8: the expand flag is gated on the RESOLVED plan
    // program's real version (>=254), probed with the SAME validated plan env
    // the production probe used (the extended PATH map), via the env-aware
    // retrying helper — not a stale one-arg ambient probe or a hard-coded 241.
    let expected_expand = r7_expected_expand_flag(&plan.program, &plan.env);
    assert_eq!(
        argv_has(&plan_args, "--expand-environment=no"),
        expected_expand,
        "expand-flag presence must match the resolved systemd-run version at {} (expected={expected_expand}): {plan_args:?}",
        plan.program.display()
    );
    assert!(
        plan_args.iter().any(|a| a == OsStr::new(bwrap.as_os_str())),
        "the wrapped stream must name the resolved absolute bwrap program: {plan_args:?}"
    );
    let compiled_unit = plan
        .cgroup
        .as_ref()
        .expect("pids_max compiles a cgroup plan")
        .scope_name
        .clone();
    assert_eq!(
        r6_unit_value(&plan_args),
        compiled_unit,
        "plan.argv carries the compiled scope unit"
    );
    assert_eq!(plan.pinned_mounts.len(), 1);
    let pin = &plan.pinned_mounts[0];
    assert_eq!(pin.kind, PinnedMountKind::MaskFile);
    assert_eq!(pin.dst, dst);
    let pair_positions = r6_pair_positions(&plan_args, pin);
    assert_eq!(
        pair_positions.len(),
        2,
        "the colliding pair emits two identical triples: {plan_args:?}"
    );
    let first_slot = pair_positions[0];
    let pin_slot = *pair_positions.last().expect("the MaskFile slot");
    assert_eq!(
        pin.argv_index,
        Some(pin_slot),
        "the pin index must name the SECOND (MaskFile) slot"
    );

    // ---- prepare_launch: verify pins (verification fd dropped), remint
    // unit, splice the MaskFile slot to the ordinal-0 child fd token 3 ----
    let prepared = plan
        .prepare_launch()
        .expect("prepare_launch verifies the mask pin and splices the slot");
    assert_eq!(prepared.pinned_mask_count(), 1);
    assert_eq!(
        prepared.program(),
        expected_sd_program.as_path(),
        "the native target program is the resolved systemd-run"
    );
    // Codex R11 F1: a mask-bearing launch runs through the trusted absolute
    // Perl/Python interpreter trampoline (never `/bin/sh`), with the
    // prescribed per-ordinal fd synthesis script. K=1 -> k argument "1" and
    // the single spliced window token "3".
    let (tramp_kind, trampoline_script, esc_prefix, k_arg, tramp_prog) =
        r11_trampoline_parts(&prepared);
    assert_eq!(k_arg, "1", "the flagship has exactly one mask pin");
    assert_eq!(
        tramp_prog.as_os_str(),
        expected_sd_program.as_os_str(),
        "the trampoline target program is the resolved systemd-run"
    );
    assert!(
        esc_prefix.starts_with("__SPAWN_SANDBOX_ENV_ESC_"),
        "the trampoline receives the escape prefix: {esc_prefix}"
    );
    r11_assert_trampoline_script(&tramp_kind, &trampoline_script);
    // Coordinate inspection uses target_args (plan-argv coordinates after
    // remint + splice); the trampoline Command adds the interpreter prefix
    // words before that argv and must not be indexed with plan coordinates.
    let prepared_args: Vec<OsString> = prepared.target_args().to_vec();
    let launch_unit = r6_unit_value(&prepared_args);
    assert_ne!(
        launch_unit, compiled_unit,
        "prepare_launch remints the per-launch scope unit"
    );
    assert!(
        launch_unit.starts_with(&format!("{compiled_unit}-l")),
        "the launch unit derives from the compiled name: {launch_unit}"
    );
    let fd_window = find_ro_bind_data_window(&prepared_args, &dst_word)
        .expect("the spliced --perms 0444 --ro-bind-data <fd> <dst> window");
    let fd_token = fd_window[3].clone();
    assert_eq!(
        fd_token,
        OsStr::new("3"),
        "R11 F1: the single (ordinal-0) mask window references deterministic fd 3"
    );
    eprintln!(
        "R6_P2_1_RO_BIND_DATA_FD={} trampoline={tramp_kind} (per-ordinal fd)",
        fd_token.to_string_lossy()
    );

    // The earlier generic RoBind triple is byte-for-byte intact after the
    // descending-index splice of the later MaskFile slot.
    assert!(
        window_eq(
            &prepared_args[first_slot..first_slot + 3],
            &[
                "--ro-bind",
                mask_src.to_str().expect("utf8 mask src"),
                dst.to_str().expect("utf8 dst"),
            ]
        ),
        "the first colliding RoBind slot must remain a path bind: {prepared_args:?}"
    );
    assert_eq!(
        &prepared_args[pin_slot..pin_slot + 5],
        fd_window,
        "the five-token FD window must sit exactly at the recorded pin index"
    );

    // ---- Tamper the host path after prepare verified the pin. Under R11
    // the parent retains no mask descriptor: the trusted trampoline
    // synthesizes the mask from its ordinal fd 3 -> /dev/null, and the
    // MaskFile contract is an empty 0444 regular file, so the replacement
    // marker can never reach the sandbox. The post-replace identity gate
    // still fails closed for any later prepare/verify. ----
    r5_replace_mask_marker(&mask, &marker);
    assert!(
        plan.verify_pinned_mounts().is_err(),
        "post-replace identity re-verification must fail closed"
    );

    // ---- Spawn the PRODUCTION systemd command through the R11 trusted
    // interpreter trampoline + spliced ordinal-fd window (zero parent-held
    // mask FDs). ----
    let output = prepared
        .output()
        .expect("spawn the production systemd-run -> bwrap per-fd mask chain");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    eprintln!("R6_P2_1_STDOUT_BEGIN\n{stdout}R6_P2_1_STDOUT_END");
    eprintln!("R6_P2_1_STDERR_BEGIN\n{stderr}R6_P2_1_STDERR_END");
    r5_best_effort_stop_user_unit(&systemd_run, &format!("{launch_unit}.scope"), &user_env);

    assert!(
        output.status.success(),
        "production systemd+bwrap flagship workload must succeed; status={} stderr={stderr}",
        output.status
    );
    assert!(
        systemd_scope_announced(&stderr),
        "systemd-run must announce the scope on stderr (accepted wordings: \
         'Running scope as unit' on systemd <=237/Debian10 and \
         'Running as unit' on systemd 255/Ubuntu24.04): {stderr}"
    );
    r5_assert_single_mask_proof(
        &stdout,
        &format!("R6_P2_1_PROD_NONCE={nonce}"),
        "R6-P2-1-SECRET-REPLACEMENT",
    );
    assert_text_contains(&stdout, &["MARKER_ABSENT"]);
    eprintln!(
        "R6_P2_1_PRODUCTION_SYSTEMD_FD_PIN_PROOF_OK nonce={nonce} fd={} unit={launch_unit}",
        fd_token.to_string_lossy()
    );
}

// ---------------------------------------------------------------------------
// Codex R11 F1 (mandated integration): TWELVE MaskFile pins in a single plan
// each spliced to its OWN deterministic child fd `3 + ordinal` — tokens
// `"3"` .. `"14"` — synthesized by the trusted absolute Perl/Python
// trampoline's `for my $fd (3 .. 3 + $k - 1)` / `for fd in range(3, 3 + k)`
// loop. This supersedes the R10 design that shared one fd token `"3"` across
// all twelve windows (a dash-0.5.10 multi-digit-prefix workaround that is no
// longer needed because the trampoline is Perl/Python and bwrap consumes each
// `--ro-bind-data` descriptor per window):
//   * the planner records 12 indexed MaskFile slots in emission order and
//     prepare_launch assigns ordinal m -> fd 3+m, splicing 12 five-token
//     windows with the matching distinct token;
//   * the real Codex bwrap accepts twelve distinct fds and materializes
//     twelve independent `mode=444 size=0 type=regular empty file` nodes;
//     writes are denied at every destination;
//   * after prepare we unlink+replace every host mask with a distinct
//     non-empty marker; the sandbox still sees twelve empty masks and no
//     marker bytes (the child synthesizes each mask from its ordinal fd ->
//     /dev/null, byte-identical to the contracted empty 0444 MaskFile).
// Skips cleanly when no executable bwrap is available.
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[test]
#[allow(clippy::too_many_lines)] // twelve-mask real-bwrap contract with per-destination proof
fn r11_f1_twelve_mask_pins_use_distinct_fds_3_to_14_under_real_bwrap() {
    use std::fmt::Write as _;
    const K: usize = 12;
    /// Test-side mirror of `backend::MASK_TRAMPOLINE_FD_BASE`.
    const FD_BASE: usize = 3;

    let Some(bwrap) = r5_bwrap_or_skip("R11_F1_12MASK") else {
        return;
    };
    eprintln!("R11_F1_12MASK_REAL_BWRAP={}", bwrap.display());

    let scratch = r2_scratch("r11-multi-mask");
    let mask_dir = scratch.join("masks");
    fs_mkdir_all(&mask_dir);
    fs_chmod(&mask_dir, 0o700);

    let nonce = r5_nonce("m12");
    let view_root = PathBuf::from("/r11-multi");
    let mut mask_paths = Vec::with_capacity(K);
    let mut mounts = r5_real_fhs_mounts();
    mounts.push(MountSpec::Tmpfs {
        dst: PathBuf::from("/tmp"),
        size_bytes: None,
    });
    // Parent directory for the twelve mask destinations.
    mounts.push(MountSpec::Dir {
        dst: view_root.clone(),
    });
    for i in 0..K {
        let name = format!("mask-{i:02}");
        let host = mask_dir.join(&name);
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&host)
            .expect("create empty mask file");
        drop(file);
        fs_chmod(&host, 0o444);
        let dst = view_root.join(&name);
        mounts.push(MountSpec::MaskFile {
            empty_file: host.clone(),
            dst: dst.clone(),
        });
        mask_paths.push(host);
    }

    // One explicit proof block per destination (tagged lines make the
    // per-mask verdicts parseable from the captured transcript).
    let mut workload = format!("echo R11_M12_NONCE={nonce}; ");
    for i in 0..K {
        let dst = format!("/r11-multi/mask-{i:02}");
        let _ = write!(
            workload,
            "echo R11_M12_{i:02}_BEGIN; \
             /usr/bin/stat -c 'mode=%a size=%s type=%F' {dst}; \
             echo R11_M12_{i:02}_BYTES; \
             /bin/cat {dst} | /usr/bin/wc -c; \
             if /bin/sh -c 'echo write-probe > {dst}' 2>/dev/null; \
             then echo R11_M12_{i:02}_WRITE=OK_BAD; \
             else echo R11_M12_{i:02}_WRITE=DENIED; fi; \
             if /bin/grep -q 'R11-M12-MARKER' {dst} 2>/dev/null; \
             then echo R11_M12_{i:02}_MARKER=LEAK_BAD; \
             else echo R11_M12_{i:02}_MARKER=ABSENT; fi; \
             echo R11_M12_{i:02}_END; "
        );
    }
    workload.push_str("echo R11_M12_ALL_DONE");

    let profile = SandboxProfile {
        kind: SandboxKind::Engine {
            engine_id: "codex".to_string(),
        },
        name: format!("r11-f1-twelve-mask-{nonce}"),
        workdir: None,
        mounts,
        env: EnvPolicy::default(),
        isolation: r4_isolation(false, NetworkPolicy::Inherited),
        limits: ResourceLimits::default(),
        command: vec!["/bin/sh".to_string(), "-c".to_string(), workload],
    };
    let backend = BwrapBackend {
        bwrap_program: bwrap.clone(),
        ..BwrapBackend::default()
    };
    let plan = backend
        .plan(&profile)
        .expect("twelve-mask profile compiles");
    assert_eq!(plan.program, bwrap);
    assert_eq!(
        plan.pinned_mounts.len(),
        K,
        "one identity pin per MaskFile spec"
    );
    assert!(
        plan.pinned_mounts
            .iter()
            .all(|pin| pin.kind == PinnedMountKind::MaskFile),
        "all twelve pins are MaskFile pins"
    );

    let prepared = plan
        .prepare_launch()
        .expect("prepare_launch verifies all twelve pins and splices windows");
    assert_eq!(prepared.pinned_mask_count(), K);
    // Codex R11 F1: the launch runs through the trusted absolute
    // Perl/Python trampoline with k=12 and the resolved absolute bwrap as its
    // target; the script synthesizes the whole `3..3+12-1` window.
    let (tramp_kind, script, _esc_prefix, k_arg, tramp_prog) = r11_trampoline_parts(&prepared);
    assert_eq!(k_arg, K.to_string(), "the trampoline receives k={K}");
    assert_eq!(
        tramp_prog.as_os_str(),
        bwrap.as_os_str(),
        "the unscoped mask target is the resolved absolute bwrap"
    );
    r11_assert_trampoline_script(&tramp_kind, &script);
    // The script is generic over k; the twelve distinct deterministic fds are
    // the production contract (no R10 shared-token shell shape).
    assert!(
        !script.contains("3</dev/null") && !script.contains("14</dev/null"),
        "the interpreter script must use the fd loop, not literal redirections: {script}"
    );

    // Exactly K spliced windows in target_args. In argv emission order the
    // windows correspond to mask-00..mask-11 and carry the DISTINCT ordinal
    // tokens "3".."14" (ordinal m -> fd 3+m).
    let args: Vec<OsString> = prepared.target_args().to_vec();
    let mut windows = 0usize;
    let mut seen_tokens: Vec<String> = Vec::with_capacity(K);
    for window in args.windows(5) {
        if window[0] == OsStr::new("--perms")
            && window[1] == OsStr::new("0444")
            && window[2] == OsStr::new("--ro-bind-data")
        {
            windows += 1;
            let token = window[3].to_string_lossy().into_owned();
            let dst = window[4].to_string_lossy().into_owned();
            let base = dst
                .strip_prefix("/r11-multi/mask-")
                .expect("window destination is one of the twelve masks");
            let ordinal: usize = base
                .parse()
                .unwrap_or_else(|_| panic!("mask suffix is an ordinal: {base}"));
            assert!(ordinal < K, "mask ordinal in range: {ordinal}");
            assert_eq!(
                token,
                (FD_BASE + ordinal).to_string(),
                "mask-{ordinal:02} must use its own deterministic fd token 3+{ordinal}: {args:?}"
            );
            seen_tokens.push(token);
        }
    }
    assert_eq!(windows, K, "exactly twelve FD windows: {args:?}");
    assert_eq!(
        seen_tokens,
        (0..K)
            .map(|m| (FD_BASE + m).to_string())
            .collect::<Vec<_>>(),
        "the twelve windows must carry the ordered distinct tokens 3..=14"
    );
    let distinct: std::collections::BTreeSet<&str> =
        seen_tokens.iter().map(String::as_str).collect();
    assert_eq!(distinct.len(), K, "all twelve fd tokens must be distinct");

    // Tamper every host mask AFTER prepare completed: unlink the 0444 empty
    // inode and replace it with a distinct non-empty marker.
    for (i, host) in mask_paths.iter().enumerate() {
        std::fs::remove_file(host).expect("unlink the 0444 mask inode");
        let marker = format!("R11-M12-MARKER-{i:02}-{nonce}\n");
        fs_write_bytes(host, marker.as_bytes());
    }
    assert!(
        plan.verify_pinned_mounts().is_err(),
        "the swapped twelve-mask set must fail closed identity verification"
    );

    let output = prepared
        .output()
        .expect("spawn the twelve-mask distinct-fd real bwrap workload");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    eprintln!("R11_F1_12MASK_STDOUT_BEGIN\n{stdout}R11_F1_12MASK_STDOUT_END");
    eprintln!("R11_F1_12MASK_STDERR_BEGIN\n{stderr}R11_F1_12MASK_STDERR_END");

    let cleanup = std::fs::remove_dir_all(&scratch);
    assert!(cleanup.is_ok(), "twelve-mask scratch cleanup: {cleanup:?}");

    assert!(
        output.status.success(),
        "twelve-mask workload must succeed; status={} stderr={stderr}",
        output.status
    );
    assert_text_contains(
        &stdout,
        &[&format!("R11_M12_NONCE={nonce}"), "R11_M12_ALL_DONE"],
    );
    assert_eq!(
        stdout
            .matches("mode=444 size=0 type=regular empty file")
            .count(),
        K,
        "every one of the twelve masks must be a 0444 zero-byte regular file: {stdout}"
    );
    for i in 0..K {
        assert_text_contains(
            &stdout,
            &[
                &format!("R11_M12_{i:02}_BYTES\n0"),
                &format!("R11_M12_{i:02}_WRITE=DENIED"),
                &format!("R11_M12_{i:02}_MARKER=ABSENT"),
            ],
        );
    }
    assert_text_absent(
        &stdout,
        &["WRITE=OK_BAD", "MARKER=LEAK_BAD", "R11-M12-MARKER"],
    );
    eprintln!(
        "R11_F1_12MASK_PROOF_OK nonce={nonce} windows={K} fd_tokens=3..=14 trampoline={tramp_kind}"
    );
}

// ---------------------------------------------------------------------------
// Codex R7 P1-2 (F2): mount-ID identity for bind exposures that share
// (dev, ino) but not the mount id — the ancestor-bind topology.
//
// The test binary runs under /tmp/pr410-r7-faithful/runner.sh for the gate
// matrix; that runner creates, INSIDE its bwrap namespace only:
//   * an ancestor bind  <root> -> <root>/sub/anchor
//     (`/tmp/r7-p1-2-anc/root` is bind-mounted onto its own descendant
//     `/tmp/r7-p1-2-anc/root/sub/anchor`), and
//   * the R6 sibling bind `/tmp/r6-p1-3-dual/tree/real -> .../second`.
// Without the runner topology the fixture paths are absent on the plain host
// and the test skips with R7_P1_2_SKIP (same convention as the R6 P1-3 test).
// ---------------------------------------------------------------------------

/// Read the Linux mount ID backing `path` from `/proc/self/fdinfo/<fd>` of a
/// normal directory fd. This is the test-side mirror of the production
/// `linux_directory_mount_id` fdinfo fallback (the gate host kernel 5.4 does
/// not report STATX_MNT_ID); it is used only for the topology precondition.
#[cfg(unix)]
fn r7_test_mount_id(path: &Path) -> u64 {
    use std::os::fd::AsRawFd;
    let Ok(file) = std::fs::File::open(path) else {
        return 0;
    };
    let raw_fd = file.as_raw_fd();
    let Ok(fdinfo) = std::fs::read_to_string(format!("/proc/self/fdinfo/{raw_fd}")) else {
        return 0;
    };
    for line in fdinfo.lines() {
        if let Some(value) = line.strip_prefix("mnt_id:")
            && let Ok(mount_id) = value.trim().parse::<u64>()
        {
            return mount_id;
        }
    }
    0
}

#[cfg(unix)]
#[test]
#[allow(clippy::too_many_lines)] // three-phase topology scenario with explicit contracts
fn r7_p1_2_mount_id_triple_walks_ancestor_bind_exposure() {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let anc_root = PathBuf::from("/tmp/r7-p1-2-anc/root");
    let anc_anchor = anc_root.join("sub/anchor");

    // ---- Topology precondition: ancestor bind with distinct mnt_id ----
    let (Ok(root_meta), Ok(anchor_meta)) =
        (std::fs::metadata(&anc_root), std::fs::metadata(&anc_anchor))
    else {
        eprintln!(
            "R7_P1_2_SKIP: R7 ancestor fixture dirs absent (run under /tmp/pr410-r7-faithful/runner.sh)"
        );
        return;
    };
    let root_mnt = r7_test_mount_id(&anc_root);
    let anchor_mnt = r7_test_mount_id(&anc_anchor);
    if root_mnt == 0
        || anchor_mnt == 0
        || root_mnt == anchor_mnt
        || root_meta.dev() != anchor_meta.dev()
        || root_meta.ino() != anchor_meta.ino()
    {
        eprintln!(
            "R7_P1_2_SKIP: ancestor bind identity not the expected same-(dev,ino)/distinct-mnt \
             topology (root mnt={root_mnt} dev={} ino={}; anchor mnt={anchor_mnt} dev={} ino={})",
            root_meta.dev(),
            root_meta.ino(),
            anchor_meta.dev(),
            anchor_meta.ino()
        );
        return;
    }
    eprintln!(
        "R7_P1_2_TOPOLOGY_OK root_mnt={root_mnt} anchor_mnt={anchor_mnt} dev={} ino={}",
        root_meta.dev(),
        root_meta.ino()
    );

    // Clear stale socket/file nodes from earlier runs. The anchor path is the
    // same tree via the runner ancestor bind, so removing top-level entries
    // through `root` clears every exposure; the `sub` directory entry fails
    // remove_file and is ignored.
    if let Ok(entries) = std::fs::read_dir(&anc_root) {
        for entry in entries.flatten() {
            let _ = std::fs::remove_file(entry.path());
        }
    }

    let nonce = r5_nonce("p12anc");
    let sock_name = format!("sock-{nonce}.sock");
    let root_sock = anc_root.join(&sock_name);
    let anchor_sock = anc_anchor.join(&sock_name);
    let listener = r2_bind_short_socket(&root_sock);

    // Fixture proof: both path spellings name the same socket inode.
    let root_sock_lstat = std::fs::symlink_metadata(&root_sock).expect("lstat root socket");
    let anchor_sock_lstat = std::fs::symlink_metadata(&anchor_sock).expect("lstat anchor socket");
    assert!(
        root_sock_lstat.file_type().is_socket(),
        "root path is a socket"
    );
    assert!(
        anchor_sock_lstat.file_type().is_socket(),
        "anchor exposure is a socket through the ancestor bind"
    );
    assert_eq!(root_sock_lstat.dev(), anchor_sock_lstat.dev());
    assert_eq!(root_sock_lstat.ino(), anchor_sock_lstat.ino());

    let mask_empty = TempMaskFile::new();
    let view_dst = PathBuf::from("/r7-p1-2-anc-view");
    let root_mask_dst = view_dst.join(&sock_name);

    // ---- Phase A: root-direct socket covered by a later MaskFile; the
    // anchor exposure (same inode, distinct mnt_id) stays open and is the
    // unique adjudication failure, naming BOTH the host anchor path and the
    // sandbox anchor path. ----
    let profile_a = r4_engine_profile(
        "r7-p1-2-anc-uncovered",
        vec![
            MountSpec::RoBind {
                src: anc_root.clone(),
                dst: view_dst.clone(),
            },
            MountSpec::MaskFile {
                empty_file: mask_empty.path().to_path_buf(),
                dst: root_mask_dst.clone(),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r7-p1-2-anc-a-write"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let err_a = BwrapBackend::default()
        .plan(&profile_a)
        .expect_err("the uncovered ancestor exposure must fail socket adjudication");
    let msg_a = err_a.to_string();
    assert!(
        msg_a.contains(&anchor_sock.to_string_lossy().into_owned()),
        "phase A rejection must name the HOST anchor exposure path `{}`: {msg_a}",
        anchor_sock.display()
    );
    assert!(
        msg_a.contains("/r7-p1-2-anc-view/sub/anchor/sock-"),
        "phase A rejection must name the SANDBOX anchor path: {msg_a}"
    );
    assert!(
        !msg_a.contains(&root_sock.to_string_lossy().into_owned()),
        "the MaskFile-covered root-direct socket must not be the adjudicated failure: {msg_a}"
    );
    eprintln!("R7_P1_2_PHASE_A_REJECTION_OK: {msg_a}");

    // ---- Phase B: cover BOTH exposures — MaskFile over the root-direct
    // sandbox socket and a later Tmpfs over `<view>/sub/anchor`. Plan Ok; the
    // single root-bind record stores both host socket paths (the R7 triple
    // walk visits the distinct-mnt anchor frame instead of collapsing it);
    // launch re-verification re-walks and passes. ----
    let profile_b = r4_engine_profile(
        "r7-p1-2-anc-covered",
        vec![
            MountSpec::RoBind {
                src: anc_root.clone(),
                dst: view_dst.clone(),
            },
            MountSpec::MaskFile {
                empty_file: mask_empty.path().to_path_buf(),
                dst: root_mask_dst.clone(),
            },
            MountSpec::Tmpfs {
                dst: view_dst.join("sub/anchor"),
                size_bytes: None,
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r7-p1-2-anc-b-write"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan_b = BwrapBackend::default()
        .plan(&profile_b)
        .expect("both ancestor exposures covered => phase B plan Ok");
    let record_b = plan_b
        .audited_dirs
        .iter()
        .find(|d| d.src == anc_root)
        .expect("exactly one AuditedDir record for the root bind");
    let known_b: Vec<String> = record_b
        .known_sockets
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        record_b.known_sockets.len(),
        2,
        "the root frame and the distinct-mnt anchor frame each record the socket: {known_b:?}"
    );
    assert!(
        known_b.contains(&root_sock.to_string_lossy().into_owned()),
        "root-direct exposure must be recorded: {known_b:?}"
    );
    assert!(
        known_b.contains(&anchor_sock.to_string_lossy().into_owned()),
        "ancestor-bind exposure with a distinct mnt_id must be recorded (R7 P1-2): {known_b:?}"
    );
    plan_b
        .verify_pinned_mounts()
        .expect("phase B launch re-walk re-discovers both recorded sockets and passes");
    eprintln!("R7_P1_2_PHASE_B_COVERED_OK known={known_b:?}");

    // ---- Phase C: bind the ANCHOR mountpoint itself as the source with a
    // clean tree (drop the phase A/B listener and remove its socket first).
    // Plan Ok with an empty socket list; THEN a fixed-name late socket appears
    // in the root tree and is visible through the ancestor bind at the anchor
    // path; verify_pinned_mounts must reject it naming the anchor host path. ----
    drop(listener);
    std::fs::remove_file(&root_sock).expect("remove the phase A/B socket node");

    let anchor_view = PathBuf::from("/r7-p1-2-anc-anchor-view");
    let profile_c = r4_engine_profile(
        "r7-p1-2-anc-anchor-source-late",
        vec![
            MountSpec::RoBind {
                src: anc_anchor.clone(),
                dst: anchor_view,
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r7-p1-2-anc-c-write"),
                size_bytes: None,
            },
        ],
        r4_isolation(true, NetworkPolicy::LoopbackOnly),
    );
    let plan_c = BwrapBackend::default()
        .plan(&profile_c)
        .expect("phase C clean anchor-source plan compiles");
    let record_c = plan_c
        .audited_dirs
        .iter()
        .find(|d| d.src == anc_anchor)
        .expect("one AuditedDir record for the anchor-source bind");
    assert!(
        record_c.known_sockets.is_empty(),
        "the clean anchor tree has no sockets at plan time: {:?}",
        record_c.known_sockets
    );

    let late_name = "r7-late.sock";
    let late_root = anc_root.join(late_name);
    let late_anchor = anc_anchor.join(late_name);
    let late_listener = r2_bind_short_socket(&late_root);
    let err_c = plan_c.verify_pinned_mounts().expect_err(
        "a socket appearing after planning under the anchor source must fail re-verification",
    );
    let msg_c = err_c.to_string();
    assert!(
        msg_c.contains(&late_anchor.to_string_lossy().into_owned()),
        "phase C rejection must name the anchor-exposed late socket `{}`: {msg_c}",
        late_anchor.display()
    );
    assert!(
        msg_c.contains("new Unix socket"),
        "phase C must be the post-plan socket appearance error: {msg_c}"
    );
    eprintln!("R7_P1_2_PHASE_C_LATE_SOCKET_OK: {msg_c}");

    drop(late_listener);
    let _ = std::fs::remove_file(&late_root);
    eprintln!("R7_P1_2_MOUNT_ID_ANCESTOR_BIND_PROOF_OK");
}

// ---------------------------------------------------------------------------
// Codex R7 P2-5 (F7): GateBuild-literal end-to-end coverage for the
// RoBindTry dangling-symlink tolerance. The Engine-kind R6 dangling tests
// classify records but bypass `audit_gate_mount_sources`; a GateBuild profile
// runs the full `audit_gate_bind_source_with_mode` path.
// ---------------------------------------------------------------------------

static R7_INTEG_F7_NEXT: AtomicU64 = AtomicU64::new(0);

/// RAII cleanup for the portable F7 integration scratch (Codex R8 P2-4).
///
/// The scratch is created next to the running test executable (under
/// `$CARGO_TARGET_DIR/debug/deps`, i.e. the shared target tree on the gate
/// host) rather than at a hardcoded `/dev/shm` path, so the test is portable
/// across runner/container topologies and the unique directory is removed
/// even when an assertion panics mid-case.
struct R8PortableScratchGuard {
    path: PathBuf,
}

impl Drop for R8PortableScratchGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(unix)]
#[test]
fn r7_p2_5_gate_build_ro_bind_try_dangling_symlink_integration() {
    // Codex R9 F2: run the full three-case GateBuild matrix against TWO
    // scratch roots. The first is next to the test executable (the gate's
    // shared `CARGO_TARGET_DIR/debug/deps` tree); the second is
    // `std::env::temp_dir()` (typically `/tmp`), reproducing the topology in
    // which `CARGO_TARGET_DIR` lives under a protected runtime root. Every
    // dangling target is now an ABSOLUTE path outside all protected roots, so
    // the verdicts must be identical in both locations.
    let exe_dir = std::env::current_exe()
        .expect("current_exe for portable scratch location")
        .parent()
        .expect("test executable always has a parent directory")
        .to_path_buf();
    run_f7_dangling_integration_in(&exe_dir);
    run_f7_dangling_integration_in(&std::env::temp_dir());
}

#[cfg(unix)]
#[allow(clippy::too_many_lines)] // three-case GateBuild contract matrix with real plan/verify
fn run_f7_dangling_integration_in(scratch_root: &Path) {
    let ordinal = R7_INTEG_F7_NEXT.fetch_add(1, Ordering::Relaxed);
    // Codex R8 P2-4 / R9 F2: the unique scratch lives under the supplied root
    // instead of a hardcoded `/dev/shm` path. The RAII guard is installed
    // BEFORE any filesystem mutation (create_dir_all/set_permissions) so a
    // panic in those calls still removes the unique directory.
    let scratch = scratch_root.join(format!(
        "n252-pr410-r9-integ-f7-{}-{ordinal}",
        std::process::id()
    ));
    let _scratch_guard = R8PortableScratchGuard {
        path: scratch.clone(),
    };
    std::fs::create_dir_all(&scratch).expect("create R9 F7 portable scratch");
    std::fs::set_permissions(&scratch, PermissionsExt::from_mode(0o700))
        .expect("chmod 0700 F7 scratch");

    // R9 F2: the Case 1 and Case 3 dangling targets are ABSOLUTE, currently
    // non-existent paths at the filesystem root, outside every protected root
    // (`$HOME`, `/run`, `/var/run`, `/tmp`, `/var/tmp` in lexical and
    // canonical spellings). They are never created: the symlinks stay
    // dangling. Using targets outside the scratch tree makes the matrix
    // independent of whether `scratch_root` is the target-deps dir or `/tmp`.
    let external_parent = format!("/nonexistent-spawn-r9-f7-{}-{ordinal}", std::process::id());
    let safe_target = PathBuf::from(format!("{external_parent}/absent-safe-target"));
    let strict_target = PathBuf::from(format!("{external_parent}/absent-strict-target"));

    // 1) Permitted: RoBindTry source is a dangling symlink with a safe
    //    ABSOLUTE target outside the protected roots. Plan Ok, a
    //    DanglingSymlink record is stored with the read-only cargo flag, and
    //    launch verification passes while the target remains absent.
    let safe_link = scratch.join("try-dangling-link");
    std::os::unix::fs::symlink(&safe_target, &safe_link).expect("create safe dangling symlink");
    let profile_ok = r5_gate_profile(
        "r7-p2-5-gate-try-dangling-ok",
        vec![
            MountSpec::RoBindTry {
                src: safe_link.clone(),
                dst: PathBuf::from("/r7-p2-5-try-dst"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r7-p2-5-f7-write"),
                size_bytes: None,
            },
        ],
    );
    let plan_ok = BwrapBackend::default()
        .plan(&profile_ok)
        .expect("GateBuild RoBindTry dangling safe symlink must plan Ok");
    let record_ok = plan_ok
        .audited_dirs
        .iter()
        .find(|d| d.dst == Path::new("/r7-p2-5-try-dst"))
        .expect("a DanglingSymlink AuditedDir record is stored");
    assert!(
        matches!(record_ok.kind, AuditedSourceKind::DanglingSymlink { .. }),
        "expected DanglingSymlink record, got {:?}",
        record_ok.kind
    );
    assert_eq!(
        record_ok.allow_cargo_exception,
        Some(true),
        "RoBindTry is a read-only bind for the cargo exception flag"
    );
    plan_ok
        .verify_pinned_mounts()
        .expect("dangling target still absent => DanglingSymlink launch verification Ok");

    // 2) Protected root: a RoBindTry dangling link whose lexical target sits
    //    under /run is rejected by check_symlink_target_safe_roots BEFORE the
    //    dangling tolerance arm.
    let protected_link = scratch.join("link-to-run");
    let protected_target = format!(
        "/run/n252-pr410-r7-f7-protected-{}-{ordinal}",
        std::process::id()
    );
    std::os::unix::fs::symlink(Path::new(&protected_target), &protected_link)
        .expect("create symlink with a /run lexical target");
    let profile_run = r5_gate_profile(
        "r7-p2-5-gate-try-run-reject",
        vec![
            MountSpec::RoBindTry {
                src: protected_link.clone(),
                dst: PathBuf::from("/r7-p2-5-run-dst"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r7-p2-5-f7-run-write"),
                size_bytes: None,
            },
        ],
    );
    let err_run = BwrapBackend::default()
        .plan(&profile_run)
        .expect_err("RoBindTry dangling link into a protected runtime root must be rejected");
    let msg_run = err_run.to_string();
    assert!(
        msg_run.contains("protected root") || msg_run.contains("/run"),
        "expected protected-root rejection, got: {msg_run}"
    );

    // 3) Strict RoBind on the same safe-shape ABSOLUTE dangling target keeps
    //    fail-closed behavior (the F7 tolerance is RoBindTry-only). The
    //    safe-roots check passes for the external target, so the rejection is
    //    the strict follow failure rather than a protected-root error.
    let strict_link = scratch.join("strict-dangling-link");
    std::os::unix::fs::symlink(&strict_target, &strict_link)
        .expect("create strict dangling symlink");
    let profile_strict = r5_gate_profile(
        "r7-p2-5-gate-strict-dangling-reject",
        vec![
            MountSpec::RoBind {
                src: strict_link.clone(),
                dst: PathBuf::from("/r7-p2-5-strict-dst"),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from("/r7-p2-5-f7-strict-write"),
                size_bytes: None,
            },
        ],
    );
    let err_strict = BwrapBackend::default()
        .plan(&profile_strict)
        .expect_err("strict RoBind dangling symlink must still fail closed");
    let msg_strict = err_strict.to_string();
    assert!(
        msg_strict.contains("cannot follow gate bind symlink target"),
        "expected the strict dangling-target follow error after safe-roots pass, got: {msg_strict}"
    );
    assert!(
        !msg_strict.contains("protected root"),
        "the external strict target must pass the protected-root check first: {msg_strict}"
    );

    // The R8PortableScratchGuard drops here (end of scope) and removes the
    // portable scratch tree, including on any earlier assertion panic.
    eprintln!(
        "R7_P2_5_GATEBUILD_DANGLING_INTEGRATION_OK root={} scratch={}",
        scratch_root.display(),
        scratch.display()
    );
}

// ===========================================================================
// Codex High R11 integration regressions (PR #410 / issue #388).
//
//   F4: a REAL planner-produced plan whose MaskFile pin coordinate is
//       tampered to a decoy `--ro-bind` triple embedded in the workload
//       after the true bwrap `--` is rejected by prepare_launch for both
//       unscoped and systemd-cgroup-wrapped argv, with the exact index
//       message and no argv rewrite;
//   F5: socket fixture paths stay inside the Linux sun_path budget via the
//       compact `sp-s-<pid>-<ordinal>` scratch helper, and the length guard
//       panics on an over-budget path;
//   F8: the systemd version probe resolves and runs the bare launcher through
//       the VALIDATED plan env PATH (a marker-bearing stub reports 255 and
//       the planner emits `--expand-environment=no`), while an
//       ambient-inheriting or env-cleared probe of the same stub misses the
//       marker and reports the host-shape 241 answer.
// ===========================================================================

#[cfg(unix)]
#[test]
fn r11_f5_short_socket_helper_binds_under_sun_path_budget() {
    // The compact helper must hand back a working listener whose path is
    // strictly under the 100-byte test budget (Linux sun_path is 108 bytes).
    let (path, listener, scratch) = r2_short_socket("r11-f5-budget.sock");
    let len = path.as_os_str().as_encoded_bytes().len();
    assert!(len < 100, "short socket path {path:?} is {len} bytes");
    assert!(
        scratch
            .dir()
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("sp-s-")),
        "socket scratch dir must use the compact sp-s-<pid>-<ord> form: {:?}",
        scratch.dir()
    );
    assert!(
        std::fs::symlink_metadata(&path)
            .expect("socket node exists")
            .file_type()
            .is_socket(),
        "the helper must bind a real Unix socket at {path:?}"
    );
    eprintln!("R11_F5_SHORT_SOCKET_OK path={} len={len}", path.display());
    // Close the listener explicitly; `scratch` removes the socket node and
    // its compact directory on Drop, including if an assertion above panics.
    drop(listener);
}

#[cfg(unix)]
#[test]
#[should_panic(expected = "must stay under 100")]
fn r11_f5_over_budget_socket_path_guard_panics() {
    // A path at/over the budget must trip the explicit guard BEFORE
    // UnixListener::bind can fail with an opaque ENAMETOOLONG.
    let long_name = "r11-f5-over-budget-".to_string() + &"x".repeat(120);
    let long_path = std::env::temp_dir().join(long_name);
    let _listener = r2_bind_short_socket(&long_path);
}

/// Build the R11 F4 decoy-coordinate scenario against a REAL planner plan.
///
/// The profile mirrors the R6 collision fixture (a generic RoBind and the
/// identity-pinned MaskFile share one `(src, dst)` pair plus a writable
/// Tmpfs), but the workload command carries a decoy
/// `--ro-bind <mask> <decoy-dst>` triple AFTER the true bwrap `--`. The
/// planner records the accurate MaskFile coordinate; the test then tampers
/// the pin's `argv_index` to the decoy coordinate (the struct/JSON
/// deserialization attack class) and asserts the F4 guard fails closed with
/// the exact message and leaves the plan argv unrewritten. `scoped` adds a
/// pids limit so the argv is the systemd-wrapped stream with shifted
/// coordinates.
#[cfg(unix)]
fn r11_f4_decoy_index_rejected_for_real_plan(scoped: bool) {
    let label = if scoped {
        "f4decoy-sd"
    } else {
        "f4decoy-plain"
    };
    let mask = TempMaskFile::new();
    let mask_src = std::fs::canonicalize(mask.path()).expect("canonicalize F4 mask source");
    let dst = PathBuf::from(format!("/r11-f4-{label}-mask"));
    let decoy_dst = format!("/r11-f4-{label}-decoy-dst");
    let profile = r11_f4_decoy_profile(scoped, label, &mask_src, &dst, &decoy_dst);
    let backend = r11_f4_decoy_backend(scoped);

    let mut plan = backend
        .plan(&profile)
        .expect("the real collision+decoy profile must plan successfully");
    assert_eq!(plan.pinned_mounts.len(), 1, "exactly one MaskFile pin");
    let real_index = plan.pinned_mounts[0]
        .argv_index
        .expect("the planner records the accurate MaskFile argv index");
    assert_eq!(
        plan.argv[real_index],
        OsStr::new("--ro-bind"),
        "the accurate coordinate points at the MaskFile --ro-bind token"
    );
    assert_eq!(plan.argv[real_index + 2], dst.as_os_str());

    // The LAST `--` is the true bwrap workload separator (in the scoped
    // stream an earlier `--` is the systemd-run prefix separator).
    let last_dashdash = plan
        .argv
        .iter()
        .rposition(|word| word == OsStr::new("--"))
        .expect("the bwrap workload separator is present");
    let decoy_index = plan
        .argv
        .windows(3)
        .enumerate()
        .find_map(|(index, window)| {
            (window[0] == OsStr::new("--ro-bind") && window[2] == OsStr::new(decoy_dst.as_str()))
                .then_some(index)
        })
        .expect("the workload decoy --ro-bind triple is present in plan.argv");
    assert!(
        decoy_index > last_dashdash,
        "the decoy must sit after the true bwrap `--`: decoy={decoy_index} dash={last_dashdash}"
    );

    // Tamper the recorded coordinate to the post-separator decoy.
    plan.pinned_mounts[0].argv_index = Some(decoy_index);
    let argv_before = plan.argv.clone();
    let error = plan
        .prepare_launch()
        .expect_err("a decoy argv index must be rejected by the R11 F4 guard");
    assert!(
        matches!(error, SandboxError::BackendValidation(_)),
        "expected BackendValidation, got {error:?}"
    );
    let message = error.to_string();
    let expected = format!(
        "pinned mask recorded argv index {decoy_index} does not point to a recognized bwrap \
         option position before the workload separator"
    );
    assert!(
        message.contains(&expected),
        "the exact F4 index message must be reported:\nexpected substring: {expected}\nactual: {message}"
    );

    // The failed guard runs before any splice and the plan argv is untouched.
    assert_eq!(
        plan.argv, argv_before,
        "prepare_launch must not rewrite plan.argv on failure"
    );
    assert!(
        !plan.argv.windows(5).any(|window| {
            window[0] == OsStr::new("--perms") && window[2] == OsStr::new("--ro-bind-data")
        }),
        "no FD splice window may exist after the F4 rejection"
    );
    assert_eq!(
        plan.argv[real_index],
        OsStr::new("--ro-bind"),
        "the accurate real MaskFile slot must remain a plain path triple"
    );
    eprintln!(
        "R11_F4_DECOY_REJECT_OK scoped={scoped} real_index={real_index} decoy_index={decoy_index} \
         last_dashdash={last_dashdash}"
    );
}

/// Build the collision+decoy [`SandboxProfile`] for the R11 F4 real-plan
/// coordinate attack (see `r11_f4_decoy_index_rejected_for_real_plan`).
#[cfg(unix)]
fn r11_f4_decoy_profile(
    scoped: bool,
    label: &str,
    mask_src: &Path,
    dst: &Path,
    decoy_dst: &str,
) -> SandboxProfile {
    let decoy_command = vec![
        "/bin/true".to_string(),
        "--ro-bind".to_string(),
        mask_src.display().to_string(),
        decoy_dst.to_string(),
    ];
    SandboxProfile {
        kind: SandboxKind::Engine {
            engine_id: "codex".to_string(),
        },
        name: format!("r11-f4-{label}"),
        workdir: None,
        mounts: vec![
            MountSpec::RoBind {
                src: mask_src.to_path_buf(),
                dst: dst.to_path_buf(),
            },
            MountSpec::MaskFile {
                empty_file: mask_src.to_path_buf(),
                dst: dst.to_path_buf(),
            },
            MountSpec::Tmpfs {
                dst: PathBuf::from(format!("/r11-f4-{label}-write")),
                size_bytes: None,
            },
        ],
        env: EnvPolicy::default(),
        isolation: r4_isolation(false, NetworkPolicy::LoopbackOnly),
        limits: ResourceLimits {
            pids_max: if scoped { Some(64) } else { None },
            ..ResourceLimits::default()
        },
        command: decoy_command,
    }
}

/// Build the planner backend for the R11 F4 scenario: the scoped variant uses
/// the absolute `/usr/bin/systemd-run` with the R4 user systemd env.
#[cfg(unix)]
fn r11_f4_decoy_backend(scoped: bool) -> BwrapBackend {
    if scoped {
        let user_env = r4_systemd_user_env();
        BwrapBackend {
            systemd_run_program: PathBuf::from("/usr/bin/systemd-run"),
            ..BwrapBackend::default().with_systemd_user_env(user_env)
        }
    } else {
        BwrapBackend::default()
    }
}

#[cfg(unix)]
#[test]
fn r11_f4_decoy_index_after_workload_separator_rejected_unscoped() {
    r11_f4_decoy_index_rejected_for_real_plan(false);
}

#[cfg(unix)]
#[test]
fn r11_f4_decoy_index_after_workload_separator_rejected_scoped() {
    r11_f4_decoy_index_rejected_for_real_plan(true);
}

#[cfg(unix)]
#[test]
fn r11_f8_systemd_probe_uses_validated_plan_env_path_marker() {
    // A bare `systemd-run` is resolved and version-probed with the validated
    // plan env's EXCLUSIVE PATH. The stub's first line is 255 only when its
    // `$PATH` contains the unique marker embedded in its scratch bin dir;
    // any ambient/cleared PATH without the marker yields the 241 answer.
    let ordinal = R2_SCRATCH_NEXT.fetch_add(1, Ordering::Relaxed);
    let marker = format!("r11f8m{}-{ordinal}", std::process::id());
    let root = std::fs::canonicalize(std::env::temp_dir())
        .unwrap_or_else(|_| std::env::temp_dir())
        .join(format!("n252-pr410-r11-f8-{marker}"));
    let bin_dir = root.join("bin");
    std::fs::create_dir_all(&bin_dir).expect("create F8 marker bin dir");
    std::fs::set_permissions(&root, PermissionsExt::from_mode(0o700))
        .expect("chmod 0700 F8 scratch root");
    let stub = bin_dir.join("systemd-run");
    let script = format!(
        "#!/bin/sh\n\
         case \"$PATH\" in\n\
         \t*{marker}*) printf '%s\\n' 'systemd 255.4-1' ;;\n\
         \t*) printf '%s\\n' 'systemd 241.3-1' ;;\n\
         esac\n"
    );
    std::fs::write(&stub, script).expect("write F8 PATH-marker systemd-run stub");
    std::fs::set_permissions(&stub, PermissionsExt::from_mode(0o755))
        .expect("chmod 0755 F8 marker stub");

    // Start from the host-correct session env and override ONLY PATH with the
    // marker bin dir (the allowlist permits exactly these three keys).
    let mut plan_env = r4_systemd_user_env();
    plan_env.insert("PATH".to_string(), OsString::from(bin_dir.as_os_str()));

    let backend = BwrapBackend::default().with_systemd_user_env(plan_env.clone());
    let plan = backend
        .plan(&r4_systemd_profile(&root, EnvPolicy::default(), true))
        .expect("the marker-PATH v255 stub must plan the scoped wrapper");

    let expected_program = r11_resolve_bare_systemd_run_in_env(&plan_env)
        .expect("the explicit marker PATH resolves the bare systemd-run stub");
    assert_eq!(
        plan.program, expected_program,
        "the planner must resolve the bare word through the plan PATH: {:?}",
        plan.program
    );
    assert_eq!(
        plan.program,
        std::fs::canonicalize(&stub).expect("canonicalize the F8 stub"),
        "the probed program is the canonical marker stub inode"
    );
    assert!(
        argv_has(&plan.argv, "--expand-environment=no"),
        "the env-marked probe reports 255 -> the expand flag must be emitted: {:?}",
        plan.argv
    );
    assert_eq!(
        plan.env, plan_env,
        "the exact validated env reaches the plan"
    );
    assert!(
        r7_expected_expand_flag(&plan.program, &plan.env),
        "the test-side mirror probing with the same plan env must agree (>=254)"
    );

    // Contrast 1: a naive AMBIENT-inheriting probe of the same absolute stub
    // runs with the test process PATH, which never contains the runtime-created
    // marker dir, so the stub answers 241.
    let ambient = std::process::Command::new(&stub)
        .arg("--version")
        .output()
        .expect("ambient-inheriting F8 stub probe");
    let ambient_text = String::from_utf8_lossy(&ambient.stdout);
    assert!(
        ambient.status.success() && ambient_text.contains("systemd 241"),
        "an ambient PATH without the marker must yield the 241 branch: {ambient_text:?}"
    );

    // Contrast 2: an env-cleared probe with NO PATH (the helper's empty-env
    // arm) likewise cannot match the marker and must report pre-254.
    assert!(
        !r7_expected_expand_flag(&stub, &BTreeMap::new()),
        "a cleared env without the marker PATH must yield expand=false"
    );

    eprintln!(
        "R11_F8_ENV_PATH_MARKER_OK marker={marker} plan_program={} ambient={}",
        plan.program.display(),
        ambient_text.lines().next().unwrap_or("").trim()
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn audit86_p2_5_extra_inherited_fd_is_absent_inside_real_bwrap_sandbox() {
    let Some(bwrap) = r5_bwrap_or_skip("AUDIT86_P2_5") else {
        return;
    };
    let file = std::fs::File::open("/etc/hostname").expect("open fixture file");
    let inherited = rustix::io::dup(&file).expect("dup non-CLOEXEC inherited fd");
    let raw_fd = std::os::fd::AsRawFd::as_raw_fd(&inherited);
    assert!(raw_fd > 2, "inherited fd must be > 2: {raw_fd}");

    let workload =
        format!("if [ -e /proc/self/fd/{raw_fd} ]; then echo FD_PRESENT; else echo FD_CLOSED; fi");
    let mut mounts = r5_real_fhs_mounts();
    mounts.push(MountSpec::Tmpfs {
        dst: PathBuf::from("/tmp"),
        size_bytes: None,
    });
    let profile = SandboxProfile {
        kind: SandboxKind::Engine {
            engine_id: "codex".to_string(),
        },
        name: "audit86-p25-extra-fd".to_string(),
        workdir: None,
        mounts,
        env: EnvPolicy::default(),
        isolation: r4_isolation(false, NetworkPolicy::Inherited),
        limits: ResourceLimits::default(),
        command: vec!["/bin/sh".to_string(), "-c".to_string(), workload],
    };
    let backend = BwrapBackend {
        bwrap_program: bwrap,
        ..BwrapBackend::default()
    };
    let plan = backend.plan(&profile).expect("plan compiles");
    let output = plan
        .prepare_launch()
        .expect("prepare fd-guarded launch")
        .output()
        .expect("run real bwrap workload");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "real bwrap workload must succeed: stdout={stdout:?} stderr={stderr:?}"
    );
    assert!(
        stdout.contains("FD_CLOSED") && !stdout.contains("FD_PRESENT"),
        "inherited fd {raw_fd} must be absent inside the sandbox: stdout={stdout:?} stderr={stderr:?}"
    );
}
