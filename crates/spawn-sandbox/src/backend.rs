//! Sandbox backend abstraction, execution plans, and typed validation errors.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, ExitStatus, Output, Stdio};

use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use thiserror::Error;

use crate::limits::CgroupV2Plan;
use crate::profile::SandboxProfile;

/// Errors returned while validating or planning a sandboxed execution.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SandboxError {
    /// A mount or working directory path is invalid (relative, empty, or contains NUL).
    #[error("invalid sandbox path `{path}`: {reason}")]
    InvalidPath {
        /// Offending path string.
        path: String,
        /// Explanation.
        reason: String,
    },
    /// A forbidden credential or database URL environment variable would enter the sandbox.
    #[error("forbidden environment variable `{key}` blocked from entering sandbox")]
    SecretEnvLeak {
        /// Offending variable name.
        key: String,
    },
    /// Sandbox profile lacked an explicit writable working tree or target root.
    #[error("sandbox profile requires at least one writable workspace/tmp mount")]
    MissingWritableRoot,
    /// Resource limits or cgroup v2 parameters failed validation.
    #[error("invalid resource limits: {0}")]
    InvalidLimits(String),
    /// Requested isolation or backend feature is unsupported on this host.
    #[error("sandbox backend unsupported on host: {0}")]
    UnsupportedOnHost(String),
    /// Backend-specific validation error.
    #[error("sandbox backend validation error: {0}")]
    BackendValidation(String),
}

/// Kind of a host path whose inode identity is pinned into an [`ExecutionPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinnedMountKind {
    /// A private empty `0o444` regular file bound over a secret file
    /// (`MountSpec::MaskFile`).
    MaskFile,
    /// A trusted host Unix-domain socket bound read-only into the sandbox
    /// (`MountSpec::UnixSocketBind`, e.g. the gate PostgreSQL socket).
    UnixSocket,
}

/// A mount source validated at plan time and pinned by its kernel identity
/// (`st_dev`, `st_ino`, `st_uid`, `st_mode`).
///
/// [`ExecutionPlan::verify_pinned_mounts`] re-stats every pinned source and
/// re-runs the trusted-ancestor-chain and file-type checks before the plan is
/// executed, so an inode swap (rename/replace) between planning and launch is
/// detected and fails closed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedMount {
    /// Whether the pinned source is a mask file or a Unix socket.
    pub kind: PinnedMountKind,
    /// Host source path as validated and normalized at plan time.
    pub src: PathBuf,
    /// Destination path inside the sandbox.
    pub dst: PathBuf,
    /// `st_dev` of the source inode.
    pub dev: u64,
    /// `st_ino` of the source inode.
    pub ino: u64,
    /// `st_uid` of the source inode.
    pub uid: u32,
    /// `st_mode` of the source inode (full mode bits).
    pub mode: u32,
    /// Exact 0-based index of the `--ro-bind` token of this pin's path-bind
    /// triple inside [`ExecutionPlan::argv`] (Codex R6 P1-1).
    ///
    /// Recorded at emit time against the raw bwrap argument vector and then
    /// shifted by the systemd wrapper prefix when a cgroup scope wraps the
    /// stream. `None` only for pins deserialized from pre-R6 plans; launch
    /// rewriting then falls back to a rightmost `(src, dst)` window search.
    #[serde(default)]
    pub argv_index: Option<usize>,
}

/// Classification of a generic bind source captured while planning an
/// [`ExecutionPlan`] (Codex R5 P1-4).
///
/// The launch re-verification in [`ExecutionPlan::verify_pinned_mounts`]
/// dispatches on this kind so that missing sources, plain files, real
/// directories, and symlinks-to-directories are each re-checked with the
/// matching `stat`/`read_link`/rescan contract instead of assuming every
/// audited source is a directory. The identity fields duplicate the
/// top-level [`AuditedDir::dev`]/[`AuditedDir::ino`] for self-contained
/// serialized records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditedSourceKind {
    /// The source path did not exist at plan time (typically a
    /// `RoBindTry`); launch verification requires it to still be absent.
    Missing,
    /// A non-symlink regular file (or a bind whose followed source is a
    /// regular file) with its pinned kernel identity.
    RegularFile {
        /// `st_dev` of the file inode.
        dev: u64,
        /// `st_ino` of the file inode.
        ino: u64,
    },
    /// A real, non-symlink directory with its pinned kernel identity.
    Directory {
        /// `st_dev` of the directory inode.
        dev: u64,
        /// `st_ino` of the directory inode.
        ino: u64,
    },
    /// A symlink pointing at a directory.
    ///
    /// `link_target` is the exact `read_link` spelling recorded at plan
    /// time; `target_dev`/`target_ino` are the FOLLOWED target directory
    /// identity.
    SymlinkToDir {
        /// Raw symlink target string as returned by `read_link`.
        link_target: PathBuf,
        /// `st_dev` of the followed target directory.
        target_dev: u64,
        /// `st_ino` of the followed target directory.
        target_ino: u64,
    },
    /// A symlink pointing at a regular file (Codex R6 P1-4).
    ///
    /// The link itself is re-lstat'd at launch and its exact `read_link`
    /// spelling compared; the followed regular file keeps the recorded
    /// `(target_dev, target_ino)` identity.
    SymlinkToFile {
        /// Raw symlink target string as returned by `read_link`.
        link_target: PathBuf,
        /// `st_dev` of the followed regular file.
        target_dev: u64,
        /// `st_ino` of the followed regular file.
        target_ino: u64,
    },
    /// A symlink whose target does not exist at plan time (Codex R6 P1-4).
    ///
    /// Launch verification requires the link to still be a symlink with the
    /// same target spelling and the target to still be absent.
    DanglingSymlink {
        /// Raw symlink target string as returned by `read_link`.
        link_target: PathBuf,
    },
    /// A non-socket special node (FIFO, character/block device) or a symlink
    /// to one (Codex R6 P1-4). `category` is the stable classification token
    /// (`fifo`, `char_device`, `block_device`, `symlink_to_fifo`, ...).
    SpecialNode {
        /// Stable file-type category token.
        category: String,
    },
    /// A directory record serialized by pre-R6 code: the JSON carries
    /// top-level `dev`/`ino` and no `kind` field (Codex R6 P2-2).
    ///
    /// Verification compares against [`AuditedDir::dev`]/[`AuditedDir::ino`]
    /// rather than the zero identity of the old default variant.
    LegacyDirectory,
}

impl Default for AuditedSourceKind {
    /// Missing `kind` in a serialized record means a pre-R6 directory audit
    /// whose identity lives in the top-level [`AuditedDir::dev`]/
    /// [`AuditedDir::ino`] fields (Codex R6 P2-2).
    fn default() -> Self {
        Self::LegacyDirectory
    }
}

/// A mount tree whose directory identity and socket/credential contents were
/// audited while planning and are re-checked immediately before launch.
///
/// `BwrapBackend::plan` records one [`AuditedDir`] per non-exempt generic bind
/// source that participates in the socket-mask audit, including missing
/// sources, regular files, and symlinks-to-directories (Codex R5 P1-4).
/// [`ExecutionPlan::verify_pinned_mounts`] re-checks the source according to
/// [`AuditedSourceKind`] and re-runs the credential/socket scans so a
/// credential planted or a socket created after planning aborts the launch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditedDir {
    /// Host source path as normalized at plan time.
    pub src: PathBuf,
    /// Destination path inside the sandbox.
    pub dst: PathBuf,
    /// Source classification at plan time (defaults to
    /// [`AuditedSourceKind::Directory`] for records serialized before R5).
    #[serde(default)]
    pub kind: AuditedSourceKind,
    /// `st_dev` of the verified source inode at plan time.
    ///
    /// For [`AuditedSourceKind::SymlinkToDir`] this is the followed target
    /// directory's device; for [`AuditedSourceKind::Missing`] it is zero.
    pub dev: u64,
    /// `st_ino` of the verified source inode at plan time.
    ///
    /// For [`AuditedSourceKind::SymlinkToDir`] this is the followed target
    /// directory's inode; for [`AuditedSourceKind::Missing`] it is zero.
    pub ino: u64,
    /// Whether this tree belongs to a `GateBuild`/`GateScenario` profile
    /// (enables the recursive credential re-scan at launch).
    pub is_gate: bool,
    /// Socket paths discovered inside the tree at plan time (kernel identity
    /// is not pinned for these; any NEW socket at launch is rejected).
    #[serde(default)]
    pub known_sockets: Vec<PathBuf>,
    /// Normalized destinations of earlier `Tmpfs` mounts that shield runtime
    /// credential roots for this bind, used to rebuild the protected-root
    /// set during the launch credential re-scan (Codex R5 P1-4).
    #[serde(default)]
    pub shield_roots: Vec<PathBuf>,
    /// Canonicalized approved bind root used to allow internal symlinks whose
    /// resolved targets stay inside the approved tree while still rejecting
    /// escapes into protected roots (Codex R5 P2-4).
    #[serde(default)]
    pub approved_root: Option<PathBuf>,
    /// Whether launch verification must re-walk the tree for Unix sockets
    /// (Codex R6 P1-4). Defaults to `true` for records serialized before R6;
    /// gate profiles planned with `mask_host_sockets = false` record `false`
    /// because no socket audit ran at plan time.
    #[serde(default = "crate::isolation::default_true")]
    pub check_sockets: bool,
    /// Whether the `.cargo/bin` PATH-separator carve-out may apply to this
    /// bind's credential/source audit (Codex R6 P1-5). `Some(true)` only for
    /// read-only `RoBind`/`RoBindTry` sources; writable `RwBind` records and
    /// workspace validation always carry `Some(false)`.
    ///
    /// Codex R7 P2-6: the field is now `Option<bool>` so records serialized by
    /// pre-R6 code (which never emitted it) deserialize as `None`; launch
    /// verification then infers the exception from the plan argv via
    /// [`ExecutionPlan::effective_cargo_exception`] instead of silently
    /// defaulting to `false` (which rejected legitimate pre-R6 cargo binds).
    #[serde(default)]
    pub allow_cargo_exception: Option<bool>,
}

/// Deterministic, shell-free execution plan produced by a [`SandboxBackend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    /// Top-level launcher executable (e.g., `/usr/bin/bwrap` or `systemd-run`).
    pub program: PathBuf,
    /// Ordered argument list passed directly to `execve`.
    ///
    /// Native [`OsString`] storage so non-UTF-8 paths (for example a mask
    /// source or workspace containing arbitrary bytes) survive planning and
    /// reach `Command::arg` without a `to_string_lossy()` round-trip that
    /// would corrupt the path.
    pub argv: Vec<OsString>,
    /// Cleaned environment handed to the top-level launcher.
    ///
    /// Values are native [`OsString`] so non-UTF-8 values (raw byte paths in
    /// `TMPDIR`/`RUSTUP_HOME`, ...) survive to `execve`; keys remain strict
    /// UTF-8 environment variable names.
    pub env: BTreeMap<String, OsString>,
    /// Working directory inside the sandbox (`None` => backend default, no `--chdir`).
    pub workdir: Option<PathBuf>,
    /// Optional cgroup v2 enforcement / delegation metadata.
    pub cgroup: Option<CgroupV2Plan>,
    /// Non-fatal planning notes (e.g., seccomp / Landlock rules attached).
    pub notes: Vec<String>,
    /// Identity-pinned mask files and Unix sockets validated at plan time.
    ///
    /// Defaults to empty for plans that carry no pinned sources; older
    /// serialized plans deserialize without this field.
    #[serde(default)]
    pub pinned_mounts: Vec<PinnedMount>,
    /// Directory trees audited for sockets/credentials at plan time and
    /// re-verified before launch.
    #[serde(default)]
    pub audited_dirs: Vec<AuditedDir>,
}

/// A launch-ready command for an [`ExecutionPlan`].
///
/// # R11 per-mask descriptor trampoline (Codex High R11 F1)
///
/// A [`PinnedMountKind::MaskFile`] pin is contractually an empty regular file
/// with mode `0o444`; its content is therefore identical to `/dev/null`. The
/// parent process no longer keeps any mask descriptor alive:
///
/// 1. [`ExecutionPlan::prepare_launch`] opens every pin once through the
///    private `open_pinned_mask_fd` helper solely to re-verify its identity,
///    type, size and mode, and drops the verification [`std::fs::File`]
///    immediately; the parent process retains no mask descriptor.
/// 2. Pin ordinal `m` (emission order) gets its OWN deterministic child fd
///    `3 + m`; every spliced bwrap window uses
///    `--perms 0444 --ro-bind-data <3+m> <dst>`. Distinct fds are required
///    because bubblewrap's `--ro-bind-data` consumes (closes) each passed
///    descriptor per window, so one shared fd cannot serve K>1 windows on
///    every bwrap build.
/// 3. The `3..3+K-1` descriptors are synthesized inside a trusted absolute
///    Perl (preferred) or Python 3 (`-I -S`) trampoline running the
///    `PERL_TRAMPOLINE_SCRIPT` / `PYTHON_TRAMPOLINE_SCRIPT` contract:
///    each fd is opened to `/dev/null`, verified as a character device,
///    aligned with `dup2`, made inheritable across `exec`, and the escaped
///    sensitive environment keys are restored before the real program is
///    exec'd with the spliced argv. The trampoline is the command stored in
///    [`Self::command`] when `K > 0` on Unix; with no mask pins (and on
///    non-Unix) the command is the native program directly.
///
/// Because the parent holds zero mask FDs after preparation, unrelated
/// concurrent spawns can never inherit a pinned mask descriptor, and replacing
/// a host mask path after prepare cannot change what the child sees (the child
/// reads `/dev/null`, and bwrap synthesizes its own mode-444 zero-byte file
/// from the bound descriptor).
///
/// [`Self::target_args`] is the reminted + mask-spliced native argv (the
/// coordinates tests and host wrappers should index). [`Self::command`] is the
/// actual spawned command: for a trampoline launch its program is a trusted
/// absolute Perl/Python interpreter and its argument list carries the
/// `-e <script> <esc_prefix> <k> <program>` prefix (Perl) or the
/// `-I -S -c <script> <esc_prefix> <k> <program>` prefix (Python), followed
/// by the same target args.
#[derive(Debug)]
pub struct PreparedLaunch {
    /// The command to spawn: either the native program or the trusted
    /// Perl/Python mask-trampoline interpreter.
    command: std::process::Command,
    /// The native program path from the plan (absolute for cgroup-scoped plans).
    program: PathBuf,
    /// The reminted and mask-spliced native argv, in plan-argv coordinates.
    target_args: Vec<OsString>,
    /// Number of MaskFile pins spliced into the target argv. Each spliced
    /// window references its OWN deterministic child fd `3 + ordinal`
    /// (i.e. `3..3+K-1`), synthesized by the trampoline; the count is the
    /// number of mask destinations and the number of trampoline fds. Always
    /// `0` on non-Unix and for pin-free plans.
    pinned_mask_count: usize,
    /// Whether the caller explicitly configured stdin via [`Self::stdin`].
    /// [`Self::output`] attaches `Stdio::null()` only when this is `false`.
    stdin_configured: bool,
}

/// Base child fd for the per-mask trusted-interpreter trampoline (Codex R11
/// F1). Mask ordinal `m` (0-based, in `pinned_mounts` emission order) uses
/// fd `MASK_TRAMPOLINE_FD_BASE + m`; with K masks the trampoline synthesizes
/// exactly fds `3 .. 3 + K - 1`, one per spliced `--ro-bind-data` window.
///
/// R10 shared a single fd 3 across all windows. Bubblewrap's
/// `--ro-bind-data FD DEST` consumes the passed descriptor per window (the
/// upstream 0.12 behavior closes it after splicing), so reusing one fd for a
/// second window is not portable across bwrap builds (the second window can
/// fail with EBADF). Distinct deterministic fds make every window
/// self-contained. The descriptors are synthesized inside a trusted absolute
/// Perl/Python interpreter rather than `/bin/sh`: the verification host's
/// dash 0.5.10 cannot parse multi-digit fd prefixes (`exec 10</dev/null`
/// fails), an empty `PATH` makes a bare shell word resolve through
/// `/usr/local/bin`, and Bash 3.2 mutates the shell environment.
#[cfg(unix)]
const MASK_TRAMPOLINE_FD_BASE: i32 = 3;

/// Which trusted interpreter [`resolve_mask_trampoline`] selected.
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrampolineKind {
    /// An absolute Perl interpreter running [`PERL_TRAMPOLINE_SCRIPT`].
    Perl,
    /// An absolute Python 3 interpreter (`-I -S`) running
    /// [`PYTHON_TRAMPOLINE_SCRIPT`].
    Python,
}

/// Lightweight trusted Perl fd-guard trampoline for pin-free Unix launches
/// (Audit 86 P2-5). On the normal Linux path it avoids loading POSIX/Fcntl
/// (keeps launch overhead near native) and closes every inherited fd > 2 via
/// Perl's built-in `open`/`close` fd-handle binding; when neither `/proc/self/fd`
/// nor `/dev/fd` is available it first tries Linux `close_range(2)` (syscall
/// 436) to close every descriptor above the kept window in O(1), then falls
/// back to closing every fd up to the real `POSIX::sysconf(_SC_OPEN_MAX)`
/// soft limit (Audit 135 P1-8: no 65536 cap that would leak higher fds) and
/// fails closed with exit 126 when no bound is available. It then restores
/// escaped env keys and execs the target.
#[cfg(unix)]
const PERL_FD_GUARD_SCRIPT: &str = r#"# Legacy unauthenticated sentinel SPAWN_TRAMPOLINE_EXEC_ERR=2\n is rejected unless token-authenticated.
my $spawn_token = pop @ARGV;
my $esc_prefix = shift @ARGV;
my $spawn_k = shift @ARGV;
my $spawn_prog = shift @ARGV;
if (opendir(my $spawn_dh, "/proc/self/fd")) {
    my $spawn_dir_fd = fileno($spawn_dh);
    while (defined(my $spawn_entry = readdir($spawn_dh))) {
        next unless $spawn_entry =~ /^[0-9]+$/;
        my $spawn_fd = 0 + $spawn_entry;
        next if $spawn_fd <= 2 || (defined($spawn_dir_fd) && $spawn_fd == $spawn_dir_fd) || ($spawn_fd >= 3 && $spawn_fd < 3 + $spawn_k);
        if (open(my $spawn_rw, "+<&=$spawn_fd")) { close($spawn_rw); }
        elsif (open(my $spawn_ro, "<&=$spawn_fd")) { close($spawn_ro); }
        elsif (open(my $spawn_wo, ">&=$spawn_fd")) { close($spawn_wo); }
    }
    closedir($spawn_dh);
} elsif (opendir(my $spawn_dh, "/dev/fd")) {
    my $spawn_dir_fd = fileno($spawn_dh);
    while (defined(my $spawn_entry = readdir($spawn_dh))) {
        next unless $spawn_entry =~ /^[0-9]+$/;
        my $spawn_fd = 0 + $spawn_entry;
        next if $spawn_fd <= 2 || (defined($spawn_dir_fd) && $spawn_fd == $spawn_dir_fd) || ($spawn_fd >= 3 && $spawn_fd < 3 + $spawn_k);
        if (open(my $spawn_rw, "+<&=$spawn_fd")) { close($spawn_rw); }
        elsif (open(my $spawn_ro, "<&=$spawn_fd")) { close($spawn_ro); }
        elsif (open(my $spawn_wo, ">&=$spawn_fd")) { close($spawn_wo); }
    }
    closedir($spawn_dh);
} else {
    my $spawn_closed = 0;
    if ($^O eq 'linux') {
        eval { $spawn_closed = 1 if syscall(436, 3 + $spawn_k, 0xFFFFFFFF, 0) == 0; };
    }
    if (!$spawn_closed) {
        my $spawn_max;
        eval { require POSIX; $spawn_max = POSIX::sysconf(POSIX::_SC_OPEN_MAX()); };
        defined($spawn_max) && $spawn_max > 2 or do {
            print STDERR "SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source\n";
            exit 126;
        };
        for (my $fd = 3; $fd < $spawn_max; $fd++) {
            next if $fd >= 3 && $fd < 3 + $spawn_k;
            POSIX::close($fd);
        }
    }
}
if (length($esc_prefix)) {
    my $plen = length($esc_prefix);
    for my $ek (grep { index($_, $esc_prefix) == 0 } keys %ENV) {
        my $orig = substr($ek, $plen);
        $ENV{$orig} = delete $ENV{$ek};
    }
}
if (!length($spawn_prog)) {
    print STDERR "SPAWN_TRAMPOLINE_EXEC_ERR=$spawn_token:2\n";
    exit 127;
}
exec { $spawn_prog } $spawn_prog, @ARGV;
if ($!) {
    my $spawn_errno = 0 + $!;
    print STDERR "SPAWN_TRAMPOLINE_EXEC_ERR=$spawn_token:$spawn_errno\n";
}
exit 127;
"#;

/// Prescribed Perl mask trampoline (Codex R11 F1), kept verbatim as the
/// production contract.
///
/// The interpreter argument vector after `-e <script>` is
/// `<esc_prefix> <k> <prog> <argv...> <token>` (the script pops the
/// per-launch authenticating token from the end of `@ARGV` and shifts the
/// first three words). For every fd in `3 .. 3 + k - 1` it opens `/dev/null`,
/// verifies the opened descriptor is a character device, aligns it to the
/// deterministic target fd with `dup2`, clears `FD_CLOEXEC` on a kept
/// `PerlIO` duplicate so the descriptor survives `exec`, restores sensitive
/// environment keys that were renamed with `esc_prefix` for the interpreter
/// invocation, and finally execs the real target with the spliced argv.
/// Any `/dev/null`/fd failure emits `SPAWN_TRAMPOLINE_FD_ERR=<token>:no_fd_source`
/// and exits `126`; an empty target program exits `127` with a
/// token-authenticated exec sentinel.
#[cfg(unix)]
const PERL_TRAMPOLINE_SCRIPT: &str = r#"# Legacy unauthenticated sentinel SPAWN_TRAMPOLINE_EXEC_ERR=2\n is rejected unless token-authenticated.
use POSIX ();
use Fcntl qw(O_RDONLY F_SETFD S_ISCHR);
my $spawn_token = pop @ARGV;
my $esc_prefix = shift @ARGV;
my $k = shift @ARGV;
my $prog = shift @ARGV;
(!-l "/dev/null") or do { print STDERR "SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source\n"; POSIX::_exit(126); };
my @keep;
for my $fd (3 .. 3 + $k - 1) {
    my $o = POSIX::open("/dev/null", O_RDONLY);
    defined $o or do { print STDERR "SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source\n"; POSIX::_exit(126); };
    my @st = POSIX::fstat($o);
    (@st && S_ISCHR($st[2])) or do { print STDERR "SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source\n"; POSIX::_exit(126); };
    if ($o != $fd) {
        defined POSIX::dup2($o, $fd) or do { print STDERR "SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source\n"; POSIX::_exit(126); };
        POSIX::close($o);
    }
    open my $fh, "<&=", $fd or do { print STDERR "SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source\n"; POSIX::_exit(126); };
    fcntl($fh, F_SETFD, 0) or do { print STDERR "SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source\n"; POSIX::_exit(126); };
    push @keep, $fh;
}
my %spawn_keep = map { $_ => 1 } (3 .. 3 + $k - 1);
if (opendir(my $spawn_dh, "/proc/self/fd")) {
    my $spawn_dir_fd = fileno($spawn_dh);
    while (defined(my $spawn_entry = readdir($spawn_dh))) {
        next unless $spawn_entry =~ /^[0-9]+$/;
        my $spawn_fd = 0 + $spawn_entry;
        next if $spawn_fd <= 2 || (defined($spawn_dir_fd) && $spawn_fd == $spawn_dir_fd) || $spawn_keep{$spawn_fd};
        POSIX::close($spawn_fd);
    }
    closedir($spawn_dh);
} elsif (opendir(my $spawn_dh, "/dev/fd")) {
    my $spawn_dir_fd = fileno($spawn_dh);
    while (defined(my $spawn_entry = readdir($spawn_dh))) {
        next unless $spawn_entry =~ /^[0-9]+$/;
        my $spawn_fd = 0 + $spawn_entry;
        next if $spawn_fd <= 2 || (defined($spawn_dir_fd) && $spawn_fd == $spawn_dir_fd) || $spawn_keep{$spawn_fd};
        POSIX::close($spawn_fd);
    }
    closedir($spawn_dh);
} else {
    my $spawn_closed = 0;
    if ($^O eq 'linux') {
        eval { $spawn_closed = 1 if syscall(436, 3 + $k, 0xFFFFFFFF, 0) == 0; };
    }
    if (!$spawn_closed) {
        my $spawn_max;
        eval { $spawn_max = POSIX::sysconf(POSIX::_SC_OPEN_MAX()); };
        defined($spawn_max) && $spawn_max > 2 or do { print STDERR "SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source\n"; POSIX::_exit(126); };
        for (my $fd = 3; $fd < $spawn_max; $fd++) {
            next if $fd < 3 + $k;
            POSIX::close($fd);
        }
    }
}
if (length($esc_prefix)) {
    my $plen = length($esc_prefix);
    for my $ek (grep { index($_, $esc_prefix) == 0 } keys %ENV) {
        my $orig = substr($ek, $plen);
        $ENV{$orig} = delete $ENV{$ek};
    }
}
if (!length($prog)) {
    print STDERR "SPAWN_TRAMPOLINE_EXEC_ERR=$spawn_token:2\n";
    POSIX::_exit(127);
}
exec { $prog } $prog, @ARGV;
if ($!) {
    my $spawn_errno = 0 + $!;
    print STDERR "SPAWN_TRAMPOLINE_EXEC_ERR=$spawn_token:$spawn_errno\n";
}
POSIX::_exit(127);
"#;

/// Python 3.7-compatible mirror of [`PERL_TRAMPOLINE_SCRIPT`] (Codex R11
/// F1; Codex R12 P1-2 hardening).
///
/// Production invokes it as
/// `python3 -I -S -c <script> <esc_prefix> <k> <allowed_count> <key...>
/// <prog> <argv...> <token>`; under `-c`, `sys.argv[0]` is `"-c"`, so the
/// first script argument is `sys.argv[1]`. The script pops the per-launch
/// authenticating token from the end of `sys.argv` first. The `<key...>` list
/// is the EXACT set of plan environment key names (passed with zero values):
/// the script synthesizes the same `3 .. 3+k-1` `/dev/null` character-device
/// fds with inheritable flags, restores the escaped environment byte keys,
/// then builds `clean_env` by retaining only restored keys whose name is in
/// the allowlist and `execve`s the target with that filtered environment.
/// The filter strips variables the interpreter itself injects during startup
/// (Python 3.7's PEP 538 locale coercion adds `LC_CTYPE` even for an empty
/// cleared environment), so the target receives exactly the plan environment.
#[cfg(unix)]
const PYTHON_TRAMPOLINE_SCRIPT: &str = r#"# Legacy unauthenticated sentinel SPAWN_TRAMPOLINE_EXEC_ERR=2\n is rejected unless token-authenticated.
import os
import stat
import sys

token = sys.argv.pop()
esc_prefix = sys.argv[1]
k = int(sys.argv[2])
allowed_count = int(sys.argv[3])
allowed_keys = set()
arg_index = 4
for _ in range(allowed_count):
    allowed_keys.add(sys.argv[arg_index].encode("utf-8", "surrogateescape"))
    arg_index += 1
prog = sys.argv[arg_index]
arg_index += 1
args = sys.argv[arg_index:]

def spawn_fd_fail():
    os.write(2, ("SPAWN_TRAMPOLINE_FD_ERR=%s:no_fd_source\n" % token).encode())
    os._exit(126)

if os.path.islink("/dev/null"):
    spawn_fd_fail()

prefix_b = esc_prefix.encode("utf-8", "surrogateescape")
for fd in range(3, 3 + k):
    try:
        o = os.open("/dev/null", os.O_RDONLY)
        st = os.fstat(o)
        if not stat.S_ISCHR(st.st_mode):
            spawn_fd_fail()
        if o != fd:
            os.dup2(o, fd)
            os.close(o)
        os.set_inheritable(fd, True)
    except OSError:
        spawn_fd_fail()

keep_fds = set(range(3, 3 + k))
close_candidates = None
try:
    close_candidates = [int(name) for name in os.listdir("/proc/self/fd") if name.isdigit()]
except OSError:
    try:
        close_candidates = [int(name) for name in os.listdir("/dev/fd") if name.isdigit()]
    except OSError:
        pass
if close_candidates is None:
    closed = False
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            libc = ctypes.CDLL(None, use_errno=True)
            libc.syscall.restype = ctypes.c_long
            if libc.syscall(ctypes.c_long(436), ctypes.c_uint(3 + k), ctypes.c_uint(0xFFFFFFFF), ctypes.c_uint(0)) == 0:
                closed = True
        except Exception:
            closed = False
    if not closed:
        try:
            import resource
            soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        except (ImportError, OSError, ValueError):
            spawn_fd_fail()
        if soft == resource.RLIM_INFINITY or soft <= 2:
            spawn_fd_fail()
        spawn_max = soft
        for fd in range(3, spawn_max):
            if fd > 2 and fd not in keep_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
else:
    for fd in close_candidates:
        if fd > 2 and fd not in keep_fds:
            try:
                os.close(fd)
            except OSError:
                pass

if prefix_b:
    for key in list(os.environb.keys()):
        if key.startswith(prefix_b):
            orig = key[len(prefix_b):]
            os.environb[orig] = os.environb.pop(key)

if not prog:
    os.write(2, ("SPAWN_TRAMPOLINE_EXEC_ERR=%s:2\n" % token).encode())
    os._exit(127)
clean_env = {key: value for key, value in os.environb.items() if key in allowed_keys}
try:
    os.execve(prog, [prog] + args, clean_env)
except OSError as exc:
    os.write(2, ("SPAWN_TRAMPOLINE_EXEC_ERR=%s:%d\n" % (token, exc.errno)).encode())
os._exit(127)
"#;

/// Resolve a trusted absolute interpreter for the mask trampoline (Codex R11
/// F1).
///
/// Perl is tried first (the primary prescribed script; Perl 5.28 is present
/// on the n252 verification host), then Python 3. A candidate qualifies
/// only when `metadata` says it is a regular file with at least one execute
/// bit. `PATH` is never consulted: an empty or hostile plan/ambient `PATH`
/// must not select the trampoline interpreter.
#[cfg(unix)]
fn resolve_mask_trampoline() -> Result<(PathBuf, TrampolineKind), SandboxError> {
    const CANDIDATES: &[(&str, TrampolineKind)] = &[
        ("/usr/bin/perl", TrampolineKind::Perl),
        ("/bin/perl", TrampolineKind::Perl),
        ("/usr/bin/python3", TrampolineKind::Python),
        ("/bin/python3", TrampolineKind::Python),
    ];
    for (path, kind) in CANDIDATES {
        let candidate = Path::new(path);
        if let Ok(metadata) = std::fs::metadata(candidate)
            && metadata.is_file()
            && metadata.mode() & 0o111 != 0
        {
            return Ok((candidate.to_path_buf(), *kind));
        }
    }
    Err(SandboxError::UnsupportedOnHost(
        "mask descriptor trampoline requires a trusted executable Perl (/usr/bin/perl or \
         /bin/perl) or Python 3 (/usr/bin/python3 or /bin/python3) interpreter"
            .to_string(),
    ))
}

/// Environment keys that can hijack a Perl/Python interpreter or the
/// dynamic loader before the trampoline restores the plan environment
/// (Codex R11 F1). Such keys are renamed with
/// [`mask_trampoline_esc_prefix`] for the interpreter invocation and
/// restored by the trampoline script before `exec` of the real target.
#[cfg(unix)]
fn mask_trampoline_key_is_sensitive(key: &str) -> bool {
    const SENSITIVE_PREFIXES: &[&str] = &["PERL", "PYTHON", "LD_", "DYLD_", "MALLOC_", "GLIBC_"];
    const SENSITIVE_EXACT: &[&str] = &["GCONV_PATH", "LOCPATH", "HOSTALIASES", "RES_OPTIONS"];
    SENSITIVE_PREFIXES
        .iter()
        .any(|prefix| key.starts_with(prefix))
        || SENSITIVE_EXACT.contains(&key)
}

/// Choose the escape prefix `__SPAWN_SANDBOX_ENV_ESC_<n>_` such that no plan
/// environment key already starts with it (Codex R11 F1).
///
/// The bound is pigeonhole: there are `env.len() + 1` candidates
/// (`n = 0..=env.len()`) and each existing key can collide with at most one
/// candidate (the prefix includes the trailing underscore after `n`), so at
/// least one candidate is free.
#[cfg(unix)]
fn mask_trampoline_esc_prefix(env: &BTreeMap<String, OsString>) -> String {
    for n in 0..=env.len() {
        let candidate = format!("__SPAWN_SANDBOX_ENV_ESC_{n}_");
        if env.keys().all(|key| !key.starts_with(&candidate)) {
            return candidate;
        }
    }
    unreachable!("pigeonhole guarantees one of env.len()+1 escape prefixes is free")
}

/// Build the cleared-environment map for the trampoline Command (Codex R11
/// F1): sensitive keys are renamed to `<esc_prefix><original>` so the
/// interpreter itself never sees them; every other key passes through
/// unchanged. The trampoline script reverses the renaming before exec.
#[cfg(unix)]
fn mask_trampoline_env(
    env: &BTreeMap<String, OsString>,
    esc_prefix: &str,
) -> Vec<(OsString, OsString)> {
    env.iter()
        .map(|(key, value)| {
            let command_key = if mask_trampoline_key_is_sensitive(key) {
                let mut renamed = OsString::from(esc_prefix);
                renamed.push(key);
                renamed
            } else {
                OsString::from(key)
            };
            (command_key, value.clone())
        })
        .collect()
}

/// Assign the deterministic child fd for mask ordinal `ordinal` (0-based in
/// `pinned_mounts` emission order): `3 + ordinal`, with checked arithmetic
/// and a typed validation error instead of overflow.
#[cfg(unix)]
fn mask_slot_raw_fd(ordinal: usize) -> Result<i32, SandboxError> {
    let ordinal_i32 = i32::try_from(ordinal).map_err(|_| {
        SandboxError::BackendValidation(format!(
            "mask pin ordinal {ordinal} exceeds the supported trampoline fd window"
        ))
    })?;
    MASK_TRAMPOLINE_FD_BASE
        .checked_add(ordinal_i32)
        .ok_or_else(|| {
            SandboxError::BackendValidation(
                "mask trampoline fd number overflowed the i32 fd range".to_string(),
            )
        })
}

impl PreparedLaunch {
    /// Borrow the underlying spawn command for argv/env/program inspection.
    ///
    /// For a mask-trampoline launch the command program is the resolved
    /// trusted Perl/Python interpreter and its arguments begin with
    /// `-e <script> <esc_prefix> <k> <program>` (Perl) or
    /// `-I -S -c <script> <esc_prefix> <k> <allowed_count> <key...>
    /// <program>` (Python); use [`Self::target_args`] for the spliced native
    /// argv coordinates.
    #[must_use]
    pub fn command(&self) -> &std::process::Command {
        &self.command
    }

    /// Mutably borrow the underlying spawn command for stdio / process-group
    /// configuration. For trampoline launches this is the trusted interpreter
    /// command; the interpreter execs the target with the same stdio/process
    /// group inherited.
    pub fn command_mut(&mut self) -> &mut std::process::Command {
        &mut self.command
    }

    /// The native program path the plan resolved (e.g. the absolute bwrap or
    /// systemd-run path).
    #[must_use]
    pub fn program(&self) -> &Path {
        &self.program
    }

    /// The reminted and mask-spliced native argv, in the same coordinate
    /// system as [`ExecutionPlan::argv`] after slot splicing.
    #[must_use]
    pub fn target_args(&self) -> &[OsString] {
        &self.target_args
    }

    /// Number of MaskFile pins assigned deterministic child fds.
    #[must_use]
    pub fn pinned_mask_count(&self) -> usize {
        self.pinned_mask_count
    }

    /// Configure the child's standard input. This marks stdin as explicitly
    /// configured so [`Self::output`] does not replace it with `/dev/null`.
    pub fn stdin<T: Into<Stdio>>(&mut self, stdin: T) -> &mut Self {
        self.command.stdin(stdin);
        self.stdin_configured = true;
        self
    }

    /// Configure the child's standard output.
    pub fn stdout<T: Into<Stdio>>(&mut self, stdout: T) -> &mut Self {
        self.command.stdout(stdout);
        self
    }

    /// Configure the child's standard error.
    pub fn stderr<T: Into<Stdio>>(&mut self, stderr: T) -> &mut Self {
        self.command.stderr(stderr);
        self
    }

    /// Spawn the prepared command.
    ///
    /// The mask descriptors are synthesized inside the trampoline child (see
    /// the type docs); the parent holds no mask FDs, so a plain
    /// [`std::process::Command::spawn`] is sufficient and there is no
    /// CLOEXEC window to serialize.
    pub fn spawn(mut self) -> io::Result<Child> {
        self.command.spawn()
    }

    /// Run the prepared command to completion and capture its output.
    ///
    /// Unless the caller explicitly configured stdin via [`Self::stdin`],
    /// stdin is attached to `/dev/null` so the child never consumes the
    /// runner's stdin; stdout and stderr are piped.
    pub fn output(mut self) -> io::Result<Output> {
        if !self.stdin_configured {
            self.command.stdin(Stdio::null());
        }
        self.command.stdout(Stdio::piped());
        self.command.stderr(Stdio::piped());
        let child = self.spawn()?;
        child.wait_with_output()
    }

    /// Run the prepared command to completion with the configured stdio and
    /// return its exit status.
    ///
    /// Codex R11 F2: when the caller configured piped stdout/stderr, a
    /// scoped drain thread polls the pipe read ends together with a wake
    /// pipe via `rustix::event::poll` and reads/discards ready bytes in
    /// non-blocking mode. The main thread waits only on the DIRECT child; as
    /// soon as that child exits the wake write end is dropped, so the drain
    /// loop stops promptly even when orphaned background descendants still
    /// hold the pipe write ends open (the R10 `io::copy`-to-EOF design could
    /// block for the whole lifetime of such a descendant). The concurrent
    /// drain also prevents the classic pipe-buffer deadlock for large
    /// outputs. Drained bytes are discarded — callers that need output
    /// should use [`Self::output`].
    ///
    /// When neither stream is piped there is nothing to drain and this is a
    /// plain [`Child::wait`].
    pub fn status(self) -> io::Result<ExitStatus> {
        let mut child = self.spawn()?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        if stdout.is_none() && stderr.is_none() {
            return child.wait();
        }
        #[cfg(unix)]
        {
            status_wake_poll(child, stdout, stderr)
        }
        #[cfg(not(unix))]
        {
            std::thread::scope(|scope| {
                if let Some(mut stdout) = stdout {
                    scope.spawn(move || {
                        let _ = io::copy(&mut stdout, &mut io::sink());
                    });
                }
                if let Some(mut stderr) = stderr {
                    scope.spawn(move || {
                        let _ = io::copy(&mut stderr, &mut io::sink());
                    });
                }
                child.wait()
            })
        }
    }
}

/// R11 F2: drain piped child streams with a wake-poll loop while the main
/// thread waits for the direct child. See [`PreparedLaunch::status`].
#[cfg(unix)]
fn status_wake_poll(
    mut child: Child,
    stdout: Option<std::process::ChildStdout>,
    stderr: Option<std::process::ChildStderr>,
) -> io::Result<ExitStatus> {
    use rustix::event::{PollFd, PollFlags};
    use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
    use std::os::unix::io::AsFd;

    // Wake pipe: the main thread closes the write end immediately after
    // `child.wait()` returns; the drain loop's poll then reports HUP and
    // exits without waiting for pipe EOF from orphaned descendants.
    let (wake_read, wake_write) = std::io::pipe()?;

    // Switch the parent-side pipe read ends to non-blocking so the drain
    // read loop can stop at WouldBlock after consuming the ready bytes.
    if let Some(stream) = stdout.as_ref() {
        let flags = fcntl_getfl(stream.as_fd()).map_err(io::Error::from)?;
        fcntl_setfl(stream.as_fd(), flags | OFlags::NONBLOCK).map_err(io::Error::from)?;
    }
    if let Some(stream) = stderr.as_ref() {
        let flags = fcntl_getfl(stream.as_fd()).map_err(io::Error::from)?;
        fcntl_setfl(stream.as_fd(), flags | OFlags::NONBLOCK).map_err(io::Error::from)?;
    }

    std::thread::scope(|scope| {
        let drain = scope.spawn(move || -> io::Result<()> {
            let mut out = stdout;
            let mut err = stderr;
            loop {
                // Rebuild the poll set each iteration so removed (EOF)
                // streams disappear and borrows never cross the reads.
                let mut pfds: Vec<PollFd<'_>> = Vec::with_capacity(3);
                pfds.push(PollFd::new(&wake_read, PollFlags::IN));
                let out_slot = if out.is_some() {
                    Some(pfds.len())
                } else {
                    None
                };
                if let Some(stream) = out.as_ref() {
                    pfds.push(PollFd::new(stream, PollFlags::IN));
                }
                let err_slot = if err.is_some() {
                    Some(pfds.len())
                } else {
                    None
                };
                if let Some(stream) = err.as_ref() {
                    pfds.push(PollFd::new(stream, PollFlags::IN));
                }
                match rustix::event::poll(&mut pfds, None) {
                    Ok(_) => {}
                    Err(rustix::io::Errno::INTR) => continue,
                    Err(error) => return Err(io::Error::from(error)),
                }
                let wake_events = PollFlags::IN | PollFlags::HUP | PollFlags::ERR;
                let stream_events = PollFlags::IN | PollFlags::HUP | PollFlags::ERR;
                let mut wake_ready = false;
                let mut out_ready = false;
                let mut err_ready = false;
                for (index, pfd) in pfds.iter().enumerate() {
                    let revents = pfd.revents();
                    if revents.is_empty() {
                        continue;
                    }
                    if index == 0 && revents.intersects(wake_events) {
                        wake_ready = true;
                    }
                    if out_slot == Some(index) && revents.intersects(stream_events) {
                        out_ready = true;
                    }
                    if err_slot == Some(index) && revents.intersects(stream_events) {
                        err_ready = true;
                    }
                }
                // PollFd borrows the stream fds; drop the poll set before
                // taking `&mut` reads on the stream Options.
                drop(pfds);
                if wake_ready {
                    break;
                }
                if out_ready {
                    drain_nonblocking_stream(&mut out)?;
                }
                if err_ready {
                    drain_nonblocking_stream(&mut err)?;
                }
            }
            Ok(())
        });

        let wait_result = child.wait();
        // Signal the drain loop to stop; closing the last wake write end
        // makes its blocking poll return POLLHUP.
        drop(wake_write);
        match drain.join() {
            Ok(drain_result) => drain_result?,
            Err(panic) => std::panic::resume_unwind(panic),
        }
        wait_result
    })
}

/// Perform one bounded non-blocking read on a piped stream and discard the
/// bytes. `Ok(0)` is EOF: the slot is taken so future poll sets omit it.
///
/// A single `read` is issued per poll wakeup rather than draining to
/// `EAGAIN`; the latter could starve the wake fd and the sibling stream when a
/// child writes continuously, because the drain call would never return to the
/// poll loop.
#[cfg(unix)]
fn drain_nonblocking_stream<R: std::io::Read>(stream: &mut Option<R>) -> io::Result<()> {
    let Some(reader) = stream.as_mut() else {
        return Ok(());
    };
    let mut buffer = [0u8; 8192];
    // Exactly one read per poll wakeup. Draining to EAGAIN here could starve
    // the wake fd and the sibling stream under continuous child output: this
    // loop would never return to `poll`, so the parent wake signal would not
    // be serviced. One chunk per tick keeps every ready fd progressing.
    match reader.read(&mut buffer) {
        Ok(0) => {
            *stream = None;
            Ok(())
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(()),
        Err(error) => Err(error),
    }
}

/// Re-validate every [`PinnedMount`] in `pins`.
///
/// Extracted as a free function so host-side plan wrappers that carry their
/// own pinned list (the spawn-host engine-view `Plan`/`NativePlan`) can run
/// the identical identity and file-type verification without constructing an
/// [`ExecutionPlan`].
pub fn verify_pinned_mounts_list(pins: &[PinnedMount]) -> Result<(), SandboxError> {
    for pin in pins {
        let metadata =
            std::fs::symlink_metadata(&pin.src).map_err(|error| SandboxError::InvalidPath {
                path: pin.src.to_string_lossy().into_owned(),
                reason: format!("pinned mount source cannot be stat'd: {error}"),
            })?;
        crate::profile::validate_trusted_ancestor_chain(&pin.src, &metadata)?;
        #[cfg(unix)]
        {
            if metadata.dev() != pin.dev
                || metadata.ino() != pin.ino
                || metadata.uid() != pin.uid
                || metadata.mode() != pin.mode
            {
                return Err(SandboxError::BackendValidation(format!(
                    "pinned {} source `{}` identity changed since planning \
                     (planned dev={} ino={} uid={} mode={:04o}; now \
                     dev={} ino={} uid={} mode={:04o}); refusing to launch \
                     the swapped mount source",
                    match pin.kind {
                        PinnedMountKind::MaskFile => "mask file",
                        PinnedMountKind::UnixSocket => "Unix socket",
                    },
                    pin.src.display(),
                    pin.dev,
                    pin.ino,
                    pin.uid,
                    pin.mode & 0o7777,
                    metadata.dev(),
                    metadata.ino(),
                    metadata.uid(),
                    metadata.mode() & 0o7777,
                )));
            }
        }
        match pin.kind {
            PinnedMountKind::MaskFile => {
                // R5 P2-3: compare the full permission mask (setuid/setgid/
                // sticky bits included) so a `0o4444` mask is rejected rather
                // than truncated to `0o444`.
                if !metadata.file_type().is_file()
                    || metadata.len() != 0
                    || metadata.mode() & 0o7777 != 0o444
                {
                    return Err(SandboxError::InvalidPath {
                        path: pin.src.to_string_lossy().into_owned(),
                        reason: "pinned MaskFile source is no longer an empty 0o444 regular file"
                            .to_string(),
                    });
                }
            }
            PinnedMountKind::UnixSocket => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileTypeExt;
                    if !metadata.file_type().is_socket() {
                        return Err(SandboxError::InvalidPath {
                            path: pin.src.to_string_lossy().into_owned(),
                            reason: "pinned UnixSocket source is no longer a Unix domain socket"
                                .to_string(),
                        });
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = metadata;
                    return Err(SandboxError::UnsupportedOnHost(
                        "Unix socket pin verification is only supported on Unix hosts".to_string(),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Open a pinned MaskFile source with `O_RDONLY|O_NOFOLLOW|O_CLOEXEC` and
/// re-verify the open descriptor against the pinned identity and the empty
/// `0o444` contract (Codex R5 P1-1; R9 F6; R10 F1).
///
/// R10 F1: this descriptor is **verification-only**. [`ExecutionPlan::prepare_launch`]
/// calls it for every pin and drops the returned [`std::fs::File`] immediately;
/// the parent process retains no mask FD. The descriptor that reaches bwrap is
/// instead synthesized inside the child trampoline as a deterministic fd
/// opened to `/dev/null` (the pin contract makes the two content-equivalent).
#[cfg(unix)]
fn open_pinned_mask_fd(pin: &PinnedMount) -> Result<std::fs::File, SandboxError> {
    use rustix::fs::{Mode, OFlags};
    use std::os::unix::fs::MetadataExt;

    let owned = rustix::fs::open(
        &pin.src,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|error| SandboxError::InvalidPath {
        path: pin.src.to_string_lossy().into_owned(),
        reason: format!("pinned MaskFile source cannot be opened with O_NOFOLLOW: {error}"),
    })?;
    let file = std::fs::File::from(owned);
    let fd_meta = file.metadata().map_err(|error| {
        SandboxError::BackendValidation(format!(
            "fstat of pinned mask file `{}` failed: {error}",
            pin.src.display()
        ))
    })?;
    if fd_meta.dev() != pin.dev
        || fd_meta.ino() != pin.ino
        || fd_meta.uid() != pin.uid
        || fd_meta.mode() & 0o7777 != 0o444
        || fd_meta.len() != 0
    {
        return Err(SandboxError::BackendValidation(format!(
            "open mask file `{}` identity/contract mismatch after open \
             (planned dev={} ino={} uid={} mode={:04o}; fd dev={} ino={} uid={} \
             mode={:04o} len={}); refusing to launch",
            pin.src.display(),
            pin.dev,
            pin.ino,
            pin.uid,
            pin.mode & 0o7777,
            fd_meta.dev(),
            fd_meta.ino(),
            fd_meta.uid(),
            fd_meta.mode() & 0o7777,
            fd_meta.len(),
        )));
    }
    let lstat = std::fs::symlink_metadata(&pin.src).map_err(|error| SandboxError::InvalidPath {
        path: pin.src.to_string_lossy().into_owned(),
        reason: format!("pinned MaskFile source cannot be lstat'd after open: {error}"),
    })?;
    if lstat.file_type().is_symlink() || lstat.dev() != pin.dev || lstat.ino() != pin.ino {
        return Err(SandboxError::BackendValidation(format!(
            "pinned mask path `{}` became a symlink or changed inode while opening; \
             refusing to launch",
            pin.src.display()
        )));
    }
    Ok(file)
}

/// Arity-aware scan of the bwrap option prefix inside an [`ExecutionPlan`]
/// argv vector (Codex R7 P2-4).
///
/// The scan walks only the bwrap-owned portion of the vector:
/// * unscoped plans (`has_cgroup == false`) store the bwrap options directly
///   in `argv[0..]` (the bwrap program word lives in
///   [`ExecutionPlan::program`]);
/// * cgroup-wrapped plans (`has_cgroup == true`) are laid out as
///   `[systemd-run options…, "--", <bwrap program word>, <bwrap options…>,
///   "--", <workload…>]`, so the scan starts just after the first `--` and the
///   bwrap program word.
///
/// Arity awareness is essential: an option that consumes `--` as one of its
/// own value tokens (`--setenv SENTINEL --`, `--chdir --`) must not be mistaken
/// for the true workload separator. The arity table matches the vendored
/// bubblewrap `--help` grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BwrapArgvScan {
    /// `(absolute argv index of the option word, canonical option name)` for
    /// every recognized bwrap option before the true `--`.
    pub options: Vec<(usize, &'static str)>,
    /// Absolute index of the true bwrap `--` workload separator, if present.
    pub bwrap_dashdash: Option<usize>,
}

/// Canonical bwrap option grammar: `(canonical option name, number of VALUE
/// tokens consumed)`, verified against the vendored bubblewrap `--help`
/// (Codex R7 P2-4). The canonical name is `'static` so scan records never
/// borrow the argv vector.
const BWRAP_OPTION_ARITY_TABLE: &[(&str, usize)] = &[
    // Two value tokens: SRC DST (bind family), FD DEST (fd-bind family),
    // TARGET LINK (`--symlink`), OCTAL PATH (`--chmod`), FD DEST (`--file`),
    // and VAR VALUE (`--setenv VAR VALUE` — note `--setenv SENTINEL --`
    // consumes the embedded `--` as its VALUE).
    ("--ro-bind", 2),
    ("--ro-bind-try", 2),
    ("--bind", 2),
    ("--bind-try", 2),
    ("--dev-bind", 2),
    ("--dev-bind-try", 2),
    ("--ro-bind-data", 2),
    ("--bind-data", 2),
    ("--bind-fd", 2),
    ("--ro-bind-fd", 2),
    ("--symlink", 2),
    ("--chmod", 2),
    ("--file", 2),
    ("--setenv", 2),
    // `--overlay RWSRC WORKDIR DEST`.
    ("--overlay", 3),
    // One value token.
    ("--perms", 1),
    ("--tmpfs", 1),
    ("--dir", 1),
    ("--remount-ro", 1),
    ("--unsetenv", 1),
    ("--chdir", 1),
    ("--seccomp", 1),
    ("--add-seccomp-fd", 1),
    ("--info-fd", 1),
    ("--userns", 1),
    ("--userns2", 1),
    ("--pidns", 1),
    ("--uid", 1),
    ("--gid", 1),
    ("--hostname", 1),
    ("--size", 1),
    ("--mqueue", 1),
    ("--dev", 1),
    ("--proc", 1),
    ("--argv0", 1),
    ("--args", 1),
    ("--lock-file", 1),
    ("--sync-fd", 1),
    ("--overlay-src", 1),
    ("--tmp-overlay", 1),
    ("--ro-overlay", 1),
    ("--exec-label", 1),
    ("--file-label", 1),
    ("--block-fd", 1),
    ("--userns-block-fd", 1),
    ("--json-status-fd", 1),
    ("--cap-add", 1),
    ("--cap-drop", 1),
    // No value tokens.
    ("--unshare-user", 0),
    ("--unshare-user-try", 0),
    ("--unshare-pid", 0),
    ("--unshare-net", 0),
    ("--unshare-ipc", 0),
    ("--unshare-uts", 0),
    ("--unshare-cgroup", 0),
    ("--unshare-cgroup-try", 0),
    ("--unshare-all", 0),
    ("--share-net", 0),
    ("--die-with-parent", 0),
    ("--new-session", 0),
    ("--clearenv", 0),
    ("--as-pid-1", 0),
    ("--disable-userns", 0),
    ("--assert-userns-disabled", 0),
    ("--level-prefix", 0),
    ("--help", 0),
    ("--version", 0),
];

/// Look up a bwrap option word in [`BWRAP_OPTION_ARITY_TABLE`], returning the
/// canonical `'static` name and its value-token arity. Returns `None` for an
/// unrecognized (or non-UTF-8) option word; the scanner's unknown-option arm
/// and the `--flag=value` prefix validation both stop the scan on `None`.
fn bwrap_option_table_entry(option: &OsStr) -> Option<(&'static str, usize)> {
    let name = option.to_str()?;
    BWRAP_OPTION_ARITY_TABLE
        .iter()
        .find(|(candidate, _)| *candidate == name)
        .map(|(name, arity)| (*name, *arity))
}

/// Scan `argv` for bwrap options using the arity table (Codex R7 P2-4).
///
/// See [`BwrapArgvScan`] for the layout rules. The scan stops at the first
/// `--` that is NOT consumed as an option value; that index is recorded as
/// [`BwrapArgvScan::bwrap_dashdash`].
pub(crate) fn bwrap_option_positions(argv: &[OsString], has_cgroup: bool) -> BwrapArgvScan {
    let start = if has_cgroup {
        // First `--` is the systemd-run separator; skip it and the bwrap
        // program word that follows.
        match argv.iter().position(|w| w == OsStr::new("--")) {
            Some(dash) => dash.saturating_add(2),
            None => 0,
        }
    } else {
        0
    };
    let mut options = Vec::new();
    let mut bwrap_dashdash = None;
    let mut i = start;
    while i < argv.len() {
        let word = &argv[i];
        if word == OsStr::new("--") {
            bwrap_dashdash = Some(i);
            break;
        }
        // Codex R8 P2-3: the bwrap option stream ends at the first token that
        // is NOT an option word — the implicit workload command (e.g.
        // `/bin/echo`) or a bare environment assignment (e.g. `FOO=bar`).
        // bwrap accepts `bwrap [options] [--] COMMAND [ARGS...]` and the
        // planner's own argv always separates the workload with `--`, but a
        // synthetic/foreign argv (and the scanner's own unit fixtures) may
        // omit it; without this break the scan would walk workload arguments
        // and could mistake a trailing `--ro-bind <src> <dst>` meant for the
        // workload itself for a bwrap mount slot (mask rewrite / cargo
        // exception inference). This check precedes the `=` form so a bare
        // `FOO=bar` assignment stops the scan instead of being parsed as a
        // `--flag=value` candidate.
        if !word.as_encoded_bytes().starts_with(b"-") {
            break;
        }
        // `--flag=value` is self-contained (one token). Codex R9 F1: the
        // flag prefix before the FIRST `=` must be valid UTF-8 AND a
        // recognized option in the arity table before we accept and advance
        // past the token. An unknown prefix (`--unknown=value`) or a
        // non-UTF-8 prefix/word is handled exactly like the unknown
        // non-`=` option arm: stop the scan at THIS index. Advancing past
        // such a token used to let the scanner (and therefore
        // `rewrite_mask_slot_to_fd` / `effective_cargo_exception`) consume
        // the following real `--ro-bind <src> <dst>` window even though the
        // foreign `=word` had no known arity/grammar.
        if let Some(eq) = word
            .as_encoded_bytes()
            .iter()
            .position(|byte| *byte == b'=')
        {
            let prefix_bytes = &word.as_encoded_bytes()[..eq];
            let Ok(flag_prefix) = std::str::from_utf8(prefix_bytes) else {
                break;
            };
            let Some((static_name, arity)) = bwrap_option_table_entry(OsStr::new(flag_prefix))
            else {
                break;
            };
            // Codex R10 F2: an `=` form embeds exactly ONE value token. A
            // multi-operand option (`--ro-bind=/x` has arity 2,
            // `--overlay=x` arity 3) is never emitted with `=` by the
            // planner grammar; such a token is foreign/malformed and the scan
            // must stop at THIS index so the following separate words
            // (`/src`, `/dst`, …) are not consumed as its operands by the
            // mask/cargo consumers. Arity-0 flags with an `=value` are
            // likewise foreign and stop the scan.
            if arity != 1 {
                break;
            }
            options.push((i, static_name));
            i = i.saturating_add(1);
            continue;
        }
        match bwrap_option_table_entry(word) {
            Some((name, arity)) => {
                options.push((i, name));
                i = i.saturating_add(1 + arity);
            }
            None => {
                // Unknown option-like word (a dash-prefixed flag absent from
                // the arity table). Every flag emitted by this crate and the
                // spawn-host view is in the table; for synthetic/foreign argv
                // we stop the scan here rather than guessing its value arity
                // and possibly walking into later workload tokens (Codex R8
                // P2-3 conservative boundary). The non-option break above is
                // what stops at an implicit `/bin/echo` or `FOO=bar` command.
                break;
            }
        }
    }
    BwrapArgvScan {
        options,
        bwrap_dashdash,
    }
}

/// Rewrite one MaskFile path-bind argv triple into the descriptor-passing
/// five-token form (Codex R5 P1-1; R6 P1-1 rightmost fallback; R7 P2-4
/// arity-aware scan).
///
/// The exact `(src, dst)` pair is matched only at a recognized
/// `--ro-bind <src> <dst>` option position inside the bwrap prefix (the scan
/// skips the systemd wrapper and never walks the workload argv after the true
/// `--`). The RIGHTMOST match is chosen for legacy pins without a recorded
/// [`PinnedMount::argv_index`]: when a generic `RoBind { src: S, dst: D }`
/// precedes a `MaskFile { empty_file: S, dst: D }` (same pair), the MaskFile
/// triple is the later window and must be the one rewritten (Codex R6 P1-1).
#[cfg(unix)]
fn rewrite_mask_slot_to_fd(
    argv: &mut Vec<OsString>,
    src: &Path,
    dst: &Path,
    raw_fd: i32,
    has_cgroup: bool,
) -> Result<(), SandboxError> {
    let src_os: &OsStr = src.as_os_str();
    let dst_os: &OsStr = dst.as_os_str();
    let scan = bwrap_option_positions(argv, has_cgroup);
    let position = scan.options.iter().rev().find_map(|&(index, name)| {
        if name != "--ro-bind" {
            return None;
        }
        // Codex R10 F2: the recorded word at `index` must be the EXACT
        // separate `--ro-bind` token. An `=`-form prefix such as
        // `--ro-bind=/x` is a different token and must never be treated as a
        // separate slot even if a scanner record existed for it.
        if argv
            .get(index)
            .is_none_or(|word| word.as_os_str() != OsStr::new(name))
        {
            return None;
        }
        let src_word = index.checked_add(1).and_then(|i| argv.get(i))?;
        let dst_word = index.checked_add(2).and_then(|i| argv.get(i))?;
        let matches_pair = src_word.as_os_str() == src_os && dst_word.as_os_str() == dst_os;
        matches_pair.then_some(index)
    });
    let Some(index) = position else {
        return Err(SandboxError::BackendValidation(format!(
            "cannot locate the planned `--ro-bind` slot for mask `{}` -> `{}` in argv; \
             the descriptor-pinned launch requires the original path triple",
            src.display(),
            dst.display()
        )));
    };
    splice_mask_fd_tokens(argv, index, dst, raw_fd);
    Ok(())
}

/// Replace the three tokens at `index..index + 3` (strictly verified to be
/// the `--ro-bind <src> <dst>` triple of this pin) with the five
/// descriptor-passing tokens (Codex R6 P1-1).
///
/// Codex R11 F4: `index` must first be a recognized bwrap option position in
/// the arity-aware scan of the (possibly systemd-wrapped) argv — a
/// deserialized/hand-crafted index that points at a workload token AFTER the
/// true bwrap `--` (for example a decoy `--ro-bind <mask> <dst>` embedded in
/// the workload command) is rejected with [`SandboxError::BackendValidation`]
/// before any window alignment or splice.
#[cfg(unix)]
fn splice_mask_slot_at_index(
    argv: &mut Vec<OsString>,
    index: usize,
    src: &Path,
    dst: &Path,
    raw_fd: i32,
    has_cgroup: bool,
) -> Result<(), SandboxError> {
    let scan = bwrap_option_positions(argv, has_cgroup);
    if !scan
        .options
        .iter()
        .any(|(option_index, _)| *option_index == index)
    {
        return Err(SandboxError::BackendValidation(format!(
            "pinned mask recorded argv index {index} does not point to a recognized bwrap \
             option position before the workload separator"
        )));
    }
    // Codex R10 F8: a deserialized `argv_index` can be `usize::MAX`; the
    // checked window arithmetic must produce a typed validation error instead
    // of a wrapping slice range / debug-overflow panic.
    let Some(end) = index.checked_add(3) else {
        return Err(SandboxError::BackendValidation(format!(
            "pinned mask `{}` -> `{}` recorded argv index {index} overflows the argv window",
            src.display(),
            dst.display()
        )));
    };
    let aligned = argv.get(index..end).is_some_and(|window| {
        window[0] == OsStr::new("--ro-bind")
            && window[1].as_os_str() == src.as_os_str()
            && window[2].as_os_str() == dst.as_os_str()
    });
    if !aligned {
        return Err(SandboxError::BackendValidation(format!(
            "pinned mask `{}` -> `{}` recorded argv index {index} but the window there is \
             not the expected `--ro-bind <src> <dst>` triple; refusing to rewrite the wrong \
             mount slot",
            src.display(),
            dst.display()
        )));
    }
    splice_mask_fd_tokens(argv, index, dst, raw_fd);
    Ok(())
}

/// Splice the five `--perms 0444 --ro-bind-data <fd> <dst>` tokens over the
/// three-token window starting at `index`.
#[cfg(unix)]
fn splice_mask_fd_tokens(argv: &mut Vec<OsString>, index: usize, dst: &Path, raw_fd: i32) {
    argv.splice(
        index..index + 3,
        [
            OsString::from("--perms"),
            OsString::from("0444"),
            OsString::from("--ro-bind-data"),
            OsString::from(raw_fd.to_string()),
            dst.as_os_str().to_owned(),
        ],
    );
}

/// Rewrite the separate-word `--unit <name>` value in a cloned argv to a fresh
/// per-launch scope name (Codex R6 P2-3; R7 P2-3 prefix bound).
///
/// The compiled [`crate::limits::CgroupV2Plan::scope_name`] stays stable for
/// plan assertions; every [`ExecutionPlan::prepare_launch`] /
/// [`ExecutionPlan::build_command`] clone mints a new unit so two launches of
/// the SAME [`ExecutionPlan`] never request the same transient systemd scope.
/// The `--unit` word only ever appears in the systemd prefix as two separate
/// tokens (the `--slice=`/`--property=` options use `=` forms).
///
/// Codex R7 P2-3: the search is bounded to the tokens BEFORE the first `--`
/// (the systemd-run separator). A workload argument that itself spells
/// `--unit <value>` after the bwrap `--` (or after the systemd `--` + bwrap
/// program) is never reminted. Callers additionally invoke this only when
/// `cgroup` is `Some`.
fn remint_cgroup_unit(argv: &mut [OsString]) {
    let prefix_end = argv
        .iter()
        .position(|w| w == OsStr::new("--"))
        .unwrap_or(argv.len());
    let Some(position) = argv[..prefix_end]
        .windows(2)
        .position(|window| window[0] == OsStr::new("--unit"))
    else {
        return;
    };
    // Codex R10 F8: checked index arithmetic for the value word.
    let Some(value_index) = position.checked_add(1) else {
        return;
    };
    let Some(value) = argv.get_mut(value_index) else {
        return;
    };
    let compiled = value.to_string_lossy().into_owned();
    *value = OsString::from(crate::limits::remint_scope_unit(&compiled));
}

/// One MaskFile pin awaiting its argv slot rewrite.
#[cfg(unix)]
struct MaskSlot {
    /// Recorded index of the pin's `--ro-bind` token in the plan argv.
    argv_index: Option<usize>,
    /// Mask source path (must equal the triple's source word).
    src: PathBuf,
    /// Sandbox destination (must equal the triple's destination word).
    dst: PathBuf,
    /// Child fd number embedded in the rewritten argv. It is the per-pin
    /// deterministic ordinal fd [`MASK_TRAMPOLINE_FD_BASE`] + ordinal
    /// (3..3+K-1); the trusted interpreter trampoline synthesizes that exact
    /// `/dev/null` descriptor and bwrap consumes it for this window.
    raw_fd: i32,
}

/// Whether the open descriptor `fd` carries `FD_CLOEXEC` / `O_CLOEXEC` in
/// `/proc/self/fdinfo/<fd>` (`flags:` octal). Returns `true` only when the
/// flag is confirmed set; an unreadable/unparseable fdinfo is treated as
/// NOT cloexec so callers fail closed toward the fd-guard trampoline.
#[cfg(unix)]
fn fdinfo_has_cloexec(fd: i32) -> bool {
    const O_CLOEXEC_FLAG: u32 = 0o2_000_000;
    let Ok(info) = std::fs::read_to_string(format!("/proc/self/fdinfo/{fd}")) else {
        return false;
    };
    for line in info.lines() {
        if let Some(rest) = line.strip_prefix("flags:") {
            return u32::from_str_radix(rest.trim(), 8)
                .is_ok_and(|flags| flags & O_CLOEXEC_FLAG != 0);
        }
    }
    false
}

/// Whether the current process holds any open file descriptor above 2 besides
/// the directory descriptor used for this scan (Audit 86 P2-5). Audit 101
/// P1-9/P1-10: descriptors that already carry `O_CLOEXEC` (Rust std's
/// inherited CLOEXEC files/FIFOs) are closed automatically at exec and are
/// ignored, so they do not force the interpreter trampoline on minimal hosts.
/// Returns `true` fail-closed when `/proc/self/fd` cannot be inspected.
#[cfg(unix)]
fn inherited_fds_above_2() -> bool {
    use std::os::fd::AsRawFd;
    let Ok(dir_fd) = rustix::fs::open(
        c"/proc/self/fd",
        rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::DIRECTORY | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    ) else {
        return true;
    };
    let outer_raw = dir_fd.as_raw_fd();
    let Ok(dir) = rustix::fs::Dir::read_from(&dir_fd) else {
        return true;
    };
    let inner_raw = dir.fd().ok().map(|fd| fd.as_raw_fd());
    for entry in dir {
        let Ok(entry) = entry else {
            return true;
        };
        let Ok(name) = core::str::from_utf8(entry.file_name().to_bytes()) else {
            continue;
        };
        let Ok(fd) = name.parse::<i32>() else {
            continue;
        };
        if fd > 2 && fd != outer_raw && Some(fd) != inner_raw && !fdinfo_has_cloexec(fd) {
            return true;
        }
    }
    false
}

impl ExecutionPlan {
    /// Re-validate every [`PinnedMount`] and every [`AuditedDir`] recorded in
    /// this plan.
    ///
    /// For each pin this re-runs the full trusted ancestor-chain check,
    /// re-stats the source with `symlink_metadata`, confirms the expected
    /// file type and mask contract (empty `0o444` regular file for
    /// [`PinnedMountKind::MaskFile`]; Unix socket for
    /// [`PinnedMountKind::UnixSocket`]), and compares `(dev, ino, uid, mode)`
    /// against the identity captured at planning. Any inode replacement,
    /// permission change, symlink insertion, or untrusted ancestor fails
    /// closed with [`SandboxError`]. Each audited directory is re-statted and
    /// re-scanned for credentials and newly appeared sockets.
    pub fn verify_pinned_mounts(&self) -> Result<(), SandboxError> {
        verify_pinned_mounts_list(&self.pinned_mounts)?;
        for dir in &self.audited_dirs {
            let allow_cargo_exception = self.effective_cargo_exception(dir);
            crate::bwrap::verify_audited_dir(dir, allow_cargo_exception)?;
        }
        Ok(())
    }

    /// Resolve the `.cargo/bin` PATH-separator carve-out for one audited
    /// directory record (Codex R7 P2-6 backward-compatible Option).
    ///
    /// * Records written by R6+ carry an explicit `Some(flag)` captured at
    ///   plan time (`true` only for read-only `RoBind`/`RoBindTry` sources).
    /// * Pre-R6 JSON omits the field and deserializes as `None`. For those
    ///   records the flag is inferred from the plan argv with the same
    ///   arity-aware scanner used by mask-slot rewriting: the record's `src`
    ///   must be the source word of at least one `--ro-bind`/`--ro-bind-try`
    ///   option BEFORE the true bwrap `--`, and must NOT be the source of any
    ///   writable `--bind`/`--bind-try`/`--dev-bind`/`--dev-bind-try`. The
    ///   inference is fail-closed: any ambiguity yields `false`.
    pub fn effective_cargo_exception(&self, dir: &AuditedDir) -> bool {
        if let Some(flag) = dir.allow_cargo_exception {
            return flag;
        }
        let scan = bwrap_option_positions(&self.argv, self.cgroup.is_some());
        let src_os = dir.src.as_os_str();
        let mut read_only = false;
        let mut writable = false;
        for &(index, name) in &scan.options {
            // Codex R10 F2: only an exact separate option token at the
            // recorded index qualifies; an `=`-form prefix is a different
            // token and checked arithmetic guards deserialized indices.
            if self
                .argv
                .get(index)
                .is_none_or(|word| word.as_os_str() != OsStr::new(name))
            {
                continue;
            }
            let Some(source_index) = index.checked_add(1) else {
                continue;
            };
            let Some(source) = self.argv.get(source_index) else {
                continue;
            };
            if source.as_os_str() != src_os {
                continue;
            }
            match name {
                "--ro-bind" | "--ro-bind-try" => read_only = true,
                "--bind" | "--bind-try" | "--dev-bind" | "--dev-bind-try" => writable = true,
                _ => {}
            }
        }
        read_only && !writable
    }

    /// Verify the plan and build a [`PreparedLaunch`].
    ///
    /// In addition to [`ExecutionPlan::verify_pinned_mounts`], every
    /// [`PinnedMountKind::MaskFile`] source is opened once with
    /// `O_RDONLY|O_NOFOLLOW|O_CLOEXEC` via rustix and the open descriptor is
    /// fstat'd to confirm the pinned identity and the `0o444` empty-file
    /// contract; a final `symlink_metadata` confirms the path itself is still
    /// a non-symlink. The verification [`std::fs::File`] is dropped
    /// immediately — the parent process retains no mask descriptor (Codex R10
    /// F1).
    ///
    /// Each mask pin is verified (and its source opened once for the
    /// fstat/contract check, then dropped) but the parent retains no mask
    /// descriptor. Every matching argv slot is rewritten from the path-bind
    /// triple `--ro-bind <src> <dst>` to the descriptor-passing form
    /// `--perms 0444 --ro-bind-data <fd> <dst>`; pin ordinal `m` (emission
    /// order) gets the distinct deterministic fd `3 + m`, and the trusted
    /// Perl/Python trampoline (`PERL_TRAMPOLINE_SCRIPT` /
    /// `PYTHON_TRAMPOLINE_SCRIPT`) synthesizes every `3..3+K-1` descriptor
    /// to `/dev/null` before exec'ing the target. This is valid because every
    /// MaskFile contract is an empty `0o444` regular file, so every
    /// materialized mask is the same zero-byte mode-0444 file. Codex R11
    /// F4 additionally rejects recorded `argv_index` values that do not name
    /// a recognized bwrap option position before the workload separator.
    /// Indexed slots are spliced in descending index order; index-less
    /// legacy pins fall back to the arity-aware rightmost exact `(src, dst)`
    /// search.
    ///
    /// Codex R11 F3: when the mask-bearing target program is a bare word
    /// (no `/`), it is resolved through the validated plan `PATH` (exclusive
    /// when present, else `/bin:/usr/bin`); an unresolved word becomes an
    /// empty trampoline program argument so the trampoline exits `127`
    /// instead of probing the ambient `PATH`.
    ///
    /// Because the mask descriptors live only in the trampoline child and
    /// point at `/dev/null`, unlinking or replacing the host mask path after
    /// this call cannot change what the child sees, and unrelated concurrent
    /// spawns in the parent can never inherit a mask fd.
    ///
    /// The returned command uses a cleared environment plus the plan's
    /// cleaned env map (sensitive interpreter/loader keys are escaped for
    /// the trampoline and restored by its script).
    pub fn prepare_launch(&self) -> Result<PreparedLaunch, SandboxError> {
        self.verify_pinned_mounts()?;
        let mut argv = self.argv.clone();
        // Codex R6 P2-3 / R7 P2-3: mint a fresh per-launch systemd scope unit
        // only for cgroup-wrapped plans, and only inside the systemd prefix
        // (remint itself bounds to the first `--`). Unscoped bwrap plans have
        // no `--unit` and must leave workload argv untouched.
        if self.cgroup.is_some() {
            remint_cgroup_unit(&mut argv);
        }

        // Codex R11 F4: every recorded pin index must name a recognized
        // bwrap option position in the (possibly systemd-wrapped) argv, and
        // two pins must not share one coordinate. This runs before any splice
        // so a decoy option embedded in the workload after the true `--` (or
        // a deserialized garbage index) fails closed.
        #[cfg(unix)]
        Self::validate_pinned_mask_indices(&argv, &self.pinned_mounts, self.cgroup.is_some())?;

        // Collect MaskFile pins in emission order; the ordinal determines the
        // per-slot deterministic child fd, then splice every mask window.
        #[cfg(unix)]
        let pinned_mask_count =
            Self::splice_mask_slots(&mut argv, &self.pinned_mounts, self.cgroup.is_some())?;
        #[cfg(not(unix))]
        let pinned_mask_count = 0usize;

        // Codex R8 P1-2 / R9 F3 / R10 F3: a cgroup-scoped plan whose outer
        // program is not an ABSOLUTE path is rejected UNCONDITIONALLY, no
        // matter what the validated plan env says about PATH. R10 extends the
        // guard from bare words (`systemd-run`) to relative multi-component
        // spellings (`./systemd-run`, `bin/systemd-run`, `../systemd-run`):
        // under `env_clear()` a relative program resolves against the child
        // cwd / ambient PATH semantics rather than the plan-time exclusive
        // byte-split/defpath resolution, so it could select an unintended
        // binary or escape the systemd version-capability probe. The resolver
        // in `bwrap.rs` likewise returns `None` for missing relative words.
        if self.cgroup.is_some() && !self.program.is_absolute() {
            return Err(SandboxError::BackendValidation(format!(
                "scoped execution plan retains an unresolved bare launcher program `{}`; \
                 a cgroup-scoped plan requires an ABSOLUTE systemd-run path resolved through \
                 the plan PATH or the /bin:/usr/bin defpath at plan time (relative spellings \
                 such as `./systemd-run`, `bin/systemd-run`, or `../systemd-run` are rejected \
                 even when the plan env carries an explicit PATH)",
                self.program.display()
            )));
        }

        let (command, _trampoline_token) =
            Self::build_launch_command(&self.program, &self.env, &argv, pinned_mask_count)?;
        Ok(PreparedLaunch {
            command,
            program: self.program.clone(),
            target_args: argv,
            pinned_mask_count,
            stdin_configured: false,
        })
    }

    /// Codex R11 F4: validate that every recorded MaskFile `argv_index` names
    /// a recognized bwrap option position before the workload separator and
    /// that distinct pins record distinct indices. Runs before any splice so a
    /// decoy option after the true `--` or a garbage deserialized index fails
    /// closed.
    #[cfg(unix)]
    fn validate_pinned_mask_indices(
        argv: &[OsString],
        pinned_mounts: &[PinnedMount],
        has_cgroup: bool,
    ) -> Result<(), SandboxError> {
        let scan = bwrap_option_positions(argv, has_cgroup);
        let valid_positions: BTreeSet<usize> =
            scan.options.iter().map(|(index, _)| *index).collect();
        let mut seen_indices: BTreeSet<usize> = BTreeSet::new();
        for pin in pinned_mounts
            .iter()
            .filter(|pin| pin.kind == PinnedMountKind::MaskFile)
        {
            if let Some(index) = pin.argv_index {
                if !valid_positions.contains(&index) {
                    return Err(SandboxError::BackendValidation(format!(
                        "pinned mask recorded argv index {index} does not point to a \
                         recognized bwrap option position before the workload separator"
                    )));
                }
                if !seen_indices.insert(index) {
                    return Err(SandboxError::BackendValidation(format!(
                        "duplicate pinned mask argv index {index}; each mask pin must \
                         record a distinct bwrap option position"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Codex R11 F1/F4: build one [`MaskSlot`] per MaskFile pin in emission
    /// order (ordinal `m` -> child fd `3 + m`), verify each host mask path,
    /// then splice indexed slots in descending index order and fall back to
    /// the arity-aware rightmost `(src, dst)` search for legacy index-less
    /// pins. Returns the number of mask pins (the trampoline fd count).
    #[cfg(unix)]
    fn splice_mask_slots(
        argv: &mut Vec<OsString>,
        pinned_mounts: &[PinnedMount],
        has_cgroup: bool,
    ) -> Result<usize, SandboxError> {
        let mask_pins: Vec<&PinnedMount> = pinned_mounts
            .iter()
            .filter(|pin| pin.kind == PinnedMountKind::MaskFile)
            .collect();
        let mut mask_slots: Vec<MaskSlot> = Vec::with_capacity(mask_pins.len());
        for (ordinal, pin) in mask_pins.iter().enumerate() {
            // Verification only: the File (and its CLOEXEC fd) is dropped at
            // the end of this iteration. The child's mask descriptor is the
            // ordinal trampoline fd opened to /dev/null, not this descriptor.
            let verification = open_pinned_mask_fd(pin)?;
            drop(verification);
            mask_slots.push(MaskSlot {
                argv_index: pin.argv_index,
                src: pin.src.clone(),
                dst: pin.dst.clone(),
                raw_fd: mask_slot_raw_fd(ordinal)?,
            });
        }
        // Indexed slots and legacy index-less pins are partitioned first.
        let (indexed, legacy): (Vec<MaskSlot>, Vec<MaskSlot>) = mask_slots
            .into_iter()
            .partition(|slot| slot.argv_index.is_some());
        // Indexed slots are spliced in DESCENDING argv-index order so
        // replacing 3 tokens with 5 at a higher index never shifts the window
        // of a lower-index pin (Codex R6 P1-1).
        let mut indexed = indexed;
        indexed.sort_by_key(|slot| std::cmp::Reverse(slot.argv_index.unwrap_or(0)));
        for slot in indexed {
            let index = slot.argv_index.unwrap_or(0);
            splice_mask_slot_at_index(argv, index, &slot.src, &slot.dst, slot.raw_fd, has_cgroup)?;
        }
        // Pre-R6 serialized pins without an index fall back to the arity-aware
        // rightmost exact `(src, dst)` window search.
        for slot in legacy {
            rewrite_mask_slot_to_fd(argv, &slot.src, &slot.dst, slot.raw_fd, has_cgroup)?;
        }
        Ok(mask_pins.len())
    }

    /// Generate a per-launch 128-bit random hex token used to authenticate
    /// trampoline failure sentinels. Reads `/dev/urandom` (safe std IO; no unsafe)
    /// with a time/pid/counter splitmix fallback if the device is unavailable.
    #[cfg(unix)]
    fn generate_trampoline_token() -> String {
        use std::fmt::Write as _;
        use std::io::Read;
        let mut bytes = [0u8; 16];
        let filled = std::fs::File::open("/dev/urandom")
            .and_then(|mut file| file.read_exact(&mut bytes))
            .is_ok();
        if !filled {
            use std::sync::atomic::{AtomicU64, Ordering};
            use std::time::{SystemTime, UNIX_EPOCH};
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duration| {
                    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
                });
            let count = COUNTER.fetch_add(1, Ordering::Relaxed);
            let mut state = nanos ^ (u64::from(std::process::id()) << 32) ^ count;
            for chunk in bytes.chunks_mut(8) {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                for (slot, byte) in chunk.iter_mut().enumerate() {
                    *byte = u8::try_from(z >> (slot * 8)).unwrap_or(0);
                }
            }
        }
        let mut out = String::with_capacity(32);
        for byte in bytes {
            let _ = write!(out, "{byte:02x}");
        }
        out
    }

    /// Build the spawn command for a prepared launch: on Unix always the
    /// trusted-interpreter trampoline (synthesizing per-mask FDs and closing
    /// inherited non-stdio FDs > 2 before exec); on non-Unix the native
    /// program with a cleared environment and the plan env map.
    fn build_launch_command(
        program: &Path,
        env: &BTreeMap<String, OsString>,
        argv: &[OsString],
        pinned_mask_count: usize,
    ) -> Result<(std::process::Command, Option<String>), SandboxError> {
        #[cfg(unix)]
        {
            // Codex R11 F1 + Audit 86 P2-5: distinct per-fd trusted-interpreter
            // trampoline. It is used even with zero mask pins so every launch
            // closes inherited non-stdio FDs > 2 before exec'ing the target
            // (bwrap / direct child).
            // Codex R11 F3: resolve the target through the validated plan
            // PATH so the trampoline execs an absolute word. A bare word that
            // cannot be resolved becomes an EMPTY program argument; the
            // prescribed script then exits 127 (prepare_launch itself still
            // returns Ok so inspection/tests can observe the mapping).
            let trampoline_prog = if program.as_os_str().as_encoded_bytes().contains(&b'/') {
                program.to_path_buf()
            } else {
                crate::bwrap::resolve_program_in_env_path(program, env).unwrap_or_default()
            };
            if pinned_mask_count == 0 && !inherited_fds_above_2() {
                // No inherited non-stdio descriptors to close: spawn the
                // target directly with zero trampoline overhead.
                let mut native = std::process::Command::new(program);
                native.args(argv);
                native.env_clear();
                native.envs(env);
                return Ok((native, None));
            }
            let (trampoline_program, trampoline_kind) = resolve_mask_trampoline()?;
            let esc_prefix = mask_trampoline_esc_prefix(env);
            let trampoline_env = mask_trampoline_env(env, &esc_prefix);
            let k = pinned_mask_count.to_string();
            let mut trampoline = std::process::Command::new(&trampoline_program);
            match trampoline_kind {
                TrampolineKind::Perl => {
                    let script = if pinned_mask_count == 0 {
                        PERL_FD_GUARD_SCRIPT
                    } else {
                        PERL_TRAMPOLINE_SCRIPT
                    };
                    trampoline.arg("-e").arg(script);
                }
                TrampolineKind::Python => {
                    trampoline
                        .arg("-I")
                        .arg("-S")
                        .arg("-c")
                        .arg(PYTHON_TRAMPOLINE_SCRIPT);
                }
            }
            trampoline.arg(&esc_prefix).arg(&k);
            match trampoline_kind {
                TrampolineKind::Perl => {
                    // Perl framing: <esc_prefix> <k> <prog> <argv...>.
                    trampoline.arg(&trampoline_prog).args(argv);
                }
                TrampolineKind::Python => {
                    // Codex R12 P1-2: pass the exact plan key names (zero
                    // values) so the script can filter the interpreter's own
                    // injected environment (e.g. Python's LC_CTYPE coercion)
                    // out of the execve environment. BTreeMap keys are sorted
                    // and the script reads count then exactly that many names.
                    trampoline.arg(env.len().to_string());
                    for key in env.keys() {
                        trampoline.arg(key);
                    }
                    trampoline.arg(&trampoline_prog).args(argv);
                }
            }
            let trampoline_token = Self::generate_trampoline_token();
            // The authenticating token is appended as the FINAL argv word
            // so existing framing indices stay stable; the trampoline script
            // pops it off before exec and never forwards it to the target.
            trampoline.arg(&trampoline_token);
            trampoline.env_clear();
            trampoline.envs(trampoline_env);
            Ok((trampoline, Some(trampoline_token)))
        }
        #[cfg(not(unix))]
        {
            let mut native = std::process::Command::new(program);
            native.args(argv);
            native.env_clear();
            native.envs(env);
            Ok((native, None))
        }
    }

    /// Build the [`std::process::Command`] that executes this plan with the
    /// ORIGINAL path-bind argv (no mask-slot splicing and no trampoline).
    ///
    /// Runs [`ExecutionPlan::verify_pinned_mounts`] first so a swapped or
    /// tampered pinned source aborts before any process is spawned; the
    /// command then uses the native [`OsString`] argv with a cleared
    /// environment and the plan's cleaned env map.
    ///
    /// Callers that need MaskFile slots rewritten to child-side descriptor
    /// windows (the R10 F1 model: no mask descriptor held by the parent)
    /// should use [`ExecutionPlan::prepare_launch`] instead.
    pub fn build_command(&self) -> Result<std::process::Command, SandboxError> {
        self.verify_pinned_mounts()?;
        // Codex R6 P2-3 / R7 P2-3: each command build mints a fresh `--unit`
        // value only for cgroup-wrapped plans and only in the systemd prefix;
        // unscoped plans and workload `--unit` words are left untouched.
        let mut argv = self.argv.clone();
        if self.cgroup.is_some() {
            remint_cgroup_unit(&mut argv);
        }
        // Codex R8 P1-2 / R9 F3 / R10 F3: same unconditional
        // non-absolute-scoped-launcher fail-closed guard as `prepare_launch`,
        // applied before `Command::new` so the no-FD command builder cannot
        // spawn a bare or relative launcher under ambient PATH/cwd semantics
        // for ANY plan PATH state (absent, empty, colon-only, missing, or a
        // real directory).
        if self.cgroup.is_some() && !self.program.is_absolute() {
            return Err(SandboxError::BackendValidation(format!(
                "scoped execution plan retains an unresolved bare launcher program `{}`; \
                 a cgroup-scoped plan requires an ABSOLUTE systemd-run path resolved through \
                 the plan PATH or the /bin:/usr/bin defpath at plan time (relative spellings \
                 such as `./systemd-run`, `bin/systemd-run`, or `../systemd-run` are rejected \
                 even when the plan env carries an explicit PATH)",
                self.program.display()
            )));
        }
        let mut command = std::process::Command::new(&self.program);
        command.args(&argv);
        command.env_clear();
        command.envs(&self.env);
        Ok(command)
    }
}

/// Build a `Command` that runs `program` with `argv` and `env`, routed
/// through the trusted Perl/Python fd-guard trampoline so inherited non-stdio
/// FDs > 2 are closed before exec (Audit 86 P2-5). Used by direct-executor
/// paths outside `PreparedLaunch` (e.g. spawn-gate's `sandbox: none` stage
/// runner and host capability probes).
///
/// # Errors
///
/// Returns [`SandboxError::UnsupportedOnHost`] when no trusted absolute
/// Perl/Python interpreter is available.
pub fn build_fd_guarded_command(
    program: &Path,
    argv: &[OsString],
    env: &BTreeMap<String, OsString>,
) -> Result<FdGuardedCommand, SandboxError> {
    let (command, trampoline_token) = ExecutionPlan::build_launch_command(program, env, argv, 0)?;
    Ok(FdGuardedCommand {
        command,
        trampoline_token,
    })
}

/// A built command plus, when the trusted fd-guard trampoline was actually
/// selected, the per-launch random token authenticating its failure sentinels
/// (Audit 116 P1-7/P2-3/P2-4).
pub struct FdGuardedCommand {
    command: std::process::Command,
    trampoline_token: Option<String>,
}

impl FdGuardedCommand {
    /// Consume the wrapper and return the underlying [`std::process::Command`].
    pub fn into_command(self) -> std::process::Command {
        self.command
    }

    /// The per-launch sentinel authentication token, or `None` when the
    /// command was built natively without the trampoline wrapper.
    pub fn trampoline_token(&self) -> Option<&str> {
        self.trampoline_token.as_deref()
    }
}

/// Pluggable isolation backend compiler.
pub trait SandboxBackend {
    /// Human-readable backend identifier (`"bwrap"`, `"firecracker"`, `"apple-vz"`).
    fn name(&self) -> &'static str;

    /// Validate `profile` and compile a deterministic [`ExecutionPlan`].
    fn plan(&self, profile: &SandboxProfile) -> Result<ExecutionPlan, SandboxError>;
}

/// Shared lossless test mechanics for the inline `r7_backend_tests` and
/// `r8_backend_tests` suites. The moved helpers keep their exact bodies and
/// doc comments; the new constructors/assertions only consolidate blocks that
/// were duplicated verbatim across the two suites or across process tests.
/// Every test name, assertion message and scenario comment remains in the
/// test modules unchanged.
#[cfg(all(test, unix))]
mod n_slim_support {
    use super::*;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static R7_BACKEND_NEXT: AtomicU64 = AtomicU64::new(1);

    /// Private 0700 scratch tree under the platform temp root (Codex R10 F6:
    /// the old hardcoded `/dev/shm` is Linux-only and absent on macOS; the
    /// temp root is canonicalized first so a `TMPDIR` symlink spelling cannot
    /// diverge from the path the pin validator canonicalizes). The short
    /// `n252-r7b-` prefix also keeps deep fixture paths under the
    /// `ENAMETOOLONG` limit.
    pub fn r7_scratch(label: &str) -> PathBuf {
        let ordinal = R7_BACKEND_NEXT.fetch_add(1, Ordering::Relaxed);
        let temp_root =
            std::fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
        let dir = temp_root.join(format!("n252-r7b-{label}-{}-{ordinal}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create r7 backend scratch");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
            .expect("chmod scratch 0700");
        dir
    }

    pub fn os_words(words: &[&str]) -> Vec<OsString> {
        words.iter().map(|word| OsString::from(*word)).collect()
    }

    pub fn arg_strings(command: &std::process::Command) -> Vec<String> {
        command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect()
    }

    /// Kill guard for an orphaned background holder: sends SIGKILL on drop so
    /// the F2 wake-poll test never leaks a `sleep 30` process. The crate's
    /// `forbid` lint denies raw process-pointer APIs, so the guard shells out
    /// to the absolute `/bin/kill` instead of constructing a rustix `Pid`.
    pub struct KillGuard(pub i32);

    impl Drop for KillGuard {
        fn drop(&mut self) {
            let _ = std::process::Command::new("/bin/kill")
                .args(["-KILL", &self.0.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    /// Stringify an argv slice (e.g. [`PreparedLaunch::target_args`]).
    pub fn os_strings(args: &[OsString]) -> Vec<String> {
        args.iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect()
    }

    pub fn minimal_plan(argv: Vec<OsString>, cgroup: Option<CgroupV2Plan>) -> ExecutionPlan {
        ExecutionPlan {
            program: PathBuf::from("/usr/bin/bwrap"),
            argv,
            env: BTreeMap::new(),
            workdir: None,
            cgroup,
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: Vec::new(),
        }
    }

    pub fn cgroup_plan(scope_name: &str) -> CgroupV2Plan {
        CgroupV2Plan {
            scope_name: scope_name.to_string(),
            properties: Vec::new(),
            delegated: false,
            slice: None,
        }
    }

    /// Create a real empty `0444` mask file and return `(path, identity)`.
    pub fn r7_mask_file(scratch: &Path, label: &str) -> (PathBuf, (u64, u64, u32, u32)) {
        let mask = scratch.join(format!("{label}-empty-mask"));
        std::fs::write(&mask, b"").expect("create empty mask file");
        std::fs::set_permissions(&mask, std::fs::Permissions::from_mode(0o444))
            .expect("chmod mask 0444");
        let meta = std::fs::symlink_metadata(&mask).expect("lstat mask");
        assert!(meta.is_file() && meta.len() == 0);
        assert_eq!(meta.mode() & 0o7777, 0o444);
        (mask, (meta.dev(), meta.ino(), meta.uid(), meta.mode()))
    }

    pub fn mask_pin(
        src: PathBuf,
        dst: PathBuf,
        identity: (u64, u64, u32, u32),
        argv_index: Option<usize>,
    ) -> PinnedMount {
        let (dev, ino, uid, mode) = identity;
        PinnedMount {
            kind: PinnedMountKind::MaskFile,
            src,
            dst,
            dev,
            ino,
            uid,
            mode,
            argv_index,
        }
    }

    /// Build a `.cargo/bin` tree with a nonempty `cargo` shim and return the
    /// `(cargo_bin_path, dev, ino)` identity of the bin directory.
    pub fn r7_cargo_bin_fixture(label: &str) -> (PathBuf, u64, u64) {
        let scratch = r7_scratch(label);
        let cargo_bin = scratch.join(".cargo").join("bin");
        std::fs::create_dir_all(&cargo_bin).expect("create .cargo/bin");
        std::fs::write(
            cargo_bin.join("cargo"),
            b"#!/bin/sh\nexec /data00/spawn-toolchain/bin/cargo \"$@\"\n",
        )
        .expect("write cargo shim");
        let meta = std::fs::symlink_metadata(&cargo_bin).expect("lstat cargo bin");
        (cargo_bin, meta.dev(), meta.ino())
    }

    pub fn plan_json(argv_json: &str, dir_json: &str) -> String {
        format!(
            r#"{{
  "program": "/usr/bin/bwrap",
  "argv": {argv_json},
  "env": {{}},
  "workdir": null,
  "cgroup": null,
  "notes": [],
  "pinned_mounts": [],
  "audited_dirs": [{dir_json}]
}}"#
        )
    }

    /// Encode an argv vector in the native `Vec<OsString>` serde wire format.
    ///
    /// serde 1.0.229 encodes a Unix [`OsString`] as the newtype-variant enum
    /// `{"Unix":[<raw bytes…>]}` (unlike [`PathBuf`], which deserializes from
    /// a plain JSON string). The legacy compatibility under test here is the
    /// missing `kind`/`allow_cargo_exception` fields of `AuditedDir`; the argv
    /// words use the exact encoding this crate's own `Serialize` derive emits.
    pub fn os_argv_json(words: &[&str]) -> String {
        let elements: Vec<String> = words
            .iter()
            .map(|word| serde_json::to_string(&OsString::from(*word)).expect("encode OsString"))
            .collect();
        format!("[{}]", elements.join(","))
    }

    pub fn dir_json_legacy(cargo_bin: &Path, dev: u64, ino: u64) -> String {
        format!(
            r#"{{
  "src": "{src}",
  "dst": "/opt/r7-cargo/bin",
  "dev": {dev},
  "ino": {ino},
  "is_gate": true,
  "known_sockets": [],
  "shield_roots": [],
  "approved_root": null,
  "check_sockets": true
}}"#,
            src = cargo_bin.display(),
            dev = dev,
            ino = ino
        )
    }

    /// Build the canonical legacy-directory `AuditedDir` fixture shared by the
    /// R8 guard/scanner tests and the R9/R10 cargo-inference tests.
    pub fn legacy_directory(src: &str, dst: &str, is_gate: bool) -> AuditedDir {
        AuditedDir {
            src: PathBuf::from(src),
            dst: PathBuf::from(dst),
            kind: AuditedSourceKind::LegacyDirectory,
            dev: 0,
            ino: 0,
            is_gate,
            known_sockets: Vec::new(),
            shield_roots: Vec::new(),
            approved_root: None,
            check_sockets: true,
            allow_cargo_exception: None,
        }
    }

    /// Collect the scanner's recorded `(absolute index, canonical option)`
    /// pairs from a [`BwrapArgvScan`].
    pub fn recorded_options(scan: &BwrapArgvScan) -> Vec<(usize, &'static str)> {
        scan.options
            .iter()
            .map(|(index, name)| (*index, *name))
            .collect()
    }

    /// Read a shell-written `$!` pidfile and parse the recorded integer pid.
    pub fn read_pidfile_pid(pidfile: &Path, what: &str) -> i32 {
        let pid_text = std::fs::read_to_string(pidfile)
            .unwrap_or_else(|err| panic!("{what} pidfile written by shell: {err}"));
        pid_text
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{what} pid is an integer: {pid_text:?}"))
    }

    /// Send SIGTERM to a pid through the absolute `/bin/kill` binary (the
    /// crate's `unsafe_code = "forbid"` lint denies raw process APIs).
    pub fn send_kill_term(pid: i32) -> std::process::ExitStatus {
        std::process::Command::new("/bin/kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .expect("send TERM to orphan holder")
    }

    /// Assert the R11 fd probe emitted one `R11_F1_FD_<n>_OK` marker for each
    /// deterministic mask fd `3..=14` plus the twelve-fd proof marker.
    pub fn assert_twelve_fd_markers(stdout: &str) {
        for fd in 3..=14 {
            assert!(
                stdout.contains(&format!("R11_F1_FD_{fd}_OK")),
                "fd {fd} not proven:\n{stdout}"
            );
        }
        assert!(stdout.contains("R11_F1_12_FD_PROOF_OK"), "{stdout}");
    }

    /// Standard `/bin/sh -c <workload>` plan with an empty environment and no
    /// mounts or cgroup, used by the wake-poll/drain process tests.
    pub fn sh_c_plan(workload: &str) -> ExecutionPlan {
        ExecutionPlan {
            program: PathBuf::from("/bin/sh"),
            argv: os_words(&["-c", workload]),
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: Vec::new(),
        }
    }

    /// Pipe both child streams so `PreparedLaunch::status` exercises the
    /// concurrent stdout/stderr drain path.
    pub fn pipe_captured(prepared: &mut PreparedLaunch) {
        prepared.stdout(Stdio::piped());
        prepared.stderr(Stdio::piped());
    }
}

#[cfg(all(test, unix))]
mod r7_backend_tests {
    //! Codex R7 P2-3/P2-4/P2-6 unit coverage: scope-remint gating and prefix
    //! bound, the arity-aware bwrap argv scanner and index-less mask rewrite,
    //! and the backward-compatible `Option<bool>` cargo-exception inference
    //! for pre-R5/R6 serialized plans.

    use super::*;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::Ordering;

    use super::n_slim_support::{
        KillGuard, arg_strings, assert_twelve_fd_markers, cgroup_plan, dir_json_legacy,
        legacy_directory, mask_pin, minimal_plan, os_argv_json, os_strings, os_words,
        pipe_captured, plan_json, r7_cargo_bin_fixture, r7_mask_file, r7_scratch, read_pidfile_pid,
        recorded_options, send_kill_term, sh_c_plan,
    };

    // ---- F3 (P2-1): scope remint gating + prefix bound --------------------

    #[test]
    fn r7_p2_3_unscoped_plan_leaves_every_unit_word_untouched() {
        // An unscoped bwrap plan has no systemd prefix: even argv words that
        // spell `--unit` (before OR after the workload separator) must survive
        // both command builders byte-for-byte.
        let argv = os_words(&[
            "--unit",
            "example",
            "--die-with-parent",
            "--",
            "workload",
            "--unit",
            "workload-example",
        ]);
        let plan = minimal_plan(argv.clone(), None);

        let built = plan.build_command().expect("build_command");
        assert_eq!(built.get_program(), OsStr::new("/usr/bin/bwrap"));
        let built_args: Vec<&OsStr> = built.get_args().collect();
        let expected: Vec<&OsStr> = argv.iter().map(OsString::as_os_str).collect();
        assert_eq!(built_args, expected);

        // Audit 86 P2-5: prepare_launch wraps the target argv in the trusted
        // fd-guard trampoline; the reminted/spliced native argv lives in
        // target_args and remains byte-for-byte unchanged.
        let prepared = plan.prepare_launch().expect("prepare_launch");
        let prepared_target: Vec<&OsStr> = prepared
            .target_args()
            .iter()
            .map(OsString::as_os_str)
            .collect();
        assert_eq!(prepared_target, expected);
        let command_args: Vec<&OsStr> = prepared.command().get_args().collect();
        let token = command_args.last().expect("token word");
        assert_eq!(token.to_string_lossy().len(), 32);
        assert!(
            command_args[..command_args.len() - 1].ends_with(&expected),
            "trampoline command must carry the native target argv suffix before the token: {command_args:?}"
        );
    }

    #[test]
    #[allow(clippy::similar_names)] // `argv` (input words) vs `args` (launched words) are intentionally parallel
    fn r7_p2_3_scoped_plan_remints_only_systemd_prefix_unit() {
        // Layout: [systemd `--unit example` …, first `--`, bwrap program word,
        // bwrap options, true bwrap `--`, workload … `--unit workload-example`].
        let argv = os_words(&[
            "--unit",
            "example",
            "--property=Delegate=yes",
            "--",
            "/usr/bin/bwrap",
            "--die-with-parent",
            "--",
            "workload",
            "--unit",
            "workload-example",
        ]);
        let plan = minimal_plan(argv.clone(), Some(cgroup_plan("example")));

        let built = plan.build_command().expect("build_command");
        let args = arg_strings(&built);
        assert_eq!(args[0], "--unit");
        let minted = &args[1];
        let prefix = format!("example-l{}-", std::process::id());
        assert!(
            minted.starts_with(&prefix),
            "systemd unit must be reminted as `{prefix}<seq>`, got `{minted}`"
        );
        assert!(
            minted[prefix.len()..].parse::<u64>().is_ok(),
            "remint suffix must be a numeric sequence, got `{minted}`"
        );
        assert_ne!(minted, "example");
        // The systemd separator and the embedded bwrap program word are intact.
        assert_eq!(args[3], "--");
        assert_eq!(args[4], "/usr/bin/bwrap");
        // The workload decoy `--unit workload-example` after the true bwrap
        // `--` is preserved verbatim and was not reminted.
        assert_eq!(args[7], "workload");
        assert_eq!(args[8], "--unit");
        assert_eq!(args[9], "workload-example");
        assert_eq!(
            args.iter()
                .filter(|word| word.as_str() == "workload-example")
                .count(),
            1
        );

        // Every build mints a fresh sequence (R6 P2-3 behavior preserved).
        let built_again = plan.build_command().expect("second build_command");
        let args_again = arg_strings(&built_again);
        assert_ne!(
            args_again[1], args[1],
            "two builds must mint distinct units"
        );
        assert_eq!(args_again[9], "workload-example");

        // prepare_launch applies the same gated, prefix-bounded remint; the
        // native target argv coordinates live in target_args behind the
        // trusted fd-guard trampoline prefix.
        let prepared = plan.prepare_launch().expect("prepare_launch");
        let prepared_args = os_strings(prepared.target_args());
        assert!(prepared_args[1].starts_with(&prefix));
        assert_ne!(prepared_args[1], args[1]);
        assert_eq!(prepared_args[9], "workload-example");

        // The original compiled argv is never mutated by the builders.
        assert_eq!(argv[1], OsString::from("example"));
        assert_eq!(argv[9], OsString::from("workload-example"));
    }

    #[test]
    fn r7_p2_3_remint_helper_bounds_search_before_first_dashdash() {
        // Direct helper coverage: a `--unit` AFTER the first `--` is out of
        // bounds even if a prefix `--unit` is absent.
        let mut argv = os_words(&["--", "/usr/bin/bwrap", "--", "workload", "--unit", "late"]);
        super::remint_cgroup_unit(&mut argv);
        assert_eq!(argv[5], OsString::from("late"));

        // A prefix unit is reminted in place with the shared mint format.
        let mut argv = os_words(&["--unit", "scope", "--", "/usr/bin/bwrap"]);
        super::remint_cgroup_unit(&mut argv);
        let minted = argv[1].to_string_lossy().into_owned();
        assert!(minted.starts_with(&format!("scope-l{}-", std::process::id())));
        assert_eq!(argv[2], OsString::from("--"));
    }

    // ---- F6 (P2-4): arity-aware scanner + legacy rewrite -------------------

    #[test]
    fn r7_p2_4_scanner_respects_option_arity_in_unscoped_layout() {
        // Index map:
        //  0 --die-with-parent
        //  1 --setenv 2 FOO 3 BAR
        //  4 --setenv 5 SENTINEL 6 `--` (consumed as the VAR VALUE)
        //  7 --ro-bind 8 /src/real 9 /dst/real
        // 10 --ro-bind-try 11 /src/try 12 /dst/try
        // 13 --overlay 14 /rw 15 /work 16 /dest
        // 17 --perms 18 0444
        // 19 --hostname=r7-host (self-contained = form)
        // 20 --  (true workload separator)
        // 21 workload
        // 22 --ro-bind 23 /src/real 24 /dst/real (workload decoy)
        let argv = os_words(&[
            "--die-with-parent",
            "--setenv",
            "FOO",
            "BAR",
            "--setenv",
            "SENTINEL",
            "--",
            "--ro-bind",
            "/src/real",
            "/dst/real",
            "--ro-bind-try",
            "/src/try",
            "/dst/try",
            "--overlay",
            "/rw",
            "/work",
            "/dest",
            "--perms",
            "0444",
            "--hostname=r7-host",
            "--",
            "workload",
            "--ro-bind",
            "/src/real",
            "/dst/real",
        ]);
        let scan = super::bwrap_option_positions(&argv, false);
        let recorded = recorded_options(&scan);
        assert!(recorded.contains(&(0, "--die-with-parent")));
        assert!(recorded.contains(&(1, "--setenv")));
        assert!(recorded.contains(&(4, "--setenv")));
        assert!(recorded.contains(&(7, "--ro-bind")));
        assert!(recorded.contains(&(10, "--ro-bind-try")));
        assert!(recorded.contains(&(13, "--overlay")));
        assert!(recorded.contains(&(17, "--perms")));
        assert!(recorded.contains(&(19, "--hostname")));
        assert_eq!(scan.bwrap_dashdash, Some(20));
        // The embedded `--` at index 6 is a `--setenv` VALUE, not a separator
        // and not an option position.
        assert!(!recorded.iter().any(|(index, _)| *index == 6));
        // Everything at/after the true separator is workload argv.
        assert!(recorded.iter().all(|(index, _)| *index < 20));
    }

    #[test]
    fn r7_p2_4_scanner_starts_after_systemd_separator_in_scoped_layout() {
        //  0 --unit 1 r7-scope-old 2 -- (systemd separator)
        //  3 /usr/bin/bwrap (bwrap program word)
        //  4 --die-with-parent
        //  5 --setenv 6 SENTINEL 7 `--` (embedded value)
        //  8 --ro-bind 9 /src/real 10 /dst/real
        // 11 -- (true bwrap separator)
        // 12 workload 13 --unit 14 workload-example
        let argv = os_words(&[
            "--unit",
            "r7-scope-old",
            "--",
            "/usr/bin/bwrap",
            "--die-with-parent",
            "--setenv",
            "SENTINEL",
            "--",
            "--ro-bind",
            "/src/real",
            "/dst/real",
            "--",
            "workload",
            "--unit",
            "workload-example",
        ]);
        let scan = super::bwrap_option_positions(&argv, true);
        let recorded = recorded_options(&scan);
        assert_eq!(
            recorded,
            vec![(4, "--die-with-parent"), (5, "--setenv"), (8, "--ro-bind"),]
        );
        assert_eq!(scan.bwrap_dashdash, Some(11));
    }

    #[test]
    #[allow(clippy::similar_names)] // `argv` (input words) vs `args` (rewritten launched words)
    fn r7_p2_4_indexless_mask_rewrite_splices_only_real_slot() {
        let scratch = r7_scratch("f6-unscoped");
        let (mask, identity) = r7_mask_file(&scratch, "mask");
        let dst = PathBuf::from("/r7-p2-4/unscoped-masked.sock");
        let decoy_src = scratch.join("decoy-source");
        let decoy_dst = PathBuf::from("/r7-p2-4/decoy-destination");

        // Original indices:
        // 0 --die-with-parent
        // 1 --setenv 2 SENTINEL 3 `--` (embedded setenv value)
        // 4 --ro-bind 5 <mask> 6 <dst>            <- the legacy pin slot
        // 7 --ro-bind 8 <decoy_src> 9 <decoy_dst>  <- unrelated triple
        // 10 --  11 workload
        // 12 --ro-bind 13 <mask> 14 <dst>          <- workload decoy triple
        let argv = os_words(&[
            "--die-with-parent",
            "--setenv",
            "SENTINEL",
            "--",
            "--ro-bind",
            &mask.to_string_lossy(),
            &dst.to_string_lossy(),
            "--ro-bind",
            &decoy_src.to_string_lossy(),
            &decoy_dst.to_string_lossy(),
            "--",
            "workload",
            "--ro-bind",
            &mask.to_string_lossy(),
            &dst.to_string_lossy(),
        ]);
        let plan = ExecutionPlan {
            program: PathBuf::from("/usr/bin/bwrap"),
            argv,
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: vec![mask_pin(mask.clone(), dst.clone(), identity, None)],
            audited_dirs: Vec::new(),
        };

        let prepared = plan
            .prepare_launch()
            .expect("prepare rewrites index-less slot");
        // R10 F1: the single pin gets the deterministic child fd 3 and the
        // parent holds no mask File. Coordinates index `target_args` (the
        // reminted+spliced native argv), not the trampoline command prefix.
        assert_eq!(prepared.pinned_mask_count(), 1);
        assert_eq!(prepared.program(), Path::new("/usr/bin/bwrap"));
        let args = os_strings(prepared.target_args());

        // The real triple at 4..7 was replaced by the five fd-pin tokens.
        assert_eq!(args[4], "--perms");
        assert_eq!(args[5], "0444");
        assert_eq!(args[6], "--ro-bind-data");
        assert_eq!(args[7], "3");
        assert_eq!(args[8], dst.to_string_lossy());
        // The `--setenv SENTINEL --` trap survives with its embedded `--` value.
        assert_eq!(args[1], "--setenv");
        assert_eq!(args[2], "SENTINEL");
        assert_eq!(args[3], "--");
        // The unrelated decoy bind triple is untouched.
        assert_eq!(args[9], "--ro-bind");
        assert_eq!(args[10], decoy_src.to_string_lossy());
        assert_eq!(args[11], decoy_dst.to_string_lossy());
        // The true separator and the workload decoy triple are untouched.
        assert_eq!(args[12], "--");
        assert_eq!(args[13], "workload");
        assert_eq!(args[14], "--ro-bind");
        assert_eq!(args[15], mask.to_string_lossy());
        assert_eq!(args[16], dst.to_string_lossy());
        // Exactly one slot was spliced; the two surviving `--ro-bind` words
        // are the unrelated decoy and the workload decoy.
        assert_eq!(
            args.iter()
                .filter(|a| a.as_str() == "--ro-bind-data")
                .count(),
            1
        );
        assert_eq!(args.iter().filter(|a| a.as_str() == "--ro-bind").count(), 2);

        drop(prepared);
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    #[allow(clippy::similar_names)] // `argv` (input words) vs `args` (rewritten launched words)
    fn r7_p2_4_scoped_indexless_mask_rewrite_skips_systemd_prefix() {
        let scratch = r7_scratch("f6-scoped");
        let (mask, identity) = r7_mask_file(&scratch, "mask");
        let dst = PathBuf::from("/r7-p2-4/scoped-masked.sock");

        //  0 --unit 1 r7-scope-old 2 -- (systemd) 3 /usr/bin/bwrap
        //  4 --die-with-parent
        //  5 --setenv 6 SENTINEL 7 `--` (embedded value)
        //  8 --ro-bind 9 <mask> 10 <dst>
        // 11 -- (bwrap) 12 workload 13 --unit 14 workload-example
        let argv = os_words(&[
            "--unit",
            "r7-scope-old",
            "--",
            "/usr/bin/bwrap",
            "--die-with-parent",
            "--setenv",
            "SENTINEL",
            "--",
            "--ro-bind",
            &mask.to_string_lossy(),
            &dst.to_string_lossy(),
            "--",
            "workload",
            "--unit",
            "workload-example",
        ]);
        let plan = ExecutionPlan {
            program: PathBuf::from("/usr/bin/systemd-run"),
            argv,
            env: BTreeMap::new(),
            workdir: None,
            cgroup: Some(cgroup_plan("r7-scope-old")),
            notes: Vec::new(),
            pinned_mounts: vec![mask_pin(mask.clone(), dst.clone(), identity, None)],
            audited_dirs: Vec::new(),
        };

        let prepared = plan.prepare_launch().expect("scoped prepare rewrites slot");
        assert_eq!(prepared.pinned_mask_count(), 1);
        assert_eq!(prepared.program(), Path::new("/usr/bin/systemd-run"));
        let args = os_strings(prepared.target_args());

        // The systemd prefix unit was reminted in place (same token count).
        assert_eq!(args[0], "--unit");
        assert!(args[1].starts_with(&format!("r7-scope-old-l{}-", std::process::id())));
        assert_ne!(args[1], "r7-scope-old");
        assert_eq!(args[2], "--");
        assert_eq!(args[3], "/usr/bin/bwrap");
        // The setenv arity trap is intact.
        assert_eq!(args[5], "--setenv");
        assert_eq!(args[6], "SENTINEL");
        assert_eq!(args[7], "--");
        // The bwrap triple at 8..11 was spliced to fd form at 8..13; the
        // deterministic child fd for the single pin is 3.
        assert_eq!(args[8], "--perms");
        assert_eq!(args[9], "0444");
        assert_eq!(args[10], "--ro-bind-data");
        assert_eq!(args[11], "3");
        assert_eq!(args[12], dst.to_string_lossy());
        // Shifted tail: true bwrap `--`, workload, decoy unit preserved.
        assert_eq!(args[13], "--");
        assert_eq!(args[14], "workload");
        assert_eq!(args[15], "--unit");
        assert_eq!(args[16], "workload-example");
        assert_eq!(
            args.iter()
                .filter(|a| a.as_str() == "--ro-bind-data")
                .count(),
            1
        );

        drop(prepared);
        let _ = std::fs::remove_dir_all(&scratch);
    }

    // ---- F8 (P2-6): Option<bool> cargo exception backward compat ----------

    #[test]
    fn r7_p2_6_pre_r5_json_with_ro_bind_infers_cargo_exception_and_verifies() {
        // Pre-R5 record: no `kind` (-> LegacyDirectory) and no
        // `allow_cargo_exception` (-> None). The argv carries a read-only
        // `--ro-bind` of the same `.cargo/bin` source, so inference grants the
        // cargo/bin carve-out and launch verification passes.
        let (cargo_bin, dev, ino) = r7_cargo_bin_fixture("f8-prer5");
        let src = cargo_bin.to_string_lossy().into_owned();
        let argv_json = os_argv_json(&[
            "--ro-bind",
            &src,
            "/opt/r7-cargo/bin",
            "--",
            "cargo",
            "build",
        ]);
        let json = plan_json(&argv_json, &dir_json_legacy(&cargo_bin, dev, ino));
        let plan: ExecutionPlan =
            serde_json::from_str(&json).expect("pre-R5 plan JSON must deserialize");
        let dir = &plan.audited_dirs[0];
        assert_eq!(dir.allow_cargo_exception, None);
        assert_eq!(dir.kind, AuditedSourceKind::LegacyDirectory);
        assert!(
            plan.effective_cargo_exception(dir),
            "ro-bind of .cargo/bin must infer the cargo exception"
        );
        plan.verify_pinned_mounts()
            .expect("unchanged nonempty .cargo/bin verifies under inferred exception");
        let _ = std::fs::remove_dir_all(
            cargo_bin
                .parent()
                .and_then(Path::parent)
                .unwrap_or(&cargo_bin),
        );
    }

    #[test]
    fn r7_p2_6_r5_json_explicit_directory_kind_without_flag_infers() {
        // R5 record: explicit `kind: directory` with identity, but the R6
        // `allow_cargo_exception` field is still absent (None). Same argv
        // inference must apply.
        let (cargo_bin, dev, ino) = r7_cargo_bin_fixture("f8-r5");
        let src = cargo_bin.to_string_lossy().into_owned();
        let argv_json = os_argv_json(&[
            "--ro-bind-try",
            &src,
            "/opt/r7-cargo/bin",
            "--",
            "cargo",
            "--version",
        ]);
        let dir_json = format!(
            r#"{{
  "src": "{src}",
  "dst": "/opt/r7-cargo/bin",
  "kind": {{"directory": {{"dev": {dev}, "ino": {ino}}}}},
  "dev": {dev},
  "ino": {ino},
  "is_gate": true,
  "known_sockets": [],
  "shield_roots": [],
  "approved_root": null,
  "check_sockets": true
}}"#,
            src = cargo_bin.display(),
            dev = dev,
            ino = ino
        );
        let json = plan_json(&argv_json, &dir_json);
        let plan: ExecutionPlan =
            serde_json::from_str(&json).expect("R5 plan JSON must deserialize");
        let dir = &plan.audited_dirs[0];
        assert_eq!(dir.allow_cargo_exception, None);
        assert!(plan.effective_cargo_exception(dir));
        plan.verify_pinned_mounts()
            .expect("R5 directory record with ro-bind-try cargo source verifies");
        let _ = std::fs::remove_dir_all(
            cargo_bin
                .parent()
                .and_then(Path::parent)
                .unwrap_or(&cargo_bin),
        );
    }

    #[test]
    fn r7_p2_6_pre_r6_json_with_writable_bind_infers_no_exception_and_fails() {
        // Pre-R6 record whose argv binds the same `.cargo/bin` with a writable
        // `--bind`: inference must be fail-closed (read_only && !writable is
        // false), so the credential rescan rejects the `.cargo` tree.
        let (cargo_bin, dev, ino) = r7_cargo_bin_fixture("f8-prer6-writable");
        let src = cargo_bin.to_string_lossy().into_owned();
        let argv_json =
            os_argv_json(&["--bind", &src, "/opt/r7-cargo/bin", "--", "cargo", "build"]);
        let json = plan_json(&argv_json, &dir_json_legacy(&cargo_bin, dev, ino));
        let plan: ExecutionPlan =
            serde_json::from_str(&json).expect("pre-R6 writable-bind JSON must deserialize");
        let dir = &plan.audited_dirs[0];
        assert_eq!(dir.allow_cargo_exception, None);
        assert!(
            !plan.effective_cargo_exception(dir),
            "a writable --bind of .cargo/bin must NOT infer the cargo exception"
        );
        let error = plan
            .verify_pinned_mounts()
            .expect_err("writable .cargo/bin bind must fail closed");
        let message = error.to_string();
        assert!(
            message.contains("credential"),
            "expected credential-scan rejection, got: {message}"
        );
        assert!(
            message.contains(".cargo") || message.contains("cargo"),
            "expected the cargo tree to be named, got: {message}"
        );
        let _ = std::fs::remove_dir_all(
            cargo_bin
                .parent()
                .and_then(Path::parent)
                .unwrap_or(&cargo_bin),
        );
    }

    #[test]
    fn r7_p2_6_explicit_some_false_overrides_argv_inference() {
        // An R6+ record carrying explicit `Some(false)` stays strict even when
        // the argv happens to use `--ro-bind` (the recorded flag wins).
        let (cargo_bin, dev, ino) = r7_cargo_bin_fixture("f8-explicit-false");
        let src = cargo_bin.to_string_lossy().into_owned();
        let argv_json = os_argv_json(&["--ro-bind", &src, "/opt/r7-cargo/bin", "--", "cargo"]);
        let dir_json = format!(
            r#"{{
  "src": "{src}",
  "dst": "/opt/r7-cargo/bin",
  "dev": {dev},
  "ino": {ino},
  "is_gate": true,
  "known_sockets": [],
  "shield_roots": [],
  "approved_root": null,
  "check_sockets": true,
  "allow_cargo_exception": false
}}"#,
            src = cargo_bin.display(),
            dev = dev,
            ino = ino
        );
        let json = plan_json(&argv_json, &dir_json);
        let plan: ExecutionPlan = serde_json::from_str(&json).unwrap();
        assert_eq!(plan.audited_dirs[0].allow_cargo_exception, Some(false));
        assert!(!plan.effective_cargo_exception(&plan.audited_dirs[0]));
        assert!(plan.verify_pinned_mounts().is_err());
        let _ = std::fs::remove_dir_all(
            cargo_bin
                .parent()
                .and_then(Path::parent)
                .unwrap_or(&cargo_bin),
        );
    }

    // ---- Codex R9 F1: `--flag=value` prefix validation in the scanner -----

    #[test]
    fn r9_f1_unknown_equals_prefix_stops_scan_and_blocks_slot_consumption() {
        // Exact R9 F1 fixture: an unknown self-contained `--unknown=value` at
        // index 0 must stop the arity scan at index 0. The following real
        // `--ro-bind /src /dst` window at indices 1..3 must NOT be recorded, so
        // neither mask-slot rewriting nor cargo-exception inference can
        // consume it (the pre-R9 `=` arm advanced past every `=` token
        // blindly and then walked index 1 as a recognized option).
        let argv = os_words(&["--unknown=value", "--ro-bind", "/src", "/dst"]);
        let scan = bwrap_option_positions(&argv, false);
        assert!(
            scan.options.is_empty(),
            "unknown `--flag=value` prefix must record no options: {:?}",
            scan.options
        );
        assert_eq!(scan.bwrap_dashdash, None);

        let mut rewrite_argv = argv.clone();
        let rewrite = rewrite_mask_slot_to_fd(
            &mut rewrite_argv,
            Path::new("/src"),
            Path::new("/dst"),
            7,
            false,
        );
        let error = rewrite.expect_err("rewrite must not locate the index-1 --ro-bind window");
        assert!(
            matches!(error, SandboxError::BackendValidation(_)),
            "expected BackendValidation for the missing slot, got {error:?}"
        );

        let dir = legacy_directory("/src", "/opt/r9-f1/cargo-bin", true);
        let plan = ExecutionPlan {
            program: PathBuf::from("/usr/bin/bwrap"),
            argv,
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: vec![dir],
        };
        assert!(
            !plan.effective_cargo_exception(&plan.audited_dirs[0]),
            "cargo inference must not consume the --ro-bind at index 1 after the unknown =word"
        );
    }

    #[test]
    fn r9_f1_non_utf8_equals_word_stops_scan_at_index_zero() {
        use std::os::unix::ffi::OsStringExt;

        // Invalid UTF-8 inside the flag PREFIX: the UTF-8 gate rejects the arm
        // and the scan stops at index 0.
        let bad_prefix = OsString::from_vec(b"--f\xffoo=bar".to_vec());
        let argv = vec![
            bad_prefix,
            OsString::from("--ro-bind"),
            OsString::from("/src"),
            OsString::from("/dst"),
        ];
        let scan = bwrap_option_positions(&argv, false);
        assert!(
            scan.options.is_empty(),
            "non-UTF-8 prefix must stop the scan at index 0: {:?}",
            scan.options
        );
        assert_eq!(scan.bwrap_dashdash, None);

        // Invalid byte in the `=value` portion with an unknown ASCII prefix:
        // the prefix is valid UTF-8 but absent from the arity table, so the
        // table lookup fails and the scan stops at index 0 as well.
        let bad_value = OsString::from_vec(b"--unknown=\xffvalue".to_vec());
        let argv = vec![bad_value, OsString::from("--die-with-parent")];
        let scan = bwrap_option_positions(&argv, false);
        assert!(
            scan.options.is_empty(),
            "unknown prefix with raw value bytes must stop at index 0: {:?}",
            scan.options
        );

        // Positive boundary: a RECOGNIZED prefix is accepted even when the
        // embedded value carries raw non-UTF-8 bytes (the whole token is
        // passed through verbatim to bwrap; only the prefix grammar is
        // scanned). The scan then continues to the following option.
        let known_raw_value = OsString::from_vec(b"--hostname=\xffhost".to_vec());
        let argv = vec![known_raw_value, OsString::from("--die-with-parent")];
        let scan = bwrap_option_positions(&argv, false);
        assert_eq!(
            scan.options,
            vec![(0usize, "--hostname"), (1usize, "--die-with-parent")]
        );
    }

    #[test]
    fn r9_f1_known_equals_prefix_records_token_and_continues() {
        // Positive control for the validated `=` arm: a recognized
        // `--flag=value` token is recorded under its canonical name as a
        // single self-contained token and the scan advances to the next word.
        let argv = os_words(&[
            "--hostname=r9-host",
            "--ro-bind",
            "/r9-f1/ok-src",
            "/r9-f1/ok-dst",
        ]);
        let scan = bwrap_option_positions(&argv, false);
        assert_eq!(
            scan.options,
            vec![(0usize, "--hostname"), (1usize, "--ro-bind")]
        );
        assert_eq!(scan.bwrap_dashdash, None);
    }

    // ---- Codex R11: per-distinct-fd trusted-interpreter trampoline (F1),
    // ---- environment-key escape, bare-program resolution (F3), wake-poll
    // ---- status with an orphaned pipe holder (F2), and indexed-pin guard (F4)

    /// Build a Command with the exact production trampoline argument shape
    /// for the selected interpreter kind: Perl gets `-e <script>` then
    /// `<esc_prefix> <k> <prog>`; Python gets `-I -S -c <script>` then
    /// `<esc_prefix> <k> <allowed_count> <key...> <prog>` (Codex R12 P1-2).
    /// The caller appends the target argv after `prog`.
    const R11_TEST_TOKEN: &str = "0123456789abcdef0123456789abcdef";

    #[allow(clippy::too_many_arguments)]
    fn r11_trampoline_command(
        interpreter: &Path,
        kind: TrampolineKind,
        script: &str,
        esc_prefix: &str,
        k: usize,
        prog: &Path,
        env: &BTreeMap<String, OsString>,
        target_args: &[&str],
    ) -> std::process::Command {
        let mut cmd = std::process::Command::new(interpreter);
        match kind {
            TrampolineKind::Perl => {
                cmd.arg("-e").arg(script);
            }
            TrampolineKind::Python => {
                cmd.arg("-I").arg("-S").arg("-c").arg(script);
            }
        }
        cmd.arg(esc_prefix).arg(k.to_string());
        match kind {
            TrampolineKind::Perl => {
                cmd.arg(prog);
            }
            TrampolineKind::Python => {
                cmd.arg(env.len().to_string());
                for key in env.keys() {
                    cmd.arg(key);
                }
                cmd.arg(prog);
            }
        }
        cmd.args(target_args);
        cmd.arg(R11_TEST_TOKEN);
        cmd.env_clear().envs(mask_trampoline_env(env, esc_prefix));
        cmd
    }

    /// Python probe run as the trampoline TARGET: fstat/read/close every
    /// deterministic mask fd `3..14` and emit one marker per fd plus a
    /// final proof marker.
    fn r11_fd_probe_script() -> &'static str {
        r#"import os, stat, sys
failures = []
for fd in range(3, 15):
    try:
        st = os.fstat(fd)
        if not stat.S_ISCHR(st.st_mode):
            raise AssertionError("fd %d is not a character device" % fd)
        if os.read(fd, 1) != b"":
            raise AssertionError("fd %d read did not return EOF" % fd)
        os.close(fd)
        print("R11_F1_FD_%d_OK" % fd)
    except BaseException as exc:
        failures.append((fd, repr(exc)))
        print("R11_F1_FD_%d_FAIL %r" % (fd, exc))
if failures:
    sys.exit(1)
print("R11_F1_12_FD_PROOF_OK tokens=3..14")
"#
    }

    #[test]
    fn r11_f1_resolver_picks_trusted_absolute_interpreter() {
        let (program, kind) = resolve_mask_trampoline().expect("a trusted interpreter exists");
        assert!(
            program.is_absolute(),
            "trampoline interpreter must be absolute"
        );
        let meta = std::fs::metadata(&program).expect("interpreter metadata");
        assert!(meta.is_file());
        assert!(meta.mode() & 0o111 != 0, "interpreter must be executable");
        if kind == TrampolineKind::Perl {
            assert!(
                program == Path::new("/usr/bin/perl") || program == Path::new("/bin/perl"),
                "unexpected Perl candidate: {}",
                program.display()
            );
        } else {
            assert!(
                program == Path::new("/usr/bin/python3") || program == Path::new("/bin/python3"),
                "unexpected Python candidate: {}",
                program.display()
            );
        }
    }

    #[test]
    fn r11_f1_scripts_carry_per_fd_contract_markers() {
        // Perl contract markers (the prescribed production script).
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("use POSIX ();"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("use Fcntl qw(O_RDONLY F_SETFD S_ISCHR);"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("my $esc_prefix = shift @ARGV;"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("my $k = shift @ARGV;"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("my $prog = shift @ARGV;"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("for my $fd (3 .. 3 + $k - 1) {"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("POSIX::open(\"/dev/null\", O_RDONLY)"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("S_ISCHR($st[2])"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("POSIX::dup2($o, $fd)"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("fcntl($fh, F_SETFD, 0)"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("index($_, $esc_prefix) == 0"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("length($prog)"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("SPAWN_TRAMPOLINE_EXEC_ERR=2\\n"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("exec { $prog } $prog, @ARGV;"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("POSIX::_exit(126)"));
        // Audit 101 P1-9: no hardcoded 1024 fallback cap; try /dev/fd then
        // sysconf(_SC_OPEN_MAX).
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("/proc/self/fd"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("/dev/fd"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("POSIX::sysconf(POSIX::_SC_OPEN_MAX())"));
        assert!(!PERL_TRAMPOLINE_SCRIPT.contains("3 .. 1024"));
        assert!(PERL_FD_GUARD_SCRIPT.contains("/dev/fd"));
        assert!(PERL_FD_GUARD_SCRIPT.contains("POSIX::sysconf(POSIX::_SC_OPEN_MAX())"));
        assert!(PERL_FD_GUARD_SCRIPT.contains("SPAWN_TRAMPOLINE_EXEC_ERR=2\\n"));
        assert!(!PERL_FD_GUARD_SCRIPT.contains("3 .. 1024"));
        // The obsolete R10 shared-fd dash script shape must not remain.
        assert!(!PERL_TRAMPOLINE_SCRIPT.contains("exec 3</dev/null"));

        // Python 3.7-compatible mirror markers (Codex R12 P1-2 allowlist).
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("import os"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("import stat"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("esc_prefix = sys.argv[1]"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("k = int(sys.argv[2])"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("allowed_count = int(sys.argv[3])"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("allowed_keys = set()"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains(
            "allowed_keys.add(sys.argv[arg_index].encode(\"utf-8\", \"surrogateescape\"))"
        ));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("prog = sys.argv[arg_index]"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("args = sys.argv[arg_index:]"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("for fd in range(3, 3 + k):"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("os.open(\"/dev/null\", os.O_RDONLY)"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("stat.S_ISCHR(st.st_mode)"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("os.dup2(o, fd)"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("os.set_inheritable(fd, True)"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("os.environb"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("key.startswith(prefix_b)"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains(
            "clean_env = {key: value for key, value in os.environb.items() if key in allowed_keys}"
        ));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("os.execve(prog, [prog] + args, clean_env)"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("os._exit(127)"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("/dev/fd"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("resource.getrlimit(resource.RLIMIT_NOFILE)"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("SPAWN_TRAMPOLINE_EXEC_ERR=2\\n"));
        assert!(!PYTHON_TRAMPOLINE_SCRIPT.contains("range(3, 1024)"));
        // The old unfiltered `dict(os.environb)` exec must be gone.
        assert!(!PYTHON_TRAMPOLINE_SCRIPT.contains("dict(os.environb)"));
    }

    #[test]
    fn r11_f1_esc_prefix_pigeonhole_and_sensitive_renaming() {
        // Empty env → the n=0 candidate is free.
        let empty = BTreeMap::new();
        assert_eq!(
            mask_trampoline_esc_prefix(&empty),
            "__SPAWN_SANDBOX_ENV_ESC_0_"
        );
        assert!(mask_trampoline_env(&empty, "__SPAWN_SANDBOX_ENV_ESC_0_").is_empty());

        // A key colliding with the n=0 prefix forces the n=1 candidate.
        let mut colliding = BTreeMap::new();
        colliding.insert(
            "__SPAWN_SANDBOX_ENV_ESC_0_X".to_string(),
            OsString::from("collision"),
        );
        assert_eq!(
            mask_trampoline_esc_prefix(&colliding),
            "__SPAWN_SANDBOX_ENV_ESC_1_"
        );

        // Every sensitive prefix/exact key is renamed; ordinary keys pass.
        let sensitive = [
            "PERL5OPT",
            "PERL5LIB",
            "PYTHONPATH",
            "PYTHONSTARTUP",
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "DYLD_INSERT_LIBRARIES",
            "MALLOC_CHECK_",
            "GLIBC_TUNABLES",
            "GCONV_PATH",
            "LOCPATH",
            "HOSTALIASES",
            "RES_OPTIONS",
        ];
        let mut env = BTreeMap::new();
        for key in sensitive {
            env.insert(key.to_string(), OsString::from("v"));
        }
        env.insert("FOO".to_string(), OsString::from("bar"));
        env.insert("PATH".to_string(), OsString::from("/usr/bin"));
        let prefix = mask_trampoline_esc_prefix(&env);
        let mapped = mask_trampoline_env(&env, &prefix);
        let keys: Vec<String> = mapped
            .iter()
            .map(|(key, _)| key.to_string_lossy().into_owned())
            .collect();
        for key in sensitive {
            assert!(
                keys.contains(&format!("{prefix}{key}")),
                "sensitive key {key} must be escaped: {keys:?}"
            );
            assert!(
                !keys.contains(&key.to_string()),
                "raw sensitive key {key} leaked"
            );
        }
        assert!(keys.contains(&"FOO".to_string()));
        assert!(keys.contains(&"PATH".to_string()));
        assert!(env.keys().all(|key| !key.starts_with(&prefix)));
    }

    #[test]
    fn r11_f1_perl_trampoline_restores_exact_env_and_blocks_hijack() {
        let (perl, kind) = resolve_mask_trampoline().expect("a trusted interpreter exists");
        if kind != TrampolineKind::Perl {
            eprintln!("R11_F1_PERL_ENV_SKIP: resolver selected Python only");
            return;
        }
        let mut env = BTreeMap::new();
        env.insert("OLDPWD".to_string(), OsString::from("/old/pwd"));
        env.insert("PWD".to_string(), OsString::from("/custom"));
        env.insert("SHLVL".to_string(), OsString::from("9"));
        env.insert("_".to_string(), OsString::from("/custom"));
        env.insert("PERL5OPT".to_string(), OsString::from("-e die(\"HIJACK\")"));
        let prefix = mask_trampoline_esc_prefix(&env);

        // Positive control: the raw sensitive key is consumed by the Perl
        // startup switch parser (PERL5OPT is not inert); passing it under the
        // escaped name is what keeps the trampoline interpreter clean.
        let raw = std::process::Command::new(&perl)
            .arg("-e")
            .arg("print \"CONTROL_OK\\n\"")
            .env_clear()
            .env("PERL5OPT", "-e die(\"HIJACK\")")
            .output()
            .expect("perl positive control");
        assert!(
            !raw.status.success(),
            "raw PERL5OPT must perturb Perl startup"
        );
        assert!(
            String::from_utf8_lossy(&raw.stderr).contains("PERL5OPT"),
            "positive control should name PERL5OPT: {}",
            String::from_utf8_lossy(&raw.stderr)
        );

        // Production-shaped invocation: Perl trampoline, k=1, target
        // /usr/bin/env with no extra target argv.
        let mut cmd = r11_trampoline_command(
            &perl,
            TrampolineKind::Perl,
            PERL_TRAMPOLINE_SCRIPT,
            &prefix,
            1,
            Path::new("/usr/bin/env"),
            &env,
            &[],
        );
        let out = cmd.output().expect("Perl trampoline env run");
        assert!(
            out.status.success(),
            "trampoline must succeed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        for line in [
            "OLDPWD=/old/pwd",
            "PWD=/custom",
            "SHLVL=9",
            "_=/custom",
            "PERL5OPT=-e die(\"HIJACK\")",
        ] {
            assert!(
                stdout.lines().any(|actual| actual == line),
                "missing exact env line `{line}` in:\n{stdout}"
            );
        }
        // env_clear + rename/restore yields exactly the five plan keys.
        assert_eq!(
            stdout.lines().count(),
            5,
            "restored environment must be exactly the plan env:\n{stdout}"
        );
        assert!(
            !stdout.contains("__SPAWN_SANDBOX_ENV_ESC"),
            "escaped key leaked to target:\n{stdout}"
        );
        assert!(
            !stderr.contains("HIJACK"),
            "PERL5OPT hijack executed inside the trampoline:\n{stderr}"
        );
        assert!(stderr.is_empty(), "unexpected trampoline stderr:\n{stderr}");
        println!("R11_F1_PERL_ENV_EXACT_OK lines=5");
    }

    #[test]
    fn r11_f1_perl_trampoline_empty_env_yields_empty_target_env() {
        let (perl, kind) = resolve_mask_trampoline().expect("a trusted interpreter exists");
        if kind != TrampolineKind::Perl {
            eprintln!("R11_F1_PERL_EMPTY_SKIP: resolver selected Python only");
            return;
        }
        let env = BTreeMap::new();
        let prefix = mask_trampoline_esc_prefix(&env);
        let mut cmd = r11_trampoline_command(
            &perl,
            TrampolineKind::Perl,
            PERL_TRAMPOLINE_SCRIPT,
            &prefix,
            1,
            Path::new("/usr/bin/env"),
            &env,
            &[],
        );
        let out = cmd.output().expect("empty-env Perl trampoline");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.stdout.is_empty(),
            "empty plan env must reach the target as an empty environment: {:?}",
            out.stdout
        );
        assert!(
            out.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn r11_f1_python_mirror_restores_sensitive_env() {
        let Some(python) = ["/usr/bin/python3", "/bin/python3"]
            .into_iter()
            .map(PathBuf::from)
            .find(|path| {
                std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.mode() & 0o111 != 0)
            })
        else {
            eprintln!("R11_F1_PYTHON_ENV_SKIP: no executable python3 candidate");
            return;
        };
        let mut env = BTreeMap::new();
        env.insert("R11_PY_MARKER".to_string(), OsString::from("yes"));
        env.insert(
            "PYTHONPATH".to_string(),
            OsString::from("/opt/r11-pythonpath"),
        );
        env.insert("MALLOC_CHECK_".to_string(), OsString::from("0"));
        let prefix = mask_trampoline_esc_prefix(&env);
        let mut cmd = r11_trampoline_command(
            &python,
            TrampolineKind::Python,
            PYTHON_TRAMPOLINE_SCRIPT,
            &prefix,
            1,
            Path::new("/usr/bin/env"),
            &env,
            &[],
        );
        let out = cmd.output().expect("Python mirror env run");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout_text = String::from_utf8_lossy(&out.stdout);
        // Codex R12 P1-2: the target environment must be EXACTLY the plan env
        // set — restored sensitive keys with their original values and NO
        // interpreter-injected key (Python 3.7 adds LC_CTYPE via locale
        // coercion even under `-I -S`). Compare as an order-independent set of
        // `KEY=VALUE` lines from `/usr/bin/env`.
        let actual_env: BTreeSet<String> = stdout_text.lines().map(str::to_owned).collect();
        let expected_env: BTreeSet<String> = env
            .iter()
            .map(|(key, value)| format!("{key}={}", value.to_string_lossy()))
            .collect();
        assert_eq!(
            actual_env,
            expected_env,
            "Python trampoline target env must equal the plan env exactly \
             (injected keys such as LC_CTYPE must be allowlist-filtered);\n\
             stdout={stdout_text:?}\nstderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !stdout_text.contains("__SPAWN_SANDBOX_ENV_ESC"),
            "escaped key leaked to target:\n{stdout_text}"
        );
        assert!(
            !actual_env
                .iter()
                .any(|line| line.split('=').next() == Some("LC_CTYPE")),
            "Python-injected LC_CTYPE must not reach the target: {actual_env:?}"
        );
        println!("R11_F1_PYTHON_ENV_EXACT_OK keys={}", expected_env.len());
    }

    #[test]
    fn r12_p1_python_trampoline_empty_env_yields_exact_empty_target_env() {
        // Codex R12 P1-2 regression: with an EMPTY plan env the Python
        // interpreter itself injects `LC_CTYPE` (PEP 538 locale coercion on
        // Python 3.7). The count+keys allowlist (allowed_count=0) must filter
        // that injection so the target `/usr/bin/env` receives a truly empty
        // environment. The old unfiltered `dict(os.environb)` exec failed this.
        let Some(python) = ["/usr/bin/python3", "/bin/python3"]
            .into_iter()
            .map(PathBuf::from)
            .find(|path| {
                std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.mode() & 0o111 != 0)
            })
        else {
            eprintln!("R12_P1_PYTHON_EMPTY_ENV_SKIP: no executable python3 candidate");
            return;
        };
        let env = BTreeMap::new();
        let prefix = mask_trampoline_esc_prefix(&env);
        let mut cmd = r11_trampoline_command(
            &python,
            TrampolineKind::Python,
            PYTHON_TRAMPOLINE_SCRIPT,
            &prefix,
            1,
            Path::new("/usr/bin/env"),
            &env,
            &[],
        );
        let out = cmd.output().expect("empty-env Python trampoline run");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.stdout.is_empty(),
            "empty plan env must reach the target as an empty environment \
             (Python-injected LC_CTYPE must be filtered): {:?}",
            out.stdout
        );
        assert!(
            out.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        println!("R12_P1_PYTHON_EMPTY_ENV_EXACT_OK");
    }

    #[test]
    fn r11_f1_perl_trampoline_synthesizes_twelve_distinct_fds() {
        let (perl, kind) = resolve_mask_trampoline().expect("a trusted interpreter exists");
        if kind != TrampolineKind::Perl {
            eprintln!("R11_F1_PERL_12FD_SKIP: resolver selected Python only");
            return;
        }
        let env = BTreeMap::new();
        let prefix = mask_trampoline_esc_prefix(&env);
        let probe = r11_fd_probe_script();
        let mut cmd = r11_trampoline_command(
            &perl,
            TrampolineKind::Perl,
            PERL_TRAMPOLINE_SCRIPT,
            &prefix,
            12,
            Path::new("/usr/bin/python3"),
            &env,
            &["-I", "-S", "-c", probe],
        );
        let out = cmd.output().expect("Perl 12-fd probe");
        assert!(
            out.status.success(),
            "probe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_twelve_fd_markers(&stdout);
        println!("{stdout}");
    }

    #[test]
    fn r11_f1_python_trampoline_synthesizes_twelve_distinct_fds() {
        let python = Path::new("/usr/bin/python3");
        if !std::fs::metadata(python).is_ok_and(|meta| meta.is_file() && meta.mode() & 0o111 != 0) {
            eprintln!("R11_F1_PYTHON_12FD_SKIP: /usr/bin/python3 absent");
            return;
        }
        let env = BTreeMap::new();
        let prefix = mask_trampoline_esc_prefix(&env);
        let probe = r11_fd_probe_script();
        // The Python trampoline's target is a nested isolated Python running
        // the same fd probe.
        let mut cmd = r11_trampoline_command(
            python,
            TrampolineKind::Python,
            PYTHON_TRAMPOLINE_SCRIPT,
            &prefix,
            12,
            python,
            &env,
            &["-I", "-S", "-c", probe],
        );
        let out = cmd.output().expect("Python trampoline 12-fd probe");
        assert!(
            out.status.success(),
            "probe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_twelve_fd_markers(&stdout);
        println!("R11_F1_PYTHON_12_FD_PROOF_OK");
    }

    #[test]
    fn r11_f1_two_masks_get_distinct_ordinal_fds_and_ordered_tokens() {
        let scratch = r7_scratch("r11-f1-two");
        let (mask0, identity0) = r7_mask_file(&scratch, "mask-0");
        let (mask1, identity1) = r7_mask_file(&scratch, "mask-1");
        let dst0 = PathBuf::from("/r11-two/dst0");
        let dst1 = PathBuf::from("/r11-two/dst1");
        // Coordinates: index 0 = first `--ro-bind`; index 3 = second.
        let argv = os_words(&[
            "--ro-bind",
            &mask0.to_string_lossy(),
            &dst0.to_string_lossy(),
            "--ro-bind",
            &mask1.to_string_lossy(),
            &dst1.to_string_lossy(),
            "--",
            "/bin/true",
        ]);
        let pins = vec![
            mask_pin(mask0, dst0.clone(), identity0, Some(0)),
            mask_pin(mask1, dst1.clone(), identity1, Some(3)),
        ];
        let plan = ExecutionPlan {
            program: PathBuf::from("/bin/true"),
            argv,
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: pins,
            audited_dirs: Vec::new(),
        };
        let prepared = plan.prepare_launch().expect("two-mask prepare");
        assert_eq!(prepared.pinned_mask_count(), 2);
        let target = os_strings(prepared.target_args());
        // Descending-index splicing yields ordinal fds 3 and 4 in emission
        // order at the two window fd tokens.
        assert_eq!(target[3], "3", "first window fd token: {target:?}");
        assert_eq!(target[8], "4", "second window fd token: {target:?}");
        assert_eq!(target[0], "--perms");
        assert_eq!(target[5], "--perms");
        let cmd_args = arg_strings(prepared.command());
        let trampoline_name = Path::new(prepared.command().get_program())
            .file_name()
            .and_then(|name| name.to_str())
            .expect("trampoline interpreter has a file name");
        // Codex R12 P1-4: the raw coordinate block must accept both the Perl
        // primary layout and the Python fallback layout (a Python-only host has
        // no /usr/bin/perl). The kind-independent spliced `target` assertions
        // above are the primary contract; this branch only pins framing.
        match trampoline_name {
            "perl" => {
                // Perl: -e <script> <esc_prefix> <k=2> <prog> <target...>
                assert_eq!(cmd_args[0], "-e");
                assert_eq!(cmd_args[3], "2", "trampoline k must equal mask count");
                assert_eq!(
                    cmd_args[4], "/bin/true",
                    "absolute target program is preserved"
                );
                let mut command_tail: Vec<String> = cmd_args.iter().skip(5).cloned().collect();
                let token = command_tail.pop().expect("authenticating token word");
                assert_eq!(token.len(), 32, "per-launch token is 128-bit hex");
                assert!(token.chars().all(|ch| ch.is_ascii_hexdigit()));
                assert_eq!(command_tail, target, "command tail must equal target_args");
            }
            "python3" => {
                // Python with an EMPTY plan env: -I -S -c <script> <esc>
                // <k=2> <allowed_count=0> <prog> <target...>.
                assert_eq!(cmd_args[0], "-I");
                assert_eq!(cmd_args[1], "-S");
                assert_eq!(cmd_args[2], "-c");
                assert_eq!(cmd_args[5], "2", "trampoline k must equal mask count");
                assert_eq!(cmd_args[6], "0", "empty plan env passes allowed_count 0");
                assert_eq!(
                    cmd_args[7], "/bin/true",
                    "absolute target program is preserved"
                );
                let mut command_tail: Vec<String> = cmd_args.iter().skip(8).cloned().collect();
                let token = command_tail.pop().expect("authenticating token word");
                assert_eq!(token.len(), 32, "per-launch token is 128-bit hex");
                assert!(token.chars().all(|ch| ch.is_ascii_hexdigit()));
                assert_eq!(command_tail, target, "command tail must equal target_args");
            }
            other => panic!("unexpected mask trampoline interpreter basename: {other}"),
        }
        let status = prepared.status().expect("two-mask trampoline run");
        assert!(
            status.success(),
            "two distinct fds must synthesize and exec"
        );
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn r11_f3_bare_bwrap_without_path_resolves_to_empty_prog_and_exits_127() {
        // Codex R12 P1-4: use a guaranteed-nonexistent bare program word
        // instead of `"bwrap"`, so the negative mapping is portable to ordinary
        // Linux hosts that DO ship /usr/bin/bwrap (the Codex-bundled bwrap on
        // n252 lives only under the tiger home bin, outside the defpath).
        const MISSING_BARE: &str = "spawn-nonexistent-bare-bin-r12";
        assert!(
            crate::bwrap::resolve_program_in_env_path(Path::new(MISSING_BARE), &BTreeMap::new())
                .is_none(),
            "the unique R12 bare word must be absent from /bin:/usr/bin on every host"
        );
        let scratch = r7_scratch("r11-f3-empty");
        let (mask, identity) = r7_mask_file(&scratch, "mask");
        let dst = PathBuf::from("/r11-f3-empty/dst");
        let pin = mask_pin(mask.clone(), dst.clone(), identity, Some(0));
        let argv = os_words(&[
            "--ro-bind",
            &mask.to_string_lossy(),
            &dst.to_string_lossy(),
            "--",
            "/bin/true",
        ]);
        let plan = ExecutionPlan {
            program: PathBuf::from(MISSING_BARE),
            argv,
            env: BTreeMap::new(), // no PATH key → defpath /bin:/usr/bin → None
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: vec![pin],
            audited_dirs: Vec::new(),
        };
        // prepare_launch stays Ok so inspection can observe the mapping.
        let prepared = plan
            .prepare_launch()
            .expect("unresolved bare program must not fail preparation");
        assert_eq!(prepared.pinned_mask_count(), 1);
        assert_eq!(prepared.program(), Path::new(MISSING_BARE));
        let cmd_args = arg_strings(prepared.command());
        let trampoline_name = Path::new(prepared.command().get_program())
            .file_name()
            .and_then(|name| name.to_str())
            .expect("trampoline interpreter has a file name");
        // The unresolved bare word becomes the EMPTY trampoline `prog`; the
        // script then exits 127. Coordinates are kind-specific (R12 P1-4).
        match trampoline_name {
            "perl" => {
                // Perl: -e <script> <esc_prefix=args[2]> <k=1=[3]>
                // <prog=""=[4]> <target starts [5]>.
                assert_eq!(cmd_args[0], "-e");
                assert_eq!(cmd_args[2], "__SPAWN_SANDBOX_ENV_ESC_0_");
                assert_eq!(cmd_args[3], "1");
                assert_eq!(
                    cmd_args[4], "",
                    "unresolved bare program becomes the empty trampoline prog: {cmd_args:?}"
                );
                // Spliced target coordinates follow the prefix.
                assert_eq!(cmd_args[5], "--perms");
                assert_eq!(cmd_args[8], "3");
            }
            "python3" => {
                // Python empty env: -I -S -c <script=[3]> <esc=[4]>
                // <k=1=[5]> <count=0=[6]> <prog=""=[7]> <target starts [8]>.
                assert_eq!(cmd_args[0], "-I");
                assert_eq!(cmd_args[1], "-S");
                assert_eq!(cmd_args[2], "-c");
                assert_eq!(cmd_args[4], "__SPAWN_SANDBOX_ENV_ESC_0_");
                assert_eq!(cmd_args[5], "1");
                assert_eq!(cmd_args[6], "0");
                assert_eq!(
                    cmd_args[7], "",
                    "unresolved bare program becomes the empty trampoline prog: {cmd_args:?}"
                );
                // Spliced target: target[0]=--perms at cmd_args[8];
                // target[3]=fd token "3" at cmd_args[11].
                assert_eq!(cmd_args[8], "--perms");
                assert_eq!(cmd_args[11], "3");
            }
            other => panic!("unexpected mask trampoline interpreter basename: {other}"),
        }
        let output = prepared
            .output()
            .expect("empty-prog trampoline must spawn and exit 127");
        assert_eq!(
            output.status.code(),
            Some(127),
            "empty prog → prescribed script exits 127; stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        let _ = std::fs::remove_dir_all(&scratch);
        println!("R11_F3_EMPTY_PROG_127_OK");
    }

    #[test]
    fn r11_f3_explicit_path_decoy_resolves_bare_program_and_runs_marker() {
        let scratch = r7_scratch("r11-f3-decoy");
        let bin_dir = scratch.join("bin");
        std::fs::create_dir_all(&bin_dir).expect("create decoy bin dir");
        let decoy = bin_dir.join("bwrap");
        std::fs::write(
            &decoy,
            "#!/bin/sh\nprintf 'R11_F3_DECOY_MARKER\\n'\nprintf 'R11_F3_DECOY_ARGC=%s\\n' \"$#\"\n",
        )
        .expect("write decoy stub");
        std::fs::set_permissions(&decoy, std::fs::Permissions::from_mode(0o755))
            .expect("chmod decoy 0755");
        let canonical_decoy = std::fs::canonicalize(&decoy).expect("canonical decoy");

        let (mask, identity) = r7_mask_file(&scratch, "mask");
        let dst = PathBuf::from("/r11-f3-decoy/dst");
        let pin = mask_pin(mask.clone(), dst.clone(), identity, Some(0));
        let argv = os_words(&[
            "--ro-bind",
            &mask.to_string_lossy(),
            &dst.to_string_lossy(),
            "--",
            "/bin/true",
        ]);
        // Explicit PATH is exclusive: the resolver walks ONLY this directory.
        let env = BTreeMap::from([("PATH".to_string(), OsString::from(&bin_dir))]);
        let plan = ExecutionPlan {
            program: PathBuf::from("bwrap"),
            argv,
            env,
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: vec![pin],
            audited_dirs: Vec::new(),
        };
        let prepared = plan.prepare_launch().expect("prepare decoy plan");
        let cmd_args = arg_strings(prepared.command());
        assert_eq!(
            cmd_args[4],
            canonical_decoy.to_string_lossy(),
            "bare bwrap must resolve through the explicit plan PATH to the decoy"
        );
        drop(prepared);

        // Bounded retry around spawn for the n252 host ETXTBSY/EAGAIN
        // write+exec burst race (see n252-host-etxtbsy lesson); retries are
        // test-local and never cache a false verdict.
        let mut output = None;
        let mut spawn_error = None;
        for attempt in 0..8u32 {
            let prepared = plan.prepare_launch().expect("reprepare decoy plan");
            match prepared.output() {
                Ok(captured) => {
                    output = Some(captured);
                    break;
                }
                Err(error) if matches!(error.raw_os_error(), Some(26 | 11)) && attempt < 7 => {
                    spawn_error = Some(error);
                    std::thread::sleep(std::time::Duration::from_millis(1 + u64::from(attempt)));
                }
                Err(error) => panic!("decoy trampoline run failed: {error}"),
            }
        }
        let output = output.unwrap_or_else(|| panic!("decoy output unavailable: {spawn_error:?}"));
        assert!(
            output.status.success(),
            "decoy must run: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("R11_F3_DECOY_MARKER"),
            "decoy marker missing from:\n{stdout}"
        );
        println!("R11_F3_EXPLICIT_PATH_DECOY_OK {stdout}");
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn r11_f2_orphaned_background_holder_does_not_block_status_wake_poll() {
        let scratch = r7_scratch("r11-f2-orphan");
        let pidfile = scratch.join("sleep.pid");
        let pidfile_arg = pidfile.to_string_lossy().into_owned();
        // The direct shell exits immediately after backgrounding an absolute
        // sleep that inherits the piped stdout/stderr write ends.
        let workload = format!("/bin/sleep 30 & echo $! > {pidfile_arg}; exit 0");
        let plan = sh_c_plan(&workload);
        let mut prepared = plan.prepare_launch().expect("prepare orphan plan");
        pipe_captured(&mut prepared);

        let started = std::time::Instant::now();
        let status = prepared
            .status()
            .expect("wake-poll status returns after the direct child exits");
        let elapsed = started.elapsed();
        assert!(status.success(), "direct shell must exit 0");
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "wake-poll status returned after {elapsed:?}; an orphaned pipe holder \
             must not block the direct-child wait"
        );

        // Reap the orphan with absolute /bin/kill (the unit crate's forbid
        // lint denies raw process APIs, so rustix Pid::from_raw is unavailable).
        let pid = read_pidfile_pid(&pidfile, "orphan sleep");
        let guard = KillGuard(pid);
        let term = send_kill_term(pid);
        assert!(term.success(), "TERM delivery to sleep pid {pid} failed");
        std::thread::sleep(std::time::Duration::from_millis(100));
        drop(guard);
        let _ = std::fs::remove_dir_all(&scratch);
        println!(
            "R11_F2_ORPHAN_WAKE_POLL_OK elapsed_ms={}",
            elapsed.as_millis()
        );
    }

    #[test]
    fn r12_p1_continuous_stdout_writer_does_not_starve_wake_poll() {
        // Codex R12 P1-1 regression: the wake-poll drain used to run an inner
        // drain-to-EAGAIN loop for every ready tick. A child whose background
        // writer emits stdout continuously could keep that inner loop reading
        // without returning to `poll`, starving the wake fd (the main thread
        // drops the wake write end as soon as the DIRECT shell exits) and the
        // sibling stream; `status()` then did not return until the writer
        // stopped. The fix issues exactly one bounded `read` per poll wakeup
        // so every tick re-evaluates the wake fd.
        let scratch = r7_scratch("r12-p1-drain");
        let pidfile = scratch.join("writer.pid");
        let pidfile_arg = pidfile.to_string_lossy().into_owned();
        // Saturated continuous producer: `dd` reads /dev/zero in 1 MiB blocks
        // and is backgrounded with its pid recorded. The direct shell then
        // holds for a short interval (`sleep 0.5`) BEFORE exiting, so the
        // drain services a fully saturated stdout stream across the moment
        // the main thread drops the wake write end at direct-child exit; the
        // `dd` is orphaned and keeps the pipe write end open afterwards (the
        // R10 drain-to-EOF design would block on it forever). The fixed
        // one-read-per-tick loop returns to `poll` after every 8 KiB chunk and
        // observes the wake HUP within one tick of the shell exit, so
        // `status()` returns after roughly the 0.5 s hold — comfortably under
        // the 2 s bound. The writer is reaped below via its pidfile guard
        // (SIGPIPE often ends it first once the drain read end closes).
        let workload = format!(
            "/bin/dd if=/dev/zero bs=1048576 status=none & echo $! > {pidfile_arg}; \
             sleep 0.5; exit 0"
        );
        let plan = sh_c_plan(&workload);
        let mut prepared = plan.prepare_launch().expect("prepare r12 drain plan");
        pipe_captured(&mut prepared);

        let started = std::time::Instant::now();
        let status = prepared
            .status()
            .expect("wake-poll status must return despite continuous stdout");
        let elapsed = started.elapsed();
        assert!(status.success(), "direct shell must exit 0");
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "a continuous stdout writer starved the wake poll; status took {elapsed:?}"
        );

        // Reap the bounded writer via its recorded pid (absolute /bin/kill;
        // KillGuard sends SIGKILL on drop). If the reader closed and the
        // writer already died from SIGPIPE, the TERM/KILL are harmless.
        let pid = read_pidfile_pid(&pidfile, "continuous writer");
        let guard = KillGuard(pid);
        let _ = send_kill_term(pid);
        std::thread::sleep(std::time::Duration::from_millis(100));
        drop(guard);
        let _ = std::fs::remove_dir_all(&scratch);
        println!(
            "R12_P1_CONTINUOUS_DRAIN_OK elapsed_ms={} writer_pid={pid}",
            elapsed.as_millis()
        );
    }

    #[test]
    fn r11_f4_decoy_index_after_workload_separator_and_duplicates_rejected() {
        let scratch = r7_scratch("r11-f4-decoy");
        let (mask, identity) = r7_mask_file(&scratch, "mask");
        let dst = PathBuf::from("/r11-f4/dst");
        let decoy_src = scratch.join("decoy-src");
        std::fs::create_dir_all(&decoy_src).expect("decoy src dir");

        // The recorded index 5 points at a decoy `--ro-bind` AFTER the true
        // workload separator at index 3.
        let argv = os_words(&[
            "--ro-bind",
            &mask.to_string_lossy(),
            &dst.to_string_lossy(),
            "--",
            "/bin/true",
            "--ro-bind",
            &decoy_src.to_string_lossy(),
            "/decoy-dst",
        ]);
        let pin = mask_pin(mask.clone(), dst.clone(), identity, Some(5));
        let plan = ExecutionPlan {
            program: PathBuf::from("/usr/bin/bwrap"),
            argv: argv.clone(),
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: vec![pin],
            audited_dirs: Vec::new(),
        };
        let error = plan
            .prepare_launch()
            .expect_err("post-separator decoy index must fail closed");
        assert!(
            matches!(error, SandboxError::BackendValidation(_)),
            "expected BackendValidation, got {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("does not point to a recognized bwrap option position"),
            "error must name the index guard: {error}"
        );
        assert_eq!(
            plan.argv, argv,
            "failed guard must leave plan argv untouched"
        );

        // Two pins sharing coordinate 0 are rejected as duplicates.
        let clean_argv = os_words(&[
            "--ro-bind",
            &mask.to_string_lossy(),
            &dst.to_string_lossy(),
            "--",
            "/bin/true",
        ]);
        let pin_a = mask_pin(mask.clone(), dst.clone(), identity, Some(0));
        let pin_b = mask_pin(mask, dst, identity, Some(0));
        let duplicate = ExecutionPlan {
            program: PathBuf::from("/usr/bin/bwrap"),
            argv: clean_argv,
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: vec![pin_a, pin_b],
            audited_dirs: Vec::new(),
        };
        let dup_error = duplicate
            .prepare_launch()
            .expect_err("duplicate argv indices must fail");
        assert!(
            dup_error
                .to_string()
                .contains("duplicate pinned mask argv index"),
            "duplicate guard message: {dup_error}"
        );
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // threaded stress harness
    fn r10_f1_concurrent_prepare_spawn_never_retains_or_leaks_mask_fds() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        // Probe shell scans its own fd table for any reference to a worker
        // scratch/mask path while workers prepare and spawn concurrently.
        let fd_list = (3..=31)
            .map(|fd| fd.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        let probe = format!(
            "for fd in {fd_list}; do \
             link=$(readlink /proc/$$/fd/$fd 2>/dev/null || true); \
             case \"$link\" in *n252-r7b-stress*|*stress-mask*) echo \"LEAK:$fd=$link\";; \
             esac; done"
        );

        let stop_prober = Arc::new(AtomicBool::new(false));
        let prober_stop = stop_prober.clone();
        let prober = std::thread::spawn(move || {
            let mut leaks = Vec::new();
            let mut probes = 0u32;
            while !prober_stop.load(Ordering::Relaxed) && probes < 240 {
                probes += 1;
                let out = std::process::Command::new("/bin/sh")
                    .arg("-c")
                    .arg(&probe)
                    .output()
                    .expect("concurrent fd probe");
                let stdout = String::from_utf8_lossy(&out.stdout);
                if !stdout.trim().is_empty() {
                    leaks.push(stdout.into_owned());
                }
            }
            leaks
        });

        let threads = 8usize;
        let iterations = 12usize;
        let mut workers = Vec::new();
        for thread in 0..threads {
            workers.push(std::thread::spawn(move || {
                for iteration in 0..iterations {
                    let scratch = r7_scratch(&format!("stress-t{thread}-i{iteration}"));
                    let (mask, identity) = r7_mask_file(&scratch, "stress-mask");
                    let dst = PathBuf::from(format!("/r10-stress/{thread}/{iteration}/mask"));
                    let pin = mask_pin(mask.clone(), dst.clone(), identity, Some(0));
                    // Indexed triple at argv coordinate 0.
                    let argv = os_words(&[
                        "--ro-bind",
                        &mask.to_string_lossy(),
                        &dst.to_string_lossy(),
                        "--",
                        "/bin/true",
                    ]);
                    let plan = ExecutionPlan {
                        program: PathBuf::from("/bin/true"),
                        argv,
                        env: BTreeMap::new(),
                        workdir: None,
                        cgroup: None,
                        notes: Vec::new(),
                        pinned_mounts: vec![pin],
                        audited_dirs: Vec::new(),
                    };
                    let prepared = plan.prepare_launch().expect("stress prepare");
                    assert_eq!(prepared.pinned_mask_count(), 1);
                    assert_eq!(prepared.program(), Path::new("/bin/true"));
                    let target = prepared.target_args();
                    assert_eq!(target[0], OsStr::new("--perms"));
                    assert_eq!(target[3], OsStr::new("3"));
                    let status = prepared.status().expect("stress trampoline spawn");
                    assert!(status.success(), "stress trampoline chain must succeed");
                    let _ = std::fs::remove_dir_all(&scratch);
                }
            }));
        }
        for worker in workers {
            worker.join().expect("stress worker");
        }
        stop_prober.store(true, Ordering::Relaxed);
        let leaks = prober.join().expect("fd prober");
        assert!(
            leaks.is_empty(),
            "unrelated probes observed mask fd leaks: {leaks:?}"
        );

        // The parent test process itself must hold no stress mask descriptor.
        #[cfg(target_os = "linux")]
        {
            let entries = std::fs::read_dir("/proc/self/fd").expect("read /proc/self/fd");
            for entry in entries.flatten() {
                if let Ok(target) = std::fs::read_link(entry.path()) {
                    assert!(
                        !target.to_string_lossy().contains("n252-r7b-stress"),
                        "parent retains a stress mask fd: {target:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn r10_f4_status_drains_large_piped_stdout_and_stderr_without_deadlock() {
        let plan =
            sh_c_plan("/usr/bin/head -c 300000 /dev/zero; /usr/bin/head -c 300000 /dev/zero >&2");
        let mut prepared = plan.prepare_launch().expect("prepare drain plan");
        pipe_captured(&mut prepared);
        let started = std::time::Instant::now();
        let status = prepared.status().expect("status with concurrent drains");
        assert!(status.success());
        assert!(
            started.elapsed().as_secs() < 30,
            "concurrent stream draining must not deadlock"
        );
    }

    #[test]
    #[allow(clippy::similar_names)] // `argv` vs `argv_rewrite` are the input/output pair
    fn r10_f2_equals_multi_operand_token_stops_scan_and_consumers() {
        // `--ro-bind=/x` is an arity-2 option in `=` form: the scan stops at
        // it and never consumes `/src` `/dst` as its operands.
        let argv = os_words(&["--ro-bind=/x", "/src", "/dst"]);
        let scan = bwrap_option_positions(&argv, false);
        assert!(
            scan.options.is_empty(),
            "scan must stop at the arity-2 `=` token: {scan:?}"
        );
        assert_eq!(scan.bwrap_dashdash, None);

        // The mask-slot consumer cannot locate a slot and must leave argv
        // untouched on error.
        let mut argv_rewrite = argv.clone();
        let error = rewrite_mask_slot_to_fd(
            &mut argv_rewrite,
            Path::new("/src"),
            Path::new("/dst"),
            3,
            false,
        )
        .expect_err("the `=` token must not be consumed as a --ro-bind slot");
        assert!(matches!(error, SandboxError::BackendValidation(_)));
        assert_eq!(
            argv_rewrite, argv,
            "failed rewrite must leave argv untouched"
        );

        // The cargo-exception inference must not read the following words as
        // the bind source.
        let dir = legacy_directory("/src", "/dst", false);
        let plan = minimal_plan(argv.clone(), None);
        assert!(
            !plan.effective_cargo_exception(&dir),
            "a foreign `--ro-bind=` token must not infer a read-only cargo bind"
        );

        // An arity-3 `=` form (`--overlay=x`) stops the scan as well.
        let overlay = os_words(&["--overlay=x", "a", "b", "c"]);
        assert!(bwrap_option_positions(&overlay, false).options.is_empty());

        // Positive control: an arity-1 `=` form is recorded and a separate
        // `--ro-bind` window after it scans normally.
        let ok = os_words(&["--hostname=r10", "--ro-bind", "/a", "/b", "--"]);
        let scan_ok = bwrap_option_positions(&ok, false);
        assert_eq!(
            scan_ok.options,
            vec![(0usize, "--hostname"), (1usize, "--ro-bind")]
        );
        assert_eq!(scan_ok.bwrap_dashdash, Some(4));
    }

    #[test]
    fn r10_f3_relative_scoped_launchers_rejected_by_both_builders() {
        for program in [
            "./systemd-run",
            "bin/systemd-run",
            "../systemd-run",
            "systemd-run",
        ] {
            let plan = ExecutionPlan {
                program: PathBuf::from(program),
                argv: os_words(&["--user", "--scope", "--"]),
                env: BTreeMap::from([("PATH".to_string(), OsString::from("/usr/bin:/bin"))]),
                workdir: None,
                cgroup: Some(cgroup_plan("r10-rel-scope")),
                notes: Vec::new(),
                pinned_mounts: Vec::new(),
                audited_dirs: Vec::new(),
            };
            for builder_name in ["build_command", "prepare_launch"] {
                let result = if builder_name == "build_command" {
                    plan.build_command().map(|_| ())
                } else {
                    plan.prepare_launch().map(|_| ())
                };
                let error = result.expect_err(&format!(
                    "{program}: {builder_name} must reject a non-absolute scoped launcher"
                ));
                let message = error.to_string();
                assert!(
                    message.contains("unresolved bare launcher"),
                    "{program} {builder_name}: {message}"
                );
            }
        }

        // Positive control: an absolute scoped launcher passes both builders.
        let absolute = ExecutionPlan {
            program: PathBuf::from("/usr/bin/systemd-run"),
            argv: os_words(&["--user", "--scope", "--"]),
            env: BTreeMap::new(),
            workdir: None,
            cgroup: Some(cgroup_plan("r10-abs-scope")),
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: Vec::new(),
        };
        assert!(absolute.build_command().is_ok());
        assert!(absolute.prepare_launch().is_ok());
    }

    #[test]
    fn r10_f8_overflowing_deserialized_argv_index_is_validation_error_without_panic() {
        let scratch = r7_scratch("f8-overflow");
        let (mask, identity) = r7_mask_file(&scratch, "mask");
        let dst = PathBuf::from("/r10-f8/mask");
        for bad_index in [usize::MAX, usize::MAX - 1] {
            let pin = mask_pin(mask.clone(), dst.clone(), identity, Some(bad_index));
            let argv = os_words(&[
                "--ro-bind",
                &mask.to_string_lossy(),
                &dst.to_string_lossy(),
                "--",
                "/bin/true",
            ]);
            let plan = ExecutionPlan {
                program: PathBuf::from("/usr/bin/bwrap"),
                argv,
                env: BTreeMap::new(),
                workdir: None,
                cgroup: None,
                notes: Vec::new(),
                pinned_mounts: vec![pin],
                audited_dirs: Vec::new(),
            };
            let error = plan
                .prepare_launch()
                .expect_err("overflow argv_index must be a typed validation error");
            assert!(
                matches!(error, SandboxError::BackendValidation(_)),
                "expected BackendValidation, got {error:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&scratch);
    }
}

/// Codex R8 P1-2 launch-guard and P2-3 implicit-workload-boundary coverage.
#[cfg(all(test, unix))]
mod r8_backend_tests {
    use super::n_slim_support::{os_strings, os_words as r8_os_words, recorded_options};
    use super::*;

    fn r8_cgroup() -> CgroupV2Plan {
        super::n_slim_support::cgroup_plan("r8-guard-scope")
    }

    fn r8_legacy_cargo_dir(src: &str) -> AuditedDir {
        super::n_slim_support::legacy_directory(src, "/opt/r8-cargo/bin", true)
    }

    // ---- R8 P1-2: unresolved bare scoped launcher guard --------------------

    #[test]
    fn r8_p1_2_scoped_bare_unresolved_plan_is_rejected_by_both_builders() {
        // A cgroup-scoped plan whose program is a bare word absent from the
        // hardcoded defpath and whose env omits PATH must fail in BOTH command
        // builders with BackendValidation BEFORE any Command is constructed.
        let plan = ExecutionPlan {
            program: PathBuf::from("nonexistent-systemd-run-r8"),
            argv: r8_os_words(&["--user", "--scope", "--"]),
            env: BTreeMap::new(),
            workdir: None,
            cgroup: Some(r8_cgroup()),
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: Vec::new(),
        };

        let build_err = plan
            .build_command()
            .expect_err("build_command must reject the unresolved bare scoped launcher");
        let build_msg = build_err.to_string();
        assert!(
            build_msg.contains("unresolved bare launcher"),
            "build_command error must name the guard: {build_msg}"
        );

        let prepare_err = plan
            .prepare_launch()
            .expect_err("prepare_launch must reject the unresolved bare scoped launcher");
        let prepare_msg = prepare_err.to_string();
        assert!(
            prepare_msg.contains("unresolved bare launcher"),
            "prepare_launch error must name the guard: {prepare_msg}"
        );
    }

    #[test]
    fn r8_p1_2_guard_does_not_fire_for_absolute_explicit_path_or_unscoped() {
        // Codex R9 F3 rewrote the old "explicit PATH makes a bare scoped
        // launcher acceptable" expectation: the guard now rejects EVERY bare
        // cgroup-scoped program regardless of the plan PATH state (the
        // planner must resolve systemd-run to an absolute path). The positive
        // controls that remain are: an absolute resolved scoped launcher and
        // an unscoped bare `bwrap` plan, both of which build and prepare.
        let absolute = ExecutionPlan {
            program: PathBuf::from("/usr/bin/systemd-run"),
            argv: r8_os_words(&["--user", "--scope"]),
            env: BTreeMap::new(),
            workdir: None,
            cgroup: Some(r8_cgroup()),
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: Vec::new(),
        };
        assert!(absolute.build_command().is_ok(), "absolute program passes");
        assert!(
            absolute.prepare_launch().is_ok(),
            "absolute program prepares"
        );

        // A bare scoped `systemd-run` with an explicit real PATH is now
        // REJECTED by both builders (R9 F3); the exhaustive PATH matrix lives
        // in `r9_f3_bare_scoped_guard_fires_for_every_path_state`.
        let explicit_path = ExecutionPlan {
            program: PathBuf::from("systemd-run"),
            argv: r8_os_words(&["--user", "--scope"]),
            env: BTreeMap::from([("PATH".to_string(), OsString::from("/usr/bin"))]),
            workdir: None,
            cgroup: Some(r8_cgroup()),
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: Vec::new(),
        };
        let build_err = explicit_path
            .build_command()
            .expect_err("R9 F3: bare scoped launcher with explicit PATH must be rejected");
        assert!(
            build_err.to_string().contains("unresolved bare launcher"),
            "guard must name the bare launcher: {build_err}"
        );
        let prepare_err = explicit_path
            .prepare_launch()
            .expect_err("R9 F3: bare scoped launcher with explicit PATH must not prepare");
        assert!(
            prepare_err.to_string().contains("unresolved bare launcher"),
            "guard must name the bare launcher: {prepare_err}"
        );

        let unscoped = ExecutionPlan {
            program: PathBuf::from("bwrap"),
            argv: r8_os_words(&["--die-with-parent"]),
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: Vec::new(),
        };
        assert!(
            unscoped.build_command().is_ok(),
            "unscoped bwrap plans are not subject to the systemd launcher guard"
        );
        assert!(
            unscoped.prepare_launch().is_ok(),
            "unscoped bare bwrap plan prepares (no cgroup guard)"
        );
    }

    #[test]
    fn r9_f3_bare_scoped_guard_fires_for_every_path_state() {
        // Codex R9 F3: the unconditional bare-scoped guard must fire on BOTH
        // builders for every plan PATH state named in the finding: key absent,
        // empty string, colon-only, a missing directory, a colon list with a
        // missing entry, and a real directory. None of these may let a bare
        // `systemd-run` reach Command construction.
        let path_states: Vec<Option<&str>> = vec![
            None,
            Some(""),
            Some(":"),
            Some("/missing-r9-f3-path"),
            Some(":/missing-r9-f3-path"),
            Some("/usr/bin"),
        ];
        for path_state in path_states {
            let mut env = BTreeMap::new();
            if let Some(value) = path_state {
                env.insert("PATH".to_string(), OsString::from(value));
            }
            let plan = ExecutionPlan {
                program: PathBuf::from("systemd-run"),
                argv: r8_os_words(&["--user", "--scope", "--"]),
                env,
                workdir: None,
                cgroup: Some(r8_cgroup()),
                notes: Vec::new(),
                pinned_mounts: Vec::new(),
                audited_dirs: Vec::new(),
            };
            let label = match path_state {
                None => "PATH absent".to_string(),
                Some(value) => format!("PATH={value:?}"),
            };
            let build_err = plan.build_command().expect_err(&format!(
                "{label}: build_command must reject the bare scoped launcher"
            ));
            assert!(
                build_err.to_string().contains("unresolved bare launcher"),
                "{label}: build error must name the guard: {build_err}"
            );
            let prepare_err = plan.prepare_launch().expect_err(&format!(
                "{label}: prepare_launch must reject the bare scoped launcher"
            ));
            assert!(
                prepare_err.to_string().contains("unresolved bare launcher"),
                "{label}: prepare error must name the guard: {prepare_err}"
            );
        }
    }

    // ---- R8 P2-3: scanner stops at the implicit workload boundary ----------

    #[test]
    fn r8_p2_3_scanner_stops_at_implicit_slash_command() {
        // No explicit bwrap `--`: after the real `--ro-bind` triple the
        // implicit workload command `/bin/echo` ends the option stream; the
        // trailing `--ro-bind <same pair>` is a workload argument and must not
        // be recorded as a bwrap option.
        let argv = r8_os_words(&[
            "--ro-bind",
            "/r8/src",
            "/r8/dst",
            "/bin/echo",
            "--ro-bind",
            "/r8/src",
            "/r8/dst",
        ]);
        let scan = super::bwrap_option_positions(&argv, false);
        let recorded = recorded_options(&scan);
        assert_eq!(recorded, vec![(0, "--ro-bind")]);
        assert_eq!(scan.bwrap_dashdash, None);
    }

    #[test]
    fn r8_p2_3_scanner_stops_at_bare_env_assignment() {
        // A bare `FOO=bar` workload token (no leading dash) stops the scan
        // BEFORE the `--flag=value` arm; the later `--ro-bind` is workload
        // argv and is not recorded.
        let argv = r8_os_words(&[
            "--die-with-parent",
            "FOO=bar",
            "--ro-bind",
            "/r8/src",
            "/r8/dst",
        ]);
        let scan = super::bwrap_option_positions(&argv, false);
        let recorded = recorded_options(&scan);
        assert_eq!(recorded, vec![(0, "--die-with-parent")]);
        assert_eq!(scan.bwrap_dashdash, None);
    }

    #[test]
    fn r8_p2_3_scanner_boundary_works_after_systemd_separator() {
        // Scoped layout: the scan starts after the systemd `--` + bwrap word;
        // the implicit `/bin/echo` boundary still halts before the workload
        // decoy `--ro-bind`.
        let argv = r8_os_words(&[
            "--unit",
            "r8-scope",
            "--",
            "/usr/bin/bwrap",
            "--ro-bind",
            "/r8/src",
            "/r8/dst",
            "/bin/echo",
            "--ro-bind",
            "/r8/ws",
            "/r8/wd",
        ]);
        let scan = super::bwrap_option_positions(&argv, true);
        let recorded = recorded_options(&scan);
        assert_eq!(recorded, vec![(4, "--ro-bind")]);
        assert_eq!(scan.bwrap_dashdash, None);
    }

    #[test]
    fn r8_p2_3_scanner_unknown_option_halts_before_later_options() {
        // Conservative None arm: an unknown dash option ends the scan rather
        // than guessing its arity and reaching later known mount options.
        let argv = r8_os_words(&[
            "--die-with-parent",
            "--totally-unknown-r8",
            "--ro-bind",
            "/r8/src",
            "/r8/dst",
        ]);
        let scan = super::bwrap_option_positions(&argv, false);
        let indices: Vec<usize> = scan.options.iter().map(|(index, _)| *index).collect();
        assert_eq!(indices, vec![0]);
    }

    #[test]
    fn r8_p2_3_mask_rewrite_chooses_real_slot_before_echo_boundary() {
        // The legacy index-less rewrite must match the LEADING real
        // `--ro-bind` triple (the only one the scanner sees). The trailing
        // identical triple after the implicit `/bin/echo` is a workload
        // argument and must survive byte-for-byte; exactly one fd splice.
        let src = PathBuf::from("/r8-p2-3/mask-src");
        let dst = PathBuf::from("/r8-p2-3/mask-dst");
        let mut argv = r8_os_words(&[
            "--ro-bind",
            "/r8-p2-3/mask-src",
            "/r8-p2-3/mask-dst",
            "/bin/echo",
            "--ro-bind",
            "/r8-p2-3/mask-src",
            "/r8-p2-3/mask-dst",
        ]);
        super::rewrite_mask_slot_to_fd(&mut argv, &src, &dst, 42, false)
            .expect("the leading real --ro-bind slot must rewrite");
        let words = os_strings(&argv);
        assert_eq!(words[0], "--perms");
        assert_eq!(words[1], "0444");
        assert_eq!(words[2], "--ro-bind-data");
        assert_eq!(words[3], "42");
        assert_eq!(words[4], "/r8-p2-3/mask-dst");
        // Implicit command and the trailing workload decoy triple intact.
        assert_eq!(words[5], "/bin/echo");
        assert_eq!(words[6], "--ro-bind");
        assert_eq!(words[7], "/r8-p2-3/mask-src");
        assert_eq!(words[8], "/r8-p2-3/mask-dst");
        assert_eq!(
            words
                .iter()
                .filter(|w| w.as_str() == "--ro-bind-data")
                .count(),
            1
        );
        assert_eq!(
            words.iter().filter(|w| w.as_str() == "--ro-bind").count(),
            1,
            "only the trailing workload decoy --ro-bind may remain"
        );
    }

    #[test]
    fn r8_p2_3_mask_rewrite_stops_at_bare_assignment_boundary() {
        // Same guarantee with a bare `FOO=bar` boundary token.
        let src = PathBuf::from("/r8-p2-3/mask-src-2");
        let dst = PathBuf::from("/r8-p2-3/mask-dst-2");
        let mut argv = r8_os_words(&[
            "--ro-bind",
            "/r8-p2-3/mask-src-2",
            "/r8-p2-3/mask-dst-2",
            "FOO=bar",
            "--ro-bind",
            "/r8-p2-3/mask-src-2",
            "/r8-p2-3/mask-dst-2",
        ]);
        super::rewrite_mask_slot_to_fd(&mut argv, &src, &dst, 7, false)
            .expect("leading slot rewrites across the FOO=bar boundary");
        let words = os_strings(&argv);
        assert_eq!(words[2], "--ro-bind-data");
        assert_eq!(words[3], "7");
        assert_eq!(words[5], "FOO=bar");
        assert_eq!(words[6], "--ro-bind");
        assert_eq!(
            words
                .iter()
                .filter(|w| w.as_str() == "--ro-bind-data")
                .count(),
            1
        );
        assert_eq!(
            words.iter().filter(|w| w.as_str() == "--ro-bind").count(),
            1
        );
    }

    #[test]
    fn r8_p2_3_cargo_exception_ignores_trailing_bind_after_echo() {
        // Inference for a legacy (None flag) cargo dir sees only the leading
        // read-only `--ro-bind`; the trailing writable `--bind <same src>`
        // is a workload argument after the implicit `/bin/echo` and must not
        // flip the inference to fail-closed false.
        let src = "/r8-p2-3/cargo-bin-echo";
        let plan = ExecutionPlan {
            program: PathBuf::from("/usr/bin/bwrap"),
            argv: r8_os_words(&[
                "--ro-bind",
                src,
                "/opt/r8-cargo/bin",
                "/bin/echo",
                "--bind",
                src,
                "/workload/cargo-bin",
            ]),
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: vec![r8_legacy_cargo_dir(src)],
        };
        let dir = &plan.audited_dirs[0];
        assert!(
            plan.effective_cargo_exception(dir),
            "leading --ro-bind before /bin/echo grants the cargo exception; \
             the trailing workload --bind must be ignored"
        );
    }

    #[test]
    fn r8_p2_3_cargo_exception_ignores_trailing_bind_after_assignment() {
        // Same boundary via a bare `FOO=bar` token.
        let src = "/r8-p2-3/cargo-bin-env";
        let plan = ExecutionPlan {
            program: PathBuf::from("/usr/bin/bwrap"),
            argv: r8_os_words(&[
                "--ro-bind",
                src,
                "/opt/r8-cargo/bin",
                "FOO=bar",
                "--bind",
                src,
                "/workload/cargo-bin",
            ]),
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: vec![r8_legacy_cargo_dir(src)],
        };
        let dir = &plan.audited_dirs[0];
        assert!(
            plan.effective_cargo_exception(dir),
            "leading --ro-bind before FOO=bar grants the cargo exception; \
             the trailing workload --bind must be ignored"
        );
    }
}

#[cfg(all(test, unix))]
mod audit86_backend_tests {
    use super::*;
    use std::os::fd::AsRawFd;

    const TOKEN: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn p2_5_extra_inherited_fd_is_closed_before_exec() {
        let file = std::fs::File::open("/etc/hostname").expect("open fixture file");
        // `rustix::io::dup` is a safe `dup(2)` wrapper that does NOT set
        // O_CLOEXEC / FD_CLOEXEC, simulating an inherited non-stdio fd > 2.
        let inherited = rustix::io::dup(&file).expect("dup inherited fd");
        let raw_fd = inherited.as_raw_fd();
        assert!(raw_fd > 2, "duplicated fd must be > 2: {raw_fd}");

        let script = format!(
            "if [ -e /proc/self/fd/{raw_fd} ]; then echo FD_PRESENT; else echo FD_ABSENT; fi"
        );
        let plan = ExecutionPlan {
            program: PathBuf::from("/bin/sh"),
            argv: vec![OsString::from("-c"), OsString::from(script)],
            env: BTreeMap::new(),
            workdir: None,
            cgroup: None,
            notes: Vec::new(),
            pinned_mounts: Vec::new(),
            audited_dirs: Vec::new(),
        };
        let output = plan
            .prepare_launch()
            .expect("prepare_launch builds fd-guard trampoline")
            .output()
            .expect("run target child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "child must succeed: stdout={stdout:?} stderr={stderr:?}"
        );
        assert!(
            stdout.contains("FD_ABSENT") && !stdout.contains("FD_PRESENT"),
            "inherited fd {raw_fd} must be closed before exec: stdout={stdout:?} stderr={stderr:?}"
        );

        // The parent's own descriptor is still open (the closing happens in
        // the child trampoline, not in the parent process).
        rustix::io::fcntl_getfd(&inherited).expect("parent inherited fd stays valid");
    }

    #[test]
    fn p1_9_fdinfo_cloexec_distinguishes_rust_std_file_from_dup() {
        let file = std::fs::File::open("/etc/hostname").expect("open fixture file");
        let raw_fd = file.as_raw_fd();
        assert!(raw_fd > 2);
        assert!(
            fdinfo_has_cloexec(raw_fd),
            "Rust std File descriptors carry O_CLOEXEC"
        );
        let inherited = rustix::io::dup(&file).expect("dup inherited fd");
        assert!(
            !fdinfo_has_cloexec(inherited.as_raw_fd()),
            "bare dup(2) clears FD_CLOEXEC"
        );
    }

    #[test]
    fn p1_10_empty_program_emits_exec_err_sentinel_in_all_scripts() {
        let (interp, kind) = resolve_mask_trampoline().expect("a trusted interpreter exists");
        if kind == TrampolineKind::Perl {
            for script in [PERL_FD_GUARD_SCRIPT, PERL_TRAMPOLINE_SCRIPT] {
                let output = std::process::Command::new(&interp)
                    .arg("-e")
                    .arg(script)
                    .arg("")
                    .arg("0")
                    .arg("")
                    .arg(TOKEN)
                    .env_clear()
                    .output()
                    .expect("run Perl trampoline script");
                assert_eq!(
                    output.status.code(),
                    Some(127),
                    "empty prog must exit 127: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    String::from_utf8_lossy(&output.stderr)
                        .contains(&format!("SPAWN_TRAMPOLINE_EXEC_ERR={TOKEN}:2")),
                    "empty prog must emit the authenticated ENOENT sentinel: {:?}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        } else {
            let output = std::process::Command::new(&interp)
                .arg("-I")
                .arg("-S")
                .arg("-c")
                .arg(PYTHON_TRAMPOLINE_SCRIPT)
                .arg("")
                .arg("0")
                .arg("0")
                .arg("")
                .arg(TOKEN)
                .env_clear()
                .output()
                .expect("run Python trampoline script");
            assert_eq!(
                output.status.code(),
                Some(127),
                "empty prog must exit 127: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains(&format!("SPAWN_TRAMPOLINE_EXEC_ERR={TOKEN}:2")),
                "empty prog must emit the authenticated ENOENT sentinel: {:?}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        // Also exercise the Python mirror when available, independently of
        // which interpreter the resolver prefers.
        if let Some(python) = ["/usr/bin/python3", "/bin/python3"]
            .into_iter()
            .map(PathBuf::from)
            .find(|path| {
                std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.mode() & 0o111 != 0)
            })
        {
            let output = std::process::Command::new(&python)
                .arg("-I")
                .arg("-S")
                .arg("-c")
                .arg(PYTHON_TRAMPOLINE_SCRIPT)
                .arg("")
                .arg("0")
                .arg("0")
                .arg("")
                .arg(TOKEN)
                .env_clear()
                .output()
                .expect("run Python mirror script");
            assert_eq!(
                output.status.code(),
                Some(127),
                "Python empty prog exit 127: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains(&format!("SPAWN_TRAMPOLINE_EXEC_ERR={TOKEN}:2")),
                "Python mirror must emit authenticated sentinel: {:?}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
    #[test]
    fn audit116_p2_3_scripts_use_bounded_c_style_fd_loops_and_token_sentinels() {
        assert!(PERL_FD_GUARD_SCRIPT.contains("my $spawn_token = pop @ARGV;"));
        assert!(PERL_FD_GUARD_SCRIPT.contains("for (my $fd = 3; $fd < $spawn_max; $fd++)"));
        assert!(PERL_FD_GUARD_SCRIPT.contains("syscall(436, 3 + $spawn_k, 0xFFFFFFFF, 0)"));
        assert!(!PERL_FD_GUARD_SCRIPT.contains("$spawn_cap"));
        assert!(PERL_FD_GUARD_SCRIPT.contains("POSIX::close($fd)"));
        assert!(!PERL_FD_GUARD_SCRIPT.contains("3 .. $spawn_max"));
        assert!(PERL_FD_GUARD_SCRIPT.contains("SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source"));
        assert!(
            PERL_FD_GUARD_SCRIPT.contains("SPAWN_TRAMPOLINE_EXEC_ERR=$spawn_token:$spawn_errno")
        );
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("for (my $fd = 3; $fd < $spawn_max; $fd++)"));
        assert!(PERL_TRAMPOLINE_SCRIPT.contains("syscall(436, 3 + $k, 0xFFFFFFFF, 0)"));
        assert!(!PERL_TRAMPOLINE_SCRIPT.contains("$spawn_cap"));
        assert!(!PERL_TRAMPOLINE_SCRIPT.contains("3 .. $spawn_max"));
        assert!(
            PERL_TRAMPOLINE_SCRIPT.contains("SPAWN_TRAMPOLINE_FD_ERR=$spawn_token:no_fd_source")
        );
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("token = sys.argv.pop()"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("ctypes.c_long(436)"));
        assert!(!PYTHON_TRAMPOLINE_SCRIPT.contains("spawn_cap"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("spawn_max = soft"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("range(3, spawn_max)"));
        assert!(PYTHON_TRAMPOLINE_SCRIPT.contains("SPAWN_TRAMPOLINE_FD_ERR=%s:no_fd_source"));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn audit135_p1_8_no_proc_fallback_closes_fds_above_65536() {
        const HIGH_FD: u32 = 65_600;
        const LAUNCHER: &str = r#"import os, resource, sys
target = int(sys.argv[1])
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
want = target + 64
if hard != resource.RLIM_INFINITY and hard < want:
    want = hard
if want <= target:
    sys.stderr.write("NOFILE_HARD_TOO_LOW\n")
    sys.exit(86)
resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
fd = os.open("/etc/hostname", os.O_RDONLY)
os.dup2(fd, target, inheritable=True)
os.close(fd)
os.execvp(sys.argv[2], sys.argv[2:])
"#;
        let executable = |path: &Path| {
            std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.mode() & 0o111 != 0)
        };
        let Some(python) = ["/usr/bin/python3", "/bin/python3"]
            .into_iter()
            .map(PathBuf::from)
            .find(|path| executable(path))
        else {
            eprintln!("AUDIT135_P1_8_SKIP: no executable python3 launcher");
            return;
        };
        // Opening an fd >= 65537 requires a hard RLIMIT_NOFILE above HIGH_FD;
        // CI containers may cap the hard limit at 65536, where the scenario
        // cannot exist at all. Skip cleanly there (the production scripts
        // still honor whatever real limit the host exposes).
        let hard_nofile = rustix::process::getrlimit(rustix::process::Resource::Nofile).maximum;
        if hard_nofile.is_some_and(|maximum| maximum <= u64::from(HIGH_FD)) {
            eprintln!(
                "AUDIT135_P1_8_SKIP: hard RLIMIT_NOFILE {hard_nofile:?} cannot address fd {HIGH_FD}"
            );
            return;
        }
        let strip_proc = |script: &str| {
            script
                .replace("/proc/self/fd", "/nonexistent-audit135/proc/self/fd")
                .replace("/dev/fd", "/nonexistent-audit135/dev/fd")
        };
        let run = |interp: &Path, args: &[String]| {
            std::process::Command::new(&python)
                .arg("-c")
                .arg(LAUNCHER)
                .arg(HIGH_FD.to_string())
                .arg(interp)
                .args(args)
                .output()
                .expect("run high-fd fallback launcher")
        };
        let check = |label: &str, output: std::process::Output, expect_keep: bool| {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "{label} must succeed: stdout={stdout:?} stderr={stderr:?}"
            );
            assert!(
                stdout.contains("HIGH_ABSENT") && !stdout.contains("HIGH_PRESENT"),
                "{label}: inherited fd {HIGH_FD} leaked: stdout={stdout:?} stderr={stderr:?}"
            );
            if expect_keep {
                assert!(
                    stdout.contains("KEEP_PRESENT") && !stdout.contains("KEEP_ABSENT"),
                    "{label}: kept mask fd 3 must stay open: stdout={stdout:?} stderr={stderr:?}"
                );
            }
        };
        let high_probe = format!(
            "if [ -e /proc/self/fd/{HIGH_FD} ]; then echo HIGH_PRESENT; else echo HIGH_ABSENT; fi"
        );
        let keep_probe = format!(
            "{high_probe}; if [ -e /proc/self/fd/3 ]; then echo KEEP_PRESENT; else echo KEEP_ABSENT; fi"
        );
        if let Some(perl) = ["/usr/bin/perl", "/bin/perl"]
            .into_iter()
            .map(PathBuf::from)
            .find(|path| executable(path))
        {
            let guard_args = vec![
                "-e".to_string(),
                strip_proc(PERL_FD_GUARD_SCRIPT),
                String::new(),
                "0".to_string(),
                "/bin/sh".to_string(),
                "-c".to_string(),
                high_probe.clone(),
                TOKEN.to_string(),
            ];
            check(
                "Perl fd-guard no-/proc fallback",
                run(&perl, &guard_args),
                false,
            );
            let trampoline_args = vec![
                "-e".to_string(),
                strip_proc(PERL_TRAMPOLINE_SCRIPT),
                String::new(),
                "1".to_string(),
                "/bin/sh".to_string(),
                "-c".to_string(),
                keep_probe.clone(),
                TOKEN.to_string(),
            ];
            check(
                "Perl trampoline no-/proc fallback",
                run(&perl, &trampoline_args),
                true,
            );
        }
        let python_args = vec![
            "-I".to_string(),
            "-S".to_string(),
            "-c".to_string(),
            strip_proc(PYTHON_TRAMPOLINE_SCRIPT),
            String::new(),
            "1".to_string(),
            "0".to_string(),
            "/bin/sh".to_string(),
            "-c".to_string(),
            keep_probe,
            TOKEN.to_string(),
        ];
        check(
            "Python trampoline no-/proc fallback",
            run(&python, &python_args),
            true,
        );
    }

    #[test]
    fn audit116_p1_7_tokens_are_per_launch_random_and_not_forwarded() {
        let file = std::fs::File::open("/etc/hostname").expect("open fixture file");
        let inherited = rustix::io::dup(&file).expect("dup inherited fd");
        assert!(inherited.as_raw_fd() > 2);
        let argv = vec![
            OsString::from("-c"),
            OsString::from("printf '%s\\n' \"$@\""),
            OsString::from("sh"),
            OsString::from("a"),
            OsString::from("b"),
        ];
        let env = BTreeMap::new();
        let guarded_one =
            crate::backend::build_fd_guarded_command(Path::new("/bin/sh"), &argv, &env)
                .expect("build fd-guarded command");
        let token_one = guarded_one
            .trampoline_token()
            .expect("inherited fd selects trampoline")
            .to_owned();
        assert_eq!(token_one.len(), 32);
        assert!(token_one.chars().all(|ch| ch.is_ascii_hexdigit()));
        let output = guarded_one
            .into_command()
            .output()
            .expect("run fd-guarded command");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "a\nb\n",
            "per-launch token must not be forwarded to the target"
        );
        let guarded_two =
            crate::backend::build_fd_guarded_command(Path::new("/bin/sh"), &argv, &env)
                .expect("build second fd-guarded command");
        let token_two = guarded_two
            .trampoline_token()
            .expect("inherited fd selects trampoline");
        assert_ne!(token_one, token_two, "tokens must be fresh per launch");
        drop(inherited);
    }

    #[test]
    fn audit150_p2_3_python_trampoline_fails_closed_on_rlim_infinity() {
        const TOKEN: &str = "fedcba9876543210fedcba9876543210";

        assert!(
            !PYTHON_TRAMPOLINE_SCRIPT.contains("1048576"),
            "Python trampoline must not clamp RLIM_INFINITY to 1048576"
        );
        let python = [Path::new("/usr/bin/python3"), Path::new("/bin/python3")]
            .into_iter()
            .find(|p| p.is_file())
            .expect("python3 required for trampoline unit test");

        // Force the fallback path (no /proc/self/fd, no /dev/fd, close_range
        // unavailable) and simulate RLIM_INFINITY and soft <= 0.
        for (label, rlimit_expr) in [
            (
                "rlim_infinity",
                "(resource.RLIM_INFINITY, resource.RLIM_INFINITY)",
            ),
            ("soft_zero", "(0, 0)"),
        ] {
            let patched = PYTHON_TRAMPOLINE_SCRIPT
                .replace("/proc/self/fd", "/nonexistent-audit150/proc/self/fd")
                .replace("/dev/fd", "/nonexistent-audit150/dev/fd")
                .replace("sys.platform.startswith(\"linux\")", "False")
                .replace("resource.getrlimit(resource.RLIMIT_NOFILE)", rlimit_expr);
            let output = std::process::Command::new(python)
                .args(["-I", "-S", "-c", &patched, "", "0", "0", "/bin/true", TOKEN])
                .output()
                .expect("spawn python3 trampoline test");
            assert_eq!(
                output.status.code(),
                Some(126),
                "{label}: expected fail-closed exit 126, stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(&format!("SPAWN_TRAMPOLINE_FD_ERR={TOKEN}:no_fd_source")),
                "{label}: expected no_fd_source sentinel, got: {stderr}"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn audit158_p1_2_perl_trampolines_skip_opendir_fd_and_close_many_inherited_fds() {
        const COUNT: u32 = 1600;
        const LAUNCHER: &str = r#"import os, resource, sys
count = int(sys.argv[1])
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
want = count + 128
if hard != resource.RLIM_INFINITY and hard < want:
    want = hard
if soft < want:
    resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
base = os.open("/dev/null", os.O_RDONLY)
for target in range(20, 20 + count):
    os.dup2(base, target, inheritable=True)
os.close(base)
os.execvp(sys.argv[2], sys.argv[2:])
"#;

        assert_eq!(
            PERL_FD_GUARD_SCRIPT
                .matches("my $spawn_dir_fd = fileno($spawn_dh);")
                .count(),
            2,
            "PERL_FD_GUARD_SCRIPT must capture $spawn_dir_fd in both /proc/self/fd and /dev/fd loops"
        );
        assert_eq!(
            PERL_TRAMPOLINE_SCRIPT
                .matches("my $spawn_dir_fd = fileno($spawn_dh);")
                .count(),
            2,
            "PERL_TRAMPOLINE_SCRIPT must capture $spawn_dir_fd in both /proc/self/fd and /dev/fd loops"
        );

        let executable = |path: &Path| {
            std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.mode() & 0o111 != 0)
        };
        let Some(perl) = ["/usr/bin/perl", "/bin/perl"]
            .into_iter()
            .map(PathBuf::from)
            .find(|path| executable(path))
        else {
            return;
        };
        let Some(python) = ["/usr/bin/python3", "/bin/python3"]
            .into_iter()
            .map(PathBuf::from)
            .find(|path| executable(path))
        else {
            return;
        };

        // Open 1600 inheritable fds (spanning multiple getdents64 buffers on
        // Linux so self-closing the opendir fd would abort readdir early and
        // leak hundreds of fds!) and assert the exec'd child observes zero
        // leaked fds above the kept window.
        let hard_nofile = rustix::process::getrlimit(rustix::process::Resource::Nofile).maximum;
        if hard_nofile.is_some_and(|maximum| maximum <= u64::from(COUNT + 64)) {
            return;
        }
        let child_probe = "import os; fds = sorted(int(x) for x in os.listdir('/proc/self/fd') if x.isdigit() and int(x) > 2); print(','.join(str(x) for x in fds))";

        for (label, script, k, expected_min_kept) in [
            ("PERL_FD_GUARD_SCRIPT", PERL_FD_GUARD_SCRIPT, "0", None),
            (
                "PERL_TRAMPOLINE_SCRIPT",
                PERL_TRAMPOLINE_SCRIPT,
                "1",
                Some(3),
            ),
        ] {
            let output = std::process::Command::new(&python)
                .arg("-c")
                .arg(LAUNCHER)
                .arg(COUNT.to_string())
                .arg(&perl)
                .arg("-e")
                .arg(script)
                .arg("")
                .arg(k)
                .arg(&python)
                .arg("-c")
                .arg(child_probe)
                .arg(TOKEN)
                .output()
                .expect("run multi-fd Perl trampoline probe");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "{label} failed: stdout={stdout:?} stderr={stderr:?}"
            );
            let open_fds: Vec<i32> = stdout
                .trim()
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse::<i32>().expect("numeric fd"))
                .collect();
            // os.listdir('/proc/self/fd') opens 1 transient dirfd inside python;
            // none of the 1600 inherited fds (20..1620) may remain open!
            let leaked: Vec<i32> = open_fds
                .iter()
                .copied()
                .filter(|&fd| (20..20 + COUNT.cast_signed()).contains(&fd))
                .collect();
            assert!(
                leaked.is_empty(),
                "{label} leaked {} inherited fds (first few: {:?})",
                leaked.len(),
                &leaked[..leaked.len().min(10)]
            );
            if let Some(kept) = expected_min_kept {
                assert!(
                    open_fds.contains(&kept),
                    "{label} must preserve kept mask fd {kept}: open_fds={open_fds:?}"
                );
            }
        }
    }

    #[test]
    fn audit158_p2_7_python_trampoline_catches_dev_null_open_oserror() {
        let Some(python) = [Path::new("/usr/bin/python3"), Path::new("/bin/python3")]
            .into_iter()
            .find(|p| p.is_file())
        else {
            return;
        };
        let patched = PYTHON_TRAMPOLINE_SCRIPT.replace(
            "os.open(\"/dev/null\", os.O_RDONLY)",
            "os.open(\"/nonexistent-audit158/dev/null\", os.O_RDONLY)",
        );
        let output = std::process::Command::new(python)
            .args(["-I", "-S", "-c", &patched, "", "1", "0", "/bin/true", TOKEN])
            .output()
            .expect("spawn python3 trampoline open-error test");
        assert_eq!(
            output.status.code(),
            Some(126),
            "os.open OSError must emit exit 126 (not Python traceback exit 1): stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(&format!("SPAWN_TRAMPOLINE_FD_ERR={TOKEN}:no_fd_source")),
            "expected authenticated no_fd_source sentinel, got: {stderr}"
        );
    }
}
