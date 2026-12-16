# spawn-gate

**Standalone black-box gate engine, AST static checker & sandbox planner for Spawn (release-binary decoupled)**

`spawn-gate` is the extracted, zero-coupling Rust workspace that powers the
Spawn delivery gate:

- **`spawn-gate`** — the black-box gate engine CLI and library: protected-path
  policy evaluation, touched-file static checks, deterministic SHA-256 base
  cache keys, the red-before-green scenario runner with a startup-ack/FIFO
  protocol, v1 JSON verdicts, failure classification, and a declarative
  pipeline IR with a plugin registry and trust floor.
- **`spawn-check`** — the AST static checker CLI and library: vacuous-test
  detection, lint-smuggling audits, core-purity ratchets, Cargo manifest
  structural audits, and pure-move refactor verification (the Rust successor of
  the old shell/Python gate checks).
- **`spawn-sandbox`** — the sandbox planning library: unified `SandboxProfile`
  construction, the eight-root canonical FHS audit with fail-closed
  unreadable-directory handling, bwrap argv planning and a real framed
  execution backend (ack FIFO / FD 3 / drain / deadline), cgroups v2 limits,
  and a microVM backend seam.

The three crates were extracted from the
[`thinkseek/spawn`](https://github.com/thinkseek/spawn) monorepo at commit
[`89ee55141`](https://github.com/thinkseek/spawn/commit/89ee55141) and now
build, test, and release as a standalone workspace with **no dependency on
`spawn-cli`, `spawn-node`, the web app, or any other Spawn component**.

- Workspace: Rust 1.95.0 (pinned in `rust-toolchain.toml`), edition 2024
- `#![forbid(unsafe_code)]` in every crate; workspace Clippy runs with
  `-D warnings` under `all` + `pedantic`
- Test suite: **868 tests, 0 failures, 0 ignored** — the 864 frozen test
  names preserved verbatim from the monorepo extraction (the 19-slice
  inventory oracle, `comm -23` empty) plus four controlled host-portability
  teeth added while making the baseline host-pollution failures
  deterministic: the synthetic-FHS pollution predicate in two suites, the
  `bwrap` uid-map runtime probe and the systemd 237/255 scope-announcement
  wording. The exact tally is green on N252 (Debian 10 / glibc 2.28 with
  Rust 1.95) and on the Linux x86_64 and aarch64 CI runners.

## Prebuilt binaries

Every [GitHub Release](https://github.com/thinkseek/spawn-gate/releases) ships
six binaries (four **statically linked musl** Linux binaries plus two native
Apple Silicon macOS binaries) and one unified checksum file. The musl-static
linkage means the Linux assets do not depend on the host glibc and run on
Debian 10 (glibc 2.28) and newer distributions alike — including the N252
verification host used during extraction:

| Asset | Runner / target | Binary format |
| --- | --- | --- |
| `spawn-gate-linux-x86_64` | `ubuntu-24.04`, `x86_64-unknown-linux-musl` | static-pie ELF, no `PT_INTERP` |
| `spawn-check-linux-x86_64` | `ubuntu-24.04`, `x86_64-unknown-linux-musl` | static-pie ELF, no `PT_INTERP` |
| `spawn-gate-linux-aarch64` | `ubuntu-24.04-arm`, `aarch64-unknown-linux-musl` | statically linked ELF |
| `spawn-check-linux-aarch64` | `ubuntu-24.04-arm`, `aarch64-unknown-linux-musl` | statically linked ELF |
| `spawn-gate-darwin-arm64` | `macos-14`, `aarch64-apple-darwin` | Mach-O 64-bit arm64 |
| `spawn-check-darwin-arm64` | `macos-14`, `aarch64-apple-darwin` | Mach-O 64-bit arm64 |
| `SHA256SUMS` | SHA-256 of all six binaries | |

Verify a download:

```sh
curl -fsSLO https://github.com/thinkseek/spawn-gate/releases/download/v0.1.1/SHA256SUMS
curl -fsSLO https://github.com/thinkseek/spawn-gate/releases/download/v0.1.1/spawn-gate-linux-x86_64
curl -fsSLO https://github.com/thinkseek/spawn-gate/releases/download/v0.1.1/spawn-check-linux-x86_64
sha256sum -c SHA256SUMS
chmod +x spawn-gate-linux-x86_64 spawn-check-linux-x86_64
./spawn-gate-linux-x86_64 --help
```

The release binaries are built natively on the two `ubuntu-24.04` runners
against musl (`musl-tools`, with `RUSTFLAGS="-C target-feature=+crt-static"`).
CI asserts with `file` and `readelf` that every asset is in the static
linkage family (`statically linked` or `static-pie linked`) and carries no
`PT_INTERP`; the release job repeats the check on the downloaded artifacts
before writing `SHA256SUMS`. Because musl is linked statically, the binaries
execute on Debian 10 / glibc 2.28 (the N252 extraction host) as well as on
current Debian/Ubuntu/RHEL-family hosts; after each release the published
x86_64 asset is downloaded on N252, checksum-verified and run with `--help`
as the final compatibility proof. Building from source with the pinned
Rust 1.95 toolchain on a glibc host also works — the workspace has no C or
native-sys dependencies. The sandbox planner emits
[`bubblewrap`](https://github.com/containers/bubblewrap) (`bwrap`) argv;
install `bubblewrap` (and `uidmap` for unprivileged user namespaces) on the
host where gate scenarios actually execute. Planning and static checking do
not require `bwrap`.

## Build from source

```sh
# Rust 1.95.0 with rustfmt + clippy (rust-toolchain.toml pins the channel)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

git clone https://github.com/thinkseek/spawn-gate.git
cd spawn-gate

cargo build --release --locked --bin spawn-gate --bin spawn-check
./target/release/spawn-gate --help
./target/release/spawn-check --help
```

Optional host dependency for the real-bwrap integration tests and for running
sandboxed scenarios:

```sh
sudo apt-get install -y bubblewrap uidmap   # Debian/Ubuntu
```

## Test and quality gates

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

The suite is host-independent: sandbox tests build controlled synthetic FHS
trees under unique temporary directories (the eight canonical roots
`/usr /bin /sbin /lib /lib64 /lib32 /libx32 /etc` are represented as empty
controlled roots) instead of auditing the host's real `/etc` and `/usr`. A
dedicated tooth creates a searchable-but-unreadable `0111` directory inside
the synthetic `/etc` and asserts the planner fails closed with a permission
error naming the path. The execution-layer tests drive the real Rust
ack/FIFO/FD-3/stream/deadline machinery through a `bwrap` argv-framing stub,
while separate tests invoke the real installed `bwrap` end-to-end.

## `spawn-gate` command reference

`spawn-gate --help` prints the authoritative usage. All subcommands are
stable surface area carried over from the Spawn gate:

| Subcommand | Purpose |
| --- | --- |
| `static-check` | Run the touched-entry static stage (`--stage all\|paths\|build-keys\|lints-and-tests`) over a changed-NUL list, diff/TSV, protected paths and candidate tree. |
| `check-protected <protected-file> <changed-path>...` | Evaluate changed paths against protected-path rules; exit non-zero on violation. |
| `check-protected-stdin <protected-file>` | Same policy, changed paths read from stdin (NUL/newline framed). |
| `audit-rust [--crate-root <dir>] <file.rs>...` | Run the `spawn-check` lint/test audits on Rust files. |
| `audit-touched <touched-diff-or-tsv-file> <candidate-dir>` | Parse a raw `git diff -U0` or touched TSV and audit only touched Rust entries. |
| `cache-key` | Deterministic SHA-256 base cache key for a gate scenario (`--base/--scenario-name/--scenario-file`, plus shell-objective and shell-listing modes). |
| `emit-verdict <accepted\|rejected\|host-fault\|main-red\|cannot-judge\|no-room>` | Emit the v1 JSON verdict with the exact exit-code contract. |
| `classify-failures <new\|crashed\|names\|shared>` | Classify red outputs into main-red / crash / shared-failure buckets. |
| `load-sensitive-record` | Record a sensitive timing sample (scenario/runs/base/solo/commas). |
| `run --spec <file\|-> [--verdict-out <path>]` | Execute a declarative `RunSpec`: static stage + sandboxed scenarios + verdict. |
| `plan-sandbox <gate-build\|gate-scenario> <workdir> <host-home> [approved-toolchain-path...]` | Print the planned `bwrap` argv/execution plan as JSON for inspection. |
| `pipeline-plan --ir <pipeline.json\|gate.toml> \| --manifest <gate.toml> [...]` | Parse/validate a gate pipeline IR or `gate.toml` manifest and produce a deterministic plan. |
| `pipeline-run --ir <pipeline.json\|gate.toml> \| --manifest <gate.toml> [...]` | Execute the pipeline with plugin registry, trust-floor validation and stage records. |
| `verify [--manifest <gate.toml>] [--profile <name>] [--git-base <ref> \| --changed <file> \| --changed-nul <file> \| --all] [--only <id1,id2>] [--dry-run] [--json]` | Ergonomic local/CI verification runner for `gate.toml` with git-diff change detection, wave-by-wave dry-run output, and a concise per-stage ledger. |

### Declarative `gate.toml` & `spawn-gate verify`

Projects can declare verification DAGs directly in `gate.toml` (`schema = "spawn.gate.v1"`), which compiles straight into the canonical `GatePipelineIr`:

```toml
schema = "spawn.gate.v1"
pipeline = "my-repo"
default_profile = "quick"

[[stage]]
id = "fmt"
kind = "static_audit"
cmd = ["cargo", "fmt", "--all", "--", "--check"]

[[stage]]
id = "clippy"
kind = "build"
depends_on = ["fmt"]
when_changed = ["crates/**", "Cargo.toml"]
cmd = ["cargo", "clippy", "--workspace", "--all-targets", "--locked", "--", "-D", "warnings"]
```

Run `spawn-gate verify --git-base origin/main --dry-run` to preview waves and change-triggered skips, or `spawn-gate verify --git-base origin/main` to execute stages in parallel waves with a timing ledger on `stderr` (add `--json` for structured `PipelineRunOutcome` JSON on `stdout`). Strict `pipeline-plan` and `pipeline-run` also accept `--manifest <gate.toml>` (or auto-detect `.toml` via `--ir`) under `PlatformTrustFloor::secure_default()`.

Exit codes for verdicts are part of the contract (`EXIT_OK`,
`EXIT_BASE_DISAGREES`, `EXIT_HOST_FAULT`, `EXIT_NO_ROOM`, …) and are covered by
`tests/verdict_schema.rs` and `tests/emit_verdict_cli.rs`.

## `spawn-check` command reference

```
spawn-check audit-tests   [--touched <s-e,s-e>] <file.rs>...
spawn-check audit-lints   [--mode root|submodule] [--allow-submodule] <file.rs>...
spawn-check audit-core    <spawn-core-src-dir>...
spawn-check audit-manifests <Cargo.toml>...
spawn-check move-check    [-C <repo>] [--allow <path>]... <base> <head> <source>
```

- `audit-tests` flags vacuous/assertion-free and ignored tests, with optional
  touched line ranges.
- `audit-lints` detects lint-attribute smuggling (`#![allow(...)]` at crate
  roots, targeted `allow` on forbidden lints) in root/submodule mode.
- `audit-core` ratchets the Spawn core purity baseline (no `std::net`,
  `Instant::now`, `SystemTime::now`, filesystem escape hatches in the pinned
  boundary sites) with a fail-closed ratchet-tightness test.
- `audit-manifests` structurally audits `Cargo.toml` files (dotted keys,
  inline tables, exact spans) with the `toml` parser only.
- `move-check` verifies a pure-move refactor between two git revisions using
  raw diffs and `ls-tree` mode maps, including tree-mode and rename checks.

## Crate layout

```
crates/
  spawn-gate/       # gate engine + CLI (binary: spawn-gate)
    src/            # cache, protected policy, static stage, runner/ack,
                    # verdict, failures, run_spec, framework (IR/DAG/plugin/policy/trust)
    tests/          # CLI contract, wiring (synthetic FHS + bwrap stub),
                    # pipeline framework, verdict, parity suites
  spawn-check/      # AST checker + CLI (binary: spawn-check)
    src/            # syn-based audits, invariants, lints, tests_audit,
                    # move_check, trusted_git
    tests/           # static_checks.rs acceptance matrix
  spawn-sandbox/    # sandbox planner library (no binary)
    src/            # profile, bwrap backend, backend trait, isolation, limits, microvm
    tests/          # sandbox_plans.rs plan/audit/real-bwrap matrix
```

## Security model

- All three crates set `unsafe_code = "forbid"` at the workspace lint level;
  the only FD-pinning primitive (`O_NOFOLLOW` mask binding) goes through the
  safe `rustix` wrapper.
- Sandbox plans use `--clearenv` plus an explicit allow-list of `--setenv`
  pairs; workloads run under a dedicated `HOME`/`TMPDIR` with tmpfs shields
  over `/tmp`, `/var/tmp`, `/run`, `/var/run` and the home directory.
- The FHS audit walks the eight canonical root trees before planning binds;
  a directory that is searchable but unreadable fails closed rather than
  silently weakening the audit. Canonical same-path read-only binds of the
  eight roots are the single narrow exemption shape, pinned by predicate
  unit tests.
- Scenario startup uses a private `0700` ack directory, a FIFO and a
  64-hex-char token; the wrapper opens the scenario on FD 3 and the runner
  enforces an inflight deadline, killing and draining a non-acking wrapper.
- The release workflow builds both architectures from the pinned toolchain
  and verifies the unified `SHA256SUMS` with `sha256sum -c` before/while
  publishing.

## CI / Release

- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — fmt, clippy
  (`-D warnings`), full `cargo test --workspace --locked` on
  `ubuntu-24.04`, plus static musl release builds for
  `x86_64-unknown-linux-musl` (x86_64 runner) and
  `aarch64-unknown-linux-musl` (`ubuntu-24.04-arm`, native), each gated by
  `file`/`readelf` static-link assertions.
- [`.github/workflows/release.yml`](.github/workflows/release.yml) — on
  `v*` tags (and via `workflow_dispatch` for pre-tag validation), a 2-runner
  musl matrix builds and static-checks the four binaries; a final release job
  re-checks ELF linkage, assembles the unified `SHA256SUMS`, runs
  `sha256sum -c`, and creates the GitHub Release with exactly the five assets.

## License & attribution

Licensed under the Apache License, Version 2.0
([LICENSE](LICENSE)). This standalone repository is a lossless extraction of
the three gate crates from [`thinkseek/spawn`](https://github.com/thinkseek/spawn)
at `89ee55141`; the original module documentation and Spawn issue references
(`#385`, `#386`, `#388`, …) are preserved in the source.
