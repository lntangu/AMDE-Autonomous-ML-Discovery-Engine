# AMDE V8 — Installation, Profiles & CLI Guide

Official unified repository: **`lntangu/AMDE-Autonomous-ML-Discovery-Engine`** (public).

Three logical product profiles (`classic`, `aim`, `full`) share one unified codebase and optional native `amde-v75-core` (`cp310-abi3`).

> **Packaging Transparency (V8.0.0):** Root `amde-automl==8.0.0` is **stdlib-first (`dependencies = []`)**. Install `amde-automl[v8-classic]==8.0.0`, `[v8-aim]`, or `[v8-full]` cleanly (upgrade `pip` first on Python 3.12.10); optional `[gbdt]` / `[v7-compat]` / `[anmc-*]` extras are explicit opt-in only. See [`docs/GETTING_STARTED_V8.md`](../GETTING_STARTED_V8.md).

## Supported Environments

| Platform | Python | Status | Hard RAM Cap |
|---|---|---|---|
| Linux x86_64 | 3.10, 3.12, 3.14 (3.11/3.13 on `AMDE CI`) | CI-verified | Delegated systemd cgroup v2 (`ENFORCED`); unprivileged POSIX reports `MONITORED` |
| Windows x86_64 | 3.12 (3.10–3.14 on `AMDE CI`) | CI-verified | Physical RSS `UNSUPPORTED`; opt-in commit-charge containment via `allow_win32_commit_limit=True` (`ENFORCED_COMMIT_ONLY`, `limit_kind="win32_job_commit_bytes"`, see [WINDOWS_JOB_OBJECT_DESIGN.md](../architecture/WINDOWS_JOB_OBJECT_DESIGN.md)) |
| macOS ARM64 | 3.12 | CI-verified | `UNSUPPORTED` |

## Build & Install From Wheel (Offline-Capable)

```bash
# Build wheel from checkout:
python3 -m pip wheel --no-deps --no-build-isolation -w dist/ .

# Install wheel (offline, without re-downloading optional dependencies):
python3 -m pip install --no-deps dist/amde_automl-8.0.0-*.whl
```

Optional read-only AGKTI knowledge package (`vendor/agkti_eng_pkg_v1.1.0`, ~776 KB) is **not** copied into the wheel. Pass `--agkti <path>` when running from a repository checkout or with an external copy. Note that the wheel is ~`1.40 MB`. A clean-checkout source distribution (`sdist` `.tar.gz`) is ~`1.8 MB`; building from a dirty checkout with an untracked `rust/amde_v75_core/target/` directory inflates the tarball to ~`80.7 MB` because frozen `MANIFEST.in:5-6` runs `graft rust` + `prune rust/target` without pruning `rust/amde_v75_core/target/` (`evidence/` and `vendor/` contribute `0` entries to `SOURCES.txt`). Always pass `CARGO_TARGET_DIR=/tmp/...` when building from source or build `sdist` from a clean detached worktree.

> **Versioning Note (V8.0.0):** Root distribution metadata `amde-automl` and `amde_v8.__version__` are `"8.0.0"`; `amde.__version__` remains `"7.1.1"` for V7.1.1 backward compatibility. Immutable V7.1.1 `SHA256SUMS.txt` stays byte-identical.

## Quickstart CLI Commands (`amde-v8`)

Every command emits deterministic JSON by default (pass `--human` for compact output) and returns exit code `2` with structured `{"error", "message", "hint"}` on invalid inputs (no raw tracebacks).

```bash
# 1. Inspect runtime & environment
amde-v8 info --human
amde-v8 doctor --agkti vendor/agkti_eng_pkg_v1.1.0
amde-v8 profile list
amde-v8 capabilities --profile classic
amde-v8 domain list
amde-v8 domain validate
amde-v8 modality list

# 2. Run verified discovery on your own CSV dataset (stdlib CSV loader, no pandas needed)
amde-v8 discover \
  --csv my_data.csv \
  --target label \
  --task classification \
  --out ./out_run \
  --engine pipeline \
  --budget 4

# 3. Independently verify the saved CAS plan, report, WAL ledger, AND VerificationReceipt
amde-v8 replay --ws ./out_run --bundle <report_artifact_sha256>

# 4. Run adaptive ensemble + calibration engine (default: governed_deterministic)
amde-v8 discover \
  --csv my_data.csv \
  --target label \
  --task classification \
  --out ./out_adaptive \
  --engine adaptive

# 4b. Opt-in extreme_performance profile (broader search, fold-local feature evolution,
#     cross-fitted nested stacking, strict verification preserved; adaptive engine only)
amde-v8 discover \
  --csv my_data.csv \
  --target label \
  --task classification \
  --out ./out_extreme \
  --engine adaptive \
  --execution-profile extreme_performance \
  --pruning-policy delayed \
  --time-budget-s 60

# 4c. Inspect local and optional external distributed backends (honest qualification status)
amde-v8 distributed-status

# 5. Built-in synthetic slices (numeric optimization, scientific hypotheses, tabular)
amde-v8 slice1 run --out ./out_s1 --budget 4
amde-v8 slice2 run --out ./out_s2 --budget 18
amde-v8 slice3 run --out ./out_s3 --seeds 10

# 6. Governance, benchmarks, and failure memory
amde-v8 failure-frontier list
amde-v8 kaggle checklist
amde-v8 evidence --agkti vendor/agkti_eng_pkg_v1.1.0
amde-v8 benchmark-audit --evidence-dir evidence/
amde-v8 compute-plan
```

## Troubleshooting

- **`agkti_package_verified: false` / `aim_ultra_ga_verified: false` in wheel-only installs:** Expected when running outside a Git checkout without `--agkti <path>`. `doctor` includes explicit `notes` explaining each optional anchor.
- **`native_contract: "python_reference"`:** Optional Rust native core absent; V8 automatically uses the pure-Python `v75-fp64-exact-v1` reference.
- **`memory_limit_enforced: false`:** Expected without delegated Linux cgroup v2 hard limits (`RLIMIT_AS` caps virtual address space, not physical RSS).
- **`replay --ws <dir>` returns `FileNotFoundError`:** Expected when `<dir>` does not exist or lacks `ledger.sqlite3` / `world_model.sqlite3` (never silently creates an empty ghost workspace). For `discover` / `slice1` bundles, pass `--bundle <report_artifact_sha256>`.
