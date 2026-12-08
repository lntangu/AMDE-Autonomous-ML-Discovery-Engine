# AMDE Championship Arena — Official Sandboxed Runner Architecture

- **Protocol Version:** `1.0.0`
- **Audit Date:** `2026-12-08`
- **Current Host Sandbox Status:** Docker CLI installed (`docker_binary_found: true`), **Docker daemon inactive on both WSL (`daemon unavailable`) and Windows (`pipe/dockerDesktopLinuxEngine` not running)**. Therefore, **third-party untrusted submissions MUST NOT run locally as official entrants today.**

## 1. Four-Tier Result Isolation Model

| Result Bucket & Enum | Directory | Sandbox Requirement | Eligibility |
|---|---|---|---|
| **Local Smoke (`SMOKE_NON_OFFICIAL`)** | `results/arena/community/` | In-process or spawn subprocess with secret scrubbing | Smoke & CI regression only; **never** enters official standings. |
| **Community / Local (`UNSANDBOXED_LOCAL_NON_OFFICIAL`)** | `results/arena/community/` | Host Python subprocess with env scrubbing (`scrub_environment`) | Community inspection only; **never** promoted to official rankings. |
| **Single-Host Reference (`WINDOWS_P2000_LOCAL_REFERENCE`)** | `results/arena/reference/` | Recorded host telemetry fixture | Reference hardware calibration baseline only (`USER_SUPPLIED_LOCAL_REFERENCE_SINGLE_HOST`). |
| **Official (`OFFICIAL_SANDBOXED`)** | `results/arena/official/` | Ephemeral hardened container per task/entrant (`build_hardened_docker_command`) | **Sole source** accepted into `official_championships` standings. |

## 2. Official Container Sandbox Contract (`runners/container_runner.py`)

Every official execution MUST run inside an isolated container built with at minimum:

1. **Isolated Ephemeral Container & Non-Root Execution:**
   - `--rm --init --user <unprivileged_uid>:<unprivileged_gid>` with no shared host PID/IPC namespaces and fresh container per `(entrant_id, task_id, seed)` or strictly read-only shared image.
2. **Zero Network Egress by Default (`--network=none`):**
   - Prevents data exfiltration, downloading test labels, or calling unlogged external model APIs.
   - Exception: `llm_assisted_standardized` and `llm_assisted_byom` tracks route LLM calls solely through a metered referee proxy outside the evaluation container that records every `prompt_tokens`, `completion_tokens`, latency, and estimated USD cost into `LLMCostRecord`, while the optimizer/scoring step itself runs offline with `--network=none`.
3. **Immutable Root Filesystem & Explicit Resource Caps:**
   - `--read-only --cap-drop=ALL --security-opt=no-new-privileges`
   - Bounded ephemeral writable scratch: `--tmpfs /tmp:rw,noexec,nosuid,size=256m`
   - Deterministic CPU & RAM enforcement: `--cpus=<budget_cores>`, `--memory=<budget_mb>m`, `--memory-swap=<budget_mb>m` (disables swap evasion), `--pids-limit=64` (blocks fork bombs).
   - Fixed single-thread BLAS variables (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) for CPU-only tracks plus secret scrubbing via `scrub_environment`.
4. **GPU Allocation Policy:**
   - CPU-only (`cpu_only`) and GPU-supported (`gpu_supported`) tracks remain strictly separated.
   - GPU tracks allocate an exclusive single device (`--gpus device=<id>`), pin VRAM ceiling in `hardware.json`, capture CUDA compute capability and driver version, and block cross-entrant GPU sharing.
5. **Hard Timeouts & Clean Process Termination:**
   - Every task enforces hard wall-clock limits (container `--stop-timeout` + supervisor kill) so timed-out entrants receive `status="timeout"` and bottom rank rather than stalling or being silently excluded.
6. **Immutable Task Manifests & Sealed Evaluation Data:**
   - Datasets, train/val/test index partitions, and `SealedOODSuite` holdouts are pre-staged read-only (`-v <workspace_ro>:/workspace:ro`) with pinned SHA-256 digests (`DatasetProvenance`).
   - Competitors receive only `X_train/y_train/X_val/y_val` inside the container (never raw holdout indices or sealed OOD generators prior to freeze).
7. **Independent Verification Gate:**
   - The host referee runs `verify_run_bundle()` outside the entrant container: checks all 6 required bundle files (`manifest.json`, `results.json`, `results.csv`, `hardware.json`, `evaluation.log`, `SHA256SUMS.txt`), validates strict RFC 8259 JSON (`allow_nan=False`), verifies every SHA-256 digest, and requires matching `bucket == "official"` plus `officiality == "OFFICIAL_SANDBOXED"`.

## 3. Current Official-Launch Blockers on This Development Host

1. **Container daemon inactive:** `docker info` fails (`daemon_running: false`) on both WSL and Windows hosts; third-party untrusted PR code cannot be safely executed until an active Docker/Podman Linux sandbox runner (such as a dedicated hardened CI runner or isolated referee VM) is provisioned.
2. **External packages intentionally omitted from dev env:** Heavyweight third-party frameworks (`autogluon`, `tabpfn`, `tabicl`, `openevolve`, `shinkaevolve`, `codeevolve`, `h2o`) require per-framework container images with pinned dependency locks before official comparisons run.
3. **Linux OpenMP runtime library:** On minimal WSL Python `3.14.4` without system `libgomp1`, `lightgbm` and `flaml` fail standalone import probing (`INCOMPATIBLE`); official Linux container images must pre-install `libgomp1`.
4. **Pre-staged OpenML offline bundles:** Official runs using `openml_curated` / TabArena / AMLB tasks must pre-fetch and hash-lock datasets on the referee host before launching `--network=none` entrant containers.
