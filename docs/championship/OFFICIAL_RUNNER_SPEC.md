# AMDE Championship Arena — Official Sandboxed Runner Architecture

- **Protocol Version:** `1.0.0`
- **Audit Date:** `2026-12-08`
- **Dev Host Sandbox Status:** Local Windows/WSL Docker daemon is inactive (`daemon_running: false`); all host runs carry `SMOKE_NON_OFFICIAL` or `UNSANDBOXED_LOCAL_NON_OFFICIAL`.
- **Official CI Sandbox Status:** **Operational and Verified** via GitHub Actions workflow [`.github/workflows/arena-official-qualification.yml`](../../.github/workflows/arena-official-qualification.yml) using [`docker/arena/Dockerfile.official`](../../docker/arena/Dockerfile.official) (`amde-arena-official:1.0.0`), verified by run `48036091355` (`8/8` jobs PASS, `container_security_audit.json` `all_passed: true`).

## 1. Four-Tier Result Isolation Model

| Result Bucket & Enum | Directory | Sandbox Requirement | Eligibility |
|---|---|---|---|
| **Local Smoke (`SMOKE_NON_OFFICIAL`)** | `results/arena/community/` | Host Python subprocess | Smoke & CI regression only; **never** enters official standings. |
| **Community / Local (`UNSANDBOXED_LOCAL_NON_OFFICIAL`)** | `results/arena/community/` | Host Python subprocess with `scrub_environment` | Community inspection only; **never** promoted to official rankings. |
| **Single-Host Reference (`WINDOWS_P2000_LOCAL_REFERENCE`)** | `results/arena/reference/` | Recorded host telemetry fixture | Calibration baseline only (`USER_SUPPLIED_LOCAL_REFERENCE_SINGLE_HOST`). |
| **Official (`OFFICIAL_SANDBOXED`)** | `results/arena/official/` | Ephemeral hardened offline Docker container (`--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --user 10001:10001`) | **Sole source** accepted into `official_championships` standings. |

## 2. Verified Hardened Container Controls (`runners/container_runner.py` + Workflow)

1. **Online Pre-Staging Before Offline Execution (`dataset stage`):**
   - Pinned OpenML tasks (`[31, 37, 3917, 146821, 23, 359944, 2280, 219]`) are materialized once into SHA-256 verified `.npz` archives + `dataset_manifest.json` before offline worker containers start.
   - Worker containers mount `/staged` read-only (`-v ...:/staged:ro`) with `--network=none` and verify `npz_sha256`, `x_sha256`, and `y_sha256` locally via `load_staged_datasets()`.
2. **Non-Root Read-Only Ephemeral Sandbox (`--user 10001:10001`):**
   - Verified in run `48036091355` via `amde-arena security-self-test --json`: `non_root_user=true` (`10001:10001`), `read_only_rootfs=true`, `capabilities_dropped=true` (`CapEff=0000000000000000`), `no_new_privs=true` (`1`), `network_disabled=true` (`Network is unreachable`).
   - Hard resource caps: `--cpus=2.0`, `--memory=4g`, `--memory-swap=4g`, `--pids-limit=256`, `--tmpfs /tmp:rw,noexec,nosuid,size=1024m,mode=1777`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
3. **Sharded Determinism & Independent Verification (`merge-shards` + `verify`):**
   - AutoML seeds `[11, 23, 37, 53, 71]` execute in 5 parallel equivalent containers on `ubuntu-22.04` (`--seed-shard <seed>`), merge into `official_automl_qual_v1`, and pass local + container `amde-arena verify`.
4. **Reproduction:**
   ```bash
   amde-arena verify --run-dir results/arena/official/official_automl_qual_v1 --json
   amde-arena verify --run-dir results/arena/official/official_discovery_sample_qual_v1 --json
   amde-arena verify --run-dir results/arena/official/official_discovery_compute_qual_v1 --json
   amde-arena verify --run-dir results/arena/official/official_novelty_qual_v1 --json
   amde-arena reproduce --artifact results/arena/official/official_discovery_sample_qual_v1 --suite full_v6 --json
   amde-arena leaderboard build --championship all --results-root results/arena --json
   ```
