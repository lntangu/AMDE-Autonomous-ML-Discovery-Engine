# AMDE AIM ULTRA — QUAL-001 Local Host Qualification & Kaggle Ingestion Readiness Report

**Generated (UTC):** `2026-12-22T15:28:07Z`  
**Tracks Covered:** `QUAL-001-L` (User-Authorized Local Host Qualification) & `QUAL-001-K` (User-Managed Kaggle Training Artifact Ingestion Interface)  
**Machine-Readable Evidence:** `docs/aim-ultra/QUAL001_LOCAL_HOST_EVIDENCE.json`  
**Honesty Guardrail:** Local CPU/Quadro P2000 (`sm_61`) results are **never** claimed as `2x T4 sm_75` GPU qualification, and `FIXTURE_SIMULATED` checks are **never** promoted to `REAL_OPEN_WEIGHT`.

## 1. QUAL-001-L — Local Host Environment Probe (Actual Live Output)

| Metric | Observed Live Value |
| :--- | :--- |
| Platform | `Windows-11-10.0.26300-SP0` |
| Python Runtime | `3.12.10` (`.venv-aim-ultra`) |
| Logical CPUs | `12` (`i7-8850H`) |
| Total / Free RAM | `31.782 GiB` / `13.3 GiB` |
| Workspace Disk Free | `15.59 GiB` |
| PyTorch Runtime | `2.16.0+cpu` (`cuda_available = false`, `execution_mode = cpu_only`) |
| Memory Enforcement | `SOFTWARE_SELF_CAP_ONLY` (`cgroup_source = NOT_LINUX`, RSS `121.871 MiB`, Windows private commit `804.578 MiB`) |

## 2. QUAL-001-L — Local System Integration Results (`PASS`)

Executed via `amde.aim_ultra.amf.ingestion.run_local_host_qual001_l()`:
- **Closed-Loop `UnifiedDiscoveryEngine` Cycle:** `4/4` candidates executed and verified pass (`candidates_executed = 4`, `candidates_verified_pass = 4`).
- **Synchronous SQLite WAL Ledger (`EVD-002`):** `wal_chain_valid = true`, `wal_errors = []`.
- **Canonical `ArtifactStore` (`C4`, `src/amde/aim_ultra/artifacts.py`):** `artifact_store_valid = true`, `artifact_store_errors = []`.
- **Deterministic `ReplayManifest` Vertical Slice:** `replay_outcome = VERIFIED_MATCH`, `replay_max_abs_diff = 0.0`.
- **External Provider Registry (`EXT-001`):** All 5 providers (`github`, `huggingface`, `kaggle`, `mcp`, `openml`) probed cleanly offline with truthful unconfigured status (zero fabricated tokens or remote claims).
- **Overall `QUAL-001-L` Status:** **`LOCAL_SYSTEM_QUALIFIED_AWAITING_REAL_MODEL_ARTIFACT`** (local system checks `passed = true`; real-weight model evaluation awaits an exported model directory).

## 3. QUAL-001-K — Kaggle Model Artifact Ingestion Readiness

No duplicate training jobs were launched, and the user's independent Kaggle training workflow was left completely untouched. AIM ULTRA now provides a deterministic 14-point ingestion and inspection gate in `src/amde/aim_ultra/amf/ingestion.py`:
- **Entrypoint:** `inspect_model_artifact_dir(artifact_dir)` and `run_local_host_qual001_l(work_dir, artifact_dir=<exported_dir>)`
- **Verified Safety & Provenance Checks (`test_c3_c4_and_qual001_ingestion.py` 5/5 PASS):**
  1. Rejects path traversal and symlink escape outside the model artifact root (`validate_safe_relpath`).
  2. Verifies real model weight files (`.safetensors` / `.bin` / `.gguf` / `.pt`), `config.json`, tokenizer files, `README.md` / `model_card.json`, and `LICENSE`.
  3. Computes real SHA-256 digests directly from file bytes (zero fabricated digests).
  4. Enforces permissive SPDX license allowlist (`Apache-2.0`, `MIT`, `BSD-3-Clause`, etc.).
  5. Separates `REAL_OPEN_WEIGHT` from `FIXTURE_SIMULATED` and sets `ready_for_qual001_local = true` only when all required real-artifact criteria pass.
- **Current Real-Model Status:** `AWAITING_USER_KAGGLE_MODEL_ARTIFACT` (`QUAL-001` remains `BLOCKED` in the canonical capability register until real exported weights are ingested and evaluated).
