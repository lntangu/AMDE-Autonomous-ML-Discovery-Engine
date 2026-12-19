# AIM ULTRA — G0 Forensic Baseline & AIM V3 Reuse Audit

**Audit Date:** 2026-12-19 (UTC+07:00)  
**Decision:** **PASS** (read-only isolation verified; isolated worktree created; reuse matrix completed)  
**Architecture Anchor:** `docs/aim-ultra/README.md` (commit `faed1e5f21bc83f25b0afb052294bf8426e57f55`)

## 1. Git Isolation & Protected State Verification

| Entity | Path / Ref | Verified Commit / Object | State |
|---|---|---|---|
| Protected release tag | `refs/tags/v7.1.1` | tag `4ea46e661f33b83a02b93173a3447ea8b40d80e6` -> commit `7b033ec7e48f44dcb48f5de8e227ae3a91621c46` | Untouched |
| Remote foundation anchor | `origin/research/aim-ultra-foundation` | `faed1e5f21bc83f25b0afb052294bf8426e57f55` (direct child of `v7.1.1`, verified via `git merge-base --is-ancestor`) | Anchor |
| Original dirty workspace | `C:\Users\Admin\Downloads\AMDE_Autonomous_ML_Discovery_Engine` | `05cda2582ca30300db63b6abd3bb2dc3739e3219` (detached, 25 dirty status lines) | Untouched |
| Prior AIM V3 worktree | `C:\Users\Admin\Downloads\amde-aim-v3` | `94ea47f358a4e8f5418e688e8411693da19919e4` (`feat/aim-zero-v3`, untracked evidence dirs only) | Untouched (read-only reference) |
| Active Antigravity launch worktree | `C:\Users\Admin\.gemini\antigravity\worktrees\AMDE_Autonomous_ML_Discovery_Engine\aim_ultra_foundation` | `05cda2582ca30300db63b6abd3bb2dc3739e3219` (`aim_ultra_foundation`) | Untouched |
| **Target isolated AIM ULTRA worktree** | `C:\Users\Admin\Downloads\amde-aim-ultra` | `faed1e5f21bc83f25b0afb052294bf8426e57f55` (`research/aim-ultra-foundation`, tracking `origin/research/aim-ultra-foundation`) | Active |

Notes:
- `git cat-file -t faed1e5f...` initially failed before fetch because the branch existed only on `origin`; fetched cleanly into `refs/remotes/origin/research/aim-ultra-foundation` without touching any other worktree or protected ref.
- `amde` is not globally installed in `C:\Python314\python.exe`; AIM ULTRA tests run with `PYTHONPATH=C:\Users\Admin\Downloads\amde-aim-ultra\src` to guarantee zero cross-worktree imports.
- No pre-built Rust `.pyd`/`.dll`/`.so` exists inside `amde-aim-ultra` (disk has 16.05 GiB free, so full Rust toolchain build is deferred).

## 2. Host Environment & Resource Baseline

- **OS:** Windows (`i7-8850H`, 6 cores / 12 logical threads)
- **RAM:** 31.78 GiB total, **9.00 GiB free** at G0 start (above 6 GiB heavy-test floor)
- **Disk (`C:`):** **16.05 GiB free** (avoid large downloads or redundant build caches)
- **Toolchain:** Python `3.14.7`, `pytest 9.1.1`, `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `pydantic 2.14.1`, `psutil 7.2.2`, `pyyaml 6.0.3`, `jsonschema 4.26.0`, `torch 2.14.1+cu126`, `transformers 5.23.0`, `onnxruntime 1.32.0`, `msgpack 1.2.3`, `cryptography 50.0.2`, `cargo`/`rustc`, `node`. Not installed: `hypothesis`, `onnx`.
- **Import overhead probes (measured in G0):**
  - `amde.runtime.job`: +16.6 MiB RSS, 471 ms (lightweight — reusable)
  - `amde.research.statistics`: +0.9 MiB RSS, 37 ms (lightweight — reusable)
  - `amde.research.hypotheses`: +0.0 MiB RSS, 0.1 ms (lightweight — reusable)
  - `amde.arena.datasets.leakage_audit`: +0.3 MiB RSS, 145 ms (lightweight — reusable)
  - `amde.arena.artifacts.hashing`: +0.0 MiB RSS, 0.1 ms (lightweight — reusable)
  - `amde.arena.statistics`: **+139.2 MiB RSS, 4468 ms** (do NOT eagerly import)
  - `amde.v6.hardware:389` eagerly imports `torch` and allocates a CUDA probe tensor (~+957.5 MiB virtual commit reported in AIM V3 `AUD-RES-002`).
  - `amde.v6.verifier:11-17` eagerly runs `preload_lightgbm_runtime()` and imports `sklearn.datasets`.

## 3. Existing V7.1.1 Defect / Gap Confirmations (Read-Only)

- `src/amde/arena/runners/subprocess_runner.py:44`: `scrub_environment()` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, omitting `RAYON_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `BLIS_NUM_THREADS`, and `CUDA_VISIBLE_DEVICES`. (Must NOT patch `V7.1.1`; AIM ULTRA provides hardened `scrub_environment()` in `src/amde/aim_ultra/resources.py`.)
- `rust/crates/amde_algir/src/lib.rs:14`: defines `MAX_RAYON_WORKERS = 64` (exceeds workstation 4-thread target unless constrained via `RAYON_NUM_THREADS=1` / resource controller).
- `src/amde/v6/benchmarks.py`: verified real task IDs:
  - discovery: `['D1_ill_cond_quad', 'D2_rosenbrock', 'D3_noisy_quad', 'D4_imbalanced_logreg', 'D5_huber_sparse', 'D6_rastrigin_basin']`
  - validation: `['V1_aniso_quartic', 'V2_softmax_4class', 'V3_saddle_chain', 'V4_heavy_tail_noise']`
- `src/amde/v6/verifier.py`: contains a genuine independent `_scalar_eval_node` / `independent_scalar_step`, but module import pulls `lightgbm`/`sklearn`. AIM ULTRA builds a zero-heavy-dep independent scalar evaluator directly and optionally cross-checks `amde.v6.verifier` when requested.
- No root `AGENTS.md`, `CLAUDE.md`, or `GEMINI.md` existed at `faed1e5`. Added concise root `AGENTS.md`.
- Note: `CONTRIBUTING.md` specifies `compileall`, `generate_manifest.py` / `verify_manifest.py` (for V7.1.1 release files — we do NOT rewrite protected V7.1.1 `SHA256SUMS.txt` unless verifying compatibility), and `run_full_test_suite.py`.

## 4. AIM V3 (`94ea47f`) Forensic Classification & Reuse Matrix

Source inspected read-only at `94ea47f358a4e8f5418e688e8411693da19919e4` (`30` files, `5,779` insertions vs `v7.1.1`).

| Component | Location (V3 / V7.1.1) | Decision | Rationale & Action in AIM ULTRA |
|---|---|---|---|
| V7.1.1 RFC 8259 hashing | `amde.arena.artifacts.hashing` | **REUSE** | Zero import overhead (+0.0 MiB), strict `allow_nan=False` & `parse_constant` rejection. Wrapped/re-exported by `contracts.py`. |
| V7.1.1 Windows Job Object | `amde.runtime.job.WindowsJobObject` | **REUSE (wrap)** | Lightweight (+16.6 MiB). Extended in `isolation.py` with `JobMemoryLimit` + `ActiveProcessLimit` + `PeakJobMemoryUsed` query + honest platform limits. |
| V7.1.1 Stats & Hypothesis Registry | `amde.research.statistics`, `amde.research.hypotheses` | **REUSE** | Lightweight (+0.9 MiB). Reused in `experiments.py` alongside Bonett-Wright Spearman CI, Rao-Scott Wilson upper bound, and cluster-aware tests. |
| V7.1.1 Leakage audit | `amde.arena.datasets.leakage_audit` | **REUSE (extend)** | Lightweight (+0.3 MiB). Extended with materialized array/byte digests, task-family/generator AST hashing, and sealed holdout vault. |
| V7.1.1 `scrub_environment` | `amde.arena.runners.subprocess_runner` | **REPLACE (for AIM ULTRA)** | Omits `RAYON_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `BLIS_NUM_THREADS`, `CUDA_VISIBLE_DEVICES`. Reimplemented cleanly in `resources.py` without editing V7.1.1. |
| V7.1.1 `amde.v6.hardware` | `src/amde/v6/hardware.py:389` | **REJECT (eager path)** | Eager `import torch` + CUDA allocation causes ~+957 MiB commit. Never imported on CPU-first foundation paths. |
| V7.1.1 `amde.v6.ir` / `egraph` / `benchmarks` | `src/amde/v6/` | **REWORK (decouple)** | Good typed AlgIR design, but importing `v6` stack can pull heavy deps. AIM ULTRA builds lightweight `src/amde/aim_ultra/ir.py` (stdlib + numpy only) with schema-compatible AlgIR v2, static cost analyzer, algebraic canonicalizer, and optional `v6` bridge. |
| AIM V3 `contracts.py` & `errors.py` | `src/amde/aim/contracts.py`, `errors.py` | **REWORK** | Good recursive forbidden-key check, bool-as-int guard, and typed errors. Reworked into clean `aim_ultra/contracts.py` covering all Foundation + AMF + Future Research interfaces (schema `4.0.0`). |
| AIM V3 `lineage.py` | `src/amde/aim/lineage.py` | **REPLACE** | `AUD-LIN-002`: hashed metadata IDs instead of materialized data bytes. Replaced by `aim_ultra/data.py` with full materialized byte/dtype/shape/ordering/row/schema/generator-AST fingerprints and persistent `SealedHoldoutVault`. |
| AIM V3 `system3.py` (verifier/ledger/stats) | `src/amde/aim/system3.py` | **REPLACE / REWORK** | `AUD-S3-001`: double-pass called `step_program` twice (determinism self-check, NOT independent semantics). Rebuilt cleanly across `isolation.py`, `evidence.py`, `verification.py`, and `experiments.py` with a true independent scalar evaluator, differential/metamorphic/property tests, atomic content-addressed `ArtifactStore`, crash-tolerant `AppendOnlyEventLedger`, and replay manifests. |
| AIM V3 `system4.py` (continual replay) | `src/amde/aim/system4.py` | **REWORK** | `AUD-S4-003` (`ingest_verified_record` lacked ledger chain cross-check). Rebuilt in `aim_ultra/memory.py` with ledger-verified ingest, contradiction detection, quarantine queue, anti-circular-learning guards, PSI drift, forgetting checks, and full snapshot rollback. |
| AIM V3 `system5.py` (bounded evolution) | `src/amde/aim/system5.py` | **REWORK** | `AUD-S5-001` (in-memory decision log, optional hypothesis check defaulted `False`). Rebuilt into `interfaces.py` (`ControlledEvolutionContract` with persisted append-only log & mandatory registered hypothesis). |
| AIM V3 `system0.py` & `adapters.py` | `src/amde/aim/system0.py`, `adapters.py` | **DEFER / REWORK** | Full discovery loop with System 1 belongs to post-Foundation research milestones; core safe candidate/backend contracts incorporated into `ir.py` and `workflows.py`. |
| AIM V3 `system1.py` (Ridge/LGBM/ACI) | `src/amde/aim/system1.py` | **REJECT (as ground truth) / DEFER** | `PILOT_INCONCLUSIVE`, returned placeholder `128.0` MiB RSS when missing (`AUD-S1-002`). Never fabricate missing RSS; predictive model deferred behind tested `PolicyValueUncertaintyContract`. |
| AIM V3 `system2.py` (`NoOpStrategist`) | `src/amde/aim/system2.py` | **REWORK (as contract)** | `AUD-S2-001` (post-return timeout check). Reworked into `StrategicReasonerAdapter` contract in `interfaces.py` + AMF routing/portfolio. |
| AIM V3 `U-05` & Track 1 pilot claims | `.gate_c_evidence/` | **REJECT (as qualification)** | Both verified `PILOT_INCONCLUSIVE` with Python-vs-Rust backend confounds, disabled parameters, and `2052.74 MiB` historical commit overshoot. Preserved strictly as cautionary history, never cited as qualified. |

## 5. Mandatory Re-Audit of Known Concerns

1. **Determinism self-check != independent semantic verification:** Enforced by design in `verification.py`. `VerificationReport` explicitly separates `determinism_check_passed` from `independent_reference_passed` and uses an independently coded pure-Python scalar evaluator (`_independent_eval_expr`) that never imports or calls `ir.py`'s evaluator.
2. **Metadata-only hash != materialized-content fingerprint:** Enforced in `data.py`. Every `DatasetFingerprint` hashes exact dtype, shape, endianness, row order, schema column names/dtypes, raw contiguous bytes, and optional generator AST/source hash. Dataset names/IDs are explicitly never sufficient for identity equality.
3. **Missing resource metrics must not be invented:** Enforced in `resources.py`, `isolation.py`, and `amf/benchmark.py`. Missing RSS, commit, VRAM, step count, or token count are serialized strictly as `None` with explicit status flags (`MEASURED` / `UNAVAILABLE` / `NOT_APPLICABLE`).
4. **Python/Rust backend identity must be recorded:** Enforced in `ir.py`, `evidence.py`, and `experiments.py`. Every execution record and replay manifest records exact `backend_id`, `backend_kind`, `fallback_from`, `fallback_reason`, and platform/dependency digest.
5. **Skipped/blocked/timed-out tests remain visible:** Enforced in `experiments.py` (`AllOutcomeLedger`) and `STATUS.md`. Explicit buckets: `passed`, `failed`, `skipped`, `blocked`, `timeout`, `incomplete`, `not_run`.
6. **Subprocess + Job Object != hostile native sandbox:** Explicitly documented in `isolation.py` (`get_isolation_capabilities()`) and `ARCHITECTURE.md`. Tested guarantees (cwd isolation, scrubbed env, bounded IPC, commit/process/wall limits, teardown) are separated from untested/absent OS isolation (syscall filtering, network namespace, VM boundary on bare Windows).
7. **Experimental/inconclusive != qualified:** Enforced by typed status enums and FSM gates in `experiments.py` and `amf/lifecycle.py`.
