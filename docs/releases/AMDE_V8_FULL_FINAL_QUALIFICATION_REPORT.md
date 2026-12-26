# AMDE V8 FULL — Qualification Report (Current Program Checkpoint)

- **Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`
- **Base `main` Commit:** `fbab409763fcabcf84e5a241b2a3331ebde43296` (PR #45 merge)
- **Active Branch:** `develop`
- **Decision:** **`PASS_WITH_LIMITATIONS`** (NOT GA; no public PyPI release or GA tag created)

## Root-Cause Note on Baseline `main` Post-Merge CI
- `51782710911` (`AMDE V7.5/V8 Unified Platform CI` on `main`): `4/5 PASS` + `macos-latest / py3.12` cancelled (queue timeout; identical PR #45 tree `2a810e0` passed `5/5`).
- `51782710817` (`AMDE CI` on `main`): `11/12 PASS` + `windows-2022, 3.11` failed `tests/unit/test_budget_accounting.py::TestBudgetAccounting::test_pure_time_budget_stacking_deadline_guard` (`assertTrue(clf.budget_respected_)`). Root cause traced to `src/amde/wrapper.py:2319-2322` (`max(time_budget*1.15, time_budget+2.0)` = `5.0s` cap including Windows SQLite/WAL `engine_.close()` finalization overhead). Left `src/amde/wrapper.py` untouched to preserve `v7.1.1` `SHA256SUMS.txt` parity (`1259` unchanged) pending a scoped delta.

## Implemented & Verified Capabilities (Phases AF–AN)
- **25** capabilities registered in [AMDE_V8_CAPABILITY_INVENTORY.json](../../evidence/AMDE_V8_CAPABILITY_INVENTORY.json) with zero eager heavy-ML imports.
- Real CPU-first end-to-end execution across all 9 modalities (`text`, `image_2d`, `audio`, `video`, `time_series`, `graph`, `spatial_3d`, `spatiotemporal_4d`, `cross_modal`).
- Out-of-core `ChunkedNDArrayStore` (`1 MiB` in `64 KiB` SHA-256-verified chunks, `117.358 ms`) + `SparseCOO` + lazy NumPy/PyArrow/Parquet adapters.
- Real benchmark evidence saved to [amde_v8_global_benchmark_results.json](../../evidence/amde_v8_global_benchmark_results.json) (`3.818s`, seed `42`).
- Extension SDK (`src/amde_v8/sdk.py`) + 5 new zero-heavy-ML `amde-v8` CLI commands (`capabilities`, `task-plan`, `primitives`, `compute-plan`, `sdk-validate`).

## Explicit Remaining Limitations
1. **External AutoML head-to-head benchmarking** (`AutoGluon`, `auto-sklearn`, `FLAML`, `H2O`): not executed in this environment (`autogluon`/`autosklearn`/`h2o` uninstalled; `flaml` and `lightgbm` blocked by missing `libgomp.so.1`).
2. **Optional neural multimodal backbones** (transformers, CNN/ViT, neural audio/video, GNNs, 3D/4D deep networks): deferred behind `ModalityProvider`.
3. **Hard OS RAM enforcement:** `memory_limit_enforced: false` on unprivileged POSIX/Windows (`require_hard_limit=True` fails closed).
4. **VOI calibration:** `INSUFFICIENT_EVIDENCE_UNCALIBRATED`.
5. **Archived repo `lntangu/amde-v8-foundation` deletion:** `BLOCKED` (token lacks `delete_repo` scope; archived read-only).
6. **Unsigned artifacts** (`UNSIGNED_SHA256_VERIFIED_ONLY`).
