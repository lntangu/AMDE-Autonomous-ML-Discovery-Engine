# AMDE V8.0.0rc1 — Kaggle & Competition Readiness Report

Module: [kaggle_readiness.py](../../src/amde_v8/kaggle_readiness.py). CLI: `amde-v8 kaggle checklist` and `amde-v8 kaggle validate-submission`.

## Supported vs Deferred Task Types

| Task Type | Status | Notes |
|---|---|---|
| Tabular Classification | **`READY_CLASSIC_CPU`** | `GroupKFold` (`PR-003`), `SimpleImputer` + `StandardScaler` inside folds, `PR-013` schema guard, CSV validation |
| Tabular Regression | **`READY_CLASSIC_CPU`** | Standardized Ridge / RandomForest / `RegimeAwareOptimizerRouter` (`L-BFGS-B` optional) |
| Time-Series Forecasting | `CONTRACT_ONLY_BASELINE_DEFERRED` | `NDTensorContract("time_series")` enforces `time_unit` & `sampling_policy`; temporal forecaster deferred |
| Image Classification | `CONTRACT_ONLY_NEURAL_DEFERRED` | `NDTensorContract("image_2d")` validates layout/color space; CNN/ViT deferred |
| Text Classification | `CONTRACT_ONLY_NEURAL_DEFERRED` | `NDTensorContract("text")` validates encoding; Transformer pipelines deferred |
| Audio / Video / 3D / 4D | `CONTRACT_ONLY_NEURAL_DEFERRED` | Contracts & streaming reducers only |

## Working Pipeline & Submission Validation
- `write_validated_submission_csv()` writes deterministic UTF-8 CSVs, rejects non-finite (`NaN`/`Inf`) predictions, and automatically runs `validate_submission_file()`.
- `validate_submission_file()` checks exact header, row width, empty/duplicate IDs, ID order/membership, row count, numeric parsing, finiteness, and `[min_value, max_value]` bounds.
- Real-world tabular baseline benchmarks are documented in Phases AB–AE (`35` unique dataset families, `5` BSD-3-Clause, `1` CC-BY-4.0, `1` CC0-1.0, `28` OpenML `Public` research-reference-only).

## Compliance Checklist
- Always read official competition eligibility, age, team, external-data, and submission rules first.
- Never tune against hidden test labels or overfit public-leaderboard feedback.
- Do not copy private third-party solutions or misrepresent code/model/data provenance.
- Record seed, dataset SHA-256, code commit, CV metric alignment, and submission validation receipt.
