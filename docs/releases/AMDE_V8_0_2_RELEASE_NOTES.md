# AMDE V8.0.2 Release Notes (Patch Release Candidate)

> **Publication status:** **Release candidate prepared on `main` — NOT yet tagged (`v8.0.2`) or published to PyPI.** Live PyPI latest remains `amde-automl==8.0.1` until owner publication approval.

## Summary

AMDE `8.0.2` is a backward-compatible patch release resolving five defects identified during post-V8.0.1 qualification (`TD-001..TD-005`), adding the optional local-first **ACTN** community testing runner (`amde_actn` `0.1.0`, `actn = []`, zero mandatory core dependencies), aligning ACTN rerun-budget semantics, and adding cross-platform test portability hardening and validation CI. Existing `amde` / `amde_v8` public API contracts, execution modes, and base `dependencies = []` remain unchanged.

## Fixes Included

1. **`TD-001` — `python -m amde_v8` entry point:** Added `src/amde_v8/__main__.py`. Invoking `python -m amde_v8` now matches the `amde-v8` console script (`--help`, `info`, exit code `2` on invalid flags, `heavy_ml_loaded=False` for `info`).
2. **`TD-002` — Native `roc_auc` reporting:** `AdaptiveDiscoveryEngine.discover_tabular()` now populates `test_metrics["roc_auc"]` for binary classification and multiclass classification (OvR macro), emits explicit `None` when a test fold contains fewer than two classes, and omits `roc_auc` on regression tasks.
3. **`TD-003` — Regression MLP target scaling:** `StandardEvaluationPipeline` wraps `MLPRegressor` in `TransformedTargetRegressor(StandardScaler())` (fitted strictly on training targets; predictions returned on original target scale) and unwraps `regressor_` for `n_iter_`, `max_iter`, and parameter-count diagnostics. This resolves the deterministic `sgd_momentum` (`lr=0.01`) non-finite failure on unscaled synthetic regression targets (`syn_reg_hard`) while preserving visible failures on genuinely pathological learning rates.
4. **`TD-004` — Runtime profile metadata sync:** Aligned `src/amde_v8/profiles.py` optional-dependency metadata with `pyproject.toml`.
5. **`TD-005` — `PlattCalibrator` docstring accuracy:** Updated docstring wording to match the actual logit/probability calibration contract.

## Optional Local-First ACTN (`amde_actn` `0.1.0`)

PR #81 merged the **AMDE Community Testing Network (ACTN)** runner as an optional, decoupled package (`[actn]` extra = `[]`, console script `amde-actn` / `python -m amde_actn`). AMDE Core remains completely independent when ACTN is absent, disabled, or offline.

- **Local execution & Quick Test:** `amde-actn quick-test --output actn_quick.json` runs `8` offline compatibility, validation, synthetic ML, and determinism checks.
- **Deterministic synthetic benchmark suites:** `7` suites (`benchmark_suite_version = "1.0.0"`, in-memory `CC0-1.0` synthetic datasets): `quick_test`, `compatibility`, `binary_classification`, `multiclass_classification`, `regression`, `runtime_memory`, `reproducibility`. **These are NOT external AMLB or TabArena validation.**
- **JSON report schema (`v1.0.0`):** Draft 2020-12 schema (`src/amde_actn/schemas/actn_report_schema_v1.json`) enforcing digest integrity, duplicate `task_id` quarantine, and pre-resolution ancestor symlink validation (with Windows TOCTOU caveats documented in `docs/actn/ACTN_REPORT_SCHEMA.md`).
- **Privacy sanitization & explicit local export:** Redacts paths, usernames, hostnames, emails, MAC/non-loopback IPv4 addresses, and credentials/tokens. Sharing/export requires explicit preview and confirmation (`report sanitize --preview`, `--output ... --confirm-local-export`).
- **Independent rerun verification & budget alignment:** `report verify-rerun` verifies suite/task/AMDE versions, seeds, all comparable metrics, and canonical digests. Previously, `quick-test` defaulted to `12.0s` while `verify-rerun` defaulted to `10.0s` without persisting the run budget. Reports now persist optional `reproducibility_metadata.time_budget_s`; `verify-rerun` defaults `--time-budget-s` to `None` to inherit the recorded budget (or suite defaults for legacy reports) while preserving explicit user overrides. Incomplete executions (`PARTIAL_BUDGET_EXHAUSTED` / `INCOMPLETE`) remain honestly `UNVERIFIED` and are never relabeled `REPRODUCED`. `report export-repro` also preserves `time_budget_s` and emits `--time-budget-s`.
- **Static browser report inspector:** `web/actn.html` inspects local JSON reports strictly in browser memory under strict CSP (**basic structure check only** — not authoritative validation or independent reproduction).
- **Explicit boundaries:** No account registration, no automatic upload, no deployed coordinator, no arbitrary remote code execution, and no distributed training. See [`docs/actn/ACTN_GUIDE_EN.md`](../actn/ACTN_GUIDE_EN.md) and [`docs/actn/ACTN_GUIDE_VI.md`](../actn/ACTN_GUIDE_VI.md).

## Internal Engineering & CI Changes

- Added `tests/_symlink_support.py` (strictly mandatory on Linux/macOS; skips only for `WinError 1314` / `EPERM` / `EACCES` on unprivileged Windows hosts) and split 12 non-V7.1.1 symlink assertions into dedicated tests while leaving V7.1.1-locked `tests/unit/test_v7_1_1_challenger_regressions.py` untouched.
- Guarded `tests/test_v8_neural_providers.py::test_torchvision_cpu_contract_without_network` against legacy `torchvision<0.16` lacking `mobilenet_v3_small` / `MobileNet_V3_Small_Weights`.
- Split the torch-dependent AIM G-22 corpus check into `test_aim_ultra_g22_corpus_split_rejection` (`pytest.importorskip("torch")`).
- Added `.github/workflows/v8-0-2-cross-platform.yml` (`ubuntu-latest` py `3.10`/`3.12`/`3.14`, `macos-latest` py `3.12`, `windows-latest` py `3.12`, `permissions: contents: read`, zero secrets/publishing, POSIX zero-skip symlink enforcement).
- Fixed `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` `v7_5_intentional_deltas_count` (`34 -> 35`) for `src/amde/evaluation/pipeline.py`.

## Compatibility & Version Policy

- **Distribution version:** `amde-automl==8.0.2` (`amde_v8.__version__ == "8.0.2"`, optional `amde_actn.__version__ == "0.1.0"`).
- **Backward-compatibility namespace:** `amde.__version__` intentionally remains `"7.1.1"`, and `amde-v7-native==7.1.1` remains V7.1.1-only.
- **Supported Python:** `>=3.10,<3.15` (`3.10`, `3.11`, `3.12`, `3.13`, `3.14`).
- **Base dependencies:** `dependencies = []` (stdlib-first, CPU-first, offline-capable); `actn = []` adds zero mandatory dependencies.
- **Installation extras vs runtime profiles:** `[v8-classic]`, `[v8-aim]`, `[v8-full]`, and `[v7-compat]` control installed dependencies only; installing `[v8-full]` does not automatically activate `extreme_performance` runtime execution profiles.
- **Migration from `8.0.1`:** Drop-in upgrade (`python -m pip install "amde-automl[v8-classic]==8.0.2"` once published on PyPI). Code calling `amde-v8` or `AdaptiveDiscoveryEngine.discover_tabular()` continues to work unchanged; callers reading `test_metrics["roc_auc"]` should handle `None` on single-class test slices.

## Optional Dependencies & Known Limitations

- **Vision/audio optional providers:** Require `[full-vision]` (`torch>=2.1`, `torchvision>=0.16`) or `[full-audio]` (`torch>=2.1`, `transformers>=4.40`). Absent optional dependencies raise `OptionalDependencyMissingError` cleanly and do not affect `[v8-classic]`.
- **V7 compatibility advisories:** Optional `[v7-compat]` / `[gbdt]` / `[viz]` / `[all]` profiles include upstream-unfixed advisories on `lightgbm==4.7.0` (`CVE-2026-92786`) and `pillow==13.0.0` (`CVE-2026-137940`). `[v8-classic]`, `[v8-aim]`, and `[v8-full]` carry zero known CVEs as of the release dependency audit.
- **Memory containment:** Hard physical RSS enforcement uses Linux cgroup v2 (`systemd-run`); Windows reports `UNSUPPORTED` (`win32_job_object_caps_commit_not_physical_rss`).
- **Scope & scientific disclosures:** Pure-Python wheel (no bundled Rust/C99 native binaries or pretrained deep model weights). No claim of universal AutoML superiority is made. `medical_validity_status: NOT_ESTABLISHED`. `VOI: INSUFFICIENT_EVIDENCE_UNCALIBRATED`. SLM remains deprecated from AIM ULTRA; SECS and native Foundation Model research belong to V9.
