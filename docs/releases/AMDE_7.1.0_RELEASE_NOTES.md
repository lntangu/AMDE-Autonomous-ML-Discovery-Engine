# AMDE V7.1 Stable (`7.1.0`) Release Notes

**Release Version:** `7.1.0`
**Release Type:** Production/Stable Stabilization Release
**Baseline:** AMDE V7 Alpha (`7.0.0a1`) / V6 Stable (`6.0.0`, preserved immutable)
**Official Portal:** <https://amde-autonomous-ml-discovery-engine.pages.dev/>
**PyPI:** <https://pypi.org/project/amde-automl/7.1.0/> · <https://pypi.org/project/amde-v7-native/7.1.0/>
**Maintainer:** LNTA (<dutubelnta@gmail.com>)

AMDE V7.1 (`7.1.0`) is a stabilization, reliability, scientific-methodology, and packaging release that hardens the V7 Alpha baseline into an installable, reproducible, SLA-compliant Stable distribution without introducing speculative future-version (`V7.5`/`V8`/`V9`) features.

---

## 1. Summary of Stabilization Fixes (DEF-01 through DEF-05)

### DEF-01 — Guardian & Manager Hard-Deadline Expiry Boundary (`src/amde/runtime/amde2.py`)
- **Root Cause:** Guardian (both adopted-Manager and child-Manager monitoring loops) and `AMDE2Manager.run()` could compute sleep intervals using stale pre-work timings, falling through into a 2-second polling sleep when synchronous state-writing or monitoring work crossed the hard deadline.
- **Fix:** Remaining deadline time is recalculated monotonically immediately after synchronous monitoring and state persistence before making any sleep decision. Expired or exact-zero boundaries bypass polling sleep and enter deadline enforcement promptly, while preserving cooperative `STOP` handling and Manager shutdown grace periods.
- **Verification:** Deterministic fake-clock tests (`tests/unit/test_amde2_runtime.py`) plus 10-run SLA integration suites (`tests/integration/test_hard_deadline_integration.py` and `tests/integration/test_final_acceptance_closure.py`, verifying trigger latency `<= 1.0s`, termination latency `<= 2.0s`, total overshoot `<= 3.0s` / acceptance `<= 2.0s`, Paths A/B/C, process-tree cleanup, lock release, Job Object close, and SQLite/WAL integrity).

### DEF-02 — Exception-Path Zero-Sleep Busy Loop & Log/Fsync Storms (`src/amde/runtime/amde2.py`)
- **Root Cause:** Exceptions inside Guardian or Manager expired-deadline handlers could trigger immediate 0-sleep retry loops, driving CPU saturation and repeated disk/log/fsync churn under persistent I/O faults.
- **Fix:** Added bounded monotonic retry backoff (`0.05s` up to `0.50s` cap, resetting on successful recovery) paired with initial rate-limited diagnostic logging on fault retry transitions, preserving useful error observability and hard-deadline SLAs.

### DEF-03 — Deterministic Edge-Case Coverage (`tests/unit/test_amde2_runtime.py`)
- Added deterministic regression tests covering adopted-Manager and child-Manager expiry during synchronous work, exact `remaining == 0` boundaries, pre-expired deadlines, positive polling bounds, active `STOP` with expired deadline, Manager shutdown grace with expired deadline, cooperative deadline expiration, transient and persistent fault backoff recovery, and post-expiry cleanup assertions.

### DEF-04 — Windows Path C Launcher PID & SQLite Cursor Cleanup (`tests/integration/test_final_acceptance_closure.py`)
- Corrected Windows launcher vs interpreter child PID resolution for Path C supervision verification and ensured explicit SQLite cursor closure before temporary directory cleanup, preventing transient Windows file-lock failures while preserving strict post-kill descendant reaping and WAL integrity checks.

### DEF-05 — OOD Learning-Rate Selection Leakage Fix (`src/amde/v7/discovery.py`, `scripts/v7/run_v7_benchmarks.py`, `scripts/v7/run_v7_omega_confirmatory.py`)
- **Root Cause:** `AMDEV7DiscoveryEngine.discover()` and V7 benchmark/confirmatory runners evaluated `SealedOODSuite` / `ConfirmatoryOODGuard` without `fixed_lr=...`, allowing `native_eval_task_suite` to sweep the full `lr_grid` on the OOD suite.
- **Fix:** Freezes `frozen_lr` from `validation_report["validation_best_lr"]` (or discovery `best_eval["best_lr"]` when `validation_tasks` is not supplied) and passes `fixed_lr=frozen_lr` into both Python and Rust evaluation paths so OOD evaluation strictly uses a single frozen learning rate (`len(per_lr_scores) == 1`), including all 9 human reference baselines in `scripts/v7/run_v7_omega_confirmatory.py`.
- **Regression Coverage & Superseded Evidence:** Strengthened `test_zero_ood_leakage_barrier`, `test_ood_freezes_validation_lr_never_retunes_on_ood` (`tests/unit/test_v7_discovery_and_packaging.py`), and added 9-baseline + adversarial OOD + script AST invariant tests (`tests/unit/test_v7_confirmatory_suite.py`). Generated `reports/v7/omega_confirmatory_v2_frozen_lr.json` superseding the historical unfrozen-baseline `reports/v7/omega_confirmatory_v1.json` bundle, and labeled Arena Protocol 1.0.0 (`src/amde/arena/championships/discovery.py`) explicitly as `legacy_arena_v1_grid_sweep`.

### Round 2 Forensic Hardening (`AMDE2Manager` & `Guardian`)
- Made `AMDE2Manager._begin_shutdown()` failure-atomic (state rollback + best-effort trailing log + bounded `needs_attention` escalation on persistent fault).
- Added bounded hard-deadline worker termination retries (`max_hard_termination_attempts = 3`) in `AMDE2Manager.run()`, checking both exceptions and `success=False`/live worker status and escalating fail-closed to `needs_attention` without false `"stopped"` or cooperative grace fallback.
- Synchronized Guardian `needs_attention` persistence across `guardian.json` and `state.json`, enforced `resume_campaign --force-recover` gating, and restricted Guardian hard-deadline PID resolution to live owned handles or `_pid_matches`-verified `state.json["manager_pid"]`.
- Converged `README.md`, `rust/crates/amde_py/README.md`, `docs/GETTING_STARTED_VI.md`, `docs/CITATION.cff`, and `amde.v7` CLI/package metadata to `7.1.0` Stable.

---

## 2. Version `7.1.0` Release Alignment & Packaging

- Synchronized Stable version `7.1.0` across `amde-automl` (`pyproject.toml`), `amde-v7-native` (`rust/crates/amde_py/pyproject.toml`), `amde.__version__`, `amde.v7.__version__`, `config/default.json`, `src/amde/data/default.json`, `.github/workflows/ci.yml`, `.github/workflows/publish-v7-alpha.yml` (filename retained for OIDC Trusted Publisher bindings), `.github/scripts/release-candidate-gate.cjs`, and version contract unit tests.
- Updated package Trove classifier to `"Development Status :: 5 - Production/Stable"`.
- Kept internal Rust workspace crate version (`0.7.0-dev` in `rust/Cargo.toml`) and immutable V6 tag/source (`v6.0.0`) distinct.

---

## 3. Installation, Dependencies & Quickstart

### Standard CPU Installation
```bash
python -m pip install --upgrade pip
python -m pip install amde-automl==7.1.0
```
Normal installation uses prebuilt distributions on supported platforms without requiring Rust, Cargo, maturin, or a C compiler. Optional extras:
- `amde-v7-native==7.1.0` (separate optional distribution): optional CUDA-free Rust PyO3 extension (`_amde_v7_native`). Pure-Python fallback remains active when native C99 (`amde.v6._algir_native`, `_algir_core`) or Rust modules are absent.
- `amde-automl[arena]`: Championship Arena CLI/YAML support (`PyYAML`).
- `amde-automl[dev]`: test, packaging, and audit tooling.

### Quickstart (CPU, scikit-learn Compatible)
```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = AMDEClassifier(time_budget=15, random_state=42)
clf.fit(X_train, y_train)
preds = clf.predict(X_test)
```
See `AMDERegressor` for tabular regression, plus CLI entrypoints `amde`, `amde2`, `amde-v6`, `amde-v7`, and `amde-arena`.

---

## 4. Platform & Compatibility Matrix

Support claims in V7.1 are restricted strictly to combinations built and tested in CI for the exact `7.1.0` release commit:
- **Windows AMD64 (x86_64):** CPython `3.10`–`3.14` (CI test matrix, root C99 wheel build + `abi3-py310` Rust PyO3 wheel).
- **Linux x86_64 (glibc / manylinux_2_28):** CPython `3.10`–`3.14` (CI test matrix, root C99 wheel + source distribution + `abi3-py310` Rust PyO3 wheel).
- **macOS (`macos-latest`):** Tested in `v7-rust-acr.yml` Rust/C99 verification workflow; wheel/PyPI artifacts target Windows AMD64 and Linux x86_64 unless explicitly expanded in release assets.

---

## 5. V6 vs V7.1 Relationship & Known Limitations

- **Additive Track:** V6 (`6.0.0`) remains the immutable Tabular AutoML & SE-QDM baseline; V7.1 stabilizes `amde.runtime.amde2` lifecycle/deadline safety, `amde.v7` CUDA-free discovery & Rust/C99 native bridges, and OOD methodological hygiene.
- **No Unverified Performance Superiority Claims:** V7.1 does not claim blanket accuracy superiority or speedup over V6 or external AutoML frameworks outside preregistered, paired-protocol artifacts.
- **Strictly CUDA-Free V7/ACR Execution:** `HardwareProfile` / ACR GPU detection is informational only; V7 runtime and Rust/C99 kernels execute on CPU (`cuda_used == False`).
- **Advisory Resource Budgets:** ACR memory and compute budgets are cooperative/advisory policies, not OS kernel cgroup/sandbox hard memory limits.
- **In-Process Holdout Guard & Local Ledgers:** `SealedOODSuite` / `ConfirmatoryOODGuard` token checks prevent accidental workflow leakage inside trusted Python execution rather than providing OS-level isolation against untrusted code; local SHA-256 hash-chained SQLite/JSONL ledgers provide local tamper evidence, not external immutability.

---

## 6. Verification & Reproducibility

Every release candidate is qualified at its exact Git SHA via:
1. `python scripts/verify_manifest.py` (100% tracked-file SHA-256 verification).
2. `python scripts/run_full_test_suite.py` (byte-compile check, manifest check, unit suite, and all 15 integration suites including Paths A/B/C and hard-deadline SLAs).
3. Clean virtual-environment wheel & sdist installations verifying both combined native C99+Rust operation (`AMDE_REQUIRE_C99_NATIVE=1`) and pure-Python fallback.
