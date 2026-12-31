# Getting Started with AMDE V8.0.1 — PyPI & Verified GitHub Release Install

- **Distribution:** `amde-automl==8.0.1` (stdlib-first core: `dependencies = []`, **pure-Python wheel**)
- **Official `v8.0.1` Sources:** **LIVE on [PyPI](https://pypi.org/project/amde-automl/8.0.1/)** (run `52724228774`, PEP 740 attested), [TestPyPI](https://test.pypi.org/project/amde-automl/8.0.1/) (run `52722783458`), and [GitHub Releases](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.1) (`20` assets, `5/5` keyless Sigstore). See [`RELEASE_STATUS.md`](product/RELEASE_STATUS.md) and [`PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md).
- **Verified Wheel URL:** `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.1/amde_automl-8.0.1-py3-none-any.whl#sha256=53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501`
- **Previous Immutable V8 Release:** `v8.0.0` (GitHub Releases only: `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.0/amde_automl-8.0.0-py3-none-any.whl#sha256=aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e`)
- **Supported Python:** `3.10`, `3.11`, `3.12`, `3.13`, `3.14`
- **Historical Anchor:** `amde-automl==7.1.1` (Git tag `v7.1.1`, immutable root `SHA256SUMS.txt`; previous PyPI baseline)

> **Important Edition, Native-Binary & Security Disclosures:**
> - **Pure-Python fallback wheel:** The published `amde_automl-8.0.1-py3-none-any.whl` (and immutable `8.0.0` wheel) was built with `AMDE_DISABLE_NATIVE_BUILD=1` and ships **zero** compiled Rust or C99 binaries (`native_backend: python_fallback`, `native_core_loaded: false`). The Rust `_amde_v75_core` kernels tested in CI require building `rust/amde_v75_core` from source with Rust/maturin.
> - **Transitive SciPy:** `[v8-classic]` has **zero direct SciPy/GBDT/AIM imports** during normal CLI/core operation, but `pip` installs **`scipy` transitively** because `scikit-learn>=1.3` depends on `scipy`.
> - **Optional dependency CVEs (verified `2026-12-29`, no upstream fix on PyPI yet):** `[gbdt]` / `[v7-compat]` pull `lightgbm==4.7.0` (`CVE-2026-92786`), and `[anmc-vision]` **as well as `[gbdt]` (`catboost` -> `matplotlib`), `[viz]`, `[v7-compat]`, and `[all]`** pull `pillow==13.0.0` (`CVE-2026-137940`, mitigated only inside `load_image_rgb_safe`). Core `amde-automl`, `[v8-classic]`, `[v8-aim]`, and `[v8-full]` do **not** install `lightgbm` or `pillow` (`0` advisories).
> - **Defaults & scope:** `anmc_mode="off"` default (`AMDE_ANMC_DISABLE=1` kill switch supported). **`medical_validity_status: NOT_ESTABLISHED`.**
> - **Artifact signing vs Git tag:** The `v8.0.1` wheel, sdist, both CycloneDX 1.5 SBOMs, and `SHA256SUMS.txt` carry verified keyless Sigstore `.sigstore.json` bundles (run `52457935997`, `.github/workflows/release-v8.yml`, `5/5` verified). Annotated Git tags `v8.0.0` (`a6a8b958...`) and `v8.0.1` (`9367cfd2...`) are **unsigned**; future `v8.1.0+` releases enforce tag signing via `scripts/release/verify_release_tag_signature.py --require-signed-tag`.

---

## 1. Choose Your Edition

Let `WHEEL_URL` be the exact verified GitHub Release wheel URL for `v8.0.1`:

```text
https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.1/amde_automl-8.0.1-py3-none-any.whl#sha256=53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501
```

| Edition | Extra | Installed Runtime Dependencies | What You Get |
|---|---|---|---|
| **CLASSIC (CPU-first AutoML)** | `[v8-classic]` | `numpy`, `scikit-learn` (pulls `scipy` transitively), `psutil` | `amde-v8` CLI, `AdaptiveDiscoveryEngine`, SHA-256 WAL ledger, 6 Domain Packs; zero GBDT/Pillow/GPU deps; zero direct `amde.aim_ultra` imports (note: `amde/aim_ultra` files are physically present in the unified wheel) |
| **AIM Standalone (Discovery)** | `[v8-aim]` | `psutil` | Scientific/algorithm discovery + lazy AMF `4.0.0` bridge; zero GBDT/GPU/LLM/SciPy deps |
| **FULL Integrated** | `[v8-full]` | `numpy`, `scikit-learn`, `scipy`, `psutil` | Unified V7.5/V8 discovery + optional specialist extras |
| **V7.1.1 Compatibility** | `[v7-compat]` | Adds `lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib` (pulls `pillow` transitively) | `AMDEClassifier` / `AMDERegressor` (carries optional `lightgbm==4.7.0` and `pillow==13.0.0` advisories noted above) |

---

## 2. Clean Environment Setup (Always Upgrade `pip` First)

> **Recommended install:** `python -m pip install "amde-automl[v8-classic]==8.0.1"` from PyPI (identical wheel SHA-256 `53c28668...` as GitHub Releases). The SHA-256-pinned GitHub Release wheel URL below works identically when mirroring or pinning outside PyPI.

### Linux / WSL2 / macOS (Bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "amde-automl[v8-classic]==8.0.1"
# Alternative SHA-256-pinned GitHub Release wheel:
# WHEEL_URL="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.1/amde_automl-8.0.1-py3-none-any.whl#sha256=53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501"
# python -m pip install "amde-automl[v8-classic] @ ${WHEEL_URL}"
python -m pip check
```

Replace `[v8-classic]` with `[v8-aim]`, `[v8-full]`, or `[v7-compat]` as needed (or drop the extra for the bare stdlib-first package).

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "amde-automl[v8-classic]==8.0.1"
# Alternative SHA-256-pinned GitHub Release wheel:
# $WHEEL_URL = "https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.1/amde_automl-8.0.1-py3-none-any.whl#sha256=53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501"
# python -m pip install "amde-automl[v8-classic] @ $WHEEL_URL"
python -m pip check
```

> **Windows Troubleshooting:** If PowerShell blocks script activation, do NOT relax your execution policy—call the venv Python directly: `.\.venv\Scripts\python.exe -m pip install --upgrade pip`. On Windows Python 3.12.10, bundled `ensurepip` installs `pip 25.0.1`, which emits `WARNING: Error parsing dependencies of amde-automl: Invalid version: ''` during `pip check` against PEP 639 `Metadata-Version: 2.4`; upgrading to `pip>=26` resolves it cleanly.
>
> **Source Distribution (sdist) Caveat:** Installing `amde_automl-8.0.1.tar.gz` compiles only legacy C99 extensions (`_algir_native` / `_algir_core`) when a C compiler is available — still not Rust `_amde_v75_core`. Starting in `v8.0.1`, `setup.py` falls back cleanly without a C compiler (or set `AMDE_DISABLE_NATIVE_BUILD=1`); prefer the prebuilt GitHub Release wheel URL above.
>
> **Version Identifiers:** Package metadata `amde-automl` and `amde_v8.__version__` are `"8.0.1"`; `amde.__version__` remains `"7.1.1"` for V7.1.1 compatibility.

---

## 3. Verify Your Installation

```bash
amde-v8 info --human
amde-v8 doctor
amde-v8 anmc status
```

Expected checks on the published `v8.0.1` wheel:
- `version`: `"8.0.1"` (`amde.__version__` remains `"7.1.1"`)
- `heavy_ml_loaded`: `false` (zero eager `numpy`/`sklearn`/`torch` import overhead)
- `amde-v8 doctor`: `"native_contract": "python_reference"` and `"native_core_loaded": false` (published wheel contains zero compiled binaries)
- `domain_pack_count`: `6`
- `amde-v8 anmc status`: `"disabled": false`, `"native_kernels_backend": "python_fallback"` (kill-switch state via `AMDE_ANMC_DISABLE=1`; there is no `anmc_mode` key in the CLI JSON output)

> **CLI Note:** Running `amde-v8 doctor` from inside a Git checkout walks `Path.cwd()` to verify the `aim-ultra-ga-20261224` tag (so `aim_ultra_ga_verified` is `true` inside this repository and `false` outside it; starting in `v8.0.1`, `AimUltraGaAdapter` emits `verification_source` indicating `explicit_arg`, `env_override`, `package_parent`, `cwd_git_repo`, or `not_found`). `amde-v8 evidence` looks for `vendor/agkti_eng_pkg_v1.1.0` relative to the package path (absent in wheel installs) and exits `0` even when `"agkti_valid": false`. In `v8.0.1`, `src/amde_v8/profiles.py` aligns distribution/extra names with `pyproject.toml` (`amde-automl[v8-classic]`, transitive `scipy`).

---

## 4. First Classification & Regression Run (Pure `[v8-classic]`, Zero GBDT)

```python
import tempfile
from pathlib import Path
from sklearn.datasets import load_diabetes, load_wine
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine

with tempfile.TemporaryDirectory() as td:
    ws = Path(td)
    X_c, y_c = load_wine(return_X_y=True)
    clf_rep = AdaptiveDiscoveryEngine(ws / "clf").discover_tabular(
        X_c, y_c, task="classification", time_budget_s=15.0, seed=42
    )
    print("Wine status:", clf_rep.verification_status, "oof_log_loss:", clf_rep.cv_summary.get("selected_oof_log_loss"))

    X_r, y_r = load_diabetes(return_X_y=True)
    reg_rep = AdaptiveDiscoveryEngine(ws / "reg").discover_tabular(
        X_r, y_r, task="regression", time_budget_s=15.0, seed=42
    )
    print("Diabetes status:", reg_rep.verification_status, "oof_rmse:", reg_rep.cv_summary.get("selected_oof_rmse"))
```

For standard scikit-learn `fit(X_train, y_train) -> predict/predict_proba(X_test)` tabular AutoML with GBDTs, install `[v7-compat]` from the GitHub Release wheel URL and use `AMDEClassifier` / `AMDERegressor` (note: `AMDEClassifier` in `8.0.0` optimizes `accuracy`, `balanced_accuracy`, or `macro_f1` — not `roc_auc` or `log_loss`; see [`GETTING_STARTED.md`](GETTING_STARTED.md) for API usage).

---

## 5. Run on Your Own CSV (Zero `pandas` Needed)

```bash
amde-v8 discover --csv my_data.csv --target label --task classification --out ./out_run --engine adaptive --time-budget-s 30
amde-v8 replay --ws ./out_run --bundle <report_artifact_sha256>
```

---

## 6. Clean Uninstall or Rollback to V7.1.1 (Previous PyPI Baseline)

```bash
python -m pip uninstall -y amde-automl
# Optional rollback to immutable V7.1.1 (published on PyPI):
python -m pip install "amde-automl==7.1.1"
```
