<p align="center">
  <img src="assets/branding/amde-symbol.png" alt="AMDE Symbol" width="180"/>
</p>

# AMDE — Autonomous Machine Learning Discovery Engine

- **Current release: AMDE V8.0.0 (`amde-automl==8.0.0`, Git tag `v8.0.0`)** — **Published on GitHub Releases ONLY** (**NOT published on PyPI**; latest release on PyPI is `7.1.1`).
- **Verified wheel URL (`py3-none-any`, stdlib-first `dependencies = []`, pure-Python fallback):**
  `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.0/amde_automl-8.0.0-py3-none-any.whl#sha256=aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e`
- **Start here:** [`docs/GETTING_STARTED_V8.md`](docs/GETTING_STARTED_V8.md) · [`docs/releases/AMDE_V8_0_0_RELEASE_NOTES.md`](docs/releases/AMDE_V8_0_0_RELEASE_NOTES.md) · [`manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json`](manifests/v8.0.0/RELEASE_RECONCILIATION_V8_0_0.json) · [`benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md`](benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md)

> **Key V8.0.0 Transparency Disclosures:**
> - **Pure-Python wheel:** The published `amde_automl-8.0.0-py3-none-any.whl` was built with `AMDE_DISABLE_NATIVE_BUILD=1` and ships **zero** compiled Rust or C99 binaries (`native_backend: python_fallback`). Rust `_amde_v75_core` kernels are exercised in CI via `maturin` and require building from source.
> - **Transitive `scipy`:** `[v8-classic]` has zero direct SciPy, GBDT, Pillow, or `amde.aim_ultra` imports, **but `pip` installs `scipy` transitively via `scikit-learn>=1.3`**.
> - **Optional dependency advisories:** Core `amde-automl`, `[v8-classic]`, and `[v8-aim]` do **not** install `lightgbm` or `pillow`. Optional `[gbdt]`/`[v7-compat]`/`[all]` pull `lightgbm==4.7.0` (`CVE-2026-92786`, no upstream fix reported), and `[anmc-vision]` **plus `[viz]`/`[v7-compat]`/`[all]` (via `matplotlib`)** pull `pillow==13.0.0` (`CVE-2026-137940`, no upstream fix reported). Legacy `rust/Cargo.lock` emits `RUSTSEC-2024-0436` (`paste==1.0.15`, unmaintained; not bundled in wheel; `rust/amde_v75_core` has `0` advisories).
> - **Signing distinction:** Release wheel, sdist, CycloneDX SBOM, and `SHA256SUMS.txt` carry keyless Sigstore `.sigstore.json` bundles (run `52221706947`, `.github/workflows/v8-supply-chain-sign-prototype.yml`); Git tag `v8.0.0` (`a6a8b958...`) itself is **unsigned**. Published `amde_v8_security_report.json` did not gate on live `pip_audit_status.json` (`exit_code=1`) — see [`SECURITY.md`](SECURITY.md).
> - **Defaults & scope:** `anmc_mode="off"` default · **`medical_validity_status: NOT_ESTABLISHED`**.

**Distribution:** `amde-automl==8.0.0` on GitHub Releases (`Python 3.10`–`3.14`; `amde_v8.__version__ == "8.0.0"`, compatibility alias `amde.__version__ == "7.1.1"`)

AMDE is an open-source Python project for **automated machine learning on structured (tabular) data**, bounded symbolic discovery of optimizer-update rules, and reproducible offline experiment verification. Its unified repository consolidates V6/V7.1.1 (`amde-automl`), **AIM ULTRA GA** (`aim-ultra-ga-20261224`), V7.5 Foundation (`src/amde_v75`, `rust/amde_v75_core`), and V8 Discovery & Profiles (`src/amde_v8`).

> **Scope & Scientific Integrity:** AMDE V8.0.0 does **not** claim universal accuracy, memory, or speed superiority over AutoGluon, LightAutoML, FLAML, MLJAR, TPOT, Optuna, or other AutoML systems outside preregistered protocols. Track-A evaluates the pure-Python `[v7-compat]` (`AMDEClassifier`/`AMDERegressor`, `balanced_accuracy` objective) path against preset/default-configured contenders under a 60s/2 vCPU/2 GiB constraint — see [`AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md`](benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md).

- **Official Website / Portal:** <https://amde-autonomous-ml-discovery-engine.pages.dev/>
- **GitHub Releases (`v8.0.0` official source):** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.0>
- **PyPI (historical `7.1.1` only — `8.0.0` not published):** <https://pypi.org/project/amde-automl/> · <https://pypi.org/project/amde-v7-native/>
- **GitHub Repository:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine>
- **V8 Quick Start & Release Notes:** [`docs/GETTING_STARTED_V8.md`](docs/GETTING_STARTED_V8.md) · [`docs/releases/AMDE_V8_0_0_RELEASE_NOTES.md`](docs/releases/AMDE_V8_0_0_RELEASE_NOTES.md)
- **Track-A Constrained AutoML Benchmark:** [`benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md`](benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md) · [`RERUN5_REPRODUCIBILITY_AUDIT.md`](benchmarks/v8_track_a/results/RERUN5_REPRODUCIBILITY_AUDIT.md)
- **GC2-001 Historical Publication (2026-12-21):** [`docs/championship/GC2_ULTIMATE_001_HISTORICAL_PUBLICATION.md`](docs/championship/GC2_ULTIMATE_001_HISTORICAL_PUBLICATION.md) — verdict: `NO-GO`; not a validated championship ranking.
- **AIM ULTRA GA (`aim-ultra-ga-20261224`, `make_latest=false`):** [`docs/aim-ultra/STATUS.md`](docs/aim-ultra/STATUS.md) · [`docs/aim-ultra/FINAL_GO_AND_GITHUB_RELEASE_REPORT.md`](docs/aim-ultra/FINAL_GO_AND_GITHUB_RELEASE_REPORT.md) · [`docs/aim-ultra/QUAL003_EXTERNAL_RECEIPT.json`](docs/aim-ultra/QUAL003_EXTERNAL_RECEIPT.json)
- **V7.1.1 Historical Compatibility Anchor (immutable tag `v7.1.1`, root `SHA256SUMS.txt`):** [`docs/releases/AMDE_7.1.1_RELEASE_NOTES.md`](docs/releases/AMDE_7.1.1_RELEASE_NOTES.md) · [`docs/AMDE_V7_1_1_TECHNICAL_OVERVIEW.md`](docs/AMDE_V7_1_1_TECHNICAL_OVERVIEW.md) · [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) · [`docs/INSTALLATION.md`](docs/INSTALLATION.md)
- **Historical Source Archives & Changelog:** [`archive/ARCHIVE_INDEX.md`](archive/ARCHIVE_INDEX.md) · [`CHANGELOG.md`](CHANGELOG.md)
- **Issues & Security:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues> · [`SECURITY.md`](SECURITY.md)

---

## 1. Quick Installation (AMDE V8.0.0 — GitHub Releases Only)

> **Do NOT use `pip install "amde-automl[v8-classic]==8.0.0"`** — `8.0.0` is not on PyPI and that command fails. Always upgrade `pip` first (Windows Python 3.12.10's bundled `pip 25.0.1` emits metadata warnings against PEP 639 `Metadata-Version: 2.4`).

### Linux / WSL2 / macOS (Bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
WHEEL_URL="https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.0/amde_automl-8.0.0-py3-none-any.whl#sha256=aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e"
python -m pip install "amde-automl[v8-classic] @ ${WHEEL_URL}"
python -m pip check
amde-v8 info --human
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
$WHEEL_URL = "https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.0/amde_automl-8.0.0-py3-none-any.whl#sha256=aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e"
python -m pip install "amde-automl[v8-classic] @ $WHEEL_URL"
python -m pip check
amde-v8 info --human
```

Available extras on `WHEEL_URL`: `[v8-classic]` (CPU-first AutoML, core security-clean, `scipy` installed transitively via `scikit-learn`), `[v8-aim]` (`psutil` only, discovery + lazy AMF bridge), `[v8-full]` (`numpy`, `scikit-learn`, `scipy`, `psutil`), `[v7-compat]` (legacy `AMDEClassifier`/`AMDERegressor` with optional `lightgbm`/`pillow` advisories). See [`docs/GETTING_STARTED_V8.md`](docs/GETTING_STARTED_V8.md).

---

## 2. Release Status

| Release Line | Status | Distribution | Key Notes |
|---|---|---|---|
| **AMDE V8.0.0 (`v8.0.0`)** | **Current Release** | **GitHub Releases only** (`py3-none-any` pure-Python wheel) | Stdlib-first core, ANMC (`off` default), verified offline CLI replay, Sigstore-signed release artifacts (unsigned Git tag). Errata & V8.1 backlog documented in release notes. |
| **AIM ULTRA GA (`aim-ultra-ga-20261224`)** | Independent GA (`make_latest=false`) | GitHub Release (not on PyPI) | Integrated in unified repo; dedicated SLM permanently `DEPRECATED_BY_PRODUCT_DECISION`. |
| **AMDE V7.1 Stable (`v7.1.1`)** | Previous Stable / Immutable Anchor | **Latest on PyPI** (`amde-automl==7.1.1`, `amde-v7-native==7.1.1`) | Root `SHA256SUMS.txt` (`1,274` entries, `aedc09d1...`) preserved byte-identical. |
| **AMDE V6.0 (`v6.0.0`)** | Historical Baseline | GitHub / PyPI (`6.0.0`) | Preserved immutable. |

---

## 3. What AMDE Does & Edition Profiles

AMDE automates tabular pipeline search, evaluation, and reproducible experiment verification for **classification** and **regression**, plus research modules for bounded optimizer-rule discovery (`AlgIR`, `E-Graph`, optional `ANMC` specialists).

| Profile / Layer | CLI / API | Boundary |
|---|---|---|
| **CLASSIC** (`[v8-classic]`) | `amde-v8 discover`, `amde-v8 replay`, `AdaptiveDiscoveryEngine` | Offline CPU-first; SHA-256 WAL ledger; 6 Domain Packs; zero direct GBDT/AIM/SciPy imports (`scipy` installed transitively via `scikit-learn`). |
| **AIM Standalone** (`[v8-aim]`) | `amde-ultra`, `aim-ultra`, `amde_v8.algo_discovery` | Read-only AIM ULTRA GA adapter & lazy AMF `4.0.0` bridge; zero GBDT/GPU/LLM/SciPy deps. |
| **FULL** (`[v8-full]`) | Unified V7.5/V8 APIs | Combines Classic + AIM; optional specialist extras (`[anmc-*]`, `[gbdt]`, `[viz]`) remain explicit opt-in with `allow_auto_download=False`. |
| **V7.1.1 Compat** (`[v7-compat]`) | `AMDEClassifier`, `AMDERegressor`, `amde`, `amde-v7` | Retains V7.1.1 scikit-learn estimator API (`metric="balanced_accuracy"|"accuracy"|"macro_f1"` for classification; no `roc_auc`/`log_loss` training objective in `8.0.0`). |

### What AMDE is not
- Not a chatbot, hosted web service, or data-collection tool.
- Not a guarantee of outperforming a tuned baseline or competing AutoML system on an arbitrary dataset.
- Not medically validated (**`medical_validity_status: NOT_ESTABLISHED`**).
- Not an OS-level security sandbox against hostile code in the same Python process.

---

## 4. Quickstart Examples

### V8 `[v8-classic]` (Pure Python, Zero GBDT)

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
    print("Wine:", clf_rep.verification_status, clf_rep.cv_summary.get("selected_oof_log_loss"))

    X_r, y_r = load_diabetes(return_X_y=True)
    reg_rep = AdaptiveDiscoveryEngine(ws / "reg").discover_tabular(
        X_r, y_r, task="regression", time_budget_s=15.0, seed=42
    )
    print("Diabetes:", reg_rep.verification_status, reg_rep.cv_summary.get("selected_oof_rmse"))
```

### V7.1.1-Compat Estimators (`[v7-compat]`)

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from amde import AMDEClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
model = AMDEClassifier(time_budget=15, max_evaluations=12, random_state=42, use_stacking=False, verbose=1)
model.fit(X_train, y_train)
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))
```

For CSV CLI runs (`amde-v8 discover` / `amde-v8 replay`) and regression examples, see [`docs/GETTING_STARTED_V8.md`](docs/GETTING_STARTED_V8.md) and [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md).

---

## 5. Known Limitations (V8.0.0) & V8.1 Roadmap

- **Native Rust wheel not shipped in `v8.0.0`:** Prebuilt `amde-v75-core` abi3 wheels are planned for V8.1; `v8.0.0` release wheel runs `python_fallback`.
- **Classification objective gap:** `AMDEClassifier` lacks `roc_auc` and `log_loss` training objectives in `8.0.0` (planned for V8.1).
- **Multi-worker nondeterminism:** Track-A `rerun5` observed `0/5` identical model sizes and up to `18.15%` RMSE swing (`boston`) for `AMDE4Engine` under multi-worker wall-clock scheduling. Deterministic `max_evals` / barrier-ordered execution is planned for V8.1.
- **Supply-chain hardening:** Complete runtime-only CycloneDX SBOM (`hashes`, `dependencies`, licenses), SHA-pinned release workflow, live CVE gating in `security_supply_chain_audit.py`, and signed Git tags are planned for V8.1.
- **Historical V7.1.1 notes:** Preserved intact under [`docs/releases/AMDE_7.1.1_RELEASE_NOTES.md`](docs/releases/AMDE_7.1.1_RELEASE_NOTES.md) and [`docs/AMDE_V7_1_1_TECHNICAL_OVERVIEW.md`](docs/AMDE_V7_1_1_TECHNICAL_OVERVIEW.md).

---

## 6. Contributing, Docs Hub & License

- **Docs Hub:** [`docs/README.md`](docs/README.md) · **Architecture:** [`docs/architecture/UNIFIED_PLATFORM_ARCHITECTURE.md`](docs/architecture/UNIFIED_PLATFORM_ARCHITECTURE.md)
- **Experiments & Failure Knowledge:** [`experiments/README.md`](experiments/README.md) · [`failure-knowledge/README.md`](failure-knowledge/README.md)
- **Governance:** [`repository-governance/SINGLE_REPOSITORY_MASTER_REPORT.md`](repository-governance/SINGLE_REPOSITORY_MASTER_REPORT.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **License:** MIT License — see [LICENSE](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/main/LICENSE).
