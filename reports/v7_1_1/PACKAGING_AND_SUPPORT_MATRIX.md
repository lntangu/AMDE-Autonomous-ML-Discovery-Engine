# AMDE 7.1.1 Packaging, Supply-Chain Audit & Support Matrix (Deliverable 12)

**Version:** `7.1.1` · **Branch / Candidate SHA:** `stabilization/amde-v7.1.1` @ `4eadededb1a5fb0e5d3572f075e6f8a28bcd0625` (prior `e065ec5bd97c15c53cc2d3147f9fbb9777624a8c` / `ec8511d5132a15242add9f53ab856ccd276101f5`, baseline `20aada9e491cbb28c97492c481b9b749451c75ae`)
**Build Tooling Verified:** `build 1.6.1`, `setuptools 78.1.1` / `84.2.1`, `wheel 0.48.0`, `maturin 1.16.0`, `twine 7.0.0`, `uv` clean virtualenvs.

---

## 1. Supply-Chain, Metadata & Dependency Audit (`pyproject.toml`, `rust/Cargo.toml`, `setup.py`, `MANIFEST.in`)

- **Version Synchronization:** `amde-automl==7.1.1` (`pyproject.toml:7`), `amde-v7-native==7.1.1` (`rust/crates/amde_py/pyproject.toml:7`), Cargo workspace `version = "7.1.1"` (`rust/Cargo.toml:11` & `rust/Cargo.lock`), `amde.__version__ == "7.1.1"`, `amde.v7.__version__ == "7.1.1"`, `config/default.json`, `src/amde/data/default.json`, `CITATION.cff`, `docs/CITATION.cff` (`date-released: 2026-12-16`).
- **License Consistency:** `MIT` across `pyproject.toml`, `LICENSE`, `rust/Cargo.toml`, `rust/crates/amde_py/pyproject.toml`, and `CITATION.cff`.
- **Portable Compiler Flags:** Grep across `setup.py`, `pyproject.toml`, `rust/`, and `src/` confirms **zero `-march=native` or `-C target-cpu=native` flags** (`setup.py` uses `-O3 -std=c99` / `/O2`; Rust uses workspace release profile `opt-level=3`, `lto="thin"`).
- **Core Dependencies (`pyproject.toml`):** `psutil>=5.9`, `numpy>=1.24`, `scipy>=1.10`, `scikit-learn>=1.3`, `lightgbm>=4.0`, `xgboost>=2.0.0`, `catboost>=1.2.0`, `pandas>=2.0`, `matplotlib>=3.7` (`requires-python = ">=3.10,<3.15"`).
- **Optional Extras Isolation (`pyproject.toml`):**
  - `[v6]` (`numpy`, `scipy`, `psutil`), `[v6-torch]` (`torch>=2.1` + V6 deps), `[monitoring]`, `[quantum]`, `[tabular]`, `[openml]`, `[benchmark]`, `[arena]`, `[arena-automl]`, `[arena-discovery]`, `[arena-statistics]`, `[arena-all]`, `[all]`, `[dev]`.
  - *Note on SemVer Patch Compatibility:* `[ml]`, `[gpu]`, and `[native]` are not separate extras in `7.1.1`; core ML backends ship in core `dependencies`, optional PyTorch ships in `[v6-torch]` / `[quantum]`, and Rust/PyO3 native runtime ships as the separate `amde-v7-native==7.1.1` distribution.
- **Linux `libgomp.so.1` & Windows DLL Loading Notes:**
  - On Linux systems without `/usr/lib*/libgomp.so.1`, `amde._native_runtime.preload_lightgbm_runtime()` probes and preloads `libgomp.so.1` from installed `torch/lib` or `scikit_learn.libs` before importing `lightgbm`, **without importing `torch`**. In a minimal Linux venv lacking both system `libgomp1` and `torch/lib`, LightGBM surfaces an explicit missing-`libgomp.so.1` error while AMDE continues cleanly on `sklearn`/`xgboost`/`catboost`.
  - On Windows AMD64 (`NOT VERIFIED` locally; CI workflows only), `xgboost`/`catboost`/`lightgbm` OpenMP/VC++ runtime DLL resolution depends on package import / `os.add_dll_directory` loading order.

---

## 2. Final Release-Candidate Distributions (`twine check --strict`: 6/6 PASSED)

Built from committed candidate `4eadededb1a5fb0e5d3572f075e6f8a28bcd0625` into scratch (`/home/lnta/.gemini/antigravity/scratch/teamwork_tmp/2459aab5-da50-485a-9071-178e50c4858b/dist_rc/`):

| Distribution Artifact | Size (Bytes) | SHA-256 Digest | Contents / `twine check --strict` |
|---|---|---|---|
| `amde_automl-7.1.1-cp312-cp312-linux_x86_64.whl` | `683425` | `dc72ffee03c5cff415224c1158a11efe78e05f89d89da12876e9d018bf922a33` | Full C99 CPython extension `_algir_native.cpython-312-x86_64-linux-gnu.so` + `_algir_core.so` (**PASSED**) |
| `amde_automl-7.1.1-py3-none-any.whl` | `630285` | `3f0be828a9e322eb8fb68407c99a5133fd1acb8c53b86fd6c2080f3360e21e44` | Pure-Python wheel (`AMDE_DISABLE_NATIVE_BUILD=1`), `0` `.so`/`.pyd`/`.dll` binaries (**PASSED**) |
| `amde_automl-7.1.1-py3-none-linux_x86_64.whl` | `648355` | `e6ccb98224a5875dba655e918424a310dd17d8ebf05ce58e2b2b18bf3002817a` | Python package + `_algir_core.so` (`amde_algir_step`, `amde_algir_instr_bytes`, `amde_algir_double_align`) + C99 sources (**PASSED**) |
| `amde_automl-7.1.1.tar.gz` | `628421` | `30690707198e1744273c1c1c2ee778e9ee07ca59bcaf7862d45a33020ed94e99` | Source distribution (`src/`, `config/`, `rust/`, `setup.py`, `pyproject.toml`, `LICENSE`) (**PASSED**) |
| `amde_v7_native-7.1.1-cp310-abi3-linux_x86_64.whl` | `2176998` | `d4edc0667676e5513e02db9e63eeea57b73ebf805dbed430d32ea018c8645f89` | Rust/PyO3 `abi3-py310` `_amde_v7_native` (`7.1.1`, `avx2+fma`, CUDA-free) (**PASSED**) |
| `amde_v7_native-7.1.1.tar.gz` | `68332` | `9dc078673d7a833031540f7e6ec721a98b9fe024c3b4c2d43d4545b177dd4c4f` | Rust workspace source distribution (`version = "7.1.1"`) (**PASSED**) |

---

## 3. Clean Virtualenv Installation, Quickstart & AMDE-Side GC2 Contract Verification

| Clean Venv Scenario | Verification Outcome |
|---|---|
| **Venv A (Python `3.14.4` Combined Native + Rust + GC2 Contract)** | Installed `amde_automl-7.1.1-py3-none-linux_x86_64.whl` + `amde_v7_native-7.1.1-cp310-abi3-linux_x86_64.whl`. Verified `AMDEClassifier` & `AMDERegressor` GC2 contract (`time_budget`, `max_evaluations`, `seed`, `holdout_size=0`, `verbose=0`), mixed Pandas DataFrame inputs without caller mutation, `predict`, `predict_proba` (finite, sum-to-1, `classes_` aligned), `budget_ledger_`, `ledger_sha256_` (64-hex SHA-256), `scoped_thread_limits(2)` (`from amde.v6.scheduler import scoped_thread_limits`, positional `int`, clean restoration on exit), `sklearn`/`xgboost`/`catboost` execution, `lightgbm` via `torch/lib/libgomp.so.1` preload without importing `torch`, **`20/20` `v7` native tests PASS**, and **`test_arena_core.py` `5/5` PASS** (with `pyyaml`) inside isolated `Venv A` (whereas host `~/.local` carries a stale pre-`7.1.1` `_amde_v7_native` shared library outside isolated venvs). |
| **Venv B (Python `3.12` Full C99 + Rust Build)** | Installed `amde_automl-7.1.1-cp312-cp312-linux_x86_64.whl` + `amde_v7_native-7.1.1-cp310-abi3-linux_x86_64.whl`. Verified `_algir_native` + `_algir_core.so` + `_amde_v7_native` (`17/17` tests PASS, `0` skipped in `test_v7_1_1_native_and_hardware.py` & native suites, with `c99_provider=c99_pep3118` and `c99_sanitize_calls=32`). |
| **Venv C (Python `3.14.4` Pure-Python Wheel & Sdist Fallback)** | Installed `amde_automl-7.1.1-py3-none-any.whl` and built `amde_automl-7.1.1.tar.gz` with `AMDE_DISABLE_NATIVE_BUILD=1 --no-cache`: `0` native binaries, full pure-Python/NumPy fallback **PASS**. |

### 3.1 GC2 Pin Update Readiness (Zero Modification to `/home/lnta/gc2_envs`)
- **Immutable Boundary Confirmation:** `/home/lnta/gc2_envs` and all separate GC2 workspaces were **NOT modified** during `7.1.1` stabilization.
- **AMDE-Side GC2 Readiness:** All GC2 adapter contracts (`AMDEClassifier`, `AMDERegressor`, `holdout_size=0` -> `_holdout_data_ is None`, `budget_ledger_`, `ledger_sha256_`, `scoped_thread_limits(n)`, mixed DataFrame non-mutation, `predict_proba` calibration/alignment) are verified against the validated `amde_automl==7.1.1` and `amde_v7_native==7.1.1` wheels (`SHA-256` digests in Section 2), ready for an external GC2 pin update after release publication.

---

## 4. Truthful Platform & Python Support Matrix (Section 7 L0–L6 Aligned)

| Platform | Python Versions | Verification Basis in `7.1.1` | Wheel / CUDA Scope (Section 7 L0–L6) |
|---|---|---|---|
| **Linux x86_64** (`Ubuntu 22.04+`, WSL2) | `3.12`, `3.14` (locally verified); `3.10`–`3.14` (CI matrix) | Local qualification + `ci.yml` + `publish-v7-alpha.yml` | Official `amde-automl` & `amde-v7-native` (`abi3`) wheels. CPU-first (**L0**); opt-in CUDA (**L5/L6** integration via `xgboost`/`catboost` on `Quadro P2000` `sm_61` + separate hybrid overlap); `torch 2.14.1+cu130` is **L4-capable** (`sm_75+`, `NOT VERIFIED` locally) and falls back cleanly to **L0** CPU on `sm_61`. |
| **Windows AMD64** (`10`, `11`, `Server 2022`) | `3.10`–`3.14` (CI matrix) | `.github/workflows/ci.yml` & `publish-v7-alpha.yml` *(**`NOT VERIFIED`** locally on this Linux host)* | Official `amde-automl` & `amde-v7-native` (`abi3`) wheels in release CI workflow; DLL loading-order sensitive for OpenMP backends. |
| **macOS** | `3.10`–`3.14` | `v7-rust-acr.yml` source/CI path only *(Apple MPS/NEON **`NOT VERIFIED`** locally)* | Pure-Python/source CI only; **no official combined macOS release wheels published**. |
