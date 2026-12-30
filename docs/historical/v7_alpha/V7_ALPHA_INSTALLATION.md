# AMDE V7 Alpha Infinity — Installation Guide

**Package release:** `7.0.0a1`  
**Channel:** Alpha / pre-release  
**Recommended source:** official GitHub Release assets

## 1. Choose the correct files

Open <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.0.0a1> and download:

- one main `amde_automl-7.0.0a1-...whl` wheel matching Python version and operating system;
- optionally, one `amde_v7_native-7.0.0a1-...whl` wheel matching Windows/Linux if you want the separately distributed Rust/PyO3 runtime;
- `AMDE_V7_ALPHA_DISTRIBUTION_SHA256.txt` for checksum verification.

The main wheel assets target Windows AMD64 and Linux x86_64 with CPython 3.10–3.14. The native wheel is separately packaged and uses the `abi3` tag. There is no combined macOS Alpha wheel in this release.

## 2. Windows PowerShell example

For CPython 3.14 on Windows AMD64:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .\amde_automl-7.0.0a1-cp314-cp314-win_amd64.whl
```

Optional Rust runtime:

```powershell
python -m pip install .\amde_v7_native-7.0.0a1-cp310-abi3-win_amd64.whl
```

If PowerShell activation is blocked, do not change machine-wide execution policy merely to install AMDE. Call the virtual-environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install .\amde_automl-7.0.0a1-cp314-cp314-win_amd64.whl
```

## 3. Linux x86_64 example

For CPython 3.14 on a compatible manylinux_2_28 x86_64 Linux environment:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ./amde_automl-7.0.0a1-cp314-cp314-manylinux1_x86_64.manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl
```

Optional Rust runtime:

```bash
python -m pip install ./amde_v7_native-7.0.0a1-cp310-abi3-manylinux_2_28_x86_64.whl
```

Use the exact filenames downloaded from the release page. The examples above are for CPython 3.14 and x86_64 only.

## 4. Verify installation

```bash
python -c "import amde; print('AMDE version:', amde.__version__)"
python -c "from amde import AMDEClassifier, AMDERegressor; print('Estimator API: OK')"
python -m pip check
```

If the Rust native package is installed, run:

```bash
amde-v7 --version
amde-v7 info --json
amde-v7 devices --json
```

`native_rust: true` indicates that the native module loaded. A device listed in diagnostics is only discovered; it is not proof that GPU execution has been completed or qualified. `cuda_used` should remain false for the CUDA-free V7 native runtime.

## 5. Native wheel is optional for beginner AutoML examples

The basic `AMDEClassifier` and `AMDERegressor` API is provided by the main Python distribution. The Rust native package is a separate release artifact for the V7 native runtime. For a first tabular fit/predict walkthrough, install the main wheel first. Add the Rust wheel only when the feature you are testing needs it.

## 6. Package-index note

The V7 Alpha GitHub Release assets are the source of truth for the exact wheels in this pre-release. The public PyPI project page for `amde-automl` may still show the earlier `5.0.0` listing; do not assume `pip install amde-automl==7.0.0a1` is available until that exact version is visible on the package index.

## 7. Source build (contributors only)

A source build is not the recommended beginner route. It may require a compatible C toolchain and, for the Rust distribution, Rust stable/Cargo and maturin. Build the Python and Rust packages from the same reviewed source revision and run the clean-install and parity tests before relying on the result.

## 8. Alpha support boundary

- Supported release artifacts: Windows AMD64 and Linux x86_64, CPython 3.10–3.14.
- Separate Rust native wheels: Windows AMD64 and Linux x86_64.
- No combined macOS Alpha wheel.
- No universal GPU claim; optional device discovery is experimental.
- CPU execution does not require CUDA.
- `memory_limit_mb` is advisory, not a hard OS-enforced limit.
- OOD scores from the affected learning-rate selection path are exploratory until the V7.1 methodology correction is completed.

See [`docs/GETTING_STARTED_VI.md`](../../GETTING_STARTED_VI.md) for the beginner tutorial and [`docs/V7_1_STABLE_PRODUCT_REQUIREMENTS.md`](../../V7_1_STABLE_PRODUCT_REQUIREMENTS.md) for the next release requirements.