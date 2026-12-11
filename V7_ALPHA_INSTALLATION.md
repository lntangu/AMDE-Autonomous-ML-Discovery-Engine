# AMDE V7 Alpha Installation and Build Guide

Status: candidate instructions; no V7 Alpha artifact is published.
Package version: 7.0.0a1
Python metadata range: >=3.10,<3.15

## Install from the source checkout

The name amde-automl on package indexes may currently resolve to V6. Until an Alpha release is published, use the V7 branch checkout:

~~~powershell
git clone --branch research/amde-v7-rust-native-acr https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git
cd AMDE-Autonomous-ML-Discovery-Engine
python -m pip install .
~~~

A compatible C compiler builds the C99 extension and portable shared library when available. If the native build is unavailable, the Python fallback remains usable.

## Build and install Rust/PyO3

Install Rust stable and maturin, then run from the repository root:

~~~powershell
python -m pip install maturin
maturin build --release -m rust/crates/amde_py/Cargo.toml -i python -o dist_v7
python -m pip install --no-deps dist_v7/amde_v7_native-7.0.0a1-*.whl
~~~

The Rust binding is a separate amde-v7-native distribution using abi3-py310. Build it from the same source revision as the Python package. If it is absent, amde.v7.native reports Rust unavailable and uses the Python fallback.

## Verify an installation

~~~powershell
python -c "import amde, importlib.metadata as m; print(m.version('amde-automl'), amde.__file__)"
amde-v7 --version
amde-v7 --help
amde-v7 info --json
amde-v7 devices --json
amde-v7 dispatch --dim 64 --steps 80 --json
amde --version
amde --help
amde doctor --json
python -m pip check
~~~

For native qualification, inspect the imported module paths and confirm native_rust is true in info --json. cuda_used should remain false. A compiled wgpu feature may enumerate Vulkan or DirectX devices; enumeration is not proof of GPU execution. ACR memory_limit_mb is advisory, not a hard process limit.

For dependency-isolated verification, use an environment whose pyvenv.cfg says include-system-site-packages = false. Install dependencies declared for the test scope; install the Rust wheel separately. Verify imports resolve only from that environment, run CLI/API checks, and run pip check. Do not import from the source checkout during installed-package tests.

## Build Python wheel and source distribution

~~~powershell
python -m pip install build twine
python -m build --outdir dist
python -m twine check --strict dist/*
~~~

The sdist installs its declared build requirements in an isolated build environment. A suitable compiler is needed to produce the C99 components. Install wheel and sdist into separate clean environments.

## Latest local package evidence

A temporary snapshot of 220 tracked package source/configuration files was copied after the README rewrite. It included current staged/unstaged tracked contents. The repository remained dirty and uncommitted, so these are working-tree artifacts, not final-candidate release artifacts.

| Artifact | Size | SHA-256 | Local result |
|---|---:|---|---|
| amde_automl-7.0.0a1-cp314-cp314-win_amd64.whl | 661,207 bytes | 46179dfd3d0a04e6c5dcb7bfbdbd8ccec27a7ba8cb632e5a5c054e301a27e022 | Build and Twine strict pass; isolated install and pip check pass; version, API, CLI, Rust/PyO3, C99 extension and ctypes DLL fallback smoke pass. |
| amde_automl-7.0.0a1.tar.gz | 575,221 bytes | 651779ce1766396ccd4e26e6d0e899d23e0a273cd7cc56791bfc23125b395922 | Build isolation, Twine strict, isolated sdist install, pip check, API, CLI, Rust/PyO3, C99 extension and ctypes DLL fallback smoke pass. |
| amde_v7_native-7.0.0a1-cp310-abi3-win_amd64.whl | 2,378,813 bytes | ce35d0398459ba45df2c24c5d94c1cefed4f169a87245b611256fbacca3d2cd0 | Separate Rust/PyO3 wheel loaded with both Python distributions on local Windows x64. |

The latest corrected full native-backed suite on the current source overlay reported 581 passed, 17 optional PyTorch skips, 0 failed, 2 warnings, and 66 subtests on Windows CPython 3.14.7. All 198 Python source files matched the worktree and Rust/PyO3 and C99 loaded. This was not an installed-wheel qualification or exact-commit run. The wheel and sdist listed above are historical dirty-snapshot artifacts: both contain 197 Python files and omit the current `src/amde/_native_runtime.py`; rebuild them from the reviewed candidate before release. Their previous Twine, install, CLI, and native-load checks do not qualify the current source.

Logs are in evidence/handoff_logs. The temporary venv Scripts/python.exe launchers were absent during final smoke. Their configurations disabled system site packages. The checks used the base interpreter with -S and only the corresponding isolated site-packages added to sys.path; global site-packages were not available. Earlier full unit tests ran before the launcher disappeared.

## Platform status

The intended Alpha package matrix is Ubuntu/Linux x86_64 and Windows AMD64 on Python 3.10 through 3.14. The separate Rust CI also runs macOS jobs, but the combined Python+C99+Rust distribution is not built for macOS; macOS is not a supported Alpha installation target. Local packaging and tests cover Windows x64/Python 3.14.7 only. The exact candidate has not passed the required Linux/Windows and Python-version matrix. No Alpha package has been published to PyPI.
