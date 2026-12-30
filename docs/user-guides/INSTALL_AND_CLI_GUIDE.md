# AMDE V8.0.1 — Installation, Profiles & CLI Guide

Official unified repository: **`lntangu/AMDE-Autonomous-ML-Discovery-Engine`** (public).

Three logical product profiles (`classic`, `aim`, `full`) share one unified stdlib-first package (`amde-automl==8.0.1`, `dependencies = []`). See [`docs/product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md`](../product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md) and [`docs/api/AMDE_V8_API_AND_CLI_REFERENCE.md`](../api/AMDE_V8_API_AND_CLI_REFERENCE.md).

> **Distribution Status (`2026-12-30`):**
> - **PyPI (`amde-automl`):** **LIVE at `8.0.1`** (run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774), PEP 740 attested; see [`PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](../security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md)).
> - **TestPyPI (`amde-automl`):** **LIVE at `8.0.1`** (run [`52722783458`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52722783458)).
> - **GitHub Releases (`v8.0.1`):** Current published V8 release (`20` verified assets, `5/5` keyless Sigstore bundles).
> - **Pure-Python wheel:** Built with `AMDE_DISABLE_NATIVE_BUILD=1`; ships **zero** compiled Rust/C99 binaries (`native_backend: python_fallback`).
> - **`amde-v7-native` (`7.1.1`):** V7.1.1-only CUDA-free Rust package — **not** a V8 package.

## Supported Environments

| Platform | Python | Verification Basis | Hard RAM Enforcement |
|---|---|---|---|
| Linux x86_64 | `3.10–3.14` | `AMDE CI` + `V7.5/V8 Unified Platform CI` | Delegated systemd cgroup v2 (`ENFORCED`); unprivileged POSIX reports `MONITORED` |
| Windows x86_64 | `3.10–3.14` | `AMDE CI` + `V7.5/V8 Unified Platform CI` | Physical RSS `UNSUPPORTED`; opt-in commit-charge containment via `allow_win32_commit_limit=True` (`ENFORCED_COMMIT_ONLY`, see [WINDOWS_JOB_OBJECT_DESIGN.md](../architecture/WINDOWS_JOB_OBJECT_DESIGN.md)) |
| macOS ARM64 | `3.12` | `V7.5/V8 Unified Platform CI` | `UNSUPPORTED` |

## Official Install (PyPI Primary + GitHub Release Mirror)

Verified wheel SHA-256 (`53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501`):

```text
https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.1/amde_automl-8.0.1-py3-none-any.whl#sha256=53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501
```

### Linux / macOS / WSL2 (Bash)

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

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "amde-automl[v8-classic]==8.0.1"
# Alternative SHA-256-pinned GitHub Release wheel:
# $WHEEL_URL = "https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/download/v8.0.1/amde_automl-8.0.1-py3-none-any.whl#sha256=53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501"
# .\.venv\Scripts\python.exe -m pip install "amde-automl[v8-classic] @ $WHEEL_URL"
.\.venv\Scripts\python.exe -m pip check
```

Swap `[v8-classic]` for `[v8-aim]`, `[v8-full]`, or `[v7-compat]` as needed (note `[v7-compat]` pulls optional `lightgbm==4.7.0` and `pillow==13.0.0`, which have open unfixed advisories as of `2026-12-29`).

## Offline Install & Local Wheel Build

```bash
# Build pure-Python wheel from checkout (~1.5 MB):
AMDE_DISABLE_NATIVE_BUILD=1 python3 -m build --outdir dist/

# Offline install without network access (zero deps base, or point --find-links to a wheelhouse):
python3 -m pip install --no-index --no-deps dist/amde_automl-8.0.1-py3-none-any.whl
# With pre-downloaded wheelhouse for [v8-classic]:
python3 -m pip install --no-index --find-links ./wheelhouse "amde-automl[v8-classic] @ file:///$(pwd)/dist/amde_automl-8.0.1-py3-none-any.whl"
```

> **Sdist note:** In `v8.0.1`, `MANIFEST.in` prunes `rust/amde_v75_core/target` so sdist size stays `~1.57 MB` (even if Rust artifacts exist locally). `setup.py` also falls back cleanly without a C compiler. Optional read-only AGKTI knowledge package (`vendor/agkti_eng_pkg_v1.1.0`) is **not** shipped inside the wheel; pass `--agkti <path>` when running from a checkout or external copy.
>
> **Versioning Note:** Package metadata `amde-automl` and `amde_v8.__version__` are `"8.0.1"`; `amde.__version__` remains `"7.1.1"` for V7.1.1 backward compatibility.

## Quickstart CLI Commands (`amde-v8`)

Every command emits deterministic RFC-8259 JSON by default (pass `--human` for compact output) and exits `2` with structured `{"error", "message", "hint"}` on invalid inputs.

```bash
# 1. Inspect runtime & environment
amde-v8 info --human
amde-v8 doctor
amde-v8 profile list
amde-v8 capabilities --profile classic
amde-v8 domain list
amde-v8 domain validate
amde-v8 modality list
amde-v8 anmc status

# 2. Run verified adaptive discovery on CSV (zero pandas needed; default execution_profile=governed_deterministic)
#    Add `--execution-profile extreme_performance` to opt into feature evolution, stacking & delayed pruning
#    (`allow_gpu=False` remains default; `[v8-full]` alone does NOT enable `extreme_performance`).
amde-v8 discover \
  --csv my_data.csv \
  --target label \
  --task classification \
  --out ./out_run \
  --engine adaptive \
  --time-budget-s 30

# 3. Independently verify saved CAS plan, report, WAL ledger & VerificationReceipt
amde-v8 replay --ws ./out_run --bundle <report_artifact_sha256>

# 4. Deterministic fixed-budget pipeline
amde-v8 discover \
  --csv my_data.csv \
  --target label \
  --task classification \
  --out ./out_pipe \
  --engine pipeline \
  --budget 4

# 5. Built-in synthetic slices, governance & diagnostics
amde-v8 slice1 run --out ./out_s1 --budget 4
amde-v8 slice2 run --out ./out_s2 --budget 18
amde-v8 slice3 run --out ./out_s3 --seeds 10
amde-v8 distributed-status
amde-v8 failure-frontier list
amde-v8 kaggle checklist
amde-v8 benchmark-audit --evidence-dir evidence/
amde-v8 compute-plan
```

## Troubleshooting

- **Windows `pip 25.0.1` warning on `pip check`:** Bundled `ensurepip` warns against PEP 639 `Metadata-Version: 2.4`; run `python -m pip install --upgrade pip` first.
- **PowerShell script activation blocked:** Call `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\amde-v8.exe` directly without weakening execution policy.
- **`agkti_package_verified: false` / `aim_ultra_ga_verified: false` in wheel-only installs:** Expected outside a Git checkout without `--agkti <path>` or `AMDE_AIM_ULTRA_GIT_DIR`.
- **`native_contract: "python_reference"` / `native_core_loaded: false`:** Expected in the pure-Python `v8.0.1` wheel (`python_fallback` active).
- **`memory_limit_enforced: false`:** Expected without delegated Linux cgroup v2 hard limits.
- **Paths containing spaces:** Supported and tested on Windows/POSIX clean-venv installs.

## Uninstall & Rollback

```bash
python -m pip uninstall -y amde-automl
# Optional rollback to PyPI V7.1.1:
python -m pip install "amde-automl==7.1.1"
```
