# AIM ULTRA — Kaggle Cloud Integration Runbook

**Provider Module:** `src/amde/aim_ultra/providers/kaggle.py`  
**Contract Base:** `src/amde/aim_ultra/providers/base.py`  
**Dependency Policy:** **Optional only.** Core `amde.aim_ultra` never requires `kaggle`, `kagglehub`, network access, or cloud credentials.

## 1. Supported Official Mechanisms

- **Official Kaggle CLI (`kaggle`)** — invoked as `shell=False` argument lists with validated slugs/paths and scrubbed worker environments:
  - `kaggle kernels push -p <bundle_dir>` (`--no-run` supported; `--accelerator <id>` explicit)
  - `kaggle kernels status <owner/slug>`
  - `kaggle kernels output <owner/slug> -p <out_dir>`
  - `kaggle datasets metadata / files / download`
  - `kaggle competitions submit` *(ALWAYS requires `allow_mutation=True` AND `explicit_user_approval=True`)*
- **Official `kagglehub` Python library (optional lazy import)** — `dataset_download()` and `model_download()` with pinned versions (`owner/slug/versions/<n>`). When absent, returns explicit `CAPABILITY_UNAVAILABLE` without crashing core imports.

## 2. Authentication & Zero-Secret Rules

Supported official authentication methods checked **by presence only** (AIM ULTRA never reads, logs, commits, or forwards secret values to LLM prompts):
1. `KAGGLE_API_TOKEN` environment variable (recommended for `kagglehub`).
2. `~/.kaggle/access_token` file (`%USERPROFILE%\.kaggle\access_token` on Windows).
3. `KAGGLE_USERNAME` + `KAGGLE_KEY` environment variables (classic CLI).
4. `~/.kaggle/kaggle.json` file (`chmod 600` on POSIX).
5. `~/.kaggle/credentials.json` file (Kaggle CLI 2.x OAuth session created via `kaggle auth login`, `chmod 600` on POSIX).

Check status safely:
```python
from amde.aim_ultra.providers import KaggleProviderAdapter
print(KaggleProviderAdapter().inspect_auth_status().to_dict())
```
No token contents are ever opened, printed, or cached.

## 3. Reproducible Notebook / Script Execution Workflow

1. Prepare a pinned local experiment directory and compute materialized dataset fingerprints (`data.py`).
2. Call `build_kernel_bundle(...)` — emits `kernel-metadata.json` (`is_private=True`, `enable_internet=False` by default), notebook/script artifact, and `bundle_sha256` manifest.
3. Review dataset licenses and competition rules in `DatasetGovernanceRecord` before attaching `dataset_sources` or `competition_sources`.
4. Explicitly call `push_kernel(..., allow_mutation=True)` (opt-in only; `bundle_sha256` idempotency prevents duplicate submissions).
5. Poll `get_kernel_status(slug)` until terminal (`complete` / `error` / `cancel_acknowledged`); halt immediately on quota/auth/429 permanent errors rather than retrying infinitely.
6. Retrieve logs and outputs via `download_kernel_outputs(slug, dest_dir, expected_sha256_map=...)`; verify every downloaded artifact SHA-256 and register provenance in `WalEventLedger`.
7. Record execution host honestly (`execution_location="kaggle_cloud"`, never mislabel CPU runs as GPU).

## 4. Dual-T4 (`sm_75`) GPU Honesty Rules

Embed `inspect_gpu_environment_snippet()` inside GPU kernels and parse output with `parse_gpu_probe_output()`:
- Keep `gpu_0` and `gpu_1` **strictly separate** — two 16 GiB T4 GPUs are **not** one shared 32 GiB VRAM pool.
- On Turing `sm_75` (T4), set `allow_bf16=False` (use `FP16` / `INT8` / `INT4` with calibration & pre/post accuracy checks).
- Never assume Kaggle supports hard 2 GiB cgroup v2 (`memory.max` / `memory.swap.max`); run `scripts/aim_ultra/probe_cgroup_v2.py` live and record `CAPABLE_VERIFIED` or `UNVERIFIED`.
- Compare local vs Kaggle runs only when dataset fingerprint, protocol version, compute budget, and evaluation methodology match.

## 5. Mutation & Safety Matrix

| Operation | Mutates Account / Quota | Required Flags |
|---|---|---|
| `inspect_auth_status()` | No (boolean existence only) | None |
| `discover_datasets()` / `get_kernel_status()` / `download_kernel_outputs()` | No (read-only) | Valid user auth |
| `build_kernel_bundle()` | No (local files only) | None |
| `push_kernel()` (`run=False`) | Yes (uploads kernel version) | `allow_mutation=True` |
| `push_kernel()` (`run=True`) | Yes (consumes quota) | `allow_mutation=True` |
| `submit_competition()` | Yes (irreversible external submission) | `allow_mutation=True` **AND** `explicit_user_approval=True` |
