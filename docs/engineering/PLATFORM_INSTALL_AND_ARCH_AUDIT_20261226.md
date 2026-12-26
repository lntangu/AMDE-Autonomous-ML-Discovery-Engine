# Platform Installation, Performance & Architecture Audit (`2026-12-26`)

**Clean-venv evidence:** [`evidence/platform_install_and_perf_v1.json`](../../evidence/platform_install_and_perf_v1.json)
**Adaptive stress evidence:** [`evidence/classic_adaptive_stress_bench_v1.json`](../../evidence/classic_adaptive_stress_bench_v1.json)
**Canonical E2E tests:** [`tests/test_v8_full_canonical_integration.py`](../../tests/test_v8_full_canonical_integration.py)

## 1. Clean-Venv Classic Wheel Install & Startup Profile (`Python 3.12.15`, `scikit-learn 1.10.0`)

Built `amde_automl-7.1.1-py3-none-linux_x86_64.whl` into isolated `/tmp`, installed `--no-deps` with **only** `numpy`, `scipy`, `scikit-learn`, and `psutil` (`torch`, `transformers`, `lightgbm`, `xgboost`, `catboost` all absent):

| Check | Result | Elapsed (ms) |
|---|---|---:|
| `import amde_v8` (cold) | `rc=0` (`8.0.0rc1`) | `23.44` |
| `import amde_v75` (cold) | `rc=0` | `23.51` |
| `amde-v8 --help` | `rc=0` | `114.38` |
| `amde-v8 capabilities` | `rc=0` | `119.17` |
| `amde-v75 --help` | `rc=0` | `161.44` |
| `CapabilityRegistry.query(classic)` | `6` capabilities | `6.62` |
| `WalEventLedger` (`10` appends + `verify_chain_streaming`) | `ok=True`, `count=10` | `3.99` |
| `ArtifactRegistry` (put + get + `verify_all`) | `ok=True`, `count=1` | `0.71` |
| `ExperimentStore` (register dataset + record run) | `ok=True` | `1.06` |

**Packaging finding (preserved unchanged for `v7.1.1` compatibility):** `pyproject.toml` base `dependencies` still include `lightgbm>=4.0`, `xgboost>=2.0.0`, `catboost>=1.2.0`, `pandas>=2.0`, and `matplotlib>=3.7`. Consequently, `pip install amde-automl[v8-classic]` installs those libraries unless a separate lightweight `amde-v8-classic` distribution or optional-dependency split is introduced in a future major version.

## 2. Resource Management Truth (`ResourceControllerV2`)

- **Backend:** `linux_proc_rss_monitor`
- **Configured limit:** `2048.0 MB`
- **OS-enforced limit:** `null` (`enforcement_level: MONITORED`, **`memory_limit_enforced: false`**)
- **Reason:** `NOT_AVAILABLE_IN_RUNNER:cgroup_v2_root_not_writable_unprivileged`
- Hard memory and wall-clock ceilings in benchmark harnesses are enforced externally via `/proc` process-group `VmRSS` polling + `SIGTERM`/`SIGKILL`.

## 3. Architecture-Wide Audit Summary

- **Zero circular imports:** Walked and imported all **`43`** `amde_v8.*` modules in **`268.6 ms`** with **`0` failures**.
- **Canonical foundation preserved:** `WalEventLedger`, `ResourceControllerV2`, `ArtifactRegistry`, and `ExperimentStore` are reused directly by the new cross-modal E2E integration tests without duplicate stores or ledgers.
- **Minor duplication noted (low risk, left intact):** `neural_providers.cross_modal_retrieve_and_fuse` offers weighted late-fusion ranking over precomputed embeddings alongside `modalities.cross_modal.cross_modal_retrieval` (both reuse `l2_normalize`/`cosine_sim`).
- **Dependency honesty:** `amde.v8.neural.text.hf_transformer` and `amde.v8.neural.audio.wav2vec2` declare `required_deps=("torch", "transformers")` and accurately report `runnable=False` when `transformers` is missing.
- **No unsafe execution introduced:** Zero `eval`, `exec`, or dynamic shell execution added; `security_supply_chain_audit.py` remains `0` AST unsafe findings and `0` secret findings.

## 4. Security Advisory Status (Verified Live `2026-12-26`)

- `lightgbm==4.7.0` (`CVE-2026-92786`): no upstream fix (`latest=4.7.0`); vulnerable path N/A.
- `pillow==13.0.0` (`CVE-2026-137940`): no upstream fix (`latest=13.0.0`); RGB-only mitigated / tensor-native.
- `paste==1.0.15` (`RUSTSEC-2024-0436`): unmaintained crate in legacy `v7.1.1` root `Cargo.lock`.
- `setuptools==78.1.0` (isolated `/tmp/amde_hf_env` only): `84.2.1` available; `torch`/`transformers`/`tokenizers`/`huggingface-hub`/`safetensors` have `0` advisories.
- **Signing status:** `UNSIGNED_SHA256_VERIFIED_ONLY`.
