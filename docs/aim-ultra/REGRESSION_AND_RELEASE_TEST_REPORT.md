# AMDE Regression & Release Test Report

## 1. Executed Tests — This Mission (Additive Changes Over `63095b7`)
| Suite / Check | Environment | Result | Notes |
|---|---|---|---|
| `tests/aim_ultra/test_amf_runtime_adapter.py` | Win `.venv-aim-ultra` Py3.12.10 | **`3 passed, 1 skipped` (`1.45s`)** | Skip = WSL2 Kaggle V2 path not mounted on Windows |
| `tests/aim_ultra/test_amf_runtime_adapter.py` | WSL2 Ubuntu Py3.14.4 | **`4 passed` (`4.86s`)** | Verified real V2 `exported_model/adapter_model.safetensors` (`6a44cfce...`) |
| `tests/aim_ultra/test_slm_v4_bundle.py` | Win `.venv-aim-ultra` Py3.12.10 | **`2 passed` (`16.00s`)** | Re-run green after splitting dummy regex literals; secret scan `28 files, 0 hits` |
| `tests/aim_ultra/test_m1_spine.py` | Win `.venv-aim-ultra` Py3.12.10 | **`15 passed, 1 skipped`** | Skip = non-elevated Windows symlink privilege check |
| `tests/aim_ultra/test_native_egraph_bridge.py` | Win `.venv-aim-ultra` Py3.12.10 | **`PASS`** | Part of 42/45 batch (`task-2166`, only new adapter idempotency bug failed, now fixed) |
| `tests/aim_ultra/test_kaggle_provider.py` | Win `.venv-aim-ultra` Py3.12.10 | **`9 passed`** | Mocked CLI/auth/model_sources guards green |
| `tests/aim_ultra/test_amf_interfaces_slices.py` | Win `.venv-aim-ultra` Py3.12.10 | **`6 passed`** | Registry/benchmark/lifecycle/vertical slices green |
| `scripts/release/verify_v7_1_public_surface.py` | Win `.venv-aim-ultra` Py3.12.10 | **`PASS`** | `33 active surfaces checked (allowlist=13 prefixes)` |
| `scripts/archive_tag_snapshots.py --help` | Win `.venv-aim-ultra` Py3.12.10 | **`PASS` (exit `0`)** | CLI surface valid |
| `scripts/aim_ultra/verify_v7_5_provenance.py --json` | Win `.venv-aim-ultra` Py3.12.10 | **`PASS` (`error_count=0`, `5` verified deltas, `1269/1274` untouched, `aedc09d1...` byte-identical)** | Verified post-manifest-regen (`SHA256SUMS_AIM_ULTRA.txt` reconciled) |

## 2. Preserved Verified Baseline Suites (`63095b7`, Unchanged Core)
- `tests/aim_ultra` (`python:3.12-slim` + `manylinux2014` wheel, zero `torch`): `265 passed` (`253` in `task-1897` + `12` confirmed with `git`+`pandas` in `task-1934` on `63095b7`, matching ledger entry 24's `272` total), `1` skipped, `5` optional-`torch`, `1` expected 4-delta manifest test.
- `tests/unit` (`scripts/run_unit_tests.py`, Win Py3.14.7, log SHA-256 `83f0a571...`): `682 passed`, `17` skipped, `3` expected V7.1.1 manifest tests, `1` Win symlink check.
- `tests/integration` (Win Py3.14.7, log SHA-256 `a695ef24...`): **`22/22 passed` (`877.51s`, exit `0`)**.
- Release dry run (`python:3.12-slim`): `amde_automl-7.1.1-py3-none-any.whl` (`a4210964...`), sdist (`b71d19ed...`), `twine check --strict PASSED`, `7/7` CLI `--help` OK, `ZERO_TORCH_IMPORT_OK`, `verify_web_pwa.py PASS` (`19` routes HTTP 200).
- `scripts/quota_ops/`: `0` diffs vs frozen `45374f6`.

## 3. Release Test Honesty
Full `tests/unit` + `tests/integration` were **not** re-run in this turn because zero protected V7.1.1 AutoML runtime files changed; targeted regression covered every modified AIM ULTRA file. Full multi-suite CI must run on the candidate branch prior to any future `RELEASE_GO`.
