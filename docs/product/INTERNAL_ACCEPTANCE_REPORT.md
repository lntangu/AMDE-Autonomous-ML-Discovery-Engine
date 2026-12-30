# AMDE V8.0.1 — Internal Product Acceptance Report

Executed directly against the **immutable published `v8.0.1` GitHub Release artifacts** (`amde_automl-8.0.1-py3-none-any.whl` SHA-256 `53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501`, `amde_automl-8.0.1.tar.gz` SHA-256 `c9906edfd4dfa689bcbab5a4bc864d82d86dc16c821586c29507278f9a2dcf70`), inside isolated virtual environments with **spaces in paths** on Windows Python `3.14.7`.

## 1. Distribution Pre-Checks

- Wheel entry audit: **`377` entries, `0` forbidden entries** (no `tests/`, `slm_deprecated`, `.safetensors`, `.gguf`, `.pt`, `.pth`, `agkti_eng_pkg`, or `rust/target`).
- `python -m twine check --strict`: **`PASSED`** for both wheel and sdist (`rc=0`).
- Cross-platform Linux/macOS/Windows matrix coverage (`Python 3.10–3.14`): verified continuously via `AMDE CI` and `V7.5/V8 Unified Platform CI`.

## 2. Acceptance Matrix (`23 / 23 PASS`)

| ID | Edition / Env | Test Case | Observed Output / Evidence | Result |
|---|---|---|---|---|
| `ACC-CLS-01` | `win-py314-classic` | Fresh `[v8-classic]` install in path with spaces + `pip check` | `No broken requirements found.` | `PASS` |
| `ACC-CLS-02` | `win-py314-classic` | Lazy import zero heavy ML + version check | `OK 8.0.1 7.1.1` (no `numpy`/`sklearn`/`torch`/`lightgbm`/`scipy` loaded) | `PASS` |
| `ACC-CLS-03` | `win-py314-classic` | CLI `amde-v8 info` | `rc=0`, `1,139` B valid JSON | `PASS` |
| `ACC-CLS-04` | `win-py314-classic` | CLI `amde-v8 doctor` | `rc=0`, `1,227` B valid JSON | `PASS` |
| `ACC-CLS-05` | `win-py314-classic` | CLI `amde-v8 domain validate` | `rc=0`, `861` B valid JSON | `PASS` |
| `ACC-CLS-06` | `win-py314-classic` | CLI `amde-v8 anmc status` | `rc=0`, `280` B valid JSON | `PASS` |
| `ACC-CLS-07` | `win-py314-classic` | Wine classification + Diabetes regression + `WalEventLedger` + `ArtifactRegistry` | Wine `VERIFIED` (`oof_log_loss=0.054549`, bundle `3acd998e2acb...`), Diabetes `VERIFIED` (`oof_rmse=54.627548`), WAL chain valid (`seq=1`), CAS `eed09c39afb6` | `PASS` |
| `ACC-CLS-08` | `win-py314-classic` | CLI `amde-v8 replay` on Wine discovery bundle | `rc=0`, `ledger_head_seq=3`, `ledger_msg="OK"` | `PASS` |
| `ACC-CLS-09` | `win-py314-classic` | Clean uninstall `[v8-classic]` | `rc=0` | `PASS` |
| `ACC-CLS-10` | `win-py314-classic` | Offline reinstall (`--no-index --no-deps`) | `rc=0` | `PASS` |
| `ACC-AIM-01` | `win-py314-aim` | Fresh `[v8-aim]` install + `pip check` | `No broken requirements found.` | `PASS` |
| `ACC-AIM-02` | `win-py314-aim` | CLI `amde-v8 profile inspect --name aim` | `rc=0`, `1,887` B JSON | `PASS` |
| `ACC-AIM-03` | `win-py314-aim` | CLI `amde-v8 slice2 run --budget 6` (zero `numpy`/`sklearn`) | `rc=0`, `4,809` B JSON | `PASS` |
| `ACC-AIM-04` | `win-py314-aim` | CLI `amde-v8 failure-frontier list` | `rc=0`, `3,618` B JSON | `PASS` |
| `ACC-AIM-05` | `win-py314-aim` | Clean uninstall `[v8-aim]` | `rc=0` | `PASS` |
| `ACC-FULL-01` | `win-py314-full` | Fresh `[v8-full]` install + `pip check` | `No broken requirements found.` | `PASS` |
| `ACC-FULL-02` | `win-py314-full` | CLI `amde-v8 profile inspect --name full` | `rc=0`, `2,917` B JSON | `PASS` |
| `ACC-FULL-03` | `win-py314-full` | CLI `amde-v8 modality list` | `rc=0`, `3,092` B JSON | `PASS` |
| `ACC-FULL-04` | `win-py314-full` | CLI `amde-v8 distributed-status` | `rc=0`, `1,216` B JSON | `PASS` |
| `ACC-FULL-05` | `win-py314-full` | CLI `amde-v8 unified-status` | `rc=0`, `4,491` B JSON | `PASS` |
| `ACC-FULL-06` | `win-py314-full` | CLI `amde-v8 slice1 run --budget 4` (path with spaces) | `rc=0`, `5,794` B JSON | `PASS` |
| `ACC-ERR-01` | `win-py314-full` | Invalid CSV path error handling | `rc=2`, zero raw traceback | `PASS` |
| `ACC-FULL-07` | `win-py314-full` | Clean uninstall `[v8-full]` | `rc=0` | `PASS` |

## 3. Defects Caught & Corrected During Acceptance Testing

- CLI flag documentation check caught that `amde-v8 profile inspect` takes **`--name {classic,aim,full}`** (not a positional argument); corrected in [`docs/api/AMDE_V8_API_AND_CLI_REFERENCE.md`](../api/AMDE_V8_API_AND_CLI_REFERENCE.md).
- Confirmed exact `WalEventLedger` API (`append(event_id, event_type, payload)` and `verify_chain_streaming() -> tuple[bool, int, str]`) and `ArtifactRegistry.put_bytes(data) -> str`; documented in API reference.

## 4. Explicit Limitations Not Tested in This Matrix

- **`[v7-compat]`** was intentionally excluded from default acceptance venvs because it pulls upstream-unfixed `lightgbm==4.7.0` (`CVE-2026-92786`) and `pillow==13.0.0` (`CVE-2026-137940`).
- **Pretrained optional neural providers** (`torch`, `transformers`, `torchvision`, `onnxruntime`) and live Kaggle/cloud APIs were not executed in this offline CPU matrix.
- **TestPyPI / production PyPI live install** awaits owner dispatch of `.github/workflows/publish-v8-pypi.yml`.
- **Windows unprivileged symlink tests (`WinError 1314`)** skip locally and pass on Linux/macOS CI.
