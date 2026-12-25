# AIM ULTRA — Verified Test & Check Evidence (Exact Candidate `63b2a27`)

All suites below executed sequentially (zero CPU/disk contention) on frozen candidate **`63b2a27e145db30c7835a3109b83acd2e58992c4`** (`amde/v7.5-foundation`). Subsequent doc-only commit changes zero `src/`, `scripts/`, or `tests/` bytes.

| Suite / Check | Environment | Command | Result | Exit |
|---|---|---|---|:---:|
| Full `tests/aim_ultra` | Win Py 3.12.10 (`.venv-aim-ultra`) | `pytest -q tests/aim_ultra` | **`277 passed, 0 failed, 4 skipped`** (`385.33s`) | 0 |
| Full `tests/aim_ultra` (**zero deselections**) | WSL2 Ubuntu Py 3.14.4 | `PYTHONPATH=.:src python3 -m pytest -q tests/aim_ultra` | **`281 passed, 0 failed, 0 skipped`** (`840.67s`) | 0 |
| Full `tests/unit` | Win Py 3.14.7 | `python scripts/run_unit_tests.py` | **`703` tests: `682` passed, `17` skipped, `3` failures, `1` error** (`792.145s`; `test_two_round_campaign_re_evaluates_archived_genomes` **passed naturally**) | 1 |
| Linux symlink security test | WSL2 Ubuntu Py 3.14.4 | `python3 -m unittest tests.unit.test_v7_1_1_challenger_regressions.TestChallengerPolyglotAndSecurity.test_artifact_store_blocks_traversal_symlinks_and_nul -v` | **`ok`** (`0.001s`) | 0 |
| `tests/integration/test_engine` (on `b9a5b80`, identical src) | Win Py 3.14.7 | `python -m unittest tests.integration.test_engine -v` | **`6/6 OK`** (`520.870s`) | 0 |
| `FinalAcceptanceClosureTests` | Win Py 3.14.7 | `python -m unittest tests.integration.test_final_acceptance_closure tests.integration.test_hard_deadline_integration -v` | Closure **`4/4 OK`** (10/10 deadlines <= 341 ms, 12-step kill, 3 paths, SQLite integrity); `HardDeadlineIntegrationTests` Run 7/10 hit pre-existing V7.1.1 `_safe_append_event` NTFS race (`amde2.py:1686`) | 1 |
| Dual-anchor provenance (Windows) | Win Py 3.12.10 | `python scripts/aim_ultra/verify_v7_5_provenance.py --json` | **`passed=true, error_count=0, unchanged=1269/1274, deltas=5, research=4982, tracked=6258, overlap=0, missing=0, extra=0`** | 0 |
| Public surface verifier | Win Py 3.14.7 | `python scripts/release/verify_v7_1_public_surface.py` | **`PASS: 33 active surfaces checked`** | 0 |
| Web/PWA verifier | Win Py 3.14.7 | `python scripts/v6/verify_web_pwa.py` | **`PASS: 19 routes HTTP 200`** | 0 |
| Release candidate gate | Node.js | `node --test .github/scripts/release-candidate-gate.test.cjs` | **`10 passed, 0 failed`** | 0 |
| Static AST / secret / archive / evidence audit | Win Py 3.12.10 | Custom AST+regex + SHA-256 + `git diff` | `124` Py files, `0` secrets, `0` syntax errs, `0` unsafe calls, `8/8` SLM archive OK, `0` `quota_ops` diffs, `0` historical evidence diffs | 0 |
| Native wheel + sdist + `twine --strict` | Win Py 3.14.7 | `python -m build && twine check --strict` | `cp314-win_amd64.whl` (`1,106,260 B`, SHA-256 `77a9a80d...`), `tar.gz` (`1,025,562 B`, SHA-256 `fd004855...`), **`PASSED`** | 0 |
| Pure wheel + `psutil`-only clean venv | Win Py 3.14.7 | `AMDE_DISABLE_NATIVE_BUILD=1 python -m build` + venv install + `--help` | `py3-none-any.whl` (`1,080,148 B`, `BAD=[]`), **`CLEAN_VENV_PSUTIL_ONLY_IMPORT_OK`**, `amde-ultra` & `aim-ultra` print help (zero heavy ML/NumPy/sklearn) | 0 |

## Exact Remaining Non-AIM-ULTRA Unit/Integration Findings

1. **`tests/unit/test_manifest_completeness.py` (`3` failures):** Expected V7.1.1 single-manifest contract conflict (`SHA256SUMS.txt` `aedc09d1...` holds `1,274` V7.1.1 entries; V7.5 dual-anchor tracks `5` explicit deltas + `4,982` research entries). Neither root `SHA256SUMS.txt` nor protected test weakened.
2. **`tests/unit/test_v7_1_1_challenger_regressions.py::test_artifact_store_blocks_traversal_symlinks_and_nul` (`1` error on Win):** Requires non-elevated Windows symlink privilege; verified **`OK` (`0.001s`)** on WSL2 Linux.
3. **`tests/integration/test_hard_deadline_integration.py::test_ten_run_hard_deadline_suite` (Run 7/10):** Pre-existing V7.1.1 Windows NTFS telemetry-append race in protected `src/amde/runtime/amde2.py:1686` (`_safe_append_event` silently dropped `hard_termination_requested` while termination still completed cleanly: `trigger=0.003s`, `overshoot=0.28s`, `mechanism=job_object`, `PIDs alive=0`, `DB integrity=True`, `state=stopped`). Protected `amde2.py` kept unmodified.

## Benchmarks Verified on Exact `63b2a27` (Windows Py 3.12.10)

- `core_import` (`n=5`): `242.39 ms` (`21.84 MiB` RSS)
- `cli_import` (`n=5`): **`382.01 ms` (`27.07 MiB` RSS)** (vs `3,662.79 ms` / `122.96 MiB` baseline; `ZERO_HEAVY_ML_OK`)
- `cli_help_startup` (`n=3`): **`385.73 ms` (`27.12 MiB` RSS)** (vs `3,428.27 ms` / `123.07 MiB` baseline)
- `HybridSemanticMemoryIndex` (`500` docs, `30` queries): **`5.22 ms` median (`p95 9.73 ms`)**, bit-identical top-5 (`r_0: 0.817338`)
- `WalEventLedger` (`200` events, `synchronous=FULL`): `357.21 ms` append (`1.79 ms/event`), `11.37 ms` streaming verify (`valid=True`)
- `UnifiedDiscoveryEngine` (`seed=42, max_evals=5`): `4,422.9 ms` (`best_verified_score=0.764153`, `5/5` verified), `peak_rss=131.35 MiB`
