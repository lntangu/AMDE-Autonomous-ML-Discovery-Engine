# AIM ULTRA — Verified Test & Check Evidence (2026-12-24)

All results recorded verbatim from actual runs on branch `amde/v7.5-foundation` (post-`be88eff` SLM-removal working tree; final exact-HEAD re-verification follows commit).

| Suite / Check | Environment | Command | Result | Exit |
|---|---|---|---|:---:|
| Full `tests/aim_ultra` | Win Py 3.12.10 (`.venv-aim-ultra`) | `pytest -q tests/aim_ultra` | `276 passed, 4 skipped, 1 failed` (`479.04s`); sole failure was `.split(":")` parse bug in new `test_research_manifest.py:206` | 1 -> 0 after fix |
| Fixed `test_research_manifest.py` | Win Py 3.12.10 (`.venv-aim-ultra`) | `pytest -q tests/aim_ultra/test_research_manifest.py` | `9 passed, 1 skipped` (`27.72s`) | 0 |
| SLM-removal & core-independence | Win Py 3.12.10 (`.venv-aim-ultra`) | `pytest -q tests/aim_ultra/test_slm_removal_and_core_independence.py` | `4 passed` (`11.68s`) | 0 |
| Full `tests/aim_ultra` (`-k` non-9P-double-hash) | WSL2 Ubuntu Py 3.14.4 | `PYTHONPATH=.:src python3 -m pytest -q tests/aim_ultra -k 'not test_live_repository_dual_domain_manifest_passes'` | **`280 passed, 1 deselected`** (`359.26s`, `0` failed, `0` skipped) | 0 |
| Cross-OS WSL2 `test_research_manifest.py` | WSL2 Ubuntu Py 3.14.4 | `PYTHONPATH=.:src python3 -m pytest -q tests/aim_ultra/test_research_manifest.py` | `9/9` fixture/safety tests passed; live reader listed `6,248` tracked files via read-only Windows `gitdir` translation (`task-2620`) | 1 (pre-regen) |
| Full `tests/unit` | Win Py 3.14.7 | `python scripts/run_unit_tests.py` | `703` tests: `681` passed, `17` skipped, `3` expected V7.1.1 manifest contract conflicts, `1` Win symlink error (`test_artifact_store_blocks_traversal_symlinks_and_nul`, passes on Linux), `1` load-sensitive (`test_two_round_campaign_re_evaluates_archived_genomes`) | 1 |
| Standalone `test_two_round_campaign` | Win Py 3.14.7 | `python -m unittest tests.unit.test_campaign.ResearchCampaignTests.test_two_round_campaign_re_evaluates_archived_genomes -v` | **`OK`** (`153.416s`, `recorded=2`) | 0 |
| Dual-anchor provenance verifier | Win Py 3.12.10 | `python scripts/aim_ultra/verify_v7_5_provenance.py --json` | `passed=true, error_count=0, release_manifest_byte_identical=true, v7_1_1_unchanged=1269/1274, deltas=5` | 0 |
| Public surface verifier | Win Py 3.14.7 | `python scripts/release/verify_v7_1_public_surface.py` | `PASS: 33 active surfaces checked` | 0 |
| Web/PWA verifier | Win Py 3.14.7 | `python scripts/v6/verify_web_pwa.py` | `PASS: 19 routes HTTP 200` | 0 |
| Release candidate gate | Node.js | `node --test .github/scripts/release-candidate-gate.test.cjs` | `10 passed, 0 failed` | 0 |
| Wheel / sdist build & `twine --strict` | WSL2 Ubuntu Py 3.14.4 | `python3 -m build && twine check --strict` | `whl=1,080,552 B`, `sdist=1,021,675 B`, `BAD=[]`, `PASSED` | 0 |
| Isolated wheel unpack & CLI smoke | WSL2 Ubuntu Py 3.14.4 | `zipfile.extractall` + `PYTHONPATH=site` import & `cli.main(['--help'])` | `ISOLATED_WHEEL_IMPORT_OK`, `ISOLATED_CLI_HELP_OK` (zero heavy ML/sklearn/numpy imports) | 0 |
| Static AST / secret / freeze audit | Win Py 3.12.10 | Custom AST + regex + `git diff 45374f6 -- scripts/quota_ops/` | `SCANNED=124 SECRETS=[] SYNTAX=[] UNSAFE=[] QUOTA_OPS_DIFF_BYTES=0` | 0 |

## Expected Non-Code Conflicts (Documented Honestly)

- `tests/unit/test_manifest_completeness.py` (3 tests) asserts `0` deltas vs V7.1.1 `SHA256SUMS.txt` (`aedc09d1...`), whereas V7.5 intentionally records `5` deltas in `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` (`README.md`, `pyproject.toml`, `src/amde/runtime/job.py`, `tests/unit/test_amde4_sota_upgrades.py`, `tests/unit/test_v7_1_1_native_and_hardware.py`). Protected `SHA256SUMS.txt` is NOT weakened or overwritten.
- `test_artifact_store_blocks_traversal_symlinks_and_nul` raises symlink privilege `ERROR` on non-elevated Windows; passes on Linux/WSL2.
