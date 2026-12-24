# AMDE AIM ULTRA — Final GO & GitHub Publication Report

**Updated:** 2026-12-24 (UTC+07:00)  
**Branch:** `amde/v7.5-foundation`  
**Pull Request (Draft):** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/44>  
**Verified CI Commit:** `b8c743362abeb6617c51c1092d87ac25351ec7f2`

---

## A. Product Status (Separated Truthfully)

| Status Flag | Value | Basis / Evidence |
|---|:---:|---|
| **`SOFTWARE_READY`** | **YES** | Dedicated SLM removed (`DEPRECATED_BY_PRODUCT_DECISION`), local full suites pass (`277/4skip` Win Py3.12, `281/281` WSL2 Py3.14 zero deselections, `682/703` Win Py3.14 with `test_two_round_campaign` passing), independent code/doc audit **`PASS` (`0C/0H/0M/0m`)** on `f683827`, GitHub Actions `AIM ULTRA Foundation` **`8/8 PASS`** (`51562389564`). |
| **`GITHUB_PUBLICATION_READY`** | **YES (Draft PR #44)** | Branch pushed cleanly without force-push; Draft PR #44 open targeting `release-amde-automl`; `SECURITY.md`, `CODE_OF_CONDUCT.md`, PR template, Dependabot, `docs/README.md`, `docs/development/BRANCH_STRATEGY.md`, updated `README.md`, `QUAL-003` runbook/validator/cloud-replay workflow all live; `Cloudflare Pages` passed. |
| **`AIM_ULTRA_GO`** | **NO** | **`QUAL-003 (Q-10)`** has achieved **cloud-VM host-independent replay** (`51562389605`, `VERIFIED_MATCH`) but **NOT** independent **third-party human operator attestation** as required by `Q-10`. Release version/CI pins (`pyproject.toml` `7.1.1`, `publish-pypi.yml` `v6.*`, `release-candidate-gate.cjs` `v7.1.1`) and owner sign-off also remain pending. |
| **`GITHUB_RELEASED`** | **NO** | No stable/GA GitHub Release, release tag, PyPI publish, or merge to `release-amde-automl` has been executed. |

---

## B. GitHub Topology

- **Default branch:** `release-amde-automl` (`1c7b138`, protected baseline `v7.1.1` + PR #37/#38 + GC2-001 docs; kept as default to avoid breaking PyPI/Pages/doc URLs — see [BRANCH_STRATEGY.md](../development/BRANCH_STRATEGY.md)).
- **Canonical V7.5 / AIM ULTRA integration branch:** `amde/v7.5-foundation` (verified CI commit `b8c743362abeb6617c51c1092d87ac25351ec7f2`, tracking `origin/amde/v7.5-foundation`).
- **Pull Request:** Draft PR `#44` (`amde/v7.5-foundation` -> `release-amde-automl`): <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/44>
- **Local safety backup:** `backup/pre-github-pub-f683827` -> `f683827ffc3c1eb542d512ba4c2f57b08b016a91`
- **Immutable release tags (untouched):** `v7.1.1` (`4ea46e661f33b83a02b93173a3447ea8b40d80e6` -> `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`), `v7.1.0`, `v7.0.0a1`, `v6.0.0`, ...
- **Preserved open PRs / branches (zero destructive deletion):** PR `#43`/`#42` (branding emblem already integrated), PR `#41`/`#40` (VCFE v3 research), PR `#39`/`#36`/`#28`/`#27` (GC2), PR `#35` (benchmark).
- **Branch protection note:** `gh api .../branches/release-amde-automl/protection` returned `404 Branch not protected` — owner should enable branch protection / required checks in GitHub Settings.

---

## C. Code, CI Repairs & Evidence

### Root Causes Fixed During GitHub Publication
1. **CRLF vs LF SHA-256 mismatch on GitHub Actions (`9291d77`):**
   - Root cause: `docs/aim-ultra/QUAL001_LOCAL_HOST_EVIDENCE.json` and `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json` had `i/lf` in Git index but `w/crlf` on Windows disk, causing `SHA256SUMS_AIM_ULTRA.txt` and `QUAL003` pin to record CRLF digests while GitHub Actions checked out LF bytes.
   - Fix: normalized both working-copy files to canonical LF (`REMAINING_I_LF_W_CRLF: []`), updated `EXPECTED_PACKAGE_SHA256` to canonical Git LF blob `42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5`, added `git config --global core.autocrlf false` before `actions/checkout@v4` in both AIM ULTRA workflows, and regenerated `SHA256SUMS_AIM_ULTRA.txt`.
2. **Optional PyTorch split & Windows `PYTHONPATH` separator (`b8c7433`):**
   - Root cause: `PYTHONPATH: ".:src"` uses POSIX `:`, breaking Windows collection (`No module named 'amde'`), and `5` optional-PyTorch AMF training/pipeline tests require `torch` + `safetensors`.
   - Fix: added `python -m pip install --no-deps -e .` + `PYTHONPATH: ${{ github.workspace }}`, registered `requires_torch` marker in `tests/aim_ultra/conftest.py`, kept the `6` OS/Python cells 100% `torch`-free, and added a dedicated **`AMF Optional PyTorch/SafeTensors CPU Contracts`** job (`ubuntu-22.04`, CPU-only `torch` + `safetensors`, zero CUDA/SLM weights).
3. **`QUAL-003` cloud replay dependencies (`b8c7433`):**
   - Root cause: `test_c3_c4_and_qual001_ingestion.py` transitively imports `amde.v6.benchmarks` -> `sklearn`.
   - Fix: added `pandas>=2.0`, `scikit-learn>=1.3`, and `pip install --no-deps -e .` in `.github/workflows/qual003-replay.yml`.

### Commits Pushed (`f683827..b8c7433`)
- `934d760c308f62a71ddb52576984258329eb0f35` — `ci,docs(aim-ultra): add QUAL-003 validator & cloud replay, repair AIM ULTRA CI, standardize GitHub governance`
- `9291d7756f6e058917930219d3bc75416c419c06` — `fix(ci,provenance): pin canonical LF blob SHA-256 for QUAL-001/QUAL-003 JSONs and disable autocrlf in AIM ULTRA CI`
- `b8c743362abeb6617c51c1092d87ac25351ec7f2` — `fix(ci): split optional PyTorch AMF tests, install editable pkg for Windows PYTHONPATH, add sklearn to QUAL-003 replay`

### Live GitHub Actions Results (`b8c7433`)
- **`AIM ULTRA Foundation` (push `51562389564`):** **`SUCCESS` — 8/8 jobs passed**
  - <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/51562389564>
  - `ubuntu-22.04` py3.11 / py3.12 / py3.14: **PASS**
  - `windows-2022` py3.11 / py3.12 / py3.14: **PASS**
  - `AMF Optional PyTorch/SafeTensors CPU Contracts (ubuntu-22.04, py3.12)`: **PASS** (`1m18s`)
  - `AIM ULTRA Wheel Hygiene & Offline CLI Smoke`: **PASS** (`17s`)
- **`QUAL-003 Cloud Host Replay` (push `51562389605` & PR `51562400915`):** **`SUCCESS`**
  - <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/51562389605> (`37s`)
  - <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/51562400915> (`42s`)
- **`AMDE CI` (push `51562389555`):** `Notebook Headless Execution Smoke Test` **PASS** (`3m21s`), `Clean Wheel Build and Installation Smoke Test` **PASS** (`1m24s`); `10/10` `test` cells fail strictly on protected V7.1.1 single-manifest `scripts/verify_manifest.py` against the `5` intentional V7.5 deltas (`EXPECTED_CONTRACT_CONFLICT` — `.github/workflows/ci.yml` and `scripts/run_full_test_suite.py` remain locked in root `SHA256SUMS.txt`).
- **`AMDE V7 Rust & CUDA-Free ACR CI` (PR `51562401031`):** `6/16` jobs **PASS** (`Explicit Python fallback smoke`, `ubuntu-latest` py3.11/3.12/3.13/3.14, `windows-latest` py3.12), `0` failed; remaining macOS/Windows/ubuntu-3.10 cells queued/in_progress at report write time.
- **`AIM ULTRA Foundation` (`pull_request` merge-commit run `51562401105` on `refs/pull/44/merge`):** `AMF Optional PyTorch/SafeTensors CPU Contracts` (`1m4s`) and `AIM ULTRA Wheel Hygiene & Offline CLI Smoke` (`25s`) **PASS**; all `6` OS/Python cells **FAIL** strictly at `verify_v7_5_provenance.py` because GitHub's simulated merge incorporates `origin/release-amde-automl`'s modified `SHA256SUMS.txt` (`808a3e841810da0d0fad03c011630713778728925e4ab4c9c6ba4e56b94b9ab0`, `1,278` entries vs `v7.1.1`'s `aedc09d1...`, `1,274` entries) and `README.md` (`44ea4d42...` vs `54fac20f...`), causing `4` exact errors: `release_manifest_sha_mismatch`, `overlap` on `4` byte-identical PR #37/#38 files (`archive/ARCHIVE_INDEX.md`, `archive/TAG_ARCHIVE_MANIFEST.json`, `docs/AMDE_V7_1_1_TECHNICAL_OVERVIEW.md`, `scripts/archive_tag_snapshots.py`), `delta_v711_sha_mismatch:README.md`, and `unused_delta_entries:['README.md']`. **Deliberately NOT suppressed** (checking out `head.sha` would mask a genuine PR merge-reconciliation requirement).
- **`Cloudflare Pages`:** **PASS**.

### Protected Manifest & Local Evidence (Untouched)
- Root `SHA256SUMS.txt`: byte-identical `aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986` (`1,269/1,274` unchanged + `5` pinned deltas).
- `manifests/research/SHA256SUMS_AIM_ULTRA.txt` (`b8c7433`): `3a41e093a71c48165cf20c7dbdbacf37e3d32149a52b6ec15aadce6865d129da` (`4,992` entries, `6,268` tracked, `0` overlap/missing/extra, `0` errors on Ubuntu, Windows CI, Windows local, and WSL2).
- `research/slm_deprecated/SHA256SUMS_DEPRECATED_SLM.txt`: `8/8` exact SHA-256 matches.
- Local regression & perf evidence: see [TEST_EVIDENCE.md](TEST_EVIDENCE.md) (`cli_import=382.01 ms / 27.07 MiB`, `mem_index=5.22 ms` bit-identical top-5, `682/703` Win unit, `test_artifact_store_blocks_traversal_symlinks_and_nul` `ok 0.001s` Linux, `HardDeadlineIntegrationTests` Run 7/10 pre-existing protected `amde2.py:1686` race).

---

## D. Qualification (`QUAL-003 / Q-10`)

- **Package SHA-256 (canonical Git LF blob):** `42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5`
- **Cloud-VM Host Replay (`github_hosted_runner`, PASSED):**
  - Run: <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/51562389605>
  - Artifact: `qual003-github-hosted-receipt` (`qual003-github-hosted-receipt.json`)
  - **Receipt SHA-256:** `c060f06ea03219b505f903035d0542b0f5f2a93f440fc1ba5d929f2f7af29cd1`
  - Host: `Linux-6.8.0-1077-azure-x86_64-with-glibc2.35` (Python `3.12.16`)
  - Result: `outcome="VERIFIED_MATCH"`, `bundle_files_verified=true`, `digest_matched=true`, `value_matched=true`, `max_abs_diff=0.0`, `actual_final_loss=1.7705939446673966`
  - Validator: `scripts/aim_ultra/validate_qual003_receipt.py --mode host-replay` -> **PASS (`valid=true, clears_full_q10=false`)**.
- **Third-Party Human Operator Attestation (`independent_external_operator`, PENDING):**
  - **NOT YET MET.** `validate_qual003_receipt.py --mode external-operator` intentionally rejects `github_hosted_runner` receipts until an independent external human operator executes [QUAL003_EXTERNAL_REPLAY_RUNBOOK.md](QUAL003_EXTERNAL_REPLAY_RUNBOOK.md) and returns a signed `independent_external_operator` receipt.

---

## E. Release

- **GitHub Release URL:** None (deliberately withheld while `AIM_ULTRA_GO = NO`).
- **Release Tag:** None created for V7.5 / AIM ULTRA.
- **Verified Local Build Artifacts (`63b2a27`):**
  - `amde_automl-7.1.1-cp314-cp314-win_amd64.whl` (`1,106,260 B`, SHA-256 `77a9a80d49f7b3fb5afc9982e7d6deee221016d5784e10732d952f2759cd6fca`) — `twine --strict PASSED`
  - `amde_automl-7.1.1.tar.gz` (`1,025,562 B`, SHA-256 `fd00485566ef5497da76cde71e0b8f196fbd6ba58596523283156fb8055bc95d`) — `twine --strict PASSED`
  - `amde_automl-7.1.1-py3-none-any.whl` (`1,080,148 B`, `BAD=[]`, `psutil`-only clean venv CLI OK)
- **PyPI:** Not published (explicitly out of scope).

---

## F. Remaining Blockers

1. **Independent third-party operator `QUAL-003 (Q-10)` receipt** (`execution_kind="independent_external_operator"` validated with `validate_qual003_receipt.py --mode external-operator`).
2. **PR `#44` merge-commit dual-manifest reconciliation (`51562401105`):** `origin/release-amde-automl` (`1c7b138`) carries `SHA256SUMS.txt` (`808a3e84...`, `1,278` entries with `4` PR #37/#38 files) and modified `README.md` (`44ea4d42...`), whereas `amde/v7.5-foundation` pins `v7.1.1`'s `SHA256SUMS.txt` (`aedc09d1...`, `1,274` entries) and places those `4` identical files in `SHA256SUMS_AIM_ULTRA.txt`. Reconcile explicitly before merging PR `#44` (do not silently drop either manifest guarantee).
3. **Release version & CI pin reconciliation:** `pyproject.toml` (`7.1.1`), `.github/workflows/publish-pypi.yml` (`refs/tags/v6.*`), `.github/scripts/release-candidate-gate.cjs` (`v7.1.1`), and `.github/workflows/ci.yml` / `scripts/run_full_test_suite.py` (currently V7.1.1 single-manifest locked in `SHA256SUMS.txt`).
4. **GitHub repository settings (owner/admin):** enable branch protection & required status checks on `release-amde-automl`.
5. **Explicit owner approval** before merging PR `#44`, tagging the release, and creating the official GitHub Release.

---

## G. Rollback

- **Local safety backup:** `git checkout backup/pre-github-pub-f683827` (pinned to `f683827ffc3c1eb542d512ba4c2f57b08b016a91`).
- **Revert any publication/CI commit cleanly:** `git revert b8c7433` (or `9291d77`, `934d760`) without force-pushing or rewriting history.
- **Close PR `#44` safely:** closing PR `#44` leaves `release-amde-automl` (`1c7b138`), `v7.1.1` tag, `SHA256SUMS.txt`, and all historical releases completely untouched.
- **Never delete/move:** tags `v7.1.1`..`v2.0.3`, `origin/research/*` historical lineage, or `research/slm_deprecated/`.
