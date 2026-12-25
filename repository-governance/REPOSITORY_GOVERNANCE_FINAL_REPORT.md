# AMDE V8 Repository Governance Final Report

- **Generated (UTC):** `2026-12-25T09:15:43Z`
- **Repository:** `lntangu/amde-v8-foundation` (private, default branch `main`)
- **Overall Status:** `PASS_WITH_PLAN_AND_ARTIFACT_LIMITATIONS` (private governance complete; server-side branch protection `DEFERRED` due to GitHub free private plan `HTTP 403`)

## A. Before / After Branch Architecture

- **Before (4 branches):** `main` (`74933fd`), `phase-ae/regime-aware-router` (`fbbca20`), `release/v8.0.0-rc1-three-profile` (`4de8ee3`), `chore/v8-rc1-closeout` (`bf26972`).
- **After (5 long-lived branches, exact match locally and on `origin`):** `main`, `develop`, `experiment`, `docs`, `failure-knowledge`.
- Full matrix: [`BRANCH_MIGRATION_MATRIX.csv`](BRANCH_MIGRATION_MATRIX.csv).

## B. Five-Branch Result

| Branch | Exact SHA | Base Commit | Content / Purpose | Status |
|---|---|---|---|---|
| `main` | `35cb499f76fb1d10ff48a12d47ab45a4f5fc194f` | `74933fd25f64fddb0edff8623c5aa5cbb0abfd9d` | Default stable release branch; PR #4 governance foundation merged | `VERIFIED` |
| `develop` | Updated via PR #5 | `35cb499f76fb1d10ff48a12d47ab45a4f5fc194f` | Active integration branch + validator fix + final governance reports | `VERIFIED` |
| `experiment` | `90d1d2f8be34730411fc57cad2e44d98f3a9d6b8` | `35cb499f76fb1d10ff48a12d47ab45a4f5fc194f` | `experiments/README.md` & `INDEX.json` (5 experiment phases, negative results preserved) | `VERIFIED` |
| `docs` | `06c577bad704c1568531aa484e1d5076dfe7127e` | `35cb499f76fb1d10ff48a12d47ab45a4f5fc194f` | `docs/README.md` + 16 topical category indexes preserving all existing paths/links | `VERIFIED` |
| `failure-knowledge` | `06ddb793c6c912e0d929ab0a6a4b5d22b8b2b867` | `35cb499f76fb1d10ff48a12d47ab45a4f5fc194f` | 12 category dirs, `knowledge-index/INDEX.json`, 13 verified real records, 7 prevention rules | `VERIFIED` |

## C. Historical Preservation

- **Git bundle:** `<OFFLINE_ARCHIVE_ROOT>/backups/AMDE_V8_FULL_HISTORY_20261225T090453Z.bundle` (`518891` bytes, SHA-256 `241a26b27ffd1ec1aba7eb3a23bf5c1b55382bc21eb540ca9407456940704ff4`)
- **Bundle verification:** `PASS` (`git bundle verify`: `is okay`; independent bare clone matched 9/9 branch+tag refs).
- **Original branches:** `4` | **Original tags:** `5` (all annotated, all unchanged) | **Legacy version ZIP archives:** `5`.
- **ZIP verification:** `5/5 VERIFIED` (bit-for-bit vs `git cat-file blob`, internal SHA-256 manifests verified, `sha256sum -c` 6/6 OK). See [`ARCHIVE_VERIFICATION_REPORT.md`](ARCHIVE_VERIFICATION_REPORT.md).
- **Submodules / LFS:** `NONE` / `NONE` (0 submodules, 0 LFS pointers).
- **Limitation:** `v7.5.0-foundation-freeze` original CI `51732228488` wheels are unavailable locally; ZIP is explicitly labeled as a reconstructed source snapshot.

## D. Migration Summary

- **Branches migrated/integrated:** PR #1 (`phase-ae/regime-aware-router` → `d9b65b7`), PR #2 (`release/v8.0.0-rc1-three-profile` → `2218320`), PR #3 (`chore/v8-rc1-closeout` → `74933fd`). Zero unique commits existed outside `main`.
- **Documents organized:** 16 topical category indexes added on `docs` branch; 0 existing paths moved or broken.
- **Experiments classified:** 5 major experimental programs indexed on `experiment` branch (`EXP-SLICE2-OPT-DISCOVERY` negative result preserved verbatim).
- **Failure records ingested:** 13 real evidence-backed records (`13` verified root causes, `5` regression-verified, `3` closed, `3` deferred, `1` open `FK-VOI-UNCAL`, `7` prevention rules linked, `0` fabricated/excluded).
- Full report: [`FAILURE_KNOWLEDGE_INGESTION_REPORT.md`](FAILURE_KNOWLEDGE_INGESTION_REPORT.md).

## E. Cleanup & Retained References

- **Deleted (local + `origin`, via `git branch -d` + `git push origin --delete`):**
  - `phase-ae/regime-aware-router` (`fbbca20ffb060b52409a9fac10ca3ca341ba9e8f`)
  - `release/v8.0.0-rc1-three-profile` (`4de8ee39293bbbd4f7f0c4a396a427df15a1684e`)
  - `chore/v8-rc1-closeout` (`bf269728ee0a29b29a245b95cf572610eb028440`)
- Full recovery map: [`DELETED_BRANCH_RECOVERY_MAP.csv`](DELETED_BRANCH_RECOVERY_MAP.csv).
- **Intentionally retained:** 5 long-lived branches (`main`, `develop`, `experiment`, `docs`, `failure-knowledge`), fetch-only `v75-frozen-readonly/main`, all 5 immutable tags, and all 4 immutable external baselines (`980b7d56...`, `c90abbb8...`, `05cda258...`, `8122a335...`).

## F. Validation & CI Evidence

- Baseline post-merge CI `51758844000` (`74933fd`): **5/5 PASS**.
- PR #4 `pull_request` CI `51760527370` (`d91686b`): **5/5 PASS**.
- PR #4 `develop` push CI `51760521204` (`d91686b`): **5/5 PASS**.
- Local governance validator (`--require-branches`): `PASS` (`0` errors).
- `failure-knowledge` validator (`--require-failure-records`): `PASS` (`13` records, `7` prevention rules, `0` errors).
- `tests/test_governance_validation.py`: **6 passed in 0.17s**; `ruff` clean; `git fsck --full --no-dangling`: 0 errors.
- See [`GOVERNANCE_VALIDATION_REPORT.md`](GOVERNANCE_VALIDATION_REPORT.md).

## G. Outstanding Issues

| ID | Status | Summary |
|---|---|---|
| `GOV-001` | `DEFERRED` | Server-side GitHub branch protection returns `HTTP 403` on free private plan; repo kept private with repo-native safeguards. |
| `ARC-001` | `DEFERRED` | Original `v7.5.0-foundation-freeze` wheels (CI `51732228488`) unavailable locally; reconstructed source snapshot archived honestly. |
| `SEC-001` | `DEFERRED` | `v8.0.0rc1*` artifacts are `UNSIGNED_PRIVATE_RC_SHA256_VERIFIED_ONLY`. |
| `SCI-001` | `OPEN` | VOI calibration remains `INSUFFICIENT_EVIDENCE_UNCALIBRATED` (`n=23` clusters). |
| `MEM-001` | `DEFERRED` | `memory_limit_enforced=false` on unprivileged POSIX/Windows (`require_hard_limit=True` fails closed). |

## H. Recovery Instructions

```bash
# 1. Restore a deleted branch from the verified Git bundle
git fetch <OFFLINE_ARCHIVE_ROOT>/backups/AMDE_V8_FULL_HISTORY_20261225T090453Z.bundle refs/heads/phase-ae/regime-aware-router:refs/heads/phase-ae/regime-aware-router
git fetch <OFFLINE_ARCHIVE_ROOT>/backups/AMDE_V8_FULL_HISTORY_20261225T090453Z.bundle refs/heads/release/v8.0.0-rc1-three-profile:refs/heads/release/v8.0.0-rc1-three-profile
git fetch <OFFLINE_ARCHIVE_ROOT>/backups/AMDE_V8_FULL_HISTORY_20261225T090453Z.bundle refs/heads/chore/v8-rc1-closeout:refs/heads/chore/v8-rc1-closeout

# 2. Restore the complete repository from the Git bundle
git clone <OFFLINE_ARCHIVE_ROOT>/backups/AMDE_V8_FULL_HISTORY_20261225T090453Z.bundle AMDE_V8_RESTORED

# 3. Extract and verify an individual version ZIP archive
unzip <OFFLINE_ARCHIVE_ROOT>/versions/v8.0.0rc1/v8.0.0rc1.zip -d /tmp/v8_rc1_restore
(cd /tmp/v8_rc1_restore && sha256sum -c _archive_meta/SHA256SUMS)

# 4. Restore a specific historical tag from the bundle
git fetch <OFFLINE_ARCHIVE_ROOT>/backups/AMDE_V8_FULL_HISTORY_20261225T090453Z.bundle refs/tags/v8.0.0rc1:refs/tags/v8.0.0rc1
```
