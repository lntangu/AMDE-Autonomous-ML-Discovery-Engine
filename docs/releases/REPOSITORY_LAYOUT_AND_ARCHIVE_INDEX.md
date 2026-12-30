# AMDE Repository Layout & Archive Index

Canonical layout guide for `lntangu/AMDE-Autonomous-ML-Discovery-Engine` (updated for **AMDE V8.0.1** hardening).

> **Root Directory Curation (V8.1.0):** Tracked root files were reduced from **`93` → `18`** by relocating **`75`** historical reports, release indexes, install guides, AMDE 3.0 benchmarks, checksums, audit ZIP, and legacy Windows scripts via `git mv` into logical subdirectories (`69` byte-identical `EXACT_MOVE`, `6` link-only `RELOCATED_WITH_DELTA`). Root `SHA256SUMS.txt` (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`, `1,274` entries) and immutable tag `v7.1.1` remain untouched. Every relocated path is tracked and hash-verified via [`manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json`](../../manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json), enforced by `scripts/aim_ultra/verify_v7_5_provenance.py`, `scripts/aim_ultra/verify_research_manifest.py`, and the explicit `18`-file `ALLOWED_ROOT_FILES` allowlist in `scripts/validate_repo_layout.py`.

---

## 1. Documentation Hierarchy (Start Here)

1. [Root `README.md`](../../README.md) — Landing page, V7.1.1/V7.5/V8 matrix, architecture, Track-A summary, quickstart
2. [Docs Hub (`docs/README.md`)](../README.md) — Documentation index
3. [Architecture (`docs/architecture/ARCHITECTURE.md`)](../architecture/ARCHITECTURE.md) — System architecture overview (relocated from root)
4. [V8 Installation & Quickstart (`docs/GETTING_STARTED_V8.md`)](../GETTING_STARTED_V8.md) — Verified GitHub Release install
5. [CLI Reference (`docs/user-guides/INSTALL_AND_CLI_GUIDE.md`)](../user-guides/INSTALL_AND_CLI_GUIDE.md) — `amde-v8` commands
6. [Track-A Benchmark Report (`benchmarks/v8_track_a/results/`)](../../benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md) & [V7.1.1 vs V8 Scorecard](AMDE_V7_1_1_VS_V8_ADVANCEMENT_SCORECARD.md)
7. [Security Policy (`SECURITY.md`)](../../SECURITY.md)
8. [Release Notes Index (`RELEASE_NOTES.md`)](RELEASE_NOTES.md) · [`AMDE_V8_0_1_RELEASE_NOTES.md`](AMDE_V8_0_1_RELEASE_NOTES.md) · [`AMDE_V8_0_0_RELEASE_NOTES.md`](AMDE_V8_0_0_RELEASE_NOTES.md) · [`AMDE_7.1.1_RELEASE_NOTES.md`](AMDE_7.1.1_RELEASE_NOTES.md)
9. This Archive Index & [`archive/ARCHIVE_INDEX.md`](../../archive/ARCHIVE_INDEX.md)

---

## 2. Repository Directory Map

| Directory | Classification | Role |
|---|---|---|
| `src/amde/` | Active + Compat | Tabular AutoML (`AMDEClassifier`, `AMDERegressor`), `AMDE4Engine`, V6/V7 CLIs, and isolated `src/amde/aim_ultra/` (`73` `.py` files) |
| `src/amde_v75/` | Active Foundation | Canonical `WalEventLedger`, `ResourceControllerV2`, CAS `ArtifactRegistry`, `ExperimentStore`, read-only AIM ULTRA GA adapter (`15` `.py` files) |
| `src/amde_v8/` | Active Product | `AdaptiveDiscoveryEngine`, `profiles.py`, `modalities/`, `domain_packs/`, `anmc/`, `capability_registry.py`, `cli.py` (`74` `.py` files) |
| `rust/` | Active + Legacy | `amde_v75_core` (`7.5.0-alpha.1`, `#![forbid(unsafe_code)]`) + preserved legacy V7.1.1 ACR crates |
| `benchmarks/` | Benchmark Evidence | Track-A (`benchmarks/v8_track_a/`, `837` fold-runs + `rerun5`) + historical OMEGA v3.0/v3.1 |
| `evidence/` | Evidence Receipts | Qualification JSON receipts, `GLOBAL_FAMILY_REGISTRY.json`, head-to-head `v711_vs_v8` JSONs |
| `tests/` | Test Suites | `62` top-level `test_*.py`, `88` `tests/unit/`, `8` `tests/integration/` (+ `tests/aim_ultra/`) |
| `docs/` | Docs & Research | Current guides, release notes, `aim-ultra/`, historical `research/` (`vcfe_v2_evidence*`) |
| `archive/` | Historical Archive | `amde_v4_legacy_archive.zip`, `legacy_v4/`, `TAG_ARCHIVE_MANIFEST.json`, `checksums/` |
| `manifests/` | Integrity & Releases | `v8.0.0/` (reconciled immutable `v8.0.0` receipt), `v7.5/V7_5_PROVENANCE_DELTA.json`, `research/SHA256SUMS_AIM_ULTRA.txt` |
| `failure-knowledge/` | Governance | Structured failure records validated by `scripts/validate_governance.py` |
| `experiments/` | Research | Historical experimental runs |
| `reports/` | Historical Reports | Preserved V5/V6/V7 audit and demo reports |

---

## 3. Verified In-Repository Binary Archives (Directly Re-Verified `2026-12-28`)

| Archive Path | Entries | Size (B) | SHA-256 | CRC | Path Safety | Secret Scan | Notes |
|---|---:|---:|---|---|---|---|---|
| `archive/amde_v4_legacy_archive.zip` | `132` | `407,243` | `5858d84f6102255c02511f1526be96376217f0d3468d728dc4f0d94c8a9ae459` | OK | `0` traversals | `0` hits | Tracked in Git |
| `archive/audits/amde130hp001_audit_evidence.zip` | `177` | `2,219,205` | `2d8ca23df164992ff09e6822c92d886405eceb144f0348cc391ad4916ae3042b` | OK | `0` traversals | `0` hits | Byte-identical `EXACT_MOVE` from root; tracked in `V7_1_1_ROOT_RELOCATIONS.json` |

---

## 4. Historical Tagged Source Archives Inventory (`archive/TAG_ARCHIVE_MANIFEST.json`)

> **Read-only archive verification (`2026-12-29`):** All `19` binary ZIP files listed in [`archive/ARCHIVE_INDEX.md`](../../archive/ARCHIVE_INDEX.md) and [`archive/checksums/RELEASE_ARCHIVES_SHA256SUMS.txt`](../../archive/checksums/RELEASE_ARCHIVES_SHA256SUMS.txt) at `/home/lnta/AMDE_V8_RELEASE_STAGING/archives/` (accessed read-only via `\\wsl$\Ubuntu\home\lnta\AMDE_V8_RELEASE_STAGING\archives\`, zero writes) were independently verified: **`19/19` SHA-256 matches**, **`0` CRC errors**, **`0` unsafe paths**, **`0` secret hits**, **`22,728 / 22,728` internal `ARCHIVE_SHA256SUMS.txt` entries matched**, external `SHA256SUMS.txt` byte-identical to repo, and **`14/14` GitHub-present tags match commit SHAs**. Live GitHub currently exposes **`17` tags** (`v8.0.1`, `v8.0.0-track-a-benchmark`, `v8.0.0`, `v7.1.1`, `v7.1.0`, `v7.0.0a1`, `v6.0.0`, `v5.1.0`, `v5.0.1`, `v5.0.0`, `v4.1.0`, `v4.0.2`, `v4.0.1`, `v2.0.3`, `testpypi-v6.0.0b1`, `aim-ultra-preview-20261224`, `aim-ultra-ga-20261224`). The remaining `5` staging-only historical refs (`v7.5.0-foundation-freeze`, `v8.0.0rc1`, `v8.0.0rc1-aim`, `v8.0.0rc1-classic`, `v8.0.0rc1-full`) are not published as GitHub tags.

| Tag | Commit (short) | Channel | Archive SHA-256 (`RELEASE_ARCHIVES_SHA256SUMS.txt`) | Live GitHub Tag / Read-Only ZIP Status (`2026-12-29`) |
|---|---|---|---|---|
| `v2.0.3` | `47f8a79d0039` | `stable_release` | `f5321f9d12246980ca33cf7efb131dd89c3a34c681155a6adeaf6b6aece53e1e` | GitHub tag commit matched; ZIP verified read-only |
| `v4.0.1` | `0a4176f1048c` | `stable_release` | `a7343f4d747347459710a9d9b983dea01df69d2b94c6fa5e09a18f118fea5dd1` | GitHub tag commit matched; ZIP verified read-only |
| `v4.0.2` | `837b399639e3` | `stable_release` | `0ed03abc9f19c05c35f3f71914244489fc1743ddcc7a2ffafc89845847778a57` | GitHub tag commit matched; ZIP verified read-only |
| `v4.1.0` | `33cf4325fde4` | `tag_only` | `86842b392f9c667f72035439066505a78868fa0eadef4936a964d8ed3604acd8` | GitHub tag commit matched; ZIP verified read-only |
| `v5.0.0` | `d007170ea4b3` | `stable_release` | `ef8ffeb071d2ac8cc68fae2da699cb7f66723331cb6abb746f61a90037499d66` | GitHub tag commit matched; ZIP verified read-only |
| `v5.0.1` | `cae5aa0df55d` | `tag_only` | `5a22aca4c8578661537cb6f0e6be2f8b52e2e807c5159cd176e7a61ad5fe4a35` | GitHub tag commit matched; ZIP verified read-only |
| `v5.1.0` | `33b3e4d01919` | `tag_only` | `de54ba5182fb1aa0ca2d9142c5343365d1adcc5606ec4d416705c0c4f3808dc6` | GitHub tag commit matched; ZIP verified read-only |
| `testpypi-v6.0.0b1` | `cf7a6bca48e0` | `prerelease` | `7010b6f0bdfe2b7d5fa55d085d3fb8699f24aa1afe389ea684c3dcbbf50f5aea` | GitHub tag commit matched; ZIP verified read-only |
| `v6.0.0` | `1d983e171d9c` | `stable_release` | `dfe9d68d6310990f0420a010684909701258cf0662ab1c95e5ea4d5562bfd25b` | GitHub tag commit matched; ZIP verified read-only |
| `v7.0.0a1` | `9340a38d5889` | `prerelease` | `f30a2d82487b132fd07355b150d2433f7b8698797e8be77781afded43ff60bff` | GitHub tag commit matched; ZIP verified read-only |
| `v7.1.0` | `6289f3021ad5` | `stable_release` | `4caf693265159320dbd191282fb4d9bbe76206f07b57b06e92aca21269f56051` | GitHub tag commit matched; ZIP verified read-only |
| `v7.1.1` | `7b033ec7e48f` | `stable_release` | `8df184578fbf09f59d3f194a6b8488bd6219ce78acafa19321155604e2584d3b` | GitHub tag commit matched + PyPI `7.1.1`; ZIP verified read-only |
| `aim-ultra-preview-20261224` | `05d790aecfe5` | `prerelease` | `35335d6add686edfbcfe40776b9deb99e0c2bc6bc636d2ffdf4133ab291f1bf4` | GitHub tag commit matched + prerelease (`6` assets); ZIP verified read-only |
| `aim-ultra-ga-20261224` | `8122a3351200` | `stable_release` | `4475ab2fc0c21183ebf70b1b53066f4d787349b8356602aef879b9afbb1e62bc` | GitHub tag commit matched + release (`6` assets); ZIP verified read-only |
| `v7.5.0-foundation-freeze` | `980b7d56767e` | `tag_only` | `711112a850bf89b76c33c444abb1d1739c3c3e4c7cf5673b772260c83e54ed9c` | Not on GitHub (`17` tags); ZIP verified read-only |
| `v8.0.0rc1` (+ `-aim`, `-classic`, `-full`) | `22183207b6da` | `prerelease` | `96957fdb...` / `476d28c0...` / `4460b92a...` / `43fa1754...` | Not on GitHub (`17` tags); `4/4` ZIPs verified read-only |
| `v8.0.0` | `8dde48c3fdac` | `stable_release` | Release wheel `aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e` | Live GitHub Release (`15` assets, unsigned Git tag) |
| `v8.0.1` | `54f9a8f179ff` | `stable_release` | Release wheel `53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501` | Live GitHub Release (`20` assets, `5/5` Sigstore, unsigned Git tag) |

> No duplicate ZIPs of historical versions are committed into Git; no version tags (`v2.0.0`, `v2.0.1`, `v3.0.0`, `v5.1.1`) are invented.

---

## 5. Contributor Placement & Automated Cleanliness Rules (V8.1.0 Priority 0)

| New File Type | Where It Belongs | Enforced By |
|---|---|---|
| Production code (`V8`, `V7.5`, compat, `AIM ULTRA`) | `src/amde_v8/`, `src/amde_v75/`, `src/amde/`, `src/amde/aim_ultra/` | `scripts/validate_repo_layout.py` (blocks personal paths in `src/amde_v8/`) |
| Unit / integration / subsystem tests | `tests/unit/`, `tests/integration/`, `tests/test_*.py`, `tests/aim_ultra/` | `pytest` discovery |
| Maintained operational / release scripts | `scripts/`, `scripts/release/`, `scripts/aim_ultra/` | `scripts/validate_governance.py` |
| New benchmark campaigns & raw receipts | New versioned subdir under `benchmarks/` (never overwrite `v8_track_a/`) | Immutability policy |
| Current docs & release notes | `docs/`, `docs/releases/` | Link check in `validate_repo_layout.py` & `validate_governance.py` |
| Stray root scripts, logs, ZIPs, build caches | **Prohibited at repo root** | Explicit `18`-file `ALLOWED_ROOT_FILES` in `scripts/validate_repo_layout.py` |

- **V6 Compatibility Surface (protected):** All `16/16` files under `src/amde/v6/` remain active (`14` imported externally across `69` unique caller files; `memory.py` and `sandbox.py` imported internally by `engine.py`/`verifier.py`/`__init__.py`). Do not archive or move without replacing every caller and passing full compatibility tests.
- **Automated Checks:** Run `python scripts/validate_repo_layout.py --repo-root .` and `python scripts/validate_governance.py --repo-root . --require-failure-records` before opening any PR.
