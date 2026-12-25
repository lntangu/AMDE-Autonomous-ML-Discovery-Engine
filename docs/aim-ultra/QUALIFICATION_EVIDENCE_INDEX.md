# AMDE AIM ULTRA — Qualification & Verification Evidence Index

**Generated (UTC):** `2026-12-23T08:11:00Z`  
**Branch / Baseline HEAD:** `aim-ultra/m6-final-qualification` (off `aim-ultra/gemini-m6-recovery` @ `96e06c041804bfe784cae1a8d44bcdd23332e610`)

## 1. Authoritative Code & Architecture Evidence
| Artifact / Module | Scope / Capability | Verification Evidence |
| :--- | :--- | :--- |
| `src/amde/aim_ultra/artifacts.py` | **C4** (`EVD-002`, `QUAL-003`) Canonical `ArtifactStore` & `ReplayManifest` | `tests/aim_ultra/test_c3_c4_and_qual001_ingestion.py` (`5/5 PASS`) |
| `src/amde/aim_ultra/discovery_loop.py` | **C3** (`DISC-001`, `CHAL-001`, `DSE-001`) Canonical defaults + legacy deprecation markers | `tests/aim_ultra/test_c3_c4_and_qual001_ingestion.py` (`5/5 PASS`) |
| `src/amde/aim_ultra/providers/connectors.py` | **EXT-001** HF / OpenML / GitHub / MCP adapters + `ExternalProviderRegistry` | `tests/aim_ultra/test_external_providers.py` (included in Py3.14.7 `236 passed, 1 failed [H1 string reverted; 42/42 targeted PASS], 3 skipped`) |
| `src/amde/aim_ultra/amf/ingestion.py` | **QUAL-001-L / QUAL-001-K** 14-point real model artifact inspection & local host probe | `tests/aim_ultra/test_c3_c4_and_qual001_ingestion.py` (`6/6 PASS`) + `QUAL001_LOCAL_HOST_EVIDENCE.json` |
| `src/amde/aim_ultra/contracts.py` & `resource_v2.py` | **C1 & C2** Zero-cycle contracts & resource consolidation | `tests/aim_ultra/test_architectural_consolidation.py` (`36/36 PASS` after H1 contract revert, inside `42/42` targeted run) |

## 2. Manifest & Integrity Evidence
| File | SHA-256 / Counts | Status |
| :--- | :--- | :--- |
| `SHA256SUMS.txt` (Protected V7.1.1) | `AEDC09D15B3B90A8F16EF4BC43E396C3847F929AFA235C0566F67F8EE77BD986` (`1,274` entries) | **UNTOUCHED / PASS** |
| `manifests/research/SHA256SUMS_AIM_ULTRA.txt` (M6 baseline `350a08b`) | `4,919` entries at M6 baseline; live `amde/v7.5-foundation` regenerated & verified via `scripts/aim_ultra/verify_v7_5_provenance.py --json` (`4,943` entries, `error_count=0`) | **VERIFIED (exit `0`)** |
| Dual-Domain Set Reconciliation (M6 baseline `350a08b`) | `6,195` raw − `2` self-excluded = `6,193` effective (`1,274 + 4,919`, `overlap=0`, `missing=0`, `extra=0`); see `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` for live V7.5 reconciliation (`1,270/1,274` untouched + `4` verified deltas) | **PASS (exit `0`)** |

## 3. Qualification Gate Evidence & Blocker Packages
| Gate | Evidence / Package Path | Status | External Dependency Required |
| :--- | :--- | :--- | :--- |
| `QUAL-001` (`V1 + V2 + V3`) | `docs/aim-ultra/QUAL001_LOCAL_HOST_EVIDENCE.json`, `docs/aim-ultra/QUAL001_KAGGLE_DUAL_T4_EVIDENCE.json`, `docs/aim-ultra/QUAL001_V2_KAGGLE_DUAL_T4_EVIDENCE.json`, `docs/aim-ultra/QUAL001_V3_INT4_WOQ_EVIDENCE.json` | **PASS (`VERIFIED`)** | None — V1, V2, & V3 live Kaggle `Tesla T4 sm_75` runs `COMPLETE` (zero pickle, SHA-256 verified, 14-point `ingestion.py` gate PASS, `STR-001` `6/6`, cross-GPU distill, prune+recovery, INT8 WOQ `39.97 dB`, bias-fixed packed INT4 g64 `val_nll=0.7936`, `947.8 MiB`, `2.1363x`, `g128` honestly rejected). |
| `SUB-003` (`manylinux2014`) | `docs/aim-ultra/C5_NATIVE_WHEEL_EVIDENCE.json`, `docs/aim-ultra/C5_MANYLINUX_WHEEL_EVIDENCE.json` | **PASS (`VERIFIED`)** | None — `amde_v7_native-7.1.1-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl` (`43b173fd...`, `GLIBC_2.16`, `auditwheel 6.8.2`, CycloneDX SBOM) passed `22/22` in both `python:3.11-slim` (`39.92s`) and `python:3.12-slim` (`40.23s`). PyPI publish deferred until `RELEASE_GO`. |
| `QUAL-002` (Track B) | `docs/aim-ultra/QUAL002_TRACK_B_EVIDENCE.json` (SHA-256 `5d5402387cfe39c398e69e63693b58e067af176db0b7a88821d1d28e43f3fd3d`), `docs/aim-ultra/QUAL002_TRACK_B_PACKAGE.md` | **PASS (`VERIFIED`)** | None — live WSL2 Ubuntu `CGROUP_V2_ENFORCED` (`memory.max=2147483648`, `memory.swap.max=0`, `memory.peak=1001.711 MiB`, `oom_kill=0`, `native_rust=true`). |
| `QUAL-003` (`Q-10`) | `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json` | **BLOCKED** (Author baseline `VERIFIED_MATCH`) | Independent external operator / host replay execution (self-certification forbidden). |

## 4. Governance, Progress & Final Reports
- `docs/aim-ultra/OVERNIGHT_COMPLETION_REPORT.md`
- `docs/aim-ultra/OVERNIGHT_EXECUTION_JOURNAL.md`
- `docs/aim-ultra/FULL_QUALIFICATION_SUMMARY.json`
- `docs/aim-ultra/PLATFORM_CAPABILITY_REGISTER.md`
- `docs/aim-ultra/AIM_ULTRA_PROGRESS_DASHBOARD.json`
- `docs/aim-ultra/CAPABILITY_DEPENDENCY_GRAPH.md`
- `docs/aim-ultra/BENCHMARK_EVIDENCE_M6.json` & `docs/aim-ultra/QUALIFICATION_REPORT.md` (live Python `3.14.7` full run, raw log SHA-256 `68ac76acb2803a606fb674e183b2d0adda605eeea7bc89c120145175eda0240f`)
- Historical preserved evidence (untouched): `docs/aim-ultra/QUALIFICATION_REPORT_HISTORICAL_NO_GO.md`, `docs/aim-ultra/BENCHMARK_EVIDENCE_M6_HISTORICAL_NO_GO.json`
