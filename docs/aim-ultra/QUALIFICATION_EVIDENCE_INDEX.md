# AMDE AIM ULTRA — Qualification & Verification Evidence Index

**Generated (UTC):** `2026-12-22T16:05:00Z`  
**Branch / HEAD:** `aim-ultra/gemini-m6-recovery` @ `edcc83896cc93dcf67ee423bc4500cbbe020c9d0`

## 1. Authoritative Code & Architecture Evidence
| Artifact / Module | Scope / Capability | Verification Evidence |
| :--- | :--- | :--- |
| `src/amde/aim_ultra/artifacts.py` | **C4** (`EVD-002`, `QUAL-003`) Canonical `ArtifactStore` & `ReplayManifest` | `tests/aim_ultra/test_c3_c4_and_qual001_ingestion.py` (`5/5 PASS`) |
| `src/amde/aim_ultra/discovery_loop.py` | **C3** (`DISC-001`, `CHAL-001`, `DSE-001`) Canonical defaults + legacy deprecation markers | `tests/aim_ultra/test_c3_c4_and_qual001_ingestion.py` (`5/5 PASS`) |
| `src/amde/aim_ultra/providers/connectors.py` | **EXT-001** HF / OpenML / GitHub / MCP adapters + `ExternalProviderRegistry` | `tests/aim_ultra/test_external_providers.py` (included in `235 passed, 4 skipped`) |
| `src/amde/aim_ultra/amf/ingestion.py` | **QUAL-001-L / QUAL-001-K** 14-point real model artifact inspection & local host probe | `tests/aim_ultra/test_c3_c4_and_qual001_ingestion.py` + `QUAL001_LOCAL_HOST_EVIDENCE.json` |
| `src/amde/aim_ultra/contracts.py` & `resource_v2.py` | **C1 & C2** Zero-cycle contracts & resource consolidation | `tests/aim_ultra/test_architectural_consolidation.py` (`36/36 PASS`, included in `235 passed`) |

## 2. Manifest & Integrity Evidence
| File | SHA-256 / Counts | Status |
| :--- | :--- | :--- |
| `SHA256SUMS.txt` (Protected V7.1.1) | `AEDC09D15B3B90A8F16EF4BC43E396C3847F929AFA235C0566F67F8EE77BD986` (`1,274` entries) | **UNTOUCHED / PASS** |
| `manifests/research/SHA256SUMS_AIM_ULTRA.txt` | `da440b9b483eb733ca4bcf325dd0d04e77deebe1f643c2310bbe65c5078740d7` (`4,888` entries) | **REGENERATED & VERIFIED (exit `0`)** |
| Independent Set Reconciliation | `6,164` raw − `2` self-excluded = `6,162` effective (`1,274 + 4,888`, `overlap=0`, `missing=0`, `extra=0`) | **PASS (exit `0`)** |

## 3. Qualification Gate Evidence & Blocker Packages
| Gate | Evidence / Package Path | Status | External Dependency Required |
| :--- | :--- | :--- | :--- |
| `QUAL-001` (`QUAL-001-L` + `QUAL-001-K`) | `docs/aim-ultra/QUAL001_LOCAL_HOST_EVIDENCE.json`, `docs/aim-ultra/QUAL001_LOCAL_HOST_REPORT.md` | **BLOCKED** (`QUAL-001-L` local system **PASS**; real model pending) | Exported real open-weight model artifact from user's Kaggle training job (or `2x T4 sm_75` run). |
| `QUAL-002` (Track B) | `docs/aim-ultra/QUAL002_TRACK_B_PACKAGE.md` | **BLOCKED** (Code hardened `H2`) | Linux / WSL2 shell outside sandbox privilege boundary (`systemd-run --user --scope -p MemoryMax=2147483648 -p MemorySwapMax=0`). |
| `QUAL-003` (`Q-10`) | `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json` | **BLOCKED** (Author baseline `VERIFIED_MATCH`) | Independent external operator / host replay execution (self-certification forbidden). |

## 4. Governance, Progress & Final Reports
- `docs/aim-ultra/OVERNIGHT_COMPLETION_REPORT.md`
- `docs/aim-ultra/OVERNIGHT_EXECUTION_JOURNAL.md`
- `docs/aim-ultra/FULL_QUALIFICATION_SUMMARY.json`
- `docs/aim-ultra/PLATFORM_CAPABILITY_REGISTER.md`
- `docs/aim-ultra/AIM_ULTRA_PROGRESS_DASHBOARD.json`
- `docs/aim-ultra/CAPABILITY_DEPENDENCY_GRAPH.md`
- Historical preserved evidence (untouched): `docs/aim-ultra/QUALIFICATION_REPORT_HISTORICAL_NO_GO.md`, `docs/aim-ultra/BENCHMARK_EVIDENCE_M6_HISTORICAL_NO_GO.json`
