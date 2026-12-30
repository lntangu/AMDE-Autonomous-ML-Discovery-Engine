# AMDE V8.1.0 — Root Directory Curation & Historical File Relocation Report

Authoritative engineering report for the **V8.1.0** repository root curation executed on PR #76.
The machine-readable source of truth for every relocated path and SHA-256 digest is [`manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json`](../manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json).

## 1. Checkpoints & Scope

- **Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`
- **Base `main` SHA:** `67fcf55fa7719a926844021064f01097e283cb12` (merged PR #75)
- **Integration branch:** `maintenance/v8.1.0-root-curation`
- **Pull Request:** https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/76 *(OPEN, NOT MERGED)*
- **Prior PR #76 checkpoint (historical only):** `0cf08174452f2eaa09783b9b11756e2c652d5c44` (`100` changed files; all 5 workflows succeeded: AMDE CI push `52682642099` `12/12`, AMDE CI PR `52682649895` `12/12`, AIM ULTRA Foundation `52682650064` `8/8`, V7.5/V8 Unified Platform `52682650062` `5/5`, Static Web PWA `52682650187` `1/1` = `38/38` jobs). *Any subsequent remediation commit receives its own independent CI validation; those historical run IDs apply solely to `0cf08174`.*
- **Immutable `v7.1.1` tag target:** `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`
- **Immutable root `SHA256SUMS.txt` SHA-256:** `aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986` (`1,274` entries)
- **Release/tag mutations:** None (`v7.1.1`, `v8.0.0`, `v8.0.0-track-a-benchmark`, and `v8.0.1` remain untouched).

## 2. Before / After Root Summary

| Metric | Before (PR #75) | After (PR #76) | Delta |
|---|---:|---:|---:|
| Tracked root files | `93` | `18` | `-75` (`-80.6%`) |
| Relocated historical root files (`git mv`) | `0` | `75` | `+75` |
| `EXACT_MOVE` (identical source & destination SHA-256) | `0` | `69` | `+69` |
| `RELOCATED_WITH_DELTA` (modified relocation — relative links only) | `0` | `6` | `+6` |
| Root allowlist policy | Permissive (`v711_keys` pass-through) | Explicit curated `18`-file `ALLOWED_ROOT_FILES` | Hardened |
| Provenance conservation (`v7.1.1` entries) | `1,274 = 1,245 + 29` | `1,274 = 1167 + 75 + 32` | Exact |

## 3. Exact Root File List After Curation (`18` Retained)

| File | Justification |
|---|---|
| `.gitattributes` | Git EOL/binary policy (V7.1.1-locked) |
| `.gitignore` | Git ignore rules (V7.1.1-locked) |
| `AGENTS.md` | Repository contributor/agent instructions |
| `CHANGELOG.md` | Project changelog (standard root convention, V7.5 delta) |
| `CITATION.cff` | Citation metadata (standard root convention, V7.1.1-locked) |
| `CODE_OF_CONDUCT.md` | Community governance file (standard root convention) |
| `CONTRIBUTING.md` | Contributor guide (standard root convention, V7.5 delta) |
| `LICENSE` | MIT license (standard root convention, V7.1.1-locked) |
| `MANIFEST.in` | Python sdist packaging rules (V7.5 delta) |
| `README.md` | Repository landing page (standard root convention, V7.5 delta) |
| `SECURITY.md` | Security & disclosure policy (standard root convention) |
| `SHA256SUMS.txt` | Immutable V7.1.1 historical manifest anchor (`aedc09d1...`) |
| `foundation_manifest.json` | Active runtime manifest loaded by `src/amde_v8/evolution.py:26` |
| `pyproject.toml` | Primary PEP 621 package/build configuration (V7.5 delta) |
| `requirements-classic-ci.txt` | Active CI requirement pin file (`v8-unified-platform.yml`) |
| `requirements-v8-ci.txt` | Active CI requirement pin file (`v8-unified-platform.yml`) |
| `run_amde.py` | Launcher script invoked by 14 `scripts/*.bat`/`.ps1` wrappers (V7.1.1-locked) |
| `setup.py` | Build helper / native extension fallback (V7.5 delta) |

## 4. Exact Root File List Before Curation (`93` Tracked Files)

`.gitattributes`, `.gitignore`, `AGENTS.md`, `AMDE2_Attach_6Hour_Timer.ps1`, `AMDE2_Run_6Hour_Test.ps1`, `AMDE_3.0_Ablation_Results.json`, `AMDE_3.0_Ablation_Runs.csv`, `AMDE_3.0_Benchmark_Results.json`, `AMDE_3.0_Benchmark_Runs.csv`, `AMDE_3.0_Deep_Diagnostics.json`, `AMDE_3.0_Detailed_Ablation_Audit.json`, `AMDE_3.0_Lite_ASHA_Requalification_Results.json`, `AMDE_3.0_Lite_Controller_Replay_Results.json`, `AMDE_3.0_Quantum_Track_Results.json`, `AMDE_V14_REMEDIATION_REPORT.md`, `AMDE_V6_VS_V7_FEATURE_COMPARISON.md`, `AMDE_V7_ALPHA_RELEASE_NOTES.md`, `ARCHITECTURE.md`, `ARCHITECTURE_CHANGELOG.md`, `BASELINE_SHA256.json`, `BENCHMARK_PROFILES_RECONCILIATION.json`, `BENCHMARK_PROTOCOL.md`, `CHANGELOG.md`, `CITATION.cff`, `CODE_OF_CONDUCT.md`, `COMPUTE_BUDGET_ACCOUNTING_REPORT.md`, `CONTRIBUTING.md`, `CPU_PROCESS_ACCOUNTING_FINAL.md`, `DATA_PRESERVATION_HASH_REPORT.md`, `DUPLICATE_AWARE_VALIDATION_REPORT.md`, `EVIDENCE_INTEGRITY_REPORT.md`, `FAILURE_RECOVERY_GUIDE.md`, `FINAL_AUDIT_REPORT.md`, `FINAL_BENCHMARK_VALIDITY_MATRIX.json`, `FINAL_CUDA_PROFILING_VALIDITY.md`, `FINAL_GAP_CLOSURE_REPORT.md`, `FINAL_PERFORMANCE_RECONCILIATION.md`, `FINAL_RELEASE_INTEGRITY_REPORT.md`, `FINAL_SHA256SUMS.txt`, `FULL_OPERATIONS_GUIDE.md`, `LICENSE`, `MANIFEST.in`, `METRIC_ALIGNMENT_REPORT.md`, `MIGRATION_GUIDE.md`, `PERSISTENT_DEADLINE_TEST_RESULTS.json`, `PROCESS_SUPERVISION_REPORT.md`, `PROCESS_TREE_ACCOUNTING_AUDIT.md`, `PROFILE_COMPARISON_RESULTS.md`, `PROFILE_STATISTICAL_COMPARISON.md`, `README.md`, `RELEASE_NOTES.md`, `REMAINING_RISKS.md`, `SECURITY.md`, `SHA256SUMS.txt`, `SHA256SUMS_LITE.txt`, `SIX_HOUR_RELEASE_READINESS.md`, `TEST_EXECUTION_REPORT.md`, `TRAINING_STEP_RECONCILIATION.md`, `V7_ALPHA_ACCEPTANCE_MATRIX.md`, `V7_ALPHA_ARCHITECTURE.md`, `V7_ALPHA_ARTIFACT_MANIFEST.md`, `V7_ALPHA_BENCHMARK_REPORT.md`, `V7_ALPHA_DEFECT_LEDGER.md`, `V7_ALPHA_IMPROVEMENT_BACKLOG.md`, `V7_ALPHA_INSTALLATION.md`, `V7_ALPHA_KNOWN_LIMITATIONS.md`, `V7_ALPHA_QUALIFICATION_REPORT.md`, `V7_ENGINEERING_EXECUTION_STATE.md`, `V7_FINAL_ROADMAP.md`, `V7_PRODUCT_SPECIFICATION_AND_TRACEABILITY.md`, `WINDOWS_2_0_1_VERIFICATION.md`, `WINDOWS_INSTALL_1.2.0.md`, `WINDOWS_INSTALL_1.2.1.md`, `WINDOWS_INSTALL_1.2.2.md`, `WINDOWS_INSTALL_1.3.0.md`, `WINDOWS_INSTALL_2.0.0.md`, `WINDOWS_INSTALL_2.0.1.md`, `WINDOWS_PATCH_INSTALL_1.1.1.md`, `amde130hp001_audit_evidence.zip`, `foundation_manifest.json`, `pyproject.toml`, `requirements-classic-ci.txt`, `requirements-v8-ci.txt`, `run_amde.py`, `run_benchmark.bat`, `run_benchmark.ps1`, `run_domination_benchmark.bat`, `run_domination_benchmark.ps1`, `run_heavy_convergence_benchmark.bat`, `run_heavy_convergence_benchmark.ps1`, `run_overnight_master.bat`, `run_overnight_master.ps1`, `setup.py`

## 5. Destination Distribution by Category & Directory (`75` Relocations)

| Category | Count | Meaning |
|---|---:|---|
| `D` | `2` | Active architecture documentation (`ARCHITECTURE.md`, `ARCHITECTURE_CHANGELOG.md`) |
| `E` | `13` | Release notes index and historical Windows install, operations, and migration guides |
| `F` | `33` | Historical engineering, V7 Alpha, audit, and accounting reports |
| `G` | `17` | Historical AMDE 3.0 benchmark artifacts, manifests, deadline evidence, and audit ZIP |
| `H` | `10` | Legacy Windows `.ps1`/`.bat` automation and benchmark scripts |

| Destination Directory | Count |
|---|---:|
| `archive/audits/` | `1` |
| `benchmarks/historical/amde_3_0/` | `12` |
| `docs/architecture/` | `2` |
| `docs/historical/install_guides/` | `11` |
| `docs/historical/v7_alpha/` | `14` |
| `docs/releases/` | `1` |
| `manifests/historical/` | `3` |
| `reports/historical/root_archive/` | `21` |
| `scripts/historical/windows/` | `10` |

## 6. Modified Relocations — All `6` `RELOCATED_WITH_DELTA` Entries (`35` Link Edits)

These six Markdown files required relative link target rewrites solely to resolve from their new subdirectory depth. They are **not** identical copies of their historical root files; original unmodified content remains permanently preserved inside the immutable `v7.1.1` Git tag (`git show v7.1.1:<historical_path>`).

| Historical Path | Current Path | Historical SHA-256 (prefix) | Current SHA-256 (prefix) | Modification Type | Link Edits |
|---|---|---|---|---|---:|
| `ARCHITECTURE.md` | `docs/architecture/ARCHITECTURE.md` | `af6dd56f4345` | `3135cbe47e4d` | `relative_markdown_link_rewrite` | `13` |
| `RELEASE_NOTES.md` | `docs/releases/RELEASE_NOTES.md` | `ad0f5dcdf279` | `b8444208bdf9` | `relative_markdown_link_rewrite` | `16` |
| `V7_ALPHA_ARCHITECTURE.md` | `docs/historical/v7_alpha/V7_ALPHA_ARCHITECTURE.md` | `0dd45ff18ea2` | `3ccf8099273c` | `relative_markdown_link_rewrite` | `1` |
| `V7_ALPHA_INSTALLATION.md` | `docs/historical/v7_alpha/V7_ALPHA_INSTALLATION.md` | `5b7edfb90053` | `1ad80215d30e` | `relative_markdown_link_rewrite` | `2` |
| `V7_ALPHA_KNOWN_LIMITATIONS.md` | `docs/historical/v7_alpha/V7_ALPHA_KNOWN_LIMITATIONS.md` | `7d550f510c7c` | `68e2a115e4d0` | `relative_markdown_link_rewrite` | `1` |
| `V7_FINAL_ROADMAP.md` | `docs/historical/v7_alpha/V7_FINAL_ROADMAP.md` | `1de830abdc7c` | `0a2380667999` | `relative_markdown_link_rewrite` | `2` |

### Per-File Internal Link Corrections

- **`ARCHITECTURE.md` → `docs/architecture/ARCHITECTURE.md`** (`Active system architecture document relocated from root to docs/architecture/ with relative Markdown links adjusted for subdirectory depth.`):
  - `V7_ALPHA_ARCHITECTURE.md` → `../historical/v7_alpha/V7_ALPHA_ARCHITECTURE.md` (×3)
  - `V7_ALPHA_KNOWN_LIMITATIONS.md` → `../historical/v7_alpha/V7_ALPHA_KNOWN_LIMITATIONS.md` (×2)
  - `docs/GETTING_STARTED_VI.md` → `../GETTING_STARTED_VI.md` (×1)
  - `docs/V7_1_STABLE_PRODUCT_REQUIREMENTS.md` → `../V7_1_STABLE_PRODUCT_REQUIREMENTS.md` (×2)
  - `docs/V7_ALPHA_COMPARISON.md` → `../V7_ALPHA_COMPARISON.md` (×1)
  - `docs/releases/AMDE_7.1.0_RELEASE_NOTES.md` → `../releases/AMDE_7.1.0_RELEASE_NOTES.md` (×2)
  - `docs/releases/AMDE_7.1.1_RELEASE_NOTES.md` → `../releases/AMDE_7.1.1_RELEASE_NOTES.md` (×2)
- **`RELEASE_NOTES.md` → `docs/releases/RELEASE_NOTES.md`** (`Release notes index relocated from root to docs/releases/ alongside versioned release notes, with relative Markdown links adjusted for subdirectory depth.`):
  - `CHANGELOG.md` → `../../CHANGELOG.md` (×3)
  - `docs/AMDE_V6_RELEASE_NOTES.md` → `../AMDE_V6_RELEASE_NOTES.md` (×1)
  - `docs/ANNOUNCEMENT_V7_ALPHA_INFINITY.md` → `../ANNOUNCEMENT_V7_ALPHA_INFINITY.md` (×1)
  - `docs/GETTING_STARTED.md` → `../GETTING_STARTED.md` (×1)
  - `docs/INSTALLATION.md` → `../INSTALLATION.md` (×1)
  - `docs/V7_ALPHA_COMPARISON.md` → `../V7_ALPHA_COMPARISON.md` (×1)
  - `docs/releases/AMDE_5.0.0_RELEASE_NOTES.md` → `AMDE_5.0.0_RELEASE_NOTES.md` (×1)
  - `docs/releases/AMDE_5.0.1_RELEASE_NOTES.md` → `AMDE_5.0.1_RELEASE_NOTES.md` (×1)
  - `docs/releases/AMDE_5.1.0_RELEASE_NOTES.md` → `AMDE_5.1.0_RELEASE_NOTES.md` (×1)
  - `docs/releases/AMDE_5.1.1_RELEASE_NOTES.md` → `AMDE_5.1.1_RELEASE_NOTES.md` (×1)
  - `docs/releases/AMDE_7.1.0_RELEASE_NOTES.md` → `AMDE_7.1.0_RELEASE_NOTES.md` (×2)
  - `docs/releases/AMDE_7.1.1_RELEASE_NOTES.md` → `AMDE_7.1.1_RELEASE_NOTES.md` (×2)
- **`V7_ALPHA_ARCHITECTURE.md` → `docs/historical/v7_alpha/V7_ALPHA_ARCHITECTURE.md`** (`Historical V7 Alpha architecture document relocated from root to docs/historical/v7_alpha/ with 1 relative Markdown link adjusted for subdirectory depth.`):
  - `docs/V7_1_STABLE_PRODUCT_REQUIREMENTS.md` → `../../V7_1_STABLE_PRODUCT_REQUIREMENTS.md` (×1)
- **`V7_ALPHA_INSTALLATION.md` → `docs/historical/v7_alpha/V7_ALPHA_INSTALLATION.md`** (`Historical V7 Alpha installation document relocated from root to docs/historical/v7_alpha/ with 2 relative Markdown links adjusted for subdirectory depth.`):
  - `docs/GETTING_STARTED_VI.md` → `../../GETTING_STARTED_VI.md` (×1)
  - `docs/V7_1_STABLE_PRODUCT_REQUIREMENTS.md` → `../../V7_1_STABLE_PRODUCT_REQUIREMENTS.md` (×1)
- **`V7_ALPHA_KNOWN_LIMITATIONS.md` → `docs/historical/v7_alpha/V7_ALPHA_KNOWN_LIMITATIONS.md`** (`Historical V7 Alpha limitations document relocated from root to docs/historical/v7_alpha/ with 1 relative Markdown link adjusted for subdirectory depth.`):
  - `docs/V7_1_STABLE_PRODUCT_REQUIREMENTS.md` → `../../V7_1_STABLE_PRODUCT_REQUIREMENTS.md` (×1)
- **`V7_FINAL_ROADMAP.md` → `docs/historical/v7_alpha/V7_FINAL_ROADMAP.md`** (`Historical V7 roadmap snapshot relocated from root to docs/historical/v7_alpha/ with 2 relative Markdown links adjusted for subdirectory depth.`):
  - `ARCHITECTURE.md` → `../../architecture/ARCHITECTURE.md` (×2)

## 7. Complete Historical Relocation Index (`75` Entries)

Generated from [`manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json`](../manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json) (`schema_version: amde.v7_1_1_relocations.v1`):

| Historical Path | Current Path | Classification | Cat | Historical SHA-256 (prefix) | Current SHA-256 (prefix) |
|---|---|---|---|---|---|
| `AMDE2_Attach_6Hour_Timer.ps1` | `scripts/historical/windows/AMDE2_Attach_6Hour_Timer.ps1` | `EXACT_MOVE` | `H` | `aed6114b3462` | `aed6114b3462` |
| `AMDE2_Run_6Hour_Test.ps1` | `scripts/historical/windows/AMDE2_Run_6Hour_Test.ps1` | `EXACT_MOVE` | `H` | `a4dbd09a0db7` | `a4dbd09a0db7` |
| `AMDE_3.0_Ablation_Results.json` | `benchmarks/historical/amde_3_0/AMDE_3.0_Ablation_Results.json` | `EXACT_MOVE` | `G` | `712788326e5e` | `712788326e5e` |
| `AMDE_3.0_Ablation_Runs.csv` | `benchmarks/historical/amde_3_0/AMDE_3.0_Ablation_Runs.csv` | `EXACT_MOVE` | `G` | `52aa930efb8c` | `52aa930efb8c` |
| `AMDE_3.0_Benchmark_Results.json` | `benchmarks/historical/amde_3_0/AMDE_3.0_Benchmark_Results.json` | `EXACT_MOVE` | `G` | `dd7c6a71edc2` | `dd7c6a71edc2` |
| `AMDE_3.0_Benchmark_Runs.csv` | `benchmarks/historical/amde_3_0/AMDE_3.0_Benchmark_Runs.csv` | `EXACT_MOVE` | `G` | `bc814511e939` | `bc814511e939` |
| `AMDE_3.0_Deep_Diagnostics.json` | `benchmarks/historical/amde_3_0/AMDE_3.0_Deep_Diagnostics.json` | `EXACT_MOVE` | `G` | `6a8c5678d09e` | `6a8c5678d09e` |
| `AMDE_3.0_Detailed_Ablation_Audit.json` | `benchmarks/historical/amde_3_0/AMDE_3.0_Detailed_Ablation_Audit.json` | `EXACT_MOVE` | `G` | `9d5db3110797` | `9d5db3110797` |
| `AMDE_3.0_Lite_ASHA_Requalification_Results.json` | `benchmarks/historical/amde_3_0/AMDE_3.0_Lite_ASHA_Requalification_Results.json` | `EXACT_MOVE` | `G` | `6ee8b6e59d35` | `6ee8b6e59d35` |
| `AMDE_3.0_Lite_Controller_Replay_Results.json` | `benchmarks/historical/amde_3_0/AMDE_3.0_Lite_Controller_Replay_Results.json` | `EXACT_MOVE` | `G` | `9812c5e8f2e3` | `9812c5e8f2e3` |
| `AMDE_3.0_Quantum_Track_Results.json` | `benchmarks/historical/amde_3_0/AMDE_3.0_Quantum_Track_Results.json` | `EXACT_MOVE` | `G` | `7dce69bc4850` | `7dce69bc4850` |
| `AMDE_V14_REMEDIATION_REPORT.md` | `reports/historical/root_archive/AMDE_V14_REMEDIATION_REPORT.md` | `EXACT_MOVE` | `F` | `c7c29ae544b8` | `c7c29ae544b8` |
| `AMDE_V6_VS_V7_FEATURE_COMPARISON.md` | `docs/historical/v7_alpha/AMDE_V6_VS_V7_FEATURE_COMPARISON.md` | `EXACT_MOVE` | `F` | `51907d59ad40` | `51907d59ad40` |
| `AMDE_V7_ALPHA_RELEASE_NOTES.md` | `docs/historical/v7_alpha/AMDE_V7_ALPHA_RELEASE_NOTES.md` | `EXACT_MOVE` | `E` | `c052e7b327d0` | `c052e7b327d0` |
| `ARCHITECTURE.md` | `docs/architecture/ARCHITECTURE.md` | `RELOCATED_WITH_DELTA` | `D` | `af6dd56f4345` | `3135cbe47e4d` |
| `ARCHITECTURE_CHANGELOG.md` | `docs/architecture/ARCHITECTURE_CHANGELOG.md` | `EXACT_MOVE` | `D` | `c4e6ecbdddca` | `c4e6ecbdddca` |
| `BASELINE_SHA256.json` | `manifests/historical/BASELINE_SHA256.json` | `EXACT_MOVE` | `G` | `449ccabd0f25` | `449ccabd0f25` |
| `BENCHMARK_PROFILES_RECONCILIATION.json` | `benchmarks/historical/amde_3_0/BENCHMARK_PROFILES_RECONCILIATION.json` | `EXACT_MOVE` | `G` | `9fbc2bbcbfcb` | `9fbc2bbcbfcb` |
| `BENCHMARK_PROTOCOL.md` | `benchmarks/historical/amde_3_0/BENCHMARK_PROTOCOL.md` | `EXACT_MOVE` | `G` | `7b324347212f` | `7b324347212f` |
| `COMPUTE_BUDGET_ACCOUNTING_REPORT.md` | `reports/historical/root_archive/COMPUTE_BUDGET_ACCOUNTING_REPORT.md` | `EXACT_MOVE` | `F` | `4e6fe853e064` | `4e6fe853e064` |
| `CPU_PROCESS_ACCOUNTING_FINAL.md` | `reports/historical/root_archive/CPU_PROCESS_ACCOUNTING_FINAL.md` | `EXACT_MOVE` | `F` | `3dbb875fe9d6` | `3dbb875fe9d6` |
| `DATA_PRESERVATION_HASH_REPORT.md` | `reports/historical/root_archive/DATA_PRESERVATION_HASH_REPORT.md` | `EXACT_MOVE` | `F` | `a93a265abe77` | `a93a265abe77` |
| `DUPLICATE_AWARE_VALIDATION_REPORT.md` | `reports/historical/root_archive/DUPLICATE_AWARE_VALIDATION_REPORT.md` | `EXACT_MOVE` | `F` | `056b70101b01` | `056b70101b01` |
| `EVIDENCE_INTEGRITY_REPORT.md` | `reports/historical/root_archive/EVIDENCE_INTEGRITY_REPORT.md` | `EXACT_MOVE` | `F` | `bcc551f5929e` | `bcc551f5929e` |
| `FAILURE_RECOVERY_GUIDE.md` | `docs/historical/install_guides/FAILURE_RECOVERY_GUIDE.md` | `EXACT_MOVE` | `E` | `efd065f12a27` | `efd065f12a27` |
| `FINAL_AUDIT_REPORT.md` | `reports/historical/root_archive/FINAL_AUDIT_REPORT.md` | `EXACT_MOVE` | `F` | `20af24004734` | `20af24004734` |
| `FINAL_BENCHMARK_VALIDITY_MATRIX.json` | `benchmarks/historical/amde_3_0/FINAL_BENCHMARK_VALIDITY_MATRIX.json` | `EXACT_MOVE` | `G` | `8a3fec36f690` | `8a3fec36f690` |
| `FINAL_CUDA_PROFILING_VALIDITY.md` | `reports/historical/root_archive/FINAL_CUDA_PROFILING_VALIDITY.md` | `EXACT_MOVE` | `F` | `ddec7eba8679` | `ddec7eba8679` |
| `FINAL_GAP_CLOSURE_REPORT.md` | `reports/historical/root_archive/FINAL_GAP_CLOSURE_REPORT.md` | `EXACT_MOVE` | `F` | `fc936bc97905` | `fc936bc97905` |
| `FINAL_PERFORMANCE_RECONCILIATION.md` | `reports/historical/root_archive/FINAL_PERFORMANCE_RECONCILIATION.md` | `EXACT_MOVE` | `F` | `0527e21f92c0` | `0527e21f92c0` |
| `FINAL_RELEASE_INTEGRITY_REPORT.md` | `reports/historical/root_archive/FINAL_RELEASE_INTEGRITY_REPORT.md` | `EXACT_MOVE` | `F` | `9ba20d9602c6` | `9ba20d9602c6` |
| `FINAL_SHA256SUMS.txt` | `manifests/historical/FINAL_SHA256SUMS.txt` | `EXACT_MOVE` | `G` | `8da30d090b09` | `8da30d090b09` |
| `FULL_OPERATIONS_GUIDE.md` | `docs/historical/install_guides/FULL_OPERATIONS_GUIDE.md` | `EXACT_MOVE` | `E` | `a2452e37aefd` | `a2452e37aefd` |
| `METRIC_ALIGNMENT_REPORT.md` | `reports/historical/root_archive/METRIC_ALIGNMENT_REPORT.md` | `EXACT_MOVE` | `F` | `30a2d028efbb` | `30a2d028efbb` |
| `MIGRATION_GUIDE.md` | `docs/historical/install_guides/MIGRATION_GUIDE.md` | `EXACT_MOVE` | `E` | `66f4021439f0` | `66f4021439f0` |
| `PERSISTENT_DEADLINE_TEST_RESULTS.json` | `reports/historical/root_archive/PERSISTENT_DEADLINE_TEST_RESULTS.json` | `EXACT_MOVE` | `G` | `c6e9f0f4a004` | `c6e9f0f4a004` |
| `PROCESS_SUPERVISION_REPORT.md` | `reports/historical/root_archive/PROCESS_SUPERVISION_REPORT.md` | `EXACT_MOVE` | `F` | `446932249404` | `446932249404` |
| `PROCESS_TREE_ACCOUNTING_AUDIT.md` | `reports/historical/root_archive/PROCESS_TREE_ACCOUNTING_AUDIT.md` | `EXACT_MOVE` | `F` | `726468856bfc` | `726468856bfc` |
| `PROFILE_COMPARISON_RESULTS.md` | `reports/historical/root_archive/PROFILE_COMPARISON_RESULTS.md` | `EXACT_MOVE` | `F` | `0902afc61045` | `0902afc61045` |
| `PROFILE_STATISTICAL_COMPARISON.md` | `reports/historical/root_archive/PROFILE_STATISTICAL_COMPARISON.md` | `EXACT_MOVE` | `F` | `8981a8bf50a2` | `8981a8bf50a2` |
| `RELEASE_NOTES.md` | `docs/releases/RELEASE_NOTES.md` | `RELOCATED_WITH_DELTA` | `E` | `ad0f5dcdf279` | `b8444208bdf9` |
| `REMAINING_RISKS.md` | `reports/historical/root_archive/REMAINING_RISKS.md` | `EXACT_MOVE` | `F` | `780768fa806d` | `780768fa806d` |
| `SHA256SUMS_LITE.txt` | `manifests/historical/SHA256SUMS_LITE.txt` | `EXACT_MOVE` | `G` | `60c53d330abc` | `60c53d330abc` |
| `SIX_HOUR_RELEASE_READINESS.md` | `reports/historical/root_archive/SIX_HOUR_RELEASE_READINESS.md` | `EXACT_MOVE` | `F` | `7856b366c244` | `7856b366c244` |
| `TEST_EXECUTION_REPORT.md` | `reports/historical/root_archive/TEST_EXECUTION_REPORT.md` | `EXACT_MOVE` | `F` | `d9b65cd944b2` | `d9b65cd944b2` |
| `TRAINING_STEP_RECONCILIATION.md` | `reports/historical/root_archive/TRAINING_STEP_RECONCILIATION.md` | `EXACT_MOVE` | `F` | `332df8cc14c1` | `332df8cc14c1` |
| `V7_ALPHA_ACCEPTANCE_MATRIX.md` | `docs/historical/v7_alpha/V7_ALPHA_ACCEPTANCE_MATRIX.md` | `EXACT_MOVE` | `F` | `a584e3b8dff9` | `a584e3b8dff9` |
| `V7_ALPHA_ARCHITECTURE.md` | `docs/historical/v7_alpha/V7_ALPHA_ARCHITECTURE.md` | `RELOCATED_WITH_DELTA` | `F` | `0dd45ff18ea2` | `3ccf8099273c` |
| `V7_ALPHA_ARTIFACT_MANIFEST.md` | `docs/historical/v7_alpha/V7_ALPHA_ARTIFACT_MANIFEST.md` | `EXACT_MOVE` | `F` | `21485aef9f79` | `21485aef9f79` |
| `V7_ALPHA_BENCHMARK_REPORT.md` | `docs/historical/v7_alpha/V7_ALPHA_BENCHMARK_REPORT.md` | `EXACT_MOVE` | `F` | `92665022a0aa` | `92665022a0aa` |
| `V7_ALPHA_DEFECT_LEDGER.md` | `docs/historical/v7_alpha/V7_ALPHA_DEFECT_LEDGER.md` | `EXACT_MOVE` | `F` | `31a1aac72acf` | `31a1aac72acf` |
| `V7_ALPHA_IMPROVEMENT_BACKLOG.md` | `docs/historical/v7_alpha/V7_ALPHA_IMPROVEMENT_BACKLOG.md` | `EXACT_MOVE` | `F` | `7f718d732819` | `7f718d732819` |
| `V7_ALPHA_INSTALLATION.md` | `docs/historical/v7_alpha/V7_ALPHA_INSTALLATION.md` | `RELOCATED_WITH_DELTA` | `F` | `5b7edfb90053` | `1ad80215d30e` |
| `V7_ALPHA_KNOWN_LIMITATIONS.md` | `docs/historical/v7_alpha/V7_ALPHA_KNOWN_LIMITATIONS.md` | `RELOCATED_WITH_DELTA` | `F` | `7d550f510c7c` | `68e2a115e4d0` |
| `V7_ALPHA_QUALIFICATION_REPORT.md` | `docs/historical/v7_alpha/V7_ALPHA_QUALIFICATION_REPORT.md` | `EXACT_MOVE` | `F` | `1edb7492c57b` | `1edb7492c57b` |
| `V7_ENGINEERING_EXECUTION_STATE.md` | `docs/historical/v7_alpha/V7_ENGINEERING_EXECUTION_STATE.md` | `EXACT_MOVE` | `F` | `a330c2080547` | `a330c2080547` |
| `V7_FINAL_ROADMAP.md` | `docs/historical/v7_alpha/V7_FINAL_ROADMAP.md` | `RELOCATED_WITH_DELTA` | `F` | `1de830abdc7c` | `0a2380667999` |
| `V7_PRODUCT_SPECIFICATION_AND_TRACEABILITY.md` | `docs/historical/v7_alpha/V7_PRODUCT_SPECIFICATION_AND_TRACEABILITY.md` | `EXACT_MOVE` | `F` | `acf8575ece34` | `acf8575ece34` |
| `WINDOWS_2_0_1_VERIFICATION.md` | `docs/historical/install_guides/WINDOWS_2_0_1_VERIFICATION.md` | `EXACT_MOVE` | `E` | `bb7f240f0f14` | `bb7f240f0f14` |
| `WINDOWS_INSTALL_1.2.0.md` | `docs/historical/install_guides/WINDOWS_INSTALL_1.2.0.md` | `EXACT_MOVE` | `E` | `034e4f90d8e1` | `034e4f90d8e1` |
| `WINDOWS_INSTALL_1.2.1.md` | `docs/historical/install_guides/WINDOWS_INSTALL_1.2.1.md` | `EXACT_MOVE` | `E` | `932a7338a29b` | `932a7338a29b` |
| `WINDOWS_INSTALL_1.2.2.md` | `docs/historical/install_guides/WINDOWS_INSTALL_1.2.2.md` | `EXACT_MOVE` | `E` | `5af1dd1cae7e` | `5af1dd1cae7e` |
| `WINDOWS_INSTALL_1.3.0.md` | `docs/historical/install_guides/WINDOWS_INSTALL_1.3.0.md` | `EXACT_MOVE` | `E` | `f7f1c533c18a` | `f7f1c533c18a` |
| `WINDOWS_INSTALL_2.0.0.md` | `docs/historical/install_guides/WINDOWS_INSTALL_2.0.0.md` | `EXACT_MOVE` | `E` | `85f91c9e0627` | `85f91c9e0627` |
| `WINDOWS_INSTALL_2.0.1.md` | `docs/historical/install_guides/WINDOWS_INSTALL_2.0.1.md` | `EXACT_MOVE` | `E` | `2e17cdb069aa` | `2e17cdb069aa` |
| `WINDOWS_PATCH_INSTALL_1.1.1.md` | `docs/historical/install_guides/WINDOWS_PATCH_INSTALL_1.1.1.md` | `EXACT_MOVE` | `E` | `e9755198dcbd` | `e9755198dcbd` |
| `amde130hp001_audit_evidence.zip` | `archive/audits/amde130hp001_audit_evidence.zip` | `EXACT_MOVE` | `G` | `2d8ca23df164` | `2d8ca23df164` |
| `run_benchmark.bat` | `scripts/historical/windows/run_benchmark.bat` | `EXACT_MOVE` | `H` | `a17cf6fdbacf` | `a17cf6fdbacf` |
| `run_benchmark.ps1` | `scripts/historical/windows/run_benchmark.ps1` | `EXACT_MOVE` | `H` | `8141e490a457` | `8141e490a457` |
| `run_domination_benchmark.bat` | `scripts/historical/windows/run_domination_benchmark.bat` | `EXACT_MOVE` | `H` | `64141349f025` | `64141349f025` |
| `run_domination_benchmark.ps1` | `scripts/historical/windows/run_domination_benchmark.ps1` | `EXACT_MOVE` | `H` | `a84e76d2dd90` | `a84e76d2dd90` |
| `run_heavy_convergence_benchmark.bat` | `scripts/historical/windows/run_heavy_convergence_benchmark.bat` | `EXACT_MOVE` | `H` | `c9982e5e9218` | `c9982e5e9218` |
| `run_heavy_convergence_benchmark.ps1` | `scripts/historical/windows/run_heavy_convergence_benchmark.ps1` | `EXACT_MOVE` | `H` | `c34104655dfa` | `c34104655dfa` |
| `run_overnight_master.bat` | `scripts/historical/windows/run_overnight_master.bat` | `EXACT_MOVE` | `H` | `f6ea49097fb5` | `f6ea49097fb5` |
| `run_overnight_master.ps1` | `scripts/historical/windows/run_overnight_master.ps1` | `EXACT_MOVE` | `H` | `8cf6a7dddd70` | `8cf6a7dddd70` |

## 8. Hash Verification & Provenance Methodology

- **Immutable historical anchor:** Root `SHA256SUMS.txt` was not regenerated or edited; its SHA-256 equals both `git show v7.1.1:SHA256SUMS.txt` and `aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986` (`1,274` entries).
- **Tag-blob cross-check:** All `75` entries in `V7_1_1_ROOT_RELOCATIONS.json` were cross-checked directly against immutable `v7.1.1` tag blobs (`historical_sha256`) and current disk files (`current_sha256`) with `0` mismatches.
- **Shared verifier enforcement:** `scripts/aim_ultra/verify_research_manifest.py` exposes canonical `load_and_validate_relocations()`, consumed by `verify_research_manifest.py`, `verify_v7_5_provenance.py`, and `validate_repo_layout.py`.
- **Guardrails enforced:** POSIX-safe relative paths (no traversal, absolute paths, Windows drives/ADS, backslashes, reserved names, or symlink escapes); case-insensitive uniqueness on both source and destination; chain-collision rejection; zero overlap with `V7_5_PROVENANCE_DELTA.json` or `SHA256SUMS_AIM_ULTRA.txt`; historical source absent on disk and in Git index; destination tracked and regular non-symlink; rejection of misleading `verbatim`/`byte-identical` wording on `RELOCATED_WITH_DELTA` entries; validation of `modification_type` and `internal_link_corrections`.
- **Accounting:** `1,274` V7.1.1 entries = `1,167` unchanged in-place + `75` relocated (`69` `EXACT_MOVE`, `6` `RELOCATED_WITH_DELTA`) + `32` in-place V7.5/V8 deltas (`docs/ARCHITECTURE.md`, `docs/V7_ALPHA_COMPARISON.md`, and `reports/RUN_24_7_GUIDE.md` updated in-place for relocated link targets).
- **Provenance verifier modes:**
  - `branch`: executed live against PR #76 working tree with `--historical-tag v7.1.1`.
  - `pr-merge`, `post-merge`, `release-tag`: validated via synthetic Git merge/tag fixture tests in `tests/unit/test_root_relocations.py` and `tests/aim_ultra/test_v7_5_provenance_merge.py`. Live `pr-merge` against `release-amde-automl` (`808a3e84...`) and live `post-merge`/`release-tag` against an unmerged PR targeting `main` (`aedc09d1...`) are intentionally inapplicable before merge/tag creation.
- **Strict legacy verifier transparency:** Running `verify_research_manifest.py --verify-release-entries` remains intentionally non-zero (`passed=False`) on V7.5/V8 branches because it flags every intentional V7.5/V8 delta (minus canonical notebooks) plus all `6` `RELOCATED_WITH_DELTA` link-only edits, while reporting `0` overlaps, `0` missing-from-union, and `0` extra-in-union.

## 9. Protected Boundaries Verified

- `src/amde/aim_ultra/`: zero modifications or relocations.
- `docs/aim-ultra/`: zero modifications or relocations.
- `src/amde/v6/` (`16` active files): zero modifications or relocations.
- `src/amde_v75/`: zero modifications or relocations.
- `SHA256SUMS.txt`: unchanged (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`).
- `archive/audits/amde130hp001_audit_evidence.zip`: `177` entries, CRC OK, `0` path traversals, SHA-256 `2d8ca23df164992ff09e6822c92d886405eceb144f0348cc391ad4916ae3042b`.
- Historical tags (`v7.1.1`, `v8.0.0`, `v8.0.0-track-a-benchmark`, `v8.0.1`): untouched.

## 10. Full Markdown Link-Integrity Audit

- **Scope enforced by `scripts/validate_repo_layout.py` (`1.2.0`, `validate_markdown_links_strict()`):** `README.md`, all core directory indexes, all relocated `.md` destinations from `V7_1_1_ROOT_RELOCATIONS.json`, `docs/ARCHITECTURE.md`, `docs/V7_ALPHA_COMPARISON.md`, `docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md`, `reports/RUN_24_7_GUIDE.md`, and this report.
- **Checks performed:** relative links, parent-directory traversals, root-relative links, exact filesystem case sensitivity (Linux safety on Windows hosts), image-target-is-file checks, and GFM heading anchor validation (preserving double hyphens for spaces around stripped punctuation, e.g. `#install--quickstart`). External URLs (`http`, `https`, `mailto`, `file`, `data`) are classified separately and never fail offline checks.
- **Primary / migrated / index audit result:** `118` internal links checked, `74` external URLs classified separately, **`0` broken internal links**.
- **Whole-repository scan (`610` Markdown files):** `651` internal links checked, `231` external URLs skipped, **`0` relocation-related broken links**, **`5` pre-existing immutable historical exceptions**.

### Pre-Existing Immutable V7.1.1 Link Exceptions (Not Newly Introduced)

All five entries below reside inside files locked in immutable `v7.1.1` `SHA256SUMS.txt` and are outside the scope of this root-relocation PR (no global suppression was added):

- `archive/legacy_v4/docs/releases/AMDE_4.0.2_RELEASE_NOTES.md` → `../../notebooks/AMDE_Real_World_Demo.ipynb` (`target_not_found`, resolved `archive/legacy_v4/notebooks/AMDE_Real_World_Demo.ipynb`)
- `archive/legacy_v4/docs/releases/AMDE_4.0.2_RELEASE_NOTES.md` → `../../scripts/test_execute_notebook.py` (`target_not_found`, resolved `archive/legacy_v4/scripts/test_execute_notebook.py`)
- `archive/legacy_v4/docs/releases/AMDE_4.0.2_RELEASE_NOTES.md` → `../../scripts/measure_controlled_latency.py` (`target_not_found`, resolved `archive/legacy_v4/scripts/measure_controlled_latency.py`)
- `docs/public/LAUNCH_COPY_EN.md` → `docs/public/INDEPENDENT_REVIEW_GUIDE.md` (`target_not_found`, resolved `docs/public/docs/public/INDEPENDENT_REVIEW_GUIDE.md`)
- `docs/public/LAUNCH_COPY_VI.md` → `docs/public/INDEPENDENT_REVIEW_GUIDE.md` (`target_not_found`, resolved `docs/public/docs/public/INDEPENDENT_REVIEW_GUIDE.md`)

## 11. Local Packaging & Test Verification (Prior Checkpoint `0cf08174`)

*(Exact re-execution results for the updated remediation commit are recorded in the PR #76 description and CI checks on the new head SHA — no future commit SHA or CI status is fabricated here.)*

- Prior checkpoint `0cf08174` local checks: `verify_v7_5_provenance.py --mode branch` PASS, `verify_v7_1_public_surface.py` PASS (`34` surfaces), `validate_repo_layout.py` PASS (`18` root files, `75` relocations), `validate_governance.py --require-failure-records` PASS (`18` records, `9` prevention rules, `protected_tags_status=PASS`, `archive_binaries_status=PASS`), `node --test .github/scripts/release-candidate-gate.test.cjs` `12/12` pass, targeted `pytest` passed (`2` Windows `WinError 1314` symlink skips locally).
- Prior checkpoint `0cf08174` isolated pure-Python build (`AMDE_DISABLE_NATIVE_BUILD=1 python -m build`): wheel `amde_automl-8.0.1-py3-none-any.whl` (`630ca7e285fefa44de6569eb5b95d3e12c16e67839a09ee21d922c8fdeec079e`), sdist `amde_automl-8.0.1.tar.gz` (`0c4dc1bbc74d7f37634ea87fcdfdbd75dcbcc83d0fcc1b67a364973ceb1be426`); clean venv install in path with spaces: `pip check` OK, lazy imports `amde=7.1.1` / `amde_v8=8.0.1`, `amde-v8 info` rc=0, clean uninstall OK.

## 12. Known Limitations & Justified Exceptions

- `run_amde.py` remains at root because `14` legacy `scripts/*.bat`/`.ps1` wrappers invoke it directly.
- `foundation_manifest.json` remains at root because `src/amde_v8/evolution.py:26` loads it relative to repo root.
- `SHA256SUMS.txt` remains at root as the immutable V7.1.1 manifest anchor.
- `8` V7.1.1-locked historical Python scripts (`scripts/run_amde3_*.py`, `scripts/verify_data_preservation.py`, etc.) still reference pre-move root filenames in source text; none are referenced by CI or runtime code, and leaving them unchanged avoids inflating `V7_5_PROVENANCE_DELTA.json`.
- Unprivileged Windows symlink tests (`WinError 1314`) skip locally and execute on Linux/macOS CI runners.
- External HTTP/HTTPS URLs are classified separately and not live-probed offline.
- Historical GitHub URLs pointing directly to moved root files in `main` remain accessible via Git tag `v7.1.1` (`blob/v7.1.1/<path>`) and at their new canonical subdirectory paths.
