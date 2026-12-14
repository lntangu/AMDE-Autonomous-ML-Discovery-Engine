# AMDE Global Championship II — Final Completion Report

**Mission IDs:** `AMDE-GC2-ULTIMATE-001` & `AMDE-GC2-COMPLETION-002`  
**Protocol Version:** `2.0.0`  
**Generated Date:** `2026-12-14`  

---

## A. Repository Identity

| Field | Value |
|---|---|
| **Repository** | `lntangu/AMDE-Autonomous-ML-Discovery-Engine` |
| **Isolated Worktree** | `C:\Users\Admin\Downloads\AMDE_GLOBAL_CHAMPIONSHIP_II` |
| **Active Research Branch** | `research/amde-global-championship-ii` |
| **Immutable Stable Baseline** | `release-amde-automl` / tag `v7.1.0` (`6289f3021ad5c7666b2d2522c030b33641661139`) — untouched |
| **Completion-002 Starting SHA** | `35c904c680f05842b1a20026d4a55a3536fb85a8` |
| **Final Audited Code SHA (Pass-6 `G10: PASS`)** | `32a8928b0028e446df492f89c8d7c97f3eb25276` |
| **Pull Request** | PR `#27` (`OPEN`, `isDraft: true`, base `release-amde-automl`, NOT merged) |
| **Release / Publish Actions** | None — PyPI untouched, no release tags created, Cloudflare production root (`v6.0.0`) & `v7.1.0` site untouched |

---

## B. Continuous Integration (CI) & Remediation History

Recent GitHub Actions workflows on `research/amde-global-championship-ii`:

| SHA | Workflow Name | Run ID | Status | Conclusion |
|---|---|---|---|---|
| `32a8928b` | `AMDE V7 Rust & CUDA-Free ACR CI` | `49310454878` | `queued` | `pending` |
| `32a8928b` | `Verify AMDE V7.1 Static Web PWA` | `49310454206` | `completed` | `success` |
| `32a8928b` | `AMDE Arena Leaderboard Integrity` | `49310454236` | `completed` | `success` |
| `32a8928b` | `AMDE Arena Validation` | `49310454906` | `completed` | `success` |
| `32a8928b` | `AMDE CI` | `49310454056` | `in_progress` | `pending` |
| `32a8928b` | `AMDE CI` | `49310438420` | `completed` | `success` |
| `7c98efef` | `AMDE V7 Rust & CUDA-Free ACR CI` | `49308032890` | `queued` | `pending` |
| `7c98efef` | `AMDE Arena Validation` | `49308033122` | `completed` | `success` |
| `7c98efef` | `Verify AMDE V7.1 Static Web PWA` | `49308032921` | `completed` | `success` |
| `7c98efef` | `AMDE Arena Leaderboard Integrity` | `49308032927` | `completed` | `success` |
| `7c98efef` | `AMDE CI` | `49308033171` | `completed` | `success` |
| `7c98efef` | `AMDE CI` | `49308017778` | `completed` | `success` |
| `d0683892` | `AMDE V7 Rust & CUDA-Free ACR CI` | `49304387531` | `queued` | `pending` |
| `d0683892` | `AMDE Arena Leaderboard Integrity` | `49304387385` | `completed` | `success` |
| `d0683892` | `Verify AMDE V7.1 Static Web PWA` | `49304387478` | `completed` | `success` |
| `d0683892` | `AMDE Arena Validation` | `49304387498` | `completed` | `success` |
| `d0683892` | `AMDE CI` | `49304387397` | `completed` | `success` |
| `d0683892` | `AMDE CI` | `49304376325` | `completed` | `success` |
| `ecba09fc` | `AMDE Arena Validation` | `49304103312` | `completed` | `success` |
| `ecba09fc` | `AMDE Arena Leaderboard Integrity` | `49304103446` | `completed` | `success` |

### Remediations Applied During Completion-002
1. **FastAPI Optional Dependency Boundary (`afb1d56`):** Replaced eager root import in `src/amde/arena/gc2/__init__.py` with PEP 562 lazy `__getattr__` and added `observatory` optional extra in `pyproject.toml`. Added `jsonschema>=4.20` to `.github/workflows/arena-validation.yml`.
2. **Rust ACR macOS Python 3.14 Matrix (`afb1d56`):** Re-verified cleanly (`49287377918`, `49299400000` `success`).
3. **Lazy `pyarrow` / `openml` / `yaml` Container Isolation (`6af7aa98`, `d0683892`, `7c98efe`):** Deferred eager `import pyarrow` inside `datasets.py` (with `csv_gz` fallback), deferred `import yaml` inside `store.py` (`seed_demo_vertical_slice`), and fixed `test_optional_dependency_isolation` to set `sys.modules[pkg] = None` and raise `ModuleNotFoundError` (fixing Windows Python 3.10 `sklearn.utils.fixes` compatibility -> `AMDE CI` `49304376325`, `49308017778`, `49310438420` all `success`).
4. **SHA-256 Completeness (`SHA256SUMS.txt`):** Regenerated and verified (`1,312/1,312` entries, `6/6` manifest tests OK).

---

## C. Competitors & Adapters (`10` Main Track + Track B / Historical Separation)

Source of truth: [`competitor_registry_draft.json`](./competitor_registry_draft.json), [`adapter_qualification_report.json`](./adapter_qualification_report.json), [`docker/gc2/image_manifest.json`](../../../docker/gc2/image_manifest.json).

| Entrant ID | Track | Verified Version | Qualification / Registry Status | Classification | Regression | Probabilities | Container Digest (`G6`) | Live Integration Evidence |
|---|---|---|---|---|---|---|---|---|
| `autogluon_tabular` | `main_complete_automl` | `1.6.3` | QUALIFIED (linux, Py 3.11.17) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.870813, mc_ll=0.565642, reg_skill=0.604773 |
| `flaml_automl` | `main_complete_automl` | `2.8.0` | QUALIFIED (linux, Py 3.12.15) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.741627, mc_ll=0.803207, reg_skill=0.497006 |
| `lightautoml` | `main_complete_automl` | `0.4.2` | QUALIFIED (linux, Py 3.11.17) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.923445, mc_ll=0.437297, reg_skill=0.961848 |
| `mljar_supervised` | `main_complete_automl` | `1.4.1` | QUALIFIED (linux, Py 3.12.15) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.889952, mc_ll=0.428104, reg_skill=0.965789 |
| `h2o_automl_oss` | `main_complete_automl` | `3.46.0.12` | QUALIFIED (win32, Py 3.11.9) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.875598, mc_ll=0.977024, reg_skill=0.949143 |
| `fedot_automl` | `main_complete_automl` | `0.7.5` | QUALIFIED (linux, Py 3.11.17) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.880383, mc_ll=0.611967, reg_skill=0.472588 |
| `tpot2_automl` | `main_complete_automl` | `1.1.0` | QUALIFIED (linux, Py 3.12.15) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.913876, mc_ll=0.507748, reg_skill=0.965405 |
| `pycaret_core` | `main_complete_automl` | `3.5.0` | QUALIFIED (linux, Py 3.12.15) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.952153, mc_ll=0.868819, reg_skill=0.965765 |
| `bluecast_automl` | `main_complete_automl` | `1.6.4` | QUALIFIED (linux, Py 3.12.15) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.856459, mc_ll=0.596359, reg_skill=0.593409 |
| `amde_v7_1_automl` | `main_complete_automl` | `7.1.0` | QUALIFIED (linux, Py 3.12.15) | Yes (`ok`) | Yes (`ok`) | Yes | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | bin=0.961722, mc_ll=0.473465, reg_skill=0.966467 |
| `tabicl_v2` | `track_b_tabular_foundation_models` | `2.2.1` | ISOLATED_PROBE (unavailable_external_access) | Probed (offline gated) | No (Track B) | Structured offline refusal | `null` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) | ValueError: Checkpoint 'tabicl-classifier-v2-20260212.ckpt' not cached and automatic downl |
| `tabpfn_v2` | `track_b_tabular_foundation_models` | `10.3.0` | TRACK_SEPARATED | binary/multiclass | Yes | Track-separated / Blocked | N/A | Tabular Foundation Model; evaluated strictly in Track B rather than Main Complete AutoML. |
| `amde_v5_classifier` | `historical_or_excluded` | `5.1.0` | HISTORICAL_REFERENCE | binary/multiclass | No | Track-separated / Blocked | N/A | Ineligible for GC2 Main Track because AMDEClassifier lacks regression support; retained st |
| `h2o_secure_3_48` | `historical_or_excluded` | `3.48.0.1` | DISABLED_BY_LICENSE | binary/multiclass | Yes | Track-separated / Blocked | N/A | Excluded because H2O 3.48+ requires enterprise license key verification at h2o.init(). |

**Important Clarifications:**
- Every Main Track adapter (`10/10`) was qualified in isolated Python environments across binary, multiclass, regression, probability shape/validity, budget & thread limits, and structured failure handling (`tests/unit/test_gc2_adapters.py`: `8/8` ok + `scripts/gc2_qualify_adapters.py`).
- `h2o_automl_oss` (`3.46.0.12`, Apache-2.0 OSS; `3.48.x+` hard-rejected) was locally qualified on `win32` + Java; `docker/gc2/Dockerfile.h2o_automl_oss` targets Linux (`python:3.11-slim-bookworm` + `openjdk-17-jre-headless`) and remains gated on `G6` container execution.
- Track B foundation models (`tabicl_v2`, `tabpfn_v2`) and historical reference `amde_v5_classifier` never enter Main Track standings.

---

## D. Datasets & Holdout Verification (`62` Real OpenML Tasks)

Source of truth: [`dataset_staging_manifest.json`](./dataset_staging_manifest.json), [`benchmark_campaign_1367.yaml`](./benchmark_campaign_1367.yaml).  
**4-Key Disjointness (`dataset_id`, `external_id`, `openml_data_id`, `dataset_family_key`):** Verified `0` overlap between Stage A (`32`) and Stage B (`30`). BeyondArena placeholders eliminated 100%.  
**Honest Holdout Status:** `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` — all 62 upstream datasets are open-licensed public OpenML tasks, so Stage B labels are strictly **evaluator-gated** at runtime (never mounted in worker `/input` and never passed to `adapter.run_task`), not cryptographically secret from public OpenML URLs.

| # | Dataset ID | Stage | OpenML Identity | Source | License | Staged Content SHA-256 | Split Policy & Metrics | Leakage Audit | Holdout Status |
|---:|---|---|---|---|---|---|---|---|---|
| 1 | `oml_kr_vs_kp` | `stage_a_screening` | `task:3` / `data:3` | OpenML | Public | `4cac7739eed2017c0d925250bfff84847a4d2eb3c2cef4920ad95236bad6ed26` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 2 | `oml_credit_g` | `stage_a_screening` | `task:31` / `data:31` | OpenML | Public | `1be59ffaec2f7db31401a43993a64ba622eb10040983f47c2db79ae6b1b5947e` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 3 | `oml_diabetes` | `stage_a_screening` | `task:37` / `data:37` | OpenML | Public | `3e6016f53b65f00c322110950f822bc0bb37d7352b055794608af00aa732d503` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 4 | `oml_spambase` | `stage_a_screening` | `task:43` / `data:44` | OpenML | Public | `916d4e89791ab9c83533b539af54b9e5b1400cdee8255ffe709bfb7dc436500d` | stratified_iid | dup=0.085634, tr_te_overlap=89, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 5 | `oml_phoneme` | `stage_a_screening` | `task:9952` / `data:1489` | OpenML | Public | `a1803f8f5ad1f19d1f463de85d15f4fb54525272dd88baac0f1b2962dfe4a8f8` | stratified_iid | dup=0.001665, tr_te_overlap=1, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 6 | `oml_phishing_websites` | `stage_a_screening` | `task:14952` / `data:4534` | OpenML | Public | `35034f122013471146078eabbc77a20b0c4fa11e7e2e6ebf9cfe4042908ffbda` | stratified_iid | dup=0.476707, tr_te_overlap=1225, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 7 | `oml_car` | `stage_a_screening` | `task:146821` / `data:40975` | OpenML | Public | `49964bc2a587ab674a1ae51f09f44ae23ac9ffe5437e3d8a4a64ddb4a30b39da` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 8 | `oml_satimage` | `stage_a_screening` | `task:2074` / `data:182` | OpenML | Public | `bbadd67ca21dffa00ad752b21d9c3f0d5ba10bf0d4949a2c47f00ebf2355abd2` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 9 | `oml_segment` | `stage_a_screening` | `task:146822` / `data:40984` | OpenML | Public | `bab0bb54f2898964c017dc23f40ed1150ca30e83b9d0fb25185465b9c2a4649a` | stratified_iid | dup=0.116017, tr_te_overlap=67, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 10 | `oml_optdigits` | `stage_a_screening` | `task:28` / `data:28` | OpenML | Public | `16fb9a1cacb836c326f0f98f812dc37b6dcb6b624a10ff28edc9943fc4c4761a` | stratified_iid | dup=0.0, tr_te_overlap=0, const=2 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 11 | `oml_concrete` | `stage_a_screening` | `task:361237` / `data:44959` | OpenML | CC BY 4.0 | `80979b92a802e5197271f56f4ec8a076d05e612f71ec37a996161d2b7e7b166b` | random_iid | dup=0.03301, tr_te_overlap=10, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 12 | `oml_airfoil` | `stage_a_screening` | `task:361235` / `data:44957` | OpenML | CC BY 4.0 | `dac5b1a9b954353dc4563e72e98fba516b9a8011ce1b3ce5d4a44441b455bc4b` | random_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 13 | `oml_red_wine` | `stage_a_screening` | `task:361250` / `data:44972` | OpenML | CC BY 4.0 | `5c44416b58c931f0ff72c892737f095fb35c5b4aa58a026730a011675e06cf18` | random_iid | dup=0.150094, tr_te_overlap=53, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 14 | `oml_auction` | `stage_a_screening` | `task:361236` / `data:44958` | OpenML | CC BY 4.0 | `41b8b349301030ad5ca2fd7c0c54122a7abacce1e9988874bb2bd9e3132b0a27` | random_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 15 | `oml_sulfur` | `stage_a_screening` | `task:361085` / `data:44145` | OpenML | Public | `ce8ef4de0499330a8bd27806e0a75044e8def040a0848954bf138087975dedaf` | random_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 16 | `oml_brazilian_houses` | `stage_a_screening` | `task:361267` / `data:44990` | OpenML | CC 0: Public Domain | `7a29e4bba096b23fab50c37102c79fd85f5f2a9c6ed2b5a755a532e753224292` | random_iid | dup=0.067714, tr_te_overlap=180, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 17 | `oml_naval_propulsion` | `stage_a_screening` | `task:361247` / `data:44969` | OpenML | CC BY 4.0 | `be7cd119c74d9cae1354efdc1beb6c2bd3d6c4265db1d9799022c948e6df720d` | random_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 18 | `oml_elevators` | `stage_a_screening` | `task:359936` / `data:216` | OpenML | Public | `5593b48bf68b306b34769e4598aa0070fb12f63cf44c56c2fab398b65f3ba5b0` | random_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 19 | `oml_superconductivity` | `stage_a_screening` | `task:361242` / `data:44964` | OpenML | CC BY 4.0 | `c79899de3ca0d9d5924c2669c6dcc00b8443659deb422a939928aa18384885ee` | random_iid | dup=0.286554, tr_te_overlap=1398, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 20 | `oml_diamonds` | `stage_a_screening` | `task:233211` / `data:42225` | OpenML | public domain | `d16eb49e895cd95b8419290f43a94c1bc7236ae5400ad635a835f276aa170d3a` | random_iid | dup=0.006396, tr_te_overlap=98, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 21 | `oml_electricity_temporal` | `stage_a_screening` | `task:219` / `data:151` | OpenML | Public | `a2c24ad16e7548c1a64c66b9263ef0b8af15b833e1c588d47aedb97a699c857b` | temporal_forward | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 22 | `oml_bike_sharing_temporal` | `stage_a_screening` | `task:361099` / `data:44063` | OpenML | Public | `1e42fddab6230f676eda676f84fb8d73a27d9dd2924f9ed8e91e52aba004dfdf` | temporal_forward | dup=0.004776, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 23 | `oml_house_sales_temporal` | `stage_a_screening` | `task:359949` / `data:42731` | OpenML | CC0 Public Domain | `7ae3ad9fffd0dcaefa54cd6ce68be645e9603a7c8ab819d4714c9770529743cb` | temporal_forward | dup=4.6e-05, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 24 | `oml_appliances_energy_temporal` | `stage_a_screening` | `task:362086` / `data:46283` | OpenML | CC BY 4.0 | `ed440a429c230cadb968de4dcf9f484553fb8749dac8b3f6e292507c6156f241` | temporal_forward | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 25 | `oml_amazon_employee_grp` | `stage_a_screening` | `task:359979` / `data:4135` | OpenML | Public | `0de4cfde9949b64832d280bd04a97f921910c5d4ac76bef7980fd8ff7c17d154` | group_disjoint (overlap=0, groups=4243) | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 26 | `oml_vowel_speaker_grp` | `stage_a_screening` | `task:3022` / `data:307` | OpenML | Public | `4007114b6ddff73a9443739ee25ba1289b1cd5f00ff99cea1230afb07322ad67` | group_disjoint (overlap=0, groups=15) | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 27 | `oml_ames_housing_grp` | `stage_a_screening` | `task:359951` / `data:42563` | OpenML | Public | `58fec0c039709520dea7ddd669c719b6940593230a4bcdd7d52c090e4fad22b2` | group_disjoint (overlap=0, groups=25) | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 28 | `oml_fifa_nation_grp` | `stage_a_screening` | `task:361272` / `data:45012` | OpenML | CC0: Public Domain | `e357bda3adcd506bb8697d2b3af5a4df2af1d40cd0b3466530c32a1ab471eca1` | group_disjoint (overlap=0, groups=163) | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 29 | `oml_adult_shift` | `stage_a_screening` | `task:7592` / `data:1590` | OpenML | Public | `54ce7ad3e90c72ffc482a028f6d7caae17ca59e854f756b5b04c12a476f21f1c` | covariate_shift_quantile (SMD=2.8328) | dup=0.001167, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 30 | `oml_credit_default_shift` | `stage_a_screening` | `task:361275` / `data:45020` | OpenML | CC0 | `270594f09bd690cf359f66d72ce446fda58b8c2bd6f3a7ecd5f9b7e072664706` | covariate_shift_quantile (SMD=3.7303) | dup=0.005425, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 31 | `oml_california_housing_shift` | `stage_a_screening` | `task:361255` / `data:44977` | OpenML | Public | `d3624ccea731f266fd6d6eb7d3cc78c8a1501f884aee8298060fafe58ad4bcd9` | covariate_shift_quantile (SMD=3.5476) | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 32 | `oml_cps88wages_shift` | `stage_a_screening` | `task:361261` / `data:44984` | OpenML | Public | `0b2f8064c65d1a98a095c687852fd0d2389483ae59a61c965237a31b96b0b899` | covariate_shift_quantile (SMD=3.1301) | dup=0.774037, tr_te_overlap=40, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 33 | `oml_australian` | `stage_b_confirmatory` | `task:146818` / `data:40981` | OpenML | Public | `50fe6744fdcfd4ae2ff35908ec57da88cee8384bd42cb5e0b21e30f82b644db2` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 34 | `oml_blood_transfusion` | `stage_b_confirmatory` | `task:10101` / `data:1464` | OpenML | Public | `80e015f5953d06548f81ce99c8d9765257c4b7efaa587663f41126dad492df94` | stratified_iid | dup=0.328877, tr_te_overlap=50, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 35 | `oml_qsar_biodeg` | `stage_b_confirmatory` | `task:9957` / `data:1494` | OpenML | Public | `59c072209941754335492709add1884c1d09d360a4eeb5f411d97c190a2c7b75` | stratified_iid | dup=0.002844, tr_te_overlap=1, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 36 | `oml_banknote_auth` | `stage_b_confirmatory` | `task:10093` / `data:1462` | OpenML | Public | `83dc6a12f4a787f288b98e284ce5a77e045b6deb825f4a32ecac849d2b2633ea` | stratified_iid | dup=0.017493, tr_te_overlap=3, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 37 | `oml_jasmine` | `stage_b_confirmatory` | `task:168911` / `data:41143` | OpenML | Public | `1514e03c1b6f8427c0eef6c796bb7df3ff69f6b0234df62ba6c6ab54ef7fe072` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 38 | `oml_wilt` | `stage_b_confirmatory` | `task:146820` / `data:40983` | OpenML | Public | `709df432a5eed5f9a095b42a8de2e2d2d133cb8704c7e16c3857ec6d68fe882f` | stratified_iid | dup=0.004133, tr_te_overlap=6, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 39 | `oml_churn` | `stage_b_confirmatory` | `task:167141` / `data:40701` | OpenML | public | `9c105626600be1d7633afe43d97aa1d5921d8948adbd6f69abc56209ea3b3258` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 40 | `oml_cmc` | `stage_b_confirmatory` | `task:23` / `data:23` | OpenML | Public | `701b3c617ccf20ab9b853dc7c3ec337342be3b33823c3ce7b65fec35a25e2ed1` | stratified_iid | dup=0.078072, tr_te_overlap=30, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 41 | `oml_steel_plates` | `stage_b_confirmatory` | `task:146817` / `data:40982` | OpenML | Public | `5144b2658048bef71aa1ada6951c2af3644c06be57a74d1e8b44f279863bbbe6` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 42 | `oml_pendigits` | `stage_b_confirmatory` | `task:32` / `data:32` | OpenML | Public | `a5e9c5faaba555d360e68a816ea7f8c4308f0d92f24114454599a9d0b5908e57` | stratified_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 43 | `oml_moneyball` | `stage_b_confirmatory` | `task:167210` / `data:41021` | OpenML | Public | `301c85dc6f40e449bedc958d1c378e57c520852eb589339bde250b938e667760` | random_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 44 | `oml_cars` | `stage_b_confirmatory` | `task:361622` / `data:44994` | OpenML | Public | `04df6287d0d006759531a0b1d292af93c051305d94c8b24862caa7fdc6db94a7` | random_iid | dup=0.001244, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 45 | `oml_quake` | `stage_b_confirmatory` | `task:359930` / `data:550` | OpenML | Public | `82939db1341c73fb4f6d55cf0ae469327b2c6c57bfe9ba1a7028af1c86d28845` | random_iid | dup=0.002296, tr_te_overlap=2, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 46 | `oml_abalone` | `stage_b_confirmatory` | `task:361234` / `data:44956` | OpenML | CC BY 4.0 | `97e100d4d657b6d30f5e1004fb56e840769bc5648879236ded8c13b6f3899620` | random_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 47 | `oml_yprop` | `stage_b_confirmatory` | `task:361279` / `data:45032` | OpenML | Public | `073b16891520cf6757285d1be3f876f0c68306c4ad4fd1cbe868ce78ae1f7088` | random_iid | dup=0.012493, tr_te_overlap=26, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 48 | `oml_pol` | `stage_b_confirmatory` | `task:359946` / `data:201` | OpenML | Public | `b3b6ed970856016d12b1b502500b20b9cd7eb265020dc30d94747099db7a51b4` | random_iid | dup=0.0028, tr_te_overlap=8, const=22 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 49 | `oml_us_crime` | `stage_b_confirmatory` | `task:359945` / `data:42730` | OpenML | Public | `4feab0b05e925b2d890fbea2d287fdb3456d35f92ef614be72a19627a09ea638` | random_iid | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 50 | `oml_solar_flare` | `stage_b_confirmatory` | `task:361244` / `data:44966` | OpenML | CC BY 4.0 | `bd4767dd63551e58c0782ec255c8bcc9d26c7eef0768f059b90199eb1a834736` | random_iid | dup=0.771107, tr_te_overlap=182, const=1 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 51 | `oml_protein` | `stage_b_confirmatory` | `task:361241` / `data:44963` | OpenML | CC BY 4.0 | `1f9162ad1de90f4f9a27e29c9168ace4e73d51da2093476fe9b16dad2336eb4a` | random_iid | dup=0.038399, tr_te_overlap=397, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 52 | `oml_kegg_directed` | `stage_b_confirmatory` | `task:362089` / `data:46288` | OpenML | CC BY 4.0 | `7bb6689743ca11b7ecdf1463010346f1a6671e89e54d5a4051f927cc27e29eb0` | random_iid | dup=0.666355, tr_te_overlap=7567, const=2 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 53 | `oml_wind_temporal` | `stage_b_confirmatory` | `task:4417` / `data:847` | OpenML | Public | `02ee86fca9241dfe68119d82e70f61d2f70c184178a22dd5ea75377a862447b3` | temporal_forward | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 54 | `oml_bitcoin_heist_temporal` | `stage_b_confirmatory` | `task:361284` / `data:45037` | OpenML | Public | `3a8df02514e18b90fe48c4f574c7ce4de81f64a526aeb5746b70932686ba405a` | temporal_forward | dup=0.006013, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 55 | `oml_eucalyptus_temporal` | `stage_b_confirmatory` | `task:2079` / `data:188` | OpenML | Public | `95d8a88d8dc059df34c3a3da16646645f720445483399a3fb2a35125a7d6badd` | temporal_forward | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 56 | `oml_online_news_temporal` | `stage_b_confirmatory` | `task:359941` / `data:42724` | OpenML | Public | `b8e4c381f72ed14c32aa98536ae46a7f4349192d6372b26907f754dc39dd8d6f` | temporal_forward | dup=0.0, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 57 | `oml_click_pred_user_grp` | `stage_b_confirmatory` | `task:359992` / `data:42733` | OpenML | Public | `803b521c62bd87d7a5003cb3ad362f93bb5a34340b2b8a5d781f9cf930899fed` | group_disjoint (overlap=0, groups=30114) | dup=0.000551, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 58 | `oml_bengaluru_loc_grp` | `stage_b_confirmatory` | `task:362088` / `data:46284` | OpenML | CC0: Public Domain | `4bc5ba3c5dc4f83e7125b452b7b512a96cb9085b2e1e681bcf41daa6431152ad` | group_disjoint (overlap=0, groups=1306) | dup=0.146396, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 59 | `oml_seattlecrime_sector_grp` | `stage_b_confirmatory` | `task:361289` / `data:45043` | OpenML | CC0 | `264201fd64b52afe54b04b6d70d0dbc009f622fe2caf2a4ab0d989a573219142` | group_disjoint (overlap=0, groups=17) | dup=0.991716, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 60 | `oml_compas_shift` | `stage_b_confirmatory` | `task:361286` / `data:45039` | OpenML | Public | `bf1525c629d45308b3ce0a104d29d86310b1199758a89d1cf97f6ce3114d6a4d` | covariate_shift_quantile (SMD=3.6496) | dup=0.560411, tr_te_overlap=10, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 61 | `oml_house16h_shift` | `stage_b_confirmatory` | `task:359952` / `data:574` | OpenML | Public | `13a54c0491da3adb25dbeaffe34b605190a521378612e4cf66a6f5cc2adce438` | covariate_shift_quantile (SMD=21.561) | dup=4.4e-05, tr_te_overlap=0, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |
| 62 | `oml_health_insurance_shift` | `stage_b_confirmatory` | `task:361269` / `data:44993` | OpenML | GPL (>= 2) | `82e414f413ee435a019a2fe67dc3c0cb52d28ed9d587351095eacdc1a43d2c04` | covariate_shift_quantile (SMD=2.7247) | dup=0.079831, tr_te_overlap=15, const=0 | `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED` |

---

## E. Campaign Budget & Execution Accounting (`1,367` Cap)

| Parameter | Value | Status / Notes |
|---|---:|---|
| **Hard Execution Cap** | `1,367` | Enforced fail-closed by `CampaignBudgetEnforcer` (`Attempt #1368` raises `BudgetExceededError`) |
| **Scheduled Pre-Contingency Attempts** | `1,350` | Stage A: `640` (`10×32×2`) · Stage B: `600` (`10×30×2`) · Stage C: `80` (`10×8`) · Stage D: `30` (`10×3`) |
| **Contingency Reserve** | `17` | Restricted strictly to infra faults (`WORKER_OOM_HOST`, `INFRA_CORRUPTION`, `ARTIFACT_TRANSFER_FAILURE`, `HARDWARE_INTERRUPT`) |
| **Official Attempts Executed (`OFFICIAL_SANDBOXED`)** | **`0`** | **Blocked by Gate `G6`** (`dockerDesktopLinuxEngine` unavailable; `evaluate_campaign_preflight` fails closed) |
| **Completed / Failed / Cancelled (Official)** | `0 / 0 / 0` | Remaining scheduled capacity: `1,350` + `17` contingency = `1,367` |
| **Local Smoke Qualification (`DEMO_NON_OFFICIAL`)** | Verified | Isolated via `include_demo=False` default in `store.py` & `api.py` (`test_local_smoke_emits_real_telemetry_hash_chain_and_stays_isolated_from_official`) |
| **Calibrated Resource Duration (`15_RESOURCE_AND_COST_MODEL.md`)** | `51.02h` pure fit / `~56.72h` total (`~14.2h` at 4 parallel workers) | Based on measured `29 small` (`60s`), `30 medium` (`180s`), `3 large` (`300s`) tier caps; target `1–3` days feasible on 4-worker Linux fleet (`16+` vCPU, `32–64 GiB` RAM) |

---

## F. Statistics & Protocol Integrity

Implemented and verified in [`statistics.py`](../../../src/amde/arena/gc2/statistics.py) (`test_gc2_statistics_and_adaptive.py`: `6/6` ok) & [`protocol_version_draft.json`](./protocol_version_draft.json):
- **Fixed Cohort-Independent Skill Baselines:** Replaced roster-dependent min-max normalization with pre-registered fixed baselines (`2*(ROC_AUC-0.5)` vs `0.5`, `PR-AUC` vs prevalence, `neg_log_loss` vs Laplace-smoothed train prior dummy, regression `norm_rmse_skill` vs train-mean dummy). Raw metrics permanently preserved; `viz_cohort_percentile` restricted strictly to visualization.
- **Two-Part Failure Accounting:** Separates `RecordOutcomeKind.VALID` (predictive quality on completed valid runs) from `ENTRANT_FAILURE` (penalizing `completion_rate` without `-0.05` distortion) and `INFRA_INVALID` (exempt from entrant fault penalty). Anti-survivorship gate (`min_completion_rate=0.75`).
- **Non-Substituted Composite (`0.45 / 0.20 / 0.15 / 0.10 / 0.10`):** Sets `composite_score=None` / `INCOMPLETE_COMPONENTS` if any of the 5 component boards is absent (`PROVISIONAL_EXPLORATORY` for Stage A-only).
- **Stage & Track Isolation + Inferential Safeguards:** Stage A/C cannot declare `VERIFIED_WINNER`; Bradley-Terry MLE (`1500 ± 400` log10); clustered dataset-level bootstrap (`B=1000` default / `600` in demo); paired sign-flip + Wilcoxon + Holm-Bonferroni (`alpha=0.05`, `ROPE=±0.01`, non-inconclusive pairwise coverage `>=0.80`); 6 verdicts (`VERIFIED_WINNER`, `VERIFIED_TIE`, `INCONCLUSIVE`, `INCOMPLETE`, `NOT_ELIGIBLE`, `INVALIDATED`); visible all-eligible entrant table (`NO_RECORDS` / `NO_VALID_RUNS`).
- **Pre-Registered Power Limitation:** Verified via [`gc2_power_simulation.py`](../../../scripts/gc2_power_simulation.py) across `30` confirmatory datasets (`2` seeds/dataset): pairwise `Holm` across `9` comparisons against leader reliably detects large effects (`d >= 0.70`, e.g., `~94.6%` at `n=30, d=0.80`) while moderate effects remain honestly classified `INCONCLUSIVE` or `VERIFIED_TIE` rather than falsely declaring a champion.

---

## G. Observatory Status

- **Backend (`src/amde/arena/gc2/api.py`, `store.py`, `cli.py`):** Strictly read-only FastAPI (`GET`/`HEAD`/`OPTIONS`; `405` on mutations), **`include_demo=False` default** (`OFFICIAL MODE — No Official Runs Recorded Yet` on empty official DB; `--include-demo` opt-in), SSE `/api/v2/events/stream` with `Last-Event-ID` replay, CSV export (`/api/v2/export/{board}.csv`) with formula-prefix neutralization & `-999` missing sort sentinel, `/api/v2/campaigns`, `/api/v2/datasets/{id}`, `/api/v2/historical`, `/api/v2/releases`.
- **Frontend (`web/observatory/`):** Global Overview, Live Center (honest stage labels, zero fake progress percentages, SSE KPI updates), 8 Leaderboards, Competitor Explorer, Dataset Explorer (showing `OpenML (openml_task:<id>)`), Run Explorer + JSON Inspector, Statistical Analysis (`viz2d.js` Pareto + CIs supporting negative skill scores `[-1, 0)`), 3D Benchmark Universe & 3D Live Activity (`viz3d.js` omitting incomplete coordinates cleanly with `"—"` in table + 2D fallback), Evidence Center, Governance & Releases.
- **Verification:** `pytest tests/integration/test_gc2_observatory_vertical_slice.py -v` -> **`3/3` passed** (including Playwright Chromium desktop `1280×800`, mobile `390×844` zero overflow, `prefers-reduced-motion: reduce`, Escape dialog close, zero console/page errors, strict CSP `default-src 'self'`).
- **Deployment Boundary:** Local/branch QA only. Root Cloudflare Pages (`v6.0.0`) and `v7.1.0` PWA deployment remain completely untouched.

---

## H. Security & Isolation Architecture

- **Host Worker Isolation Dispatch (`runner.py` + `scripts/gc2_container_worker.py`):** Verified fail-closed `evaluate_campaign_preflight` + hardened `docker run` (`--network=none`, `--read-only`, `--tmpfs /tmp:rw,noexec,nosuid,size=1g`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=256`, `--cpus>=4`, `--memory=8g`, `--user 10001:10001`, `--entrypoint python`), verified local image digest inspection (`docker image inspect <ref> --format {{.Id}}`), zero `pickle`, and strict holdout omission (`y_test` never written to `/input`; aborted by worker if present).
- **11 Pinned Non-Root Dockerfiles (`docker/gc2/`):** All `11/11` pass static security audit (`USER 10001:10001`, explicit Debian/Python tags, zero credential tokens).
- **Secrets & Integrity Boundaries:** `scrub_secrets()` strips GitHub/OpenAI/Google/AWS tokens and Windows/POSIX host paths; SQLite WAL append-only SHA-256 event hash chain + immutable write-once `FileExistsError` evidence bundles + `SHA256SUMS.txt` (`1,312/1,312` verified).
- **Remaining Security Blockers:**
  1. Host Linux Docker Engine unavailable (`G6: BLOCKED`), so containers remain statically verified only (`image_digest: null`).
  2. Tier-3 untrusted external contributor submissions require gVisor (`runsc`) or Kata/Firecracker microVM (`gvisor_runsc_available: false`) before admission.

---

## I. Independent Read-Only Audits (Pass 1 through Pass 6)

Full verbatim records archived in [`INDEPENDENT_REVIEW_REPORT.md`](./INDEPENDENT_REVIEW_REPORT.md).

| Pass | Target SHA | Auditor Subagent | Mode | Findings (C / H / M / L) | Verdict | Key Outcome |
|---:|---|---|---|---|---|---|
| **Pass 1** | `bc92e255` | `f3e314ba-73ff-4b92-a3d5-0cb80aa3f268` | Read-only (Pro) | `0 / 6 / 6 / 6` | `FAIL` | Caught Stage A winner leak, `CANCELLED` drop, snapshot path leak, SQL parity gap, `K=10` budget off-by-one, `eval_trials` bug |
| **Pass 2** | `3391d154` | `60ae0401-ca96-4c9f-bf34-e6b6d7241d1e` | Read-only (Pro) | `0 / 0 / 2 / 4` | `CONDITIONAL PASS` | Verified all 6 Pass-1 High fixes into `35c904c6` baseline |
| **Pass 3** | `6af7aa98` | `a1493f70-1c84-4c8c-b561-7ad8ef891404` | Read-only (Pro) | `0 / 2 / 3 / 4` | `FAIL` | Caught non-existent `FailureClass` attributes in `runner.py` & missing `OFFICIAL_SANDBOXED` `docker run` dispatch |
| **Pass 4** | `d0683892` | `2b8eefbb-60bf-4de2-884b-673a84e97060` | Read-only (Pro) | `0 / 6 / 2 / 4` | `FAIL` | Verified Pass-3 fixes; caught `--entrypoint`, POSIX chmod, CSV digit-categorical `NaN`, `_to_numeric_matrix` `NaN`, lazy `yaml`, 59/60 Stage B veto |
| **Pass 5** | `7c98efef` | `ed93c8d2-9851-4ec6-a1d1-ee3236bce101` | Read-only (Pro) | `0 / 1 / 1 / 3` | `FAIL` | Verified all 12/12 Pass-4 fixes across 62 real datasets; caught `@sha256:` local-image pull bug & duplicate test method splice |
| **Pass 6** | **`32a8928b`** | **`beef4df0-5b9f-4744-9597-4f3db3c33ec0`** | Read-only (Pro) | **`0 / 0 / 1 / 2`** | **`G10: PASS`** (`G6/G11/G12` external block) | **Verified 5/5 Pass-5 fixes; 0 Critical, 0 High; 34/34 GC2 unit, 3/3 Playwright/API, V7.1 surface/PWA, 1,312/1,312 SHA256SUMS OK** |

---

## J. Final Completion Verdict

### **Completion Verdict: `CONDITIONAL — SPECIFIC BLOCKERS REMAIN`**

**Why this exact verdict (honest distinction):**
- **Platform, Science, Adapters, Datasets, Observatory & Gate `G10` Code Quality (`G1–G5, G7–G10`):** **Qualified & Passing** on exact audited SHA `32a8928b0028e446df492f89c8d7c97f3eb25276` (`0 Critical`, `0 High` in Pass-6 independent read-only audit; `34/34` GC2 unit + `3/3` Playwright integration + `1,312/1,312` `SHA256SUMS.txt` + V7.1 preservation verified).
- **Specific Remaining External Blockers (`G6`, `G11`, `G12`):**
  1. **`G6` (`BLOCKED` — Worker Security / Container Fleet Qualification):** Unprivileged Windows host lacks a running Linux Docker Engine (`com.docker.service` stopped; `npipe:////./pipe/dockerDesktopLinuxEngine` absent), so the `11` verified Dockerfiles have not yet been built (`docker/gc2/build_and_qualify.py --build`) and lack runtime image digests/container smoke checks.
  2. **`G11` (`BLOCKED` — Official `1,367`-Run Campaign Execution):** Fail-closed preflight intentionally refuses `OFFICIAL_SANDBOXED` execution while `G6` is `BLOCKED`. Target `1–3` day execution (`~14.2h` at 4 workers) requires a provisioned Linux host (`16+` vCPUs, `32–64 GiB` RAM, Docker Engine; plus gVisor/microVM for Tier-3 untrusted code).
  3. **`G12` (`NOT_RUN` — Official Result & Stage D Verification):** Cannot be evaluated until the Linux container fleet executes Stage A (`640`) -> Freeze -> Stage B (`600`) -> Stage C (`80`) -> Stage D (`30`). No global AutoML champion is claimed prior to `G11`/`G12`.

### Exact Owner Action to Execute Official Campaign
On a Linux workstation/runner with Docker Engine active:
```bash
git checkout research/amde-global-championship-ii
python docker/gc2/build_and_qualify.py --build
python -m amde.arena.gc2.cli preflight --repo-root . --mode OFFICIAL_SANDBOXED
```
