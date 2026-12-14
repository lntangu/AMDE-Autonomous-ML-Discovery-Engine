# 01 — Forensic Audit of Championship Arena V2 / V2.1

**Audited Baseline:** Tag `v7.1.0` (`6289f3021ad5c7666b2d2522c030b33641661139`)  
**Audit Date:** `2026-12-14`

## 1. Baseline Verification Commands & Observed Results

| Verification Check | Exact Command | Observed Result |
|---|---|---|
| Arena + Web + Surface Suite | `python -m pytest tests/unit/test_arena_core.py tests/unit/test_arena_adversarial.py tests/unit/test_arena_cli_and_artifacts.py tests/unit/test_arena_novelty.py tests/unit/test_arena_statistics_scoring.py tests/integration/test_arena_championships.py tests/unit/test_web_data_integrity.py tests/unit/test_v7_1_public_surface.py -q` | **`38 passed in 206.10s`** |
| Official Historical Bundles | `amde-arena verify --run-dir results/arena/official/<run_id> --json` | **`9/9` bundles PASS** (`5` checked files each, `OFFICIAL_SANDBOXED`) |
| V7.1 Public Surface Gate | `python scripts/release/verify_v7_1_public_surface.py` | **`PASS`** (`31` active surfaces checked) |
| Static PWA Verification | `python scripts/v6/verify_web_pwa.py` | **`PASS`** (`19` routes HTTP 200) |
| Local Docker Daemon | `docker info --format '{{.ServerVersion}}'` | **Unavailable locally** (CLI installed; Linux engine pipe inactive on Windows host) |

## 2. Capability Classification Matrix

| Capability | Status | Source Path & Symbol | Tests / Evidence | Key Finding for GC2 |
|---|---|---|---|---|
| **Protocol & Track Enums** | `IMPLEMENTED_VERIFIED` | `src/amde/arena/protocol.py` (`ChampionshipType`, `EntrantCategory`, `RunOfficiality`, `CHAMPIONSHIP_SPECS`) | `test_arena_core.py` | Clean category separation (`V2`), lacks `NOT_ELIGIBLE`/`INVALIDATED` verdicts and 7-state run lifecycle. |
| **YAML/JSON Config Validation** | `IMPLEMENTED_VERIFIED` | `src/amde/arena/config.py` (`load_structured_file`, `ArenaRunConfig`) | `test_arena_core.py` | Strict `yaml.safe_load`; lacks 1,367 campaign budget & Stage A/B disjointness checks. |
| **Entrant Registry & Probing** | `IMPLEMENTED_VERIFIED` | `src/amde/arena/registry.py` (`EntrantSpec`, `EntrantRegistry`, `DEFAULT_ENTRANTS`) | `test_arena_core.py` | Probes local Python environment; lacks Draft 2020-12 schema, primary-source citations, and multi-container specs. |
| **AutoML Adapters (`builtin.py`)** | `IMPLEMENTED_PARTIAL` | `src/amde/arena/adapters/automl/builtin.py` (`AMDEv5ClassifierAdapter`, `FLAMLAutoMLAdapter`, `AutoGluonTabularAdapter`, `TPOTAutoMLAdapter`, `H2OAutoMLAdapter`, `TabPFNAdapter`) | `test_arena_championships.py`; V2 run `48052375157` | `AMDEv5ClassifierAdapter` rejects regression; `TPOT`/`H2O`/`TabPFN` not in official Docker image; no `LightAutoML`/`MLJAR`/`FEDOT`/`PyCaret`/`BlueCast`/`AMDE V7.1` adapters. |
| **Zero-Leakage Splits & Audit** | `IMPLEMENTED_VERIFIED` | `src/amde/arena/datasets/splits.py` (`build_disjoint_split`), `leakage_audit.py` (`audit_split_leakage`) | `test_arena_core.py`, `test_arena_adversarial.py` | Checks index overlap, duplicate feature hashes (`compute_duplicate_groups`), group crossover, and temporal order. |
| **Pre-Staged OpenML Archive** | `IMPLEMENTED_PARTIAL` | `src/amde/arena/datasets/staging.py` (`OFFICIAL_AUTOML_QUAL_SUITE`, `stage_qualification_datasets`, `load_staged_datasets`) | `test_arena_cli_and_artifacts.py` | SHA-256 verified offline `.npz`; only `8` datasets (`1` Beyond-IID task `219`). `load_openml_task_dataset` uses `.cat.codes`, losing native categorical labels for GBDTs/AutoGluon. |
| **Hardened Docker Sandbox** | `IMPLEMENTED_VERIFIED` | `src/amde/arena/runners/container_runner.py` (`build_hardened_docker_command`, `run_container_security_self_test`), `docker/arena/Dockerfile.official` | `results/arena/official/container_security_audit_v2_1.json` (`5/5` pass) | Enforces `--read-only --cap-drop=ALL --security-opt=no-new-privileges --user 10001:10001 --network=none`. Single monolithic image cannot co-host conflicting entrants (e.g. JVM H2O, Python<=3.12 BlueCast/FEDOT). |
| **Subprocess Runner & RSS** | `IMPLEMENTED_PARTIAL` | `src/amde/arena/runners/subprocess_runner.py`, `resource_monitor.py` (`current_peak_rss_mb`) | `test_arena_adversarial.py` | Strips secrets cleanly; `current_peak_rss_mb()` reads instantaneous `rss` rather than `peak_wset`/`ru_maxrss`. |
| **Scoring Metrics** | `IMPLEMENTED_PARTIAL` | `src/amde/arena/scoring/metrics.py` (`evaluate_predictions`) | `test_arena_statistics_scoring.py` | Regression `primary_score = -rmse` mixes scales across datasets; classification silently falls back from `roc_auc` to `balanced_accuracy` if `y_proba` is `None`. |
| **Ranking & Elo** | `IMPLEMENTED_PARTIAL` | `src/amde/arena/scoring/ranking.py` (`compute_task_ranks_and_elo`) | `test_arena_statistics_scoring.py` | Penalizes failures cleanly (`-inf`), but sequential Elo (`k_factor=16.0`) depends on dataset iteration order. |
| **Clustered Bootstrap & Holm Tests** | `IMPLEMENTED_VERIFIED` | `src/amde/arena/statistics/bootstrap.py`, `paired_tests.py`, `multiple_comparisons.py`, `report.py` | `test_arena_statistics_scoring.py` | Sound dataset-cluster aggregation, paired sign-flip, and Holm-Bonferroni; `paired_cluster_comparison` drops failed datasets unless pre-floored, creating survival bias. |
| **Write-Once SHA-256 Bundles** | `IMPLEMENTED_VERIFIED` | `src/amde/arena/artifacts/hashing.py`, `manifest.py`, `verifier.py` | `test_arena_cli_and_artifacts.py`, `test_arena_adversarial.py` | Strict RFC 8259 JSON, `ImmutabilityViolationError`, path escape protection, `SHA256SUMS.txt`. |
| **Sharded Execution & Merge** | `IMPLEMENTED_VERIFIED` | `src/amde/arena/championships/automl.py` (`run_automl_championship`, `merge_automl_shards`) | `test_arena_championships.py` | Sequential loop per seed shard; lacks queue, idempotent retries, 1,367 cap, or adaptive scheduling. |
| **Static V7.1 Web PWA** | `IMPLEMENTED_VERIFIED` | `web/index.html`, `web/app.js`, `web/styles.css`, `web/_headers` | `verify_web_pwa.py`, `verify_v7_1_public_surface.py` | Strict CSP, offline SW, `19` routes OK. Static JSON only; zero live SSE, 2D/3D visualizations, or Run Explorer. |
| **Observatory Backend & SSE** | `NOT_IMPLEMENTED` | — | — | No database, read-only API, or SSE event stream existed in V2.1. |
| **MicroVM Untrusted Isolation** | `DOCUMENTED_ONLY` | `docs/championship/SECURITY_AUDIT.md` (line 34) | — | Firecracker/gVisor recommended for untrusted external PRs; not implemented. |
