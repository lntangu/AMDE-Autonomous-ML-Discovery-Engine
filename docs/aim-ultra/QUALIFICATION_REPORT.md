# AIM ULTRA — M6 Full-System Qualification Report

**Generated (UTC):** `2026-12-23T08:09:34Z`  
**Highest Gate Reached:** **`NO_GO`**  
**Host:** `Windows-11-10.0.26300-SP0` (`Python 3.14.7`)  
**CPU / RAM:** `6C/12T`, `32544.5 MiB`  
**Local GPU:** `Quadro P2000` (`compute_cap=6.1`, `4096.0 MiB`, `has_tensor_cores=False` — explicitly NOT a `2x NVIDIA T4 sm_75` substitute)  
**Host Memory Enforcement:** `SOFTWARE_SELF_CAP_ONLY` (Windows host) / Track B WSL2 Ubuntu cgroup v2: `PASS`  

---

## 1. 5-Stage GO / NO-GO Gate Verdict

| Gate Stage | Status | Basis |
|---|---|---|
| **`NO_GO`** | `TRIGGERED` | `2` Critical/High defects |
| **`CONDITIONAL_GO`** | `NOT_MET` | Local unit, AIM ULTRA, security, manifest, and repeated-trial benchmarks |
| **`SOFTWARE_GO`** | `NOT_MET` | Local software gates + Track B (`QUAL-002` 2 GiB cgroup v2) |
| **`QUALIFICATION_GO`** | `NOT_MET` | Requires `SOFTWARE_GO` + `QUAL-001` (live `2x T4 sm_75` + `REAL_OPEN_WEIGHT`) + `QUAL-003` (`Q-10`) |
| **`RELEASE_GO`** | `NOT_MET` | Requires `QUALIFICATION_GO` + M7 `v7.2.0` release convergence |

### Critical / High Defects (`NO_GO` Triggers)

- AIM ULTRA pytest failed (failed=1, errors=0): ['tests/aim_ultra/test_architectural_consolidation.py::TestH1R2InventoryHonesty::test_h1_regression_unavailable']
- Unit suite failed (failures=3, errors=1): fail=['test_dynamic_stacking_ensemble (tests.unit.test_amde4_sota_upgrades.AMDE4SOTAUpgradesTests.test_dynamic_stacking_ensemble)', 'test_manifest_covers_all_git_tracked_files (tests.unit.test_manifest_completeness.ManifestCompletenessTests.test_manifest_covers_all_git_tracked_files)', 'test_core_automl_is_honestly_l0_cpu_only (tests.unit.test_v7_1_1_native_and_hardware.V711NativeAndHardwareTests.test_core_automl_is_honestly_l0_cpu_only)'], err=['test_artifact_store_blocks_traversal_symlinks_and_nul (tests.unit.test_v7_1_1_challenger_regressions.TestChallengerPolyglotAndSecurity.test_artifact_store_blocks_traversal_symlinks_and_nul)']

### Environment Blockers & Exact Missing Steps

- **QUAL-001 (`BLOCKED_BY_ENVIRONMENT`):** Track A live Kaggle 2x NVIDIA T4 (sm_75) + REAL_OPEN_WEIGHT model
  - Missing: `KAGGLE_API_TOKEN or ~/.kaggle/kaggle.json`, `kaggle CLI (`pip install kaggle`)`, `REAL_OPEN_WEIGHT cached/downloaded Apache-2.0/MIT model weights & dual-T4 sm_75 training/eval evidence`
- **QUAL-003 (`BLOCKED_BY_ENVIRONMENT`):** Q-10 external independent replication
  - Reason: Requires independent execution outside primary authoring host, OS user, and model-subagent environment.

**Exact Steps Required to Clear `NO_GO` and Reach `SOFTWARE_GO` / `QUALIFICATION_GO` / `RELEASE_GO`:**
1. Resolve all Critical/High defects listed under `NO_GO` Triggers and re-run `scripts/aim_ultra/run_full_qualification.py --run-tests`.
2. Configure `KAGGLE_API_TOKEN` or `~/.kaggle/kaggle.json` + `pip install kaggle`, run `scripts/aim_ultra/kaggle_train_pipeline.py preflight`, execute Track A on live `2x T4 sm_75` (`allow_bf16=False`), and verify downloaded `safetensors` + SHA-256 digests.
3. Execute `Q-10` independent replication on an external host/operator and record signed replication evidence.

---

## 2. Repeated-Trial Performance Benchmarks (`N >= 5`)

| Benchmark | Backend ID | N | Median | IQR | Std | p95 | Min | Max | Key Verification / Quality Metric |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `wal_event_ledger` (250 events + streaming verify) | `sqlite_wal_synchronous_full_begin_immediate` | 5 | 532.182 ms | 57.623 ms | 37.252 ms | 588.385 ms | 505.408 ms | 591.260 ms | chains_valid=`True`, sync=`2`, median throughput=`499.6 ev/s` |
| `sub003_native_bridge` (`rust_native`, dim=256, steps=32) | `aim_ultra.rust_native.v7` | 5 | 1.0394 ms | 0.0237 ms | 0.2499 ms | 1.4823 ms | 1.0193 ms | 1.5909 ms | parity=`True` (err=`8.88e-16`), speedup vs NumPy=`8.70x`, vs scalar=`67.62x` |
| `sub003_native_bridge` (`compiled_numpy`) | `aim_ultra.compiled_numpy.v2` | 5 | 9.0455 ms | 0.5752 ms | 0.9247 ms | 10.4214 ms | 8.4823 ms | 10.7528 ms | err vs scalar=`0.00e+00` |
| `sub003_native_bridge` (`independent_scalar_step`) | `independent_scalar_step_pure_python` | 5 | 70.2843 ms | 4.7739 ms | 11.8445 ms | 90.8048 ms | 66.1971 ms | 95.2757 ms | pure-Python scalar reference |
| `unified_discovery_engine` (max_evals=4) | `unified_discovery_engine_closed_loop` | 5 | 3414.18 ms | 161.63 ms | 107.34 ms | 3601.73 ms | 3374.72 ms | 3614.34 ms | all_verified=`True`, strategic=`offline_heuristic`, arms=`9` |
| `amf_model_pipeline` (`FIXTURE_SIMULATED`, 8 tasks, 4 SFT steps) | `pytorch_cpu_micro_causal_lm` | 5 | 462.38 ms | 140.18 ms | 112.75 ms | 625.76 ms | 378.96 ms | 650.98 ms | base_acc=`0.3750`, post_acc=`0.3750`, retention=`1.0000`, quant_mse=`5.280e-08` |

*AMF Labeling Note:* `amf_model_pipeline` is strictly labeled `provenance_kind=FIXTURE_SIMULATED` (`is_fixture_simulated=True`, `real_open_weight_qualified=False`). Post-transform per-task eval latency median=`22.001 ms`, p95=`28.073 ms`.

---

## 3. Security, License, Secret & Integrity Audit

- **Overall Audit Status:** `PASS`
- **Secret/Key Scan:** `PASS` (`141` files scanned across `src/amde/aim_ultra`, `scripts/aim_ultra`, `docs/aim-ultra`, `tests/aim_ultra`; `0` findings)
- **License & Provenance Audit:** `PASS` (all `BASE_MODEL_CANDIDATES` permissive SPDX=`True`, zero fabricated SHA-256=`True`, `CorpusBuilder` rejects non-permissive=`True`)
- **Protected Release Manifest (`SHA256SUMS.txt`):** `BYTE_IDENTICAL` (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`)
- **Dual-Domain Research Manifest (`verify_research_manifest.py`):** `passed=True` (`release=1274`, `research=4919`, `tracked=6195`, `overlap=0`, `missing=0`, `extra=0`)
- **Frozen Quota Ops (`scripts/quota_ops/` since `45374f6`):** `FROZEN_CLEAN`
- **Preserved Worktree (`aim_ultra_architecture_plan`):** `untouched=True` (HEAD=`None`)

---

## 4. Full Regression Results

| Suite | Command | Verdict | Details |
|---|---|---|---|
| **AIM ULTRA Suite** | `PYTHONPATH=src python -m pytest tests/aim_ultra -v` | `FAIL` | `passed=236`, `failed=1`, `errors=0`, `skipped=3`, `elapsed=337.565s`, `failed_tests=['tests/aim_ultra/test_architectural_consolidation.py::TestH1R2InventoryHonesty::test_h1_regression_unavailable']` |
| **V7.1.1 + Unit Suite** | `python scripts/run_unit_tests.py` | `FAILED` | `tests=703`, `failures=3`, `errors=1`, `skipped=17`, `release_digests=1274/1274`, `fail_headers=['test_dynamic_stacking_ensemble (tests.unit.test_amde4_sota_upgrades.AMDE4SOTAUpgradesTests.test_dynamic_stacking_ensemble)', 'test_manifest_covers_all_git_tracked_files (tests.unit.test_manifest_completeness.ManifestCompletenessTests.test_manifest_covers_all_git_tracked_files)', 'test_core_automl_is_honestly_l0_cpu_only (tests.unit.test_v7_1_1_native_and_hardware.V711NativeAndHardwareTests.test_core_automl_is_honestly_l0_cpu_only)']`, `error_headers=['test_artifact_store_blocks_traversal_symlinks_and_nul (tests.unit.test_v7_1_1_challenger_regressions.TestChallengerPolyglotAndSecurity.test_artifact_store_blocks_traversal_symlinks_and_nul)']` |
| **Quota Ops Unit/Adversarial** | `python -m unittest tests/unit/test_quota_ops.py -v` | `PASS` | `tests_ran=31`, `elapsed=22.152s` |
| **Engineering Ledger** | `python scripts/quota_ops/core.py validate-ledger docs/quota-ops/ENGINEERING_LEDGER.json` | `PASS` | `ok=True`, `entry_count=5` |

---

## 5. Track B (`QUAL-002` — 2 GiB Linux cgroup v2) Evidence

- **Status:** **`PASS`** (`enforcement_level_reported=CGROUP_V2_ENFORCED`)
- **Runner OS / Python:** `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43` (`Python 3.14.4`)
- **cgroup v2 Path:** `/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/run-p6923-i18277.scope`
- **`memory.max`:** `2147483648` bytes (exact 2 GiB)
- **`memory.swap.max`:** `0` bytes
- **`memory.peak`:** `1050370048` bytes (`1001.711 MiB` — `48.91%` of 2 GiB cap)
- **`memory.events`:** `oom=0`, `oom_kill=0`, `oom_group_kill=0`
- **Integrated Workload:** `UnifiedDiscoveryEngine` (`verified_pass=4/4`, `strategic=offline_heuristic`, `wal_jsonl_parity=True`) + `DATA-002`/`AMF` (`passed=True`, `provenance=FIXTURE_SIMULATED`, `rolled_back_to=micro-lm-lora-sft`, `ledger_valid=True`) in `22.061s`

---

## 6. Full 17-Domain R2 Subsystem Inventory (Authoritative M6 State)

Uses strictly the 9 required taxonomy values: `IMPLEMENTED_AND_VERIFIED`, `IMPLEMENTED_BUT_PARTIALLY_VERIFIED`, `PARTIALLY_IMPLEMENTED`, `PROTOTYPE`, `INTERFACE_ONLY`, `BLOCKED_BY_ENVIRONMENT`, `NOT_IMPLEMENTED`, `DEPRECATED`, `REQUIRES_INVESTIGATION`, plus H1 fail-closed diagnostic overlays `IMPLEMENTED_BUT_UNVERIFIED` (regression suite omitted) and `FAILED_REGRESSION` (required regression suite failed).

| Domain / Subsystem | Inventory ID(s) | Primary Source Files & Evidence | Status (Required Taxonomy) | Gap / Verification Evidence |
|---|---|---|---|---|
| **1. Resource & Execution Control** | `RES-002` | `src/amde/aim_ultra/resource_v2.py`, `scripts/aim_ultra/probe_cgroup_v2.py`, `tests/aim_ultra/test_resource_consolidation.py` | `FAILED_REGRESSION` | Single canonical `ResourceControllerV2` verified on Windows (`SOFTWARE_SELF_CAP_ONLY`) and WSL2 Ubuntu `2 GiB cgroup v2` Track B (`memory.max=2147483648`, `memory.swap.max=0`, `oom_kill=0`, peak `1001.711 MiB`); live Kaggle `2x T4` check deferred to `QUAL-001`. |
| Resource Legacy Facade & V7.1.1 Hardware | `RES-001` | `src/amde/aim_ultra/resources.py`, `src/amde/hardware/profile.py` | `DEPRECATED` | `resources.py` is now a pure re-export + zero-own-state `CentralResourceController` facade over canonical `resource_v2.py` (zero circular dependency); `scrub_environment()` (now in `resource_v2.py`) & V7.1.1 `HardwareProfile` remain active. |
| **2. Discovery Substrate & Portfolio** | `SUB-001` | `src/amde/aim_ultra/ir.py`, `tests/aim_ultra/test_contracts_ir_data.py` | `FAILED_REGRESSION` | Typed AlgIR v2 AST, 23 ops, canonicalizer, `CompiledNumpyAlgIR`, static bounds. |
| E-Graph Equality Saturation | `SUB-002` | `src/amde/aim_ultra/ir.py`, `src/amde/v6/egraph.py`, `tests/aim_ultra/test_native_egraph_bridge.py` | `FAILED_REGRESSION` | Wired into `aim_ultra/ir.py` (`egraph_canonicalize_program`) in M2 with equivalence & bounds verification. |
| Rust / PyO3 / Rayon & C99 Native Bridge | `SUB-003` | `rust/crates/*`, `src/amde/v7/native.py`, `src/amde/aim_ultra/ir.py`, `tests/aim_ultra/test_native_egraph_bridge.py` | `FAILED_REGRESSION` | `_amde_v7_native` (`rust_native`, AVX2+FMA) built & verified (max_abs_err=8.881784197001252e-16); optional C99 `native_c` binary absent and cleanly falls back to `compiled_numpy`. |
| Compositional Program Synthesis | `SUB-004` | `src/amde/aim_ultra/dse_engine.py`, `src/amde/v7/compositional.py` | `FAILED_REGRESSION` | Integrated into `CompositionalDseEngine` and `UnifiedDiscoveryEngine` in M3 (`TypedMotif`, state-dependency checks, motif abstraction). |
| V7.1.1 Tabular AutoML Core | `ALG-001` | `src/amde/{engine,wrapper}.py`, `src/amde/{strategy,search}/` | `FAILED_REGRESSION` | Protected V7.1.1 baseline (`AMDEClassifier`, `AMDERegressor`, `AMDE4Engine`). |
| Multi-Domain Algorithm Portfolio | `ALG-002` | `src/amde/aim_ultra/alg_portfolio.py`, `tests/aim_ultra/test_alg_portfolio.py` | `FAILED_REGRESSION` | Unified 4-domain registry (`optimizer_ir`, `search_policy`, `numerical_solver`, `constraint_solver`) with Holm-Bonferroni & bootstrap CI entry/removal ablation gates and protected baselines. |
| Portfolio Tracks (`SG-NNE`, `CE-OCE`, `WS-CPS`, `TTA`) | `PORT-001`, `PORT-002`, `PORT-003`, `PORT-005` | `src/amde/aim_ultra/portfolio_tracks.py`, `src/amde/aim_ultra/interfaces.py`, `tests/aim_ultra/test_discovery_completion.py` | `FAILED_REGRESSION` | `SgNnePortfolioTrack`, `CeOceArchiveTrack`, `WsCpsTrack` (Wake-Sleep reconciled), and `TestTimeAdaptationTrack` implemented & ablated behind `ResearchTrackContract`. |
| Adaptive Meta-Search Evolution | `PORT-004` | `src/amde/aim_ultra/portfolio_tracks.py`, `src/amde/aim_ultra/discovery_loop.py` | `FAILED_REGRESSION` | `MetaSearchEvolutionTrack` implemented & wired into `UnifiedDiscoveryEngine`. |
| **3. Research Orchestration** | — | `src/amde/aim_ultra/discovery_loop.py`, `src/amde/aim_ultra/workflows.py` | `FAILED_REGRESSION` | Full closed-loop `UnifiedDiscoveryEngine` verified end-to-end across M3–M6; live open-weight LLM/T4 orchestration pending `QUAL-001`. |
| Unified Control Plane / CLI | `UX-001` | `src/amde/aim_ultra/cli.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `FAILED_REGRESSION` | Read-only control-plane CLI (`status`, `ledger`, `failures`, `amf`, `resources`, `kaggle`, `providers`, `run-slice`) with strict JSON & path-safety guards. |
| **4. Candidate Gen / Eval / Verification** | `VER-001` | `src/amde/aim_ultra/verification.py` | `FAILED_REGRESSION` | Independent pure-Python scalar semantics across 23 ops + diff/prop/meta/formal + optional `rust_native` cross-language check. |
| VCFE v1 (Archived Pilot) | `VCFE-001` | `src/amde/aim_ultra/vcfe/`, `docs/research/vcfe_evidence/` | `DEPRECATED` | Archived read-only (`G17 = FAIL`); immutable provenance. |
| VCFE v2 (Frozen G20–G25) | `VCFE-002` | `src/amde/aim_ultra/vcfe_v2/`, `docs/research/vcfe_v2_evidence/` | `DEPRECATED` | `448/448` valid, `4,480/4,480` offline replay, `CONDITIONAL PASS` (loses to `dynamic_rule_probes`); frozen read-only. |
| VCFE v3 (Iter #2–#4) | `VCFE-003` | `src/amde/aim_ultra/vcfe_v3/*_v4.py`, `scripts/aim_ultra/run_vcfe_v3_dev_iter4.py` | `FAILED_REGRESSION` | Iter #4 verified with limitations (`fc_ni=0/36`, `ECA 0.6111-0.6736` vs `0.5000`); non-VM IPC, not `Q-10`. |
| Challenger Environment | `CHAL-001` | `src/amde/aim_ultra/challenger.py`, `tests/aim_ultra/test_discovery_completion.py` | `FAILED_REGRESSION` | `DiverseChallengerEnv` covering non-quadratic fault families (Rosenbrock, noisy stochastic, anisotropic/coupled, L1-Huber) with solvability & split isolation. |
| Discovery Space Evolution | `DSE-001` | `src/amde/aim_ultra/dse_engine.py`, `tests/aim_ultra/test_discovery_completion.py` | `FAILED_REGRESSION` | `CompositionalDseEngine` implementing Type 1/2 motif abstraction & Type 3 operator discovery with strict `validate_dse_change` old-space witness proofs. |
| **5. Learning & Continual Memory** | `MEM-001` | `src/amde/aim_ultra/memory.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `FAILED_REGRESSION` | `ContinualKnowledgeStore` with WAL recovery, atomic SQLite snapshot persistence, quarantine, and holdout/PSI isolation. |
| Discovery World Model & Policy/Value | `WM-001` | `src/amde/aim_ultra/world_model.py`, `tests/aim_ultra/test_discovery_completion.py` | `FAILED_REGRESSION` | `CalibratedDiscoveryWorldModel` & `DiscoveryPolicyValueModel` with uncertainty calibration, OOD distance guard, and regret tracking. |
| **6. Verified Self-Improvement (SECS)** | `SECS-001` | `src/amde/aim_ultra/interfaces.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `FAILED_REGRESSION` | `ControlledSelfEvolutionController` persists decisions & rollback snapshots synchronously to `WalEventLedger` before mutating config, with crash-recovery reload. |
| **7. Agent Orchestration** | `STR-001` | `src/amde/aim_ultra/strategic.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `FAILED_REGRESSION` | `MultiRoleStrategicReasoner` implements all 6 bounded roles (`PLANNER..CRITIC`) with strict token/USD caps & zero authority; live open-weight LLM runtime pending `QUAL-001`. |
| **8. Engineering Workflows** | `OPS-001` | `scripts/quota_ops/`, `.agents/skills/aim-ultra-quota-ops/`, `scripts/aim_ultra/` | `IMPLEMENTED_AND_VERIFIED` | M1 bounded remediation closed and `scripts/quota_ops/` frozen (0 post-M1 diffs verified). |
| **9. Model Foundry & Inference (AMF)** | `AMF-001` | `src/amde/aim_ultra/amf/registry.py` | `FAILED_REGRESSION` | License allowlist, un-fabricated SHA-256 weight/tokenizer provenance, eligibility/acquisition separation. |
| AMF Lifecycle FSM | `AMF-002` | `src/amde/aim_ultra/amf/lifecycle.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `FAILED_REGRESSION` | Supports canonical `WalEventLedger` (plus legacy `AppendOnlyEventLedger`), rollback slots, and provenance guards. |
| AMF Portfolio Router | `AMF-003` | `src/amde/aim_ultra/amf/portfolio.py` | `FAILED_REGRESSION` | Verified on `FIXTURE_SIMULATED`; real open-weight multi-model runtime pending `QUAL-001`. |
| Teacher Model Evaluation Suite | `MM-001` | `src/amde/aim_ultra/amf/benchmark.py`, `tests/aim_ultra/test_corpus_and_model_pipeline.py` | `FAILED_REGRESSION` | Expanded 7-category AMDE suite + heldout split verified with `PyTorchMicroPredictor` (`FIXTURE_SIMULATED`); real open-weight LLM eval pending `QUAL-001`. |
| Multi-Teacher Distill / LoRA / QLoRA | `MM-002` | `src/amde/aim_ultra/amf/training.py`, `tests/aim_ultra/test_corpus_and_model_pipeline.py` | `FAILED_REGRESSION` | `train_lora_sft` + pure-PyTorch LoRA + atomic `safetensors` checkpoint/resume + Phase F gate verified offline (`FIXTURE_SIMULATED`); `peft`/`bitsandbytes` QLoRA on `2x T4` pending `QUAL-001`. |
| Compression & Quantization Pipeline | `MM-003` | `src/amde/aim_ultra/amf/training.py`, `src/amde/aim_ultra/amf/optimization.py` | `FAILED_REGRESSION` | `prune_torch_model_weights` + `quantize_torch_model_weights` (`int8`/`fp16`/`int4`) + `evaluate_interaction_risks` verified on `MicroCausalLM` (`FIXTURE_SIMULATED`); real LLM compression pending `QUAL-001`. |
| **10. Experiment Management** | `EXP-001` | `src/amde/aim_ultra/experiments.py`, `src/amde/research/{hypotheses,statistics}.py` | `FAILED_REGRESSION` | Preregistered plan hashing, `AllOutcomeLedger`, Holm-Bonferroni, cluster bootstrap/sign-flip. |
| **11. Data & Artifact Integrity** | `DATA-001`, `EVD-001..002`, `CAS-001`, `FA-001`, `GOV-001`, `CORE-001` | `contracts.py`, `artifacts.py`, `resource_v2.py`, `data.py`, `evidence.py`, `ledger_wal.py`, `cas_cache.py`, `failure_atlas.py`, `verify_research_manifest.py` | `FAILED_REGRESSION` | Full M0–M6 integrity verified with C1–C4 canonical consolidations (`1,274/1,274` release SHA-256 preserved, dual-domain manifest passing). |
| Corpus Governance & Decontamination | `DATA-002` | `src/amde/aim_ultra/corpus.py`, `tests/aim_ultra/test_corpus_and_model_pipeline.py` | `FAILED_REGRESSION` | `CorpusBuilder` enforces permissive SPDX licenses, 3-stage dedup, 8/13-gram decontamination against heldout AMDE suites, and split isolation. |
| **12. Security & Isolation** | `ISO-001` | `src/amde/aim_ultra/isolation.py`, `resource_v2.py`, `vcfe_v3/ipc_v4.py` | `FAILED_REGRESSION` | Env scrubbing, bounded IPC, Win32 JobObject / POSIX rlimit, HMAC IPC, zero secrets verified by M6 audit. |
| Kaggle Provider Adapter & Pipeline | `KAG-001` | `src/amde/aim_ultra/providers/{base,kaggle}.py`, `scripts/aim_ultra/kaggle_train_pipeline.py` | `BLOCKED_BY_ENVIRONMENT` | Offline mocked suite (`8/8`), bundle packaging, and local smoke pass (`IMPLEMENTED_BUT_PARTIALLY_VERIFIED` offline); live Kaggle auth/CLI absent on host. |
| Extensible Connectors (HF/OpenML/GitHub/MCP) | `EXT-001` | `src/amde/aim_ultra/providers/{base,connectors}.py`, `src/amde/aim_ultra/cli.py`, `tests/aim_ultra/test_external_providers.py` | `FAILED_REGRESSION` | Concrete stdlib-only HF/OpenML/GitHub/MCP adapters, `ExternalProviderRegistry`, and read-only `cli.py providers` offline-tested; live remote API verification pending. |
| **13. Scheduling** | `SCH-001` | `src/amde/aim_ultra/scheduler.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `FAILED_REGRESSION` | `UnifiedJobScheduler` priority + dependency-DAG scheduler wired to `ResourceControllerV2` & optional `KaggleProviderAdapter`. |
| **14. Observability** | — | `resource_v2.py:MemoryReport`, `discovery_loop.py:status_snapshot()`, `cli.py`, `scheduler.py` | `FAILED_REGRESSION` | 6-metric `MemoryReport`, `status_snapshot()`, CLI JSON projections & M6 evidence verified; historical G24 33.94s gap & web dashboard remain deferred. |
| **15. Performance & Scalability** | — | `scripts/aim_ultra/run_full_qualification.py`, `docs/aim-ultra/BENCHMARK_EVIDENCE_M6.json` | `IMPLEMENTED_AND_VERIFIED` | Repeated-trial (`N >= 5`) median/IQR/std/p95/min/max measured for WAL, `SUB-003`, `UnifiedDiscoveryEngine`, and AMF pipeline. |
| **16. Reproducibility** | `QUAL-003` | `artifacts.py:ReplayManifest`, `discovery_loop.py:verify_and_export()`, `verify_research_manifest.py` | `BLOCKED_BY_ENVIRONMENT` | Local offline replay & dual-domain SHA-256 `IMPLEMENTED_AND_VERIFIED`; `Q-10` external independent replication pending external host/operator. |
| **17. End-to-End Integration & Qualification** | `QUAL-001`, `QUAL-002` | `scripts/aim_ultra/run_full_qualification.py`, `docs/aim-ultra/QUALIFICATION_REPORT.md` | `FAILED_REGRESSION` | Track B (`QUAL-002`) 2 GiB cgroup v2 PASS (peak 1001.711 MiB); Track A (`QUAL-001`) `2x T4 sm_75` + `REAL_OPEN_WEIGHT` remains `BLOCKED_BY_ENVIRONMENT`. |
