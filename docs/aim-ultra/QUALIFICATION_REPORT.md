# AIM ULTRA — M6 Full-System Qualification Report

**Generated (UTC):** `2026-12-22T08:50:19Z`  
**Highest Gate Reached:** **`NO_GO`**  
**Host:** `Windows-11-10.0.26300-SP0` (`Python 3.12.10`)  
**CPU / RAM:** `6C/12T`, `32544.5 MiB`  
**Local GPU:** `None` (`compute_cap=None`, `None MiB`, `has_tensor_cores=False` — explicitly NOT a `2x NVIDIA T4 sm_75` substitute)  
**Host Memory Enforcement:** `SOFTWARE_SELF_CAP_ONLY` (Windows host) / Track B WSL2 Ubuntu cgroup v2: `NOT_PROVIDED`  

---

## 1. 5-Stage GO / NO-GO Gate Verdict

| Gate Stage | Status | Basis |
|---|---|---|
| **`NO_GO`** | `TRIGGERED` | `1` Critical/High defects |
| **`CONDITIONAL_GO`** | `NOT_MET` | Local unit, AIM ULTRA, security, manifest, and repeated-trial benchmarks |
| **`SOFTWARE_GO`** | `NOT_MET` | Local software gates + Track B (`QUAL-002` 2 GiB cgroup v2) |
| **`QUALIFICATION_GO`** | `NOT_MET` | Requires `SOFTWARE_GO` + `QUAL-001` (live `2x T4 sm_75` + `REAL_OPEN_WEIGHT`) + `QUAL-003` (`Q-10`) |
| **`RELEASE_GO`** | `NOT_MET` | Requires `QUALIFICATION_GO` + M7 `v7.2.0` release convergence |

### Critical / High Defects (`NO_GO` Triggers)

- Regression suite was not executed (--run-tests required for SOFTWARE_GO)

### Environment Blockers & Exact Missing Steps

- **QUAL-002 (`BLOCKED_BY_ENVIRONMENT`):** Track B 2 GiB cgroup v2 post-M6 full-system run
  - Reason: No --track-b-evidence JSON path provided.
- **QUAL-001 (`BLOCKED_BY_ENVIRONMENT`):** Track A live Kaggle 2x NVIDIA T4 (sm_75) + REAL_OPEN_WEIGHT model
  - Missing: `KAGGLE_API_TOKEN or ~/.kaggle/kaggle.json`, `kaggle CLI (`pip install kaggle`)`, `REAL_OPEN_WEIGHT cached/downloaded Apache-2.0/MIT model weights & dual-T4 sm_75 training/eval evidence`
- **QUAL-003 (`BLOCKED_BY_ENVIRONMENT`):** Q-10 external independent replication
  - Reason: Requires independent execution outside primary authoring host, OS user, and model-subagent environment.

**Exact Steps Required to Clear `NO_GO` and Reach `SOFTWARE_GO` / `QUALIFICATION_GO` / `RELEASE_GO`:**
1. Resolve all Critical/High defects listed under `NO_GO` Triggers and re-run `scripts/aim_ultra/run_full_qualification.py --run-tests`.
2. Run Track B inside WSL2 Ubuntu: wsl -d Ubuntu -- systemd-run --user --scope -p MemoryMax=2147483648 -p MemorySwapMax=0 python3 scripts/aim_ultra/run_full_qualification.py --track-b-worker --out <track_b.json>
3. Configure `KAGGLE_API_TOKEN` or `~/.kaggle/kaggle.json` + `pip install kaggle`, run `scripts/aim_ultra/kaggle_train_pipeline.py preflight`, execute Track A on live `2x T4 sm_75` (`allow_bf16=False`), and verify downloaded `safetensors` + SHA-256 digests.
4. Execute `Q-10` independent replication on an external host/operator and record signed replication evidence.

---

## 2. Repeated-Trial Performance Benchmarks (`N >= 5`)

| Benchmark | Backend ID | N | Median | IQR | Std | p95 | Min | Max | Key Verification / Quality Metric |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `wal_event_ledger` (250 events + streaming verify) | `sqlite_wal_synchronous_full_begin_immediate` | 5 | 538.872 ms | 4.264 ms | 12.617 ms | 545.788 ms | 514.190 ms | 546.769 ms | chains_valid=`True`, sync=`2`, median throughput=`477.2 ev/s` |
| `sub003_native_bridge` (`rust_native`, dim=256, steps=32) | `aim_ultra.compiled_numpy.v2` | 5 | 7.9767 ms | 0.1655 ms | 0.3241 ms | 8.5472 ms | 7.8926 ms | 8.6671 ms | parity=`True` (err=`0.00e+00`), speedup vs NumPy=`0.99x`, vs scalar=`8.09x` |
| `sub003_native_bridge` (`compiled_numpy`) | `aim_ultra.compiled_numpy.v2` | 5 | 7.9059 ms | 0.4096 ms | 0.2509 ms | 8.2945 ms | 7.7550 ms | 8.3144 ms | err vs scalar=`0.00e+00` |
| `sub003_native_bridge` (`independent_scalar_step`) | `independent_scalar_step_pure_python` | 5 | 64.5034 ms | 3.3002 ms | 4.0317 ms | 68.6656 ms | 58.6342 ms | 69.5043 ms | pure-Python scalar reference |
| `unified_discovery_engine` (max_evals=4) | `unified_discovery_engine_closed_loop` | 5 | 4928.51 ms | 225.35 ms | 191.13 ms | 5154.64 ms | 4716.13 ms | 5195.29 ms | all_verified=`True`, strategic=`offline_heuristic`, arms=`9` |
| `amf_model_pipeline` (`FIXTURE_SIMULATED`, 8 tasks, 4 SFT steps) | `pytorch_cpu_micro_causal_lm` | 5 | 415.21 ms | 38.59 ms | 22.21 ms | 442.16 ms | 394.25 ms | 443.63 ms | base_acc=`0.3750`, post_acc=`0.3750`, retention=`1.0000`, quant_mse=`5.280e-08` |

*AMF Labeling Note:* `amf_model_pipeline` is strictly labeled `provenance_kind=FIXTURE_SIMULATED` (`is_fixture_simulated=True`, `real_open_weight_qualified=False`). Post-transform per-task eval latency median=`19.526 ms`, p95=`32.437 ms`.

---

## 3. Security, License, Secret & Integrity Audit

- **Overall Audit Status:** `PASS`
- **Secret/Key Scan:** `PASS` (`122` files scanned across `src/amde/aim_ultra`, `scripts/aim_ultra`, `docs/aim-ultra`, `tests/aim_ultra`; `0` findings)
- **License & Provenance Audit:** `PASS` (all `BASE_MODEL_CANDIDATES` permissive SPDX=`True`, zero fabricated SHA-256=`True`, `CorpusBuilder` rejects non-permissive=`True`)
- **Protected Release Manifest (`SHA256SUMS.txt`):** `BYTE_IDENTICAL` (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`)
- **Dual-Domain Research Manifest (`verify_research_manifest.py`):** `passed=True` (`release=1274`, `research=4888`, `tracked=6164`, `overlap=0`, `missing=0`, `extra=0`)
- **Frozen Quota Ops (`scripts/quota_ops/` since `45374f6`):** `FROZEN_CLEAN`
- **Preserved Worktree (`aim_ultra_architecture_plan`):** `untouched=True` (HEAD=`None`)

---

## 4. Full Regression Results

- Regression suite was not executed in this invocation (`--run-tests` omitted).

---

## 5. Track B (`QUAL-002` — 2 GiB Linux cgroup v2) Evidence

- **Status:** `NOT_PROVIDED` (No --track-b-evidence JSON path provided.)

---

## 6. Full 17-Domain R2 Subsystem Inventory (Authoritative M6 State)

Uses strictly the 9 required taxonomy values: `IMPLEMENTED_AND_VERIFIED`, `IMPLEMENTED_BUT_PARTIALLY_VERIFIED`, `PARTIALLY_IMPLEMENTED`, `PROTOTYPE`, `INTERFACE_ONLY`, `BLOCKED_BY_ENVIRONMENT`, `NOT_IMPLEMENTED`, `DEPRECATED`, `REQUIRES_INVESTIGATION`.

| Domain / Subsystem | Inventory ID(s) | Primary Source Files & Evidence | Status (Required Taxonomy) | Gap / Verification Evidence |
|---|---|---|---|---|
| **1. Resource & Execution Control** | `RES-002` | `src/amde/aim_ultra/resource_v2.py`, `scripts/aim_ultra/probe_cgroup_v2.py`, `tests/aim_ultra/test_resource_consolidation.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Single canonical `ResourceControllerV2` verified on Windows (`SOFTWARE_SELF_CAP_ONLY`); Track B (`QUAL-002` WSL2 Ubuntu `2 GiB cgroup v2`) status=`NOT_PROVIDED`; live Kaggle `2x T4` check deferred to `QUAL-001`. |
| Resource Legacy Facade & V7.1.1 Hardware | `RES-001` | `src/amde/aim_ultra/resources.py`, `src/amde/hardware/profile.py` | `DEPRECATED` | `resources.py` is now a pure re-export + zero-own-state `CentralResourceController` facade over canonical `resource_v2.py` (zero circular dependency); `scrub_environment()` (now in `resource_v2.py`) & V7.1.1 `HardwareProfile` remain active. |
| **2. Discovery Substrate & Portfolio** | `SUB-001` | `src/amde/aim_ultra/ir.py`, `tests/aim_ultra/test_contracts_ir_data.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Typed AlgIR v2 AST, 23 ops, canonicalizer, `CompiledNumpyAlgIR`, static bounds. |
| E-Graph Equality Saturation | `SUB-002` | `src/amde/aim_ultra/ir.py`, `src/amde/v6/egraph.py`, `tests/aim_ultra/test_native_egraph_bridge.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Wired into `aim_ultra/ir.py` (`egraph_canonicalize_program`) in M2 with equivalence & bounds verification. |
| Rust / PyO3 / Rayon & C99 Native Bridge | `SUB-003` | `rust/crates/*`, `src/amde/v7/native.py`, `src/amde/aim_ultra/ir.py`, `tests/aim_ultra/test_native_egraph_bridge.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `_amde_v7_native` (`rust_native`, AVX2+FMA) unavailable (fell back to compiled_numpy) (max_abs_err=0.0); optional C99 `native_c` binary absent and cleanly falls back to `compiled_numpy`. |
| Compositional Program Synthesis | `SUB-004` | `src/amde/aim_ultra/dse_engine.py`, `src/amde/v7/compositional.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Integrated into `CompositionalDseEngine` and `UnifiedDiscoveryEngine` in M3 (`TypedMotif`, state-dependency checks, motif abstraction). |
| V7.1.1 Tabular AutoML Core | `ALG-001` | `src/amde/{engine,wrapper}.py`, `src/amde/{strategy,search}/` | `IMPLEMENTED_BUT_UNVERIFIED` | Protected V7.1.1 baseline (`AMDEClassifier`, `AMDERegressor`, `AMDE4Engine`). |
| Multi-Domain Algorithm Portfolio | `ALG-002` | `src/amde/aim_ultra/alg_portfolio.py`, `tests/aim_ultra/test_alg_portfolio.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Unified 4-domain registry (`optimizer_ir`, `search_policy`, `numerical_solver`, `constraint_solver`) with Holm-Bonferroni & bootstrap CI entry/removal ablation gates and protected baselines. |
| Portfolio Tracks (`SG-NNE`, `CE-OCE`, `WS-CPS`, `TTA`) | `PORT-001`, `PORT-002`, `PORT-003`, `PORT-005` | `src/amde/aim_ultra/portfolio_tracks.py`, `src/amde/aim_ultra/interfaces.py`, `tests/aim_ultra/test_discovery_completion.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `SgNnePortfolioTrack`, `CeOceArchiveTrack`, `WsCpsTrack` (Wake-Sleep reconciled), and `TestTimeAdaptationTrack` implemented & ablated behind `ResearchTrackContract`. |
| Adaptive Meta-Search Evolution | `PORT-004` | `src/amde/aim_ultra/portfolio_tracks.py`, `src/amde/aim_ultra/discovery_loop.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `MetaSearchEvolutionTrack` implemented & wired into `UnifiedDiscoveryEngine`. |
| **3. Research Orchestration** | — | `src/amde/aim_ultra/discovery_loop.py`, `src/amde/aim_ultra/workflows.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Full closed-loop `UnifiedDiscoveryEngine` verified end-to-end across M3–M6; live open-weight LLM/T4 orchestration pending `QUAL-001`. |
| Unified Control Plane / CLI | `UX-001` | `src/amde/aim_ultra/cli.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Read-only control-plane CLI (`status`, `ledger`, `failures`, `amf`, `resources`, `kaggle`, `run-slice`) with strict JSON & path-safety guards. |
| **4. Candidate Gen / Eval / Verification** | `VER-001` | `src/amde/aim_ultra/verification.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Independent pure-Python scalar semantics across 23 ops + diff/prop/meta/formal + optional `rust_native` cross-language check. |
| VCFE v1 (Archived Pilot) | `VCFE-001` | `src/amde/aim_ultra/vcfe/`, `docs/research/vcfe_evidence/` | `DEPRECATED` | Archived read-only (`G17 = FAIL`); immutable provenance. |
| VCFE v2 (Frozen G20–G25) | `VCFE-002` | `src/amde/aim_ultra/vcfe_v2/`, `docs/research/vcfe_v2_evidence/` | `DEPRECATED` | `448/448` valid, `4,480/4,480` offline replay, `CONDITIONAL PASS` (loses to `dynamic_rule_probes`); frozen read-only. |
| VCFE v3 (Iter #2–#4) | `VCFE-003` | `src/amde/aim_ultra/vcfe_v3/*_v4.py`, `scripts/aim_ultra/run_vcfe_v3_dev_iter4.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Iter #4 verified with limitations (`fc_ni=0/36`, `ECA 0.6111-0.6736` vs `0.5000`); non-VM IPC, not `Q-10`. |
| Challenger Environment | `CHAL-001` | `src/amde/aim_ultra/challenger.py`, `tests/aim_ultra/test_discovery_completion.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `DiverseChallengerEnv` covering non-quadratic fault families (Rosenbrock, noisy stochastic, anisotropic/coupled, L1-Huber) with solvability & split isolation. |
| Discovery Space Evolution | `DSE-001` | `src/amde/aim_ultra/dse_engine.py`, `tests/aim_ultra/test_discovery_completion.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `CompositionalDseEngine` implementing Type 1/2 motif abstraction & Type 3 operator discovery with strict `validate_dse_change` old-space witness proofs. |
| **5. Learning & Continual Memory** | `MEM-001` | `src/amde/aim_ultra/memory.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `ContinualKnowledgeStore` with WAL recovery, atomic SQLite snapshot persistence, quarantine, and holdout/PSI isolation. |
| Discovery World Model & Policy/Value | `WM-001` | `src/amde/aim_ultra/world_model.py`, `tests/aim_ultra/test_discovery_completion.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `CalibratedDiscoveryWorldModel` & `DiscoveryPolicyValueModel` with uncertainty calibration, OOD distance guard, and regret tracking. |
| **6. Verified Self-Improvement (SECS)** | `SECS-001` | `src/amde/aim_ultra/interfaces.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `ControlledSelfEvolutionController` persists decisions & rollback snapshots synchronously to `WalEventLedger` before mutating config, with crash-recovery reload. |
| **7. Agent Orchestration** | `STR-001` | `src/amde/aim_ultra/strategic.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `MultiRoleStrategicReasoner` implements all 6 bounded roles (`PLANNER..CRITIC`) with strict token/USD caps & zero authority; live open-weight LLM runtime pending `QUAL-001`. |
| **8. Engineering Workflows** | `OPS-001` | `scripts/quota_ops/`, `.agents/skills/aim-ultra-quota-ops/`, `scripts/aim_ultra/` | `IMPLEMENTED_BUT_UNVERIFIED` | M1 bounded remediation closed and `scripts/quota_ops/` frozen (0 post-M1 diffs verified). |
| **9. Model Foundry & Inference (AMF)** | `AMF-001` | `src/amde/aim_ultra/amf/registry.py` | `IMPLEMENTED_BUT_UNVERIFIED` | License allowlist, un-fabricated SHA-256 weight/tokenizer provenance, eligibility/acquisition separation. |
| AMF Lifecycle FSM | `AMF-002` | `src/amde/aim_ultra/amf/lifecycle.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Supports canonical `WalEventLedger` (plus legacy `AppendOnlyEventLedger`), rollback slots, and provenance guards. |
| AMF Portfolio Router | `AMF-003` | `src/amde/aim_ultra/amf/portfolio.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Verified on `FIXTURE_SIMULATED`; real open-weight multi-model runtime pending `QUAL-001`. |
| Teacher Model Evaluation Suite | `MM-001` | `src/amde/aim_ultra/amf/benchmark.py`, `tests/aim_ultra/test_corpus_and_model_pipeline.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Expanded 7-category AMDE suite + heldout split verified with `PyTorchMicroPredictor` (`FIXTURE_SIMULATED`); real open-weight LLM eval pending `QUAL-001`. |
| Multi-Teacher Distill / LoRA / QLoRA | `MM-002` | `src/amde/aim_ultra/amf/training.py`, `tests/aim_ultra/test_corpus_and_model_pipeline.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `train_lora_sft` + pure-PyTorch LoRA + atomic `safetensors` checkpoint/resume + Phase F gate verified offline (`FIXTURE_SIMULATED`); `peft`/`bitsandbytes` QLoRA on `2x T4` pending `QUAL-001`. |
| Compression & Quantization Pipeline | `MM-003` | `src/amde/aim_ultra/amf/training.py`, `src/amde/aim_ultra/amf/optimization.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `prune_torch_model_weights` + `quantize_torch_model_weights` (`int8`/`fp16`/`int4`) + `evaluate_interaction_risks` verified on `MicroCausalLM` (`FIXTURE_SIMULATED`); real LLM compression pending `QUAL-001`. |
| **10. Experiment Management** | `EXP-001` | `src/amde/aim_ultra/experiments.py`, `src/amde/research/{hypotheses,statistics}.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Preregistered plan hashing, `AllOutcomeLedger`, Holm-Bonferroni, cluster bootstrap/sign-flip. |
| **11. Data & Artifact Integrity** | `DATA-001`, `EVD-001..002`, `CAS-001`, `FA-001`, `GOV-001`, `CORE-001` | `contracts.py`, `data.py`, `evidence.py`, `ledger_wal.py`, `cas_cache.py`, `failure_atlas.py`, `verify_research_manifest.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Full M0–M6 integrity verified (`1,274/1,274` release SHA-256 preserved, dual-domain manifest passing). |
| Corpus Governance & Decontamination | `DATA-002` | `src/amde/aim_ultra/corpus.py`, `tests/aim_ultra/test_corpus_and_model_pipeline.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `CorpusBuilder` enforces permissive SPDX licenses, 3-stage dedup, 8/13-gram decontamination against heldout AMDE suites, and split isolation. |
| **12. Security & Isolation** | `ISO-001` | `src/amde/aim_ultra/isolation.py`, `resource_v2.py`, `vcfe_v3/ipc_v4.py` | `IMPLEMENTED_BUT_UNVERIFIED` | Env scrubbing, bounded IPC, Win32 JobObject / POSIX rlimit, HMAC IPC, zero secrets verified by M6 audit. |
| Kaggle Provider Adapter & Pipeline | `KAG-001` | `src/amde/aim_ultra/providers/{base,kaggle}.py`, `scripts/aim_ultra/kaggle_train_pipeline.py` | `BLOCKED_BY_ENVIRONMENT` | Offline mocked suite (`8/8`), bundle packaging, and local smoke pass (`IMPLEMENTED_BUT_PARTIALLY_VERIFIED` offline); live Kaggle auth/CLI absent on host. |
| Extensible Connectors (HF/OpenML/GitHub/MCP) | `EXT-001` | `src/amde/aim_ultra/providers/base.py` | `INTERFACE_ONLY` | `ExternalProviderAdapter` contract only; concrete HF/OpenML/GitHub adapters not required for M6. |
| **13. Scheduling** | `SCH-001` | `src/amde/aim_ultra/scheduler.py`, `tests/aim_ultra/test_secs_wal_strategic_cli.py` | `IMPLEMENTED_BUT_UNVERIFIED` | `UnifiedJobScheduler` priority + dependency-DAG scheduler wired to `ResourceControllerV2` & optional `KaggleProviderAdapter`. |
| **14. Observability** | — | `resource_v2.py:MemoryReport`, `discovery_loop.py:status_snapshot()`, `cli.py`, `scheduler.py` | `IMPLEMENTED_BUT_UNVERIFIED` | 6-metric `MemoryReport`, `status_snapshot()`, CLI JSON projections & M6 evidence verified; historical G24 33.94s gap & web dashboard remain deferred. |
| **15. Performance & Scalability** | — | `scripts/aim_ultra/run_full_qualification.py`, `docs/aim-ultra/BENCHMARK_EVIDENCE_M6.json` | `IMPLEMENTED_BUT_UNVERIFIED` | Repeated-trial (`N >= 5`) median/IQR/std/p95/min/max measured for WAL, `SUB-003`, `UnifiedDiscoveryEngine`, and AMF pipeline. |
| **16. Reproducibility** | `QUAL-003` | `evidence.py:ReplayManifest`, `discovery_loop.py:verify_and_export()`, `verify_research_manifest.py` | `BLOCKED_BY_ENVIRONMENT` | Local offline replay & dual-domain SHA-256 `IMPLEMENTED_AND_VERIFIED`; `Q-10` external independent replication pending external host/operator. |
| **17. End-to-End Integration & Qualification** | `QUAL-001`, `QUAL-002` | `scripts/aim_ultra/run_full_qualification.py`, `docs/aim-ultra/QUALIFICATION_REPORT.md` | `IMPLEMENTED_BUT_UNVERIFIED` | Track B (`QUAL-002`) 2 GiB cgroup v2 PENDING; Track A (`QUAL-001`) `2x T4 sm_75` + `REAL_OPEN_WEIGHT` remains `BLOCKED_BY_ENVIRONMENT`. |
