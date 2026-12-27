# AMDE V8 — Traceable Adversarial Findings Matrix (Reviewers A–R)

Reconciles verified findings across independent read-only adversarial audits (Reviewers A–E, Campaigns F–P, Round 4 Reviewer Q, and Round 6 Reviewer R) on PR #59 (`feat/v8-aim-unified-integration-and-ceiling`). Deduplicated overlaps are cross-referenced explicitly without dropping any distinct defect.

---

## Summary Status

- **CRITICAL:** **9/9 fixed** (`C#1` + Round 1 Campaign `F-01`, `G-01..G-06`, `H-01`).
- **HIGH:** **20/20** (Reviewers A–E) + Campaign Round 1–4 verified HIGH findings (`F-02..F-07`, `G-07..G-08`, `G-11..G-15`, `H-02..H-08`, `H-10..H-12`, `H-16..H-17`, `R4-01..R4-03`, `F#SOAK-1`) fixed and regression-tested (`G-09` partial: unrounded gating & `matched_budget_units` fixed; `n>=12`/API label deferred; `G-10` deferred). `A#3` verified **`PASS`** by independent read-only **Reviewer E** (`3d33996f`).
- **MEDIUM / LOW:** High-ROI security, numerical, durability, portability, and receipt findings fixed (`R4-04..R4-10`, `cli.py` `REJECTED` receipt gate, `E#5..E#11`, `R1..R4`, `F#UX-1..3`). Deferred backlog is enumerated explicitly below; no zero-defect claim is made.
- **Closure Envelope Statement:** `NO_KNOWN_UNMITIGATED_VERIFIED_CRITICAL_OR_HIGH_DEFECTS_WITHIN_DECLARED_TEST_ENVELOPE` (applies only after final local suites and 37/37 cross-platform CI pass on the pushed SHA; excludes explicitly deferred `G-09` (`n>=12` floor)/`G-10` and open upstream optional-provider CVEs).

---

## Reviewer A — Architecture & Integration (`e0d77ccd`)

| ID | Severity | File & Symbol | Root Cause | Impact | Status | Regression Test | Remaining Limitation |
|---|---|---|---|---|---|---|---|
| `A#1` | HIGH | `src/amde_v8/aim_integration.py:_restore_from_ledger` | Unescaped SQLite `LIKE`, ASCII case-insensitive, missing `event_type` filter | Cross-run contamination & skipped candidates on `%`/`_`/mixed case `run_id` | **FIXED** (`da6d0d9`, `substr()` + `event_type` filter) | `test_v8_adversarial_wave1_regressions.py` | None |
| `A#2` | HIGH | `src/amde_v8/verifier.py:ReplayIndependentVerifier.verify` | Trusted caller `contract["payload"]` without comparing to CAS bytes | Split-view digest-binding bypass | **FIXED** (`da6d0d9`, always decodes CAS & rejects mismatch) | `test_v8_adversarial_wave1_regressions.py` | None |
| `A#3` | HIGH | `replay_contract.py`, `verifier.py`, `pipeline.py`, `discovery_engine.py`, `aim_integration.py`, `challenger.py`, `isolation.py`, `verification.py`, `discovery_loop.py` | 4 parallel orchestrators; `KnowledgeAtlas` hardcoded `VERIFIED`; `UnifiedDiscoveryEngine` dummy quadratic for `is_diverse` | Misleading `VERIFIED` state & unverified diverse-task replay | **FIXED** (Wave 6: canonical `TaskReplaySpec` + `VerificationReceipt` + `TruthfulVerificationStatus`, real `eval_landscape` isolated replay for all 7 kinds, unknown custom closures → `EVALUATED_UNVERIFIED`, strict receipt checks across all 4 orchestrators; **Reviewer E `PASS`**) | `test_v8_a3_independent_replay_matrix.py` (20+ cases + `E#1..E#11` + `R1..R4`) | `cross_check_v6`/`cross_check_native` retain quadratic operator parity probe; `budget_exhausted=True` branch inspected-only |
| `A#4` | HIGH | `src/amde_v8/aim_integration.py:project_aim_wal_to_v8` | Single watermark overwritten across `event_type_filter` & non-contiguous `from_seq` | Permanent silent event drop on resumed projection | **FIXED** (`da6d0d9`, filter stored & mismatch/jump rejected) | `test_v8_adversarial_wave1_regressions.py` | Separate snapshot between `verify_chain_streaming` and `iter_events` noted |
| `A#5` | MEDIUM | `src/amde_v8/aim_integration.py:ClosedLoopDomainDiscoveryController.run` | Resume skipped failed events, lost `params`/`reconsidered`/`failure_state` | Divergent resumed runs | **FIXED** (`da6d0d9`) | `test_v8_adversarial_wave1_regressions.py` | None |
| `A#6` | MEDIUM | `aim_integration.py`, `failure_frontier.py` | Dead `"repeat_risk"` key, `NOT_YET_TESTED` blocking, domain-blind matching, `"__probe_any__"` sentinel, premature all-skipped exit | Broken anti-cycling & false reconsideration | **FIXED** (`da6d0d9`, `cycle_risk_detected`, optional `domain`, atomic `save()`) | `test_v8_adversarial_wave1_regressions.py` | None |
| `A#7` | MEDIUM | `src/amde_v8/aim_integration.py` | Advisory→verified entity reuse left `PROPOSED`; `res.score is None` coerced to `0.0` | Stale advisory authority & fake `0.0` metric | **FIXED** (`da6d0d9`) | `test_v8_adversarial_wave1_regressions.py` | Caller `source_verifier` token enforcement remains optional |
| `A#8` | MEDIUM | `src/amde_v8/aim_integration.py:UnifiedScopedExecutor.execute` | `require_hard_limit=False` default | Silent downgrade to uncontained execution | **FIXED** (`da6d0d9`, default `require_hard_limit=True`) | `test_v8_adversarial_wave1_regressions.py` | AIM RAM headroom check reserved at process/thread level only |
| `A#9` | MEDIUM | `src/amde_v75/ledger.py:WalEventLedger.append` | Anchor write unlocked outside `COMMIT` (overlaps `B#H5`) | Anchor sidecar regression race on Ubuntu 3.10 + Windows 3.12 | **FIXED** (`da6d0d9` + Wave 4 `O_NOFOLLOW`/bounded `flock`/symlinked sidecars/`ValidationError`) | `test_v75_ledger_concurrency_matrix.py` | Formal race-freedom proof not claimed; empirically stress-tested |
| `A#10` | MEDIUM | `src/amde_v8/pipeline.py:DiscoveryPipeline._eval_cache` | Key omitted `task`, `cv_folds`, `family`, `params` | Stale cached CV scores | **FIXED** (`da6d0d9`) | `test_v8_adversarial_wave1_regressions.py` | None |
| `A#11` | LOW | `aim_integration.py:sync_failure_atlas_to_frontier` | N+1 non-atomic saves; `PENDING_LEDGER`/empty `failure_id` | Slow writes, possible `"fa:"` collision | **PARTIAL** (`da6d0d9`: atomic `save()`, `persist=False` batching) | `test_v8_aim_integration.py` | Empty `failure_id` / `PENDING_LEDGER` filter backlog |
| `A#12` | LOW | `src/amde_v8/domain_packs.py:validate_manifest` | `bool` `max_threads=True`, non-iterable `operators` | Accepts invalid manifests | **FIXED** (`da6d0d9`) | `test_v8_adversarial_wave1_regressions.py` | See `D#18` for entrypoint import check |
| `A#13` | LOW | `src/amde_v8/discovery_engine.py:discover_tabular` | Low-fidelity screening split ungrouped | Duplicate rows leaked across screen train/val | **FIXED** (Wave 4, canonical row-hash group split + `assert_zero_duplicate_leakage`) | `test_v8_adaptive_discovery_engine.py` | None |
| `A#14` | LOW | `src/amde_v8/world_model.py` | `WM_CONTRADICTION` bypassed terminal states; `bool` accepted in `predict_outcome` | Invalid state transition / `bool->1.0` | **FIXED** (Wave 4; overlaps `D#M8`) | `test_v8_ac_closure_regressions.py`, `test_v8_reviewer_d_closure.py` | See `D#M8` for `__init__` verify & deepcopy |

---

## Reviewer B — Reliability, Security & Failure Handling (`a7be33f8`)

| ID | Severity | File & Symbol | Root Cause | Impact | Status | Regression Test | Remaining Limitation |
|---|---|---|---|---|---|---|---|
| `B#H1` | HIGH | `src/amde_v75/resources.py:run_scoped_subprocess` | Mutable `receipt_path` writable by child | Forged receipts, parent OOM, double unscoped execution | **FIXED** (`da6d0d9`, write-once `os.pipe()` closed before `os.execvp`, `<=16 KiB`, `exec_attempted`) | `test_v8_adversarial_wave1_regressions.py`, Benchmark v3 W5 | Verified live on Linux delegated systemd cgroup v2; Win32 Job Objects pending |
| `B#H2` | HIGH | `src/amde_v75/resources.py:run_scoped_subprocess` | Missing `quota*100 <= req_cpu_pct*period` | Over-quota CPU marked `scope_verified=True` | **FIXED** (`da6d0d9`) | `test_v8_adversarial_wave1_regressions.py` | None |
| `B#H3` | HIGH | `src/amde_v75/resources.py` | Missing `_stop_systemd_unit`, fallback `BaseException`/`OSError`, setup timeout fail-open | Leaked `setsid()` grandchildren / fallback child | **FIXED** (`da6d0d9`) | `test_v8_adversarial_wave1_regressions.py`, `test_v75_foundation.py` | None |
| `B#H4` | HIGH | `src/amde_v75/resources.py` | `memory.swap.max` empty/unreadable defaulted `True` | Uncapped swap reported verified | **FIXED** (`da6d0d9`, fail-closed except `ENOENT`) | `test_v8_adversarial_wave1_regressions.py` | `_probe_cgroup_v2` swap inspection matches when `swap.max` present |
| `B#H5` | HIGH | `src/amde_v75/ledger.py:WalEventLedger` | Unlocked anchor write, no `BEGIN` snapshot, unguarded anchor types, missing `ValidationError` catch | Torn reads, anchor race, crash on corrupt anchor | **FIXED** (`da6d0d9` + Wave 4 `O_NOFOLLOW`, bounded `flock`, `-wal`/`-shm` checks, payload JSON check, `ValidationError` catch) | `test_v75_ledger_concurrency_matrix.py` | Deleted anchor w/ `expected_seq>0` preserved for backward compat if anchor not yet created |
| `B#H6` | HIGH | `src/amde/aim_ultra/cas_cache.py` | `put_json` uncapped vs 4 MiB read; `unlink()` outside lock; TOCTOU read | >4 MiB self-destruct; concurrent unlink of live blob | **FIXED** (`da6d0d9` + Wave 4 `_cas_cross_process_lock`, `O_NOFOLLOW`, `-wal`/`-shm`, `uuid4` quarantine, `is_dir`, `in_transaction`) | `test_v8_ac_closure_regressions.py` | None |
| `B#H7` | HIGH | `ledger_wal.py`, `failure_atlas.py` | Double traversal of shallow-copied mutable dicts | Concurrent mutation produces self-tampered digest | **FIXED** (`da6d0d9`) | `tests/aim_ultra/` | None |
| `B#M1` | MEDIUM | `contracts.py`, `amde_v75/core.py` | `1e309` float overflow, dup keys, `EvilStr`, key collision `{1:"a","1":"b"}`, recursion/cycle, `Enum` non-recursion | Non-RFC-8259 JSON, forbidden-key bypass, `RecursionError` | **FIXED** (`da6d0d9` + Wave 4 `max_depth=64`, collision check, `Enum` recursion) | `test_v8_ac_closure_regressions.py` | None |
| `B#M2` | MEDIUM | `src/amde/aim_ultra/ledger_wal.py` | Missing anchor symlink & strict type checks | Traversal / crash on malformed anchor | **FIXED** (`da6d0d9` + Wave 4 `-wal`/`-shm` symlink checks) | `tests/aim_ultra/` | None |
| `B#M3` | MEDIUM | `ledger.py`, `ledger_wal.py`, `failure_atlas.py`, `cas_cache.py` | Unconditional `ROLLBACK` | Masks original SQLite error | **FIXED** (`da6d0d9` + Wave 4 `_init_schema`, `cas_cache`) | `test_v75_ledger_concurrency_matrix.py` | None |
| `B#M4` | MEDIUM | `src/amde_v75/ledger.py` | `actor` omitted from idempotency check; pipe-delimited preimage | Conflicting actor accepted; `|` ambiguity | **PARTIAL** (`da6d0d9`: `actor` idempotency check fixed & tested) | `test_v75_ledger_concurrency_matrix.py` | Pipe-delimited hash preimage kept for backward compatibility with existing ledgers |
| `B#M5` | MEDIUM | `src/amde/aim_ultra/resource_v2.py` | `allow_gpu=False` bypass, hybrid `/proc/self/cgroup`, `is_relative_to` | GPU lease granted when disabled; hybrid cgroup miss | **FIXED** (`291f946` + Wave 4 GPU guard, `is_relative_to`, strip `LD_PRELOAD`/`PYTHONSTARTUP`/`PYTHONINSPECT`) | `test_v8_ac_closure_regressions.py` | `PYTHONNOUSERSITE` preserves caller setting (user site-packages host `numpy` in WSL2 env) |
| `B#M6` | MEDIUM | `src/amde_v75/resources.py` | Unbounded `stdout`/`stderr`, `NaN` timeout, missing `--`, `unit_name` | Parent OOM, option injection | **FIXED** (`da6d0d9` + `291f946`: `4 MiB` capped binary readers w/ mock `communicate()` compat) | `test_v8_wave3_reliability_and_leakage.py` | None |
| `B#M7` | MEDIUM | `src/amde_v8/modalities/*.py` | Silent `NaN` masking in `l2_normalize`, WAV OOM, unvalidated 4D checkpoint, ragged/zero/negative/NaN crashes | Corrupt outputs / unhandled crashes | **FIXED** (`291f946` + Wave 4 across `__init__`, `audio`, `image_2d`, `video`, `graph`, `spatial_3d`, `spatiotemporal_4d`, `timeseries`, `cross_modal`) | `test_v8_wave3_reliability_and_leakage.py`, `test_v8_ac_closure_regressions.py` | `text.py` & `optional_providers.py` minor caps backlog |
| `B#L1..L4` | LOW | `ledger.py`, `resources.py`, `cas_cache.py`, `resource_v2.py` | Parent dir `fsync`, `is_relative_to`, `-wal`/`-shm` symlinks, quarantine UUID | Minor durability / hygiene | **FIXED** (Wave 4; `L5` single-owner `close()` documented) | `test_v75_ledger_concurrency_matrix.py`, `test_v8_ac_closure_regressions.py` | `L4` `nvidia-smi` `nan` check & `L5` `FailureRecord` optional field lengths backlog |

---

## Reviewer C — Algorithms, Statistics & Performance (`b178e317`)

| ID | Severity | File & Symbol | Root Cause | Impact | Status | Regression Test | Remaining Limitation |
|---|---|---|---|---|---|---|---|
| `C#1` | CRITICAL | `src/amde_v8/calibration.py:ks_two_sample_stat` | `<=` advanced only `s1` on ties | `[1,1,1,1]` vs `[1,1,1,1]` returned `1.0` (false `SEVERE` shift) | **FIXED** (`da6d0d9`, parity `1e-12` vs `scipy.stats.ks_2samp`) | `test_v8_adversarial_wave1_regressions.py` | None |
| `C#2` | HIGH | `scripts/run_aim_six_workload_benchmark_v2.py` | W1 `eval_budget_aim=4` vs `random2=2` | Unfair budget label | **FIXED** (`291f946` Benchmark v3: 6 cands, `eval_budget_aim == random4 == 4`, 5 draws/seed) | `evidence/aim_six_workload_benchmark_v3_reval.json` (clean SHA) | 6 datasets × 3 seeds (< `n>=12` Holm power floor; exploratory) |
| `C#3` | HIGH | `time_series_pack.py`, Benchmark W3 | `forecast_*(tr, H)` compared against `y[s+gap:s+gap+H]` | Off-by-`gap` shift (`rmse=5.0` on linear ramp w/ `gap=5`) | **FIXED** (`da6d0d9` + Benchmark v3 `gap=1`) | `test_v8_adversarial_wave1_regressions.py` | None |
| `C#4` | HIGH | `ranking.py`, `survival.py` | Clip-boundary gradient mismatch in 3 L-BFGS-B solvers | Line-search corruption at extreme `z`/`eta`/`u` | **FIXED** (`da6d0d9`, `check_grad`: `6.05e-07`, `2.99e-08`, `6.81e-08`) | `test_v8_wave2_perf_and_stats.py` | None |
| `C#5` | HIGH | `src/amde_v8/survival.py:SurvivalDiscoveryWorkflow` | Non-string `cohorts` dtype mismatch | Empty `cohort_metrics` / `loco_ood_metrics` | **FIXED** (`da6d0d9`) | `test_v8_adversarial_wave1_regressions.py` | None |
| `C#6` | HIGH | `src/amde_v8/optimizer_router.py:classify_optimization_regime` | Missing diagnostics defaulted to ideal smooth values | Empty dict routed to `REGIME_A` | **FIXED** (`da6d0d9`, returns `REGIME_D`) | `test_v8_adversarial_wave1_regressions.py` | None |
| `C#7` | HIGH | `src/amde_v8/time_series_pack.py:_block_bootstrap_ci` | Uncentered prefix sum cancellation | `prefix[8]-prefix[1] == 0.0` on `[1e16, 0.1...]` | **FIXED** (`da6d0d9` + `291f946` centered NumPy path) | `test_v8_wave2_perf_and_stats.py` | None |
| `C#8` | MEDIUM | Benchmark W2 | Binary `asym_next` flipped 40.3% of class 0 | Misleading `0.15` label | **FIXED** (Benchmark v3 discloses `actual_overall_flip_rate` & `actual_per_class_flip_rate`) | `evidence/aim_six_workload_benchmark_v3*.json` | None |
| `C#9` | MEDIUM | `time_series_pack.py:TimeSeriesDiscoveryWorkflow` | Single-origin in-sample fallback | Inflated metrics on `len(origins)==1` | **FIXED** (`291f946`, raises `ValidationError` on `<2` origins) | `test_v8_wave3_reliability_and_leakage.py` | `cal_origins` selection bias & `exog` future-covariate note retained |
| `C#10` | MEDIUM | `survival.py:SurvivalDiscoveryWorkflow` | Transductive OOF blend median | Cross-fold scale leakage | **FIXED** (`291f946`, fold-local training median) | `test_v8_survival_and_ranking_packs.py` | Shared eval time grid required for IBS disclosed |
| `C#11` | MEDIUM | `src/amde_v8/survival.py` | Right-continuous `G(t)` & tie mismatch & missing event check | IPCW upward bias & Harrell/Uno discrepancy | **FIXED** (`291f946`, left-continuous `G(t-)` + Fenwick exact tie semantics + `_validate_binary_event_sequence`) | `test_v8_wave2_perf_and_stats.py` (100-trial fuzz = `0.0`) | None |
| `C#12` | MEDIUM | `src/amde_v8/time_series_pack.py` | Unsorted origins, `bool` `stream_trues`, `conformal_quantile` NaN, `detect_causal_anomalies` NaN | Trace corruption / masked spikes | **FIXED** (`291f946`) | `test_v8_wave2_perf_and_stats.py` | `block_len = max(horizon, 7)` multi-origin tuning backlog |
| `C#13` | MEDIUM | `src/amde_v8/algo_discovery.py` | Winner ranked by `heldout_log10`; `sgd_heldout` default `0.0` | Held-out leakage & fake `0.0` baseline | **FIXED** (`291f946` + Wave 4 `sgd_heldout=None`) | `tests/test_v8_*` | Top-5 parity check vector expansion backlog |
| `C#14` | MEDIUM | `ranking.py`, `survival.py`, `calibration.py` | NaN/overflow/bool guards | Silent wrong metrics / crashes | **FIXED** (`291f946` + Wave 4 `allow_ties` int check, `validate_longitudinal_feature_times` bool check, `ece` NaN check) | `test_v8_wave2_perf_and_stats.py`, `test_v8_ac_closure_regressions.py` | None |
| `C#15` | MEDIUM | `src/amde_v8/optimizer_selector.py` | All-win `nonlinearity_ratio=0`; inner LOOCV scaling leakage | False `NO_SAFE_ADVANTAGE` & minor leakage | **FIXED** (`da6d0d9` + Wave 4 fold-local LOOCV scaling) | `test_v8_adversarial_wave1_regressions.py` | `_BaseAsymmetricSelector` `ucb < 0` kept for Phase AD historical parity |
| `C#16..18` | LOW | `calibration.py`, `ranking.py`, Benchmark v2 | `PlattCalibrator`, `HybridRecommender` dup triples, W4 strided inner folds & `prior_shrink` | Minor calibration / benchmark nits | **PARTIAL** (Benchmark v3: shuffled inner folds + `prior_shrink=0.0` ablation; `PairwiseLogisticRanker` direct sampling!) | `test_v8_ac_closure_regressions.py`, Benchmark v3 | `PlattCalibrator` LR schedule & `HybridRecommender` dup averaging backlog |

---

## Reviewer D — Uncovered V8 Modules Deep Audit (`19a474de`)

| ID | Severity | File & Symbol | Root Cause | Impact | Status | Regression Test | Remaining Limitation |
|---|---|---|---|---|---|---|---|
| `D#H1` | HIGH | `src/amde_v8/nd_engine.py:ChunkedNDArrayStore` | Unchecked `manifest["path"]`, unvalidated checkpoint, non-atomic write, `smv.next_offset` typo | Path traversal (`../../etc/passwd`), double-count on `next_chunk=-1`, lost `last_offset` | **FIXED** (Wave 4) | `test_v8_reviewer_d_closure.py` | `append_chunk` non-atomic write backlog |
| `D#H2` | HIGH | `src/amde_v8/failure_diagnosis.py` | Common-ancestor-only check; `NaN`/`bool`; `"1"` intercept collision; singular skip | False `IDENTIFIED_BACKDOOR` on mediator/collider/cycle; `NaN` ATE allowed | **FIXED** (Wave 4, Kahn acyclicity + mutilated-graph Bayes-ball d-separation + dedicated intercept) | `test_v8_reviewer_d_closure.py` | Assumes DAG edges & linear SCM specified truthfully |
| `D#H3` | HIGH | `src/amde_v8/artifact_signing.py` | Missing `Ed25519PrivateKey`/`Ed25519PublicKey` check, `size_bytes` unchecked, pipe concat | Ed448 certified as `ED25519_VERIFIED` | **FIXED** (Wave 4, strict type check + canonical JSON message + `size_bytes` check) | `test_v8_reviewer_d_closure.py` | Production signing ceremony still external (`UNSIGNED_SHA256_VERIFIED_ONLY`) |
| `D#H4` | HIGH | `src/amde_v8/scientific.py:IndependentScientificVerifier` | Ignored unknown `success_criteria`, all `failure_criteria`, `hypothesis_id`, `seeds` | Rubber-stamped `VERIFIED` on failing custom hypotheses | **FIXED** (Wave 4, fail-closed on unsupported keys & identity/seeds mismatch) | `test_v8_reviewer_d_closure.py` | Native parity check remains fixed 4-element probe |
| `D#H5` | HIGH | `src/amde_v8/voi.py` | Missing finite/`[0,1]`/`{0,1}`/non-`bool`/`required_threads>=1` checks | `NaN`/OOR returns `CALIBRATED` w/ `ece=0.0`; `VOI` picks `NaN` utility | **FIXED** (Wave 4) | `test_v8_reviewer_d_closure.py` | Unnormalized utility formula vs docstring noted |
| `D#H6` | HIGH | `sdk.py`, `capability_registry.py` | Missing `evidence_refs` gate, `NaN` memory bypass, `bool("false")`, bare string split | Untrusted plugin self-certifies `VERIFIED`/`QUALIFIED` | **FIXED** (Wave 4) | `test_v8_reviewer_d_closure.py` | External plugin trust-tier policy backlog |
| `D#M7` | MEDIUM | `src/amde_v8/nd_engine.py:compute_streaming_stats` | Unclamped histogram bin & `sum(vals)` overflow on `1e308` | `OverflowError` / `inf` / `nan` | **FIXED** (Wave 4, safe `_bin_of` + Welford fallback on overflow) | `test_v8_reviewer_d_closure.py` | `contract.dtype == "float64"` check backlog |
| `D#M8` | MEDIUM | `src/amde_v8/world_model.py` | `SUPERSEDED -> CONTRADICTED`, `bool` in `predict_outcome` | Transition violation / `bool->1.0` | **FIXED** (Wave 4) | `test_v8_reviewer_d_closure.py` | `__init__` chain verify & `deepcopy` return backlog |
| `D#M9` | MEDIUM | `src/amde_v8/algorithm_ecosystem.py` | `method` unchecked for `steps=0`, `beta1=1.0`, CatBoost CWD files, `successive_halving` `eta=1`/`min_resource=0` | Silent invalid method / `ZeroDivisionError` / infinite loop / `catboost_info/` | **FIXED** (Wave 4+5: `method`, `beta1`/`beta2`, `allow_writing_files=False`, `eta>=2`, `min_resource>=1`) | `test_v8_reviewer_d_closure.py` | DFO `budget` < pop check backlog |
| `D#M10` | MEDIUM | `src/amde_v8/symbolic_regression.py` | Quadratic seeding ignored `candidates_n`, `O(K^2)` Pareto, negative var idx | 440 evals when `candidates_n=5`; silent negative index | **FIXED** (Wave 4, cap seeding, `O(K log K)` sweep, `idx < 0` check) | `test_v8_reviewer_d_closure.py` | Min test-set size gate for `heldout_verified` backlog |
| `D#M11` | MEDIUM | `src/amde_v8/task_intelligence.py` | `max_memory_mb` ignored; mutated caller's empty frontier | Unsafe `PLANNED` status & side effect | **FIXED** (Wave 5: `BLOCKED_RESOURCE` + no caller mutation) | `test_v8_reviewer_d_closure.py` | Missing target default `"target"` / unhashable cells backlog |
| `D#M12` | MEDIUM | `src/amde_v8/scientific.py` | `CONTRADICTED` labeled `REFUTED_BY`; runtime errors labeled `CONTRADICTED` | Conflated scientific refutation vs replay/runtime errors | **FIXED** (Wave 5: `CONTRADICTED_BY` + `ERROR`) | `test_v8_slice3.py`, `test_v8_reviewer_d_closure.py` | Atomic report write backlog |
| `D#M13` | MEDIUM | `unified_bridge.py`, `profiles.py`, `cli.py` | Missing pin file returned `verified=True`; `find_spec` imported `amde_v75.adapters`; `len(args.note)` event ID collision | False AGKTI pin pass; eager parent import; WAL ID collision | **FIXED** (Wave 4+5: fail-closed `_verify_agkti_pin`, zero-import probe, `sha256[:8]` note hash) | `test_v8_reviewer_d_closure.py` | `pyproject.toml` base-vs-extra alignment backlog |
| `D#L14..17` | LOW | `kaggle_readiness.py`, `primitive_library.py`, `nd_data.py`, `failure_diagnosis.py` | Non-atomic CSV, L2 `1e200` overflow, partial Welford on `NaN`, Pearson `ZeroDivisionError`/`OverflowError` | Truncation / overflow / partial corruption | **FIXED** (Wave 4) | `test_v8_reviewer_d_closure.py` | `D#L18..L19` backlog |

---

## Reviewer E — Independent `A#3` Replay & `PlattCalibrator` Audit (`3d33996f`)

Final verdict: **`PASS`** (zero layering violations; `src/amde/aim_ultra/` has 0 `amde_v8` imports; `40 passed in 18.46s` on Reviewer E verification run).

| ID | Severity | File & Symbol | Root Cause | Status | Verification Evidence |
|---|---|---|---|---|---|
| `E#1` | HIGH | `discovery_engine.py:discover_tabular` | `SELECTED_SINGLE` compared rounded(6) dict against unrounded replay at `1e-9` | **FIXED** (unrounded `raw_oof_metric_by_member` used for selection & receipt) | `test_a3_reviewer_e_all_findings_closed` |
| `E#2` | HIGH | `replay_contract.py:VerificationReceipt` | Missing cross-field `abs_diff`/`within_tolerance`/`tolerance_mode`/sign checks | **FIXED** (`verify_integrity` + `make_verification_receipt` enforce all invariants) | `test_a3_reviewer_e_all_findings_closed` |
| `E#3 / R2` | HIGH/MED | `verifier.py:ReplayIndependentVerifier` | Optional key checks, `bool` `seed`/`cv_score`, `{"C": True} == {"C": 1}` | **FIXED** (requires all bound keys, rejects `bool`, compares `params` via canonical SHA-256) | `test_a3_reviewer_e_all_findings_closed` |
| `E#4 / E#11 / R4` | HIGH/LOW | `aim_integration.py:ClosedLoopDomainDiscoveryController` | `res.score` `None`/`bool`/`NaN` bypass; unverified resume; `require_verification_receipt=False` `best_candidate` drift | **FIXED** (clean `REJECTED`, sanitized `safe_score`, full `TaskReplaySpec` persisted & re-verified on resume, verified-only `best_candidate`) | `test_a3_reviewer_e_all_findings_closed` |
| `E#5` | MEDIUM | `discovery_loop.py:_execute_and_verify_one` | Poisoned `final_loss=None` cache, unchecked `grad_fn` at `lr=0`, unrelated `eval_quad`, poisoned receipt stayed `VERIFIED` | **FIXED** (strict cache check, `loss_fn`+`grad_fn` checked at `x0` & `x0+0.1`, re-signed `REJECTED` receipt) | `test_a3_reviewer_e_aim_ultra_findings_closed` |
| `E#6` | MEDIUM | `discovery_engine.py`, `pipeline.py` | Non-content multimodal `dataset_sha256`; unconditional `status="VERIFIED"` dataset nodes | **FIXED** (full content SHA-256; dataset nodes use `status="OBSERVED"`) | `test_a3_reviewer_e_all_findings_closed` |
| `E#7 / R1` | MEDIUM | `aim_ultra/verification.py:verify_candidate` | `lr=NaN` / `params=NaN` JSON crash; omitted `x0`/`params` in `spec_sha256`; missing `resource_compliance`/`formal_bounds` checks | **FIXED** (clean `FAIL`/`REJECTED`, full task binding hashes, `exact` mode emitted) | `test_a3_reviewer_e_aim_ultra_findings_closed` |
| `E#8 / R3` | MEDIUM/LOW | `calibration.py:PlattCalibrator` | `1e160` overflow, `1e9` cancellation, `1e-8` collapse, `1e-310` subnormal `NaN`, validation gaps | **FIXED** (Platt 1999 target-smoothed damped Newton in overflow-safe standardized coordinates, strict binary/non-`bool`/finite checks) | `test_a3_reviewer_e_all_findings_closed`, `test_acceptance_platt_newton_beats_legacy_gd` |
| `E#9` | LOW | `challenger.py`, `isolation.py` | `bool`/str coerced before type checks | **FIXED** (strict type checks prior to coercion) | `test_a3_reviewer_e_aim_ultra_findings_closed` |
| `E#10` | LOW | `replay_contract.py` | `justification=None`→`"None"`; `int` vs `float` hash drift; non-ASCII `compare_digest` `TypeError` | **FIXED** (strict `str` check, `_opt_num` preserves `int`/`float`, `.isascii()` guards) | `test_a3_reviewer_e_all_findings_closed` |

---

## Pre-Release Qualification & Soak Discoveries (Post-`3f94a21`)

| ID | Severity | File & Symbol | Root Cause | Status | Verification Evidence |
|---|---|---|---|---|---|
| `F#SOAK-1` | HIGH | `src/amde_v75/ledger.py:WalEventLedger.append` | `append()` did not verify existing anchor sidecar before overwriting it — silently erasing rollback/tamper evidence on next write | **FIXED** (strict anchor-vs-`ledger_meta` & symlink check inside `BEGIN IMMEDIATE` before `INSERT`; raises `TamperDetectedError`) | `test_v8_soak_and_recovery.py::test_recovery_corrupt_cas_blob_and_corrupt_wal_anchor` |
| `F#UX-1` | MEDIUM | `src/amde_v8/pipeline.py:DiscoveryPipeline.run` | `report_payload` omitted `"dataset_sha256"`, breaking `verify_and_replay_bundle` on `DiscoveryPipeline` / `slice1` / `discover` bundles | **FIXED** (added `"dataset_sha256": ds_sha` to `report_payload`) | `test_v8_cli_ux_and_replay.py`, `test_v8_soak_and_recovery.py`, `evidence/v8_product_e2e_profile.json` |
| `F#UX-2` | MEDIUM | `src/amde_v8/cli.py` | Raw tracebacks on bad JSON / missing VOI keys; `replay` silently created ghost empty DB on nonexistent dir; no user CSV workflow | **FIXED** (structured JSON `exit 2` w/ `hint`, fail-closed `replay` + `--bundle`, added `discover --csv`, `--agkti` on `info`/`doctor`, `benchmark-audit` extended) | `test_v8_cli_ux_and_replay.py` |
| `F#UX-3` | LOW | `src/amde_v8/kaggle_readiness.py` | Stale `CONTRACT_ONLY_BASELINE_DEFERRED` label for `time_series_forecasting` (and missing ranking/survival CPU entries) | **FIXED** (`COMPETITION_TASK_SUPPORT` updated honestly) | `test_cli_doctor_info_agkti_benchmark_audit_and_kaggle_labels` |

---

## Ultimate Total Engineering Campaign — Reviewers F, G, H & I (Post-`351aa95`)

### Wave A — `src/amde_v75/` (Reviewer H `a73fceb6`)

| ID | Severity | File & Symbol | Fix Summary | Status | Evidence |
|---|---|---|---|---|---|
| `H-01`, `H-02` | CRIT/HIGH | `knowledge.py` | Traversal/abs/symlink/NUL/colon/size-cap rejection + `O_NOFOLLOW` + verified-bytes cache (no post-verify TOCTOU) | **FIXED** | `test_v8_ultimate_campaign_regressions.py` |
| `H-03`, `H-24`, `H-25` | HIGH/LOW | `data.py` | Symlink check pre-`.resolve()` + `_read_regular_bounded`; `ExperimentStore` close on init error; atomic `export_jsonl`, streaming `file_digest`, `strict_json_loads` | **FIXED** | `test_v75_*.py`, `test_v8_ultimate_campaign_regressions.py` |
| `H-04`, `H-29` | HIGH/LOW | `ir.py` | Python↔Rust `-0.0` bitwise parity (`0.0 if x is None else float(x)`); `bool` rejected in `const.value` & depth cap; inlined finite checks & iterative validator | **FIXED** | `test_v75_*.py`, Reviewer I live parity |
| `H-05..H-08`, `H-29` | HIGH/LOW | `sandbox.py` | Finite/non-`bool` timeouts & caps; strip `Auth`/`Cookie`/`Proxy-Auth` on cross-origin redirect & reject `Host`/`Connection`; POSIX `pgid`/`SIGKILL`; Windows daemon pipe drain w/ cap & `cancel_event`; lowercased `allowed_hosts`, port `0` rejected | **FIXED** | `test_v8_ultimate_campaign_regressions.py` (Windows path code-audited only) |
| `H-09` | MED | `core.py` | Expanded `redact_env` (`PASS`, `COOKIE`, `SESSION`, `BEARER`, `PRIVATE`, `DATABASE_URL`, `*_PAT`, `LD_PRELOAD`, `PYTHONSTARTUP`, `BASH_ENV`, etc.) | **FIXED** | `test_v8_ultimate_campaign_regressions.py` |
| `H-10..H-13`, `H-29` | HIGH/MED | `classic.py` | Canonical `-0.0 -> +0.0` SHA-256 `_row_hash` + fast numeric path; cache key includes `(ds_sha, task, cv_folds, metric_id, cname, seed)`; strict `metric_id` allowlist; non-finite CV rejected; 2D/width `predict()` check | **FIXED** | `test_v8_ultimate_campaign_regressions.py` |
| `H-14`, `H-20` | MED | `compute.py`, `adapters/aim_ultra_ga.py` | Native errors mapped to `DivergenceError`/`ValidationError`; `_git_show_bytes` uses `_run_raw` (4 MiB cap) | **FIXED** | `test_v75_*.py` |

### Wave B — `src/amde/aim_ultra/` (Reviewer G `cbc8a6f3`)

| ID | Severity | File & Symbol | Fix Summary | Status | Evidence |
|---|---|---|---|---|---|
| `G-01`, `G-02` | CRIT | `ledger_wal.py` | `_check_anchor_matches_locked` inside `BEGIN IMMEDIATE` + cross-check recovered `ledger_meta` + guarded `in_transaction` `ROLLBACK` + sync anchor post-`COMMIT` (`R4-01`) | **FIXED** | `tests/aim_ultra/`, `test_reviewer_i_round4_regressions` |
| `G-03`, `G-06`, `G-23` | CRIT/LOW | `amf/lifecycle.py`, `amf/benchmark.py` | Verify `actor_role`, `from_state is None => DISCOVERED`, `slot_updates`, anchor, `model_id`, reject fixture `reference_report`, `rollback_slot` checks `restore_id`; `ModelBenchmarkReport` bounds; bf16 default `False` | **FIXED** | `tests/aim_ultra/`, `test_v8_ultimate_campaign_regressions.py` |
| `G-04` | CRIT | `agent_exec.py` | CAS SHA-256 verification, `verdict == "PASS"`, `base_commit_sha`/`owned_paths`, deep-copied `frozen_proposal`, deterministic `committed_eid` blocks replay | **FIXED** | `tests/aim_ultra/`, `test_v8_ultimate_campaign_regressions.py` |
| `G-05`, `G-25` | CRIT/LOW | `memory.py` | CAS SHA-256 + `split_role`/`entry_id`/`key` binding + `recover_verified_entries_from_ledger` checks `actor_role`/`dedup_key`/anchor; 32 MiB snapshot cap | **FIXED** | `tests/aim_ultra/`, `test_v8_ultimate_campaign_regressions.py` |
| `G-07`, `G-08`, `G-17`, `G-13` | HIGH/MED | `providers/connectors.py`, `providers/kaggle.py` | Pre-write in-memory SHA-256 verification + `mkstemp`/`fsync`/`os.replace` + `raw_dest` symlink guard (`R4-02`); regex-split mutating verbs; strict HF `revision`; `.as_posix()` | **FIXED** | `test_v8_ultimate_campaign_regressions.py`, `test_reviewer_i_round4_regressions` |
| `G-11`, `G-12`, `G-14`, `G-15`, `G-22`, `G-26` | HIGH/MED | `amf/portfolio.py`, `amf/training.py`, `amf/runtime_adapter.py`, `world_model.py` | Lifecycle re-check + per-task latency; per-token masked KL + safetensors overflow guard; `__call__` fallback; finite/non-`bool` checks & shared `ei` | **FIXED** | `tests/aim_ultra/`, `test_v8_ultimate_campaign_regressions.py` |
| `G-09`, `G-18`, `G-20` | HIGH/MED | `alg_portfolio.py`, `scheduler.py`, `failure_atlas.py` | Unrounded CI/diff gating (`1e-12` tol) + `arm.matched_budget_units`; SHA suffix & rollback on persist error; live `reconcile_pending()` & row integrity | **FIXED** *(superseded by Final Campaign section below)* | `tests/aim_ultra/` |

### Wave C — `src/amde_v8/` & P1 Canonical Receipts (Reviewer F `314d5fc1` + H)

| ID | Severity | File & Symbol | Fix Summary | Status | Evidence |
|---|---|---|---|---|---|
| `F-01`, `F-07`, `F-13` | CRIT/HIGH/MED | `time_series_pack.py` | `fb_at = target_idx + 1 + feedback_delay`; validate `exogenous`/`stream_preds`/`bool`; empty coverage `None`; fixed `len(ev_widths)`; **canonical `amde.verification_receipt/1.0`** | **FIXED** | `test_v8_time_series_pack.py`, `test_v8_ultimate_campaign_regressions.py` |
| `F-02` | HIGH | `evolution.py` | `posixpath.normpath` + reject abs/`..` + Windows drive letters (`R4-08`) + recompute protected boundary | **FIXED** | `test_v8_ultimate_campaign_regressions.py`, `test_reviewer_i_round4_regressions` |
| `F-03`, `F-08`, `F-09` | HIGH/MED | `survival.py` | `_stratified_event_folds` (`tr>=6`, `events>=2`), fold-local `_safe_time_grid`, `cohorts` in `ds_sha`, `min_g`/`tau`/finite `S`, vectorized CoxPH; **canonical `amde.verification_receipt/1.0`** | **FIXED** | `test_v8_survival_and_ranking_packs.py`, `test_v8_ultimate_campaign_regressions.py` |
| `F-04`, `F-05` | HIGH | `research_intelligence.py` | Idempotent `wm.get_entity()`; explicit `VERIFIED`/`CONTRADICTED`/`REFUTED`/`ERROR` branching (never refutes on `ERROR`) | **FIXED** | `test_v8_*.py` |
| `F-06`, `F-10..F-12` | HIGH/MED | `ranking.py` | Finite ratings, dup `(u,i)` averaging, uniform `item_features`, `evaluate_query_groups` length check, overflow-safe masked sigmoid, `ds_sha` shape/dtype/`query_ids`, unrounded selection; **canonical `amde.verification_receipt/1.0`** | **FIXED** | `test_v8_survival_and_ranking_packs.py`, `test_v8_ultimate_campaign_regressions.py` |
| `F-14`, `H-16`, `H-17`, `H-19`, `H-21..H-23`, `H-26`, `H-28` | HIGH/MED | `voi.py`, `spatiotemporal_4d.py`, `neural_providers.py`, `text.py`, `task_contract.py`, `compat.py`, `knowledge_atlas.py`, `failure_frontier.py` | Strict length/finite/non-`bool` checks, 4D checkpoint binding, attention-mask audio pooling, `_fitted`/`max_features`/`top_k`, `seen_fm_ids`, atomic rollback | **FIXED** | `test_v8_ultimate_campaign_regressions.py`, `test_v8_*.py` |

### Round 4 Adversarial Diff Review — Reviewer I (`30ba7431`, initial `FAIL` → all 10 + out-of-diff `cli.py` fixed)

| ID | Severity | File & Symbol | Resolution | Regression Test |
|---|---|---|---|---|
| `R4-01` | HIGH | `aim_ultra/ledger_wal.py:393-406` | Moved anchor atomic write strictly after `conn.execute("COMMIT;")` | `test_reviewer_i_round4_regressions` |
| `R4-02` | HIGH | `aim_ultra/providers/connectors.py:223` | Removed OS-ancestor symlink rejection (preserves macOS `/var -> /private/var`); kept `raw_dest` symlink guard | `test_reviewer_i_round4_regressions` |
| `R4-03` | HIGH | `amde_v8/time_series_pack.py` | Rejected `bool` in `causal_impute_series` & `detect_causal_anomalies`; distinct `ds_sha` tags for `None`/`NaN`/`+inf`/`-inf` | `test_reviewer_i_round4_regressions` |
| `R4-04` | MED | `amde_v75/classic.py` | Preserved exact int hashing for `abs(v) > 2**53` & caught `OverflowError` on `10**400` | `test_reviewer_i_round4_regressions` |
| `R4-05` | MED | `amde_v75/{data,knowledge}.py` | Replaced Linux-only `errno == 40` with portable `errno.ELOOP` | Verified cross-platform |
| `R4-06` | MED | `amde_v8/ranking.py` | Typed `query_ids` in `ds_sha` (`[type(q).__name__, str(q)]`) | `test_reviewer_i_round4_regressions` |
| `R4-07` | MED | `amde_v75/sandbox.py` | Skip closing pipe streams still held by live daemon reader threads; catch `(OSError, ValueError, RuntimeError)` | Code-verified (Windows) |
| `R4-08` | LOW | `amde_v8/evolution.py` | Rejected Windows drive-letter absolute paths (`^[A-Za-z]:`) | `test_reviewer_i_round4_regressions` |
| `R4-09` | LOW | `amde_v8/survival.py` | Added `int(np.sum(tr_m)) < 6` to LOCO skip guard | `test_reviewer_i_round4_regressions` |
| `R4-10` | LOW | `amde_v8/ranking.py` | Rebuilt `rp_buckets` & folds locally inside receipt replay block | `test_p1_all_three_domain_packs_emit_cli_replayable_receipts` |
| Out-of-diff | MED | `amde_v8/cli.py:655-659` | `replay --bundle` now requires `rec_obj.verdict == "VERIFIED"` (exits `2` on hash-consistent `REJECTED`) | `test_reviewer_i_round4_regressions` |

### Explicitly Deferred Backlog (Historical Snapshot — Closed Items Reconciled Below)
- *Historical Round 1 note superseded by the Final Campaign Reconciliation table below:* `G-09`, `G-10`, `G-16`, `G-18..G-22`, `G-25`, `G-28`, `F-15..F-19`, `H-15`, `H-18`, and `H-27` were subsequently closed and verified (`FIXED_AND_VERIFIED`). Remaining non-blocking notes: `agent_exec.py` optional legacy `"verdict"` key and `discovery_engine.py` `StratifiedKFold` vs `StratifiedGroupKFold` note when `unique_g == len(X_arr)`.

---

## Round 2 Authoritative Reconciliation — Dispositions, Closed Items & 24 Silent Exception Sites (Post-`c3cce5a`)

### A. Dispositions Updated in Round 2

| Finding ID | Orig. Sev. | Path & Symbol | Round 2 Fix & Test Evidence | Final Disposition |
|---|---|---|---|---|
| `F-01`, `G-01..G-06`, `H-01`, `C#1` | CRIT | Multiple (above) | Verified on `c3cce5a` (`37/37` CI) + `test_v8_ultimate_campaign_regressions.py` + `test_v8_round2_deep_verification.py` | `FIXED_AND_VERIFIED` |
| `F-02..F-14`, `G-07..G-08`, `G-11..G-15`, `G-17`, `G-23`, `G-26`, `H-02..H-14`, `H-16..H-17`, `H-19..H-26`, `H-28..H-29`, `R4-01..R4-10`, `cli.py:655` | HIGH/MED/LOW | Multiple (above) | Verified via regression suites & `37/37` CI (`R4-07` Windows pipe close code-verified only) | `FIXED_AND_VERIFIED` *(except `R4-07`: `DEFERRED_WITH_MITIGATION` — unexecuted on Windows runtime)* |
| `G-16` | MED | `aim_ultra/providers/kaggle.py:push_kernel` | Re-verifies every bundle file SHA-256 & rejects symlinks before `kaggle kernels push` (`test_g16_g24_g27_security_and_numerics`; concurrent lock still deferred) | `PARTIALLY_FIXED` |
| `G-24` | MED | `aim_ultra/amf/registry.py:record_weight_acquisition` | Rejects symlinked or missing/non-regular `local_path` instead of silently setting `acquired=True` (`test_g16_g24_g27_security_and_numerics`) | `FIXED_AND_VERIFIED` |
| `G-27` | MED | `aim_ultra/amf/optimization.py:{quantize,prune}_weights_numpy` | Rejects `NaN`/`Inf` weights; stable `argsort[:k_drop]` fixes 100% wipe on ties (`test_g16_g24_g27_security_and_numerics`) | `FIXED_AND_VERIFIED` |
| `G-09`, `G-18`, `G-20` | HIGH/MED | `alg_portfolio.py`, `scheduler.py`, `failure_atlas.py` | Superseded by Final Campaign section below | `FIXED_AND_VERIFIED` |
| `G-10` | HIGH | `dse_engine.py:propose_dse_expansion` | Superseded by Final Campaign section below | `FIXED_AND_VERIFIED` |
| `G-19`, `G-21`, `G-22`, `G-25`, `G-28`, `F-15..F-19`, `H-15`, `H-18`, `H-27` | MED/LOW | Listed above | Superseded by Final Campaign section below | `FIXED_AND_VERIFIED` |

### B. Complete Audit of All 24 Silent `except Exception: pass/continue` Sites (`src/amde/aim_ultra/`)

`0` `except Exception: pass/continue` sites exist in `src/amde_v75/` or `src/amde_v8/` (only narrow `ImportError`/`OSError`/`ValueError`/`TypeError`). All **24** in `src/amde/aim_ultra/` were inspected individually:

| # | Location | Context | Classification & Round 2 Action |
|---:|---|---|---|
| 1–2 | `amf/benchmark.py:816,854` | `cuda.empty_cache()`, `reset_peak_memory_stats()` | Safe best-effort CUDA cleanup/telemetry → **updated to `_logger.debug(...)`** |
| 3 | `amf/benchmark.py:877` | `cuda.synchronize()` before reading outputs | Reliability/diagnostic risk → **updated to `_logger.warning(...)`** |
| 4 | `amf/training.py:1348` | `cuda.reset_peak_memory_stats()` | Intentionally best-effort telemetry; safe (retained) |
| 5 | `challenger.py:588` | `verify_solvable_by_reference` candidate rollout | Incorrectly suppressed non-numeric bugs → **narrowed: `(ArithmeticError, ValueError, RuntimeError)` at `debug`, unexpected `Exception` at `warning`** |
| 6 | `cps_kernels.py:393` | Closing pipe after reader thread exited | Intentionally best-effort cleanup; safe (retained) |
| 7 | `discovery_loop.py:1008` | WS-CPS warm-start candidate deserialization | Safe only with diagnostics → **updated to `logging.debug(...)`** |
| 8 | `dse_engine.py:750` | Compositional motif synthesis `_wrap_and_validate` | Safe only with diagnostics → **updated to `_logger.debug(...)`** |
| 9–10, 12 | `isolation.py:184,188,522` | `job.terminate()`, `job.close()`, `stream.close()` | Intentionally best-effort cleanup; safe (retained) |
| 11 | `isolation.py:517` | `_drain_pipe` thread loop | Unexpected non-IO fault loses diagnostics → **narrowed: `(OSError, ValueError)` quiet, unexpected `Exception` at `warning`** |
| 13–15 | `isolation.py:649,669,821` | `proc.wait(timeout=2.0)` post-kill (`_alive_tracked_pids` follows) | Intentionally best-effort cleanup; orphan check still runs (retained) |
| 16 | `ledger_wal.py:122` | `conn.close()` during teardown | Intentionally best-effort cleanup; safe (retained) |
| 17–19 | `portfolio_tracks.py:631,767,909` | Archive/trajectory/warm-start deserialization | Safe only with diagnostics → **updated to `_logger.debug(...)`** |
| 20 | `realworld_challenger.py:237` | Closing pipe after reader thread exited | Intentionally best-effort cleanup; safe (retained) |
| 21–23 | `vcfe_v3/ipc_v4.py:352,368,375` | Closing `stdin`/`stdout`/`stderr` on teardown | Intentionally best-effort cleanup; safe (retained) |
| 24 | `vcfe_v3/isolation_ipc.py:277` | `_drain_stderr` thread loop | Unexpected non-IO fault loses diagnostics → **narrowed: `(OSError, ValueError)` quiet, unexpected `Exception` at `warning`** |

*None of the 24 sites can promote a failed verification/persistence check to `VERIFIED`.*

---

## Final Campaign Reconciliation — Reviewers J, K, L & M (Post-`915afba`)

| ID | Orig. Sev. | Path & Symbol | Final Campaign Resolution | Disposition |
|---|---|---|---|---|
| `G-09` | HIGH | `aim_ultra/alg_portfolio.py` | Added `require_power_floor`, `require_int_not_bool(min_families, ..., min_value=2)`, `power_tier` (`UNDERPOWERED_EXPLORATORY` vs `CONFIRMATORY_POWER_FLOOR_MET`), `power_floor_note`, cleared stale `_solvers` on overwrite | `FIXED_AND_VERIFIED` |
| `G-10` | HIGH | `aim_ultra/dse_engine.py` | Optional `ledger` in `__init__`; binds `ev_pl` `artifact_sha256`, requires `ev_pl["old_space_sha256"] == self._space_digest`, verifies `certificate.evidence_pointer` (Reviewer M bypass closed) | `FIXED_AND_VERIFIED` *(optional `ledger=None` unit mode retained)* |
| `G-16` | MED | `aim_ultra/providers/kaggle.py` | Cross-process `.lock` (`flock` / retry-loop `msvcrt.LK_NBLCK`), `O_NOFOLLOW` + parent-dir symlink + `S_ISREG` + staging copy, atomic `mkstemp`+`fsync`+`os.replace`, `O_NOFOLLOW` state read | `FIXED_AND_VERIFIED` |
| `G-18` | MED | `aim_ultra/scheduler.py` | Incremental `_detect_cycle_from_unlocked`, cancel rollback on persist failure, `[A-Za-z0-9_.-]` sanitized custody ID | `FIXED_AND_VERIFIED` |
| `G-19` | MED | `aim_ultra/memory_index.py` | `RLock` across mutations, `search()`, `stats()`, and `load_from_sqlite()` swap; `-wal`/`-shm`/`-journal` symlink checks (Reviewer M race closed) | `FIXED_AND_VERIFIED` |
| `G-20` | MED | `aim_ultra/failure_atlas.py` | `threading.local()` connection cache, `_closed` check + append under `_conns_lock` (Reviewer M race closed), `-wal`/`-shm`/`-journal` sidecar checks, `close()` / context manager | `FIXED_AND_VERIFIED` |
| `G-21` | LOW | `aim_ultra/amf/ingestion.py` | `provenance_kind="REAL_OPEN_WEIGHT" if ready else "INCOMPLETE_ARTIFACT"`; `with UnifiedDiscoveryEngine(...)` | `FIXED_AND_VERIFIED` |
| `G-22` | MED | `aim_ultra/amf/training.py` | Required 64-hex `split_sha256["train"]`, `O_NOFOLLOW` + 64 MiB streaming SHA-256 read, per-row `split_role == TRAIN` check | `FIXED_AND_VERIFIED` |
| `G-25` | MED | `aim_ultra/memory.py` | `RLock` across all read/write/snapshot/rollback/persist methods (Reviewer M gap closed), O(1) `_entries_by_key`, `-wal`/`-shm`/`-journal` checks, canonical JSON check | `FIXED_AND_VERIFIED` |
| `G-28` | LOW | `kaggle.py`, `dse_engine.py`, `workflows.py`, `strategic.py` | `csv.reader`, `ingest_programs` len/finite/validate, `exists() or is_symlink()` anchor check (Reviewer M fix), `selected_models.append` post-budget check | `FIXED_AND_VERIFIED` |
| `F-15..F-19` | MED/LOW | `geometry.py`, `ranking.py`, `time_series_pack.py`, `modalities/timeseries.py`, `survival.py`, `adaptive_compute.py` | Recursive mixed-`bool` & `np.bool_` rejection (Reviewer M), strict non-`bool` int/finite checks, `n_features_imputed_zero` counter | `FIXED_AND_VERIFIED` |
| `H-15`, `H-18`, `H-27` | LOW/MED | `rust/amde_v75_core/src/lib.rs`, `neural_providers.py`, `optional_providers.py` | Honest single-pass docstring; `local_files_only=True` default + `revision`; 16 MP cap, `resize` bounds, `fork_rng` | `FIXED_AND_VERIFIED` |
| `Modalities & CPS` | MED | `spatiotemporal_4d.py`, `image_2d.py`, `text.py`, `cross_modal.py`, `cps_kernels.py` | Raw RMS energy curve, uniform image scaling, corpus-only IDF, `all_missing_fallback_count`, composed-source AST validation scaled by helper count | `FIXED_AND_VERIFIED` |
| `Canonical Receipts 6/6` | HIGH | `algo_discovery.py`, `scientific.py` | Added `amde.verification_receipt/1.0` (`isolated_replay=False`), multi-point landscape digest, fail-closed identity/`seeds`/`paired_deltas` (Reviewer M fixes), `REFUTED`/`CONTRADICTED` → receipt `REJECTED` | `FIXED_AND_VERIFIED` |
| `Win32 Job Objects` | MED | `src/amde_v75/_win32_job.py`, `resources.py` | Opt-in suspended-assigned commit-charge backend (`allow_win32_commit_limit=True`, `ENFORCED_COMMIT_ONLY`, `limit_kind="win32_job_commit_bytes"`; live-verified on `windows-latest / py3.12`, run `52051116226`) | `VERIFIED_ON_WINDOWS_CI` |
| `amde2.py` & `v7-rust-acr.yml` | MED | `src/amde/runtime/amde2.py`, `.github/workflows/v7-rust-acr.yml` | Reverted after `verify_v7_5_provenance.py` confirmed both are frozen in immutable V7.1.1 `SHA256SUMS.txt` (`1,259` unchanged entries) | `DEFERRED_PROTECTED_BY_V711_RELEASE_MANIFEST` |

---

## Round 4 / Full-Spectrum Evolution Campaign — Reviewer Q (`4a824190`, initial `FAIL` → `18/18` fixed)

| ID | Sev. | Path & Symbol | Resolution | Disposition |
|---|---|---|---|---|
| `Q-01` | CRIT | `amde_v8/distributed.py` | Cross-process file lock (`flock`/`msvcrt.locking`), `coordinator_ledger.sqlite3` dedup reconciliation on commit, deterministic shard payload, `GENESIS_HASH="0"*64`, sequential parent head in `LocalMultiProcessCoordinator` | `FIXED_AND_VERIFIED` |
| `Q-02` | HIGH | `amde_v8/stacking.py` | Replaced outer `oof_l1` reuse with **true nested inner CV** strictly inside each outer `tr` fold | `FIXED_AND_VERIFIED` |
| `Q-03` | HIGH | `amde_v8/stacking.py` | Validated `task`, remapped arbitrary labels (`[-1, 1]`) to `0..K-1`, validated `oof_by_member` shapes & disjoint splits | `FIXED_AND_VERIFIED` |
| `Q-04` | HIGH | `amde_v8/discovery_engine.py` | Marked truncated `fe`/`stack` runs incomplete; exact unrounded baselines + `accepted`/layer parity check in replay; `TolerancePolicy` aligned to `determinism_class` | `FIXED_AND_VERIFIED` |
| `Q-05` | HIGH | `amde_v8/feature_evolution.py` | Modified Gram-Schmidt orthonormal basis initialized from raw numeric columns; orthogonal complement residual scoring & update | `FIXED_AND_VERIFIED` |
| `Q-06` | HIGH | `amde_v8/feature_evolution.py` | `apply_feature_evolution` fails closed when `medians` is missing or length-mismatched (explicit `allow_self_impute=True` opt-in only) | `FIXED_AND_VERIFIED` |
| `Q-07` | HIGH | `amde_v8/discovery_engine.py` | Clamped `eff_n_jobs` to `self.resources.profile.max_threads` BEFORE constructing candidate pools | `FIXED_AND_VERIFIED` |
| `Q-08` | MED | `amde_v8/feature_evolution.py`, `discovery_engine.py` | Label-permutation-invariant multiclass one-vs-rest scoring; refit deadline token passed | `FIXED_AND_VERIFIED` |
| `Q-09` | MED | `amde_v8/distributed.py` | Symlink guards on `coordinator_dedup.sqlite3` (`-wal`/`-shm`/`-journal`), lock file, and CAS shard directory | `FIXED_AND_VERIFIED` |
| `Q-10` | MED | `amde_v8/execution_profiles.py`, `discovery_engine.py` | Validated `cpu_budget`/`gpu_budget`, proportional rescale in `resolve_execution_profile`, floor-rounded `allocate_sequential_budgets`, global `run_deadline` token cap | `FIXED_AND_VERIFIED` |
| `Q-11` | MED | `amde_v8/survival.py` | Deterministic 100-resample bootstrap lower 5th-percentile `> 0.50` check (`UNCERTAIN_SIGNAL_CI_SPANS_CHANCE` on noisy small samples) | `FIXED_AND_VERIFIED` |
| `Q-12` | MED | `amde_v8/survival.py` | Portable `_is_bool_scalar` rejecting Python `bool` and `np.bool_` without eager NumPy import | `FIXED_AND_VERIFIED` |
| `Q-13` | MED | `amde_v8/survival.py` | `uno_ipcw_c_index` computes `g_clipped_count` and `weight_ess` strictly over `(e == 1) & (t < cutoff)` | `FIXED_AND_VERIFIED` |
| `Q-14` | MED | `amde_v8/survival.py` | Explicit `< 2` event-groups `ValidationError`; exposed `oof_coverage_frac`, `folds_dropped`, `all_optimizers_converged` | `FIXED_AND_VERIFIED` |
| `Q-15` | MED | `amde_v8/knowledge_atlas.py`, `discovery_engine.py` | Matched `n_classes` in transfer priors; keyed experiment nodes `exp:{run_id}:{ds_sha[:12]}`; removed fabricated `1/K` stack edge weights | `FIXED_AND_VERIFIED` |
| `Q-16` | LOW | `amde_v8/feature_evolution.py` | Validated `complexity_penalty`/`min_score_gain` finite `>= 0`; scanned `object` arrays for `bool`/`np.bool_` | `FIXED_AND_VERIFIED` |
| `Q-17` | LOW | `amde_v8/survival.py` | Checked `pid_key not in known_pids` before post-landmark cutoff; rejected numerical dynamics (`slope/delta/mean/median/std`) on categoricals | `FIXED_AND_VERIFIED` |
| `Q-18` | LOW | `amde_v8/cli.py` | Fail-fast `ValidationError` when adaptive-only flags are passed with `--engine pipeline` | `FIXED_AND_VERIFIED` |

---

## Round 5 Release Hardening & Final Reviewer Q Closure (`PASS_WITH_LIMITATIONS`)

Independent read-only re-verification by Reviewer Q (`4a824190`) confirmed **`18/18` (`Q-01..Q-18`) `CLOSED`** plus all Round 5 additions (`0` CRIT/HIGH/MED blockers):

| Item | Path & Symbol | Round 5 Evidence & Closure | Disposition |
|---|---|---|---|
| `Q-01` final + `O(1)/O(Δ)` watermark | `amde_v8/distributed.py` | `fh.seek(0, os.SEEK_END)`, coordinator-actor shard retry, `dedup_meta` watermark + rollback/divergence/gap fail-closed checks (`N=1,000`: `4.923 ms/commit`, noop `2.02 ms`, rebuild `17.18 ms`) | `CLOSED_AND_VERIFIED` |
| `Q-04` final | `amde_v8/discovery_engine.py` | `TolerancePolicy(mode="nondeterministic_bounded", abs_tol=1e-4, rel_tol=1e-4, max_nondet_tol=1e-4, ...)` under `allow_gpu=True` | `CLOSED_AND_VERIFIED` |
| `Q-08` final + nominal one-hot | `amde_v8/discovery_engine.py` | Explicit `categorical_indices`/`categorical_kinds`, tagged-token fold-local `_apply_nominal_onehot_fold` (no `-999999.0` sentinel collision; `fe_truncated` guard), nominal exclusion at all 3 `fit_feature_evolution` call sites (`nominal_cat_300` `ll: 0.4872→0.4314`, `ece: 0.2104→0.0982`) | `CLOSED_AND_VERIFIED` |
| `R5-SURV` multiplicity + EPV | `amde_v8/survival.py` | Bonferroni `alpha_adj=0.05/3` (`boot_n=240`), `min_events_floor=15`, `min_pairs_floor=50`, Harrell `EPV < 5.0 -> UNCERTAIN_LOW_EPV` (`50`-seed noise: `n=24` `0/50`, `n=80` `1/50`) | `CLOSED_AND_VERIFIED` |
| `R5-OMP` hoist | `amde_v8/discovery_engine.py` | Exception-safe `ExitStack` OpenMP cap when `eff_n_jobs==1`; `BC300` phase breakdown verified `hist_gbdt` (`548 ms` × 2) dominates, `unaccounted_ms=42.08 ms` | `CLOSED_AND_VERIFIED` |
| Non-blocking LOW notes | `distributed.py`, `survival.py` | Delta reconciliation checks seq contiguity + watermark/head hashes (`verify_all()` verifies intermediate `prev_sha256` links); percentile bootstrap at tiny `n=24` mildly under-covers without EPV guard; multi-node cluster adapters remain `INTERFACE_READY_UNQUALIFIED_NO_CLUSTER` | `KNOWN_LIMITATIONS` |

---

## Round 6 Final Release Closure — Reviewer R (`7bf52403`, initial `FAIL` → `PASS_WITH_LIMITATIONS`, `11/11` closed)

| ID | Sev. | Path & Symbol | Resolution | Disposition |
|---|---|---|---|---|
| `R-01` | HIGH | `amde_v8/distributed.py` | Recompute `event_sha256` from `(seq, event_id, event_type, actor, created_at, prev_sha256, payload_json)` during incremental tail reconciliation (rejects `POISONED` payload tampering) | `FIXED_AND_TESTED` |
| `R-02` | MED | `amde_v8/distributed.py:verify_all` | Holds `_cross_process_lock()`, rejects negative watermark & genesis mismatch, checks behind-watermark SHA against `events[seq=dedup_seq]`, reports `NO_WATERMARK_REBUILD_PENDING:{c_seq}` when `dedup_db` absent | `FIXED_AND_TESTED` |
| `R-03` | HIGH | `.github/workflows/v8-supply-chain-sign-prototype.yml` | `--no-isolation` build (`setuptools>=84.1.0`), dedicated audit venv installing built wheel + `[v8-full,gbdt,viz,signing]` before SBOM & `pip-audit`, fail on scanner errors + `v75_core` advisories, pinned `cargo-audit --version 0.21.2` & `sigstore>=3.6,<4`, `environment: release-signing`, `sha256sum -c` before sign, escaped anchored cert regex, wheel-installed Ed25519 dry-run | `FIXED_AND_TESTED` *(owner SHA-pin of Actions noted pre-prod)* |
| `R-04` | MED | `amde_v8/distributed.py:S3ObjectStoreAdapter` | Added fail-closed `exists`/`put_if_absent`/`list_digests` matching `ObjectStoreProtocol` (`BackendUnavailableError`) | `FIXED_AND_TESTED` |
| `R-05` | MED | `amde_v8/distributed.py:commit_worker_result` | Advances `dedup_meta` from exact `coord.append(...)` return dict instead of second `fast_head()` read | `FIXED_AND_TESTED` |
| `R-06` | MED | `amde_v8/modalities/audio.py` | Scaled DFT frame count `min(128, max(2, ceil(n/128)))` eliminating dead gaps up to `n=16384` (tested `[300:1200]` burst on `n=10000`) | `FIXED_AND_TESTED` |
| `R-07` | MED | `audio.py`, `domain_packs.py`, `spatiotemporal_4d.py` | Added `parent.is_symlink()` + `O_NOFOLLOW` + `O_NONBLOCK` + `O_BINARY` + `fstat(S_ISREG)` + bounded `fd` reads eliminating TOCTOU/FIFO-hang/Windows-text-mode/dir/symlink-parent gaps | `FIXED_AND_TESTED` |
| `R-08` | MED | `evidence/v8_round6_release_evidence.json`, `scripts/run_round6_validation.py` | Committed reproducible script, disclosed both conditional (`n=39` `[0.0, 0.0903]`) & ITT (`n=40` `[0.0, 0.0881]`) Clopper-Pearson CIs for `null_n24_high_censor60`, and added `confounding_note` on `null_n120_hetero_cohorts` | `FIXED_AND_TESTED` |
| `R-09` | LOW | `amde_v8/modalities/audio.py:classify_audio` | Emits `metric_status="NO_TEST_SAMPLES"` (omits `accuracy`/`f1_macro`) when `test_clips` is empty with `test_labels=[]` | `FIXED_AND_TESTED` |
| `R-10` | LOW | `docs/releases/*`, `docs/security/*` | Fixed matrix intro, `pyproject.toml:80`, advisory phrasing (`5 PYSEC-*`, `1 GHSA-*`; 11 raw records), and Round 6 traceability | `FIXED_AND_TESTED` |
| `R-11` | MED | `manifests/research/SHA256SUMS_AIM_ULTRA.txt` | Regenerated before commit/push (`verify_v7_5_provenance.py` `passed: true`) | `FIXED_BEFORE_COMMIT` |
