# AMDE V8 — Public API, CLI & Configuration Reference

Authoritative reference derived directly from source code (`amde-automl==8.0.1`, `amde.__version__ == "7.1.1"`, `amde_v8.__version__ == "8.0.1"`).

---

## 1. Python Public APIs

### 1.1 `amde_v8` (Unified Discovery & Orchestration)

| Module | Key Public Classes / Functions | Notes |
|---|---|---|
| `amde_v8.discovery_engine` | `AdaptiveDiscoveryEngine(workspace_dir, *, resource_profile=None)`, `AdaptiveDiscoveryReport`, `verify_and_replay_bundle(...)` | Core CPU-first adaptive tabular discovery: `discover_tabular(X_train, y_train, *, X_test=None, y_test=None, feature_columns=None, task="classification", run_id="adaptive-tab-001", dataset_id="tabular_dataset", time_budget_s=15.0, seed=42, include_optional_gbdt=None, enable_multi_fidelity=True, enable_calibration_gate=True, caruana_max_steps=20, n_jobs=None, execution_profile=None, pruning_policy=None, enable_feature_evolution=None, enable_stacking=None, knowledge_atlas_path=None, categorical_indices=None, categorical_kinds=None, hard_timeout_subprocess=False)`. Emits `VerificationReceipt` and SHA-256 replay bundle. |
| `amde_v8.pipeline` | `DiscoveryPipeline`, `TabularDiscoveryStrategy`, `DiscoveryRunReport` | Deterministic fixed-budget tabular pipeline (`--engine pipeline`). |
| `amde_v8.profiles` | `ProfileSpec`, `list_profiles()`, `inspect_profile(profile)` | Profile metadata (`classic`, `aim`, `full`). See `pyproject.toml` discrepancy disclosure in [Master Product Spec](../product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md). |
| `amde_v8.capability_registry` | `CapabilityManifest`, `CapabilityRegistry`, `build_default_capability_registry()` | Lazy probe (`_module_exists_without_import`) of all `39` registered capabilities (`6` `QUALIFIED`, `13` `INTEGRATION_TESTED`, `20` `UNIT_TESTED`). |
| `amde_v8.task_contract` | `TaskFamily`, `VerificationLevel`, `ExecutionStage`, `ObjectiveSpec`, `ConstraintSpec`, `BudgetSpec`, `UniversalTaskSpec`, `StageReceipt`, `ExecutionLifecycleRecord` | Typed task specification and lifecycle contracts. |
| `amde_v8.optimizer_router` | `WorkloadProfile`, `RegimeProperty`, `RegimeClassification`, `RoutingDecision`, `ExecutionReceipt`, `classify_optimization_regime(...)`, `run_lbfgsb_optional(...)`, `RegimeAwareOptimizerRouter` | Regime-aware routing; `scipy` L-BFGS-B used only when installed. |
| `amde_v8.algorithm_ecosystem` | `list_algorithm_families()`, `run_supervised_eval(...)`, `build_feature_pipeline(...)`, `run_unsupervised_eval(...)`, `run_gradient_optimizer(...)`, `run_derivative_free_optimizer(...)`, `successive_halving(...)`, `pareto_frontier(...)`, `run_voting_ensemble_eval(...)`, `run_oof_weighted_regression_ensemble(...)`, `select_adaptive_caruana_budget(...)` | Unified model/optimizer/ensemble utilities. |
| `amde_v8.replay_contract` | `TruthfulVerificationStatus`, `validate_status_transition(...)`, `canonical_digest_json(...)`, `canonical_digest_sha256(...)`, `default_environment_fingerprint()`, `TolerancePolicy`, `compare_metric_with_tolerance(...)`, `TaskReplaySpec`, `VerificationReceipt`, `make_verification_receipt(...)`, `resolve_truthful_status(...)` | Fail-closed replay and verification receipts. |
| `amde_v8.artifact_signing` | `generate_ed25519_keypair()`, `sign_artifact_bytes(...)`, `verify_artifact_signature(...)` | Optional Ed25519 signing helpers (requires `[signing]`, `cryptography>=50.0.0`). |
| `amde_v8.domain_packs` | `default_packs_dir()`, `validate_manifest(...)`, `LoadedDomainPack`, `DomainPackRegistry` | Loads `6` bundled packs (`tabular_ml`, `numerical_optimization`, `scientific_experimentation`, `ranking_recommendation`, `survival_analysis`, `time_series_forecasting`). |
| `amde_v8.sdk` | `AlgorithmProvider`, `ModalityProvider`, `DomainPackProvider`, `ModelProvider`, `ExecutionBackend`, `validate_sdk_manifest(...)`, `register_*_provider(...)` | Extension protocols (no external third-party plugin ecosystem published yet). |
| `amde_v8.unified_bridge` | `ResourceContractView`, `VerificationAuthorityBoundary`, `detect_layer_availability(...)`, `build_unified_platform_status(...)` | Cross-layer status bridge across V7.1.1, V7.5, V8, and AIM ULTRA GA. |

### 1.2 `amde_v75` (Canonical Frozen Foundation)

| Module | Key Public Classes / Functions | Notes |
|---|---|---|
| `amde_v75.ledger` | `WalEventLedger` (`append(event_id, event_type, payload)`, `fast_head()`, `verify_chain_streaming() -> tuple[bool, int, str]`, `close()`), `TamperDetectedError`, `IdempotencyConflictError`, `strict_json_dumps_check(...)` | Canonical hash-chained SQLite WAL event ledger. |
| `amde_v75.data` | `ArtifactRegistry` (`put_bytes(data) -> str`, `get_bytes(sha256)`, `verify_all()`), `ExperimentStore` (`register_dataset`, `record_experiment`, `backup_to`, `export_jsonl`, `import_jsonl`, `close`), `DatasetSpec`, `sha256_bytes(...)`, `load_json_verified(...)` | Content-addressed SHA-256 artifact registry and experiment store. |
| `amde_v75.resources` | `ResourceControllerV2`, `ResourceProfile`, `MemoryReport`, `ScopedRunResult`, `EnforcementLevel`, `HardMemoryEnforcementUnavailableError` | CPU/RAM monitoring, Linux cgroup v2 hard limits, opt-in Win32 Job Object commit limits. |
| `amde_v75.sandbox` | `BoundedSubprocessRunner`, `SubprocessOutcome`, `validate_external_url(...)`, `resolve_and_validate_public_ips(...)`, `safe_https_fetch(...)` | `shell=False` bounded subprocesses and SSRF-checked HTTPS fetch. |
| `amde_v75.core` | `AmdeV75Error`, `ValidationError`, `DivergenceError`, `DeadlineExceededError`, `SecurityBoundaryError`, `LifecycleState`, `RuntimeConfig`, `StructuredLogger`, `strict_json_dumps(...)`, `strict_json_loads(...)` | Canonical exceptions and strict RFC-8259 JSON helpers. |
| `amde_v75.compute` | `TensorView`, `load_verified_native_core(...)`, `is_native_core_compatible(...)`, `canonicalize_program(...)`, `compile_program(...)`, `step_program(...)`, `assert_bitwise_f64_equal(...)` | Exact fp64 compute (`python_reference` fallback in pure-Python wheels). |
| `amde_v75.classic` | `ClassicAutoMLPipeline`, `ClassicResult`, `validate_schema_columns(...)`, `assert_zero_duplicate_leakage(...)` | Foundation tabular pipeline and leakage guard. |

### 1.3 `amde` (V7.1.1 Compatibility Surface — `[v7-compat]`)

- `amde.AMDEClassifier(time_budget=..., random_state=..., metric="balanced_accuracy")` — scikit-learn-style tabular classifier (supports `accuracy`, `balanced_accuracy`, `macro_f1`; `roc_auc`/`neg_log_loss` training objectives are **not** implemented in `8.0.1` — planned for `V8.1.0`).
- `amde.AMDERegressor(time_budget=..., random_state=..., metric="neg_rmse")` — tabular regressor.
- `amde.engine.AMDE4Engine` — multi-objective search orchestrator (note: wall-clock `time_budget` drift documented in Track-A `rerun5`).
- `amde.__version__` remains `"7.1.1"` by design for backward compatibility.

### 1.4 Installation Extras vs. Runtime Execution Profiles (`amde_v8.execution_profiles`)

**Critical distinction:** Packaging extras (`[v8-classic]`, `[v8-aim]`, `[v8-full]`, `[v7-compat]`) control **which dependencies `pip` installs**. Runtime execution profiles (`governed_deterministic`, `extreme_performance`) control **how `AdaptiveDiscoveryEngine` executes at runtime**. Installing `[v8-full]` does **not** automatically enable `extreme_performance`.

| Field | `governed_deterministic` *(default)* | `extreme_performance` *(opt-in)* |
|---|---|---|
| `compute_backend` | `"local"` | `"auto"` *(configurable: `local`, `local_multiprocess`, `auto`, `ray`, `slurm`)* |
| `cpu_budget` | `"auto"` | `"allocated_max"` *(honors CPU affinity, cgroup v2 / Win32 Job caps)* |
| `gpu_budget` / `allow_gpu` | `"disabled"` / `False` | `"disabled"` / `False` *(becomes `"allocated_max"` only when `allow_gpu=True`)* |
| `search_policy` | `"adaptive_budgeted"` | `"adaptive_broad"` |
| `pruning_policy` | `"conservative"` | `"delayed"` *(default; `"disabled"` sets `screen=0.0`, `oof=0.62`)* |
| `enable_racing` / `racing_eta` | `True` / `2` | `True` (`False` if `pruning_policy="disabled"`) / `2` |
| `enable_feature_evolution` | `False` | `True` |
| `enable_symbolic_mutation` | `False` | `True` |
| `enable_multi_layer_stacking` / `max_stack_layers` | `False` / `1` | `True` / `2` *(allowed range `1..3`)* |
| `enable_knowledge_transfer` | `False` | `True` |
| `include_optional_gbdt` | `False` | `True` *(loads `lightgbm`/`xgboost`/`catboost` lazily only if installed)* |
| Budget fractions (`screen / evo / oof / stack / refit`) | `0.20 / 0.0 / 0.65 / 0.0 / 0.15` | `0.14 / 0.14 / 0.48 / 0.12 / 0.12` |
| `verification_policy` / `require_independent_replay` | `"strict"` / `True` | `"strict"` / `True` *(cannot be weakened)* |
| `determinism_class` | `NUMERICALLY_EQUIVALENT` | `NUMERICALLY_EQUIVALENT` *(`NONDETERMINISTIC` if `allow_gpu=True` or `ray`/`slurm`)* |

- **`None` inheritance in `discover_tabular(...)`:** When `execution_profile=None`, it resolves to `governed_deterministic`. Passing `include_optional_gbdt=None`, `enable_feature_evolution=None`, `enable_stacking=None`, `pruning_policy=None`, or `n_jobs=None` inherits the resolved execution profile's defaults; passing explicit booleans/strings/ints overrides them.
- **Thread clamp (`resolve_effective_threads`):** Matrices with `n_rows * n_feats <= 50_000` always clamp to `1` thread (even under `extreme_performance`). Matrices with `n_rows * n_feats <= 200_000` clamp to `1` thread unless `execution_profile="extreme_performance"`.
- **CLI note:** Run via the installed console script `amde-v8` (`python -m amde_v8` is not implemented in `8.0.1` because `amde_v8/__main__.py` does not exist). `amde-v8 discover` supports `--engine {pipeline,adaptive}`, `--execution-profile {governed_deterministic,extreme_performance}`, `--pruning-policy {conservative,delayed,disabled}`, `--time-budget-s`, `--n-jobs`, `--include-optional-gbdt`, `--enable-feature-evolution`, `--enable-stacking`, `--categorical-indices`, and `--categorical-kinds`.

---

## 2. Console Entrypoints (`[project.scripts]` in `pyproject.toml`)

| Command | Target | Role |
|---|---|---|
| `amde-v8` | `amde_v8.cli:main` | Primary V8 CLI (deterministic JSON by default; `--human` for summary; exit code `2` with structured JSON on invalid input). |
| `amde-v75` | `amde_v75.cli:main` | Canonical V7.5 foundation CLI. |
| `amde-ultra` / `aim-ultra` | `amde.aim_ultra.cli:main` | Isolated AIM ULTRA subsystem CLI. |
| `amde` / `amde2` / `amde-v6` / `amde-v7` / `amde-arena` | `amde.*:main` | Preserved legacy/compat CLIs. |

### `amde-v8` Subcommand Inventory (Verified from `src/amde_v8/cli.py`)

- **Diagnostics & Metadata:** `info`, `doctor`, `distributed-status`, `unified-status`, `capabilities`, `primitives`, `compute-plan`, `sdk-validate`, `evidence`, `benchmark-audit`
- **Profiles / Domains / Modalities:** `profile list|inspect --name {classic,aim,full}`, `domain list|validate|describe`, `modality list|validate`
- **Planning & Routing:** `task-plan`, `task-inspect`, `plan`, `explain`, `route`
- **Discovery & Replay:** `discover`, `replay`, `slice1 run`, `slice2 run`, `slice3 run`, `hypotheses`, `discoveries`, `report`
- **Governance & World Model:** `failure-frontier list|check`, `world-model create-entity|entities|add-relation|relations|transition|observe|contradict`, `voi calibrate`, `evolution propose|list`
- **ANMC Runtime & Kaggle:** `anmc status|doctor|telemetry|summary`, `kaggle checklist|validate-submission`

Pass `amde-v8 <command> --help` for exact flags (including `--csv`, `--target`, `--task`, `--out`, `--engine`, `--execution-profile`, `--pruning-policy`, `--budget`, `--time-budget-s`, `--seed`, `--ws`, `--bundle`, `--agkti`, `--human`).

---

## 3. Environment Variables & Configuration

Verified across `src/amde_v8/` and `src/amde_v75/`:

| Variable | Effect | Default |
|---|---|---|
| `AMDE_ANMC_DISABLE` | Set to `1` to hard-disable ANMC specialist execution (kill switch). | Unset (`anmc_mode="off"` default in runtime) |
| `AMDE_AIM_ULTRA_GIT_DIR` | Explicit Git repo path for `AimUltraGaAdapter` tag verification outside a checkout. | Auto-probed (`explicit_arg`, `env_override`, `package_parent`, `cwd_git_repo`, `not_found`) |
| `AMDE_TABICL_PYTHON` | Optional external Python executable path for quarantined TabICL specialist (`tabular_icl.py`). | Unset (unavailable) |
| `AMDE_WEIGHTS_DIR` | Optional local cached weights directory (`allow_auto_download=False` always). | Unset |
| `AMDE_DISABLE_NATIVE_BUILD` | Set to `1` when running `setup.py` / `python -m build` to produce a pure-Python wheel without legacy C99 extensions. | Unset (auto-fallback if no C compiler) |

*(Internal error codes: `AMDE_EXEC_ERROR`, `AMDE_SCOPE_LIMIT_MISMATCH`.)*

---

## 4. Compatibility & Deprecation Guarantees

- `amde_v8` CLI outputs deterministic RFC-8259 JSON; non-finite floats (`NaN`/`Infinity`) are rejected by `strict_json_dumps`.
- `allow_auto_download=False` by default: AMDE never silently downloads model weights from the Internet.
- Deprecated: `kernel_ridge` genome alias (maps to `kernel_svc`); SLM artifacts under `research/slm_deprecated/`.
- Historical V4.0.2 `docs/CONFIGURATION.md` is retained for provenance only; this document governs V8.0.1.
