# AMDE Algorithm Provider SDK

Module: `src/amde_v8/sdk.py` (stdlib-only, zero eager heavy ML imports).

## Implementing an External Algorithm Provider

1. Define a `CapabilityManifest` (`amde_v8.capability_registry`) declaring `capability_id`, `version`, `subsystem`, `entrypoint_module`, `supported_tasks`, `supported_modalities`, `required_profile`, `required_deps`, `optional_deps`, `estimated_memory_mb`, `fallback_id`, `license_name`, and `qualification_status` (default `EXPERIMENTAL`).
2. Implement `fit_and_score(X_train, y_train, X_test, y_test, *, seed=42) -> dict[str, Any]` satisfying `AlgorithmProvider`.
3. Register into a `CapabilityRegistry` via `register_algorithm_provider(registry, provider)` without editing core AMDE modules.
4. Validate JSON plugin manifests via CLI:

```bash
amde-v8 sdk-validate --spec @my_algo_manifest.json
```

## Honesty & Dependency Rules
- Do not claim `QUALIFIED` without held-out reproducible evidence and independent verification.
- Declare optional native-library dependencies explicitly (`lightgbm`, `xgboost`, `catboost`, `scipy`, `torch`).
