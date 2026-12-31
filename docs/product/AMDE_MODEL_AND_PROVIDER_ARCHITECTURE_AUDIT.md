# AMDE V8 — Actual Model, Provider & Foundation-Model Architecture Audit

**Audit commit:** `17fbb92b6d71e8e704964d4d6afe6efbeb84331a` (`amde-automl==8.0.1`) · **Method:** Direct source-code & repository artifact inspection (no marketing inference).

---

## 1. Direct Answers to Eight Core Questions

1. **Does AMDE own a pretrained tabular foundation model?**
   **No.** AMDE V8.0.1 does **not** contain, train, or ship a pretrained neural tabular foundation model (transformer/PFN/ICL).
2. **Does AMDE train and distribute its own model weights?**
   **No deep neural weights.** A repository-wide scan found **`0`** `.pt`, `.pth`, `.safetensors`, `.onnx`, `.ckpt`, `.pkl`, `.joblib`, `.bin`, or `.gguf` weight files in the repository. AMDE **does** store `4` small canonical-JSON meta-specialist **decision-tree ensembles** (`evidence/anmc_artifacts/spec_m1.json`–`spec_m4.json`, `22–146 KB` each) trained by `scripts/anmc_train/train_meta_specialists.py` on `46` `P-TRAIN` dataset descriptors — these are lightweight routing/resource/proxy metadata trees, **not** a tabular foundation model, and are not bundled as pretrained task predictors inside the wheel.
3. **Which algorithms are built-in vs. optional external dependencies?**
   - **Stdlib-only built-ins (`dependencies = []`):** Pure-Python optimizers (`sgd`, `momentum`, `nesterov`, `adagrad`, `rmsprop`, `adam`, `adamw`, `amsgrad`, `coordinate_descent`, `random_search`, `differential_evolution`, `evolution_strategy`, `particle_swarm`, `pattern_search`, `successive_halving`, `pareto_frontier`), AlgIR/e-graph discovery, and symbolic-regression primitives (`src/amde_v8/algorithm_ecosystem.py`, `algo_discovery.py`).
   - **Core AutoML estimators via `[v8-classic]` / `[v8-full]` (`scikit-learn`):** `ridge_clf`, `logistic_regression`, `gaussian_nb`, `knn`, `svm`/`svr`, `decision_tree`, `random_forest`, `extra_trees`, `gradient_boosting`, `hist_gradient_boosting`, `mlp`, linear/`ridge`/`lasso`/`elastic_net`, plus `9` unsupervised estimators (`kmeans`, `minibatch_kmeans`, `gmm`, `agglomerative`, `dbscan`, `spectral`, `isolation_forest`, `lof`, `elliptic_envelope`).
   - **Optional external GBDT libraries (`[gbdt]` / `[v7-compat]` / `[tabular]`):** `lightgbm`, `xgboost`, `catboost` (third-party external packages; lazily imported only when requested).
4. **Are TabPFN and TabICL integrated into the default AMDE execution path, or only registered as Arena entrants?**
   - **TabPFN (`PriorLabs/TabPFN`):** **Arena registry metadata entry ONLY** (`tabpfn_fm` in `src/amde/arena/registry.py`, lines 295–305). **Not** wired into `AMDE4Engine`, `AdaptiveDiscoveryEngine`, or ANMC specialists. Post-v2.5 weights carry non-commercial/proprietary Prior Labs license terms requiring token acceptance.
   - **TabICL (`jingang/TabICL` / `soda-inria/tabicl`):** **Both** an Arena registry entry (`tabicl_fm`) **and** an opt-in quarantined subprocess adapter (`run_tabicl_quarantined()` in `src/amde_v8/anmc/specialists/tabular_icl.py`). It is **NOT** in the default AMDE execution path, requires the user to configure `AMDE_TABICL_PYTHON` (default `~/.cache/amde/envs/tabicl/bin/python`) with pre-downloaded local checkpoints (`HF_HUB_OFFLINE=1`, `allow_auto_download=False`), and uses `allow_pickle=False` `.npy` + JSON IPC.
5. **Which pretrained neural providers are integrated?**
   `src/amde_v8/modalities/neural_providers.py` implements lazy optional adapters (requiring `[full-vision]` / `[full-audio]` / `torch` + `torchvision`/`transformers`):
   - Vision: `TorchvisionResNet18Provider`, `TorchvisionMobileNetV3SmallProvider`, `TorchvisionViTB16Provider` (ImageNet-1K pretrained weights, BSD-3-Clause code).
   - Text: `HuggingFaceTextEncoderProvider` (default `sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0, `local_files_only=True`).
   - Audio: `HuggingFaceAudioEncoderProvider` (default `facebook/wav2vec2-base-960h`, Apache-2.0, `local_files_only=True`; `AudioSpecialist` wrapper defaults to `ntu-spml/distilhubert`).
   - Video, Graph, 3D/4D: **No bundled neural backbone** (`NOT_BUNDLED_*`).
6. **Which models require external weights or downloads?**
   Every pretrained neural provider above, plus optional ANMC upstream models recorded in `evidence/anmc_upstream_provenance_v1.json` (`weights_downloaded: false`): `jingang/TabICL` (`bsd-3-clause`), `amazon/chronos-bolt-tiny` / `mini` (`apache-2.0`), `facebook/convnext-tiny-224` (`apache-2.0`), and torchvision ImageNet-1K weights. None are downloaded automatically at runtime (`allow_auto_download=False`).
7. **What does ANMC actually execute today?**
   - **Safe runtime infrastructure (`src/amde_v8/anmc/runtime.py`):** LRU session pool (`ANMCSessionPool`), `onnxruntime >= 1.22.0` version check, single-fd `O_NOFOLLOW` ONNX inspection (`validate_onnx_artifact_safe`), `AMDE_ANMC_DISABLE=1` kill switch (`anmc_mode="off"` default).
   - **Lightweight native JSON meta-specialists (`evidence/anmc_artifacts/`):**
     - `SPEC-M1` (`spec_m1.json`, `49,934` B): 64-D descriptor Mahalanobis centroid + leakage risk tree (**`heuristic_proxy_target`**, `PARTIAL`).
     - `SPEC-M2` (`spec_m2.json`, `146,252` B): model-family router over 46 `P-TRAIN` tasks (`p_dev_cal` mean regret `0.030592` vs `default_hist_gbdt` `0.014175`).
     - `SPEC-M3` (`spec_m3.json`, `22,206` B): value-of-information predictor (**`INSUFFICIENT_EVIDENCE_UNCALIBRATED`**).
     - `SPEC-M4` (`spec_m4.json`, `131,454` B): resource estimator (**`multi_host_qualified: false`**, single host profile).
   - **Opt-in wrappers:** `Vision2DSpecialist` (spatial-stats fallback when weights absent), `AudioSpecialist` (DSP spectral fallback), `run_tabicl_quarantined` (unavailable unless `AMDE_TABICL_PYTHON` exists), and `fit_openfe_lite_spec` (deterministic feature interaction pairs).
8. **What is the difference between the V7.5 software foundation and an ML foundation model?**
   - **V7.5 software foundation (`src/amde_v75/`):** Deterministic ML **infrastructure** — hash-chained `WalEventLedger`, `ResourceControllerV2`, SHA-256 `ArtifactRegistry`, `ExperimentStore`, exact fp64 contract (`v75-fp64-exact-v1`), and read-only `AimUltraGaAdapter`.
   - **ML foundation model:** A large neural network pretrained on broad synthetic or real corpora (e.g., TabPFN, TabICLv2, Chronos) that produces zero-shot/in-context predictions on unseen datasets via learned weights. AMDE **does not** currently have an AMDE-native ML foundation model.

---

## 2. Architecture Honesty Matrix

| Component | Category | Owner / License | In Default Execution? | Weights in Wheel/Repo? | Code Location | Status |
|---|---|---|---|---|---|---|
| `AdaptiveDiscoveryEngine` + sklearn estimators | Built-in AutoML / discovery | AMDE (MIT) + `scikit-learn` (BSD-3) | Yes (`[v8-classic]`/`[v8-full]`) | N/A (fit at runtime) | `src/amde_v8/discovery_engine.py`, `algorithm_ecosystem.py` | `INTEGRATION_TESTED` |
| `AMDEClassifier` / `AMDERegressor` | Compat AutoML (`AMDE4Engine`) | AMDE (MIT) + optional GBDTs | Via `[v7-compat]` | N/A (fit at runtime) | `src/amde/wrapper.py`, `engine.py` | `QUALIFIED` |
| `LightGBM` / `XGBoost` / `CatBoost` | Optional external GBDT baselines | Third-party (MIT / Apache-2.0) | Opt-in (`[gbdt]`/`[v7-compat]`) | External pip packages | `src/amde_v8/algorithm_ecosystem.py` | Optional baseline |
| `SPEC-M1..M4` JSON meta-trees | Internal meta-routing trees | AMDE (MIT) | Only via ANMC training/eval scripts | In `evidence/anmc_artifacts/` (not wheel predictor) | `scripts/anmc_train/train_meta_specialists.py` | `PARTIAL` / `UNCALIBRATED` |
| `TabPFN` (`tabpfn_fm`) | Third-party TFM | Prior Labs (Apache-2.0 code; restrictive weight license) | **No** (Arena metadata only) | No | `src/amde/arena/registry.py` | Registry only |
| `TabICL` (`tabicl_fm` / `SPEC-D1`) | Third-party TFM | `jingang/TabICL` (BSD-3-Clause) | **No** (opt-in quarantined subprocess) | No (`weights_downloaded: false`) | `src/amde_v8/anmc/specialists/tabular_icl.py` | Adapter only |
| `ResNet-18` / `MobileNetV3` / `ViT-B/16` | Third-party neural encoder adapter | PyTorch/torchvision (BSD-3; ImageNet terms) | **No** (lazy opt-in) | No | `src/amde_v8/modalities/neural_providers.py` | `INTEGRATION_TESTED` |
| `all-MiniLM-L6-v2` / `wav2vec2` / `distilhubert` | Third-party neural encoder adapter | HuggingFace (Apache-2.0) | **No** (lazy opt-in, `local_files_only=True`) | No | `src/amde_v8/modalities/neural_providers.py` | `INTEGRATION_TESTED` |
| Video / Graph / 3D / 4D neural | Modality contract | AMDE (MIT) | Contracts only | No | `src/amde_v8/modalities/` | `NOT_BUNDLED` / `UNIT_TESTED` |
| `V7.5` (`WalEventLedger`, `ArtifactRegistry`, etc.) | Software foundation | AMDE (MIT) | Yes (all V8 profiles) | N/A (infrastructure) | `src/amde_v75/` | `QUALIFIED` |
