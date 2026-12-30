# AMDE-Native Tabular Foundation Model — Research & Feasibility Assessment

**Status:** Research & Design Feasibility Only (**no training started**; no claims of native TFM ownership).
**Context:** AMDE V8.0.1 is a CPU-first, offline-capable AutoML/discovery platform with zero bundled deep pretrained model weights (see [`AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md`](../product/AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md)).

---

## 1. Strategic Question

Should AMDE build its own **AMDE-native tabular foundation model (AMDE-TFM)** rather than wrapping third-party checkpoints (`TabPFN`, `TabICL`)?

**Recommendation:** **Conditional GO for a narrowly scoped, CPU-first, Apache/MIT-clean research prototype (`AMDE-TFM-Nano`, Stage 0–1) AFTER completing external baselines and split-isolated evaluation.** Do **not** launch full-scale pretraining yet, and **retain XGBoost, LightGBM, and CatBoost as optional external baselines** until an AMDE-native model achieves statistically validated parity or advantage under identical compute/memory constraints.

---

## 2. Comparative Landscape (2025–2026 Literature & Open Ecosystem)

| System / Family | Paradigm | Key Strength | License / Weight Constraint | CPU-First Viability |
|---|---|---|---|---|
| **TabPFN (v2 – v4)** | Prior-Fitted Network (PFN) transformer; v2.5+ adds real-data continued pretraining | Strong small-to-medium tabular accuracy, fast ICL | Apache-2.0 code; **non-commercial / proprietary weights** post-v2.5 (requires token/agreement) | Heavy on CPU at larger context; GPU strongly preferred |
| **TabICL / TabICLv2** | Two-stage column-then-row attention ICL; Muon/FlashAttn pretraining (v2) | Scalable open-weights tabular ICL (up to 100k+ rows); joint clf + quantile reg | BSD-3-Clause (`jingang/TabICL` verified in `anmc_upstream_provenance_v1.json`) | Moderate CPU latency for small `n_estimators` |
| **Orion-MSP** | Multi-scale sparse attention + Perceiver memory for tabular ICL | Mitigates quadratic attention bottleneck; strong TALENT/TabZilla results | Check repo/checkpoint license before reuse | Promising sparse design for CPU memory |
| **TabDPT** | Transformer pretrained on real tabular corpora via retrieval/ICL | Zero-shot transfer from real tables | Open research repo; verify training-data contamination/licensing carefully | Moderate; retrieval index overhead |
| **Mitra** | Mixed synthetic priors (SCMs + tree-based priors) | Demonstrates synthetic prior diversity improves OOD transfer | Open research (Amazon/AutoGluon ecosystem) | Design lesson directly applicable to AMDE |
| **LimiX** | Generalist structured-data transformer (`LimiX-16M`) | Demonstrated structural compressibility ("effectively shallow" TFMs) | Verify repo license | Strong signal for compact CPU distillation |
| **ConTextTab** | Semantics-aware tabular ICL (metadata + cell text + numerics) | Bridges text-heavy tables and numeric modeling | Verify repo/checkpoint license | Requires text encoder overhead on CPU |
| **TabM & RealMLP** *(PyTabKit)* | Parameter-efficient ensemble MLP / tuned regularized MLP (fit per dataset) | Near-GBDT accuracy without giant pretrained checkpoints | Apache-2.0 / MIT | Excellent CPU speed for medium datasets |
| **AutoGluon Tabular** | Multi-layer stacking + bagging orchestrator (GBDTs + NN + TFMs) | Strongest pragmatic AutoML system overall | Apache-2.0 | High RAM/time on full presets; strong baseline |

---

## 3. Technical Design Considerations for an AMDE-Native TFM

| Dimension | Key Design Choice & Trade-off | Open Risk / Mitigation |
|---|---|---|
| **Pretraining objective** | Conditional predictive distribution estimation (`p(y_test | X_test, D_train)`) via negative log-likelihood (classification) + piecewise-linear / quantile distribution loss (regression). | Calibration drift on heavy-tailed targets (`Brazilian_houses`-like scale); use robust quantile/log-scale normalization. |
| **Synthetic prior-data generation** | Fully owned, license-clean **mixed priors** combining (a) structural causal models (DAGs with nonlinearities, heteroscedastic noise, missingness mechanisms MCAR/MAR/MNAR), (b) random decision-tree/GBDT label generators (inspired by Mitra), and (c) feature-skew/categorical-cardinality generators. | Purely synthetic priors can underperform on sharp axis-aligned or domain-specific real tables. Audit OOD failure modes before adding real-data pretraining. |
| **In-context learning architecture** | Compact column-then-row / sparse-block attention (inspired by TabICL + Orion-MSP) or distilled shallow backbone (`5M–20M` params, inspired by LimiX compressibility findings), NOT dense cell-wise quadratic attention. | Dense attention OOMs on `2–4 GiB` CPU laptops; sparse/Perceiver memory caps RAM. |
| **Feature & target representation** | Permutation-equivariant column embeddings, quantile/robust clipping + missingness indicator tokens, learned/hashed categorical embeddings without target leakage, unified multi-target output head supporting binary, multiclass (up to `K`), and regression. | High-cardinality categoricals & mixed text columns (defer raw text fusion to optional MiniLM provider). |
| **Classification & regression transfer** | Share column/row encoder across classification and regression with task-token conditioning and dual heads (discrete Dirichlet/softmax + binned Riemann distribution). | Verify regression scale invariance across orders of magnitude (`10^-3` to `10^7`). |
| **Missing values & categoricals** | Native `NaN` masking + explicit missingness token; synthetic MAR/MNAR corruption during pretraining. | Benchmark explicitly against `HistGradientBoosting` / `CatBoost` on high-missingness cohorts. |
| **Distribution shift & OOD** | Evaluate under covariate shift, concept shift, class imbalance, extreme outliers, and synthetic-vs-real domain gap; integrate AMDE's existing PSI/KS drift checks and Mahalanobis abstention gate (`SPEC-M1`). | Emit honest abstention / fallback-to-GBDT signal when Mahalanobis or predictive entropy signals OOD. |
| **Calibration** | Train with proper scoring rules (NLL/CRPS) + evaluate ECE/Brier/log-loss on strictly disjoint `P-DEV-CAL`; apply post-hoc temperature/Platt only on validation folds. | Do not claim calibrated probabilities unless CI95 improves over raw baseline (enforce AMDE's `SPEC-M3` discipline). |
| **Small vs. large data regimes** | Target `N <= 10,000, D <= 100` for Stage 1 (`AMDE-TFM-Nano`), matching AMDE's CPU-first envelope; fallback to subsampled support set or GBDT/linear ensembles for `N > 10,000`. | Never force a small-context TFM onto 100k-row tables and claim scalability without chunking/retrieval evidence. |
| **CPU-first inference, RAM & latency** | Export final inference checkpoint to **`.safetensors` or quantized `ONNX` (int8/fp16)** — zero `.pkl`/`.ckpt` unpickling! Target `< 500 MiB` RSS and `< 2 s` per 1k-row inference on `2 vCPU` without GPU. | `onnxruntime >= 1.22.0` (`CVE-2026-14647` floor) already gated in `src/amde_v8/anmc/runtime.py`. |
| **Training-data provenance & licensing** | **Stage 1 strictly synthetic** (100% AMDE-generated, zero third-party copyright/PII/benchmark contamination, exact generator seed & SHA-256). Any Stage 2 real-data pretraining requires explicit per-dataset license verification and **strict exclusion** of `P-HOLDOUT-LOCKED`, OpenML-CC18/AMLB/Track-A test tasks! | Prevents benchmark leakage and mirrors AMDE's MIT commercial friendliness (unlike restrictive post-v2.5 TabPFN weight licenses). |
| **Reproducibility** | Deterministic generator seed, exact PyTorch/CUDA/CPU versions, recorded FLOPs/wall-clock, immutable data-prior SHA-256 manifest, multi-seed eval. | Document non-determinism across GPU kernels when training on CUDA hardware. |
| **Model card & checkpoint verification** | Mandatory `.safetensors` + JSON model card (architecture, prior hash, training steps, license `Apache-2.0`/`MIT`, known failure modes, `medical_validity_status: NOT_ESTABLISHED`), verified via `O_NOFOLLOW` single-fd SHA-256 in `ANMCRegistry`. | No auto-download at runtime (`allow_auto_download=False`); distribute weights separately from the stdlib-first `amde-automl` core wheel. |

---

## 4. Phased Experimental Gate (No Premature Expensive Training)

1. **Stage 0 — Protocol & Baseline Lock (zero GPU cost):** Finish isolated competitor solo trials & controlled head-to-head (separate from Track-A); lock a contamination-free synthetic + public validation split and compute budget.
2. **Stage 1 — `AMDE-TFM-Nano` Synthetic-Prior Prototype (`~2M–8M` params):** Train strictly on owned AMDE mixed synthetic priors (`SCM + Tree`), export to `.safetensors` + ONNX int8, evaluate CPU latency/RSS/calibration/ECE/log-loss/RMSE against `HistGradientBoosting`, `TabICL` (if licensed/runnable), `LightGBM`, `XGBoost`, and `CatBoost`.
   - **Kill / pivot criterion:** If `AMDE-TFM-Nano` fails to beat `sklearn` `HistGradientBoosting` or `RandomForest` on small-`N` (`<= 1,000`) OOD/calibration checks under `< 2 s` CPU latency, pivot to distillation or improved GBDT/linear meta-ensembles rather than scaling compute blindly.
3. **Stage 2 — Optional Mixed-Real Continued Pretraining & Distillation:** Only if Stage 1 clears kill criteria, add license-audited non-overlapping real datasets and compress into `ONNX` int8 for CPU distribution as a separate opt-in package (`amde-tfm-weights`), preserving `amde-automl` stdlib-first `dependencies = []`.

**What we must NOT do:** Rename or repackage `TabPFN`/`TabICL`/`XGBoost` as "AMDE-native," or remove `XGBoost`/`LightGBM`/`CatBoost` optional baselines before an AMDE-native model demonstrates replicated statistical evidence.
