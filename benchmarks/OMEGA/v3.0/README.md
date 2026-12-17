# AMDE V7.1.0 — OMEGA v3.0 Benchmark & Engineering Audit

**Test date:** 2026-12-15  
**Package:** `amde-automl==7.1.0`  
**Preset:** `OMEGA`; nominal budget: 45 seconds per run  
**Recorded score:** **70.9/100 (7.09/10)** under the project’s internal OMEGA v3.0 scorecard  
**Disposition:** V7.1.0 requires stabilization. These results do not establish general superiority over the selected baselines.

> **Scope and limitations.** This is an internal project benchmark, not third-party certification, peer review, or an independent reproduction. The 70.9/100 result is the output of the project's OMEGA v3.0 scorecard, not an industry ranking. The original Kaggle runner was supplied for a post-run source audit, which confirmed the score formulas, prediction metrics, baseline configurations, and timeout logic described below. However, the text export available for review contains quote/newline corruption and does not parse as supplied; we cannot establish that it is byte-identical to the executable Kaggle file. We therefore do **not** publish that export as runnable benchmark source. The repository contains the 75-row result matrix and a supplemental API inspector, but not the verified executable runner, complete telemetry bundle, a frozen dependency lock, or per-dataset/split hashes. Treat this as a transparent internal benchmark report with a reproducibility gap, not a fully self-contained reproduction package.

## Executive result

| Measure | Observed result |
|---|---:|
| Main benchmark runs | 75 |
| Runs reported `PASS` by the harness | 72 |
| Ultra-wide runs reported `TIMEOUT` | 3 |
| Dirty-data cases completed without a recorded crash | 20/20 |
| Production engineering audit | 15/15 |
| Overall OMEGA score | 70.9/100 |
| Additional parallel-contention tests | 3/3 completed |
| AMDE training times above nominal 45-second budget | 20/75 |

A `PASS` is an execution/harness status. It does **not** mean predictive quality was acceptable, the 45-second training budget was met, stacking completed without fallback, or GPU kernels were used.

## 1. Test environment

| Parameter | Recorded configuration |
|---|---|
| OS | Linux `6.18.55+`, x86_64, glibc 2.39 |
| Python | 3.13.16 |
| CPU allocation | 4 threads |
| RAM | 31.3 GB |
| GPU | 2 × NVIDIA Tesla T4, 15,360 MB VRAM each |
| NVIDIA driver | 580.178.04 |
| AMDE | `amde-automl==7.1.0` |
| Fixed-configuration reference models | HistGradientBoosting, LightGBM, XGBoost, CatBoost (when installed and successfully run) |
| Main nominal budget | 45 seconds per run |

Stable source reference: tag `v7.1.0`, source commit `6289f3021ad5c7666b2d2522c030b33641661139`. This report does not modify that tag or source code.

The comparators are **fixed-configuration reference models**, not four independently tuned end-to-end AutoML systems and not a representation of the best achievable performance of those libraries:

| Comparator | Configuration used by the runner |
|---|---|
| HistGradientBoosting | `max_iter=150` |
| LightGBM | `n_estimators=200`, `n_jobs=-1` |
| XGBoost | `n_estimators=200`, `tree_method="hist"`, `n_jobs=-1` |
| CatBoost | `iterations=250`; skipped when the preprocessed feature count exceeds 600 |

LightGBM, XGBoost, and CatBoost fit exceptions are caught and silently ignored by the runner. Consequently, a missing comparator score can mean that the comparator was unavailable, ineligible, or failed; the published matrix does not always expose the reason. The reported “best baseline” is the maximum among comparator scores that were actually recorded for that run. These results should not be described as a head-to-head win against four tuned SOTA AutoML products.

## 2. Benchmark composition

| Group | Runs | Coverage |
|---|---:|---|
| `HW_MATRIX` | 32 | 8 datasets × CPU/GPU/HYBRID/MULTI_GPU |
| `DIRTY_TORTURE` | 20 | 20 adversarial data conditions, HYBRID |
| `SCALING_LADDER` | 18 | 6 scale profiles × CPU/GPU/HYBRID |
| `SEED_VARIANCE` | 5 | B5 under seeds 42, 7, 1337, 2026, 9999 |
| **Total** | **75** | |

Three concurrent-worker contention tests and a separate Production Engineering Audit were performed in addition to the 75 main runs.

## 3. Original OMEGA scorecard

| Category | Recorded score | Maximum |
|---|---:|---:|
| API features | 8.0 | 10 |
| Predictive quality vs selected baselines | 0.0 | 20 |
| Hardware matrix & parallel | 20.0 | 20 |
| Dirty-data robustness | 20.0 | 20 |
| Scaling & budget | 7.9 | 15 |
| Production engineering | 15.0 | 15 |
| **Total** | **70.9** | **100** |

### 3.1. Exact scorecard calculation confirmed from the runner

The following formulas are implemented by `compute_omega_scorecard()`. They explain the recorded 70.9/100; they are disclosed so readers can assess the rubric rather than treating the total as an external quality rating.

| Pillar | Implemented calculation | Interpretation / caveat |
|---|---|---|
| API features (10) | 4 base points + 2 points for each of 3 feature groups containing at least one `OK` result; capped at 10 | Measures the presence of selected feature evidence, not feature depth or correctness across all cases. |
| Predictive quality (20) | On `HW_MATRIX` rows with harness status `PASS` and a recorded delta: `win_rate = fraction(delta >= -0.008)`; `avg_delta = mean(delta)`; score = `clip(16 × win_rate + clip(80 × avg_delta, -4, 4), 0, 20)` | The recorded result is 0/20. The lower clip can produce zero despite individual wins or ties; this is not evidence that AMDE won no workload. |
| Hardware & parallel (20) | 9 × hardware-matrix PASS share; if a GPU is detected, up to 6 more points for GPU-related PASS rows with utilization >= 5% **or** VRAM delta >= 50 MB (otherwise +3 on a no-GPU machine); plus 5 × parallel-pair PASS share | This telemetry proxy can award GPU points from VRAM allocation alone. It does not prove GPU model-training kernels ran. |
| Dirty-data robustness (20) | 20 × qualifying dirty-case share. Most `PASS` rows count; constant-target `PASS`/`GRACEFUL_REJECT` count; leakage-trap `PASS` counts only when auxiliary balanced accuracy is in [0.38, 0.62]. | This measures the runner's status rule, not predictive quality for every trap. In particular, the constant-target branch sets status `PASS` and score 1.0 after calling `predict()` without comparing predictions against the constant target. |
| Scaling & budget (15) | 9 × scaling PASS share + `max(0, 4 - 1.2 × timeout_count - 0.3 × overrun_count)` + seed points | An “overrun” is only counted when AMDE training time exceeds 1.6 × budget (72 s at a 45 s budget), not when it merely exceeds 45 s. Seed points are 2 at population SD <= 0.015, 1 at <= 0.04, otherwise 0 (with a separate fallback for available seed scores). |
| Production (15) | Up to 2.5 serialization; 1.5 bit-exact round trip; 2.5 p95 latency; 2.5 thread safety + bit-exact; 3 deterministic repeat; 3 RSS slope | VRAM slope and native serialization are not score components in this formula. |

For this run, the published pillar values were API 8.0, quality 0.0, hardware/parallel 20.0, dirty 20.0, scaling/budget 7.9, and production 15.0. In particular, the hardware 20/20 is the rubric's telemetry-and-contention result, not proof of GPU acceleration. The scaling 7.9 is consistent with 15/18 scaling PASS (7.5 points), three timeouts (0.4 remaining budget points), no counted >72 s AMDE overrun, and zero seed-stability points for the B5 population SD of 0.04458.

The 0/20 predictive-quality score must be read alongside the individual wins and losses in this report. It is a clipped aggregate under this particular formula, not a universal statement about AMDE's predictive ability.

## 4. Where AMDE passed or performed well

### 4.0. Prediction metrics used

The runner's primary classification score is **Macro-F1** with `zero_division=0`; balanced accuracy is recorded as the auxiliary metric. For regression, the primary score is **R²** and the auxiliary metric is **RMSE**. These metrics are applied to the held-out predictions produced by the benchmark worker. The constant-target case is a special exception: its worker assigns score 1.0 directly rather than calculating Macro-F1/R² from the predictions.

### 4.1. Dirty-data execution robustness

All 20 adversarial cases completed without a recorded crash. The cases covered heavy NaN/Inf, extreme class imbalance, hostile/Unicode column names, high-cardinality identifiers, tiny ultra-wide data, extreme outliers, pure noise/leakage traps, prediction-time schema shift, exotic dtypes/datetime/sparse data, rank deficiency, rare multiclass, single-feature data, constant targets, subnormal values, duplicate-heavy rows, dirty numeric strings, all-categorical data, non-contiguous indices, heavy label noise, and probability-calibration checks.

This is an **execution-robustness** result only. It does not mean 20/20 produced good predictions: D06 had a severe regression numerical failure and D11 had a very poor multiclass score.

| Case | AMDE score | Delta vs best selected baseline | Status |
|---|---:|---:|---|
| D01 Heavy NaN/Inf/constant/duplicates | 0.7360 | +0.0264 | PASS |
| D02 Ultra-imbalanced | 0.4984 | 0.0000 | PASS |
| D03 Hostile Unicode/mixed columns | 0.9233 | -0.0100 | PASS |
| D04 98% high-cardinality ID | 0.8237 | -0.0682 | PASS |
| D05 Tiny 20 × 400 ultra-wide | 0.5000 | +0.1667 | PASS |
| D06 Extreme outliers regression | -2.944493554386873e+164 | Catastrophic regression result | PASS execution only |
| D07 Pure-noise/leakage trap | 0.5310 | -0.0157 | PASS |
| D08 Prediction-time schema shift | 0.9333 | +0.0100 | PASS |
| D09 Exotic dtype/date/sparse | 0.7632 | -0.0796 | PASS |
| D10 Rank-deficient/collinear | 0.8399 | -0.0067 | PASS |
| D11 Rare 15-class | 0.0283 | -0.4821 | PASS execution only |
| D12 Single feature | 0.9466 | -0.0033 | PASS |
| D13 Constant-target guard | 1.0000 | Baseline score unavailable | PASS; stacking fallback was logged |
| D14 Subnormal/FP16 trap | 0.9233 | -0.0167 | PASS |
| D15 92% duplicate rows | 1.0000 | 0.0000 | PASS |
| D16 Dirty numeric strings | 0.8800 | -0.0466 | PASS |
| D17 All categorical / zero numeric | 0.8099 | -0.0034 | PASS |
| D18 Non-contiguous index | 0.9000 | -0.0082 | PASS |
| D19 30% label noise | 0.7220 | +0.0075 | PASS |
| D20 Predict-probability calibration | 0.9666 | Not recorded | PASS |

### 4.2. Production engineering: 15/15

| Test | Reported result |
|---|---|
| Joblib serialization | PASS |
| Pickle serialization | PASS |
| Bit-exact round trip | PASS |
| 8-thread safety | PASS |
| Same-seed deterministic check | Exact match |
| Eight-cycle RSS leak check | Slope 0.0 MB/cycle |
| Eight-cycle VRAM leak check | Slope approximately 0.0 MB/cycle |

Inference measurements in the tested production workload: p50 10.16 ms, p95 12.77 ms, p99 18.10 ms; batch-64 latency 11.84 ms; bulk throughput 38,694.4 rows/s. Native serialization had no result in the probe. These are workload-specific observations, not universal latency guarantees.

### 4.3. One-million-row workload

The `S5_1M_x_50` workload completed in about 57.62–58.26 seconds with approximately 3.41–3.53 GB peak RSS. This demonstrates execution at this scale on the tested machine, but it exceeded the nominal 45-second budget and remained below the best baseline in score.

### 4.4. Specific baseline wins and ties

| Dataset / mode | Best selected baseline | AMDE | Delta |
|---|---:|---:|---:|
| B1 Breast Cancer, all modes | 0.9713 | 0.9713 | 0.0000 |
| B4 Diabetes, HYBRID | 0.4457 | 0.4671 | +0.0214 |
| B8 Temporal Drift, HYBRID | 0.4573 | 0.5084 | +0.0511 |
| B8 Temporal Drift, MULTI_GPU | 0.4573 | 0.5169 | +0.0596 |
| D01 Dirty Data | 0.7096 | 0.7360 | +0.0264 |
| D05 Tiny Ultra-Wide | 0.3333 | 0.5000 | +0.1667 |
| D08 Prediction-Time Schema Shift | 0.9233 | 0.9333 | +0.0100 |
| D19 Heavy Label Noise | 0.7145 | 0.7220 | +0.0075 |

D02 and D15 tied the best selected baseline. These are individual workload results, not evidence of general superiority.

## 5. Where AMDE lost or failed

### 5.1. Predictive-quality gaps on clean nonlinear and large datasets

| Dataset | Best selected baseline | AMDE | Delta |
|---|---:|---:|---:|
| B5 Nonlinear Classification | 0.9196 | 0.7360 | -0.1836 |
| B6 Nonlinear Regression, CPU | 0.9707 | 0.9097 | -0.0610 |
| B6 Nonlinear Regression, GPU | 0.9707 | 0.8915 | -0.0792 |
| B6 Nonlinear Regression, HYBRID | 0.9707 | 0.8610 | -0.1097 |
| B6 Nonlinear Regression, MULTI_GPU | 0.9707 | 0.8638 | -0.1069 |
| B7 Mixed Enterprise | 0.9192 | 0.7794–0.7800 | -0.1392 to -0.1398 |
| S3 200k × 60 | 0.9317 | 0.8005 | -0.1312 |
| S4 500k × 60 | 0.9373 | 0.7932 | -0.1441 |
| S5 1M × 50 | 0.9406 | 0.7832 | -0.1574 |

### 5.2. Multiclass score collapse

| Dataset | Best baseline | AMDE | Delta |
|---|---:|---:|---:|
| B2 Digits, 10 classes | 0.9634 | 0.0182 | -0.9452 |
| D11 Rare MultiClass, 15 classes | 0.5104 | 0.0283 | -0.4821 |

The collapse was observed across all four B2 hardware modes. The exact root cause is not proven. OOF fold class coverage, prediction histograms, meta-learner state, ensemble members and fallback traces need to be captured before attributing it to stacking or refit.

### 5.3. Regression numerical failure

On D06 Extreme Outliers:

- Best selected baseline score: `-99,917,754,429.7425`.
- AMDE score: `-2.944493554386873e+164`.
- AMDE auxiliary metric: `2.6109925400846252e+84`.

The pipeline completed, but the numerical result is unacceptable. The specific root cause has not been isolated.

### 5.4. Ultra-wide timeout and budget overruns

`S6_UltraWide_10k_x_2000` timed out in all three tested modes after approximately 171.06–171.13 seconds. The runner sets its **outer worker watchdog** to `max(budget × 2.8 + 45, 115)`, which is 171 seconds for a 45-second budget. Within each worker, the HGB and any eligible LightGBM/XGBoost/CatBoost baselines run **before** AMDE. The watchdog therefore covers the entire worker, not only AMDE. Because the timeout kills the subprocess before its result JSON is written, the available evidence cannot establish whether a given S6 timeout occurred during a baseline or AMDE. `wall_s` is total worker wall time; `amde_train_s` is recorded only around the AMDE fit after the baseline phase. The defensible finding is an outer-worker timeout and missing score, not a confirmed AMDE-only 171-second fit.

Twenty of the 75 main runs recorded AMDE training time above 45 seconds. Notable examples include Digits (46.86–47.55 s), B3 multiclass (45.01–63.04 s), S4 (51.18–53.33 s), and S5 (57.62–58.26 s).

### 5.5. GPU execution is not demonstrated

GPU peak telemetry across the 75 main runs was 0–4%, with an approximate per-run mean of 2.11%. VRAM delta was commonly about 105 MB in GPU-related modes. The scorecard's GPU test awards its telemetry points when utilization is at least 5% **or** VRAM delta is at least 50 MB; therefore VRAM allocation alone can satisfy the rubric despite low utilization. The reported 20/20 hardware score is not proof that AMDE's estimator trained on GPU. No profiler/kernel trace demonstrating AMDE training kernels or verified estimator-to-device routing is included. It also would be too strong to conclude from this telemetry alone that absolutely no GPU work occurred.

### 5.6. Seed sensitivity

B5 HYBRID scores across five seeds:

| Seed | Score |
|---:|---:|
| 42 | 0.7360 |
| 7 | 0.8070 |
| 1337 | 0.6849 |
| 2026 | 0.6907 |
| 9999 | 0.7519 |

Mean 0.7341; population standard deviation 0.04458; range 0.1221. This is one dataset/mode/budget and is not a general estimate across all AMDE workloads. Same-seed reproducibility and across-seed sensitivity are different properties.

## 6. Full hardware matrix summary

| Dataset | CPU | GPU | HYBRID | MULTI_GPU | Best selected baseline |
|---|---:|---:|---:|---:|---:|
| B1 Breast Cancer | 0.9713 | 0.9713 | 0.9713 | 0.9713 | 0.9713 |
| B2 Digits | 0.0182 | 0.0182 | 0.0182 | 0.0182 | 0.9634 |
| B3 Multiclass 20-class | 0.1054 | 0.1279 | 0.1054 | 0.1054 | 0.1370 |
| B4 Diabetes regression | -0.6652 | -0.6652 | 0.4671 | -0.6652 | 0.4457 |
| B5 Nonlinear classification | 0.7360 | 0.7360 | 0.7360 | 0.7360 | 0.9196 |
| B6 Nonlinear regression | 0.9097 | 0.8915 | 0.8610 | 0.8638 | 0.9707 |
| B7 Mixed Enterprise | 0.7796 | 0.7800 | 0.7796 | 0.7794 | 0.9192 |
| B8 Temporal Drift | 0.4218 | 0.4092 | 0.5084 | 0.5169 | 0.4573 |

Classification scores in this matrix are Macro-F1; balanced accuracy is the auxiliary metric. Regression scores are R²; RMSE is auxiliary. Preserve the special constant-target handling described above when interpreting D13.

## 7. Scaling ladder

| Workload | CPU | GPU | HYBRID | Best baseline |
|---|---:|---:|---:|---:|
| S1 10k × 30 | 0.9040 | 0.9040 | 0.9040 | 0.9070 |
| S2 50k × 50 | 0.8871 | 0.8864 | 0.8866 | 0.9207 |
| S3 200k × 60 | 0.8005 | 0.8005 | 0.8005 | 0.9317 |
| S4 500k × 60 | 0.7932 | 0.7932 | 0.7932 | 0.9373 |
| S5 1M × 50 | 0.7832 | 0.7832 | 0.7832 | 0.9406 |
| S6 10k × 2,000 | TIMEOUT | TIMEOUT | TIMEOUT | No score |

## 8. Additional parallel tests

Three parallel tests completed: CPU + GPU0 (50.99 s), HYBRID + CPU (50.72 s), and GPU0 + GPU1 (50.10 s). These confirm only the three tested worker pairs; GPU utilization remained low.

## 9. Findings tracked for V7.1 Final Stabilization

| ID | Priority | Finding | What is established |
|---|---|---|---|
| OMEGA-01 | P0 | Ultra-wide timeout | 3 modes timed out around 171 s; root cause unconfirmed |
| OMEGA-02 | P0 | Regression numerical explosion | D06 produced extreme negative R²; root cause unconfirmed |
| OMEGA-03 | P0 | Multiclass score collapse | B2 and D11 scores collapsed; mechanism unconfirmed |
| OMEGA-04 | P1 | Budget overrun | 20/75 train times exceeded 45 s |
| OMEGA-05 | P1 | Baseline quality gaps | Large gaps on B5/B6/B7/S3/S4/S5 |
| OMEGA-06 | P1 | GPU dispatch unverified | Telemetry lacks proof of model-training kernels on GPU |
| OMEGA-07 | P2 | Seed sensitivity | B5 five-seed range 0.1221 |
| OMEGA-08 | P1 | PASS semantics incomplete | Poor scores/fallbacks still had PASS execution status |

## 10. Method limitations and interpretation

1. **Runner provenance gap.** The post-run text export supplied for review contains quote/newline corruption and does not parse as pasted. It is not published as a runnable script, and its identity with the exact Kaggle executable has not been established. The verified original `amde_omega_engine.py` is still needed for source-level reproduction.
2. **Incomplete reproduction bundle.** This repository contains the 75-row CSV and report, but not the complete `telemetry_full.json`, `api_forensics.json`, original runner, frozen dependency lock, or per-dataset/split hashes. A reader cannot reproduce every recorded run from this repository alone.
3. **Comparator limitations.** HGB/LightGBM/XGBoost/CatBoost were run with fixed iteration/estimator counts, not optimized budgets or exhaustive tuning. LightGBM/XGBoost/CatBoost exceptions are silently swallowed; missing comparator scores may therefore have no recorded explanation. These are reference baselines, not proof of performance relative to SOTA AutoML systems.
4. **Metric and status semantics.** Classification uses Macro-F1 (balanced accuracy auxiliary); regression uses R² (RMSE auxiliary). `PASS` is an execution/status label and is not a quality threshold. D06 and D11 illustrate that distinction. The D13 constant-target worker records `PASS` and 1.0 after `predict()` without checking that predicted values match the target, so that score is not an independently verified accuracy result.
5. **Scorecard proxy risks.** The full formula is disclosed in §3.1. GPU points can be awarded on VRAM delta alone; the quality score is clipped at zero; and feature/production points reflect only the checks implemented in this runner. None should be presented as an external certification.
6. **Budget interpretation.** The nominal per-run budget is 45 s, but the scale penalty counts AMDE training overruns only above 1.6 × budget (72 s). Twenty runs exceeded 45 s; this is not reflected one-for-one in the overrun penalty. The outer ~171 s timeout includes baseline execution before AMDE.
7. **External validity.** These observations come from one Kaggle environment, one benchmark design, and five seed runs on B5 only. They do not establish population-level significance or general superiority.

## 11. Supplemental Colab inspector

`tools/colab/AMDE_V71_DEEP_FEATURE_ARCHITECTURE_INSPECTOR.py` is a supplemental package/API inspector supplied by the project maintainer and reported as drafted with Gemini 4 Neon High. It is **not** the OMEGA benchmark runner and does not reproduce the 75 OMEGA runs. Its installer uses `amde-automl==7.1.*` and can fall back to upgrading to the latest package; it is not a strictly pinned reproducibility script. It also dynamically attempts to invoke discovered zero-argument and one-argument methods. Review the calls before running it outside a disposable Colab session.

## 12. Stabilization and rebenchmark policy

V7.1.0 remains the immutable historical reference. V7.1 Final will be compared using equivalent datasets, splits, baseline versions/configuration, seeds, hardware, metrics and budgets. No improvement percentage, GPU speedup or general SOTA superiority claim will be made until supported by a controlled before/after benchmark. Failed runs, timeouts, fallbacks and negative results will remain part of the public evidence.

## 13. Public artifacts

- [75-row benchmark matrix (CSV)](benchmark_matrix.csv) — row-level scores, timing, RAM, CPU/GPU telemetry and timeout records.
- [Supplemental Colab package/API inspector](../../../tools/colab/AMDE_V71_DEEP_FEATURE_ARCHITECTURE_INSPECTOR.py) — auxiliary inspection utility, not the OMEGA runner.

This publication commits the row-level matrix and the supplemental inspector directly. The inspector is **not** the OMEGA runner and does not reproduce the 75 runs. The original telemetry/API-forensics ZIP was supplied for this audit but is not included in this Git commit. The malformed runner text export is intentionally not presented as executable source. The immutable AMDE source commit, package version, hardware, run modes, row-level matrix, metric definitions, score formulas, and known methodological limitations are provided so readers can inspect the available evidence rather than rely on the headline score.
