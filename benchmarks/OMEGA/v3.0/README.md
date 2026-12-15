# AMDE V7.1.0 — OMEGA v3.0 Benchmark & Engineering Audit

**Test date:** 2026-12-15  
**Package:** \`amde-automl==7.1.0\`  
**Preset:** \`OMEGA\`; nominal budget: 45 seconds per run  
**Recorded score:** **70.9/100 (7.09/10)** under the project’s internal OMEGA v3.0 scorecard  
**Disposition:** V7.1.0 requires stabilization. These results do not establish general superiority over the selected baselines.

> **Scope and limitations.** This is an internal project benchmark, not third-party certification, peer review, or external reproduction. The score is specific to the OMEGA v3.0 rubric, not an industry ranking. We publish positive and negative results. The OMEGA execution harness (\`amde_omega_engine.py\`) and all source datasets/split hashes were not included in the supplied publication bundle; therefore the exact score formula, every harness metric choice, and full end-to-end reproduction cannot be independently verified from this repository page alone.

## Executive result

| Measure | Observed result |
|---|---:|
| Main benchmark runs | 75 |
| Runs reported \`PASS\` by the harness | 72 |
| Ultra-wide runs reported \`TIMEOUT\` | 3 |
| Dirty-data cases completed without a recorded crash | 20/20 |
| Production engineering audit | 15/15 |
| Overall OMEGA score | 70.9/100 |
| Additional parallel-contention tests | 3/3 completed |
| AMDE training times above nominal 45-second budget | 20/75 |

A \`PASS\` is an execution/harness status. It does **not** mean predictive quality was acceptable, the 45-second training budget was met, stacking completed without fallback, or GPU kernels were used.

## 1. Test environment

| Parameter | Recorded configuration |
|---|---|
| OS | Linux \`6.18.55+\`, x86_64, glibc 2.39 |
| Python | 3.13.16 |
| CPU allocation | 4 threads |
| RAM | 31.3 GB |
| GPU | 2 × NVIDIA Tesla T4, 15,360 MB VRAM each |
| NVIDIA driver | 580.178.04 |
| AMDE | \`amde-automl==7.1.0\` |
| Baselines available | HistGradientBoosting (HGB), LightGBM, XGBoost, CatBoost |
| Main nominal budget | 45 seconds per run |

Stable source reference: tag \`v7.1.0\`, source commit \`6289f3021ad5c7666b2d2522c030b33641661139\`. This report does not modify that tag or source code.

## 2. Benchmark composition

| Group | Runs | Coverage |
|---|---:|---|
| \`HW_MATRIX\` | 32 | 8 datasets × CPU/GPU/HYBRID/MULTI_GPU |
| \`DIRTY_TORTURE\` | 20 | 20 adversarial data conditions, HYBRID |
| \`SCALING_LADDER\` | 18 | 6 scale profiles × CPU/GPU/HYBRID |
| \`SEED_VARIANCE\` | 5 | B5 under seeds 42, 7, 1337, 2026, 9999 |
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

The original conversion formula for category scores was not included in the supplied artifacts. We preserve the recorded \`0/20\` predictive-quality score rather than reverse-engineering or changing it after seeing individual wins.

## 4. Where AMDE passed or performed well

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

The \`S5_1M_x_50\` workload completed in about 57.62–58.26 seconds with approximately 3.41–3.53 GB peak RSS. This demonstrates execution at this scale on the tested machine, but it exceeded the nominal 45-second budget and remained below the best baseline in score.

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

- Best selected baseline score: \`-99,917,754,429.7425\`.
- AMDE score: \`-2.944493554386873e+164\`.
- AMDE auxiliary metric: \`2.6109925400846252e+84\`.

The pipeline completed, but the numerical result is unacceptable. The specific root cause has not been isolated.

### 5.4. Ultra-wide timeout and budget overruns

\`S6_UltraWide_10k_x_2000\` timed out in all three tested modes after approximately 171.06–171.13 seconds, against a nominal budget of 45 seconds. No final score was produced. The evidence establishes the timeout, not its precise algorithmic cause.

Twenty of the 75 main runs recorded AMDE training time above 45 seconds. Notable examples include Digits (46.86–47.55 s), B3 multiclass (45.01–63.04 s), S4 (51.18–53.33 s), and S5 (57.62–58.26 s).

### 5.5. GPU execution is not demonstrated

GPU peak telemetry across the 75 main runs was 0–4%, with an approximate per-run mean of 2.11%. VRAM delta was commonly about 105 MB in GPU-related modes. This telemetry does not prove meaningful GPU kernel execution; it also does not, by itself, prove absolutely no GPU work occurred. Profiler/kernel traces and verified device routing are required before claiming GPU acceleration.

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

The reported classification score metric is not relabelled as Macro-F1 because the OMEGA harness source was not supplied and the exact per-task metric selection cannot be verified from the raw bundle. Preserve the original score values as reported.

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

1. The OMEGA execution harness \`amde_omega_engine.py\` was not included in the supplied publication artifacts. The exact scoring formula, detailed \`PASS\` semantics and every per-phase metric selection cannot be independently audited from this publication alone.
2. The original artifacts report \`score\`, \`best_base_score\` and \`amde_score\`. API forensics shows the AMDEClassifier default metric signature as \`balanced_accuracy\`, but does not establish the metric selected by the benchmark harness for every test. Classification numbers are therefore labelled as scores; do not silently relabel every one as Macro-F1.
3. The OMEGA scorecard's 0/20 predictive-quality category is preserved as recorded. Its complete conversion formula was not supplied and is not reconstructed here.
4. This is not third-party certification or external reproduction. The supplied bundle does not include all source datasets, split hashes and the execution harness.
5. \`PASS\` means the harness completed according to its status rules; it does not imply quality, budget compliance, no fallback or GPU acceleration.
6. Root causes for multiclass collapse, D06 and S6 remain open until source-level reproduction identifies them.

## 11. Supplemental Colab inspector

\`tools/colab/AMDE_V71_DEEP_FEATURE_ARCHITECTURE_INSPECTOR.py\` is a supplemental package/API inspector supplied by the project maintainer and reported as drafted with Gemini 4 Neon High. It is **not** the OMEGA benchmark runner and does not reproduce the 75 OMEGA runs. Its installer uses \`amde-automl==7.1.*\` and can fall back to upgrading to the latest package; it is not a strictly pinned reproducibility script. It also dynamically attempts to invoke discovered zero-argument and one-argument methods. Review the calls before running it outside a disposable Colab session.

## 12. Stabilization and rebenchmark policy

V7.1.0 remains the immutable historical reference. V7.1 Final will be compared using equivalent datasets, splits, baseline versions/configuration, seeds, hardware, metrics and budgets. No improvement percentage, GPU speedup or general SOTA superiority claim will be made until supported by a controlled before/after benchmark. Failed runs, timeouts, fallbacks and negative results will remain part of the public evidence.

## 13. Public artifacts

- [75-row benchmark matrix (CSV)](benchmark_matrix.csv) — row-level scores, timing, RAM, CPU/GPU telemetry and timeout records.
- [Supplemental Colab package/API inspector](../../../tools/colab/AMDE_V71_DEEP_FEATURE_ARCHITECTURE_INSPECTOR.py) — auxiliary inspection utility, not the OMEGA runner.

This publication commits the row-level matrix and the supplemental inspector directly. The original telemetry/API-forensics ZIP was supplied for this audit but is not included in this Git commit. The source commit, package version, hardware, run modes and raw matrix are provided so readers can inspect the available evidence rather than rely on the headline score.
