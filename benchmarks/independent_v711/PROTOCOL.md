# AMDE V7.1.1 Independent Comprehensive Benchmark

Status: **Scaffold / preregistration draft — NOT YET EXECUTED**
Target artifact: immutable AMDE V7.1.1 release commit `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`.

## Purpose

Independently characterize the supported V7.1.1 surface. This suite is designed to report strengths, failures, unsupported features, uncertainty, and resource costs. It is not an AMDE-vs-world superiority claim and must never tune AMDE against sealed evaluation data.

## Governance

- Install exact `amde-automl==7.1.1` and, only for native-specific lanes, exact `amde-v7-native==7.1.1`.
- Record wheel hashes, Python/platform/dependency versions, CPU/GPU identity, thread limits, environment variables, command line, source commit, dataset hashes, seeds, and raw artifacts.
- Keep development/calibration data separate from sealed evaluation data. Never expose sealed labels to the system under test.
- Compare baselines under identical train/test partitions, hardware, wall-clock and memory limits. Record per-method failures and timeouts; never silently drop them.
- Pre-register metrics, primary endpoints, exclusions, seeds, and statistical tests before confirmatory runs.
- Report confidence intervals and paired tests where assumptions permit; adjust multiple comparisons (e.g. Holm). If sample size/power is inadequate, label results exploratory or inconclusive.
- Do not combine unrelated task families into one opaque score. Publish per-domain scorecards and any aggregate only with explicit normalization and sensitivity analysis.
- Do not modify the immutable release or the running GC2 campaign. All work stays on this research branch.

## Coverage matrix

| Domain | Required lanes | Status |
|---|---|---|
| Estimator/API correctness | sklearn clone/check_estimator, fit/predict/proba, classes, shapes, set_params, Pipeline, CV, serialization | Planned |
| Classification | binary, multiclass, rare classes, imbalance, noisy labels, small/medium/large, wide | Planned |
| Regression | linear/nonlinear, constant target, heteroscedastic noise, outliers, extreme scales | Planned |
| Data quality | missingness MCAR/MAR-like, duplicates, mixed types, categorical, malformed values, sparse rejection | Planned |
| Generalization | IID, group, temporal, covariate shift, label shift, OOD | Planned |
| AutoML/search | fixed budgets, search convergence, candidate diversity, reproducibility, Pareto behavior | Planned |
| Efficiency | wall time, CPU, peak RSS, scaling, budget compliance, throughput | Planned |
| Reliability | repeatability, repeated fit, interruption/restart, cleanup, artifact integrity | Planned |
| Native integrity | Python/Rust parity, AlgIR/E-Graph contracts, C99 boundaries, ABI/wheel matrix | Planned |
| Security | hostile serialized inputs, path/symlink traversal, archive limits, malformed JSON, resource caps, dependency/SBOM audit | Planned; isolated harness only |
| Platform matrix | Linux/Windows; Python 3.10–3.14; native wheel availability; macOS claims only if supported artifacts exist | Planned |

## Execution phases

1. **Phase 0 — harness and inventory:** freeze claims, capabilities, dependencies, dataset generators, provenance and report schema.
2. **Phase 1 — functional and deterministic smoke:** small offline tests, no external downloads.
3. **Phase 2 — breadth:** all supported tabular task families and controlled corruptions.
4. **Phase 3 — comparative performance:** preregistered baselines and equal budgets.
5. **Phase 4 — adversarial/security:** isolated, bounded, non-networked test processes; no destructive tests on developer machines.
6. **Phase 5 — confirmatory replication:** independent clean environment, sealed seeds/data, repeated runs and statistical analysis.
7. **Phase 6 — publication:** release exact artifacts, limitations, failures, environment lock, hashes, and reproduction instructions.

## Publication gate

No "best", "SOTA", "world-leading", or superiority wording unless a preregistered, adequately powered, independent comparative analysis supports that exact claim. A passing test suite is not proof of model quality or security. The initial smoke runner is not the comprehensive benchmark and its results must be labeled **SMOKE / EXPLORATORY**.
