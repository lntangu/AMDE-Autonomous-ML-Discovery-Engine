# AMDE V8.0.0 — Independent Track-A AutoML Benchmark Publication & Findings

> **Publication Scope:** Factual companion announcement for the published AMDE V8.0.0 software release ([`v8.0.0`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.0)) and its separately tagged Track-A benchmark evidence package ([`v8.0.0-track-a-benchmark`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.0-track-a-benchmark)). **Not peer-reviewed. Not an official AMLB or TabArena leaderboard placement.**

---

## 1. Software Release Summary (`v8.0.0`)

- **Tag / Commit:** `v8.0.0` (`8dde48c3fdacf83e0244e15addf139a51f89decc`), published `2026-12-28T04:09:15Z`.
- **Signing:** `KEYLESS_SIGSTORE_OIDC_VERIFIED` (`sigstore 3.6.7`, GitHub Actions run `52221706947`; Rekor transparency log entries `4609126235`, `4609126471`, `4609126626`, `4609126897`). All 4 bundles (`wheel`, `sdist`, `amde_v8_sbom.cdx.json`, `SHA256SUMS.txt`) were independently re-verified via `sigstore verify identity` against `refs/tags/v8.0.0` (`2026-12-29`). *(Note: the Git tag object itself is unsigned; signatures cover the release assets and checksum manifest.)*
- **Distribution Channel:** GitHub Releases only. Live PyPI `amde-automl` remains at `7.1.1`.
- **Edition Qualification & Security:**
  - **`[v8-classic]` (GA, Security-Clean):** `numpy`, `scikit-learn`, `psutil`; `0` advisories under `pip-audit 2.10.1` (independently verified on fresh clean install); zero eager `aim_ultra`, GBDT, Pillow, or GPU imports.
  - **`[v8-aim]` (GA, Security-Clean):** `psutil`; scientific/algorithm discovery + lazy AMF `4.0.0` bridge. *(Distinct from the independent `AIM ULTRA` workstream, which is outside this release scope.)*
  - **`[v8-full]` (GA Core / Optional Extras Restricted):** Core clean (`numpy`, `scikit-learn`, `scipy`, `psutil`). Optional `[gbdt]`/`[v7-compat]`/`[all]` pull `lightgbm==4.7.0` (`CVE-2026-92786`, no upstream fix as of `2026-12-29`) and optional `[anmc-vision]` pulls `pillow==13.0.0` (`CVE-2026-137940`, no upstream fix as of `2026-12-29`; mitigated in AMDE's `load_image_rgb_safe`).
  - **Rust Audit (`cargo-audit 0.23.0`):** `amde_v75_core` `0` vulnerabilities / `0` warnings; legacy ACR `0` vulnerabilities / `1` unmaintained crate warning (`paste 1.0.15`, `RUSTSEC-2024-0436`).
- **Subsequent Maintenance on `main`:** PR #69 (`35f4f56`, `v8.0.1` hardening & CycloneDX cleanup) is merged on `main` and **untagged**.

---

## 2. Benchmark Design (`AMDE-V8-AMLB-NonLocked-TrackA-v2`)

- **Tag / Commit:** `v8.0.0-track-a-benchmark` (`349ac6dd88c29fd156ab1e0fc06b94a59b85f2c8`, PR #68).
- **Cohort:** `31` public OpenML tasks (`12` binary, `7` multiclass, `12` regression) derived from OpenML AutoML Benchmark suites (`s/271`, `s/269`) with **`0` `P-HOLDOUT-LOCKED` overlap** (`BENCHMARK_TASKS.json` SHA-256: `a30a90b196011b80ff2dae20924431f29332aab75c6546112ad8d58f30aa5f89`). OpenML official outer CV folds `0, 1, 2` (`93` task-folds per system; `837` total fold-runs).
- **Systems Evaluated (`9`):** `amde_v8_automl` (`amde_automl==8.0.0[v7-compat]`, pure Python), `amde_v7_1_1` (`amde-automl==7.1.1` + `amde-v7-native==7.1.1`), `autogluon_tabular`, `flaml`, `lightautoml`, `mljar_supervised`, `tpot`, and reference estimators `sklearn_hgb`, `sklearn_rf`. (`gama==23.0.0.post1` recorded `NOT_COMPATIBLE_WITH_PY312`.)
- **Resource Allocation (Container-Enforced):** Docker `python:3.12-slim` (`sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76`), `2` vCPU (`cpu.max="200000 100000"`), `2 GiB` hard RAM (`2147483648`), `0` swap, `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=""`, `--network=none`, `60s` per-fold nominal budget. Verified `9/9` via `env_*.json`.
- **Statistical Procedure:** Clustered per-task means across folds `0, 1, 2`, exact two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction (`alpha=0.05`, `m=8`), and `10,000`-resample paired percentile bootstrap CI95.
- **OpenML Submission:** `NOT_SUBMITTED_NO_AUTH` (no OpenML API credentials configured).

---

## 3. Measured Results (`837` Fold-Runs: `827 OK`, `10 ERROR`, `0 OOM`)

All comparisons below use `amde_v8_automl` as the reference (`Adv > 0` means `amde_v8_automl` scored better).

### Binary Classification — Primary `roc_auc` (`n=12`, Holm `m=8`)
| Contender | AMDE V8.0.0 Mean | Contender Mean | Ref Adv (CI95) | W/T/L | `p_holm` | Verdict |
|---|---:|---:|---|---:|---:|---|
| `amde_v7_1_1` | 0.9022 | 0.9069 | -0.0047 [-0.0139, +0.0004] | 2/3/7 | 1.0000 | `COMPETITIVE_PARITY` |
| `autogluon_tabular` | 0.9022 | 0.9117 | -0.0095 [-0.0226, +0.0009] | 3/0/9 | 0.6460 | `COMPETITIVE_PARITY` |
| `flaml` | 0.9022 | 0.9045 | -0.0023 [-0.0149, +0.0076] | 6/0/6 | 1.0000 | `COMPETITIVE_PARITY` |
| `lightautoml` | 0.9022 | 0.9130 | -0.0108 [-0.0267, -0.0002] | 3/0/9 | 0.3398 | `INCONCLUSIVE` |
| `mljar_supervised` | 0.9022 | 0.9071 | -0.0049 [-0.0151, +0.0036] | 3/1/8 | 1.0000 | `COMPETITIVE_PARITY` |
| `sklearn_hgb` | 0.9022 | 0.9006 | +0.0017 [-0.0155, +0.0169] | 5/0/7 | 1.0000 | `COMPETITIVE_PARITY` |
| `sklearn_rf` | 0.9022 | 0.9005 | +0.0017 [-0.0136, +0.0162] | 7/0/5 | 1.0000 | `COMPETITIVE_PARITY` |
| `tpot` | 0.9022 | 0.8971 | +0.0051 [-0.0022, +0.0131] | 9/0/3 | 1.0000 | `COMPETITIVE_PARITY` |

### Binary Classification — Secondary `balanced_accuracy` (Metric Optimized by `AMDEClassifier`, `n=12`)
- `amde_v8_automl` (`0.8265`) vs `mljar_supervised` (`0.8124`): `+0.0141 [+0.0059, +0.0242]`, `12/0/0`, `p_holm=0.0039` (**`SUPERIOR`**).
- `amde_v8_automl` (`0.8265`) vs `tpot` (`0.7890`): `+0.0375 [+0.0221, +0.0536]`, `11/0/1`, `p_holm=0.0103` (**`SUPERIOR`**).
- All other binary `balanced_accuracy` comparisons (`amde_v7_1_1` `0.8299`, `autogluon_tabular` `0.8239`, `flaml` `0.8136`, `sklearn_hgb` `0.8221`, `sklearn_rf` `0.8179`) are `COMPETITIVE_PARITY`; `lightautoml` (`0.8062`) is `INCONCLUSIVE` (`p_holm=0.2051`).

### Multiclass Classification — Primary `log_loss` (`n=7`, **Underpowered**)
- At `n=7` and `m=8`, the minimum achievable exact two-sided Wilcoxon `p_holm` is **`0.1250 > 0.05`** (`INCONCLUSIVE_UNDERPOWERED` for all `8` pairs). Numerically, `amde_v8_automl` averaged `0.7817` vs `autogluon_tabular` `0.7054` (`0/0/7`), `lightautoml` `0.7215` (`2/0/5`), `flaml` `0.7339` (`2/0/5`), `mljar_supervised` `0.7583` (`4/0/3`), `amde_v7_1_1` `0.7795` (`4/0/3`), `sklearn_hgb` `0.9228` (`6/0/1`), `sklearn_rf` `1.3119` (`5/0/2`), and `tpot` `2.9450` (`6/0/1`; `log_loss` spiked to `13.3734` on `tid=359970` fold `1`).

### Regression — Primary `rmse` (`n=12`, and `n=11` excl. `Brazilian_houses`)
- Full `n=12` Holm-adjusted comparisons vs all `8` contenders returned `COMPETITIVE_PARITY` (`p_holm >= 0.2612`). Heavy outlier variance from `Brazilian_houses` (`tid=359938`) dominated raw means (`mljar_supervised` `8034351.2099`, `autogluon_tabular` `373.8305`, `flaml` `293.9211`, `amde_v8_automl` `233.7881`, `lightautoml` `9.9682`).
- Excluding `Brazilian_houses` (`n=11`): `amde_v8_automl` (`9.8979`) showed sensitivity-level advantages vs `tpot` (`14.9405`, `11/0/0`, `p_holm=0.0078`) and `sklearn_hgb` (`10.1337`, `10/0/1`, `p_holm=0.0205`), and remained statistically indistinguishable from `amde_v7_1_1` (`9.9064`), `autogluon_tabular` (`9.9230`), `flaml` (`9.9538`), `mljar_supervised` (`9.9946`), and `lightautoml` (`10.2043`).
- On scale-invariant `r2` (`n=12`), `amde_v8_automl` outperformed `sklearn_hgb` (`+0.1080 [+0.0057, +0.3062]`, `p_holm=0.0391`, `SUPERIOR`).

### Completion, Fit Time, Inference Latency & Memory
| System | Completed | Median Fit (s) | Over 60s | Median Batch Pred (ms) | `RUSAGE_SELF` Median / Max (MiB) | Container `memory.peak` Max (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `amde_v8_automl` | 93/93 (100.0%) | 48.319 | 10/93 | 31.408 | 337.51 / 471.27 | 667.68 |
| `amde_v7_1_1` | 93/93 (100.0%) | 47.650 | 4/93 | 24.208 | 341.14 / 474.86 | 695.32 |
| `autogluon_tabular` | 93/93 (100.0%) | 13.649 | 19/93 | 102.201 | 439.59 / 1517.52 | 2048.00 |
| `flaml` | 93/93 (100.0%) | 60.612 | 93/93 | 18.562 | 316.43 / 1150.56 | 1062.91 |
| `lightautoml` | 93/93 (100.0%) | 42.939 | 4/93 | 137.965 | 719.82 / 930.80 | 1231.17 |
| `mljar_supervised` | 93/93 (100.0%) | 24.775 | 3/93 | 59.530 | 537.02 / 672.55 | 1055.90 |
| `sklearn_hgb` | 93/93 (100.0%) | 0.377 | 0/93 | 2.796 | 248.44 / 279.19 | 223.91 |
| `sklearn_rf` | 93/93 (100.0%) | 0.979 | 0/93 | 43.004 | 299.08 / 1666.00 | 1611.96 |
| `tpot` | 83/93 (89.2%) | 73.571 | 83/83 | 10.883 | 383.93 / 417.73 | 1182.99 |

---

## 4. Mandatory Limitations & Audit Disclosures

1. **`F-BENCH-01` (Memory Watermark Withdrawal):** Container-lifetime monotonic `cgroup memory.peak` is **not** per-fold Peak RSS; an earlier `11.6%` RAM-reduction claim vs V7.1.1 is withdrawn. Per-process `RUSAGE_SELF` medians differ by `3.63 MiB` (`337.51` vs `341.14 MiB`).
2. **`F-BENCH-02` (Benchmarked AMDE Code Path):** `amde_v8_automl` tested pure-Python `amde_automl==8.0.0[v7-compat]` (`AMDEClassifier`/`AMDERegressor`, zero compiled binaries), **not** V8's `AdaptiveDiscoveryEngine`, ANMC specialists (`anmc_mode="off"` default), or Rust `amde_v75_core`. It achieved statistical parity with `amde_v7_1_1` (`p_holm=1.0` across all 3 task types; `36/93` identical primary values).
3. **`F-BENCH-03` (Objective Mismatch & Budget Parity):** `AMDEClassifier` lacks native `roc_auc`/`log_loss` training objectives; `mljar_supervised` used `mode='Explain'` (`<=60s`); `autogluon_tabular` used default `medium_quality`; `tpot` used `search_space='linear'` and exceeded `60s` on `83/83` completed folds (`10/93` errors); `flaml` exceeded `60s` on `93/93` folds.
4. **`F-REPRO-01` (Wall-Clock Nondeterminism):** In `rerun5` (`52245557498`), `amde_v8_automl` reproduced `0/5` identical model sizes, `1/5` all-metrics exact, and `2/5` primary exact (`boston` RMSE `+18.15%`, `ilpd` `balanced_accuracy` `-12.0 pp`, `space_ga` model size `10.7x`), vs `5/5` exact for `autogluon_tabular`, `sklearn_hgb`, and `sklearn_rf`. Planned fix: opt-in fixed-eval deterministic mode in V8.1.
5. **Version & Host Heterogeneity:** Container dependency versions varied slightly across contenders (`scikit-learn` `1.7.2` / `1.9.1` / `1.10.0`, `pandas` `2.3.3` / `3.1.2`, `xgboost` `2.1.4` / `3.5.0`), and GitHub-hosted AWS/Azure CPU models varied (`provenance/host_info_summary.json`).
6. **External Channels Pending:** PyPI `amde-automl` remains `7.1.1`; OpenML run/study upload was not completed (`OPENML_CONFIG_EXISTS=NO`); `medical_validity_status: NOT_ESTABLISHED`.

---

## 5. Reproduction & Verification

```bash
# 1. Verify published V8.0.0 software release & Sigstore bundles
gh release download v8.0.0 --repo lntangu/AMDE-Autonomous-ML-Discovery-Engine
sha256sum -c SHA256SUMS.txt
python -m sigstore verify identity \
  --bundle amde_automl-8.0.0-py3-none-any.whl.sigstore.json \
  --cert-identity "https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/.github/workflows/v8-supply-chain-sign-prototype.yml@refs/tags/v8.0.0" \
  --cert-oidc-issuer "https://token.actions.githubusercontent.com" \
  amde_automl-8.0.0-py3-none-any.whl

# 2. Verify Track-A benchmark checksums (from tag v8.0.0-track-a-benchmark)
git clone --branch v8.0.0-track-a-benchmark --depth 1 \
  https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git amde-track-a
cd amde-track-a/benchmarks/v8_track_a/results && sha256sum -c SHA256SUMS_TRACK_A.txt
```

Full evidence: [AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md](../../benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md), [BENCHMARK_STATISTICAL_REPORT.md](../../benchmarks/v8_track_a/results/BENCHMARK_STATISTICAL_REPORT.md), [BENCHMARK_INDEPENDENT_AUDIT.md](../../benchmarks/v8_track_a/results/BENCHMARK_INDEPENDENT_AUDIT.md), [BENCHMARK_INDEPENDENT_RED_TEAM_REVIEW.md](../../benchmarks/v8_track_a/results/BENCHMARK_INDEPENDENT_RED_TEAM_REVIEW.md), and [RERUN5_REPRODUCIBILITY_AUDIT.md](../../benchmarks/v8_track_a/results/RERUN5_REPRODUCIBILITY_AUDIT.md).
