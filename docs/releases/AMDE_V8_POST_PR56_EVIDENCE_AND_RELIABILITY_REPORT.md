# AMDE V8 — Post-PR #56 Evidence, Adaptive Discovery & Production Reliability Report

**Baseline:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine` @ `73c89c508c99fcfd17e38b52d8aa7fb622601c60` (`main` = `develop`, clean ext4 clone, 0 open PRs).
**Capability counts unchanged (`37` registered — zero invented completion %):** `6 QUALIFIED` / `11 INTEGRATION_TESTED` / `20 UNIT_TESTED` / `0 BLOCKED`. All 6 Domain Packs retain honest `INTEGRATION_TESTED` maturity pending stronger multi-cohort/scale evidence.

---

## 0. Post-PR #56 Verification
- **`main` push CI (`73c89c5`):** `AMDE CI` `51954824709` (`12/12 success`), `AMDE V7.5/V8 Unified Platform CI` `51954824849` (`5/5 success`).
- **`develop` push CI (`73c89c5`):** `AMDE CI` `51954861089` (`12/12 success`); `AMDE V7.5/V8 Unified Platform CI` `51954861145` (`4/5 success`, `V7.5/V8 macos-latest / py3.12` **cancelled** by hosted queue — NOT counted as passed; identical-SHA `main` `51954824849` passed `5/5`).
- **Integrity:** `SHA256SUMS.txt` byte-identical (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`), `verify_v7_5_provenance.py --mode branch` passed (`0` errors, `1259` unchanged, `15` verified deltas), `validate_governance.py --require-failure-records` passed (`0` errors, `fk=OK(18)`), `security_supply_chain_audit.py` passed (`0` AST unsafe, `0` secrets, `44` SBOM components).

---

## 1. Adaptive Conformal Inference for Time-Series (`src/amde_v8/time_series_pack.py`)
Added strictly causal `online_conformal_calibrate(...)` + `ConformalIntervalStep` supporting `split_conformal`, `rolling_conformal`, `aci` (Gibbs & Candès 2021, bounded `alpha_t ∈ [0.005, 0.99]`), and `aci_scaled` (causal EWMA residual-scale normalization), with delayed outcome availability (`feedback_delay`), missing-feedback skipping, block-bootstrap 95% CIs, 4-window coverages, Winkler proper interval score, adaptation delay, and deterministic SHA-256 replay trace. Future-poisoning proof verified bit-for-bit across all 4 policies (`7/7` tests pass).

**Preserved v1:** `evidence/external_timeseries_benchmark_v1.json`. **New v2:** `evidence/external_timeseries_aci_benchmark_v2.json` (nominal `90%`):

| Dataset (`n`, model) | `split_conformal` Cov / Winkler | `rolling_w40` Cov / Winkler | `aci` (`g=0.05`) Cov / Winkler | `aci_scaled` (`g=0.05`) Cov / Winkler | `aci_scaled` (`delay=7`) Cov |
|---|---:|---:|---:|---:|---:|
| `dailybike` (`731`, `lag_ridge`) | `85.71% / 0.346` | `88.39% / 0.355` | `88.84% / 0.371` | **`89.51%`** `/ 0.394` | `89.29%` |
| `realAdExchange3` (`800`, `lag_ridge`) | `79.58% / 1.857` | `87.50% /` **`1.705`** | `88.96% / 1.870` | **`90.42%`** `/ 2.405` | `90.83%` |
| `SKdailyCOVID19` (`280`, `holt_linear`) | `66.46% / 219.49` | `72.67% / 154.68` | `78.88% /` **`108.05`** | **`85.71%`** `/ 180.62` | `80.75%` |
| `wingstop_stock_prices` (`800`, `drift`) | `61.63% / 39.53` | `82.86% / 27.18` | `88.57% /` **`26.77`** | **`89.80%`** `/ 29.76` | `89.59%` |
| Synthetic abrupt shift | `24.06% / 40.68` | `82.19% / 18.02` | **`89.38% / 17.14`** | `89.38% / 25.11` | `89.38%` |
| Synthetic gradual drift | `55.31% / 37.10` | `81.87% / 22.68` | `88.12% /` **`22.36`** | **`89.38%`** `/ 24.51` | `89.69%` |

**Engineering takeaway:** No universal single winner — `aci` delivers better **sharpness / Winkler score** under moderate & abrupt shifts, while `aci_scaled` achieves tighter **coverage fidelity** under severe wave/scale shifts (`SKdailyCOVID19`: `66.5% → 85.7%`, `wingstop`: `61.6% → 89.8%`) at the cost of wider recovery intervals. Bounded `alpha_t` guarantees finite intervals but does not guarantee exact finite-sample coverage on arbitrary non-stationary sequences. Remains **`INTEGRATION_TESTED`**.

---

## 2. Canonical SUSHI & Label-Ranking Evaluation (`src/amde_v8/ranking.py`)
**Defect caught in v1 proxy:** `openml:45734` (`sushi`) stores standardized demographic features in `A1..A126` and true preference ranks in **`L1..L10`** (`1` = best..`10` = worst); v1 mistakenly treated `A1..A10` as item preferences. Added `parse_kamishima_sushi_label_ranking(...)`, `parse_kamishima_sushi3_order(...)`, `ItemPopularityRanker`, `bootstrap_query_ci`, and `evaluate_query_groups_detailed` (`6/6` tests pass).

**Preserved v1 proxy:** `evidence/external_ranking_benchmark_v1.json`. **New v2 canonical:** `evidence/external_ranking_benchmark_v2_canonical.json` (strict respondent-level 5-fold CV, train-only PCA):
- **`sushi` (`openml:45734`, `CC0`, 1,000 users × 10 `L1..L10` items):** `item_popularity` `ndcg@5 = 0.6119` (`[0.5962, 0.6279]`), `pointwise_ridge` `0.6118` (`[0.5959, 0.6288]`), `pairwise_logistic` `0.6077` (`[0.5924, 0.6233]`). `HybridRecommender` RMSE: warm `2.6525` (`0` cold) < user-cold `2.7165` < item-cold `2.9849`.
- **`movies_movielens1m_lr` (`openml:45735`, OpenML tag `CC0`, GroupLens research-only caveat, 260 users × 15 items):** `item_popularity` `ndcg@5 = 0.7044` (`[0.6798, 0.7269]`), `pairwise_logistic` `0.6991`, `pointwise_ridge` `0.6943`.
- **Honest negative finding:** Binary `MRR`/`MAP` saturate (`0.991–0.996`) on full permutations; linear demographic interactions did not beat item popularity under `ndcg@5`, justifying stronger regularized / collaborative / tree-based LTR models before promoting beyond **`INTEGRATION_TESTED`**.

---

## 3. AIM V3 Official License Verification & Family Audit (`evidence/aim_v3_license_and_family_audit_v2.json`)
- Official UCI dataset HTML pages verified **`53/53`** as explicit **`CC-BY-4.0` / `CC0`** (`0` missing, `0` fetch errors).
- Full OpenML catalog cross-check flagged **`27/53`** as exact mirrors already in OpenML; manual family review shows most of the remaining **`26`** are classic OpenML-aliased or sibling families (`Breast Cancer Wisconsin Original/Prognostic/Diagnostic` ↔ `wdbc`, `Letter Recognition` ↔ `letter`, `Page Blocks` ↔ `page-blocks`, `Optdigits`, `Pendigits`, `kr-vs-kp`, `vote`, `glass`, `soybean`, `Musk v1/v2`, `SPECT/SPECTF`).
- Complementary API discovery identified **`8` Zenodo `CC-BY-4.0` leads** (excluding MNIST & simulated drift leaves genuinely post-2024 primary research candidates like `10.5281/zenodo.17598533`, `10.5281/zenodo.14189328`, `10.5281/zenodo.18977156`, `10.5281/zenodo.19344506`) + **`1` Dryad `CC0-1.0` lead**.
- **Shortfall remains `56` (`promoted_to_aim_v3_holdout_now: 0`, `shortfall_closed_now: false`)**; frozen CAL/HOLDOUT splits untouched.

---

## 4. Neural Provider Task-Level FP32 vs Dynamic INT8 (`evidence/neural_task_level_fp32_vs_int8_v2.json`)
Preserves synthetic-input `v1`. Real labeled offline evals (2 CPU threads, `torch.ao.quantization` linear-only INT8 — note deprecation warning toward `torchao` pt2e):

| Provider | Labeled Dataset (License) | FP32 → INT8 Task Metric | Delta | Speedup | Decision |
|---|---|---|---|---|---|
| `mobilenet_v3_small` | Imagenette2-160 (Apache-2.0, `n=200`) | Top-1 `0.66 → 0.67`, Macro-F1 `0.772 → 0.780`, ECE `0.066 → 0.057` | `+1.0 pp` | `1.034×` | Parity, negligible gain |
| `resnet18` | Imagenette2-160 (Apache-2.0, `n=200`) | Top-1 `0.65 → 0.65`, Macro-F1 `0.777 → 0.777`, ECE `0.054 → 0.045` | `0.0 pp` | **`0.940×`** | **Do NOT enable** (slower) |
| `vit_b_16` | Imagenette2-160 (Apache-2.0, `n=100`) | Top-1 `0.77 → 0.74`, Macro-F1 `0.842 → 0.814`, ECE `0.096 → 0.108` | **`-3.0 pp` / `-0.029` F1** | `1.175×` | **Do NOT default-enable** |
| `all-MiniLM-L6-v2` | BEIR SciFact (CC BY 4.0, `150q × 800d`) | NDCG@10 `0.8195 → 0.8095`, R@10 `0.920 → 0.907`, MRR `0.788 → 0.779` | **`-0.010` NDCG@10** | `1.290×` doc | **Opt-in only** |
| `wav2vec2-base-960h` | LibriSpeech dev-clean (CC BY 4.0, `25` utts, `501` words) | WER **`4.79% → 6.19%`** (`24 → 31` errors) | **`+1.40 pp` WER** | `1.191×` | **Do NOT enable** |

---

## 5. V8 Packaging Resolver Matrix (`evidence/packaging_resolver_matrix_v2.json`)
Single canonical `amde-automl` distribution with optional extras recommended for `v8.0.0` (zero dual-distribution file collision; `amde-automl==7.1.1` preserved untouched; nothing published):
- `v7_1_1_default`: **`26`** pkgs (`nvidia-nccl-cu13`, `lightgbm==4.7.0`, `pillow==13.0.0`).
- `v8_minimal_core` / `v8_aim`: **`8`** transitive pkgs (`207.36 MB` installed venv w/ wheel = `9` dists, `19.25 ms` cold import, `112.01 ms` `amde-v8 --help`, zero eager heavy ML, **0** CUDA, **0** `CVE-2026-92786`, **0** `CVE-2026-137940`).
- `v8_signing`: `11` pkgs (0 CUDA / 0 CVEs); `v8_viz`: `19` pkgs (`pillow` CVE); `v8_gbdt`: `26` pkgs (`nvidia-nccl-cu13` + `lightgbm` & `pillow` CVEs); `v8_full_vision`: `39`; `v8_full_audio`: `66`; `v8_full_all_extras`: `86`.

---

## 6. Governance Proposal, Signing & Security (`evidence/governance_ruleset_proposal_v1.json`)
- **No active GitHub rulesets modified.** Exact `main`-only ruleset proposal recorded with all **24** verbatim canonical required check names verified from PR #56 (`AMDE CI` 12, `AIM ULTRA Foundation` 8, `V7.5/V8` 4; keeping `V7.5/V8 macos-latest / py3.12` advisory due to hosted runner queueing), `strict_required_status_checks_policy: true`, `deletion`, `non_fast_forward`, `pull_request` (`required_review_thread_resolution: true`, `0` approvals initially), `bypass_actors: []`.
- **Artifact signing:** Remains `UNSIGNED_SHA256_VERIFIED_ONLY`; OIDC + Sigstore keyless CI ceremony specified (`artifact_signing.py` Ed25519 retained for air-gapped KMS/HSM).
- **Live advisory re-check (2026-12-26):** PyPI latest remains `lightgbm==4.7.0` (`CVE-2026-92786`, no fix) and `pillow==13.0.0` (`CVE-2026-137940`, no fix); legacy root `Cargo.lock` retains `paste==1.0.15` (`RUSTSEC-2024-0436`).

---

## 7. Resource Enforcement (`src/amde_v75/resources.py`)
Fixed `_probe_cgroup_v2()` to walk `/proc/self/cgroup` up to `/sys/fs/cgroup` and added `ResourceControllerV2.build_scoped_memory_command(...)` (wrapping `systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=0`, failing closed when unavailable).
- **Unprivileged host (no scope):** truthfully remains **`MONITORED`** (`memory_limit_enforced: false`).
- **Live delegated cgroup v2 scope (`MemoryMax=64M, MemorySwapMax=0`):** `test_resource_controller_v2_scoped_cgroup_v2_real_enforcement` **PASSED** — reports **`ENFORCED`** (`os_enforced_limit_mb: 64.0`) and verifies real kernel OOM kill (**`RC=137`**) on a 160 MB allocation.
- **Windows:** truthfully remains **`UNSUPPORTED`** until Job Objects backend is implemented and tested.
