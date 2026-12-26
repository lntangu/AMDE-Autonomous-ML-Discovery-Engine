# AMDE V8 — Post-PR55 Evidence, Qualification & Product Maturity Report

**Verified baseline:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine` @ `d8fef5f0feb6b783e4922a737b8eae6eba60fd2e` (`main` = `develop`).
**All 5 post-merge PR #55 CI runs PASSED (`35/35`):**
- `main`: `AMDE CI` `51951676940` (`12/12`), `V7.5/V8` `51951676933` (`5/5`), `Dependency Graph` `51951682740` (`1/1`)
- `develop`: `V7.5/V8` `51951690267` (`5/5`), `AMDE CI` `51951690275` (`12/12`)

**Capability counts (`37` registered — zero invented completion %):**
`6 QUALIFIED` / `11 INTEGRATION_TESTED` / `20 UNIT_TESTED` / `0 BLOCKED` (`classic`: `3Q / 6I / 2U`; `aim`: `3Q / 4U`; `full`: `0Q / 5I / 14U`). All **6** built-in Domain Packs verified bundled inside the `amde_automl-7.1.1` wheel.

---

## 1. Domain Pack External Evaluations (All Evidence Preserved; Honest Maturity Holds)

### A. Time-Series Forecasting (`evidence/external_timeseries_benchmark_v1.json`)
| Dataset | License | `n_steps` | Best Model | Nominal / Empirical Coverage | Width | Pinball (lo / hi) | Finding |
|---|---|---:|---|---|---|---|---|
| `dailybike` (`openml:45102`) | `Public` | `400` | `lag_ridge` | `90%` / **`90.48%`** | `0.274` | `0.0068 / 0.0107` | Well-calibrated under roughly stationary seasonal residuals |
| `realAdExchange3` (`openml:43060`) | `Public` | `400` | `lag_ridge` | `90%` / `79.01%` | `0.907` | `0.0336 / 0.0824` | Under-coverage (`-11 pp`) due to traffic spikes |
| `wingstop_stock_prices` (`openml:42682`) | `CC0` | `400` | `naive` | `90%` / `72.94%` | `15.00` | `1.2105 / 1.4913` | Volatility clustering violates exchangeability |
| `SKdailyCOVID19` (`openml:42770`) | `CC0` | `280` | `holt_linear` | `90%` / **`54.62%`** | `10.20` | `1.1248 / 13.5427` | Severe non-stationary wave shift (`-35 pp`) |

*Qualification decision:* Remains **`INTEGRATION_TESTED`** (NOT promoted to `QUALIFIED`) — motivates **Adaptive Conformal Inference (ACI)** for non-stationary streams.

### B. Ranking & Recommendation (`evidence/external_ranking_benchmark_v1.json`)
- Dataset: `sushi` (`openml:45734`, `CC0`, `5000×136`, proxy 10-column extraction pending canonical Kamishima item-ranking parser).
- `pointwise_ridge`: `ndcg@5 = 0.5327`, `map@5 = 0.6933`, `mrr = 0.7208`.
- `pairwise_logistic`: `ndcg@5 = 0.4084`, **`map@5 = 0.8873`**, **`mrr = 1.0000`**.
- `HybridRecommender`: `warm_cold_count = 0`, `cold_item_count = 200`, `cold_user_count = 200`, `cold_user_ndcg@5 = 0.6810`.
*Qualification decision:* Remains **`INTEGRATION_TESTED`** pending canonical LTR/MovieLens dataset (TLS issuer verification blocked MovieLens HTTPS; TLS was NOT bypassed).

### C. Survival Analysis Extension (`evidence/external_survival_benchmark_v2_ext.json`, `medical_validity_claim: false`)
Preserves `v1` (`veteran:46166`, `lung:46162`, `whas:46169`) untouched. Total **`7/7` real public right-censored datasets beat Kaplan-Meier on both C-index and IPCW IBS**:
| Dataset | License | `n` | Censor % | `cox_ph_l2` C / IBS | `weibull_aft` C / IBS | `cox_aft_blend` C / IBS | KM C / IBS |
|---|---|---:|---:|---|---|---|---|
| `mgus` (`openml:46163`) | `Publicly available` | `176` | `6.25%` | `0.6989 / 0.1704` | `0.6977 / 0.1695` | **`0.6990 / 0.1695`** | `0.5000 / 0.2113` |
| `pbc` (`openml:524`, competing `2=death`, `case_number` dropped) | `Public` | `418` | `61.48%` | `0.8246 / 0.1134` | `0.8241 /` **`0.1096`** | **`0.8247`** `/ 0.1109` | `0.5000 / 0.1707` |
| `aids.id` (`openml:46130`) | `Publicly available` | `467` | `59.74%` | `0.7027 / 0.1372` | **`0.7061 / 0.1346`** | `0.7046 / 0.1356` | `0.5000 / 0.1499` |
| `kidney` (`openml:553`, `patient`/`frailty` dropped) | `Public` | `76` | `23.68%` | **`0.6686`** `/ 0.2039` | `0.6642 / 0.2039` | `0.6676 /` **`0.2031`** | `0.5000 / 0.2253` |

*Methodological note:* Separate-dataset evaluations only — **NOT** cross-cohort LOCO (incompatible features/endpoints). `kidney` retains paired-catheter caveat. Remains **`INTEGRATION_TESTED`** with `medical_validity_claim: false`.

---

## 2. AIM V3 Non-OpenML UCI Curation (`evidence/aim_v3_uci_curated_manifest_v1.json`)
- Scanned live catalog (`690` datasets); excluded `2` exact name overlaps + `50` banned/synthetic/non-tabular tokens.
- Probed `/api/dataset?id=<id>` for first `100` eligible entries (`0` fetch errors; `538` remaining unprobed): `20` non-tabular, `22` size out of range, `5` missing `data_url` → **`53` promising tabular candidates with `data_url` & DOI**.
- **Critical honesty gate:** UCI JSON API **omits the `license` field** (`license_verified_metadata_count = 0`; `api_license_missing_needs_page_check = 53`). **Shortfall remains `56` families** — zero datasets promoted until HTML/DOI license terms, raw SHA-256, and cross-portal OpenML V1+V2+V3 deduplication are independently verified.

---

## 3. FULL Neural FP32 vs Dynamic INT8 (`evidence/neural_fp32_vs_int8_eval_v1.json`, `2` CPU threads)
| Provider | FP32 ms | INT8 ms | Speedup | Cosine vs FP32 | Recommendation |
|---|---:|---:|---:|---:|---|
| `all-MiniLM-L6-v2` (batch=4) | `40.37` | **`24.69`** | **`1.635×`** | `0.9259` | Evaluate labeled retrieval recall before enabling |
| `vit_b_16` (`37` Linear, `1` Conv2d) | `981.08` | **`628.04`** | **`1.562×`** | **`0.9889`** | Strong candidate for optional INT8 |
| `wav2vec2-base-960h` (2×1s) | `351.87` | **`259.51`** | **`1.356×`** | `0.8741` | Do NOT enable without real speech WER check |
| `mobilenet_v3_small` (`2` Linear, `52` Conv2d) | `36.53` | `34.47` | `1.060×` | `0.9994` | Negligible gain (Conv2d dominates) |
| `resnet18` (`1` Linear, `20` Conv2d) | `199.92` | `216.91` | **`0.922×`** | `0.9998` | Do NOT enable dynamic INT8 (slower!) |

*Scope note:* Synthetic tensor inputs only (NOT labeled accuracy/WER). PyTorch 2.14/2.16 warns `torch.ao.quantization` is deprecated in favor of `torchao` pt2e API.

---

## 4. Packaging Dependency Graph & Safe Future Split (`evidence/packaging_dependency_graph_v1.json`)
- **Default `pip install amde-automl==7.1.1`:** resolves **`26` packages**, including **`nvidia-nccl-cu13==2.32.7`** (large CUDA runtime via `xgboost`!), **`lightgbm==4.7.0`** (`CVE-2026-92786`), **`pillow==13.0.0`** (`CVE-2026-137940` via `matplotlib`), `catboost`, `xgboost`, `plotly`, `graphviz`, `matplotlib`, `pandas`.
- **Minimal core (`psutil`, `numpy`, `scipy`, `scikit-learn`):** resolves ONLY **`8` transitive packages** (`+ amde-automl = 9` dists) — eliminates **both** `CVE-2026-92786` and `CVE-2026-137940` and `nvidia-nccl-cu13` from Classic!
- **Safe major-release migration plan (avoiding dual-distribution file overwrite):**
  - Keep `amde-automl==7.1.x` unchanged for backwards compatibility.
  - In `v8.0.0`, move `lightgbm`/`xgboost`/`catboost`/`pandas`/`matplotlib` into optional extras (`[gbdt]`, `[viz]`, `[v7-compat]`) on the **single** `amde-automl` distribution (recommended over two distributions owning `src/amde_v8/`). Optionally publish a meta-package `amde-v8-classic` (`dependencies = ["amde-automl==8.0.0"]`) with zero overlapping files!

---

## 5. Artifact Signing, Resource Enforcement & Governance Ruleset Gap Audit

### Artifact Signing (`src/amde_v8/artifact_signing.py`)
- Production artifacts remain **`UNSIGNED_SHA256_VERIFIED_ONLY`**.
- Recommended CI signing architecture: **GitHub Actions OIDC + Sigstore (`cosign` / `sigstore-python`)** for keyless provenance-bound wheel/SBOM signing (preferred over long-lived static Ed25519 private keys in repo secrets); retain `amde_v8.artifact_signing` Ed25519 envelopes for air-gapped/offline environments with external KMS/HSM key custody and rotation (`key_id` already embedded). Never store private keys in Git or print them in logs.

### Resource Enforcement (`ResourceControllerV2`)
- Truthful current status: Linux/WSL2 unprivileged **`MONITORED`** (`memory_limit_enforced: false`); Windows CI **`UNSUPPORTED`**.
- Native enforcement roadmap: (a) delegated **cgroup v2** (`memory.max`, `cpu.max`) inside systemd user slice / container supervisor on Linux; (b) **Windows Job Objects** (`JOB_OBJECT_LIMIT_PROCESS_MEMORY`, `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) via `ctypes` / Rust helper on Windows — keeping fail-closed `HardMemoryEnforcementUnavailableError` whenever `require_hard_limit=True` and backend is unavailable.

### GitHub Rulesets Gap Audit (`evidence/governance_ruleset_audit_v1.json`) — **No Rulesets Modified**
| Ruleset | Branches | Enforces PR? | Required Status Checks? | Bypass Actors | Gap |
|---|---|---|---|---|---|
| `30495101` (`unified-five-branch-protection`) | `main`, `develop`, `experiment`, `docs`, `failure-knowledge` | **NO** | **NO** | `[]` | **CRITICAL:** `main` only blocks deletion/force-push; CI checks are advisory, NOT merge-blocking! |
| `30416979` (`release-amde-automl-protection`) | `release-amde-automl` | YES (`0` approvals, thread res) | YES (`7` legacy contexts) | `[]` | Uses legacy `Rust ACR & Native Wheel` names; does not cover `main` |
| `30416981` (`amde-v7-5-foundation-protection`) | `amde/v7.5-foundation` | NO | NO | `[]` | Anchor deletion/non-FF protection |
| `26504880` (`AMDE`) | `[]` (empty!) | NO | NO | `[]` | Copilot code review; empty ref include list |
| Legacy `branches/main/protection` | `main` | — | — | — | `HTTP 404` (not configured) |

*Recommended (requires explicit user authorization):* add a dedicated `main`-only ruleset requiring `pull_request` + current canonical check contexts (`test (ubuntu-22.04, 3.12)`, `test (windows-2022, 3.12)`, `Clean Wheel Build and Installation Smoke Test`, `Notebook Headless Execution Smoke Test`, `AIM ULTRA (ubuntu-22.04, py3.12)`, `AIM ULTRA (windows-2022, py3.12)`, `V7.5/V8 ubuntu-latest / py3.12`, `V7.5/V8 windows-latest / py3.12`; keep `macos-latest` advisory until hosted queue reliability improves).
