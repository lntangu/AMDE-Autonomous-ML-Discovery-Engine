# VCFE v1 Forensic Revalidation & Statistical/Metric Audit (G16 / G18)

**Audit Date:** 2026-12-19 (UTC+07:00)  
**Historical Evidence Commit:** `879f98456914bb691ff4028d29f43d28d5db3e2c`  
**Exact Evaluation Source Commit:** `604804e97978981cf78812a4441db91cefe3661a`  
**Audit Scope:** Read-only reconstruction of persisted VCFE v1 evidence (`docs/research/vcfe_evidence/`), Git history, source code (`src/amde/aim_ultra/vcfe/`, `scripts/aim_ultra/run_vcfe_blind_eval.py`, `src/amde/research/statistics.py`). **The v1 blind holdout was NOT reopened and NO v1 artifact was modified.**  
**Independence Label:** Internal forensic audit (NOT a substitute for G17 external independent review).

---

## 1. Verified Repository State & Protected Baselines (G16)

| Reference | Expected | Observed | Match |
|---|---|---|---|
| Active worktree | `C:\Users\Admin\Downloads\amde-aim-ultra` | `C:\Users\Admin\Downloads\amde-aim-ultra` | YES |
| Branch / HEAD | `research/aim-ultra-foundation` / `879f984...` | `879f98456914bb691ff4028d29f43d28d5db3e2c` | YES |
| Remote HEAD (`origin/research/aim-ultra-foundation`) | `879f984...` | `879f98456914bb691ff4028d29f43d28d5db3e2c` | YES |
| Tag `v7.1.1` object / commit | `4ea46e6...` / `7b033ec...` | `4ea46e661f33b83a02b93173a3447ea8b40d80e6` / `7b033ec7e48f44dcb48f5de8e227ae3a91621c46` | YES |
| AIM V3 (`feat/aim-zero-v3`) | `94ea47f...` | `94ea47f358a4e8f5418e688e8411693da19919e4` | YES |
| Original dirty repo (`AMDE_Autonomous_ML_Discovery_Engine`) | `05cda25...` (25 lines) | `05cda2582ca30300db63b6abd3bb2dc3739e3219` (`25` lines) | YES |
| CI `AIM ULTRA Foundation` run `50500693073` (`879f984`) | `success` | `completed / success` (4/4 jobs) | YES |
| Legacy `AMDE CI` run `50499610126` (`820898d`) | pre-existing failure pattern | `completed / failure` (matches `faed1e5` `50492150933`) | YES |

---

## 2. Chronology, Code Identity & Cryptographic Evidence Chain (G16)

1. **Preregistration preceded evaluation:**
   - `e77b82318460b54cb2342f258f28c8e4316e0377` (`2026-12-19T21:38:12+07:00`): committed `VCFE_LITERATURE_AND_PROBLEM.md`, `VCFE_BLIND_BENCHMARK_DESIGN.md`, `VCFE_PREREGISTRATION.md`.
   - `fdf1ad8cf816548f3d2a669e4e82a14fae9f8003` (`2026-12-19T21:42:11+07:00`): committed VCFE v1 code & tests.
   - `604804e97978981cf78812a4441db91cefe3661a` (`2026-12-19T21:42:43+07:00`): fixed runner import/key names.
   - Holdout ledger timestamps: `2026-12-19T14:44:00Z` to `14:44:20Z` (`21:44:00+07:00`–`21:44:20+07:00`) — **~6 min after preregistration commit and ~1.3 min after `604804e`**.
2. **Code/evidence identity:** `git diff 604804e HEAD -- src/amde/aim_ultra/vcfe scripts/aim_ultra/run_vcfe_blind_eval.py docs/research/VCFE_*.md` returned **0 lines** (`exit=0`). Current files are byte-identical to `604804e`.
3. **Preregistration hash:** Disk bytes (`4638` bytes, LF-only, no CRLF), `vcfe_blind_eval_summary.json`, and `replay_manifest.json` all match:
   `372205072ac1707953838deb4edadbbcf7c94a498ba28c19188eb5f90a9f5274`.
4. **Evidence manifest (`SHA256SUMS.txt`):** All 4 persisted files match on disk:
   - `replay_manifest.json`: `b341bf0aeff1f34be782a17e14214f54790dd5b245959bc1d467c5e334c0c66b` (**warning: CRLF line endings**)
   - `vcfe_blind_eval_summary.json`: `7cb05edbb078f8d95c503bd5828adfabfbb22ccb01e8d9df71fce05c6665b11e` (LF)
   - `vcfe_event_ledger.anchor.json`: `773ede45f4e55ee9673d455111b66ba18d539e5d06253a824e68d8b0eef927ff` (LF)
   - `vcfe_event_ledger.jsonl`: `3f02c13723f356d6fb26f06b1afaadc1602dbd83dc1a892a1a1e8b716476b753` (LF)
   - Note: `SHA256SUMS.txt` itself also has CRLF; cross-platform checkouts normalizing CRLF→LF will alter `replay_manifest.json`'s digest (must use `newline="\n"` in v2).
5. **Append-only ledger integrity:** `AppendOnlyEventLedger.verify_chain(require_anchor=True)` returned:
   `valid=True`, `anchor_verified=True`, `count=183`, `head_sha256=1987fddc40762e633805543e799f389ec65be0254852007b5ec76e6aefe299ac` (matches summary). `seq` contiguous `1..183`, `183` unique `case_token`s, `183` unique `artifact_sha256` digests, `actor_role=['VERIFIER']`, `event_type=['VCFE_CERTIFICATE_ISSUED']`.

---

## 3. Reproducibility & Forensic Limitations Found (G16)

1. **`[HIGH — Auditability]` Ephemeral `ArtifactStore`:** `run_vcfe_blind_eval.py` wrote all 183 certificate JSON blobs into a `TemporaryDirectory` deleted at process exit. Only hashes remain in `vcfe_event_ledger.jsonl`; replay strictly from persisted files is impossible without re-running code.
2. **`[MEDIUM — Custody Proof]` Ephemeral `SealedHoldoutVault`:** `vault_audit_actions=["SEAL","ACCESS_GRANTED"]` and `vault_remaining_quota_after_eval=0` are self-reported inside `vcfe_blind_eval_summary.json`; the signed `.sealed_access.json` file was deleted with the temp dir.
3. **`[MEDIUM — Secondary Analysis]` Missing per-case / per-family raw outcomes:** `vcfe_blind_eval_summary.json` omits per-family ECA arrays and per-case predictions, preventing post-hoc leave-one-family-out sensitivity, exact H4/H5 endpoint tests, or paired CIs vs `majority_prior`/`random_prior` from persisted artifacts alone.
4. **`[LOW — Replay Manifest]`** `replay_manifest.json` omits `PYTHONPATH=src`, thread-cap env vars, hardcoded salts (`vcfe-dev-salt-v1`, `vcfe-blind-salt-v1`), and exact `numpy` version.
5. **`[LOW — CRLF]`** `replay_manifest.json` and `SHA256SUMS.txt` were written with CRLF on Windows.

---

## 4. Statistical & Preregistration Discrepancy Audit (G18)

### 4.1 Discrepancies between `VCFE_PREREGISTRATION.md` and `eval.py`

| ID | Issue | Severity | Exact Verification |
|---|---|---|---|
| **S1** | Missing `majority_prior` and `random_prior` in `primary_comps` | **HIGH** | Threshold #3 requires beating `symptom_heuristic`, `majority_prior`, and `random_prior` (Holm `p <= 0.05`, CI low `> 0`), yet `eval.py:223-232` omits both priors (`m=6` instead of `m=8`). Exploratory point deltas: `+0.4173` (vs majority), `+0.4601` (vs random); CI/`p` cannot be reconstructed without reopening v1 holdout. |
| **S2** | **H4 endpoint mismatch** | **HIGH** | `VCFE_PREREGISTRATION.md:13` claims `vcfe_mvi` vs `vcfe_no_abstention` *"reduces false-confidence rate and improves `NON_IDENTIFIABLE` accuracy"*. `eval.py:237` tested overall family `ECA` (`+0.1193`, `p_holm=0.00293`). Actual `false_confidence_rate` is **identical (`0.071038` vs `0.071038`, diff = `0.0000`)**! Only descriptive `abstention_recall` changed (`0.000 -> 1.000`). |
| **S3** | **H5 endpoint mismatch** | **HIGH** | `VCFE_PREREGISTRATION.md:14` targets `MULTI_CAUSE` exact-set accuracy, yet `eval.py:237` tested overall family `ECA` (`0.0000`, `p_holm=1.0`). Both achieved `multi_cause_exact_set_accuracy = 0.0000`. The observed false-confidence drop (`0.2240 -> 0.0710`) came from capping confidence `<= 0.65` on unresolved residuals, not solving multi-cause sets. |
| **S4** | **H1b inconclusive** | **MEDIUM** | `vcfe_mvi` vs `static_rule_probes`: `+0.0771`, 95% family CI `[+0.0111, +0.1371]`, raw `p=0.04931641`, `holm_adjusted_p=0.09863281 > 0.05`. Cannot claim confirmed superiority. |
| **S5** | **`paired_sign_flip` verified exact** | **INFO (PASS)** | `src/amde/research/statistics.py:63-71` checks `if n <= 18:` and enumerates all `2^12 = 4,096` permutations exactly (`repetitions=10000` is unused for `n <= 18`). `holm_bonferroni` (lines 145-158) is exact step-down Holm (verified to 7 decimals; `1e-8` rounding diff from summary's rounded `raw_p`). |
| **S6** | **Power analysis discrepancy & underpowering** | **MEDIUM** | `VCFE_PREREGISTRATION.md:25` states `recommended ≈ 8`, but `power_analysis(0.10, 0.08, 0.05, 0.80)` actually returns **`6`** (`raw=5.02`). Implied paired SD on H1b (`CI half-width ≈ 0.0630`, `G=12`) is `≈ 0.111`. At `d=0.0771`, `sd=0.111`, Holm worst-case `α=0.05/6=0.00833`, **`power_analysis` recommends `G = 26` independent families**. Thus `G = 12` was severely underpowered for H1b. |

### 4.2 Metric-by-Metric Audit (`src/amde/aim_ultra/vcfe/eval.py`)

| Metric | Implemented Formula | Num / Denom | Unit | Known Defect / Limitation | Unit-tested? |
|---|---|---|---|---|---|
| `exact_cause_accuracy` (ECA) | `mean(I[pred_tuple == exp_tuple])` | hits / `N` (`183`) | case | Exact for single/healthy/multi/NI | Smoke only |
| `family_mean_eca` / `family_sd_eca` | mean / sample SD (`ddof=1`) across family means | 12 families | family | Equal family weight despite 13–16 valid cases/family | Smoke only |
| `top1_accuracy_identifiable` | `I[pred[0] in truth]` on non-NI | hits / `N_id` (`161`) | case | Credits multi-cause when 1 of 2 causes matches `pred[0]` | No |
| `top3_recall_identifiable` | `I[all c in truth are in top3(probs)]` | hits / `N_id` (`161`) | case | Depends on unnormalized `probs` simplex | No |
| `multi_cause_exact_set_accuracy` | `I[pred_tuple == sorted(truth)]` on `multi` | hits / `24` | case | Sound (`24` valid multi cases) | Smoke only |
| `macro_f1` & `balanced_accuracy` | unweighted F1 / recall on `true_prim` vs `pred_prim` | active labels | label | **BUG (`eval.py:141`):** uses **unsorted** `ground_truth_causes[0]` for `multi`! `oracle_upper_bound` emitted sorted `[0]`, scoring `macro_f1=0.9515`, `bal_acc=0.9697` instead of `1.0`! | No |
| `brier_score` | `mean((conf - exact_ok)^2)` | `sum / N` | case | Actually binary **confidence-calibration MSE**, not multiclass Brier | No |
| `brier_multiclass` | `sum_c (p_c - y_c)^2 + (p_abstain - y_abstain)^2` | `sum / N` | case | **BUG (`eval.py:156-163`):** when abstained, `sum(p) = conf <= 0.49` (not simplex); for `multi`, `sum(y) = 2` (irreducible floor for valid simplex; `oracle_upper_bound` emits two `1.0`s) | No |
| `ece_10bin` | 10 equal-width bins `|B_b|/N * |acc - conf|` | `N` | case | Sensitive to small bin counts; `conf` reflects exact-match confidence | No |
| `false_confidence_rate` | `mean(I[conf >= 0.8 and exact_ok == 0])` | count / `N` | case | Threshold `0.8` fixed; includes abstentions (`0` since `conf<=0.49`) | Smoke only |
| `abstention_precision/recall/f1` | TP/FP/FN of `cert.abstained` on `NI` | counts | case | Sound; `static_rule_probes` also abstains whenever 0 hits occur | No |
| `risk_coverage_curve` | `1 - acc(top round(q*N) non-abstained)` | `k = round(q*N)` | case | `null` whenever coverage exceeds non-abstained rate (`oracle` `cov_1.0=null`) | No |
| `correct_experiment_selection_rate` | `I[needed_inv in probes]` on `single` | hits / `N_single` | case | Does not penalize order or cost | No |
| `mean_info_gain_per_cost` | `max(0, probes[0].H_before - probes[-1].H_after) / cost` | `sum / N` | case | **BUG (`engine.py:277,295`):** mixes `cur_p` entropy at `probes[0]` with renormalized `residual_p` entropy at `probes[-1]`, collapsing `vcfe_mvi` to `0.093` vs `0.949` for `no_multicause_recheck`! | No |
| `unnecessary_probe_rate` | probes on `healthy` / total probes | probes | probe | **Degenerately `0.0`** because all methods short-circuit `base["reached_target"]`! | No |
| `mean_intervention_regret_vs_oracle` | `mean(len(probes) - oracle_min_probes)` | `sum / N` | case | **Negative (`-0.9454`)** for 0-probe baselines; meaningful only for active probers | No |
| `peak_rss_mib` | max periodic `psutil.Process.memory_info().rss` | snapshot | run | Periodic sample after each case, not OS `PeakWorkingSetSize` / `ru_maxrss` | No |

### 4.3 Structural Benchmark Biases Found in Source

1. **`static_rule_probes` tuple-order advantage (`benchmark.py:36-46, 497`):** `ALL_INTERVENTIONS[0..1]` are `("do_extend_steps", "do_clean_state_reset")`, matching `MULTI_CAUSE` template #1 `("STATE_MEMORY_INTERFERENCE", "RESOURCE_BUDGET_LIMIT")` verbatim -> accounts for `static_rule_probes`'s `0.4583` (`11/24`) multi-cause exact-set accuracy!
2. **`vcfe_mvi` `blocked_causes` cue (`engine.py:306`):** `len(blocked_causes) >= 2` triggers abstention whenever 2+ interventions are removed from `allowed_interventions` and no probe hits — matching v1's `NON_IDENTIFIABLE` construction (only `NI` templates omit interventions).
3. **`NON_IDENTIFIABLE` baseline observability (`oracle.py:146-151`):** Oracle checked only binary action signatures (`reached_target`, `*_detected`), NOT `baseline_obs`. On `NI` #2 (`BACKEND_DEFECT` vs `EVALUATOR_VERIFIER_FAULT`), `baseline_obs` differs sharply (`loss=185..1110, osc=0` vs `loss=25.00..25.02, osc=8..11`), meaning twins are *intervention-signature indistinguishable*, not *observationally indistinguishable*.

### 4.4 Holdout Pre-Scoring Exclusions (`9 / 192`)

- **Generated:** `192` (`12 × 16`) | **Oracle-valid:** `183` | **Excluded pre-scoring:** `9` (`4.69%`)
  - `5` × `single / HYPERPARAM_SEARCH_POLICY` (`ho_rosenbrock_coupled`, `ho_softplus_asym`, `ho_ridge_collinear`, `ho_correlated_ellipse`, `ho_skewed_exponential`) — high-LR bounced inside `target_loss`.
  - `2` × `single / ALGORITHMIC_EXPRESSIVITY_LIMIT` (`ho_rosenbrock_coupled`, `ho_hybrid_quartic_huber`) — SGD solved objective within `target_loss`.
  - `2` × `non_identifiable` (`ho_rosenbrock_coupled`, `ho_hybrid_quartic_huber`) — SGD twin reached `target_loss` at baseline.
- **Compliance with v1 preregistration:** Pre-scoring rejection by the independent oracle is explicitly permitted (`VCFE_PREREGISTRATION.md:35`), and `oracle_100pct_valid_holdout` was honestly recorded as `false`. However, exclusions concentrated in `ho_rosenbrock_coupled` (`3/16`) and `ho_hybrid_quartic_huber` (`2/16`), shifting family sizes (`13–16`) and reducing `NI` cases (`24 -> 22`).

---

## 5. Unresolved Questions & G17 External Audit Status

- Pending live result of G17 independent read-only auditor subagent (`fdf9df0a-9b91-4930-a600-a26af2dfa588`). Until it returns a valid independent report (without 403 error), G17 cannot be marked `PASS`.
- Leave-one-family-out sensitivity and exact paired CIs for `majority_prior`, `random_prior`, `abstention_recall`, and `multi_cause_exact_set_accuracy` remain **unavailable from v1 persisted artifacts** without reopening the forbidden v1 holdout.
