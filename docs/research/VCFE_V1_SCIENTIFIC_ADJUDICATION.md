# VCFE v1 Scientific Adjudication (G19) — Revised Post-G17 Audit

**Date:** 2026-12-19 (UTC+07:00)  
**Historical Evidence:** `docs/research/vcfe_evidence/` (commit `879f98456914bb691ff4028d29f43d28d5db3e2c`, eval code `604804e97978981cf78812a4441db91cefe3661a`)  
**G17 Independent Read-Only Audit:** Subagent `fdf9df0a-9b91-4930-a600-a26af2dfa588` — **Overall Verdict: `FAIL`** (`3 CRITICAL`, `12 HIGH`, `6 MEDIUM`, `6 LOW`; see Section 3 below for shared-context disclosure).  
**Companion Forensic Audit:** `docs/research/VCFE_V1_FORENSIC_AUDIT.md`  
**Preservation Guarantee:** Historical v1 evidence (`docs/research/vcfe_evidence/`), v1 preregistration, and v1 code (`src/amde/aim_ultra/vcfe/`) remain **completely untouched**. The v1 holdout was NOT reopened.

## 1. Per-Hypothesis Verdicts (Post-G17 Adversarial Audit)

> **Verdict Taxonomy:** `CONFIRMED` | `SUPPORTED BUT NOT CONFIRMATORY` | `INCONCLUSIVE` | `NOT SUPPORTED / CONTRADICTED`

| Hypothesis / Claim | Verdict | Evidence & G17 Impact |
|---|---|---|
| **H1a:** `vcfe_mvi` > `symptom_heuristic` on family-mean `ECA` | **`SUPPORTED BUT NOT CONFIRMATORY`** *(downgraded post-G17)* | Numeric result passed (`+0.4278`, Holm `p=0.002930`), **but** G17 caught: weak 0-probe non-abstaining baseline, `len(blocked_causes)>=2`/`budget=2` metadata shortcut (`#6`), non-specific `lr=max(lr,0.25)` leak (`#2`), and hardcoded `DISTRIBUTION_SHIFT` leak (`#5`). |
| **H1b:** `vcfe_mvi` > `static_rule_probes` on family-mean `ECA` | **`INCONCLUSIVE`** | `+0.0771`, 95% CI `[+0.0111, +0.1371]`, raw `p=0.049316`, Holm `p=0.098633 > 0.05`. Also underpowered (`G=12` vs `≈26`), while `static_rule_probes` exploited `ALL_INTERVENTIONS[0:2]` matching `template[12]` (`#7`). |
| **Threshold #3 (priors):** `vcfe_mvi` > `majority_prior` & `random_prior` | **`SUPPORTED BUT NOT CONFIRMATORY`** | Exploratory point deltas `+0.4173` / `+0.4601`, **omitted** from `eval.py` Holm family (`m=6` vs `m=8`, `#14`). |
| **H2:** `vcfe_mvi` > `vcfe_no_active_exp` | **`INCONCLUSIVE`** *(downgraded post-G17)* | Numeric pass (`+0.2382`, Holm `p=0.002930`), **but** single-seed random draw (`#20`) and constant-matched `_symptom_prior` (`#8`) confound whether gains stem from generalizable active EIG vs prior hardcoding. |
| **H3:** `vcfe_mvi` > `vcfe_no_causal_evidence` | **`SUPPORTED BUT NOT CONFIRMATORY`** *(downgraded post-G17)* | Numeric pass (`+0.4010`, Holm `p=0.002930`), **but** ablation is a strawman: frozen `cur_p < 0.55` forces `ABSTAIN` on 100% of failing cases (`0/149` identifiable accuracy, `#20`). |
| **H4:** `vcfe_mvi` > `vcfe_no_abstention` (*"reduces false confidence & improves NI accuracy"*) | **`NOT SUPPORTED / CONTRADICTED`** | Endpoint mismatch (`ECA` tested instead of `false_conf`/`abst_f1`); actual `false_confidence_rate` is **identical (`0.071038` vs `0.071038`)**; G17 `#1` proved **6/6 `dev` NI twins are 100% distinguishable** in `baseline_obs` AND all allowed actions; G17 `#6` proved `len(blocked_causes)>=2` & `budget=2` leak NI status! |
| **H5:** `vcfe_mvi` > `vcfe_no_multicause_recheck` (*"improves multi-cause exact-set accuracy"*) | **`NOT SUPPORTED / CONTRADICTED`** | `0.0000` vs `0.0000` multi-cause exact-set accuracy (`p=1.0`); false-confidence drop (`0.2240 -> 0.0710`) comes from hardcoded `conf <= 0.65` clamp (`#10`); 10× IG/cost difference is a cross-belief entropy bug (`#11`). |
| **Threshold #2:** 100% oracle-valid holdout | **`NOT SUPPORTED / CONTRADICTED`** | `183/192` valid (`9` pre-scoring exclusions, `4.69%`; `#21` notes `STATUS.md`'s "`5` high-LR" label is unverifiable from summary JSON without `lr_fault_direction`). |
| **Threshold #5:** False-confidence rate `<= 0.15` | **`INCONCLUSIVE`** *(post-G17 `#10`)* | Numeric `0.071038 <= 0.15`, **but** driven by hardcoded `conf <= 0.65` clamp on unresolved residuals and corrupted by `do_upgrade_optimizer_family` mutating LR (`#2`). |
| **Threshold #6:** Resource cap (`<= 2048 MiB`, no GPU/LLM/net) | **`CONFIRMED`** | `44.762 MiB` snapshot RSS, `95.954s` wall, zero GPU/LLM/network. |
| **Threshold #7:** Replay & ledger chain integrity | **`INCONCLUSIVE`** *(post-G17 `#12`, `#13`, `#16`)* | Ledger chain valid (`183` events) & disk SHA-256 4/4 match on Windows CRLF, **but** ephemeral `ArtifactStore` left 183 dangling hashes, ephemeral `SealedHoldoutVault` left no durable custody file, hardcoded `salt` lives in git, and CRLF `replay_manifest.json` breaks `sha256sum -c` on LF checkouts. |

## 2. G17 Defect Classification Summary (`fdf9df0a-9b91-4930-a600-a26af2dfa588`)

- **3 CRITICAL:**
  1. `oracle.py:29-45, 145-151` — `NON_IDENTIFIABLE` twins are 100% distinguishable in full obs dicts (6/6 `dev` cases, 6/6–7/7 allowed actions).
  2. `benchmark.py:273-274` — `if "ALGORITHMIC_EXPRESSIVITY_LIMIT" in remediated: lr = max(lr, 0.25)` mutates LR even when fault is absent (caused 3/3 `HYPERPARAM_SEARCH_POLICY low` false-confident errors on `dev`).
  3. `engine.py:120-133` — `_is_positive_causal_signal` compares against `base_obs` instead of previous cumulative state (false positive attribution on multi-cause probes).
- **12 HIGH:** Ground-truth leak in post-remediation discrepancy flags (`#4`); hardcoded `DISTRIBUTION_SHIFT` `reached_target` leak (`#5`); `(len(allowed), budget)` NI metadata shortcut (`#6`); `static_rule_probes` tuple-order artifact (`#7`); constant-matched `_symptom_prior` `elif` bug (`#8`); oracle sharing `execute_case_rollout` (`#9`); hardcoded confidence clamps & oracle `sum(probs)=2.0` (`#10`); metric bugs (`brier`, `ig/cost`, `unnecessary_probe_rate`, `#11`); ephemeral `ArtifactStore` & incomplete replay (`#12`); ephemeral `SealedHoldoutVault` & hardcoded git salt (`#13`); missing prior baselines in Holm (`#14`); narrow `dim=6` quadratic-dominated templates (`#15`).
- **6 MEDIUM & 6 LOW:** CRLF/LF digest mismatch (`#16`); missing per-family vectors / `SD(d_g)` / LOFO (`#17`); cost tie-breaker vs EIG/cost (`#18`); unsorted `macro_f1`/`bal_acc` (`#19`); single-seed random & strawman ablation (`#20`); unverifiable "`5` high-LR" label (`#21`); private-attr handle (`#22`); free healthy short-circuit (`#23`); `[:2]` truncation (`#24`); shared bootstrap seed / `delta_min` (`#25`); dead vars (`#26`); NI `_oracle_min_probes=0` (`#27`).

## 3. Independence & Shared-Context Disclosure

- Attempt 1 (`a33e96e4-3fdb-47a3-a016-d2470ddb0a4c`): **`BLOCKED`** (`PERMISSION_DENIED (code 403): Verify your account to continue`).
- Attempt 2 (`fdf9df0a-9b91-4930-a600-a26af2dfa588`): **COMPLETED** (read-only `research` subagent invoked separately, zero edits, did NOT execute `split='holdout'`, zero access to raw hidden v1 holdout labels).
- Shared context disclosed: same local host (`Windows-11`), same repository worktree, same model family; no external third-party human auditor or timestamp escrow.

## 4. Scientific Conclusion for VCFE v1

**VCFE v1 is formally classified as an informative engineering pilot (`G17 = FAIL`), NOT valid scientific confirmation of generalizable causal root-cause diagnosis, active EIG/cost optimality, or epistemic abstention.** Every single CRITICAL/HIGH defect (`#1–#15`) and MEDIUM/LOW defect (`#16–#27`) directly drives the **VCFE v2 (`research/vcfe-blind-v2`)** specification and code fixes — **without altering a single byte of v1 evidence**.
