# VCFE v2 Independent Pre-Holdout Audit Record (G23)

**Date:** 2026-12-19 to 2026-12-20 (UTC+07:00)  
**Branch:** `research/vcfe-blind-v2`  
**Final Audited Commit:** `b8bc3a3e754700cb1418b4176d3bff4d4b4552eb` (code remains byte-identical at G24 execution)  
**Holdout Seal Preserved Throughout G23:** YES (`build_vcfe_suite_v2(split="holdout")` never called; `run_vcfe_v2_blind_eval.py` never executed; `docs/research/vcfe_v2_evidence/` absent prior to G24).

## Round History & Independence Disclosure

| Round | Reviewer Agent ID | Commit | Verdict | Findings Summary |
|---|---|---|---|---|
| Round 1 | `fffaeeec-24bf-4833-89f2-f9b1f48fed99` | `c4d05583898aad63f89089099aef6bf9d5ef3c62` | **`FAIL`** | `2 CRITICAL` (`C1` deterministic `allowed_interventions` partition; `C2` multi-cause AND-gate deadlock), `6 HIGH` (`H1–H6`), `6 MEDIUM` (`M1–M6`), `6 LOW`. Fixed in `4ff31e1c8fb67588c1748ccff3fffb401251cd2c`. |
| Round 2 | `f0cf06ff-e51f-4ddd-9e7b-daffc9a2daef` | `4ff31e1c8fb67588c1748ccff3fffb401251cd2c` | **`FAIL`** | `C2`, `H1–H3`, `H5`, `M1`, `M2`, `M4`, `M6` closed. `1 HIGH` residual (`C1` `MI(blk; is_ni)=37.1%`), `4 MEDIUM` (`H4` ERROR persistence + strict runner assertions, `H6` `unnecessary_probe_rate` doc/code mismatch, `M3` unset thread env check), `5 LOW` (incl. vacuous `HP_HIGH` divergence test). Fixed in `b8bc3a3e754700cb1418b4176d3bff4d4b4552eb`. |
| Round 3 | `f4d0fa5d-f16e-48a9-afa2-04142ee7ad91` | `b8bc3a3e754700cb1418b4176d3bff4d4b4552eb` | **`PASS` (`GO` for G24)** | **0 CRITICAL, 0 HIGH, 0 MEDIUM**, `5 LOW` (`L1–L5`), `1 INFO` (`I1`). `dev` oracle `96/96` valid, `test_vcfe_v2.py` `7/7` PASS, full `tests/aim_ultra` `51 passed, 1 skipped`, `V7.1.1` `33/33`, `v1` diff vs `879f984` empty. |

**Shared-Context Disclosure:** Same-repo read-only `research` subagents on the same host (`Windows-11`) and model family — NOT an external third-party human audit or timestamp escrow.

## Key Round 3 Verified Evidence (`b8bc3a3`)

- `MI(blocked_set; is_ni) = 0.0`, `MI(len(blocked); is_ni) = 0.0`, `MI(blocked_set; category) = 0.0` across `dev` (`n=96`, `48 ni_a / 48 ni_b`; verified analytically on `G=28` cycles too).
- `RS+RBL` multi-cause pair and all `12/12` `dev` multi cases pass `multi_non_redundant_both_orders_verified`.
- Inherent tautology disclosed: identifiable faults cannot block their own causal action (`MI(blocked_set; cause) = 0.4173` on `dev`), so joint `(blocked_set, baseline_obs)` separates NI cases when physical baseline signatures differ; `vcfe_v2_gde_eig` never inspects `blocked_set` directly.
- Synthetic `ERROR` certs persisted to `ArtifactStore` + ledger and verified via offline replay (`test_vcfe_v2_error_cert_persisted_and_replayed`).
- Runner strictly raises on invalid ledger, count mismatch, replay failure, or `per_case_public_results.jsonl` field mismatch, writing `FAILED_RUN.json` on post-open errors.
- Monkeypatched `1e7` divergence test genuinely triggers `diverged=True`, `final_loss=1e6`, `eval/backend/shift == False`.

## Non-Blocking Remaining `[LOW]` / `[INFO]` Notes (Code Kept Byte-Identical to `b8bc3a3`)

- `L1` (**closed in freeze commit**): Stale decoy-masking bullet at `VCFE_V2_BENCHMARK_DESIGN.md:73`.
- `L2`: Minor stale comments in `vcfe_v2/benchmark.py:605, 650` (`~0` vs exact `0.0`; `"BE/EV/RS"` vs `BE/EV`).
- `L3`: Loose `status=="ERROR"` value validation in `replay_vcfe_v2_from_store` (`engine.py:586-588`).
- `L4`: Minor runner ordering/guard notes (`import numpy` before `_validate_and_cap_threads`; final JSON writes outside `FAILED_RUN.json` try/except; `peak_rss is not None` check; `_DRAFT_` underscore variant).
- `L5`: `alias_baseline_override` safety boundary on `multi` (`0` multi cases carry it).
- `I1`: Expected `vcfe_v1_frozen` brittleness under balanced `{ni_a, ni_b}` masking (`16/66` single false abstentions on `dev`) — disclosed honestly when reporting G24 results without touching frozen v1.

---

# G25 Independent Post-Holdout Scientific Audit Summary

- **Reviewer:** `f7024fcc-b259-434a-a626-9cf1cf5fd759` (read-only `research` subagent; same host/model family, NOT external human audit)
- **Evaluated Commit:** `01c71f771d98676d4706dad19b6e9da559c806ce` (`git diff 37bfdb1 01c71f7` strictly odd-dim block-slicing guard + shape test; note: contradicts "byte-identical" line 5 above, which applied to `b8bc3a3 -> 37bfdb1` prior to the odd-dim fix)
- **Overall Verdict:** **`CONDITIONAL PASS`**
  - Custody, cryptography (`4,487/4,487` LF-only `SHA256SUMS.txt`), ledger (`4,480` events, head `d73136b9...`), offline replay (`4,480/4,480 VERIFIED_OFFLINE_MATCH`), leak scan (`0` leaks), and aborted `task-617` preservation (`vcfe_v2_evidence_aborted_20261220/`, `random_prior` `seq=1..240`, fresh seal on final run): **PASS**.
  - Scientific superiority vs strong hybrid rule baselines (`H1d`, `H1e`, proper Brier vs rules): **NOT SUPPORTED / REJECTED**.
- **Exact Supported Claims:**
  - `H1a–H1c` (`+0.5089` to `+0.6268` ECA, `p_holm = 8e-5`, 28/28 families), `H2` (`+0.8393` `multi_exact`, `p_holm = 8e-5`, 28/28), `H3` (`+0.1161` ECA vs `gde_rand`, `p_holm = 8e-5`, 25/2/1), `H4` (`+0.5215` `abst_f1` vs `no_abstain`, `p_holm = 8e-5`, 28/28).
  - vs `vcfe_v1_frozen`: `multi_exact` `+0.6786` (`p=1e-5`), `brier_subset_proper` `-0.1192` (`p=1e-5`, 28/28), `false_conf` `-0.0223` (`p=0.0019`), `risk_at_max_coverage = 0.0000` @ `63.84%` coverage.
- **Exact Narrowed / Not-Supported Claims & Key G25 Findings:**
  - **`H1d` (`static_rule_probes`):** `-0.0067` `[-0.0313, +0.0179]`, `p_holm = 0.7233` (**NOT SUPPORTED**).
  - **`H1e` (`dynamic_rule_probes`):** `-0.0424` `[-0.0759, -0.0112]`, `p_holm = 0.0547` (**NOT SUPPORTED / loses directionally**); `dynamic_rule_probes` also beats `vcfe_v2_gde_eig` on `brier_subset_proper` (`0.1873` vs `0.2392`, `p=0.00025`), `log_loss` (`0.6064` vs `0.7271`), `abst_f1` (`0.6222` vs `0.5138`, `p=3e-5`), and probes (`2.61` vs `2.95`); `multi_exact` gap `+0.1786` (`[-0.0357, +0.3750]`, `p=0.1440`) is **not significant**.
  - **Benchmark diversity `[HIGH]`:** 28 holdout families map to **17 distinct loss/grad formulas** (11 distinct from dev; 6 shared with dev; no inflation: `shared6=0.7500` vs `new22=0.7670`), with identical synthetic fault mechanisms across splits.
  - **Hybrid baseline sharing `[HIGH]`:** `static_rule_probes` and `dynamic_rule_probes` reuse v2's exact 46-hypothesis GDE posterior (differing only in probe order, immediate stop at `y2=True`, and decision rule).
  - **True root cause of `eig` under-coverage `[MEDIUM]`:** Persisted blobs show `abst_conf ∈ [0.144, 0.220]` and `non_abst_conf ∈ [0.833, 0.999]` (0 cases in `(0.220, 0.833)`), proving **myopic Shannon EIG starvation** (exhausting `B=4` on 28/28 `RS`, 23 `HP`, 20 `AE`) plus `112` post-`y2` confirmation probes (`< 0.96`), NOT `tau_abstain=0.55`.
  - **Status:** Validated **engineering synthesis + informative negative result** vs strong hybrid rules, NOT a breakthrough or SOTA policy.
