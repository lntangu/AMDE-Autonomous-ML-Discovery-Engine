# AIM ULTRA — Canonical Foundation & Post-Foundation Status

**Updated:** 2026-12-19 (UTC+07:00)  
**Branch:** `research/aim-ultra-foundation`  
**Worktree:** `C:\Users\Admin\Downloads\amde-aim-ultra`  
**Protected Baseline:** `v7.1.1` (`7b033ec7e48f44dcb48f5de8e227ae3a91621c46`, tag obj `4ea46e661f33b83a02b93173a3447ea8b40d80e6`)  
**Foundation Anchor:** `faed1e5f21bc83f25b0afb052294bf8426e57f55`  
**AIM V3 Reference (Read-Only):** `94ea47f358a4e8f5418e688e8411693da19919e4`  
**Dirty Original Repo (Untouched):** `05cda2582ca30300db63b6abd3bb2dc3739e3219` (`25` dirty status lines)  
**Current Status:** Foundation **G0–G11 PASS** (remote CI green 4/4). **G12–G14 PASS**. **G15 PARTIAL / CONDITIONAL** (single-shot blind holdout executed & verified with honest mixed results; independent read-only VCFE subagent audit **`BLOCKED`** by `PERMISSION_DENIED (code 403): Verify your account to continue`).

## 1. Gate Summary (G0–G15)

| Gate | Status | Commit | Key Evidence |
|---|---|---|---|
| G0–G9 — AIM ULTRA Foundation | **PASS** (100% frozen Foundation WBS) | `c15799816f0808e89601b77815e00ce51bf8a5e8` | Local `31 passed, 0 failed, 1 skipped`; V7.1.1 `33/33`; AST `18 files, 0 findings`; Round-3 read-only reviewer **PASS** (0 CRITICAL/HIGH remaining) |
| G10 — Remote CI baseline qualification | **PASS (with 2 real CI defects found & recorded)** | `c15799816f0808e89601b77815e00ce51bf8a5e8` | Run `50499081190`: 4/4 `failure` (`30 passed, 2 failed` each — optional V6 deps missing in minimal CI + fast stdout overflow poll race). **`test_artifact_store_symlink_guard` PASSED on both `ubuntu-22.04` and `windows-2022`.** `AMDE CI` `50499081163`: Wheel/Notebook `success`, `test` matrix `failure` (matches `faed1e5` `50492150933`) |
| G11 — Close 2 LOW findings + G10 CI fixes | **PASS** | `820898d4e8b0c2c90199d61d0014c43615dfe341` | `isolation.py` PID `(pid, create_time)` tree check + post-join `overflow_evt`; `data.py` Windows reserved device names; optional V6 test split; `test_g11_hardening.py` (4 TDD tests). **GitHub Actions `50499610226`: 4/4 `success` (`36 passed, 1 skipped` each on Ubuntu/Windows 3.11 & 3.12)** |
| G12 — VCFE literature audit & problem formalization | **PASS** | `e77b82318460b54cb2342f258f28c8e4316e0377` | `docs/research/VCFE_LITERATURE_AND_PROBLEM.md` (7 primary sources; SDRCA marked `[ABSTRACT_ONLY]`) |
| G13 — Blind benchmark design & frozen preregistration | **PASS** | `e77b82318460b54cb2342f258f28c8e4316e0377` | `docs/research/VCFE_BLIND_BENCHMARK_DESIGN.md`, `docs/research/VCFE_PREREGISTRATION.md` (committed BEFORE holdout; SHA-256 `372205072ac1707953838deb4edadbbcf7c94a498ba28c19188eb5f90a9f5274`) |
| G14 — Minimum real VCFE implementation & tests | **PASS** | `fdf1ad8cf816548f3d2a669e4e82a14fae9f8003` (+ runner fix `604804e97978981cf78812a4441db91cefe3661a`) | `src/amde/aim_ultra/vcfe/{__init__,benchmark,oracle,engine,eval}.py`, `tests/aim_ultra/test_vcfe.py`, `scripts/aim_ultra/run_vcfe_blind_eval.py`. Local `44 passed, 0 failed, 1 skipped`; V7.1.1 `33/33`; AST `23 files, 0 findings`; dev oracle `48/48` valid |
| G15 — Single-shot blind holdout & independent audit | **CONDITIONAL / AUDIT BLOCKED** | `604804e` (run) + evidence commit | Blind holdout (`183/192` valid, `9` pre-scoring exclusions, `183/183 VERIFIED_MATCH` replay, `ledger_valid=True`, `peak_rss=44.762 MiB`, `SHA256SUMS.txt` 4/4 match). **Independent subagent audit (`a33e96e4`) BLOCKED: `PERMISSION_DENIED (code 403): Verify your account to continue`** |

- **Foundation Progress:** **100% / 100%** (frozen WBS G0–G9 + remote CI green after G11 hardening).
- **Total AIM ULTRA Product Progress:** Separate / **NOT COMPLETE** (multi-cause VCFE improvement, DSE/Challenger, real LLM-weight AMF optimization, compiled Rust backend, and AMDE V8 integration remain future milestones).

## 2. G15 Single-Shot Blind Holdout Results (`docs/research/vcfe_evidence/`)

- **Vault integrity:** `SealedHoldoutVault(max_access_per_key=1)` sealed `b7968d096aec17fc641b49876972d57fa7388b719ecf6665011c71c8b18078fb` (blob `5b08823e4c22f80b035574a0774214b18ff1d48c64b16cd58cc45f824cf384f6`), accessed once as `VERIFIER`, `remaining_quota=0`, audit `["SEAL", "ACCESS_GRANTED"]`. Zero tuning or re-runs performed after opening holdout.
- **Oracle exclusions (prior to scoring, zero post-hoc exclusions):** `183/192` valid (`9` excluded: `5` high-LR `HYPERPARAM_SEARCH_POLICY`, `2` `ALGORITHMIC_EXPRESSIVITY_LIMIT`, `2` `NON_IDENTIFIABLE` twins reaching target). Thus preregistered check `oracle_100pct_valid_holdout = false`.
- **Replay & ledger:** `183/183 VERIFIED_MATCH`, `ledger_chain_valid=True`, `ledger_event_count=183`, `ledger_head_sha256=1987fddc40762e633805543e799f389ec65be0254852007b5ec76e6aefe299ac`.
- **Resources:** `free_ram_gib_at_start=9.293`, `peak_rss_mib=44.762`, `total_wall_seconds=95.954`, zero GPU/LLM/network.

### Method Metrics (Blind Holdout, `G = 12` unseen families, `N = 183` valid cases)

| Method | Role | ECA | Family Mean ECA | Multi Exact | Abst F1 | False Conf | Mean Probes | Brier | Brier Multi | ECE | Gen Gap (`dev - ho`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_prior` | Baseline | 0.1257 | 0.1261 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.0583 | 0.9593 | 0.0450 | +0.0614 |
| `majority_prior` | Baseline | 0.1694 | 0.1689 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.0997 | 0.9679 | 0.0844 | +0.0186 |
| `symptom_heuristic` | Baseline | 0.1585 | 0.1584 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.2279 | 1.0580 | 0.4316 | +0.0291 |
| `static_rule_probes` | Baseline | 0.5082 | 0.5091 | **0.4583** | 0.3308 | **0.0000** | 2.36 | **0.1290** | 0.7185 | **0.1247** | -0.0299 |
| **`vcfe_mvi`** | **Candidate** | **0.5902** | **0.5862** | 0.0000 | **0.5641** | 0.0710 | **2.21** | 0.1976 | **0.5450** | 0.1730 | +0.0805 |
| `vcfe_no_active_exp` | Ablation | 0.3497 | 0.3480 | 0.0417 | 0.3158 | 0.0765 | 2.42 | 0.2083 | 0.9222 | 0.1877 | +0.1520 |
| `vcfe_no_abstention` | Ablation | 0.4699 | 0.4669 | 0.0000 | 0.0000 | 0.0710 | 2.21 | 0.1330 | 0.5763 | 0.1677 | +0.0748 |
| `vcfe_no_causal_evidence` | Ablation | 0.1858 | 0.1851 | 0.0000 | 0.2280 | 0.0000 | 2.68 | 0.1062 | 1.0515 | 0.0512 | +0.0024 |
| `vcfe_no_multicause_recheck` | Ablation | 0.5902 | 0.5862 | 0.0000 | 0.5641 | 0.2240 | 2.05 | 0.2390 | 0.5560 | 0.1775 | +0.0805 |
| `oracle_upper_bound` | Upper bound (not competitor) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.00 | 0.0301 | 0.0301 | 0.0601 | 0.0000 |

### Preregistered Paired Family-Level Comparisons (`m = 6`, Holm-Bonferroni, 10,000 bootstrap reps)

| Hypothesis / Comparison | Mean ΔECA | 95% Family CI | Raw `p` | Holm-adj `p` | Verdict |
|---|---:|---:|---:|---:|---|
| `H1a`: vs `symptom_heuristic` | +0.4278 | `[+0.3720, +0.4738]` | `0.000488` | `0.002930` | **PASS** |
| `H1b`: vs `static_rule_probes` | +0.0771 | `[+0.0111, +0.1371]` | `0.049316` | `0.098633` | **INCONCLUSIVE / FAIL after Holm** |
| `H2`: vs `vcfe_no_active_exp` | +0.2382 | `[+0.1824, +0.2976]` | `0.000488` | `0.002930` | **PASS** |
| `H3`: vs `vcfe_no_causal_evidence` | +0.4010 | `[+0.3471, +0.4479]` | `0.000488` | `0.002930` | **PASS** |
| `H4`: vs `vcfe_no_abstention` | +0.1193 | `[+0.1061, +0.1292]` | `0.000488` | `0.002930` | **PASS** |
| `H5`: vs `vcfe_no_multicause_recheck` | 0.0000 | `[0.0000, 0.0000]` | `1.000000` | `1.000000` | **FAIL on ECA** (but cuts false confidence `0.224 -> 0.071`) |

## 3. Known Limitations, Disclosed Self-Audit Findings & Blockers

1. **`BLOCKED` — Independent VCFE Audit (G15):** Subagent `a33e96e4-3fdb-47a3-a016-d2470ddb0a4c` failed to execute with `PERMISSION_DENIED (code 403): Verify your account to continue`. Do NOT treat self-audit notes below as independent audit sign-off.
2. **Self-audit (NOT independent) observations for follow-up:**
   - **MEDIUM:** `scripts/aim_ultra/run_vcfe_blind_eval.py` stores `ArtifactStore` inside a `TemporaryDirectory` instead of persisting certificate blobs alongside `vcfe_event_ledger.jsonl` (re-replay from disk requires re-running `run_vcfe_method`).
   - **MEDIUM:** `vcfe_mvi` achieved `0.0000` `multi_cause_exact_set_accuracy` at `B = 3`, while `static_rule_probes` achieved `0.4583` (because `ALL_INTERVENTIONS[0..1]` hits one multi-cause template directly) and beat `vcfe_mvi` on `ece_10bin` and `brier_score`.
   - **LOW:** `oracle_100pct_valid_holdout=false` (`9/192` pre-scoring exclusions); future `v2` suite (with new salt/preregistration, never overwriting `v1`) should calibrate fault severity across broader non-quadratic objectives.
   - **LOW:** Preregistration Threshold #3 named `majority_prior` and `random_prior`, which were omitted from the `m = 6` Holm-Bonferroni comparison dict in `eval.py` (though point gaps are `+0.417` and `+0.460`).
   - **Platform note:** `test_artifact_store_symlink_guard` remains `WinError 1314` skipped on non-elevated Windows locally, but **verified PASS** on GitHub Actions `ubuntu-22.04` and `windows-2022` (`50499610226`).
   - **Host/AMF scope:** AMF vertical slice remains `FIXTURE_SIMULATED`; no hostile-native-code sandbox claim on bare Windows; `AMDE CI` legacy matrix failures pre-date AIM ULTRA (`faed1e5` `50492150933` shows identical pattern while Wheel + Notebook smoke tests pass).

## 4. Next Concrete Action

Re-run the independent read-only adversarial audit of VCFE (`G15`) once account verification clears the `403` block, then design `vcfe-blind-v2` (new salt, higher probe budget or multi-cause-aware active acquisition, persisted certificate artifact store, calibrated non-quadratic fault suite) under a fresh preregistration — without modifying or overwriting `vcfe_evidence/` (`v1`).
