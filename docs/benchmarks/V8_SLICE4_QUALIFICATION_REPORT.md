# AMDE V8 — Slice 4 Qualification Report (Phases M–T)

**Date:** `2026-12-25`
**Private Repository:** `https://github.com/lntangu/amde-v8-foundation` (`PRIVATE`)
**Qualified Code Commit:** `ef4a5d0ba7f9e4921d46e187db115630a4de145b`
**3-OS CI Run:** `51735560742` (`https://github.com/lntangu/amde-v8-foundation/actions/runs/51735560742`) — **`5/5` SUCCESS, `0` Node.js 20 warnings, `0` sklearn `C` FutureWarnings**
**AGKTI Baseline:** `c90abbb` (clean export from `ae12fa5`, `agkti-eng-pkg/1.1.0`, `package_sha256: af4897f3de5335852543324444c132d37c807ec8b9f9edce2dcb4d238dd02d9e`, `29` rules, `PR-029` **`ACTIVE` / `VERIFIED`** via `PROBE-010`, `DEF-V75-005` **`FIXED_VERIFIED`**)
**V7.5 Baselines (Untouched):** `v7.5.0-foundation-freeze` (`980b7d5`), private patch `v7.5.1` (`37b0eb8`, CI `51733912053` `5/5` PASS)

## Subsystem Qualification Matrix

| Slice / Phase | Status | Evidence |
|---|---|---|
| M1 — `LogisticRegression` `C` vs `alpha` | `QUALIFIED` | `src/amde_v8/compat.py` signature-based dispatch (`alpha=1/C` on `sklearn>=1.10`, `C` on `<1.10`), `SKLEARN_C_FUTURE_WARNINGS=0` across all 5 CI cells |
| N — AGKTI `PR-029` / `PROBE-010` | `QUALIFIED` | Narrow AST probe (`_eval_node`, `step_program_ref` only; zero FP on `node_count` / `helpers.py`); live `v7.5.0` `FAIL` → `v7.5.1` `PASS` → `V8` `PASS`; `74/74` AGKTI tests |
| O — Slice 4.1 `WorldModelEngine` | `QUALIFIED` | `src/amde_v8/world_model.py`, canonical `WalEventLedger` replay (`2.04 ms` for 100 entities), contradictions, snapshots, illegal transition & ungrounded relation guards |
| P — Slice 4.2 `ValueOfInformationEngine` | `QUALIFIED` | `src/amde_v8/voi.py`, distinct IG/EI/utility/regret/cost, honest `UNCALIBRATED` (<10 samples), Brier/ECE/drift, stopping criteria, 5-policy replay benchmark (`2.05 ms` / 200 candidates) |
| Q — Slice 4.3 `ControlledResearchCoordinator` | `QUALIFIED` | `src/amde_v8/research_intelligence.py`, reuses Slice 3 verifier/challenger + WorldModel + VOI + KnowledgeAtlas (`151.03 ms` end-to-end, `27.64 MB` peak RSS no heavy ML) |
| R — Slice 4.4 `ControlledSelfEvolution` | `QUALIFIED` | `src/amde_v8/evolution.py`, proposal-only CAS+WAL ledger with fail-closed `SecurityBoundaryError` blocking protected paths without human approval & unverified/regressing patches |
| S — Performance & Resource Hygiene | `VERIFIED` | See `evidence/phase_s_benchmark.json` |
| T — Cross-OS Qualification | `QUALIFIED` | `5/5` CI green, 10/10 wheels SHA-256 verified (`evidence/v8_phase_t_wheel_checksums.json`) |

All known limits remain honestly preserved (`memory_limit_enforced: false` unprivileged; Intel macOS `NOT_TESTED`; `VOI` `UNCALIBRATED` <10 historical samples; 7 acronyms `UNRESOLVED_SPECIFICATION`; private only, no public release or PyPI).
