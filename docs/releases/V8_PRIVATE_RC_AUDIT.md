# AMDE V8 — Private Release Candidate Audit (Phases U–Z)

**Date:** `2026-12-25`
**Decision:** **`QUALIFIED_PRIVATE_RELEASE_CANDIDATE`** (**NOT** V8 GA; private repo only; no PyPI; no public release)
**Private Repository:** `https://github.com/lntangu/amde-v8-foundation` (`PRIVATE`)
**U2 Standalone Status Commit:** `93feaed96efe521305756fcd15ff2099e73ce292` (`slice4_advanced_intelligence: QUALIFIED`)
**RC Code Commit:** `f93126e1e646d61d9f5f185cb5ef6164c18a16d0`
**3-OS CI Run:** `51736810198` (`https://github.com/lntangu/amde-v8-foundation/actions/runs/51736810198`) — **`5/5` SUCCESS, `0` Node 20 warnings, `0` sklearn `C` FutureWarnings**
**Manifest:** [`evidence/v8_private_rc_manifest.json`](../../evidence/v8_private_rc_manifest.json)

## Phase Closure Summary

| Phase | Decision | Exact Evidence |
|---|---|---|
| U — Productization (`info`, `domain`, `world-model`, `voi`, `evolution`, `slice1`–`slice3` CLIs) | `PASS` | `93feaed` (U2) + `f93126e` (U3–U6); `tests/test_v8_product_cli.py`; all CLIs executed inside clean venv wheel install on 3-OS CI |
| V — Historical Data & Calibration Audit | `PASS (INSUFFICIENT_EVIDENCE_UNCALIBRATED)` | `evidence/phase_v_calibration_audit.json` — strictly disjoint seeds `5000..5009` vs `6000..6009`, `0` overlap, `brier=0.2456`, `ece=0.025`, `drift_detected=true`; VOI 5-policy replay `mean_regret=0.0` vs random `0.1522` / lowest-cost `0.2507` / highest-unc `0.1926` / none `0.4623` |
| W — Domain Pack Architecture & First 3 Packs | `PASS` | `src/amde_v8/domain_packs.py` (`VALIDATED` state, symlink-before-resolve security bug caught & fixed), 3 manifests confirmed **inside built wheel** across all 5 CI cells |
| X — Cross-Domain Evaluation | `PASS (ENGINEERING/SCIENTIFIC BENCHMARKS)` | `evidence/phase_x_cross_domain_eval.json` — 3/3 packs executed (`tabular_ml` `0.983333` / `0.0` diff, `numerical_optimization` `2` dedup / `1` rejected / `5` parity / `3` primitives, `scientific_experimentation` `HYP-OPT-001 REFUTED` / `HYP-OPT-002 VERIFIED`); `cross_domain_transfer: NOT_ESTABLISHED` |
| Y — Tiered Performance & Operational Quality | `PASS` | `evidence/phase_y_perf_benchmark.json` — cold startup `48.26 ms`, fresh `VmRSS` **`11.64 MB`** (no heavy ML), `1000`-entity WM write `305.61 ms` / replay `20.1 ms` / query `0.29 ms` (`577.7 KB`), `1000`-candidate VOI `1.96 ms`, `domain_pack_validate` `0.92 ms`, `cas_50_verify` `5.62 ms` |
| Z — Private RC 3-OS Qualification | `QUALIFIED_PRIVATE_RELEASE_CANDIDATE` | `5/5` CI (`53 passed, 1 skipped` POSIX x4; `51 passed, 3 skipped` Windows), 10/10 wheel hashes verified, zero P0/P1 blockers |
