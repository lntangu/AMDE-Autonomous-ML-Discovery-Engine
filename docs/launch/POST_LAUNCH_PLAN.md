# AMDE V6 — Post-Launch Operations & V6.1 Iteration Plan

**Status:** `PREPARED — EXECUTION BEGINS AFTER OWNER PUBLISHES LAUNCH CAMPAIGN`

---

## 1. Community Triage & Maintainer SLA Targets

| Window | Maintainer Focus | Actions |
|---|---|---|
| **Day 0 – Day 1 (Launch Day)** | Real-time technical Q&A + install failures | Monitor HN/Reddit/GitHub Issues continuously during launch hours; reproduce every installation or traceback report on Ubuntu + Windows clean venvs; never defensive-argue critiques of V5 classification-only limit or V2 Arena standings. |
| **Week 1** | Adoption friction & external verifier feedback | Tag issues cleanly (`bug`, `install`, `regression-request`, `arena-reproduction`, `documentation`); ship `6.0.1` patch release if any clean-venv install or Windows path regression surfaces. |
| **Weeks 2 – 4** | First external reproductions & top-5 blockers | Synthesize top 5 real user adoption blockers into milestone `v6.1.0`; welcome external third-party PRs running `amde-arena verify` / independent runner qualification on `official_novelty_qual_v2_1` candidates. |

---

## 2. Candidate V6.1 Engineering Roadmap (Evidence-Driven, Pending User Demand)

1. **`AMDERegressor` Tabular Support:** Eliminates the `25%` unsupported rate observed on regression tasks in Arena V2 (`official_automl_qual_v2`).
2. **Expanded Beyond-IID Benchmark Suite:** Grow Beyond-IID Arena evaluation from `n=1` (`INCOMPLETE`) to `>= 6` grouped/temporal datasets for statistical power.
3. **Validation Conditioning Penalty in `amde.v6`:** Address the Experiment 2 finding where high-condition-number divergence (`OOD1_highdim_quad`) hurt `seed=37` selection while `seed=23` generalized well (`0.8383`).
4. **Optional Regression / Benchmark Integrations:** Clean adapters for TabPFN / TabM / OpenEvolve in isolated container profiles.
