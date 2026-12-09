# AMDE v6 Research Roadmap

**Branch:** `research/amde-v6-foundation`  
**Status:** Active Experimental Foundation (`v6.0-alpha`, separate from `v5.1.1` AutoML maintenance line)

---

## Phased Execution Plan

| Phase | Milestone | Success Criteria & Decision Gate |
| :--- | :--- | :--- |
| **Phase 0** | Repository Forensic Audit | Complete code-verified mapping of Layers 1–3, doc vs code discrepancies, preserve/replace/isolate table (`AMDE_V6_REPOSITORY_FORENSIC_AUDIT.md`). |
| **Phase 1** | Prior-Art Intelligence & Track Selection | Verified primary citations across AlphaEvolve, OpenEvolve, CodeEvolve, ShinkaEvolve, DGM, AI Scientist, Lion, eggp, DreamCoder, MAP-Elites; 8-metric track scoring selecting Track 01+04 & Track 05 (`PRIOR_ART_AND_COMPETITIVE_ANALYSIS.md`). |
| **Phase 2** | Modular Architecture (`src/amde/v6/`) | `ir.py`, `egraph.py`, `qd_archive.py`, `operators.py`, `benchmarks.py`, `meta_policy.py`, `memory.py`, `sandbox.py`, `verifier.py`, `engine.py` implemented cleanly without touching v5 modules. |
| **Phase 3** | Unit, Differential & Isolation Verification | `tests/unit/test_v6_foundation.py` (18+ unit tests) verifying all 9 native baselines against reference NumPy & pure-Python interpreters (`< 1e-5`), E-Graph soundness, strict budget parity, single-use OOD seal, sandbox timeout, and clean Windows/Linux ledger teardown. |
| **Phase 4** | Discriminating Experimental Campaigns | Run Experiments 1 (8-method ablation, 5 seeds), 2 (8-family Sealed OOD + PyTorch MLP transfer vs 9 baselines), and 3 (Controlled Meta-Discovery + rollback test) locally on 6 CPU cores (`scripts/v6/run_v6_campaigns.py`). |
| **Phase 5** | Empirical Audit & Epistemic Classification | Populate `EXPERIMENT_RESULTS.md` and `AMDE_V6_RESEARCH_REPORT.md` strictly from SHA-256 verified JSON/CSV outputs; label every claim `VERIFIED`, `EXPERIMENTALLY_SUPPORTED`, `PROMISING_BUT_UNVERIFIED`, `REJECTED`, or `BLOCKED`. |
| **Phase 6** | Future Horizons (Post-Milestone) | Extend `AlgIR` to stochastic parameter-wise Hessian-free second-order sketches / layerwise matrix ops (`2D MAT` IR type) and optional LLM hypothesis seeding *outside* the critical verification path, scaled on GPU/cluster hardware. |
