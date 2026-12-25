# Experiment Workstream Consolidation Report (Phase C)

- **Generated (UTC):** `2026-12-25T10:03:42Z`
- **Source Branch / PR:** `experiment` (`63d014991f89e112b0391b6aa65e9c431cb3cb05`) → **PR #7** (CI `51766826316`: **`5/5 PASS`**) → merged into `develop`.
- **Directory structure (11 canonical locations):** `README.md`, `INDEX.json`, `hypotheses/`, `algorithms/`, `benchmarks/`, `datasets/`, `results/`, `negative-results/`, `failed-experiments/`, `reproducibility/`, `historical/`.
- **Indexed experimental programs:** `7` (covering Slice 2 + Phase H audit, V7.5 C6 batch benchmark, and Phases AA–AE).
- **Negative results preserved verbatim:** `HYP-OPT-001` (`REJECTED`, `0/10` on `heldout_shifted_quad`), VOI calibration (`INSUFFICIENT_EVIDENCE_UNCALIBRATED`), symmetric RMSE `3.51x` inflation, noisy mini-batch `L-BFGS-B` (`8/10` losses), single-program JSON E-Graph FFI (`0.96x`).
- **Production boundary enforced:** `RegimeAwareOptimizerRouter` and experimental optimizers remain `SHADOW_MODE_ONLY` / opt-in; **0** unqualified experimental implementations promoted to production defaults.
