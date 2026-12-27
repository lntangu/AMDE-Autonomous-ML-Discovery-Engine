# AMDE `scripts/` — Active Tooling & Historical Runners

## Active Scripts (CI, Governance, Security, Packaging & Doc-Cited Reproducibility)
- `security_supply_chain_audit.py` — AST/secret scan + CycloneDX SBOM (CI-wired).
- `validate_governance.py` — Repository/tag/failure-knowledge governance validator (CI-wired).
- `archive_tag_snapshots.py` — Downloads & verifies commit-pinned Git tag archives.
- `run_round6_validation.py` — Reproduces `evidence/v8_round6_release_evidence.json` (7-scenario survival Clopper-Pearson simulation + 1k/10k WAL scaling).
- `run_aim_six_workload_benchmark_v2.py`, `run_aim_six_workload_benchmark_v3.py` — Doc-referenced AIM benchmark runners.
- `run_external_benchmark_v2.py`, `run_external_benchmark_v3.py`, `run_regression_ensemble_eval.py`, `run_v8_global_benchmark.py`, `run_voi_world_model_calibration.py`, `run_voi_world_model_v2_104plus.py` — Doc-referenced research runners.
- `aim_ultra/` — Provenance & research manifest validators (`verify_v7_5_provenance.py`, `verify_research_manifest.py`).
- **Frozen V7.1.1 entries (`72` direct scripts):** Kept at canonical paths inside immutable `SHA256SUMS.txt`.

## Historical Campaign Runners (`scripts/historical/`)
`24` completed campaign scripts (zero `src/`/`tests/`/`.github/`/`docs/`/active-`scripts/` references) were relocated via `git mv` (`R100`, byte-preserved) into `scripts/historical/` to reduce direct clutter while preserving full Git history and provenance.

*Notes:*
- `8` of those byte-preserved scripts (`run_phase_aa..ae.py`, `run_phases_v_x_y.py`, `run_classic_adaptive_stress.py`, `run_regression_ensemble_eval_v2.py`) compute `Path(__file__).resolve().parents[1]`; to re-execute them directly, adjust to `parents[2]` or check out the pre-move commit `629181f`.
- Historical pointers in `experiments/reproducibility/REPRODUCIBILITY_GUIDE.md`, `experiments/algorithms/ALGORITHM_INVENTORY.md`, and `repository-governance/` record the original pre-move paths.
