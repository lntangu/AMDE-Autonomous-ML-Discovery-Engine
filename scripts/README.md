# AMDE `scripts/` — Operational, Audit, Release & Historical Scripts

| Group | Purpose |
|---|---|
| `scripts/validate_repo_layout.py` | **Active safeguard:** root allowlist, directory indexes, tracked-cache check, `src/amde_v8/` personal-path guard, core README link check, immutable V7.1.1 hash check |
| `scripts/validate_governance.py` | **Active safeguard:** failure-knowledge schema, governance files, protected tags, binary archive allowlist, secrets |
| `scripts/security_supply_chain_audit.py` | **Active release tool (`1.3.0`):** AST/secret scans, clean CycloneDX 1.5 SBOM with BFS runtime reachability, live `pip-audit`/`cargo-audit` ingestion |
| `scripts/release/` | `verify_release_tag_signature.py` (GPG/SSH tag signing preflight gate) and `verify_v7_1_public_surface.py` |
| `scripts/aim_ultra/` | Provenance & research manifest validators (`verify_v7_5_provenance.py`, `verify_research_manifest.py`) |
| `scripts/archive_tag_snapshots.py` | Downloads & verifies commit-pinned Git tag archives |
| `scripts/run_round6_validation.py`, `run_aim_six_workload_benchmark_v{2,3}.py`, `run_external_benchmark_v{2,3}.py`, `run_regression_ensemble_eval.py`, `run_v8_global_benchmark.py`, `run_voi_world_model_*.py` | Doc-referenced reproducibility & research runners |
| `scripts/run_full_test_suite.py`, `scripts/generate_manifest.py`, `scripts/verify_manifest.py` | Frozen V7.1.1 test/manifest utilities *(do NOT run `generate_manifest.py` on V7.5/V8 branches — it would overwrite immutable V7.1.1 `SHA256SUMS.txt`!)* |
| `scripts/anmc_train/` | Experimental/offline ANMC training & registry scripts (require external cached datasets/weights) |
| `scripts/historical/` | Preserved one-off campaign & phase evaluation scripts (not runtime dependencies); `scripts/historical/windows/` holds `10` legacy Windows `.ps1`/`.bat` scripts relocated verbatim from root |

## Historical Provenance Notes
- **Frozen V7.1.1 entries (`72` direct scripts):** Kept at canonical paths inside immutable `SHA256SUMS.txt`.
- **Relocated campaign runners (`scripts/historical/`):** `24` completed campaign scripts (zero `src/`/`tests/`/`.github/`/`docs/`/active-`scripts/` references) were relocated via `git mv` (`R100`, byte-preserved) into `scripts/historical/` to reduce direct clutter while preserving full Git history and provenance.
- `8` of those byte-preserved scripts (`run_phase_aa..ae.py`, `run_phases_v_x_y.py`, `run_classic_adaptive_stress.py`, `run_regression_ensemble_eval_v2.py`) compute `Path(__file__).resolve().parents[1]`; to re-execute them directly, adjust to `parents[2]` or check out pre-move commit `629181f`.
- Historical pointers in `experiments/reproducibility/REPRODUCIBILITY_GUIDE.md`, `experiments/algorithms/ALGORITHM_INVENTORY.md`, and `repository-governance/` record the original pre-move paths.
