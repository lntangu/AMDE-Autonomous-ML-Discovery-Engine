# V7.5 and V8 Integration Report

- Single official repository: `lntangu/AMDE-Autonomous-ML-Discovery-Engine`.
- **Preserved V6/V7/AIM ULTRA:** `src/amde/` (`amde-automl` `7.1.1`), `rust/crates/*`, `tests/{unit,integration,aim_ultra}/`, `results/arena/official/*`, `research/v6/artifacts/*`, `reports/v7/omega_confirmatory_v1.json`, `SHA256SUMS.txt` (`v7.1.1` byte-identical).
- **Integrated V7.5 & V8:** `src/amde_v75/`, `src/amde_v8/`, `rust/amde_v75_core/`, `packaging/profiles/{classic,aim,full}/`, `vendor/agkti_eng_pkg_v1.1.0/`, `evidence/`, `experiments/`, `failure-knowledge/`, `tests/test_*.py`.
- **CLI unification (`pyproject.toml`):** kept `amde`, `amde2`, `amde-v6`, `amde-v7`, `amde-arena`, `amde-ultra`, `aim-ultra`; added `amde-v75` and `amde-v8`.
- **Default production boundary:** `RegimeAwareOptimizerRouter` and experimental optimizers stay `SHADOW_MODE_ONLY` / opt-in.
