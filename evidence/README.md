# AMDE `evidence/` — Structured Evidence Index

All `evidence/*.json` files remain at their canonical paths to preserve existing cross-references, `manifests/research/SHA256SUMS_AIM_ULTRA.txt`, and historical provenance.

## Protected Immutable Anchors (Never Alter)
- `aim_six_workload_benchmark_v1.json`, `v2.json`, `v3.json`, `v3_reval.json` (exact SHA-256s verified in Round 5/6 CI & audits).
- `docs/aim-ultra/QUAL003_EXTERNAL_RECEIPT.json`, `QUAL003_REPLAY_PACKAGE.json` (outside `evidence/`, similarly immutable).

## Current V8 Release & Consolidation Evidence
- `repository_inventory.json` — Complete forensic classification of all tracked files (V7.1.1-frozen vs free, LOC, bytes, duplicates, callers).
- `v8_round6_release_evidence.json` — 7-scenario survival Clopper-Pearson simulation, `N=1,000`/`N=10,000` WAL scaling, live `pip-audit` (195 pkgs) & `osv.dev` (30 + 151 crates).
- `v8_round5_hardening_and_profiles.json` — Incremental WAL scaling, `BC300` phase breakdown, 6-workload `governed_deterministic` vs `extreme_performance`, 50-seed FWER.
- `v8_round4_performance_profile.json` — Round 4 cold imports, CLI, Domain Packs, `governed` vs `extreme`.
- `phase_k_ceiling_challenge_v1..v3.json`, `v8_round2_performance_profile.json`, `v8_final_rc_profile.json`, `v8_product_e2e_profile.json` — Historical performance evidence (all negative & rejected results preserved).

## Domain, Security & Supply-Chain Evidence
- `amde_v8_security_audit.json`, `amde_v8_sbom.json`, `phase_ae_sbom.json`, `ci_wheel_checksums.json`, `v8_rc1_closeout_manifest.json`.
- `AMDE_V8_CAPABILITY_INVENTORY.json`, `AMDE_V8_QUALIFICATION_MATRIX.json`.
- `external_automl_benchmark_v1..v3.json`, `external_ranking_ablation_v3.json`, `external_survival_reconciliation_v3.json`.
- `aim_v3_*`, `aim_voi_cal_diagnosis_v1.json`, `classic_*`, `domain_packs_*` — Research and historical audit outputs preserved untouched.
