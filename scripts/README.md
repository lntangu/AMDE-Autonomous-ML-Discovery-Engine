# `scripts/` — Operational, Audit, Release & Historical Scripts

| Group | Purpose |
|---|---|
| `scripts/validate_repo_layout.py` | **Active safeguard:** root allowlist, directory indexes, tracked-cache check, `src/amde_v8/` personal-path guard, core README link check, immutable V7.1.1 hash check |
| `scripts/validate_governance.py` | **Active safeguard:** failure-knowledge schema, governance files, protected tags, binary archive allowlist, secrets |
| `scripts/security_supply_chain_audit.py` | **Active release tool (`1.3.0`):** AST/secret scans, clean CycloneDX 1.5 SBOM with BFS runtime reachability, live `pip-audit`/`cargo-audit` ingestion |
| `scripts/release/` | `verify_release_tag_signature.py` (GPG/SSH tag signing preflight gate) and `verify_v7_1_public_surface.py` |
| `scripts/aim_ultra/` | `verify_v7_5_provenance.py` dual-anchor provenance verifier |
| `scripts/run_full_test_suite.py`, `scripts/generate_manifest.py`, `scripts/verify_manifest.py` | Legacy V7.1.1 test/manifest utilities *(do NOT run `generate_manifest.py` on V7.5/V8 branches — it would overwrite immutable V7.1.1 `SHA256SUMS.txt`!)* |
| `scripts/anmc_train/` | Experimental/offline ANMC training & registry scripts (require external cached datasets/weights) |
| `scripts/historical/` | Preserved one-off campaign & phase evaluation scripts (retained for reproducibility; not runtime dependencies) |
