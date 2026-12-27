# AMDE V8.0.0 — Separate Owner-Authorized Manifest & Root Layout Migration Proposal (`PROPOSED`)

> **Why this is NOT applied directly on PR #59:** `86/93` tracked root files, `388/388` `reports/`, `83/83` `results/`, `20/20` `web/`, `pyproject.toml`, `MANIFEST.in`, `src/amde/runtime/amde2.py`, and `.github/workflows/v7-rust-acr.yml` are **frozen inside the immutable V7.1.1 release manifest (`SHA256SUMS.txt`, `1,274` entries)** enforced by `verify_v7_5_provenance.py` in CI (`AIM ULTRA Foundation`). Moving or editing them without bumping the release baseline would break provenance verification.

## 1. Proposed Package Metadata & Security Changes (`pyproject.toml` & `MANIFEST.in`)
1. Bump root version from `7.1.1` → `8.0.0rc2` / `8.0.0` (aligning `amde_v8` and `amde_v75` metadata; keep `v7.1.1` Git tag immutable).
2. Move `lightgbm>=4.0`, `xgboost>=2.0.0`, `catboost>=1.2.0`, `pandas>=2.0`, and `matplotlib>=3.7` from base `dependencies` into explicit extras (`[gbdt]`, `[viz]`, `[v7-compat]`) so `CLASSIC` / `AIM` / `FULL` core wheels carry zero optional GBDT CVE exposure (`lightgbm==4.7.0` `CVE-2026-92786`).
3. Raise `[signing]` extra (`pyproject.toml:80`) from `cryptography>=42.0` → **`cryptography>=50.0.0`** (closes 6 distinct advisories found in host `46.0.5`).
4. Add `pillow>=13.1.0` constraint in optional vision/viz extras once Pillow `13.1.0` publishes (`CVE-2026-137940`).
5. Upgrade CI build tooling floor to `setuptools>=84.1.0`.
6. Add `prune rust/amde_v75_core/target` to `MANIFEST.in` so dirty-tree `sdist` matches clean `1.41 MiB`.
7. Bound `BACKUP_MANIFEST.json` reads in `src/amde/runtime/amde2.py` and add top-level `permissions: contents: read` to `.github/workflows/v7-rust-acr.yml`.

## 2. Proposed Root Clutter Relocation Map (`37` Historical V7.1.1-Frozen Files via `git mv`)

| Historical Group | Count | Current Path | Proposed Target |
|---|---:|---|---|
| AMDE 2.0 6-hour scripts | `2` | `AMDE2_*.ps1` | `docs/historical/v2/` or `scripts/historical/v2/` |
| AMDE 3.0 benchmark/ablation dumps | `9` | `AMDE_3.0_*.{json,csv}` | `evidence/historical/v3/` |
| Old campaign `FINAL_*` reports | `7` | `FINAL_*.{md,json,txt}` | `docs/historical/campaigns/pre_v7/` |
| V7 Alpha docs/reports | `11` | `AMDE_V7_ALPHA_RELEASE_NOTES.md`, `V7_ALPHA_*.md`, `V7_FINAL_ROADMAP.md` | `docs/historical/v7_alpha/` |
| Windows 1.x / 2.0.x install notes | `8` | `WINDOWS_INSTALL_*.md`, `WINDOWS_PATCH_INSTALL_1.1.1.md`, `WINDOWS_2_0_1_VERIFICATION.md` | `docs/historical/install_guides/` |

## 3. Execution Steps for Owner-Authorized PR (Post-PR #59 Merge)
1. Apply Section 1 & Section 2 changes via `git mv` on a dedicated `chore/v8.0.0-manifest-and-layout-bump` branch.
2. Update `docs/` and CI references pointing to relocated root files.
3. Freeze a **new** V8.0.0 release manifest (`SHA256SUMS_V8.txt`) while leaving the historical `v7.1.1` tag and `SHA256SUMS.txt` archival snapshot untouched in `AMDE-v7.1.1-source.zip`.
4. Verify full `37/37` cross-platform CI + clean wheel/sdist + `pip-audit` + `cargo-audit` + SHA-pinned GitHub Actions + keyless OIDC Sigstore signing.
