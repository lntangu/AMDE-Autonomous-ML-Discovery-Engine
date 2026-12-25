# Final Repository Validation Report (Phase I)

- **Generated (UTC):** `2026-12-25T10:03:42Z`
- **Tree validated:** Integrated `develop` (`b2def54c3731893aac6c0b5c1cd30a13642ee12b` + Phase A/E/I reports)
- **Governance validator (`--require-branches --require-failure-records`):** **`PASS`** (`0` errors, `18` records, `9` prevention rules, `protected_tags_status=PASS`, `branches_status=PASS`, `archive_binaries_status=PASS`).
- **Ruff lint (`src tests scripts/validate_governance.py --select F,B,E9`):** **`All checks passed!`**
- **Full pytest suite (Linux WSL2, native `v7.5.1` wheel):** **`78 passed, 1 skipped`** (Windows-only lifecycle test skipped on Linux; executed on `windows-latest` in GitHub Actions CI).
- **Failure-knowledge evidence links:** `0` missing (`MISSING_FK_EVIDENCE_LINKS: []`).
- **Local `file:///` links in `docs/` & `README.md`:** `0`.
- **External immutable baselines:** V7.5 `980b7d56...`, AGKTI `c90abbb8...`, upstream `05cda258...`, AIM ULTRA GA `8122a335...` (all unchanged).
- **V8 RC tags:** `v8.0.0rc1`, `v8.0.0rc1-aim`, `v8.0.0rc1-classic`, `v8.0.0rc1-full` (all peeling to `22183207b6da69b47bd3dd03ffa891f30f4e7dc9`, unchanged). `v7.5.0-foundation-freeze` remains local-only in V8 / canonical on `lntangu/amde-v75-foundation`.
