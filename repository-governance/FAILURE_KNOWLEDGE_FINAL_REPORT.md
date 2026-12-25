# Failure Knowledge Final Integration Report (Phase D)

- **Generated (UTC):** `2026-12-25T10:03:42Z`
- **Source Branch / PR:** `failure-knowledge` (`bdf9313790116d0abe2e696a43042088cccac3c2`) → **PR #8** (CI `51766830187`: **`5/5 PASS`**) → merged into `develop`.
- **New records added during consolidation (5):** `FK-V75-EGRAPH-FFI`, `FK-V75-POSIX-DRAIN`, `FK-V75-DNS-REBIND`, `FK-V75-MOD-CACHE-ID`, `FK-V75-AGKTI-LEGACY-PATHS`.
- **Total verified records on `develop` (and promoted to `main` via PR #9):** `18` (`18` verified root causes, `9` linked prevention rules, `0` fabricated/unverified).
- **Exact lifecycle counts:** `10` `REGRESSION_VERIFIED`, `5` `CLOSED`, `2` `DEFERRED`, `1` `OPEN`.
- **Post-merge link remediation:** Remapped `8` `failure-knowledge/` files to canonical `docs/` paths and refreshed `FK-MEM-HARD-LIMIT.json` hash for `docs/releases/V8_FINAL_RC_CLOSEOUT_AND_GA_DECISION.md` (`e2f058910cc8b57d4d8d728640e68beec0cb2bba496139857cdeaf6bb8bce072`).
- **AGKTI boundary:** Canonical AGKTI (`c90abbb8b4ee5bcd8562746301da4b68d3d3a568`, package `1.1.0`) remains untouched and read-only.
- **Validation:** `validate_governance.py --require-failure-records` → **`PASS` (`0` errors)**; `MISSING_FK_EVIDENCE_LINKS: []`.
