# AMDE Single-Repository Unification Master Report

- **Generated (UTC):** `2026-12-25T10:51:54Z`
- **Official Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine` (`public`, single source of truth)
- **Overall Verdict:** **`PASS_WITH_LIMITATIONS`**
- **V8 Repository Deletion:** **`BLOCKED`** (token lacks `delete_repo` scope — see [`V8_REPOSITORY_DECOMMISSION_REPORT.md`](V8_REPOSITORY_DECOMMISSION_REPORT.md))

## Key Outcomes
- Integrated `release-amde-automl` (`1c7b138`), **AIM ULTRA GA** (`8122a335`, 0 conflicts), **approved branding** (`690d6e2`, 0 conflicts), **V7.1.1 benchmark scaffold** (`d47ead3`, 0 conflicts), **OMEGA v3.0** (`benchmarks/OMEGA/v3.0/*`), and **254 sanitized V7.5/V8 files** (`e46a7fb`).
- Single package authority: `amde-automl` `7.1.1` with unified CLIs (`amde`, `amde2`, `amde-v6`, `amde-v7`, `amde-arena`, `amde-ultra`, `aim-ultra`, `amde-v75`, `amde-v8`) and optional V8 extras.
- Five synchronized long-lived branches (`main`, `develop`, `experiment`, `docs`, `failure-knowledge`); `SHA256SUMS.txt` byte-identical to `v7.1.1` (`aedc09d1...`).
- Protected artifacts (`results/arena/official/*`, `research/v6/artifacts/*`, `reports/v7/omega_confirmatory_v1.json`, tag `v6.0.0`, `aim-ultra-ga-20261224`) and protected branches (`release-amde-automl`, `amde/v7.5-foundation`) completely untouched.
- Full 17-report audit trail inside `repository-governance/`.
