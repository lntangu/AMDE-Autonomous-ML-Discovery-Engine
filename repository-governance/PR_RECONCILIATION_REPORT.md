# Pull Request, Branch & Ruleset Reconciliation Report

- **Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine` (`public`)
- **Reconciliation Baseline `main`:** `2d6ccf757f05003fde9793be546f47ec61da4f5e`
- **Verified Offline Recovery Bundle:** `AMDE_PRIMARY_FULL_20261225_104654Z.bundle`
  - **SHA-256:** `d2bb8985c786a7873599e513e882e3345197f6b9baa23757a067645dee5f09cf`
  - **Verification:** `git bundle verify` -> `okay` (84 refs)

## Closed Open Pull Requests (10/10 Reconciled -> 0 Open)

| PR | Head Branch | Head SHA | Base | Ancestor of `main` | Disposition |
|---|---|---|---|---|---|
| `#44` | `amde/v7.5-foundation` | `8122a3351200aab06ead76271b856b61373308eb` | `release-amde-automl` | Yes | Closed (superseded by unified `main`; protected branch & `aim-ultra-ga-20261224` tag preserved) |
| `#43` | `branding/add-approved-amde-logo` | `690d6e2fcdd658fbfd37057ab12ebb58c5f77533` | `release-amde-automl` | Yes | Closed (integrated into `main`) |
| `#41` | `research/vcfe-v3-dev-iteration-3` | `41086eef2c56cf29e1eeba93a86e289de5bd3780` | `research/vcfe-v3-dev-iteration-2` | Yes | Closed (integrated into `main`) |
| `#40` | `research/vcfe-v3-dev-iteration-2` | `1283a17ef70d05793742065e60107fd6d07eea12` | `research/aim-ultra-completion` | Yes | Closed (integrated into `main`) |
| `#35` | `research/v7.1.1-independent-comprehensive-benchmark` | `d47ead3157f4a965caac78eba40aedc06a9d56b9` | `release-amde-automl` | Yes | Closed (integrated into `main`) |
| `#42` | `branding/amde-official-identity` | `5c0ddb9a8dfdab92ceb60e4f5b18e10cfc277717` | `release-amde-automl` | No | Closed (`SUPERSEDED` by approved PR `#43`; preserved offline) |
| `#39` | `audit/gc2-forensic-qualification-20261221` | `f2bec6812d977fc0863c0f96fb1de1e27e3f5c58` | `gc2/neutral-interleaved-scheduler` | No | Closed (`HISTORICAL_NO_GO_ARCHIVED`; not merged into `main`) |
| `#36` | `gc2/neutral-interleaved-scheduler` | `e0ae1ecbc63a9d2dc043b6dd88701b7e738e4e51` | `gc2/self-hosted-official-launch` | No | Closed (`HISTORICAL_NO_GO_ARCHIVED`; not merged into `main`) |
| `#28` | `research/amde-gc2-one-day` | `3a090bdf76e5ff114d6eb60c3a3e4724893ae345` | `research/amde-global-championship-ii` | No | Closed (`HISTORICAL_NO_GO_ARCHIVED`; not merged into `main`) |
| `#27` | `research/amde-global-championship-ii` | `3e3275546c6ddf63eccfd1aaa91424d73a7a7574` | `release-amde-automl` | No | Closed (`HISTORICAL_NO_GO_ARCHIVED`; not merged into `main`) |

## Deleted Unprotected Remote Branches (11 Removed — All Preserved in Bundle)

1. `audit/gc2-forensic-qualification-20261221` (`f2bec681...`)
2. `branding/add-approved-amde-logo` (`690d6e2f...`)
3. `branding/amde-official-identity` (`5c0ddb9a...`)
4. `gc2/neutral-interleaved-scheduler` (`e0ae1ecb...`)
5. `gc2/self-hosted-official-launch` (`2d864729...`)
6. `research/aim-ultra-completion` (`eeda0391...`, ancestor of `main`)
7. `research/amde-gc2-one-day` (`3a090bdf...`)
8. `research/amde-global-championship-ii` (`3e327554...`)
9. `research/v7.1.1-independent-comprehensive-benchmark` (`d47ead31...`, ancestor of `main`)
10. `research/vcfe-v3-dev-iteration-2` (`1283a17e...`, ancestor of `main`)
11. `research/vcfe-v3-dev-iteration-3` (`41086eef...`, ancestor of `main`)

*(Earlier migration also deleted 4 zero-PR branches: `docs/omega-v3-public-audit`, `research/aim-ultra-foundation`, `research/vcfe-blind-v2`, `research/vcfe-v3-dev-iteration-4`.)*

## Remaining Protected Remote Branches (7 Total, All `protected=true`)

| Branch | Role | Protecting Ruleset |
|---|---|---|
| `main` | Default canonical product branch | `unified-five-branch-protection` (`30495101`) |
| `develop` | Integration branch | `unified-five-branch-protection` (`30495101`) |
| `experiment` | Research & experiment branch | `unified-five-branch-protection` (`30495101`) |
| `docs` | Documentation branch | `unified-five-branch-protection` (`30495101`) |
| `failure-knowledge` | Failure records & prevention rules | `unified-five-branch-protection` (`30495101`) |
| `release-amde-automl` | Immutable historical release anchor (`1c7b138f...`) | `release-amde-automl-protection` (`30416979`) |
| `amde/v7.5-foundation` | Immutable AIM ULTRA GA anchor (`8122a335...`) | `amde-v7-5-foundation-protection` (`30416981`) |

## Active GitHub Repository Rulesets (4)

- `26504880` — `AMDE` (`active`)
- `30416979` — `release-amde-automl-protection` (`active`)
- `30416981` — `amde-v7-5-foundation-protection` (`active`)
- `30495101` — `unified-five-branch-protection` (`active`, `deletion` + `non_fast_forward` on `main`, `develop`, `experiment`, `docs`, `failure-knowledge`)
