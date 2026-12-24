# AMDE Branch Strategy & Release Governance

**Updated:** 2026-12-24 (UTC+07:00)

## 1. Authoritative Branch Roles

| Branch | Role | Policy |
|---|---|---|
| `release-amde-automl` | **Current GitHub default & stable release branch (`v7.1.1`)** | Protected release baseline (`1c7b138`). Do NOT rename to `main` right now because PyPI metadata, Cloudflare Pages, existing URLs, docs, and release-candidate gates reference `release-amde-automl`. |
| `amde/v7.5-foundation` | **Canonical V7.5 / AIM ULTRA integration branch** | Hosts V7.5 foundation, AIM ULTRA completion, SLM removal, CI/provenance guards, and PR candidate targeting `release-amde-automl`. |
| `v7.1.1`, `v7.1.0`, `v6.0.0`, ... | **Immutable release tags** | Never move, delete, or force-update. |
| `research/*`, `audit/*`, `gc2/*`, `branding/*` | **Historical / topic / PR branches** | Retain until audited as fully superseded or merged; never delete branches holding unique commits or historical evidence. |

## 2. Why `main` Is Not Introduced Now

Switching the default branch from `release-amde-automl` to `main` would break:
- `pyproject.toml` Documentation URL (`blob/release-amde-automl/...`)
- `.github/workflows/publish-pypi.yml` dispatch branch check
- `.github/scripts/release-candidate-gate.cjs` `RELEASE_BRANCH`
- External links in `README.md`, PyPI, and Cloudflare Pages.

Keep `release-amde-automl` as the canonical default/release branch until a dedicated breaking-URL migration is approved.

## 3. Naming, Merge & Release Rules

- **Feature / fix branches:** `feat/<scope>`, `fix/<scope>`, `docs/<scope>`, `ci/<scope>`, `research/<topic>`.
- **Integration path:** Short-lived branch -> Pull Request -> mandatory CI (`AMDE CI`, `AIM ULTRA Foundation`, `QUAL-003 Cloud Host Replay`, `AMDE V7 Rust & CUDA-Free ACR CI`) -> human review -> merge.
- **No force-push / no history rewrite** on any pushed branch or release tag.
- **Release tagging:** Only create annotated tag `v<MAJOR>.<MINOR>.<PATCH>` after `AIM_ULTRA_GO` (including valid third-party `QUAL-003 / Q-10` receipt, reconciled `pyproject.toml` version, updated `publish-pypi.yml` & `release-candidate-gate.cjs`, and explicit owner approval).
- **Hotfixes:** Branch from the affected release tag (`fix/<version>-<issue>`), verify with targeted + full suite, merge via PR, tag patch version.
- **PyPI publishing:** Never triggered automatically by documentation or PR pushes; requires explicit owner dispatch after `RELEASE_GO`.

## 4. Open PR & Remote Branch Disposition (2026-12-24)

- `origin/release-amde-automl` (`1c7b138`): active default branch (`v7.1.1` + PR #37/#38 + GC2-001 docs).
- `origin/branding/add-approved-amde-logo` (PR #43) & `origin/branding/amde-official-identity` (PR #42): approved emblem already integrated into `amde/v7.5-foundation`.
- `origin/research/aim-ultra-foundation`, `origin/research/aim-ultra-completion`, `origin/research/vcfe-blind-v2`, `origin/research/vcfe-v3-dev-iteration-{2,3,4}`: preserved read-only historical research lineage.
- `origin/audit/gc2-forensic-qualification-20261221` (PR #39), `origin/gc2/*` (PR #36), `origin/research/amde-gc2-*` (PR #27/#28), `origin/research/v7.1.1-independent-comprehensive-benchmark` (PR #35): preserved untouched pending separate GC2/benchmark decisions.
- **Safety backup (local):** `backup/pre-github-pub-f683827` -> `f683827ffc3c1eb542d512ba4c2f57b08b016a91`.
