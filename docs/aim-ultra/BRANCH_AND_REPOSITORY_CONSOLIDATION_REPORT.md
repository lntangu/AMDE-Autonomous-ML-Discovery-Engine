# AMDE Branch, PR & Worktree Consolidation Report

**Policy:** Read-only audit of external/historical branches and worktrees. Zero force-pushes, zero history rewrites, zero deletions of user worktrees, and protected `v7.1.1` / `SHA256SUMS.txt` kept byte-identical.

## 1. Key Reference Ancestry Matrix (vs `63095b7`)
| Ref | Commit | Ancestor of `63095b7` | Ahead / Behind | Status / Action |
|---|---|---|---|---|
| `v7.1.1` (tag `4ea46e66...`) | `7b033ec7e48f44dcb48f5de8e227ae3a91621c46` | Yes | 0 / 54 | Protected historical release |
| `05cda25` (`aim_ultra_architecture_plan`) | `05cda2582ca30300db63b6abd3bb2dc3739e3219` | Yes | 0 / 102 | Legacy source preserved untouched |
| `879f984` (`origin/research/aim-ultra-foundation`) | `879f98456914bb691ff4028d29f43d28d5db3e2c` | Yes | 0 / 47 | Incorporated ancestor |
| `b9c30ff` (`origin/research/vcfe-blind-v2`) | `b9c30ffe08c2a2ffa49c4a95a053f97ce132a011` | Yes | 0 / 38 | Incorporated ancestor (evidence frozen) |
| `eeda039` (`origin/research/aim-ultra-completion`) | `eeda039140c222030b77bc8c1f5f169db0e443a2` | Yes | 0 / 32 | Incorporated ancestor |
| `8c38d437` (`research/aim-ultra-consolidation-slice`) | `8c38d437dfb01d245f2801d904693a158858bd9b` | Yes | 0 / 27 | Incorporated ancestor |
| `45374f6` (Quota Ops v1.1 freeze) | `45374f6dcc9877dfd952fd4f2a000a571ce2b671` | Yes | 0 / 26 | Frozen (`0` diffs in `scripts/quota_ops/`) |
| `350a08b` (`aim-ultra/m6-final-qualification`) | `350a08b53ddae4250a92d8a85852ce9d60ed340d` | Yes | 0 / 17 | Preservation branch (untouched) |
| `5c0ddb9` (`PR #42`, `branding/amde-official-identity`) | `5c0ddb9a8dfdab92ceb60e4f5b18e10cfc277717` | No | 14 / 54 | Superseded by PR #43 (`690d6e2`) |
| `1c7b138` (`origin/release-amde-automl`) | `1c7b138f55ba0ff1ad39670966c6f999b5e6f06b` | No | 16 / 54 | Public docs/archive cherry-checked out |
| `690d6e2` (`PR #43`, `branding/add-approved-amde-logo`) | `690d6e2fcdd658fbfd37057ab12ebb58c5f77533` | No | 18 / 54 | Emblem + `README.md` selectively integrated |

## 2. Selective Integration Applied on `amde/v7.5-foundation`
Because `SHA256SUMS.txt` is protected (`aedc09d1...`), `690d6e2` and `origin/release-amde-automl` were **not** merged wholesale. Instead, 8 public branding/archive files were checked out cleanly:
- `assets/branding/amde-symbol.png` (`690d6e2`, Git blob `2f0fad59886fda775c5f1cdb74e44f3aff00b14a`, SHA-256 `c6f7aec619b136dba8d76a17bb75c87d4d77b272cf497309f33c02f206951509`, visually verified monochrome emblem + wordmark)
- `README.md` (SHA-256 `c6218f3593b979fb9d8002ce271a7402f23f818b41b477c7d53a94218141de64`, registered as **5th explicit delta** in `manifests/v7.5/V7_5_PROVENANCE_DELTA.json`; `v7_1_1_unchanged_count = 1269`)
- `archive/ARCHIVE_INDEX.md`, `archive/TAG_ARCHIVE_MANIFEST.json`
- `docs/AMDE_V7_1_1_TECHNICAL_OVERVIEW.md`
- `docs/championship/GC2_ULTIMATE_001_HISTORICAL_PUBLICATION.md`, `docs/championship/GC2_ULTIMATE_001_STAGE_B_STANDINGS.csv`
- `scripts/archive_tag_snapshots.py` (`--help` verified exit `0`)

`scripts/release/verify_v7_1_public_surface.py` passed (`33 active surfaces checked, allowlist=13 prefixes`).

## 3. Worktree Inventory Summary (Read-Only)
`git worktree list --porcelain` reports **`34` registered worktrees** (**`9` prunable** pointing to missing temp/old paths, **`8` detached HEAD**), spanning:
- **Active canonical remediation workspace:** `AIM_ULTRA_GEMINI_WORKSPACE` (`amde/v7.5-foundation`)
- **Preserved read-only baselines:** `quota_ops_remediation` (`edcc838`), `aim_ultra_architecture_plan` (`05cda25`), `amde-aim-ultra` (`8c38d437`), `amde-branding-wt` (`690d6e2`), `amde-brand-identity-pr` (`5c0ddb9`), `amde-aim-v3` (`94ea47f3`)
- **Historical GC2 / V7 / OpenCode / Codex worktrees:** retained intact. Owner may optionally run `git worktree prune` (for the `9` missing-dir entries) after confirming no external tool depends on them.
