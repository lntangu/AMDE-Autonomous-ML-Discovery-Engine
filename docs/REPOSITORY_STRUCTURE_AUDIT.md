# AMDE V8 — Forensic Repository Structure Audit

- **Inventory Date:** `2026-12-27` (post-`git mv` of `24` zero-reference historical scripts into `scripts/historical/`).
- **Tracked Files:** `6757` baseline snapshot (`snapshot_scope`: post-`24` `git mv` relocations, excluding the `9` newly added campaign files; post-addition `git ls-files` total = **`6,766`**, `1274` frozen in V7.1.1 `SHA256SUMS.txt`, `5483` free in baseline snapshot).
- **Root Tracked Files:** `93` (`86` frozen inside immutable V7.1.1 `SHA256SUMS.txt`; only `7` free root files — all legitimate: `AGENTS.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `SHA256SUMS.txt`, `foundation_manifest.json`, `requirements-classic-ci.txt`, `requirements-v8-ci.txt`).
- **LOC / Size:** source `136,879` LOC, tests `44,599` LOC, docs `97,405` LOC; total `91,619,962` bytes (`87.38 MiB`), historical/legacy `32,331,129` bytes (`30.83 MiB`).
- **Duplicate Blobs:** `34` groups (`47` redundant paths, predominantly inside frozen V7.1.1 `reports/` & `assets/` + `repository-governance/`).
- **Unknown / Unclassified:** `0` entries.

## Classification Breakdown

| Classification | File Count |
|---|---:|
| `ACTIVE_COMPATIBILITY` | 331 |
| `CURRENT_BENCHMARK` | 27 |
| `CURRENT_DOCUMENTATION` | 5072 |
| `CURRENT_EVIDENCE` | 16 |
| `CURRENT_RELEASE` | 292 |
| `CURRENT_RUNTIME` | 152 |
| `CURRENT_TEST` | 193 |
| `HISTORICAL_EVIDENCE` | 508 |
| `LEGACY_DOCUMENTATION` | 136 |
| `LEGACY_SOURCE` | 30 |

## Active Source Caller Verification (`src/` — Zero Active Code Archived)
- `amde.v6`: `75` src / `67` tests / `6` CI hits — **ACTIVE**
- `amde.v7`: `32` src / `33` tests / `6` CI hits — **ACTIVE**
- `amde.aim_ultra`: `27` src / `340` tests / `2` CI hits — **ACTIVE**
- `amde_v75`: `200` src / `124` tests / `2` CI hits — **ACTIVE**
- `amde_v8`: `334` src / `277` tests / `6` CI hits — **ACTIVE**

## Consolidation Executed vs Deferred (Protected Manifest Boundary)
- **Executed now (zero provenance break):** `24` completed campaign scripts (zero `src/`/`tests/`/`.github/`/`docs/`/active-`scripts/` references; historical pre-move pointers remain in `experiments/` and `repository-governance/`) moved via `git mv` (`R100`, byte-preserved) into `scripts/historical/`; added `scripts/README.md`, `evidence/README.md`, updated `archive/ARCHIVE_INDEX.md` + `archive/TAG_ARCHIVE_MANIFEST.json` + `archive/checksums/RELEASE_ARCHIVES_SHA256SUMS.txt`; built & double-verified all `19` deterministic source ZIPs in `/home/lnta/AMDE_V8_RELEASE_STAGING/archives/`.
- **Deferred to owner-authorized V8.0.0 manifest bump:** `37` historical root files (`AMDE2_*`, `AMDE_3.0_*`, `FINAL_*`, `V7_ALPHA_*`, `WINDOWS_INSTALL_*`, etc.) are frozen in `SHA256SUMS.txt`; full relocation map is documented in [AMDE_V8_0_MANIFEST_AND_LAYOUT_MIGRATION_PROPOSAL.md](releases/AMDE_V8_0_MANIFEST_AND_LAYOUT_MIGRATION_PROPOSAL.md).
