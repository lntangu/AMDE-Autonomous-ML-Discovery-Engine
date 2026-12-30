# AMDE — Tagged Source Archive Index (All 19 Verified Tags)

**Inventory date:** 2026-12-27
**Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`
**Verified Git tags:** `19` (all built twice from immutable tag tree SHAs with byte-identical SHA-256, CRC & internal `ARCHIVE_SHA256SUMS.txt` verified, zero secret hits, zero unsafe paths).

Binary ZIPs are staged outside Git at `/home/lnta/AMDE_V8_RELEASE_STAGING/archives/` (checksums tracked in [checksums/RELEASE_ARCHIVES_SHA256SUMS.txt](checksums/RELEASE_ARCHIVES_SHA256SUMS.txt) and metadata in [TAG_ARCHIVE_MANIFEST.json](TAG_ARCHIVE_MANIFEST.json)). Every tag's own original `SHA256SUMS.txt` is preserved verbatim inside its ZIP; generated checksums are stored as `ARCHIVE_SHA256SUMS.txt` alongside `ARCHIVE_METADATA.json`.

| Tag | Commit (short) | Channel | Pkg Version | Files | Size (B) | Archive SHA-256 (prefix) | Double-Build Repro |
|---|---|---|---|---:|---:|---|---|
| `v2.0.3` | `47f8a79d0039` | `stable_release` | `2.0.3` | 184 | 440,530 | `f5321f9d12246980...` | `YES` |
| `v4.0.1` | `0a4176f1048c` | `stable_release` | `4.0.1` | 418 | 5,141,557 | `a7343f4d74734745...` | `YES` |
| `v4.0.2` | `837b399639e3` | `stable_release` | `4.0.2` | 533 | 9,299,063 | `0ed03abc9f19c05c...` | `YES` |
| `v4.1.0` | `33cf4325fde4` | `tag_only` | `4.1.0` | 639 | 11,968,195 | `86842b392f9c667f...` | `YES` |
| `v5.0.0` | `d007170ea4b3` | `stable_release` | `5.0.0` | 660 | 12,713,357 | `ef8ffeb071d2ac8c...` | `YES` |
| `v5.0.1` | `cae5aa0df55d` | `tag_only` | `5.0.1` | 698 | 12,778,752 | `5a22aca4c8578661...` | `YES` |
| `v5.1.0` | `33b3e4d01919` | `tag_only` | `5.1.0` | 722 | 12,839,628 | `de54ba5182fb1aa0...` | `YES` |
| `testpypi-v6.0.0b1` | `cf7a6bca48e0` | `prerelease` | `6.0.0b1` | 842 | 13,176,060 | `7010b6f0bdfe2b7d...` | `YES` |
| `v6.0.0` | `1d983e171d9c` | `stable_release` | `6.0.0` | 1132 | 19,317,989 | `dfe9d68d6310990f...` | `YES` |
| `v7.0.0a1` | `9340a38d5889` | `prerelease` | `7.0.0a1` | 1232 | 19,629,554 | `f30a2d82487b132f...` | `YES` |
| `v7.1.0` | `6289f3021ad5` | `stable_release` | `7.1.0` | 1241 | 19,707,224 | `4caf693265159320...` | `YES` |
| `v7.1.1` | `7b033ec7e48f` | `stable_release` | `7.1.1` | 1275 | 19,920,218 | `8df184578fbf09f5...` | `YES` |
| `aim-ultra-preview-20261224` | `05d790aecfe5` | `prerelease` | `7.1.1` | 6271 | 28,948,341 | `35335d6add686edf...` | `YES` |
| `aim-ultra-ga-20261224` | `8122a3351200` | `stable_release` | `7.1.1` | 6273 | 28,884,953 | `4475ab2fc0c21183...` | `YES` |
| `v7.5.0-foundation-freeze` | `980b7d56767e` | `tag_only` | `7.5.0a1` | 40 | 84,361 | `711112a850bf89b7...` | `YES` |
| `v8.0.0rc1` | `22183207b6da` | `prerelease` | `8.0.0rc1` | 142 | 521,834 | `96957fdbdf50da89...` | `YES` |
| `v8.0.0rc1-aim` | `22183207b6da` | `prerelease` | `8.0.0rc1` | 142 | 522,991 | `476d28c0ae893c8d...` | `YES` |
| `v8.0.0rc1-classic` | `22183207b6da` | `prerelease` | `8.0.0rc1` | 142 | 524,144 | `4460b92a28cdeb94...` | `YES` |
| `v8.0.0rc1-full` | `22183207b6da` | `prerelease` | `8.0.0rc1` | 142 | 523,279 | `43fa1754dfd6e9c6...` | `YES` |

## Preserved Existing Legacy Archive
- `archive/amde_v4_legacy_archive.zip` (`132` entries, CRC OK, `0` traversals, SHA-256 `5858d84f6102255c02511f1526be96376217f0d3468d728dc4f0d94c8a9ae459`) and `archive/legacy_v4/` preserved untouched.
- `archive/audits/amde130hp001_audit_evidence.zip` (`177` entries, CRC OK, `0` traversals, SHA-256 `2d8ca23df164992ff09e6822c92d886405eceb144f0348cc391ad4916ae3042b`) relocated byte-for-byte from root (`EXACT_MOVE`, tracked in `manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json`).
- `v8.0.0rc1`, `v8.0.0rc1-aim`, `v8.0.0rc1-classic`, and `v8.0.0rc1-full` all resolve to commit `22183207b6da69b47bd3dd03ffa891f30f4e7dc9` (tree `0a5e76918299e30f8c6010754c62a726ee8f3c3c`); each ZIP carries its own tag-specific `ARCHIVE_METADATA.json`.
- **Historical smoke-test honesty:** `historical_smoke_test_status = NOT_RE_EXECUTED_IN_LEGACY_ENV` (archives are extraction- and checksum-verified; old Python/ML stacks are not re-executed).
- **Missing labels not fabricated:** No Git tags exist for `v2.0.0`, `v2.0.1`, `v3.0.0`, or `v5.1.1`; no archive is invented for them.
