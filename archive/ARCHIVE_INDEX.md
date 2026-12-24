# AMDE — Tagged Source Archive Index

**Inventory date:** 2026-12-19  
**Repository:** [lntangu/AMDE-Autonomous-ML-Discovery-Engine](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine)  
**Verified tags:** 12

This index links to GitHub-generated ZIPs addressed by the **full commit SHA** behind each tag. This is safer than a tag-only URL: the snapshot link continues to identify the same source even if someone later moves a tag.

## Source snapshots

| Git tag | Pinned commit (short SHA) | Classification | Commit-pinned ZIP | Release assets |
|---|---|---|---|---|
| testpypi-v6.0.0b1 | cf7a6bca48e0 | TestPyPI prerelease tag; no GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/cf7a6bca48e01f0461c687aa809dd5955647375a.zip) | — |
| v2.0.3 | 47f8a79d0039 | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/47f8a79d0039414ce72b0da865118a7df9b17118.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v2.0.3) |
| v4.0.1 | 0a4176f1048c | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/0a4176f1048cac69d0b150b16dad5ae9b1f6cefe.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v4.0.1) |
| v4.0.2 | 837b399639e3 | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/837b399639e37dd012d206ee147360c7eb08a552.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v4.0.2) |
| v4.1.0 | 33cf4325fde4 | Tag only; no GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/33cf4325fde4e5791243aff1581f6f29907cbf1b.zip) | — |
| v5.0.0 | d007170ea4b3 | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/d007170ea4b39fcaa10b370bc82136f7c85aa477.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v5.0.0) |
| v5.0.1 | cae5aa0df55d | Tag only; no GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/cae5aa0df55d932e2843c55b1b258bf7e2838426.zip) | — |
| v5.1.0 | 33b3e4d01919 | Tag only; no GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/33b3e4d0191954d4f652e8f4e4bab1ce38658bfa.zip) | — |
| v6.0.0 | 1d983e171d9c | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/1d983e171d9c0ae370c55b45e099750871221e23.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v6.0.0) |
| v7.0.0a1 | 9340a38d5889 | GitHub prerelease | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/9340a38d588914171a86f7b437abdaae40192453.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.0.0a1) |
| v7.1.0 | 6289f3021ad5 | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/6289f3021ad5c7666b2d2522c030b33641661139.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.1.0) |
| v7.1.1 | 7b033ec7e48f | Current stable release; preserve unchanged | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/7b033ec7e48f44dcb48f5de8e227ae3a91621c46.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.1.1) |

## Important distinctions

- **Source ZIP:** contains the tracked source tree at the pinned commit. It is a source snapshot, not an installable wheel and not a binary distribution.
- **Release assets:** wheels, source distributions, build information, and checksum files are separate downloads attached to a GitHub Release. Use the Release link where one exists.
- **Tag-only snapshots:** v4.1.0, v5.0.1, and v5.1.0 have Git tags but no GitHub Release page in the inspected release inventory. Their source ZIPs are still available.
- **TestPyPI prerelease:** testpypi-v6.0.0b1 is included separately as a prerelease tag, not a stable release.
- **Missing historical labels:** this inventory did not find tags named v2.0.0, v2.0.1, v3.0.0, or v5.1.1. A similarly named document is not enough to identify an exact source commit, so no archive is invented for those labels.

## Existing legacy archive

The existing [amde_v4_legacy_archive.zip](amde_v4_legacy_archive.zip) and [legacy_v4/](legacy_v4/) are preserved as-is. They are not overwritten by this archive index.

## Download all tagged snapshots

From the repository root, run:

~~~bash
python scripts/archive_tag_snapshots.py
~~~

By default, the script downloads every tag listed in TAG_ARCHIVE_MANIFEST.json to dist/source-archives/ (which is ignored by Git), checks ZIP CRC integrity, and writes download_manifest.json plus SHA256SUMS.txt.

To download one tag:

~~~bash
python scripts/archive_tag_snapshots.py --tag v7.1.1
~~~

To force a fresh download of existing files:

~~~bash
python scripts/archive_tag_snapshots.py --force
~~~

Before downloading, the script verifies that each tag still resolves to its pinned commit. It then downloads by commit SHA, closing the tag-movement race between the check and the archive request.
