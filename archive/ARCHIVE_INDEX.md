# AMDE — Tagged Source Archive Index

**Inventory date:** 2026-12-19  
**Repository:** [lntangu/AMDE-Autonomous-ML-Discovery-Engine](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine)  
**Verified tags:** 12

This index points to GitHub's automatically generated ZIP for each exact Git tag. The ZIP is a convenient, independent source snapshot; it is **not** a binary distribution and does not contain Git history.

## Source snapshots

| Git tag | Pinned commit (short SHA) | Classification | Source ZIP | Release assets |
|---|---|---|---|---|
| testpypi-v6.0.0b1 | cf7a6bca48e0 | TestPyPI prerelease tag; no GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/testpypi-v6.0.0b1.zip) | — |
| v2.0.3 | 47f8a79d0039 | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v2.0.3.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v2.0.3) |
| v4.0.1 | 0a4176f1048c | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v4.0.1.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v4.0.1) |
| v4.0.2 | 837b399639e3 | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v4.0.2.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v4.0.2) |
| v4.1.0 | 33cf4325fde4 | Tag only; no GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v4.1.0.zip) | — |
| v5.0.0 | d007170ea4b3 | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v5.0.0.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v5.0.0) |
| v5.0.1 | cae5aa0df55d | Tag only; no GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v5.0.1.zip) | — |
| v5.1.0 | 33b3e4d01919 | Tag only; no GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v5.1.0.zip) | — |
| v6.0.0 | 1d983e171d9c | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v6.0.0.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v6.0.0) |
| v7.0.0a1 | 9340a38d5889 | GitHub prerelease | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v7.0.0a1.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.0.0a1) |
| v7.1.0 | 6289f3021ad5 | GitHub Release | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v7.1.0.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.1.0) |
| v7.1.1 | 7b033ec7e48f | Current stable release; preserve unchanged | [ZIP](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/archive/refs/tags/v7.1.1.zip) | [Release](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.1.1) |

## Important distinctions

- **Source ZIP:** contains the tracked source tree at that tag. It is suitable for preserving or inspecting the source of that version.
- **Release assets:** wheels, source distributions, build information, and checksum files are separate downloads attached to a GitHub Release. Use the Release link in the table where one exists.
- **Tag-only snapshots:** v4.1.0, v5.0.1, and v5.1.0 have Git tags but no GitHub Release page in the inspected release inventory. Their source ZIPs are still available.
- **TestPyPI prerelease:** testpypi-v6.0.0b1 is listed separately as a prerelease tag, not a stable release.
- **Missing historical labels:** this inventory did not find tags named v2.0.0, v2.0.1, v3.0.0, or v5.1.1. A similarly named document is not enough to identify an exact source commit, so no archive is invented for those labels.

## Existing legacy archive

The existing [amde_v4_legacy_archive.zip](amde_v4_legacy_archive.zip) and [legacy_v4/](legacy_v4/) are preserved as-is. They are not overwritten by this archive index.

## Download all tagged snapshots

From the repository root, run:

~~~bash
python scripts/archive_tag_snapshots.py
~~~

By default, the script downloads every tag listed in TAG_ARCHIVE_MANIFEST.json to dist/source-archives/ (which is ignored by Git), checks ZIP integrity, and writes download_manifest.json plus SHA256SUMS.txt.

To download one tag:

~~~bash
python scripts/archive_tag_snapshots.py --tag v7.1.1
~~~

To force a fresh download of existing files:

~~~bash
python scripts/archive_tag_snapshots.py --force
~~~

The manifest pins each tag to the commit SHA verified during inventory. The script checks that the tag still exists and that its current commit SHA matches before downloading, so a moved tag is rejected.
