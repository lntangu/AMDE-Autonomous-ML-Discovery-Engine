# AMDE V8 Legacy Version Archive Verification Report

- **Generated (UTC):** `2026-12-25T09:06:30Z`
- **Repository:** `lntangu/amde-v8-foundation` (private)
- **Archive root:** `<OFFLINE_ARCHIVE_ROOT>` (outside Git source tree)
- **Signing status:** `UNSIGNED_PRIVATE_RC_SHA256_VERIFIED_ONLY` (no fabricated signatures)

| Version | Tag | Commit SHA | Artifacts Mode | Source Files | Original Artifacts | ZIP Size (bytes) | ZIP SHA-256 | Verification |
|---|---|---|---|---:|---:|---:|---|---|
| `v7.5.0-foundation-freeze` | `v7.5.0-foundation-freeze` | `980b7d56767e` | `reconstructed_source_snapshot` | 40 | 0 | 82074 | `24251eebf502cbbce236f5f0285ed35fe3a2e1b06a4b33d3dabe121a0b4e080f` | `VERIFIED` |
| `v8.0.0rc1` | `v8.0.0rc1` | `22183207b6da` | `source_snapshot_with_original_ci_artifacts` | 142 | 25 | 2660909 | `b6cfe193b30e6e1646ca253d5bbbcd1292ba67bdf1c1e42001e04a84a4038629` | `VERIFIED` |
| `v8.0.0rc1-classic` | `v8.0.0rc1-classic` | `22183207b6da` | `source_snapshot_with_original_ci_artifacts` | 142 | 15 | 2649898 | `8bd2dec5bfada313be7ed32d7d5c39d97c616d48fdbc07e5575b7c0615d4c338` | `VERIFIED` |
| `v8.0.0rc1-aim` | `v8.0.0rc1-aim` | `22183207b6da` | `source_snapshot_with_original_ci_artifacts` | 142 | 15 | 2649823 | `3d55cebe5178fd754bb9449eb8a764c10ce08d90e574518b22c7d227b61b76a8` | `VERIFIED` |
| `v8.0.0rc1-full` | `v8.0.0rc1-full` | `22183207b6da` | `source_snapshot_with_original_ci_artifacts` | 142 | 15 | 2649832 | `2dc4065397110f2ec2af46441910466d536e93f35cc95316bab706cd25cc852f` | `VERIFIED` |

## Exceptions & Limitations

- `v7.5.0-foundation-freeze`: Reconstructed source snapshot verified bit-for-bit against commit `980b7d56767ee24c6c7190b6ef0b4a6e98805e7b`. Original CI run `51732228488` wheel binaries are not cached locally in this workspace and are explicitly marked unavailable rather than rebuilt and mislabeled.
- `v8.0.0rc1`, `v8.0.0rc1-classic`, `v8.0.0rc1-aim`, `v8.0.0rc1-full`: Source snapshots verified bit-for-bit against commit `22183207b6da69b47bd3dd03ffa891f30f4e7dc9` plus original wheels from CI run `51756708977`. Unsigned private RC (`UNSIGNED_PRIVATE_RC_SHA256_VERIFIED_ONLY`).
- No ZIP/bundle binaries are committed into Git source history.
