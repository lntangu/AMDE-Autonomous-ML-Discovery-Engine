# AMDE Repository Hygiene Move Plan

## Executive Decision: **PRESERVE IN PLACE — ZERO DESTRUCTIVE MOVES**

- `86/93` root files are cryptographically anchored in immutable V7.1.1 `SHA256SUMS.txt` (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`).
- The `7` unlocked root files are active root metadata, security/community docs, or CI requirement files (`AGENTS.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `SHA256SUMS.txt`, `foundation_manifest.json`, `requirements-classic-ci.txt`, `requirements-v8-ci.txt`).
- Moving historical root files solely for cosmetic appearance would break external links, CI scripts, and V7.1.1 provenance auditability with zero functional gain.
- Action taken: Publish a clean root-to-archive navigation index (`docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md`) and prune only verifiably merged unprotected feature branches after open-PR checks.
