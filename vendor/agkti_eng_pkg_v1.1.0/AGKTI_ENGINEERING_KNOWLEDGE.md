# AGKTI Engineering Knowledge Package — Overview

- **Package schema:** `agkti-eng-pkg/1.1.0`
- **Generated:** `2026-12-25T05:56:06+00:00`
- **AGKTI commit:** `ae12fa591c04bef4b782d700852fcec964a47ade`
- **Findings:** `262` (OBSERVED: 250, REJECTED: 3, REPRODUCED: 1, VERIFIED: 8)
- **Prevention rules:** `29` (`10` executable probes, `19` advisory review rules)
- **Decisions (ADRs + Briefs):** `17`
- **Known failure modes:** `49`
- **Sources / snapshots:** `11` / `22`

## Epistemic Boundary

Only `VERIFIED` / `ADOPTED` records carry reproducible engineering proof. `OBSERVED` literature synthesis records (`203` `REQUIRES_REVIEW`, `23` `FI-*`, `3` `UNVERIFIED`) are preserved for investigation, NOT mandatory design mandates. `REJECTED` records (`MAT-0027`, `MAT-0028`, `SCI-0027`) act as anti-regression blocklists.

## Machine-Readable Artifacts

- `manifest.json` — canonical file list, sizes, SHA-256 digests, package digest.
- `findings.jsonl` — normalized technical findings with provenance & canonical status.
- `prevention_rules.json` — executable & advisory prevention rules (`PR-001`–`PR-028`).
- `decisions.jsonl` — architecture decisions (`ADR`) and `DRAFT` decision briefs.
- `source_registry.json` — primary sources, access terms, and retrieval snapshots.
- `known_failure_modes.json` — historical defects, failure intelligence, and refuted claims.
- `compatibility_matrix.json` — OS/runtime/ABI/SIMD/enforcement truth table.
- `validation_report.json` — automated integrity & schema validation output.
- `AGKTI_PREVENTION_PLAYBOOK.md` — engineering workflow for applying rules before changes.
