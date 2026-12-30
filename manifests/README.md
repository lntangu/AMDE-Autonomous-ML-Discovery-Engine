# `manifests/` — Integrity, Provenance & Release Reconciliation

| Path | Role | Mutability |
|---|---|---|
| Root `../SHA256SUMS.txt` | V7.1.1 baseline manifest (`1,274` entries, SHA-256 `aedc09d1...`) | **IMMUTABLE — never rewrite** |
| `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` | Explicit SHA-256 deltas for V7.1.1-locked files updated on V7.5/V8 branches | Append/update on intentional edits |
| `manifests/research/SHA256SUMS_AIM_ULTRA.txt` | Disjoint manifest covering tracked files outside root `SHA256SUMS.txt` | Synced via dual-anchor provenance check |
| `manifests/research/RESEARCH_MANIFEST_POLICY.json` | Policy rules enforced by `scripts/aim_ultra/verify_v7_5_provenance.py` | Policy-controlled |
| `manifests/v8.0.0/` | Reconciled immutable receipt for published `v8.0.0` release assets (`15` assets) | **IMMUTABLE** |

Verify with: `python scripts/aim_ultra/verify_v7_5_provenance.py --historical-tag v7.1.1 --json`
