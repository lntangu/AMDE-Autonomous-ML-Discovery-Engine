# AIM ULTRA — Execution Environment & Reuse Audit (Remediated v1.1)

**Branch / Base:** `aim-ultra/quota-ops-remediation` (from `research/aim-ultra-consolidation-slice` @ `8c38d437dfb01d245f2801d904693a158858bd9b`)  
**Source Branch Preserved Untouched:** `aim_ultra_architecture_plan` @ `05cda2582ca30300db63b6abd3bb2dc3739e3219` (14 original untracked files preserved with recorded SHA-256)  
**Protected Release Manifest:** `SHA256SUMS.txt` (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`, blob `8b94931c673c9fa7d6f5563c616ce36d1934856a`, 1,274 entries — **byte-identical, unmodified**)  
**Research Manifest Policy:** `manifests/research/RESEARCH_MANIFEST_POLICY.json` + `scripts/aim_ultra/verify_research_manifest.py`

## 1. Kaggle Adapter Discrepancy Resolution (Verified via `git ls-tree`)
- `aim_ultra_architecture_plan` (`05cda25`): **absent**
- `research/aim-ultra-foundation` (`879f984`): **absent**
- `research/aim-ultra-completion` (`eeda039`): **present**, blob `512785bbe457fe744ecfc156f5c97719fb9460cd`
- `research/aim-ultra-consolidation-slice` (`8c38d43`): **present**, identical blob `512785bbe457fe744ecfc156f5c97719fb9460cd`
- `release-amde-automl` / `v7.1.1`: **absent**

Live Kaggle authentication on this host remains **NOT CONFIGURED** (`kaggle` CLI/pkg absent, `kagglehub` absent, no `KAGGLE_*` env vars or credential files present). No authenticated request has been executed.

## 2. Verified Antigravity Capabilities
- Active session `Model` enum (21 values): `inherit`, `flash_lite`, `flash`, `pro`, `Gemini Neon (Low/Medium/High/XHigh)`, `Gemini Carbon (Low/Medium/High)`, `Gemini Helium (Low/Medium/High/XHigh)`, `Gemini Hydrogen (Low/Medium/High/XHigh)`, `Orchestrator (Neon)`, `Orchestrator (Carbon)`.
- No `Orchestrator (Helium)` preset or custom planner/executor parameter is exposed.
- `run_workflow` available (`inherit`, `flash_lite`, `flash`, `pro`); `swarm` gated by explicit `/swarm`; `/teamwork` and `/compact` user-only.
- Live quota is **not exposed** to agent tools (`agy` CLI not in `PATH`).

## 3. Canonical AMDE Utilities Reused (Zero Duplication)
- `src/amde/arena/artifacts/hashing.py` (`sha256_file`, `canonical_json_sha256`, `safe_json_loads`)
- `src/amde/aim_ultra/resources.py` & `src/amde/aim_ultra/resource_v2.py` (`probe_host_resources`, `probe_gpu_vram_subprocess`)
- `src/amde/arena/datasets/leakage_audit.py` (`audit_split_leakage`, lazy-imported)
- `src/amde/validation/split.py` (`compute_duplicate_groups`, lazy-imported)
- `src/amde/aim_ultra/providers/kaggle.py` (canonical adapter already on base branch)
- `scripts/aim_ultra/verify_research_manifest.py` (canonical dual-domain manifest verifier)
