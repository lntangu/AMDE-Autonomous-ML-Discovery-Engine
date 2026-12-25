# AIM ULTRA — Next Concrete Actions

**Updated:** 2026-12-24 (UTC+07:00)  
**Release Gate:** **`AIM_ULTRA_GO=YES`** (`QUAL003_VERIFIED=YES`, `QUAL003_EXTERNAL_OPERATOR_RECEIPT=VALID`; GitHub GA tag `aim-ultra-ga-20261224`, `make_latest=false`)

## 1. Qualification Closure Complete

- **`QUAL-003` (`Q-10`) — CLOSED / `PASS`:** Original independent operator receipt preserved byte-for-byte at [`docs/aim-ultra/QUAL003_EXTERNAL_RECEIPT.json`](QUAL003_EXTERNAL_RECEIPT.json) (SHA-256 `b094f1472313d324c748ef823f0671d7dd8a4453a48fe47986f5b39d84042a0e`); validator `--mode external-operator` returned exit `0`, `valid=true`, `error_count=0`, `clears_full_q10=true`.
- **GitHub GA Release:** Tag `aim-ultra-ga-20261224` (`draft=false`, `prerelease=false`, `make_latest=false`); Public Preview `aim-ultra-preview-20261224` and V7.1.1 Latest stable (`v7.1.1`) preserved intact.

## 2. Preserved Governance Boundaries (Separate Future Decisions)

- **PR `#44`** remains OPEN & unmerged (mixed V7.5/AIM ULTRA scope; do not merge without separate scope review and owner approval).
- **PyPI / TestPyPI** remain unpublished (`publish-pypi.yml` opt-in `publish_to_pypi: false`).
- **AMDE V7.5 greenfield** remains a separate workstream and is not declared complete by AIM ULTRA GA.

## 3. Do NOT Do

- **Do NOT** resume R9 Kaggle SLM training or re-introduce hardcoded dedicated SLMs into `src/amde/aim_ultra/`.
- **Do NOT** modify root `SHA256SUMS.txt` (`aedc09d1...`), tag `v7.1.1`, `aim-ultra/m6-final-qualification`, or frozen `scripts/quota_ops/`.
- **Do NOT** remove `amde.v6` (`24` active callers) or immutable historical evidence files (`QUAL001_*`, `QUAL002_*`, `BENCHMARK_EVIDENCE_M6*`).
