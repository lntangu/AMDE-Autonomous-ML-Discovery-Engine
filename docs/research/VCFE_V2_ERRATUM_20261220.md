# VCFE v2 Audit Record Erratum (2026-12-20)

**Applies to:** `docs/research/VCFE_V2_INDEPENDENT_REVIEW.md` (line 5)  
**Branch:** `research/aim-ultra-completion` (branched from `research/vcfe-blind-v2` @ `b9c30ffe08c2a2ffa49c4a95a053f97ce132a011`)  
**Mutability Policy:** This erratum is added as a separate dated record. Neither `docs/research/VCFE_V2_INDEPENDENT_REVIEW.md` nor any file under `docs/research/vcfe_v2_evidence/` or `docs/research/vcfe_v2_evidence_aborted_20261220/` was altered.

## Discrepancy Corrected

- **Original statement (`VCFE_V2_INDEPENDENT_REVIEW.md`, line 5):**
  > `Final Audited Commit: b8bc3a3e754700cb1418b4176d3bff4d4b4552eb (code remains byte-identical at G24 execution)`
- **Actual repository fact (verified via `git diff 37bfdb1 01c71f7` and `docs/research/vcfe_v2_evidence/replay_manifest.json`):**
  - G24 executed at commit **`01c71f771d98676d4706dad19b6e9da559c806ce`**, not `b8bc3a3e754700cb1418b4176d3bff4d4b4552eb`.
  - Between `b8bc3a3` (G23 Round 3 `PASS`) and `01c71f7` (G24 run), commit `01c71f7` applied an odd-dimension block-slicing guard (`src/amde/aim_ultra/vcfe_v2/benchmark.py`, 9 lines changed) plus a shape test (`tests/aim_ultra/test_vcfe_v2.py`, 13 lines added) covering `v2_ho_powell_block` / `v2_ho_block_diag_stiff`.
  - Commit `37bfdb1` (between `b8bc3a3` and `01c71f7`) only froze `VCFE_V2_PREREGISTRATION.md` and recorded the G23 Round 3 review; code remained byte-identical between `b8bc3a3` and `37bfdb1`, **not** between `b8bc3a3` and `01c71f7`.
- **Impact assessment:** Already identified by G25 post-holdout audit (`f7024fcc`, noted at `VCFE_V2_INDEPENDENT_REVIEW.md` line 41). Does not alter G24 scores, replay verification (`4,480/4,480`), or `SHA256SUMS.txt` (`4,487/4,487`).
- **Additional custody metadata note:** `docs/research/vcfe_v2_evidence/vault_custody_receipt.json` recorded `generator_family: null` and `materialized_sha256: null` at seal time. Future sealed runs (M1+) will bind dataset-level `materialized_sha256` and `generator_family` metadata into custody receipts. The frozen G24 receipt itself remains unmodified.
