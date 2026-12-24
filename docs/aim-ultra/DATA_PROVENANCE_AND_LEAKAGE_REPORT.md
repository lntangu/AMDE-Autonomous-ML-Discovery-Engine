# AMDE Data Provenance & Leakage Control Report

## 1. Canonical Governance Pipeline (`src/amde/aim_ultra/corpus.py`)
All corpus builds route through `CorpusBuilder`:
- **SPDX License Allowlist:** Rejects non-permissive licenses (`LicenseViolationError`).
- **3-Stage Deduplication:** Exact normalized SHA-256 + token 3-gram / char 4-gram Jaccard near-duplicate filtering (`near_dup_threshold=0.85`).
- **Eval Decontamination:** Normalized SHA-256 + **8-gram and 13-gram** token overlap + character span matching against both default (`8`) and expanded (`28`) AMDE benchmark suites.
- **Connected-Component Isolated Splits:** Groups records by `(generator_family, duplicate_group_id, compute_duplicate_groups(X))` before deterministic seeded allocation into `train` / `validation` / `heldout_test`, then runs canonical `amde.arena.datasets.leakage_audit.audit_split_leakage(X, arena_split)`.
- **Split-Role Guard:** `VALIDATION`, `SEALED_HOLDOUT`, and `OOD_GENERATOR_HOLDOUT` are forbidden during training ingestion (`DataLeakageError`).

## 2. SLM v4/R9 Corpus Verification (Pre-Commit Build on `63095b7`)
Built locally via `scripts/aim_ultra/prepare_slm_v4_bundle.py` onto WSL2 ext4 (`/home/lnta/aim_ultra_kaggle/slm_v4_bundle`, `23 MiB`, **zero synthetic drills mixed in**):

| Population | Raw | Near-Dups Removed | Eval Overlaps Removed | Clean Kept | Split (`train` / `val` / `heldout`) | Leakage Audit | Manifest SHA-256 |
|---|---:|---:|---:|---:|---|---|---|
| `repo_ast_contract` | 325 | 2 | **1** (`ast_mod_src_amde_aim_ultra_verification_py`) | **322** | `204 / 62 / 56` | `PASS (overlap=0)` | `769f52abe3ea6b3ac03483b9a151477e6eef0816d336977c96e9f1baa85b0231` |
| `empirical_verified` | 5 | 0 | 0 | **5** | `3 / 1 / 1` | `PASS (overlap=0)` | `e85735bfa3a18e729c4f57e8f76027bd7e097f4a490e6317a1246d3c826dd32a` |

- **Source Files Scanned:** `73` `.py` modules under `src/amde/aim_ultra/` (R8's `3,000`-char/file cap removed), `0` secret hits, `0` AST parse errors.
- **Empirical Sources Ingested (Exact SHA-256):**
  - `QUAL001_KAGGLE_DUAL_T4_EVIDENCE.json` (`27f23f3f2203b8679cb4a0cca1d2ded16fc57fd64fe56f4118d9a6b05afbd84a`)
  - `QUAL001_V2_KAGGLE_DUAL_T4_EVIDENCE.json` (`e87795903c99ab249efe434fd392840ebcf3175e593b93b3ee4030d18f038598`)
  - `QUAL001_V3_INT4_WOQ_EVIDENCE.json` (`0bdbc303730b86e249b06c26c71cced4543eb4bd6903bfed14f3df8d42f54096`)
  - `BENCHMARK_EVIDENCE_M6.json` (`9934282ab116cf09961b8a15da92ae308ad1f836ea177812b1b3dd2ae784c519`)
  - `QUAL002_TRACK_B_EVIDENCE.json` (`5d5402387cfe39c398e69e63693b58e067af176db0b7a88821d1d28e43f3fd3d`)
- **Real Decontamination Proof:** Initial run with `raise_on_overlap=True` caught a genuine 8/13-gram collision on `ast_mod_src_amde_aim_ultra_verification_py`. The builder now runs `deduplicate() -> decontaminate_against_eval(raise_on_overlap=False)` to drop overlapping items explicitly, then asserts `overlap_count == 0` with `raise_on_overlap=True` inside `split_and_materialize()`.

## 3. Honest Limitations
- Exact-row + 8/13-gram + Jaccard + feature-group duplicate checks do **not** mathematically guarantee zero semantic paraphrased leakage across external pretrained weights (`Qwen2.5` / `Qwen3` pretraining corpora are opaque).
- `empirical_verified` holds **`9` rows** (`5` artifact-level summaries + `4` verified V3 `rescored_canonical_amde_suite` variants); richer verified trace rows should be extracted after R8 finishes and future discovery campaigns emit additional WAL-attested traces.
- Rebuild the WSL2 bundle cleanly on the final committed `HEAD` after every source change prior to any R9 upload.
