# Deprecated Dedicated SLM Research Archive

**Status:** `DEPRECATED_BY_PRODUCT_DECISION`  
**Decision Date:** 2026-12-24  
**ADR:** `ADR: Remove dedicated SLM from AIM ULTRA product scope.`

## Why This Archive Exists

The dedicated AMDE Small Language Model (SLM) training/deployment track (including Kaggle R8/R9 `Qwen3-1.7B` / `Qwen2.5-Coder` LoRA SFT fine-tuning and weight-only quantization scripts) has been **permanently removed from the AIM ULTRA product scope**.

This archive preserves prior SLM experiments, scripts, historical tests, and reports strictly as immutable research provenance. **Nothing in this directory is imported by `src/amde/`, packaged in wheels/sdists, required by CI/release gates, or presented as production-ready or qualified.**

## Preserved Repository Files

- `SLM_TRAINING_AND_EVALUATION_REPORT.md` — historical R8 audit & V1–V3 summary (`DEPRECATED_BY_PRODUCT_DECISION`)
- `scripts/prepare_slm_v4_bundle.py` — historical R8→R9 transfer bundle builder (isolated from active `scripts/aim_ultra/`)
- `scripts/run_kaggle_qual001.py` — historical Kaggle dual-T4 V1 script
- `scripts/run_kaggle_qual001_v2.py` — historical Kaggle dual-T4 V2 script
- `scripts/run_kaggle_qual001_v3_int4.py` — historical Kaggle dual-T4 V3 WOQ script
- `tests/test_slm_v4_bundle.py` — historical test for `prepare_slm_v4_bundle.py`
- `tests/test_qual001_v3_woq.py` — historical test for V2/V3 WOQ scripts
- `SHA256SUMS_DEPRECATED_SLM.txt` — exact SHA-256 digests of the preserved files above

## Preserved External Evidence (Untouched)

- Immutable repository evidence JSONs retained under `docs/aim-ultra/` (byte-identical):
  - `QUAL001_KAGGLE_DUAL_T4_EVIDENCE.json`
  - `QUAL001_V2_KAGGLE_DUAL_T4_EVIDENCE.json`
  - `QUAL001_V3_INT4_WOQ_EVIDENCE.json`
  - `BENCHMARK_EVIDENCE_M6.json` / `BENCHMARK_EVIDENCE_M6_HISTORICAL_NO_GO.json`
  - `QUALIFICATION_REPORT.md` / `QUALIFICATION_REPORT_HISTORICAL_NO_GO.md`
- WSL2 ext4 preserved research artifacts (do NOT delete, do NOT resume R9 training):
  - `/home/lnta/aim_ultra_kaggle/qual001_v1`
  - `/home/lnta/aim_ultra_kaggle/qual001_v2`
  - `/home/lnta/aim_ultra_kaggle/qual001_v3`
  - `/home/lnta/aim_ultra_kaggle/inspect_f35daae924`
  - `/home/lnta/aim_ultra_kaggle/r8_drive_audit` (`checkpoint-000000001.tar.gz`, SHA-256 `6dd5662d18b9743264e0a2a552dae2081807e3e3ed7ce9c7c300b9efd47ac15ff1`)
  - `/home/lnta/aim_ultra_kaggle/slm_v4_bundle` (source archive SHA-256 `ab1d05ebe9757ed6a8441405c0a8883094728c9045d3fd7198836216900a9ae4`, helper SHA-256 `2d219a0a709d37ee8ab284f4285e6616c8fd34cae668ef00803d8acf281260ce`)
- Google Drive preserved backup: `gdrive:AIM_ULTRA/SLM/bundles/be88eff15b40`

## What Remains Active in Generic AMF

AMF (`src/amde/aim_ultra/amf/`) remains a first-class, provider-neutral AIM ULTRA subsystem with zero dedicated SLM dependency and zero mandatory GPU/weights/network requirement.
