# AMDE SLM Training, Live Kaggle Audit & Evaluation Report

## 1. Completed & SHA-256 Verified Live Kaggle Dual-T4 Runs (`V1`–`V3`)
All runs executed on remote `2x Tesla T4 (sm_75, 15,360 MiB each, allow_bf16=false)`, zero pickle deserialization, `safetensors` only, and canonically rescored locally (`expanded_28`, `suite_sha256=e2ceea45...`):

| Run | Model / Variant | `val_nll` | `ho_nll` | Overall Acc | Heldout Acc | Mem / Speed / SNR | `STR-001` | Gate Decision |
|---|---|---:|---:|---:|---:|---|---|---|
| V1 (`6aa64f53...`) | `0.5b_base` | `2.0072` | `1.7973` | `0.0000` | — | — | — | Baseline |
| V1 (`6aa64f53...`) | `0.5b_lora_sft` | `0.6763` | `0.3715` | `0.3214` | `0.3571` | `typed_algir=0.00`, `tool_calling=1.00` | — | Verified |
| V2 (`279d89aa...`) | `1.5b_lora_sft_fp16` (teacher) | `0.5786` | `0.3553` | — | — | `adapter_model.safetensors=6a44cfce...` (0.5B) | `6/6` JSON/schema (`1` auth blocked) | Verified |
| V2 (`279d89aa...`) | `0.5b_lora_distill_fp16` | `0.6799` | — | `0.3571` | `0.4286` | Cross-GPU `1.5B -> 0.5B` KL+CE | `6/6` strict JSON | Verified |
| V2 (`279d89aa...`) | `20%` MLP pruned + 32-step rec | — | — | `0.2857 -> 0.3214` | — | `typed_algir 0.00 -> 0.50` (`1563 MiB`) | — | Verified |
| V3 (`5f12b7d0...`) | `0.5b_int8_woq_v3` | `0.679203` | `0.371105` | `0.3571` | — | `1108.6 MiB (-20.1%)`, `1.5663x`, `390.4 ms`, `39.97 dB` | `6/6` strict | **ADMITTED** |
| V3 (`5f12b7d0...`) | `0.5b_int4_packed_g64_woq_v3` | `0.793550` | `0.4902` | `0.3571` | `0.4286` | `947.8 MiB (-31.7%)`, `2.1363x`, `756.6 ms`, `18.71 dB` | `5/6` strict / `1/6` schema (`typed_algir=0.00`) | **ADMITTED** (with tradeoff) |
| V3 (`5f12b7d0...`) | `0.5b_int4_packed_g128_woq_v3` | `0.8183` | — | `0.2857` | — | `inv=0.2143`, `17.76 dB` | — | **REJECTED** |

*V3 fixed V2's missing projection biases (`72/72` nonzero biases verified). Real V2 `adapter_model.safetensors` (`6a44cfce...`) was directly verified read-only via `inspect_model_artifact_dir()` in WSL2 (`test_amf_runtime_adapter.py`: `4/4 PASS`).*

## 2. Read-Only Forensic Audit of Live R8 `Qwen3-1.7B` Draft (`lntangu/notebookf35daae924`)
- **Session Metadata:** `id_no=154036973`, `lastRunTime=2026-12-24 05:07:51 UTC`, `enable_internet=true`, `NvidiaTeslaT4`, private. Both `GetKernelSessionStatus` and `ListKernelSessionOutput` returned `404` (interactive draft session, not a committed batch run). **NOT interrupted or pushed to.**
- **Pulled Read-Only Copy:** `/home/lnta/aim_ultra_kaggle/inspect_f35daae924/notebookf35daae924.ipynb` (`2,766` lines, `194,424` chars, `0` secrets, `11` embedded outputs).
- **Five Verified Defects in R8:**
  1. **Stale Source Fallback (`OUT[0]`):** Fell back to public `879f984` because no hash-verified `63095b7` archive was mounted (`gdrive:AIM_ULTRA/SLM/{datasets,corpus,source}` absent/empty).
  2. **AST Truncation (`mine_python` L591–610):** Stopped at `3,000` chars/file -> only `34` repo rows (`14` md, `20` py AST) vs `8,000` synthetic oracle drills (`200 x 40`).
  3. **`DataParallel` VRAM Skew (`OUT[10]`, L1648–1655):** `2.2x` imbalance (`peak_allocated_GiB=[10.28, 4.68]`) + scalar-gather warning.
  4. **`batch_size=1` Eval Bottleneck (L1718–1755):** `20/400` in `70s` (~`23 min` base + ~`23 min` post-train eval).
  5. **No Runtime AMF Integration (L2544–2574):** `amf_runtime_adapter: "NOT_RUN"` emitted only an unexecuted snippet.

## 3. Local R9 Fixes Prepared (Zero Remote Push Performed)
- **`scripts/aim_ultra/prepare_slm_v4_bundle.py`** + WSL2 bundle `/home/lnta/aim_ultra_kaggle/slm_v4_bundle` (`23 MiB`):
  - Exact Git archive + `SOURCE_PROVENANCE.json` (`never_fallback_to_879f984: true`).
  - Scans ALL `73` `src/amde/aim_ultra/**/*.py` modules without 3 KB cap (`325` raw -> `322` clean `repo_ast_contract`, `0` secrets, `0` overlaps).
  - Strictly separates `empirical_verified` (`9` rows: `5` verified artifact summaries + `4` V3 `rescored_canonical_amde_suite` variants, `0` synthetic drills mixed in).
  - Emits `r9_helpers/slm_r9_helpers.py`: `choose_training_topology()` forbids `nn.DataParallel` (single-GPU grad-accum or explicit `ddp_torchrun`, `bf16` strictly on `sm_80+`, `fp16` on Pascal/Turing) and `evaluate_generation_batched(batch_size=8)` uses deterministic greedy left-padded decoding with full tokenizer-state restoration.
- **Note:** Rebuild `/home/lnta/aim_ultra_kaggle/slm_v4_bundle` on the exact final committed `HEAD` prior to any R9 upload.
- **Execution Gate:** Do **not** launch R9 until active R8 draft concludes and Kaggle weekly quota allows (live `api.quota_view()` at 2026-12-24T07:08Z reported `timeUsed=71766.96s` / `19.94h`, `totalTimeAllowed=21600s` field, `quotaRefreshTime=2026-12-26T00:00:00.000Z`).
