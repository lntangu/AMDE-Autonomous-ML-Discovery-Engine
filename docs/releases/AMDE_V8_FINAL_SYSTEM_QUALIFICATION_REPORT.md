# AMDE V8 Final System Qualification Report (`WP-001`–`WP-015`)

- **Branch:** `feat/v8-anmc-and-final-opt` (stacked cleanly on PR `#60` `1279c4f66e3670f56e03a58dfc798fd96e1ab2b2`)
- **Worktree:** `/home/lnta/AMDE_UNIFICATION_ARCHIVE/work/wt_amde_v8_teamwork` (linked ext4 worktree of `/home/lnta/AMDE_UNIFICATION_ARCHIVE/work/amde_unified`)
- **Date:** `2026-12-27`
- **Scope:** `WP-001` through `WP-015` executed. `WP-016` (`DEC-003`) and `WP-017` (`DEC-004`/`DEC-005`) were **not** executed (unauthorized).
- **Q4 Compliance:** Zero third-party source code copied into AMDE core logic; `P-HOLDOUT-LOCKED` (`101` datasets, vault SHA-256 `135203d97133b6d638c285e0f2020665440848f27fffe62b4015ae48b1f46e23` / family vault `c9ad7d666bbd8a696f8b9401ecc66024d9feeb5f6c1cf9296f486c961a457c44`) was never downloaded, read, trained on, or tuned against.

---

## 1. Edition Readiness Summary

| Edition | Verdict | Key Verification | Primary Remaining Limitations |
|---|---|---|---|
| **AMDE V8 CLASSIC** | `PASS_WITH_LIMITATIONS` | `0` `amde.aim_ultra` imports, `0` eager heavy-ML imports, passes `torch`/`torchvision`/`transformers` blocked test, `248.36 MiB` cgroup `memory.peak` (`214.39 MiB` parent `VmHWM`, `210.70 MiB` children `ru_maxrss`) under real `2 GiB` zero-swap cgroup v2 (`CPUQuota=200%`), `39` registered capabilities | CLI cold start `152.6 ms` (`info`) / `170.1 ms` (`--help`) / `222.7 ms` (`anmc status`) > `120 ms` target on Python 3.14 WSL2 (`bare python3 = 32.4 ms`); Rust `.whl` built in ext4 cache rather than global site-packages |
| **AMDE V8 AIM Standalone** | `PASS_WITH_LIMITATIONS` | Lazy AMF `4.0.0` bridge preserves exact `ModelCard` hash parity; `SPEC-M5` (`MODEL-008`) `PASS`; `SPEC-M3` uncalibrated guard prevented `+0.0164` negative transfer on `P-DEV-CAL` | `SPEC-M2` `INCONCLUSIVE` vs constant `hist_gbdt` (`n=46` train, `params_calibrated=false`); `SPEC-M3` `INSUFFICIENT_EVIDENCE_UNCALIBRATED`; single-process pytest combining `catboost`/`pyarrow` + `amde.aim_ultra.isolation` fork segfaulted and `torch._C` failed inside that 262-test process (all 5 torch tests + `6/6` acceptance pass individually) |
| **AMDE V8 FULL Integrated** | `PASS_WITH_LIMITATIONS` | `SPEC-D4` MiniLM ONNX FP32 `MRR=0.8611` (`+0.6525` vs hashed-BoW `0.2086`, zero `transformers`); `SPEC-G-SIGN` Rust CSR SpMM `0.6875` (`+0.3958` vs raw `0.2917`, `2.40 ms`); `SPEC-D3` penultimate embeddings `0.775`/`0.825` vs `0.175` fallback; `SPEC-D1` `TabICLv2` quarantined `0.9867` on `breast_cancer_sub250`; `SPEC-FUSION` `CalibratedPredictor` wired | `SPEC-D2` Chronos & `SPEC-D5` DistilHuBERT safetensors SHA-verified on disk (`PARTIAL_FALLBACK_ONLY` pending optional Python 3.11 `transformers`/`chronos` env); `ConvNeXt-Tiny` unbenchmarked; `microsoft/wavlm-base-plus` excluded (`CC-BY-SA-3.0`); 3 upstream unfixed advisories remain |

---

## 2. Work Package Ledger (`WP-001`–`WP-015`)

| WP | Verdict | Evidence / Key Measured Outcome |
|---|---|---|
| `WP-001` | `PASS` | `evidence/v8_pre_anmc_baseline_lock.json`, `evidence/v8_final_opt_preregistration.json`, 4 active GitHub rulesets verified |
| `WP-002` | `PASS` | `optional_providers.py:47` delegates to `load_image_rgb_safe` (`O_NOFOLLOW`, `formats=` allowlist, bomb cap, zero `ImageMath`/`ImageCms`), CLI `--categorical-indices/--categorical-kinds`, opt-in `hard_timeout_subprocess=True` (`SIGTERM -> SIGKILL` process group), `verify_4d_replay_isolated` |
| `WP-003` | `PASS` | 4 `#![forbid(unsafe_code)]` Rust kernels (`eval_tree_ensemble_f64` **22.13x**, `dataset_fingerprint_f64` **26.94x**, `nd_chunk_stats_f64` **28.42x**, `sparse_csr_spmm_f64` **14.63x** — recorded in `anmc_execution_ledger.jsonl` from `test_v8_native_kernels_parity.py` 10-trial bench), `0.0` parity diff across all 4, `7/7` Rust unit tests |
| `WP-004` | `PASS` | Stdlib-only ANMC core (`contracts`, `registry`, `context_bus`, `runtime`, `router`, `controller`) + lazy `AIM`/`FULL` `amf_bridge.py`, `18/18` tests pass |
| `WP-005` | `PASS` | `9/9` live HuggingFace Hub API provenance metadata records pinned (`evidence/anmc_upstream_provenance_v1.json`) |
| `WP-006` | `PASS_WITH_LIMITATIONS` | `all-MiniLM-L6-v2` official ONNX FP32 (`201.7 MiB`, `49.31 ms`, `IQR 2.59 ms`) vs INT8 AVX2 (`115.28 MiB`, `48.56 ms`, `cos_min=0.989908` — FP32 preferred default, INT8 opt-in); `TabICLv2` quarantined (`628 MiB`, `13.0 s` cold iris); `microsoft/wavlm-base-plus` raw `UniSpeech/LICENSE` verified **`CC-BY-SA-3.0` → EXCLUDED** |
| `WP-007` | `PARTIAL` | `312` records, `0` cross-partition family overlap (`P-TRAIN=69`, `P-DEV-CAL=34`, `P-HOLDOUT-LOCKED=101`, `EXCLUDED_DUP=75`, `CANDIDATE_PENDING_HUMAN_REVIEW=33`); nominal shortfalls (`-31` train, `-22` dev-cal, `-3..-11` holdout); `5` informational cross-partition `exact_row_near_col_shape_match` flags recorded in `global_family_registry_summary.json` (`openml_547`/`522` vs `openml_47044`/`46732`, `openml_694` vs `openml_1523`, `openml_47044` vs `openml_46732`) |
| `WP-008` | `PARTIAL` | `DATA-003` real OpenML 3-fold leak-free CV: `46` `P-TRAIN` (`230` rows) + `25` `P-DEV-CAL` (`125` rows); `DATA-004` `355` single-host traces (`distinct_host_profiles=1`, `multi_host_qualified=False`); `0` holdout overlap |
| `WP-009` | `PASS_WITH_LIMITATIONS` | Pure-JSON tree exports targeting Rust `eval_tree_ensemble_f64` (`max_abs_diff <= 1.11e-16`). `SPEC-M1`: `PARTIAL` (heuristic proxy leakage target); `SPEC-M2`: `INCONCLUSIVE` (`0.0306` vs `hist_gbdt` `0.0142`, `params_calibrated=false`); `SPEC-M3`: `INSUFFICIENT_EVIDENCE_UNCALIBRATED` (OOF Platt Brier delta CI95 upper `+0.0514`); `SPEC-M4`: `PARTIAL` (OOF conformal coverage `wall p90=0.904`, `rss p95=0.960`, live RSS target, single host). Fixed `ResourceForecast` kwargs bug in `resource_exec.py` |
| `WP-010` | `PASS` | `MODEL-008` (`SPEC-M5`) `SubtreePCFG` + `KnowledgeAtlas` `CONTRADICTED_BY` bug fix + optional SR/IR hooks; `sr_1` median RMSE `0.5795` vs `0.7973`, `sr_2` regressed `0.4891` vs `0.4634` (`matched_sr_improved_or_tied_count: 2/3`), `ir_2` avoided `diverging_overflow_trap` cleanly (note `ir_1` cap=6 unguided beat guided `3.1962` vs `3.6835`) |
| `WP-011` / `WP-012` | `PASS_WITH_LIMITATIONS` | Fixed 3 `neural_providers.py` bugs + audit-remediated `openfe_lite` train/test pair alignment (`fit_openfe_lite_spec`/`apply_openfe_lite_spec`, verified `train_test_feature_aligned=true`, `breast_cancer_sub250=0.9733`), added `CalibratedPredictor` fusion (cal-eval `0.1943->0.1565`, test post-cal `0.2519`), `SIGN` CSR graph, `PointwiseHistGBDTRanker`, adaptive `bootstrap_block_len`; `SPEC-D4`/`SPEC-G-SIGN`/`SPEC-FUSION` `PASS`, `SPEC-D1`/`D3` `PASS_WITH_LIMITATIONS`, `SPEC-D2`/`D5` `PARTIAL_FALLBACK_ONLY` |
| `WP-013` | `PASS_WITH_LIMITATIONS` | `anmc status`/`doctor` & `telemetry summary` CLI, `capability_registry` (`39` capabilities, `amde.v8.anmc` classic-clean `optional_deps=()`), `unified_bridge` metadata; Level-B LOSO (`P-DEV-CAL`, `n=25`): default `hist_gbdt=0.014175`, full gated=`0.014175`, without `SPEC-M3` gate=`0.030592` (`+0.016418 [+0.003641, +0.030894]`), `max_ood_mahalanobis=3.068987`, router median overhead `3.2802 ms` → recommendation `"off"` |
| `WP-014` | `PASS_WITH_LIMITATIONS` | `lazy_heavy_or_aim: []`, Rust backend active, WAL batch 200 **`3.82x`** (`1003.25 -> 262.74 ms`), audio extract 4096 `1.4612 ms` (`10.38x` vs strided 512-sample DFT proxy), Caruana `n=24` synthetic Gaussian DGP `21/24` wins (`KEEP_GREEDY_DEFAULT_FISTA_OPT_IN_SYNTHETIC_DGP_ONLY`), CLI cold-start gap documented |
| `WP-015` | `PASS_WITH_LIMITATIONS` | Real `systemd-run` `2 GiB` zero-swap `CPUQuota=200%` cgroup v2: `4s` hard kill verified (`4.034s`), `20s` wine `VERIFIED` (`abs_diff=0.0`), `30s` diabetes `VERIFIED` (`abs_diff=0.0`), cgroup `memory.peak` `248.36 MiB` (`214.39 MiB` parent `VmHWM`, `210.70 MiB` children `ru_maxrss`); 3-edition isolation `3/3`, chaos/security `6/6`, supply-chain audit `PASS`; independent read-only adversarial audit findings remediated (`PASS_WITH_LIMITATIONS`) |

---

## 3. Supply-Chain, Security & Protected Boundaries

- `scripts/security_supply_chain_audit.py`: `status=PASS`, `ast_unsafe_findings=[]`, `secret_findings=[]`, `sbom_components_count=44`, `core_classic=PASS`, `aim=PASS`, `full_optional_providers=PASS_WITH_ADVISORIES`.
- Known unfixed upstream advisories: `paste 1.0.15` (`RUSTSEC-2024-0436`), `lightgbm 4.7.0` (`CVE-2026-92786`), `pillow 13.0.0` (`CVE-2026-137940`, mitigated at `optional_providers.py:47` via `load_image_rgb_safe`).
- Protected external scanners `pip-audit` and `cargo-audit` are not installed in the local WSL2 environment (`TOOL_NOT_INSTALLED_CVE_SCAN_PENDING`).
- **Protected assets untouched:** `v7.1.1` `SHA256SUMS.txt` (`1,274` entries, byte-identical `aedc09d1...`), `src/amde/aim_ultra/*`, `pyproject.toml`, `MANIFEST.in`, PR `#58/#59/#60`, `main`, `develop`, and legacy Windows checkout `/mnt/c/Users/Admin/Downloads/AMDE_Autonomous_ML_Discovery_Engine`.

---

## 4. Stage 7 Readiness & Remaining Owner Decisions

- **Technical Readiness:** Ready for owner review of branch `feat/v8-anmc-and-final-opt` as a **private pre-release engineering candidate with `anmc_mode="off"` default**. Not recommended for un-gated `anmc_mode="active"` meta-routing until `P-TRAIN` expands well beyond `46` datasets and `SPEC-M2`/`M3` beat constant `hist_gbdt` out-of-sample.
- **Unauthorized Owner Gates Remaining:**
  1. `DEC-003` (`WP-016`): Official package identity / manifest / layout migration.
  2. `DEC-004`: Production artifact / wheel cryptographic signing.
  3. `DEC-005` (`WP-017`): Merging PR `#58/#59/#60` chain, final release tagging, and public/PyPI publication.
