# AMDE V8 Final System Qualification Report (`WP-001`–`WP-015`)

- **Branch:** `feat/v8-anmc-and-final-opt` (stacked cleanly on PR `#60` `1279c4f66e3670f56e03a58dfc798fd96e1ab2b2`)
- **Worktree:** `/home/lnta/AMDE_UNIFICATION_ARCHIVE/work/wt_amde_v8_teamwork` (linked ext4 worktree of `/home/lnta/AMDE_UNIFICATION_ARCHIVE/work/amde_unified`)
- **Date:** `2026-12-27`
- **Scope:** `WP-001` through `WP-015` + Phase 1–2 closure executed on `feat/v8-anmc-and-final-opt`. `WP-016` (`DEC-003`) and `WP-017` (`DEC-004`/`DEC-005`) are now conditionally authorized and execute strictly after final independent audit sign-off.
- **Q4 Compliance:** Zero third-party source code copied into AMDE core logic; `P-HOLDOUT-LOCKED` (`101` datasets, vault SHA-256 `135203d97133b6d638c285e0f2020665440848f27fffe62b4015ae48b1f46e23` / family vault `c9ad7d666bbd8a696f8b9401ecc66024d9feeb5f6c1cf9296f486c961a457c44`) was never downloaded, read, trained on, or tuned against.

---

## 1. Edition Readiness Summary

| Edition | Verdict | Key Verification | Primary Remaining Limitations |
|---|---|---|---|
| **AMDE V8 CLASSIC** | `PASS_WITH_LIMITATIONS` | `0` `amde.aim_ultra` imports, `0` eager heavy-ML imports, passes `torch`/`torchvision`/`transformers` blocked test, `248.36 MiB` cgroup `memory.peak` (`214.39 MiB` parent `VmHWM`, `210.70 MiB` children `ru_maxrss`) under real `2 GiB` zero-swap cgroup v2 (`CPUQuota=200%`), `39` registered capabilities | CLI cold start `146.4 ms` (`telemetry summary`) / `150.4 ms` (`--help`) / `172.3 ms` (`info`) / `211.3 ms` (`anmc status`) > historical `120 ms` target (`bare python3 = 46.55 ms`, `-S = 14.17 ms`); Rust `.whl` built in ext4 cache |
| **AMDE V8 AIM Standalone** | `PASS_WITH_LIMITATIONS` | Lazy AMF `4.0.0` bridge preserves exact `ModelCard` hash parity; `SPEC-M5` (`MODEL-008`) `PASS` (`use_var_weights=False` improved `sr_2` `3W/2L → 4W/1L`, `sr_3` `-0.1158`, `sr_4` `-0.1743`); `SPEC-M3` uncalibrated guard prevented `+0.0164` negative transfer on `P-DEV-CAL` | `SPEC-M2` `INCONCLUSIVE` vs constant `hist_gbdt` (`n=46` train, `params_calibrated=false`); `SPEC-M3` `INSUFFICIENT_EVIDENCE_UNCALIBRATED`; single-process pytest combining `catboost`/`pyarrow` + `amde.aim_ultra.isolation` fork segfaulted and `torch._C` failed inside that 262-test process (isolated suites pass) |
| **AMDE V8 FULL Integrated** | `PASS_WITH_LIMITATIONS` | `SPEC-D4` MiniLM ONNX FP32 `MRR=0.8611` (vs TF-IDF `0.2531`, hashed-BoW `0.2086`); `SPEC-D2` `Chronos-Bolt-Tiny` live verified (`MAE 0.5704` vs naive `1.6743` [4/4] & lag-7 `0.5891` [3/4], `14.96 ms` warm, `493.74 MiB`); `SPEC-D5` `DistilHuBERT` live verified (`1.000` vs DSP `0.650`, `802.56 MiB`); `SPEC-G-SIGN` Rust CSR SpMM `0.6875` (`+0.3958`, `1.194 ms`); `SPEC-D3` `mobilenet_v3_small`/`resnet18` `0.775`/`0.825` (beats `convnext-tiny-224` `0.7625`/`1081.8 MiB` on upsampled digits); `SPEC-D1` `TabICLv2` quarantined `0.9867`; `SPEC-FUSION` `0%`/`50%` dropout test calibration verified (`post_ece` `0.1542`/`0.1830` on small split) | `SPEC-D2`/`D5` evaluated on small synthetic scopes (`n=4` series / `n_test=20` clips); `ConvNeXt-Tiny-224` kept optional; `microsoft/wavlm-base-plus` excluded (`CC-BY-SA-3.0`); live `pip-audit`: `lightgbm==4.7.0` & `pillow==13.0.0` unfixed upstream; legacy `paste 1.0.15` pending CI `cargo-audit` |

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
| `WP-010` | `PASS` | `MODEL-008` (`SPEC-M5`) `SubtreePCFG` + `KnowledgeAtlas` `CONTRADICTED_BY` bug fix + optional SR/IR hooks; post-`ff721f6` `use_var_weights=False`: `sr_1=0.6810` (`2W/3L`), `sr_2=0.4765` (`4W/1L`, `+0.0132` vs unguided `0.4634`), `sr_3=0.3071` (`-0.1158`), `sr_4=0.3631` (`-0.1743`, `3W/2T/0L`), `ir_2` avoided `diverging_overflow_trap` (note `ir_1` cap=6 unguided beat guided `3.1962` vs `3.6835`) |
| `WP-011` / `WP-012` | `PASS_WITH_LIMITATIONS` | Fixed 3 `neural_providers.py` bugs + `openfe_lite` train/test pair alignment (`train_test_feature_aligned=true`, `breast_cancer_sub250=0.9733`), `Chronos-Bolt-Tiny` `inputs=` fix live verified, `CalibratedPredictor` fusion (cal-eval `0.1943->0.1565`, test post-cal `0.2519`; `0%`/`50%` dropout ECE `0.296->0.154` / `0.296->0.183`), `SIGN` CSR graph (`1.194 ms`), `PointwiseHistGBDTRanker`, adaptive `bootstrap_block_len`; `SPEC-D4`/`SPEC-G-SIGN`/`SPEC-FUSION` `PASS`, `SPEC-D1`/`D2`/`D3`/`D5` `PASS_WITH_LIMITATIONS` |
| `WP-013` | `PASS_WITH_LIMITATIONS` | `anmc status`/`doctor` & `telemetry summary` CLI, `capability_registry` (`39` capabilities, `amde.v8.anmc` classic-clean `optional_deps=()`), `unified_bridge` metadata; Level-B LOSO (`P-DEV-CAL`, `n=25`): default `hist_gbdt=0.014175`, full gated=`0.014175`, without `SPEC-M3` gate=`0.030592` (`+0.016418 [+0.003641, +0.030894]`), `max_ood_mahalanobis=3.068987`, router median overhead `3.2802 ms` → recommendation `"off"` |
| `WP-014` | `PASS_WITH_LIMITATIONS` | `lazy_heavy_or_aim: []`, Rust backend active, WAL batch 200 **`3.82x`** (`1003.25 -> 262.74 ms`), audio extract 4096 `1.4612 ms` (`10.38x` vs strided 512-sample DFT proxy), Caruana `n=24` synthetic Gaussian DGP `21/24` wins (`KEEP_GREEDY_DEFAULT_FISTA_OPT_IN_SYNTHETIC_DGP_ONLY`), CLI cold-start gap documented |
| `WP-015` | `PASS_WITH_LIMITATIONS` | Real `systemd-run` `2 GiB` zero-swap `CPUQuota=200%` cgroup v2: `4s` hard kill verified (`4.034s`), `20s` wine `VERIFIED` (`abs_diff=0.0`), `30s` diabetes `VERIFIED` (`abs_diff=0.0`), cgroup `memory.peak` `248.36 MiB` (`214.39 MiB` parent `VmHWM`, `210.70 MiB` children `ru_maxrss`); 3-edition isolation `3/3`, chaos/security `6/6`, supply-chain audit `PASS`; independent read-only adversarial audit findings remediated (`PASS_WITH_LIMITATIONS`) |

---

## 3. Supply-Chain, Security & Protected Boundaries

- `scripts/security_supply_chain_audit.py`: `status=PASS`, `ast_unsafe_findings=[]`, `secret_findings=[]`, `sbom_components_count=44`, `core_classic=PASS`, `aim=PASS`, `full_optional_providers=PASS_WITH_ADVISORIES`.
- Known unfixed upstream advisories: `paste 1.0.15` (`RUSTSEC-2024-0436`), `lightgbm 4.7.0` (`CVE-2026-92786`), `pillow 13.0.0` (`CVE-2026-137940`, mitigated at `optional_providers.py:47` via `load_image_rgb_safe`).
- Live `pip-audit 2.10.1` ran in isolated `/home/lnta/AMDE_BUILD_CACHE/venv_audit`; local `cargo-audit` compile failed on `ring` compiler flag (gated to run inside GitHub Actions `ubuntu-22.04` CI before `WP-017` tagging/publication).
- **Protected assets untouched:** `v7.1.1` `SHA256SUMS.txt` (`1,274` entries, byte-identical `aedc09d1...`), `src/amde/aim_ultra/*`, `pyproject.toml`, `MANIFEST.in`, PR `#58/#59/#60`, `main`, `develop`, and legacy Windows checkout `/mnt/c/Users/Admin/Downloads/AMDE_Autonomous_ML_Discovery_Engine`.

---

## 4. Mandatory Transparency Disclosures & Release Sequence

- **Technical Readiness:** Ready for Final Independent Read-Only Auditor (`P0`/`P1`/`P2`/`P3`), followed by `WP-016` (`chore/v8.0.0-manifest-and-layout-bump`) and `WP-017` (`PR #58/#59/#60` dependency-ordered merge, keyless signing if CI environment configured, `v8.0.0` tag, GitHub Release, optional PyPI).
- **Mandatory Disclosures (Part XIV):**
  - `anmc_mode="off"` remains the default (do **not** enable un-gated `SPEC-M2`/`M3` routing).
  - `SPEC-M1`: `PARTIAL` (heuristic proxy leakage target); `SPEC-M2`: `INCONCLUSIVE` (`params_calibrated=false`); `SPEC-M3`: `INSUFFICIENT_EVIDENCE_UNCALIBRATED`; `SPEC-M4`: single-host `DATA-004` (`multi_host_qualified=false`).
  - `SPEC-D2` (`Chronos-Bolt-Tiny`) & `SPEC-D5` (`DistilHuBERT`) qualified on small synthetic scopes (`n=4` series, `n_test=20` clips); `ConvNeXt-Tiny-224` optional only.
  - `VCFE-003`: `EXPERIMENTAL`.
  - `QUAL-003`: human-attestation caveat preserved.
  - `medical_validity_status: NOT_ESTABLISHED` (AMDE is NOT medically validated).
  - Live `pip-audit 2.10.1` (`2026-12-27`): `lightgbm==4.7.0` (`CVE-2026-92786`) and `pillow==13.0.0` (`CVE-2026-137940`) have no upstream fix yet; legacy `rust/Cargo.lock` `paste 1.0.15` (`RUSTSEC-2024-0436`) retained pending CI `cargo-audit` verification inside GitHub Actions `ubuntu-22.04` CI.
