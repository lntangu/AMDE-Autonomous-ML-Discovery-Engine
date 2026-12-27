# AMDE V8 — Formal Three-Track Pre-Release Qualification Matrix

Tracks are strictly separated. Maturity or CI evidence from one track is **never** used to qualify another.

---

## 1. Release-State Summary

| Track | Current Recommended State | Authoritative Scope | Blockers to `RELEASE_CANDIDATE` / `RELEASED` |
|---|---|---|---|
| **CLASSIC** (`amde_v8` tabular/classic + `amde_v75`) | **`PRE_RELEASE_QUALIFIED`** *(pending owner merge + signing)* | `37` V8 Registry caps (`6 QUALIFIED`, `11 INTEGRATION_TESTED`, `20 UNIT_TESTED`, `0 BLOCKED`); `6` `VALIDATED` Domain Packs; `amde-v8 discover --csv` & `replay --bundle` verified; runtime `governed_deterministic` default + opt-in `extreme_performance` (`execution_profiles.py`, `feature_evolution.py`, true nested `stacking.py`, `distributed.py` local multiprocess) | Owner PR #58→#59 merge; unified `amde-automl==7.1.1` wheel still carries v7.1.1 base deps (`scipy`, GBDTs, `pandas`, `matplotlib`); signing `UNSIGNED_SHA256_VERIFIED_ONLY` (`SIGNING_DRY_RUN_VERIFIED` prototype added); clean-checkout Round 5 `sdist` `1.40 MiB` / wheel `1.39 MiB` vs dirty `rust/amde_v75_core/target/` `80.7 MB` (frozen `MANIFEST.in`) |
| **AIM Standalone** (`amde.aim_ultra`) | **`PRE_RELEASE_QUALIFIED`** *(GA tag `aim-ultra-ga-20261224` separate)* | `44` active caps (`43 VERIFIED`, `1 EXPERIMENTAL`=`VCFE-003`, `0 BLOCKED`); `A#3` isolated `eval_landscape` replay across all 7 kinds; knowledge-reuse ablation verified `66.7%` eval savings, `0/5` false suppression; Reviewers J/M backlog closures (`G-09`, `G-10`, `G-16`, `G-18..G-22`, `G-25`, `G-28`, `cps_kernels`); Win32 Job Objects commit-charge backend `VERIFIED_ON_WINDOWS_CI` (`52051116226`) | Owner decision on `VCFE-003` experimental status; human-attestation caveat on `QUAL-003`; signing `UNSIGNED_SHA256_VERIFIED_ONLY`; Windows physical RSS cap `UNSUPPORTED` (commit-charge opt-in only) |
| **FULL Integrated** (CLASSIC + AIM + Multimodal/N-D) | **`DEVELOPMENT_READY`** | Unified bridges, all 9 CPU modality pipelines (`ModalityResult(verified_independently=False)` standalone; canonical receipts via `discover_multimodal` & 6/6 Domain Packs with `isolated_replay=False`), hardened survival core (`Bonferroni alpha_adj=0.05/3` + Harrell `EPV >= 5.0`, `v3` reconciliation), nominal categorical one-hot API, `O(1)/O(Δ)` WAL watermark (`distributed.py`), Reviewer Q **`PASS_WITH_LIMITATIONS`** (`18/18` `Q-01..Q-18` closed) | Unfixed upstream advisories (`lightgbm==4.7.0` `CVE-2026-92786`, `pillow==13.0.0` `CVE-2026-137940` pending `13.1.0` `2027-01-02`); `paste==1.0.15` (`RUSTSEC-2024-0436` unmaintained, not a CVE); neural deep encoders optional; `VOI` remains `INSUFFICIENT_EVIDENCE_UNCALIBRATED`; `medical_validity_status: NOT_ESTABLISHED`; multi-node cluster qualification deferred (`INTERFACE_READY_UNQUALIFIED_NO_CLUSTER`) |

*No track is marked `RELEASED`. Owner retains sole merge, tag, signing, and publication authority.*

---

## 2. Track Qualification Requirements & Evidence

### A. CLASSIC Track

| Requirement | Required Evidence | Actual Status | Evidence / Notes |
|---|---|---|---|
| Clean wheel build & install | `pip wheel` + `--target` install outside repo | **PASS** | `amde_automl-7.1.1-py3-none-linux_x86_64.whl` (`1.38 MB`, `14 MB` unpacked, `6` Domain Packs, `HEAVY: []`) |
| Minimal runtime imports | Zero eager `numpy`/`sklearn`/`torch`/GBDT on `info`/`doctor` | **PASS** | Verified in clean wheel install & `test_acceptance_classic_profile_lazy_imports_packs_and_pipeline` |
| Minimal wheel-only deps | Separate slim wheel free of `scipy`/GBDTs/`pandas`/`matplotlib` | **KNOWN_LIMITATION** | Runtime lazy isolation enforced; `pyproject.toml` retains v7.1.1 base deps for backward compatibility |
| User CSV end-to-end CLI | `amde-v8 discover --csv` → `VERIFIED` + `replay --bundle` | **PASS** | `test_v8_cli_ux_and_replay.py`; `bc200` `758.7 ms`, bundle replay `2.20 ms` |
| CLI error UX & fail-closed | Bad JSON/args → structured JSON `exit 2`; ghost `replay` fails | **PASS** | `test_cli_error_ux_no_tracebacks_and_nonexistent_replay_fails_closed` |
| V7.5 ledger tamper protection | Rollback/corrupt/symlink anchor blocks `append()` & verify | **PASS** | `F#SOAK-1` fixed in `src/amde_v75/ledger.py`; `test_v8_soak_and_recovery.py` |
| Bounded soak (10× sequential) | No FD leak, bounded RSS/storage, historical replay intact | **PASS** | `test_soak_sequential_discovery_runs_and_bounded_growth` |
| Cross-platform CI | Linux (3.10–3.14), Windows (3.10–3.14), macOS (3.12) | **PASS** *(re-verified on final pushed SHA)* | Round 5 `04d272f`: `37/37` jobs passed (`52062207120`, `52062213270`, `52062207330`, `52062213238`) |
| Artifact signing | Production OIDC/Sigstore signature | **BLOCKED (OWNER)** | `UNSIGNED_SHA256_VERIFIED_ONLY` ([PRODUCTION_SIGNING_CHECKLIST.md](../security/PRODUCTION_SIGNING_CHECKLIST.md)) |

### B. AIM Standalone Track

| Requirement | Required Evidence | Actual Status | Evidence / Notes |
|---|---|---|---|
| Full discovery lifecycle | Propose → DSE → WM rank (advisory) → Eval → Isolated verify → WAL/Atlas/Memory | **PASS** | `tests/aim_ultra/` (`290 passed` on `3f94a21`) |
| `A#3` independent replay | Real `eval_landscape` subprocess across all 7 kinds; unknown closures `EVALUATED_UNVERIFIED` | **PASS** | Reviewer E `PASS`; `test_v8_a3_independent_replay_matrix.py` |
| Knowledge-reuse value | 5-seed ablation vs cold start + shifted-condition check | **PASS** | `cold_evals=6.0 → warm_evals=2.0` (`66.7%` saved), `delta_best=0.0`, `reconsidered=4.0`, `false_suppression=0/5` |
| Linux hard RAM containment | Delegated systemd cgroup v2 (`ENFORCED`, `0` leaked units) | **PASS** | Benchmark v3/v3_reval W5 (`8/8`, `leaked_failed_units=0`) |
| Windows hard RAM containment | Win32 Job Objects | **VERIFIED_ON_WINDOWS_CI** *(commit-charge opt-in only)* | `src/amde_v75/_win32_job.py` (`allow_win32_commit_limit=True`, `ENFORCED_COMMIT_ONLY`, `limit_kind="win32_job_commit_bytes"`, live-verified on `windows-latest / py3.12` run `52051116226`); physical RSS stays `UNSUPPORTED` and fails closed when `require_hard_limit=True` by default |
| macOS hard RAM containment | OS kernel hard RAM cap | **UNSUPPORTED** | Reported truthfully via `EnforcementLevel.UNSUPPORTED` |
| Benchmark evidence | Immutable v1/v2/v3 + clean-SHA `v3_reval` | **PASS** | `6` datasets × `3` seeds (< `n>=12` Holm floor; exploratory) |

### C. FULL Integrated Track

| Requirement | Required Evidence | Actual Status | Evidence / Notes |
|---|---|---|---|
| AIM ↔ V7.5 ↔ V8 bridges | WAL projection, FailureAtlas→Frontier, advisory WM separation, scoped executor | **PASS** | `test_v8_aim_integration.py`, `test_v8_full_system_acceptance.py` |
| All 6 Domain Packs | Executed end-to-end vs baselines (below) | **PASS** (**6/6** canonical `amde.verification_receipt/1.0` receipts) | `52.2–928.2 ms` (untimed Round 2 warm medians; re-profiled in Final Campaign) |
| 9 CPU modality pipelines | End-to-end tests + zero eager neural imports (below) | **PASS** *(baseline-level)* | See §4 honest matrix |
| Optional neural providers | Lazy imports; GPU/weights not bundled | **OPTIONAL_PROVIDER_DEPENDENT** | `neural_providers.py`, `optional_providers.py` |
| VOI probability calibration | Brier CI95 < 0.25 & ECE <= 0.12 across `n>=42..104` clusters | **INSUFFICIENT_EVIDENCE_UNCALIBRATED** | Explicitly tracked in `FF-VOI-CAL-001` |
| Live dependency CVE closure | `lightgbm`, `pillow`, `[signing]` `cryptography`, legacy `metal`/`paste` | **OPEN_UPSTREAM** | Round 6 live `pip-audit` (`195` pkgs) + `osv.dev` (`30`+`151` crates): `amde_v75_core` `0` findings; `lightgbm==4.7.0`, `pillow==13.0.0` unfixed; `cryptography>=50.0.0` bump proposed for `[signing]` |
| End-to-end product profiling | Cold import, CLI, CSV discover, bundle replay, peak RSS | **PASS** | `evidence/v8_product_e2e_profile.json` + `evidence/v8_ultimate_campaign_profile.json` (`VmHWM=216.38 MB`) |

---

## 3. Six Built-In Domain Packs — Honest Product Status

**6/6** built-in Domain Packs emit canonical **`amde.verification_receipt/1.0`** receipts verified via fresh replay (and CLI `amde-v8 replay --bundle` for tabular discovery bundles, failing closed on tampered metrics/artifacts, stale specs, and non-`VERIFIED` verdicts). In-process replay packs honestly set `isolated_replay=False`. Round 2 quiet-host untimed 5-trial medians come from `evidence/v8_round2_performance_profile.json` (Final Campaign check in `evidence/v8_final_rc_profile.json`).

| Domain Pack | Entrypoint | E2E Status (Untimed R2 Median) | Baseline Check (Measured) | Receipt / Verification Emitted |
|---|---|---|---|---|
| `numerical_optimization` | `amde_v8.algo_discovery:AlgorithmDiscoveryEngine` | **PASS** (`140.9 ms`) | `9` ok, `1` E-Graph dedup vs `sgd_ho=3.0226` | `VERIFIED` (`amde.verification_receipt/1.0`, `prefer_native=False` replay, multi-point landscape digest, `isolated_replay=False`) |
| `ranking_recommendation` | `amde_v8.ranking:RankingDiscoveryWorkflow` | **PASS** (`52.2 ms`) | `pointwise_ridge` vs `pairwise_logistic`, query-group K-fold | `VERIFIED` (`amde.verification_receipt/1.0`, fresh local-fold replay, CLI tamper matrix tested) |
| `scientific_experimentation` | `amde_v8.scientific:ScientificDiscoveryEngine` | **PASS** (`151.0 ms`) | `2` paired multi-seed hypothesis tests | Epistemic `VERIFIED`/`REFUTED`/`CONTRADICTED` (`amde.verification_receipt/1.0`, `REJECTED` on non-`VERIFIED`, fail-closed identity/seeds/deltas, `isolated_replay=False`) |
| `survival_analysis` | `amde_v8.survival:SurvivalDiscoveryWorkflow` | **PASS** (`98.9 ms` R4 median) | Hardened schema (`values` required), long/wide parity, rich dynamics, `groups` patient CV, degeneracy/`NO_DEMONSTRABLE_DISCRIMINATION`/`UNCERTAIN_SIGNAL_CI_SPANS_CHANCE` separation; `external_survival_reconciliation_v3.json` (WHAS `lenstay` ablation, `veteran` one-hot `+0.0301 C`, `kidney` patient-grouped CV); `medical_validity_status: NOT_ESTABLISHED` | `VERIFIED` (`amde.verification_receipt/1.0`, fresh `harrell`/`uno`/`ibs` replay, verifier-error→`ERROR` tested) |
| `tabular_ml` | `amde_v8.pipeline:DiscoveryPipeline` | **PASS** (`532.3 ms` warm / `1.61 ms` replay) | `logreg_c1.0` vs `dummy` (`AdaptiveDiscoveryEngine`: `1,147.5 ms`) | `VERIFIED` (`amde.verification_receipt/1.0`, `TaskReplaySpec` + receipt) |
| `time_series_forecasting` | `amde_v8.time_series_pack:TimeSeriesDiscoveryWorkflow` | **PASS** (`928.2 ms`) | Expanding-window embargo `gap=1`, conformal intervals (`fb_at = t+1+delay`) | `VERIFIED` (`amde.verification_receipt/1.0`, fresh raw-series replay + trace SHA, error→`ERROR` tested) |

---

## 4. Nine Modalities & N-D Architecture — Honest Status Matrix

| Modality | Module | Classification | Downstream Discovery Workflow? |
|---|---|---|---|
| `text` | `modalities/text.py` | `END_TO_END_CPU_BASELINE` | TF-IDF lite classification, retrieval, anomaly detection (neural HF encoder optional) |
| `image_2d` | `modalities/image_2d.py` | `END_TO_END_CPU_BASELINE` | Histogram/gradient features + centroid clf + anomalies (ResNet/MobileNet/ViT optional) |
| `audio` | `modalities/audio.py` | `END_TO_END_CPU_BASELINE` | WAV loader (`32 MiB` cap) + DFT spectral band features + centroid clf (HF encoder optional) |
| `video` | `modalities/video.py` | `END_TO_END_CPU_BASELINE` | Frame-delta temporal features + event detection + centroid clf (deep video deferred) |
| `graph` | `modalities/graph.py` | `END_TO_END_CPU_BASELINE` | PageRank, clustering, components, label-prop communities, Adamic-Adar link prediction |
| `spatial_3d` | `modalities/spatial_3d.py` | `END_TO_END_CPU_BASELINE` | Point-cloud + voxel features, centroid clf, kNN outliers (3D neural deferred) |
| `spatiotemporal_4d` | `modalities/spatiotemporal_4d.py` | `STREAMING_ANALYTICS_WITH_CHECKPOINT` | Streaming `(T,D,H,W)` flux/energy/anomalies + atomic checkpointing (no supervised clf) |
| `timeseries` | `modalities/timeseries.py` + `time_series_pack.py` | `END_TO_END_CPU_WORKFLOW` | Multi-horizon CV, embargo `gap`, exogenous ridge, split-conformal/ACI, causal MAD |
| `cross_modal` | `modalities/cross_modal.py` + `discovery_engine.py` | `END_TO_END_CPU_WORKFLOW` | Early/late/hybrid fusion, missing-modality stress, `NDTensorContract` + replay receipt |
| Optional neural | `modalities/{neural,optional}_providers.py` | `OPTIONAL_PROVIDER_DEPENDENT` | Lazy imports only (`torch`, `torchvision`, `transformers`, `PIL`, `networkx`) |

---

## 5. Owner Review & Merge Sequence

1. Review & merge **PR #58** (`feat/v8-post-pr57-reliability-and-discovery` @ `d9948ef` → `main`).
2. Confirm updated `main` ancestry and CI.
3. Retarget/reconcile **PR #59** (`feat/v8-aim-unified-integration-and-ceiling`) against `main` if desired; verify final CI passes across all 4 workflows.
4. Review & merge **PR #59**.
5. Record owner decisions on: (a) slimming `pyproject.toml` base deps into separate wheels in a future breaking minor/major release, (b) optional-provider CVE waivers/upgrades once upstream releases land, (c) `VCFE-003` experimental flag, (d) Windows Job Objects implementation on Windows CI, (e) production Sigstore signing ceremony.
