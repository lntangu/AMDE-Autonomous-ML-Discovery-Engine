# AMDE V8.0.1 Release Notes (Published — GitHub Releases, TestPyPI & PyPI)

> **Release status:** **PUBLISHED** — GitHub Release [`v8.0.1`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.1) (`2026-12-29T05:43:24Z`, `20` verified assets, tag object `9367cfd26410fdaa7f1051913028d916d6c68b5c` → commit `54f9a8f179ff0e9c9b4ef3eb9e9723782696eeed`, signing run [`52457935997`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52457935997), `KEYLESS_SIGSTORE_OIDC_VERIFIED` `5/5`, wheel SHA-256 `53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501`). **Post-release PyPI promotion (`2026-12-30`):** **LIVE on [TestPyPI](https://test.pypi.org/project/amde-automl/8.0.1/)** (run [`52722783458`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52722783458)) and **production [PyPI](https://pypi.org/project/amde-automl/8.0.1/)** (run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774), PEP 740 attested; see [`PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](../security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md)). *Note:* PyPI's rendered long description for immutable `8.0.1` reflects pre-PR#77 `README.md` because `8.0.1` was built from `54f9a8f1...` and cannot be replaced. Previous immutable release [`v8.0.0`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.0) (`sha256:aa8eafde8038e6ef033b9656c0d399819ed5fc322045a8eb10d934da60160c1e`) is preserved unchanged. Annotated Git tag `v8.0.1` is unsigned (no local GPG/SSH key configured).

`AMDE V8.0.1` is a backward-compatible patch release focused on correctness, reliability, packaging, supply-chain hardening, documentation clarity, and honest scientific reporting. `amde.__version__` intentionally remains `"7.1.1"` for V7.1.1 compatibility.

---

## 1. Change Classification Matrix

| Area | Classification | Summary | API Compatible? |
|---|---|---|---|
| `src/amde/engine.py` (`evaluate_sealed_holdout`) | `PATCH_FIX` | Imports missing `EvaluationError` (previously raised `NameError` on empty token). | Yes |
| `src/amde/engine.py` (worker pipe recovery) | `PATCH_FIX` | Catches `OSError` alongside `EOFError`/`BrokenPipeError` on `recv()` and protects post-`poll()` dead-worker reads. | Yes |
| `src/amde/archive/elite.py` & `pareto.py` | `PATCH_FIX` | Deterministic `canonical_hash` tie-breaking in `EliteArchive._sort_and_trim()` and `ParetoArchive._prune_crowding_distance()`. | Yes |
| `src/amde_v75/adapters/aim_ultra_ga.py` | `PATCH_FIX` | Emits `verification_source` (`explicit_arg`, `env_override`, `package_parent`, `cwd_git_repo`, `not_found`) on `AdapterResult.payload`. | Yes |
| `src/amde_v8/anmc/runtime.py` (`validate_onnx_artifact_safe`) | `PATCH_SECURITY` | Eliminates TOCTOU by reading & SHA-256 hashing once from a single `O_NOFOLLOW` file descriptor and passing bytes via `onnx.load_model_from_string()`. | Yes |
| `scripts/security_supply_chain_audit.py` | `PATCH_SECURITY` | Clean CycloneDX 1.5 SBOM (`metadata.tools`, root wheel SHA-256 `hashes`, `dependencies` graph, `--exclude-build-tools`, opt-in `--include-cargo-lock`) and live `--pip-audit-json`/`--cargo-audit-json` gating + caller-supplied `--signing-status`. | Yes |
| `.github/workflows/release-v8.yml` | `PATCH_SECURITY` | New SHA-pinned production release workflow with clean runtime-only SBOM venv, live CVE gating, full-asset `SHA256SUMS_ALL_ASSETS.txt`, and Sigstore OIDC signing. Marks prototype signing workflow deprecated for V8.0.1+. | Yes |
| `setup.py` (`OptionalBuildExt.run`) | `PATCH_PACKAGING` | Wraps `_build_portable_c_shared_lib()` and `self.compiler is None` check in `try/except` with fallback notice matching docstring. | Yes |
| `src/amde_v8/profiles.py` & `domain_packs/*/domain_manifest.json` | `PATCH_PACKAGING` | Aligns `PROFILE_SPECS` to `amde-automl` / `[v8-classic]`, `[v8-aim]`, `[v8-full]`, corrects transitive `scipy` wording, updates manifest floor from `>=8.0.0a1`/`rc1` to `>=8.0.0`. | Yes |
| `pyproject.toml` | `PATCH_PACKAGING` | Bumps version to `8.0.1` (`amde_v8.__version__ = "8.0.1"`) and fixes stale `Documentation` URL from `release-amde-automl` to `main/docs/GETTING_STARTED_V8.md`. | Yes |
| `README.md`, `docs/GETTING_STARTED_V8.md`, `docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md`, `CHANGELOG.md` | `DOCUMENTATION` | Full landing-page rewrite of `README.md`, V7.1.1 vs V7.5 vs V8 comparison matrix, prominent post-audit Track-A summary & disclosures, verified archive index, and `anmc status` fix (`disabled` key). | Yes |
| `tests/unit/test_v801_hardening.py` | `PATCH_FIX` | Dedicated regression tests covering `EvaluationError`, archive tie-breaks, `EGADAController` jitter sensitivity, `AMDE4Engine` fixed-budget repeatability (`n_jobs=1,2`), compiler-less `setup.py`, `profiles.py`, `AimUltraGaAdapter`, single-fd ONNX validation, and clean SBOM/live audit gating. | Yes |
| `AMDEClassifier` `roc_auc` / `neg_log_loss` objectives (`F-PROD-03`) | `FEATURE_V8_1` | Adds new public training-objective APIs; deferred to `V8.1.0`. | Deferred |
| Opt-in deterministic `max_evals` / time-invariant controller mode (`F-PROD-04`) | `FEATURE_V8_1` | Changes `EGADAController` reward-per-compute contract or adds new execution API; deferred to `V8.1.0`. | Deferred |
| Platform `amde-v75-core` abi3 native Rust wheel distribution (`F-PROD-01`) | `FEATURE_V8_1` | Changes published package artifact layout; deferred to `V8.1.0`. | Deferred |
| PyPI publishing for `8.0.x` (`F-SEC-02`) | `DEFERRED` | `publish-pypi.yml` gates `refs/tags/v6.*` / `release-amde-automl`; default channel remains GitHub Releases. | Deferred |
| Root manifest cleanup / `SHA256SUMS_AIM_ULTRA.txt` decoupling / retiring identical protected branches | `DEFERRED` | Preserves immutable V7.1.1 root `SHA256SUMS.txt` (`86/93` root files locked) and protected branches. | Deferred |
| `amde.v6` lazy `numpy` import (`F-PROD-08`) | `DEFERRED` | Broad typing impact in legacy `src/amde/v6/backends.py`. | Deferred |

---

## 2. Reproducibility Investigation Summary (`F-PROD-04`)

Reproducing against live source corrected an earlier incomplete diagnosis:
- **What IS deterministic already:** Under fixed `budget` with ample `timeout_seconds` (`wine` `budget=6`, `diabetes` `budget=18`), `AMDE4Engine` produces identical candidate hash sequences, strategy sequences, incumbent hashes, and metrics across repeated runs for BOTH `n_jobs=1` and `n_jobs=2` (batch reduction is already indexed by `idx`, not pipe arrival order).
- **What IS wall-clock sensitive (documented & reproduced):**
  1. `EGADAController.update_feedback` computes `reward = improvement / sqrt(max(0.01, train_duration))`. A `20 ms` jitter (`0.10s -> 0.12s` on a `0.3` improvement) changes reward `0.948683 -> 0.866025` and flips strategy selection at step 7 (regression locked in `test_egada_duration_jitter_sensitivity_documented_for_v81`).
  2. `AMDEClassifier` / `AMDERegressor` translate `time_budget=60` into `budget = 300` and gate search, stacking, CV split count, and OOF refits on `time.monotonic()`.
- Because changing `EGADAController`'s reward formula alters an existing documented/tested V8.0.0 contract, opt-in time-invariant deterministic search is assigned to **`V8.1.0`**.

---

## 3. Immutable Boundaries Preserved

- Root V7.1.1 `SHA256SUMS.txt` (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`, `1,274` entries) — **byte-identical**.
- Historical `v7.1.1` and `v8.0.0` Git tags and all `15` `v8.0.0` release assets — **untouched**.
- AIM ULTRA GA subsystem (`src/amde/aim_ultra/`, `docs/aim-ultra/`) — **untouched**.
- Canonical V7.5 foundation (`WalEventLedger`, `ResourceControllerV2`, `ArtifactRegistry`, `ExperimentStore`) — **preserved without duplication**.

---

## 4. Known Remaining Limitations in V8.0.1

- Pure-Python wheel ships zero Rust/C99 compiled binaries (`python_fallback` active).
- `AMDEClassifier` optimizes `accuracy`, `balanced_accuracy`, or `macro_f1` only (no `roc_auc` or `neg_log_loss`).
- Optional extras carry unfixed upstream advisories re-verified live on `2026-12-29` (`pip-audit 2.10.1`, run `52457935997`): `lightgbm==4.7.0` (`CVE-2026-92786` / `GHSA-fhjh-xqqj-cjf5`) and `pillow==13.0.0` (`CVE-2026-137940` / `GHSA-rr9w-vmjp-9cg9`) affecting `[gbdt]`, `[viz]`, `[anmc-vision]`, `[v7-compat]`, and `[all]`. Core, `[v8-classic]`, `[v8-aim]`, `[v8-full]`, and `rust/amde_v75_core` report `0` advisories.
- Published `v8.0.1` full SBOM (`amde_v8_sbom.cdx.json`, `28` comps) omitted transitive `packaging` (`matplotlib`/`plotly`); classic SBOM (`8` comps) had `0` exclusions. Post-release `scripts/security_supply_chain_audit.py` `1.3.0` retains runtime-reachable packages for future releases without altering immutable `v8.0.1` assets.
- Annotated Git tags `v8.0.0` and `v8.0.1` are unsigned (no local GPG/SSH key configured); `5/5` `v8.0.1` release artifacts carry verified keyless Sigstore OIDC bundles. Future `v8.1.0+` releases support `--require-signed-tag` enforcement via `scripts/release/verify_release_tag_signature.py`.
- `medical_validity_status: NOT_ESTABLISHED`.
