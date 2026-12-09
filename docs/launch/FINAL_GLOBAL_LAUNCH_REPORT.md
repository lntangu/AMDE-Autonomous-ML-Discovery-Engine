# AMDE V6 — Final Global Launch & Release Report

**Report Date:** 2026-12-09  
**Release Tag & Commit:** `v6.0.0` at `1d983e171d9c0ae370c55b45e099750871221e23` on `release-amde-automl`  
**Status Label Taxonomy Used Strictly:** `IMPLEMENTED`, `VERIFIED`, `RELEASED`, `DEPLOYED`, `PREPARED`, `BLOCKED`, `NOT COMPLETED`

---

## 1. Initial State (`VERIFIED`)

- **Repository Branches at Intake:** `release-amde-automl` (`9a147e7f`, v5 stable default), `research/amde-v6-public-beta` (`8a3ea401`, PR #17 open), `research/amde-championship-arena` (`cc28b5b9`, PR #19 open), `research/amde-v6-foundation` (`af7a66e4`, PR #18 open).
- **PyPI Baseline:** Live PyPI hosted `amde-automl==5.0.1` (`5.0.0`, `5.0.1`); `6.0.0b1` existed only in source / TestPyPI tag.
- **Preserved Working-Tree Fixes:** `tests/unit/test_v5_1_1_ci_repair.py` (well-conditioned `l2` + `standard` candidates zero-ConvergenceWarning fix) and updated `SHA256SUMS.txt`.
- **Immutable Evidence Preserved:** V1 (`48036091355`), V2 (`48052375157`), and V2.1 (`48059725331`) Championship Arena bundles under `results/arena/official/`, Campaign 2 artifacts under `research/v6/artifacts/`, and hardware matrix benchmarks remained untouched.

---

## 2. Main Blockers Discovered (`VERIFIED`)

1. **P0 — PyPI Release Workflow Missing `[arena]` Extra & Native Binary Tag Risk (`.github/workflows/publish-pypi.yml`):** Installed `.[dev,tabular,benchmark]` without `arena` (`PyYAML`, required by `test_arena_core.py`), and lacked `AMDE_DISABLE_NATIVE_BUILD=1`, which caused `setup.py` to emit `py3-none-linux_x86_64.whl` (rejected by PyPI) instead of `py3-none-any.whl`. **Resolved & Verified.**
2. **P1 — Cold `HardwareProfile.detect()` & Root Import Latency (`src/amde/hardware/profile.py`, `src/amde/__init__.py`):** Finding `nvidia-smi` triggered an unconditional cold `import torch` (`4.15s` Windows, `2.83s` Linux `+cpu`), and `import amde` eagerly loaded `sklearn`/`engine` (`3.2–4.1s`). **Resolved & Verified.**
3. **P1 — Developer Onboarding & Packaging Guardrails:** Missing unified 10s quickstart, missing `CONTRIBUTING.md` / `docs/ARCHITECTURE.md` / `docs/FAQ.md` / `docs/GETTING_STARTED.md` / `docs/GETTING_STARTED_VI.md`, stale `4.0.2` docs (`INSTALLATION.md`, `CHANGELOG.md`), and missing `MANIFEST.in` to keep rendered `.mp4` videos out of PyPI `sdist`. **Resolved & Verified.**
4. **External (Account-Level, Non-Blocking):** Two orphaned Cloudflare account-level `Workers Builds` checks (`amde-v6-web-preview`, `amde-autonomous-ml-discovery-engine`) continue failing externally because those Worker scripts do not exist in Cloudflare (`mergeStateStatus="UNSTABLE"`, non-required). Left untouched cleanly.

---

## 3. Product Improvements (`IMPLEMENTED` & `VERIFIED`)

- **PEP 562 Lazy Root Exports (`src/amde/__init__.py`):** All 52 `__all__` exports load on demand via `__getattr__`/`__dir__`. Cold `import amde` dropped **`3.7118s -> 0.0838s`** on Linux (`44.3x`) and **`3.7838s -> 0.1223s`** on Windows (`30.9x`).
- **Cached Fast-Path `HardwareProfile.detect()` (`src/amde/hardware/profile.py`):** Queries `nvidia-smi` + `importlib.metadata.version("torch")` + process-wide `_CACHED_PROFILE` without cold-importing `torch` on `+cpu` or standard `+cu` runs. Cold `detect()` dropped **`2.8345s -> 0.1406s`** on Linux (`20.2x`) and **`4.1475s -> 0.1522s`** on Windows (`27.3x`, accurately reporting `Quadro P2000`, `6.1`, `has_tensor_cores=False`). `AMDEClassifier(time_budget=5).fit()` improved `4.201s -> 3.432s` (Linux) and `5.748s -> 4.551s` (`acc=0.9704`, Windows). See [`docs/launch/PERFORMANCE_PROFILE.md`](PERFORMANCE_PROFILE.md).
- **CLI & Packaging (`src/amde/arena/cli.py`, `src/amde/v6/cli.py`, `src/amde/cli.py`, `MANIFEST.in`):** Added `--version` to `amde-arena`, quickstart epilogs across CLIs, `MANIFEST.in` keeping `sdist` (`427 KiB`) free of `.mp4` media, and `examples/quickstart.py` verified on Linux (`8.54s`, `0.9720` acc, `0.9954` AUC) and Windows (`8.37s`, `0.9650` acc, `0.9954` AUC).
- **Documentation Suite:** Rewrote `README.md` for 30-second comprehension and authored `docs/GETTING_STARTED.md`, `docs/GETTING_STARTED_VI.md`, `docs/USER_GUIDE.md`, `docs/ARCHITECTURE.md`, `docs/FAQ.md`, `CONTRIBUTING.md`, updated `docs/INSTALLATION.md`, `docs/AMDE_V6_RELEASE_NOTES.md`, `CHANGELOG.md`, `COMPETITIVE_POSITIONING.md`, and `BENCHMARK_TRANSPARENCY.md`.

---

## 4. Files Changed (`IMPLEMENTED`)

Campaign commits from `cc28b5b` (PR #19 update `4dac9c0` + `22def8c` PR #17 v6.0.0 transition -> merged into `release-amde-automl` at `1d983e17`):
- **Source & Packaging:** `pyproject.toml`, `MANIFEST.in`, `src/amde/__init__.py`, `src/amde/hardware/profile.py`, `src/amde/cli.py`, `src/amde/v6/__init__.py`, `src/amde/v6/cli.py`, `src/amde/arena/cli.py`, `src/amde/arena/registry.py`, `.github/workflows/publish-pypi.yml`, `.github/workflows/ci.yml`.
- **Tests & Scripts:** `tests/unit/test_startup_and_hardware_profile.py`, `tests/unit/test_v5_1_1_ci_repair.py`, `tests/unit/test_amde4_hardening_regressions.py`, `tests/unit/test_v6_foundation.py`, `examples/quickstart.py`, `scripts/generate_manifest.py`, `scripts/v6/export_web_data.py`, `scripts/v6/verify_web_pwa.py`, `scripts/launch/render_demo_video.py`.
- **Web PWA:** `web/index.html`, `web/404.html`, `web/app.js`, `web/styles.css`, `web/sw.js`, `web/manifest.webmanifest`, `web/robots.txt`, `web/sitemap.xml`, `web/README.md`, `web/assets/architecture.svg`, `web/assets/og-card.png`, `web/data/demo_runs.json`, `web/data/research_results.json`.
- **Docs, Media & Launch Kit:** `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SHA256SUMS.txt`, `submissions/examples/*`, `docs/{INSTALLATION,GETTING_STARTED,GETTING_STARTED_VI,USER_GUIDE,ARCHITECTURE,FAQ,AMDE_V6_RELEASE_NOTES}.md`, `docs/launch/*.md`, `docs/launch/screenshots/*.png`, `docs/launch/video/*`.

---

## 5. Test Results (`VERIFIED`)

- **Manifest Integrity (`scripts/verify_manifest.py`):** `1131/1131` SHA-256 entries `PASS`.
- **Local Linux Full Qualification (`497` unit + `15/15` integration):** `run_unit_tests.py` `Ran 497 tests in 389.696s — OK (skipped=3)`; `run_full_test_suite.py` passed (`compileall`, `sha256_manifest`, `unit`, `15/15 integration`).
- **Local Windows Targeted Verification:** `Ran 54 tests in 83.268s — OK` (`test_v5_1_1_ci_repair`, `test_amde4_hardening_regressions`, `test_v6_foundation`, `test_startup_and_hardware_profile`, `test_manifest_completeness`).
- **PR #19 CI (`4dac9c0`):** **24/24** repo GitHub Actions + Cloudflare Pages checks `SUCCESS` (only external orphaned `Workers Builds` failed).
- **PR #17 CI (`22def8c`):** **22/22** repo GitHub Actions + Cloudflare Pages checks `SUCCESS` (Ubuntu 3.10–3.12, Windows 3.10–3.12, Notebook Smoke, Clean Wheel Build & Install Smoke, Arena checks, PWA check, Cloudflare Pages).
- **`v6.0.0` Tag CI (`48259413499` at `1d983e17`):** **8/8** checks `SUCCESS` (Ubuntu 3.10–3.12, Windows 3.10–3.12, Notebook Smoke, Clean Wheel Build & Install Smoke).
- **Push CI (`48259340675` at `1d983e17`):** 7/8 passed; `test (ubuntu-22.04, 3.11)` (job `148148932362`) failed solely on pre-existing parallel-load timing assertion `tests/unit/test_v5_1_1_recovery.py:105` (`test_large_split_scaling_no_quadratic_hang`, `3.876s` vs `< 3.0s` while 15/15 integration tests passed and tag run `48259413499` passed the exact same commit).
- **Web PWA & 3-Engine Playwright:** `verify_web_pwa.py` `17 routes HTTP 200` (`9030.3 KiB`); Chromium, Firefox, WebKit Desktop (`1440x900`) & Mobile (`390x844`) `0` console/page/network errors, `overflow=False`.

---

## 6. Website Status (`DEPLOYED` & `VERIFIED`)

- Deployed automatically to production from `release-amde-automl` commit `1d983e17` via Cloudflare Pages Free (deployment `5a784ae6-5fa0-47f6-8614-3d9c0e6c3645`, zero Workers).
- Live HTTPS `curl -sL` verified `HTTP 200` across all `13` production paths including `/`, `/index.html`, `/assets/architecture.svg`, `/assets/og-card.png`, `/data/demo_runs.json`, `/data/arena_leaderboard.json`, `/data/research_results.json`, `/sitemap.xml`, `/robots.txt`, `/sw.js`, `/manifest.webmanifest`, with strict CSP headers (`script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'`).
- Live Chromium Desktop (`1440x900`) & Mobile (`390x844`) Playwright passed (`0` console/page/request errors, `overflow=False`, rendered title `AMDE v6.0.0 — Reproducible AutoML & Method Discovery`, interactive Demo `0.9650 / 0.9958`, `exp1=8`, `iid=10`).

---

## 7. Demo Status (`IMPLEMENTED` & `VERIFIED`)

- **Local 10-Second Live Script:** `examples/quickstart.py` verified on Linux (`8.54s`) and Windows (`8.37s`).
- **Browser Interactive Explorer (`#sample-explorer`):** Upgraded with accessible Tab switcher between **Tabular AutoML Quickstart (`breast_cancer`, `web/data/demo_runs.json`)** and **Symbolic Discovery Traces (`SE-QDM / AlgIR`)**, explicitly labeled precomputed real AMDE output with zero server-side Python execution.

---

## 8. Video Status (`IMPLEMENTED` & `VERIFIED` locally; YouTube upload `PREPARED`)

- Rendered from real Playwright 1080p portal captures, real `examples/quickstart.py` stdout (`real_run_capture.txt`), and real Matplotlib telemetry charts via `scripts/launch/render_demo_video.py` + `imageio_ffmpeg`:
  - `docs/launch/video/amde_v6_demo_1080p.mp4`: `1920x1080`, `30.0 fps`, `5548` frames, `184.93s` (`3:05`), `3.57 MB` (H.264 + stereo silent AAC).
  - `docs/launch/video/amde_v6_short_45s.mp4`: `1920x1080`, `30.0 fps`, `1350` frames, `45.0s`, `0.63 MB`.
  - `docs/launch/video/thumbnail_1080p.png`: `1920x1080`.
  - Production docs: `SCRIPT.md`, `STORYBOARD.md`, `VOICEOVER_SCRIPT.md`, `CAPTIONS.srt`, `YOUTUBE_METADATA.md`.

---

## 9. Release Status (`RELEASED`)

- PR #19 merged (`research/amde-championship-arena` -> `research/amde-v6-public-beta` `1a4a560`).
- PR #17 merged (`research/amde-v6-public-beta` -> `release-amde-automl` `1d983e17`).
- Annotated tag `v6.0.0` pushed at `1d983e171d9c0ae370c55b45e099750871221e23`.
- PyPI `amde-automl==6.0.0` published (`48259413516`) and GitHub Release `v6.0.0` published with matching SHA-256 assets.

---

## 10. PyPI Verification (`RELEASED` & `VERIFIED`)

- **Workflow Run:** `48259413516` (`Test and Build Distribution` `3m11s` + `Publish package to PyPI (Trusted Publishing OIDC)` `24s` + digital attestations).
- **Live PyPI API (`https://pypi.org/pypi/amde-automl/json`):** `info.version = "6.0.0"`:
  - `amde_automl-6.0.0-py3-none-any.whl` (`507,880` bytes, `sha256: d9cda46378cce772f7375e4d5d04eb05219117b0d57706b9ea719713ab2ed944`)
  - `amde_automl-6.0.0.tar.gz` (`436,717` bytes, `sha256: 62b84efa1f07580e1a27db5bf03d2273e97d82651a189d95a67c5b0774daec40`)
- **Clean-Env Install Proof from Live PyPI (`https://pypi.org/simple/`):** Verified on Windows clean venv (`LIVE_PYPI_INSTALL_OK: 6.0.0`, `amde-v6 info --json` returned `version: "6.0.0"`).

---

## 11. GitHub Release URL (`RELEASED`)

- `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v6.0.0` (assets: `amde_automl-6.0.0-py3-none-any.whl`, `amde_automl-6.0.0.tar.gz`, `SHA256SUMS.txt`).

---

## 12. Deployment URL (`DEPLOYED`)

- **Live Cloudflare Pages Production URL:** `https://amde-autonomous-ml-discovery-engine.pages.dev/` (Deployment ID `5a784ae6-5fa0-47f6-8614-3d9c0e6c3645`). GitHub repo homepage updated to point to this URL.

---

## 13. Launch Materials (`PREPARED` — Awaiting Owner Review)

All created under `docs/launch/` (zero external social posts published automatically):
- `AMDE_V6_LAUNCH_PLAN.md`, `ANNOUNCEMENT.md`, `TECHNICAL_ARTICLE.md`, `SHOW_HN_NOTES.md`, `REDDIT_DRAFTS.md`, `HUGGING_FACE_LAUNCH.md`, `SOCIAL_POSTS.md`, `PRESS_KIT.md`, `POST_LAUNCH_PLAN.md`, `ADOPTION_METRICS.md`, `INITIAL_FORENSIC_AUDIT.md`, `COMPETITIVE_POSITIONING.md`, `PERFORMANCE_PROFILE.md`, `BENCHMARK_TRANSPARENCY.md`, plus `screenshots/` and `video/`.

---

## 14. Remaining Human Actions (`NOT COMPLETED` Externally / Owner-Gated)

1. **Review & Approve Social/Community Launch:** Review drafts in `docs/launch/`, write authentic personal submission text for **Show HN** (`SHOW_HN_NOTES.md`), post to `r/Python` and `r/MachineLearning` (`[D] Self-Promotion Thread` only, obeying 90/10 rule), and publish approved X/LinkedIn/Hugging Face/VN posts.
2. **Upload Video to YouTube:** Upload `docs/launch/video/amde_v6_demo_1080p.mp4` (+ `thumbnail_1080p.png`, `CAPTIONS.srt`, optionally recording human voice-over from `VOICEOVER_SCRIPT.md`) using `YOUTUBE_METADATA.md`.
3. **Optional Cloudflare Cleanup:** Remove the two non-existent account-level Worker Git integrations (`amde-v6-web-preview`, `amde-autonomous-ml-discovery-engine`) inside Cloudflare Dashboard so PR checks no longer display `Workers Builds` failures.
4. **Independent Third-Party Replication:** Solicit external researcher runs (`amde-arena verify` / third-party runner verification of Arena V2.1 `CANDIDATE_NOVEL` candidates).

---

## 15. Known Limitations (Honest Scope)

- `AMDEClassifier` currently supports **classification only** (no regression support yet; `25%` unsupported rate on the 2 regression tasks in Arena V2).
- AutoML V2 (`official_automl_qual_v2`): `autogluon_tabular` (`1.5714` rank) and `flaml_automl` (`2.1429`) ranked ahead of `amde_v5_classifier` (`2.2857`, `INCONCLUSIVE`, `p=0.1406`). Beyond-IID remains `INCOMPLETE` (`n=1` temporal dataset).
- Discovery/Novelty V2/V2.1: `random_search_discovery` placed #1 (`INCONCLUSIVE`), `baseline_adamw` (`0.7187`) & `baseline_adam` (`0.7177`) led all discovered AlgIR candidates on `fresh_referee_ood_v2`, and `0/105` candidates have external `independent_runner_verified`.
- External LLM/foundation systems (`AlphaEvolve`, `FunSearch`, `OpenEvolve`, `ShinkaEvolve`, `CodeEvolve`, `TabPFN`, `H2O`, `TPOT`, `auto-sklearn`) were not evaluated head-to-head.
- `SealedHoldoutTest` is an in-process workflow check (not an OS sandbox) and local SQLite `EventLedger` files are tamper-evident rather than hardware-immutable.

---

## 16. Next Three Priorities (`v6.1.0`)

1. **Implement `AMDERegressor` for Tabular Regression:** Close the `25%` Arena regression gap and unlock regression support in AutoML workflows.
2. **Expand Beyond-IID Arena Datasets (`n >= 6`):** Grow Beyond-IID evaluation past the `n=1` `INCOMPLETE` threshold with grouped and temporal OpenML/public splits.
3. **Recruit Independent Third-Party Arena & OOD Verifications:** Establish external runner reproductions (`INDEPENDENT_RUNNER_REPRODUCED`) and add validation conditioning regularization against `OOD1_highdim_quad` divergence in `amde.v6`.
