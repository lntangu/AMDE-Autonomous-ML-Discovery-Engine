# AMDE V6 — Initial Forensic Inventory & Audit

**Audit Date:** 2026-12-09  
**Repository:** `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine`  
**Checked-out Branch:** `research/amde-championship-arena` (`cc28b5b9e13dec616b18f6f0160d15fe683d661d`)  

---

## 1. Repository & GitHub State

### Branch Topology (Live Verified)
| Branch | HEAD SHA | Role |
|---|---|---|
| `release-amde-automl` | `9a147e7f792370d25e988fdafcb7f48920fccb1e` | Default / Stable Production Branch (`v5.x`) |
| `research/amde-v6-public-beta` | `8a3ea401662864a84167a6d9ead4de7dc6cc123e` | V6 Public Beta Branch |
| `research/amde-championship-arena` | `cc28b5b9e13dec616b18f6f0160d15fe683d661d` | Active Championship Arena & Remediation Branch |
| `research/amde-v6-foundation` | `af7a66e431fa8b791f678e38c7fede367fff731f` | Earlier V6 Foundation Branch (PR #18) |

### Open Pull Requests
- **PR #19** (`research/amde-championship-arena` -> `research/amde-v6-public-beta`): `OPEN`, `MERGEABLE`, `mergeStateStatus="UNSTABLE"`, `reviewDecision=""`. All **24** repository CI & Cloudflare Pages checks are `SUCCESS`; only **2** external orphaned account-level `Workers Builds` checks fail (`Workers Builds: amde-autonomous-ml-discovery-engine`, `Workers Builds: amde-v6-web-preview`).
- **PR #17** (`research/amde-v6-public-beta` -> `release-amde-automl`): `OPEN`, `MERGEABLE`, `mergeStateStatus="UNSTABLE"`. All **21** repository CI & Cloudflare Pages checks are `SUCCESS`; same 2 orphaned `Workers Builds` checks fail.
- **PR #18** (`research/amde-v6-foundation` -> `release-amde-automl`): Legacy open PR (`UNKNOWN` mergeability).

### Tags, Releases, Governance & PyPI State
- **Git Tags:** `testpypi-v6.0.0b1`, `v5.1.0`, `v5.0.1`, `v5.0.0`, `v4.1.0`, `v4.0.2`, `v4.0.1`, `v2.0.3`.
- **Latest GitHub Release:** `v5.0.0` (`2026-11-08T08:56:23Z`).
- **Live Production PyPI (`https://pypi.org/pypi/amde-automl/json`):** `info.version = "5.0.1"`, `releases = ["5.0.0", "5.0.1"]`. V6 has NOT been published to production PyPI yet.
- **Package Declaration (`pyproject.toml`):** `name = "amde-automl"`, `version = "6.0.0b1"`, `Development Status :: 4 - Beta`, `requires-python = ">=3.10"`, scripts `amde`, `amde2`, `amde-v6`, `amde-arena`.
- **GitHub Environments:** `pypi` and `testpypi` exist (no protection rules blocking admins; `.github/workflows/publish-pypi.yml` uses Trusted Publishing OIDC `id-token: write` triggered on `v*` tags or `workflow_dispatch`).
- **GitHub Repository Ruleset `26504880` (`AMDE`, `enforcement=active`, target `branch`):** Enforces `deletion`, `non_fast_forward`, and `copilot_code_review` (`review_on_push=true`, `review_draft_pull_requests=true`). Zero classic branch protection (`404`) and zero required status checks blocking merges on PR #19/#17.

### Uncommitted Working-Tree State Preserved at Intake
- `M tests/unit/test_v5_1_1_ci_repair.py`: Filters `_build_controlled_candidates()` to well-conditioned `l2` + `standard` candidates and asserts zero `ConvergenceWarning`s in `test_deterministic_stacking_activation_success`.
- `M SHA256SUMS.txt`: Updated hash for `tests/unit/test_v5_1_1_ci_repair.py`; 1089/1089 manifest entries verified.

---

## 2. Deployment & Media Tooling Reality

- **Cloudflare Pages:** Repository is 100% static Cloudflare Pages Free (`web/`, 13 routes, strict CSP, zero `wrangler.*`, zero Workers). Existing Pages project deploys `research/amde-championship-arena` preview successfully (`HTTP/2 200`).
- **External Orphaned Workers Checks:** Account-level `Workers Builds` checks (`amde-v6-web-preview`, `amde-autonomous-ml-discovery-engine`) fail with `This Worker does not exist on your account.` Cannot be fixed from Git; non-blocking because they are not required status checks.
- **Local Test/Media Runtimes Verified:**
  - Linux WSL2 (`Python 3.14.4`, `torch 2.14.1+cpu`, `build 1.6.1`, `twine 7.0.0`, `PIL 13.0.0`, `matplotlib 3.11.2`).
  - Windows (`Python 3.14.x`, `torch 2.14.1+cu126` on NVIDIA Quadro P2000, `playwright`, `PIL 12.3.0`, `cv2 5.1.0`, `imageio_ffmpeg 0.8.1` bundling `ffmpeg-win-x86_64-v9.0.2.exe`).

---

## 3. Baseline Performance Measurements (Before Optimization)

Measured directly before modifying source code:
- **Cold `HardwareProfile.detect()`:**
  - Windows (`torch 2.14.1+cu126`): **`4.1475s`** first call (`detect2=0.0003s`) because `nvidia-smi` presence triggers eager `import torch`.
  - Linux WSL2 (`torch 2.14.1+cpu`): **`2.8345s`** first call (`detect2=0.0006s`) because `HardwareProfile.detect()` unconditionally imports `2.14.1+cpu` PyTorch even to discover CUDA is unavailable!
- **Cold `import amde`:** `3.23s`–`3.71s` on Linux; `3.78s`–`4.12s` on Windows (eagerly imports `amde.engine` -> `sklearn` + submodules).
- **Cold CLI Startup:**
  - `amde-v6 --version`: `4.9407s` Linux / `4.5410s` Windows.
  - `amde-v6 info --json`: `4.8879s` Linux / `4.5095s` Windows.
  - `amde-arena --help`: `5.6122s` Linux / `4.6263s` Windows.
- **`AMDEClassifier(time_budget=5, random_state=42).fit(...)` on `breast_cancer[:400]`:**
  - Windows: `import=3.7838s`, `fit=5.7479s` (`hyperparameter_search=4.9966s`, `acc=0.9645`).
  - Linux: `import=3.7118s`, `fit=4.2010s` (`hyperparameter_search=3.8798s`, `acc=0.9645`).

---

## 4. Prioritized Blockers & Existing Preserved Assets

### Confirmed Blockers (P0–P2)
1. **P0 — PyPI Release Workflow Dependency Bug (`.github/workflows/publish-pypi.yml:38`):** Installs `.[dev,tabular,benchmark]` without `arena` (`PyYAML`), which will fail `tests.unit.test_arena_core` when `v6.0.0` tag triggers `publish-pypi.yml`.
2. **P1 — Cold Hardware Detection & Eager Package Import (`src/amde/hardware/profile.py`, `src/amde/__init__.py`):** `4.15s` cold `import torch` during `AMDE4Engine.__init__()` steals time inside short CPU `time_budget` fits, and `4.5–5.6s` cold CLI startup hurts first-run developer experience.
3. **P1 — Developer Onboarding & Stale Docs:** No unified 5-minute `examples/quickstart.py` covering `AMDEClassifier` + `amde.v6` + `EventLedger`; `docs/INSTALLATION.md` and `CHANGELOG.md` are stuck at `4.0.2`; missing `CONTRIBUTING.md`, `docs/GETTING_STARTED.md`, `docs/USER_GUIDE.md`, `docs/ARCHITECTURE.md`, `docs/FAQ.md`, and Vietnamese onboarding guide.
4. **P1 — No Root `MANIFEST.in` Packaging Guard:** Large launch media (`.mp4`) under `docs/launch/video/` would bloat sdist/wheel if not excluded from Python distributions.
5. **P2 — Website Navigation, Interactive Multi-Track Demo, Diagram & SEO (`web/`):** Needs clear product nav (`Overview`, `Demo`, `How It Works`, `Arena`, `Benchmarks`, `Documentation`, `Get Started`), interactive saved-run Explorer (tabular + symbolic), SVG architecture diagram, newcomer Arena guide, OpenGraph PNG + tags, and `sitemap.xml` while preserving strict CSP (`style-src 'self'`, zero inline JS).

### Preserved Working Subsystems (Do Not Rebuild)
- V5 Tabular Super Learner (`AMDEClassifier`, `AMDE4Engine`, `DynamicStackingEnsemble`, `EventLedger`, `SealedHoldoutTest`, `ParetoArchive`).
- V6 Symbolic Method Discovery (`amde.v6`: `SE_QDM_Engine`, `AlgIR`, `EGraph`, `BehavioralProbe`, `BehavioralMAPElites`, `MotifLibrary`, `ControlledMetaDiscovery`).
- Championship Arena V1 (`48036091355`), V2 (`48052375157`), and V2.1 Novelty Erratum (`48059725331`) immutable bundles under `results/arena/official/` and reports under `reports/arena/`.
- Existing Cloudflare Pages deployment and strict CSP/PWA infrastructure (`web/`).
