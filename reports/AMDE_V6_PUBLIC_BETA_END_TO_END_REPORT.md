# AMDE v6.0.0b1 Public Beta — End-to-End Execution & Qualification Report

**Campaign ID:** `AMDE-V6-END-TO-END-PUBLIC-LAUNCH`  
**Repository:** `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine`  
**Status Classifications:**
- **`V6_RESEARCH_COMPLETE`** — Preregistered 5-seed Campaign 2 completed cleanly (`40/40` ablation runs, Sealed OOD across 8 families, PyTorch MLP cross-check, adversarial & differential checks, Controlled Meta-Discovery & rollback), all research & beta documentation written, full 440-unit + 14-integration + headless notebook + wheel/sdist + local PWA HTTP checks PASS locally.
- **`PARTIALLY_BLOCKED`** — External remote operations requiring interactive account credentials (`git push` to GitHub, PR #16 remote CI & merge, PR v6 CI & merge, TestPyPI/PyPI OIDC tag push, Cloudflare Pages live deployment) could not execute because non-interactive GitHub (`GCM_INTERACTIVE=never` exit 128, `gh` absent, `GITHUB_TOKEN` unset, `~/.ssh` absent), Cloudflare (`wrangler` / `CLOUDFLARE_API_TOKEN` absent), and TestPyPI (`testpypi` OIDC environment / token not verified from CLI) lack owner authentication in this environment.
- **Not yet achieved (pending owner remote push/CI/setup):** `V5_MERGED`, `V6_MERGED`, `TESTPYPI_VERIFIED`, `PYPI_BETA_PUBLISHED`, `WEB_DEPLOYED`, `PUBLIC_BETA_VERIFIED`.

---

## 1. Initial and Final Git Commit SHAs

- **Initial Baseline (`release-amde-automl`):** `bd92f4b27dc267e32e27004bf6691f267beddc8a` (`fix(wrapper): support pickling AMDEClassifier cleanly by excluding live lock engine`)
- **Initial PR #16 Repair Branch (`origin/maintenance/amde-v5.1.1-ci-repair`):** `bbea26718e6bfa412639af6a94d48666bb670013`
- **Local `maintenance/amde-v5.1.1-ci-repair` Final Commit:** `faec7b05d3603e0943711052c905d24c0aef7ef7` (`fix(amde2): harden Windows Task Scheduler resume against startup timeout and duplicate guardians`)
- **Local `research/amde-v6-foundation` Final Commit:** `af7a66e431fa8b791f617838c7fede367fff731f` (`research(v6): add SE-QDM discovery foundation and Campaign 2 artifacts`)
- **Local `research/amde-v6-public-beta` Merge Commit (bringing in `faec7b05`):** `c7e2616e24fb66b35214dd78e645330f838f49f3`
- **Local `research/amde-v6-public-beta` Verified Code/Package/Web Commit:** `0bbd32f0ce960532ceafd50b53a79a247bd736c0` (`feat(v6): prepare AMDE 6.0.0b1 public beta, amde-v6 CLI, static PWA, and docs`), followed only by this final report & `SHA256SUMS.txt` commit on `research/amde-v6-public-beta`.

---

## 2. Branch and PR History

- `release-amde-automl` (remote & local): untouched at `bd92f4b` (PR #16 not merged locally because `faec7b05` awaits owner push + remote Windows CI verification).
- `maintenance/amde-v5.1.1-ci-repair`: PR #16 open (`bbea267` remote; `faec7b05` local ready to push).
- `research/amde-v6-foundation`: archived clean foundation commit (`af7a66e`).
- `research/amde-v6-public-beta`: release candidate branch (`6.0.0b1`) containing both v6 SE-QDM discovery, `amde-v6` CLI, static PWA `web/`, and the merged `v5.1.1` `amde2.py` scheduler fix (`faec7b05`).

---

## 3. v5.1.1 Recovery Details

- **Inspected Failure:** GitHub Actions PR run `47747221115` (`7/8` passed; `test (windows-2022, 3.12)` failed in `test_campaign_start_status_stop_resume_is_campaign_scoped` with `Start-ScheduledTask` exceeding 20s subprocess timeout).
- **Root Cause (`src/amde/runtime/amde2.py`):** `_start_registered_scheduled_task` launched cold `powershell.exe` + `Get-ScheduledTask`/`Start-ScheduledTask` (20s timeout) on every Windows resume even when no task existed, and checked bare `_pid_alive()` instead of campaign-scoped PID identity matching.
- **Remediation (`faec7b05`):**
  - Replaced heavy PowerShell call with split lightweight `schtasks.exe /Query` (`timeout=10s`, safe fallback on missing/timeout) + `schtasks.exe /Run` (`timeout=15s`).
  - Added `AMDE2_DISABLE_TASK_SCHEDULER` opt-out and `_is_windows()` injectable helper.
  - On `/Run` timeout: polls 5s for verified campaign-scoped `_guardian_is_running_for_campaign` (adopts if running; otherwise issues best-effort `schtasks.exe /End` and raises `RuntimeError` rather than spawning a duplicate guardian).
  - Hardened `launch_guardian` using both `guardian.json` and `guardian.lock` campaign-scoped matching.
  - Added 7 deterministic unit regression tests in [`tests/unit/test_amde2_scheduler_recovery.py`](../tests/unit/test_amde2_scheduler_recovery.py) (`7/7` PASS, integration lifecycle 1–2 PASS, `418/418` unit tests PASS on `maintenance/amde-v5.1.1-ci-repair`).
- **Merge Status:** Committed locally on `maintenance/amde-v5.1.1-ci-repair`; **not yet pushed or merged** pending owner GitHub push and remote 8/8 CI confirmation.

---

## 4. v6 Experiment Results (Campaign 2 Verified Summary)

- **Protocol:** Budget `120` evaluations/seed across preregistered seeds `[11, 23, 37, 53, 71]`; Campaign 2 wall time `931.5s`; `ledger_verified=True (VALID_6_EVENTS)`; 4/4 artifact SHA-256 checksums verified.
- **Experiment 1 (8 Methods &times; 5 Seeds = 40 Runs, 0 Failures):**
  - `AMDE_V6_Full`: Disc median `0.6434` (IQR `0.0479`), mean `0.6312 +/- 0.0453` (var `0.001643`), Val median `0.5459` (IQR `0.0708`), mean `0.5696 +/- 0.0546`, mean wall `63.63s/seed`.
  - `Random`: Disc median `0.5972`, mean `0.6012 +/- 0.0127`, Val mean `0.5269 +/- 0.0761` (`AMDE_V6_Full` vs `Random`: Disc W/L/T `4/1/0`, Val `3/2/0`).
  - `StandardGP`: Disc median `0.6336`, mean `0.6358 +/- 0.0329`, Val mean `0.6234 +/- 0.1076`.
  - `RegEvo_LionStyle`: Disc median `0.6249`, mean `0.6294 +/- 0.0091`, Val mean `0.5788 +/- 0.0415`.
  - Ablations: `SEQDM_NoEGraph` (Val `0.6009`), `SEQDM_NoQD` (Val `0.5557`), `SEQDM_NoMotifs` (Disc `0.6438`, Val `0.6095`), `SEQDM_NoPolish` (Disc `0.6320`, Val `0.5701`).
- **Experiment 3 (Controlled Meta-Discovery & Rollback):** `MetaGate: REJECTED_ROLLBACK` (`default_meta_val_score=0.646995` vs `candidate_meta_val_score=0.646995`); explicit rollback verification confirmed `rollback_triggered=true`; held-out confirmation `[V3, V4]` showed zero leakage (`Default=0.564845 +/- 0.073069` vs `Meta=0.564845 +/- 0.073069`, `delta=0.0`).

---

## 5. Full Baseline & Prior-Art Comparisons

- Direct matched-budget comparisons (`Random`, `StandardGP`, `RegEvo_LionStyle`) and 9 Sealed OOD optimizer baselines (`rmsprop`, `adam`, `adamw`, `lion`, `adagrad`, `sign_sgd`, `momentum`, `nesterov`, `sgd`) are documented in [`research/v6/EXPERIMENT_RESULTS.md`](../research/v6/EXPERIMENT_RESULTS.md).
- Literature positioning against AlphaEvolve (`arXiv:2506.13131`), AI Scientist (`arXiv:2408.06292`), OpenEvolve/CodeEvolve (`arXiv:2510.14150`), and ShinkaEvolve (`arXiv:2509.19349`) is documented in [`research/v6/AMDE_V6_RESEARCH_REPORT.md`](../research/v6/AMDE_V6_RESEARCH_REPORT.md). **No claim of outperforming Frontier LLM systems is made.**

---

## 6. OOD and Adversarial Results

- **Pre-OOD Selected Champion (`seed=37`, frozen `lr=0.1`):** Scored `0.44609` mean Sealed OOD across 8 families (diverged on `OOD1_highdim_quad`: `0.0`), trailing `rmsprop` (`0.8146`, Holm `p=0.0703`), `adam` (`0.7999`, `p=0.1406`), `adamw` (`0.7982`, `p=0.1406`), `lion` (`0.7612`, `p=0.0703`), `adagrad` (`0.7439`), and `sign_sgd` (`0.7409`), while ahead of `nesterov` (`0.4039`) and `sgd` (`0.3303`).
- **Per-Seed Diagnostic:** `seed=23` (`rank=1`, `val=0.669669`) reached **`0.838316`** Sealed OOD post-hoc, showing strong search capability when validation alignment holds, while highlighting validation-to-OOD selection variance.
- **Adversarial & Differential Suite:** `all_passed = True` (`differential_agreement` `max_abs_diff = 0.0`, `zero_grad_finite` `0.0035`, `extreme_gradient_stability = True`, `convex_quadratic_descent` `0.7556 -> 0.0427`, `linear_dimension_scaling = True`, subprocess `sandbox_execution = True` in `6.50s`).
- **PyTorch MLP 5-Seed Cross-Check:** Zero divergences (`0/5`) on `breast_cancer` (`96.49%` acc) and `wine` (`92.22%` acc) vs `torch_adam` (`97.37%`, `98.33%`).

---

## 7. Test Results by OS and Python Version

| Environment | Scope Run | Result |
| :--- | :--- | :--- |
| **Linux WSL2 (`Ubuntu` / Python `3.14.4`)** | `scripts/run_full_test_suite.py --integration-timeout 240 --total-timeout 1200` on `6.0.0b1` working tree (`0bbd32f`) | **PASS** — `compileall` PASS; `sha256_manifest` `840/840` PASS; `UNIT_GATE tests=440 failures=0 errors=0 skipped=2 elapsed=399.60s` (2 Windows Job Object skips); `INTEGRATION_GATE range=1-14 total=14 failed=0 elapsed=544.69s` |
| **Linux WSL2 (`Python 3.14.4`)** | `scripts/test_execute_notebook.py` (`notebooks/AMDE_Real_World_Demo.ipynb`) | **PASS** — `11/11` code cells executed cleanly (`AMDE Version: 6.0.0b1`; Super Learner Sealed Test `0.8675`) |
| **Linux WSL2 (`Python 3.14.4`)** | `python3 -m build`, `twine check --strict`, `--no-deps` install in `/tmp/amde-v6-clean-venv`, `amde-v6 info/demo` | **PASS** — wheel (127 files) & sdist (159 files) passed `twine check --strict`; clean import + CLI `demo --budget 8` passed (`0.88s`) |
| **Linux WSL2 (`Python 3.14.4`)** | `scripts/v6/verify_web_pwa.py` | **PASS** — 12/12 PWA routes HTTP 200 (`67.2 KiB` total bundle, valid PNGs/manifest/CSP, zero leaked paths/secrets) |
| **GitHub Actions Ubuntu & Windows (`3.10–3.12`)** | Pending remote push (`git push` blocked locally by missing non-interactive GitHub auth) | **NOT YET EXECUTED ON `faec7b05` / `0bbd32f`** |

---

## 8. GitHub Actions Run Links

- Prior PR #16 run before `faec7b05`: `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47747221115` (`7/8`, failed `windows-2022 / 3.12`).
- Prior push run on `bbea267`: `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47655532599` (`8/8` PASS).
- New CI runs for `faec7b05` (`maintenance/amde-v5.1.1-ci-repair`), `0bbd32f` (`research/amde-v6-public-beta`), `publish-testpypi.yml`, and `publish-pypi.yml`: **pending owner push**.

---

## 9. PyPI Beta URL

- Target project: `https://pypi.org/project/amde-automl/` (currently serves `5.0.0` and `5.0.1` per live `pypi.org/pypi/amde-automl/json` check).
- TestPyPI workflow ready: [`.github/workflows/publish-testpypi.yml`](../.github/workflows/publish-testpypi.yml) (`testpypi-v*` tag trigger, OIDC Trusted Publishing `environment: testpypi`).
- Live upload status: **PENDING** (awaiting owner push + tag `testpypi-v6.0.0b1` / `v6.0.0b1`).

---

## 10. Public Web URL

- Target hosting: **Cloudflare Pages Free** (`web/` static directory ready, verified via `verify_web_pwa.py`).
- Live public URL: **PENDING** (awaiting owner GitHub integration connection in Cloudflare Dashboard; `$0` free static tier configured with zero Workers compute).

---

## 11. Mobile / Browser Test Results

- Verified responsive CSS media queries (`@media (min-width: 720px)`), `&ge; 44px` touch targets, accessible skip-link & ARIA landmarks, PNG icon binary validity, PWA `manifest.webmanifest`, and offline `sw.js` syntax locally over ephemeral HTTP (`verify_web_pwa.py`).
- Physical Android / iPhone / macOS browser rendering remains **untested locally** and is classified under Stage A community smoke verification in [`docs/AMDE_V6_PUBLIC_BETA_GUIDE.md`](../docs/AMDE_V6_PUBLIC_BETA_GUIDE.md).

---

## 12. Hosting Provider & Free-Tier Constraints

- **Provider:** Cloudflare Pages Free (`https://developers.cloudflare.com/pages/platform/limits/`).
- **Quotas Verified:** Unlimited static bandwidth and requests; 500 builds/month; 1 concurrent build; 20-minute build limit; 20,000 files max; 25 MiB/file max (`web/` is 12 assets, `67.2 KiB`). Zero dynamic Workers / KV / D1 spend.

---

## 13. Security Review

- Zero arbitrary Python execution or `eval`/`exec` in `AlgIR` or `web/`.
- Subprocess resource-bounded sandbox (`amde.v6.sandbox`) for candidate verification.
- Strict CSP (`script-src 'self'; object-src 'none'; frame-ancestors 'none'; form-action 'none'`), `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, zero cookies/telemetry/personal forms.
- Zero credentials, tokens, or local paths in git-tracked files, wheels, or `web/` bundle.

---

## 14. Costs Incurred

- **$0.00** (zero paid cloud resources, zero LLM API calls, zero payment methods attached).

---

## 15. Remaining Limitations

See [`docs/AMDE_V6_KNOWN_LIMITATIONS.md`](../docs/AMDE_V6_KNOWN_LIMITATIONS.md): selected champion (`seed=37`) lagged Adam/RMSProp/Lion on `OOD1_highdim_quad`; validation-to-OOD transfer varies across seeds; macOS/Android/iOS physical device validation pending Stage A rollout; external publishing blocked on interactive credentials.

---

## 16. Phase 9 Verification Checklist & Remaining Owner Actions

- [x] Current experimental campaigns reconciled (`40/40` ablation, Exp 2, Exp 3).
- [x] Five seeds accounted for (`[11, 23, 37, 53, 71]`).
- [x] No preregistration violation.
- [x] `v5.1.1` PR #16 root cause fixed locally (`faec7b05`) and tested (`418/418` unit + integration 1–2).
- [ ] `v5.1.1` PR #16 pushed, CI 8/8 re-verified, and merged cleanly on GitHub (blocked on interactive `git push` auth).
- [x] v6 implementation reviewed and tested.
- [x] Full local tests pass (`440/440` unit, 2 Windows skips; `14/14` integration; notebook 11/11).
- [ ] Full GitHub Actions checks pass on `research/amde-v6-public-beta` (pending push).
- [x] No unresolved critical security defects; zero secrets in repo or distribution.
- [x] Python wheel and sdist built and verified (`twine check --strict`, clean venv install, `amde-v6` CLI).
- [ ] TestPyPI verified (pending `testpypi-v6.0.0b1` tag push & `testpypi` GitHub environment/Trusted Publisher).
- [ ] Public PyPI beta `6.0.0b1` published (pending TestPyPI gate + `v6.0.0b1` tag push).
- [ ] Free web deployment live URL reachable (pending Cloudflare Pages Free Git integration).
- [ ] Live HTTPS & physical mobile/desktop verification against deployed URL (pending deployment).
- [x] Local HTTP + PWA manifest/SW/CSP/touch-target checks pass (`67.2 KiB`).
- [x] No anonymous arbitrary code execution.
- [x] README updated; release & beta reports complete.
- [x] Rollback procedure documented.

### Exact Remaining Owner Commands (Run Once Authenticated with GitHub)

```bash
# 1. Authenticate Git Credential Manager / GitHub CLI, then push branches:
git push origin maintenance/amde-v5.1.1-ci-repair
git push -u origin research/amde-v6-foundation
git push -u origin research/amde-v6-public-beta

# 2. Wait for GitHub Actions 8/8 PASS on PR #16, then merge PR #16 into release-amde-automl via GitHub UI.
# 3. Open PR research/amde-v6-public-beta -> release-amde-automl, wait for 8/8 CI PASS, then merge cleanly.

# 4. Configure TestPyPI Trusted Publisher (environment: testpypi on test.pypi.org), then trigger:
git tag testpypi-v6.0.0b1 && git push origin testpypi-v6.0.0b1

# 5. Once TestPyPI workflow + clean install PASS, trigger real PyPI beta prerelease:
git tag v6.0.0b1 && git push origin v6.0.0b1

# 6. Connect repo in Cloudflare Dashboard -> Pages (Free $0 plan), build dir: `web`, empty build command.
```
