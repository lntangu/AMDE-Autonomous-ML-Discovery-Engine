# Independent Review Report — AMDE Global Championship II

---

## Independent Review — Pass 1 (Commit `bc92e2559a745861379890b5d0f033b499f5f39a`)

**Reviewer:** Independent Read-Only Subagent (`f3e314ba-73ff-4b92-a3d5-0cb80aa3f268`, Gemini Pro)  
**Target Audited:** Worktree on `research/amde-global-championship-ii`, commit `bc92e2559a745861379890b5d0f033b499f5f39a` (parent baseline `v7.1.0` commit `6289f3021ad5c7666b2d2522c030b33641661139`)  
**Mode:** Strictly read-only inspection (`git status --short` clean before and after audit)

### Pass-1 Independent Verdict: `FAIL`

#### Rationale (Verbatim)
While the overall architecture, V1/V2/V2.1/V7.1 non-overwrite preservation, SAP power analysis, schema hygiene, read-only CSP API, and existing automated test gates (`13/13` GC2 tests including live Playwright Chromium; `38/38` V2.1 Arena/web tests; `9/9` official historical bundles; `verify_v7_1_public_surface.py`; `verify_web_pwa.py`) pass, independent code inspection and adversarial probing uncovered **6 High-severity defects** (zero Critical) that violate pre-registered protocol, security/isolation, budget arithmetic, and telemetry contracts—including a live host-path leak in the committed `web/observatory/data/demo_snapshot.json`, Stage A exploratory runs able to declare `VERIFIED_WINNER`, silent exclusion of `CANCELLED` terminal runs, SQL metadata column tampering bypassing `verify_event_chain()`, off-by-one `K=10` budget allocation, and misreported AMDE V7.1 `eval_trials`. Under Acceptance Gate G7 (`docs/championship/global-v2/18_ACCEPTANCE_GATES.md:11`, requiring zero unresolved Critical/High findings) and standard audit rules, the commit cannot pass until these High findings are resolved. Live `1,367`-run containerized execution remains unexecuted (`NOT_YET_RUN`) pending Phase 7–8 Linux fleet provisioning, which documentation accurately discloses.

#### Pass-1 Findings Summary
- **Critical:** None.
- **High (6):**
  1. Exploratory Stage A pooled into confirmatory inference & allowed to declare `VERIFIED_WINNER` (`statistics.py:389-545`, `store.py:600-644`).
  2. `CANCELLED` terminal runs silently dropped from statistics & completion rates (`store.py:600-606`).
  3. Local host filesystem path leaked in committed `web/observatory/data/demo_snapshot.json:5514` & scrubber ordering bug (`store.py:401-405`, `955-958`).
  4. SQLite metadata column tampering bypassed `verify_event_chain()` & broke demo isolation (`store.py:366-389`, `553-573`).
  5. `compute_fair_budget_allocation(10)` off-by-one (`31/30` instead of `32/30`), seed-overlap tautology, and retry primary-key/lock gaps (`budget.py:43-46,124,252-265`).
  6. `AMDEv71AutoMLAdapter` misreported `eval_trials=1` (non-existent `n_evaluations_` vs `budget_ledger_["evaluations_completed"]`) and ignored `budget_protocol` / `max_workers` (`registry.py:131,137,187`).
- **Medium (6):**
  7. Failure floor `0.0` tied valid lowest-scoring entrant with 100%-failed entrant (`statistics.py:214-309`).
  8. `15_RESOURCE_AND_COST_MODEL.md` dataset tier counts (`12/11/9` vs actual `11/12/9` Stage A; `9/11/10` vs actual `7/12/11` Stage B) and compute hours (`67.05h` vs `69.68h`).
  9. Statistical verdict & composite edge cases (`overall_complete_automl` copying `pq_map` into missing `generalization`/`robustness`, single-opponent check, single-class `y_true`).
  10. Concurrent `append_event` SQLite race (`BEGIN IMMEDIATE`), unvalidated `event_type`, and missing disk `result_hash` vs DB check.
  11. Registry references to planned Phase 7 `amde.arena.gc2.adapters.*` not yet implemented and legacy V2.1 `H2O`/`TPOT` adapter naming/RAM caps.
  12. Observatory `#motion-toggle-btn` initial state inverted under `prefers-reduced-motion: reduce`.
- **Low (6):**
  13. `Last-Event-ID` Unicode `.isdigit()` edge case (`api.py:211`).
  14. `cli.py` `serve-observatory` missing `--official-only`.
  15. Path scrubber regex missing `D:\`, `/tmp/`, `/opt/`, `/srv/`; SQLite connection closing.
  16. Observatory SSE live run/KPI updates, idle `requestAnimationFrame`, initial `tabindex="-1"`, and empty `#activity-readout`.
  17. `AdaptiveBenchmarkController.tier_budgets_s` mutable after freeze.
  18. Unit/integration test coverage gaps for the above scenarios.

---

## Independent Review — Pass 2 (Commit `3391d154eadae5987fa4987dfb5cc08d61bc2c1c`)

**Auditor:** Fresh-context, strictly read-only Pass-2 subagent (`60ae0401-ca96-4c9f-bf34-e6b6d7241d1e`, Gemini Pro)  
**Target Audited:** Worktree on `research/amde-global-championship-ii`, commit `3391d154eadae5987fa4987dfb5cc08d61bc2c1c` (baseline `v7.1.0` commit `6289f3021ad5c7666b2d2522c030b33641661139`; Pass-1 commit `bc92e2559a745861379890b5d0f033b499f5f39a`)  
**Working Tree Integrity:** `git status --short` clean before and after audit; `git diff --name-only 6289f3021ad5c7666b2d2522c030b33641661139..3391d154eadae5987fa4987dfb5cc08d61bc2c1c` confirms zero edits to any V1/V2/V2.1/V7.1 files.

### Pass-2 Independent Verdict: `CONDITIONAL PASS` (Phase 0–6 Foundation Qualified; Phase 7–8 `NOT_YET_RUN`)

#### Rationale (Verbatim Summary)
1. **All 6 Pass-1 High findings (#1–#6)**, all core implementation fixes for **6 Medium findings (#7–#12)**, and all **6 Low findings (#13–#18)** have been genuinely resolved and verified via source inspection, regression tests, and adversarial probing.
2. **Zero Critical and zero High defects remain**, satisfying Acceptance Gate `G7` (`docs/championship/global-v2/18_ACCEPTANCE_GATES.md:11`) for the Phase 0–6 GC2 architecture and Observatory vertical slice.
3. **Why `CONDITIONAL PASS` rather than unconditional `PASS`:**
   - **2 Medium residual items** remained in documentation consistency (`08_STATISTICAL_ANALYSIS_PLAN.md` `0.0` vs `-0.05`; `17_IMPLEMENTATION_ROADMAP.md` & Master Report `~18.2h` vs `~18.8h`) and narrow `statistics.py` fallback paths (Stage C-only fallback and missing entrant-dataset `[0.0]` default) plus **4 Low** polish items (`store.py` `"event_hash"` parity & `--official-only` verify guard & Windows forward-slash regex, UI `CANCELLED`/`INITIALIZING` filter & `pointerup` RAF & SSE KPI refresh).
   - **Phase 7–8 live campaign execution remains `NOT_YET_RUN`** (6 planned `amde.arena.gc2.adapters.*` wrappers, `H2OAutoMLAdapter`/`TPOTAutoMLAdapter` GC2 ID & RAM alignment, `staging.py` native categorical dtype preservation, 10 `amde-gc2-*` Linux containers, 62 staged datasets, and the 1,367-run official campaign).

*(Post-Pass-2 Note: All 2 residual Medium items and 4 Low polish items identified above were subsequently resolved and verified in the final commit on `research/amde-global-championship-ii`.)*

---

## Independent Review — Pass 3 (Commit `6af7aa9837bc815f29073549b30b50cbfe024f4d`)

**Auditor:** Fresh-context, strictly read-only Pass-3 subagent (`a1493f70-1c84-4c8c-b561-7ad8ef891404`, Gemini Pro)  
**Target Audited:** Worktree on `research/amde-global-championship-ii`, commit `6af7aa9837bc815f29073549b30b50cbfe024f4d`  
**Working Tree Integrity:** `git status --short` clean before and after audit. Verified `9/9` official historical bundles intact (`passed=True`), `1,311/1,311` `SHA256SUMS.txt`, `34/34` GC2/manifest unit tests OK, `3/3` Playwright/API integration tests passed.

### Pass-3 Independent Verdict: `FAIL`

#### Pass-3 Findings Summary (`0` Critical, `2` High, `3` Medium, `4` Low)
- **High (2):**
  1. `src/amde/arena/gc2/runner.py:370,394` referenced non-existent `FailureClass.FRAMEWORK_ERROR` and `FailureClass.MISSING_PROBABILITY_OUTPUT` (`AttributeError`), and `registry.py`/`statistics.py` omitted `failure_class` metadata on failure paths.
  2. `src/amde/arena/gc2/runner.py:353-366` lacked hardened `docker run` container dispatch in `OFFICIAL_SANDBOXED` mode.
- **Medium (3):**
  1. `statistics.py:899-903`: `seeds_by_ds[ds]` pooled seeds across entrants instead of per `(entrant_id, dataset_id)`.
  2. Stale roadmap/architecture doc claims (`00`, `10`, `17`, `18`).
  3. `observatory.js:281,350-353`: rendered `undefined` for `d.source_suite` and synthetic `0.5` fallback in 3D universe table.
- **Low (4):**
  1. Multiclass string `log_loss` when a rare class is absent from `y_test` (`statistics.py:240-245`).
  2. Dead `to_numpy(dtype=np.int64)` line in `datasets.py:216` crashing `temporal_generalization` on non-integer index.
  3. Missing CSV formula-prefix neutralization (`api.py:127-159`) and empty official DB banner defaulting to `DEMO_NON_OFFICIAL` (`store.py:501-513`).
  4. Upstream OpenML natural duplicate disclosure (`07_BENCHMARK_PROTOCOL_1367.md`) and `h2o_automl_oss` `win32` qualification note (`06_COMPETITOR_ELIGIBILITY.md`).

*(All Pass-3 findings resolved in `ecba09fc8186ed8dc23c0414da49c9c4ed1e72d8` + Python 3.10 `pyarrow` `ModuleNotFoundError` CI fix in `d068389286e2e773f2b2427074e78663123a9fbc`.)*

---

## Independent Review — Pass 4 (Commit `d068389286e2e773f2b2427074e78663123a9fbc`)

**Auditor:** Fresh-context, strictly read-only Pass-4 subagent (`2b8eefbb-60bf-4de2-884b-673a84e97060`, Gemini Pro)  
**Target Audited:** Worktree on `research/amde-global-championship-ii`, commit `d068389286e2e773f2b2427074e78663123a9fbc`  
**Verification:** Confirmed all **12 Pass-3 items `RESOLVED`**; `1,312/1,312` `SHA256SUMS.txt` verified, `31/31` GC2 unit, `3/3` Playwright/API, `18+18` V2.1/V7.1 unit, PWA & surface checks passed, zero edits to historical bundles.

### Pass-4 Independent Verdict: `FAIL`

#### Pass-4 Findings Summary (`0` Critical, `6` High, `2` Medium, `4` Low/Informational)
- **High (6):**
  1. `runner.py:439-446`: `OFFICIAL_SANDBOXED` `docker run` omitted `--entrypoint python`.
  2. `runner.py:392-397`: host `TemporaryDirectory()` `0700`/`0755` permissions blocked `--user 10001:10001` `/output` writes on Linux.
  3. `runner.py:308-310` & `scripts/gc2_container_worker.py:22-46`: CSV roundtrip without `dtype=str` corrupted 229 digit-string categoricals to `NaN`.
  4. `adapters.py:62-68`: `_to_numeric_matrix()` lacked `.fillna("__NA__")`, crashing on `oml_adult_shift`, `oml_ames_housing_grp`, and `oml_moneyball`.
  5. `store.py:14`: eager `import yaml` triggered on worker import (`10/11` Dockerfiles omit `PyYAML`).
  6. `statistics.py:926-934,965-975`: single 1-seed timeout (`59/60`) collapsed entire Stage B verdict to `INCOMPLETE`.
- **Medium (2):**
  7. 1-based integer multiclass `log_loss` when highest class absent (`statistics.py:240-250`).
  8. `datasets.py:120` `csv_gz` missing `dtype=str`; `runner.py:423-424` `--cpus=1 --memory=4g` below Rulebook tiers.
- **Low/Informational (4):** Gate 10 `(?is)` regex crossing lines (`runner.py:185`), Observatory `NO_OFFICIAL_RUNS_RECORDED` badge + SSE KPIs + `viz2d` negative skill range, minor doc count sync, `shutil.rmtree` on write-once `evb_{run_id}`.

*(All 12 Pass-4 findings resolved in `7c98efef371495bd2223f3aebe46c746ea2de5d0`.)*

---

## Independent Review — Pass 5 (Commit `7c98efef371495bd2223f3aebe46c746ea2de5d0`)

**Auditor:** Fresh-context, strictly read-only Pass-5 subagent (`ed93c8d2-9851-4ec6-a1d1-ee3236bce101`, Gemini Pro)  
**Target Audited:** Worktree on `research/amde-global-championship-ii`, commit `7c98efef371495bd2223f3aebe46c746ea2de5d0`  
**Verification:** Empirically confirmed all **12/12 Pass-4 items `RESOLVED`**, including `62/62` real staged datasets (`231` digit-categorical cols, `21` NA cat/str cols, `0` roundtrip mismatches, `62/62` `_to_numeric_matrix` ok, `4/4` live AMDE staged runs ok), `34/34` GC2 unit, `3/3` Playwright/API, `1,312/1,312` `SHA256SUMS.txt` ok.

### Pass-5 Independent Verdict: `FAIL` (`G10`) + `BLOCKED` (`G6` -> `G11`/`G12`)

#### Pass-5 Findings Summary (`0` Critical, `1` High, `1` Medium, `3` Low, `1` Informational)
- **High (1):** `runner.py:267` constructed `<tag>@sha256:<local_.Id>`, which triggers remote pull failure on unpushed local images lacking registry `RepoDigests`.
- **Medium (1):** `tests/unit/test_gc2_adapters.py:162-185` duplicate/shadowed `test_to_numeric_matrix_handles_nan_in_categorical_and_string_columns` splice silently dropped part of `test_amde_v71_live_binary_and_regression`.
- **Low (3):** Residual wording in `web/observatory/index.html:141` & docs; `datasets.py:89,125` `csv_gz` fallback missing `na_rep="__GC2_NA__"`/`keep_default_na=False`; `statistics.py:274,363` non-finite multiclass `roc_auc` returning `NaN` instead of `None` + `observatory.js:237` `-1` sort collision.
- **Informational (1):** `build_and_qualify.py` smoke flags `--cpus=2 --memory=4g` vs `runner.py` `--cpus=4 --memory=8g` and untested POSIX `os.chmod` branch on Windows host.

*(All 5 actionable Pass-5 findings resolved in `32a8928b0028e446df492f89c8d7c97f3eb25276`.)*

---

## Independent Review — Pass 6 (Commit `32a8928b0028e446df492f89c8d7c97f3eb25276`)

**Auditor:** Fresh-context, strictly read-only Pass-6 subagent (`beef4df0-5b9f-4744-9597-4f3db3c33ec0`, Gemini Pro)  
**Target Audited:** Worktree on `research/amde-global-championship-ii`, exact commit SHA `32a8928b0028e446df492f89c8d7c97f3eb25276` (baseline `v7.1.0^{commit}` / `origin/release-amde-automl`: `6289f3021ad5c7666b2d2522c030b33641661139`)  
**Working Tree Integrity:** `git status --short` clean before and after audit; zero modifications to V1/V2/V2.1 historical bundles (`results/arena/official/*`), V7.1 core PWA (`web/index.html`, `web/app.js`), or `release-amde-automl`.

### Pass-6 Independent Verdicts (Verbatim)
- **Code & Foundation Qualification (Gate `G10`): `PASS`**
  - All `5/5` Pass-5 findings (`HIGH-1`, `MEDIUM-2`, `LOW-3`, `LOW-4`, `LOW-5`) are **`RESOLVED`** and verified.
  - **`0` Critical** and **`0` High** findings remain across code, tests, architecture, security, and statistics.
  - Executed verification on `32a8928b0028e446df492f89c8d7c97f3eb25276`: `34/34` GC2 unit tests (`37.963s`), `3/3` Observatory Playwright/API integration tests (`22.57s`), `6/6` manifest completeness tests (`3.907s`), `1,312/1,312` `SHA256SUMS.txt` verified, `verify_v7_1_public_surface.py` PASS (`31` surfaces), `verify_web_pwa.py` PASS (`19` routes HTTP 200), `cli validate-protocol` / `validate-registry` / `validate-budget` exit `0`.
- **Live Container Build & Official Campaign Execution (`G6` -> `G11` / `G12`): `BLOCKED` / `NOT_RUN` (External Host Blocker, Not Code Defect)**
  - Host Linux Docker Engine unavailable (`docker/gc2/image_manifest.json` -> `BLOCKED_DOCKER_DAEMON_UNAVAILABLE`); `evaluate_campaign_preflight(..., mode="OFFICIAL_SANDBOXED")` fails closed cleanly.

#### Pass-6 Remaining Observations (`0` Critical, `0` High, `1` Medium non-blocking, `2` Low, `3` Informational)
- **Medium (1, non-blocking for `G10`; `0/62` impact on staged OpenML datasets & `0` impact on container worker staging):** `datasets.py:56-66,141-147` integer-backed `pd.Categorical` containing `NaN` loses non-null values on `load_dataframe_preserving_dtypes` (all 62 OpenML staged datasets use string nominal categories and `runner.py`/`gc2_container_worker.py` use `category_value_type`, both confirmed clean).
- **Low (2):** `datasets.py:155-159` nullable `Int64` degrades to `float64` in `csv_gz` fallback; direct calls to `evaluate_gc2_predictions` with `NaN` in `y_pred` raise `ValueError` (safely caught by `GC2CampaignRunner.execute_attempt` -> `FAILED`/`INVALID_ARTIFACT`).
- **Informational (3):** `17_IMPLEMENTATION_ROADMAP.md` `Pass-1..Pass-4` label; local `refs/heads/release-amde-automl` vs `origin/release-amde-automl`; `api.py` CSV export omitting dedicated `composite_score` column on `overall_complete_automl`.

---

## Independent Review — Pass 9 (Commit `1204dcf66daab636fa911c08e87c8fc5976f5f53`, Self-Hosted Local Gate 10)

### Pass-9 Verdict: PASS

- **Reviewer:** Fresh Pass-9 Independent Read-Only Subagent Auditor (`13f685d4-9a5e-4b27-a21b-1bd32f3cec51`)
- **Commit Audited:** `1204dcf66daab636fa911c08e87c8fc5976f5f53` (delta from Pass-8 `6942ea0fbd78ba15aff4c159fc514159b81aeaa8`)
- **Execution Profile:** `SELF_HOSTED_LOCAL` (`docs/championship/global-v2/GC2_SELF_HOSTED_EXECUTION_PROFILE_V1.md`)
- **Findings:** `0` Critical, `0` High, `0` Medium; `2` Low non-blocking test/assumption observations
- **Summary:**
  - Verified `_current_head_sha` and `_translate_windows_drive_for_wsl` in `src/amde/arena/gc2/runner.py` cleanly resolve Windows worktree `gitdir` pointers and `packed-refs` inside detached WSL2 daemon sessions without `git.exe` interop, while failing closed on non-40-hex outputs.
  - Verified `verify_manifest.py` (`1397/1397`), `test_gc2_runner_and_preflight.py` + `test_manifest_completeness.py` (`21 passed, 1 skipped` for unavailable-daemon path), `test_gc2_local_supervisor.py` (`5 passed`), and zero non-GC2 changes to V7.1.1 core (`origin/release-amde-automl` `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`).

---

## Independent Review — Pass 10 (Commit `3b1a1647ccce4c8c96f8fb621ad5b53a99c0e18f`, Self-Hosted Local Gate 10)

### Pass-10 Verdict: PASS

- **Reviewer:** Fresh Pass-10 Independent Read-Only Subagent Auditor (`ae401381-3b02-4062-b7ac-6066ab07fe31`)
- **Commit Audited:** `3b1a1647ccce4c8c96f8fb621ad5b53a99c0e18f` (delta from Pass-9 `1204dcf66daab636fa911c08e87c8fc5976f5f53`)
- **Execution Profile:** `SELF_HOSTED_LOCAL` (`docs/championship/global-v2/GC2_SELF_HOSTED_EXECUTION_PROFILE_V1.md`)
- **Findings:** `0` Critical, `0` High, `0` Medium; `3` Low non-blocking observations
- **Summary:**
  - Verified `classify_record_outcome()` in `src/amde/arena/gc2/statistics.py` handles Control Plane `state="COMPLETED"` records while preserving fail-closed scoring and `INCOMPLETE_COMPONENTS` non-renormalization.
  - Verified `/api/v2/overview` queue reporting from `cluster_tasks`, `PROVISIONAL_EXPLORATORY_REFEREE_VERIFIED` status guard in `/api/v2/control/local/leaderboards/publish`, `publish_provisional_leaderboard` in `scripts/gc2_local_supervisor.py` & `scripts/gc2_final_report.py`, and CSP-clean Observatory UI updates.
  - Executed checks: `node --test infra/cloudflare-gc2/tests/security.test.mjs` (`13 passed`), `pytest` (`23 passed`), `verify_manifest.py` (`1397/1397`), and `0` non-GC2 core V7.1.1 diff.

---

## Independent External Review — Post-`3e327554` Remediation Gate (`G13`)

**Status:** **`NOT_VERIFIED`** *(This section is a template for a genuine independent external reviewer evaluating the post-remediation integrated candidate SHA. Internal agent checks do NOT satisfy `G13`.)*

### Review Packet Index (`docs/championship/global-v2/`)
1. [GC2_REMEDIATION_LEDGER.md](GC2_REMEDIATION_LEDGER.md) — Deduplicated ACC2 (`RT-01`–`RT-14`), Codex (`F-01`–`F-13`), and Antigravity (`GC2-F01`–`GC2-F16`) finding ledger
2. [GC2_ARCHITECTURE.md](GC2_ARCHITECTURE.md) — Worker -> Artifact -> Trusted Referee -> D1 architecture & invariants
3. [GC2_SECURITY_EVIDENCE.md](GC2_SECURITY_EVIDENCE.md) — Python security verification & open CF/GHA boundaries
4. [GC2_STATISTICAL_VALIDATION.md](GC2_STATISTICAL_VALIDATION.md) — Option A 62-task finite suite & 30-dataset Stage B denominator proofs
5. [GC2_EXECUTION_EVIDENCE.md](GC2_EXECUTION_EVIDENCE.md) — Non-official end-to-end staged OpenML execution evidence
6. [GC2_REPRODUCTION_GUIDE.md](GC2_REPRODUCTION_GUIDE.md) — Independent reproduction commands
7. [GC2_RELEASE_MANIFEST.json](GC2_RELEASE_MANIFEST.json) — Artifact digests, readiness matrix, and exact-SHA command outcomes
8. [EXTERNAL_REVIEW_PACKET.md](EXTERNAL_REVIEW_PACKET.md) — Formal external reviewer sign-off checklist

### External Reviewer Sign-Off
- **Reviewer / Affiliation:** `________________________________________`
- **Integrated Candidate SHA Audited:** `_______________________________`
- **Baseline `v7.1.1` Untouched (`7b033ec7`) Verified:** `[ ] YES` `[ ] NO`
- **Verdict:** `[ ] APPROVED`  `[ ] CHANGES REQUESTED`  `[ ] REJECTED`
- **Blocking Conditions / Notes:** `___________________________________`
- **Date / Signature:** `_______________________________________________`
