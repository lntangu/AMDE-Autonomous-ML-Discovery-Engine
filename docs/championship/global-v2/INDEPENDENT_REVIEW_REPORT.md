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
