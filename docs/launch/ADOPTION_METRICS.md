# AMDE V6 — Privacy-Preserving Adoption & Funnel Measurement Plan

**Telemetry Commitment:** Zero mandatory usage telemetry, zero analytics cookies on `web/`, and zero background tracking inside the Python SDK. All metrics below come strictly from platform-provided aggregates or explicit voluntary user actions.

---

## 1. Adoption Funnel Architecture

```
1. Discovery (GitHub / HN / Reddit / YouTube / Search)
      │
      ▼
2. Repository / Portal Visit (GitHub Traffic Insights · Cloudflare basic edge counts)
      │
      ▼
3. Website Interactive Explorer (`#sample-explorer` · Quickstart Copy / Docs)
      │
      ▼
4. Clean Package Installation (`pip install amde-automl` -> PyPI BigQuery / pypistats)
      │
      ▼
5. First Successful Local Run (`examples/quickstart.py` · `AMDEClassifier.fit`)
      │
      ▼
6. Repeat Usage (Issues, real dataset bug reports, CLI/SDK usage feedback)
      │
      ▼
7. Independent Verification & Contribution (`amde-arena verify` external runs, PRs, adapters)
```

> **CRITICAL DISTINCTION:** Package downloads from `pypistats` / BigQuery reflect CI mirrors, bots, and automated rebuilds as well as humans. **Never treat PyPI download counts as active users.** Measure active engagement via GitHub Discussions/Issues, external reproduction submissions, and pull requests.

---

## 2. Concrete Measurement Sources (Zero Privacy Intrusion)

| Funnel Stage | Signal Source | What It Shows (And What It Does NOT Show) |
|---|---|---|
| Discovery & Repo Visits | GitHub Repository Insights (`Traffic`: Views, Unique Visitors, Clones, Referring Sites) | Anonymous aggregate traffic over rolling 14-day windows. Cannot track post-clone local code runs. |
| Package Installs | `pypistats.org` / Google Cloud `bigquery-public-data.pypi` | OS / Python version / installer breakdowns (`pip` vs CI mirrors). **Includes CI bots**; filter by installer where available. |
| Website & Docs | Cloudflare Pages Built-in Analytics (edge requests only, zero JS cookie beacon) | Request counts per route; respects strict `Referrer-Policy: no-referrer` and zero tracking scripts. |
| Independent Verification | GitHub Pull Requests / Issues attaching `amde-arena verify` or external runner JSON logs | Genuine external practitioner validation (`INDEPENDENT_RUNNER_REPRODUCED`). |

---

## 3. Milestones & Strategic Targets (NOT Current Achievements)

> All numbers below are **forward-looking adoption targets** starting from zero post-V6 launch. None are claimed as achieved today.

### Initial Community Qualification Targets (Post-Launch 30–60 Days)
- **Target 1:** First **100** external developers testing `amde-automl` locally (`examples/quickstart.py` / real datasets).
- **Target 2:** **25** meaningful developer feedback reports or technical discussions on GitHub Issues.
- **Target 3:** **10** independent third-party reproduction attempts (`scripts/verify_manifest.py` / `amde-arena verify` / third-party runner verification of Arena V2.1 candidates).
- **Target 4:** Documented clean-install success/failure taxonomy across Python 3.10–3.14 on Windows, Linux, and macOS.
- **Target 5:** Top **5** real-world adoption blockers ranked cleanly for `v6.1.0` prioritization.

### Longer-Term Growth Ambition (Multi-Quarter Horizon, Conditional on Solving Tabular Regression & Top Blockers)
- **Stage 1 Path (`~1,000` Monthly Active Users):** Deliver `AMDERegressor`, reduce friction on pandas categorical/mixed-type enterprise CSVs, maintain green 3.10–3.14 wheels, and establish recurring community Arena submissions.
- **Stage 2 Path (`~10,000` Monthly Active Users):** Expand Beyond-IID & tabular foundation model comparisons (`TabPFN`/`TabM`), publish independent third-party verified Arena runs, and integrate smoothly with scikit-learn / MLflow / Optuna ecosystems.
