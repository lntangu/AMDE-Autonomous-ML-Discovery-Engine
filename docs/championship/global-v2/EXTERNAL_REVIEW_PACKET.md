# AMDE Global Championship II (Protocol 2.0.0) — External Independent Review Packet (`G13`)

**Purpose:** Self-contained verification packet for a genuine, independent external reviewer evaluating Gate `G13`.
**Status of Gate G13:** **`NOT_VERIFIED`** — Internal agent and self-audits do **not** satisfy `G13`. This gate remains explicitly `NOT_VERIFIED` until an independent human/external reviewer inspects the frozen candidate SHA and signs off below.

*(Note: Gate `G10` Public Real-Time Observatory and Gate `G13` Independent Review are strictly separated.)*

---

## 1. Immutable Boundaries & Protocol Scope

| Artifact | Value / Status |
|---|---|
| Repository | `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine` |
| Pull Request / Branch | PR `#27` (`research/amde-global-championship-ii` -> `release-amde-automl`) |
| Protocol Version | `2.0.0` (`AMDE-GC2-ULTIMATE-001`) |
| Immutable AMDE Baseline | Tag `v7.1.1` · Commit `7b033ec7e48f44dcb48f5de8e227ae3a91621c46` · PyPI `amde-automl==7.1.1`, `amde-v7-native==7.1.1` |
| Hard Execution Cap | `1,367` total runs (`640` Stage A + `600` Stage B + `80` Stage C + `30` Stage D + `17` contingency reserve) |

---

## 2. Review Scope Checklist for External Sign-Off

### A. Statistical Validity (`08_STATISTICAL_ANALYSIS_PLAN.md`, `src/amde/arena/gc2/statistics.py`)
1. **Option A Estimand:** Champion defined strictly over the predeclared, frozen 62-task OpenML suite (`32` Stage A screening + `30` disjoint Stage B confirmatory tasks). No population-wide generalization or 1% family-wise selection-error guarantee is claimed.
2. **Independent Inference Unit:** Dataset (`N_B = 30`), with seeds (`[303, 404]`) averaged per dataset prior to paired testing (`scripts/gc2_power_simulation.py`).
3. **Cohort-Independent Fixed-Baseline Skill:** Binary ROC-AUC (`2*(AUC-0.5)`), binary PR-AUC vs prevalence, multiclass neg-log-loss vs prior dummy, regression RMSE vs train-mean dummy (`[-1, 1]`). Zero cohort min-max normalization.
4. **Two-Part Failure Accounting & Verdicts:** Valid-run means paired against ordinal bottom-rank assignment on entrant failures (`MODEL_FAILURE`, `TIMEOUT`, etc.), separating infrastructure interruptions (`infra_invalid_runs`). Explicit `estimand_divergence_warning` when primary Stage B predictive quality leader differs from descriptive 5-component `overall_complete_automl` index (`0.45 / 0.20 / 0.15 / 0.10 / 0.10`).

### B. Security, Sandbox Isolation & Provider Boundaries (`docker/gc2/build_and_qualify.py`, `src/amde/arena/gc2/cluster.py`)
1. **Fail-Closed Sandbox Policy:** `OFFICIAL_SANDBOXED` execution requires `QUALIFIED_GVISOR_SANDBOXED` (`runsc --platform=systrap`), non-root `10001:10001`, `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=256`, `--memory-swap==--memory`, `noexec` `/tmp`, zero secret env vars, and zero test labels mounted (`y_test` excluded from container `/input`).
2. **Untrusted Provider Exclusion:** Kaggle batch (`NON_DOCKER_BATCH`) and unverified workers are strictly `NON_OFFICIAL_ONLY` and rejected (`401`/`403`) if attempting to lease `OFFICIAL_SANDBOXED` tasks. Google Colab is restricted to interactive notebook validation (`DENIED` for distributed automation).

### C. Operational Integrity, Fairness & Public Observatory
1. **Equal-Rules Resource Parity:** Identical CPU threads (`OMP/OPENBLAS/MKL/NUMEXPR=4`), container memory limits, deterministic fairness-invariant sharding, and SHA-256 verifiable evidence bundles.
2. **Strict Official/Demo Separation:** Public API (`/api/v2/*`) and Observatory default to `OFFICIAL_SANDBOXED` (`NO_OFFICIAL_RUNS_RECORDED` prior to opening). `DEMO_NON_OFFICIAL` records require `?officiality=demo` and display an unmistakable banner.
3. **Tamper-Evident Chain:** Append-only hash-chained event ledger verified at `/api/v2/health` and `/api/v2/evidence`.

---

## 3. Sign-Off Record

- **Reviewer Name / Affiliation:** _______________________________
- **Exact Audited Commit SHA:** ________________________________
- **Decision:** `[ ] APPROVED`  `[ ] CHANGES REQUESTED`  `[ ] REJECTED`
- **Blocking Conditions / Notes:** _____________________________
- **Date / Signature:** _______________________________________
