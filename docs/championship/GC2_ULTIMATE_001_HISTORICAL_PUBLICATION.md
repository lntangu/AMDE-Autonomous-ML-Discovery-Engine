# AMDE Global Championship II — GC2-ULTIMATE-001 Historical Publication

**Publication date:** 2026-12-21  
**Campaign:** `AMDE-GC2-ULTIMATE-001`  
**Protocol:** `2.0.0`  
**Deployment:** `SELF_HOSTED_LOCAL`  
**Publication classification:** **Historical research record — NOT a qualified championship result**  
**Forensic qualification verdict:** **NO-GO**

> [!WARNING]
> This page publishes the historical standings for transparency. It does **not** certify that GC2-001 was a fair or fully qualified championship, does not declare a champion, and must not be cited as proof that AMDE or any competitor won a valid championship. The original campaign's forensic audit remains **NO-GO**.

## What is being published

This publication makes the recorded Stage B reference standings and a clearly separated diagnostic re-score available for research and scrutiny. The diagnostic uses the same frozen prediction artifacts; it did not retrain entrants, change hyperparameters, or launch new runs.

- **Historical reference standings:** the Stage B `predictive_quality` view, ordered by the historical dataset-level mean-rank field.
- **Diagnostic sensitivity standings:** label-normalized re-scoring of the same frozen R2 prediction blobs. This is a forensic sensitivity analysis, **not** a replacement official result.
- **Full forensic report and reproducibility materials:** linked below at the exact audit commit.

## Historical Stage B reference standings and diagnostic sensitivity

Stage B contained 30 datasets × 2 seeds = 60 scheduled cells per entrant. Lower mean rank is better. The reference rank below is the historical `predictive_quality` view; it is **not** a validated overall championship rank.

| Historical reference rank | Entrant | Historical mean rank | Historical mean skill | Stage B completion | Diagnostic rank | Diagnostic mean rank | Diagnostic mean skill | Diagnostic completion |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `lightautoml` | 3.3000 | 0.5328 | 98.3% | 2 | 3.6333 | 0.5328 | 98.3% |
| 2 | `autogluon_tabular` | 3.5000 | 0.5168 | 100.0% | 3 | 3.9000 | 0.5168 | 100.0% |
| 3 | `amde_v7_1_automl` | 4.3833 | 0.4692 | 100.0% | 4 | 5.0167 | 0.4692 | 100.0% |
| 4 | `flaml_automl` | 4.4000 | 0.5001 | 100.0% | 5 | 5.1333 | 0.5001 | 100.0% |
| 5 | `mljar_supervised` | 4.4833 | 0.4507 | 78.3% | 1 | 3.5000 | 0.4936 | 98.3% |
| 6 | `bluecast_automl` | 6.0333 | 0.4931 | 55.0% | 8 | 6.6167 | 0.4931 | 55.0% |
| 7 | `fedot_automl` | 6.3500 | 0.5021 | 81.7% | 9 | 7.1833 | 0.5021 | 81.7% |
| 8 | `h2o_automl_oss` | 6.7000 | 0.3905 | 60.0% | 6 | 5.2333 | 0.5115 | 100.0% |
| 9 | `pycaret_core` | 6.9167 | 0.3530 | 50.0% | 7 | 6.2000 | 0.4888 | 75.0% |
| 10 | `tpot2_automl` | 8.9333 | 0.3525 | 10.0% | 10 | 8.5833 | 0.4947 | 40.0% |

The complete side-by-side numeric export, including confidence intervals and beyond-IID values, is available in [GC2-001 Stage B standings CSV](GC2_ULTIMATE_001_STAGE_B_STANDINGS.csv).

### Important: the historical Observatory board and final-bundle board were different

The forensic report found that the Observatory's `predictive_quality` reference view placed AMDE at **#3** and FLAML at **#4** by mean rank, while the original `GC2_FINAL_LEADERBOARD.csv` used the `overall_complete_automl` view and placed FLAML at **#3** and AMDE at **#4**. It also records FEDOT at #5, MLJAR at #6, and BlueCast at #7 in that final-bundle view.

These are different board definitions, not interchangeable rankings. The five named positions above are reproduced from the forensic report; this page does not guess or fabricate the unenumerated positions in that separate board. The original final-bundle file hashes are preserved in the campaign summary.

## Why GC2-001 is not a qualified championship

The forensic audit identified material defects that prevent interpreting the standings as a valid championship result:

1. **Referee label-domain defect:** 116 of 1,240 Stage A/B predictions (9.4%) were rejected as invalid artifacts because of label-type representation mismatches. Diagnostic re-scoring recovered 111 of those 116 from frozen prediction blobs; five PyCaret cases lacked probabilities.
2. **Stage C/D invalidation:** all 110 Stage C/D scheduled tasks were rejected under the original Referee stage check. Stage C perturbations were not applied in the campaign, so those runs do not measure robustness.
3. **Entrant asymmetry:** container packages, algorithm presets, validation-data access, and resource settings were not equivalent across entrants.
4. **Fixed-order execution:** all 135 cohorts ran in legacy registry order; AMDE occupied position 10/10 in every cohort.
5. **Generalization and composite defects:** `split_kind` was recorded as IID for all runs, and the generalization/composite components could not be validly established.
6. **Provisional and leakage-state reporting:** the audit found that some leakage and finalization state did not propagate correctly into the public run/leaderboard view.

The diagnostic table must not be interpreted as a corrected championship ranking. It only demonstrates the sensitivity of standings to a specific label-normalization issue while leaving other fairness and execution defects unresolved.

## What was verified

The audit verified the integrity of the preserved evidence records:

- D1 event hash chain: 4,055 / 4,055 events verified.
- R2 prediction blobs: 1,351 / 1,351 verified.
- Referee evidence bundles: 949 / 949 verified.
- Staged OpenML datasets: 62 / 62 verified.
- Clean-room audit replay: matching expected outputs (`match=True`).

These checks establish internal evidence integrity and reproducibility of the audit calculations. They do not establish fair execution, external third-party replication, or championship validity. `OFFICIAL_SANDBOXED` was a project-defined label for the self-hosted environment, not an independent certification.

## Historical campaign scope

- 1,350 scheduled tasks: 640 Stage A + 600 Stage B + 80 Stage C + 30 Stage D.
- 1,351 recorded run attempts, including one authorized contingency retry.
- 949 completed tasks and 401 failed tasks.
- One local WSL2 host and one gVisor `runsc` worker; the campaign was not run on the remote Cloudflare production worker.
- No new runs were launched for this publication.

## Source materials and reproducibility

The audit materials are pinned to commit [`f2bec6812d977fc0863c0f96fb1de1e27e3f5c58`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/commit/f2bec6812d977fc0863c0f96fb1de1e27e3f5c58), which is the audit/remediation branch commit. Publishing links to these materials does not mean the remediation PR is merged or all remediation code is accepted.

- [Full forensic audit report](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/f2bec6812d977fc0863c0f96fb1de1e27e3f5c58/reports/gc2_forensic_audit_20261221/AMDE_GC2_FORENSIC_AUDIT_REPORT.md)
- [Sanitized run-level data](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/f2bec6812d977fc0863c0f96fb1de1e27e3f5c58/reports/gc2_forensic_audit_20261221/data/runs_sanitized.csv)
- [Diagnostic label-normalized re-score records](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/f2bec6812d977fc0863c0f96fb1de1e27e3f5c58/reports/gc2_forensic_audit_20261221/data/diagnostic_label_normalized_rescore.csv)
- [Campaign summary and original final-bundle hashes](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/f2bec6812d977fc0863c0f96fb1de1e27e3f5c58/reports/gc2_forensic_audit_20261221/data/campaign_summary.json)
- [Clean-room reproduction script](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/f2bec6812d977fc0863c0f96fb1de1e27e3f5c58/reports/gc2_forensic_audit_20261221/reproduce_gc2_audit.py)
- [Audit package SHA-256 manifest](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/f2bec6812d977fc0863c0f96fb1de1e27e3f5c58/reports/gc2_forensic_audit_20261221/SHA256SUMS_AUDIT_PACKAGE.txt)
- [Protocol 2.1.0 replacement-campaign design](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/f2bec6812d977fc0863c0f96fb1de1e27e3f5c58/reports/gc2_forensic_audit_20261221/AMDE_GC2_NEXT_CAMPAIGN_PROTOCOL_2_1_0.md)

**Raw-bundle availability note:** the original campaign summary records SHA-256 digests for `GC2_FINAL_LEADERBOARD.csv`, `.html`, and `.json`; the original generated files themselves are not present in the public Git tree at the audit commit. The CSV published alongside this notice is an explicitly labeled standings extract transcribed from the forensic report, not a byte-for-byte copy of those original bundle files.

## Final statement

GC2-001 is published as a transparent historical benchmark record with a **NO-GO** qualification result. The standings are provided for inspection, not as a validated championship ranking. The project may revisit a new qualification campaign under Protocol 2.1.0, but no such replacement campaign is launched or claimed by this publication.
