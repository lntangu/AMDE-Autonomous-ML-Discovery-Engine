# One-Day dataset forensic audit

**Scope:** the frozen 62-task One-Day dataset frame, 32 Stage A and 30 Stage B.
**Evidence:** `../global-v2/dataset_staging_manifest.json`, `../global-v2/DATASET_DUPLICATE_FORENSIC_AUDIT.md`, the campaign YAML, the staged bytes, and the generated preflight report.
**Decision:** the staged bytes and split metadata pass the recorded checks. This does not make Stage B secret or establish a population-sampling model.

## Checks and results

| Check | Result | Interpretation |
|---|---:|---|
| Dataset rows in both manifests | 62/62 aligned | 32 Stage A and 30 Stage B |
| Physical data/schema SHA-256 checks | 62/62 passed | Verified against staged byte content in the local preflight |
| Stage A/Stage B overlap | 0 across dataset id, external id, OpenML id, and family key | The prescribed split is disjoint by these identifiers |
| Exact feature duplicates | 33/62 tasks contain repeats | Repeated rows were retained; split policies group exact feature signatures where applicable |
| Exact train/test feature overlap after split remediation | 0/62 | Reported by the existing duplicate forensic audit |
| Exact train/validation feature overlap | 1/62 | `oml_bitcoin_heist_temporal`, 3 feature rows; this remains a documented residual |
| Maximum dataset missingness in manifest | 20.872% | Missingness can be informative and can bias complete-case score comparisons |
| Constant-feature datasets | 4 | Present as a data-quality property; no blanket column deletion was applied |

The frame contains 20 IID classification tasks, 20 IID regression tasks, 8 temporal tasks, 7 grouped tasks, and 7 distribution-shift tasks. Split metadata declares forward-time splits for temporal tasks, group-disjoint splits for grouped tasks, and strict quantile-boundary handling for shift tasks. The existing forensic report distinguishes legitimate repeated measurements and discretized feature grids from split overlap; it records 23/62 train/test overlaps before remediation and 0/62 afterward.

## Limitations

- Stage B dataset identities and source tasks are present in the public repository and evaluator-gated, not held as a secret set. This is a public confirmatory split, not a blinded holdout.
- The deterministic fixed set is not a random sample from a declared target population. Inference cannot be generalized to future datasets or interpreted as a 1% probability of choosing the wrong champion without an additional sampling design.
- Group and temporal metadata checks do not establish that every source dataset's entity or chronology semantics are correct. These require source-owner documentation and domain review.
- Duplicate feature rows can have conflicting labels. Grouping prevents identical feature vectors from crossing certain splits; it does not remove irreducible ambiguity or establish independence between near-duplicate records.
- The 1/62 temporal train/validation feature overlap is preserved as a finding. It should be reviewed against the intended temporal boundary before any official run.
- No deletion of upstream rows is claimed. The audit concerns staged split construction and manifest evidence.

## Reproduction

After installing the package in the active environment (`python -m pip install -e .`), run `python -m amde.arena.gc2.cli one-day-preflight --repo-root . --mode DEMO_NON_OFFICIAL --staging-dir <staged-data-root>` to verify campaign/manifest alignment and staged byte hashes. Run `python scripts/verify_manifest.py` for the repository file manifest. The official-mode preflight remains blocked by gates documented in the generated [final readiness report](../../../reports/generated/gc2_one_day_final_readiness_report.md).
