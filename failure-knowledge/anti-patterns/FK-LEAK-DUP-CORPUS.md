# FK-LEAK-DUP-CORPUS — Exact duplicate feature/label rows present in 13 of 35 real AB/AC benchmark datasets

- **Category:** `anti-patterns`
- **Evidence Class:** `REAL_DEFECT`
- **Lifecycle State:** `CLOSED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `evidence/phase_ab_corpus_manifest.json, evidence/phase_ac_corpus_manifest.json` / `Phase AB/AC (74d51c0 / c7153a3)`
- **First Known Commit / Run:** `74d51c0c6b3270825a8dd56fb7dff494d7e8f41a`
- **Environment:** OpenML / sklearn real tabular datasets
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Duplicate rows audited and isolated from train/eval leakage.
- **Observed:** 13 of 35 datasets contained duplicate rows: openml_4534 (5270), openml_44 (394), openml_1464 (246), openml_40984 (224), openml_1063 (153), openml_181 (31), openml_1462 (24), openml_1480 (13), openml_1489 (9), openml_1487 (8), openml_1494 (3), sklearn_iris_uci (1), openml_44066 (1).

## Root Cause
Upstream public benchmark datasets contain genuine exact duplicate rows; naive row-wise splits leak identical samples across train and test.

## Resolution
Recorded exact duplicate counts in AB/AC manifests and documented grouped-split leakage discipline.

## Regression Test & Prevention Rule
- **Regression Test:** `UNAVAILABLE`
- **Prevention Rule:** `RULE-AUDIT-DUPLICATE-ROWS-BEFORE-SPLIT`
- **AGKTI Reference:** `PR-003`
- **Unavailable Reason:** Dataset-property audit artifact; enforced by corpus manifest governance and leakage checks rather than a single code unit test.
