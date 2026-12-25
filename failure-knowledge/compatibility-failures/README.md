# Failure Knowledge Category: `compatibility-failures`

- [`FK-CI-51755170791`](FK-CI-51755170791.md) — PR #2 clean-venv amde-v8 evidence failed looking for bundled AGKTI inside site-packages (`REGRESSION_VERIFIED`, `REAL_DEFECT`)
- [`FK-CI-51757841822`](FK-CI-51757841822.md) — PR #3 Kaggle example imported POSIX-only resource module, failing on Windows CI (`REGRESSION_VERIFIED`, `REAL_DEFECT`)
- [`FK-COMPAT-SKLEARN-C`](FK-COMPAT-SKLEARN-C.md) — scikit-learn 1.10 deprecated LogisticRegression(C=...) emitted 21 FutureWarnings in CI (`REGRESSION_VERIFIED`, `REAL_DEFECT`)
- [`FK-MEM-HARD-LIMIT`](FK-MEM-HARD-LIMIT.md) — Physical RSS hard memory limit not enforced on unprivileged POSIX/Windows (advisory only) (`DEFERRED`, `EXPECTED_LIMITATION`)
- [`FK-V75-AGKTI-LEGACY-PATHS`](FK-V75-AGKTI-LEGACY-PATHS.md) — Legacy AGKTI probes.py targeted V6/V7 paths, yielding executable_passed=0 on V7.5 (`CLOSED`, `EXPECTED_LIMITATION`)
