# FK-VOI-UNCAL — VOI probability calibration remains INSUFFICIENT_EVIDENCE_UNCALIBRATED across AB/AC/AE

- **Category:** `failed-hypotheses`
- **Evidence Class:** `EXPECTED_LIMITATION`
- **Lifecycle State:** `OPEN`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `src/amde_v8/voi.py` / `v8.0.0rc1 (74933fd)`
- **First Known Commit / Run:** `74d51c0c6b3270825a8dd56fb7dff494d7e8f41a`
- **Environment:** 11 AB + 12 AC classification dataset clusters (23 total)
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Well-calibrated VOI probabilities justified by independent held-out clusters.
- **Observed:** AB brier=0.3000 (ece=0.545455, n=11); AC blind meta-conditioned brier=0.151492 (CI95 [0.048067, 0.270957], ece=0.118372, n=12); combined 23-LODO brier=0.13853 (ece=0.190071).

## Root Cause
Sample-size limitation (n=23 independent classification clusters) and residual calibration error prevent claiming calibrated probabilities.

## Resolution
Retained explicit INSUFFICIENT_EVIDENCE_UNCALIBRATED status (blocks Public GA claim until independent larger corpus validates calibration).

## Regression Test & Prevention Rule
- **Regression Test:** `UNAVAILABLE`
- **Prevention Rule:** `null`
- **AGKTI Reference:** `null`
- **Unavailable Reason:** Empirical corpus sample-size limitation; requires additional independent dataset clusters rather than a unit test.
