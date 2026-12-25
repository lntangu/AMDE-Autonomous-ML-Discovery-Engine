# Research Hypotheses Ledger

| Hypothesis ID | Statement | State | Evidence |
|---|---|---|---|
| `HYP-OPT-001` | `hybrid_blend_a` universally dominates SGD across tested landscapes | `REJECTED` | `0/10` on `heldout_shifted_quad` (Slice 3 fresh seeds `2000..2009`); `4.58x` geomean claim retracted (`EXP-SLICE2-OPT-DISCOVERY`) |
| `HYP-OPT-002` | `norm_mom_rms` improves mean paired gain + worst-case floor over SGD | `VALIDATED` | `+0.5523`, 95% CI `[0.4869, 0.6022]`; `0/10` on `heldout_shifted_quad` explicitly retained |
| `HYP-VOI-001` | Meta-conditioned VOI achieves calibrated probabilities on current corpus | `DEFERRED` | `INSUFFICIENT_EVIDENCE_UNCALIBRATED` (`n=23` clusters, combined ECE `0.190071`) |
| `HYP-RISK-001` | Asymmetric downside-risk abstention prevents upside-outlier false abstentions | `VALIDATED` | `asym_mad` LODO 27-task mean regret `0.00935` vs symmetric `3.51x` RMSE inflation (`EXP-PHASE-AD-ASYMMETRIC-RISK`) |
| `HYP-REGIME-001` | Train-only regime routing separates smooth full-batch from noisy mini-batch tasks | `VALIDATED` | Regime A `0.00087` LODO / `0.00103` blind; Regime B `10/10` refused Regime A (`EXP-PHASE-AE-REGIME-ROUTER`) |
