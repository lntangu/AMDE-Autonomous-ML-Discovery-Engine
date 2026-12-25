# Negative Results Registry (Preserved Verbatim)

1. **`EXP-SLICE2-OPT-DISCOVERY` / `HYP-OPT-001` (`REJECTED`):** `hybrid_blend_a` lost `0/10` on `heldout_shifted_quad` (`7.38x` worse than SGD on initial point) and `6.83x` worse on `search_coupled_valley`. Retracted misleading `4.58x` geometric-mean headline.
2. **`EXP-PHASE-AB/AC` VOI Calibration (`DEFERRED`):** Failed to meet calibration acceptance (`AB brier=0.3000, ece=0.545455`; `AC combined 23-LODO ece=0.190071`). Retained `INSUFFICIENT_EVIDENCE_UNCALIBRATED`.
3. **`EXP-PHASE-AD` Symmetric RMSE Abstention:** `z * inner_loocv_rmse` inflated `3.51x` due to right-skewed positive wins (`+2.376`), causing `12/13` false abstentions (e.g. `banknote-authentication` regret `0.1574`).
4. **`EXP-PHASE-AE` Noisy Mini-Batch `L-BFGS-B`:** Degraded vs `norm_mom_rms` and `adam_mb` on `8/10` tasks under `batch_size=32`.
5. **`EXP-V75` Single-Program JSON E-Graph FFI:** `0.96x` (`48.07 ms` Rust vs `46.33 ms` Python) due to per-call JSON serialization overhead.
