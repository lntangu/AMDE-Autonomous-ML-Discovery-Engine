# AMDE V8 — Slice 2 Experimental Audit & Corrected Conclusions (Phase H)

**Date:** `2026-12-25`
**Status:** **`CORRECTED`** (retracts misleading single-run geometric-mean headline from earlier `458d4aa` report)

## 1. Exact Definition of Prior Numbers (`3.6835` vs `3.0226` / `4.58x`)

- **Objective formula (maximized):** `reduction_log10 = -log10(max(final_loss / init_loss, 1e-12))` — higher is better.
- **Aggregation:** Arithmetic mean of `reduction_log10` across the 2 held-out landscapes (`heldout_shifted_quad`, `heldout_pseudo_huber`), which equals `-log10` of the **geometric mean** of `final_loss / init_loss`.
- **Arithmetic of `4.58x`:** `10 ** (3.6835 - 3.0226) = 4.5804x` — ratio of geometric-mean loss-reduction factors on a **single initial point**.

## 2. Why the "`4.58x` Better Overall" Claim Was Unsupported

| Candidate | `search_aniso_quad` final | `search_coupled_valley` final | `heldout_shifted_quad` final (vs SGD) | `heldout_pseudo_huber` final (vs SGD) |
|---|---:|---:|---:|---:|
| `sgd_base` | `0.028684` | **`0.734883`** | **`0.011106`** (`1.00x`) | `0.033936` (`1.00x`) |
| `momentum_0.7` | `0.023676` | `0.778205` | **`0.006165`** (`1.80x` better) | `0.027484` (`1.23x` better) |
| `rms_comm_a` | `0.007987` | `5.026919` | `0.048335` (`0.23x` worse) | `0.001217` (`27.9x` better) |
| `norm_mom_rms` | `0.012177` | `3.465835` | `0.033741` (`0.33x` worse) | `0.000767` (`44.2x` better) |
| `hybrid_blend_a` | `0.019777` | `5.015930` | **`0.081980` (`0.1355x` = `7.38x` WORSE)** | **`0.000219` (`154.9x` better)** |

- **Geometric-mean masking:** `sqrt(0.1355 * 154.89) = 4.58x` hid a **`7.38x` regression** on `heldout_shifted_quad` AND a **`6.83x` regression** on `search_coupled_valley` (`5.016` vs SGD `0.735`).
- **Multi-seed audit (`10` perturbed initializations, seeds `0..9`):**
  - `norm_mom_rms`: `mean=3.4636, std=0.1876, min=3.1321, max=3.6275` (beats `hybrid_blend_a` on mean, std, and min).
  - `hybrid_blend_a`: `mean=3.3656, std=0.3050, min=2.6969, max=3.8717` (worst seed **below** SGD min `2.7570`).
  - `sgd_base`: `mean=2.9650, std=0.1412, min=2.7570, max=3.1620`.
- **Fresh unseen-seed verification (Slice 3, seeds `2000..2009`, `n=10`):**
  - `HYP-OPT-001` (`hybrid_blend_a` universal superiority): **`REFUTED`** (`heldout_shifted_quad` win rate = **`0/10`**, `heldout_pseudo_huber` = `10/10`).
  - `HYP-OPT-002` (`norm_mom_rms` mean paired gain + worst-case floor): **`VERIFIED`** (`+0.5523`, 95% CI `[0.4869, 0.6022]`, min `3.182` vs SGD `2.5782`, while explicitly noting `0/10` on `heldout_shifted_quad`).
- **Corrected Conclusion:** Neither adaptive optimizer dominates universally across both landscapes; normalized momentum wins decisively on smooth-L1 (`pseudo_huber`), while vanilla SGD / momentum dominate the ill-conditioned quadratic and curved valley under the fixed learning rates tested. No universal superiority claim is retained in `KnowledgeAtlas`.
