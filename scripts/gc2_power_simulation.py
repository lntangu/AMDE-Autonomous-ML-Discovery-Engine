"""Monte Carlo + analytical power simulation for AMDE GC2 fixed 600-run confirmatory budget."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy import stats


def analytical_paired_power(
    *,
    n_datasets: int,
    n_seeds: int,
    effect_dz_ds: float,
    seed_ratio_r: float,
    alpha: float = 0.05,
    n_comparisons: int = 1,
) -> float:
    """Exact non-central t power accounting for seed averaging within dataset clusters.

    Under `Y_{d,s} = mu_d + eps_{d,s}` with dataset difference SD = 1.0 and within-dataset
    seed SD = r, averaging S seeds gives cluster-mean variance `(1 + r^2 / S)` vs 1 dataset unit.
    """
    eff_alpha = alpha / max(1, n_comparisons)
    df = n_datasets - 1
    crit = float(stats.t.ppf(1.0 - eff_alpha / 2.0, df=df))
    effective_dz = float(effect_dz_ds) / math.sqrt(1.0 + (seed_ratio_r ** 2) / max(1, n_seeds))
    ncp = math.sqrt(n_datasets) * effective_dz
    power_upper = float(1.0 - stats.nct.cdf(crit, df=df, nc=ncp))
    power_lower = float(stats.nct.cdf(-crit, df=df, nc=ncp))
    return round(power_upper + power_lower, 4)


def monte_carlo_paired_power(
    *,
    n_datasets: int,
    n_seeds: int,
    effect_dz_ds: float,
    seed_ratio_r: float,
    alpha: float = 0.05,
    n_comparisons: int = 9,
    n_reps: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Monte Carlo empirical paired t-test power (unadjusted and Holm-K worst-case)."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(loc=effect_dz_ds, scale=1.0, size=(n_reps, n_datasets, 1))
    eps = rng.normal(loc=0.0, scale=seed_ratio_r, size=(n_reps, n_datasets, n_seeds))
    ds_means = np.mean(mu + eps, axis=2)
    bar_d = np.mean(ds_means, axis=1)
    sd_d = np.std(ds_means, axis=1, ddof=1)
    t_stat = bar_d / np.maximum(sd_d / math.sqrt(n_datasets), 1e-12)
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stat), df=n_datasets - 1))
    return {
        "mc_unadjusted": round(float(np.mean(p_vals <= alpha)), 4),
        "mc_holm_k": round(float(np.mean(p_vals <= (alpha / max(1, n_comparisons)))), 4),
    }


def run_simulation_suite() -> list[dict[str, Any]]:
    designs = [(30, 2), (12, 5), (6, 10)]
    ratios = [0.15, 0.30, 0.50, 0.65]
    effects = [0.35, 0.50, 0.65, 0.80]
    rows: list[dict[str, Any]] = []
    for n_ds, n_s in designs:
        for r in ratios:
            for dz in effects:
                p_unadj = analytical_paired_power(n_datasets=n_ds, n_seeds=n_s, effect_dz_ds=dz, seed_ratio_r=r, n_comparisons=1)
                p_holm = analytical_paired_power(n_datasets=n_ds, n_seeds=n_s, effect_dz_ds=dz, seed_ratio_r=r, n_comparisons=9)
                mc = monte_carlo_paired_power(n_datasets=n_ds, n_seeds=n_s, effect_dz_ds=dz, seed_ratio_r=r, n_comparisons=9, n_reps=1500, seed=42 + n_ds + n_s)
                rows.append(
                    {
                        "n_datasets": n_ds,
                        "n_seeds": n_s,
                        "total_runs_per_entrant": n_ds * n_s,
                        "seed_ratio_r": r,
                        "effect_dz": dz,
                        "analytical_unadjusted": p_unadj,
                        "analytical_holm9": p_holm,
                        **mc,
                    }
                )
    return rows


if __name__ == "__main__":
    results = run_simulation_suite()
    print(json.dumps({"design_budget": 60, "n_comparisons": 9, "rows": results}, indent=2))
