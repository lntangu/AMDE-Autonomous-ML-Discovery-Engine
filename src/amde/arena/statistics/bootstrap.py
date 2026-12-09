"""Dataset/task-family clustered bootstrap confidence intervals."""

from __future__ import annotations

import math
import random
from typing import Mapping, Sequence


def clustered_bootstrap_mean_ci(
    unit_to_values: Mapping[str, Sequence[float]],
    *,
    repetitions: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, object]:
    """Resample independent task/dataset clusters with replacement to avoid split-inflation bias."""
    clusters: list[list[float]] = []
    for vals in unit_to_values.values():
        clean = [float(v) for v in vals if math.isfinite(float(v))]
        if clean:
            clusters.append(clean)
    k = len(clusters)
    if k == 0:
        raise ValueError("clustered_bootstrap_mean_ci requires at least one finite cluster")

    point_means = [sum(c) / len(c) for c in clusters]
    point_est = sum(point_means) / k
    if k == 1:
        return {
            "mean": round(point_est, 6),
            "ci_low": round(point_est, 6),
            "ci_high": round(point_est, 6),
            "n_clusters": 1,
            "bootstrap_valid": False,
            "note": "Single cluster only; resampling variance is degenerate.",
        }

    rng = random.Random(seed)
    reps = max(200, int(repetitions))
    boot_vals: list[float] = []
    for _ in range(reps):
        sampled = [point_means[rng.randrange(k)] for _ in range(k)]
        boot_vals.append(sum(sampled) / k)
    boot_vals.sort()
    tail = (1.0 - confidence) / 2.0
    lo_idx = max(0, int(math.floor(tail * (reps - 1))))
    hi_idx = min(reps - 1, int(math.ceil((1.0 - tail) * (reps - 1))))
    return {
        "mean": round(point_est, 6),
        "ci_low": round(boot_vals[lo_idx], 6),
        "ci_high": round(boot_vals[hi_idx], 6),
        "n_clusters": k,
        "confidence": confidence,
        "repetitions": reps,
        "bootstrap_valid": True,
    }
