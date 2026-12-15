"""Calibrated multi-fidelity racing for AMDE GC2 One-Day Championship."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np


FIDELITY_LEVELS: tuple[str, ...] = ("low", "medium", "high")

ONE_DAY_FIDELITY_BUDGETS_S: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        "low": MappingProxyType({"small": 20.0, "medium": 30.0, "large": 45.0}),
        "medium": MappingProxyType({"small": 40.0, "medium": 80.0, "large": 135.0}),
        "high": MappingProxyType({"small": 60.0, "medium": 180.0, "large": 300.0}),
    }
)

SLOW_WARMUP_ENTRANTS_S: Mapping[str, float] = MappingProxyType(
    {
        "h2o_automl_oss": 50.0,
        "fedot_automl": 30.0,
        "tpot2_automl": 28.0,
    }
)

MIN_LOW_FIDELITY_GRACE_S: float = 75.0


@dataclass(frozen=True)
class FidelityCalibrationResult:
    """Empirical rank-transfer and residual calibration from source to target fidelity."""

    source_fidelity: str
    target_fidelity: str
    n_pairs: int
    spearman_rho: float
    kendall_tau: float
    mean_residual: float
    residual_std: float
    safety_margin_b: float
    calibration_passed: bool
    reason: str


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with exact tie handling."""
    n = int(arr.shape[0])
    ranks = np.empty(n, dtype=np.float64)
    if n == 0:
        return ranks
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * float((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    n = int(x.shape[0])
    if n < 2:
        return 0.0
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy)))
    if denom <= 1e-18:
        return 0.0
    rho = float(np.sum(dx * dy)) / denom
    if not math.isfinite(rho):
        return 0.0
    return float(min(1.0, max(-1.0, rho)))


def _kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    n = int(x.shape[0])
    if n < 2:
        return 0.0
    c_minus_d = 0
    for i in range(n - 1):
        sx = np.sign(x[i + 1 :] - x[i])
        sy = np.sign(y[i + 1 :] - y[i])
        c_minus_d += int(np.sum(sx * sy))

    _, counts_x = np.unique(x, return_counts=True)
    _, counts_y = np.unique(y, return_counts=True)
    tx = int(sum(int(c) * (int(c) - 1) // 2 for c in counts_x))
    ty = int(sum(int(c) * (int(c) - 1) // 2 for c in counts_y))
    n0 = n * (n - 1) // 2
    denom_sq = float((n0 - tx) * (n0 - ty))
    if denom_sq <= 1e-18:
        return 0.0
    tau = float(c_minus_d) / math.sqrt(denom_sq)
    if not math.isfinite(tau):
        return 0.0
    return float(min(1.0, max(-1.0, tau)))


def calibrate_fidelity_transfer(
    low_scores: Sequence[float],
    high_scores: Sequence[float],
    *,
    source_fidelity: str = "low",
    target_fidelity: str = "high",
    min_pairs: int = 12,
    min_spearman_rho: float = 0.60,
    quantile_safety: float = 0.95,
) -> FidelityCalibrationResult:
    """Calibrate rank transfer and paired residuals (high - low) across fidelities."""
    if len(low_scores) != len(high_scores):
        raise ValueError(
            f"low_scores ({len(low_scores)}) and high_scores ({len(high_scores)}) must have identical length"
        )
    if not (0.0 < float(quantile_safety) <= 1.0):
        raise ValueError(f"quantile_safety must be in (0, 1], got {quantile_safety!r}")

    pairs = [
        (float(lo), float(hi))
        for lo, hi in zip(low_scores, high_scores)
        if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi))
    ]
    n_pairs = len(pairs)
    if n_pairs == 0:
        return FidelityCalibrationResult(
            source_fidelity=str(source_fidelity),
            target_fidelity=str(target_fidelity),
            n_pairs=0,
            spearman_rho=0.0,
            kendall_tau=0.0,
            mean_residual=0.0,
            residual_std=0.0,
            safety_margin_b=2.0,
            calibration_passed=False,
            reason=f"insufficient_pairs: 0 < {int(min_pairs)}",
        )

    lo_arr = np.asarray([p[0] for p in pairs], dtype=np.float64)
    hi_arr = np.asarray([p[1] for p in pairs], dtype=np.float64)
    residuals = hi_arr - lo_arr

    rho = _spearman_rho(lo_arr, hi_arr)
    tau = _kendall_tau_b(lo_arr, hi_arr)
    mean_res = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1)) if n_pairs >= 2 else 0.0
    safety_b = float(np.quantile(np.abs(residuals), float(quantile_safety)))
    safety_b = float(min(2.0, max(0.0, safety_b)))

    reasons: list[str] = []
    if n_pairs < int(min_pairs):
        reasons.append(f"insufficient_pairs: {n_pairs} < {int(min_pairs)}")
    if rho < float(min_spearman_rho):
        reasons.append(f"spearman_rho_below_threshold: {rho:.4f} < {float(min_spearman_rho):.4f}")

    passed = len(reasons) == 0
    return FidelityCalibrationResult(
        source_fidelity=str(source_fidelity),
        target_fidelity=str(target_fidelity),
        n_pairs=n_pairs,
        spearman_rho=round(rho, 6),
        kendall_tau=round(tau, 6),
        mean_residual=round(mean_res, 6),
        residual_std=round(res_std, 6),
        safety_margin_b=round(safety_b, 6),
        calibration_passed=passed,
        reason="passed" if passed else "; ".join(reasons),
    )


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class MultiFidelityRacer:
    """Manages low -> medium -> high promotion & prioritization without pre-high skill elimination."""

    def __init__(
        self,
        *,
        campaign_id: str = "gc2-one-day",
        min_pairs: int = 12,
        min_spearman_rho: float = 0.60,
        quantile_safety: float = 0.95,
        hard_wall_grace_s: float = MIN_LOW_FIDELITY_GRACE_S,
        fidelity_budgets_s: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        self.campaign_id = str(campaign_id)
        self.min_pairs = int(min_pairs)
        self.min_spearman_rho = float(min_spearman_rho)
        self.quantile_safety = float(quantile_safety)
        # Enforce hard_wall_grace_s >= 75.0 to protect slow-warmup entrants (H2O JVM, FEDOT, TPOT2)
        self.hard_wall_grace_s = max(MIN_LOW_FIDELITY_GRACE_S, float(hard_wall_grace_s))
        self.fidelity_budgets_s: dict[str, dict[str, float]] = {
            lvl: {k: float(v) for k, v in (fidelity_budgets_s or ONE_DAY_FIDELITY_BUDGETS_S)[lvl].items()}
            for lvl in FIDELITY_LEVELS
        }
        self._scores: dict[tuple[str, str, str], float] = {}
        self._calibrations: dict[tuple[str, str], FidelityCalibrationResult] = {}

    @staticmethod
    def validate_fidelity(fidelity: str) -> str:
        lvl = str(fidelity).strip().lower()
        if lvl not in FIDELITY_LEVELS:
            raise ValueError(f"Unsupported fidelity {fidelity!r}; expected one of {FIDELITY_LEVELS}")
        return lvl

    @staticmethod
    def next_fidelity(fidelity: str) -> str | None:
        lvl = MultiFidelityRacer.validate_fidelity(fidelity)
        idx = FIDELITY_LEVELS.index(lvl)
        return FIDELITY_LEVELS[idx + 1] if idx + 1 < len(FIDELITY_LEVELS) else None

    @staticmethod
    def can_eliminate_on_skill(fidelity: str) -> bool:
        """Skill-based elimination from S_E is strictly forbidden prior to high fidelity."""
        return MultiFidelityRacer.validate_fidelity(fidelity) == "high"

    def get_fidelity_budget_s(self, fidelity: str, tier: str) -> float:
        lvl = self.validate_fidelity(fidelity)
        tier_key = str(tier).strip().lower()
        if tier_key not in self.fidelity_budgets_s[lvl]:
            raise ValueError(f"Unknown tier {tier!r} for fidelity {lvl!r}")
        return float(self.fidelity_budgets_s[lvl][tier_key])

    def get_hard_wall_grace_s(self, entrant_id: str, fidelity: str) -> float:
        lvl = self.validate_fidelity(fidelity)
        eid = str(entrant_id).strip()
        warmup_s = float(SLOW_WARMUP_ENTRANTS_S.get(eid, 0.0))
        if lvl == "low" or warmup_s > 0.0:
            return max(MIN_LOW_FIDELITY_GRACE_S, self.hard_wall_grace_s, warmup_s + 25.0)
        return self.hard_wall_grace_s

    def get_execution_policy(self, *, entrant_id: str, fidelity: str, tier: str) -> dict[str, Any]:
        lvl = self.validate_fidelity(fidelity)
        eid = str(entrant_id).strip()
        return {
            "entrant_id": eid,
            "fidelity": lvl,
            "tier": str(tier).strip().lower(),
            "time_budget_s": self.get_fidelity_budget_s(lvl, tier),
            "hard_wall_grace_s": self.get_hard_wall_grace_s(eid, lvl),
            "slow_warmup_guarded": eid in SLOW_WARMUP_ENTRANTS_S or lvl == "low",
            "allow_skill_elimination": self.can_eliminate_on_skill(lvl),
            "allow_latency_elimination": False,
        }

    def record_observation(
        self,
        *,
        entrant_id: str,
        dataset_id: str,
        fidelity: str,
        skill_score: float | None,
        outcome_kind: str = "VALID",
    ) -> None:
        lvl = self.validate_fidelity(fidelity)
        if str(outcome_kind).strip().upper() == "VALID" and skill_score is not None:
            val = float(skill_score)
            if math.isfinite(val):
                self._scores[(lvl, str(entrant_id), str(dataset_id))] = val

    def calibrate(
        self,
        *,
        source_fidelity: str = "low",
        target_fidelity: str = "high",
    ) -> FidelityCalibrationResult:
        src = self.validate_fidelity(source_fidelity)
        tgt = self.validate_fidelity(target_fidelity)
        src_map = {(e, d): s for (lvl, e, d), s in self._scores.items() if lvl == src}
        tgt_map = {(e, d): s for (lvl, e, d), s in self._scores.items() if lvl == tgt}
        common_keys = sorted(set(src_map) & set(tgt_map))
        lo = [src_map[k] for k in common_keys]
        hi = [tgt_map[k] for k in common_keys]
        res = calibrate_fidelity_transfer(
            lo,
            hi,
            source_fidelity=src,
            target_fidelity=tgt,
            min_pairs=self.min_pairs,
            min_spearman_rho=self.min_spearman_rho,
            quantile_safety=self.quantile_safety,
        )
        self._calibrations[(src, tgt)] = res
        return res

    def _entrant_mean_score(self, entrant_id: str, fidelity: str) -> float | None:
        vals = [s for (lvl, e, _), s in self._scores.items() if lvl == fidelity and e == entrant_id]
        if not vals:
            return None
        return float(sum(vals) / len(vals))

    def prioritize_entrants(
        self,
        entrants: Sequence[str],
        *,
        target_fidelity: str = "high",
        source_fidelity: str | None = None,
        dataset_id: str = "",
        seed: int = 0,
        calibration: FidelityCalibrationResult | None = None,
    ) -> list[str]:
        """Rank entrants for evaluation order without eliminating any entrant.

        When calibration_passed is True, orders by descending source-fidelity mean score;
        when calibration_passed is False (or unavailable), falls back to anonymized SHA-256 order.
        """
        tgt = self.validate_fidelity(target_fidelity)
        src = self.validate_fidelity(source_fidelity) if source_fidelity is not None else ("low" if tgt == "medium" else "medium")
        entrant_list = [str(e) for e in entrants]

        cal = calibration or self._calibrations.get((src, tgt))
        if cal is not None and cal.calibration_passed:
            scored: list[tuple[int, float, str, str]] = []
            for eid in entrant_list:
                mean_s = self._entrant_mean_score(eid, src)
                h = _sha256_hex(f"{self.campaign_id}:{tgt}:{dataset_id}:{int(seed)}:{eid}")
                if mean_s is None:
                    scored.append((1, 0.0, h, eid))
                else:
                    scored.append((0, -mean_s, h, eid))
            scored.sort(key=lambda item: (item[0], round(item[1], 12), item[2], item[3]))
            return [item[3] for item in scored]

        return sorted(
            entrant_list,
            key=lambda eid: (_sha256_hex(f"{self.campaign_id}:{tgt}:{dataset_id}:{int(seed)}:{eid}"), eid),
        )

    def promote_candidates(
        self,
        entrants: Sequence[str],
        *,
        from_fidelity: str = "low",
        dataset_id: str = "",
        seed: int = 0,
        calibration: FidelityCalibrationResult | None = None,
    ) -> dict[str, Any]:
        """Promote all surviving entrants to the next fidelity level without skill elimination."""
        src = self.validate_fidelity(from_fidelity)
        tgt = self.next_fidelity(src)
        if tgt is None:
            ordered = [str(e) for e in entrants]
            return {
                "from_fidelity": src,
                "to_fidelity": None,
                "prioritized_entrants": ordered,
                "eliminated_entrants": [],
                "calibration_passed": False,
                "ordering_mode": "terminal_high_fidelity",
                "skill_elimination_permitted": True,
            }

        cal = calibration or self._calibrations.get((src, tgt)) or self._calibrations.get((src, "high"))
        cal_passed = bool(cal is not None and cal.calibration_passed)
        prioritized = self.prioritize_entrants(
            entrants,
            target_fidelity=tgt,
            source_fidelity=src,
            dataset_id=dataset_id,
            seed=seed,
            calibration=cal,
        )
        return {
            "from_fidelity": src,
            "to_fidelity": tgt,
            "prioritized_entrants": prioritized,
            "eliminated_entrants": [],
            "calibration_passed": cal_passed,
            "ordering_mode": "calibrated_transfer" if cal_passed else "anonymized_hash_fallback",
            "skill_elimination_permitted": False,
        }


__all__ = [
    "FIDELITY_LEVELS",
    "FidelityCalibrationResult",
    "MIN_LOW_FIDELITY_GRACE_S",
    "MultiFidelityRacer",
    "ONE_DAY_FIDELITY_BUDGETS_S",
    "SLOW_WARMUP_ENTRANTS_S",
    "calibrate_fidelity_transfer",
]
