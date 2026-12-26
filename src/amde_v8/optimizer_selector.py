"""Phase AB6 — Objective-Aware Optimizer Selector with Abstention (`SELECTED`, `UNCERTAIN`, `NO_SAFE_ADVANTAGE`).

Fits a simple, interpretable, zero-leakage decision rule strictly inside inner training datasets
using ONLY train-only objective geometry diagnostics (`nonlinearity_ratio`, `curvature_anisotropy_ratio`,
`gradient_norm`, `feature_condition_ratio`). Never inspects dataset names or held-out outcomes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

FEATURE_KEYS = ("nonlinearity_ratio", "curvature_anisotropy_ratio", "gradient_norm", "feature_condition_ratio")


@dataclass(frozen=True)
class SelectionDecision:
    status: str  # "SELECTED" | "UNCERTAIN" | "NO_SAFE_ADVANTAGE"
    chosen_optimizer: str
    safe_fallback: str
    rationale: str
    diagnostics_used: dict[str, float]
    confidence_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_geometry_features(geom_report: Mapping[str, Any]) -> dict[str, float]:
    m = geom_report["metrics"]
    return {k: float(m[k]["value"]) for k in FEATURE_KEYS}


class ObjectiveAwareSelector:
    """Nearest-centroid/threshold geometry selector trained strictly on inner LODO training tasks."""

    def __init__(self, *, safe_fallback: str = "sgd_base", adaptive_candidate: str = "norm_mom_rms", min_gain_margin: float = 0.002) -> None:
        self.safe_fallback = safe_fallback
        self.adaptive_candidate = adaptive_candidate
        self.min_gain_margin = min_gain_margin
        self._nonlin_threshold: float | None = None
        self._fitted = False
        self._inner_count = 0
        self._pos_mean_nonlin: float = 0.0
        self._neg_mean_nonlin: float = 0.0
        self._pos_count: int = 0
        self._neg_count: int = 0

    def fit(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Fit a single 1D nonlinearity threshold strictly on inner training tasks.

        Each record requires: `{"geometry": geom_report, "adaptive_gain_vs_fallback": float}`.
        """
        pos = [extract_geometry_features(r["geometry"])["nonlinearity_ratio"] for r in records if float(r["adaptive_gain_vs_fallback"]) > self.min_gain_margin]
        neg = [extract_geometry_features(r["geometry"])["nonlinearity_ratio"] for r in records if float(r["adaptive_gain_vs_fallback"]) <= self.min_gain_margin]
        self._inner_count = len(records)
        self._pos_count = len(pos)
        self._neg_count = len(neg)
        if not pos or not neg:
            self._nonlin_threshold = None
            self._fitted = True
            self._pos_mean_nonlin = sum(pos) / len(pos) if pos else 0.0
            self._neg_mean_nonlin = sum(neg) / len(neg) if neg else 0.0
            return
        self._pos_mean_nonlin = sum(pos) / len(pos)
        self._neg_mean_nonlin = sum(neg) / len(neg)
        # Only enable threshold if positive and negative clusters actually separate cleanly!
        self._nonlin_threshold = 0.5 * (self._pos_mean_nonlin + self._neg_mean_nonlin)
        self._fitted = True

    def select(self, geom_report: Mapping[str, Any]) -> SelectionDecision:
        feats = extract_geometry_features(geom_report)
        if not self._fitted or self._inner_count < 3:
            return SelectionDecision(
                "UNCERTAIN", self.safe_fallback, self.safe_fallback,
                "insufficient_inner_training_tasks_lt_3", feats, "UNCALIBRATED",
            )
        if self._nonlin_threshold is None:
            # Either adaptive always won or never won cleanly in inner tasks
            if self._pos_count > 0 and self._neg_count == 0:
                return SelectionDecision(
                    "SELECTED", self.adaptive_candidate, self.safe_fallback,
                    "inner_tasks_uniformly_favored_adaptive", feats, "EMPIRICAL_INNER_LODO",
                )
            return SelectionDecision(
                "NO_SAFE_ADVANTAGE", self.safe_fallback, self.safe_fallback,
                "inner_tasks_showed_no_safe_adaptive_advantage", feats, "EMPIRICAL_INNER_LODO",
            )
        sep = abs(self._pos_mean_nonlin - self._neg_mean_nonlin)
        if sep < 1e-4:
            return SelectionDecision(
                "UNCERTAIN", self.safe_fallback, self.safe_fallback,
                f"nonlinearity_clusters_not_separated(sep={sep:.2e})", feats, "UNCALIBRATED",
            )
        val = feats["nonlinearity_ratio"]
        # Near-boundary abstention band (10% of separation) prevents unsafe transfers!
        margin = 0.10 * sep
        if abs(val - self._nonlin_threshold) <= margin:
            return SelectionDecision(
                "UNCERTAIN", self.safe_fallback, self.safe_fallback,
                f"near_decision_boundary(nonlin={val:.5f}, thresh={self._nonlin_threshold:.5f})", feats, "ABSTAINED_SAFE_FALLBACK",
            )
        choose_adaptive = (val > self._nonlin_threshold) if (self._pos_mean_nonlin > self._neg_mean_nonlin) else (val < self._nonlin_threshold)
        if choose_adaptive:
            return SelectionDecision(
                "SELECTED", self.adaptive_candidate, self.safe_fallback,
                f"geometry_favors_adaptive(nonlin={val:.5f}, thresh={self._nonlin_threshold:.5f})", feats, "EMPIRICAL_INNER_LODO",
            )
        return SelectionDecision(
            "NO_SAFE_ADVANTAGE", self.safe_fallback, self.safe_fallback,
            f"quadratic_like_geometry_prefers_safe_baseline(nonlin={val:.5f}, thresh={self._nonlin_threshold:.5f})", feats, "EMPIRICAL_INNER_LODO",
        )


REVISED_FEATURE_KEYS = (
    "nonlinearity_ratio",
    "feature_condition_ratio",
    "curvature_anisotropy_ratio",
    "gradient_coord_spread",
    "gradient_norm",
    "grad_variance_ratio",
)


def extract_revised_geometry_vector(geom_report: Mapping[str, Any]) -> list[float]:
    """Extract 6 train-only geometry features with log1p compression for heavy-tailed ratios."""
    import math

    m = geom_report["metrics"]
    return [
        float(m["nonlinearity_ratio"]["value"]),
        math.log1p(max(0.0, float(m["feature_condition_ratio"]["value"]))),
        math.log1p(max(0.0, float(m["curvature_anisotropy_ratio"]["value"]))),
        math.log1p(max(0.0, float(m["gradient_coord_spread"]["value"]))),
        float(m["gradient_norm"]["value"]),
        float(m.get("grad_variance_ratio", {"value": 0.0})["value"]),
    ]


class RevisedObjectiveAwareSelector:
    """Phase AC5 multi-feature Ridge selector with inner-LOOCV uncertainty-aware abstention.

    Pre-registered fixed hyperparameters: `ridge_alpha=5.0`, `z_crit=0.5` (NOT tuned on held-out tasks).
    Predicts expected gain `loss(safe_fallback) - loss(adaptive_candidate)` using 6 train-only diagnostics.
    """

    def __init__(
        self,
        *,
        safe_fallback: str = "sgd_base",
        adaptive_candidate: str = "norm_mom_rms",
        ridge_alpha: float = 5.0,
        z_crit: float = 0.5,
    ) -> None:
        self.safe_fallback = safe_fallback
        self.adaptive_candidate = adaptive_candidate
        self.ridge_alpha = ridge_alpha
        self.z_crit = z_crit
        self._fitted = False
        self._inner_count = 0
        self._mean: list[float] = []
        self._std: list[float] = []
        self._w: list[float] = []
        self._b: float = 0.0
        self._loocv_rmse: float = 0.0

    @staticmethod
    def _solve_ridge(Xs: Any, y: Any, alpha: float) -> tuple[Any, float]:
        import numpy as np

        b = float(np.mean(y))
        yc = y - b
        d = Xs.shape[1]
        gram = Xs.T @ Xs + alpha * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(gram, Xs.T @ yc)
        return w, b

    def fit(self, records: Sequence[Mapping[str, Any]]) -> None:
        import numpy as np

        self._inner_count = len(records)
        if len(records) < 4:
            self._fitted = True
            self._loocv_rmse = float("inf")
            return
        X = np.asarray([extract_revised_geometry_vector(r["geometry"]) for r in records], dtype=np.float64)
        y = np.asarray([float(r["adaptive_gain_vs_fallback"]) for r in records], dtype=np.float64)
        mu = np.mean(X, axis=0)
        sd = np.std(X, axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Xs = (X - mu) / sd
        w, b = self._solve_ridge(Xs, y, self.ridge_alpha)
        # Inner leave-one-task-out residual RMSE with strictly fold-local standardization
        sq_errs = []
        n = len(records)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            mu_i = np.mean(X[mask], axis=0)
            sd_i = np.std(X[mask], axis=0)
            sd_i = np.where(sd_i < 1e-9, 1.0, sd_i)
            X_tr_i = (X[mask] - mu_i) / sd_i
            x_va_i = (X[i] - mu_i) / sd_i
            wi, bi = self._solve_ridge(X_tr_i, y[mask], self.ridge_alpha)
            pred_i = float(x_va_i @ wi + bi)
            sq_errs.append((pred_i - float(y[i])) ** 2)
        self._mean = mu.tolist()
        self._std = sd.tolist()
        self._w = w.tolist()
        self._b = b
        self._loocv_rmse = float(np.sqrt(np.mean(sq_errs)))
        self._fitted = True

    def select(self, geom_report: Mapping[str, Any]) -> SelectionDecision:
        import numpy as np

        vec = extract_revised_geometry_vector(geom_report)
        diag = {k: round(v, 5) for k, v in zip(REVISED_FEATURE_KEYS, vec, strict=True)}
        if not self._fitted or self._inner_count < 4 or not np.isfinite(self._loocv_rmse):
            return SelectionDecision(
                "UNCERTAIN", self.safe_fallback, self.safe_fallback,
                "insufficient_inner_training_tasks_lt_4", diag, "UNCALIBRATED",
            )
        xs = (np.asarray(vec, dtype=np.float64) - np.asarray(self._mean, dtype=np.float64)) / np.asarray(self._std, dtype=np.float64)
        pred = float(xs @ np.asarray(self._w, dtype=np.float64) + self._b)
        margin = self.z_crit * self._loocv_rmse
        lcb = pred - margin
        ucb = pred + margin
        diag["pred_gain"] = round(pred, 6)
        diag["inner_loocv_rmse"] = round(self._loocv_rmse, 6)
        diag["lcb"] = round(lcb, 6)
        diag["ucb"] = round(ucb, 6)
        if lcb > 0.0:
            return SelectionDecision(
                "SELECTED", self.adaptive_candidate, self.safe_fallback,
                f"lcb_positive(pred={pred:.5f}, lcb={lcb:.5f}, rmse={self._loocv_rmse:.5f})",
                diag, "RIDGE_INNER_LOOCV_LCB",
            )
        if ucb < 0.0:
            return SelectionDecision(
                "NO_SAFE_ADVANTAGE", self.safe_fallback, self.safe_fallback,
                f"ucb_negative(pred={pred:.5f}, ucb={ucb:.5f}, rmse={self._loocv_rmse:.5f})",
                diag, "RIDGE_INNER_LOOCV_LCB",
            )
        return SelectionDecision(
            "UNCERTAIN", self.safe_fallback, self.safe_fallback,
            f"uncertainty_band_straddles_zero(pred={pred:.5f}, lcb={lcb:.5f}, ucb={ucb:.5f})",
            diag, "ABSTAINED_SAFE_FALLBACK",
        )


def _fit_ridge_with_loocv_residuals(
    records: Sequence[Mapping[str, Any]],
    ridge_alpha: float,
) -> tuple[list[float], list[float], list[float], float, list[float], list[float]]:
    """Return `(mean, std, w, b, loocv_residuals, observed_gains)` strictly from inner records."""
    import numpy as np

    X = np.asarray([extract_revised_geometry_vector(r["geometry"]) for r in records], dtype=np.float64)
    y = np.asarray([float(r["adaptive_gain_vs_fallback"]) for r in records], dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Xs = (X - mu) / sd
    w, b = RevisedObjectiveAwareSelector._solve_ridge(Xs, y, ridge_alpha)
    residuals: list[float] = []
    n = len(records)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        mu_i = np.mean(X[mask], axis=0)
        sd_i = np.std(X[mask], axis=0)
        sd_i = np.where(sd_i < 1e-9, 1.0, sd_i)
        X_tr_i = (X[mask] - mu_i) / sd_i
        x_va_i = (X[i] - mu_i) / sd_i
        wi, bi = RevisedObjectiveAwareSelector._solve_ridge(X_tr_i, y[mask], ridge_alpha)
        pred_i = float(x_va_i @ wi + bi)
        residuals.append(float(y[i]) - pred_i)
    return mu.tolist(), sd.tolist(), w.tolist(), b, residuals, y.tolist()


class _BaseAsymmetricSelector:
    """Shared Phase AD2 downside-risk base (preserves Phase AB/AC selectors untouched)."""

    MODE: str = "lpm2"  # "lpm2" | "mad" | "cvar"

    def __init__(
        self,
        *,
        safe_fallback: str = "sgd_base",
        adaptive_candidate: str = "norm_mom_rms",
        ridge_alpha: float = 5.0,
        z_down: float = 1.0,
        z_mad: float = 0.5,
    ) -> None:
        self.safe_fallback = safe_fallback
        self.adaptive_candidate = adaptive_candidate
        self.ridge_alpha = ridge_alpha
        self.z_down = z_down
        self.z_mad = z_mad
        self._fitted = False
        self._inner_count = 0
        self._mean: list[float] = []
        self._std: list[float] = []
        self._w: list[float] = []
        self._b: float = 0.0
        self._sigma_down: float = float("inf")
        self._mad_scale: float = float("inf")
        self._cvar_down_10: float = float("-inf")
        self._worst_obs_neg: float = 0.0

    def fit(self, records: Sequence[Mapping[str, Any]]) -> None:
        import math
        import statistics

        self._inner_count = len(records)
        if len(records) < 4:
            self._fitted = True
            self._sigma_down = float("inf")
            self._mad_scale = float("inf")
            self._cvar_down_10 = float("-inf")
            return
        mu, sd, w, b, residuals, gains = _fit_ridge_with_loocv_residuals(records, self.ridge_alpha)
        downside = [min(0.0, e) for e in residuals]
        self._sigma_down = math.sqrt(sum(d * d for d in downside) / len(downside))
        med_e = statistics.median(residuals)
        self._mad_scale = 1.4826 * statistics.median(abs(e - med_e) for e in residuals)
        tail_k = max(1, math.ceil(0.10 * len(downside)))
        worst_tail = sorted(downside)[:tail_k]
        self._cvar_down_10 = sum(worst_tail) / len(worst_tail)
        self._worst_obs_neg = min(0.0, min(gains))
        self._mean, self._std, self._w, self._b = mu, sd, w, b
        self._fitted = True

    def select(self, geom_report: Mapping[str, Any]) -> SelectionDecision:
        import numpy as np

        vec = extract_revised_geometry_vector(geom_report)
        diag = {k: round(v, 5) for k, v in zip(REVISED_FEATURE_KEYS, vec, strict=True)}
        if not self._fitted or self._inner_count < 4 or not np.isfinite(self._sigma_down):
            return SelectionDecision(
                "UNCERTAIN", self.safe_fallback, self.safe_fallback,
                "insufficient_inner_training_tasks_lt_4", diag, "UNCALIBRATED",
            )
        xs = (np.asarray(vec, dtype=np.float64) - np.asarray(self._mean, dtype=np.float64)) / np.asarray(self._std, dtype=np.float64)
        pred = float(xs @ np.asarray(self._w, dtype=np.float64) + self._b)
        if self.MODE == "lpm2":
            penalty = self.z_down * self._sigma_down
            tag = "ASYM_DOWNSIDE_LPM2"
        elif self.MODE == "mad":
            penalty = self.z_mad * self._mad_scale
            tag = "ROBUST_MAD_BAND"
        else:
            penalty = abs(min(0.0, self._cvar_down_10))
            tag = "DOWNSIDE_CVAR10"
        lcb = pred - penalty
        diag.update({
            "pred_gain": round(pred, 6),
            "sigma_down": round(self._sigma_down, 6),
            "mad_scale": round(self._mad_scale, 6),
            "cvar_down_10": round(self._cvar_down_10, 6),
            "worst_obs_neg": round(self._worst_obs_neg, 6),
            "downside_penalty": round(penalty, 6),
            "lcb": round(lcb, 6),
        })
        if lcb > 0.0:
            return SelectionDecision(
                "SELECTED", self.adaptive_candidate, self.safe_fallback,
                f"{self.MODE}_downside_lcb_positive(pred={pred:.5f}, penalty={penalty:.5f}, lcb={lcb:.5f})",
                diag, tag,
            )
        if pred < 0.0:
            return SelectionDecision(
                "NO_SAFE_ADVANTAGE", self.safe_fallback, self.safe_fallback,
                f"negative_expected_gain(pred={pred:.5f}, worst_obs_neg={self._worst_obs_neg:.5f})",
                diag, tag,
            )
        return SelectionDecision(
            "UNCERTAIN", self.safe_fallback, self.safe_fallback,
            f"{self.MODE}_downside_risk_straddles_zero(pred={pred:.5f}, penalty={penalty:.5f}, lcb={lcb:.5f})",
            diag, "ABSTAINED_SAFE_FALLBACK",
        )


class AsymmetricRiskSelector(_BaseAsymmetricSelector):
    """Downside-semideviation (LPM-2) risk selector immune to upside-outlier inflation."""

    MODE = "lpm2"


class AsymmetricMADSelector(_BaseAsymmetricSelector):
    """Robust Median/MAD residual-scale selector ablation."""

    MODE = "mad"


class AsymmetricCVaRSelector(_BaseAsymmetricSelector):
    """Downside 10% CVaR expected-shortfall selector ablation."""

    MODE = "cvar"
