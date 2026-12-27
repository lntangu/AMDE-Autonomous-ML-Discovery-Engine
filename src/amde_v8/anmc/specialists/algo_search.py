"""SPEC-M2 (MODEL-003/004): Algorithm Selection & Search Proposal Specialist.

Produces ranked candidate-family priors (tree / linear / kernel / neural /
stacking) and warm-start hyperparameter budget hints from dataset descriptors
and an optional fitted tree-ensemble JSON artifact trained strictly on `P-TRAIN`
and calibrated on `P-DEV-CAL`.

Includes explicit OOD abstention: when `ood_mahalanobis > tau_ood`, it sets
`diversify_fallback=True` so AMDE V8 diversifies across families instead of
over-committing to a potentially mis-transferred prior.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from amde_v8.anmc.specialists.data_intel import DESCRIPTOR_DIM, compute_mahalanobis_diag
from amde_v8.native_kernels import eval_tree_ensemble_f64

DEFAULT_CANDIDATE_FAMILIES: tuple[str, ...] = (
    "ridge_linear",
    "hist_gbdt",
    "extra_trees",
    "random_forest",
    "mlp_tabular",
)


@dataclass(frozen=True)
class AlgoSearchRecommendation:
    ranked_families: tuple[tuple[str, float], ...]
    expected_gain_vs_default: float
    ood_mahalanobis: float
    diversify_fallback: bool
    recommended_max_evals: int
    params_calibrated: bool
    artifact_sha256: str | None = None
    backend: str = "deterministic_prior"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ranked_families": [{"family": k, "score": round(v, 6)} for k, v in self.ranked_families],
            "expected_gain_vs_default": round(self.expected_gain_vs_default, 6),
            "ood_mahalanobis": round(self.ood_mahalanobis, 6),
            "diversify_fallback": self.diversify_fallback,
            "recommended_max_evals": self.recommended_max_evals,
            "params_calibrated": self.params_calibrated,
            "artifact_sha256": self.artifact_sha256,
            "backend": self.backend,
        }


class AlgoSearchSpecialist:
    """SPEC-M2 Algorithm Selection & Search Proposal Specialist."""

    model_id = "SPEC-M2"

    def __init__(
        self,
        artifact: Mapping[str, Any] | None = None,
        *,
        artifact_sha256: str | None = None,
        tau_ood: float = 4.0,
    ) -> None:
        self._artifact = dict(artifact) if artifact is not None else None
        self._artifact_sha256 = artifact_sha256
        self.tau_ood = float(tau_ood)

    @classmethod
    def from_json_file(cls, path: Path, *, tau_ood: float | None = None) -> "AlgoSearchSpecialist":
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        eff_tau = float(data.get("tau_ood", 4.0)) if tau_ood is None else float(tau_ood)
        return cls(data, artifact_sha256=hashlib.sha256(raw).hexdigest(), tau_ood=eff_tau)

    def recommend(
        self,
        descriptor_64d: Sequence[float],
        *,
        n_rows: int,
        n_cols: int,
        is_classification: bool,
        remaining_budget_ms: float,
        available_families: Sequence[str] = DEFAULT_CANDIDATE_FAMILIES,
    ) -> AlgoSearchRecommendation:
        if len(descriptor_64d) != DESCRIPTOR_DIM:
            raise ValueError(f"Expected {DESCRIPTOR_DIM}-D descriptor, got {len(descriptor_64d)}")
        fams = tuple(available_families)
        if not fams:
            raise ValueError("available_families must be non-empty")

        ood = 0.0
        calibrated = False
        backend = "deterministic_prior"
        expected_gain = 0.0
        feat_vec = list(descriptor_64d) + [
            math.log1p(max(0, n_rows)),
            math.log1p(max(0, n_cols)),
            float(n_rows) / max(1.0, float(n_cols)),
            1.0 if is_classification else 0.0,
        ]

        # Deterministic baseline priors by sample-size/aspect regime.
        scores: dict[str, float] = {}
        for fam in fams:
            if fam == "ridge_linear":
                scores[fam] = 0.55 if (n_rows < 250 or n_cols > n_rows) else 0.35
            elif fam in ("hist_gbdt", "gbdt", "lightgbm", "xgboost", "catboost"):
                scores[fam] = 0.72 if n_rows >= 250 else 0.48
            elif fam in ("extra_trees", "random_forest"):
                scores[fam] = 0.62 if n_rows < 5000 else 0.45
            else:
                scores[fam] = 0.40

        if self._artifact is not None:
            mean = self._artifact.get("train_mean_64d")
            std = self._artifact.get("train_std_64d")
            if isinstance(mean, list) and isinstance(std, list) and len(mean) == DESCRIPTOR_DIM and len(std) == DESCRIPTOR_DIM:
                ood = compute_mahalanobis_diag(descriptor_64d, mean, std)
            family_models = self._artifact.get("family_tree_models_json", {})
            if isinstance(family_models, dict) and family_models:
                any_used = False
                for fam in fams:
                    mj = family_models.get(fam)
                    if isinstance(mj, str) and mj:
                        scores[fam] = float(eval_tree_ensemble_f64(mj, [feat_vec])[0])
                        any_used = True
                if any_used:
                    calibrated = bool(self._artifact.get("params_calibrated", False))
                    backend = "amde_native_tree_json"
            gain_mj = self._artifact.get("expected_gain_tree_model_json")
            if isinstance(gain_mj, str) and gain_mj:
                expected_gain = float(eval_tree_ensemble_f64(gain_mj, [feat_vec])[0])

        diversify = ood > self.tau_ood
        ranked = tuple(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])))
        if diversify:
            # Flatten rankings conservatively toward uniform exploration when OOD.
            ranked = tuple((k, 0.5) for k, _ in ranked)
            expected_gain = 0.0

        max_evals = 4 if remaining_budget_ms < 4000 else (10 if remaining_budget_ms < 20000 else 20)
        return AlgoSearchRecommendation(
            ranked_families=ranked,
            expected_gain_vs_default=expected_gain,
            ood_mahalanobis=ood,
            diversify_fallback=diversify,
            recommended_max_evals=max_evals,
            params_calibrated=calibrated,
            artifact_sha256=self._artifact_sha256,
            backend=backend,
        )


__all__ = ["DEFAULT_CANDIDATE_FAMILIES", "AlgoSearchRecommendation", "AlgoSearchSpecialist"]
