"""Evaluation metrics for AutoML and Discovery Arena tracks."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error


def evaluate_predictions(
    *,
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute standardized metrics and a unified higher-is-better primary score."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    if task_type == "regression":
        rmse = float(root_mean_squared_error(y_t, y_p))
        mae = float(mean_absolute_error(y_t, y_p))
        r2 = float(r2_score(y_t, y_p))
        scale = float(np.std(y_t)) + 1e-12
        norm_rmse_skill = max(0.0, 1.0 - rmse / scale)
        return {
            "primary_metric_name": "r2_bounded_or_neg_rmse",
            "primary_score": -rmse,
            "normalized_skill": round(norm_rmse_skill, 6),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
            "r2": round(r2, 6),
        }

    acc = float(accuracy_score(y_t, y_p))
    bal_acc = float(balanced_accuracy_score(y_t, y_p))
    f1_mac = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    auc: Optional[float] = None
    ll: Optional[float] = None

    if y_proba is not None:
        probs = np.asarray(y_proba, dtype=np.float64)
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            probs = probs / np.sum(probs, axis=1, keepdims=True)
            try:
                ll = float(log_loss(y_t, probs, labels=np.unique(y_t)))
            except Exception:
                ll = None
            try:
                if task_type == "binary" and probs.shape[1] == 2:
                    auc = float(roc_auc_score(y_t, probs[:, 1]))
                elif probs.shape[1] > 2:
                    auc = float(roc_auc_score(y_t, probs, multi_class="ovr", average="macro"))
            except Exception:
                auc = None

    primary = auc if (auc is not None and math.isfinite(auc)) else bal_acc
    return {
        "primary_metric_name": "roc_auc" if auc is not None else "balanced_accuracy",
        "primary_score": round(primary, 6),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "f1_macro": round(f1_mac, 6),
        "roc_auc": round(auc, 6) if auc is not None else None,
        "log_loss": round(ll, 6) if ll is not None else None,
    }
