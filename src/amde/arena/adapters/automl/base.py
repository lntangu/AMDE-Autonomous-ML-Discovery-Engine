"""Base protocol and result contract for AutoML Championship adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np


@dataclass
class AutoMLFitResult:
    """Standardized output of fitting and evaluating an AutoML or model entrant."""

    entrant_id: str
    status: str  # ok | failed | timeout | unsupported_task | not_installed
    train_time_s: float
    inference_time_s: float
    peak_rss_mb: float
    y_val_pred: Optional[np.ndarray] = None
    y_val_proba: Optional[np.ndarray] = None
    y_test_pred: Optional[np.ndarray] = None
    y_test_proba: Optional[np.ndarray] = None
    eval_trials: int = 1
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class AutoMLAdapter(Protocol):
    entrant_id: str

    def run_task(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        task_type: str,
        seed: int,
        time_budget_s: float,
        max_evals: int,
        max_workers: int,
        budget_protocol: str = "evaluation_budget",
    ) -> AutoMLFitResult:
        ...
