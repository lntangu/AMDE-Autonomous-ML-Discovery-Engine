"""Version-accurate compatibility helpers (no broad try/except, no warning suppression)."""

from __future__ import annotations

import inspect
from typing import Any

from amde_v75.core import ValidationError


def build_logistic_regression(
    *,
    c_value: float = 1.0,
    max_iter: int = 500,
    random_state: int = 42,
    estimator_cls: Any = None,
) -> Any:
    """Construct `LogisticRegression` preserving exact regularization strength across sklearn <1.10 and >=1.10.

    scikit-learn 1.10 deprecated `C` in favor of `alpha = 1 / C` (removal planned for 1.14).
    """
    import math

    if isinstance(c_value, bool) or not isinstance(c_value, (int, float)):
        raise ValidationError(f"LogisticRegression regularization C must be finite number > 0, got {c_value!r}")
    c_num = float(c_value)
    if not math.isfinite(c_num) or c_num <= 0.0:
        raise ValidationError(f"LogisticRegression regularization C must be finite and > 0, got {c_value!r}")
    if estimator_cls is None:
        from sklearn.linear_model import LogisticRegression

        estimator_cls = LogisticRegression
    params = inspect.signature(estimator_cls.__init__).parameters
    if "alpha" in params:
        return estimator_cls(alpha=1.0 / c_num, max_iter=max_iter, random_state=random_state)
    return estimator_cls(C=c_num, max_iter=max_iter, random_state=random_state)
