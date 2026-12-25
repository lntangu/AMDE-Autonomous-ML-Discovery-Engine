"""Tests for Phase M1 sklearn LogisticRegression C vs alpha regularization parity (zero deprecation warnings)."""

from __future__ import annotations

import pytest

from amde_v75.core import ValidationError
from amde_v8.compat import build_logistic_regression


def test_build_logistic_regression_uses_alpha_for_sklearn_1_10_style() -> None:
    captured: dict[str, object] = {}

    class _FakeSklearn110:
        def __init__(self, *, alpha: float = 1.0, max_iter: int = 100, random_state: int | None = None) -> None:
            captured.update({"alpha": alpha, "max_iter": max_iter, "random_state": random_state})

    build_logistic_regression(c_value=0.2, max_iter=500, random_state=7, estimator_cls=_FakeSklearn110)
    assert captured == {"alpha": 5.0, "max_iter": 500, "random_state": 7}
    assert "C" not in captured


def test_build_logistic_regression_uses_c_for_sklearn_pre_1_10_style() -> None:
    captured: dict[str, object] = {}

    class _FakeSklearn109:
        def __init__(self, *, C: float = 1.0, max_iter: int = 100, random_state: int | None = None) -> None:
            captured.update({"C": C, "max_iter": max_iter, "random_state": random_state})

    build_logistic_regression(c_value=0.2, max_iter=500, random_state=7, estimator_cls=_FakeSklearn109)
    assert captured == {"C": 0.2, "max_iter": 500, "random_state": 7}
    assert "alpha" not in captured


def test_build_logistic_regression_rejects_nonpositive_c() -> None:
    with pytest.raises(ValidationError, match="must be > 0"):
        build_logistic_regression(c_value=0.0)
    with pytest.raises(ValidationError, match="must be > 0"):
        build_logistic_regression(c_value=-1.0)
