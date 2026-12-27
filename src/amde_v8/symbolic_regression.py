"""Stage III (AIM): AST-Free Bounded Symbolic Regression & Equation Discovery.

Zero `eval()` / `exec()`. Evaluates typed expression nodes directly, returns a
Pareto frontier trading off complexity (node count) vs RMSE, and requires strict
held-out R^2 verification before accepting any discovered equation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Sequence

from amde_v75.core import ValidationError

_BIN_OPS = ("add", "sub", "mul", "safe_div")
_UN_OPS = ("sin", "cos", "sqrt_abs", "log1p_abs")


@dataclass(frozen=True)
class SymExpr:
    op: str  # var | const | binop | unop
    value: Any = None
    left: "SymExpr | None" = None
    right: "SymExpr | None" = None

    def size(self) -> int:
        s = 1
        if self.left is not None:
            s += self.left.size()
        if self.right is not None:
            s += self.right.size()
        return s

    def eval(self, x: Sequence[float]) -> float:
        if self.op == "var":
            idx = int(self.value)
            if idx < 0 or idx >= len(x):
                raise ValidationError(f"Symbolic variable index {idx} out of bounds for len={len(x)}")
            return float(x[idx])
        if self.op == "const":
            return float(self.value)
        if self.left is None:
            return math.nan
        a = self.left.eval(x)
        if not math.isfinite(a):
            return math.nan
        if self.op == "sin":
            return math.sin(max(-1e4, min(1e4, a)))
        if self.op == "cos":
            return math.cos(max(-1e4, min(1e4, a)))
        if self.op == "sqrt_abs":
            return math.sqrt(abs(a))
        if self.op == "log1p_abs":
            return math.log1p(min(1e12, abs(a)))
        if self.right is None:
            return math.nan
        b = self.right.eval(x)
        if not math.isfinite(b):
            return math.nan
        if self.op == "add":
            return a + b
        if self.op == "sub":
            return a - b
        if self.op == "mul":
            return a * b
        if self.op == "safe_div":
            return a / (b + 1e-6 if b >= 0.0 else b - 1e-6)
        return math.nan

    def format(self) -> str:
        if self.op == "var":
            return f"x{self.value}"
        if self.op == "const":
            return f"{float(self.value):.3g}"
        if self.left is not None and self.right is None:
            return f"{self.op}({self.left.format()})"
        if self.left is not None and self.right is not None:
            sym = {"add": "+", "sub": "-", "mul": "*", "safe_div": "/"}.get(self.op, self.op)
            return f"({self.left.format()} {sym} {self.right.format()})"
        return "invalid"


def _random_expr(rng: random.Random, n_vars: int, max_depth: int) -> SymExpr:
    if max_depth <= 0 or (max_depth == 1 and rng.random() < 0.65):
        if rng.random() < 0.65:
            return SymExpr("var", rng.randrange(n_vars))
        return SymExpr("const", rng.choice((-2.0, -1.0, 0.5, 1.0, 2.0, 3.0)))
    if rng.random() < 0.35:
        return SymExpr(rng.choice(_UN_OPS), left=_random_expr(rng, n_vars, max_depth - 1))
    return SymExpr(
        rng.choice(_BIN_OPS),
        left=_random_expr(rng, n_vars, max_depth - 1),
        right=_random_expr(rng, n_vars, max_depth - 1),
    )


def _score_expr(expr: SymExpr, X: Sequence[Sequence[float]], y: Sequence[float]) -> tuple[float, float]:
    preds: list[float] = []
    for xi in X:
        yh = expr.eval(xi)
        if not math.isfinite(yh) or abs(yh) > 1e9:
            return math.inf, -math.inf
        preds.append(yh)
    n = len(y)
    mse = sum((a - b) ** 2 for a, b in zip(y, preds, strict=True)) / n
    rmse = math.sqrt(mse)
    ym = sum(y) / n
    ss_tot = sum((a - ym) ** 2 for a in y)
    r2 = 1.0 - (mse * n / ss_tot) if ss_tot > 1e-12 else 0.0
    return rmse, r2


def discover_symbolic_equation(
    X_train: Sequence[Sequence[float]],
    y_train: Sequence[float],
    X_test: Sequence[Sequence[float]],
    y_test: Sequence[float],
    *,
    candidates_n: int = 240,
    max_depth: int = 2,
    seed: int = 42,
    candidate_sampler: Any | None = None,
) -> dict[str, Any]:
    """Bounded AST-free symbolic search with complexity-vs-RMSE Pareto & held-out validation."""
    if not X_train or not X_test or len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValidationError("Invalid train/test sets for symbolic regression")
    n_vars = len(X_train[0])
    rng = random.Random(seed)
    pool: list[SymExpr] = [SymExpr("var", j) for j in range(n_vars)]
    # Deterministic quadratic basis seeds improve discovery stability without randomness bloat.
    for i in range(n_vars):
        if len(pool) >= candidates_n:
            break
        sq = SymExpr("mul", left=SymExpr("var", i), right=SymExpr("var", i))
        pool.append(sq)
        if len(pool) < candidates_n:
            pool.append(SymExpr("add", left=sq, right=SymExpr("var", i)))
        for j in range(i + 1, n_vars):
            if len(pool) >= candidates_n:
                break
            pool.append(SymExpr("add", left=SymExpr("var", i), right=SymExpr("var", j)))
            if len(pool) < candidates_n:
                pool.append(SymExpr("mul", left=SymExpr("var", i), right=SymExpr("var", j)))
    pool = pool[:candidates_n]
    while len(pool) < candidates_n:
        if candidate_sampler is not None:
            pool.append(candidate_sampler(rng, n_vars, max_depth))
        else:
            pool.append(_random_expr(rng, n_vars, max_depth))

    evaluated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for expr in pool:
        txt = expr.format()
        if txt in seen:
            continue
        seen.add(txt)
        tr_rmse, tr_r2 = _score_expr(expr, X_train, y_train)
        if not math.isfinite(tr_rmse):
            continue
        evaluated.append({"expr": expr, "formula": txt, "size": expr.size(), "train_rmse": tr_rmse, "train_r2": tr_r2})

    # Exact O(K log K) Pareto frontier minimizing (size, train_rmse)
    evaluated.sort(key=lambda r: (r["size"], r["train_rmse"], r["formula"]))
    pareto: list[dict[str, Any]] = []
    best_rmse_so_far = math.inf
    for item in evaluated:
        if item["train_rmse"] >= best_rmse_so_far:
            continue
        best_rmse_so_far = item["train_rmse"]
        te_rmse, te_r2 = _score_expr(item["expr"], X_test, y_test)
        pareto.append({
            "formula": item["formula"],
            "complexity_nodes": item["size"],
            "train_rmse": round(item["train_rmse"], 6),
            "train_r2": round(item["train_r2"], 6),
            "heldout_rmse": round(te_rmse, 6) if math.isfinite(te_rmse) else None,
            "heldout_r2": round(te_r2, 6) if math.isfinite(te_r2) else None,
        })
    pareto.sort(key=lambda r: (r["train_rmse"], r["complexity_nodes"]))
    best = pareto[0] if pareto else None
    return {
        "candidates_evaluated": len(seen),
        "best": best,
        "pareto_front": pareto[:10],
        "heldout_verified": bool(best and best["heldout_r2"] is not None and best["heldout_r2"] >= 0.8),
        "ast_free_no_eval": True,
    }


__all__ = ["SymExpr", "discover_symbolic_equation"]
