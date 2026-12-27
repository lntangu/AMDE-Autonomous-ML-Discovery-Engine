"""AMDE V8 Evolutionary & Symbolic Feature Synthesis (Fold-Local, AST-Free).

Reuses `SymExpr` / `_BIN_OPS` / `_UN_OPS` from `amde_v8.symbolic_regression` (zero
`eval()`/`exec()`, zero arbitrary code execution, zero eager heavy-ML imports).

Safety invariants:
- Strictly fold-local fitting: expression scoring, standardization, and top-k selection
  execute ONLY on `(X_train, y_train)` inside each fold (zero leakage to val/test).
- Bounded search: `max_depth`, `max_nodes`, `max_evals`, `max_generated_features`,
  and optional `CancellationToken` wall deadline.
- Data-type aware: numeric/continuous columns only receive algebraic/nonlinear operators;
  binary/categorical indices are excluded from continuous nonlinear mutations.
- Full provenance recipe: formula, parent indices, mutation op, operator version, seed,
  complexity, train fitness, and content-addressed SHA-256 digest.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
import time
from typing import Any

from amde_v75.core import ValidationError
from amde_v8.adaptive_compute import CancellationToken
from amde_v8.replay_contract import canonical_digest_sha256
from amde_v8.symbolic_regression import _BIN_OPS, _UN_OPS, SymExpr

OPERATOR_VERSION = "amde-fe-evo/1.0"


@dataclass(frozen=True)
class EvolvedFeatureSpec:
    feature_id: str
    formula: str
    expr: SymExpr
    parent_indices: tuple[int, ...]
    parent_formula: str | None
    mutation: str
    complexity_nodes: int
    train_score: float
    operator_version: str = OPERATOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "formula": self.formula,
            "parent_indices": list(self.parent_indices),
            "parent_formula": self.parent_formula,
            "mutation": self.mutation,
            "complexity_nodes": self.complexity_nodes,
            "train_score": round(self.train_score, 6),
            "operator_version": self.operator_version,
        }


@dataclass(frozen=True)
class FeatureEvolutionResult:
    selected: tuple[EvolvedFeatureSpec, ...]
    recipe_sha256: str
    candidates_evaluated: int
    generations_run: int
    seed: int
    n_input_features: int
    numeric_indices: tuple[int, ...]
    operator_version: str
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": [s.to_dict() for s in self.selected],
            "recipe_sha256": self.recipe_sha256,
            "candidates_evaluated": self.candidates_evaluated,
            "generations_run": self.generations_run,
            "seed": self.seed,
            "n_input_features": self.n_input_features,
            "numeric_indices": list(self.numeric_indices),
            "operator_version": self.operator_version,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def _collect_vars(expr: SymExpr) -> tuple[int, ...]:
    out: set[int] = set()
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur.op == "var":
            out.add(int(cur.value))
        if cur.left is not None:
            stack.append(cur.left)
        if cur.right is not None:
            stack.append(cur.right)
    return tuple(sorted(out))


def _expr_depth(expr: SymExpr) -> int:
    ld = _expr_depth(expr.left) if expr.left is not None else 0
    rd = _expr_depth(expr.right) if expr.right is not None else 0
    return 1 + max(ld, rd)


def _eval_expr_vector(expr: SymExpr, X: Any) -> Any:
    """Vectorized NumPy evaluation with safe clamping (zero eval/exec, matches SymExpr semantics)."""
    import numpy as np

    if expr.op == "var":
        idx = int(expr.value)
        if idx < 0 or idx >= X.shape[1]:
            raise ValidationError(f"Feature index {idx} out of bounds for width {X.shape[1]}")
        return X[:, idx]
    if expr.op == "const":
        return np.full(X.shape[0], float(expr.value), dtype=np.float64)
    if expr.left is None:
        return np.full(X.shape[0], np.nan, dtype=np.float64)
    a = _eval_expr_vector(expr.left, X)
    if expr.op == "sin":
        return np.sin(np.clip(a, -1e4, 1e4))
    if expr.op == "cos":
        return np.cos(np.clip(a, -1e4, 1e4))
    if expr.op == "sqrt_abs":
        return np.sqrt(np.abs(a))
    if expr.op == "log1p_abs":
        return np.log1p(np.minimum(1e12, np.abs(a)))
    if expr.right is None:
        return np.full(X.shape[0], np.nan, dtype=np.float64)
    b = _eval_expr_vector(expr.right, X)
    if expr.op == "add":
        return a + b
    if expr.op == "sub":
        return a - b
    if expr.op == "mul":
        return a * b
    if expr.op == "safe_div":
        denom = np.where(b >= 0.0, b + 1e-6, b - 1e-6)
        return a / denom
    return np.full(X.shape[0], np.nan, dtype=np.float64)


def _abs_pearson_score(col: Any, y_centered: Any, y_norm: float) -> float:
    import numpy as np

    if y_norm <= 1e-12 or not bool(np.all(np.isfinite(col))):
        return 0.0
    if bool(np.any(np.abs(col) > 1e12)):
        return 0.0
    cc = col - float(np.mean(col))
    cn = float(np.linalg.norm(cc))
    if cn <= 1e-12:
        return 0.0
    return abs(float(np.dot(cc, y_centered)) / (cn * y_norm))


def _infer_numeric_continuous_indices(X_tr: Any, explicit_categorical: Sequence[int] = ()) -> list[int]:
    import numpy as np

    cat_set = {int(i) for i in explicit_categorical}
    out: list[int] = []
    for j in range(X_tr.shape[1]):
        if j in cat_set:
            continue
        col = X_tr[:, j]
        fin = col[np.isfinite(col)]
        if fin.size < 4:
            continue
        # Exclude constant or strictly binary {0, 1} indicators from nonlinear continuous mutation.
        uniq = np.unique(fin)
        if uniq.size <= 2:
            continue
        out.append(j)
    return out


def _mutate_expr(
    rng: random.Random,
    expr: SymExpr,
    num_idxs: Sequence[int],
    *,
    max_depth: int,
    max_nodes: int,
) -> tuple[SymExpr, str]:
    choice = rng.choice(("wrap_unary", "combine_var", "swap_op"))
    if choice == "swap_op" and expr.op in _BIN_OPS:
        new_op = rng.choice([op for op in _BIN_OPS if op != expr.op])
        return SymExpr(new_op, left=expr.left, right=expr.right), f"swap_op:{expr.op}->{new_op}"
    if choice == "swap_op" and expr.op in _UN_OPS:
        new_op = rng.choice([op for op in _UN_OPS if op != expr.op])
        return SymExpr(new_op, left=expr.left), f"swap_op:{expr.op}->{new_op}"
    if choice == "wrap_unary" and _expr_depth(expr) < max_depth and expr.size() + 1 <= max_nodes:
        uop = rng.choice(_UN_OPS)
        return SymExpr(uop, left=expr), f"wrap_unary:{uop}"
    if _expr_depth(expr) < max_depth and expr.size() + 2 <= max_nodes:
        bop = rng.choice(_BIN_OPS)
        rhs = SymExpr("var", rng.choice(num_idxs))
        return SymExpr(bop, left=expr, right=rhs), f"combine:{bop}"
    uop = rng.choice(_UN_OPS)
    if _expr_depth(expr) < max_depth and expr.size() + 1 <= max_nodes:
        return SymExpr(uop, left=expr), f"wrap_unary:{uop}"
    return expr, "noop"


def _crossover_expr(
    rng: random.Random,
    a: SymExpr,
    b: SymExpr,
    *,
    max_depth: int,
    max_nodes: int,
) -> tuple[SymExpr, str] | None:
    bop = rng.choice(_BIN_OPS)
    cand = SymExpr(bop, left=a, right=b)
    if _expr_depth(cand) <= max_depth and cand.size() <= max_nodes:
        return cand, f"crossover:{bop}"
    if a.left is not None and b.right is not None:
        cand2 = SymExpr(bop, left=a.left, right=b.right)
        if _expr_depth(cand2) <= max_depth and cand2.size() <= max_nodes:
            return cand2, f"crossover_sub:{bop}"
    return None


def _fold_impute_median(X_tr: Any) -> Any:
    import numpy as np

    X_f = np.asarray(X_tr, dtype=np.float64).copy()
    for j in range(X_f.shape[1]):
        col = X_f[:, j]
        fin = np.isfinite(col)
        med = float(np.median(col[fin])) if bool(np.any(fin)) else 0.0
        col[~fin] = med
    return X_f


def fit_feature_evolution(
    X_train: Any,
    y_train: Any,
    *,
    task: str = "regression",
    max_generated_features: int = 6,
    max_depth: int = 3,
    max_nodes: int = 9,
    max_evals: int = 120,
    generations: int = 3,
    complexity_penalty: float = 0.005,
    min_score_gain: float = 0.08,
    allow_symbolic_mutation: bool = True,
    categorical_indices: Sequence[int] = (),
    seed: int = 42,
    deadline_token: CancellationToken | None = None,
) -> FeatureEvolutionResult:
    """Discover bounded, typed, leak-free engineered features strictly from `(X_train, y_train)`."""
    import numpy as np

    t0 = time.perf_counter()
    if isinstance(max_generated_features, bool) or not isinstance(max_generated_features, int) or max_generated_features < 1:
        raise ValidationError("max_generated_features must be a non-bool integer >= 1")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or not (1 <= max_depth <= 5):
        raise ValidationError("max_depth must be an integer in [1, 5]")
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or not (2 <= max_nodes <= 31):
        raise ValidationError("max_nodes must be an integer in [2, 31]")
    if isinstance(max_evals, bool) or not isinstance(max_evals, int) or max_evals < 1:
        raise ValidationError("max_evals must be an integer >= 1")
    if isinstance(generations, bool) or not isinstance(generations, int) or generations < 1:
        raise ValidationError("generations must be an integer >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValidationError("seed must be a non-bool integer")
    if isinstance(complexity_penalty, bool) or not math.isfinite(float(complexity_penalty)) or float(complexity_penalty) < 0.0:
        raise ValidationError("complexity_penalty must be finite and >= 0")
    if isinstance(min_score_gain, bool) or not math.isfinite(float(min_score_gain)) or float(min_score_gain) < 0.0:
        raise ValidationError("min_score_gain must be finite and >= 0")

    # Reject booleans explicitly (including object-dtype arrays containing Python bool/np.bool_).
    raw_x_probe = np.asarray(X_train)
    raw_y_probe = np.asarray(y_train)
    if raw_x_probe.dtype.kind == "b" or raw_y_probe.dtype.kind == "b":
        raise ValidationError("Boolean arrays rejected in fit_feature_evolution; pass numeric float/int features and target")
    if raw_x_probe.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in raw_x_probe.ravel().tolist()):
        raise ValidationError("Boolean entries inside object array rejected in X_train")
    if raw_y_probe.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in raw_y_probe.ravel().tolist()):
        raise ValidationError("Boolean entries inside object array rejected in y_train")

    X_raw = np.asarray(X_train, dtype=np.float64)
    y_raw = np.asarray(y_train, dtype=np.float64)
    if X_raw.ndim != 2 or X_raw.shape[0] < 8 or X_raw.shape[1] < 1 or len(y_raw) != X_raw.shape[0]:
        raise ValidationError("fit_feature_evolution requires 2D X_train (>=8 rows) aligned with y_train")
    if not bool(np.all(np.isfinite(y_raw))):
        raise ValidationError("y_train must be finite for feature evolution")

    X_tr = _fold_impute_median(X_raw)
    num_idxs = _infer_numeric_continuous_indices(X_tr, categorical_indices)
    if not num_idxs:
        empty_sha = canonical_digest_sha256({"selected": [], "seed": seed, "op_ver": OPERATOR_VERSION})
        return FeatureEvolutionResult((), empty_sha, 0, 0, seed, int(X_tr.shape[1]), (), OPERATOR_VERSION, (time.perf_counter() - t0) * 1000.0)

    if task not in ("regression", "binary", "multiclass"):
        raise ValidationError(f"Unsupported feature evolution task: {task!r}")
    if task == "multiclass":
        # Label-permutation-invariant one-vs-rest targets (never treats class IDs as ordinal numbers!).
        uniq_cls = np.unique(y_raw)
        if len(uniq_cls) < 2:
            empty_sha = canonical_digest_sha256({"selected": [], "seed": seed, "op_ver": OPERATOR_VERSION, "task": task})
            return FeatureEvolutionResult((), empty_sha, 0, 0, seed, int(X_tr.shape[1]), tuple(num_idxs), OPERATOR_VERSION, (time.perf_counter() - t0) * 1000.0)
        ovr_targets: list[tuple[Any, float]] = []
        for cls_v in uniq_cls:
            ind = (y_raw == cls_v).astype(np.float64)
            ic = ind - float(np.mean(ind))
            inorm = float(np.linalg.norm(ic))
            if inorm > 1e-12:
                ovr_targets.append((ic, inorm))

        def _score_col(col: Any) -> float:
            return max((_abs_pearson_score(col, ic, inorm) for ic, inorm in ovr_targets), default=0.0)

        y_c = ovr_targets[0][0]
        y_norm = ovr_targets[0][1]
    else:
        y_c = y_raw - float(np.mean(y_raw))
        y_norm = float(np.linalg.norm(y_c))

        def _score_col(col: Any) -> float:
            return _abs_pearson_score(col, y_c, y_norm)

    # Baseline score: best raw numeric feature correlation so engineered features must add value.
    base_scores = [_score_col(X_tr[:, j]) for j in num_idxs]
    best_raw = max(base_scores, default=0.0)

    rng = random.Random(seed)
    # Seed pool with top-ranked numeric features (by train-only target correlation) + pairwise interactions.
    ranked_num = [j for _, j in sorted(zip(base_scores, num_idxs, strict=True), reverse=True)]
    top_k_seed = ranked_num[: min(8, len(ranked_num))]
    queue: list[tuple[SymExpr, str | None, str]] = []
    for idx_i, fi in enumerate(top_k_seed):
        vi = SymExpr("var", fi)
        queue.append((SymExpr("mul", left=vi, right=vi), f"x{fi}", "seed:square"))
        if allow_symbolic_mutation:
            queue.append((SymExpr("log1p_abs", left=vi), f"x{fi}", "seed:log1p_abs"))
            queue.append((SymExpr("sqrt_abs", left=vi), f"x{fi}", "seed:sqrt_abs"))
        for fj in top_k_seed[idx_i + 1 :]:
            vj = SymExpr("var", fj)
            queue.append((SymExpr("mul", left=vi, right=vj), f"x{fi},x{fj}", "seed:interaction_mul"))
            queue.append((SymExpr("safe_div", left=vi, right=vj), f"x{fi},x{fj}", "seed:ratio_safe_div"))
            queue.append((SymExpr("sub", left=vi, right=vj), f"x{fi},x{fj}", "seed:diff"))

    seen_formulas: set[str] = {SymExpr("var", j).format() for j in range(X_tr.shape[1])}
    evaluated: list[tuple[float, EvolvedFeatureSpec]] = []
    eval_count = 0
    gens_run = 0

    for gen in range(generations):
        if not queue or eval_count >= max_evals or (deadline_token is not None and deadline_token.is_cancelled()):
            break
        gens_run = gen + 1
        next_parents: list[tuple[float, SymExpr, str]] = []
        for expr, parent_f, mut in queue:
            if eval_count >= max_evals or (deadline_token is not None and deadline_token.is_cancelled()):
                break
            if expr.size() > max_nodes or _expr_depth(expr) > max_depth:
                continue
            fmt = expr.format()
            if fmt in seen_formulas:
                continue
            seen_formulas.add(fmt)
            vals = _eval_expr_vector(expr, X_tr)
            eval_count += 1
            raw_sc = _score_col(vals)
            if raw_sc <= 0.0:
                continue
            adj_sc = raw_sc - float(complexity_penalty) * max(0, expr.size() - 1)
            if adj_sc > best_raw * 0.5 or raw_sc >= min_score_gain:
                fid = f"evo_{canonical_digest_sha256({'f': fmt, 'v': OPERATOR_VERSION})[:10]}"
                spec = EvolvedFeatureSpec(
                    feature_id=fid,
                    formula=fmt,
                    expr=expr,
                    parent_indices=_collect_vars(expr),
                    parent_formula=parent_f,
                    mutation=mut,
                    complexity_nodes=expr.size(),
                    train_score=raw_sc,
                )
                evaluated.append((adj_sc, spec))
                next_parents.append((adj_sc, expr, fmt))
        # Genetic mutation & crossover over top elites for next generation.
        next_queue: list[tuple[SymExpr, str | None, str]] = []
        if allow_symbolic_mutation and next_parents and gen + 1 < generations:
            next_parents.sort(key=lambda t: (-t[0], t[2]))
            elites = next_parents[: min(6, len(next_parents))]
            for _, ex, fmt in elites:
                m_ex, m_tag = _mutate_expr(rng, ex, top_k_seed, max_depth=max_depth, max_nodes=max_nodes)
                if m_tag != "noop":
                    next_queue.append((m_ex, fmt, m_tag))
            for i in range(len(elites)):
                for j in range(i + 1, min(len(elites), i + 3)):
                    cx = _crossover_expr(rng, elites[i][1], elites[j][1], max_depth=max_depth, max_nodes=max_nodes)
                    if cx is not None:
                        next_queue.append((cx[0], f"{elites[i][2]} X {elites[j][2]}", cx[1]))
        queue = next_queue

    # Build an orthonormal Modified Gram-Schmidt basis initialized from raw numeric columns
    # so evolved features must add genuine orthogonal signal beyond ALL raw + selected columns.
    basis: list[Any] = []
    for j in num_idxs:
        rc = X_tr[:, j] - float(np.mean(X_tr[:, j]))
        for q in basis:
            rc = rc - float(np.dot(rc, q)) * q
        rn = float(np.linalg.norm(rc))
        if rn > 1e-10:
            basis.append(rc / rn)

    if task == "multiclass":
        # Score orthogonal complement gain via max one-vs-rest residual projection (permutation invariant).
        ovr_resids = []
        for ic, inorm in ovr_targets:
            rr = ic.copy()
            for q in basis:
                rr = rr - float(np.dot(rr, q)) * q
            ovr_resids.append((rr, inorm))
    else:
        y_resid = y_c.copy()
        for q in basis:
            y_resid = y_resid - float(np.dot(y_resid, q)) * q

    raw_vecs: list[tuple[Any, float]] = []
    for j in num_idxs:
        rc = X_tr[:, j] - float(np.mean(X_tr[:, j]))
        rn = float(np.linalg.norm(rc))
        if rn > 1e-12:
            raw_vecs.append((rc, rn))

    # Deduplicate near-collinear engineered columns and enforce true orthonormal residual gain.
    evaluated.sort(key=lambda t: (-t[0], t[1].complexity_nodes, t[1].formula))
    selected: list[EvolvedFeatureSpec] = []
    sel_vecs: list[tuple[Any, float]] = []
    for _adj, spec in evaluated:
        if len(selected) >= max_generated_features or y_norm <= 1e-12:
            break
        if spec.train_score < float(min_score_gain):
            continue
        vec = _eval_expr_vector(spec.expr, X_tr)
        vc = vec - float(np.mean(vec))
        vn = float(np.linalg.norm(vc))
        if vn <= 1e-12:
            continue
        # Reject clones of raw numeric features or previously selected evolved features (|corr| > 0.985).
        collinear = False
        for pv, pvn in raw_vecs:
            if abs(float(np.dot(vc, pv)) / (vn * pvn)) > 0.985:
                collinear = True
                break
        if not collinear:
            for pv, pvn in sel_vecs:
                if abs(float(np.dot(vc, pv)) / (vn * pvn)) > 0.985:
                    collinear = True
                    break
        if collinear:
            continue
        # Project candidate onto the orthogonal complement of raw + previously selected basis!
        vc_orth = vc.copy()
        for q in basis:
            vc_orth = vc_orth - float(np.dot(vc_orth, q)) * q
        orth_norm = float(np.linalg.norm(vc_orth))
        if orth_norm <= 1e-8 * vn:
            continue
        q_new = vc_orth / orth_norm
        if task == "multiclass":
            resid_gain = max((abs(float(np.dot(q_new, rr)) / inorm) for rr, inorm in ovr_resids), default=0.0)
        else:
            resid_gain = abs(float(np.dot(q_new, y_resid)) / y_norm)
        if resid_gain < float(min_score_gain):
            continue
        selected.append(spec)
        sel_vecs.append((vc, vn))
        basis.append(q_new)
        if task == "multiclass":
            ovr_resids = [(rr - float(np.dot(rr, q_new)) * q_new, inorm) for rr, inorm in ovr_resids]
        else:
            y_resid = y_resid - float(np.dot(y_resid, q_new)) * q_new

    recipe_sha = canonical_digest_sha256(
        {
            "operator_version": OPERATOR_VERSION,
            "seed": seed,
            "n_input_features": int(X_tr.shape[1]),
            "selected": [s.to_dict() for s in selected],
        }
    )
    return FeatureEvolutionResult(
        selected=tuple(selected),
        recipe_sha256=recipe_sha,
        candidates_evaluated=eval_count,
        generations_run=gens_run,
        seed=seed,
        n_input_features=int(X_tr.shape[1]),
        numeric_indices=tuple(num_idxs),
        operator_version=OPERATOR_VERSION,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def apply_feature_evolution(
    X: Any,
    evolution: FeatureEvolutionResult,
    *,
    medians: Sequence[float] | None = None,
    allow_self_impute: bool = False,
) -> Any:
    """Append evolved feature columns deterministically using training-only medians (fail closed)."""
    import numpy as np

    X_arr = np.asarray(X, dtype=np.float64)
    if not evolution.selected:
        return X_arr
    X_fill = X_arr.copy()
    if medians is not None:
        if len(medians) != X_fill.shape[1]:
            raise ValidationError(
                f"Training medians length ({len(medians)}) != feature width ({X_fill.shape[1]})"
            )
        for j, m in enumerate(medians):
            bad = ~np.isfinite(X_fill[:, j])
            if bool(np.any(bad)):
                X_fill[bad, j] = float(m)
    elif allow_self_impute:
        X_fill = _fold_impute_median(X_fill)
    else:
        raise ValidationError(
            "apply_feature_evolution requires training-only `medians` (pass allow_self_impute=True only on training data)"
        )
    cols = []
    for spec in evolution.selected:
        v = _eval_expr_vector(spec.expr, X_fill)
        v = np.where(np.isfinite(v), np.clip(v, -1e9, 1e9), 0.0)
        cols.append(v[:, None])
    return np.hstack([X_arr, *cols])


def compute_train_medians(X_train: Any) -> list[float]:
    """Compute finite training-only column medians for leak-free test-time evolution."""
    import numpy as np

    X_arr = np.asarray(X_train, dtype=np.float64)
    out: list[float] = []
    for j in range(X_arr.shape[1]):
        fin = X_arr[:, j][np.isfinite(X_arr[:, j])]
        out.append(float(np.median(fin)) if fin.size else 0.0)
    return out


__all__ = [
    "OPERATOR_VERSION",
    "EvolvedFeatureSpec",
    "FeatureEvolutionResult",
    "apply_feature_evolution",
    "compute_train_medians",
    "fit_feature_evolution",
]
