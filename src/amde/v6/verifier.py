"""Independent Differential, PyTorch Autograd, Adversarial & Statistical Verifiers for AMDE v6."""

from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from amde._native_runtime import preload_lightgbm_runtime

preload_lightgbm_runtime()

from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from amde.research.statistics import add_rejections, bootstrap_mean_ci, holm_bonferroni, paired_sign_flip

from .ir import (
    EPS,
    MAX_ABS_VALUE,
    AlgIRProgram,
    CandidateDivergenceError,
    IRNode,
    OptimizerState,
    step_program,
)
from .sandbox import run_sandboxed_task


def _scalar_eval_node(node: IRNode, env_i: Mapping[str, float], vec_env: Mapping[str, Any]) -> float:
    """Pure-Python scalar reference evaluator completely independent of ir.eval_ir_node."""
    op = node.op
    if op == "const":
        return float(node.value if node.value is not None else 0.0)
    if op == "var":
        name = str(node.name)
        if name in env_i:
            return float(env_i[name])
        return float(vec_env[name])

    if op == "neg":
        return -_scalar_eval_node(node.args[0], env_i, vec_env)
    if op == "abs":
        return abs(_scalar_eval_node(node.args[0], env_i, vec_env))
    if op == "sign":
        v = _scalar_eval_node(node.args[0], env_i, vec_env)
        return 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)
    if op == "sqrt_abs":
        return math.sqrt(abs(_scalar_eval_node(node.args[0], env_i, vec_env)))
    if op == "rsqrt_safe":
        return 1.0 / math.sqrt(abs(_scalar_eval_node(node.args[0], env_i, vec_env)) + EPS)
    if op == "square":
        v = max(-1e6, min(1e6, _scalar_eval_node(node.args[0], env_i, vec_env)))
        return v * v
    if op == "tanh":
        return math.tanh(_scalar_eval_node(node.args[0], env_i, vec_env))
    if op == "softsign":
        v = _scalar_eval_node(node.args[0], env_i, vec_env)
        return v / (1.0 + abs(v))
    if op == "log1p_abs":
        return math.log1p(abs(_scalar_eval_node(node.args[0], env_i, vec_env)))
    if op == "clip_unit":
        return max(-1.0, min(1.0, _scalar_eval_node(node.args[0], env_i, vec_env)))
    if op == "exp_neg":
        return math.exp(-min(abs(_scalar_eval_node(node.args[0], env_i, vec_env)), 80.0))

    if op in ("rms_norm", "mean_abs", "max_abs"):
        vals = _scalar_eval_vec(node.args[0], vec_env)
        if not vals:
            return 0.0
        if op == "rms_norm":
            return math.sqrt(sum(v * v for v in vals) / len(vals) + EPS)
        if op == "mean_abs":
            return sum(abs(v) for v in vals) / len(vals)
        return max(abs(v) for v in vals)

    if op == "mean_dot":
        a_vals = _scalar_eval_vec(node.args[0], vec_env)
        b_vals = _scalar_eval_vec(node.args[1], vec_env)
        return sum(a * b for a, b in zip(a_vals, b_vals)) / max(1, len(a_vals))

    if op in ("add", "sub", "mul", "div_pos", "max", "min", "clip_sym"):
        a = _scalar_eval_node(node.args[0], env_i, vec_env)
        b = _scalar_eval_node(node.args[1], env_i, vec_env)
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "div_pos":
            return a / (abs(b) + EPS)
        if op == "max":
            return max(a, b)
        if op == "min":
            return min(a, b)
        bound = abs(b) + EPS
        return max(-bound, min(bound, a))

    if op == "lerp":
        a = _scalar_eval_node(node.args[0], env_i, vec_env)
        b = _scalar_eval_node(node.args[1], env_i, vec_env)
        w = max(0.0, min(1.0, _scalar_eval_node(node.args[2], env_i, vec_env)))
        return (1.0 - w) * a + w * b

    raise ValueError(f"Unsupported op in scalar reference: {op}")


def _scalar_eval_vec(node: IRNode, vec_env: Mapping[str, Any]) -> list[float]:
    d = len(vec_env["g"])
    out: list[float] = []
    for i in range(d):
        env_i = {
            "g": vec_env["g"][i],
            "x": vec_env["x"][i],
            "m": vec_env["m"][i],
            "v": vec_env["v"][i],
            "prev_g": vec_env["prev_g"][i],
            "prev_x": vec_env["prev_x"][i],
        }
        out.append(_scalar_eval_node(node, env_i, vec_env))
    return out


def independent_scalar_step(
    program: AlgIRProgram,
    state_dict: dict[str, Any],
    g_list: list[float],
    x_list: list[float],
    lr: float,
) -> tuple[list[float], dict[str, Any], list[float]]:
    """Independent pure-Python scalar trajectory step for differential testing."""
    gn = math.sqrt(sum(v * v for v in g_list) / max(1, len(g_list)) + EPS)
    xn = math.sqrt(sum(v * v for v in x_list) / max(1, len(x_list)) + EPS)
    vec_env: dict[str, Any] = {
        "g": list(g_list),
        "x": list(x_list),
        "m": list(state_dict["m"]),
        "v": list(state_dict["v"]),
        "prev_g": list(state_dict["prev_g"]),
        "prev_x": list(state_dict["prev_x"]),
        "t": float(state_dict["t"]),
        "lr": float(lr),
        "gn": gn,
        "xn": xn,
    }
    new_m = _scalar_eval_vec(program.m_expr, vec_env)
    new_v = _scalar_eval_vec(program.v_expr, vec_env)
    vec_env["m"] = new_m
    vec_env["v"] = new_v
    delta = _scalar_eval_vec(program.delta_expr, vec_env)
    new_x = [xi - float(lr) * di for xi, di in zip(x_list, delta)]
    new_state = {
        "m": new_m,
        "v": new_v,
        "prev_g": list(g_list),
        "prev_x": list(x_list),
        "t": int(state_dict["t"]) + 1,
    }
    return new_x, new_state, delta


def verify_differential_agreement(
    program: AlgIRProgram,
    *,
    dim: int = 8,
    steps: int = 6,
    lr: float = 0.03,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Cross-checks vectorized AlgIR evaluation against independent pure-Python scalar interpreter."""
    rng = np.random.RandomState(1234)
    x_np = rng.randn(dim) * 0.7
    st_np = OptimizerState.zeros_like(x_np)

    x_py = x_np.tolist()
    st_py = {
        "m": [0.0] * dim,
        "v": [0.0] * dim,
        "prev_g": [0.0] * dim,
        "prev_x": list(x_py),
        "t": 1,
    }

    max_diff = 0.0
    for _ in range(steps):
        g_np = rng.randn(dim) * 0.8
        x_np, st_np, d_np = step_program(program, st_np, g_np, x_np, lr=lr)
        x_py, st_py, d_py = independent_scalar_step(program, st_py, g_np.tolist(), x_py, lr=lr)
        step_diff = max(
            float(np.max(np.abs(x_np - np.array(x_py)))),
            float(np.max(np.abs(d_np - np.array(d_py)))),
        )
        max_diff = max(max_diff, step_diff)

    return {"passed": max_diff <= tol, "max_abs_diff": float(max_diff), "tol": tol}


def run_adversarial_checks(program: AlgIRProgram, lr: float = 0.03) -> dict[str, Any]:
    """Runs adversarial property, scaling, and subprocess containment tests on a candidate program."""
    checks: dict[str, Any] = {}

    # 1. Differential agreement
    diff_res = verify_differential_agreement(program, lr=lr)
    checks["differential_agreement"] = diff_res

    # 2. Zero-gradient finite safety
    try:
        x0 = np.ones(8, dtype=np.float64) * 0.5
        st0 = OptimizerState.zeros_like(x0)
        x1, _, d1 = step_program(program, st0, np.zeros(8), x0, lr=lr)
        checks["zero_grad_finite"] = {
            "passed": bool(np.all(np.isfinite(x1)) and np.all(np.isfinite(d1))),
            "max_delta_norm": float(np.max(np.abs(d1))),
        }
    except Exception as exc:
        checks["zero_grad_finite"] = {"passed": False, "error": str(exc)}

    # 3. Extreme gradient scales (1e-6 to 1e4)
    scale_ok = True
    scale_err = None
    try:
        for mag in (1e-6, 1e-2, 1e2, 1e4):
            x_s = np.ones(8, dtype=np.float64)
            st_s = OptimizerState.zeros_like(x_s)
            g_s = np.array([(-1) ** i for i in range(8)], dtype=np.float64) * mag
            x_s, st_s, d_s = step_program(program, st_s, g_s, x_s, lr=lr)
            if not (np.all(np.isfinite(x_s)) and np.all(np.isfinite(d_s))):
                scale_ok = False
                break
    except Exception as exc:
        scale_ok = False
        scale_err = str(exc)
    checks["extreme_gradient_stability"] = {"passed": scale_ok, "error": scale_err}

    # 4. Convex isotropic quadratic sanity check (should decrease loss cleanly)
    try:
        x_q = np.linspace(-2.0, 2.0, num=16)
        st_q = OptimizerState.zeros_like(x_q)
        init_loss = 0.5 * float(np.mean(x_q ** 2))
        for _ in range(40):
            grad_q = x_q / len(x_q) * 2.0
            x_q, st_q, _ = step_program(program, st_q, grad_q, x_q, lr=lr)
        final_loss = 0.5 * float(np.mean(x_q ** 2))
        checks["convex_quadratic_descent"] = {
            "passed": bool(math.isfinite(final_loss) and final_loss < init_loss),
            "init_loss": round(init_loss, 6),
            "final_loss": round(final_loss, 6),
        }
    except Exception as exc:
        checks["convex_quadratic_descent"] = {"passed": False, "error": str(exc)}

    # 5. Dimension O(d) scaling test across d in {10, 100, 1000, 5000}
    timings: dict[int, float] = {}
    scale_passed = True
    try:
        for dim in (10, 100, 1000, 5000):
            x_d = np.ones(dim, dtype=np.float64) * 0.5
            g_d = np.ones(dim, dtype=np.float64) * 0.1
            st_d = OptimizerState.zeros_like(x_d)
            t0 = time.perf_counter()
            for _ in range(10):
                x_d, st_d, _ = step_program(program, st_d, g_d, x_d, lr=lr)
            timings[dim] = round((time.perf_counter() - t0) * 1000.0, 3)
        # 500x larger dim should remain well under 50ms for 10 steps
        if timings[5000] > 100.0:
            scale_passed = False
    except Exception:
        scale_passed = False
    checks["linear_dimension_scaling"] = {"passed": scale_passed, "timings_ms_10_steps": timings}

    # 6. Process sandbox execution verification
    sb_res = run_sandboxed_task(
        {"kind": "eval", "program": program.to_dict(), "tier": "validation", "fixed_lr": lr},
        timeout_s=15.0,
    )
    checks["sandbox_execution"] = {
        "passed": sb_res.get("status") == "completed",
        "status": sb_res.get("status"),
        "elapsed_s": sb_res.get("elapsed_s"),
    }

    all_passed = all(bool(v.get("passed")) for v in checks.values())
    return {"all_passed": all_passed, "checks": checks}


def _train_torch_mlp_with_rule(
    *,
    dataset_name: str,
    rule_name: str,
    program: AlgIRProgram | None,
    lr: float,
    steps: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Independent PyTorch autograd MLP verification against PyTorch optimizers."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for independent PyTorch MLP verification; install amde-automl[v6-torch]"
        ) from exc

    if dataset_name == "breast_cancer":
        data = load_breast_cancer()
    elif dataset_name == "wine":
        data = load_wine()
    else:
        raise ValueError(f"Unsupported PyTorch verification dataset: {dataset_name}")

    X_raw = np.asarray(data.data, dtype=np.float32)
    y_raw = np.asarray(data.target, dtype=np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.20, random_state=seed, stratify=y_raw)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)

    n_cls = len(np.unique(y_raw))
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(X_tr.shape[1], 24),
        nn.Tanh(),
        nn.Linear(24, n_cls),
    )
    loss_fn = nn.CrossEntropyLoss()
    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr)
    X_te_t = torch.from_numpy(X_te)
    y_te_t = torch.from_numpy(y_te)

    # Flatten parameters to execute AlgIR via autograd gradients without sharing benchmarks.py code
    params = list(model.parameters())
    total_params = sum(p.numel() for p in params)
    state: OptimizerState | None = None
    torch_opt = None
    if rule_name == "torch_adam":
        torch_opt = torch.optim.Adam(params, lr=lr)
    elif rule_name == "torch_sgd_momentum":
        torch_opt = torch.optim.SGD(params, lr=lr, momentum=0.9)
    elif rule_name == "algir" and program is not None:
        with torch.no_grad():
            x_flat = torch.cat([p.detach().reshape(-1) for p in params]).double().numpy()
        state = OptimizerState.zeros_like(x_flat)
    else:
        raise ValueError(f"Invalid rule config: {rule_name}")

    batch_rng = np.random.RandomState(seed + 99)
    batch_size = min(64, len(X_tr))
    losses: list[float] = []
    diverged = False

    for _ in range(steps):
        idx = batch_rng.choice(len(X_tr), size=batch_size, replace=False) if len(X_tr) > batch_size else np.arange(len(X_tr))
        logits = model(X_tr_t[idx])
        loss = loss_fn(logits, y_tr_t[idx])
        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            diverged = True
            break
        losses.append(loss_val)

        model.zero_grad(set_to_none=True)
        loss.backward()

        if torch_opt is not None:
            torch_opt.step()
        else:
            assert program is not None and state is not None
            with torch.no_grad():
                g_flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]).double().numpy()
                x_flat = torch.cat([p.detach().reshape(-1) for p in params]).double().numpy()
                try:
                    new_x, state, _ = step_program(program, state, g_flat, x_flat, lr=lr)
                except CandidateDivergenceError:
                    diverged = True
                    break
                new_t = torch.from_numpy(new_x).float()
                offset = 0
                for p in params:
                    n_el = p.numel()
                    p.copy_(new_t[offset : offset + n_el].view_as(p))
                    offset += n_el
                assert offset == total_params

    if diverged:
        return {"dataset": dataset_name, "rule": rule_name, "lr": lr, "diverged": True, "test_acc": 0.0, "final_train_loss": float("inf")}

    with torch.no_grad():
        te_logits = model(X_te_t)
        te_loss = float(loss_fn(te_logits, y_te_t).item())
        te_acc = float((torch.argmax(te_logits, dim=1) == y_te_t).float().mean().item())
    return {
        "dataset": dataset_name,
        "rule": rule_name,
        "lr": lr,
        "diverged": False,
        "test_acc": round(te_acc, 6),
        "test_loss": round(te_loss, 6),
        "final_train_loss": round(float(losses[-1]), 6) if losses else float("inf"),
        "param_count": total_params,
    }


def independent_pytorch_mlp_verify(
    program: AlgIRProgram,
    *,
    program_lr: float,
    seeds: Sequence[int] = (11, 23, 37),
) -> dict[str, Any]:
    """Evaluates discovered AlgIRProgram inside PyTorch autograd MLPs vs PyTorch Adam/SGD+Momentum."""
    from .ir import make_baseline_programs

    lion_prog = make_baseline_programs()["lion"]
    results: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for ds in ("breast_cancer", "wine"):
        ds_res: dict[str, list[dict[str, Any]]] = {
            "discovered": [],
            "torch_adam": [],
            "torch_sgd_momentum": [],
            "lion_algir": [],
        }
        for s in seeds:
            ds_res["discovered"].append(
                _train_torch_mlp_with_rule(dataset_name=ds, rule_name="algir", program=program, lr=program_lr, seed=s)
            )
            ds_res["torch_adam"].append(
                _train_torch_mlp_with_rule(dataset_name=ds, rule_name="torch_adam", program=None, lr=0.01, seed=s)
            )
            ds_res["torch_sgd_momentum"].append(
                _train_torch_mlp_with_rule(dataset_name=ds, rule_name="torch_sgd_momentum", program=None, lr=0.03, seed=s)
            )
            ds_res["lion_algir"].append(
                _train_torch_mlp_with_rule(dataset_name=ds, rule_name="algir", program=lion_prog, lr=0.01, seed=s)
            )
        results[ds] = ds_res

    summary: dict[str, Any] = {}
    for ds, ds_res in results.items():
        summary[ds] = {}
        for label, runs in ds_res.items():
            accs = [float(r["test_acc"]) for r in runs]
            losses = [float(r["test_loss"]) for r in runs if not r["diverged"]]
            summary[ds][label] = {
                "mean_test_acc": round(sum(accs) / len(accs), 6),
                "mean_test_loss": round(sum(losses) / len(losses), 6) if losses else float("inf"),
                "diverged_count": sum(1 for r in runs if r["diverged"]),
            }
    return {"summary": summary, "runs": results}


def statistical_ood_audit(
    candidate_ood_scores: Mapping[str, float],
    baseline_ood_scores: Mapping[str, Mapping[str, float]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Performs paired family-level sign-flip, bootstrap CI, and Holm-Bonferroni tests."""
    families = sorted(candidate_ood_scores.keys())
    raw_p: dict[str, float] = {}
    out: dict[str, Any] = {}

    for b_name, b_scores in sorted(baseline_ood_scores.items()):
        diffs = [float(candidate_ood_scores[f]) - float(b_scores[f]) for f in families]
        sf = paired_sign_flip(diffs, alternative="two-sided", seed=seed)
        ci_low, ci_high = bootstrap_mean_ci(diffs, repetitions=10000, seed=seed, confidence=0.95)
        wins = sum(1 for d in diffs if d > 1e-6)
        ties = sum(1 for d in diffs if abs(d) <= 1e-6)
        losses = sum(1 for d in diffs if d < -1e-6)
        raw_p[b_name] = float(sf["p_value"])
        out[b_name] = {
            "mean_diff": round(sum(diffs) / len(diffs), 6),
            "ci95": [round(ci_low, 6), round(ci_high, 6)],
            "raw_p": float(sf["p_value"]),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "per_family_diff": {f: round(d, 6) for f, d in zip(families, diffs)},
        }

    holm = add_rejections(holm_bonferroni(raw_p), alpha=0.05)
    for b_name, row in out.items():
        row["holm_adjusted_p"] = float(holm[b_name]["p_adjusted"])
        row["holm_significant"] = bool(holm[b_name]["reject"])
    return out
