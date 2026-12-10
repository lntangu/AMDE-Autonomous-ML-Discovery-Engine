"""Safe loader & pure-Python fallback bridge for `_amde_v7_native` (PyO3 Rust core).

Never imports CUDA, `torch.cuda`, or PyTorch. All serialization helpers preserve
exact deterministic parity with `amde.v6` task suites and `AlgIRProgram`.
"""

from __future__ import annotations

import json
import math
from typing import Any, Optional, Sequence

import numpy as np

_NATIVE_MOD: Optional[Any] = None
_NATIVE_ERROR: Optional[str] = None
try:
    import _amde_v7_native as _mod  # type: ignore[import-not-found]

    _NATIVE_MOD = _mod
except Exception as exc:  # pragma: no cover - exercised when running pure-Python fallback
    _NATIVE_ERROR = f"{type(exc).__name__}: {exc}"

NATIVE_AVAILABLE: bool = _NATIVE_MOD is not None


def get_native_module() -> Optional[Any]:
    return _NATIVE_MOD


def get_native_runtime_info() -> dict[str, Any]:
    """Return Rust + hardware runtime metadata without ever initializing CUDA."""
    if _NATIVE_MOD is None:
        return {
            "native_rust": False,
            "cuda_used": False,
            "cpu_simd_avx2": False,
            "active_simd_isa": "scalar",
            "supported_simd_isas": [],
            "cpu_features": {"arch": "unknown", "logical_cores": 1, "avx2": False, "fma": False, "avx512f": False, "sse42": False, "neon": False},
            "wgpu_devices": [],
            "gpu_feature_compiled": False,
            "fallback_reason": _NATIVE_ERROR or "Rust extension `_amde_v7_native` not built/installed",
        }
    return json.loads(_NATIVE_MOD.runtime_info_json())


class ZeroCopyStepBuffers:
    """Reusable bytearray-backed f64 views enabling zero-copy PyByteArray FFI under abi3-py310."""

    def __init__(self, dim: int) -> None:
        d = int(dim)
        if d <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = d
        nbytes = d * 8
        self.g_ba = bytearray(nbytes)
        self.x_ba = bytearray(nbytes)
        self.m_ba = bytearray(nbytes)
        self.v_ba = bytearray(nbytes)
        self.pg_ba = bytearray(nbytes)
        self.px_ba = bytearray(nbytes)
        self.ox_ba = bytearray(nbytes)
        self.om_ba = bytearray(nbytes)
        self.ov_ba = bytearray(nbytes)
        self.od_ba = bytearray(nbytes)
        self.g = np.frombuffer(self.g_ba, dtype=np.float64)
        self.x = np.frombuffer(self.x_ba, dtype=np.float64)
        self.m = np.frombuffer(self.m_ba, dtype=np.float64)
        self.v = np.frombuffer(self.v_ba, dtype=np.float64)
        self.pg = np.frombuffer(self.pg_ba, dtype=np.float64)
        self.px = np.frombuffer(self.px_ba, dtype=np.float64)
        self.ox = np.frombuffer(self.ox_ba, dtype=np.float64)
        self.om = np.frombuffer(self.om_ba, dtype=np.float64)
        self.ov = np.frombuffer(self.ov_ba, dtype=np.float64)
        self.od = np.frombuffer(self.od_ba, dtype=np.float64)


class NativeAlgirRunner:
    """Cached compiled AlgIR step executor using zero-copy PyByteArray buffers when native."""

    def __init__(self, program: Any, initial_dim: int = 64) -> None:
        self.program = program
        self._native_prog: Optional[Any] = None
        if _NATIVE_MOD is not None and hasattr(_NATIVE_MOD, "NativeAlgirProgram"):
            cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr = _compiled_tuple(program)
            self._native_prog = _NATIVE_MOD.NativeAlgirProgram(
                cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr, max(1, int(initial_dim))
            )

    @property
    def uses_native_zero_copy(self) -> bool:
        return self._native_prog is not None

    def step_into(
        self,
        bufs: ZeroCopyStepBuffers,
        *,
        t_val: float,
        lr: float,
        use_simd: bool = True,
        forced_isa: Optional[str] = None,
    ) -> None:
        if self._native_prog is not None:
            self._native_prog.step_bytearray_into(
                bufs.g_ba,
                bufs.x_ba,
                bufs.m_ba,
                bufs.v_ba,
                bufs.pg_ba,
                bufs.px_ba,
                bufs.ox_ba,
                bufs.om_ba,
                bufs.ov_ba,
                bufs.od_ba,
                float(t_val),
                float(lr),
                bool(use_simd),
                forced_isa,
            )
            return

        from amde.v6.ir import OptimizerState, step_program

        st = OptimizerState(
            m=bufs.m.copy(),
            v=bufs.v.copy(),
            prev_g=bufs.pg.copy(),
            prev_x=bufs.px.copy(),
            t=int(round(t_val)),
        )
        nx, nst, nd = step_program(self.program, st, bufs.g, bufs.x, lr=float(lr))
        np.copyto(bufs.ox, nx)
        np.copyto(bufs.om, nst.m)
        np.copyto(bufs.ov, nst.v)
        np.copyto(bufs.od, nd)


def _compiled_tuple(program: Any) -> tuple[bytes, int, int, int, int, int, int, bool, bool, bool, int]:
    from amde.v6.backends import compile_program

    comp = compile_program(program)
    return (
        comp.code_bytes,
        comp.n_m,
        comp.n_v,
        comp.n_d,
        comp.m_reg,
        comp.v_reg,
        comp.d_reg,
        comp.m_is_vec,
        comp.v_is_vec,
        comp.d_is_vec,
        comp.n_regs,
    )


def serialize_task_spec(task: Any) -> dict[str, Any]:
    """Convert a V6 `OptimizationTask` (or native proxy) into a Rust `NativeTaskSpec` dict.

    Matches exact seeds and deterministic pre-generated noise / batch indices from
    `amde.v6.benchmarks` so fused Rust rollouts achieve <1e-11 IEEE-754 parity.
    """
    if hasattr(task, "to_native_spec_dict"):
        return dict(task.to_native_spec_dict())
    tid = str(task.task_id)
    dim = int(task.dim)
    steps = int(task.steps)
    seed = int(task.seed)
    init_x = np.asarray(task.init_x, dtype=np.float64).tolist()

    # Exact deterministic re-construction of built-in V6 discovery/validation/OOD task parameters:
    if tid in ("D1_ill_cond_quad", "D3_noisy_quad", "V4_heavy_tail_noise", "OOD1_highdim_quad", "OOD6_drifting_optimum"):
        cfg = {
            "D1_ill_cond_quad": (1000.0, 0.0, False, 0.0),
            "D3_noisy_quad": (200.0, 0.25, False, 0.0),
            "V4_heavy_tail_noise": (300.0, 0.35, True, 0.0),
            "OOD1_highdim_quad": (5000.0, 0.0, False, 0.0),
            "OOD6_drifting_optimum": (150.0, 0.0, False, 0.015),
        }[tid]
        cond, noise_std, heavy_tail, drift_rate = cfg
        rng = np.random.RandomState(seed)
        q, _ = np.linalg.qr(rng.randn(dim, dim))
        eigs = np.geomspace(1.0, cond, num=dim)
        hess = (q * eigs) @ q.T
        x_star = rng.randn(dim) * 1.2
        noise_flat: list[float] = []
        if noise_std > 0.0:
            srng0 = np.random.RandomState(seed)
            srng = np.random.RandomState(seed + 17)
            chunks = []
            for s in range(steps + 1):
                r_use = srng0 if s == 0 else srng
                if heavy_tail:
                    nvec = r_use.standard_t(df=3, size=dim) * (noise_std * 0.4)
                else:
                    nvec = r_use.randn(dim) * noise_std
                chunks.append(nvec.astype(np.float64))
            noise_flat = np.concatenate(chunks).tolist()
        return {
            "kind": "Quadratic",
            "task_id": tid,
            "dim": dim,
            "steps": steps,
            "init_x": init_x,
            "hess_row_major": np.ascontiguousarray(hess, dtype=np.float64).ravel().tolist(),
            "x_star": np.asarray(x_star, dtype=np.float64).tolist(),
            "drift_rate": float(drift_rate),
            "noise_flat": noise_flat,
        }

    if tid == "D2_rosenbrock":
        return {"kind": "Rosenbrock", "task_id": tid, "dim": dim, "steps": steps, "init_x": init_x}

    if tid == "D4_imbalanced_logreg":
        n_samples, dw = 180, 10
        rng = np.random.RandomState(seed)
        x_mat = rng.randn(n_samples, dw)
        true_w = rng.randn(dw) * 0.8
        logits = x_mat @ true_w - 1.2
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        y_vec = (rng.rand(n_samples) < probs).astype(np.float64)
        return {
            "kind": "BinaryLogReg",
            "task_id": tid,
            "n_samples": n_samples,
            "dim_w": dw,
            "steps": steps,
            "init_x": init_x,
            "x_mat": np.ascontiguousarray(x_mat, dtype=np.float64).ravel().tolist(),
            "y_vec": y_vec.tolist(),
        }

    if tid == "D5_huber_sparse":
        n_samples = 160
        rng = np.random.RandomState(seed)
        x_mat = rng.randn(n_samples, dim)
        w_true = np.zeros(dim)
        w_true[:3] = [2.0, -1.5, 1.0]
        y_vec = x_mat @ w_true + 0.2 * rng.randn(n_samples)
        y_vec[:8] += 12.0
        return {
            "kind": "HuberSparse",
            "task_id": tid,
            "n_samples": n_samples,
            "dim": dim,
            "steps": steps,
            "init_x": init_x,
            "x_mat": np.ascontiguousarray(x_mat, dtype=np.float64).ravel().tolist(),
            "y_vec": y_vec.tolist(),
            "delta": 1.0,
        }

    if tid == "D6_rastrigin_basin":
        rng = np.random.RandomState(seed)
        shift = rng.uniform(-0.8, 0.8, size=dim)
        return {"kind": "Rastrigin", "task_id": tid, "dim": dim, "steps": steps, "init_x": init_x, "shift": shift.tolist()}

    if tid == "V1_aniso_quartic":
        rng = np.random.RandomState(seed)
        scales = np.geomspace(0.5, 25.0, num=dim)
        x_star = rng.randn(dim) * 0.8
        return {"kind": "AnisoQuartic", "task_id": tid, "dim": dim, "steps": steps, "init_x": init_x, "scales": scales.tolist(), "x_star": x_star.tolist()}

    if tid == "V2_softmax_4class":
        n_samples, dim_in, n_cls = 220, 10, 4
        rng = np.random.RandomState(seed)
        x_mat = rng.randn(n_samples, dim_in)
        w_true = rng.randn(dim_in, n_cls) * 1.1
        logits = x_mat @ w_true
        probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        y_idx = [int(rng.choice(n_cls, p=p)) for p in probs]
        return {
            "kind": "Softmax4Class",
            "task_id": tid,
            "n_samples": n_samples,
            "dim_in": dim_in,
            "n_cls": n_cls,
            "steps": steps,
            "init_x": init_x,
            "x_mat": np.ascontiguousarray(x_mat, dtype=np.float64).ravel().tolist(),
            "y_idx": y_idx,
        }

    if tid == "V3_saddle_chain":
        return {"kind": "SaddleChain", "task_id": tid, "dim": dim, "steps": steps, "init_x": init_x}

    if tid == "OOD7_matrix_factorization":
        m_rows, rank = 10, 3
        rng = np.random.RandomState(seed)
        u_t = rng.randn(m_rows, rank) * 0.8
        v_t = rng.randn(m_rows, rank) * 0.8
        m_target = u_t @ v_t.T
        return {
            "kind": "MatrixFactorization",
            "task_id": tid,
            "m_rows": m_rows,
            "rank": rank,
            "steps": steps,
            "init_x": init_x,
            "m_target": np.ascontiguousarray(m_target, dtype=np.float64).ravel().tolist(),
        }

    if tid == "OOD8_shifted_griewank":
        rng = np.random.RandomState(seed)
        shift = rng.uniform(-1.2, 1.2, size=dim)
        inv_sqrt = (1.0 / np.sqrt(np.arange(1, dim + 1, dtype=np.float64))).tolist()
        return {"kind": "ShiftedGriewank", "task_id": tid, "dim": dim, "steps": steps, "init_x": init_x, "shift": shift.tolist(), "inv_sqrt": inv_sqrt}

    if tid in ("OOD2_breast_cancer_mlp", "OOD3_wine_mlp", "OOD4_digits_mlp", "OOD5_diabetes_mlp"):
        from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        ds_map = {
            "OOD2_breast_cancer_mlp": ("breast_cancer", 16, False, load_breast_cancer),
            "OOD3_wine_mlp": ("wine", 16, False, load_wine),
            "OOD4_digits_mlp": ("digits", 24, False, load_digits),
            "OOD5_diabetes_mlp": ("diabetes", 16, True, load_diabetes),
        }
        _, hidden, is_reg, loader = ds_map[tid]
        data = loader()
        x_raw = np.asarray(data.data, dtype=np.float64)
        y_raw = np.asarray(data.target)
        x_tr, x_te, y_tr, y_te = train_test_split(
            x_raw, y_raw, test_size=0.20, random_state=seed, stratify=None if is_reg else y_raw
        )
        scaler = StandardScaler()
        x_tr = np.ascontiguousarray(scaler.fit_transform(x_tr), dtype=np.float64)
        x_te = np.ascontiguousarray(scaler.transform(x_te), dtype=np.float64)
        if is_reg:
            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr) + 1e-8)
            y_tr_reg = ((y_tr - ym) / ys).astype(np.float64).tolist()
            y_te_reg = ((y_te - ym) / ys).astype(np.float64).tolist()
            y_tr_cls, y_te_cls = [], []
            n_out = 1
        else:
            n_cls = len(np.unique(y_raw))
            n_out = 1 if n_cls == 2 else n_cls
            y_tr_reg, y_te_reg = [], []
            y_tr_cls = y_tr.astype(np.int64).tolist()
            y_te_cls = y_te.astype(np.int64).tolist()
        batch_size = min(64, len(x_tr))
        srng0 = np.random.RandomState(seed)
        srng = np.random.RandomState(seed + 17)
        indices: list[int] = []
        for s in range(steps + 1):
            r_use = srng0 if s == 0 else srng
            if len(x_tr) > batch_size:
                idx = r_use.choice(len(x_tr), size=batch_size, replace=False)
            else:
                idx = np.arange(len(x_tr))
            indices.extend(int(v) for v in idx)
        return {
            "kind": "SklearnMlp2Layer",
            "task_id": tid,
            "d_in": int(x_tr.shape[1]),
            "hidden": int(hidden),
            "n_out": int(n_out),
            "is_reg": bool(is_reg),
            "batch_size": int(batch_size),
            "n_train": int(len(x_tr)),
            "n_test": int(len(x_te)),
            "steps": steps,
            "init_x": init_x,
            "x_train": x_tr.ravel().tolist(),
            "y_train_reg": y_tr_reg,
            "y_train_cls": y_tr_cls,
            "x_test": x_te.ravel().tolist(),
            "y_test_reg": y_te_reg,
            "y_test_cls": y_te_cls,
            "batch_indices": indices,
        }

    raise ValueError(f"Task {tid!r} does not have a built-in native Rust spec")


_TASK_SPEC_CACHE: dict[tuple[str, int, int, int], str] = {}


def serialize_task_suite_json(tasks: Sequence[Any]) -> Optional[str]:
    """Serialize a homogeneous built-in task suite JSON (cached by task identity)."""
    if not tasks:
        return "[]"
    key = tuple((str(t.task_id), int(t.dim), int(t.steps), int(t.seed)) for t in tasks)
    cached = _TASK_SPEC_CACHE.get(key)  # type: ignore[arg-type]
    if cached is not None:
        return cached
    try:
        specs = [serialize_task_spec(t) for t in tasks]
    except ValueError:
        return None
    payload = json.dumps(specs, separators=(",", ":"))
    _TASK_SPEC_CACHE[key] = payload  # type: ignore[index]
    return payload


def native_algir_step(
    program: Any,
    state: Any,
    g: np.ndarray,
    x: np.ndarray,
    lr: float,
    *,
    use_simd: bool = True,
) -> tuple[np.ndarray, Any, np.ndarray]:
    """Execute one AlgIR step via Rust raw-buffer kernel when available, else Python fallback."""
    if _NATIVE_MOD is None:
        from amde.v6.ir import step_program

        return step_program(program, state, g, x, lr)

    from amde.v6.ir import CandidateDivergenceError, OptimizerState

    g_arr = np.ascontiguousarray(g, dtype=np.float64)
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    if x_arr.size >= 2048:
        from amde.v6.backends import compile_program, step_compiled_numpy

        return step_compiled_numpy(compile_program(program), state, g_arr, x_arr, lr)

    cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr = _compiled_tuple(program)
    try:
        oxb, omb, ovb, odb = _NATIVE_MOD.algir_step_raw(
            cb,
            nm,
            nv,
            nd,
            mr,
            vr,
            dr,
            mv,
            vv,
            dv,
            nr,
            g_arr.ravel().tobytes(),
            x_arr.ravel().tobytes(),
            np.ascontiguousarray(state.m, dtype=np.float64).ravel().tobytes(),
            np.ascontiguousarray(state.v, dtype=np.float64).ravel().tobytes(),
            np.ascontiguousarray(state.prev_g, dtype=np.float64).ravel().tobytes(),
            np.ascontiguousarray(state.prev_x, dtype=np.float64).ravel().tobytes(),
            float(state.t),
            float(lr),
            bool(use_simd),
        )
    except ValueError as exc:
        raise CandidateDivergenceError(str(exc)) from exc

    shape = x_arr.shape
    new_x = np.frombuffer(oxb, dtype=np.float64).copy().reshape(shape)
    new_m = np.frombuffer(omb, dtype=np.float64).copy().reshape(shape)
    new_v = np.frombuffer(ovb, dtype=np.float64).copy().reshape(shape)
    delta = np.frombuffer(odb, dtype=np.float64).copy().reshape(shape)
    return (
        new_x,
        OptimizerState(m=new_m, v=new_v, prev_g=g_arr.copy(), prev_x=x_arr.copy(), t=state.t + 1),
        delta,
    )


def native_eval_task_suite(
    program: Any,
    tasks: Sequence[Any],
    *,
    lr_grid: Sequence[float] = (0.003, 0.01, 0.03, 0.1),
    fixed_lr: Optional[float] = None,
    max_steps_override: Optional[int] = None,
    use_simd: bool = True,
) -> dict[str, Any]:
    """Evaluate one program across tasks, using fused Rust rollout when possible."""
    lrs = [float(fixed_lr)] if fixed_lr is not None else [float(v) for v in lr_grid]
    tasks_json = serialize_task_suite_json(tasks) if _NATIVE_MOD is not None else None
    if _NATIVE_MOD is not None and tasks_json is not None:
        cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr = _compiled_tuple(program)
        raw = json.loads(
            _NATIVE_MOD.eval_task_suite_json(
                cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr,
                tasks_json,
                lrs,
                max_steps_override,
                bool(use_simd),
            )
        )
        raw["per_task"] = {tid: td for tid, td in raw["per_task"]}
        return raw

    from dataclasses import replace
    from amde.v6.benchmarks import evaluate_program_on_tasks

    clipped_tasks = (
        [replace(t, steps=min(int(t.steps), int(max_steps_override))) for t in tasks]
        if max_steps_override is not None
        else list(tasks)
    )
    per_lr_scores: list[list[float]] = []
    best_res: Optional[dict[str, Any]] = None
    best_lr = lrs[0]
    best_fit = -1.0
    any_non_div = False
    for lr in lrs:
        lr_res = evaluate_program_on_tasks(program, clipped_tasks, fixed_lr=lr)
        fit_val = float(lr_res["fitness"])
        per_lr_scores.append([float(lr), fit_val])
        if not lr_res.get("diverged_all", False):
            any_non_div = True
        if best_res is None or fit_val > best_fit:
            best_fit = fit_val
            best_lr = float(lr)
            best_res = lr_res

    assert best_res is not None
    return {
        "fitness": round(max(0.0, best_fit), 6),
        "best_lr": best_lr,
        "diverged_all": not any_non_div,
        "per_task": best_res["per_task"],
        "per_lr_scores": per_lr_scores,
    }


def native_eval_batch(
    programs: Sequence[Any],
    tasks: Sequence[Any],
    *,
    lr_grid: Sequence[float] = (0.003, 0.01, 0.03, 0.1),
    fixed_lr: Optional[float] = None,
    max_steps_override: Optional[int] = None,
    workers: int = 4,
    use_simd: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate a batch of candidate programs in parallel via bounded Rust Rayon threads."""
    if not programs:
        return []
    lrs = [float(fixed_lr)] if fixed_lr is not None else [float(v) for v in lr_grid]
    tasks_json = serialize_task_suite_json(tasks) if _NATIVE_MOD is not None else None
    if _NATIVE_MOD is not None and tasks_json is not None:
        prog_tuples = [_compiled_tuple(p) for p in programs]
        raw_list = json.loads(
            _NATIVE_MOD.eval_batch_rayon_json(
                prog_tuples,
                tasks_json,
                lrs,
                max_steps_override,
                max(1, int(workers)),
                bool(use_simd),
            )
        )
        for item in raw_list:
            item["per_task"] = {tid: td for tid, td in item["per_task"]}
        return raw_list

    return [
        native_eval_task_suite(p, tasks, lr_grid=lrs, fixed_lr=fixed_lr, max_steps_override=max_steps_override)
        for p in programs
    ]


def native_behavioral_probe(
    program: Any,
    probe: Any,
    *,
    check_scale_invariance: bool = True,
) -> dict[str, Any]:
    """Run deterministic 3-trajectory probe + optional 100x scale stability check."""
    if _NATIVE_MOD is not None:
        cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr = _compiled_tuple(program)
        return json.loads(
            _NATIVE_MOD.behavioral_probe_json(
                cb,
                nm,
                nv,
                nd,
                mr,
                vr,
                dr,
                mv,
                vv,
                dv,
                nr,
                int(program.total_nodes()),
                np.asarray(probe.init_x, dtype=np.float64).tolist(),
                [np.asarray(g, dtype=np.float64).tolist() for g in probe.small_grads],
                [np.asarray(g, dtype=np.float64).tolist() for g in probe.aniso_grads],
                [np.asarray(g, dtype=np.float64).tolist() for g in probe.osc_grads],
                np.asarray(probe.sym_grad, dtype=np.float64).tolist(),
                bool(check_scale_invariance),
            )
        )

    # Pure-Python fallback preserving V7 scale-invariance semantics
    pr = probe.probe(program)
    if not pr.valid:
        return {
            "valid": False,
            "behavioral_hash": "",
            "descriptor": [0.0, 0.0, 0.0, 0.0],
            "scale_stability": 0.0,
            "failure_reason": pr.failure_reason,
        }
    scale_stab = 1.0
    if check_scale_invariance:
        from amde.v6.ir import CandidateDivergenceError, OptimizerState, step_program

        high_g = np.asarray(probe.sym_grad, dtype=np.float64) * 100.0
        x = np.asarray(probe.init_x, dtype=np.float64).copy()
        st = OptimizerState.zeros_like(x)
        try:
            x, st, delta = step_program(program, st, high_g, x, lr=0.1)
            rms_d = float(np.sqrt(np.mean(delta * delta)))
            rms_g1 = float(np.sqrt(np.mean(probe.sym_grad * probe.sym_grad)))
            overshoot = min(100.0, rms_d / (rms_g1 * 10.0 + 1e-8))
            scale_stab = round(1.0 / (1.0 + 0.15 * overshoot), 4)
            step_program(program, st, high_g, x, lr=0.1)
        except (CandidateDivergenceError, ValueError, ArithmeticError):
            return {
                "valid": False,
                "behavioral_hash": "",
                "descriptor": [0.0, 0.0, 0.0, 0.0],
                "scale_stability": 0.0,
                "failure_reason": "Scale100xDivergence",
            }
    return {
        "valid": True,
        "behavioral_hash": pr.behavioral_hash,
        "descriptor": list(pr.descriptor),
        "scale_stability": scale_stab,
        "horizon_stability": 1.0,
        "aniso_equalization": 0.5,
        "failure_reason": None,
    }


def native_egraph_canonicalize(
    program: Any,
    *,
    max_iters: int = 4,
    max_eclasses: int = 512,
) -> tuple[Any, str]:
    """Canonicalize an AlgIRProgram via Rust EGraph when available, else Python fallback."""
    from amde.v6.ir import AlgIRProgram

    if _NATIVE_MOD is not None:
        prog_json = json.dumps(program.to_dict(), separators=(",", ":"))
        canon_str, e_hash = _NATIVE_MOD.egraph_canonicalize_program_json(
            prog_json, int(max_iters), int(max_eclasses)
        )
        canon_dict = json.loads(canon_str)
        canon_dict["metadata"] = dict(getattr(program, "metadata", {}))
        return AlgIRProgram.from_dict(canon_dict), str(e_hash)

    from amde.v6.egraph import canonicalize_program

    return canonicalize_program(program, max_iters=max_iters, max_eclasses=max_eclasses)


def native_screen_candidates_batch(
    programs: Sequence[Any],
    probe: Any,
    seen_egraph_hashes: set[str],
    seen_behavioral_hashes: set[str],
    *,
    check_scale_invariance: bool = True,
    max_iters: int = 4,
    max_eclasses: int = 512,
    workers: int = 4,
) -> dict[str, Any]:
    """Fused Rust Rayon batch E-Graph canonicalization + compile + BehavioralProbe + 18-D features.

    Avoids reconstructing Python AlgIRProgram dataclasses or compiling Python bytecode
    for rejected/unselected candidates. Pure-Python fallback matches exact output schema.
    """
    if not programs:
        return {
            "survivors": [],
            "algebraic_dups": 0,
            "probe_failures": 0,
            "scale_probe_rejections": 0,
            "behavioral_dups": 0,
        }

    if _NATIVE_MOD is not None and hasattr(_NATIVE_MOD, "screen_candidates_batch_json"):
        progs_json = json.dumps([p.to_dict() for p in programs], separators=(",", ":"))
        raw = _NATIVE_MOD.screen_candidates_batch_json(
            progs_json,
            np.asarray(probe.init_x, dtype=np.float64).tolist(),
            [np.asarray(g, dtype=np.float64).tolist() for g in probe.small_grads],
            [np.asarray(g, dtype=np.float64).tolist() for g in probe.aniso_grads],
            [np.asarray(g, dtype=np.float64).tolist() for g in probe.osc_grads],
            np.asarray(probe.sym_grad, dtype=np.float64).tolist(),
            list(seen_egraph_hashes),
            list(seen_behavioral_hashes),
            bool(check_scale_invariance),
            int(max_iters),
            int(max_eclasses),
            max(1, int(workers)),
        )
        return json.loads(raw)

    # Pure-Python fallback preserving exact schema
    from .discovery import extract_behavioral_features

    survivors: list[dict[str, Any]] = []
    batch_eh: set[str] = set()
    batch_bh: set[str] = set()
    algebraic_dups = 0
    probe_failures = 0
    scale_probe_rejections = 0
    behavioral_dups = 0

    for idx, prog in enumerate(programs):
        canon, e_hash = native_egraph_canonicalize(prog, max_iters=max_iters, max_eclasses=max_eclasses)
        if e_hash in seen_egraph_hashes or e_hash in batch_eh:
            algebraic_dups += 1
            continue
        pr = native_behavioral_probe(canon, probe, check_scale_invariance=check_scale_invariance)
        if not pr.get("valid", False):
            probe_failures += 1
            if str(pr.get("failure_reason", "")).startswith("Scale100x"):
                scale_probe_rejections += 1
            continue
        b_hash = str(pr.get("behavioral_hash", ""))
        if b_hash and (b_hash in seen_behavioral_hashes or b_hash in batch_bh):
            behavioral_dups += 1
            continue
        batch_eh.add(e_hash)
        if b_hash:
            batch_bh.add(b_hash)
        feats = extract_behavioral_features(canon, pr)
        survivors.append(
            {
                "orig_idx": idx,
                "canonical_json": json.dumps(canon.to_dict(), separators=(",", ":")),
                "egraph_hash": e_hash,
                "behavioral_hash": b_hash,
                "descriptor": list(pr.get("descriptor", [0.0, 0.0, 0.0, 0.0])),
                "scale_stability": float(pr.get("scale_stability", 1.0)),
                "horizon_stability": float(pr.get("horizon_stability", 1.0)),
                "aniso_equalization": float(pr.get("aniso_equalization", 0.5)),
                "features": feats.tolist(),
                "total_nodes": int(canon.total_nodes()),
                "_program": canon,
            }
        )

    return {
        "survivors": survivors,
        "algebraic_dups": algebraic_dups,
        "probe_failures": probe_failures,
        "scale_probe_rejections": scale_probe_rejections,
        "behavioral_dups": behavioral_dups,
    }


def native_eval_programs_json_batch(
    canon_progs_json: Sequence[str],
    tasks: Sequence[Any],
    *,
    lr_grid: Sequence[float] = (0.003, 0.01, 0.03, 0.1),
    fixed_lr: Optional[float] = None,
    max_steps_override: Optional[int] = None,
    workers: int = 4,
    use_simd: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate canonical program JSON strings directly in Rust Rayon (zero Python compile)."""
    if not canon_progs_json:
        return []
    lrs = [float(fixed_lr)] if fixed_lr is not None else [float(v) for v in lr_grid]
    tasks_json = serialize_task_suite_json(tasks) if _NATIVE_MOD is not None else None
    if (
        _NATIVE_MOD is not None
        and tasks_json is not None
        and hasattr(_NATIVE_MOD, "eval_programs_json_batch")
    ):
        raw_list = json.loads(
            _NATIVE_MOD.eval_programs_json_batch(
                list(canon_progs_json),
                tasks_json,
                lrs,
                max_steps_override,
                max(1, int(workers)),
                bool(use_simd),
            )
        )
        for item in raw_list:
            item["per_task"] = {tid: td for tid, td in item["per_task"]}
        return raw_list

    from amde.v6.ir import AlgIRProgram

    progs = [AlgIRProgram.from_dict(json.loads(s)) for s in canon_progs_json]
    return native_eval_batch(
        progs,
        tasks,
        lr_grid=lrs,
        fixed_lr=fixed_lr,
        max_steps_override=max_steps_override,
        workers=workers,
        use_simd=use_simd,
    )
