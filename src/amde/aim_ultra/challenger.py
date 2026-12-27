"""Diverse, split-isolated Challenger Environment (CHAL-001) for AIM ULTRA.

Replaces the 5-quadratic-only prototype with at least 5 genuinely distinct
landscape and fault mechanisms while preserving strict split isolation and
`OptimizationTaskSpec` / `ChallengerEnvironmentContract` compatibility:

1. `diagonal_quadratic`     — scaled/ill-conditioned separable quadratic
2. `anisotropic_coupled`    — rotated dense SPD Hessian with off-diagonal couplings
3. `rosenbrock_nonconvex`   — curved non-convex valley
4. `nonsmooth_huber_l1`     — piecewise-smooth Huber + L1 cusp subgradient
5. `noisy_stochastic_quad`  — deterministic pseudo-stochastic gradient noise per step/seed

Plus unseen OOD generator families (including coupled quartic, steep Huber-L1,
coupled Rosenbrock, heavy-noise coupled, and high-dim ill-conditioned).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import math
from typing import Any, Callable, Mapping, Sequence

_logger = logging.getLogger(__name__)

import numpy as np

from .contracts import (
    DataLeakageError,
    HoldoutAccessError,
    SplitRole,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
)
from .data import (
    OptimizationTaskSpec,
    _build_probe_fingerprint,
    _quad_grad,
    _quad_loss,
    _rosenbrock_grad,
    _rosenbrock_loss,
    check_family_separation,
    fingerprint_generator,
)
from .interfaces import ChallengerTaskSpec
from .ir import make_adam_like_program, make_momentum_program, rollout_program

LANDSCAPE_FAMILIES: tuple[str, ...] = (
    "diagonal_quadratic",
    "anisotropic_coupled",
    "rosenbrock_nonconvex",
    "nonsmooth_huber_l1",
    "noisy_stochastic_quad",
)

SUPPORTED_LANDSCAPE_KINDS: tuple[str, ...] = (
    "diagonal_quadratic",
    "anisotropic_coupled",
    "rosenbrock_nonconvex",
    "nonsmooth_huber_l1",
    "noisy_stochastic_quad",
    "noisy_coupled_quad",
    "anisotropic_quartic",
)


@dataclass(frozen=True)
class DiverseTaskSpec(OptimizationTaskSpec):
    """OptimizationTaskSpec enriched with challenger scheduling, target, and diversity metadata."""

    lr: float = 0.02
    steps: int = 20
    target_loss: float = 0.0
    landscape_kind: str = "diagonal_quadratic"
    solvable_by_reference: bool = True
    diversity_score: float = 1.0
    stepping_stone_parent_id: str | None = None

    @property
    def family(self) -> str:
        return self.generator_family

    @property
    def dim(self) -> int:
        return int(self.x0.size)

    @property
    def fingerprint(self) -> str:
        return self.task_fingerprint_sha256()


@dataclass(frozen=True)
class _FamilyTemplate:
    family: str
    landscape_kind: str
    dim: int
    cond: float
    shift_scale: float
    default_lr: float
    default_steps: int
    aux_param: float = 0.0  # b for rosenbrock, l1_weight for huber_l1, noise_std for noisy_quad


_TRAIN_TEMPLATES: tuple[_FamilyTemplate, ...] = (
    _FamilyTemplate("diagonal_quadratic", "diagonal_quadratic", dim=8, cond=18.0, shift_scale=0.8, default_lr=0.04, default_steps=20),
    _FamilyTemplate("anisotropic_coupled", "anisotropic_coupled", dim=8, cond=24.0, shift_scale=0.7, default_lr=0.03, default_steps=24),
    _FamilyTemplate("rosenbrock_nonconvex", "rosenbrock_nonconvex", dim=6, cond=10.0, shift_scale=0.25, default_lr=0.015, default_steps=28, aux_param=10.0),
    _FamilyTemplate("nonsmooth_huber_l1", "nonsmooth_huber_l1", dim=8, cond=8.0, shift_scale=0.5, default_lr=0.04, default_steps=24, aux_param=0.12),
    _FamilyTemplate("noisy_stochastic_quad", "noisy_stochastic_quad", dim=8, cond=16.0, shift_scale=0.8, default_lr=0.03, default_steps=24, aux_param=0.10),
)

_VALIDATION_TEMPLATES: tuple[_FamilyTemplate, ...] = (
    _FamilyTemplate("val_diagonal_quadratic", "diagonal_quadratic", dim=10, cond=28.0, shift_scale=1.1, default_lr=0.03, default_steps=20),
    _FamilyTemplate("val_anisotropic_coupled", "anisotropic_coupled", dim=10, cond=32.0, shift_scale=0.9, default_lr=0.025, default_steps=24),
    _FamilyTemplate("val_rosenbrock_nonconvex", "rosenbrock_nonconvex", dim=8, cond=14.0, shift_scale=0.25, default_lr=0.012, default_steps=28, aux_param=14.0),
    _FamilyTemplate("val_nonsmooth_huber_l1", "nonsmooth_huber_l1", dim=10, cond=12.0, shift_scale=0.6, default_lr=0.035, default_steps=24, aux_param=0.15),
    _FamilyTemplate("val_noisy_stochastic_quad", "noisy_stochastic_quad", dim=10, cond=22.0, shift_scale=0.9, default_lr=0.025, default_steps=24, aux_param=0.14),
)

_OOD_HOLDOUT_TEMPLATES: tuple[_FamilyTemplate, ...] = (
    _FamilyTemplate("ood_high_dim_ill_cond", "diagonal_quadratic", dim=16, cond=64.0, shift_scale=1.6, default_lr=0.015, default_steps=24),
    _FamilyTemplate("ood_anisotropic_quartic", "anisotropic_quartic", dim=10, cond=12.0, shift_scale=0.5, default_lr=0.02, default_steps=24, aux_param=0.25),
    _FamilyTemplate("ood_coupled_rosenbrock", "rosenbrock_nonconvex", dim=10, cond=22.0, shift_scale=0.25, default_lr=0.008, default_steps=32, aux_param=22.0),
    _FamilyTemplate("ood_steep_huber_l1", "nonsmooth_huber_l1", dim=12, cond=20.0, shift_scale=0.8, default_lr=0.025, default_steps=28, aux_param=0.20),
    _FamilyTemplate("ood_heavy_noise_coupled", "noisy_coupled_quad", dim=12, cond=36.0, shift_scale=1.1, default_lr=0.018, default_steps=28, aux_param=0.18),
)


# ---------------------------------------------------------------------------
# Pure landscape objective & gradient kernels (deterministic, stateless)
# ---------------------------------------------------------------------------


def _coupled_quad_loss(x: np.ndarray, hessian: np.ndarray, target: np.ndarray) -> float:
    diff = x - target
    return float(0.5 * float(diff @ (hessian @ diff)))


def _coupled_quad_grad(x: np.ndarray, hessian: np.ndarray, target: np.ndarray) -> np.ndarray:
    return hessian @ (x - target)


def _huber_l1_loss(
    x: np.ndarray,
    weights: np.ndarray,
    target: np.ndarray,
    delta: float,
    l1_weight: float,
) -> float:
    r = x - target
    a = np.abs(r)
    quad = 0.5 * r * r
    lin = delta * (a - 0.5 * delta)
    huber_terms = weights * np.where(a <= delta, quad, lin)
    return float(np.sum(huber_terms) + l1_weight * np.sum(a))


def _huber_l1_grad(
    x: np.ndarray,
    weights: np.ndarray,
    target: np.ndarray,
    delta: float,
    l1_weight: float,
) -> np.ndarray:
    r = x - target
    return weights * np.clip(r, -delta, delta) + l1_weight * np.sign(r)


def _pseudo_stochastic_noise(x: np.ndarray, seed: int, noise_std: float) -> np.ndarray:
    """Stateless, deterministic pseudo-stochastic Gaussian gradient perturbation keyed by (seed, x)."""
    if noise_std <= 0.0:
        return np.zeros_like(x)
    x_c = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    # Normalize -0.0 to +0.0 for cross-platform bit stability.
    x_c = np.where(x_c == 0.0, 0.0, x_c)
    seed_bytes = int(seed).to_bytes(8, "little", signed=True)
    digest = hashlib.blake2b(seed_bytes + x_c.tobytes(order="C"), digest_size=8).digest()
    step_seed = int.from_bytes(digest, "little")
    rng = np.random.default_rng(step_seed)
    return noise_std * rng.normal(0.0, 1.0, size=x_c.shape)


def _noisy_quad_loss(x: np.ndarray, weights: np.ndarray, target: np.ndarray) -> float:
    return _quad_loss(x, weights, target)


def _noisy_quad_grad(
    x: np.ndarray,
    weights: np.ndarray,
    target: np.ndarray,
    seed: int,
    noise_std: float,
) -> np.ndarray:
    return _quad_grad(x, weights, target) + _pseudo_stochastic_noise(x, seed, noise_std)


def _noisy_coupled_grad(
    x: np.ndarray,
    hessian: np.ndarray,
    target: np.ndarray,
    seed: int,
    noise_std: float,
) -> np.ndarray:
    return _coupled_quad_grad(x, hessian, target) + _pseudo_stochastic_noise(x, seed, noise_std)


def _coupled_quartic_loss(
    x: np.ndarray,
    rot: np.ndarray,
    weights: np.ndarray,
    target: np.ndarray,
    quad_stab: float,
) -> float:
    z = rot @ (x - target)
    return float(0.25 * np.sum(weights * (z**4)) + 0.5 * quad_stab * np.sum(z * z))


def _coupled_quartic_grad(
    x: np.ndarray,
    rot: np.ndarray,
    weights: np.ndarray,
    target: np.ndarray,
    quad_stab: float,
) -> np.ndarray:
    z = rot @ (x - target)
    gz = weights * (z**3) + quad_stab * z
    return rot.T @ gz


def reconstruct_diverse_landscape(
    landscape_kind: str,
    *,
    dim: int,
    seed: int,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Deterministically reconstruct a diverse landscape objective + gradient from pure spec fields.

    Shared by `DiverseChallengerEnv`, `IndependentVerificationAuthority`, and the
    isolated worker subprocess so verification replays the ACTUAL task landscape
    rather than a dummy isotropic quadratic.
    """
    if landscape_kind not in SUPPORTED_LANDSCAPE_KINDS:
        raise ValueError(f"Unknown landscape_kind: {landscape_kind!r}")
    dim_i = require_int_not_bool(dim, "dim", min_value=1, max_value=256)
    seed_i = require_int_not_bool(seed, "seed")
    abs_seed = abs(int(seed_i))
    rng = np.random.default_rng(abs_seed + 17)
    cond_eff = require_finite_float(params.get("cond", 4.0), "cond", min_value=1.0, max_value=1e6)
    shift_scale = require_finite_float(params.get("shift_scale", 0.5), "shift_scale", min_value=0.0, max_value=1e4)

    if landscape_kind == "diagonal_quadratic":
        weights = np.geomspace(1.0, cond_eff, dim_i)
        target = rng.normal(0.0, shift_scale, size=dim_i)
        x0_ref = rng.normal(1.5, 0.5, size=dim_i)
        return {
            "loss_fn": lambda x, w=weights, t=target: _quad_loss(x, w, t),
            "grad_fn": lambda x, w=weights, t=target: _quad_grad(x, w, t),
            "x0_ref": x0_ref,
            "gen_fn_ref": _quad_loss,
        }
    if landscape_kind == "anisotropic_coupled":
        rot = _seeded_orthogonal_matrix(dim_i, rng)
        eigs = np.geomspace(1.0, cond_eff, dim_i)
        hessian = (rot * eigs[None, :]) @ rot.T
        hessian = 0.5 * (hessian + hessian.T)
        target = rng.normal(0.0, shift_scale, size=dim_i)
        x0_ref = rng.normal(1.4, 0.45, size=dim_i)
        return {
            "loss_fn": lambda x, h=hessian, t=target: _coupled_quad_loss(x, h, t),
            "grad_fn": lambda x, h=hessian, t=target: _coupled_quad_grad(x, h, t),
            "x0_ref": x0_ref,
            "gen_fn_ref": _coupled_quad_loss,
        }
    if landscape_kind == "rosenbrock_nonconvex":
        b_eff = require_finite_float(params.get("b", 10.0), "b", min_value=0.1, max_value=1e5)
        x0_ref = np.clip(rng.normal(0.15, 0.22, size=dim_i), -0.8, 0.8)
        return {
            "loss_fn": lambda x, bv=b_eff: _rosenbrock_loss(x, bv),
            "grad_fn": lambda x, bv=b_eff: _rosenbrock_grad(x, bv),
            "x0_ref": x0_ref,
            "gen_fn_ref": _rosenbrock_loss,
        }
    if landscape_kind == "nonsmooth_huber_l1":
        weights = np.geomspace(1.0, cond_eff, dim_i)
        target = rng.normal(0.0, shift_scale, size=dim_i)
        x0_ref = rng.normal(1.3, 0.5, size=dim_i)
        delta = require_finite_float(params.get("delta", 0.45), "delta", min_value=1e-6, max_value=1e4)
        l1_w = require_finite_float(params.get("l1_weight", 0.1), "l1_weight", min_value=0.0, max_value=1e4)
        return {
            "loss_fn": lambda x, w=weights, t=target, d=delta, l1=l1_w: _huber_l1_loss(x, w, t, d, l1),
            "grad_fn": lambda x, w=weights, t=target, d=delta, l1=l1_w: _huber_l1_grad(x, w, t, d, l1),
            "x0_ref": x0_ref,
            "gen_fn_ref": _huber_l1_loss,
        }
    if landscape_kind == "noisy_stochastic_quad":
        weights = np.geomspace(1.0, cond_eff, dim_i)
        target = rng.normal(0.0, shift_scale, size=dim_i)
        x0_ref = rng.normal(1.5, 0.5, size=dim_i)
        noise_std = require_finite_float(params.get("noise_std", 0.1), "noise_std", min_value=0.0, max_value=1e3)
        return {
            "loss_fn": lambda x, w=weights, t=target: _noisy_quad_loss(x, w, t),
            "grad_fn": lambda x, w=weights, t=target, sd=abs_seed, ns=noise_std: _noisy_quad_grad(x, w, t, sd, ns),
            "x0_ref": x0_ref,
            "gen_fn_ref": _noisy_quad_grad,
        }
    if landscape_kind == "noisy_coupled_quad":
        rot = _seeded_orthogonal_matrix(dim_i, rng)
        eigs = np.geomspace(1.0, cond_eff, dim_i)
        hessian = (rot * eigs[None, :]) @ rot.T
        hessian = 0.5 * (hessian + hessian.T)
        target = rng.normal(0.0, shift_scale, size=dim_i)
        x0_ref = rng.normal(1.4, 0.45, size=dim_i)
        noise_std = require_finite_float(params.get("noise_std", 0.1), "noise_std", min_value=0.0, max_value=1e3)
        return {
            "loss_fn": lambda x, h=hessian, t=target: _coupled_quad_loss(x, h, t),
            "grad_fn": lambda x, h=hessian, t=target, sd=abs_seed, ns=noise_std: _noisy_coupled_grad(x, h, t, sd, ns),
            "x0_ref": x0_ref,
            "gen_fn_ref": _noisy_coupled_grad,
        }
    # anisotropic_quartic
    rot = _seeded_orthogonal_matrix(dim_i, rng)
    weights = np.geomspace(1.0, cond_eff, dim_i)
    target = rng.normal(0.0, shift_scale, size=dim_i)
    x0_ref = rng.normal(0.9, 0.25, size=dim_i)
    quad_stab = require_finite_float(params.get("quad_stab", 0.25), "quad_stab", min_value=0.0, max_value=1e4)
    return {
        "loss_fn": lambda x, r=rot, w=weights, t=target, qs=quad_stab: _coupled_quartic_loss(x, r, w, t, qs),
        "grad_fn": lambda x, r=rot, w=weights, t=target, qs=quad_stab: _coupled_quartic_grad(x, r, w, t, qs),
        "x0_ref": x0_ref,
        "gen_fn_ref": _coupled_quartic_loss,
    }


def _seeded_orthogonal_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    mat = rng.normal(0.0, 1.0, size=(dim, dim))
    q, r = np.linalg.qr(mat)
    diag_sign = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return q * diag_sign[None, :]


# ---------------------------------------------------------------------------
# DiverseChallengerEnv (CHAL-001)
# ---------------------------------------------------------------------------


class DiverseChallengerEnv:
    """Split-isolated, diverse-landscape Challenger Environment implementing `ChallengerEnvironmentContract`.

    Enforces:
    - At least 5 genuinely distinct landscape/fault mechanisms (`LANDSCAPE_FAMILIES`).
    - Disjoint generator families across `TRAIN`, `VALIDATION`, and `OOD_GENERATOR_HOLDOUT`.
    - Strict refusal of `SplitRole.SEALED_HOLDOUT` (`HoldoutAccessError`).
    - Stepping-stone mutation guided by `frontier_summary` + reference solvability verification
      + mechanism-diversity scoring.
    """

    def __init__(self) -> None:
        self._train_templates: tuple[_FamilyTemplate, ...] = _TRAIN_TEMPLATES
        self._val_templates: tuple[_FamilyTemplate, ...] = _VALIDATION_TEMPLATES
        self._ood_templates: tuple[_FamilyTemplate, ...] = _OOD_HOLDOUT_TEMPLATES

        self._train_families: frozenset[str] = frozenset(t.family for t in self._train_templates)
        self._validation_families: frozenset[str] = frozenset(t.family for t in self._val_templates)
        self._holdout_families: frozenset[str] = frozenset(t.family for t in self._ood_templates)

        # Fail closed if any family name overlaps across splits.
        check_family_separation(
            sorted(self._train_families | self._validation_families),
            sorted(self._holdout_families),
            raise_on_leakage=True,
        )
        if self._train_families & self._validation_families:
            overlap = sorted(self._train_families & self._validation_families)
            raise DataLeakageError(f"Generator-family overlap between train and validation: {overlap}")

        self._emitted_history: list[str] = []
        self._emitted_mechanisms: list[str] = []

    @property
    def train_families(self) -> frozenset[str]:
        return self._train_families

    @property
    def validation_families(self) -> frozenset[str]:
        return self._validation_families

    @property
    def holdout_families(self) -> frozenset[str]:
        return self._holdout_families

    @property
    def landscape_families(self) -> tuple[str, ...]:
        return LANDSCAPE_FAMILIES

    def _pool_for_split(self, split_role: SplitRole) -> tuple[_FamilyTemplate, ...]:
        if not isinstance(split_role, SplitRole):
            split_role = SplitRole(split_role)
        if split_role == SplitRole.SEALED_HOLDOUT:
            raise HoldoutAccessError(
                "DiverseChallengerEnv strictly refuses SEALED_HOLDOUT generation or writes to prevent holdout leakage"
            )
        if split_role in (SplitRole.TRAIN, SplitRole.DEVELOPMENT):
            return self._train_templates
        if split_role == SplitRole.VALIDATION:
            return self._val_templates
        if split_role == SplitRole.OOD_GENERATOR_HOLDOUT:
            return self._ood_templates
        raise ValueError(f"Unsupported split_role for DiverseChallengerEnv: {split_role!r}")

    def _build_task_from_template(
        self,
        tmpl: _FamilyTemplate,
        *,
        task_id: str,
        split_role: SplitRole,
        seed: int,
        difficulty_scale: float = 1.0,
        stepping_stone_parent_id: str | None = None,
    ) -> DiverseTaskSpec:
        require_non_empty_str(task_id, "task_id")
        require_int_not_bool(seed, "seed")
        diff_scale = require_finite_float(difficulty_scale, "difficulty_scale", min_value=0.5, max_value=2.0)

        dim = tmpl.dim
        # Seed-dependent condition/parameter jitter for genuine task-level diversity.
        jitter = 0.85 + 0.30 * ((abs(int(seed)) % 13) / 12.0)
        cond_eff = round(max(2.0, tmpl.cond * jitter * diff_scale), 4)
        shift_scale = round(tmpl.shift_scale, 4)

        kind = tmpl.landscape_kind
        lf: Callable[[np.ndarray], float]
        gf: Callable[[np.ndarray], np.ndarray]
        params: dict[str, Any]
        gen_fn_ref: Callable[..., Any]

        if kind == "diagonal_quadratic":
            params = {
                "dim": dim,
                "cond": cond_eff,
                "shift_scale": shift_scale,
                "landscape_kind": kind,
            }
            lr_eff = min(tmpl.default_lr, 0.45 / max(1.0, cond_eff * 0.25))
        elif kind == "anisotropic_coupled":
            params = {
                "dim": dim,
                "cond": cond_eff,
                "shift_scale": shift_scale,
                "landscape_kind": kind,
                "coupled_off_diagonal": True,
            }
            lr_eff = min(tmpl.default_lr, 0.45 / max(1.0, cond_eff * 0.25))
        elif kind == "rosenbrock_nonconvex":
            b_eff = round(max(4.0, tmpl.aux_param * jitter * math.sqrt(diff_scale)), 4)
            params = {
                "dim": dim,
                "cond": cond_eff,
                "shift_scale": shift_scale,
                "b": b_eff,
                "landscape_kind": kind,
                "nonconvex": True,
            }
            lr_eff = min(tmpl.default_lr, 0.08 / max(4.0, b_eff))
        elif kind == "nonsmooth_huber_l1":
            delta = 0.45
            l1_w = round(max(0.03, tmpl.aux_param * (0.9 + 0.2 * ((abs(int(seed)) % 7) / 6.0))), 4)
            params = {
                "dim": dim,
                "cond": cond_eff,
                "shift_scale": shift_scale,
                "delta": delta,
                "l1_weight": l1_w,
                "landscape_kind": kind,
                "nonsmooth_cusp": True,
            }
            lr_eff = min(tmpl.default_lr, 0.35 / max(1.0, cond_eff * 0.25))
        elif kind == "noisy_stochastic_quad":
            noise_std = round(max(0.02, tmpl.aux_param * jitter), 4)
            params = {
                "dim": dim,
                "cond": cond_eff,
                "shift_scale": shift_scale,
                "noise_std": noise_std,
                "landscape_kind": kind,
                "stochastic_gradient": True,
            }
            lr_eff = min(tmpl.default_lr, 0.40 / max(1.0, cond_eff * 0.25))
        elif kind == "noisy_coupled_quad":
            noise_std = round(max(0.02, tmpl.aux_param * jitter), 4)
            params = {
                "dim": dim,
                "cond": cond_eff,
                "shift_scale": shift_scale,
                "noise_std": noise_std,
                "landscape_kind": kind,
                "coupled_off_diagonal": True,
                "stochastic_gradient": True,
            }
            lr_eff = min(tmpl.default_lr, 0.35 / max(1.0, cond_eff * 0.25))
        elif kind == "anisotropic_quartic":
            quad_stab = round(float(tmpl.aux_param), 4)
            params = {
                "dim": dim,
                "cond": cond_eff,
                "shift_scale": shift_scale,
                "quad_stab": quad_stab,
                "landscape_kind": kind,
                "quartic": True,
            }
            lr_eff = min(tmpl.default_lr, 0.02)
        else:
            raise ValueError(f"Unknown landscape_kind: {kind!r}")

        built = reconstruct_diverse_landscape(kind, dim=dim, seed=abs(int(seed)), params=params)
        lf = built["loss_fn"]
        gf = built["grad_fn"]
        x0 = built["x0_ref"]
        gen_fn_ref = built["gen_fn_ref"]

        lr_eff = round(max(0.002, lr_eff), 6)
        gfp = fingerprint_generator(gen_fn_ref, family_id=tmpl.family, seed=abs(int(seed)), params=params)
        pfp = _build_probe_fingerprint(task_id, tmpl.family, split_role, x0, lf, gf, abs(int(seed)), gfp)

        base_task = OptimizationTaskSpec(
            task_id=task_id,
            generator_family=tmpl.family,
            split_role=split_role,
            x0=x0,
            loss_fn=lf,
            grad_fn=gf,
            seed=abs(int(seed)),
            params=params,
            generator_fp=gfp,
            probe_fingerprint=pfp,
            optimal_loss=0.0,
        )
        init_loss = float(lf(x0))
        solvable = self.verify_solvable_by_reference(base_task, steps=tmpl.default_steps, lr=lr_eff)
        target_loss = round(max(1e-9, init_loss * 0.5), 8)
        diversity = self.compute_mechanism_diversity(
            tmpl.family,
            landscape_kind=kind,
            params=params,
        )
        return DiverseTaskSpec(
            task_id=task_id,
            generator_family=tmpl.family,
            split_role=split_role,
            x0=x0,
            loss_fn=lf,
            grad_fn=gf,
            seed=abs(int(seed)),
            params=params,
            generator_fp=gfp,
            probe_fingerprint=pfp,
            optimal_loss=0.0,
            lr=lr_eff,
            steps=tmpl.default_steps,
            target_loss=target_loss,
            landscape_kind=kind,
            solvable_by_reference=solvable,
            diversity_score=diversity,
            stepping_stone_parent_id=stepping_stone_parent_id,
        )

    def verify_solvable_by_reference(
        self,
        task: OptimizationTaskSpec,
        *,
        steps: int | None = None,
        lr: float | None = None,
    ) -> bool:
        """Independently check task solvability using reference baseline optimizers."""
        eff_steps = steps if steps is not None else getattr(task, "steps", 16)
        eff_lr = lr if lr is not None else getattr(task, "lr", 0.02)
        for ref_prog in (make_momentum_program(beta=0.5), make_adam_like_program(beta1=0.9, beta2=0.999)):
            try:
                ro = rollout_program(
                    ref_prog,
                    task.x0,
                    task.grad_fn,
                    task.loss_fn,
                    steps=int(eff_steps),
                    lr=float(eff_lr),
                )
                if math.isfinite(ro["final_loss"]) and ro["final_loss"] < ro["initial_loss"] * 0.99:
                    return True
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                _logger.debug("Reference solver diverged on %s: %s", task.task_id, exc)
                continue
            except Exception as exc:
                _logger.warning("Unexpected error in reference solver on %s: %s", task.task_id, exc)
                continue
        return False

    def compute_mechanism_diversity(
        self,
        family: str,
        *,
        landscape_kind: str,
        params: Mapping[str, Any],
        archive_summary: Sequence[str] | Mapping[str, Any] | None = None,
    ) -> float:
        """Compute bounded [0, 1] novelty score for landscape mechanism, family, and parameter regime."""
        archive_fams: list[str] = []
        if isinstance(archive_summary, Mapping):
            raw_cov = archive_summary.get("covered_families", [])
            if isinstance(raw_cov, Sequence) and not isinstance(raw_cov, (str, bytes)):
                archive_fams.extend(str(x) for x in raw_cov)
        elif archive_summary is not None:
            archive_fams.extend(str(x) for x in archive_summary)

        fam_seen = self._emitted_history.count(family) + archive_fams.count(family)
        mech_seen = self._emitted_mechanisms.count(landscape_kind)

        fam_novelty = 1.0 / (1.0 + fam_seen)
        mech_novelty = 1.0 / (1.0 + 0.5 * mech_seen)
        cond_val = float(params.get("cond", 1.0))
        dim_val = float(params.get("dim", 8))
        param_spread = min(0.25, 0.12 * math.log10(max(1.0, cond_val)) + 0.05 * math.log2(max(2.0, dim_val)) / 4.0)
        score = 0.45 * fam_novelty + 0.35 * mech_novelty + param_spread
        return round(max(0.0, min(1.0, score)), 6)

    def _select_stepping_stone_template(
        self,
        pool: tuple[_FamilyTemplate, ...],
        frontier_summary: Mapping[str, Any],
        *,
        seed: int,
        family_index: int | None = None,
        family: str | None = None,
    ) -> tuple[_FamilyTemplate, float]:
        if family is not None:
            for tmpl in pool:
                if tmpl.family == family:
                    return tmpl, 1.0
            raise ValueError(f"Unknown family {family!r} for split pool {[t.family for t in pool]}")
        if family_index is not None:
            return pool[int(family_index) % len(pool)], 1.0

        weak = frontier_summary.get("weak_families") or ()
        covered = set(frontier_summary.get("covered_families") or ())
        diff_raw = frontier_summary.get("difficulty_scale", 1.0)
        try:
            diff_scale = max(0.75, min(1.5, float(diff_raw)))
        except (TypeError, ValueError):
            diff_scale = 1.0

        weak_matches = [t for t in pool if t.family in weak or t.landscape_kind in weak]
        unseen_matches = [t for t in pool if t.family not in covered and t.family not in self._emitted_history]
        candidates = weak_matches or unseen_matches or list(pool)
        chosen = candidates[abs(int(seed)) % len(candidates)]
        return chosen, diff_scale

    def propose_task_family(self, frontier_summary: Mapping[str, Any], *, seed: int) -> ChallengerTaskSpec:
        """Protocol method (`ChallengerEnvironmentContract`): stepping-stone proposal on TRAIN only."""
        spec, _ = self.emit_task(frontier_summary, seed=seed, split_role=SplitRole.TRAIN)
        return spec

    def emit_task(
        self,
        frontier_summary: Mapping[str, Any],
        *,
        seed: int,
        split_role: SplitRole = SplitRole.TRAIN,
        family_index: int | None = None,
        family: str | None = None,
    ) -> tuple[ChallengerTaskSpec, DiverseTaskSpec]:
        """Emit a validated, split-isolated task and its `ChallengerTaskSpec` descriptor."""
        pool = self._pool_for_split(split_role)
        tmpl, diff_scale = self._select_stepping_stone_template(
            pool,
            frontier_summary,
            seed=seed,
            family_index=family_index,
            family=family,
        )
        parent_id = frontier_summary.get("best_task_id")
        parent_str = str(parent_id) if parent_id is not None else None
        task_id = f"chal_{split_role.value.lower()}_{tmpl.family}_s{seed}"
        task = self._build_task_from_template(
            tmpl,
            task_id=task_id,
            split_role=split_role,
            seed=int(seed),
            difficulty_scale=diff_scale,
            stepping_stone_parent_id=parent_str,
        )
        diversity = self.compute_mechanism_diversity(
            tmpl.family,
            landscape_kind=tmpl.landscape_kind,
            params=task.params,
            archive_summary=frontier_summary,
        )
        self._emitted_history.append(tmpl.family)
        self._emitted_mechanisms.append(tmpl.landscape_kind)

        chal_spec = ChallengerTaskSpec(
            task_id=task_id,
            generator_family=tmpl.family,
            solvable_by_reference=task.solvable_by_reference,
            diversity_score=diversity,
            stepping_stone_parent_id=parent_str,
        )
        return chal_spec, task

    def build_suite(
        self,
        split_role: SplitRole,
        *,
        seed: int = 42,
        count_per_family: int = 1,
    ) -> list[DiverseTaskSpec]:
        """Build a deterministic, split-isolated suite across all families in `split_role`."""
        pool = self._pool_for_split(split_role)
        base_seed = require_int_not_bool(seed, "seed", min_value=0)
        count = require_int_not_bool(count_per_family, "count_per_family", min_value=1, max_value=50)

        suite: list[DiverseTaskSpec] = []
        for fam_idx, tmpl in enumerate(pool):
            for k in range(count):
                task_seed = base_seed + fam_idx * 1009 + k * 97
                task_id = f"suite_{split_role.value.lower()}_{tmpl.family}_{k}_s{task_seed}"
                task = self._build_task_from_template(
                    tmpl,
                    task_id=task_id,
                    split_role=split_role,
                    seed=task_seed,
                    difficulty_scale=1.0,
                )
                suite.append(task)
        return suite


__all__ = [
    "DiverseChallengerEnv",
    "DiverseTaskSpec",
    "LANDSCAPE_FAMILIES",
]
