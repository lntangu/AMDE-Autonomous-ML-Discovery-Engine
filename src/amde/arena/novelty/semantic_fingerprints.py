"""Layer 2: Semantic / numerical behavioral probes for optimizer update rules."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from amde.v6.egraph import BehavioralProbe
from amde.v6.ir import AlgIRProgram, CandidateDivergenceError, OptimizerState, step_program
from ..artifacts.hashing import canonical_json_sha256


@dataclass(frozen=True)
class BehavioralFingerprint:
    valid: bool
    behavioral_hash: str
    probe_signature_sha256: str
    descriptor: tuple[float, float, float, float]
    delta_vector: tuple[float, ...]
    failure_reason: Optional[str] = None


def compute_behavioral_fingerprint(program: AlgIRProgram, *, dim: int = 8) -> BehavioralFingerprint:
    """Computes a multi-regime numerical behavioral fingerprint across probe trajectories."""
    probe = BehavioralProbe(dim=dim)
    res = probe.probe(program)
    if not res.valid:
        return BehavioralFingerprint(
            valid=False,
            behavioral_hash=res.behavioral_hash,
            probe_signature_sha256="",
            descriptor=res.descriptor,
            delta_vector=(),
            failure_reason=res.failure_reason or "probe_invalid",
        )

    rng = np.random.RandomState(777)
    probe_trajs = [
        ("small", [rng.randn(dim) * 0.05 for _ in range(4)]),
        ("aniso", [rng.randn(dim) * np.geomspace(0.02, 5.0, num=dim) for _ in range(4)]),
        ("correlated", [np.ones(dim) * 0.25 + rng.randn(dim) * 0.02 for _ in range(4)]),
    ]
    vec: list[float] = []
    try:
        for _label, grads in probe_trajs:
            x = np.ones(dim, dtype=np.float64) * 0.4
            st = OptimizerState.zeros_like(x)
            for g in grads:
                x, st, delta = step_program(program, st, g, x, lr=0.03)
                # Normalize scale robustly via signed log1p while preserving delta & state (m_t, v_t) transitions
                normed = np.sign(delta) * np.log1p(np.abs(delta))
                m_sig = float(np.mean(np.log1p(np.abs(st.m))))
                v_sig = float(np.mean(np.log1p(np.abs(st.v))))
                vec.extend(round(float(v), 6) for v in normed)
                vec.extend([round(m_sig, 6), round(v_sig, 6)])
    except (CandidateDivergenceError, Exception) as exc:
        return BehavioralFingerprint(
            valid=False,
            behavioral_hash=res.behavioral_hash,
            probe_signature_sha256="",
            descriptor=res.descriptor,
            delta_vector=(),
            failure_reason=f"fingerprint_step_error:{type(exc).__name__}",
        )

    sig_hash = canonical_json_sha256({"behavioral_hash": res.behavioral_hash, "vector": vec})
    return BehavioralFingerprint(
        valid=True,
        behavioral_hash=res.behavioral_hash,
        probe_signature_sha256=sig_hash,
        descriptor=res.descriptor,
        delta_vector=tuple(vec),
        failure_reason=None,
    )


def compare_fingerprints(a: BehavioralFingerprint, b: BehavioralFingerprint) -> dict[str, float]:
    """Computes behavioral similarity in [0, 1] using cosine + normalized L2 proximity."""
    if not a.valid or not b.valid or not a.delta_vector or len(a.delta_vector) != len(b.delta_vector):
        return {
            "exact_behavioral_hash_match": 1.0 if a.behavioral_hash and a.behavioral_hash == b.behavioral_hash else 0.0,
            "cosine_similarity": 0.0,
            "l2_distance": float("inf"),
            "behavioral_similarity": 0.0,
        }

    if a.behavioral_hash == b.behavioral_hash and a.probe_signature_sha256 == b.probe_signature_sha256:
        return {
            "exact_behavioral_hash_match": 1.0,
            "cosine_similarity": 1.0,
            "l2_distance": 0.0,
            "behavioral_similarity": 1.0,
        }

    va = np.asarray(a.delta_vector, dtype=np.float64)
    vb = np.asarray(b.delta_vector, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    cos = float(np.dot(va, vb) / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0
    l2 = float(np.linalg.norm(va - vb))
    rms = l2 / math.sqrt(len(va))
    # Bounded [0, 1] similarity combining directional alignment and magnitude closeness
    mag_prox = math.exp(-rms * 10.0)
    cos_pos = max(0.0, min(1.0, (cos + 1.0) * 0.5))
    sim = 0.5 * cos_pos + 0.5 * mag_prox
    return {
        "exact_behavioral_hash_match": 1.0 if a.behavioral_hash == b.behavioral_hash else 0.0,
        "cosine_similarity": round(cos, 6),
        "l2_distance": round(l2, 6),
        "behavioral_similarity": round(max(0.0, min(1.0, sim)), 6),
    }
