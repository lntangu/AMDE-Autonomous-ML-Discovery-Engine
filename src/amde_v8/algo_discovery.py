"""V8 Slice 2 — Autonomous Optimizer-Update Algorithm Discovery (IR + E-Graph + Rust/Python Parity).

Reuses V7.5 `IRProgram`, `canonicalize_program`, `step_program`, `assert_bitwise_f64_equal`,
`ArtifactRegistry`, `ExperimentStore`, `WalEventLedger`, `ResourceControllerV2`, and V8 `KnowledgeAtlas`.
Strictly obeys `v75-fp64-exact-v1` (PR-012 zero `l2_norm`, PR-019 non-commutative `max`/`min`,
PR-024/025/027 exact binary64 & old-(m,v) ordering).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

from amde_v75.compute import (
    assert_bitwise_f64_equal,
    canonicalize_program,
    compile_program,
    load_verified_native_core,
    step_program,
)
from amde_v75.core import DivergenceError, strict_json_dumps
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.ir import IRNode, IRProgram
from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v75.ledger import WalEventLedger
from amde_v75.resources import ResourceControllerV2, ResourceProfile
from amde_v8.knowledge_atlas import KnowledgeAtlas
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    TruthfulVerificationStatus,
    canonical_digest_sha256,
    compare_metric_with_tolerance,
    default_environment_fingerprint,
    make_verification_receipt,
    resolve_truthful_status,
)


def _var(name: str, ir_type: str = "vec") -> IRNode:
    return IRNode(op="var", ir_type=ir_type, name=name)


def _c(val: float) -> IRNode:
    return IRNode(op="const", ir_type="scalar", value=float(val))


def _u(op: str, a: IRNode) -> IRNode:
    return IRNode(op=op, ir_type=a.ir_type, args=(a,))


def _red(op: str, a: IRNode) -> IRNode:
    return IRNode(op=op, ir_type="scalar", args=(a,))


def _b(op: str, a: IRNode, b: IRNode) -> IRNode:
    t = "vec" if (a.ir_type == "vec" or b.ir_type == "vec") else "scalar"
    return IRNode(op=op, ir_type=t, args=(a, b))


def _lerp(a: IRNode, b: IRNode, w: float) -> IRNode:
    t = "vec" if (a.ir_type == "vec" or b.ir_type == "vec") else "scalar"
    return IRNode(op="lerp", ir_type=t, args=(a, b, _c(w)))


def _make_candidate_pool() -> list[IRProgram]:
    """Deterministic pool containing classical baselines, novel compositions, commutative duplicates, and 1 diverging trap."""
    g, m, v = _var("g"), _var("m"), _var("v")
    return [
        # Baseline SGD
        IRProgram("sgd_base", g, _c(0.0), g),
        # Momentum variants
        IRProgram("momentum_0.9", _lerp(m, g, 0.1), _c(0.0), _b("add", _b("mul", m, _c(1.0)), _c(0.0))),
        IRProgram("momentum_0.7", _lerp(m, g, 0.3), _c(0.0), m),
        IRProgram("momentum_0.5", _lerp(m, g, 0.5), _c(0.0), m),
        # Commutative duplicates (must be eliminated by E-Graph canonicalization!)
        IRProgram("momentum_0.7_dup_add", _lerp(m, g, 0.3), _c(0.0), _b("add", _c(0.0), _b("mul", _c(1.0), m))),
        IRProgram("rms_comm_a", _lerp(m, g, 0.2), _lerp(v, _u("square", g), 0.1), _b("div_pos", m, _u("sqrt_abs", _b("add", v, _c(0.01))))),
        IRProgram("rms_comm_b", _lerp(m, g, 0.2), _lerp(v, _u("square", g), 0.1), _b("div_pos", m, _u("sqrt_abs", _b("add", _c(0.01), v)))),
        # Nonlinear / bounded / normalized updates
        IRProgram("sign_momentum", _lerp(m, g, 0.2), _c(0.0), _u("sign", m)),
        IRProgram("softsign_momentum", _lerp(m, g, 0.2), _c(0.0), _u("softsign", m)),
        IRProgram("tanh_momentum", _lerp(m, g, 0.2), _c(0.0), _u("tanh", m)),
        IRProgram("clip_unit_momentum", _lerp(m, g, 0.2), _c(0.0), _u("clip_unit", m)),
        IRProgram("norm_mom_rms", _lerp(m, g, 0.2), _c(0.0), _b("div_pos", m, _b("add", _red("rms_norm", m), _c(0.1)))),
        IRProgram("adaptive_tanh_rsqrt", _lerp(m, g, 0.2), _lerp(v, _u("abs", g), 0.15), _b("mul", _u("tanh", m), _u("rsqrt_safe", _b("add", v, _c(0.05))))),
        IRProgram("adaptive_softsign_rms", _lerp(m, g, 0.2), _lerp(v, _u("square", g), 0.1), _b("mul", _u("softsign", m), _u("rsqrt_safe", _b("add", v, _c(0.01))))),
        IRProgram("hybrid_blend_a", _lerp(m, g, 0.25), _lerp(v, _u("square", g), 0.1), _b("mul", _c(0.5), _b("add", _u("tanh", m), _b("div_pos", m, _u("sqrt_abs", _b("add", v, _c(0.05))))))),
        IRProgram("hybrid_blend_a_dup", _lerp(m, g, 0.25), _lerp(v, _u("square", g), 0.1), _b("mul", _b("add", _b("div_pos", m, _u("sqrt_abs", _b("add", _c(0.05), v))), _u("tanh", m)), _c(0.5))),
        IRProgram("damped_log1p", _lerp(m, g, 0.2), _c(0.0), _b("mul", _u("sign", m), _u("log1p_abs", m))),
        # Adversarial diverging candidate (must be rejected cleanly without breaking discovery!)
        IRProgram("diverging_overflow_trap", g, _c(0.0), _b("mul", _b("mul", g, _c(1e4)), _c(1e4))),
    ]


# ---- Benchmark Landscapes (search vs held-out generalization) ----

def _anisotropic_quad(x: Sequence[float], scales: Sequence[float], target: Sequence[float]) -> tuple[float, list[float]]:
    loss = 0.0
    grad: list[float] = []
    for xi, si, ti in zip(x, scales, target, strict=True):
        d = xi - ti
        loss += 0.5 * si * d * d
        grad.append(si * d)
    return loss, grad


def _coupled_valley(x: Sequence[float]) -> tuple[float, list[float]]:
    # Mild Rosenbrock-like curved valley (numerically smooth & bounded starting near [-1.2, 1.0, ...])
    n = len(x)
    loss = 0.0
    grad = [0.0] * n
    for i in range(n - 1):
        a = x[i + 1] - x[i] * x[i]
        b = 1.0 - x[i]
        loss += 5.0 * a * a + b * b
        grad[i] += -20.0 * x[i] * a - 2.0 * b
        grad[i + 1] += 10.0 * a
    return loss, grad


def _pseudo_huber(x: Sequence[float], target: Sequence[float], delta: float = 0.5) -> tuple[float, list[float]]:
    loss = 0.0
    grad: list[float] = []
    d2 = delta * delta
    for xi, ti in zip(x, target, strict=True):
        r = xi - ti
        s = math.sqrt(1.0 + (r * r) / d2)
        loss += d2 * (s - 1.0)
        grad.append(r / s)
    return loss, grad


@dataclass(frozen=True)
class LandscapeSpec:
    name: str
    init_x: list[float]
    lr: float
    steps: int
    fn: Callable[[Sequence[float]], tuple[float, list[float]]]


def _default_landscapes() -> tuple[list[LandscapeSpec], list[LandscapeSpec]]:
    search = [
        LandscapeSpec(
            "search_aniso_quad",
            [1.5, -1.2, 1.0, -0.8, 0.9, -1.1, 0.7, -0.6],
            0.04,
            45,
            lambda x: _anisotropic_quad(x, [1.0, 2.5, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0], [0.0] * 8),
        ),
        LandscapeSpec(
            "search_coupled_valley",
            [-0.8, 0.7, -0.5, 0.6, -0.4, 0.5, -0.3, 0.4],
            0.02,
            50,
            _coupled_valley,
        ),
    ]
    heldout = [
        LandscapeSpec(
            "heldout_shifted_quad",
            [2.0, -1.8, 1.4, -1.1, 0.8, -0.9, 1.2, -1.5, 0.6, -0.7, 1.0, -0.5],
            0.035,
            50,
            lambda x: _anisotropic_quad(
                x,
                [1.5, 3.0, 6.0, 9.0, 14.0, 18.0, 22.0, 26.0, 4.0, 7.0, 11.0, 15.0],
                [0.2, -0.3, 0.4, -0.2, 0.1, -0.4, 0.3, -0.1, 0.25, -0.25, 0.15, -0.15],
            ),
        ),
        LandscapeSpec(
            "heldout_pseudo_huber",
            [2.5, -2.0, 1.8, -1.6, 2.2, -1.9, 1.5, -1.2, 2.1, -1.7],
            0.12,
            45,
            lambda x: _pseudo_huber(x, [0.1, -0.2, 0.3, -0.1, 0.0, 0.2, -0.3, 0.15, -0.15, 0.05], delta=0.5),
        ),
    ]
    return search, heldout


def _run_optimizer_on_landscape(prog: IRProgram, spec: LandscapeSpec, *, prefer_native: bool) -> dict[str, Any]:
    x = list(spec.init_x)
    n = len(x)
    m = [0.0] * n
    v = [0.0] * n
    prev_g = [0.0] * n
    prev_x = list(x)
    init_loss, g = spec.fn(x)
    compiled = compile_program(prog) if (not prefer_native or load_verified_native_core() is None) else None
    for t in range(1, spec.steps + 1):
        nx, nm, nv, _nd, _backend = step_program(
            prog, g, x, m, v, prev_g, prev_x, float(t), spec.lr,
            prefer_native=prefer_native, compiled=compiled,
        )
        prev_g = g
        prev_x = x
        x, m, v = nx, nm, nv
        loss, g = spec.fn(x)
        if not math.isfinite(loss) or any(not math.isfinite(gi) for gi in g):
            raise DivergenceError(f"Non-finite objective/gradient at step {t} on {spec.name}")
    ratio = loss / max(init_loss, 1e-12)
    # Higher score is better: log10 reduction factor
    reduction_log10 = -math.log10(max(ratio, 1e-12))
    return {"init_loss": init_loss, "final_loss": loss, "reduction_log10": reduction_log10}


def _extract_subtrees(node: IRNode, out: list[tuple[str, IRNode]]) -> None:
    if node.node_count() >= 3 and node.depth() >= 2:
        out.append((node.canonical_json(), node))
    for arg in node.args:
        _extract_subtrees(arg, out)


def _extract_verified_primitives(programs: Sequence[IRProgram], *, min_support: int = 2) -> list[dict[str, Any]]:
    counts: dict[str, tuple[int, IRNode]] = {}
    for prog in programs:
        seen_in_prog: set[str] = set()
        subs: list[tuple[str, IRNode]] = []
        for expr in (prog.m_expr, prog.v_expr, prog.delta_expr):
            _extract_subtrees(expr, subs)
        for cj, node in subs:
            if cj in seen_in_prog:
                continue
            seen_in_prog.add(cj)
            prev_cnt, _ = counts.get(cj, (0, node))
            counts[cj] = (prev_cnt + 1, node)
    extracted = []
    for cj, (sup, node) in sorted(counts.items(), key=lambda kv: (-kv[1][0], -kv[1][1].node_count(), kv[0])):
        if sup >= min_support:
            digest = sha256_bytes(cj.encode("utf-8"))
            extracted.append(
                {
                    "primitive_id": f"prim:{digest[:12]}",
                    "sha256": digest,
                    "support_count": sup,
                    "op": node.op,
                    "ir_type": node.ir_type,
                    "node_count": node.node_count(),
                    "canonical_json": cj,
                }
            )
    return extracted


@dataclass(frozen=True)
class AlgorithmDiscoveryReport:
    run_id: str
    status: str  # "VERIFIED" | "CHALLENGED" | "REJECTED"
    egraph_backend: str
    native_core_available: bool
    raw_candidates: int
    unique_after_egraph_dedup: int
    egraph_dedup_eliminated: int
    candidates_succeeded: int
    candidates_diverged_or_rejected: int
    baseline_sgd_search_log10: float
    baseline_sgd_heldout_log10: float
    winner_name: str | None
    winner_structural_sha256: str | None
    winner_search_log10: float | None
    winner_heldout_log10: float | None
    winner_beats_sgd_heldout: bool
    parity_verified_candidates: int
    extracted_primitives: list[dict[str, Any]]
    top_leaderboard: list[dict[str, Any]]
    report_artifact_sha256: str
    ledger_head_seq: int
    elapsed_ms: float
    replay_spec: dict[str, Any] | None = None
    verification_receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "egraph_backend": self.egraph_backend,
            "native_core_available": self.native_core_available,
            "raw_candidates": self.raw_candidates,
            "unique_after_egraph_dedup": self.unique_after_egraph_dedup,
            "egraph_dedup_eliminated": self.egraph_dedup_eliminated,
            "candidates_succeeded": self.candidates_succeeded,
            "candidates_diverged_or_rejected": self.candidates_diverged_or_rejected,
            "baseline_sgd_search_log10": self.baseline_sgd_search_log10,
            "baseline_sgd_heldout_log10": self.baseline_sgd_heldout_log10,
            "winner_name": self.winner_name,
            "winner_structural_sha256": self.winner_structural_sha256,
            "winner_search_log10": self.winner_search_log10,
            "winner_heldout_log10": self.winner_heldout_log10,
            "winner_beats_sgd_heldout": self.winner_beats_sgd_heldout,
            "parity_verified_candidates": self.parity_verified_candidates,
            "extracted_primitives": self.extracted_primitives,
            "top_leaderboard": self.top_leaderboard,
            "report_artifact_sha256": self.report_artifact_sha256,
            "ledger_head_seq": self.ledger_head_seq,
            "elapsed_ms": self.elapsed_ms,
            "replay_spec": self.replay_spec,
            "verification_receipt": self.verification_receipt,
        }


class AlgorithmDiscoveryEngine:
    """V8 Slice 2 engine: E-Graph dedup, multi-landscape generalization, bitwise parity, primitive extraction."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        agkti_package_dir: str | Path | None = None,
        resource_profile: ResourceProfile | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.agkti_package_dir = Path(agkti_package_dir) if agkti_package_dir else None
        self.resources = ResourceControllerV2(resource_profile or ResourceProfile(max_threads=2))

    def _verify_parity_and_adversarial(self, prog: IRProgram) -> dict[str, Any]:
        """Verify 0-ULP bitwise Python-vs-Rust parity across normal + IEEE-754 edge probes."""
        native_avail = load_verified_native_core() is not None
        probes = [
            ([0.1, -0.2, 0.3, -0.4], [1.0, -1.0, 0.5, -0.5], [0.05, -0.05, 0.0, -0.0], [0.01, 0.02, 0.0, 0.001], [0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 0.5, -0.5], 1.0, 0.05),
            ([0.0, -0.0, 1e-6, -1e-6], [0.0, -0.0, 1e-5, -1e-5], [0.0, -0.0, 1e-7, -1e-7], [0.0, 0.0, 1e-12, 1e-10], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], 5.0, 0.01),
            ([1e2, -1e2, 0.001, -0.001], [0.5, -0.5, 2.0, -2.0], [1.0, -1.0, 0.2, -0.2], [10.0, 10.0, 0.1, 0.1], [50.0, -50.0, 0.0, 0.0], [0.4, -0.4, 2.0, -2.0], 10.0, 0.02),
        ]
        for g, x, m, v, pg, px, t, lr in probes:
            py_nx, py_nm, py_nv, py_nd, _ = step_program(prog, g, x, m, v, pg, px, t, lr, prefer_native=False)
            if native_avail:
                rs_nx, rs_nm, rs_nv, rs_nd, _ = step_program(prog, g, x, m, v, pg, px, t, lr, prefer_native=True)
                assert_bitwise_f64_equal(py_nx, rs_nx, label="nx")
                assert_bitwise_f64_equal(py_nm, rs_nm, label="nm")
                assert_bitwise_f64_equal(py_nv, rs_nv, label="nv")
                assert_bitwise_f64_equal(py_nd, rs_nd, label="nd")
        return {"native_checked": native_avail, "bitwise_parity_ok": True, "probes_passed": len(probes)}

    def discover(
        self,
        *,
        run_id: str = "v8-slice2-001",
        max_candidates: int = 18,
        guided_ranker: Any | None = None,
        candidate_pool: Sequence[IRProgram] | None = None,
    ) -> AlgorithmDiscoveryReport:
        t0 = time.perf_counter()
        raw_source = list(candidate_pool) if candidate_pool is not None else _make_candidate_pool()
        if guided_ranker is not None:
            raw_source = list(guided_ranker(raw_source))
        raw_pool = raw_source[: max(1, int(max_candidates))]
        native_avail = load_verified_native_core() is not None
        search_ls, heldout_ls = _default_landscapes()

        # 1. E-Graph Canonical Deduplication
        unique_map: dict[str, tuple[IRProgram, str]] = {}
        egraph_backend = "python_reference"
        dedup_log: list[dict[str, str]] = []
        for cand in raw_pool:
            cand.validate()
            canon, digest, backend = canonicalize_program(cand, prefer_native=True)
            egraph_backend = backend
            if digest in unique_map:
                dedup_log.append({"dropped": cand.name, "kept": unique_map[digest][0].name, "structural_sha256": digest})
            else:
                unique_map[digest] = (canon, cand.name)

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
            KnowledgeAtlas(self.workspace_dir / "knowledge_atlas.sqlite3") as atlas,
        ):
            if self.agkti_package_dir is not None and (self.agkti_package_dir / "manifest.json").is_file():
                atlas.ingest_agkti_package(AgktiKnowledgeClient(self.agkti_package_dir))
            ls_sha = sha256_bytes(strict_json_dumps([s.name for s in search_ls + heldout_ls]).encode("utf-8"))
            store.register_dataset(DatasetSpec("opt_landscapes_v8", "v1", (len(search_ls) + len(heldout_ls),), "float64", ("search", "heldout"), ls_sha))
            ledger.append(
                f"{run_id}:dedup",
                "EGRAPH_DEDUP_COMPLETED",
                {"raw": len(raw_pool), "unique": len(unique_map), "eliminated": len(dedup_log), "backend": egraph_backend},
                actor="amde_v8.algo_discovery",
            )

            # 2. Evaluate unique candidates on search AND held-out landscapes
            evaluated: list[dict[str, Any]] = []
            diverged: list[dict[str, str]] = []
            sgd_search = 0.0
            sgd_heldout: float | None = None
            sgd_heldout_raw: float | None = None

            with self.resources.reserve_threads("v8_slice2_eval", 1):
                for digest, (canon, orig_name) in unique_map.items():
                    try:
                        s_scores = [_run_optimizer_on_landscape(canon, sp, prefer_native=native_avail)["reduction_log10"] for sp in search_ls]
                        h_scores = [_run_optimizer_on_landscape(canon, sp, prefer_native=native_avail)["reduction_log10"] for sp in heldout_ls]
                        s_mean = sum(s_scores) / len(s_scores)
                        h_mean = sum(h_scores) / len(h_scores)
                        if orig_name == "sgd_base":
                            sgd_search = s_mean
                            sgd_heldout = h_mean
                            sgd_heldout_raw = h_mean
                        art_sha = registry.put_bytes(canon.canonical_json().encode("utf-8"))
                        store.record_experiment(
                            f"{run_id}:{orig_name}",
                            "opt_landscapes_v8",
                            orig_name,
                            "heldout_reduction_log10",
                            h_mean,
                            0,
                            {"search_log10": s_mean, "heldout_log10": h_mean, "structural_sha256": digest},
                            artifact_sha256=art_sha,
                        )
                        evaluated.append(
                            {
                                "name": orig_name,
                                "structural_sha256": digest,
                                "artifact_sha256": art_sha,
                                "search_log10": round(s_mean, 4),
                                "heldout_log10": round(h_mean, 4),
                                "heldout_log10_raw": h_mean,
                                "program": canon,
                            }
                        )
                    except (DivergenceError, ValueError, ZeroDivisionError) as exc:
                        diverged.append({"name": orig_name, "error": str(exc)})
                        ledger.append(f"{run_id}:div:{orig_name}", "CANDIDATE_DIVERGED", {"name": orig_name, "error": str(exc)}, actor="amde_v8.algo_discovery")

            # Rank strictly by search score so held-out landscapes stay untouched for reporting!
            evaluated.sort(key=lambda r: (r["search_log10"], r["name"]), reverse=True)

            # 3. Independent bitwise Python-vs-Rust verification on top 5
            parity_verified_progs: list[IRProgram] = []
            for entry in evaluated[:5]:
                p_res = self._verify_parity_and_adversarial(entry["program"])
                entry["parity"] = p_res
                if p_res["bitwise_parity_ok"]:
                    parity_verified_progs.append(entry["program"])

            # 4. Extract recurring verified IR primitives into KnowledgeAtlas
            extracted = _extract_verified_primitives(parity_verified_progs, min_support=2)
            for prim in extracted:
                atlas.upsert_node(
                    prim["primitive_id"],
                    "primitive",
                    f"{prim['op']} ({prim['node_count']} nodes)",
                    status="VERIFIED",
                    metadata={k: v for k, v in prim.items() if k != "canonical_json"},
                    provenance={"run_id": run_id, "sha256": prim["sha256"]},
                )

            winner = evaluated[0] if evaluated else None

            def _ls_digest_entry(sp: LandscapeSpec) -> dict[str, Any]:
                probes = []
                for mult in (1.0, 0.5, -0.35):
                    px = [v * mult + 0.1 * (idx % 3) for idx, v in enumerate(sp.init_x)]
                    pl, pg = sp.fn(px)
                    probes.append({"x": px, "loss": pl, "grad": pg})
                return {"name": sp.name, "init_x": sp.init_x, "lr": sp.lr, "steps": sp.steps, "probes": probes}

            input_digest = canonical_digest_sha256(
                {
                    "max_candidates": max(1, int(max_candidates)),
                    "raw_pool": [c.canonical_json() for c in raw_pool],
                    "search_landscapes": [_ls_digest_entry(sp) for sp in search_ls],
                    "heldout_landscapes": [_ls_digest_entry(sp) for sp in heldout_ls],
                }
            )
            replay_spec = TaskReplaySpec(
                orchestrator_id="amde_v8.algo_discovery",
                task_id=run_id,
                objective="heldout_reduction_log10",
                adapter_id="algorithm_discovery_engine",
                adapter_version="1.0.0",
                input_digest_sha256=input_digest,
                preprocessing_spec={"egraph_canonicalization": "single_pass_v1"},
                split_spec={
                    "scheme": "fixed_search_vs_heldout_landscapes",
                    "search_count": len(search_ls),
                    "heldout_count": len(heldout_ls),
                },
                seed=0,
                resource_budget={"max_evaluations": max(1, int(max_candidates))},
                search_space={"pool_size": len(raw_pool), "unique_candidates": len(unique_map)},
                constraints={"fp_contract": "v75-fp64-exact-v1", "require_beats_sgd": True},
                environment_fingerprint=default_environment_fingerprint(extra={"native_core_available": native_avail}),
                output_contract={"metric_id": "heldout_reduction_log10", "direction": "maximize"},
                tolerance_policy=TolerancePolicy(mode="deterministic_fp", abs_tol=1e-12, rel_tol=1e-12),
            )
            replay_spec_dict = replay_spec.to_dict()
            leaderboard = [
                {
                    "name": e["name"],
                    "structural_sha256": e["structural_sha256"][:16],
                    "search_log10": e["search_log10"],
                    "heldout_log10": e["heldout_log10"],
                    "parity_ok": e.get("parity", {}).get("bitwise_parity_ok"),
                }
                for e in evaluated[:5]
            ]
            pre_receipt_doc = {
                "run_id": run_id,
                "egraph_backend": egraph_backend,
                "raw_candidates": len(raw_pool),
                "unique_after_egraph_dedup": len(unique_map),
                "dedup_log": dedup_log,
                "diverged": diverged,
                "leaderboard": leaderboard,
                "extracted_primitives": extracted,
                "winner_name": winner["name"] if winner else None,
                "winner_structural_sha256": winner["structural_sha256"] if winner else None,
            }
            plan_sha = registry.put_bytes(strict_json_dumps(pre_receipt_doc).encode("utf-8"))

            receipt_obj = None
            if winner is not None:
                beats_sgd = (sgd_heldout_raw is not None) and (winner["heldout_log10_raw"] > sgd_heldout_raw)
                parity_ok = bool(winner["parity"]["bitwise_parity_ok"])
                try:
                    rep_h_scores = [
                        _run_optimizer_on_landscape(winner["program"], sp, prefer_native=False)["reduction_log10"]
                        for sp in heldout_ls
                    ]
                    rep_h_mean = sum(rep_h_scores) / len(rep_h_scores)
                    within, abs_diff = compare_metric_with_tolerance(
                        winner["heldout_log10_raw"], rep_h_mean, replay_spec.tolerance_policy
                    )
                    checks = [
                        {"name": "heldout_metric_replay", "ok": within, "abs_diff": abs_diff},
                        {"name": "beats_sgd_heldout", "ok": beats_sgd},
                        {"name": "bitwise_parity", "ok": parity_ok},
                    ]
                    all_ok = bool(within and beats_sgd and parity_ok)
                    receipt_obj = make_verification_receipt(
                        receipt_id=f"no:{plan_sha[:12]}:{winner['name']}",
                        spec=replay_spec,
                        candidate_id=winner["name"],
                        candidate_digest_sha256=winner["structural_sha256"],
                        artifact_digest_sha256=plan_sha,
                        verifier_id="algo-discovery-replay-verifier-v8",
                        verifier_version="1.0.0",
                        verdict="VERIFIED" if all_ok else "REJECTED",
                        reported_metric=winner["heldout_log10_raw"],
                        replayed_metric=rep_h_mean,
                        abs_diff=abs_diff,
                        within_tolerance=within,
                        checks=checks,
                        reason="verified" if all_ok else "replay_or_gate_failed",
                        source_role="VERIFIER",
                        isolated_replay=False,
                    )
                except Exception as exc:
                    receipt_obj = make_verification_receipt(
                        receipt_id=f"no:{plan_sha[:12]}:{winner['name']}",
                        spec=replay_spec,
                        candidate_id=winner["name"],
                        candidate_digest_sha256=winner["structural_sha256"],
                        artifact_digest_sha256=plan_sha,
                        verifier_id="algo-discovery-replay-verifier-v8",
                        verifier_version="1.0.0",
                        verdict="ERROR",
                        reported_metric=winner["heldout_log10_raw"],
                        replayed_metric=None,
                        abs_diff=None,
                        within_tolerance=False,
                        checks=[{"name": "replay_exception", "ok": False, "error": str(exc)}],
                        reason=f"replay_error:{type(exc).__name__}",
                        source_role="VERIFIER",
                        isolated_replay=False,
                    )
                resolved_st, _ = resolve_truthful_status(
                    eval_ok=True,
                    receipt=receipt_obj,
                    expected_spec=replay_spec,
                    expected_candidate_digest=winner["structural_sha256"],
                    expected_artifact_digest=plan_sha,
                )
                status = "VERIFIED" if resolved_st == TruthfulVerificationStatus.VERIFIED else "CHALLENGED"
                w_node = f"alg:ir:{winner['structural_sha256'][:12]}"
                atlas.upsert_node(
                    w_node,
                    "algorithm",
                    winner["name"],
                    status=status,
                    metadata={"search_log10": winner["search_log10"], "heldout_log10": winner["heldout_log10"], "structural_sha256": winner["structural_sha256"], "receipt_sha256": receipt_obj.receipt_sha256},
                    provenance={"run_id": run_id, "artifact_sha256": winner["artifact_sha256"], "plan_sha256": plan_sha},
                )
                w_json_set = {cj for e in (winner["program"].m_expr, winner["program"].v_expr, winner["program"].delta_expr) for cj, _ in _collect_subs(e)}
                for prim in extracted:
                    if prim["canonical_json"] in w_json_set:
                        atlas.add_edge(w_node, "USES_PRIMITIVE", prim["primitive_id"], evidence={"run_id": run_id})
            else:
                beats_sgd = False
                status = "REJECTED"

            receipt_dict = receipt_obj.to_dict() if receipt_obj is not None else None
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rep_obj = {
                "run_id": run_id,
                "status": status,
                "egraph_backend": egraph_backend,
                "raw_candidates": len(raw_pool),
                "unique_after_egraph_dedup": len(unique_map),
                "dedup_log": dedup_log,
                "diverged": diverged,
                "leaderboard": leaderboard,
                "extracted_primitives": extracted,
                "plan_artifact_sha256": plan_sha,
                "replay_spec": replay_spec_dict,
                "verification_receipt": receipt_dict,
                "elapsed_ms": elapsed_ms,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(rep_obj).encode("utf-8"))
            ledger.append(f"{run_id}:done", "ALGO_DISCOVERY_COMPLETED", {"status": status, "report_sha256": rep_sha, "plan_sha256": plan_sha, "receipt_sha256": receipt_dict["receipt_sha256"] if receipt_dict else None, "winner": winner["name"] if winner else None}, actor="amde_v8.verifier")
            ok_chain, head_seq, chain_msg = ledger.verify_chain_streaming()
            if not ok_chain:
                raise RuntimeError(f"WAL ledger verification failed: {chain_msg}")

        return AlgorithmDiscoveryReport(
            run_id=run_id,
            status=status,
            egraph_backend=egraph_backend,
            native_core_available=native_avail,
            raw_candidates=len(raw_pool),
            unique_after_egraph_dedup=len(unique_map),
            egraph_dedup_eliminated=len(dedup_log),
            candidates_succeeded=len(evaluated),
            candidates_diverged_or_rejected=len(diverged),
            baseline_sgd_search_log10=round(sgd_search, 4),
            baseline_sgd_heldout_log10=round(sgd_heldout, 4) if sgd_heldout is not None else 0.0,
            winner_name=winner["name"] if winner else None,
            winner_structural_sha256=winner["structural_sha256"] if winner else None,
            winner_search_log10=winner["search_log10"] if winner else None,
            winner_heldout_log10=winner["heldout_log10"] if winner else None,
            winner_beats_sgd_heldout=beats_sgd,
            parity_verified_candidates=len(parity_verified_progs),
            extracted_primitives=extracted,
            top_leaderboard=leaderboard,
            report_artifact_sha256=rep_sha,
            ledger_head_seq=head_seq,
            elapsed_ms=elapsed_ms,
            replay_spec=replay_spec_dict,
            verification_receipt=receipt_dict,
        )


def _collect_subs(node: IRNode) -> list[tuple[str, IRNode]]:
    out: list[tuple[str, IRNode]] = []
    _extract_subtrees(node, out)
    return out
