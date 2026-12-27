"""V8 Slice 3 — Scientific Discovery Engine (zero mandatory LLM or GPU).

Pipeline:
  Research Ingestion -> Knowledge Retrieval -> Hypothesis Generation -> Evidence Assessment
  -> Experiment Design -> Resource-Aware Scheduling -> Execution -> Independent Verification
  -> Statistical Evaluation -> Knowledge Atlas Update -> Scientific Discovery Report

Every hypothesis requires an explicit falsifiable prediction, success criteria, and failure criteria.
Negative / refuted results are retained with full provenance in CAS, ExperimentStore, WAL ledger, and KnowledgeAtlas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random
import statistics
import time
from typing import Any, Mapping, Sequence

from amde_v75.compute import assert_bitwise_f64_equal, load_verified_native_core, step_program
from amde_v75.core import ValidationError, strict_json_dumps, strict_json_loads, utc_now_iso
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v75.ledger import WalEventLedger
from amde_v75.resources import ResourceControllerV2, ResourceProfile
from amde_v8.algo_discovery import (
    LandscapeSpec,
    _default_landscapes,
    _make_candidate_pool,
    _run_optimizer_on_landscape,
)
from amde_v8.knowledge_atlas import KnowledgeAtlas
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    canonical_digest_sha256,
    compare_metric_with_tolerance,
    default_environment_fingerprint,
    make_verification_receipt,
)

EPISTEMIC_STATES = frozenset(
    {"PROPOSED", "OBSERVED", "REPRODUCED", "VERIFIED", "ADOPTED", "CONTRADICTED", "REFUTED", "DEPRECATED"}
)


@dataclass(frozen=True)
class Hypothesis:
    hypothesis_id: str
    statement: str
    supporting_evidence: list[str]
    contradicting_evidence: list[str]
    assumptions: list[str]
    confidence: str  # "LOW" | "MEDIUM" | "HIGH"
    falsifiable_prediction: str
    proposed_experiments: list[dict[str, Any]]
    success_criteria: dict[str, Any]
    failure_criteria: dict[str, Any]
    status: str = "PROPOSED"

    def validate(self) -> None:
        if not self.hypothesis_id or not self.statement.strip():
            raise ValidationError("hypothesis_id and non-empty statement are required")
        if not self.falsifiable_prediction.strip():
            raise ValidationError(f"Hypothesis {self.hypothesis_id} lacks a falsifiable_prediction")
        if not self.success_criteria or not self.failure_criteria:
            raise ValidationError(f"Hypothesis {self.hypothesis_id} requires both success_criteria and failure_criteria")
        if not self.proposed_experiments:
            raise ValidationError(f"Hypothesis {self.hypothesis_id} requires at least one proposed experiment")
        if self.confidence not in ("LOW", "MEDIUM", "HIGH"):
            raise ValidationError(f"Invalid confidence: {self.confidence!r}")
        if self.status not in EPISTEMIC_STATES:
            raise ValidationError(f"Invalid epistemic status: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class PlannedExperiment:
    experiment_id: str
    hypothesis_id: str
    candidate_name: str
    baseline_name: str
    seeds: list[int]
    landscape_names: list[str]
    estimated_cost_ms: float
    uncertainty_reduction_score: float
    leakage_risk: str  # "LOW" | "MEDIUM" | "HIGH"
    reproducible: bool
    priority_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bootstrap_mean_ci(values: Sequence[float], *, n_resamples: int = 1000, seed: int = 999) -> tuple[float, float]:
    """Deterministic percentile 95% bootstrap confidence interval on sample mean."""
    if not values:
        raise ValidationError("Cannot compute bootstrap CI of empty sequence")
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[int(0.025 * (n_resamples - 1))]
    hi = means[int(0.975 * (n_resamples - 1))]
    return round(lo, 6), round(hi, 6)


def _perturb_landscape(spec: LandscapeSpec, seed: int) -> LandscapeSpec:
    rng = random.Random(seed)
    init_x = [v * rng.uniform(0.7, 1.3) + rng.uniform(-0.2, 0.2) for v in spec.init_x]
    return LandscapeSpec(spec.name, init_x, spec.lr, spec.steps, spec.fn)


def default_research_hypotheses() -> list[Hypothesis]:
    """Two concrete, falsifiable optimizer-generalization hypotheses derived from Phase H audit."""
    return [
        Hypothesis(
            hypothesis_id="HYP-OPT-001",
            statement=(
                "hybrid_blend_a beats sgd_base universally across BOTH heldout_shifted_quad and "
                "heldout_pseudo_huber landscapes (>= 80% per-landscape win rate across fresh seeds)."
            ),
            supporting_evidence=["Single-run held-out geometric mean was 3.6835 vs SGD 3.0226 (154.9x win on pseudo-Huber)."],
            contradicting_evidence=["Single-run heldout_shifted_quad final loss was 0.0820 vs SGD 0.0111 (7.38x worse)."],
            assumptions=["Fresh perturbed initializations stay within bounded local basin.", "Fixed learning rate schedule per landscape."],
            confidence="LOW",
            falsifiable_prediction=(
                "If hybrid_blend_a generalizes universally, its win rate over sgd_base will be >= 0.80 on EVERY "
                "individual held-out landscape and its mean paired delta CI lower bound will be > 0."
            ),
            proposed_experiments=[
                {
                    "experiment_id": "EXP-HYP-001",
                    "candidate_name": "hybrid_blend_a",
                    "baseline_name": "sgd_base",
                    "landscape_split": "heldout",
                }
            ],
            success_criteria={"min_per_landscape_win_rate": 0.80, "min_paired_ci_lo": 0.0},
            failure_criteria={"per_landscape_win_rate_below": 0.80},
        ),
        Hypothesis(
            hypothesis_id="HYP-OPT-002",
            statement=(
                "norm_mom_rms achieves strictly positive held-out mean paired log10 loss-reduction gain "
                "over sgd_base across fresh unseen seeds with 95% bootstrap CI > 0 and worst-case min >= sgd_base min."
            ),
            supporting_evidence=["Phase H 10-seed perturbation mean 3.4636 (std 0.1876, min 3.1321) vs SGD 2.9650 (min 2.7570)."],
            contradicting_evidence=["Underperforms SGD on search_coupled_valley (final 3.466 vs SGD 0.735)."],
            assumptions=["Unseen validation seeds (2000+) are disjoint from Phase H diagnostic seeds (0..9)."],
            confidence="MEDIUM",
            falsifiable_prediction=(
                "Across fresh seeds 2000..2009 on held-out landscapes, mean paired delta (norm_mom_rms - sgd_base) "
                "has 95% bootstrap CI lower bound > 0.0 AND min held-out score >= sgd_base min."
            ),
            proposed_experiments=[
                {
                    "experiment_id": "EXP-HYP-002",
                    "candidate_name": "norm_mom_rms",
                    "baseline_name": "sgd_base",
                    "landscape_split": "heldout",
                }
            ],
            success_criteria={"min_paired_ci_lo": 0.0, "require_min_ge_baseline": True},
            failure_criteria={"paired_ci_lo_lte": 0.0},
        ),
    ]


class IndependentScientificVerifier:
    """Separate evaluator: replays exact experiments independently, checks bitwise parity & bootstrap stats."""

    name = "independent-scientific-verifier-v8"

    def __init__(self, registry: ArtifactRegistry) -> None:
        self.registry = registry

    def verify_and_evaluate(
        self,
        hypothesis: Hypothesis,
        artifact_digest: str,
        *,
        seeds: Sequence[int],
        landscapes: Sequence[LandscapeSpec],
    ) -> dict[str, Any]:
        raw = self.registry.get_bytes(artifact_digest)
        assert sha256_bytes(raw) == artifact_digest
        recorded = strict_json_loads(raw.decode("utf-8"))
        pool = {p.name: p for p in _make_candidate_pool()}
        cand = pool[recorded["candidate_name"]]
        base = pool[recorded["baseline_name"]]

        # Verify 0-ULP Python-vs-Rust parity on candidate & baseline before accepting numeric claims
        native_avail = load_verified_native_core() is not None
        if native_avail:
            z = [0.0] * 4
            g, x, m = [1e2, -1e2, 0.001, -0.001], [0.5, -0.5, 2.0, -2.0], [1.0, -1.0, 0.2, -0.2]
            for prog in (cand, base):
                py_s = step_program(prog, g, x, m, z, z, z, 10.0, 0.02, prefer_native=False)
                rs_s = step_program(prog, g, x, m, z, z, z, 10.0, 0.02, prefer_native=True)
                for idx, lbl in enumerate(("nx", "nm", "nv", "nd")):
                    assert_bitwise_f64_equal(py_s[idx], rs_s[idx], label=f"{prog.name}.{lbl}")

        # Independent replay on raw perturbed landscapes (no shared cache with executor!)
        replayed_paired_deltas: list[float] = []
        cand_means: list[float] = []
        base_means: list[float] = []
        per_ls_wins: dict[str, int] = {sp.name: 0 for sp in landscapes}
        for seed in seeds:
            cs: list[float] = []
            bs: list[float] = []
            for i, sp in enumerate(landscapes):
                psp = _perturb_landscape(sp, seed * 100 + i)
                c_val = _run_optimizer_on_landscape(cand, psp, prefer_native=False)["reduction_log10"]
                b_val = _run_optimizer_on_landscape(base, psp, prefer_native=False)["reduction_log10"]
                cs.append(c_val)
                bs.append(b_val)
                if c_val > b_val:
                    per_ls_wins[sp.name] += 1
            cm = statistics.mean(cs)
            bm = statistics.mean(bs)
            cand_means.append(cm)
            base_means.append(bm)
            replayed_paired_deltas.append(cm - bm)

        import math

        rec_pd_raw = recorded.get("paired_deltas")
        pd_valid = (
            isinstance(rec_pd_raw, list)
            and len(rec_pd_raw) == len(replayed_paired_deltas)
            and len(rec_pd_raw) > 0
            and all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) for v in rec_pd_raw)
        )
        if pd_valid:
            replay_max_diff = max(abs(float(a) - b) for a, b in zip(replayed_paired_deltas, rec_pd_raw, strict=True))
            replay_ok = replay_max_diff <= 1e-12
            rep_mean_delta: float | None = statistics.mean(float(v) for v in rec_pd_raw)
        else:
            replay_max_diff = float("inf")
            replay_ok = False
            rep_mean_delta = None

        ci_lo, ci_hi = _bootstrap_mean_ci(replayed_paired_deltas, n_resamples=1000, seed=999)
        per_ls_win_rates = {k: round(v / len(seeds), 4) for k, v in per_ls_wins.items()}
        min_ls_wr = min(per_ls_win_rates.values())
        cand_min = min(cand_means)
        base_min = min(base_means)

        # Evaluate explicit hypothesis identity, seeds, and supported success/failure criteria (fail closed!).
        reasons: list[str] = []
        passed = replay_ok
        if not pd_valid:
            reasons.append("invalid_or_mismatched_paired_deltas")
        elif not replay_ok:
            reasons.append(f"replay_mismatch:{replay_max_diff:.3e}")
        rec_hid = recorded.get("hypothesis_id")
        if rec_hid is None or not isinstance(rec_hid, str) or rec_hid != hypothesis.hypothesis_id:
            passed = False
            replay_ok = False
            reasons.append(f"hypothesis_id_mismatch:{rec_hid}!={hypothesis.hypothesis_id}")
        rec_seeds = recorded.get("seeds")
        seeds_valid = (
            isinstance(rec_seeds, list)
            and all(not isinstance(s, bool) and isinstance(s, int) for s in rec_seeds)
            and rec_seeds == [int(s) for s in seeds]
        )
        if not seeds_valid:
            passed = False
            replay_ok = False
            reasons.append("seeds_mismatch")
        supported_success = {"min_per_landscape_win_rate", "min_paired_ci_lo", "require_min_ge_baseline"}
        unknown_sc = sorted(set(hypothesis.success_criteria.keys()) - supported_success)
        if unknown_sc:
            passed = False
            reasons.append(f"unsupported_success_criteria:{unknown_sc}")
        supported_failure = {"per_landscape_win_rate_below", "paired_ci_lo_lte"}
        unknown_fc = sorted(set(hypothesis.failure_criteria.keys()) - supported_failure)
        if unknown_fc:
            passed = False
            reasons.append(f"unsupported_failure_criteria:{unknown_fc}")
        fc_wr = hypothesis.failure_criteria.get("per_landscape_win_rate_below")
        if fc_wr is not None and min_ls_wr < float(fc_wr):
            passed = False
            reasons.append(f"failure_criterion_win_rate:{min_ls_wr}<{fc_wr}")
        fc_ci = hypothesis.failure_criteria.get("paired_ci_lo_lte")
        if fc_ci is not None and ci_lo <= float(fc_ci):
            passed = False
            reasons.append(f"failure_criterion_paired_ci_lo:{ci_lo}<={fc_ci}")
        req_wr = hypothesis.success_criteria.get("min_per_landscape_win_rate")
        if req_wr is not None and min_ls_wr < float(req_wr):
            passed = False
            reasons.append(f"per_landscape_win_rate_failed:{per_ls_win_rates}<{req_wr}")
        req_ci = hypothesis.success_criteria.get("min_paired_ci_lo")
        if req_ci is not None and ci_lo <= float(req_ci):
            passed = False
            reasons.append(f"paired_ci_lo_not_positive:{ci_lo}<={req_ci}")
        if hypothesis.success_criteria.get("require_min_ge_baseline") and cand_min < base_min:
            passed = False
            reasons.append(f"worst_case_min_below_baseline:{cand_min:.4f}<{base_min:.4f}")

        verdict = "VERIFIED" if passed else ("REFUTED" if replay_ok else "CONTRADICTED")
        rpl_mean_delta = statistics.mean(replayed_paired_deltas)
        tol_policy = TolerancePolicy(mode="deterministic_fp", abs_tol=1e-12, rel_tol=1e-12)
        if rep_mean_delta is not None:
            within_tol, abs_diff = compare_metric_with_tolerance(rep_mean_delta, rpl_mean_delta, tol_policy)
        else:
            within_tol, abs_diff = False, None
        ls_specs = []
        for sp in landscapes:
            probes = []
            for mult in (1.0, 0.5, -0.35):
                px = [v * mult + 0.1 * (idx % 3) for idx, v in enumerate(sp.init_x)]
                pl, pg = sp.fn(px)
                probes.append({"x": px, "loss": pl, "grad": pg})
            ls_specs.append({"name": sp.name, "init_x": sp.init_x, "lr": sp.lr, "steps": sp.steps, "probes": probes})
        input_digest = canonical_digest_sha256(
            {
                "hypothesis_id": hypothesis.hypothesis_id,
                "success_criteria": hypothesis.success_criteria,
                "failure_criteria": hypothesis.failure_criteria,
                "seeds": [int(s) for s in seeds],
                "landscapes": ls_specs,
            }
        )
        replay_spec = TaskReplaySpec(
            orchestrator_id="amde_v8.scientific",
            task_id=str(recorded.get("experiment_id") or hypothesis.hypothesis_id),
            objective="paired_heldout_delta_log10",
            adapter_id="independent_scientific_verifier",
            adapter_version="1.0.0",
            input_digest_sha256=input_digest,
            preprocessing_spec={"perturbation_scheme": "seed_100_plus_idx"},
            split_spec={"scheme": "paired_heldout_perturbation", "n_seeds": len(seeds), "n_landscapes": len(landscapes)},
            seed=int(seeds[0]) if seeds else 0,
            resource_budget={"max_evaluations": max(1, len(seeds) * len(landscapes))},
            search_space={"candidate": cand.name, "baseline": base.name},
            constraints={"hypothesis_id": hypothesis.hypothesis_id},
            environment_fingerprint=default_environment_fingerprint(extra={"native_parity_checked": native_avail}),
            output_contract={"metric_id": "paired_heldout_delta_log10", "direction": "maximize"},
            tolerance_policy=tol_policy,
        )
        cand_digest = canonical_digest_sha256({"candidate": cand.canonical_json(), "baseline": base.canonical_json()})
        checks = [
            {"name": "paired_deltas_replay", "ok": replay_ok, "max_diff": replay_max_diff if math.isfinite(replay_max_diff) else None},
            {"name": "mean_delta_tolerance", "ok": within_tol, "abs_diff": abs_diff},
            {"name": "hypothesis_criteria", "ok": passed, "reasons": reasons},
        ]
        # ReplayContract forbids "REFUTED"/"CONTRADICTED" on VerificationReceipt; keep epistemic verdict untouched!
        receipt_verdict = "VERIFIED" if (verdict == "VERIFIED" and within_tol) else "REJECTED"
        receipt = make_verification_receipt(
            receipt_id=f"sci:{artifact_digest[:12]}:{hypothesis.hypothesis_id}",
            spec=replay_spec,
            candidate_id=f"{cand.name}_vs_{base.name}",
            candidate_digest_sha256=cand_digest,
            artifact_digest_sha256=artifact_digest,
            verifier_id=self.name,
            verifier_version="1.0.0",
            verdict=receipt_verdict,
            reported_metric=rep_mean_delta,
            replayed_metric=rpl_mean_delta,
            abs_diff=abs_diff,
            within_tolerance=within_tol,
            checks=checks,
            reason="verified" if receipt_verdict == "VERIFIED" else (verdict.lower() if not reasons else ";".join(reasons)[:200]),
            source_role="VERIFIER",
            isolated_replay=False,
        )
        return {
            "verifier": self.name,
            "hypothesis_id": hypothesis.hypothesis_id,
            "verdict": verdict,
            "replay_ok": replay_ok,
            "replay_max_diff": replay_max_diff if math.isfinite(replay_max_diff) else None,
            "native_parity_checked": native_avail,
            "n_seeds": len(seeds),
            "cand_mean_log10": round(statistics.mean(cand_means), 4),
            "cand_std_log10": round(statistics.stdev(cand_means), 4) if len(cand_means) > 1 else 0.0,
            "cand_min_log10": round(cand_min, 4),
            "base_mean_log10": round(statistics.mean(base_means), 4),
            "base_min_log10": round(base_min, 4),
            "paired_mean_delta": round(rpl_mean_delta, 4),
            "paired_delta_ci95": [ci_lo, ci_hi],
            "per_landscape_win_rates": per_ls_win_rates,
            "reasons": reasons,
            "replay_spec": replay_spec.to_dict(),
            "verification_receipt": receipt.to_dict(),
        }


class ScientificDiscoveryEngine:
    """End-to-end V8 Slice 3 engine with deterministic experiment planning, execution, verification & reporting."""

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

    def plan_experiments(self, hypotheses: Sequence[Hypothesis], *, seeds: Sequence[int]) -> list[PlannedExperiment]:
        """Deterministic cost- & uncertainty-aware planner (no fabricated Bayesian probabilities)."""
        _, heldout_ls = _default_landscapes()
        planned: list[PlannedExperiment] = []
        for hyp in hypotheses:
            hyp.validate()
            # Contradictory evidence raises uncertainty-reduction priority transparently
            unc_score = 1.0 + 0.5 * len(hyp.contradicting_evidence) + (0.25 if hyp.confidence == "LOW" else 0.0)
            est_cost_ms = float(len(seeds) * len(heldout_ls) * 2.5)
            for exp in hyp.proposed_experiments:
                planned.append(
                    PlannedExperiment(
                        experiment_id=str(exp["experiment_id"]),
                        hypothesis_id=hyp.hypothesis_id,
                        candidate_name=str(exp["candidate_name"]),
                        baseline_name=str(exp["baseline_name"]),
                        seeds=list(seeds),
                        landscape_names=[sp.name for sp in heldout_ls],
                        estimated_cost_ms=est_cost_ms,
                        uncertainty_reduction_score=round(unc_score, 3),
                        leakage_risk="LOW",
                        reproducible=True,
                        priority_score=round(unc_score / max(1.0, est_cost_ms / 100.0), 4),
                    )
                )
        planned.sort(key=lambda e: (-e.priority_score, e.experiment_id))
        return planned

    def run_pipeline(
        self,
        *,
        run_id: str = "v8-slice3-run",
        hypotheses: Sequence[Hypothesis] | None = None,
        n_seeds: int = 10,
        seed_start: int = 2000,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if n_seeds < 2:
            raise ValidationError("n_seeds must be >= 2 for statistical variance & bootstrap CI")
        hyps = list(hypotheses) if hypotheses is not None else default_research_hypotheses()
        for h in hyps:
            h.validate()
        seeds = list(range(seed_start, seed_start + n_seeds))
        _, heldout_ls = _default_landscapes()
        pool = {p.name: p for p in _make_candidate_pool()}
        mem_rep = self.resources.verify_enforcement().to_dict()
        native_avail = load_verified_native_core() is not None

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
            KnowledgeAtlas(self.workspace_dir / "knowledge_atlas.sqlite3") as atlas,
        ):
            # 1-2. Research Ingestion & Knowledge Retrieval
            if self.agkti_package_dir is not None and (self.agkti_package_dir / "manifest.json").is_file():
                client = AgktiKnowledgeClient(self.agkti_package_dir)
                ing = atlas.ingest_agkti_package(client)
                ksum = {
                    "agkti_loaded": True,
                    "schema_version": client.manifest.get("schema_version"),
                    "agkti_commit": client.manifest.get("agkti_commit"),
                    "package_sha256": client.manifest.get("package_sha256"),
                    "ingested": ing,
                }
            else:
                ksum = {"agkti_loaded": False, "package_sha256": None}
            ledger.append(f"{run_id}:research", "RESEARCH_INGESTED", ksum, actor="amde_v8.scientific")

            # 3. Register hypotheses in KnowledgeAtlas (status starts PROPOSED)
            hyp_map = {h.hypothesis_id: h for h in hyps}
            for h in hyps:
                atlas.upsert_node(
                    f"hyp:{h.hypothesis_id}",
                    "hypothesis",
                    h.statement[:120],
                    status="PROPOSED",
                    metadata=h.to_dict(),
                    provenance={"run_id": run_id, "agkti_package_sha256": ksum["package_sha256"]},
                )

            # 4-5. Experiment Planning
            plans = self.plan_experiments(hyps, seeds=seeds)
            plan_sha = registry.put_bytes(strict_json_dumps([p.to_dict() for p in plans]).encode("utf-8"))
            ledger.append(f"{run_id}:plan", "EXPERIMENTS_PLANNED", {"plan_sha256": plan_sha, "count": len(plans)}, actor="amde_v8.scientific")

            ls_sha = sha256_bytes(strict_json_dumps([sp.name for sp in heldout_ls] + seeds).encode("utf-8"))
            store.register_dataset(DatasetSpec("heldout_opt_scientific_v8", "v1", (len(seeds), len(heldout_ls)), "float64", ("seed", "landscape"), ls_sha))

            # 6-8. Execution & Independent Verification (per-experiment failure isolation)
            verifier = IndependentScientificVerifier(registry)
            outcomes: list[dict[str, Any]] = []
            with self.resources.reserve_threads("v8_slice3_exec", 1):
                for plan in plans:
                    hyp = hyp_map[plan.hypothesis_id]
                    try:
                        cand = pool[plan.candidate_name]
                        base = pool[plan.baseline_name]
                        paired_deltas: list[float] = []
                        per_seed_rows: list[dict[str, Any]] = []
                        for s in plan.seeds:
                            ls_rows: dict[str, Any] = {}
                            cs: list[float] = []
                            bs: list[float] = []
                            for i, sp in enumerate(heldout_ls):
                                psp = _perturb_landscape(sp, s * 100 + i)
                                cr = _run_optimizer_on_landscape(cand, psp, prefer_native=native_avail)
                                br = _run_optimizer_on_landscape(base, psp, prefer_native=native_avail)
                                ls_rows[sp.name] = {"cand_final": cr["final_loss"], "base_final": br["final_loss"], "cand_log10": cr["reduction_log10"], "base_log10": br["reduction_log10"]}
                                cs.append(cr["reduction_log10"])
                                bs.append(br["reduction_log10"])
                            delta = statistics.mean(cs) - statistics.mean(bs)
                            paired_deltas.append(delta)
                            per_seed_rows.append({"seed": s, "paired_delta": delta, "landscapes": ls_rows})

                        exp_payload = {
                            "experiment_id": plan.experiment_id,
                            "hypothesis_id": plan.hypothesis_id,
                            "candidate_name": plan.candidate_name,
                            "baseline_name": plan.baseline_name,
                            "seeds": plan.seeds,
                            "paired_deltas": paired_deltas,
                            "per_seed": per_seed_rows,
                        }
                        art_sha = registry.put_bytes(strict_json_dumps(exp_payload).encode("utf-8"))
                        store.record_experiment(
                            f"{run_id}:{plan.experiment_id}",
                            "heldout_opt_scientific_v8",
                            plan.candidate_name,
                            "paired_heldout_delta_log10",
                            statistics.mean(paired_deltas),
                            seed_start,
                            {"hypothesis_id": plan.hypothesis_id, "n_seeds": len(plan.seeds)},
                            artifact_sha256=art_sha,
                        )
                        ver = verifier.verify_and_evaluate(hyp, art_sha, seeds=plan.seeds, landscapes=heldout_ls)
                        final_status = ver["verdict"]  # VERIFIED | REFUTED | CONTRADICTED

                        # 9. Knowledge Atlas explicit state update (never silently promoting!)
                        atlas.upsert_node(
                            f"hyp:{hyp.hypothesis_id}",
                            "hypothesis",
                            hyp.statement[:120],
                            status=final_status,
                            metadata={**hyp.to_dict(), "status": final_status, "verification": ver},
                            provenance={"run_id": run_id, "experiment_artifact_sha256": art_sha},
                        )
                        ev_id = f"ev:sci:{art_sha[:12]}"
                        atlas.upsert_node(
                            ev_id,
                            "evidence",
                            f"{plan.experiment_id} ({final_status})",
                            status=final_status,
                            metadata=ver,
                            provenance={"artifact_sha256": art_sha, "run_id": run_id},
                        )
                        edge_kind = (
                            "VERIFIED_BY"
                            if final_status == "VERIFIED"
                            else ("CONTRADICTED_BY" if final_status == "CONTRADICTED" else "REFUTED_BY")
                        )
                        atlas.add_edge(f"hyp:{hyp.hypothesis_id}", edge_kind, ev_id, evidence={"verdict": final_status})
                        ledger.append(f"{run_id}:{plan.experiment_id}", "HYPOTHESIS_EVALUATED", {"hypothesis_id": hyp.hypothesis_id, "verdict": final_status, "artifact_sha256": art_sha}, actor=verifier.name)
                        outcomes.append({"plan": plan.to_dict(), "artifact_sha256": art_sha, "verification": ver})
                    except Exception as exc:
                        outcomes.append({"plan": plan.to_dict(), "artifact_sha256": None, "verification": {"verdict": "ERROR", "reasons": [f"exec_error:{type(exc).__name__}:{exc}"]}})
                        ledger.append(f"{run_id}:err:{plan.experiment_id}", "EXPERIMENT_FAILED", {"error": str(exc)}, actor="amde_v8.scientific")

            # 10. Generate Scientific Discovery Report
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            report = {
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "knowledge_summary": ksum,
                "memory_report": mem_rep,
                "seeds": seeds,
                "plan_artifact_sha256": plan_sha,
                "outcomes": outcomes,
                "atlas_summary": atlas.summary(),
                "elapsed_ms": elapsed_ms,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(report).encode("utf-8"))
            report["report_artifact_sha256"] = rep_sha
            ledger.append(f"{run_id}:done", "SCIENTIFIC_RUN_COMPLETED", {"report_sha256": rep_sha}, actor="amde_v8.scientific")
            ok_chain, head_seq, msg = ledger.verify_chain_streaming()
            if not ok_chain:
                raise RuntimeError(f"WAL verification failed: {msg}")
            report["ledger_head_seq"] = head_seq

        (self.workspace_dir / "scientific_report.json").write_text(strict_json_dumps(report) + "\n", encoding="utf-8")
        md = self.render_markdown_report(report)
        (self.workspace_dir / "scientific_report.md").write_text(md, encoding="utf-8")
        return report

    @staticmethod
    def render_markdown_report(report: Mapping[str, Any]) -> str:
        lines = [
            f"# AMDE V8 Scientific Discovery Report — `{report['run_id']}`",
            "",
            f"- **Created:** `{report['created_at']}`",
            f"- **Seeds:** `{report['seeds'][0]}..{report['seeds'][-1]}` (`n={len(report['seeds'])}`)",
            f"- **AGKTI Package SHA-256:** `{report['knowledge_summary'].get('package_sha256')}`",
            f"- **Memory Enforcement:** `{report['memory_report']['enforcement_level']}` (`memory_limit_enforced={report['memory_report']['memory_limit_enforced']}`)",
            f"- **Report CAS SHA-256:** `{report['report_artifact_sha256']}`",
            f"- **WAL Head Seq:** `{report['ledger_head_seq']}`",
            "",
            "## Hypothesis Verdicts",
            "",
            "| Hypothesis | Candidate vs Baseline | Verdict | Cand Mean ± Std | Min vs Base Min | Paired Delta (95% CI) | Per-Landscape Win Rates |",
            "|---|---|---|---:|---:|---:|---|",
        ]
        for o in report["outcomes"]:
            v = o["verification"]
            p = o["plan"]
            lines.append(
                f"| `{p['hypothesis_id']}` | `{p['candidate_name']}` vs `{p['baseline_name']}` | **`{v['verdict']}`** | "
                f"`{v.get('cand_mean_log10')} ± {v.get('cand_std_log10')}` | `{v.get('cand_min_log10')} / {v.get('base_min_log10')}` | "
                f"`{v.get('paired_mean_delta')} {v.get('paired_delta_ci95')}` | `{v.get('per_landscape_win_rates')}` |"
            )
        lines.append("")
        return "\n".join(lines)
