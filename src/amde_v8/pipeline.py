"""V8 Slice 1 — End-to-End Autonomous Discovery Pipeline (zero mandatory LLM or GPU).

Flow:
  Knowledge Retrieval -> Candidate Generation -> Experiment Planning -> Execution
  -> Independent Verification & Challenger -> Evidence Recording (CAS + ExperimentStore + WalEventLedger + KnowledgeAtlas)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from amde_v75.classic import assert_zero_duplicate_leakage
from amde_v75.core import ValidationError, strict_json_dumps, utc_now_iso
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v75.ledger import WalEventLedger
from amde_v75.resources import ResourceControllerV2, ResourceProfile
from amde_v8.knowledge_atlas import KnowledgeAtlas
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    TruthfulVerificationStatus,
    VerificationReceipt,
    default_environment_fingerprint,
    resolve_truthful_status,
)
from amde_v8.verifier import BaselineMarginChallenger, ReplayIndependentVerifier


@dataclass(frozen=True)
class DiscoveryRunReport:
    run_id: str
    status: str  # "VERIFIED" | "CHALLENGED" | "REJECTED" | "FAILED" | "EVALUATED_UNVERIFIED" | "ERROR"
    task: str
    metric_id: str
    dataset_sha256: str
    best_candidate_id: str | None
    best_cv_score: float | None
    cache_hits: int
    candidates_planned: int
    candidates_succeeded: int
    candidates_failed: int
    verdict_verifier: dict[str, Any]
    verdict_challenger: dict[str, Any]
    memory_report: dict[str, Any]
    knowledge_summary: dict[str, Any]
    plan_artifact_sha256: str
    winner_artifact_sha256: str | None
    report_artifact_sha256: str
    ledger_head_seq: int
    elapsed_ms: float
    atlas_summary: dict[str, Any]
    shadow_route_summary: dict[str, Any] | None = None
    verification_receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "task": self.task,
            "metric_id": self.metric_id,
            "dataset_sha256": self.dataset_sha256,
            "best_candidate_id": self.best_candidate_id,
            "best_cv_score": self.best_cv_score,
            "cache_hits": self.cache_hits,
            "candidates_planned": self.candidates_planned,
            "candidates_succeeded": self.candidates_succeeded,
            "candidates_failed": self.candidates_failed,
            "verdict_verifier": self.verdict_verifier,
            "verdict_challenger": self.verdict_challenger,
            "memory_report": self.memory_report,
            "knowledge_summary": self.knowledge_summary,
            "plan_artifact_sha256": self.plan_artifact_sha256,
            "winner_artifact_sha256": self.winner_artifact_sha256,
            "report_artifact_sha256": self.report_artifact_sha256,
            "ledger_head_seq": self.ledger_head_seq,
            "elapsed_ms": self.elapsed_ms,
            "atlas_summary": self.atlas_summary,
            "shadow_route_summary": self.shadow_route_summary,
            "verification_receipt": self.verification_receipt,
        }


class TabularDiscoveryStrategy:
    """Implements `amde_v75.extensions.DiscoveryStrategy` deterministically without LLM dependence."""

    name = "deterministic-tabular-strategy-v8"

    def propose_candidates(self, state: Mapping[str, Any], *, budget: int) -> list[dict[str, Any]]:
        task = str(state["task"])
        refuted_ids = set(state.get("refuted_ids", []))
        if task == "classification":
            pool = [
                {"candidate_id": "logreg_c0.2", "family": "logistic_regression", "params": {"C": 0.2}},
                {"candidate_id": "logreg_c1.0", "family": "logistic_regression", "params": {"C": 1.0}},
                {"candidate_id": "rf_d4_n24", "family": "random_forest", "params": {"n_estimators": 24, "max_depth": 4}},
                {"candidate_id": "rf_dnone_n32", "family": "random_forest", "params": {"n_estimators": 32, "max_depth": None}},
            ]
        elif task == "regression":
            pool = [
                {"candidate_id": "ridge_a0.1", "family": "ridge", "params": {"alpha": 0.1}},
                {"candidate_id": "ridge_a1.0", "family": "ridge", "params": {"alpha": 1.0}},
                {"candidate_id": "rf_reg_d4", "family": "random_forest", "params": {"n_estimators": 24, "max_depth": 4}},
                {"candidate_id": "rf_reg_dnone", "family": "random_forest", "params": {"n_estimators": 32, "max_depth": None}},
            ]
        else:
            raise ValidationError(f"Unsupported discovery task: {task!r}")
        for extra in state.get("extra_candidates", []):
            pool.append(dict(extra))
        # Filter out explicitly refuted claims tagged in AGKTI knowledge retrieval
        out = []
        for cand in pool:
            tag = cand.get("agkti_claim_id")
            if tag and tag in refuted_ids:
                continue
            out.append(cand)
        return out[: max(1, int(budget))]


class DiscoveryPipeline:
    """Orchestrates V8 Slice 1 end-to-end with failure isolation, provenance, and independent verification."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        agkti_package_dir: str | Path | None = None,
        resource_profile: ResourceProfile | None = None,
        strategy: TabularDiscoveryStrategy | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.agkti_package_dir = Path(agkti_package_dir) if agkti_package_dir else None
        self.resources = ResourceControllerV2(resource_profile or ResourceProfile(max_threads=2))
        self.strategy = strategy or TabularDiscoveryStrategy()
        self._eval_cache: dict[tuple[str, str, str, int], tuple[float, float]] = {}

    def _retrieve_knowledge(self, atlas: KnowledgeAtlas) -> dict[str, Any]:
        if self.agkti_package_dir is None or not (self.agkti_package_dir / "manifest.json").is_file():
            return {"agkti_loaded": False, "rules_count": 0, "refuted_ids": [], "package_sha256": None}
        client = AgktiKnowledgeClient(self.agkti_package_dir)
        ingested = atlas.ingest_agkti_package(client)
        rules = client.list_rules()
        refuted = client.list_refuted_findings()
        return {
            "agkti_loaded": True,
            "schema_version": client.manifest.get("schema_version"),
            "package_sha256": client.manifest.get("package_sha256"),
            "agkti_commit": client.manifest.get("agkti_commit"),
            "rules_count": len(rules),
            "refuted_ids": sorted(r["id"] for r in refuted),
            "ingested": ingested,
        }

    def run(
        self,
        X_rows: Sequence[Sequence[float]],
        y: Sequence[Any],
        feature_columns: Sequence[str],
        *,
        run_id: str = "slice1-run-001",
        dataset_id: str = "discovery_tabular",
        task: str = "classification",
        metric_id: str | None = None,
        cv_folds: int = 3,
        seed: int = 42,
        budget: int = 4,
        extra_candidates: Sequence[Mapping[str, Any]] = (),
        min_margin_over_dummy: float = 0.05,
    ) -> DiscoveryRunReport:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import GroupKFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from amde_v8.compat import build_logistic_regression

        t0 = time.perf_counter()
        if task not in ("classification", "regression"):
            raise ValidationError(f"Unsupported task: {task!r}")
        metric = metric_id or ("accuracy" if task == "classification" else "r2")
        cols = tuple(feature_columns)
        if not X_rows or len(X_rows) != len(y):
            raise ValidationError("X_rows and y must be non-empty and equal length")
        if any(len(r) != len(cols) for r in X_rows):
            raise ValidationError("Every row must match feature_columns length")
        X = np.asarray(X_rows, dtype=np.float64)
        y_arr = np.asarray(y)
        if not np.all(np.isfinite(X)):
            raise ValidationError("Non-finite feature values rejected")

        ds_sha = sha256_bytes(strict_json_dumps({"X": [list(r) for r in X_rows], "y": y_arr.tolist(), "cols": list(cols)}).encode("utf-8"))
        mem_rep = self.resources.verify_enforcement().to_dict()

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
            KnowledgeAtlas(self.workspace_dir / "knowledge_atlas.sqlite3") as atlas,
        ):
            store.register_dataset(DatasetSpec(dataset_id, "v1", (len(X_rows), len(cols)), "float64", cols, ds_sha))
            atlas.upsert_node(
                f"dataset:{dataset_id}:{ds_sha[:12]}",
                "dataset",
                dataset_id,
                status="OBSERVED",
                metadata={"shape": [len(X_rows), len(cols)], "columns": list(cols), "content_sha256": ds_sha},
                provenance={"run_id": run_id},
            )

            # 1. Knowledge Retrieval
            ksum = self._retrieve_knowledge(atlas)
            ledger.append(f"{run_id}:knowledge", "KNOWLEDGE_RETRIEVED", ksum, actor="amde_v8.pipeline")

            # 2. Candidate Generation
            candidates = self.strategy.propose_candidates(
                {"task": task, "refuted_ids": ksum["refuted_ids"], "extra_candidates": list(extra_candidates)},
                budget=budget,
            )

            # 3. Experiment Planning
            plan_doc = {
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "task": task,
                "metric_id": metric,
                "dataset_id": dataset_id,
                "dataset_sha256": ds_sha,
                "cv_folds": cv_folds,
                "seed": seed,
                "budget": budget,
                "strategy": self.strategy.name,
                "candidates": candidates,
                "memory_enforcement": mem_rep,
            }
            plan_sha = registry.put_bytes(strict_json_dumps(plan_doc).encode("utf-8"))
            ledger.append(f"{run_id}:plan", "EXPERIMENT_PLANNED", {"plan_sha256": plan_sha, "count": len(candidates)}, actor="amde_v8.pipeline")

            # Duplicate-group-aware splits (PR-003)
            group_ids: dict[str, int] = {}
            groups = []
            for row in X_rows:
                rh = sha256_bytes(strict_json_dumps(list(row)).encode("utf-8"))[:16]
                if rh not in group_ids:
                    group_ids[rh] = len(group_ids)
                groups.append(group_ids[rh])
            if len(group_ids) < cv_folds:
                raise ValidationError(f"Insufficient distinct feature groups ({len(group_ids)}) for {cv_folds} folds")
            splits = list(GroupKFold(n_splits=cv_folds).split(X, y_arr, np.asarray(groups, dtype=np.int64)))
            for tr, va in splits:
                assert_zero_duplicate_leakage([X_rows[i] for i in tr], [X_rows[i] for i in va])

            # 4. Execution with per-candidate failure isolation & metric-bound cache (PR-004)
            results: list[dict[str, Any]] = []
            failed: list[dict[str, Any]] = []
            cache_hits = 0
            with self.resources.reserve_threads("v8_slice1_exec", 1):
                for cand in candidates:
                    cid = str(cand["candidate_id"])
                    family = str(cand["family"])
                    params = dict(cand.get("params", {}))
                    cache_key = (ds_sha, task, metric, cv_folds, cid, family, strict_json_dumps(params), seed)
                    try:
                        if cache_key in self._eval_cache:
                            score, std = self._eval_cache[cache_key]
                            cache_hits += 1
                        else:
                            if task == "classification":
                                if family == "logistic_regression":
                                    est = make_pipeline(
                                        StandardScaler(),
                                        build_logistic_regression(
                                            c_value=float(params.get("C", 1.0)),
                                            max_iter=500,
                                            random_state=seed,
                                        ),
                                    )
                                elif family == "random_forest":
                                    est = RandomForestClassifier(n_estimators=int(params.get("n_estimators", 32)), max_depth=params.get("max_depth"), random_state=seed)
                                else:
                                    raise ValidationError(f"Unsupported candidate family: {family!r}")
                            else:
                                if family == "ridge":
                                    est = make_pipeline(StandardScaler(), Ridge(alpha=float(params.get("alpha", 1.0))))
                                elif family == "random_forest":
                                    est = RandomForestRegressor(n_estimators=int(params.get("n_estimators", 32)), max_depth=params.get("max_depth"), random_state=seed)
                                else:
                                    raise ValidationError(f"Unsupported candidate family: {family!r}")
                            folds = cross_val_score(est, X, y_arr, cv=splits, scoring=metric)
                            score = float(np.mean(folds))
                            std = float(np.std(folds))
                            self._eval_cache[cache_key] = (score, std)
                        exp_rec = {"candidate": cand, "cv_score": score, "cv_std": std, "feature_columns": list(cols)}
                        art_sha = registry.put_bytes(strict_json_dumps(exp_rec).encode("utf-8"))
                        store.record_experiment(
                            f"{run_id}:{cid}",
                            dataset_id,
                            cid,
                            metric,
                            score,
                            seed,
                            {"family": cand["family"], "cv_std": std},
                            artifact_sha256=art_sha,
                        )
                        results.append({"candidate_id": cid, "candidate": cand, "cv_score": score, "cv_std": std, "artifact_sha256": art_sha})
                    except Exception as exc:
                        failed.append({"candidate_id": cid, "error_class": type(exc).__name__, "message": str(exc)})
                        ledger.append(f"{run_id}:fail:{cid}", "CANDIDATE_FAILED", {"candidate_id": cid, "error": str(exc)}, actor="amde_v8.pipeline")

            replay_spec_doc: dict[str, Any] | None = None
            ver_receipt_dict: dict[str, Any] | None = None
            if not results:
                status = "FAILED"
                best = None
                ver_res: dict[str, Any] = {"verdict": "REJECTED", "reason": "all_candidates_failed"}
                chal_res: dict[str, Any] = {"verdict": "CHALLENGED", "issues": ["no_succeeded_candidate"]}
                winner_sha = None
            else:
                best = max(results, key=lambda r: (r["cv_score"], -r["cv_std"], r["candidate_id"]))
                winner_sha = str(best["artifact_sha256"])

                # 5. Independent Verification & Challenger (separation of duties!)
                win_fam = str(best["candidate"]["family"])
                win_prep = "StandardScaler" if win_fam in ("logistic_regression", "ridge") else "none"
                tol_policy = TolerancePolicy(mode="deterministic_fp", abs_tol=1e-12, rel_tol=0.0)
                replay_spec = TaskReplaySpec(
                    orchestrator_id="discovery_pipeline",
                    task_id=f"{run_id}:{best['candidate_id']}",
                    objective=f"{task}:{metric}",
                    adapter_id="discovery_pipeline",
                    adapter_version="8.0.0",
                    input_digest_sha256=ds_sha,
                    preprocessing_spec={"kind": win_prep, "feature_columns": list(cols)},
                    split_spec={"method": "GroupKFold", "cv_folds": int(cv_folds)},
                    seed=int(seed),
                    resource_budget={"max_threads": int(max(1, self.resources.profile.max_threads))},
                    search_space={"family": win_fam, "params": dict(best["candidate"].get("params", {}))},
                    constraints={"zero_duplicate_leakage": True, "min_margin_over_dummy": float(min_margin_over_dummy)},
                    environment_fingerprint=default_environment_fingerprint(),
                    output_contract={
                        "metric_id": metric,
                        "direction": "maximize" if metric in ("accuracy", "r2", "f1_macro", "balanced_accuracy") else "minimize",
                    },
                    tolerance_policy=tol_policy,
                )
                replay_spec_doc = replay_spec.to_dict()
                verifier = ReplayIndependentVerifier(registry)
                ver_res = verifier.verify(
                    winner_sha,
                    {
                        "X_rows": X_rows,
                        "y": y,
                        "feature_columns": cols,
                        "cv_folds": cv_folds,
                        "seed": seed,
                        "task": task,
                        "metric_id": metric,
                        "replay_spec": replay_spec,
                        "expected_spec_sha256": replay_spec.spec_sha256(),
                        "tolerance_policy": tol_policy,
                    },
                )
                raw_receipt = ver_res.get("receipt")
                parsed_receipt = VerificationReceipt.from_dict(raw_receipt) if isinstance(raw_receipt, Mapping) else None
                ver_receipt_dict = None if parsed_receipt is None else parsed_receipt.to_dict()
                truthful_status, _ = resolve_truthful_status(
                    eval_ok=True,
                    receipt=parsed_receipt,
                    expected_spec=replay_spec,
                    expected_artifact_digest=winner_sha,
                )
                challenger = BaselineMarginChallenger()
                chal_res = challenger.challenge(
                    {"task": task, "metric_id": metric, "cv_score": best["cv_score"], "cv_std": best["cv_std"]},
                    {
                        "X_rows": X_rows,
                        "y": y,
                        "cv_folds": cv_folds,
                        "min_margin_over_dummy": min_margin_over_dummy,
                    },
                )
                if truthful_status != TruthfulVerificationStatus.VERIFIED:
                    status = truthful_status.value
                elif chal_res["verdict"] != "PASSED":
                    status = "CHALLENGED"
                else:
                    status = "VERIFIED"

                # Record graph nodes & edges in KnowledgeAtlas
                alg_id = f"alg:{best['candidate']['family']}"
                exp_id = f"exp:{run_id}:{best['candidate_id']}"
                ev_id = f"ev:{winner_sha[:16]}"
                atlas.upsert_node(alg_id, "algorithm", best["candidate"]["family"], status=status, metadata=best["candidate"], provenance={"run_id": run_id})
                atlas.upsert_node(exp_id, "experiment", f"{run_id}:{best['candidate_id']}", status=status, metadata={"cv_score": best["cv_score"], "metric_id": metric, "receipt_sha256": None if parsed_receipt is None else parsed_receipt.receipt_sha256}, provenance={"run_id": run_id})
                atlas.upsert_node(ev_id, "evidence", f"replay:{winner_sha[:12]}", status=status, metadata={"verifier": ver_res, "challenger": chal_res, "replay_spec_sha256": replay_spec.spec_sha256()}, provenance={"artifact_sha256": winner_sha})
                atlas.add_edge(exp_id, "DERIVED_FROM", alg_id, evidence={"run_id": run_id})
                atlas.add_edge(exp_id, "EVALUATED_ON", f"dataset:{dataset_id}:{ds_sha[:12]}", evidence={"metric_id": metric})
                atlas.add_edge(exp_id, "VERIFIED_BY", ev_id, evidence={"verdict": status})

            # Shadow-mode optimizer routing telemetry (observational ONLY; zero change to candidate winner!)
            shadow_route_summary: dict[str, Any] | None = None
            try:
                from amde_v8.geometry import estimate_feature_conditioning
                from amde_v8.optimizer_router import RegimeAwareOptimizerRouter, WorkloadProfile

                feat_cond = estimate_feature_conditioning(X[splits[0][0]].tolist()).to_dict()
                geom_shadow = {"uses_heldout": False, "runtime_ms": feat_cond["runtime_ms"], "metrics": {"feature_condition_ratio": feat_cond}}
                prof_shadow = WorkloadProfile(is_full_batch=True, is_deterministic=True, dim=len(cols), n_samples=len(splits[0][0]))
                sdec = RegimeAwareOptimizerRouter().route(geom_shadow, prof_shadow, evidence_refs=[f"run:{run_id}"])
                shadow_route_summary = {"mode": "SHADOW_ONLY_NO_BEHAVIOR_CHANGE", "regime": sdec.regime, "status": sdec.status, "recommended_optimizer": sdec.chosen_optimizer, "rationale": sdec.rationale}
            except Exception as exc:
                shadow_route_summary = {"mode": "SHADOW_ONLY_ERROR", "error": f"{type(exc).__name__}:{exc}"}

            # 6. Evidence Recording
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            atlas_sum = atlas.summary()
            report_payload = {
                "run_id": run_id,
                "status": status,
                "dataset_sha256": ds_sha,
                "best": best,
                "failed_candidates": failed,
                "verdict_verifier": ver_res,
                "verdict_challenger": chal_res,
                "knowledge_summary": ksum,
                "memory_report": mem_rep,
                "plan_artifact_sha256": plan_sha,
                "elapsed_ms": elapsed_ms,
                "atlas_summary": atlas_sum,
                "shadow_route_summary": shadow_route_summary,
                "replay_spec": replay_spec_doc,
                "verification_receipt": ver_receipt_dict,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(report_payload).encode("utf-8"))
            ledger.append(f"{run_id}:done", "DISCOVERY_COMPLETED", {"status": status, "report_sha256": rep_sha, "winner_sha256": winner_sha}, actor="amde_v8.verifier")
            ok_chain, head_seq, chain_msg = ledger.verify_chain_streaming()
            if not ok_chain:
                raise RuntimeError(f"WAL ledger verification failed after Slice 1 run: {chain_msg}")

        return DiscoveryRunReport(
            run_id=run_id,
            status=status,
            task=task,
            metric_id=metric,
            dataset_sha256=ds_sha,
            best_candidate_id=best["candidate_id"] if best else None,
            best_cv_score=round(float(best["cv_score"]), 6) if best else None,
            cache_hits=cache_hits,
            candidates_planned=len(candidates),
            candidates_succeeded=len(results),
            candidates_failed=len(failed),
            verdict_verifier=ver_res,
            verdict_challenger=chal_res,
            memory_report=mem_rep,
            knowledge_summary=ksum,
            plan_artifact_sha256=plan_sha,
            winner_artifact_sha256=winner_sha,
            report_artifact_sha256=rep_sha,
            ledger_head_seq=head_seq,
            elapsed_ms=elapsed_ms,
            atlas_summary=atlas_sum,
            shadow_route_summary=shadow_route_summary,
            verification_receipt=ver_receipt_dict,
        )
