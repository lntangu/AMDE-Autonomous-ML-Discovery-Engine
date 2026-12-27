"""End-to-end executable vertical slices: Discovery Slice & AIM Model Foundry (AMF) Slice."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .amf import (
    LicensePolicy,
    ModelCard,
    ModelPortfolio,
    ModelRegistry,
    OptimizationExperimentConfig,
    OptimizationLab,
    OptimizationMethod,
    RoutingConstraints,
    build_default_amde_benchmark_suite,
)
from .amf.benchmark import BenchmarkTask, ModelOutput
from .amf.lifecycle import ModelLifecycleController
from .amf.optimization import quantize_weights_numpy
from .contracts import (
    AuthorityRole,
    EvidencePointer,
    ModelLifecycleState,
    ModelProvenanceKind,
    ResourceBudget,
    SplitRole,
    TestOutcome,
    VerificationDecision,
    VerificationPolicy,
    sha256_bytes,
    sha256_canonical,
)
from .data import build_foundation_task_suite
from .artifacts import (
    ArtifactStore,
    ReplayManifest,
    capture_minimal_environment,
    replay_and_verify_bundle,
    write_evidence_bundle,
)
from .ledger_wal import WalEventLedger
from .experiments import AllOutcomeLedger, PreregisteredExperimentPlan, RunOutcomeRecord
from .ir import (
    canonicalize_program,
    make_adam_like_program,
    make_momentum_program,
    negotiate_backend,
    validate_program,
)
from .isolation import run_isolated_candidate_worker
from .memory import ContinualKnowledgeStore, KnowledgeEntry
from .resource_v2 import ResourceControllerV2
from .verification import IndependentVerificationAuthority


def run_discovery_vertical_slice(
    work_dir: str | Path,
    *,
    requested_backend: str = "compiled_numpy",
    steps: int = 12,
    lr: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Task -> candidate -> validation -> bounded execution -> independent verification
    -> evidence -> ledger -> replay -> report (+ experiment ledger & continual memory ingest)."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    budget = ResourceBudget(max_logical_threads=4, worker_threads=1, max_wall_seconds=30.0)
    ctrl = ResourceControllerV2.from_budget(budget, disk_root=root, profile_id="DISCOVERY_SLICE")
    store = ArtifactStore(root / "artifacts")
    ledger_db = root / "ledger" / "aim_ultra_events.sqlite"
    ledger_jsonl = root / "ledger" / "events.jsonl"
    ledger = WalEventLedger(ledger_db)
    try:
        return _run_discovery_vertical_slice_inner(
            root, ledger=ledger, ledger_jsonl=ledger_jsonl, budget=budget, ctrl=ctrl, store=store,
            requested_backend=requested_backend, steps=steps, lr=lr, seed=seed,
        )
    finally:
        ledger.close()


def _run_discovery_vertical_slice_inner(
    root: Path,
    *,
    ledger: WalEventLedger,
    ledger_jsonl: Path,
    budget: ResourceBudget,
    ctrl: ResourceControllerV2,
    store: ArtifactStore,
    requested_backend: str,
    steps: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    policy = VerificationPolicy(property_test_trials=12, property_test_seed=seed, require_formal_bounds=False)
    verifier = IndependentVerificationAuthority(
        policy, resource_controller=ctrl, artifact_store=store, ledger=ledger
    )

    # 1. Task suite with materialized probe fingerprints & generator-family separation
    train_tasks, val_tasks, ood_tasks = build_foundation_task_suite()
    task = train_tasks[0]
    dim = int(task.x0.size)
    rng = np.random.default_rng(task.seed)
    weights = np.geomspace(1.0, float(task.params["cond"]), dim)
    target = rng.normal(0.0, 0.5, size=dim)
    x0 = rng.normal(1.5, 0.5, size=dim)

    # 2. Candidate proposal + validation + canonicalization
    raw_cand = make_adam_like_program(beta1=0.9, beta2=0.999)
    cost = validate_program(raw_cand)
    canon = canonicalize_program(raw_cand)
    cand = canon.canonical_program

    # 3. Backend negotiation + bounded isolated execution
    backend_rec, _ = negotiate_backend(requested_backend)
    with ctrl.reserve("discovery_worker", threads=1, processes=1):
        worker_res = run_isolated_candidate_worker(
            {
                "action": "eval_quad",
                "program": cand.to_dict(include_metadata=False),
                "backend": requested_backend,
                "weights": weights.tolist(),
                "target": target.tolist(),
                "x0": x0.tolist(),
                "steps": steps,
                "lr": lr,
            },
            budget=budget,
            resource_controller=ctrl,
        )
    if not worker_res.ok or worker_res.response is None:
        raise RuntimeError(f"Isolated worker failed: {worker_res.error}")

    # 4. Independent Verification Authority
    v_report = verifier.verify_candidate(
        cand,
        requested_backend=requested_backend,
        test_task_weights=weights.tolist(),
        test_task_target=target.tolist(),
        test_x0=x0.tolist(),
        steps=steps,
        lr=lr,
        use_isolated_worker=True,
    )
    if v_report.decision != VerificationDecision.PASS:
        raise RuntimeError(f"Candidate failed independent verification: {v_report.failures}")

    # 5. EvidenceBundle + ReplayManifest + WalEventLedger (+ JSONL export parity)
    final_loss = float(worker_res.response["final_loss"])
    final_x = tuple(float(v) for v in worker_res.response["final_x"])
    expected_result_sha = sha256_canonical(
        {
            "program_hash": cand.structural_hash(),
            "final_loss": round(final_loss, 12),
            "final_x": [round(v, 12) for v in final_x],
        }
    )
    bundle_dir = root / "bundles" / "discovery_slice_001"
    replay_manifest = ReplayManifest(
        bundle_id="discovery_slice_001",
        kind="discovery_rollout",
        program_dict=cand.to_dict(include_metadata=False),
        task_spec={"task_id": task.task_id, "weights": weights.tolist(), "target": target.tolist(), "x0": x0.tolist()},
        backend=backend_rec,
        seed=seed,
        steps=steps,
        lr=lr,
        expected_final_loss=final_loss,
        expected_final_x=final_x,
        expected_result_sha256=expected_result_sha,
        reproduction_command=(
            f"python -c \"from amde.aim_ultra.artifacts import replay_and_verify_bundle; "
            f"print(replay_and_verify_bundle(r'{bundle_dir}').to_dict())\""
        ),
        environment=capture_minimal_environment(),
    )
    bundle_info = write_evidence_bundle(
        bundle_dir,
        bundle_id="discovery_slice_001",
        manifest={
            "task_fingerprint_sha256": task.task_fingerprint_sha256(),
            "dataset_materialized_sha256": task.probe_fingerprint.materialized_sha256,
            "candidate_hash": cand.structural_hash(),
            "static_cost": cost.to_dict(),
            "canonical_rules_applied": list(canon.rules_applied),
            "verification_decision": v_report.decision.value,
            "verification_policy_hash": verifier.policy_hash,
            "backend": backend_rec.to_dict(),
            "final_loss": final_loss,
            "resource_totals": ctrl.snapshot_totals(),
        },
        replay_manifest=replay_manifest,
    )

    bundle_ev = ledger.append(
        "EVIDENCE_BUNDLE_SEALED",
        {"bundle_id": "discovery_slice_001", "bundle_sha256": bundle_info["bundle_sha256"]},
        actor_role=AuthorityRole.VERIFIER,
    )

    # 6. Replay check
    replay_res = replay_and_verify_bundle(bundle_dir)

    # 7. Preregistered experiment record + continual memory verified ingest
    plan = PreregisteredExperimentPlan(
        plan_id="slice_exp_001",
        hypothesis_id="H_SLICE_001",
        hypothesis_statement="Smoke vertical slice records matched-backend outcome honestly",
        primary_metric="final_loss",
        higher_is_better=False,
        arms=("sgd_baseline", "adam_like_candidate"),
        seeds=(seed,),
        dataset_fingerprints=(task.probe_fingerprint.summary(),),
        train_families=tuple(sorted({t.generator_family for t in train_tasks + val_tasks})),
        holdout_families=tuple(sorted({t.generator_family for t in ood_tasks})),
        evaluator_policy_hash=verifier.policy_hash,
        required_backend_id=backend_rec.backend_id,
        compute_budget=budget,
    )
    exp_ledger = AllOutcomeLedger(plan)
    exp_ledger.record(
        RunOutcomeRecord(
            plan_hash=plan.plan_hash(),
            run_id="r_cand_1",
            arm="adam_like_candidate",
            seed=seed,
            cluster_id=task.generator_family,
            generator_family=task.generator_family,
            split_role=SplitRole.TRAIN,
            backend_id=backend_rec.backend_id,
            outcome=TestOutcome.PASSED,
            metric_value=final_loss,
            resource_snapshot=worker_res.resource_snapshot,
            evidence_pointer=v_report.evidence_pointers[0] if v_report.evidence_pointers else None,
        )
    )
    mem = ContinualKnowledgeStore(ledger=ledger, artifact_store=store)
    mem_res = mem.ingest(
        KnowledgeEntry(
            entry_id="traj_slice_001",
            kind="trajectory_success",
            key=f"final_loss:{task.task_id}:{cand.structural_hash()[:12]}",
            value=round(final_loss, 8),
            source_role=AuthorityRole.VERIFIER,
            split_role=SplitRole.TRAIN,
            generator_family=task.generator_family,
            verified=True,
            dataset_materialized_sha256=task.probe_fingerprint.materialized_sha256,
            evidence_pointer=v_report.evidence_pointers[0],
        )
    )

    from .evidence import AppendOnlyEventLedger

    chain_status = ledger.verify_chain(
        require_anchor=(ledger.anchor_path.exists() or ledger.anchor_path.is_symlink())
    )
    export_info = ledger.export_jsonl(ledger_jsonl)
    jsonl_check = AppendOnlyEventLedger(ledger_jsonl).verify_chain(require_anchor=True)
    chain_status["jsonl_parity_verified"] = bool(
        chain_status["valid"]
        and jsonl_check["valid"]
        and chain_status["count"] == jsonl_check["count"] == export_info["count"]
        and chain_status["head_sha256"] == jsonl_check["head_sha256"] == export_info["head_sha256"]
    )
    store_ok, store_bad = store.verify_all()
    return {
        "slice": "discovery",
        "passed": (
            v_report.decision == VerificationDecision.PASS
            and replay_res.outcome.value == "VERIFIED_MATCH"
            and chain_status["valid"]
            and chain_status["jsonl_parity_verified"]
            and store_ok
            and mem_res["status"] == "INGESTED"
        ),
        "task_id": task.task_id,
        "candidate_hash": cand.structural_hash(),
        "backend": backend_rec.to_dict(),
        "initial_loss": worker_res.response["initial_loss"],
        "final_loss": final_loss,
        "verification": v_report.to_dict(),
        "replay": replay_res.to_dict(),
        "bundle": bundle_info,
        "ledger_chain": chain_status,
        "ledger_last_seq": bundle_ev["seq"],
        "artifact_store_ok": store_ok,
        "artifact_store_bad": store_bad,
        "experiment_summary": exp_ledger.summary_report(),
        "memory_ingest": mem_res,
        "resource_totals": ctrl.snapshot_totals(),
    }


def _make_fixture_predictor(
    *,
    accuracy_mode: str,
    rng_seed: int = 7,
) -> Any:
    """Deterministic FIXTURE_SIMULATED predictor (clearly labeled — NOT a real LLM!)."""
    momentum_json = json.dumps(make_momentum_program(0.9).to_dict(include_metadata=False))

    def _predict(task: BenchmarkTask) -> ModelOutput:
        if task.category == "typed_algir_proposal":
            if accuracy_mode == "baseline":
                return ModelOutput(text="{not-valid-json", confidence=0.4, tokens_in=32, tokens_out=8)
            return ModelOutput(text=momentum_json, confidence=0.92, tokens_in=48, tokens_out=64)
        if task.category == "structured_output_validity":
            if accuracy_mode == "baseline":
                return ModelOutput(text=json.dumps({"decision": "PASS"}), confidence=0.5, tokens_in=24, tokens_out=12)
            return ModelOutput(
                text=json.dumps({"decision": "PASS", "policy_hash": "a" * 64, "evidence_sha256": "b" * 64}),
                confidence=0.95,
                tokens_in=30,
                tokens_out=25,
            )
        if task.category == "tool_calling_orchestration":
            return ModelOutput(
                text=json.dumps({"tool": task.expected["tool"], "args": task.expected["args"]}),
                confidence=0.9,
                tokens_in=32,
                tokens_out=20,
            )
        ans = task.expected["answer"]
        if accuracy_mode == "baseline" and task.is_heldout:
            ans = "yes"
        return ModelOutput(
            text=json.dumps({"answer": ans}),
            confidence=0.88 if accuracy_mode != "baseline" else 0.65,
            tokens_in=task.context_tokens_est,
            tokens_out=16,
            subjective_score=0.9 if accuracy_mode != "baseline" else 0.6,
        )

    return _predict


def run_amf_vertical_slice(work_dir: str | Path) -> dict[str, Any]:
    """Registry -> license/provenance check -> benchmark -> optimization experiment record
    -> parent/child evaluation -> qualification -> storage -> portfolio routing -> rollback/replay."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(root / "amf_artifacts")
    ledger_db = root / "amf_ledger" / "amf_events.sqlite"
    ledger_jsonl = root / "amf_ledger" / "events.jsonl"
    ledger = WalEventLedger(ledger_db)
    try:
        return _run_amf_vertical_slice_inner(
            root, ledger=ledger, ledger_jsonl=ledger_jsonl, store=store,
        )
    finally:
        ledger.close()


def _run_amf_vertical_slice_inner(
    root: Path,
    *,
    ledger: WalEventLedger,
    ledger_jsonl: Path,
    store: ArtifactStore,
) -> dict[str, Any]:
    registry = ModelRegistry(license_policy=LicensePolicy())
    lifecycle = ModelLifecycleController(registry, ledger=ledger)
    lab = OptimizationLab()
    suite = build_default_amde_benchmark_suite()

    # Deterministic small fixture weight matrix (clearly marked FIXTURE_SIMULATED!)
    rng = np.random.default_rng(1234)
    parent_weights = rng.normal(0.0, 0.25, size=(64, 64)).astype(np.float32)
    parent_w_sha = sha256_bytes(parent_weights.tobytes(order="C"))
    tok_sha = sha256_bytes(b"aim-ultra-fixture-tokenizer-v1")

    baseline_card = ModelCard(
        model_id="fixture-baseline-v1",
        family="fixture_router",
        architecture="deterministic_fixture",
        version="1.0.0",
        source_provider="aim_ultra_local_fixture",
        artifact_ref="fixture://baseline-v1",
        license_id="internal-synthetic-fixture",
        permitted_usage=("research", "evaluation"),
        provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        weight_sha256=sha256_bytes(b"baseline-fixture-weights"),
        tokenizer_sha256=tok_sha,
        parameter_count=4096,
        context_length=4096,
        capabilities=("routing", "structured_output"),
        estimated_ram_mib=32.0,
    )
    parent_card = ModelCard(
        model_id="fixture-parent-fp32",
        family="fixture_coder",
        architecture="deterministic_fixture",
        version="1.0.0",
        source_provider="aim_ultra_local_fixture",
        artifact_ref="fixture://parent-fp32",
        license_id="internal-synthetic-fixture",
        permitted_usage=("research", "evaluation"),
        provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        weight_sha256=parent_w_sha,
        tokenizer_sha256=tok_sha,
        parameter_count=4096,
        context_length=8192,
        capabilities=("typed_algir_proposal", "algorithm_reasoning", "tool_calling_orchestration"),
        estimated_ram_mib=64.0,
    )
    denied_card = ModelCard(
        model_id="restricted-license-decoy",
        family="external_restricted",
        architecture="unknown",
        version="1.0.0",
        source_provider="external_catalog_only",
        artifact_ref="https://example.invalid/restricted",
        license_id="proprietary-non-research",
        permitted_usage=("evaluation",),
        provenance_kind=ModelProvenanceKind.REAL_MODEL_REMOTE,
        weight_sha256=None,
        estimated_ram_mib=16384.0,
    )

    # 1. Discover metadata ONLY (no weight downloads!)
    for card in (baseline_card, parent_card, denied_card):
        registry.discover(card)
        lifecycle.register_discovered(card.model_id)

    # 2. Eligibility / license / provenance checks
    denied_elig = registry.check_eligibility(denied_card.model_id)
    base_elig = registry.check_eligibility(baseline_card.model_id, raise_on_failure=True)
    parent_elig = registry.check_eligibility(parent_card.model_id, raise_on_failure=True)
    # Record acquisition honestly as skipped_unauthorized for remote decoy and fixture_materialized for local fixture.
    registry.record_weight_acquisition(denied_card.model_id, authorized=False)
    registry.record_weight_acquisition(
        parent_card.model_id,
        authorized=True,
        local_path="in-memory-fixture",
        verified_weight_sha256=parent_w_sha,
        mode="fixture_materialized",
        reason="Deterministic in-memory NumPy fixture weights (NOT real LLM weights)",
    )

    lifecycle.transition(baseline_card.model_id, ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="eligible")
    lifecycle.transition(parent_card.model_id, ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="eligible")

    # 3. Benchmark evaluation (AMDE 7-category suite)
    base_rep = suite.evaluate(baseline_card.model_id, _make_fixture_predictor(accuracy_mode="baseline"))
    parent_rep = suite.evaluate(parent_card.model_id, _make_fixture_predictor(accuracy_mode="parent"))
    base_art = store.put_json(base_rep.to_dict(), kind="amf_benchmark_report")
    parent_art = store.put_json(parent_rep.to_dict(), kind="amf_benchmark_report")
    parent_ev = ledger.append("AMF_BENCHMARK", {"model_id": parent_card.model_id, "sha256": parent_art}, actor_role=AuthorityRole.VERIFIER)
    parent_ptr = EvidencePointer(parent_art, "amf_benchmark_report", "parent_fp32_eval", int(parent_ev["seq"]), parent_ev["event_sha256"])

    lifecycle.transition(baseline_card.model_id, ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="benchmarked", benchmark_report=base_rep)
    lifecycle.transition(parent_card.model_id, ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="benchmarked", benchmark_report=parent_rep)
    lifecycle.transition(parent_card.model_id, ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="candidate_for_slot")
    lifecycle.transition(
        parent_card.model_id,
        ModelLifecycleState.QUALIFIED,
        role=AuthorityRole.PROMOTION_GATE,
        reason="qualified_fixture_only",
        benchmark_report=parent_rep,
        reference_report=base_rep,
        evidence_pointer=parent_ptr,
        allow_fixture_promotion=True,
    )
    lifecycle.transition(
        parent_card.model_id,
        ModelLifecycleState.ACTIVE,
        role=AuthorityRole.PROMOTION_GATE,
        reason="activated_primary_fixture",
        evidence_pointer=parent_ptr,
        slot="algir_proposer",
        allow_fixture_promotion=True,
    )

    # 4. Optimization Lab: real deterministic int8 quantization + parent/child/baseline comparison
    opt_cfg = OptimizationExperimentConfig(
        experiment_id="opt_int8_001",
        method=OptimizationMethod.QUANTIZATION,
        mode="int8",
        parent_model_ids=(parent_card.model_id,),
        child_model_id="fixture-child-int8",
        hyperparams={"scheme": "symmetric_per_tensor"},
        max_allowed_latency_regression_ratio=5.0,  # Matches training.py fixture tolerance; sub-ms calls fluctuate on shared CI runners.
        provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
    )
    _, w_metrics = quantize_weights_numpy(parent_weights, "int8")
    child_card = OptimizationLab.build_child_model_card(parent_card, opt_cfg, weight_metrics=w_metrics)
    registry.discover(child_card)
    lifecycle.register_discovered(child_card.model_id)
    registry.check_eligibility(child_card.model_id, raise_on_failure=True)
    child_rep = suite.evaluate(child_card.model_id, _make_fixture_predictor(accuracy_mode="child"))
    opt_rec = lab.compare_and_record(
        opt_cfg,
        parent_report=parent_rep,
        baseline_report=base_rep,
        child_report=child_rep,
        weight_metrics=w_metrics,
        raise_on_regression=True,
    )
    opt_art = store.put_json(opt_rec.to_dict(), kind="amf_optimization_record")
    opt_ev = ledger.append("AMF_OPTIMIZATION", {"experiment_id": opt_cfg.experiment_id, "sha256": opt_art}, actor_role=AuthorityRole.VERIFIER)
    child_ptr = EvidencePointer(opt_art, "amf_optimization_record", "child_int8_opt", int(opt_ev["seq"]), opt_ev["event_sha256"])

    lifecycle.transition(child_card.model_id, ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="eligible")
    lifecycle.transition(child_card.model_id, ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="benchmarked", benchmark_report=child_rep)
    lifecycle.transition(child_card.model_id, ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="optimized_candidate")
    lifecycle.transition(
        child_card.model_id,
        ModelLifecycleState.QUALIFIED,
        role=AuthorityRole.PROMOTION_GATE,
        reason="qualified_after_parent_comparison",
        benchmark_report=child_rep,
        reference_report=parent_rep,
        evidence_pointer=child_ptr,
        allow_fixture_promotion=True,
    )

    # 5. Portfolio routing + uncertainty fallback while child=QUALIFIED and parent=ACTIVE
    # Note: fixture predictor models infrastructure contracts only; it does NOT run quantized matmuls.
    portfolio = ModelPortfolio(registry, lifecycle_controller=lifecycle)
    portfolio.register_route(
        "typed_algir_proposal",
        [child_card.model_id, parent_card.model_id],
        expected_latency_ms={child_card.model_id: 2.0, parent_card.model_id: 5.0},
    )
    route_normal = portfolio.route("typed_algir_proposal", constraints=RoutingConstraints(), primary_uncertainty=0.1)
    route_fallback = portfolio.route("typed_algir_proposal", constraints=RoutingConstraints(), primary_uncertainty=0.8)

    lifecycle.transition(
        child_card.model_id,
        ModelLifecycleState.ACTIVE,
        role=AuthorityRole.PROMOTION_GATE,
        reason="promoted_int8_child",
        evidence_pointer=child_ptr,
        slot="algir_proposer",
        allow_fixture_promotion=True,
    )

    # 6. Rollback slot back to parent + write sealed AMF bundle
    restored_id = lifecycle.rollback_slot("algir_proposer", role=AuthorityRole.PROMOTION_GATE, reason="slice_rollback_proof", evidence_pointer=parent_ptr)
    bundle_info = write_evidence_bundle(
        root / "amf_bundles" / "amf_slice_001",
        bundle_id="amf_slice_001",
        manifest={
            "is_fixture_simulated": True,
            "denied_model_blocked": not denied_elig.eligible,
            "denied_reasons": list(denied_elig.reasons),
            "baseline_accuracy": base_rep.overall_accuracy,
            "parent_accuracy": parent_rep.overall_accuracy,
            "child_accuracy": child_rep.overall_accuracy,
            "optimization_record": opt_rec.to_dict(),
            "route_normal_selected": route_normal.selected_model_id,
            "route_fallback_selected": route_fallback.selected_model_id,
            "restored_after_rollback": restored_id,
        },
    )
    from .evidence import AppendOnlyEventLedger

    chain_status = ledger.verify_chain(
        require_anchor=(ledger.anchor_path.exists() or ledger.anchor_path.is_symlink())
    )
    export_info = ledger.export_jsonl(ledger_jsonl)
    jsonl_check = AppendOnlyEventLedger(ledger_jsonl).verify_chain(require_anchor=True)
    chain_status["jsonl_parity_verified"] = bool(
        chain_status["valid"]
        and jsonl_check["valid"]
        and chain_status["count"] == jsonl_check["count"] == export_info["count"]
        and chain_status["head_sha256"] == jsonl_check["head_sha256"] == export_info["head_sha256"]
    )
    store_ok, store_bad = store.verify_all()
    return {
        "slice": "amf",
        "is_fixture_simulated": True,
        "passed": (
            (not denied_elig.eligible)
            and base_elig.eligible
            and parent_elig.eligible
            and opt_rec.passed_quality_gate
            and route_normal.selected_model_id == child_card.model_id
            and route_fallback.selected_model_id == parent_card.model_id
            and restored_id == parent_card.model_id
            and chain_status["valid"]
            and chain_status["jsonl_parity_verified"]
            and store_ok
        ),
        "denied_eligibility": denied_elig.to_dict(),
        "baseline_report_summary": {"model_id": base_rep.model_id, "accuracy": base_rep.overall_accuracy, "invalid_rate": base_rep.invalid_output_rate},
        "parent_report_summary": {"model_id": parent_rep.model_id, "accuracy": parent_rep.overall_accuracy, "invalid_rate": parent_rep.invalid_output_rate},
        "child_report_summary": {"model_id": child_rep.model_id, "accuracy": child_rep.overall_accuracy, "invalid_rate": child_rep.invalid_output_rate},
        "optimization_record": opt_rec.to_dict(),
        "route_normal": route_normal.to_dict(),
        "route_fallback": route_fallback.to_dict(),
        "rolled_back_to": restored_id,
        "lifecycle_transitions": len(lifecycle.history()),
        "bundle": bundle_info,
        "ledger_chain": chain_status,
        "artifact_store_ok": store_ok,
        "artifact_store_bad": store_bad,
    }
