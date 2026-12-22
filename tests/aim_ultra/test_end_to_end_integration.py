"""M6 Black-Box End-to-End Integration & Qualification Gate Tests."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
from typing import Any

import pytest

from amde.aim_ultra import cli
from amde.aim_ultra.alg_portfolio import MultiDomainAlgorithmPortfolio
from amde.aim_ultra.amf import (
    LicensePolicy,
    MicroCausalLM,
    ModelCard,
    ModelLifecycleController,
    ModelRegistry,
    build_default_amde_benchmark_suite,
    check_phase_f_readiness,
    run_local_specialization_and_compression,
    save_safetensors_checkpoint,
)
from amde.aim_ultra.challenger import DiverseChallengerEnv
from amde.aim_ultra.contracts import (
    AuthorityRole,
    ModelProvenanceKind,
    SplitRole,
    TamperDetectedError,
    VerificationPolicy,
    sha256_file,
)
from amde.aim_ultra.corpus import CorpusBuilder, CorpusRecord, build_amde_corpus_from_sources
from amde.aim_ultra.discovery_loop import UnifiedDiscoveryEngine
from amde.aim_ultra.dse_engine import CompositionalDseEngine
from amde.aim_ultra.failure_atlas import FailureAtlas
from amde.aim_ultra.interfaces import SelfEvolutionProposal
from amde.aim_ultra.ledger_wal import WalEventLedger
from amde.aim_ultra.providers.base import DatasetGovernanceRecord
from amde.aim_ultra.providers.kaggle import KaggleProviderAdapter
from amde.aim_ultra.resource_v2 import ResourceControllerV2, ResourceProfile
from amde.aim_ultra.scheduler import JobStatus, ScheduledJobSpec, UnifiedJobScheduler
from amde.aim_ultra.strategic import MultiRoleStrategicReasoner
from amde.aim_ultra.world_model import CalibratedDiscoveryWorldModel
from amde.research.hypotheses import HypothesisRegistry
from scripts.aim_ultra import kaggle_train_pipeline, run_full_qualification as qual


def _register_e2e_hypothesis(reg: HypothesisRegistry, hypothesis_id: str = "H-M6-E2E-01") -> None:
    if reg.get(hypothesis_id) is not None:
        return
    reg.register(
        {
            "hypothesis_id": hypothesis_id,
            "claim": "Bounded engine step/lr update improves verified convergence score under matched budget.",
            "mechanism": "Moderate step count with tuned learning rate stabilizes non-quadratic trajectories.",
            "population": "Diverse optimization task families.",
            "intervention": {"default_lr": 0.02, "default_steps": 16, "world_model_enabled": True},
            "comparator": {"default_lr": 0.05, "default_steps": 12, "world_model_enabled": True},
            "outcome": "Mean held-out relative loss reduction.",
            "direction": "greater",
            "minimum_effect": 0.02,
            "alpha": 0.05,
            "benchmark_families": ["fam_a", "fam_b", "fam_c", "fam_d", "fam_e", "fam_f"],
            "seeds": [11, 22, 33],
            "expected_sd": 0.04,
            "target_power": 0.80,
            "exclusion_criteria": ["non_finite_initial_loss"],
            "analysis_plan": "Paired sign-flip test with Holm-Bonferroni correction.",
        }
    )


# ---------------------------------------------------------------------------
# 1. Full Discovery Vertical Integration + Crash/Restart + Replay Parity
# ---------------------------------------------------------------------------


def test_e2e_discovery_vertical_crash_recovery_holdout_and_replay_parity(tmp_path: Path) -> None:
    work_dir = tmp_path / "discovery_e2e"
    hreg = HypothesisRegistry(work_dir / "hypotheses" / "registry.sqlite")
    _register_e2e_hypothesis(hreg, "H-M6-E2E-01")

    pol = VerificationPolicy(property_test_trials=4, property_test_seed=17, require_formal_bounds=False)
    strategic = MultiRoleStrategicReasoner(max_cost_usd=0.0, cumulative_max_tokens=512, seed=42)
    challenger = DiverseChallengerEnv()
    dse = CompositionalDseEngine()
    world_model = CalibratedDiscoveryWorldModel()
    alg_portfolio = MultiDomainAlgorithmPortfolio()

    with UnifiedDiscoveryEngine(
        work_dir,
        verification_policy=pol,
        strategic_reasoner=strategic,
        challenger=challenger,
        dse=dse,
        world_model=world_model,
        algorithm_portfolio=alg_portfolio,
        hypothesis_registry=hreg,
    ) as eng1:
        c1 = eng1.run_cycle(round_id="m6_e2e_r1", seed=42, max_evals=4, strategic_max_tokens=256)
        assert c1["strategic_mode"] == "offline_heuristic"
        assert c1["consensus_is_proof"] is False
        assert c1["candidates_executed"] >= 1
        assert c1["candidates_verified_pass"] >= 1

        # Blind holdout must execute with zero CAS reads or writes
        blind_bundle = dse.propose_portfolio(round_id="m6_blind", seed=42)[:2]
        holdout_res = eng1.evaluate_blind_holdout(
            round_id="m6_e2e_blind",
            candidates=blind_bundle,
            seed=9001,
            steps=6,
            lr=0.02,
        )
        assert holdout_res["split_role"] == SplitRole.OOD_GENERATOR_HOLDOUT.value
        assert holdout_res["cas_hits_delta"] == 0
        assert holdout_res["cas_misses_delta"] == 0

        snap1 = eng1.status_snapshot()
        assert set(snap1["portfolio_tracks"].keys()) == {"CE-OCE", "META-SEARCH", "SG-NNE", "TTA", "WS-CPS"}
        assert snap1["algorithm_portfolio_arms"] >= 9
        assert snap1["knowledge_verified_count"] >= 1
        assert set(snap1["world_model"]["holdout_families_blocked"]) >= set(challenger.holdout_families)
        assert snap1["world_model"]["advisory_only"] is True
        assert snap1["world_model"]["can_certify"] is False

        # SECS-001 config evolution -> persisted to WAL before mutation
        orig_cfg = eng1.evolution.current_config
        orig_hash = eng1.evolution.current_config_hash
        prop = SelfEvolutionProposal(
            proposal_id="m6-e2e-cfg-1",
            hypothesis_id="H-M6-E2E-01",
            base_config_sha256=orig_hash,
            new_config={"default_lr": 0.02, "default_steps": 16, "world_model_enabled": True},
            touches_source_tree=False,
            resource_compliant=True,
            heldout_improvement=0.14,
            ci_low=0.04,
            adjusted_p_value=0.01,
            rollback_snapshot_id="m6-snap-1",
        )
        dec = eng1.propose_config_evolution(prop, role=AuthorityRole.PROMOTION_GATE)
        assert dec.accepted is True
        evolved_cfg = eng1.evolution.current_config
        evolved_hash = eng1.evolution.current_config_hash
        assert evolved_hash != orig_hash

    # Reopen engine from disk -> SECS-001 & WAL state must recover across restart
    with UnifiedDiscoveryEngine(work_dir) as eng2:
        assert eng2.evolution.current_config == evolved_cfg
        assert eng2.evolution.current_config_hash == evolved_hash
        assert len(eng2.evolution.decisions()) == 1

        restored_cfg = eng2.rollback_config_evolution(
            expected_snapshot_id="m6-snap-1",
            role=AuthorityRole.PROMOTION_GATE,
        )
        assert restored_cfg == orig_cfg
        assert eng2.evolution.current_config_hash == orig_hash

        export_path = tmp_path / "m6_e2e_wal_export.jsonl"
        replay = eng2.verify_and_export(export_path)
        assert replay["parity_verified"] is True
        assert replay["wal_audit"]["valid"] is True
        assert replay["jsonl_replay"]["valid"] is True
        assert replay["wal_audit"]["head_sha256"] == replay["jsonl_replay"]["head_sha256"]


# ---------------------------------------------------------------------------
# 2. Full R3 Corpus -> Phase F -> AMF -> Scheduler -> Kaggle -> CLI Vertical
# ---------------------------------------------------------------------------


def test_e2e_r3_corpus_amf_scheduler_kaggle_and_cli_vertical(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A. DATA-002 corpus build with dedup, decontamination & split isolation
    corpus_dir = tmp_path / "corpus"
    gov = DatasetGovernanceRecord(
        provider="local_curated",
        resource_id="m6_e2e_ext",
        version="1.0.0",
        license_id="apache-2.0",
        permitted_usage=("research", "evaluation"),
        file_manifest_sha256={"ext.jsonl": "a" * 64},
        materialized_sha256="a" * 64,
    )
    eval_prompt = build_default_amde_benchmark_suite().tasks[0].prompt
    ext_rows = [
        {
            "record_id": "ext_clean_1",
            "task_category": "algorithm_reasoning",
            "generator_family": "m6_ext_clean_fam",
            "prompt": "Derive a bounded momentum update that prevents step explosion under anisotropic curvature.",
            "completion": '{"answer":"bounded_momentum"}',
        },
        {
            "record_id": "ext_dup_1",
            "task_category": "algorithm_reasoning",
            "generator_family": "m6_ext_dup_fam",
            "prompt": "Derive a bounded momentum update that prevents step explosion under anisotropic curvature.",
            "completion": '{"answer":"bounded_momentum"}',
        },
        {
            "record_id": "ext_eval_leak",
            "task_category": "algorithm_reasoning",
            "generator_family": "m6_ext_leak_fam",
            "prompt": eval_prompt,
            "completion": '{"answer":"leak"}',
        },
    ]
    corpus_manifest = build_amde_corpus_from_sources(
        corpus_dir,
        corpus_id="m6-e2e-corpus",
        seed=17,
        count_per_category=3,
        external_sources=[(gov, ext_rows)],
    )
    assert corpus_manifest.leakage_audit_passed is True
    assert corpus_manifest.overlap_count == 0
    assert corpus_manifest.duplicates_removed >= 1
    assert corpus_manifest.decontaminated_removed >= 1

    # B. Phase F readiness gate
    reg = ModelRegistry(license_policy=LicensePolicy())
    lc = ModelLifecycleController(reg)
    smoke_card = ModelCard(
        model_id="m6-e2e-micro",
        family="micro",
        architecture="micro_causal_lm",
        version="1.0.0",
        source_provider="local",
        artifact_ref="fixture://m6-micro",
        license_id="internal-synthetic-fixture",
        permitted_usage=("research", "evaluation"),
        provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        weight_sha256="b" * 64,
        tokenizer_sha256="c" * 64,
        estimated_ram_mib=32.0,
    )
    reg.discover(smoke_card)
    phase_f = check_phase_f_readiness(
        reg,
        "m6-e2e-micro",
        corpus_manifest=corpus_manifest,
        eval_suite=build_default_amde_benchmark_suite(),
        lifecycle=lc,
        allow_fixture_for_smoke=True,
    )
    assert phase_f.ready is True and phase_f.gate_status == "GO"

    # C. Full local specialization (LoRA SFT + resume + prune + quantize + WAL lifecycle + rollback)
    amf_res = run_local_specialization_and_compression(tmp_path / "amf_work", seed=17, sft_steps=4, prune_sparsity=0.2)
    assert amf_res["passed"] is True
    assert amf_res["provenance_kind"] == ModelProvenanceKind.FIXTURE_SIMULATED.value
    assert amf_res["is_fixture_simulated"] is True
    assert amf_res["real_open_weight_qualified"] is False
    assert amf_res["rolled_back_to"] is not None
    assert amf_res["ledger_chain"]["valid"] is True

    # D. UnifiedJobScheduler + Kaggle bundle + tamper rejection -> FailureAtlas + WalEventLedger
    bundle, _ = kaggle_train_pipeline.build_kaggle_training_bundle(
        tmp_path / "kag_bundle",
        kernel_id="aim-ultra/m6-e2e-smoke",
        corpus_manifest_sha256=corpus_manifest.manifest_sha256,
        corpus_files_sha256=corpus_manifest.split_sha256,
    )
    assert bundle.is_private is True and bundle.enable_internet is False and bundle.enable_gpu is True

    ckpt_src = tmp_path / "kag_ckpt_src"
    save_safetensors_checkpoint(MicroCausalLM(d_model=16, n_heads=2, n_layers=1, d_ff=32, seed=5), ckpt_src)
    expected_sha = sha256_file(ckpt_src / "model.safetensors")

    def tampered_runner(argv: Any, timeout: float) -> tuple[int, str, str]:
        if argv[1:3] == ["kernels", "push"]:
            return 0, "pushed", ""
        if argv[1:3] == ["kernels", "status"]:
            return 0, "complete", ""
        if argv[1:3] == ["kernels", "output"]:
            dest = Path(argv[argv.index("-p") + 1])
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt_src / "model.safetensors", dest / "model.safetensors")
            (dest / "malicious.pkl").write_bytes(b"pickle_attack")
            return 0, "downloaded", ""
        return 1, "", "unexpected"

    work_dir = tmp_path / "unified_cli_work"
    profile = ResourceProfile(
        profile_id="m6_e2e_prof",
        max_logical_threads=2,
        max_host_memory_bytes=2 * 1024**3,
        max_swap_bytes=0,
        min_free_ram_gib=0.0,
    )
    rc = ResourceControllerV2(profile, disk_root=tmp_path)
    with WalEventLedger(tmp_path / "sched_wal.sqlite") as wal:
        atlas = FailureAtlas(tmp_path / "sched_atlas.sqlite", ledger=wal)
        kag_adapter = KaggleProviderAdapter(
            cli_executable="kaggle-mock",
            command_runner=tampered_runner,
            state_path=tmp_path / "kag_subs.json",
            ledger=wal,
            failure_atlas=atlas,
        )
        sched = UnifiedJobScheduler(rc, kaggle_adapter=kag_adapter, ledger=wal, failure_atlas=atlas)

        def local_prep(spec: ScheduledJobSpec) -> dict[str, Any]:
            return {"corpus_id": corpus_manifest.corpus_id, "phase_f_ready": phase_f.ready}

        def kag_collect_tamper_check(spec: ScheduledJobSpec) -> dict[str, Any]:
            with pytest.raises(TamperDetectedError, match="Unsafe pickle"):
                kaggle_train_pipeline.submit_and_collect_kaggle_job(
                    bundle,
                    tmp_path / "kag_dl_tamper",
                    adapter=kag_adapter,
                    allow_mutation=True,
                    expected_sha256_map={"model.safetensors": expected_sha},
                    ledger=wal,
                    failure_atlas=atlas,
                )
            return {"tamper_rejected": True}

        sched.submit(ScheduledJobSpec("prep_corpus", priority=10), runner=local_prep)
        sched.submit(
            ScheduledJobSpec("collect_kag_tamper", priority=5, dependencies=("prep_corpus",)),
            runner=kag_collect_tamper_check,
        )
        sched_res = {r.job_id: r for r in sched.run_all(parallel=False)}
        assert sched_res["prep_corpus"].status == JobStatus.COMPLETED
        assert sched_res["collect_kag_tamper"].status == JobStatus.COMPLETED
        assert atlas.summary()["total"] >= 1
        assert wal.verify_chain_streaming(require_anchor=False)["valid"] is True

    # E. CLI JSON projection parity & zero secret exposure
    def run_cli_json(argv: list[str]) -> tuple[int, dict[str, Any]]:
        code = cli.main(argv)
        return code, json.loads(capsys.readouterr().out)

    code, slice_out = run_cli_json(
        ["run-slice", "--work-dir", str(work_dir), "--rounds", "1", "--seed", "19", "--max-evals", "3", "--json"]
    )
    assert code == 0 and slice_out["command"] == "run-slice"
    code, status_out = run_cli_json(["status", "--work-dir", str(work_dir), "--verify", "--json"])
    assert code == 0
    assert status_out["ledger"]["chain_verification"]["valid"] is True
    assert status_out["ledger"]["fast_head"] == slice_out["status_snapshot"]["ledger_head"]
    assert status_out["failure_atlas"]["total"] == slice_out["status_snapshot"]["failure_atlas"]["total"]

    sentinel = "M6_E2E_SENTINEL_TOKEN_VALUE"
    monkeypatch.setenv("KAGGLE_API_TOKEN", sentinel)
    code, kag_cli = run_cli_json(["kaggle", "--json"])
    assert code == 0 and kag_cli["secrets_exposed"] is False
    assert sentinel not in json.dumps(kag_cli)


# ---------------------------------------------------------------------------
# 3. M6 Qualification Runner, Statistics, Track B Validation & 5-Stage Gate
# ---------------------------------------------------------------------------


def _passing_benchmarks_fixture() -> dict[str, Any]:
    sample_stats = {
        "n_trials": 5,
        "unit": "ms",
        "median": 10.0,
        "iqr": 1.0,
        "std": 0.5,
        "mean": 10.0,
        "p95": 11.0,
        "min": 9.0,
        "max": 11.5,
        "raw_samples": [9.0, 9.5, 10.0, 10.5, 11.5],
    }
    return {
        "wal_event_ledger": {
            **sample_stats,
            "backend_id": "sqlite_wal",
            "all_chains_valid": True,
            "pragmas": {"synchronous": 2},
            "append_throughput_events_per_s": {"median": 500.0},
        },
        "sub003_native_bridge": {
            **sample_stats,
            "dim": 256,
            "steps": 32,
            "parity_verified": True,
            "rust_backend": {
                "backend_id": "aim_ultra.rust_native.v7",
                "backend_kind": "rust_native",
                "max_abs_err_vs_scalar": 1e-15,
            },
            "compiled_numpy_backend": {
                "backend_id": "aim_ultra.compiled_numpy.v2",
                "max_abs_err_vs_scalar": 0.0,
                "timing_ms": sample_stats,
            },
            "independent_scalar_backend": {
                "backend_id": "independent_scalar_step_pure_python",
                "timing_ms": sample_stats,
            },
            "speedup_ratios": {
                "rust_native_vs_compiled_numpy": 4.0,
                "rust_native_vs_independent_scalar": 20.0,
            },
        },
        "unified_discovery_engine": {
            **sample_stats,
            "backend_id": "unified_discovery_engine_closed_loop",
            "max_evals_per_cycle": 4,
            "all_trials_verified": True,
            "sample_cycle_summary": {"strategic_mode": "offline_heuristic", "algorithm_portfolio_arms": 9},
        },
        "amf_model_pipeline": {
            **sample_stats,
            "backend_id": "pytorch_cpu_micro_causal_lm",
            "provenance_kind": "FIXTURE_SIMULATED",
            "is_fixture_simulated": True,
            "real_open_weight_qualified": False,
            "task_count": 8,
            "sft_steps_per_trial": 4,
            "all_losses_finite": True,
            "baseline_accuracy": {"median": 0.5},
            "post_transform_accuracy": {"median": 0.5},
            "accuracy_retention_ratio": {"median": 1.0},
            "quantize_mse": {"median": 0.0},
            "post_per_task_median_ms": {"median": 5.0},
            "post_per_task_p95_ms": {"median": 8.0},
        },
    }


def _passing_security_fixture() -> dict[str, Any]:
    return {
        "passed": True,
        "secret_scan": {
            "passed": True,
            "scanned_directories": ["src/amde/aim_ultra", "scripts/aim_ultra", "docs/aim-ultra", "tests/aim_ultra"],
            "files_scanned": 90,
            "secret_findings_count": 0,
        },
        "license_and_provenance": {
            "passed": True,
            "all_candidates_permissive_spdx": True,
            "zero_fabricated_weight_or_tokenizer_digests": True,
            "corpus_builder_rejects_disallowed_license": True,
        },
        "release_manifest": {
            "byte_identical": True,
            "actual_sha256": qual.EXPECTED_RELEASE_MANIFEST_SHA256,
        },
        "research_manifest_verification": {
            "passed": True,
            "release_entry_count": 1274,
            "research_entry_count": 4890,
            "tracked_count": 6166,
            "overlap_count": 0,
            "missing_from_union_count": 0,
            "extra_in_union_count": 0,
        },
        "quota_ops_freeze": {"freeze_commit": qual.M1_FREEZE_COMMIT, "passed": True},
        "sibling_worktree_aim_ultra_architecture_plan": {"untouched": True, "head_commit": "05cda258"},
    }


def _passing_regression_fixture() -> dict[str, Any]:
    return {
        "passed": True,
        "pytest_aim_ultra": {"passed": True, "passed_count": 188, "failed_count": 0, "errors_count": 0, "skipped_count": 3, "elapsed_seconds": 10.0},
        "unit_tests_all": {"passed": True, "classification": "EXPECTED_CONTRACT_CONFLICT", "tests": 703, "failures": 1, "errors": 0, "skipped": 17, "release_digests_verified": "1274/1274"},
        "test_quota_ops": {"passed": True, "tests_ran": 31, "elapsed_seconds": 5.0},
        "engineering_ledger_validation": {"passed": True, "result": {"ok": True, "entry_count": 6}},
    }


def _valid_track_b_payload() -> dict[str, Any]:
    return {
        "passed": True,
        "workload_passed": True,
        "cgroup_v2_enforced_2gib_zero_swap": True,
        "verified_by_m6_evaluator": True,
        "status": "PASS",
        "enforcement_level_reported": "CGROUP_V2_ENFORCED",
        "elapsed_seconds": 12.0,
        "environment": {
            "os": {"platform": "Linux-WSL2"},
            "python": {"version": "3.14.4"},
            "hardware": {"cpu_physical_cores": 3, "cpu_logical_cores": 6, "total_ram_mb": 12000.0, "gpu_name": None, "gpu_compute_capability": None, "gpu_total_memory_mb": None, "has_tensor_cores": False},
        },
        "cgroup_after": {
            "cgroup_dir": "/sys/fs/cgroup/test.scope",
            "parsed": {
                "memory_max_bytes": qual.CGROUP_TARGET_MAX_BYTES,
                "memory_swap_max_bytes": 0,
                "memory_peak_bytes": 1024 * 1024 * 900,
                "memory_peak_mib": 900.0,
                "oom_count": 0,
                "oom_kill_count": 0,
                "oom_group_kill_count": 0,
            },
        },
        "integrated_workload_summary": {
            "unified_discovery_engine": {"candidates_verified_pass": 4, "candidates_executed": 4, "strategic_mode": "offline_heuristic", "wal_jsonl_parity_verified": True},
            "data002_and_amf_pipeline": {"passed": True, "provenance_kind": "FIXTURE_SIMULATED", "rolled_back_to": "micro-lm-lora-sft", "ledger_valid": True},
        },
    }


def test_m6_summarize_samples_and_gate_state_machine(tmp_path: Path) -> None:
    stats = qual.summarize_samples([10.0, 20.0, 30.0, 40.0, 50.0], unit="ms")
    assert stats["n_trials"] == 5
    assert stats["median"] == 30.0
    assert stats["iqr"] == 20.0
    assert stats["min"] == 10.0
    assert stats["max"] == 50.0
    assert stats["p95"] == 48.0
    assert stats["std"] == pytest.approx(15.811388300841896, rel=1e-9)
    with pytest.raises(ValueError):
        qual.summarize_samples([])

    bms = _passing_benchmarks_fixture()
    sec = _passing_security_fixture()
    reg = _passing_regression_fixture()
    tb_ok = _valid_track_b_payload()
    tb_missing = {"status": "NOT_PROVIDED", "passed": False, "reason": "absent"}
    kag_absent = {"configured": False, "cli_available": False}
    kag_ready = {"configured": True, "cli_available": True}

    # 1. NO_GO triggers on test failure, missing regression, benchmark failure, or security failure
    reg_fail = replace_reg = json.loads(json.dumps(reg))
    reg_fail["passed"] = False
    reg_fail["unit_tests_all"]["passed"] = False
    reg_fail["unit_tests_all"]["classification"] = "FAILED"
    g_nogo_test = qual.evaluate_qualification_gates(
        benchmarks=bms, security_audit=sec, regression=reg_fail, track_b=tb_ok, kaggle_auth_status=kag_absent
    )
    assert g_nogo_test["current_highest_stage"] == "NO_GO"
    assert g_nogo_test["stages"]["NO_GO"] == "TRIGGERED"

    g_nogo_noreg = qual.evaluate_qualification_gates(
        benchmarks=bms, security_audit=sec, regression=None, track_b=tb_ok, kaggle_auth_status=kag_absent
    )
    assert g_nogo_noreg["current_highest_stage"] == "NO_GO"

    bms_bad = json.loads(json.dumps(bms))
    bms_bad["sub003_native_bridge"]["parity_verified"] = False
    g_nogo_bm = qual.evaluate_qualification_gates(
        benchmarks=bms_bad, security_audit=sec, regression=reg, track_b=tb_ok, kaggle_auth_status=kag_absent
    )
    assert g_nogo_bm["current_highest_stage"] == "NO_GO"

    sec_bad = json.loads(json.dumps(sec))
    sec_bad["passed"] = False
    g_nogo_sec = qual.evaluate_qualification_gates(
        benchmarks=bms, security_audit=sec_bad, regression=reg, track_b=tb_ok, kaggle_auth_status=kag_absent
    )
    assert g_nogo_sec["current_highest_stage"] == "NO_GO"

    # 2. CONDITIONAL_GO when local software passes without Track B
    g_cond = qual.evaluate_qualification_gates(
        benchmarks=bms, security_audit=sec, regression=reg, track_b=tb_missing, kaggle_auth_status=kag_absent
    )
    assert g_cond["current_highest_stage"] == "CONDITIONAL_GO"
    assert g_cond["stages"]["NO_GO"] == "CLEARED"
    assert g_cond["stages"]["CONDITIONAL_GO"] == "PASS"
    assert g_cond["stages"]["SOFTWARE_GO"] == "BLOCKED_BY_ENVIRONMENT"

    # 3. SOFTWARE_GO when local software + Track B pass without QUAL-001 & QUAL-003
    g_sw = qual.evaluate_qualification_gates(
        benchmarks=bms, security_audit=sec, regression=reg, track_b=tb_ok, kaggle_auth_status=kag_absent
    )
    assert g_sw["current_highest_stage"] == "SOFTWARE_GO"
    assert g_sw["stages"]["SOFTWARE_GO"] == "PASS"
    assert g_sw["stages"]["QUALIFICATION_GO"] == "BLOCKED_BY_ENVIRONMENT"

    # 4. Never promotes to QUALIFICATION_GO or RELEASE_GO without BOTH QUAL-001 and QUAL-003
    g_only_kag = qual.evaluate_qualification_gates(
        benchmarks=bms,
        security_audit=sec,
        regression=reg,
        track_b=tb_ok,
        kaggle_auth_status=kag_ready,
        real_open_weight_verified=True,
        q10_external_replicated=False,
    )
    assert g_only_kag["current_highest_stage"] == "SOFTWARE_GO"
    assert g_only_kag["stages"]["QUALIFICATION_GO"] == "BLOCKED_BY_ENVIRONMENT"

    g_qual = qual.evaluate_qualification_gates(
        benchmarks=bms,
        security_audit=sec,
        regression=reg,
        track_b=tb_ok,
        kaggle_auth_status=kag_ready,
        real_open_weight_verified=True,
        q10_external_replicated=True,
        release_metadata_converged=False,
    )
    assert g_qual["current_highest_stage"] == "QUALIFICATION_GO"
    assert g_qual["stages"]["RELEASE_GO"] == "NOT_MET"

    # 5. Markdown rendering accuracy across NO_GO / CONDITIONAL_GO / SOFTWARE_GO
    base_env = {
        "os": {"platform": "Windows-11"},
        "python": {"version": "3.14.7"},
        "hardware": {"cpu_physical_cores": 6, "cpu_logical_cores": 12, "total_ram_mb": 32544.5, "gpu_name": "Quadro P2000", "gpu_compute_capability": "6.1", "gpu_total_memory_mb": 4096.0, "has_tensor_cores": False},
        "memory_report": {"enforcement_level": "SOFTWARE_SELF_CAP_ONLY"},
    }
    for gate_obj, tb_obj, reg_obj, expected_tag in (
        (g_nogo_test, tb_ok, reg_fail, "Clear `NO_GO`"),
        (g_cond, tb_missing, reg, "Unblock `SOFTWARE_GO`"),
        (g_sw, tb_ok, reg, "Unblock `QUALIFICATION_GO` / `RELEASE_GO`"),
    ):
        md = qual.render_qualification_markdown(
            {
                "generated_at_utc": "2026-12-21T17:45:00Z",
                "environment": base_env,
                "benchmarks": bms,
                "security_and_integrity_audit": sec,
                "regression": reg_obj,
                "track_b": tb_obj,
                "gate_evaluation": gate_obj,
            }
        )
        assert f"**Highest Gate Reached:** **`{gate_obj['current_highest_stage']}`**" in md
        assert expected_tag in md

    # 6. _load_track_b_evidence sanitizes path (no temp dir leak) & rejects invalid Track B evidence
    tb_file = tmp_path / "scratch_secret_dir" / "track_b_evidence.json"
    tb_file.parent.mkdir(parents=True, exist_ok=True)
    tb_file.write_text(json.dumps(tb_ok), encoding="utf-8")
    loaded_tb = qual._load_track_b_evidence(tb_file)
    assert loaded_tb["verified_by_m6_evaluator"] is True
    assert loaded_tb["evidence_file"] == "track_b_evidence.json"
    assert "scratch_secret_dir" not in loaded_tb["evidence_file"]
    assert loaded_tb["evidence_file_sha256"] == sha256_file(tb_file)

    bad_tb_payload = json.loads(json.dumps(tb_ok))
    bad_tb_payload["cgroup_after"]["parsed"]["oom_kill_count"] = 1
    bad_tb_file = tmp_path / "bad_tb.json"
    bad_tb_file.write_text(json.dumps(bad_tb_payload), encoding="utf-8")
    loaded_bad = qual._load_track_b_evidence(bad_tb_file)
    assert loaded_bad["verified_by_m6_evaluator"] is False
    assert loaded_bad["status"] == "FAIL"
