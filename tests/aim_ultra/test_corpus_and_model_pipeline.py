"""M5 Black-Box Acceptance & Adversarial Tests: DATA-002 Corpus, MM-001..003 AMF Training/Compression, Phase F, & KAG-001."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from amde.aim_ultra.amf import (
    BASE_MODEL_CANDIDATES,
    BaseModelCandidate,
    LicensePolicy,
    LocalTransformersPredictor,
    MicroCausalLM,
    ModelCard,
    ModelLifecycleController,
    ModelRegistry,
    OptimizationMethod,
    TrainingConfig,
    build_default_amde_benchmark_suite,
    build_expanded_amde_benchmark_suite,
    check_phase_f_readiness,
    distill_student_model,
    inject_lora_adapters,
    load_and_verify_checkpoint,
    prune_torch_model_weights,
    quantize_torch_model_weights,
    recommend_base_models,
    resolve_cuda_dtype_policy,
    run_local_specialization_and_compression,
    save_safetensors_checkpoint,
    train_lora_sft,
    verify_safetensors_artifact,
)
from amde.aim_ultra.amf.benchmark import AMDE_TASK_CATEGORIES
from amde.aim_ultra.contracts import (
    AuthorityRole,
    CandidateDivergenceError,
    ContractValidationError,
    DataLeakageError,
    EvidencePointer,
    LicenseViolationError,
    ModelProvenanceKind,
    ProvenanceError,
    SplitRole,
    TamperDetectedError,
    sha256_file,
    strict_json_loads,
)
from amde.aim_ultra.corpus import (
    CorpusBuilder,
    CorpusManifest,
    CorpusRecord,
    build_amde_corpus_from_sources,
    build_deterministic_amde_seed_records,
)
from amde.aim_ultra.evidence import ArtifactStore
from amde.aim_ultra.failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from amde.aim_ultra.ledger_wal import WalEventLedger
from amde.aim_ultra.memory import ContinualKnowledgeStore, KnowledgeEntry
from amde.aim_ultra.providers.base import DatasetGovernanceRecord, ProviderApprovalRequiredError
from amde.aim_ultra.providers.kaggle import KaggleProviderAdapter
from amde.aim_ultra.resource_v2 import GpuDeviceBudget, ResourceProfile
from amde.aim_ultra.workflows import _make_fixture_predictor
from scripts.aim_ultra import kaggle_train_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Lazy ML Imports & Open-Weight Base Model Catalog
# ---------------------------------------------------------------------------


def test_lazy_ml_imports_and_base_model_catalog_honesty() -> None:
    code = (
        "import sys; "
        "import amde.aim_ultra.corpus; "
        "import amde.aim_ultra.amf; "
        "import amde.aim_ultra.amf.benchmark; "
        "import amde.aim_ultra.amf.training; "
        "import scripts.aim_ultra.kaggle_train_pipeline; "
        "eager = [m for m in ('torch', 'transformers', 'safetensors', 'peft', 'bitsandbytes') if m in sys.modules]; "
        "assert not eager, f'Eager ML imports detected: {eager}'"
    )
    env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    assert BASE_MODEL_CANDIDATES == ()
    fixture_cands = (
        BaseModelCandidate(
            model_id="fixture/open-small-0.3b",
            family="fixture_open",
            architecture="causal_lm",
            version="1.0.0",
            source_provider="fixture_registry",
            artifact_ref="fixture://open-small-0.3b",
            license_id="apache-2.0",
            parameter_count=300_000_000,
            context_length=4096,
            estimated_fp16_vram_mib=900.0,
            estimated_int4_vram_mib=400.0,
            estimated_ram_mib=1024.0,
            target_profiles=("dev_p2000_smoke", "kaggle_t4"),
        ),
        BaseModelCandidate(
            model_id="fixture/open-medium-1.5b",
            family="fixture_open",
            architecture="causal_lm",
            version="1.0.0",
            source_provider="fixture_registry",
            artifact_ref="fixture://open-medium-1.5b",
            license_id="apache-2.0",
            parameter_count=1_500_000_000,
            context_length=8192,
            estimated_fp16_vram_mib=3600.0,
            estimated_int4_vram_mib=1550.0,
            estimated_ram_mib=3840.0,
            target_profiles=("kaggle_t4",),
        ),
    )
    t4_models = recommend_base_models(candidates=fixture_cands, target_profile="kaggle_t4")
    p2000_models = recommend_base_models(candidates=fixture_cands, target_profile="dev_p2000_smoke")
    assert len(t4_models) == 2
    assert len(p2000_models) == 1
    assert recommend_base_models(target_profile="kaggle_t4") == []
    for cand in fixture_cands:
        assert cand.license_id.lower() == "apache-2.0"
        assert cand.allow_bf16_on_t4 is False
        assert cand.weight_sha256 is None
        assert cand.tokenizer_sha256 is None


# ---------------------------------------------------------------------------
# 2. DATA-002 Corpus Pipeline: Multi-Source, Dedup, Decontamination & Splits
# ---------------------------------------------------------------------------


def test_data002_corpus_multisource_dedup_decontamination_and_adversarial_gates(tmp_path: Path) -> None:
    # Populate verified ContinualKnowledgeStore (TRAIN + HOLDOUT) & FailureAtlas
    art_store = ArtifactStore(tmp_path / "artifacts")
    with WalEventLedger(tmp_path / "wal.sqlite") as ledger:
        mem = ContinualKnowledgeStore(ledger=ledger, artifact_store=art_store)
        sha_ok = art_store.put_json({"score": 0.92})
        ev_ok = ledger.append("VERIFIED", {"artifact_sha256": sha_ok}, actor_role=AuthorityRole.VERIFIER)
        ptr_ok = EvidencePointer(sha_ok, "verified", "ok", ledger_seq=int(ev_ok["seq"]), ledger_event_sha256=str(ev_ok["event_sha256"]))
        mem.ingest(
            KnowledgeEntry(
                entry_id="k_train_1",
                kind="verified_fact",
                key="momentum_beta",
                value={"beta": 0.9},
                source_role=AuthorityRole.VERIFIER,
                split_role=SplitRole.TRAIN,
                generator_family="mem_train_fam",
                verified=True,
                evidence_pointer=ptr_ok,
            )
        )
        sha_ho = art_store.put_json({"score": 0.88})
        ev_ho = ledger.append("VERIFIED_HO", {"artifact_sha256": sha_ho}, actor_role=AuthorityRole.HOLDOUT_CUSTODIAN)
        ptr_ho = EvidencePointer(sha_ho, "verified", "ho", ledger_seq=int(ev_ho["seq"]), ledger_event_sha256=str(ev_ho["event_sha256"]))
        mem.ingest(
            KnowledgeEntry(
                entry_id="k_ho_1",
                kind="verified_fact",
                key="ood_metric",
                value={"score": 0.88},
                source_role=AuthorityRole.HOLDOUT_CUSTODIAN,
                split_role=SplitRole.OOD_GENERATOR_HOLDOUT,
                generator_family="mem_ho_fam",
                verified=True,
                evidence_pointer=ptr_ho,
            )
        )

    atlas = FailureAtlas(tmp_path / "atlas.sqlite")
    atlas.record(
        FailureRecord(
            failure_id="f_diag_1",
            category=FailureCategory.DIVERGED,
            component="step_eval",
            error_type="CandidateDivergenceError",
            summary="Step norm exceeded finite bound on steep landscape",
            task_family="atlas_diag_fam",
        )
    )

    # External governance source with exact dup, Jaccard near-dup, and eval-overlapping item
    gov_ok = DatasetGovernanceRecord(
        provider="local_curated",
        resource_id="ext_amde_pairs",
        version="1.0.0",
        license_id="apache-2.0",
        permitted_usage=("research", "evaluation"),
        file_manifest_sha256={"ext.jsonl": "a" * 64},
        materialized_sha256="a" * 64,
    )
    default_task = build_default_amde_benchmark_suite().tasks[0]
    expanded_task = build_expanded_amde_benchmark_suite().tasks[0]
    ext_records = [
        {
            "record_id": "ext_unique_1",
            "task_category": "algorithm_reasoning",
            "generator_family": "ext_fam_1",
            "prompt": "Explain why bounded softsign momentum prevents gradient explosion in noisy quadratic optimization.",
            "completion": '{"answer":"bounded_step"}',
        },
        {
            # Exact duplicate of ext_unique_1
            "record_id": "ext_exact_dup",
            "task_category": "algorithm_reasoning",
            "generator_family": "ext_fam_dup",
            "prompt": "Explain why bounded softsign momentum prevents gradient explosion in noisy quadratic optimization.",
            "completion": '{"answer":"bounded_step"}',
        },
        {
            # Near-duplicate (Jaccard >= 0.85)
            "record_id": "ext_near_dup",
            "task_category": "algorithm_reasoning",
            "generator_family": "ext_fam_neardup",
            "prompt": "Explain why bounded softsign momentum prevents gradient explosion in noisy quadratic optimization!",
            "completion": '{"answer":"bounded_step"}',
        },
        {
            # Direct eval prompt collision -> MUST be decontaminated!
            "record_id": "ext_eval_leak_default",
            "task_category": "algorithm_reasoning",
            "generator_family": "ext_fam_leak1",
            "prompt": default_task.prompt,
            "completion": '{"answer":"type_1_macro"}',
        },
        {
            # 8-gram overlap with expanded eval prompt -> MUST be decontaminated!
            "record_id": "ext_eval_leak_8gram",
            "task_category": "algorithm_reasoning",
            "generator_family": "ext_fam_leak2",
            "prompt": f"Prefix context: {expanded_task.prompt} Extra trailing note.",
            "completion": '{"answer":"type_3_new_semantics"}',
        },
    ]

    out_dir = tmp_path / "corpus_out"
    manifest = build_amde_corpus_from_sources(
        out_dir,
        corpus_id="m5-test-corpus",
        seed=42,
        count_per_category=3,
        knowledge_store=mem,
        failure_atlas=atlas,
        external_sources=[(gov_ok, ext_records)],
    )
    assert isinstance(manifest, CorpusManifest)
    assert manifest.leakage_audit_passed is True
    assert manifest.overlap_count == 0
    assert manifest.duplicates_removed >= 1
    assert manifest.near_duplicates_removed >= 1
    assert manifest.decontaminated_removed >= 2
    assert set(manifest.split_counts.keys()) == {"train", "validation", "heldout_test"}
    assert all(cnt >= 1 for cnt in manifest.split_counts.values())

    # Verify split files SHA-256 & zero family/duplicate_group crossover
    split_families: dict[str, set[str]] = {}
    split_dups: dict[str, set[str]] = {}
    for s_name, exp_sha in manifest.split_sha256.items():
        fp = out_dir / f"{s_name}.jsonl"
        assert fp.is_file()
        assert sha256_file(fp) == exp_sha
        rows = [strict_json_loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == manifest.split_counts[s_name]
        split_families[s_name] = {r["generator_family"] for r in rows}
        split_dups[s_name] = {r["duplicate_group_id"] for r in rows if r.get("duplicate_group_id")}
    assert not (split_families["train"] & split_families["validation"])
    assert not (split_families["train"] & split_families["heldout_test"])
    assert not (split_families["validation"] & split_families["heldout_test"])
    assert not (split_dups["train"] & split_dups["heldout_test"])

    # Adversarial 1: Forbidden SplitRoles rejected
    cb = CorpusBuilder(seed=7)
    for bad_split in (SplitRole.VALIDATION, SplitRole.SEALED_HOLDOUT, SplitRole.OOD_GENERATOR_HOLDOUT):
        bad_rec = CorpusRecord.create(
            record_id=f"bad_{bad_split.value}",
            source_id="src",
            license_spdx="apache-2.0",
            split_role=bad_split,
            task_category="algorithm_reasoning",
            generator_family="bad_fam",
            prompt="Disallowed split prompt.",
            completion='{"answer":"x"}',
        )
        with pytest.raises(DataLeakageError):
            cb.add_record(bad_rec)

    # Adversarial 2: Disallowed licenses rejected
    for bad_lic in ("cc-by-nc-4.0", "proprietary"):
        with pytest.raises(LicenseViolationError):
            cb.add_record(
                CorpusRecord.create(
                    record_id="bad_lic",
                    source_id="src",
                    license_spdx=bad_lic,
                    split_role=SplitRole.TRAIN,
                    task_category="algorithm_reasoning",
                    generator_family="bad_lic_fam",
                    prompt="Non-commercial prompt.",
                    completion='{"answer":"x"}',
                )
            )
        bad_gov = replace(gov_ok, license_id=bad_lic)
        with pytest.raises(LicenseViolationError):
            cb.ingest_external_records([], governance=bad_gov)

    # Adversarial 3: raise_on_overlap=True raises DataLeakageError on exact or 8-gram overlap
    cb_leak = CorpusBuilder(seed=9)
    cb_leak.add_record(
        CorpusRecord.create(
            record_id="leak_8g",
            source_id="src",
            license_spdx="apache-2.0",
            split_role=SplitRole.TRAIN,
            task_category="algorithm_reasoning",
            generator_family="leak_fam",
            prompt=expanded_task.prompt,
            completion='{"answer":"type_3_new_semantics"}',
        )
    )
    with pytest.raises(DataLeakageError):
        cb_leak.decontaminate_against_eval(raise_on_overlap=True)


# ---------------------------------------------------------------------------
# 3. MM-001 Expanded Benchmark Suite & LocalTransformersPredictor Safety
# ---------------------------------------------------------------------------


def test_mm001_expanded_benchmark_suite_dtype_policy_and_path_safety() -> None:
    suite = build_expanded_amde_benchmark_suite()
    assert len(suite.tasks) == 28
    cats = {t.category for t in suite.tasks}
    assert cats == set(AMDE_TASK_CATEGORIES)
    for cat in AMDE_TASK_CATEGORIES:
        assert any(t.category == cat and t.is_heldout for t in suite.tasks)

    rep = suite.evaluate("fixture-eval", _make_fixture_predictor(accuracy_mode="parent"))
    assert rep.is_fixture_simulated is True
    assert rep.heldout_accuracy is not None
    assert rep.latency_median_ms is not None and rep.latency_median_ms >= 0.0
    assert rep.latency_p95_ms is not None and rep.latency_p95_ms >= rep.latency_median_ms
    for cat in AMDE_TASK_CATEGORIES:
        assert "latency_median_ms" in rep.per_category[cat]
        assert "latency_p95_ms" in rep.per_category[cat]

    # CUDA dtype policy: sm_61 (P2000) and sm_75 (T4) MUST enforce allow_bf16=False!
    for sm in ((6, 1), (7, 5)):
        dt, allow_bf16 = resolve_cuda_dtype_policy("auto", device_type="cuda", compute_capability=sm)
        assert dt == "float16" and allow_bf16 is False
        with pytest.raises(ContractValidationError):
            resolve_cuda_dtype_policy("bfloat16", device_type="cuda", compute_capability=sm)
        with pytest.raises(ContractValidationError):
            resolve_cuda_dtype_policy("bf16", device_type="cuda", compute_capability=sm)

    # Path traversal & reserved device names rejected in LocalTransformersPredictor
    for bad_path in ("../escape_model", "CON", "-evil_flag"):
        with pytest.raises(ContractValidationError):
            LocalTransformersPredictor(bad_path)


# ---------------------------------------------------------------------------
# 4. Phase F Gate, MM-002 Training, MM-003 Compression & Safetensors Security
# ---------------------------------------------------------------------------


def test_phase_f_readiness_gate_checks(tmp_path: Path) -> None:
    c_dir = tmp_path / "corpus"
    corpus_man = build_amde_corpus_from_sources(c_dir, seed=5, count_per_category=2)
    suite = build_default_amde_benchmark_suite()
    reg = ModelRegistry(license_policy=LicensePolicy())
    lc = ModelLifecycleController(reg)

    cand_real_missing_sha = ModelCard(
        model_id="qwen-missing-sha",
        family="qwen2.5_coder",
        architecture="qwen2",
        version="1.0",
        source_provider="hf",
        artifact_ref="hf://qwen",
        license_id="apache-2.0",
        permitted_usage=("research", "evaluation"),
        provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
        weight_sha256=None,
        tokenizer_sha256=None,
        estimated_ram_mib=512.0,
    )
    cand_bad_lic = ModelCard(
        model_id="bad-lic-model",
        family="f",
        architecture="tx",
        version="1.0",
        source_provider="hf",
        artifact_ref="hf://bad",
        license_id="cc-by-nc-4.0",
        permitted_usage=("research",),
        provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
        weight_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        estimated_ram_mib=512.0,
    )
    cand_fixture = ModelCard(
        model_id="micro-fixture",
        family="micro",
        architecture="micro",
        version="1.0",
        source_provider="local",
        artifact_ref="fixture://micro",
        license_id="internal-synthetic-fixture",
        permitted_usage=("research", "evaluation"),
        provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        weight_sha256="c" * 64,
        tokenizer_sha256="d" * 64,
        estimated_ram_mib=32.0,
    )
    for card in (cand_real_missing_sha, cand_bad_lic, cand_fixture):
        reg.discover(card)

    r_missing_sha = check_phase_f_readiness(
        reg,
        "qwen-missing-sha",
        corpus_manifest=corpus_man,
        eval_suite=suite,
        lifecycle=lc,
    )
    assert r_missing_sha.ready is False
    assert "missing_pinned_weight_sha256" in r_missing_sha.blocking_reasons
    assert "missing_pinned_tokenizer_sha256" in r_missing_sha.blocking_reasons

    r_bad_lic = check_phase_f_readiness(
        reg,
        "bad-lic-model",
        corpus_manifest=corpus_man,
        eval_suite=suite,
        lifecycle=lc,
    )
    assert r_bad_lic.ready is False and r_bad_lic.license_ok is False

    bad_corpus = replace(corpus_man, overlap_count=2, leakage_audit_passed=False)
    r_bad_corpus = check_phase_f_readiness(
        reg,
        "micro-fixture",
        corpus_manifest=bad_corpus,
        eval_suite=suite,
        lifecycle=lc,
        allow_fixture_for_smoke=True,
    )
    assert r_bad_corpus.ready is False and r_bad_corpus.corpus_ok is False

    # T4 profile with allow_bf16=True blocked!
    bad_t4_prof = ResourceProfile(
        profile_id="bad_t4",
        gpu_devices=(GpuDeviceBudget(device_index=0, max_vram_mib=16384.0, allow_bf16=True),),
    )
    r_bf16 = check_phase_f_readiness(
        reg,
        "micro-fixture",
        corpus_manifest=corpus_man,
        eval_suite=suite,
        lifecycle=lc,
        resource_profile=bad_t4_prof,
        device_type="cuda",
        compute_capability=(7, 5),
        requested_dtype="bfloat16",
        allow_fixture_for_smoke=True,
    )
    assert r_bf16.ready is False and r_bf16.hardware_ok is False

    # Valid fixture smoke readiness passes with explicit FIXTURE_SIMULATED provenance
    r_ok = check_phase_f_readiness(
        reg,
        "micro-fixture",
        corpus_manifest=corpus_man,
        eval_suite=suite,
        lifecycle=lc,
        allow_fixture_for_smoke=True,
    )
    assert r_ok.ready is True and r_ok.gate_status == "GO"
    assert r_ok.provenance_kind == ModelProvenanceKind.FIXTURE_SIMULATED


def test_mm002_mm003_lora_distill_resume_tamper_and_e2e_lifecycle(tmp_path: Path) -> None:
    records = build_deterministic_amde_seed_records(seed=11, count_per_category=2)
    cfg = TrainingConfig(seed=11, max_steps=3, batch_size=4, learning_rate=5e-4, lora_rank=4, device="cpu")

    # 1. Deterministic reproducibility across two matching-seed runs (even under differing global RNG!) + checkpoint resume
    import torch

    torch.manual_seed(111)
    m_a = MicroCausalLM(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=128, seed=11)
    torch.manual_seed(999)
    m_b = MicroCausalLM(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=128, seed=11)
    assert all(torch.equal(m_a.state_dict()[k], m_b.state_dict()[k]) for k in m_a.state_dict())
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    m_a_lora, res_a = train_lora_sft(m_a, records, config=cfg, output_checkpoint_dir=ckpt_a)
    _, res_b = train_lora_sft(m_b, records, config=cfg, output_checkpoint_dir=ckpt_b)
    assert res_a.loss_history == res_b.loss_history
    assert res_a.checkpoint_weights_sha256 == sha256_file(ckpt_a / "model.safetensors")
    assert res_b.checkpoint_weights_sha256 == sha256_file(ckpt_b / "model.safetensors")
    _, sd_a = load_and_verify_checkpoint(ckpt_a)
    _, sd_b = load_and_verify_checkpoint(ckpt_b)
    assert set(sd_a.keys()) == set(sd_b.keys())
    assert all(torch.allclose(sd_a[k], sd_b[k], atol=1e-6) for k in sd_a)
    assert res_a.all_losses_finite is True and res_a.allow_bf16 is False

    # Verified resume
    fresh_lora, _ = inject_lora_adapters(
        MicroCausalLM(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=128, seed=11),
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
    )
    _, res_resumed = train_lora_sft(
        fresh_lora,
        records,
        config=replace(cfg, max_steps=2),
        inject_lora=False,
        resume_from=ckpt_a,
        output_checkpoint_dir=tmp_path / "ckpt_resumed",
    )
    assert res_resumed.resumed_from_step == 3

    # 2. Tamper detection: corrupt model.safetensors, tamper manifest, reject .pt/.pkl
    bad_ckpt = tmp_path / "ckpt_corrupt"
    shutil.copytree(ckpt_a, bad_ckpt)
    raw_st = bytearray((bad_ckpt / "model.safetensors").read_bytes())
    raw_st[-1] ^= 0xFF
    (bad_ckpt / "model.safetensors").write_bytes(bytes(raw_st))
    with pytest.raises(TamperDetectedError):
        load_and_verify_checkpoint(bad_ckpt)

    bad_man_ckpt = tmp_path / "ckpt_bad_man"
    shutil.copytree(ckpt_a, bad_man_ckpt)
    man_obj = json.loads((bad_man_ckpt / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    man_obj["step"] = 999
    (bad_man_ckpt / "checkpoint_manifest.json").write_text(json.dumps(man_obj), encoding="utf-8")
    with pytest.raises(TamperDetectedError):
        load_and_verify_checkpoint(bad_man_ckpt)

    unsafe_pt = tmp_path / "evil.pt"
    unsafe_pt.write_bytes(b"not_safetensors")
    with pytest.raises(TamperDetectedError, match="Unsafe pickle"):
        verify_safetensors_artifact(unsafe_pt)

    # 3. Finite loss guard (CandidateDivergenceError on NaN logits)
    import torch

    class _NanLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(8, 260)

        def forward(self, input_ids: Any) -> Any:
            return torch.full((input_ids.shape[0], input_ids.shape[1], 260), float("nan"), requires_grad=True)

    with pytest.raises(CandidateDivergenceError):
        train_lora_sft(_NanLM(), records[:2], config=replace(cfg, max_steps=1), inject_lora=False)

    # 4. Multi-teacher distillation (including student max_seq_len=96 < cfg.max_seq_len=160 regression)
    t1 = MicroCausalLM(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=128, seed=1)
    t2 = MicroCausalLM(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=128, seed=2)
    student = MicroCausalLM(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=96, seed=3)
    _, dist_res = distill_student_model(
        student,
        [t1, t2],
        records[:4],
        config=replace(cfg, max_steps=2),
        output_checkpoint_dir=tmp_path / "ckpt_distill",
    )
    assert dist_res.adapter_backend == "multi_teacher_distill"
    assert dist_res.all_losses_finite is True

    # 5. MM-003 Pruning + Quantization ordering & interaction risk guard
    pruned = prune_torch_model_weights(m_a_lora, sparsity=0.25, mode="structured")
    quantized = quantize_torch_model_weights(pruned.model, mode="int8")
    assert quantized.weight_metrics.max_abs_error >= 0.0
    # Unsafe order (quantize -> prune) MUST fail closed unless allow_risky_order=True
    with pytest.raises(ProvenanceError, match="Blocked unsafe optimization ordering"):
        prune_torch_model_weights(quantized.model, sparsity=0.25, mode="structured")
    with pytest.raises(ContractValidationError):
        quantize_torch_model_weights(pruned.model, mode="bf16")

    # 6. Full end-to-end local specialization & compression + OptimizationLab + Lifecycle + rollback_slot
    e2e = run_local_specialization_and_compression(tmp_path / "e2e_amf", seed=42, sft_steps=4, prune_sparsity=0.2)
    assert e2e["passed"] is True
    assert e2e["is_fixture_simulated"] is True
    assert e2e["real_open_weight_qualified"] is False
    assert e2e["rolled_back_to"] is not None
    assert e2e["ledger_chain"]["valid"] is True
    assert e2e["artifact_store_ok"] is True


# ---------------------------------------------------------------------------
# 5. KAG-001 Kaggle Pipeline: Preflight, Bundle, Mocked Collect, & Smoke
# ---------------------------------------------------------------------------


def test_kag001_preflight_bundle_mock_collect_and_local_smoke(tmp_path: Path) -> None:
    # 1. Preflight without credentials -> BLOCKED_BY_ENVIRONMENT / CONDITIONAL_GO
    pre_missing = kaggle_train_pipeline.preflight_kaggle_environment(
        env={},
        kaggle_config_dir=tmp_path / "no_kag",
        cli_executable=None,
    )
    assert pre_missing["status"] == "BLOCKED_BY_ENVIRONMENT"
    assert pre_missing["gate_status"] == "CONDITIONAL_GO"

    # Preflight with dummy credentials in isolated env -> NEVER leaks secret values!
    secret = "SUPER_SECRET_KAGGLE_KEY_DO_NOT_EXFILTRATE"
    pre_secret = kaggle_train_pipeline.preflight_kaggle_environment(
        env={"KAGGLE_API_TOKEN": secret, "KAGGLE_USERNAME": "u", "KAGGLE_KEY": secret},
        kaggle_config_dir=tmp_path / "no_kag",
        cli_executable="kaggle-mock",
    )
    assert pre_secret["status"] == "READY"
    assert secret not in json.dumps(pre_secret)

    # 2. Bundle packaging enforces private, internet=False, nvidiaTeslaT4, separate GPU probe, allow_bf16=False
    bundle, script_path = kaggle_train_pipeline.build_kaggle_training_bundle(
        tmp_path / "bundle",
        kernel_id="aim-ultra/test-kernel",
        corpus_manifest_sha256="a" * 64,
        corpus_files_sha256={"train": "b" * 64},
    )
    assert bundle.is_private is True
    assert bundle.enable_internet is False
    assert bundle.enable_gpu is True
    assert bundle.accelerator_id == "nvidiaTeslaT4"
    script_src = script_path.read_text(encoding="utf-8")
    compile(script_src, str(script_path), "exec")
    assert "inspect_gpus_separate" in script_src
    assert '"allow_bf16":false' in script_src
    assert "--resume-from" in script_src

    # 3. Mocked push/poll/download + unsafe pickle rejection
    ckpt_dir = tmp_path / "ckpt_src"
    save_safetensors_checkpoint(MicroCausalLM(d_model=16, n_heads=2, n_layers=1, d_ff=32, seed=3), ckpt_dir)
    st_sha = sha256_file(ckpt_dir / "model.safetensors")

    def bad_pickle_runner(argv: Any, timeout: float) -> tuple[int, str, str]:
        if argv[1:3] == ["kernels", "push"]:
            return 0, "pushed", ""
        if argv[1:3] == ["kernels", "status"]:
            return 0, "complete", ""
        if argv[1:3] == ["kernels", "output"]:
            dest = Path(argv[argv.index("-p") + 1])
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt_dir / "model.safetensors", dest / "model.safetensors")
            (dest / "evil.pkl").write_bytes(b"pickle_payload")
            return 0, "downloaded", ""
        return 1, "", "unexpected"

    with WalEventLedger(tmp_path / "kag_wal.sqlite") as wal:
        atlas = FailureAtlas(tmp_path / "kag_atlas.sqlite")
        adapter = KaggleProviderAdapter(
            cli_executable="kaggle-mock",
            command_runner=bad_pickle_runner,
            state_path=tmp_path / "subs.json",
            ledger=wal,
            failure_atlas=atlas,
        )
        with pytest.raises(ProviderApprovalRequiredError):
            kaggle_train_pipeline.submit_and_collect_kaggle_job(
                bundle, tmp_path / "out_denied", adapter=adapter, allow_mutation=False
            )
        with pytest.raises(TamperDetectedError, match="Unsafe pickle"):
            kaggle_train_pipeline.submit_and_collect_kaggle_job(
                bundle,
                tmp_path / "out_pkl",
                adapter=adapter,
                allow_mutation=True,
                expected_sha256_map={"model.safetensors": st_sha},
                ledger=wal,
                failure_atlas=atlas,
            )
        assert atlas.summary()["total"] >= 1

    # 4. Complete offline local smoke
    smoke = kaggle_train_pipeline.run_local_offline_smoke(tmp_path / "smoke_work", seed=42)
    assert smoke["passed"] is True
    assert smoke["is_fixture_simulated"] is True
    assert smoke["real_open_weight_qualified"] is False
    assert smoke["tamper_checks"]["checkpoint_tamper_rejected"] is True
    assert smoke["tamper_checks"]["kaggle_download_tamper_rejected"] is True
    assert smoke["tamper_checks"]["opt_in_mutation_guard_enforced"] is True
    assert smoke["kaggle_wal_chain"]["valid"] is True


# ---------------------------------------------------------------------------
# 6. Gate 2 Adversarial Regression Tests
# ---------------------------------------------------------------------------


def test_regression_corpus_decontamination_unicode_and_punctuation_evasion() -> None:
    """Zero-width format chars, soft hyphens, NFKC-equivalent fullwidth chars, and attached punctuation must not evade decontamination."""
    expanded_prompt = build_expanded_amde_benchmark_suite().tasks[0].prompt
    evasion_prompts = {
        "zero_width_inside_word": " ".join(
            (w[:3] + "\u200b" + w[3:]) if len(w) > 4 else w for w in expanded_prompt.split()
        ),
        "zero_width_around_spaces": expanded_prompt.replace(" ", "\u200b "),
        "soft_hyphen": " ".join(
            (w[:2] + "\u00ad" + w[2:]) if len(w) > 3 else w for w in expanded_prompt.split()
        ),
        "fullwidth_nfkc": "".join(
            chr(ord(ch) + 0xFEE0) if ("a" <= ch <= "z" or "A" <= ch <= "Z") else ch
            for ch in expanded_prompt
        ),
        "attached_punctuation": " ".join(f"{w}," for w in expanded_prompt.split()),
    }
    for tag, prompt_variant in evasion_prompts.items():
        cb = CorpusBuilder(seed=42)
        cb.add_record(
            CorpusRecord.create(
                record_id=f"evasion_{tag}",
                source_id="adversarial",
                license_spdx="apache-2.0",
                split_role=SplitRole.TRAIN,
                task_category="algorithm_reasoning",
                generator_family=f"fam_{tag}",
                prompt=prompt_variant,
                completion='{"answer":"type_3_new_semantics"}',
            )
        )
        with pytest.raises(DataLeakageError, match="overlapping records"):
            cb.decontaminate_against_eval(raise_on_overlap=True)


def test_regression_phase_f_rejects_empty_eval_splits_forged_manifest_and_zero_usable_vram(tmp_path: Path) -> None:
    """Phase F must reject corpora missing val/heldout splits, forged manifest_sha256, and zero-usable-VRAM GPUs."""
    corpus_man = build_amde_corpus_from_sources(tmp_path / "corpus", seed=5, count_per_category=2)
    suite = build_default_amde_benchmark_suite()
    reg = ModelRegistry(license_policy=LicensePolicy())
    lc = ModelLifecycleController(reg)
    card = ModelCard(
        model_id="real-check-model",
        family="qwen2.5_coder",
        architecture="qwen2",
        version="1.0",
        source_provider="hf",
        artifact_ref="hf://qwen",
        license_id="apache-2.0",
        permitted_usage=("research", "evaluation"),
        provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
        weight_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        estimated_ram_mib=512.0,
    )
    reg.discover(card)

    empty_val_corpus = replace(corpus_man, split_counts={"train": 10, "validation": 0, "heldout_test": 0})
    rep_empty_splits = check_phase_f_readiness(
        reg, "real-check-model", corpus_manifest=empty_val_corpus, eval_suite=suite, lifecycle=lc
    )
    assert rep_empty_splits.ready is False
    assert rep_empty_splits.corpus_ok is False

    forged_corpus = replace(corpus_man, manifest_sha256="f" * 64)
    rep_forged = check_phase_f_readiness(
        reg, "real-check-model", corpus_manifest=forged_corpus, eval_suite=suite, lifecycle=lc
    )
    assert rep_forged.ready is False
    assert rep_forged.corpus_ok is False

    zero_vram_prof = ResourceProfile(
        profile_id="zero_usable_vram",
        gpu_devices=(GpuDeviceBudget(device_index=0, max_vram_mib=1024.0, reserved_headroom_mib=2048.0, allow_bf16=False),),
    )
    rep_vram = check_phase_f_readiness(
        reg,
        "real-check-model",
        corpus_manifest=corpus_man,
        eval_suite=suite,
        lifecycle=lc,
        resource_profile=zero_vram_prof,
        device_type="cuda",
        compute_capability=(7, 5),
    )
    assert rep_vram.ready is False
    assert rep_vram.hardware_ok is False


def test_regression_quantize_then_prune_blocked_across_checkpoint_reload(tmp_path: Path) -> None:
    """Optimization lineage must persist across save/load so quantize -> reload -> prune stays blocked."""
    lm = MicroCausalLM(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=128, seed=7)
    q_ckpt = tmp_path / "ckpt_quantized"
    quantize_torch_model_weights(lm, mode="int8", checkpoint_dir=q_ckpt)
    reloaded = MicroCausalLM(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=128, seed=7)
    load_and_verify_checkpoint(q_ckpt, model=reloaded)
    with pytest.raises(ProvenanceError, match="Blocked unsafe optimization ordering"):
        prune_torch_model_weights(reloaded, sparsity=0.25, mode="structured")


def test_regression_cuda_fp16_training_and_generated_kaggle_script_smoke(tmp_path: Path) -> None:
    """Generated Kaggle script dry-run-smoke + resume and CUDA auto-dtype LoRA SFT must not overflow/NaN on sm_61/sm_75."""
    bundle, script_path = kaggle_train_pipeline.build_kaggle_training_bundle(
        tmp_path / "kag_bundle",
        kernel_id="aim-ultra/smoke-exec",
        seed=42,
        max_steps=2,
    )
    assert bundle.is_private is True and bundle.enable_internet is False

    out1 = tmp_path / "kag_out1"
    out2 = tmp_path / "kag_out2"
    p1 = subprocess.run(
        [sys.executable, str(script_path), "--dry-run-smoke", "--max-steps", "2", "--seed", "42", "--output-dir", str(out1)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p1.returncode == 0, f"Generated Kaggle script failed: {p1.stderr or p1.stdout}"
    p2 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dry-run-smoke",
            "--max-steps",
            "2",
            "--seed",
            "42",
            "--resume-from",
            str(out1),
            "--output-dir",
            str(out2),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p2.returncode == 0, f"Generated Kaggle script resume failed: {p2.stderr or p2.stdout}"
    man2 = json.loads((out2 / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert man2["step"] == 4

    import torch

    if torch.cuda.is_available():
        records = build_deterministic_amde_seed_records(seed=11, count_per_category=2)
        lm = MicroCausalLM(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=128, seed=11)
        _, res = train_lora_sft(
            lm,
            records[:4],
            config=TrainingConfig(
                seed=11,
                max_steps=3,
                batch_size=2,
                learning_rate=5e-4,
                lora_rank=4,
                device="cuda:0",
                requested_dtype="auto",
            ),
        )
        assert res.all_losses_finite is True
        assert res.allow_bf16 is False
