"""Tests for `amde.aim_ultra.amf.runtime_adapter` (advisory-only AMF runtime integration)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import pytest

from amde.aim_ultra.amf import (
    AdvisoryModelAdapter,
    AdvisoryModelBinding,
    LicensePolicy,
    ModelBenchmarkReport,
    ModelCard,
    ModelLifecycleController,
    ModelOutput,
    ModelRegistry,
    register_inspected_candidate,
)
from amde.aim_ultra.contracts import (
    AuthorityRole,
    ContractValidationError,
    EvidencePointer,
    LicenseViolationError,
    ModelLifecycleState,
    ModelProvenanceKind,
    ProvenanceError,
    TamperDetectedError,
    sha256_file,
    sha256_text,
)
from amde.aim_ultra.failure_atlas import FailureAtlas, FailureCategory
from amde.aim_ultra.ledger_wal import WalEventLedger


def _make_fake_safetensors(path: Path, payload: bytes = b"AMDE_TEST_WEIGHTS_V1") -> str:
    path.write_bytes(payload)
    return sha256_file(path)


def _create_real_artifact_dir(
    root: Path,
    *,
    license_id: str = "apache-2.0",
    complete_metadata: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _make_fake_safetensors(root / "adapter_model.safetensors")
    (root / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE"}}), encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps({"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"}),
        encoding="utf-8",
    )
    (root / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct", "r": 16}),
        encoding="utf-8",
    )
    prov: dict[str, object] = {
        "base_model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "license_id": license_id,
    }
    if complete_metadata:
        prov.update(
            {
                "pinned_revision": "0" * 40,
                "dataset_provenance": {"corpus_id": "amde-test"},
                "split_and_decontamination": {"method": "8_13_gram"},
                "seed": 42,
            }
        )
        (root / "evaluation_results.json").write_text(
            json.dumps(
                {
                    "evaluation_protocol": "amde_default_v1",
                    "baseline_comparison": {"delta": 0.0},
                }
            ),
            encoding="utf-8",
        )
        (root / "training.log").write_text("step=1 loss=0.5\n", encoding="utf-8")
    (root / "provenance.json").write_text(json.dumps(prov), encoding="utf-8")
    return root


def _make_report(model_id: str, *, prov: ModelProvenanceKind, suite_sha: str = "a" * 64) -> ModelBenchmarkReport:
    return ModelBenchmarkReport(
        model_id=model_id,
        suite_sha256=suite_sha,
        provenance_kind=prov,
        is_fixture_simulated=(prov == ModelProvenanceKind.FIXTURE_SIMULATED),
        task_count=8,
        overall_accuracy=0.75,
        heldout_accuracy=0.75,
        invalid_output_rate=0.0,
        brier_score=0.1,
        ece_calibration=0.05,
        mean_latency_ms=12.0,
        throughput_tasks_per_s=80.0,
        peak_rss_mib=100.0,
        peak_vram_mib=None,
        total_tokens=128,
        total_cost_usd=0.0,
        context_efficiency=0.5,
        subjective_mean_separate=None,
        per_category={},
        results=(),
    )


def _promote_to_active(
    registry: ModelRegistry,
    lifecycle: ModelLifecycleController,
    ledger: WalEventLedger,
    model_id: str,
    *,
    slot: str = "advisory_primary",
) -> None:
    card = registry.get(model_id)
    report = _make_report(model_id, prov=card.provenance_kind)
    rep_sha = sha256_text(json.dumps(report.to_dict(), sort_keys=True))
    ev = ledger.append(
        "MODEL_VERIFICATION_REPORT",
        {"model_id": model_id, "report_sha256": rep_sha, "artifact_sha256": rep_sha},
        actor_role=AuthorityRole.VERIFIER,
        event_id=f"ver:{model_id}:{slot}:{rep_sha[:12]}",
    )
    ep = EvidencePointer(
        artifact_sha256=rep_sha,
        kind="benchmark_report",
        label=f"report:{model_id}",
        ledger_seq=int(ev["seq"]),
        ledger_event_sha256=str(ev["event_sha256"]),
    )
    lifecycle.register_discovered(model_id, role=AuthorityRole.PROMOTION_GATE)
    lifecycle.transition(model_id, ModelLifecycleState.ELIGIBLE, role=AuthorityRole.VERIFIER, reason="elig")
    lifecycle.transition(
        model_id,
        ModelLifecycleState.EVALUATED,
        role=AuthorityRole.VERIFIER,
        reason="eval",
        benchmark_report=report,
    )
    lifecycle.transition(model_id, ModelLifecycleState.CANDIDATE, role=AuthorityRole.PROMOTION_GATE, reason="cand")
    lifecycle.transition(
        model_id,
        ModelLifecycleState.QUALIFIED,
        role=AuthorityRole.PROMOTION_GATE,
        reason="qual",
        benchmark_report=report,
        evidence_pointer=ep,
    )
    lifecycle.transition(
        model_id,
        ModelLifecycleState.ACTIVE,
        role=AuthorityRole.PROMOTION_GATE,
        reason="act",
        evidence_pointer=ep,
        slot=slot,
    )


class _StubPredictor:
    def __init__(self, text: str = '{"answer": "type_1_macro"}', *, delay_s: float = 0.0, exc: Exception | None = None):
        self.text = text
        self.delay_s = delay_s
        self.exc = exc

    def predict(self, prompt: str) -> ModelOutput:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.exc is not None:
            raise self.exc
        return ModelOutput(text=self.text, tokens_in=len(prompt), tokens_out=len(self.text))


def test_register_inspected_candidate_and_rejections(tmp_path: Path) -> None:
    good_dir = _create_real_artifact_dir(tmp_path / "good")
    reg = ModelRegistry(license_policy=LicensePolicy())
    res = register_inspected_candidate(
        good_dir,
        reg,
        model_id="qwen_good",
        family="qwen2",
        version="1.0.0",
        authorize_acquisition=True,
    )
    assert res.eligible is True
    assert res.acquisition_record is not None and res.acquisition_record.acquired is True
    card = reg.get("qwen_good")
    assert card.provenance_kind == ModelProvenanceKind.REAL_MODEL_LOCAL
    assert card.weight_sha256 == sha256_file(good_dir / "adapter_model.safetensors")

    bad_lic_dir = _create_real_artifact_dir(tmp_path / "bad_lic", license_id="gpl-3.0")
    with pytest.raises(LicenseViolationError):
        register_inspected_candidate(bad_lic_dir, reg, model_id="qwen_bad", family="qwen2", version="1.0.0")

    incomp_dir = tmp_path / "incomplete"
    incomp_dir.mkdir()
    (incomp_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ProvenanceError):
        register_inspected_candidate(incomp_dir, reg, model_id="qwen_inc", family="qwen2", version="1.0.0")


def test_adapter_blocks_verifier_role_and_weight_drift(tmp_path: Path) -> None:
    art_dir = _create_real_artifact_dir(tmp_path / "model_a")
    reg = ModelRegistry()
    register_inspected_candidate(art_dir, reg, model_id="m_a", family="qwen2", version="1.0.0")
    ledger = WalEventLedger(tmp_path / "wal.db")
    try:
        lc = ModelLifecycleController(reg, ledger=ledger)
        _promote_to_active(reg, lc, ledger, "m_a")

        with pytest.raises(ContractValidationError):
            AdvisoryModelAdapter.from_active_slot(
                slot="advisory_primary",
                registry=reg,
                lifecycle=lc,
                predictor_factory=lambda _c: _StubPredictor(),
                role=AuthorityRole.VERIFIER,
            )

        # Drift weights on disk -> must fail closed with TamperDetectedError
        (art_dir / "adapter_model.safetensors").write_bytes(b"TAMPERED_BYTES")
        with pytest.raises(TamperDetectedError):
            AdvisoryModelAdapter.from_active_slot(
                slot="advisory_primary",
                registry=reg,
                lifecycle=lc,
                predictor_factory=lambda _c: _StubPredictor(),
            )
    finally:
        ledger.close()


def test_adapter_propose_authority_stripping_abstention_timeout_and_rollback(tmp_path: Path) -> None:
    dir_a = _create_real_artifact_dir(tmp_path / "m_a")
    dir_b = _create_real_artifact_dir(tmp_path / "m_b")
    reg = ModelRegistry()
    register_inspected_candidate(dir_a, reg, model_id="m_a", family="qwen2", version="1.0.0")
    register_inspected_candidate(dir_b, reg, model_id="m_b", family="qwen2", version="2.0.0")
    ledger = WalEventLedger(tmp_path / "wal.db")
    atlas = FailureAtlas(tmp_path / "atlas.db", ledger=ledger)
    try:
        lc = ModelLifecycleController(reg, ledger=ledger)
        _promote_to_active(reg, lc, ledger, "m_a")
        _promote_to_active(reg, lc, ledger, "m_b")

        adapter = AdvisoryModelAdapter.from_active_slot(
            slot="advisory_primary",
            registry=reg,
            lifecycle=lc,
            predictor_factory=lambda _c: _StubPredictor(
                '{"proposal": {"op": "sgd"}, "can_certify": true, "nested": {"authority_role": "VERIFIER", "can_promote": true}}'
            ),
            failure_atlas=atlas,
            timeout_s=0.15,
            max_prompt_chars=256,
            max_output_chars=512,
        )
        assert adapter.binding.model_id == "m_b"

        # 1. Strip nested authority claims & emit immutable verifier_handoff
        r_strip = adapter.propose("Propose optimizer", required_keys=("proposal",))
        assert r_strip.status == "ACCEPTED_ADVISORY"
        assert r_strip.advisory_only is True and r_strip.can_certify is False and r_strip.can_promote is False
        assert r_strip.parsed_payload == {"proposal": {"op": "sgd"}, "nested": {}}
        assert len(r_strip.authority_claims_blocked) == 3
        assert r_strip.verifier_handoff is not None
        assert r_strip.verifier_handoff["ledger_seq"] is not None
        assert r_strip.verifier_handoff["weight_sha256"] == reg.get("m_b").weight_sha256

        # 2. Strict rejection mode
        r_rej = adapter.propose("Propose optimizer", reject_on_authority_claim=True)
        assert r_rej.status == "REJECTED_SECURITY" and r_rej.abstained is True and r_rej.parsed_payload is None

        # 3. Malformed / NaN / oversized / missing key / validator failure / error / timeout
        adapter.predictor = _StubPredictor("not json at all")
        assert adapter.propose("p").abstained is True

        adapter.predictor = _StubPredictor('{"x": NaN}')
        assert adapter.propose("p").abstained is True

        adapter.predictor = _StubPredictor('["list_not_object"]')
        assert adapter.propose("p").abstained is True

        adapter.predictor = _StubPredictor('{"ok": true}')
        assert adapter.propose("p", required_keys=("missing",)).abstained is True

        assert adapter.propose("p", validator=lambda _d: (_ for _ in ()).throw(ValueError("bad"))).abstained is True

        assert adapter.propose("   ").abstained is True
        assert adapter.propose("x" * 300).abstained is True

        adapter.predictor = _StubPredictor('{"a": "' + ("z" * 600) + '"}')
        assert adapter.propose("p").abstained is True

        adapter.predictor = _StubPredictor(exc=RuntimeError("boom"))
        assert adapter.propose("p").status == "FAILED"

        adapter.predictor = _StubPredictor(delay_s=0.5)
        r_to = adapter.propose("p")
        assert r_to.status == "TIMEOUT" and r_to.abstained is True

        cats = {rec["category"] if isinstance(rec, dict) else rec.category for rec in atlas.query()}
        assert FailureCategory.SECURITY_REJECTED.value in cats or FailureCategory.SECURITY_REJECTED in cats
        assert FailureCategory.TIMEOUT.value in cats or FailureCategory.TIMEOUT in cats
        assert FailureCategory.INVALID_TASK.value in cats or FailureCategory.INVALID_TASK in cats
        assert FailureCategory.FAILED.value in cats or FailureCategory.FAILED in cats

        # MODERATE-1: FailureAtlas WAL events must exist and carry LLM_ADAPTER, never VERIFIER!
        atlas_events = [
            e for e in ledger.iter_events() if e.get("event_type") == "FAILURE_ATLAS_RECORDED"
        ]
        assert atlas_events, "Expected FAILURE_ATLAS_RECORDED events in WAL"
        assert all(e["actor_role"] == AuthorityRole.LLM_ADAPTER.value for e in atlas_events)
        assert all(
            e["actor_role"] == AuthorityRole.LLM_ADAPTER.value
            for e in ledger.iter_events()
            if e.get("event_type") in ("AMF_ADVISORY_PROPOSAL", "AMF_ADVISORY_AUTHORITY_CLAIM_BLOCKED")
        )
        auth_events = [
            e for e in ledger.iter_events() if e.get("event_type") == "AMF_ADVISORY_AUTHORITY_CLAIM_BLOCKED"
        ]
        assert auth_events, "Expected AMF_ADVISORY_AUTHORITY_CLAIM_BLOCKED events in WAL"
        assert r_strip.verifier_handoff["provenance_kind"] == ModelProvenanceKind.REAL_MODEL_LOCAL.value
        assert r_strip.verifier_handoff["is_fixture_simulated"] is False

        # MODERATE-1: Repeated identical failure >= 1.1s apart must abstain cleanly (no duplicate failure_id crash!)
        time.sleep(1.15)
        assert adapter.propose("   ").abstained is True
        adapter.predictor = _StubPredictor("not json at all")
        assert adapter.propose("p").abstained is True

        # MODERATE-3: Duplicate JSON keys must be rejected safely!
        adapter.predictor = _StubPredictor('{"proposal": 1, "proposal": 2}')
        assert adapter.propose("p").abstained is True

        # MINOR-5: Predictor-raised TimeoutError must classify FAILED, NOT TIMEOUT!
        adapter.predictor = _StubPredictor(exc=TimeoutError("internal"))
        assert adapter.propose("p").status == "FAILED"

        # MINOR-3: Tokenizer drift on disk rejected at adapter init!
        orig_tok = (dir_b / "tokenizer.json").read_text(encoding="utf-8")
        (dir_b / "tokenizer.json").write_text('{"drifted": true}', encoding="utf-8")
        with pytest.raises(TamperDetectedError):
            AdvisoryModelAdapter.from_active_slot(
                slot="advisory_primary",
                registry=reg,
                lifecycle=lc,
                predictor_factory=lambda _c: _StubPredictor(),
            )
        (dir_b / "tokenizer.json").write_text(orig_tok, encoding="utf-8")

        # MINOR-4: Binding provenance_kind mismatch & DISCOVERED lifecycle_state rejected
        bad_prov_bind = AdvisoryModelBinding(
            model_id="m_b",
            artifact_ref=reg.get("m_b").artifact_ref,
            weight_sha256=reg.get("m_b").weight_sha256 or "",
            tokenizer_sha256=reg.get("m_b").tokenizer_sha256,
            license_id=reg.get("m_b").license_id,
            provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
            policy_hash=reg.license_policy.content_hash(),
            slot="advisory_primary",
            lifecycle_state=ModelLifecycleState.ACTIVE,
        )
        with pytest.raises(ProvenanceError):
            AdvisoryModelAdapter(registry=reg, lifecycle=lc, binding=bad_prov_bind, predictor=_StubPredictor())
        bad_state_bind = AdvisoryModelBinding(
            model_id="m_b",
            artifact_ref=reg.get("m_b").artifact_ref,
            weight_sha256=reg.get("m_b").weight_sha256 or "",
            tokenizer_sha256=reg.get("m_b").tokenizer_sha256,
            license_id=reg.get("m_b").license_id,
            provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
            policy_hash=reg.license_policy.content_hash(),
            slot="advisory_primary",
            lifecycle_state=ModelLifecycleState.DISCOVERED,
        )
        with pytest.raises(ProvenanceError):
            AdvisoryModelAdapter(registry=reg, lifecycle=lc, binding=bad_state_bind, predictor=_StubPredictor())

        # MODERATE-2: Deleting bound artifact_ref fails closed on propose()!
        import shutil
        shutil.rmtree(dir_b)
        with pytest.raises(TamperDetectedError):
            adapter.propose("should fail closed after deletion")
        # Restore dir_b so rollback check continues cleanly
        _create_real_artifact_dir(dir_b)

        # MINOR-2: Binding provenance_kind / license_id mismatch rejected
        bad_bind = AdvisoryModelBinding(
            model_id="m_b",
            artifact_ref=reg.get("m_b").artifact_ref,
            weight_sha256=reg.get("m_b").weight_sha256 or "",
            tokenizer_sha256=reg.get("m_b").tokenizer_sha256,
            license_id="mit",  # card has apache-2.0
            provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
            policy_hash=reg.license_policy.content_hash(),
            slot="advisory_primary",
            lifecycle_state=ModelLifecycleState.ACTIVE,
        )
        with pytest.raises(LicenseViolationError):
            AdvisoryModelAdapter(registry=reg, lifecycle=lc, binding=bad_bind, predictor=_StubPredictor())

        # 4. Rollback bound slot m_b -> m_a
        rb_ev = ledger.append(
            "ROLLBACK_AUTH",
            {"artifact_sha256": sha256_text("rb"), "reason": "test_rollback"},
            actor_role=AuthorityRole.PROMOTION_GATE,
            event_id="rb:auth:1",
        )
        rb_ep = EvidencePointer(
            artifact_sha256=sha256_text("rb"),
            kind="rollback_authorization",
            label="test_rollback",
            ledger_seq=int(rb_ev["seq"]),
            ledger_event_sha256=str(rb_ev["event_sha256"]),
        )
        restored = adapter.rollback_bound_slot(
            role=AuthorityRole.PROMOTION_GATE,
            reason="regression_guard",
            evidence_pointer=rb_ep,
            predictor_factory=lambda _c: _StubPredictor('{"proposal": "restored"}'),
        )
        assert restored.binding.model_id == "m_a"
        # MODERATE-2: Stale adapter rollback must fail closed with ZERO WAL/lifecycle mutation!
        stale_ev = ledger.append(
            "ROLLBACK_AUTH",
            {"artifact_sha256": sha256_text("rb_stale"), "reason": "stale_test"},
            actor_role=AuthorityRole.PROMOTION_GATE,
            event_id="rb:auth:stale",
        )
        stale_ep = EvidencePointer(
            artifact_sha256=sha256_text("rb_stale"),
            kind="rollback_authorization",
            label="stale_test",
            ledger_seq=int(stale_ev["seq"]),
            ledger_event_sha256=str(stale_ev["event_sha256"]),
        )
        ev_count_before = sum(1 for _ in ledger.iter_events())
        with pytest.raises(ProvenanceError):
            adapter.rollback_bound_slot(
                role=AuthorityRole.PROMOTION_GATE,
                reason="stale_attempt",
                evidence_pointer=stale_ep,
                predictor_factory=lambda _c: _StubPredictor(),
            )
        assert lc.active_model("advisory_primary") == "m_a"
        assert sum(1 for _ in ledger.iter_events()) == ev_count_before
        assert restored.propose("hello").status == "ACCEPTED_ADVISORY"
        vchain = ledger.verify_chain(require_anchor=False)
        assert vchain.get("valid", True) is True
        assert sum(1 for _ in ledger.iter_events()) >= 10
    finally:
        ledger.close()


def test_real_kaggle_v2_safetensors_inspection_if_present() -> None:
    """Optionally inspect real WSL2 Kaggle V2 exported_model dir read-only (zero mutation, zero secrets)."""
    exp_dir = Path("/home/lnta/aim_ultra_kaggle/qual001_v2/outputs/exported_model")
    if not (exp_dir / "adapter_model.safetensors").is_file():
        pytest.skip("WSL2 Kaggle V2 exported_model directory not mounted in this runtime")
    from amde.aim_ultra.amf.ingestion import inspect_model_artifact_dir

    rep = inspect_model_artifact_dir(exp_dir)
    assert rep.checkpoint_complete is True
    assert rep.provenance_kind == "REAL_OPEN_WEIGHT"
    assert rep.weight_files_sha256["adapter_model.safetensors"].startswith("6a44cfce")
