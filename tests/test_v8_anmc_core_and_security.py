"""WP-004 tests: ANMC core contracts, AMF bridge isolation, security & lifecycle guards."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import pytest
from tests._symlink_support import require_symlink

from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v75.ledger import WalEventLedger
from amde_v8.anmc.amf_bridge import (
    amf_to_specialist_card,
    license_policy_to_amf,
    specialist_card_to_amf,
)
from amde_v8.anmc.context_bus import ANMCContextBus
from amde_v8.anmc.contracts import (
    AuthorityRole,
    DatasetEmbedding,
    LicensePolicy,
    ModelCard,
    ModelLifecycleState,
    ModelProvenanceKind,
    OwnershipClass,
    ResourceForecast,
    RuntimeBackend,
    SpecialistCard,
    SpecialistRequest,
    assert_compatible_embedding_spaces,
)
from amde_v8.anmc.controller import ANMCMetaController, ANMCRunTrace
from amde_v8.anmc.registry import ANMCRegistry, safe_extract_zip
from amde_v8.anmc.router import IntelligenceRouter, RouterPolicy
from amde_v8.anmc.runtime import ANMCSessionPool, _parse_version_tuple, MIN_SAFE_ORT_VERSION


def _make_card(
    tmp_path: Path | None = None,
    *,
    model_id: str = "amde-spec-test",
    version: str = "1.0.0",
    suffix: str = ".json",
    license_id: str = "apache-2.0",
    provenance: ModelProvenanceKind = ModelProvenanceKind.REAL_MODEL_LOCAL,
    backend: RuntimeBackend = RuntimeBackend.NUMPY_JSON,
    required_profile: str = "classic",
    ram_mib: float = 16.0,
    allow_ckpt: bool = False,
    embedding_space_id: str | None = "space-a@v1",
) -> tuple[SpecialistCard, Path | None]:
    content = b'{"weights": [1.0, 2.0]}'
    p = None
    if tmp_path is not None:
        p = tmp_path / f"{model_id}_{version}{suffix}"
        p.write_bytes(content)
    sha = hashlib.sha256(content).hexdigest()
    mc = ModelCard(
        model_id=model_id,
        family="test",
        architecture="json-linear",
        version=version,
        source_provider="amde",
        artifact_ref=str(p) if p else "in-memory-fixture",
        license_id=license_id,
        permitted_usage=("research", "evaluation"),
        provenance_kind=provenance,
        weight_sha256=sha,
        estimated_ram_mib=ram_mib,
    )
    sc = SpecialistCard(
        card=mc,
        ownership_class=OwnershipClass.OWN_2_AMDE_META_MODEL,
        required_profile=required_profile,
        runtime_backend=backend,
        embedding_space_id=embedding_space_id,
        allow_trusted_pytorch_ckpt=allow_ckpt,
    )
    return sc, p


def test_fresh_subprocess_classic_zero_heavy_and_zero_aim_ultra() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys, amde_v8.anmc, amde_v8.anmc.contracts, amde_v8.anmc.registry, "
        "amde_v8.anmc.context_bus, amde_v8.anmc.runtime, amde_v8.anmc.router, amde_v8.anmc.controller; "
        "bad = [m for m in sys.modules if m in ('numpy','sklearn','scipy','torch','lightgbm','onnxruntime','transformers') "
        "or m.startswith('amde.aim_ultra')]; "
        "print(bad); assert not bad, bad"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stdout={res.stdout} stderr={res.stderr}"


def test_amf_bridge_isolation_and_roundtrip_hash_parity(tmp_path: Path) -> None:
    sc, _ = _make_card(tmp_path, required_profile="aim")
    with pytest.raises(ValidationError, match="forbidden under profile='classic'"):
        specialist_card_to_amf(sc, active_profile="classic")
    with pytest.raises(ValidationError, match="forbidden under profile='classic'"):
        license_policy_to_amf(LicensePolicy(), active_profile="classic")

    pytest.importorskip("psutil")
    amf_card = specialist_card_to_amf(sc, active_profile="aim")
    assert amf_card.content_hash() == sc.card.content_hash()
    amf_with_meta = specialist_card_to_amf(sc, active_profile="aim", include_anmc_lineage=True)
    sc_back = amf_to_specialist_card(amf_with_meta, active_profile="full")
    assert sc_back.embedding_space_id == "space-a@v1"
    assert amf_to_specialist_card(amf_card, active_profile="full").card.content_hash() == sc.card.content_hash()


def test_contracts_forbid_authority_and_autodownload_and_bad_keys() -> None:
    with pytest.raises(ValidationError, match="allow_auto_download=True"):
        SpecialistRequest("r1", "m1", "predict", {}, allow_auto_download=True)
    sc, _ = _make_card()
    with pytest.raises(ValidationError, match="advisory_only=True"):
        SpecialistCard(
            card=sc.card,
            ownership_class=OwnershipClass.OWN_2_AMDE_META_MODEL,
            required_profile="classic",
            runtime_backend=RuntimeBackend.NUMPY_JSON,
            can_certify=True,
        )
    bad_mc = ModelCard(
        model_id="m",
        family="f",
        architecture="a",
        version="1.0",
        source_provider="p",
        artifact_ref="ref",
        license_id="mit",
        permitted_usage=("research", "evaluation"),
        provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        training_lineage={"eval": "boom"},
    )
    with pytest.raises(ValidationError, match="Forbidden payload key"):
        bad_mc.content_hash()


def test_registry_tamper_symlink_pickle_and_rollback(tmp_path: Path) -> None:
    reg = ANMCRegistry()
    sc_v1, p_v1 = _make_card(tmp_path, version="1.0.0")
    sc_v2, p_v2 = _make_card(tmp_path, version="2.0.0")
    reg.register(sc_v1)
    assert reg.check_eligibility("amde-spec-test").eligible is True
    rec = reg.verify_and_record_artifact("amde-spec-test", p_v1)
    assert rec.acquired is True

    # Tampered file rejected
    assert p_v1 is not None
    p_v1.write_bytes(b'{"weights": [9.9]}')
    with pytest.raises(SecurityBoundaryError, match="SHA-256 mismatch"):
        reg.verify_and_record_artifact("amde-spec-test", p_v1)

    # Pickle / ckpt rejected by default
    sc_pkl, p_pkl = _make_card(tmp_path, model_id="pkl-model", suffix=".ckpt", allow_ckpt=False)
    reg.register(sc_pkl)
    assert reg.check_eligibility("pkl-model").eligible is True
    with pytest.raises(SecurityBoundaryError, match="zero-pickle policy"):
        reg.verify_and_record_artifact("pkl-model", p_pkl)

    # Trusted ckpt allowed ONLY when both card flag and explicit override are True
    sc_t, p_t = _make_card(
        tmp_path,
        model_id="tabicl-sandbox",
        suffix=".ckpt",
        backend=RuntimeBackend.TORCH_CPU_ISOLATED,
        allow_ckpt=True,
    )
    reg.register(sc_t)
    assert reg.check_eligibility("tabicl-sandbox").eligible is True
    with pytest.raises(SecurityBoundaryError, match="zero-pickle policy"):
        reg.verify_and_record_artifact("tabicl-sandbox", p_t, allow_pickle_override=False)
    assert reg.verify_and_record_artifact("tabicl-sandbox", p_t, allow_pickle_override=True).acquired is True

    # Version pin & instant rollback
    reg.register(sc_v2, pin=True)
    assert reg.get("amde-spec-test").card.version == "2.0.0"
    assert reg.rollback_pin("amde-spec-test") == "1.0.0"


def test_registry_rejects_symlink(tmp_path: Path) -> None:
    require_symlink("ANMCRegistry symlink rejection")
    reg = ANMCRegistry()
    sc_v1, _ = _make_card(tmp_path, version="1.0.0")
    _, p_v2 = _make_card(tmp_path, version="2.0.0")
    reg.register(sc_v1)
    assert reg.check_eligibility("amde-spec-test").eligible is True
    link = tmp_path / "evil_link.json"
    link.symlink_to(p_v2)
    with pytest.raises(SecurityBoundaryError, match="Symlink rejected"):
        reg.verify_and_record_artifact("amde-spec-test", link)
    assert reg.get("amde-spec-test").card.version == "1.0.0"

    # Promotion authority enforcement
    with pytest.raises(SecurityBoundaryError, match="cannot promote"):
        reg.transition_state("amde-spec-test", ModelLifecycleState.ELIGIBLE, actor_role=AuthorityRole.PROPOSER, reason="ok")
        reg.transition_state("amde-spec-test", ModelLifecycleState.EVALUATED, actor_role=AuthorityRole.CANDIDATE_RUNNER, reason="ok")
        reg.transition_state("amde-spec-test", ModelLifecycleState.CANDIDATE, actor_role=AuthorityRole.PROPOSER, reason="ok")
        reg.transition_state("amde-spec-test", ModelLifecycleState.QUALIFIED, actor_role=AuthorityRole.PROPOSER, reason="bad")
    r_ok = reg.transition_state("amde-spec-test", ModelLifecycleState.QUALIFIED, actor_role=AuthorityRole.VERIFIER, reason="verified")
    assert r_ok.to_state == ModelLifecycleState.QUALIFIED


def test_safe_extract_zip_blocks_traversal_and_ratio(tmp_path: Path) -> None:
    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(SecurityBoundaryError, match="Path traversal"):
        safe_extract_zip(bad_zip, tmp_path / "out1")

    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.bin", b"\x00" * 200_000)
    with pytest.raises(SecurityBoundaryError, match="compression ratio"):
        safe_extract_zip(bomb_zip, tmp_path / "out2", max_ratio=20.0)

    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("sub/ok.json", '{"a":1}')
    files = safe_extract_zip(good_zip, tmp_path / "out3")
    assert len(files) == 1 and files[0].read_text() == '{"a":1}'


def test_context_bus_space_isolation_and_lru_eviction() -> None:
    bus = ANMCContextBus(max_bytes=2048)
    k1 = bus.make_key(
        object_id="img1", shape_dtype_tag="3x224x224:f32", preprocessing_version="v1",
        tokenizer_sha256="none", model_id="convnext", model_version="1.0", weight_sha256="a" * 64,
    )
    k2 = bus.make_key(
        object_id="txt1", shape_dtype_tag="128:i64", preprocessing_version="v1",
        tokenizer_sha256="b" * 64, model_id="minilm", model_version="1.0", weight_sha256="c" * 64,
    )
    bus.put_embedding(k1, [0.1, 0.2], embedding_space_id="convnext@v1", approx_bytes=900)
    bus.put_embedding(k2, [0.3, 0.4], embedding_space_id="minilm@v1", approx_bytes=900)
    with pytest.raises(ValidationError, match="Incompatible embedding spaces"):
        bus.verify_pair_spaces(k1, k2)
    with pytest.raises(ValidationError, match="explicit non-empty embedding_space_id"):
        assert_compatible_embedding_spaces("convnext@v1", None)

    k3 = bus.make_key(
        object_id="img2", shape_dtype_tag="3x224x224:f32", preprocessing_version="v1",
        tokenizer_sha256="none", model_id="convnext", model_version="1.0", weight_sha256="a" * 64,
    )
    bus.put_embedding(k3, [0.5, 0.6], embedding_space_id="convnext@v1", approx_bytes=900)
    assert bus.get_embedding(k1) is None  # evicted LRU
    assert bus.stats()["evictions"] == 1
    bus.clear()
    assert bus.used_bytes == 0


def test_session_pool_lru_timeout_authority_strip_and_disable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = ANMCRegistry()
    s1, p1 = _make_card(tmp_path, model_id="m1", ram_mib=30.0)
    s2, p2 = _make_card(tmp_path, model_id="m2", ram_mib=30.0)
    reg.register(s1)
    reg.register(s2)
    reg.check_eligibility("m1")
    reg.check_eligibility("m2")
    reg.verify_and_record_artifact("m1", p1)
    reg.verify_and_record_artifact("m2", p2)

    pool = ANMCSessionPool(reg, max_resident_mib=40.0)
    pool.load("m1")
    pool.load("m2")
    assert pool.resident_ids() == [("m2", "1.0.0")]
    assert pool.evictions == 1

    # Authority stripping
    req = SpecialistRequest("q1", "m2", "score", {"x": 1}, budget_ms=500.0)
    resp = pool.invoke(req, lambda _h, _r: {"score": 0.9, "can_certify": True, "nested": {"promoted": True}})
    assert resp.status == "OK"
    assert "can_certify" not in resp.outputs
    assert "promoted" not in resp.outputs["nested"]
    assert len(resp.blocked_authority_keys) == 2

    # Timeout fallback
    def _slow(_h: object, _r: SpecialistRequest) -> dict[str, object]:
        time.sleep(0.25)
        return {"score": 1.0}

    t_resp = pool.invoke(
        SpecialistRequest("q2", "m2", "score", {}, budget_ms=25.0),
        _slow,
        fallback_fn=lambda _r: {"score": 0.0, "src": "native"},
    )
    assert t_resp.status == "TIMEOUT" and t_resp.used_fallback is True and t_resp.outputs["src"] == "native"

    # Global kill switch
    monkeypatch.setenv("AMDE_ANMC_DISABLE", "1")
    d_resp = pool.invoke(req, lambda _h, _r: {"score": 0.9}, fallback_fn=lambda _r: {"src": "disabled_fb"})
    assert d_resp.status == "FALLBACK" and d_resp.fallback_reason == "AMDE_ANMC_DISABLE"
    assert _parse_version_tuple("1.21.9") < MIN_SAFE_ORT_VERSION <= _parse_version_tuple("1.22.0")


def test_router_controller_ood_profile_isolation_and_ledger(tmp_path: Path) -> None:
    reg = ANMCRegistry()
    s_aim, p_aim = _make_card(tmp_path, model_id="aim-spec", required_profile="aim", ram_mib=20.0)
    s_cls, p_cls = _make_card(tmp_path, model_id="cls-spec", required_profile="classic", ram_mib=20.0)
    reg.register(s_aim)
    reg.register(s_cls)
    for mid, path in (("aim-spec", p_aim), ("cls-spec", p_cls)):
        reg.check_eligibility(mid)
        reg.verify_and_record_artifact(mid, path)

    router = IntelligenceRouter(reg, policy=RouterPolicy(tau_ood=2.0, tau_gain=0.01, alpha_t=0.5))
    pool = ANMCSessionPool(reg, max_resident_mib=128.0)
    ledger = WalEventLedger(tmp_path / "wal.db")
    try:
        ctrl = ANMCMetaController(router, pool, ledger=ledger)
        trace = ANMCRunTrace(anmc_mode="active", active_profile="classic")
        # Classic profile denies aim-spec
        dec, resp = ctrl.execute_specialist(
            SpecialistRequest("r1", "aim-spec", "x", {}, budget_ms=2000.0),
            lambda _h, _r: {"v": 1},
            active_profile="classic",
            anmc_mode="active",
            n_rows=200,
            fallback_fn=lambda _r: {"v": 0},
            trace=trace,
        )
        assert dec.invoke is False and "profile_isolated" in dec.reason and resp.used_fallback is True

        # OOD abstention via context bus
        bus = ANMCContextBus()
        bus.dataset_embedding = DatasetEmbedding(
            fingerprint_64=tuple([0.0] * 64),
            embedding_64=tuple([0.1] * 64),
            ood_mahalanobis=3.5,
            embedding_space_id="m1@v1",
            source_model_id="SPEC-M1",
            source_version="1.0.0",
        )
        dec2, _ = ctrl.execute_specialist(
            SpecialistRequest("r2", "cls-spec", "x", {}, budget_ms=2000.0),
            lambda _h, _r: {"v": 1},
            active_profile="classic",
            anmc_mode="active",
            bus=bus,
            n_rows=200,
            forecast=ResourceForecast("cls-spec", 10.0, 20.0, 10.0, 20.0, 30.0),
            fallback_fn=lambda _r: {"v": 0},
            trace=trace,
        )
        assert dec2.invoke is False and dec2.diversify_fallback is True and "ood_abstain" in dec2.reason

        # Active pass when in-distribution & within budget
        bus.dataset_embedding = DatasetEmbedding(
            fingerprint_64=tuple([0.0] * 64),
            embedding_64=tuple([0.1] * 64),
            ood_mahalanobis=0.5,
            embedding_space_id="m1@v1",
            source_model_id="SPEC-M1",
            source_version="1.0.0",
        )
        dec3, resp3 = ctrl.execute_specialist(
            SpecialistRequest("r3", "cls-spec", "x", {}, budget_ms=2000.0),
            lambda _h, _r: {"v": 42},
            active_profile="classic",
            anmc_mode="active",
            bus=bus,
            n_rows=200,
            forecast=ResourceForecast("cls-spec", 10.0, 20.0, 10.0, 20.0, 30.0),
            trace=trace,
        )
        assert dec3.invoke is True and resp3.status == "OK" and resp3.outputs["v"] == 42
        ok_chain, verified_count, status_msg = ledger.verify_chain_streaming()
        assert ok_chain is True and verified_count == 3 and status_msg == "OK"
        assert len(trace.decisions) == 3
    finally:
        ledger.close()
