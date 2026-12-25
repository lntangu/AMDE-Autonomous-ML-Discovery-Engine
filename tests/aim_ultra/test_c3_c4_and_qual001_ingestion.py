"""Focused tests for C3 (Challenger/DSE consolidation), C4 (artifacts.py extraction), and QUAL-001-L ingestion."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

from amde.aim_ultra.amf.ingestion import (
    inspect_model_artifact_dir,
    probe_local_torch_runtime,
    run_local_host_qual001_l,
)
from amde.aim_ultra.artifacts import (
    ArtifactStore,
    ReplayManifest,
    replay_and_verify_bundle,
    verify_evidence_bundle_files,
    write_evidence_bundle,
)
from amde.aim_ultra.challenger import DiverseChallengerEnv
from amde.aim_ultra.contracts import ReplayOutcome, TamperDetectedError
from amde.aim_ultra.discovery_loop import (
    TypedDseEngine,
    UnifiedDiscoveryEngine,
    ValidatedChallengerEnv,
)
from amde.aim_ultra.dse_engine import CompositionalDseEngine
from amde.aim_ultra import evidence as legacy_evidence


def test_c3_canonical_defaults_and_legacy_deprecation_markers(tmp_path: Path) -> None:
    assert ValidatedChallengerEnv.DEPRECATED is True
    assert TypedDseEngine.DEPRECATED is True
    engine = UnifiedDiscoveryEngine(tmp_path / "ude")
    assert isinstance(engine.challenger, DiverseChallengerEnv)
    assert isinstance(engine.dse, CompositionalDseEngine)


def test_c4_canonical_artifacts_ownership_and_backward_compat_reexports() -> None:
    assert legacy_evidence.ArtifactStore is ArtifactStore
    assert legacy_evidence.ReplayManifest is ReplayManifest
    assert legacy_evidence.write_evidence_bundle is write_evidence_bundle
    assert legacy_evidence.verify_evidence_bundle_files is verify_evidence_bundle_files
    assert legacy_evidence.replay_and_verify_bundle is replay_and_verify_bundle

    # Ensure artifacts.py has zero imports from deprecated evidence.py
    artifacts_src = Path("src/amde/aim_ultra/artifacts.py").read_text(encoding="utf-8")
    tree = ast.parse(artifacts_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "evidence" in node.module:
            pytest.fail(f"Canonical artifacts.py must not import from deprecated evidence.py: {node.module}")


def test_c4_artifact_store_tamper_traversal_and_replay_corruption_detection(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    sha = store.put_bytes(b"immutable-payload")
    assert store.get_bytes(sha) == b"immutable-payload"
    ok, errs = store.verify_all()
    assert ok and errs == []

    # Tamper with stored blob -> detected on get_bytes and verify_all
    blob_path = store.blobs_dir / sha[:2] / sha
    blob_path.write_bytes(b"corrupted-payload")
    with pytest.raises(TamperDetectedError):
        store.get_bytes(sha)
    ok2, errs2 = store.verify_all()
    assert not ok2 and any("corrupt:" in e for e in errs2)

    # Path traversal and Windows reserved name rejected
    with pytest.raises(TamperDetectedError):
        store.put_named_file("../escape.txt", b"x")
    with pytest.raises(TamperDetectedError):
        store.put_named_file("CON.txt", b"x")

    # Tampered evidence bundle fails replay verification
    bdir = tmp_path / "bundle_tamper"
    write_evidence_bundle(bdir, bundle_id="b1", manifest={"ok": True}, extra_files={"notes.txt": b"clean"})
    ok_b, errs_b = verify_evidence_bundle_files(bdir)
    assert ok_b and errs_b == []
    (bdir / "notes.txt").write_bytes(b"tampered")
    res = replay_and_verify_bundle(bdir)
    assert res.outcome == ReplayOutcome.DIGEST_MISMATCH
    assert res.bundle_files_verified is False


def test_model_artifact_ingestion_complete_vs_incomplete_and_no_fabricated_hashes(tmp_path: Path) -> None:
    # 1. Incomplete artifact (checkpoint only, missing provenance/license/eval)
    incomplete_dir = tmp_path / "incomplete_model"
    incomplete_dir.mkdir()
    weight_bytes = b"fake-safetensors-header-and-weights"
    (incomplete_dir / "model.safetensors").write_bytes(weight_bytes)
    (incomplete_dir / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"]}), encoding="utf-8")
    rep_inc = inspect_model_artifact_dir(incomplete_dir)
    assert rep_inc.ready_for_qual001_local is False
    assert rep_inc.weight_files_sha256 == {"model.safetensors": hashlib.sha256(weight_bytes).hexdigest()}
    assert "tokenizer_files(tokenizer.json/tokenizer_config.json)" in rep_inc.missing_requirements
    assert "evaluation_protocol" in rep_inc.missing_requirements

    # 2. Complete governed artifact with permissive license & full provenance
    complete_dir = tmp_path / "complete_model"
    complete_dir.mkdir()
    tok_bytes = b'{"version": "1.0"}'
    (complete_dir / "model.safetensors").write_bytes(weight_bytes)
    (complete_dir / "tokenizer.json").write_bytes(tok_bytes)
    (complete_dir / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"]}), encoding="utf-8")
    (complete_dir / "provenance.json").write_text(
        json.dumps(
            {
                "base_model_id": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
                "pinned_revision": "deadbeef1234",
                "license_id": "apache-2.0",
                "dataset_provenance": {"corpus_sha256": "a" * 64},
                "split_and_decontamination": {"ngram_decontaminated": True},
                "training_config": {"lora_r": 8},
                "training_logs": {"steps": 100},
                "reproducibility_metadata": {"seed": 42},
            }
        ),
        encoding="utf-8",
    )
    (complete_dir / "evaluation_results.json").write_text(
        json.dumps(
            {
                "evaluation_protocol": {"suite": "amde_7cat_v1"},
                "baseline_comparison": {"delta_accuracy": 0.05},
            }
        ),
        encoding="utf-8",
    )
    rep_ok = inspect_model_artifact_dir(complete_dir)
    assert rep_ok.ready_for_qual001_local is True
    assert rep_ok.provenance_kind == "REAL_OPEN_WEIGHT"
    assert rep_ok.license_permissive is True
    assert rep_ok.missing_requirements == ()
    assert rep_ok.tokenizer_files_sha256 == {"tokenizer.json": hashlib.sha256(tok_bytes).hexdigest()}


def test_qual001_l_local_host_qualification_runs_honestly(tmp_path: Path) -> None:
    torch_info = probe_local_torch_runtime()
    assert "execution_mode" in torch_info

    report = run_local_host_qual001_l(tmp_path / "qual001_l")
    assert report["qualification_track"] == "QUAL-001-L"
    assert report["local_system_integration"]["passed"] is True
    assert report["local_system_integration"]["wal_chain_valid"] is True
    assert report["local_system_integration"]["artifact_store_valid"] is True
    assert report["local_system_integration"]["replay_outcome"] == "VERIFIED_MATCH"
    assert report["real_model_qualification"]["status"] == "AWAITING_USER_KAGGLE_MODEL_ARTIFACT"
    assert report["overall_qual001_l_status"] == "LOCAL_SYSTEM_QUALIFIED_AWAITING_REAL_MODEL_ARTIFACT"


def test_qual003_replay_package_and_workflows_use_canonical_artifacts() -> None:
    workflows_src = Path("src/amde/aim_ultra/workflows.py").read_text(encoding="utf-8")
    assert "from amde.aim_ultra.artifacts import replay_and_verify_bundle" in workflows_src
    assert "from amde.aim_ultra.evidence import replay_and_verify_bundle" not in workflows_src

    pkg = json.loads(Path("docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json").read_text(encoding="utf-8"))
    cmd = pkg["replay_manifest"]["reproduction_command"]
    assert "amde.aim_ultra.artifacts" in cmd
    assert "amde.aim_ultra.evidence" not in cmd
    assert "AppData\\Local\\Temp" not in cmd
    assert "AppData/Local/Temp" not in cmd
    assert "aim_ultra_qual003_" not in cmd
