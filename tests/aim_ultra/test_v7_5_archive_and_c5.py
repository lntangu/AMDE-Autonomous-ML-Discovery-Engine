"""Tests for C7 Unified ArchiveContract, C5 native wheel evidence, and a2288f2 minor verifier fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from amde.aim_ultra.archive import (
    CeOceArchiveAdapter,
    QdParetoArchive,
    assert_archive_contract,
)
from amde.aim_ultra.artifacts import ArtifactStore
from amde.aim_ultra.contracts import (
    AuthorityRole,
    EvidencePointer,
    HoldoutAccessError,
    SplitRole,
    sha256_bytes,
)
from amde.aim_ultra.interfaces import ArchiveEntry
from amde.aim_ultra.ir import make_adam_like_program, make_momentum_program
from amde.aim_ultra.ledger_wal import WalEventLedger
from amde.aim_ultra.memory import ContinualKnowledgeStore
from amde.aim_ultra.portfolio_tracks import CeOceArchiveTrack
from amde.aim_ultra.providers.base import ProviderError
from amde.aim_ultra.providers.connectors import _read_bounded_bytes
from scripts.aim_ultra.verify_v7_5_provenance import verify_v7_5_provenance

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_entry(
    entry_id: str,
    *,
    niche: tuple[int, ...] = (0, 0),
    desc: tuple[float, ...] = (0.1, 0.2),
    fitness: float = 0.5,
    complexity: float = 4.0,
    split_role: str = SplitRole.TRAIN.value,
    source_role: AuthorityRole = AuthorityRole.PROPOSER,
    verified: bool = False,
    evidence_pointer: EvidencePointer | None = None,
) -> ArchiveEntry:
    return ArchiveEntry(
        entry_id=entry_id,
        niche_key=niche,
        descriptor=desc,
        fitness=fitness,
        complexity=complexity,
        payload={"name": entry_id},
        generator_family="quad",
        split_role=split_role,
        source_role=source_role,
        verified=verified,
        evidence_pointer=evidence_pointer,
    )


def test_c7_archive_entry_validation_rejects_bad_types() -> None:
    with pytest.raises(ValueError):
        _make_entry("bad_bool_niche", niche=(True, 0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _make_entry("bad_len", niche=(0, 1), desc=(0.1,))
    with pytest.raises(ValueError):
        _make_entry("bad_split", split_role="bogus_split_name")
    with pytest.raises(TypeError):
        ArchiveEntry(
            entry_id="bad_payload",
            niche_key=(0,),
            descriptor=(0.0,),
            fitness=0.5,
            complexity=1.0,
            payload="not-a-mapping",  # type: ignore[arg-type]
            generator_family="quad",
            split_role=SplitRole.TRAIN.value,
            source_role=AuthorityRole.PROPOSER,
        )
    with pytest.raises(Exception):
        _make_entry("bad_inf", fitness=float("inf"))
    with pytest.raises(Exception):
        _make_entry("bad_cplx", complexity=-1.0)


def test_c7_qd_pareto_archive_selection_eviction_and_holdout_guard() -> None:
    arch = assert_archive_contract(QdParetoArchive("test_arch", max_entries=2))
    assert arch.best() is None

    with pytest.raises(HoldoutAccessError):
        arch.insert(_make_entry("h1", split_role=SplitRole.SEALED_HOLDOUT.value))
    with pytest.raises(HoldoutAccessError):
        arch.insert(_make_entry("h2", split_role=SplitRole.OOD_GENERATOR_HOLDOUT.value))

    assert arch.insert(_make_entry("a1", niche=(0, 0), fitness=0.5, complexity=10.0)) == (True, True)
    # Better fitness replaces niche
    assert arch.insert(_make_entry("a2", niche=(0, 0), fitness=0.8, complexity=10.0)) == (True, True)
    # Tie on fitness: lower complexity wins
    assert arch.insert(_make_entry("a3", niche=(0, 0), fitness=0.8, complexity=5.0)) == (True, True)
    # Worse fitness ignored
    assert arch.insert(_make_entry("a4", niche=(0, 0), fitness=0.2, complexity=1.0)) == (False, False)
    # Second niche (lower fitness, lower complexity -> Pareto non-dominated!)
    assert arch.insert(_make_entry("b1", niche=(1, 0), fitness=0.6, complexity=2.0)) == (True, False)
    assert len(arch.pareto_frontier()) == 2
    # Mutating returned snapshots must NOT mutate stored archive state
    top = arch.best()
    assert top is not None
    top.payload["name"] = "TAMPERED"
    assert arch.best().payload["name"] == "a3"  # type: ignore[union-attr]
    # Worse-than-all new niche rejected without self-eviction inflating counters
    assert arch.insert(_make_entry("c_worse", niche=(2, 0), fitness=0.1, complexity=20.0)) == (False, False)
    st0 = arch.stats()
    assert st0["size"] == 2 and st0["total_evictions"] == 0 and st0["best_entry_id"] == "a3"
    # Stronger new niche genuinely evicts worst retained elite (b1=0.6)
    assert arch.insert(_make_entry("c_better", niche=(2, 0), fitness=0.7, complexity=4.0)) == (True, False)
    st = arch.stats()
    assert st["size"] == 2 and st["total_evictions"] == 1 and st["best_entry_id"] == "a3"
    assert {e.entry_id for e in arch.sample_elites(10)} == {"a3", "c_better"}


def test_c7_export_verified_only_to_continual_knowledge_store(tmp_path: Path) -> None:
    ledger = WalEventLedger(tmp_path / "events.sqlite")
    try:
        store = ArtifactStore(tmp_path / "blobs")
        art_sha = store.put_bytes(b"verified-archive-payload")
        ev = ledger.append(
            "ARCHIVE_VERIFIED",
            {"artifact_sha256": art_sha},
            actor_role=AuthorityRole.VERIFIER,
        )
        ptr = EvidencePointer(
            artifact_sha256=art_sha,
            kind="verification_report",
            label="c7_test_verification",
            ledger_seq=ev["seq"],
            ledger_event_sha256=ev["event_sha256"],
        )
        ks = ContinualKnowledgeStore(ledger=ledger, artifact_store=store)
        arch = QdParetoArchive("verified_arch", max_entries=8)
        arch.insert(
            _make_entry(
                "ok_elite",
                niche=(0, 0),
                fitness=0.9,
                complexity=3.0,
                source_role=AuthorityRole.VERIFIER,
                verified=True,
                evidence_pointer=ptr,
            )
        )
        arch.insert(
            _make_entry(
                "untrusted_elite",
                niche=(1, 0),
                fitness=0.95,
                complexity=2.0,
                source_role=AuthorityRole.PROPOSER,
                verified=True,
                evidence_pointer=ptr,
            )
        )
        arch.insert(
            _make_entry(
                "unverified_elite",
                niche=(2, 0),
                fitness=0.85,
                complexity=4.0,
                source_role=AuthorityRole.VERIFIER,
                verified=False,
                evidence_pointer=ptr,
            )
        )
        out = arch.export_verified_to_knowledge_store(ks, max_entries=8)
        assert out["exported_count"] == 1
        assert out["exported_ids"] == ["arch:verified_arch:ok_elite"]
        reasons = {s["entry_id"]: s["reason"] for s in out["skipped"]}
        assert reasons["untrusted_elite"] == "untrusted_role:PROPOSER"
        assert reasons["unverified_elite"] == "not_verified"
    finally:
        ledger.close()


def test_c7_ce_oce_archive_adapter() -> None:
    track = CeOceArchiveTrack()
    adapter = assert_archive_contract(CeOceArchiveAdapter(track))
    p_mom = make_momentum_program(0.9)
    p_adam = make_adam_like_program(0.9, 0.999)
    ins1, best1 = adapter.insert(
        ArchiveEntry(
            entry_id=p_mom.structural_hash(),
            niche_key=(0, 0, 0, 0),
            descriptor=(0.0, 0.0, 0.0, 0.0),
            fitness=0.4,
            complexity=float(p_mom.total_nodes()),
            payload=p_mom.to_dict(include_metadata=False),
            generator_family="ce_oce",
            split_role=SplitRole.TRAIN.value,
            source_role=AuthorityRole.PROPOSER,
        )
    )
    assert ins1 is True and best1 is True
    adapter.insert(
        ArchiveEntry(
            entry_id=p_adam.structural_hash(),
            niche_key=(1, 1, 0, 0),
            descriptor=(0.5, 0.5, 0.0, 0.0),
            fitness=0.75,
            complexity=float(p_adam.total_nodes()),
            payload=p_adam.to_dict(include_metadata=False),
            generator_family="ce_oce",
            split_role=SplitRole.TRAIN.value,
            source_role=AuthorityRole.PROPOSER,
        )
    )
    assert adapter.best() is not None and adapter.best().fitness == 0.75
    assert adapter.stats()["size"] == 2


def test_c5_native_wheel_evidence_schema_and_honesty() -> None:
    doc = json.loads((REPO_ROOT / "docs" / "aim-ultra" / "C5_NATIVE_WHEEL_EVIDENCE.json").read_text(encoding="utf-8"))
    assert doc["external_qualification_status"] == "NO_GO"
    plats = {w["platform"]: w for w in doc["wheels"]}
    assert set(plats) == {"windows", "linux_wsl2"}
    for plat, w in plats.items():
        assert len(w["wheel_sha256"]) == 64, plat
        assert w["exports_count"] == 18, plat
        assert w["egraph_sound_single"] is True and w["egraph_sound_batch"] is True, plat
        assert w["active_simd_isa"] == "avx2+fma", plat


def test_chunked_bounded_bytes_and_provenance_dup_rejection(tmp_path: Path) -> None:
    class _MultiChunk:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        def read(self, n: int) -> bytes:
            if not self._chunks:
                return b""
            out = self._chunks.pop(0)
            return out[:n]

    with pytest.raises(ProviderError, match="exceeded bounded cap"):
        _read_bounded_bytes(_MultiChunk([b"abcd", b"efgh", b"ijkl"]), 10, "https://example.com/stream", chunk_size=4)
    assert _read_bounded_bytes(_MultiChunk([b"abc", b"de"]), 10, "https://example.com/ok", chunk_size=4) == b"abcde"
    with pytest.raises(ValueError):
        _read_bounded_bytes(_MultiChunk([b"ab"]), 10, "https://example.com/bad", chunk_size=0)
    with pytest.raises(ValueError):
        _read_bounded_bytes(_MultiChunk([b"ab"]), 10, "https://example.com/bad", chunk_size=-1)
    with pytest.raises(ValueError):
        _read_bounded_bytes(_MultiChunk([b"ab"]), -1, "https://example.com/bad", chunk_size=4)
    with pytest.raises(ValueError):
        _read_bounded_bytes(_MultiChunk([b"ab"]), 10, "https://example.com/bad", chunk_size=True)  # type: ignore[arg-type]

    # Duplicate delta paths & uppercase release SHA normalization in V7.5 provenance verifier
    import subprocess

    fake_root = tmp_path / "fake_repo"
    (fake_root / "manifests" / "research").mkdir(parents=True)
    rel_manifest = fake_root / "SHA256SUMS.txt"
    rel_manifest.write_text("", encoding="utf-8")
    rel_sha = sha256_bytes(b"")
    res_manifest = fake_root / "manifests" / "research" / "SHA256SUMS_AIM_ULTRA.txt"
    res_manifest.write_text("", encoding="utf-8")
    policy_path = fake_root / "manifests" / "research" / "RESEARCH_MANIFEST_POLICY.json"
    policy_path.write_text(
        json.dumps(
            {
                "release_manifest": "SHA256SUMS.txt",
                "release_manifest_sha256": rel_sha,
                "research_manifest": "manifests/research/SHA256SUMS_AIM_ULTRA.txt",
                "permitted_self_referential_exclusions": [
                    "SHA256SUMS.txt",
                    "manifests/research/SHA256SUMS_AIM_ULTRA.txt",
                ],
            }
        ),
        encoding="utf-8",
    )
    dup_delta = fake_root / "dup.json"
    dup_delta.write_text(
        json.dumps(
            {
                "v7_1_1_manifest_sha256": rel_sha.upper(),
                "unexpected_deltas": [],
                "v7_5_intentional_deltas": [
                    {"path": "pyproject.toml", "v7_1_1_sha256": "a" * 64, "v7_5_sha256": "b" * 64},
                    {"path": "pyproject.toml", "v7_1_1_sha256": "a" * 64, "v7_5_sha256": "c" * 64},
                ],
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=fake_root, check=True)
    subprocess.run(
        ["git", "add", "SHA256SUMS.txt", "manifests/research/SHA256SUMS_AIM_ULTRA.txt"],
        cwd=fake_root,
        check=True,
    )
    rep = verify_v7_5_provenance(fake_root, delta_rel="dup.json")
    assert rep["passed"] is False
    assert "duplicate_delta_entry:pyproject.toml" in rep["errors"]
    assert "delta_manifest_release_sha_mismatch" not in rep["errors"]

    # Outside-root / traversal delta_rel must fail closed immediately
    rep_escape = verify_v7_5_provenance(fake_root, delta_rel=str(dup_delta))
    assert rep_escape["passed"] is False
    assert rep_escape["error_count"] == 1
    assert any(e.startswith("unsafe_delta_relpath:") for e in rep_escape["errors"])
    rep_trav = verify_v7_5_provenance(fake_root, delta_rel="../dup.json")
    assert rep_trav["passed"] is False
    assert rep_trav["error_count"] == 1
    assert any(e.startswith("unsafe_delta_relpath:") for e in rep_trav["errors"])
    rep_drive = verify_v7_5_provenance(fake_root, delta_rel="C:dup.json")
    assert rep_drive["passed"] is False
    assert rep_drive["error_count"] == 1
    assert any(e.startswith("unsafe_delta_relpath:") for e in rep_drive["errors"])


def test_iso001_contained_subprocess_and_drain_helper() -> None:
    import sys
    from amde.aim_ultra.isolation import ContainedSubprocess, run_bounded_subprocess_command, start_bounded_drain_thread

    res = run_bounded_subprocess_command([sys.executable, "-c", "print('iso_ok')"], timeout_s=5.0)
    assert res["exit_code"] == 0 and "iso_ok" in res["stdout"] and res["pid_alive_after"] is False

    # Direct ContainedSubprocess + bounded drain check
    buf = bytearray()
    with ContainedSubprocess([sys.executable, "-P", "-c", "import sys; sys.stderr.write('x'*500); sys.stdout.write('ok')"]) as guard:
        assert guard.proc is not None
        t_err = start_bounded_drain_thread(guard.proc.stderr, 64, buf)
        out = guard.proc.stdout.read()  # type: ignore[union-attr]
        rc = guard.proc.wait(timeout=5.0)
        t_err.join(timeout=2.0)
    assert rc == 0 and out == b"ok" and len(buf) == 65  # cap+1 overflow sentinel
    assert not guard.alive_pids_after()

    # M1 regression: concurrent watchdog terminate() vs close() must be race-free & idempotent
    import threading
    with ContainedSubprocess([sys.executable, "-P", "-c", "import time; time.sleep(5.0)"]) as race_guard:
        errors: list[Exception] = []
        def _call(fn_name: str) -> None:
            try:
                getattr(race_guard, fn_name)()
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
        threads = [threading.Thread(target=_call, args=("terminate" if i % 2 == 0 else "close",)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert not errors
        assert not race_guard.alive_pids_after()
