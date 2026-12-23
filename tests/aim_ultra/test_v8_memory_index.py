"""Tests for V8-MEM-SEMANTIC hybrid holdout-safe memory index."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from amde.aim_ultra.archive import QdParetoArchive
from amde.aim_ultra.artifacts import ArtifactStore
from amde.aim_ultra.contracts import (
    AuthorityRole,
    DataLeakageError,
    EvidencePointer,
    SplitRole,
    TamperDetectedError,
    sha256_bytes,
)
from amde.aim_ultra.interfaces import ArchiveEntry
from amde.aim_ultra.ledger_wal import WalEventLedger
from amde.aim_ultra.memory import ContinualKnowledgeStore, KnowledgeEntry
from amde.aim_ultra.memory_index import (
    EMBEDDING_BACKEND_DEFAULT,
    HybridSemanticMemoryIndex,
    IndexedRecord,
    deterministic_ngram_hash_vector,
    extract_procedural_ops,
    tokenize_identifier_aware,
)


def _rec(
    record_id: str,
    text: str,
    *,
    family: str = "quad",
    split_role: str = SplitRole.TRAIN.value,
    source_role: AuthorityRole = AuthorityRole.VERIFIER,
    verified: bool = True,
    dataset_sha: str | None = None,
    fitness: float | None = None,
    complexity: float | None = None,
    ops: tuple[str, ...] = (),
) -> IndexedRecord:
    return IndexedRecord(
        record_id=record_id,
        source_kind="knowledge_entry",
        kind="verified_fact",
        text=text,
        generator_family=family,
        split_role=split_role,
        source_role=source_role,
        verified=verified,
        dataset_materialized_sha256=dataset_sha,
        fitness=fitness,
        complexity=complexity,
        ops=ops,
    )


def test_memory_index_zero_eager_torch_and_deterministic_vectors() -> None:
    rc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from amde.aim_ultra.memory_index import HybridSemanticMemoryIndex; assert 'torch' not in sys.modules",
        ],
        check=False,
    )
    assert rc.returncode == 0
    assert tokenize_identifier_aware("AdamLike_UpdateStepV2") == ["adam", "like", "update", "step", "v2"]
    v1 = deterministic_ngram_hash_vector("momentum update rule", dim=64)
    v2 = deterministic_ngram_hash_vector("momentum update rule", dim=64)
    assert v1.shape == (64,) and (v1 == v2).all()
    assert extract_procedural_ops({"op": "sub", "args": [{"op": "mul"}, {"op": "sqrt_abs"}]}) == ("mul", "sqrt_abs", "sub")


def test_memory_index_holdout_trust_and_retroactive_purge() -> None:
    idx = HybridSemanticMemoryIndex("sec_idx", embedding_dim=64)
    assert idx.index_record(_rec("u1", "untrusted", source_role=AuthorityRole.PROPOSER))["status"] == "REJECTED_UNTRUSTED"
    assert idx.index_record(_rec("u2", "unverified", verified=False))["status"] == "REJECTED_UNVERIFIED"
    assert idx.index_record(_rec("t1", "quadratic momentum step", family="fam_a"))["status"] == "INDEXED"

    # Holdout split rejected AND retroactively purges tainted family!
    with pytest.raises(DataLeakageError):
        idx.index_record(_rec("h1", "secret holdout", family="fam_a", split_role=SplitRole.SEALED_HOLDOUT.value))
    assert idx.stats()["size"] == 0

    with pytest.raises(DataLeakageError):
        idx.index_record(_rec("t2", "post taint same family", family="fam_a"))

    ds_sha = sha256_bytes(b"holdout-ds")
    assert idx.index_record(_rec("t3", "clean family tainted hash", family="fam_b", dataset_sha=ds_sha))["status"] == "INDEXED"
    assert idx.register_holdout_dataset_hash(ds_sha) == 1
    assert idx.stats()["size"] == 0

    with pytest.raises(DataLeakageError):
        idx.index_record(_rec("t4", "val split", family="fam_c", split_role=SplitRole.VALIDATION.value))


def test_memory_index_hybrid_ranking_and_procedural_filters() -> None:
    idx = HybridSemanticMemoryIndex("rank_idx", embedding_dim=128)
    idx.index_record(_rec("r1", "adaptive momentum optimizer step with rmsprop scaling", fitness=0.92, complexity=6.0, ops=("mul", "sqrt_abs", "div")))
    idx.index_record(_rec("r2", "simple gradient descent constant learning rate", fitness=0.60, complexity=2.0, ops=("mul", "sub")))
    idx.index_record(_rec("r3", "noisy rosenbrock adaptive momentum clipping", fitness=0.81, complexity=8.0, ops=("clip", "mul")))

    hits = idx.search("adaptive momentum rmsprop", top_k=2)
    assert len(hits) == 2 and hits[0]["record"]["record_id"] == "r1"
    assert hits[0]["embedding_backend"] == EMBEDDING_BACKEND_DEFAULT

    filtered = idx.search("optimizer", top_k=5, min_fitness=0.8, max_complexity=7.0, required_ops=("sqrt_abs",))
    assert [h["record"]["record_id"] for h in filtered] == ["r1"]

    with pytest.raises(ValueError):
        idx.search("x", lexical_weight=0.0, vector_weight=0.0)


def test_memory_index_sync_from_knowledge_store_and_archive(tmp_path: Path) -> None:
    ledger = WalEventLedger(tmp_path / "events.sqlite")
    try:
        store = ArtifactStore(tmp_path / "blobs")
        art_sha = store.put_bytes(b"verified-index-evidence")
        ev = ledger.append("VERIFIED", {"artifact_sha256": art_sha}, actor_role=AuthorityRole.VERIFIER)
        ptr = EvidencePointer(
            artifact_sha256=art_sha,
            kind="verification_report",
            label="mem_idx_test",
            ledger_seq=ev["seq"],
            ledger_event_sha256=ev["event_sha256"],
        )
        ks = ContinualKnowledgeStore(ledger=ledger, artifact_store=store)
        ks.ingest(
            KnowledgeEntry(
                entry_id="ke_train",
                kind="verified_fact",
                key="momentum_gain",
                value={"op": "add", "note": "cosine decay improved convergence"},
                source_role=AuthorityRole.VERIFIER,
                split_role=SplitRole.TRAIN,
                generator_family="quad",
                verified=True,
                evidence_pointer=ptr,
            )
        )
        ks.ingest(
            KnowledgeEntry(
                entry_id="ke_holdout",
                kind="verified_fact",
                key="holdout_secret",
                value={"note": "do not leak"},
                source_role=AuthorityRole.VERIFIER,
                split_role=SplitRole.SEALED_HOLDOUT,
                generator_family="secret_fam",
                verified=True,
                evidence_pointer=ptr,
            )
        )

        arch = QdParetoArchive("idx_arch", max_entries=8)
        arch.insert(
            ArchiveEntry(
                entry_id="elite_ok",
                niche_key=(0, 0),
                descriptor=(0.1, 0.2),
                fitness=0.88,
                complexity=5.0,
                payload={"op": "sub", "args": [{"op": "sqrt_abs"}]},
                generator_family="quad",
                split_role=SplitRole.TRAIN.value,
                source_role=AuthorityRole.VERIFIER,
                verified=True,
                evidence_pointer=ptr,
            )
        )
        arch.insert(
            ArchiveEntry(
                entry_id="elite_proposer",
                niche_key=(1, 0),
                descriptor=(0.2, 0.3),
                fitness=0.99,
                complexity=2.0,
                payload={"op": "mul"},
                generator_family="quad",
                split_role=SplitRole.TRAIN.value,
                source_role=AuthorityRole.PROPOSER,
                verified=True,
                evidence_pointer=ptr,
            )
        )

        idx = HybridSemanticMemoryIndex("sync_idx", embedding_dim=64)
        out_ks = idx.sync_from_knowledge_store(ks)
        out_ar = idx.sync_from_archive(arch)
        assert out_ks["indexed"] == 1
        assert out_ar["indexed"] == 1 and out_ar["skipped"] == 1
        hits = idx.search("convergence cosine decay", top_k=5)
        assert {h["record"]["record_id"] for h in hits} == {"ks:ke_train", "arch:elite_ok"}
        assert "secret_fam" in idx._holdout_families

        # SQLite WAL round-trip + tamper detection
        db = tmp_path / "sem_idx.sqlite"
        saved = idx.save_to_sqlite(db)
        reloaded = HybridSemanticMemoryIndex("tmp", embedding_dim=64)
        loaded = reloaded.load_from_sqlite(db)
        assert loaded["state_sha256"] == saved["state_sha256"]
        assert reloaded.stats()["size"] == 2
        assert reloaded.search("sqrt_abs", required_ops=("sqrt_abs",))[0]["record"]["record_id"] == "arch:elite_ok"

        # Tamper JSON (both whitespace and content) -> must fail closed!
        conn = sqlite3.connect(str(db))
        conn.execute("UPDATE semantic_index_snapshots SET state_json = state_json || ' '")
        conn.commit()
        conn.close()
        with pytest.raises(TamperDetectedError):
            HybridSemanticMemoryIndex("tmp2", embedding_dim=64).load_from_sqlite(db)
        conn = sqlite3.connect(str(db))
        conn.execute("UPDATE semantic_index_snapshots SET state_json = replace(state_json, 'cosine', 'linear')")
        conn.commit()
        conn.close()
        with pytest.raises(TamperDetectedError):
            HybridSemanticMemoryIndex("tmp3", embedding_dim=64).load_from_sqlite(db)
        with pytest.raises(TamperDetectedError):
            HybridSemanticMemoryIndex("tmp4", embedding_dim=32).load_from_sqlite(db)
    finally:
        ledger.close()
