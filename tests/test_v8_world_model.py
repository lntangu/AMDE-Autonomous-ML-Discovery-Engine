"""Tests for V8 Slice 4.1 — Temporal, Replayable World Model backed by canonical WalEventLedger."""

from __future__ import annotations

from pathlib import Path

import pytest

from amde_v75.core import ValidationError
from amde_v75.extensions import WorldModel
from amde_v8.world_model import WorldModelEngine


def test_world_model_lifecycle_contradiction_snapshot_and_deterministic_replay(tmp_path: Path) -> None:
    db = tmp_path / "wm_ledger.sqlite3"
    with WorldModelEngine(db) as wm:
        assert isinstance(wm, WorldModel)
        wm.create_entity("alg:sgd", "Algorithm", {"lr": 0.04}, provenance={"source": "slice2"}, validity_state="ACTIVE")
        wm.create_entity("alg:norm_mom", "Algorithm", {"lr": 0.04}, provenance={"source": "slice2"}, validity_state="PROPOSED")
        wm.create_entity("ds:huber", "Dataset", {"dim": 10}, provenance={"source": "slice3"}, validity_state="ACTIVE")
        wm.add_relation("alg:norm_mom", "EVALUATED_ON", "ds:huber", evidence_refs=["ev:1"], provenance={"run": "s3"})

        # Duplicate rejected
        with pytest.raises(ValidationError, match="already exists"):
            wm.create_entity("alg:sgd", "Algorithm", {}, provenance={"source": "dup"})
        # Ungrounded relation rejected
        with pytest.raises(ValidationError, match="evidence_ref"):
            wm.add_relation("alg:sgd", "EVALUATED_ON", "ds:huber", evidence_refs=[], provenance={"run": "bad"})

        wm.apply_transition("alg:norm_mom", "ACTIVE", attribute_updates={"note": "promoted"}, evidence_refs=["ev:1"], provenance={"run": "s3"})
        wm.record_observation("alg:norm_mom", {"score": 3.3661, "landscape": "pseudo_huber"}, provenance={"run": "s3"})
        pred = wm.predict_outcome({"algorithm_id": "alg:norm_mom"}, {})
        assert pred["calibration_status"] == "UNCALIBRATED"

        # Record contradiction -> transitions to CONTRADICTED & retains history
        wm.record_contradiction("alg:norm_mom", "Loses 0/10 on heldout_shifted_quad", evidence_refs=["ev:quad"], provenance={"run": "s3"})
        assert wm.get_entity("alg:norm_mom").validity_state == "CONTRADICTED"  # type: ignore[union-attr]
        # Illegal transition out of ARCHIVED rejected
        wm.apply_transition("alg:sgd", "ARCHIVED", provenance={"run": "cleanup"})
        with pytest.raises(ValidationError, match="Invalid state transition"):
            wm.apply_transition("alg:sgd", "ACTIVE", provenance={"run": "illegal"})

        snap = wm.snapshot_state("post_s3")
        assert wm.validate_consistency()["consistent"] is True
        trace = wm.trace_evidence("alg:norm_mom")
        assert len(trace["contradictions"]) == 1 and "ev:1" in trace["evidence_refs"]

    # Fresh instance must reconstruct IDENTICAL world state purely via WAL replay!
    with WorldModelEngine(db) as wm2:
        rep = wm2.replay_changes()
        assert rep["ledger_ok"] is True and rep["entities"] == 3 and rep["relations"] == 1
        assert wm2.get_entity("alg:norm_mom").validity_state == "CONTRADICTED"  # type: ignore[union-attr]
        assert wm2.snapshot_state("replayed")["state_sha256"] == snap["state_sha256"]
