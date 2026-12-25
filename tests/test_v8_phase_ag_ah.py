"""Phase AG & AH tests: Task Intelligence and out-of-core N-D storage."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from amde_v75.core import ValidationError
from amde_v8.nd_data import NDTensorContract
from amde_v8.nd_engine import (
    ChunkedNDArrayStore,
    SparseCOO,
    available_nd_backends,
    read_parquet_optional,
    to_numpy_optional,
    write_parquet_optional,
)
from amde_v8.task_contract import ConstraintSpec
from amde_v8.task_intelligence import analyze_tabular_rows, inspect_and_plan_task


def test_task_intelligence_detects_quality_and_abstains_when_ambiguous() -> None:
    rows = [
        {"row_id": f"r{i}", "x": float(i), "const": 1, "ts": i, "y": i % 2}
        for i in range(20)
    ] + [{"row_id": "r0", "x": 0.0, "const": 1, "ts": 0, "y": 0}]
    q = analyze_tabular_rows(rows, target="y")
    assert q.duplicate_rows == 1
    assert "const" in q.constant_columns
    assert "row_id" in q.high_cardinality_id_suspects
    assert "ts" in q.temporal_column_suspects
    assert q.target_kind == "discrete_binary"

    # Ambiguous (no target, no task_hint) MUST abstain cleanly
    amb = inspect_and_plan_task(task_id="amb-1", rows=[{"x": 1.0}, {"x": 2.0}])
    assert amb.status == "AMBIGUOUS_TASK_REQUIRES_CLARIFICATION"
    assert amb.clarification_questions

    # Clear supervised classification plan
    plan = inspect_and_plan_task(
        task_id="cls-1",
        rows=rows,
        target="y",
        geometry={"dim": 4, "n_samples": 21, "condition_number": 5.0, "smooth": True},
        statement_for_cycle_check="VOI probability calibration across independent classification datasets Brier ECE",
    )
    assert plan.status == "PLANNED"
    assert plan.detected_task_family == "classification"
    assert plan.compatible_capabilities
    assert plan.optimizer_route is not None
    assert plan.failure_frontier_alerts
    assert plan.lifecycle["complete"] is False  # stages 1..3 recorded

    # Hard memory requirement fails closed when OS cannot enforce
    blocked = inspect_and_plan_task(
        task_id="blk-1",
        rows=rows,
        target="y",
        constraints=ConstraintSpec(require_hard_memory_limit=True),
    )
    if not blocked.resource_assessment["memory_limit_enforced"]:
        assert blocked.status == "BLOCKED_RESOURCE"


def test_chunked_nd_store_out_of_core_checkpoint_and_integrity(tmp_path: Path) -> None:
    n = 100_000  # 800 KB binary array processed strictly in 64 KB chunks
    contract = NDTensorContract("scientific_array", (n,), ("N",), units="kelvin")
    store = ChunkedNDArrayStore(tmp_path / "nd", contract, chunk_elements=8192)
    store.write_stream((float(i % 100) for i in range(n)))

    ck = tmp_path / "ck.json"
    partial = store.compute_streaming_stats(checkpoint_path=ck, n_hist_bins=10, hist_range=(0.0, 100.0), stop_after_chunks=4)
    assert partial["complete"] is False
    assert partial["max_chunk_bytes"] == 8192 * 8

    resumed = store.compute_streaming_stats(checkpoint_path=ck, n_hist_bins=10, hist_range=(0.0, 100.0))
    assert resumed["complete"] is True
    assert resumed["finite_count"] == n
    assert abs(resumed["mean"] - 49.5) < 1e-9
    assert resumed["min"] == 0.0 and resumed["max"] == 99.0
    assert sum(resumed["hist_bins"]) == n

    # Tampering detection via per-chunk SHA-256
    cfile = tmp_path / "nd" / "chunks" / "chunk_000000.bin"
    b = bytearray(cfile.read_bytes())
    b[0] ^= 0xFF
    cfile.write_bytes(bytes(b))
    with pytest.raises(ValidationError, match="SHA-256 mismatch"):
        store.read_chunk(0)


def test_sparse_coo_and_optional_interop(tmp_path: Path) -> None:
    sp = SparseCOO(shape=(3, 3), indices=((0, 0), (1, 2), (2, 1)), values=(2.0, 3.0, 4.0))
    assert sp.nnz() == 3
    assert abs(sp.density() - (3 / 9)) < 1e-12
    assert abs(sp.norm_l2() - math.sqrt(4 + 9 + 16)) < 1e-12
    assert sp.matvec([1.0, 2.0, 3.0]) == [2.0, 9.0, 8.0]

    backends = available_nd_backends()
    if backends["numpy"]:
        arr = to_numpy_optional([1.0, 2.0, 3.0, 4.0], (2, 2))
        assert tuple(arr.shape) == (2, 2)
    if backends["pyarrow"]:
        pq_path = tmp_path / "t.parquet"
        meta = write_parquet_optional(pq_path, {"a": [1, 2, 3], "b": [0.5, 1.5, 2.5]})
        assert meta["rows"] == 3
        back = read_parquet_optional(pq_path)
        assert back["a"] == [1, 2, 3]
