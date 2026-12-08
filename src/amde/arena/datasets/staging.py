"""Pre-materialized offline OpenML benchmark staging with SHA-256 verification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ..artifacts.hashing import sha256_file
from ..protocol import TrackScope
from .provenance import DatasetProvenance, compute_array_sha256
from .registry import ArenaDataset, load_openml_task_dataset


@dataclass(frozen=True)
class StagedTaskSpec:
    """Pinned OpenML task specification for official offline container execution."""

    openml_task_id: int
    track_scope: TrackScope
    split_kind: str = "iid"
    max_rows: Optional[int] = None
    note: str = ""


OFFICIAL_AUTOML_QUAL_SUITE: tuple[StagedTaskSpec, ...] = (
    StagedTaskSpec(31, TrackScope.IID, "iid", None, "OpenML credit-g binary classification"),
    StagedTaskSpec(37, TrackScope.IID, "iid", None, "OpenML diabetes binary classification"),
    StagedTaskSpec(3917, TrackScope.IID, "iid", None, "OpenML kc1 software-defect binary classification"),
    StagedTaskSpec(146821, TrackScope.IID, "iid", None, "OpenML car 4-class classification"),
    StagedTaskSpec(23, TrackScope.IID, "iid", None, "OpenML cmc 3-class classification"),
    StagedTaskSpec(359944, TrackScope.IID, "iid", None, "OpenML abalone regression"),
    StagedTaskSpec(2280, TrackScope.IID, "iid", None, "OpenML kin8nm regression"),
    StagedTaskSpec(
        219,
        TrackScope.BEYOND_IID,
        "temporal",
        4000,
        "OpenML electricity binary Beyond-IID forward temporal prefix (first 4000 chronological records)",
    ),
)


def stage_qualification_datasets(
    output_dir: Path,
    *,
    specs: Sequence[StagedTaskSpec] = OFFICIAL_AUTOML_QUAL_SUITE,
) -> Path:
    """Download, encode deterministically, and freeze pinned OpenML tasks to offline NPZ + SHA-256 manifest.

    Must run online BEFORE offline `--network=none` worker containers start.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []

    for spec in specs:
        ds = load_openml_task_dataset(
            spec.openml_task_id,
            track_scope=spec.track_scope,
            split_kind=spec.split_kind,
            max_rows=spec.max_rows,
        )
        npz_name = f"{ds.dataset_id}.npz"
        npz_path = out / npz_name
        arrays: dict[str, np.ndarray] = {"X": ds.X, "y": ds.y}
        if ds.groups is not None:
            arrays["groups"] = ds.groups
        if ds.timestamps is not None:
            arrays["timestamps"] = ds.timestamps
        if ds.shift_test_X is not None and ds.shift_test_y is not None:
            arrays["shift_test_X"] = ds.shift_test_X
            arrays["shift_test_y"] = ds.shift_test_y
        np.savez_compressed(npz_path, **arrays)

        entries.append(
            {
                "openml_task_id": int(spec.openml_task_id),
                "dataset_id": ds.dataset_id,
                "task_type": ds.task_type,
                "track_scope": ds.track_scope.value,
                "split_kind": ds.split_kind,
                "max_rows": spec.max_rows,
                "note": spec.note,
                "file": npz_name,
                "npz_sha256": sha256_file(npz_path),
                "x_sha256": compute_array_sha256(ds.X),
                "y_sha256": compute_array_sha256(ds.y),
                "provenance": ds.provenance.to_dict(),
            }
        )

    manifest = {
        "schema_version": "1.0.0",
        "suite": "official_automl_qual_v1",
        "staged_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_count": len(entries),
        "datasets": entries,
    }
    manifest_path = out / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def load_staged_datasets(
    staged_dir: Path,
    *,
    track_scope: Optional[TrackScope] = None,
) -> list[ArenaDataset]:
    """Load pre-materialized OpenML datasets completely offline and verify SHA-256 digests."""
    base = Path(staged_dir)
    manifest_path = base / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing staged dataset_manifest.json in {base}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    datasets: list[ArenaDataset] = []
    for entry in manifest.get("datasets", []):
        scope = TrackScope(str(entry["track_scope"]))
        if track_scope is not None and scope != track_scope:
            continue
        npz_path = base / str(entry["file"])
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing staged dataset archive: {npz_path}")
        actual_npz_sha = sha256_file(npz_path)
        if actual_npz_sha != entry.get("npz_sha256"):
            raise RuntimeError(
                f"Staged dataset archive SHA-256 mismatch for {entry['dataset_id']}: "
                f"{actual_npz_sha} != {entry.get('npz_sha256')}"
            )
        with np.load(npz_path, allow_pickle=False) as data:
            X = np.asarray(data["X"], dtype=np.float64)
            y = np.asarray(data["y"])
            groups = np.asarray(data["groups"]) if "groups" in data.files else None
            timestamps = np.asarray(data["timestamps"]) if "timestamps" in data.files else None
            shift_X = np.asarray(data["shift_test_X"], dtype=np.float64) if "shift_test_X" in data.files else None
            shift_y = np.asarray(data["shift_test_y"]) if "shift_test_y" in data.files else None

        if compute_array_sha256(X) != entry.get("x_sha256") or compute_array_sha256(y) != entry.get("y_sha256"):
            raise RuntimeError(f"Staged array SHA-256 mismatch for {entry['dataset_id']}")

        prov_raw = dict(entry["provenance"])
        prov = DatasetProvenance(**prov_raw)
        datasets.append(
            ArenaDataset(
                dataset_id=str(entry["dataset_id"]),
                task_type=str(entry["task_type"]),
                track_scope=scope,
                split_kind=str(entry["split_kind"]),
                X=X,
                y=y,
                provenance=prov,
                groups=groups,
                timestamps=timestamps,
                shift_test_X=shift_X,
                shift_test_y=shift_y,
            )
        )
    return datasets
