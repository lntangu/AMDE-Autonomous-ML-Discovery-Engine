"""Dataset suites and pinned external benchmark adapters (TabArena, BeyondArena, AMLB, OpenML)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from sklearn.datasets import make_classification, make_regression

from ..protocol import TrackScope
from .provenance import DatasetProvenance, build_dataset_provenance


@dataclass
class ArenaDataset:
    """Loaded tabular benchmark dataset with frozen provenance and optional group/time metadata."""

    dataset_id: str
    task_type: str  # binary | multiclass | regression
    track_scope: TrackScope
    split_kind: str  # iid | grouped | temporal | shift
    X: np.ndarray
    y: np.ndarray
    provenance: DatasetProvenance
    groups: Optional[np.ndarray] = None
    timestamps: Optional[np.ndarray] = None
    shift_test_X: Optional[np.ndarray] = None
    shift_test_y: Optional[np.ndarray] = None


def build_smoke_automl_suite(seed_offset: int = 0) -> list[ArenaDataset]:
    """Offline deterministic synthetic datasets spanning IID & Beyond-IID tracks for CI & smoke runs."""
    datasets: list[ArenaDataset] = []

    # 1. IID Binary classification
    Xb, yb = make_classification(
        n_samples=320,
        n_features=16,
        n_informative=8,
        n_redundant=3,
        n_classes=2,
        random_state=101 + seed_offset,
    )
    datasets.append(
        ArenaDataset(
            dataset_id="smoke_iid_binary",
            task_type="binary",
            track_scope=TrackScope.IID,
            split_kind="iid",
            X=Xb.astype(np.float64),
            y=yb.astype(np.int64),
            provenance=build_dataset_provenance(
                dataset_id="smoke_iid_binary",
                source="synthetic_offline_smoke",
                task_type="binary",
                track_scope=TrackScope.IID.value,
                license_spdx="MIT",
                X=Xb,
                y=yb,
            ),
        )
    )

    # 2. IID Multiclass classification
    Xm, ym = make_classification(
        n_samples=360,
        n_features=18,
        n_informative=10,
        n_redundant=2,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=202 + seed_offset,
    )
    datasets.append(
        ArenaDataset(
            dataset_id="smoke_iid_multiclass",
            task_type="multiclass",
            track_scope=TrackScope.IID,
            split_kind="iid",
            X=Xm.astype(np.float64),
            y=ym.astype(np.int64),
            provenance=build_dataset_provenance(
                dataset_id="smoke_iid_multiclass",
                source="synthetic_offline_smoke",
                task_type="multiclass",
                track_scope=TrackScope.IID.value,
                license_spdx="MIT",
                X=Xm,
                y=ym,
            ),
        )
    )

    # 3. IID Regression
    Xr, yr = make_regression(
        n_samples=300,
        n_features=14,
        n_informative=8,
        noise=8.5,
        random_state=303 + seed_offset,
    )
    datasets.append(
        ArenaDataset(
            dataset_id="smoke_iid_regression",
            task_type="regression",
            track_scope=TrackScope.IID,
            split_kind="iid",
            X=Xr.astype(np.float64),
            y=yr.astype(np.float64),
            provenance=build_dataset_provenance(
                dataset_id="smoke_iid_regression",
                source="synthetic_offline_smoke",
                task_type="regression",
                track_scope=TrackScope.IID.value,
                license_spdx="MIT",
                X=Xr,
                y=yr,
            ),
        )
    )

    # 4. Beyond-IID Grouped Binary
    rng_g = np.random.RandomState(404 + seed_offset)
    groups = np.repeat(np.arange(64), 5)
    Xg = rng_g.randn(len(groups), 12) + 0.35 * rng_g.randn(64, 12)[groups]
    logits_g = Xg[:, 0] * 1.1 - Xg[:, 1] * 0.8 + 0.4 * Xg[:, 2]
    yg = (logits_g + 0.25 * rng_g.randn(len(groups)) > 0).astype(np.int64)
    datasets.append(
        ArenaDataset(
            dataset_id="smoke_beyond_grouped_binary",
            task_type="binary",
            track_scope=TrackScope.BEYOND_IID,
            split_kind="grouped",
            X=Xg.astype(np.float64),
            y=yg,
            groups=groups,
            provenance=build_dataset_provenance(
                dataset_id="smoke_beyond_grouped_binary",
                source="synthetic_offline_smoke",
                task_type="binary",
                track_scope=TrackScope.BEYOND_IID.value,
                license_spdx="MIT",
                X=Xg,
                y=yg,
            ),
        )
    )

    # 5. Beyond-IID Temporal Classification (forward drift)
    rng_t = np.random.RandomState(505 + seed_offset)
    n_t = 320
    timestamps = np.arange(n_t, dtype=np.float64)
    Xt = rng_t.randn(n_t, 12)
    drift = (timestamps / n_t)[:, None] * 0.8
    Xt[:, :3] += drift
    yt = ((Xt[:, 0] - 0.7 * Xt[:, 1] + 0.5 * Xt[:, 3] - 0.3 * drift[:, 0]) > 0).astype(np.int64)
    datasets.append(
        ArenaDataset(
            dataset_id="smoke_beyond_temporal_binary",
            task_type="binary",
            track_scope=TrackScope.BEYOND_IID,
            split_kind="temporal",
            X=Xt.astype(np.float64),
            y=yt,
            timestamps=timestamps,
            provenance=build_dataset_provenance(
                dataset_id="smoke_beyond_temporal_binary",
                source="synthetic_offline_smoke",
                task_type="binary",
                track_scope=TrackScope.BEYOND_IID.value,
                license_spdx="MIT",
                X=Xt,
                y=yt,
            ),
        )
    )

    return datasets


def build_pinned_external_suite_specs() -> dict[str, dict[str, Any]]:
    """Pinned upstream benchmark suite definitions (zero bulk dataset vendoring)."""
    return {
        "tabarena_v0_1_iid": {
            "source_repo": "https://github.com/autogluon/tabarena",
            "license": "Apache-2.0",
            "track_scope": TrackScope.IID.value,
            "loader": "openml_task_ids",
            "description": "Pinned representative IID tabular tasks aligned with TabArena curation.",
            "openml_task_ids": [31, 37, 146818, 167120, 190137],
            "requires_network": True,
        },
        "beyondarena_shift_temporal": {
            "source_repo": "https://github.com/autogluon/tabarena",
            "license": "Apache-2.0",
            "track_scope": TrackScope.BEYOND_IID.value,
            "loader": "openml_suite_alias",
            "description": "BeyondArena temporal/grouped & covariate-shift benchmark track.",
            "openml_task_ids": [168757, 190146, 359955],
            "requires_network": True,
        },
        "amlb_cc18_subset": {
            "source_repo": "https://github.com/openml/automlbenchmark",
            "license": "MIT",
            "track_scope": TrackScope.IID.value,
            "loader": "openml_cc18_subset",
            "description": "Pinned AutoML Benchmark (AMLB) OpenML-CC18 subset.",
            "openml_task_ids": [31, 37, 14954, 146821, 167119],
            "requires_network": True,
        },
    }


def load_openml_task_dataset(
    task_id: int,
    *,
    track_scope: TrackScope = TrackScope.IID,
    split_kind: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> ArenaDataset:
    """Explicit opt-in loader for pinned OpenML tasks (never invoked in offline CI)."""
    import openml  # type: ignore

    task = openml.tasks.get_task(int(task_id), download_data=True)
    X_df, y_ser = task.get_X_and_y(dataset_format="dataframe")
    if max_rows is not None and len(X_df) > int(max_rows):
        # Preserve contiguous prefix order (essential for Beyond-IID temporal streams).
        n_keep = max(16, int(max_rows))
        X_df = X_df.iloc[:n_keep].copy()
        y_ser = y_ser.iloc[:n_keep].copy()

    X_enc = X_df.copy()
    for col in X_enc.columns:
        if str(X_enc[col].dtype) in ("object", "category", "string", "bool"):
            X_enc[col] = X_enc[col].astype("category").cat.codes
    X_arr = X_enc.to_numpy(dtype=np.float64, na_value=np.nan)

    openml_task_type = str(getattr(task, "task_type", "")).lower()
    is_reg = "regression" in openml_task_type
    is_cls = "classification" in openml_task_type
    if not is_reg and (
        is_cls or str(y_ser.dtype) in ("object", "category", "bool", "string") or len(np.unique(y_ser)) <= 20
    ):
        codes, inv = np.unique(y_ser.astype(str), return_inverse=True)
        n_cls = len(codes)
        y_arr = inv.astype(np.int64)
        task_type = "binary" if n_cls == 2 else "multiclass"
    else:
        y_arr = y_ser.to_numpy(dtype=np.float64)
        task_type = "regression"

    eff_split_kind = split_kind or ("iid" if track_scope == TrackScope.IID else "temporal")
    timestamps = np.arange(len(X_arr), dtype=np.float64) if eff_split_kind == "temporal" else None

    ds_meta = getattr(task, "get_dataset", lambda: None)()
    license_str = str(getattr(ds_meta, "licence", "") or "Public / OpenML Upstream Dataset License")
    ds_id = f"openml_task_{int(task_id)}"
    return ArenaDataset(
        dataset_id=ds_id,
        task_type=task_type,
        track_scope=track_scope,
        split_kind=eff_split_kind,
        X=X_arr,
        y=y_arr,
        timestamps=timestamps,
        provenance=build_dataset_provenance(
            dataset_id=ds_id,
            source=f"https://www.openml.org/t/{int(task_id)}",
            task_type=task_type,
            track_scope=track_scope.value,
            license_spdx=license_str,
            X=X_arr,
            y=y_arr,
        ),
    )
