"""Regression tests closing remaining Reviewer A, B, and C findings."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path

import numpy as np
import pytest

from amde.aim_ultra.cas_cache import CacheKey, ContentAddressedCache, ExecutionMode, TamperDetectedError
from amde.aim_ultra.contracts import ContractValidationError, ResourceBudget, strict_canonical_json
from amde_v75.core import ValidationError
from amde_v8.calibration import expected_calibration_error
from amde_v8.modalities import cosine_sim, l2_normalize, nearest_centroid_fit, nearest_centroid_predict
from amde_v8.modalities.audio import extract_audio_features
from amde_v8.modalities.cross_modal import cross_modal_retrieval, fuse_multimodal_classify
from amde_v8.modalities.graph import SimpleGraph
from amde_v8.modalities.image_2d import classify_images, extract_image_features
from amde_v8.modalities.spatial_3d import detect_point_cloud_outliers, extract_point_cloud_features
from amde_v8.modalities.timeseries import forecast_lag_ridge, forecast_naive
from amde_v8.modalities.video import detect_video_events, extract_video_features
from amde_v8.ranking import PairwiseLogisticRanker, parse_kamishima_sushi_label_ranking
from amde_v8.survival import validate_longitudinal_feature_times
from amde_v8.world_model import WorldModelEngine


class _NanEnum(Enum):
    BAD = float("nan")


def _ck(idx: int) -> CacheKey:
    h = "a" * 64
    return CacheKey(
        namespace="ns",
        dataset_materialized_sha256=h,
        schema_split_id="split_1",
        candidate_canonical_sha256=h,
        model_checkpoint_sha256=h,
        dependencies_sha256=h,
        compiler_runtime_sha256=h,
        seed=idx,
        protocol_version="v1",
        config_sha256=h,
        hw_profile="cpu",
    )


def test_cas_cache_concurrent_evict_and_sidecar_symlink(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas", max_entries=3)

    # Concurrent puts sharing payload with LRU eviction must never raise or lose live entries
    def _put(i: int) -> None:
        cache.put_json(_ck(i), {"shared": i % 2}, mode=ExecutionMode.DEV)

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_put, range(24)))

    # Symlinked -wal sidecar rejected
    d2 = tmp_path / "sym_cas"
    d2.mkdir()
    tgt = tmp_path / "tgt"
    tgt.write_text("x", encoding="utf-8")
    try:
        (d2 / "cas_index.sqlite-wal").symlink_to(tgt)
    except OSError:
        pytest.skip("OS policy forbids unprivileged symlink creation")
    with pytest.raises(TamperDetectedError):
        ContentAddressedCache(d2)


def test_contracts_canonical_json_depth_cycle_collision_enum() -> None:
    with pytest.raises(ContractValidationError):
        strict_canonical_json({1: "a", "1": "b"})
    with pytest.raises(ContractValidationError):
        strict_canonical_json({"e": _NanEnum.BAD})
    cyc: dict[str, object] = {}
    cyc["self"] = cyc
    with pytest.raises(ContractValidationError):
        strict_canonical_json(cyc)
    deep: object = 0
    for _ in range(80):
        deep = [deep]
    with pytest.raises(ContractValidationError):
        strict_canonical_json(deep)


def test_resource_v2_gpu_budget_bypass_and_env_scrub() -> None:
    pytest.importorskip("psutil")
    from amde.aim_ultra.resource_v2 import ResourceControllerV2, ResourceLimitError, profile_kaggle_dual_t4, scrub_environment

    rc = ResourceControllerV2(profile_kaggle_dual_t4(), budget=ResourceBudget(allow_gpu=False))
    with pytest.raises(ResourceLimitError):
        with rc.reserve("sneaky", gpu_device_index=0, vram_mib=1.0):
            pass
    env = scrub_environment({"LD_PRELOAD": "/tmp/evil.so", "PYTHONSTARTUP": "/tmp/s.py", "PYTHONNOUSERSITE": "0"}, strict_allowlist=False)
    assert "LD_PRELOAD" not in env and "PYTHONSTARTUP" not in env


def test_modalities_edge_validation_matrix() -> None:
    with pytest.raises(ValidationError):
        l2_normalize([float("nan"), 1.0])
    with pytest.raises(ValidationError):
        cosine_sim([float("inf"), 0.0], [1.0, 0.0])
    with pytest.raises(ValidationError):
        nearest_centroid_fit([], [])
    with pytest.raises(ValidationError):
        nearest_centroid_predict([[1.0]], {})
    with pytest.raises(ValidationError):
        extract_image_features([[[1.0], [2.0]], [[1.0]]])
    with pytest.raises(ValidationError):
        extract_image_features([[[1.0]]], hist_bins=0)
    with pytest.raises(ValidationError):
        extract_image_features([[[float("nan")]]])
    with pytest.raises(ValidationError):
        classify_images([], [], [[[[1.0]]]])
    with pytest.raises(ValidationError):
        extract_video_features([[[[1.0]]], [[[2.0]]]], fps=float("nan"))
    with pytest.raises(ValidationError):
        detect_video_events([[[[1.0]]], [[[2.0]]]], fps=1.0, z_threshold=float("nan"))
    with pytest.raises(ValidationError):
        extract_audio_features([0.1] * 16, 8000, n_bands=0)
    with pytest.raises(ValidationError):
        extract_audio_features([0.1] * 15 + [float("nan")], 8000)
    with pytest.raises(ValidationError):
        SimpleGraph(True, [])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SimpleGraph(3, [(0, 1)]).pagerank(damping=0.0)
    with pytest.raises(ValidationError):
        extract_point_cloud_features([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    with pytest.raises(ValidationError):
        detect_point_cloud_outliers([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], k=0)
    with pytest.raises(ValidationError):
        forecast_naive([1.0, 2.0], 0)
    with pytest.raises(ValidationError):
        forecast_lag_ridge([1.0] * 10, 2, lags=-1)
    with pytest.raises(ValidationError):
        fuse_multimodal_classify({"a": [[1.0]], "b": [[1.0]]}, [0], {"a": [[1.0]], "b": [[1.0]]}, weights={"a": -1.0, "b": 1.0})
    with pytest.raises(ValidationError):
        cross_modal_retrieval([[1.0, 0.0]], [[1.0, 0.0]], top_k=0)


def test_ranking_survival_calibration_world_model_closure(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        parse_kamishima_sushi_label_ranking(["A1", "L1", "L2", "L3"], [[1.0, 1.5, 1.5, 2.9]], allow_ties=True)
    # Direct sampling branch in PairwiseLogisticRanker (m=25 => 600 > 8*20)
    rng = np.random.default_rng(5)
    X = rng.normal(size=(25, 3))
    y = rng.normal(size=25)
    rk = PairwiseLogisticRanker(max_pairs_per_query=20, seed=5).fit(X, y, ["q0"] * 25)
    assert np.all(np.isfinite(rk.predict(X, ["q0"] * 25)))

    with pytest.raises(ValidationError):
        validate_longitudinal_feature_times([True], landmark_time=1.0)
    with pytest.raises(ValidationError):
        expected_calibration_error([float("nan"), 0.5], [0, 1])

    with WorldModelEngine(tmp_path / "wm") as wm:
        wm.create_entity("ent1", "Hypothesis", {"x": 1}, validity_state="REFUTED", evidence_refs=["ev1"], provenance={"source": "test"})
        wm.ledger.append(
            "wm-manual-contra",
            "WM_CONTRADICTION",
            {"entity_id": "ent1", "contradiction": {"note": "late"}},
            actor="test",
        )
        wm.replay_changes()
        assert wm.get_entity("ent1").validity_state == "REFUTED"
