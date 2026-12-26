"""Phase AF tests: UniversalTaskSpec, ExecutionLifecycleRecord, CapabilityRegistry."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from amde_v75.core import ValidationError
from amde_v8.capability_registry import (
    CapabilityManifest,
    build_default_capability_registry,
)
from amde_v8.nd_data import NDTensorContract
from amde_v8.task_contract import (
    BudgetSpec,
    ConstraintSpec,
    EXECUTION_STAGE_ORDER,
    ExecutionLifecycleRecord,
    ExecutionStage,
    ObjectiveSpec,
    TaskFamily,
    UniversalTaskSpec,
)


def test_task_contract_validation_and_sha_determinism() -> None:
    spec = UniversalTaskSpec(
        task_id="t-cls-1",
        task_family=TaskFamily.CLASSIFICATION,
        modality="tabular",
        objective=ObjectiveSpec("roc_auc", "maximize", calibration_required=True),
        target_name="label",
        nd_contracts=(NDTensorContract("tabular", (100, 5), ("N", "F"), metadata={"feature_names": ["a", "b", "c", "d", "e"]}),),
    )
    res = spec.validate()
    assert res["valid"] is True
    assert res["nd_contracts_validated"] == 1
    assert spec.spec_sha256() == res["spec_sha256"]

    with pytest.raises(ValidationError, match="target_name"):
        UniversalTaskSpec(
            task_id="t-bad",
            task_family=TaskFamily.FORECASTING,
            modality="time_series",
            objective=ObjectiveSpec("mase", "minimize"),
        ).validate()

    with pytest.raises(ValidationError, match="at least 2 modalities"):
        UniversalTaskSpec(
            task_id="t-mm-bad",
            task_family=TaskFamily.MULTIMODAL,
            modality="multimodal",
            objective=ObjectiveSpec("f1", "maximize"),
        ).validate()


def test_execution_lifecycle_strict_ordering() -> None:
    rec = ExecutionLifecycleRecord("t-1", "a" * 64)
    for st in EXECUTION_STAGE_ORDER:
        rec.record(st, "PASS")
    assert rec.is_complete() is True
    with pytest.raises(ValidationError, match="already completed"):
        rec.record(ExecutionStage.EXECUTION, "PASS")

    rec2 = ExecutionLifecycleRecord("t-2", "b" * 64)
    with pytest.raises(ValidationError, match="Out-of-order"):
        rec2.record(ExecutionStage.EXECUTION, "PASS")


def test_capability_registry_profile_budget_and_zero_heavy_ml() -> None:
    reg = build_default_capability_registry()
    spec_classic = UniversalTaskSpec(
        task_id="c1",
        task_family=TaskFamily.CLASSIFICATION,
        modality="tabular",
        objective=ObjectiveSpec("accuracy", "maximize"),
        target_name="y",
        constraints=ConstraintSpec(max_memory_mb=128.0, allowed_profiles=("classic",)),
        budget=BudgetSpec(time_budget_s=10.0),
    )
    matched = reg.match_task(spec_classic)
    ids = {m["manifest"]["capability_id"] for m in matched["compatible"]}
    assert "amde.v75.classic_automl" in ids
    assert "amde.v8.unified_bridge" not in ids
    assert "amde.core.tabular_automl" not in ids  # exceeds 128 MB

    reg.register(
        CapabilityManifest(
            capability_id="plugin.custom_gpu_model",
            version="0.1.0",
            subsystem="plugin",
            entrypoint_module="amde_v8.task_contract",
            supported_tasks=("image_2d",),
            supported_modalities=("image_2d",),
            required_profile="full",
            requires_gpu=True,
            qualification_status="EXPERIMENTAL",
        )
    )
    no_gpu_ids = {m["manifest"]["capability_id"] for m in reg.query(task_family="image_2d", allow_gpu=False)}
    gpu_ids = {m["manifest"]["capability_id"] for m in reg.query(task_family="image_2d", allow_gpu=True)}
    assert "plugin.custom_gpu_model" not in no_gpu_ids
    assert "amde.v8.modality.image_2d" in no_gpu_ids
    assert "plugin.custom_gpu_model" in gpu_ids

    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        f"import sys; sys.path.insert(0, {repo_src!r}); "
        "from amde_v8.capability_registry import build_default_capability_registry; "
        "inv = build_default_capability_registry().export_inventory(); "
        "assert len(inv) >= 9; "
        "assert not any(m in sys.modules for m in ('numpy','pandas','sklearn','scipy','torch','psutil')); "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"
