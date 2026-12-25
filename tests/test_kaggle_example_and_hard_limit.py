"""Tests for hard-memory fail-closed guard and reproducible offline Kaggle example."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from amde_v75.resources import (
    HardMemoryEnforcementUnavailableError,
    ResourceControllerV2,
    ResourceProfile,
)


def test_hard_memory_limit_fails_closed_when_unavailable() -> None:
    rc = ResourceControllerV2(ResourceProfile(require_hard_limit=True))
    rep = ResourceControllerV2(ResourceProfile(require_hard_limit=False)).verify_enforcement()
    if not rep.memory_limit_enforced:
        with pytest.raises(HardMemoryEnforcementUnavailableError):
            rc.verify_enforcement()


def test_offline_kaggle_tabular_example_runs_and_validates() -> None:
    script = Path(__file__).resolve().parents[1] / "examples" / "kaggle_tabular_example.py"
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True, timeout=60)
    data = json.loads(proc.stdout)
    assert data["submission_validation"]["valid"] is True
    assert data["submission_validation"]["error_count"] == 0
    assert data["submission_validation"]["rows"] == 114
    assert data["metrics"]["roc_auc"] > 0.90
