"""Tests for Phase W — Domain Pack architecture, validation, lifecycle, and lazy loading."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
from tests._symlink_support import require_symlink

from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v75.extensions import DomainPack
from amde_v8.domain_packs import DomainPackRegistry, LoadedDomainPack, validate_manifest


def test_builtin_domain_packs_valid_and_protocol_compliant() -> None:
    reg = DomainPackRegistry()
    val = reg.validate_all()
    assert val["all_valid"] is True and val["count"] == 6
    for name in ("tabular_ml", "numerical_optimization", "scientific_experimentation", "survival_analysis", "ranking_recommendation", "time_series_forecasting"):
        pack = reg.get(name)
        assert isinstance(pack, DomainPack)
        assert pack.lifecycle_state == "VALIDATED"
        assert pack.can_transition_to("VERIFIED", evidence_verified=False) is False
        assert pack.can_transition_to("VERIFIED", evidence_verified=True) is True
        assert pack.can_transition_to("QUALIFIED", evidence_verified=True) is False  # cannot skip VERIFIED!


def test_domain_pack_rejects_disallowed_op_untrusted_entrypoint_and_symlink(tmp_path: Path) -> None:
    bad = {
        "domain_id": "bad",
        "schema_version": "amde-domain-pack/1.0.0",
        "version": "1.0.0",
        "lifecycle_state": "DRAFT",
        "title": "Bad",
        "description": "Bad",
        "adapter_entrypoint": "os:system",
        "operators": ["l2_norm"],
        "metrics": ["m"],
        "constraints": {},
        "agkti_rules": [],
        "resource_profile": {"max_threads": 1},
        "provenance": {"source": "test"},
    }
    res = validate_manifest(bad)
    assert res["valid"] is False
    assert any("l2_norm" in e for e in res["errors"])
    assert any("untrusted_adapter_entrypoint" in e for e in res["errors"])

    real = tmp_path / "real.json"
    real.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValidationError):
        LoadedDomainPack(real)


def test_domain_pack_rejects_symlink(tmp_path: Path) -> None:
    require_symlink("LoadedDomainPack symlink rejection")
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(SecurityBoundaryError):
        LoadedDomainPack(link)


def test_domain_packs_do_not_eagerly_import_heavy_ml() -> None:
    res = subprocess.run(
        [sys.executable, "-c", "import sys; from amde_v8.domain_packs import DomainPackRegistry; DomainPackRegistry().list_packs(); print(any(m in sys.modules for m in ('numpy','sklearn','torch')))"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    assert res.stdout.strip() == "False"
