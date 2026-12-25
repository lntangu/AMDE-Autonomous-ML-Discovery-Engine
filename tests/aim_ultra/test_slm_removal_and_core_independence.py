"""SLM-removal acceptance matrix & offline core-independence verification tests.

Verifies ADR: Remove dedicated SLM from AIM ULTRA product scope:
1. Zero active imports of deprecated SLM scripts across `src/` and active `scripts/`.
2. Empty default `BASE_MODEL_CANDIDATES` catalog (zero hardcoded dedicated SLMs).
3. Zero mandatory SLM/torch/peft/bitsandbytes dependencies in `pyproject.toml`.
4. Zero tracked model-weight blobs under `src/` or active `scripts/`.
5. Fresh subprocess imports of `amde.aim_ultra` and `amde.aim_ultra.cli` load ZERO
   `torch`, `transformers`, `safetensors`, `peft`, `bitsandbytes` (and `cli` avoids `sklearn`).
6. Full offline core operation with LLM disabled, agents disabled, GPU unavailable,
   network blocked, zero model weights, and zero SLM scripts.
7. Archived SLM research artifacts under `research/slm_deprecated/` remain intact and
   match `SHA256SUMS_DEPRECATED_SLM.txt`.
"""

from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import tomllib

import pytest

from amde.aim_ultra.amf import (
    BASE_MODEL_CANDIDATES,
    LicensePolicy,
    ModelCard,
    ModelLifecycleController,
    ModelPortfolio,
    ModelRegistry,
    recommend_base_models,
)
from amde.aim_ultra.cli import main as cli_main
from amde.aim_ultra.contracts import ModelProvenanceKind, VerificationPolicy
from amde.aim_ultra.discovery_loop import UnifiedDiscoveryEngine
from amde.aim_ultra.ledger_wal import WalEventLedger
from amde.aim_ultra.resource_v2 import ResourceControllerV2, profile_dev_workstation
from amde.aim_ultra.verification import IndependentVerificationAuthority

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPRECATED_DIR = REPO_ROOT / "research" / "slm_deprecated"
FORBIDDEN_ACTIVE_REFS = (
    "prepare_slm_v4_bundle",
    "slm_r9_helpers",
    "run_kaggle_qual001",
    "research.slm_deprecated",
)
FORBIDDEN_WEIGHT_EXTS = frozenset({".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_slm_removed_from_active_source_scripts_and_packaging() -> None:
    # 1. Default catalog contains zero hardcoded dedicated SLMs.
    assert BASE_MODEL_CANDIDATES == ()
    assert recommend_base_models(target_profile="kaggle_t4") == []
    assert recommend_base_models(target_profile="dev_p2000_smoke") == []

    # 2. Deprecated scripts are absent from active scripts/aim_ultra & tests/aim_ultra.
    for gone in (
        REPO_ROOT / "scripts" / "aim_ultra" / "prepare_slm_v4_bundle.py",
        REPO_ROOT / "scripts" / "aim_ultra" / "run_kaggle_qual001.py",
        REPO_ROOT / "scripts" / "aim_ultra" / "run_kaggle_qual001_v2.py",
        REPO_ROOT / "scripts" / "aim_ultra" / "run_kaggle_qual001_v3_int4.py",
        REPO_ROOT / "tests" / "aim_ultra" / "test_slm_v4_bundle.py",
        REPO_ROOT / "tests" / "aim_ultra" / "test_qual001_v3_woq.py",
    ):
        assert not gone.exists(), f"Deprecated SLM file still in active tree: {gone}"

    # 3. Zero active imports/references to deprecated SLM modules & zero weight blobs in src/ & scripts/.
    for root_name in ("src", "scripts"):
        root = REPO_ROOT / root_name
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            assert p.suffix.lower() not in FORBIDDEN_WEIGHT_EXTS, f"Weight/pickle blob under {root_name}: {p}"
            if p.suffix != ".py":
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text, filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in FORBIDDEN_ACTIVE_REFS:
                            assert bad not in alias.name, f"{p} imports deprecated {bad}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in FORBIDDEN_ACTIVE_REFS:
                        assert bad not in mod, f"{p} imports from deprecated {bad}"
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for bad_lit in ("Qwen/Qwen2.5-Coder", "HuggingFaceTB/SmolLM2", "prepare_slm_v4_bundle", "slm_r9_helpers", "run_kaggle_qual001"):
                        assert bad_lit not in node.value, f"{p} contains deprecated SLM literal {bad_lit!r}"

    # 4. pyproject.toml core dependencies contain zero SLM/GPU/LLM framework requirements.
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = [d.lower() for d in pyproject["project"]["dependencies"]]
    for forbidden_pkg in ("torch", "transformers", "peft", "bitsandbytes", "safetensors", "accelerate", "vllm"):
        assert all(not d.startswith(forbidden_pkg) for d in core_deps), f"Forbidden core dep: {forbidden_pkg}"


def test_core_and_cli_import_without_torch_or_eager_sklearn() -> None:
    env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"}
    code_core = (
        "import sys; "
        "import amde.aim_ultra; "
        "import amde.aim_ultra.amf; "
        "bad = [m for m in ('torch', 'transformers', 'safetensors', 'peft', 'bitsandbytes') if m in sys.modules]; "
        "assert not bad, f'Eager heavy ML modules loaded: {bad}'"
    )
    proc_core = subprocess.run([sys.executable, "-c", code_core], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False)
    assert proc_core.returncode == 0, proc_core.stderr or proc_core.stdout

    code_cli = (
        "import sys; "
        "import amde.aim_ultra.cli; "
        "bad = [m for m in ('torch', 'transformers', 'safetensors', 'peft', 'bitsandbytes', 'sklearn', 'scipy', 'numpy') if m in sys.modules]; "
        "assert not bad, f'Eager heavy modules loaded by cli: {bad}'"
    )
    proc_cli = subprocess.run([sys.executable, "-c", code_cli], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False)
    assert proc_cli.returncode == 0, proc_cli.stderr or proc_cli.stdout


def test_core_operates_offline_without_llm_agents_gpu_weights_or_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _deny_network(*args, **kwargs):
        raise AssertionError("Core AIM ULTRA path attempted outbound network connection!")

    monkeypatch.setattr(socket, "create_connection", _deny_network)
    monkeypatch.setattr(socket.socket, "connect", _deny_network)

    # 1. Provider-neutral AMF registry, lifecycle, and portfolio remain functional with zero weights.
    reg = ModelRegistry(license_policy=LicensePolicy())
    lc = ModelLifecycleController(reg)
    card = ModelCard(
        model_id="external-optional-adapter",
        family="generic_external",
        architecture="external_api",
        version="1.0.0",
        source_provider="optional_external",
        artifact_ref="external://disabled",
        license_id="apache-2.0",
        permitted_usage=("research", "evaluation"),
        provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        estimated_ram_mib=0.0,
    )
    reg.discover(card)
    lc.register_discovered(card.model_id)
    # Without a pinned weight_sha256, AMF eligibility rightfully fails closed.
    elig = reg.check_eligibility(card.model_id)
    assert elig.eligible is False and "missing_weight_sha256" in elig.reasons
    portfolio = ModelPortfolio(reg, lifecycle_controller=lc)
    assert portfolio.route(task_category="algorithm_reasoning").selected_model_id is None

    # 2. Core discovery loop + WAL + ResourceControllerV2 + IndependentVerificationAuthority run cleanly offline.
    policy = VerificationPolicy(property_test_trials=3, property_test_seed=11, require_formal_bounds=False)
    with WalEventLedger(tmp_path / "wal.sqlite") as wal:
        ctrl = ResourceControllerV2(profile_dev_workstation())
        ver = IndependentVerificationAuthority(policy=policy, resource_controller=ctrl)
        assert ver is not None
        assert wal.verify_chain_streaming()["valid"] is True

    with UnifiedDiscoveryEngine(tmp_path / "disc", verification_policy=policy) as engine:
        cyc = engine.run_cycle(
            round_id="offline_core_r1",
            seed=42,
            max_evals=3,
            use_world_model=True,
            update_world_model=True,
            use_portfolio_tracks=True,
        )
        assert cyc["candidates_verified_pass"] >= 1
        assert cyc["best_verified_score"] is not None

    # 3. CLI status & amf execute cleanly offline with zero model weights.
    assert cli_main(["status", "--work-dir", str(tmp_path / "disc"), "--json"]) == 0
    _ = capsys.readouterr()
    assert cli_main(["amf", "--json"]) == 0
    _ = capsys.readouterr()


def test_deprecated_slm_research_archive_intact_and_hash_verified() -> None:
    sums_path = DEPRECATED_DIR / "SHA256SUMS_DEPRECATED_SLM.txt"
    readme_path = DEPRECATED_DIR / "README.md"
    assert readme_path.is_file()
    assert "DEPRECATED_BY_PRODUCT_DECISION" in readme_path.read_text(encoding="utf-8")
    assert sums_path.is_file()

    entries = [line.strip() for line in sums_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(entries) >= 7
    for entry in entries:
        exp_sha, rel = entry.split("  ", 1)
        fp = DEPRECATED_DIR / Path(*rel.split("/"))
        assert fp.is_file() and not fp.is_symlink(), f"Missing or symlinked archived SLM file: {rel}"
        assert _sha256_file(fp) == exp_sha, f"SHA-256 mismatch in archived SLM file: {rel}"
