"""Pytest configuration for `tests/aim_ultra/` (registers `requires_torch` cleanly without touching pyproject.toml)."""

from __future__ import annotations

import pytest

_OPTIONAL_TORCH_TESTS: frozenset[str] = frozenset(
    {
        "test_mm002_mm003_lora_distill_resume_tamper_and_e2e_lifecycle",
        "test_kag001_preflight_bundle_mock_collect_and_local_smoke",
        "test_regression_quantize_then_prune_blocked_across_checkpoint_reload",
        "test_regression_cuda_fp16_training_and_generated_kaggle_script_smoke",
        "test_e2e_r3_corpus_amf_scheduler_kaggle_and_cli_vertical",
    }
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_torch: optional PyTorch/safetensors AMF contract test (run in amf-optional-torch-cpu CI job).",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.name in _OPTIONAL_TORCH_TESTS:
            item.add_marker(pytest.mark.requires_torch)
