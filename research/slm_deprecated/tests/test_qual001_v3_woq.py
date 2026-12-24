"""Unit & adversarial tests for QUAL-001 V3 bias-preserved, dtype-safe WOQ modules and routing gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

from amde.aim_ultra.amf.benchmark import build_expanded_amde_benchmark_suite
from amde.aim_ultra.contracts import TamperDetectedError, sha256_file, strict_canonical_json

_REPO_ROOT = Path(__file__).resolve().parents[2]
_V3_SCRIPT = _REPO_ROOT / "scripts" / "aim_ultra" / "run_kaggle_qual001_v3_int4.py"


def _load_v3():
    spec = importlib.util.spec_from_file_location("run_kaggle_qual001_v3_int4", _V3_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_woq_classes():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    F = torch.nn.functional
    v3 = _load_v3()
    ns: dict[str, Any] = {}
    exec(v3.WOQ_CLASSES_SOURCE, ns)  # noqa: S102 — local module constant tested verbatim
    return torch, nn, ns["build_woq_classes"](torch, nn, F)


def test_woq_bias_preservation_fp16_and_fp32_parity_and_padding() -> None:
    torch, nn, (Int8WOQLinear, PackedInt4WOQLinear) = _load_woq_classes()
    torch.manual_seed(7)

    # Non-multiple of 64/128 input features + non-zero bias exercises padding & bias preservation.
    for bias_flag in (True, False):
        lin = nn.Linear(70, 32, bias=bias_flag, dtype=torch.float16)
        if bias_flag:
            with torch.no_grad():
                lin.bias.fill_(1.25)

        q8 = Int8WOQLinear(lin)
        q4_64 = PackedInt4WOQLinear(lin, group_size=64)
        q4_128 = PackedInt4WOQLinear(lin, group_size=128)

        # Verify invalid group sizes fail closed (both V3 and V2 check parity).
        for bad_g in (0, -2, 3, 65, True, 64.0):
            with pytest.raises(ValueError):
                PackedInt4WOQLinear(lin, group_size=bad_g)

        for x_dtype in (torch.float16, torch.float32):
            x = torch.randn((4, 70), dtype=x_dtype)
            y_ref = torch.nn.functional.linear(
                x,
                lin.weight.to(x_dtype),
                None if lin.bias is None else lin.bias.to(x_dtype),
            )
            for mod, tol in ((q8, 0.08), (q4_64, 0.35), (q4_128, 0.45)):
                y_q = mod(x)
                assert y_q.dtype == x_dtype
                assert y_q.shape == y_ref.shape
                assert torch.isfinite(y_q).all()
                max_err = float((y_q - y_ref).abs().max().item())
                assert max_err < tol, f"{type(mod).__name__} dtype={x_dtype} bias={bias_flag} err={max_err}"

        # Confirm packed INT4 stores strictly fewer bytes than FP16 & INT8 weights (excluding tiny overhead).
        assert q4_64.q_packed.numel() == 32 * 64  # padded 70 -> 128, packed 2/byte -> 64
        assert q4_128.q_packed.numel() == 32 * 64

        if bias_flag:
            assert q8.bias is not None and torch.allclose(q8.bias.float(), torch.full((32,), 1.25))
            assert q4_64.bias is not None and torch.allclose(q4_64.bias.float(), torch.full((32,), 1.25))
            # Dropping bias would shift output by ~1.25 everywhere!
            y_zero_x = q4_64(torch.zeros((1, 70), dtype=torch.float32))
            assert torch.allclose(y_zero_x, torch.full((1, 32), 1.25), atol=1e-2)
        else:
            assert q8.bias is None and q4_64.bias is None and q4_128.bias is None

    # FP32 bias dtype MUST be preserved (not downcast to FP16) when quantizing an FP32 Linear (MINOR-5).
    lin32 = nn.Linear(64, 16, bias=True, dtype=torch.float32)
    q8_32 = Int8WOQLinear(lin32)
    q4_32 = PackedInt4WOQLinear(lin32, group_size=64)
    assert q8_32.bias is not None and q8_32.bias.dtype == torch.float32
    assert q4_32.bias is not None and q4_32.bias.dtype == torch.float32


def test_v2_packed_int4_group_size_rejects_bool_and_float() -> None:
    src = (_REPO_ROOT / "scripts" / "aim_ultra" / "run_kaggle_qual001_v2.py").read_text(encoding="utf-8")
    assert "isinstance(group_size, bool) or not isinstance(group_size, int)" in src


def test_v3_generated_script_compiles_cleanly() -> None:
    import ast
    import re

    v3 = _load_v3()
    code = v3.generate_qual001_v3_kernel_script(
        dataset_files_sha256={"validation.jsonl": "a" * 64},
        eval_suite_expanded_sha256="b" * 64,
        seed=42,
    )
    tree = ast.parse(code, filename="verify_qual001_v3_int4_t4.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "pickle" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "pickle"
    assert not re.search(r"\b(?:pickle|joblib)\.(?:load|loads)\s*\(", code)
    assert not re.search(r"import_module\s*\(\s*['\"]pickle['\"]", code)
    assert not re.search(r"\btorch\.load\s*\(", code)
    assert not re.search(r"\bshell\s*=\s*True\b", code)
    compile(code, "verify_qual001_v3_int4_t4.py", "exec")


def test_v3_routing_admission_excludes_degraded_int4_and_rescore_rejects_tamper(tmp_path: Path) -> None:
    v3 = _load_v3()
    suite = build_expanded_amde_benchmark_suite()
    raw_ok = [{"task_id": t.task_id, "category": t.category, "text": "{}", "tokens_in": 5, "tokens_out": 2, "latency_ms": 100.0} for t in suite.tasks]

    # Good ref/int8/int4_g64 + degraded int4_g128 must be excluded from admitted routing chain!
    rescored_mock = {
        "0.5b_merged_fp16_ref": {"overall_accuracy": 0.35, "invalid_output_rate": 0.10, "validation_loss": {"mean_nll": 0.68}},
        "0.5b_int8_woq_v3": {"overall_accuracy": 0.35, "invalid_output_rate": 0.10, "validation_loss": {"mean_nll": 0.72}},
        "0.5b_int4_packed_g64_woq_v3": {"overall_accuracy": 0.32, "invalid_output_rate": 0.14, "validation_loss": {"mean_nll": 0.80}},
        "0.5b_int4_packed_g128_woq_v3": {"overall_accuracy": 0.00, "invalid_output_rate": 1.00, "validation_loss": {"mean_nll": 16.9}},
    }
    admitted, rejected = v3.evaluate_routing_admission(rescored_mock)
    assert admitted == ["0.5b_merged_fp16_ref", "0.5b_int8_woq_v3", "0.5b_int4_packed_g64_woq_v3"]
    assert "0.5b_int4_packed_g128_woq_v3" in rejected
    assert any("val_nll_exceeded" in r for r in rejected["0.5b_int4_packed_g128_woq_v3"])

    # Non-finite NaN / +Inf / -Inf metrics MUST be rejected from routing admission (MINOR-2/4).
    from amde.aim_ultra.contracts import ContractValidationError

    nan_mock = dict(rescored_mock)
    nan_mock["0.5b_int4_packed_g64_woq_v3"] = {
        "overall_accuracy": float("nan"),
        "invalid_output_rate": float("inf"),
        "validation_loss": {"mean_nll": float("-inf")},
    }
    adm_nan, rej_nan = v3.evaluate_routing_admission(nan_mock)
    assert "0.5b_int4_packed_g64_woq_v3" not in adm_nan
    assert "non_finite_acc" in rej_nan["0.5b_int4_packed_g64_woq_v3"]
    assert "non_finite_inv" in rej_nan["0.5b_int4_packed_g64_woq_v3"]
    assert "non_finite_val_nll" in rej_nan["0.5b_int4_packed_g64_woq_v3"]

    ref_bad = dict(rescored_mock)
    ref_bad["0.5b_merged_fp16_ref"] = {
        "overall_accuracy": float("nan"),
        "invalid_output_rate": 0.10,
        "validation_loss": {"mean_nll": 0.68},
    }
    with pytest.raises(ContractValidationError, match="non-finite"):
        v3.evaluate_routing_admission(ref_bad)

    # Verify rescore_and_verify_v3 rejects unhashed extra files and path traversal.
    exp = tmp_path / "exported_model"
    exp.mkdir()
    eval_obj = {
        "hardware_probe": {"gpus": []},
        "bias_audit": {"biased_projections": 72, "nonzero_bias_projections": 72, "merged_lora_projections": 96},
        "baseline_comparison": {
            "0.5b_merged_fp16_ref": {
                "validation_loss": {"mean_nll": 0.68, "perplexity": 1.97, "tokens": 100},
                "heldout_loss": {"mean_nll": 0.37, "perplexity": 1.45, "tokens": 100},
                "latency_mean_ms": 300.0,
                "latency_median_ms": 300.0,
                "latency_p95_ms": 320.0,
                "peak_vram_mib": 1390.0,
                "model_memory_bytes": 988000000,
                "fp16_bytes_before": 988000000,
                "compressed_bytes": 988000000,
                "compression_ratio": 1.0,
                "raw_outputs": raw_ok,
            },
            "0.5b_int4_packed_g64_woq_v3": {
                "validation_loss": {"mean_nll": 16.9, "perplexity": 2.0e7, "tokens": 100},
                "heldout_loss": {"mean_nll": 16.8, "perplexity": 1.9e7, "tokens": 100},
                "latency_mean_ms": 900.0,
                "latency_median_ms": 900.0,
                "latency_p95_ms": 950.0,
                "peak_vram_mib": 1100.0,
                "model_memory_bytes": 462000000,
                "fp16_bytes_before": 988000000,
                "compressed_bytes": 462000000,
                "compression_ratio": 2.13,
                "bias_projections_preserved": 72,
                "fp32_activation_parity_ok": True,
                "raw_outputs": raw_ok,
            },
        },
        "str001_live_advisors": {},
    }
    (exp / "evaluation_results.json").write_text(strict_canonical_json(eval_obj) + "\n", encoding="utf-8")
    (exp / "provenance.json").write_text(strict_canonical_json({"qualification_gate": "QUAL-001-V3"}) + "\n", encoding="utf-8")
    manifest = {
        "allow_bf16": False,
        "reused_v2_adapter_sha256": v3.EXPECTED_V2_ADAPTER_SHA256,
        "files_sha256": {
            "evaluation_results.json": sha256_file(exp / "evaluation_results.json"),
            "provenance.json": sha256_file(exp / "provenance.json"),
        },
    }
    (exp / "output_manifest_sha256.json").write_text(json.dumps(manifest), encoding="utf-8")

    rep = v3.rescore_and_verify_v3(tmp_path)
    assert rep["amf003_portfolio_routing"]["quality_gate_admitted_chain"] == ["0.5b_merged_fp16_ref"]
    assert "0.5b_int4_packed_g64_woq_v3" in rep["amf003_portfolio_routing"]["rejected_from_routing"]

    # Bad allow_bf16 or adapter SHA in manifest MUST fail closed (MINOR-4).
    bad_bf16 = dict(manifest, allow_bf16=True)
    (exp / "output_manifest_sha256.json").write_text(json.dumps(bad_bf16), encoding="utf-8")
    with pytest.raises(TamperDetectedError, match="allow_bf16"):
        v3.rescore_and_verify_v3(tmp_path)
    bad_ad = dict(manifest, reused_v2_adapter_sha256="0" * 64)
    (exp / "output_manifest_sha256.json").write_text(json.dumps(bad_ad), encoding="utf-8")
    with pytest.raises(TamperDetectedError, match="reused_v2_adapter_sha256"):
        v3.rescore_and_verify_v3(tmp_path)
    (exp / "output_manifest_sha256.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Extra unhashed file MUST fail closed.
    (exp / "rogue.bin").write_bytes(b"evil")
    with pytest.raises(TamperDetectedError, match="unhashed"):
        v3.rescore_and_verify_v3(tmp_path)
    (exp / "rogue.bin").unlink()

    # Path traversal in manifest MUST fail closed.
    manifest["files_sha256"]["../escape.json"] = "0" * 64
    (exp / "output_manifest_sha256.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(TamperDetectedError):
        v3.rescore_and_verify_v3(tmp_path)
