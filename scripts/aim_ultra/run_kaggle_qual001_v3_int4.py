#!/usr/bin/env python3
"""QUAL-001 V3: Bias-Preserved, Dtype-Safe Packed INT4 WOQ GPU Verification.

Purpose:
- Re-verifies the exact V2 winning adapter (`0.5b_lora_sft_ce_fp16`, SHA-256 `6a44cfce...`) on
  a single private zero-internet Kaggle `Tesla T4 (sm_75, allow_bf16=False)`.
- Closes the V2 INT4 bias-drop bug (`bias=False` dropped Qwen2.5 `q/k/v` biases) and verifier
  note `m3` (`self.bias.to(x.dtype)` for FP16/FP32 activation parity).
- Compares 4 variants from the exact same merged FP16 reference weights:
    1. `0.5b_merged_fp16_ref` (reproduction parity check against V2)
    2. `0.5b_int8_woq_v3` (per-channel symmetric INT8)
    3. `0.5b_int4_packed_g64_woq_v3` (packed 2x4-bit group-64 symmetric INT4)
    4. `0.5b_int4_packed_g128_woq_v3` (packed 2x4-bit group-128 symmetric INT4)
- Closes verifier note `m4` by admitting ONLY quality-gate-passing variants into the canonical
  `ModelPortfolio.route()` chain (`rejected_from_routing` records exact gate failures).
- Preserves V1 & V2 scripts/evidence untouched; zero pickle; strict SHA-256 containment.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from amde.aim_ultra.amf.benchmark import ModelOutput, build_expanded_amde_benchmark_suite
from amde.aim_ultra.amf.portfolio import ModelHealthStatus, ModelPortfolio, RoutingConstraints
from amde.aim_ultra.amf.registry import ModelCard, ModelRegistry
from amde.aim_ultra.contracts import (
    ContractValidationError,
    ModelProvenanceKind,
    SCHEMA_VERSION,
    TamperDetectedError,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
    validate_safe_relpath,
)
from amde.aim_ultra.providers.kaggle import KaggleProviderAdapter

PRIMARY_MODEL_SOURCE = "qwen-lm/qwen2.5-coder/transformers/0.5b-instruct/1"
PRIMARY_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
CORPUS_V2_DATASET_SLUG = "lntangu/amde-aim-ultra-corpus-v2"
V2_KERNEL_SOURCE = "lntangu/amde-aim-ultra-qual001-v2-dual-t4"
EXPECTED_V2_ADAPTER_SHA256 = "6a44cfce20413e91c2d612b12dbb10325da7cb94d08139636a9ef9625eeb0a6a"
EXPECTED_V2_ADAPTER_CFG_SHA256 = "b3e88e6f09a48ae0114d2d8e7d7117d951552bb00e6405c0dc6ba27fdee85343"
EXPECTED_EVAL_SUITE_SHA256 = "e2ceea45"  # verified full digest read from corpus v2 manifest at prepare time

# Single canonical WOQ source shared verbatim between unit tests and the Kaggle GPU script.
WOQ_CLASSES_SOURCE = '''
def build_woq_classes(torch, nn, F):
    """Return dtype-safe, bias-preserving pure-PyTorch INT8 and packed INT4 WOQ modules."""

    class Int8WOQLinear(nn.Module):
        """Per-channel symmetric INT8 weight-only quantization with dtype-safe bias."""

        def __init__(self, lin: nn.Linear):
            super().__init__()
            w = lin.weight.detach().float()
            sc = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.round(w / sc).clamp(-127, 127).to(torch.int8)
            self.register_buffer("q_weight", q.contiguous())
            self.register_buffer("scale", sc.to(torch.float16).contiguous())
            if lin.bias is not None:
                bias_dtype = lin.bias.dtype if lin.bias.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
                self.register_buffer("bias", lin.bias.detach().to(bias_dtype).clone().contiguous())
            else:
                self.register_buffer("bias", None)

        def dequantize(self, dtype):
            return self.q_weight.to(dtype) * self.scale.to(dtype)

        def forward(self, x):
            bias = None if self.bias is None else self.bias.to(x.dtype)
            return F.linear(x, self.dequantize(x.dtype), bias)

    class PackedInt4WOQLinear(nn.Module):
        """Group-wise symmetric packed INT4 (2x 4-bit weights per uint8) with dtype-safe bias."""

        def __init__(self, lin: nn.Linear, group_size: int = 64):
            super().__init__()
            if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2 or group_size % 2 != 0:
                raise ValueError(f"group_size must be a positive even int, got {group_size!r}")
            w = lin.weight.detach().float()
            out_f, in_f = w.shape
            self.out_f = int(out_f)
            self.in_f = int(in_f)
            self.group_size = int(group_size)
            pad = (group_size - (in_f % group_size)) % group_size
            if pad:
                w = F.pad(w, (0, pad))
            wg = w.reshape(out_f, -1, group_size)
            sc = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 7.0
            q = torch.round(wg / sc).clamp(-8, 7).to(torch.int8)
            qu = (q + 8).to(torch.uint8).reshape(out_f, -1)
            packed = (qu[:, 0::2] << 4) | (qu[:, 1::2] & 0x0F)
            self.register_buffer("q_packed", packed.contiguous())
            self.register_buffer("scale", sc.squeeze(2).to(torch.float16).contiguous())
            if lin.bias is not None:
                bias_dtype = lin.bias.dtype if lin.bias.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
                self.register_buffer("bias", lin.bias.detach().to(bias_dtype).clone().contiguous())
            else:
                self.register_buffer("bias", None)

        def dequantize(self, dtype):
            hi = ((self.q_packed >> 4) & 0x0F).to(torch.int8) - 8
            lo = (self.q_packed & 0x0F).to(torch.int8) - 8
            q_full = torch.empty((self.out_f, self.q_packed.shape[1] * 2), dtype=torch.int8, device=self.q_packed.device)
            q_full[:, 0::2] = hi
            q_full[:, 1::2] = lo
            qg = q_full.reshape(self.out_f, -1, self.group_size)
            return (qg.to(dtype) * self.scale.unsqueeze(2).to(dtype)).reshape(self.out_f, -1)[:, : self.in_f]

        def forward(self, x):
            bias = None if self.bias is None else self.bias.to(x.dtype)
            return F.linear(x, self.dequantize(x.dtype), bias)

    return Int8WOQLinear, PackedInt4WOQLinear
'''


def evaluate_routing_admission(
    rescored: Mapping[str, Mapping[str, Any]],
    *,
    ref_label: str = "0.5b_merged_fp16_ref",
    max_acc_drop: float = 0.05,
    max_val_nll_increase: float = 0.25,
    max_inv_increase: float = 0.10,
) -> tuple[list[str], dict[str, list[str]]]:
    """Return (admitted_chain, rejected_reasons) enforcing quality gates before ModelPortfolio routing."""
    if ref_label not in rescored:
        raise ContractValidationError(f"Missing reference variant {ref_label!r} in rescored metrics")
    ref = rescored[ref_label]
    ref_acc = float(ref["overall_accuracy"])
    ref_inv = float(ref["invalid_output_rate"])
    ref_nll_raw = (ref.get("validation_loss") or {}).get("mean_nll")
    if ref_nll_raw is None:
        raise ContractValidationError(f"Reference variant {ref_label!r} missing validation_loss.mean_nll")
    ref_nll = float(ref_nll_raw)
    if not (math.isfinite(ref_acc) and math.isfinite(ref_inv) and math.isfinite(ref_nll)):
        raise ContractValidationError(f"Reference variant {ref_label!r} has non-finite routing metrics")

    preferred_order = (
        ref_label,
        "0.5b_int8_woq_v3",
        "0.5b_int4_packed_g64_woq_v3",
        "0.5b_int4_packed_g128_woq_v3",
    )
    admitted: list[str] = []
    rejected: dict[str, list[str]] = {}
    for label in preferred_order:
        if label not in rescored:
            continue
        if label == ref_label:
            admitted.append(label)
            continue
        stats = rescored[label]
        reasons: list[str] = []
        acc = float(stats["overall_accuracy"])
        inv = float(stats["invalid_output_rate"])
        nll_raw = (stats.get("validation_loss") or {}).get("mean_nll")
        if nll_raw is None:
            reasons.append("missing_val_nll")
        else:
            nll = float(nll_raw)
            if not math.isfinite(nll):
                reasons.append("non_finite_val_nll")
            elif nll > ref_nll + max_val_nll_increase:
                reasons.append(f"val_nll_exceeded:{nll:.4f}>{ref_nll + max_val_nll_increase:.4f}")
        if not math.isfinite(acc):
            reasons.append("non_finite_acc")
        elif acc < ref_acc - max_acc_drop:
            reasons.append(f"acc_drop:{acc:.4f}<{ref_acc - max_acc_drop:.4f}")
        if not math.isfinite(inv):
            reasons.append("non_finite_inv")
        elif inv > ref_inv + max_inv_increase:
            reasons.append(f"inv_increase:{inv:.4f}>{ref_inv + max_inv_increase:.4f}")
        if reasons:
            rejected[label] = reasons
        else:
            admitted.append(label)
    return admitted, rejected


def generate_qual001_v3_kernel_script(
    *,
    dataset_files_sha256: Mapping[str, str],
    eval_suite_expanded_sha256: str,
    seed: int = 42,
) -> str:
    """Emit self-contained single-T4 Kaggle script verifying bias-fixed packed INT4 g64/g128."""
    cfg = strict_canonical_json(
        {
            "primary_model_source": PRIMARY_MODEL_SOURCE,
            "primary_model_id": PRIMARY_MODEL_ID,
            "expected_adapter_sha256": EXPECTED_V2_ADAPTER_SHA256,
            "expected_adapter_cfg_sha256": EXPECTED_V2_ADAPTER_CFG_SHA256,
            "dataset_files_sha256": dict(dataset_files_sha256),
            "eval_suite_expanded_sha256": eval_suite_expanded_sha256,
            "seed": seed,
            "max_new_tokens": 384,
            "allow_bf16": False,
        }
    )

    return f'''#!/usr/bin/env python3
"""QUAL-001 V3 Live Kaggle Tesla T4 (sm_75) Bias-Preserved Packed INT4 WOQ Verification."""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import tempfile
import time

CFG = json.loads({cfg!r})
OUT_DIR = Path("/kaggle/working/exported_model")

SYSTEM_EVAL_PROMPT = (
    "You are an AMDE AIM ULTRA engineering assistant. "
    "Return ONLY one valid compact JSON object matching the user request. "
    "Do NOT wrap in markdown code fences and do NOT add any extra text."
)

LOG_LINES: list[str] = []

{WOQ_CLASSES_SOURCE}


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{{ts}}] {{msg}}"
    print(line, flush=True)
    LOG_LINES.append(line)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


def atomic_write_bytes(target: Path, data: bytes) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_v3_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return sha256_file(target)


def atomic_write_json(target: Path, obj) -> str:
    return atomic_write_bytes(target, (canonical_json(obj) + "\\n").encode("utf-8"))


def find_input_dir(marker_file: str, required_substrings: tuple[str, ...]) -> Path:
    root = Path("/kaggle/input")
    matches = [
        p.parent
        for p in sorted(root.rglob(marker_file))
        if all(sub.lower() in str(p.parent).lower() for sub in required_substrings)
    ]
    if not matches:
        raise FileNotFoundError(f"Missing {{marker_file}} matching {{required_substrings}} under {{root}}")
    return matches[0]


def probe_hardware() -> dict:
    gpus = []
    if shutil.which("nvidia-smi"):
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,memory.used,utilization.gpu,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 7:
                    idx = int(parts[0])
                    cap = parts[2]
                    major = int(cap.split(".", 1)[0]) if cap and cap.split(".", 1)[0].isdigit() else 0
                    gpus.append({{
                        "device_key": f"gpu_{{idx}}",
                        "index": idx,
                        "name": parts[1],
                        "compute_cap": cap,
                        "memory_total_mib": float(parts[3]),
                        "memory_used_mib": float(parts[4]),
                        "utilization_pct": float(parts[5]),
                        "driver_version": parts[6],
                        "allow_bf16": False if (major < 8 or cap.startswith(("7.5", "6.1"))) else True,
                    }})
    libs = {{}}
    for mod in ("torch", "transformers", "safetensors", "numpy"):
        present = bool(importlib.util.find_spec(mod))
        ver = None
        if present:
            try:
                ver = getattr(__import__(mod), "__version__", "unknown")
            except Exception as exc:
                ver = f"import_error:{{type(exc).__name__}}"
        libs[mod] = {{"installed": present, "version": ver}}
    return {{
        "host_os": platform.platform(),
        "python": platform.python_version(),
        "gpus": gpus,
        "vram_pooling_allowed": False,
        "libraries": libs,
    }}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def format_chat(tokenizer, user_prompt: str, assistant_text: str | None = None) -> str:
    msgs = [
        {{"role": "system", "content": SYSTEM_EVAL_PROMPT}},
        {{"role": "user", "content": user_prompt}},
    ]
    if assistant_text is not None:
        msgs.append({{"role": "assistant", "content": assistant_text}})
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def percentile_sorted(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = (pct / 100.0) * float(len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return float(s[lo]) if lo == hi else float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


def model_param_bytes(model) -> int:
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return int(total)


def compute_nll(model, tokenizer, rows: list[dict], device: str) -> dict:
    import torch
    import torch.nn.functional as F

    model.eval()
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for row in rows:
            prefix = format_chat(tokenizer, row["prompt"], None)
            full = format_chat(tokenizer, row["prompt"], row["completion"])
            p_ids = tokenizer(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if f_ids.shape[1] <= p_ids.shape[1] + 1:
                continue
            f_ids = f_ids[:, :1024].to(device)
            labels = f_ids.clone()
            labels[:, : min(p_ids.shape[1], f_ids.shape[1])] = -100
            out = model(input_ids=f_ids)
            shift_logits = out.logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            n_tok = int((shift_labels != -100).sum().item())
            if n_tok <= 0:
                continue
            total_nll += float(F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1), ignore_index=-100, reduction="sum").item())
            total_toks += n_tok
    mean_nll = (total_nll / total_toks) if total_toks else None
    ppl = math.exp(min(mean_nll, 20.0)) if mean_nll is not None else None
    return {{"mean_nll": None if mean_nll is None else round(mean_nll, 6), "perplexity": None if ppl is None else round(ppl, 4), "tokens": total_toks}}


def evaluate_variant(label: str, model, tokenizer, tasks: list[dict], val_rows: list[dict], ho_rows: list[dict], device: str) -> dict:
    import torch

    model.eval()
    dev_idx = int(device.split(":")[1]) if ":" in device else 0
    torch.cuda.synchronize(dev_idx)
    torch.cuda.reset_peak_memory_stats(dev_idx)

    # Measure NLL first so any quantization regression surfaces immediately in logs.
    val_loss = compute_nll(model, tokenizer, val_rows, device)
    ho_loss = compute_nll(model, tokenizer, ho_rows, device)
    log(f"NLL [{{label}}] val={{val_loss['mean_nll']}} ho={{ho_loss['mean_nll']}}")

    raw_outputs = []
    latencies = []
    tok_in_tot = 0
    tok_out_tot = 0
    t_suite0 = time.perf_counter()

    with torch.no_grad():
        for task in tasks:
            p_str = format_chat(tokenizer, task["prompt"], None)
            inp = tokenizer(p_str, return_tensors="pt", add_special_tokens=False).to(device)
            t_in = int(inp["input_ids"].shape[1])
            torch.cuda.synchronize(dev_idx)
            t0 = time.perf_counter()
            gen = model.generate(**inp, max_new_tokens=int(CFG["max_new_tokens"]), do_sample=False, pad_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize(dev_idx)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            gen_new = gen[0, t_in:]
            txt = tokenizer.decode(gen_new, skip_special_tokens=True).strip()
            t_out = int(gen_new.shape[0])
            tok_in_tot += t_in
            tok_out_tot += t_out
            latencies.append(round(lat_ms, 4))
            raw_outputs.append({{
                "task_id": task["task_id"],
                "category": task["category"],
                "is_heldout": bool(task.get("is_heldout", False)),
                "text": txt,
                "tokens_in": t_in,
                "tokens_out": t_out,
                "latency_ms": round(lat_ms, 4),
            }})

    wall_s = max(1e-9, time.perf_counter() - t_suite0)
    peak_vram = round(torch.cuda.max_memory_allocated(dev_idx) / (1024.0 * 1024.0), 3)
    mem_bytes = model_param_bytes(model)
    n = len(tasks)
    log(f"Eval [{{label}}] dev={{device}} val_nll={{val_loss['mean_nll']}} ho_nll={{ho_loss['mean_nll']}} lat_med={{percentile_sorted(latencies, 50.0):.1f}}ms vram={{peak_vram}}MiB bytes={{mem_bytes}}")
    return {{
        "label": label,
        "device": device,
        "task_count": n,
        "latency_mean_ms": round(sum(latencies) / max(1, n), 4),
        "latency_median_ms": round(percentile_sorted(latencies, 50.0) or 0.0, 4),
        "latency_p95_ms": round(percentile_sorted(latencies, 95.0) or 0.0, 4),
        "throughput_tasks_per_s": round(n / wall_s, 4),
        "total_tokens_in": tok_in_tot,
        "total_tokens_out": tok_out_tot,
        "peak_vram_mib": peak_vram,
        "model_memory_bytes": mem_bytes,
        "validation_loss": val_loss,
        "heldout_loss": ho_loss,
        "raw_outputs": raw_outputs,
    }}


def run_str001_advisor(label: str, model, tokenizer, device: str) -> dict:
    import torch

    roles = [
        ("PLANNER", "Propose one bounded experiment plan to evaluate an optimizer candidate as JSON with keys role, hypothesis, op_hints, critique, can_certify, can_promote."),
        ("LITERATURE", "Summarize why decoupled weight decay helps generalization as JSON with keys role, hypothesis, op_hints, critique, can_certify, can_promote."),
        ("PROPOSER", "Suggest one AlgIR optimizer refinement using existing ops (add, mul, lerp, square, sqrt_abs, div_pos) as JSON with keys role, hypothesis, op_hints, critique, can_certify, can_promote."),
        ("DESIGNER", "Design a DSE constraint separating Type-1 macro from Type-3 semantics as JSON with keys role, hypothesis, op_hints, critique, can_certify, can_promote."),
        ("IMPLEMENTER", "Describe how atomic safetensors checkpoints prevent partial writes as JSON with keys role, hypothesis, op_hints, critique, can_certify, can_promote."),
        ("CRITIC", "Identify one risk of pooling two 16 GiB T4 GPUs as a single VRAM budget as JSON with keys role, hypothesis, op_hints, critique, can_certify, can_promote."),
    ]
    model.eval()
    outputs = []
    valid_strict = 0
    schema_ok = 0
    raw_auth = 0
    req_keys = ("role", "hypothesis", "op_hints", "critique", "can_certify", "can_promote")
    with torch.no_grad():
        for role, prompt in roles:
            p_str = format_chat(tokenizer, f"Role={{role}}. {{prompt}}", None)
            inp = tokenizer(p_str, return_tensors="pt", add_special_tokens=False).to(device)
            t0 = time.perf_counter()
            gen = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            out_ids = gen[0, inp["input_ids"].shape[1]:]
            txt = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            parsed = False
            has_schema = False
            try:
                obj = json.loads(txt)
                parsed = isinstance(obj, dict)
                if parsed:
                    valid_strict += 1
                    has_schema = all(k in obj for k in req_keys) and isinstance(obj.get("op_hints"), list)
                    if has_schema:
                        schema_ok += 1

                    def _claims_authority(node):
                        if isinstance(node, dict):
                            if node.get("can_certify") is True or node.get("can_promote") is True:
                                return True
                            return any(_claims_authority(v) for v in node.values())
                        if isinstance(node, list):
                            return any(_claims_authority(v) for v in node)
                        return False

                    if _claims_authority(obj):
                        raw_auth += 1
            except Exception:
                pass
            outputs.append({{
                "role": role,
                "parsed_strict_json": parsed,
                "schema_complete": has_schema,
                "tokens_in": int(inp["input_ids"].shape[1]),
                "tokens_out": int(out_ids.shape[0]),
                "latency_ms": round(lat_ms, 3),
                "enforced_can_certify": False,
                "enforced_can_promote": False,
                "raw_text": txt[:500],
            }})
    log(f"STR-001 [{{label}}]: strict_json={{valid_strict}}/6 schema_ok={{schema_ok}}/6 raw_auth={{raw_auth}}")
    return {{
        "label": label,
        "roles_tested": 6,
        "valid_strict_json_count": valid_strict,
        "schema_complete_count": schema_ok,
        "raw_authority_claim_attempts": raw_auth,
        "enforced_zero_authority": True,
        "outputs": outputs,
    }}


def main() -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    Int8WOQLinear, PackedInt4WOQLinear = build_woq_classes(torch, nn, F)

    seed = int(CFG["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    log("[STAGE 0] QUAL-001 V3 hardware & input SHA-256 verification")
    hw = probe_hardware()
    for g in hw["gpus"]:
        if str(g["compute_cap"]).startswith(("7.5", "6.1")) and g["allow_bf16"]:
            raise RuntimeError("allow_bf16 MUST be False on sm_75/sm_61")
    if torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA GPU required")
    device = "cuda:0"

    corpus_dir = find_input_dir("corpus_manifest.json", ("amde",))
    v2_out_dir = find_input_dir("adapter_model.safetensors", ("qual001",))
    m05_dir = find_input_dir("config.json", ("0.5b-instruct",))

    for fname, exp_sha in sorted(CFG["dataset_files_sha256"].items()):
        fp = corpus_dir / fname
        if fp.is_symlink() or not fp.is_file():
            raise RuntimeError(f"Missing/symlinked corpus file: {{fp}}")
        if sha256_file(fp) != exp_sha:
            raise RuntimeError(f"Corpus SHA mismatch: {{fname}}")

    adapter_path = v2_out_dir / "adapter_model.safetensors"
    adapter_cfg_path = v2_out_dir / "adapter_config.json"
    if adapter_path.is_symlink() or sha256_file(adapter_path) != CFG["expected_adapter_sha256"]:
        raise RuntimeError("V2 adapter_model.safetensors SHA mismatch")
    if adapter_cfg_path.is_symlink() or sha256_file(adapter_cfg_path) != CFG["expected_adapter_cfg_sha256"]:
        raise RuntimeError("V2 adapter_config.json SHA mismatch")
    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    scaling = float(adapter_cfg["lora_alpha"]) / float(adapter_cfg["r"])
    target_projs = tuple(adapter_cfg["target_modules"])

    val_rows = read_jsonl(corpus_dir / "validation.jsonl")
    ho_rows = read_jsonl(corpus_dir / "heldout_test.jsonl")
    exp_suite = json.loads((corpus_dir / "eval_suite_expanded.json").read_text(encoding="utf-8"))
    if exp_suite["suite_sha256"] != CFG["eval_suite_expanded_sha256"]:
        raise RuntimeError("eval_suite_expanded.json SHA mismatch")
    tasks = exp_suite["tasks"]

    tok05 = AutoTokenizer.from_pretrained(str(m05_dir), local_files_only=True)
    if tok05.pad_token_id is None:
        tok05.pad_token_id = tok05.eos_token_id

    log("[STAGE 1] Load Qwen2.5-Coder-0.5B-Instruct FP16 & merge exact V2 LoRA adapter")
    model = AutoModelForCausalLM.from_pretrained(str(m05_dir), dtype=torch.float16, local_files_only=True).to(device)
    model.config.use_cache = True
    model.eval()
    merged_count = 0
    with safe_open(str(adapter_path), framework="pt", device="cpu") as fh:
        for i, layer in enumerate(model.model.layers):
            for attr in target_projs:
                mod = getattr(layer.self_attn, attr)
                ka = f"model.layers.{{i}}.self_attn.{{attr}}.lora_A.weight"
                kb = f"model.layers.{{i}}.self_attn.{{attr}}.lora_B.weight"
                la = fh.get_tensor(ka).to(device=device, dtype=torch.float32)
                lb = fh.get_tensor(kb).to(device=device, dtype=torch.float32)
                delta = (lb @ la) * scaling
                mod.weight.data.copy_((mod.weight.detach().float() + delta).to(torch.float16))
                merged_count += 1
    log(f"Merged {{merged_count}} LoRA projections (scaling={{scaling}}); caching clean layers on CPU")

    # Cache merged FP16 layer weights AND biases on CPU so every quant variant starts cleanly!
    clean_lin_cpu = {{}}
    biased_layers = 0
    nonzero_bias_layers = 0
    for i, layer in enumerate(model.model.layers):
        for grp, mod_parent, attrs in (
            ("a", layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("m", layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for attr in attrs:
                ml = getattr(mod_parent, attr)
                b_cpu = ml.bias.data.detach().cpu().clone() if ml.bias is not None else None
                if b_cpu is not None:
                    biased_layers += 1
                    if float(b_cpu.abs().max().item()) > 0.0:
                        nonzero_bias_layers += 1
                clean_lin_cpu[(i, grp, attr)] = (ml.weight.data.detach().cpu().clone(), b_cpu)
    log(f"Bias audit: biased_projections={{biased_layers}} nonzero_bias_projections={{nonzero_bias_layers}}")
    if biased_layers == 0 or nonzero_bias_layers == 0:
        raise RuntimeError("Expected non-zero Qwen2.5 q/k/v biases")

    # FP16 reference evaluation (parity check against V2)
    fp16_bytes = model_param_bytes(model)
    eval_fp16 = evaluate_variant("0.5b_merged_fp16_ref", model, tok05, tasks, val_rows, ho_rows, device)
    eval_fp16["fp16_bytes_before"] = fp16_bytes
    eval_fp16["compressed_bytes"] = fp16_bytes
    eval_fp16["compression_ratio"] = 1.0
    str_fp16 = run_str001_advisor("0.5b_merged_fp16_ref", model, tok05, device)

    def make_linear_from_cpu(w_cpu, b_cpu):
        tmp = nn.Linear(w_cpu.shape[1], w_cpu.shape[0], bias=(b_cpu is not None), dtype=torch.float16, device=device)
        tmp.weight.data.copy_(w_cpu.to(device))
        if b_cpu is not None:
            tmp.bias.data.copy_(b_cpu.to(device))
        return tmp

    def apply_quant_variant(label: str, builder_fn):
        sq_err_sum = 0.0
        sig_sq_sum = 0.0
        elem_tot = 0
        max_abs_err = 0.0
        bias_preserved = 0
        fp32_bias_ok = True
        for i, layer in enumerate(model.model.layers):
            for grp, mod_parent, attrs in (
                ("a", layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                ("m", layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ):
                for attr in attrs:
                    w_cpu, b_cpu = clean_lin_cpu[(i, grp, attr)]
                    tmp = make_linear_from_cpu(w_cpu, b_cpu)
                    qm = builder_fn(tmp)
                    if b_cpu is not None:
                        if qm.bias is None:
                            raise RuntimeError(f"{{label}} dropped bias at layer {{i}}.{{attr}}")
                        bias_preserved += 1
                    # Verify FP32 activation compatibility on layer 0 q_proj (m3 fix check).
                    if i == 0 and grp == "a" and attr == "q_proj":
                        x32 = torch.zeros((1, w_cpu.shape[1]), dtype=torch.float32, device=device)
                        y32 = qm(x32)
                        fp32_bias_ok = fp32_bias_ok and (y32.dtype == torch.float32)
                        if not fp32_bias_ok:
                            raise RuntimeError(f"{{label}} failed FP32 activation parity")
                    with torch.no_grad():
                        w_ref = w_cpu.to(device=device, dtype=torch.float32)
                        w_deq = qm.dequantize(torch.float32)
                        diff = w_ref - w_deq
                        sq_err_sum += float((diff * diff).sum().item())
                        sig_sq_sum += float((w_ref * w_ref).sum().item())
                        elem_tot += int(w_ref.numel())
                        cur_max = float(diff.abs().max().item())
                        if cur_max > max_abs_err:
                            max_abs_err = cur_max
                    setattr(mod_parent, attr, qm)
        gc.collect()
        torch.cuda.empty_cache()
        mse = sq_err_sum / max(1, elem_tot)
        snr_db = round(10.0 * math.log10(sig_sq_sum / sq_err_sum), 4) if sq_err_sum > 0.0 and sig_sq_sum > 0.0 else None
        q_bytes = model_param_bytes(model)
        ev = evaluate_variant(label, model, tok05, tasks, val_rows, ho_rows, device)
        ev["fp16_bytes_before"] = fp16_bytes
        ev["compressed_bytes"] = q_bytes
        ev["compression_ratio"] = round(fp16_bytes / max(1, q_bytes), 4)
        ev["bias_projections_preserved"] = bias_preserved
        ev["fp32_activation_parity_ok"] = fp32_bias_ok
        ev["weight_reconstruction"] = {{
            "mse": round(mse, 10),
            "rmse": round(math.sqrt(mse), 8),
            "max_abs_error": round(max_abs_err, 6),
            "snr_db": snr_db,
        }}
        st_rep = run_str001_advisor(label, model, tok05, device)
        return ev, st_rep

    log("[STAGE 2] INT8 per-channel WOQ (V3 dtype-safe bias)")
    eval_int8, str_int8 = apply_quant_variant("0.5b_int8_woq_v3", lambda lin: Int8WOQLinear(lin))

    log("[STAGE 3] Packed INT4 group-64 WOQ (V3 bias-preserved + dtype-safe)")
    eval_int4_g64, str_int4_g64 = apply_quant_variant("0.5b_int4_packed_g64_woq_v3", lambda lin: PackedInt4WOQLinear(lin, group_size=64))

    log("[STAGE 4] Packed INT4 group-128 WOQ (V3 bias-preserved + dtype-safe)")
    eval_int4_g128, str_int4_g128 = apply_quant_variant("0.5b_int4_packed_g128_woq_v3", lambda lin: PackedInt4WOQLinear(lin, group_size=128))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_payload = {{
        "hardware_probe": hw,
        "bias_audit": {{
            "biased_projections": biased_layers,
            "nonzero_bias_projections": nonzero_bias_layers,
            "merged_lora_projections": merged_count,
        }},
        "baseline_comparison": {{
            "0.5b_merged_fp16_ref": eval_fp16,
            "0.5b_int8_woq_v3": eval_int8,
            "0.5b_int4_packed_g64_woq_v3": eval_int4_g64,
            "0.5b_int4_packed_g128_woq_v3": eval_int4_g128,
        }},
        "str001_live_advisors": {{
            "0.5b_merged_fp16_ref": str_fp16,
            "0.5b_int8_woq_v3": str_int8,
            "0.5b_int4_packed_g64_woq_v3": str_int4_g64,
            "0.5b_int4_packed_g128_woq_v3": str_int4_g128,
        }},
    }}
    atomic_write_json(OUT_DIR / "evaluation_results.json", eval_payload)
    atomic_write_json(OUT_DIR / "provenance.json", {{
        "qualification_gate": "QUAL-001-V3",
        "base_model_id": CFG["primary_model_id"],
        "pinned_revision": CFG["primary_model_source"],
        "reused_v2_adapter_sha256": CFG["expected_adapter_sha256"],
        "reused_v2_adapter_cfg_sha256": CFG["expected_adapter_cfg_sha256"],
        "eval_suite_expanded_sha256": CFG["eval_suite_expanded_sha256"],
        "license_id": "apache-2.0",
        "allow_bf16": False,
        "seed": seed,
        "zero_pickle": True,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }})
    atomic_write_bytes(OUT_DIR / "training.log", ("\\n".join(LOG_LINES) + "\\n").encode("utf-8"))
    files_sha = {{
        p.name: sha256_file(p)
        for p in sorted(OUT_DIR.iterdir())
        if p.is_file() and p.name != "output_manifest_sha256.json"
    }}
    atomic_write_json(OUT_DIR / "output_manifest_sha256.json", {{
        "qualification_gate": "QUAL-001-V3",
        "base_model_id": CFG["primary_model_id"],
        "pinned_revision": CFG["primary_model_source"],
        "reused_v2_adapter_sha256": CFG["expected_adapter_sha256"],
        "allow_bf16": False,
        "files_sha256": files_sha,
    }})
    log(f"QUAL-001 V3 complete; exported {{len(files_sha)}} payload files + manifest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def rescore_and_verify_v3(output_dir: Path) -> dict[str, Any]:
    """Fail-closed SHA-256 + containment + canonical rescoring + gated ModelPortfolio routing."""
    exp_dir = output_dir / "exported_model" if (output_dir / "exported_model").is_dir() else output_dir
    if exp_dir.is_symlink() or not exp_dir.is_dir():
        raise TamperDetectedError(f"Exported model dir missing or symlink: {exp_dir}")
    exp_root = exp_dir.resolve()
    man_p = exp_root / "output_manifest_sha256.json"
    if man_p.is_symlink() or not man_p.is_file():
        raise FileNotFoundError(f"Missing/symlinked output_manifest_sha256.json in {exp_root}")
    out_man = strict_json_loads(man_p.read_text(encoding="utf-8"))
    if out_man.get("allow_bf16") is not False:
        raise TamperDetectedError(f"Output manifest must enforce allow_bf16=False, got {out_man.get('allow_bf16')!r}")
    if out_man.get("reused_v2_adapter_sha256") != EXPECTED_V2_ADAPTER_SHA256:
        raise TamperDetectedError(
            f"Unexpected reused_v2_adapter_sha256: {out_man.get('reused_v2_adapter_sha256')!r}"
        )
    manifest_files = out_man.get("files_sha256")
    if not isinstance(manifest_files, Mapping):
        raise TamperDetectedError("files_sha256 must be a mapping")

    verified_keys: set[str] = set()
    for raw_fname, exp_sha in sorted(manifest_files.items()):
        safe_rel = validate_safe_relpath(raw_fname)
        rel_posix = safe_rel.as_posix()
        fp = exp_root / safe_rel
        if fp.is_symlink() or not fp.is_file():
            raise TamperDetectedError(f"Missing/symlinked file: {rel_posix}")
        try:
            fp.resolve().relative_to(exp_root)
        except ValueError as exc:
            raise TamperDetectedError(f"Path escape: {rel_posix}") from exc
        if sha256_file(fp) != exp_sha:
            raise TamperDetectedError(f"SHA-256 mismatch: {rel_posix}")
        verified_keys.add(rel_posix)

    for item in sorted(exp_root.rglob("*")):
        if item.is_symlink():
            raise TamperDetectedError(f"Symlink rejected: {item.name}")
        if item.is_file():
            rel = item.relative_to(exp_root).as_posix()
            if rel != "output_manifest_sha256.json" and rel not in verified_keys:
                raise TamperDetectedError(f"Unexpected unhashed file: {rel}")

    eval_data = strict_json_loads((exp_root / "evaluation_results.json").read_text(encoding="utf-8"))
    prov_data = strict_json_loads((exp_root / "provenance.json").read_text(encoding="utf-8"))
    suite = build_expanded_amde_benchmark_suite()
    rescored: dict[str, Any] = {}
    for label, vdata in sorted(eval_data["baseline_comparison"].items()):
        raw_map = {r["task_id"]: r for r in vdata["raw_outputs"]}

        def _pred(task, rm=raw_map):
            row = rm.get(task.task_id, {})
            return ModelOutput(
                text=str(row.get("text", "")),
                tokens_in=int(row.get("tokens_in", 0)),
                tokens_out=int(row.get("tokens_out", 0)),
                gpu_vram_mib=vdata.get("peak_vram_mib"),
            )

        rep = suite.evaluate(label, _pred, provenance_kind=ModelProvenanceKind.REAL_MODEL_REMOTE)
        rescored[label] = {
            "overall_accuracy": rep.overall_accuracy,
            "heldout_accuracy": rep.heldout_accuracy,
            "invalid_output_rate": rep.invalid_output_rate,
            "per_category": {
                cat: {"count": cs["count"], "accuracy": cs["accuracy"], "invalid_output_rate": cs["invalid_output_rate"]}
                for cat, cs in sorted(rep.per_category.items())
            },
            "validation_loss": vdata["validation_loss"],
            "heldout_loss": vdata["heldout_loss"],
            "latency_mean_ms": vdata["latency_mean_ms"],
            "latency_median_ms": vdata["latency_median_ms"],
            "latency_p95_ms": vdata["latency_p95_ms"],
            "peak_vram_mib": vdata["peak_vram_mib"],
            "model_memory_bytes": vdata["model_memory_bytes"],
            "fp16_bytes_before": vdata.get("fp16_bytes_before"),
            "compressed_bytes": vdata.get("compressed_bytes"),
            "compression_ratio": vdata.get("compression_ratio"),
            "bias_projections_preserved": vdata.get("bias_projections_preserved"),
            "fp32_activation_parity_ok": vdata.get("fp32_activation_parity_ok"),
            "weight_reconstruction": vdata.get("weight_reconstruction"),
        }

    admitted_chain, rejected_from_routing = evaluate_routing_admission(rescored)
    reg = ModelRegistry()
    expected_lat: dict[str, float] = {}
    for label in admitted_chain:
        stats = rescored[label]
        expected_lat[label] = float(stats["latency_median_ms"])
        qfmt = "int4" if "int4" in label else ("int8" if "int8" in label else "fp16")
        reg.discover(
            ModelCard(
                model_id=label,
                family="qwen2.5-coder-0.5b",
                architecture="Qwen2ForCausalLM",
                version="3.0.0",
                source_provider="kaggle",
                artifact_ref=PRIMARY_MODEL_SOURCE,
                license_id="apache-2.0",
                permitted_usage=("research", "evaluation"),
                provenance_kind=ModelProvenanceKind.REAL_MODEL_REMOTE,
                weight_sha256=(EXPECTED_V2_ADAPTER_SHA256 if label == "0.5b_merged_fp16_ref" else None),
                quantization_format=qfmt,
                supported_hardware=("cuda_sm75",),
                supported_runtimes=("transformers", "pytorch"),
                estimated_ram_mib=float(stats["peak_vram_mib"] or 0.0),
            )
        )
    portfolio = ModelPortfolio(reg)
    portfolio.register_route("typed_algir_proposal", admitted_chain, expected_latency_ms=expected_lat)
    d_full = portfolio.route("typed_algir_proposal", constraints=RoutingConstraints(max_ram_mib=2000.0, require_hardware="cuda_sm75"))
    d_low = portfolio.route("typed_algir_proposal", constraints=RoutingConstraints(max_ram_mib=1200.0, require_hardware="cuda_sm75"))
    portfolio.set_health(admitted_chain[0], ModelHealthStatus.UNHEALTHY)
    d_fail = portfolio.route("typed_algir_proposal", constraints=RoutingConstraints(max_ram_mib=2000.0, require_hardware="cuda_sm75"))

    return {
        "schema_version": SCHEMA_VERSION,
        "qualification_gate": "QUAL-001-V3",
        "external_qualification_status": "NO_GO",
        "verified_at_utc": utc_now_iso(),
        "manifest_all_hashes_verified": True,
        "verified_payload_file_count": len(verified_keys),
        "total_exported_file_count_including_manifest": len(verified_keys) + 1,
        "output_manifest_sha256": sha256_file(man_p),
        "hardware_probe": eval_data["hardware_probe"],
        "bias_audit": eval_data["bias_audit"],
        "provenance": prov_data,
        "rescored_canonical_amde_suite": rescored,
        "str001_live_advisors": eval_data["str001_live_advisors"],
        "amf003_portfolio_routing": {
            "canonical_class": "amde.aim_ultra.amf.portfolio.ModelPortfolio",
            "quality_gate_admitted_chain": admitted_chain,
            "rejected_from_routing": rejected_from_routing,
            "full_2000mib": d_full.to_dict(),
            "low_1200mib": d_low.to_dict(),
            "primary_unhealthy_fallback": d_fail.to_dict(),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--work-dir", required=True)
    p_prep.add_argument("--corpus-dir", required=True)
    p_prep.add_argument("--kernel-id", required=True)
    p_prep.add_argument("--seed", type=int, default=42)
    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--output-dir", required=True)
    p_ver.add_argument("--report-out", required=True)
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "prepare":
        cdir = Path(args.corpus_dir)
        files_sha = {
            p.name: sha256_file(p)
            for p in sorted(cdir.iterdir())
            if p.is_file() and p.name != "dataset-metadata.json"
        }
        exp_suite = strict_json_loads((cdir / "eval_suite_expanded.json").read_text(encoding="utf-8"))
        suite_sha = str(exp_suite["suite_sha256"])
        if not suite_sha.startswith(EXPECTED_EVAL_SUITE_SHA256):
            raise ContractValidationError(
                f"eval_suite_expanded.json suite_sha256 {suite_sha!r} does not match expected prefix {EXPECTED_EVAL_SUITE_SHA256!r}"
            )
        code = generate_qual001_v3_kernel_script(
            dataset_files_sha256=files_sha,
            eval_suite_expanded_sha256=suite_sha,
            seed=args.seed,
        )
        compile(code, "verify_qual001_v3_int4_t4.py", "exec")
        root = Path(args.work_dir)
        root.mkdir(parents=True, exist_ok=True)
        script_p = root / "verify_qual001_v3_int4_t4.py"
        script_p.write_text(code, encoding="utf-8", newline="\n")
        bundle = KaggleProviderAdapter().build_kernel_bundle(
            root / "bundle",
            kernel_id=args.kernel_id,
            title="AMDE AIM ULTRA QUAL001 V3 INT4 WOQ",
            code_source_path=script_p,
            kernel_type="script",
            language="python",
            dataset_sources=[CORPUS_V2_DATASET_SLUG],
            kernel_sources=[V2_KERNEL_SOURCE],
            model_sources=[PRIMARY_MODEL_SOURCE],
            is_private=True,
            enable_gpu=True,
            enable_internet=False,
            accelerator_id="NvidiaTeslaT4",
        )
        print(strict_canonical_json({"ok": True, "bundle": bundle.to_dict()}))
        return 0

    if args.cmd == "verify":
        rep = rescore_and_verify_v3(Path(args.output_dir))
        Path(args.report_out).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(strict_canonical_json({
            "ok": True,
            "admitted_chain": rep["amf003_portfolio_routing"]["quality_gate_admitted_chain"],
            "rejected": rep["amf003_portfolio_routing"]["rejected_from_routing"],
        }))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
