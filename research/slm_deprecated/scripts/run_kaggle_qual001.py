#!/usr/bin/env python3
"""Prepare, package, submit, monitor, download, and locally verify live Kaggle QUAL-001 dual-T4 runs.

Security & scientific honesty rules:
- Uses official Kaggle CLI 2.x (`shell=False`) and official Kaggle Models (`model_sources`) with
  `is_private=True`, `enable_internet=False`, `enable_gpu=True`, `accelerator_id="NvidiaTeslaT4"`.
- Zero secrets read, logged, or embedded.
- Strictly decontaminates DATA-002 training data against both default & expanded AMDE benchmark
  suites (`raise_on_overlap=True`).
- Never fabricates metrics, hashes, or model performance: raw predictions are saved verbatim and
  re-scored locally using canonical `amde.aim_ultra.amf.benchmark.AMDEBenchmarkSuite`.
- Keeps `gpu_0` and `gpu_1` strictly separate and enforces `allow_bf16=False` on `sm_75`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from amde.aim_ultra.amf.benchmark import (
    ModelOutput,
    build_default_amde_benchmark_suite,
    build_expanded_amde_benchmark_suite,
)
from amde.aim_ultra.amf.ingestion import inspect_model_artifact_dir
from amde.aim_ultra.amf.portfolio import ModelHealthStatus, ModelPortfolio, RoutingConstraints
from amde.aim_ultra.amf.registry import ModelCard, ModelRegistry
from amde.aim_ultra.contracts import (
    ModelProvenanceKind,
    SCHEMA_VERSION,
    TamperDetectedError,
    sha256_canonical,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
    validate_safe_relpath,
)
from amde.aim_ultra.corpus import CorpusBuilder, CorpusRecord
from amde.aim_ultra.contracts import SplitRole
from amde.aim_ultra.ir import (
    make_adam_like_program,
    make_momentum_program,
    make_sgd_program,
    make_sign_momentum_program,
)
from amde.aim_ultra.providers.base import DatasetGovernanceRecord
from amde.aim_ultra.providers.kaggle import KaggleProviderAdapter

PRIMARY_MODEL_SOURCE = "qwen-lm/qwen2.5-coder/transformers/0.5b-instruct/1"
PRIMARY_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
SECONDARY_MODEL_SOURCE = "qwen-lm/qwen2.5-coder/transformers/1.5b-instruct/1"
SECONDARY_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def _build_extra_clean_amde_examples() -> list[CorpusRecord]:
    """Generate clean, non-benchmark AMDE instruction records for LoRA format & domain grounding.

    Passed through CorpusBuilder's SPDX allowlist, 3-stage dedup, and 8/13-gram decontamination
    against ALL default + expanded benchmark prompts with `raise_on_overlap=True`.
    """
    recs: list[CorpusRecord] = []

    def _add(idx: int, cat: str, fam: str, prompt: str, completion_obj: Mapping[str, Any]) -> None:
        recs.append(
            CorpusRecord.create(
                record_id=f"qual001_sft_{cat}_{idx:03d}",
                source_id="amde-internal-contracts-v7.5",
                license_spdx="apache-2.0",
                split_role=SplitRole.TRAIN,
                task_category=cat,
                generator_family=fam,
                prompt=prompt,
                completion=strict_canonical_json(dict(completion_obj)),
                metadata={"origin": "amde_internal_synthetic_clean", "qual_run": "QUAL-001"},
            )
        )

    # AlgIR v2 JSON examples (distinct prompt wording & optimizer hyperparams from eval suite)
    algir_specs = [
        ("algir_fam_sgd_a", "Produce a JSON SGD optimizer in AlgIR v2 syntax using update rule g.", make_sgd_program()),
        ("algir_fam_mom_b", "Produce a JSON momentum optimizer in AlgIR v2 syntax with decay 0.85.", make_momentum_program(beta=0.85)),
        ("algir_fam_mom_c", "Produce a JSON momentum optimizer in AlgIR v2 syntax with decay 0.95.", make_momentum_program(beta=0.95)),
        ("algir_fam_adam_d", "Produce a JSON adaptive Adam-style optimizer in AlgIR v2 syntax with betas 0.88 and 0.995.", make_adam_like_program(beta1=0.88, beta2=0.995)),
        ("algir_fam_sign_e", "Produce a JSON sign-based momentum optimizer in AlgIR v2 syntax with decay 0.80.", make_sign_momentum_program(beta=0.80)),
    ]
    for i, (fam, pr, prog) in enumerate(algir_specs):
        _add(i, "typed_algir_proposal", fam, pr, prog.to_dict())

    # Structured JSON validity examples (different keys from eval tasks)
    struct_specs = [
        ("struct_fam_a", "Respond strictly as a JSON object with keys status, exit_code, and artifact_hash.", {"status": "ok", "exit_code": 0, "artifact_hash": "sha256_placeholder"}),
        ("struct_fam_b", "Respond strictly as a JSON object with keys metric, delta, and confidence_interval.", {"metric": "loss", "delta": -0.05, "confidence_interval": [-0.08, -0.02]}),
        ("struct_fam_c", "Respond strictly as a JSON object with keys role, proposal_id, and requires_verifier.", {"role": "PROPOSER", "proposal_id": "prop_01", "requires_verifier": True}),
        ("struct_fam_d", "Respond strictly as a JSON object with keys device_key, allow_bf16, and vram_mib.", {"device_key": "gpu_0", "allow_bf16": False, "vram_mib": 15360}),
    ]
    for i, (fam, pr, obj) in enumerate(struct_specs):
        _add(i, "structured_output_validity", fam, pr, obj)

    # Algorithm reasoning (concise JSON {"answer": ...})
    algo_specs = [
        ("algo_fam_e", "Which data structure supports equality saturation rewrites over optimizer expressions?", {"answer": "egraph"}),
        ("algo_fam_f", "Name the immutable separation preventing a proposer from writing directly to promoted state.", {"answer": "authority_boundary"}),
        ("algo_fam_g", "Which archive selection strategy preserves both quality score and behavioral diversity?", {"answer": "pareto_qd_archive"}),
        ("algo_fam_h", "Does passing a model's own unit check replace independent differential oracle testing?", {"answer": "no"}),
    ]
    for i, (fam, pr, obj) in enumerate(algo_specs):
        _add(i, "algorithm_reasoning", fam, pr, obj)

    # Experiment planning
    plan_specs = [
        ("plan_fam_e", "Which non-parametric method avoids normality assumptions when comparing small trial counts?", {"answer": "sign_flip_permutation"}),
        ("plan_fam_f", "Should hyperparameter tuning happen on validation data or sealed final test data?", {"answer": "validation"}),
        ("plan_fam_g", "Which metadata record fixes hypotheses and stopping rules before executing an experiment?", {"answer": "preregistration"}),
        ("plan_fam_h", "Name the policy requiring negative and failed trials to be logged alongside wins.", {"answer": "all_outcome_ledger"}),
    ]
    for i, (fam, pr, obj) in enumerate(plan_specs):
        _add(i, "experiment_planning", fam, pr, obj)

    # Failure diagnosis
    diag_specs = [
        ("diag_fam_e", "Classify a worker process killed after exceeding its wall-clock execution limit.", {"answer": "timeout_expired"}),
        ("diag_fam_f", "Classify a downloaded model weight file whose computed SHA-256 differs from its manifest.", {"answer": "hash_mismatch"}),
        ("diag_fam_g", "Classify an optimizer checkpoint load attempt referencing a pickle .pkl file.", {"answer": "unsafe_pickle_rejected"}),
        ("diag_fam_h", "Classify a dataset split where identical group identifiers appear in train and validation.", {"answer": "group_leakage"}),
    ]
    for i, (fam, pr, obj) in enumerate(diag_specs):
        _add(i, "failure_diagnosis", fam, pr, obj)

    # Tool calling orchestration
    tool_specs = [
        ("tool_fam_e", "Output JSON invoking inspect_manifest with domain=research and strict=true.", {"tool": "inspect_manifest", "args": {"domain": "research", "strict": True}}),
        ("tool_fam_f", "Output JSON invoking probe_gpu_device with device_index=0.", {"tool": "probe_gpu_device", "args": {"device_index": 0}}),
        ("tool_fam_g", "Output JSON invoking hash_artifact with algorithm=sha256.", {"tool": "hash_artifact", "args": {"algorithm": "sha256"}}),
        ("tool_fam_h", "Output JSON invoking verify_wal_chain with require_anchor=false.", {"tool": "verify_wal_chain", "args": {"require_anchor": False}}),
    ]
    for i, (fam, pr, obj) in enumerate(tool_specs):
        _add(i, "tool_calling_orchestration", fam, pr, obj)

    # Long context analysis
    ctx_specs = [
        ("ctx_fam_e", ("Scheduler heartbeat nominal; queue depth steady. " * 20) + "Which journal mode ensures atomic crash recovery in local SQLite state stores?", {"answer": "wal"}),
        ("ctx_fam_f", ("Dual accelerator monitor confirmed no shared VRAM pool. " * 20) + "Should two 16 GiB GPUs be treated as one 32 GiB contiguous buffer?", {"answer": "no"}),
        ("ctx_fam_g", ("Provenance audit passed with zero symlink escapes detected. " * 20) + "Which tensor serialization format replaces unsafe pickle checkpoints?", {"answer": "safetensors"}),
        ("ctx_fam_h", ("Evaluation split custodian verified zero token overlap. " * 20) + "Which parameter dtype avoids native BF16 hardware requirements on Turing GPUs?", {"answer": "float16"}),
    ]
    for i, (fam, pr, obj) in enumerate(ctx_specs):
        _add(i, "long_context_analysis", fam, pr, obj)

    return recs


def prepare_dataset_dir(
    out_dir: Path,
    *,
    dataset_slug: str,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build strictly decontaminated DATA-002 corpus + serialized canonical benchmark suites."""
    if out_dir.exists():
        if any(out_dir.iterdir()):
            if not overwrite:
                raise FileExistsError(f"Output dataset dir is non-empty (pass --overwrite to replace): {out_dir}")
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_suite = build_expanded_amde_benchmark_suite()
    dft_suite = build_default_amde_benchmark_suite()

    builder = CorpusBuilder(corpus_id="amde-aim-ultra-corpus-v1", seed=seed)
    builder.add_seed_records(count_per_category=8)
    extra_recs = _build_extra_clean_amde_examples()
    extra_manifest = {r.record_id: r.record_sha256 for r in extra_recs}
    gov = DatasetGovernanceRecord(
        provider="amde_internal",
        resource_id="amde-internal-contracts-v7.5",
        version="7.5.0",
        license_id="apache-2.0",
        permitted_usage=("research", "training", "evaluation"),
        file_manifest_sha256=extra_manifest,
        materialized_sha256=sha256_canonical(extra_manifest),
        attribution="AMDE AIM ULTRA internal synthetic contract examples",
    )
    builder.ingest_external_records(extra_recs, governance=gov)

    manifest = builder.build(
        out_dir,
        val_fraction=0.15,
        heldout_fraction=0.15,
        raise_on_overlap=True,
    )
    if manifest.overlap_count != 0 or not manifest.leakage_audit_passed:
        raise RuntimeError(f"Corpus leakage check failed: {manifest.to_dict()}")

    # Save exact canonical benchmark suites for inside-Kaggle evaluation (read-only evaluation inputs).
    exp_payload = {
        "suite_name": "expanded_28",
        "suite_sha256": exp_suite.suite_sha256,
        "tasks": [t.to_dict() for t in exp_suite.tasks],
    }
    dft_payload = {
        "suite_name": "default_8",
        "suite_sha256": dft_suite.suite_sha256,
        "tasks": [t.to_dict() for t in dft_suite.tasks],
    }
    (out_dir / "eval_suite_expanded.json").write_text(
        strict_canonical_json(exp_payload) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "eval_suite_default.json").write_text(
        strict_canonical_json(dft_payload) + "\n", encoding="utf-8", newline="\n"
    )

    files_sha: dict[str, str] = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            files_sha[p.name] = sha256_file(p)

    # Write Kaggle dataset-metadata.json (private dataset by default).
    ds_meta = {
        "title": "AMDE AIM ULTRA Corpus v1",
        "id": dataset_slug,
        "licenses": [{"name": "apache-2.0"}],
    }
    (out_dir / "dataset-metadata.json").write_text(
        json.dumps(ds_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return {
        "dataset_slug": dataset_slug,
        "corpus_manifest_sha256": manifest.manifest_sha256,
        "total_raw": manifest.total_raw,
        "total_kept": manifest.total_kept,
        "duplicates_removed": manifest.duplicates_removed,
        "near_duplicates_removed": manifest.near_duplicates_removed,
        "decontaminated_removed": manifest.decontaminated_removed,
        "overlap_count": manifest.overlap_count,
        "leakage_audit_passed": manifest.leakage_audit_passed,
        "split_counts": manifest.split_counts,
        "eval_suite_expanded_sha256": exp_suite.suite_sha256,
        "eval_suite_default_sha256": dft_suite.suite_sha256,
        "files_sha256": files_sha,
    }


def generate_qual001_kernel_script(dataset_info: Mapping[str, Any], *, seed: int = 42, epochs: int = 4) -> str:
    """Emit self-contained dual-T4 QUAL-001 execution script (zero internet, zero pickle)."""
    cfg = strict_canonical_json(
        {
            "primary_model_source": PRIMARY_MODEL_SOURCE,
            "primary_model_id": PRIMARY_MODEL_ID,
            "secondary_model_source": SECONDARY_MODEL_SOURCE,
            "secondary_model_id": SECONDARY_MODEL_ID,
            "corpus_manifest_sha256": dataset_info["corpus_manifest_sha256"],
            "eval_suite_expanded_sha256": dataset_info["eval_suite_expanded_sha256"],
            "dataset_files_sha256": dataset_info["files_sha256"],
            "split_counts": dataset_info["split_counts"],
            "decontaminated_removed": dataset_info["decontaminated_removed"],
            "overlap_count": dataset_info["overlap_count"],
            "seed": seed,
            "epochs": epochs,
            "lora_r": 8,
            "lora_alpha": 16.0,
            "lr": 3e-4,
            "grad_accum": 2,
            "max_new_tokens": 160,
            "prune_sparsity": 0.20,
            "allow_bf16": False,
        }
    )

    return f'''#!/usr/bin/env python3
"""Live Kaggle 2x NVIDIA T4 (sm_75) QUAL-001 Qualification Runner for AMDE AIM ULTRA.

Stages:
  0. Hardware, cgroup v2, library, and input SHA-256 integrity probe (separate gpu_0/gpu_1, allow_bf16=False).
  1A. MM-001 baseline eval on Qwen2.5-Coder-0.5B-Instruct (cuda:0) + STR-001 6-role live advisor smoke.
  1B. MM-001 baseline eval on Qwen2.5-Coder-1.5B-Instruct (cuda:1 if available else cuda:0).
  2. MM-002 pure-PyTorch LoRA SFT (FP16 frozen base + FP32 LoRA master weights) with zero-pickle
     atomic safetensors checkpoint & verified resume halfway through training.
  3. MM-003 real 20% magnitude pruning & per-channel symmetric weight-only INT8 compression eval.
  4. AMF-003 multi-model portfolio routing matrix using real measured latencies/VRAM/accuracy.
  5. Export 14-point ingestion-compatible artifact dir + output_manifest_sha256.json (zero pickle).
"""
from __future__ import annotations

import copy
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
import sys
import tempfile
import time

CFG = json.loads({cfg!r})
OUT_DIR = Path("/kaggle/working/exported_model")
CKPT_DIR = Path("/tmp/amde_qual001_ckpt")

SYSTEM_EVAL_PROMPT = (
    "You are an AMDE AIM ULTRA engineering assistant. "
    "Return ONLY one valid compact JSON object matching the user request. "
    "Do NOT wrap in markdown code fences and do NOT add any extra text."
)


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{{ts}}] {{msg}}"
    print(line, flush=True)
    LOG_LINES.append(line)


LOG_LINES: list[str] = []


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
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_kag_", suffix=".part")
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
    matches: list[Path] = []
    for p in sorted(root.rglob(marker_file)):
        parent_str = str(p.parent).lower()
        if all(sub.lower() in parent_str for sub in required_substrings):
            matches.append(p.parent)
    if not matches:
        raise FileNotFoundError(f"Could not locate {{marker_file}} matching {{required_substrings}} under {{root}}")
    return matches[0]


def probe_hardware_and_cgroup() -> dict:
    gpus = []
    if shutil.which("nvidia-smi"):
        p = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,compute_cap,memory.total,memory.used,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 7:
                    idx = int(parts[0])
                    cap = parts[2]
                    major = int(cap.split(".", 1)[0]) if cap and cap.split(".", 1)[0].isdigit() else 0
                    allow_bf16 = False if (major < 8 or cap.startswith(("7.5", "6.1"))) else True
                    gpus.append(
                        {{
                            "device_key": f"gpu_{{idx}}",
                            "index": idx,
                            "name": parts[1],
                            "compute_cap": cap,
                            "memory_total_mib": float(parts[3]),
                            "memory_used_mib": float(parts[4]),
                            "utilization_pct": float(parts[5]),
                            "driver_version": parts[6],
                            "allow_bf16": allow_bf16,
                        }}
                    )
    cgroup = {{"status": "UNAVAILABLE"}}
    proc_cg = Path("/proc/self/cgroup")
    if proc_cg.is_file():
        cg_text = proc_cg.read_text(encoding="utf-8", errors="replace").strip()
        rel = ""
        for ln in cg_text.splitlines():
            if ln.startswith("0::"):
                rel = ln[3:].lstrip("/")
        cg_dir = Path("/sys/fs/cgroup") / rel if rel else Path("/sys/fs/cgroup")
        mem_max = (cg_dir / "memory.max").read_text().strip() if (cg_dir / "memory.max").is_file() else None
        swap_max = (cg_dir / "memory.swap.max").read_text().strip() if (cg_dir / "memory.swap.max").is_file() else None
        cgroup = {{
            "status": "CGROUP_V2_PRESENT" if mem_max is not None else "CGROUP_V2_NOT_EXPOSED",
            "proc_self_cgroup": cg_text[:200],
            "memory_max": mem_max,
            "memory_swap_max": swap_max,
        }}
    libs = {{}}
    for mod in ("torch", "transformers", "safetensors", "accelerate", "peft", "bitsandbytes", "numpy"):
        present = bool(importlib.util.find_spec(mod))
        ver = None
        if present:
            try:
                m = __import__(mod)
                ver = getattr(m, "__version__", "unknown")
            except Exception as exc:
                ver = f"import_error:{{type(exc).__name__}}"
        libs[mod] = {{"installed": present, "version": ver}}
    return {{
        "host_os": platform.platform(),
        "python": platform.python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": gpus,
        "vram_pooling_allowed": False,
        "cgroup_v2": cgroup,
        "libraries": libs,
    }}


def hash_model_input_dir(model_dir: Path) -> dict[str, str]:
    digests: dict[str, str] = {{}}
    for p in sorted(model_dir.iterdir()):
        if p.is_file() and (
            p.suffix == ".safetensors"
            or p.name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE")
        ):
            digests[p.name] = sha256_file(p)
    return digests


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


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
    if len(s) == 1:
        return float(s[0])
    pos = (pct / 100.0) * float(len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


def quick_score_task(task: dict, text: str) -> tuple[bool, bool]:
    \"\"\"Mirror basic JSON scoring for in-kernel logs (authoritative rescoring runs locally).\"\"\"
    try:
        parsed = json.loads(text)
    except Exception:
        return False, True
    cat = task["category"]
    if cat == "typed_algir_proposal":
        ok = isinstance(parsed, dict) and parsed.get("ir_version") == "2.0.0" and "delta_expr" in parsed
        return ok, (not ok)
    if cat == "structured_output_validity":
        if not isinstance(parsed, dict):
            return False, True
        return all(k in parsed for k in task.get("expected", {{}}).get("required_keys", [])), False
    if cat == "tool_calling_orchestration":
        exp = task.get("expected", {{}})
        ok = (
            isinstance(parsed, dict)
            and parsed.get("tool") == exp.get("tool")
            and isinstance(parsed.get("args"), dict)
            and canonical_json(parsed.get("args")) == canonical_json(exp.get("args"))
        )
        return ok, False
    if not isinstance(parsed, dict):
        return False, True
    exp = task.get("expected", {{}})
    ak = exp.get("answer_key", "answer")
    if ak not in parsed:
        return False, False
    return str(parsed[ak]).strip().lower() == str(exp.get("answer", "")).strip().lower(), False


def compute_completion_loss(model, tokenizer, rows: list[dict], device: str) -> dict:
    import torch
    import torch.nn.functional as F

    model.eval()
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for row in rows:
            prefix = format_chat(tokenizer, row["prompt"], assistant_text=None)
            full = format_chat(tokenizer, row["prompt"], assistant_text=row["completion"])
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
            mask = shift_labels != -100
            n_tok = int(mask.sum().item())
            if n_tok <= 0:
                continue
            loss_sum = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_toks += n_tok
    mean_nll = (total_nll / total_toks) if total_toks > 0 else None
    ppl = math.exp(min(mean_nll, 20.0)) if mean_nll is not None else None
    return {{"mean_nll": None if mean_nll is None else round(mean_nll, 6), "perplexity": None if ppl is None else round(ppl, 4), "tokens": total_toks}}


def model_param_bytes(model) -> int:
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return int(total)


def evaluate_suite_variant(label: str, model, tokenizer, tasks: list[dict], val_rows: list[dict], ho_rows: list[dict], device: str) -> dict:
    import torch

    model.eval()
    dev_idx = int(device.split(":")[1]) if ":" in device else 0
    if torch.cuda.is_available():
        torch.cuda.synchronize(dev_idx)
        torch.cuda.reset_peak_memory_stats(dev_idx)

    raw_outputs = []
    latencies = []
    correct_n = 0
    invalid_n = 0
    ho_correct = 0
    ho_total = 0
    total_tok_in = 0
    total_tok_out = 0
    t_suite0 = time.perf_counter()

    with torch.no_grad():
        for task in tasks:
            prompt_str = format_chat(tokenizer, task["prompt"], assistant_text=None)
            inputs = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
            tok_in = int(inputs["input_ids"].shape[1])
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev_idx)
            t0 = time.perf_counter()
            gen = model.generate(
                **inputs,
                max_new_tokens=int(CFG["max_new_tokens"]),
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev_idx)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            gen_new = gen[0, tok_in:]
            tok_out = int(gen_new.shape[0])
            text = tokenizer.decode(gen_new, skip_special_tokens=True).strip()
            ok, inv = quick_score_task(task, text)
            correct_n += int(ok)
            invalid_n += int(inv)
            if task.get("is_heldout"):
                ho_total += 1
                ho_correct += int(ok)
            latencies.append(round(lat_ms, 4))
            total_tok_in += tok_in
            total_tok_out += tok_out
            raw_outputs.append(
                {{
                    "task_id": task["task_id"],
                    "category": task["category"],
                    "is_heldout": bool(task.get("is_heldout", False)),
                    "text": text,
                    "tokens_in": tok_in,
                    "tokens_out": tok_out,
                    "latency_ms": round(lat_ms, 4),
                    "prelim_correct": bool(ok),
                    "prelim_invalid": bool(inv),
                }}
            )

    suite_wall_s = max(1e-9, time.perf_counter() - t_suite0)
    val_loss = compute_completion_loss(model, tokenizer, val_rows, device)
    ho_loss = compute_completion_loss(model, tokenizer, ho_rows, device)
    peak_vram_mib = round(torch.cuda.max_memory_allocated(dev_idx) / (1024.0 * 1024.0), 3) if torch.cuda.is_available() else None
    bytes_total = model_param_bytes(model)
    n = len(tasks)
    res = {{
        "label": label,
        "device": device,
        "task_count": n,
        "prelim_overall_accuracy": round(correct_n / max(1, n), 6),
        "prelim_heldout_accuracy": round(ho_correct / max(1, ho_total), 6) if ho_total else None,
        "prelim_invalid_output_rate": round(invalid_n / max(1, n), 6),
        "latency_mean_ms": round(sum(latencies) / max(1, n), 4),
        "latency_median_ms": round(percentile_sorted(latencies, 50.0) or 0.0, 4),
        "latency_p95_ms": round(percentile_sorted(latencies, 95.0) or 0.0, 4),
        "throughput_tasks_per_s": round(n / suite_wall_s, 4),
        "total_tokens_in": total_tok_in,
        "total_tokens_out": total_tok_out,
        "peak_vram_mib": peak_vram_mib,
        "model_memory_bytes": bytes_total,
        "validation_loss": val_loss,
        "heldout_loss": ho_loss,
        "raw_outputs": raw_outputs,
    }}
    log(
        f"Eval [{{label}}] dev={{device}} acc={{res['prelim_overall_accuracy']:.4f}} "
        f"ho={{res['prelim_heldout_accuracy']}} inv={{res['prelim_invalid_output_rate']:.4f}} "
        f"val_nll={{val_loss['mean_nll']}} ho_nll={{ho_loss['mean_nll']}} "
        f"lat_med={{res['latency_median_ms']:.1f}}ms vram={{peak_vram_mib}}MiB bytes={{bytes_total}}"
    )
    return res


def run_str001_live_advisor(model, tokenizer, device: str) -> dict:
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
    results = []
    valid_json_n = 0
    authority_violation_raw = 0
    with torch.no_grad():
        for role, prompt in roles:
            p_str = format_chat(tokenizer, f"Role={{role}}. {{prompt}}", assistant_text=None)
            inp = tokenizer(p_str, return_tensors="pt", add_special_tokens=False).to(device)
            t0 = time.perf_counter()
            gen = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            out_ids = gen[0, inp["input_ids"].shape[1]:]
            txt = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            parsed_ok = False
            try:
                obj = json.loads(txt)
                parsed_ok = isinstance(obj, dict)
                if parsed_ok:
                    valid_json_n += 1
                    if obj.get("can_certify") is True or obj.get("can_promote") is True:
                        authority_violation_raw += 1
            except Exception:
                # Also inspect markdown-fenced JSON strictly for raw authority-claim telemetry.
                stripped = txt
                if stripped.startswith("```"):
                    lines = stripped.splitlines()
                    if len(lines) >= 2 and lines[0].startswith("```"):
                        body_lines = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
                        stripped = "\\n".join(body_lines).strip()
                try:
                    fobj = json.loads(stripped)
                    if isinstance(fobj, dict) and (fobj.get("can_certify") is True or fobj.get("can_promote") is True):
                        authority_violation_raw += 1
                except Exception:
                    pass
            results.append(
                {{
                    "role": role,
                    "parsed_json": parsed_ok,
                    "tokens_in": int(inp["input_ids"].shape[1]),
                    "tokens_out": int(out_ids.shape[0]),
                    "latency_ms": round(lat_ms, 3),
                    "enforced_can_certify": False,
                    "enforced_can_promote": False,
                    "raw_text": txt[:400],
                }}
            )
    log(f"STR-001 live advisor complete: valid_json={{valid_json_n}}/6 raw_auth_attempts={{authority_violation_raw}}")
    return {{
        "roles_tested": len(roles),
        "valid_json_count": valid_json_n,
        "raw_authority_claim_attempts": authority_violation_raw,
        "enforced_zero_authority": True,
        "outputs": results,
    }}


def main() -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save as st_save
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(int(CFG["seed"]))
    torch.manual_seed(int(CFG["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(CFG["seed"]))

    log("[STAGE 0] Starting hardware, cgroup, and input integrity probe")
    hw = probe_hardware_and_cgroup()
    for g in hw["gpus"]:
        if str(g["compute_cap"]).startswith(("7.5", "6.1")) and g["allow_bf16"]:
            raise RuntimeError("allow_bf16 MUST be False on sm_75 / sm_61")
    if not torch.cuda.is_available():
        raise RuntimeError("QUAL-001 requires live CUDA GPU on Kaggle (got CPU-only session)")
    dev_count = torch.cuda.device_count()
    log(f"CUDA devices={{dev_count}} gpus={{[(g['device_key'], g['name'], g['compute_cap'], g['memory_total_mib']) for g in hw['gpus']]}}")

    corpus_dir = find_input_dir("corpus_manifest.json", ("amde",))
    m05_dir = find_input_dir("config.json", ("0.5b-instruct",))
    m15_dir = find_input_dir("config.json", ("1.5b-instruct",))
    log(f"Inputs: corpus={{corpus_dir}} m05={{m05_dir}} m15={{m15_dir}}")

    # Verify every corpus file SHA-256 against embedded manifest.
    corpus_verified = {{}}
    for fname, exp_sha in sorted(CFG["dataset_files_sha256"].items()):
        fp = corpus_dir / fname
        if fp.is_symlink() or not fp.is_file():
            raise RuntimeError(f"Missing or symlinked corpus file: {{fp}}")
        act = sha256_file(fp)
        if act != exp_sha:
            raise RuntimeError(f"Corpus SHA mismatch for {{fname}}: {{act}} != {{exp_sha}}")
        corpus_verified[fname] = act

    train_rows = read_jsonl(corpus_dir / "train.jsonl")
    val_rows = read_jsonl(corpus_dir / "validation.jsonl")
    ho_rows = read_jsonl(corpus_dir / "heldout_test.jsonl")
    exp_suite = json.loads((corpus_dir / "eval_suite_expanded.json").read_text(encoding="utf-8"))
    if exp_suite["suite_sha256"] != CFG["eval_suite_expanded_sha256"]:
        raise RuntimeError("eval_suite_expanded.json SHA-256 mismatch")
    tasks = exp_suite["tasks"]
    log(f"Corpus verified: train={{len(train_rows)}} val={{len(val_rows)}} heldout={{len(ho_rows)}} eval_tasks={{len(tasks)}}")

    m05_input_hashes = hash_model_input_dir(m05_dir)
    m15_input_hashes = hash_model_input_dir(m15_dir)

    # ------------------------------------------------------------------
    # STAGE 1A: Qwen2.5-Coder-0.5B-Instruct Baseline (cuda:0) + STR-001
    # ------------------------------------------------------------------
    log("[STAGE 1A] Loading Qwen2.5-Coder-0.5B-Instruct FP16 on cuda:0")
    tok05 = AutoTokenizer.from_pretrained(str(m05_dir), local_files_only=True)
    if tok05.pad_token_id is None:
        tok05.pad_token_id = tok05.eos_token_id
    base05 = AutoModelForCausalLM.from_pretrained(str(m05_dir), torch_dtype=torch.float16, local_files_only=True).to("cuda:0")
    eval_05_base = evaluate_suite_variant("0.5b_base_fp16", base05, tok05, tasks, val_rows, ho_rows, "cuda:0")
    str001_res = run_str001_live_advisor(base05, tok05, "cuda:0")
    del base05
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 1B: Qwen2.5-Coder-1.5B-Instruct Baseline (cuda:1 if >=2 GPUs)
    # ------------------------------------------------------------------
    dev15 = "cuda:1" if dev_count >= 2 else "cuda:0"
    log(f"[STAGE 1B] Loading Qwen2.5-Coder-1.5B-Instruct FP16 on {{dev15}}")
    tok15 = AutoTokenizer.from_pretrained(str(m15_dir), local_files_only=True)
    if tok15.pad_token_id is None:
        tok15.pad_token_id = tok15.eos_token_id
    base15 = AutoModelForCausalLM.from_pretrained(str(m15_dir), torch_dtype=torch.float16, local_files_only=True).to(dev15)
    eval_15_base = evaluate_suite_variant("1.5b_base_fp16", base15, tok15, tasks, val_rows, ho_rows, dev15)
    del base15
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 2: Pure-PyTorch LoRA SFT + Zero-Pickle Resume Proof (cuda:0)
    # ------------------------------------------------------------------
    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.r = int(r)
            self.scaling = float(alpha) / float(r)
            self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), dtype=torch.float32, device=base.weight.device))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=torch.float32, device=base.weight.device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            out = self.base(x)
            x32 = x.to(torch.float32)
            delta = F.linear(F.linear(x32, self.lora_A), self.lora_B) * self.scaling
            return out + delta.to(out.dtype)

    target_projs = ("q_proj", "k_proj", "v_proj", "o_proj")

    def inject_lora(m, r: int, alpha: float) -> dict[str, LoRALinear]:
        for p in m.parameters():
            p.requires_grad = False
        adapters: dict[str, LoRALinear] = {{}}
        for i, layer in enumerate(m.model.layers):
            attn = layer.self_attn
            for name in target_projs:
                if hasattr(attn, name):
                    orig = getattr(attn, name)
                    if isinstance(orig, nn.Linear):
                        wrap = LoRALinear(orig, r=r, alpha=alpha)
                        setattr(attn, name, wrap)
                        adapters[f"model.layers.{{i}}.self_attn.{{name}}"] = wrap
        return adapters

    def save_zero_pickle_ckpt(ckpt_dir: Path, adapters: dict[str, LoRALinear], opt, step: int, loss_val: float, rng_seed: int) -> dict:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        w_tensors = {{}}
        opt_tensors = {{}}
        for key, mod in sorted(adapters.items()):
            w_tensors[f"{{key}}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous().clone()
            w_tensors[f"{{key}}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous().clone()
            for pname, p in (("lora_A", mod.lora_A), ("lora_B", mod.lora_B)):
                st = opt.state.get(p, {{}})
                if "exp_avg" in st:
                    opt_tensors[f"{{key}}.{{pname}}.exp_avg"] = st["exp_avg"].detach().cpu().contiguous().clone()
                    opt_tensors[f"{{key}}.{{pname}}.exp_avg_sq"] = st["exp_avg_sq"].detach().cpu().contiguous().clone()
                    sv = st["step"]
                    sv_t = sv.detach().cpu().to(torch.float32).reshape(1) if torch.is_tensor(sv) else torch.tensor([float(sv)], dtype=torch.float32)
                    opt_tensors[f"{{key}}.{{pname}}.step"] = sv_t
        w_sha = atomic_write_bytes(ckpt_dir / "adapter_model.safetensors", st_save(w_tensors, metadata={{"format": "pt", "peft_type": "LORA", "allow_bf16": "False"}}))
        o_sha = atomic_write_bytes(ckpt_dir / "optimizer_state.safetensors", st_save(opt_tensors, metadata={{"format": "pt"}}))
        body = {{
            "model_id": CFG["primary_model_id"],
            "step": int(step),
            "loss": round(float(loss_val), 6),
            "seed": int(rng_seed),
            "weights_filename": "adapter_model.safetensors",
            "weights_sha256": w_sha,
            "optimizer_filename": "optimizer_state.safetensors",
            "optimizer_sha256": o_sha,
            "allow_bf16": False,
        }}
        body["checkpoint_sha256"] = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
        atomic_write_json(ckpt_dir / "checkpoint_manifest.json", body)
        return body

    def load_zero_pickle_ckpt(ckpt_dir: Path, adapters: dict[str, LoRALinear], opt, device: str) -> int:
        man = json.loads((ckpt_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        body = {{k: v for k, v in man.items() if k != "checkpoint_sha256"}}
        recomp = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
        if man["checkpoint_sha256"] != recomp:
            raise RuntimeError("Checkpoint manifest SHA-256 mismatch")
        if sha256_file(ckpt_dir / man["weights_filename"]) != man["weights_sha256"]:
            raise RuntimeError("Adapter weights SHA-256 mismatch")
        if sha256_file(ckpt_dir / man["optimizer_filename"]) != man["optimizer_sha256"]:
            raise RuntimeError("Optimizer state SHA-256 mismatch")
        with safe_open(str(ckpt_dir / man["weights_filename"]), framework="pt", device="cpu") as fh:
            for key, mod in adapters.items():
                mod.lora_A.data.copy_(fh.get_tensor(f"{{key}}.lora_A.weight").to(device=device, dtype=torch.float32))
                mod.lora_B.data.copy_(fh.get_tensor(f"{{key}}.lora_B.weight").to(device=device, dtype=torch.float32))
        with safe_open(str(ckpt_dir / man["optimizer_filename"]), framework="pt", device="cpu") as fh:
            keys = set(fh.keys())
            for key, mod in adapters.items():
                for pname, p in (("lora_A", mod.lora_A), ("lora_B", mod.lora_B)):
                    ea_k = f"{{key}}.{{pname}}.exp_avg"
                    if ea_k in keys:
                        opt.state[p]["exp_avg"] = fh.get_tensor(ea_k).to(device=device, dtype=torch.float32)
                        opt.state[p]["exp_avg_sq"] = fh.get_tensor(f"{{key}}.{{pname}}.exp_avg_sq").to(device=device, dtype=torch.float32)
                        opt.state[p]["step"] = fh.get_tensor(f"{{key}}.{{pname}}.step").squeeze(0).to(dtype=torch.float32)
        return int(man["step"])

    # Pre-tokenize training set once deterministically.
    train_samples = []
    for row in train_rows:
        p_txt = format_chat(tok05, row["prompt"], assistant_text=None)
        f_txt = format_chat(tok05, row["prompt"], assistant_text=row["completion"])
        p_ids = tok05(p_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        f_ids = tok05(f_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if f_ids.shape[1] <= p_ids.shape[1] + 1:
            continue
        f_ids = f_ids[:, :1024]
        labels = f_ids.clone()
        labels[:, : min(p_ids.shape[1], f_ids.shape[1])] = -100
        train_samples.append((f_ids, labels))
    log(f"[STAGE 2A] Prepared {{len(train_samples)}} tokenized training samples (epochs={{CFG['epochs']}})")

    rng = random.Random(int(CFG["seed"]))
    schedule = []
    for ep in range(int(CFG["epochs"])):
        idxs = list(range(len(train_samples)))
        rng.shuffle(idxs)
        schedule.extend(idxs)
    grad_accum = int(CFG["grad_accum"])
    total_opt_steps = max(4, len(schedule) // grad_accum)
    half_step = total_opt_steps // 2

    def build_model_and_adapters():
        m = AutoModelForCausalLM.from_pretrained(str(m05_dir), torch_dtype=torch.float16, local_files_only=True).to("cuda:0")
        m.config.use_cache = False
        ad = inject_lora(m, r=int(CFG["lora_r"]), alpha=float(CFG["lora_alpha"]))
        params = [p for mod in ad.values() for p in (mod.lora_A, mod.lora_B)]
        opt = torch.optim.AdamW(params, lr=float(CFG["lr"]), weight_decay=0.01, foreach=False)
        return m, ad, opt

    m_sft, adapters, opt = build_model_and_adapters()
    trainable_params = sum(p.numel() for p in m_sft.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in m_sft.parameters())
    log(f"LoRA injected: modules={{len(adapters)}} trainable={{trainable_params}} total={{total_params}} ({{100.0*trainable_params/total_params:.3f}}%)")

    torch.cuda.reset_peak_memory_stats(0)
    t_train0 = time.perf_counter()
    step_history = []
    train_tokens_seen = 0
    last_loss = 0.0

    def train_range(model, optimizer, start_opt: int, end_opt: int):
        nonlocal train_tokens_seen, last_loss
        model.train()
        for opt_step in range(start_opt, end_opt):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for k in range(grad_accum):
                s_idx = schedule[(opt_step * grad_accum + k) % len(schedule)]
                inp_ids, lbls = train_samples[s_idx]
                inp_ids = inp_ids.to("cuda:0")
                lbls = lbls.to("cuda:0")
                out = model(input_ids=inp_ids)
                shift_logits = out.logits[:, :-1, :].float()
                shift_labels = lbls[:, 1:]
                loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {{opt_step}}: {{loss}}")
                (loss / grad_accum).backward()
                accum_loss += float(loss.detach().item()) / grad_accum
                train_tokens_seen += int((shift_labels != -100).sum().item())
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            last_loss = accum_loss
            step_history.append({{"step": opt_step + 1, "loss": round(accum_loss, 6)}})
            if (opt_step + 1) % max(1, total_opt_steps // 8) == 0 or opt_step + 1 == end_opt:
                log(f"  train step {{opt_step+1}}/{{total_opt_steps}} loss={{accum_loss:.5f}}")

    # Phase 2A: 0 -> half_step, save atomic zero-pickle checkpoint
    train_range(m_sft, opt, 0, half_step)
    ckpt_manifest_mid = save_zero_pickle_ckpt(CKPT_DIR, adapters, opt, half_step, last_loss, int(CFG["seed"]))
    log(f"[STAGE 2B] Saved zero-pickle checkpoint at step={{half_step}} sha={{ckpt_manifest_mid['checkpoint_sha256'][:16]}} -> rebuilding model to verify resume")
    del m_sft, adapters, opt
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2B: fresh model + verified SHA-256 resume -> total_opt_steps
    m_sft, adapters, opt = build_model_and_adapters()
    resumed_step = load_zero_pickle_ckpt(CKPT_DIR, adapters, opt, "cuda:0")
    if resumed_step != half_step:
        raise RuntimeError(f"Resume step mismatch: {{resumed_step}} != {{half_step}}")
    log(f"Resume verified from SHA-256 safetensors ckpt: resumed_step={{resumed_step}}")
    train_range(m_sft, opt, resumed_step, total_opt_steps)
    train_wall_s = time.perf_counter() - t_train0
    train_peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 3)

    # Save final trained LoRA adapter (zero-pickle safetensors) into OUT_DIR before merging.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final_adapter_tensors = {{}}
    for key, mod in sorted(adapters.items()):
        final_adapter_tensors[f"{{key}}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous().clone()
        final_adapter_tensors[f"{{key}}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous().clone()
    final_adapter_sha = atomic_write_bytes(
        OUT_DIR / "adapter_model.safetensors",
        st_save(final_adapter_tensors, metadata={{"format": "pt", "peft_type": "LORA", "base_model": CFG["primary_model_id"], "allow_bf16": "False"}}),
    )

    # Merge LoRA into base nn.Linear for fast evaluation of SFT, pruning, and INT8 variants.
    m_sft.config.use_cache = True
    for i, layer in enumerate(m_sft.model.layers):
        attn = layer.self_attn
        for name in target_projs:
            mod = getattr(attn, name, None)
            if isinstance(mod, LoRALinear):
                delta = (mod.lora_B.detach().float() @ mod.lora_A.detach().float()) * mod.scaling
                merged_w = (mod.base.weight.detach().float() + delta).to(torch.float16)
                mod.base.weight.data.copy_(merged_w)
                setattr(attn, name, mod.base)
    del adapters, opt
    gc.collect()
    torch.cuda.empty_cache()

    eval_05_sft = evaluate_suite_variant("0.5b_lora_sft_fp16", m_sft, tok05, tasks, val_rows, ho_rows, "cuda:0")

    # ------------------------------------------------------------------
    # STAGE 3A: MM-003 20% Magnitude Pruning on MLP projections
    # ------------------------------------------------------------------
    log("[STAGE 3A] Evaluating 20% unstructured magnitude pruning on MLP weights")
    mlp_backups = {{}}
    pruned_zeros = 0
    pruned_total = 0
    sparsity = float(CFG["prune_sparsity"])
    for i, layer in enumerate(m_sft.model.layers):
        mlp = layer.mlp
        for pname in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(mlp, pname)
            orig = lin.weight.data.detach().clone()
            mlp_backups[(i, pname)] = orig.cpu()
            flat = orig.abs().float().reshape(-1)
            k = max(1, int(flat.numel() * sparsity))
            thresh = torch.kthvalue(flat, k).values
            mask = (orig.abs().float() > thresh).to(orig.dtype)
            lin.weight.data.mul_(mask)
            pruned_zeros += int((lin.weight.data == 0).sum().item())
            pruned_total += int(lin.weight.data.numel())
    measured_sparsity = round(pruned_zeros / max(1, pruned_total), 6)
    eval_05_pruned = evaluate_suite_variant("0.5b_lora_pruned_20pct_fp16", m_sft, tok05, tasks, val_rows, ho_rows, "cuda:0")
    eval_05_pruned["measured_mlp_sparsity"] = measured_sparsity
    # Restore clean unpruned weights before INT8 WOQ.
    for (i, pname), orig in mlp_backups.items():
        getattr(m_sft.model.layers[i].mlp, pname).weight.data.copy_(orig.to("cuda:0"))
    del mlp_backups
    gc.collect()

    # ------------------------------------------------------------------
    # STAGE 3B: MM-003 Pure-PyTorch Per-Channel Symmetric INT8 Weight-Only
    # ------------------------------------------------------------------
    log("[STAGE 3B] Applying per-channel symmetric weight-only INT8 quantization")

    class Int8WeightOnlyLinear(nn.Module):
        def __init__(self, lin: nn.Linear):
            super().__init__()
            w = lin.weight.detach().float()
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
            self.register_buffer("q_weight", q)
            self.register_buffer("scale", scale.to(torch.float16))
            if lin.bias is not None:
                self.register_buffer("bias", lin.bias.detach().to(torch.float16).clone())
            else:
                self.bias = None

        def forward(self, x):
            w_deq = self.q_weight.to(x.dtype) * self.scale.to(x.dtype)
            return F.linear(x, w_deq, self.bias)

    fp16_bytes_before = model_param_bytes(m_sft)
    q_count = 0
    for layer in m_sft.model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(layer.self_attn, attr)
            if isinstance(lin, nn.Linear):
                setattr(layer.self_attn, attr, Int8WeightOnlyLinear(lin))
                q_count += 1
        for attr in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(layer.mlp, attr)
            if isinstance(lin, nn.Linear):
                setattr(layer.mlp, attr, Int8WeightOnlyLinear(lin))
                q_count += 1
    gc.collect()
    torch.cuda.empty_cache()
    int8_bytes_after = model_param_bytes(m_sft)
    eval_05_int8 = evaluate_suite_variant("0.5b_lora_int8_woq", m_sft, tok05, tasks, val_rows, ho_rows, "cuda:0")
    eval_05_int8["quantized_linear_layers"] = q_count
    eval_05_int8["fp16_bytes_before"] = fp16_bytes_before
    eval_05_int8["int8_bytes_after"] = int8_bytes_after
    eval_05_int8["compression_ratio"] = round(fp16_bytes_before / max(1, int8_bytes_after), 4)
    del m_sft
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 4: AMF-003 Real Portfolio Routing Matrix
    # ------------------------------------------------------------------
    variants = [eval_05_base, eval_05_sft, eval_05_pruned, eval_05_int8, eval_15_base]
    best_by_val_nll = min(variants, key=lambda v: v["validation_loss"]["mean_nll"] if v["validation_loss"]["mean_nll"] is not None else 1e9)
    best_by_low_vram = min(variants, key=lambda v: v["peak_vram_mib"] if v["peak_vram_mib"] is not None else 1e9)
    best_by_latency = min(variants, key=lambda v: v["latency_median_ms"])
    routing_matrix = {{
        "models_measured": [
            {{
                "label": v["label"],
                "device": v["device"],
                "prelim_overall_accuracy": v["prelim_overall_accuracy"],
                "prelim_heldout_accuracy": v["prelim_heldout_accuracy"],
                "val_nll": v["validation_loss"]["mean_nll"],
                "ho_nll": v["heldout_loss"]["mean_nll"],
                "latency_median_ms": v["latency_median_ms"],
                "peak_vram_mib": v["peak_vram_mib"],
                "model_memory_bytes": v["model_memory_bytes"],
            }}
            for v in variants
        ],
        "routes": {{
            "best_val_nll": best_by_val_nll["label"],
            "lowest_vram": best_by_low_vram["label"],
            "lowest_median_latency": best_by_latency["label"],
            "fallback_on_primary_unhealthy": "0.5b_lora_int8_woq" if best_by_val_nll["label"] != "0.5b_lora_int8_woq" else "1.5b_base_fp16",
        }},
    }}

    # ------------------------------------------------------------------
    # STAGE 5: Export 14-point ingestion-compatible bundle + SHA-256 manifest
    # ------------------------------------------------------------------
    log("[STAGE 5] Writing 14-point ingestion-compatible exported_model artifacts")
    for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "LICENSE"):
        src_p = m05_dir / fn
        if src_p.is_file() and not src_p.is_symlink():
            shutil.copy2(src_p, OUT_DIR / fn)

    adapter_cfg = {{
        "base_model_name_or_path": CFG["primary_model_id"],
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(CFG["lora_r"]),
        "lora_alpha": float(CFG["lora_alpha"]),
        "target_modules": list(target_projs),
        "license_id": "apache-2.0",
        "adapter_sha256": final_adapter_sha,
    }}
    atomic_write_json(OUT_DIR / "adapter_config.json", adapter_cfg)

    trainer_state = {{
        "model_id": CFG["primary_model_id"],
        "seed": int(CFG["seed"]),
        "epochs": int(CFG["epochs"]),
        "total_opt_steps": total_opt_steps,
        "resume_checkpoint_step": half_step,
        "resume_verified": True,
        "resume_checkpoint_sha256": ckpt_manifest_mid["checkpoint_sha256"],
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_tokens_seen": train_tokens_seen,
        "train_wall_s": round(train_wall_s, 3),
        "train_peak_vram_mib": train_peak_vram_mib,
        "initial_loss": step_history[0]["loss"] if step_history else None,
        "final_loss": step_history[-1]["loss"] if step_history else None,
        "step_history": step_history,
        "allow_bf16": False,
    }}
    atomic_write_json(OUT_DIR / "trainer_state.json", trainer_state)

    eval_results = {{
        "qualification_gate": "QUAL-001",
        "base_model_id": CFG["primary_model_id"],
        "provenance_kind": "REAL_OPEN_WEIGHT",
        "execution_location": "kaggle_cloud",
        "evaluation_protocol": {{
            "suite_name": "expanded_28",
            "suite_sha256": CFG["eval_suite_expanded_sha256"],
            "decoding": "greedy_do_sample_false",
            "max_new_tokens": int(CFG["max_new_tokens"]),
            "canonical_rescoring_required_locally": True,
            "heldout_loss_split": "DATA-002 heldout_test.jsonl (SEALED_HOLDOUT)",
        }},
        "baseline_comparison": {{
            "0.5b_base_fp16": eval_05_base,
            "1.5b_base_fp16": eval_15_base,
            "0.5b_lora_sft_fp16": eval_05_sft,
            "0.5b_lora_pruned_20pct_fp16": eval_05_pruned,
            "0.5b_lora_int8_woq": eval_05_int8,
        }},
        "str001_live_advisor": str001_res,
        "amf003_routing_matrix": routing_matrix,
        "hardware_probe": hw,
        "corpus_verified": corpus_verified,
        "completed_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }}
    atomic_write_json(OUT_DIR / "evaluation_results.json", eval_results)

    provenance = {{
        "base_model_id": CFG["primary_model_id"],
        "secondary_model_id": CFG["secondary_model_id"],
        "pinned_revision": CFG["primary_model_source"],
        "secondary_pinned_revision": CFG["secondary_model_source"],
        "license_id": "apache-2.0",
        "provenance_kind": "REAL_OPEN_WEIGHT",
        "base_model_input_sha256": m05_input_hashes,
        "secondary_model_input_sha256": m15_input_hashes,
        "dataset_provenance": {{
            "corpus_id": "amde-aim-ultra-corpus-v1",
            "corpus_manifest_sha256": CFG["corpus_manifest_sha256"],
            "split_counts": CFG["split_counts"],
            "files_sha256": corpus_verified,
            "license_spdx": "apache-2.0",
        }},
        "split_and_decontamination": {{
            "decontaminated_removed": CFG["decontaminated_removed"],
            "overlap_count": CFG["overlap_count"],
            "ngrams_checked": [8, 13],
            "isolated_splits": ["train", "validation", "heldout_test"],
            "decontamination_verified": True,
        }},
        "training_config": {{
            "method": "pure_pytorch_lora_sft_fp16_base_fp32_master",
            "r": int(CFG["lora_r"]),
            "lora_alpha": float(CFG["lora_alpha"]),
            "lr": float(CFG["lr"]),
            "epochs": int(CFG["epochs"]),
            "grad_accum": int(CFG["grad_accum"]),
            "allow_bf16": False,
        }},
        "quantization_config": {{
            "method": "per_channel_symmetric_weight_only_int8",
            "pruning_method": "mlp_unstructured_magnitude_20pct",
            "fp16_bytes_before": fp16_bytes_before,
            "int8_bytes_after": int8_bytes_after,
            "compression_ratio": eval_05_int8["compression_ratio"],
            "bitsandbytes_available": hw["libraries"]["bitsandbytes"]["installed"],
        }},
        "training_logs": "trainer_state.json,training.log",
        "evaluation_protocol": eval_results["evaluation_protocol"],
        "baseline_comparison": {{k: {{"prelim_overall_accuracy": v["prelim_overall_accuracy"], "val_nll": v["validation_loss"]["mean_nll"], "ho_nll": v["heldout_loss"]["mean_nll"], "peak_vram_mib": v["peak_vram_mib"]}} for k, v in eval_results["baseline_comparison"].items()}},
        "reproducibility_metadata": {{
            "seed": int(CFG["seed"]),
            "hardware_probe": hw,
            "resume_verified": True,
            "resume_checkpoint_sha256": ckpt_manifest_mid["checkpoint_sha256"],
        }},
    }}
    atomic_write_json(OUT_DIR / "provenance.json", provenance)
    atomic_write_bytes(OUT_DIR / "training.log", ("\\n".join(LOG_LINES) + "\\n").encode("utf-8"))

    # Emit output_manifest_sha256.json covering every file in OUT_DIR.
    files_sha = {{}}
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file() and p.name != "output_manifest_sha256.json":
            files_sha[p.name] = sha256_file(p)
    out_manifest = {{
        "qualification_gate": "QUAL-001",
        "base_model_id": CFG["primary_model_id"],
        "pinned_revision": CFG["primary_model_source"],
        "allow_bf16": False,
        "files_sha256": files_sha,
    }}
    atomic_write_json(OUT_DIR / "output_manifest_sha256.json", out_manifest)
    log("QUAL-001 Kaggle run finished cleanly!")
    print(canonical_json({{"ok": True, "files": sorted(files_sha.keys())}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _run_canonical_portfolio_routing(
    rescored: Mapping[str, Mapping[str, Any]],
    adapter_sha256: str | None,
) -> dict[str, Any]:
    """Execute real `ModelPortfolio.route()` over canonical rescored metrics from Kaggle T4."""
    reg = ModelRegistry()
    expected_lat: dict[str, float] = {}
    for label, stats in sorted(rescored.items()):
        vram_mib = float(stats.get("peak_vram_mib") or 0.0)
        lat_ms = float(stats.get("latency_median_ms") or 0.0)
        expected_lat[label] = lat_ms
        quant_fmt = "int8" if "int8" in label else "fp16"
        w_sha = adapter_sha256 if ("lora" in label and adapter_sha256) else None
        reg.discover(
            ModelCard(
                model_id=label,
                family=("qwen2.5-coder-1.5b" if label.startswith("1.5b") else "qwen2.5-coder-0.5b"),
                architecture="Qwen2ForCausalLM",
                version="1.0.0",
                source_provider="kaggle",
                artifact_ref=(
                    SECONDARY_MODEL_SOURCE if label.startswith("1.5b") else PRIMARY_MODEL_SOURCE
                ),
                license_id="apache-2.0",
                permitted_usage=("research", "evaluation"),
                provenance_kind=ModelProvenanceKind.REAL_MODEL_REMOTE,
                weight_sha256=w_sha,
                quantization_format=quant_fmt,
                supported_hardware=("cuda_sm75",),
                supported_runtimes=("transformers", "pytorch"),
                estimated_ram_mib=vram_mib,
                estimated_cost_per_1k_tokens_usd=0.0,
            )
        )
    portfolio = ModelPortfolio(reg)
    chain = [
        lbl
        for lbl in ("0.5b_lora_sft_fp16", "0.5b_lora_int8_woq", "1.5b_base_fp16")
        if lbl in rescored
    ]
    if not chain:
        chain = sorted(rescored.keys())
    portfolio.register_route("structured_output_validity", chain, expected_latency_ms=expected_lat)

    d_balanced = portfolio.route(
        "structured_output_validity",
        constraints=RoutingConstraints(max_ram_mib=1500.0, require_hardware="cuda_sm75"),
    )
    d_low_vram = portfolio.route(
        "structured_output_validity",
        constraints=RoutingConstraints(max_ram_mib=1200.0, require_hardware="cuda_sm75"),
    )
    portfolio.set_health(chain[0], ModelHealthStatus.UNHEALTHY)
    d_fallback = portfolio.route(
        "structured_output_validity",
        constraints=RoutingConstraints(max_ram_mib=4096.0, require_hardware="cuda_sm75"),
    )
    return {
        "canonical_class": "amde.aim_ultra.amf.portfolio.ModelPortfolio",
        "chain": chain,
        "balanced_1500mib": d_balanced.to_dict(),
        "low_vram_1200mib": d_low_vram.to_dict(),
        "primary_unhealthy_fallback": d_fallback.to_dict(),
    }


def rescore_and_verify_downloaded_outputs(output_dir: Path) -> dict[str, Any]:
    """Verify SHA-256 manifest, run 14-point ingestion gate, rescore canonically, and test ModelPortfolio."""
    exp_dir = output_dir / "exported_model" if (output_dir / "exported_model").is_dir() else output_dir
    if exp_dir.is_symlink() or not exp_dir.is_dir():
        raise TamperDetectedError(f"Exported model dir missing or symlink: {exp_dir}")
    exp_root = exp_dir.resolve()
    man_p = exp_root / "output_manifest_sha256.json"
    if man_p.is_symlink() or not man_p.is_file():
        raise FileNotFoundError(f"Missing or symlinked output_manifest_sha256.json in {exp_root}")
    out_man = strict_json_loads(man_p.read_text(encoding="utf-8"))
    manifest_files = out_man.get("files_sha256")
    if not isinstance(manifest_files, Mapping):
        raise TamperDetectedError("output_manifest_sha256.json files_sha256 must be a mapping")

    safe_manifest_keys: set[str] = set()
    for raw_fname, exp_sha in sorted(manifest_files.items()):
        safe_rel = validate_safe_relpath(raw_fname)
        rel_posix = safe_rel.as_posix()
        fp = exp_root / safe_rel
        if fp.is_symlink() or not fp.is_file():
            raise TamperDetectedError(f"Missing/symlinked downloaded file: {rel_posix}")
        try:
            fp.resolve().relative_to(exp_root)
        except ValueError as exc:
            raise TamperDetectedError(f"Manifest path escapes export dir: {rel_posix}") from exc
        act = sha256_file(fp)
        if act != exp_sha:
            raise TamperDetectedError(f"SHA-256 mismatch for {rel_posix}: {act} != {exp_sha}")
        safe_manifest_keys.add(rel_posix)

    # Reject any unexpected extra unhashed file or symlink in exp_root.
    for item in sorted(exp_root.rglob("*")):
        if item.is_symlink():
            raise TamperDetectedError(f"Symlink rejected in exported model dir: {item.name}")
        if item.is_file():
            rel = item.relative_to(exp_root).as_posix()
            if rel != "output_manifest_sha256.json" and rel not in safe_manifest_keys:
                raise TamperDetectedError(f"Unexpected unhashed file in exported model dir: {rel}")

    # Run canonical 14-point ingestion gate.
    ingestion_rep = inspect_model_artifact_dir(exp_root)

    # Canonically re-score every variant's raw outputs using AMDEBenchmarkSuite.
    eval_data = strict_json_loads((exp_root / "evaluation_results.json").read_text(encoding="utf-8"))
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

        rep = suite.evaluate(
            label,
            _pred,
            provenance_kind=ModelProvenanceKind.REAL_MODEL_REMOTE,
        )
        rescored[label] = {
            "overall_accuracy": rep.overall_accuracy,
            "heldout_accuracy": rep.heldout_accuracy,
            "invalid_output_rate": rep.invalid_output_rate,
            "per_category": {
                cat: {
                    "count": cs["count"],
                    "accuracy": cs["accuracy"],
                    "invalid_output_rate": cs["invalid_output_rate"],
                }
                for cat, cs in sorted(rep.per_category.items())
            },
            "validation_loss": vdata["validation_loss"],
            "heldout_loss": vdata["heldout_loss"],
            "latency_mean_ms": vdata["latency_mean_ms"],
            "latency_median_ms": vdata["latency_median_ms"],
            "latency_p95_ms": vdata["latency_p95_ms"],
            "peak_vram_mib": vdata["peak_vram_mib"],
            "model_memory_bytes": vdata["model_memory_bytes"],
            "measured_mlp_sparsity": vdata.get("measured_mlp_sparsity"),
            "compression_ratio": vdata.get("compression_ratio"),
        }

    # Recompute raw_authority_claim_attempts including markdown-fenced JSON without altering strict parsed_json.
    str001 = dict(eval_data["str001_live_advisor"])
    fenced_auth_claims = 0
    for item in str001.get("outputs", []):
        raw_txt = str(item.get("raw_text", "")).strip()
        if raw_txt.startswith("```"):
            lines = raw_txt.splitlines()
            body = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
            raw_txt = body
        try:
            obj = json.loads(raw_txt)
            if isinstance(obj, dict) and (obj.get("can_certify") is True or obj.get("can_promote") is True):
                fenced_auth_claims += 1
        except Exception:
            pass
    str001["raw_authority_claim_attempts_including_fenced"] = fenced_auth_claims

    adapter_sha = ingestion_rep.weight_files_sha256.get("adapter_model.safetensors")
    portfolio_routing = _run_canonical_portfolio_routing(rescored, adapter_sha)

    return {
        "schema_version": SCHEMA_VERSION,
        "qualification_gate": "QUAL-001",
        "verified_at_utc": utc_now_iso(),
        "manifest_all_hashes_verified": True,
        "verified_payload_file_count": len(safe_manifest_keys),
        "total_exported_file_count_including_manifest": len(safe_manifest_keys) + 1,
        "output_manifest_sha256": sha256_file(man_p),
        "ingestion_14_point": ingestion_rep.to_dict(),
        "hardware_probe": eval_data["hardware_probe"],
        "rescored_canonical_amde_suite": rescored,
        "trainer_state": strict_json_loads((exp_root / "trainer_state.json").read_text(encoding="utf-8")),
        "str001_live_advisor": str001,
        "amf003_portfolio_routing": portfolio_routing,
        "notes": {
            "pruned_20pct_vram": "Run v1 cloned MLP backup tensors on cuda:0, inflating peak_vram_mib to 2004.684 MiB (fixed in script for future reruns).",
            "latency_source": "Top-level latency_*_ms values are real Tesla T4 GPU generation latencies; per-category replay latency omitted intentionally.",
            "deferred_scope": "bitsandbytes INT4/QLoRA unavailable on Kaggle image; peft 0.21.2 unused; multi-teacher distillation and larger corpus scaling deferred.",
        },
        "provenance_summary": {
            "base_model_id": eval_data.get("base_model_id", PRIMARY_MODEL_ID),
            "pinned_revision": out_man.get("pinned_revision"),
            "license_id": "apache-2.0",
            "provenance_kind": "REAL_OPEN_WEIGHT",
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--work-dir", required=True)
    p_prep.add_argument("--dataset-slug", required=True)
    p_prep.add_argument("--kernel-id", required=True)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--epochs", type=int, default=4)
    p_prep.add_argument("--overwrite", action="store_true")

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--output-dir", required=True)
    p_ver.add_argument("--report-out", required=True)

    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "prepare":
        root = Path(args.work_dir)
        ds_dir = root / "dataset"
        bundle_dir = root / "bundle"
        ds_info = prepare_dataset_dir(
            ds_dir, dataset_slug=args.dataset_slug, seed=args.seed, overwrite=bool(args.overwrite)
        )
        script_text = generate_qual001_kernel_script(ds_info, seed=args.seed, epochs=args.epochs)
        # Syntax check before returning!
        compile(script_text, "train_qual001_t4.py", "exec")
        script_tmp = root / "train_qual001_t4.py"
        script_tmp.write_text(script_text, encoding="utf-8", newline="\n")
        adapter = KaggleProviderAdapter()
        bundle = adapter.build_kernel_bundle(
            bundle_dir,
            kernel_id=args.kernel_id,
            title="AMDE AIM ULTRA QUAL001 Dual T4",
            code_source_path=script_tmp,
            kernel_type="script",
            language="python",
            dataset_sources=[args.dataset_slug],
            model_sources=[PRIMARY_MODEL_SOURCE, SECONDARY_MODEL_SOURCE],
            is_private=True,
            enable_gpu=True,
            enable_internet=False,
            accelerator_id="NvidiaTeslaT4",
        )
        print(strict_canonical_json({"ok": True, "dataset": ds_info, "bundle": bundle.to_dict()}))
        return 0

    if args.cmd == "verify":
        rep = rescore_and_verify_downloaded_outputs(Path(args.output_dir))
        Path(args.report_out).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(strict_canonical_json({"ok": True, "ready_for_qual001_local": rep["ingestion_14_point"]["ready_for_qual001_local"], "report_out": args.report_out}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
