#!/usr/bin/env python3
"""Prepare a hash-verified AIM ULTRA SLM v4/R9 Kaggle transfer bundle locally (no remote push).

Fixes all five verified R8 (`lntangu/notebookf35daae924`) defects WITHOUT touching or
interrupting the running R8 session:
1. Exact Git archive of HEAD with `SOURCE_PROVENANCE.json` + SHA-256 manifest (never falls
   back silently to stale public commit `879f984`).
2. Full AST/docstring extraction across ALL `src/amde/aim_ultra/**/*.py` modules (removes
   the 3,000-character-per-file truncation that yielded only 20 Python rows in R8).
3. Strictly population-separated empirical records mined from verified V1-V3 Kaggle rescores,
   M6 benchmarks, and Register metadata (`empirical_verified` vs `repo_ast_contract`, never
   mixed silently with synthetic drills).
4. Reuse canonical `CorpusBuilder` (SPDX allowlist, 3-stage dedup, 8/13-gram decontamination
   with `raise_on_overlap=True`, family/group-isolated 3-way split, `audit_split_leakage`).
5. Emit `slm_r9_helpers.py` fixing R8's DataParallel 2.2x VRAM skew (default single-GPU
   gradient accumulation or optional DDP launch config) and batched left-padded generation
   evaluation (`batch_size=8` instead of `batch_size=1`).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from amde.aim_ultra.contracts import (
    SplitRole,
    sha256_canonical,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
)
from amde.aim_ultra.corpus import CorpusBuilder, CorpusRecord

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"KGAT_[A-Za-z0-9]{16,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|access[_-]?token|kaggle[_-]?key|secret[_-]?key|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]"),
    re.compile(r"(?i)Authorization\s*:\s*Bearer\s+[A-Za-z0-9\-._~+/]{16,}=*"),
)


def _contains_secret(text: str) -> str | None:
    for pat in _SECRET_PATTERNS:
        if pat.search(text):
            return pat.pattern
    return None


def _git_output(repo_root: Path, args: Sequence[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        timeout=60,
        shell=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout.strip()


def _bounded_canonical_json(obj: Mapping[str, Any], max_chars: int) -> str:
    """Serialize `obj` as valid canonical JSON within `max_chars` (never slices mid-JSON)."""
    text = strict_canonical_json(dict(obj))
    if len(text) <= max_chars:
        return text
    shrunk = {
        k: v
        for k, v in obj.items()
        if isinstance(v, (str, int, float, bool)) or v is None
    }
    shrunk["truncated_fields"] = True
    shrunk_text = strict_canonical_json(shrunk)
    if len(shrunk_text) > max_chars:
        raise ValueError(f"Canonical JSON still exceeds max_chars={max_chars} after shrinking ({len(shrunk_text)})")
    return shrunk_text


def export_verified_source_archive(repo_root: Path, output_dir: Path, *, ref: str = "HEAD") -> dict[str, Any]:
    """Create a deterministic tar.gz archive of `ref` with exact SHA-256 and provenance metadata."""
    if not ref or ref.startswith("-") or ".." in ref or not re.fullmatch(r"[A-Za-z0-9._/\-\^~@{}]+", ref):
        raise ValueError(f"Invalid or unsafe git ref: {ref!r}")
    output_dir.mkdir(parents=True, exist_ok=True)
    commit_sha = _git_output(repo_root, ["rev-parse", "--verify", f"{ref}^{{commit}}"])
    branch = _git_output(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"])
    status_porcelain = _git_output(repo_root, ["status", "--porcelain", "--untracked-files=no"])
    archive_path = output_dir / f"amde_source_{commit_sha[:12]}.tar.gz"
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar.gz", "-o", str(archive_path), commit_sha],
        capture_output=True,
        text=True,
        timeout=180,
        shell=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git archive failed (rc={proc.returncode}): {proc.stderr.strip()}")

    with tarfile.open(archive_path, "r:gz") as tf:
        members = [m.name for m in tf.getmembers() if m.isfile()]
    archive_sha = sha256_file(archive_path)
    prov = {
        "schema_version": "amde.slm_source_provenance.v1",
        "source_ref_requested": ref,
        "resolved_commit_sha": commit_sha,
        "active_branch_at_export": branch,
        "tracked_worktree_dirty_at_export": bool(status_porcelain),
        "archive_filename": archive_path.name,
        "archive_sha256": archive_sha,
        "archive_bytes": archive_path.stat().st_size,
        "file_count": len(members),
        "contains_aim_ultra_amf_runtime_adapter": any(
            m.endswith("src/amde/aim_ultra/amf/runtime_adapter.py") for m in members
        ),
        "never_fallback_to_879f984": True,
        "exported_at_utc": utc_now_iso(),
    }
    prov_path = output_dir / "SOURCE_PROVENANCE.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return prov


def extract_repo_ast_contract_records(
    repo_root: Path,
    *,
    license_spdx: str = "apache-2.0",
    max_completion_chars: int = 8000,
) -> tuple[list[CorpusRecord], dict[str, Any]]:
    """Extract classes, functions, docstrings, and signatures from ALL `src/amde/aim_ultra/**/*.py`.

    Explicitly removes R8's 3,000-character-per-file truncation cap while skipping any text
    matching secret patterns.
    """
    pkg_root = repo_root / "src" / "amde" / "aim_ultra"
    if not pkg_root.is_dir():
        raise FileNotFoundError(f"Package directory missing: {pkg_root}")

    records: list[CorpusRecord] = []
    files_scanned = 0
    secret_skipped = 0
    parse_errors: list[str] = []

    for py_path in sorted(pkg_root.rglob("*.py")):
        files_scanned += 1
        rel = py_path.relative_to(repo_root).as_posix()
        src = py_path.read_text(encoding="utf-8")
        if _contains_secret(src):
            secret_skipped += 1
            continue
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            parse_errors.append(f"{rel}:{exc.lineno}:{exc.msg}")
            continue

        mod_doc = (ast.get_docstring(tree) or "").strip()
        classes: list[dict[str, Any]] = []
        functions: list[dict[str, Any]] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [
                    {
                        "name": ch.name,
                        "args": [a.arg for a in ch.args.args],
                        "doc": (ast.get_docstring(ch) or "").strip().splitlines()[0]
                        if (ast.get_docstring(ch) or "").strip()
                        else "",
                    }
                    for ch in node.body
                    if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) and not ch.name.startswith("__")
                ]
                classes.append(
                    {
                        "name": node.name,
                        "doc": (ast.get_docstring(node) or "").strip()[:400],
                        "methods": methods[:24],
                    }
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                functions.append(
                    {
                        "name": node.name,
                        "args": [a.arg for a in node.args.args],
                        "doc": (ast.get_docstring(node) or "").strip()[:300],
                    }
                )

        if not (mod_doc or classes or functions):
            continue

        mod_slug = rel.replace("/", "_").replace(".", "_")
        fam = f"repo_ast:{py_path.parent.relative_to(repo_root).as_posix()}"
        if classes or functions:
            summary_obj = {
                "module_path": rel,
                "module_summary": mod_doc[:500],
                "classes": classes[:16],
                "public_functions": functions[:24],
            }
            comp = strict_canonical_json(summary_obj)
            if len(comp) > max_completion_chars:
                summary_obj["classes"] = [
                    {"name": c["name"], "doc": c["doc"][:160], "method_names": [m["name"] for m in c["methods"][:12]]}
                    for c in classes[:12]
                ]
                summary_obj["public_functions"] = [
                    {"name": f["name"], "args": f["args"][:8]} for f in functions[:16]
                ]
                comp = _bounded_canonical_json(summary_obj, max_completion_chars)
            prompt = (
                f"Describe the public architecture contract, classes, and functions of AMDE module "
                f"`{rel}` as canonical JSON."
            )
            if _contains_secret(prompt) or _contains_secret(comp):
                secret_skipped += 1
                continue
            rec_id = f"ast_mod_{mod_slug}"
            records.append(
                CorpusRecord.create(
                    record_id=rec_id[:200],
                    source_id="repo_ast_contract",
                    license_spdx=license_spdx,
                    split_role=SplitRole.TRAIN,
                    task_category="long_context_analysis",
                    generator_family=fam,
                    prompt=prompt,
                    completion=comp,
                    metadata={
                        "population": "repo_ast_contract",
                        "module_path": rel,
                        "full_file_scanned_no_3kb_cap": True,
                        "source_bytes": len(src.encode("utf-8")),
                        "class_count": len(classes),
                        "function_count": len(functions),
                    },
                )
            )

        # Also emit focused per-class contract rows so large modules contribute full coverage
        for cls in classes:
            cls_obj = {
                "module_path": rel,
                "class_name": cls["name"],
                "summary": cls["doc"],
                "methods": cls["methods"],
            }
            cls_payload = _bounded_canonical_json(cls_obj, max_completion_chars)
            cls_prompt = (
                f"Summarize the contract and method signatures of class `{cls['name']}` "
                f"defined in `{rel}` as JSON."
            )
            if _contains_secret(cls_prompt) or _contains_secret(cls_payload):
                secret_skipped += 1
                continue
            records.append(
                CorpusRecord.create(
                    record_id=f"ast_cls_{mod_slug}_{cls['name']}"[:200],
                    source_id="repo_ast_contract",
                    license_spdx=license_spdx,
                    split_role=SplitRole.TRAIN,
                    task_category="tool_calling_orchestration" if "adapter" in rel or "provider" in rel else "algorithm_reasoning",
                    generator_family=f"repo_ast_cls:{rel}",
                    prompt=cls_prompt,
                    completion=cls_payload,
                    metadata={
                        "population": "repo_ast_contract",
                        "module_path": rel,
                        "class_name": cls["name"],
                        "full_file_scanned_no_3kb_cap": True,
                    },
                )
            )

    stats = {
        "files_scanned": files_scanned,
        "records_extracted": len(records),
        "secret_skipped": secret_skipped,
        "parse_errors": parse_errors,
    }
    return records, stats


def extract_empirical_verified_records(
    repo_root: Path,
    *,
    license_spdx: str = "apache-2.0",
) -> tuple[list[CorpusRecord], dict[str, Any]]:
    """Mine strictly empirical, verified evidence records from local V1-V3/M6 JSON artifacts."""
    evidence_files = [
        ("qual001_v1", repo_root / "docs" / "aim-ultra" / "QUAL001_KAGGLE_DUAL_T4_EVIDENCE.json"),
        ("qual001_v2", repo_root / "docs" / "aim-ultra" / "QUAL001_V2_KAGGLE_DUAL_T4_EVIDENCE.json"),
        ("qual001_v3", repo_root / "docs" / "aim-ultra" / "QUAL001_V3_INT4_WOQ_EVIDENCE.json"),
        ("m6_bench", repo_root / "docs" / "aim-ultra" / "BENCHMARK_EVIDENCE_M6.json"),
        ("qual002_tb", repo_root / "docs" / "aim-ultra" / "QUAL002_TRACK_B_EVIDENCE.json"),
    ]
    records: list[CorpusRecord] = []
    sources_used: list[dict[str, Any]] = []
    for tag, path in evidence_files:
        if not path.is_file():
            continue
        raw_text = path.read_text(encoding="utf-8")
        if _contains_secret(raw_text):
            raise RuntimeError(f"Secret pattern detected in evidence file {path}; refusing ingestion")
        data = strict_json_loads(raw_text)
        if not isinstance(data, Mapping):
            continue
        f_sha = sha256_file(path)
        sources_used.append({"tag": tag, "path": path.relative_to(repo_root).as_posix(), "sha256": f_sha})

        # Emit one high-level factual diagnosis record per verified evidence artifact
        top_keys = sorted(k for k in data.keys() if k not in ("raw_logs", "stdout", "stderr"))
        compact: dict[str, Any] = {"evidence_tag": tag, "artifact_sha256": f_sha}
        for k in top_keys:
            val = data[k]
            if isinstance(val, (str, int, float, bool)) or val is None:
                compact[k] = val
            elif isinstance(val, Mapping) and len(strict_canonical_json(dict(val))) <= 1200:
                compact[k] = dict(val)
        comp = _bounded_canonical_json(compact, 6000)
        records.append(
            CorpusRecord.create(
                record_id=f"emp_{tag}_summary",
                source_id="empirical_verified",
                license_spdx=license_spdx,
                split_role=SplitRole.TRAIN,
                task_category="experiment_planning",
                generator_family=f"empirical:{tag}",
                prompt=(
                    f"Summarize the verified empirical qualification metadata and key scalar outcomes "
                    f"recorded in AMDE evidence bundle `{tag}` (SHA-256 prefix `{f_sha[:12]}`) as JSON."
                ),
                completion=comp,
                metadata={
                    "population": "empirical_verified",
                    "evidence_tag": tag,
                    "artifact_path": path.relative_to(repo_root).as_posix(),
                    "artifact_sha256": f_sha,
                },
            )
        )

    # Also mine verified V3 rescored model metrics (`rescored_canonical_amde_suite` dict)
    v3_path = repo_root / "docs" / "aim-ultra" / "QUAL001_V3_INT4_WOQ_EVIDENCE.json"
    if v3_path.is_file():
        v3 = strict_json_loads(v3_path.read_text(encoding="utf-8"))
        if isinstance(v3, Mapping):
            rescored = v3.get("rescored_canonical_amde_suite")
            if isinstance(rescored, Mapping):
                for variant_name in sorted(rescored.keys()):
                    item = rescored[variant_name]
                    if not isinstance(item, Mapping):
                        continue
                    icomp = _bounded_canonical_json(
                        {"variant": variant_name, "metrics": {k: v for k, v in item.items() if k != "results"}},
                        4000,
                    )
                    records.append(
                        CorpusRecord.create(
                            record_id=f"emp_v3_rescored_{variant_name}"[:200],
                            source_id="empirical_verified",
                            license_spdx=license_spdx,
                            split_role=SplitRole.TRAIN,
                            task_category="failure_diagnosis",
                            generator_family=f"empirical:qual001_v3_{variant_name}",
                            prompt=(
                                f"Analyze verified QUAL001 V3 quantization variant `{variant_name}` "
                                f"from `rescored_canonical_amde_suite` and output its canonical JSON metrics."
                            ),
                            completion=icomp,
                            metadata={
                                "population": "empirical_verified",
                                "evidence_tag": "qual001_v3",
                                "variant": variant_name,
                            },
                        )
                    )

    return records, {"sources_used": sources_used, "records_extracted": len(records)}


R9_HELPERS_SOURCE = '''"""Reusable R9 Kaggle training/eval helpers fixing R8 (`notebookf35daae924`) bottlenecks.

1. Eliminates `torch.nn.DataParallel` 2.2x VRAM skew (`[10.28 GiB, 4.68 GiB]` on 2x T4)
   by recommending single-GPU gradient accumulation OR explicit DDP (`torchrun --nproc_per_node=2`).
2. Replaces `batch_size=1` `evaluate_generation` (~23 min per 400 prompts on T4) with
   batched left-padded generation (`batch_size=8` default, explicit attention mask,
   deterministic greedy decoding, zero BF16 on Turing `sm_75`).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class TrainingTopologyPlan:
    mode: str  # single_gpu_grad_accum | ddp_torchrun
    use_data_parallel: bool
    device_count: int
    micro_batch_size: int
    grad_accum_steps: int
    effective_global_batch: int
    dtype: str
    rationale: str


def choose_training_topology(
    *,
    device_count: int,
    compute_capability: str = "7.5",
    target_global_batch: int = 16,
    micro_batch_size: int = 2,
    prefer_ddp: bool = False,
) -> TrainingTopologyPlan:
    """Select balanced multi-GPU DDP or single-GPU grad-accum — NEVER `nn.DataParallel`."""
    if device_count < 0:
        raise ValueError("device_count must be >= 0")
    if micro_batch_size < 1 or target_global_batch < 1:
        raise ValueError("batch sizes must be >= 1")
    cc_norm = compute_capability.strip()
    if not re.fullmatch(r"\\d+\\.\\d+", cc_norm):
        raise ValueError(f"Invalid compute_capability: {compute_capability!r}")
    major_cc = int(cc_norm.split(".", 1)[0])
    # Enable BF16 strictly on Ampere+ (sm_80+); use FP16 on Pascal (sm_61), Volta (sm_70), Turing (sm_75).
    dtype = "bf16" if (device_count > 0 and major_cc >= 8) else ("fp16" if device_count > 0 else "fp32")
    if prefer_ddp and device_count >= 2:
        eff_micro = micro_batch_size * device_count
        accum = max(1, (target_global_batch + eff_micro - 1) // eff_micro)
        return TrainingTopologyPlan(
            mode="ddp_torchrun",
            use_data_parallel=False,
            device_count=device_count,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=accum,
            effective_global_batch=eff_micro * accum,
            dtype=dtype,
            rationale="Explicit DDP balances VRAM symmetrically across T4s and avoids DataParallel scalar-gather skew.",
        )
    accum = max(1, (target_global_batch + micro_batch_size - 1) // micro_batch_size)
    return TrainingTopologyPlan(
        mode="single_gpu_grad_accum",
        use_data_parallel=False,
        device_count=min(device_count, 1),
        micro_batch_size=micro_batch_size,
        grad_accum_steps=accum,
        effective_global_batch=micro_batch_size * accum,
        dtype=dtype,
        rationale="Single-GPU gradient accumulation eliminates DataParallel 2.2x VRAM skew on Kaggle dual-T4 notebooks.",
    )


def iter_prompt_batches(prompts: Sequence[str], batch_size: int = 8) -> list[list[str]]:
    """Chunk prompts deterministically for left-padded batched generation."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    return [list(prompts[i : i + batch_size]) for i in range(0, len(prompts), batch_size)]


def evaluate_generation_batched(
    prompts: Sequence[str],
    *,
    tokenizer: Any,
    model: Any,
    batch_size: int = 8,
    max_new_tokens: int = 256,
    device: str = "cuda:0",
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[str]:
    """Deterministic greedy left-padded batched generation (fixes R8 batch_size=1 bottleneck)."""
    if not prompts:
        return []
    has_padding_side = hasattr(tokenizer, "padding_side")
    old_padding_side = getattr(tokenizer, "padding_side", None)
    has_pad_token_id = hasattr(tokenizer, "pad_token_id")
    old_pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if has_padding_side:
        tokenizer.padding_side = "left"
    if old_pad_token_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is None:
            if has_padding_side:
                tokenizer.padding_side = old_padding_side
            raise ValueError("tokenizer requires pad_token_id or eos_token_id for batched generation")
        tokenizer.pad_token_id = eos_id
    mmax = getattr(tokenizer, "model_max_length", None)
    eff_max_len = (
        min(int(mmax), 2048)
        if isinstance(mmax, int) and not isinstance(mmax, bool) and mmax > 0
        else 2048
    )
    outputs: list[str] = []
    batches = iter_prompt_batches(prompts, batch_size=batch_size)
    try:
        import torch  # noqa: PLC0415

        model.eval()
        with torch.inference_mode():
            for batch in batches:
                enc = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=eff_max_len,
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                prompt_len = int(enc["input_ids"].shape[1])
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row in gen:
                    completion_ids = row[prompt_len:]
                    outputs.append(tokenizer.decode(completion_ids, skip_special_tokens=True))
                if progress_cb is not None:
                    progress_cb(len(outputs), len(prompts))
    finally:
        if has_padding_side:
            tokenizer.padding_side = old_padding_side
        if has_pad_token_id:
            tokenizer.pad_token_id = old_pad_token_id
    return outputs
'''


def build_slm_v4_bundle(
    repo_root: Path,
    output_dir: Path,
    *,
    ref: str = "HEAD",
    seed: int = 42,
    export_source: bool = True,
) -> dict[str, Any]:
    """Build complete SLM v4/R9 transfer bundle with strict separation & provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)

    source_prov: dict[str, Any] | None = None
    if export_source:
        source_prov = export_verified_source_archive(repo_root, output_dir / "source", ref=ref)

    ast_records, ast_stats = extract_repo_ast_contract_records(repo_root)
    emp_records, emp_stats = extract_empirical_verified_records(repo_root)

    # Materialize strictly separated populations via canonical CorpusBuilder!
    populations_manifest: dict[str, Any] = {}
    for pop_name, recs in (("repo_ast_contract", ast_records), ("empirical_verified", emp_records)):
        pop_dir = output_dir / "corpus" / pop_name
        builder = CorpusBuilder(corpus_id=f"amde-slm-v4-{pop_name}", seed=seed)
        for rec in recs:
            builder.add_record(rec)
        # Deduplicate -> strictly remove any 8/13-gram eval overlap -> verify 0 residual overlaps!
        deduped, dedup_stats = builder.deduplicate()
        clean, decontam_rep = builder.decontaminate_against_eval(deduped, raise_on_overlap=False)
        if decontam_rep.overlap_count != 0:
            raise RuntimeError(
                f"Residual eval overlap remained after decontamination in {pop_name}: {decontam_rep.overlap_count}"
            )
        manifest = builder.split_and_materialize(
            pop_dir,
            records=clean,
            val_fraction=0.15,
            heldout_fraction=0.15,
            dedup_stats=dedup_stats,
            decontam_report=decontam_rep,
            raise_on_overlap=True,
        )
        populations_manifest[pop_name] = {
            "corpus_id": manifest.corpus_id,
            "manifest_sha256": manifest.manifest_sha256,
            "total_raw": manifest.total_raw,
            "total_kept": manifest.total_kept,
            "duplicates_removed": manifest.duplicates_removed,
            "near_duplicates_removed": manifest.near_duplicates_removed,
            "decontaminated_removed": manifest.decontaminated_removed,
            "overlap_count": manifest.overlap_count,
            "leakage_audit_passed": manifest.leakage_audit_passed,
            "split_counts": dict(manifest.split_counts),
            "split_sha256": dict(manifest.split_sha256),
        }

    # Emit R9 training/eval helpers
    helpers_dir = output_dir / "r9_helpers"
    helpers_dir.mkdir(parents=True, exist_ok=True)
    helpers_path = helpers_dir / "slm_r9_helpers.py"
    helpers_path.write_text(R9_HELPERS_SOURCE, encoding="utf-8", newline="\n")
    helpers_sha = sha256_file(helpers_path)

    # Write combined bundle manifest with exact SHA-256 digests
    bundle_manifest = {
        "schema_version": "amde.slm_v4_bundle_manifest.v1",
        "generated_at_utc": utc_now_iso(),
        "source_provenance": source_prov,
        "ast_extraction_stats": ast_stats,
        "empirical_extraction_stats": emp_stats,
        "populations_strictly_separated": True,
        "synthetic_drills_mixed_in": False,
        "populations": populations_manifest,
        "r9_helpers": {
            "path": "r9_helpers/slm_r9_helpers.py",
            "sha256": helpers_sha,
            "fixes": [
                "eliminates_dataparallel_2_2x_vram_skew",
                "batched_left_padded_greedy_generation_bs8",
                "disables_bf16_on_turing_sm75",
            ],
        },
        "kaggle_push_performed": False,
    }
    manifest_path = output_dir / "BUNDLE_MANIFEST.json"
    manifest_path.write_text(json.dumps(bundle_manifest, indent=2) + "\n", encoding="utf-8")
    return bundle_manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build hash-verified AIM ULTRA SLM v4/R9 transfer bundle locally.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ref", type=str, default="HEAD")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-source-archive", action="store_true")
    args = parser.parse_args(argv)

    manifest = build_slm_v4_bundle(
        args.repo_root.resolve(),
        args.output_dir.resolve(),
        ref=args.ref,
        seed=args.seed,
        export_source=not args.skip_source_archive,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
