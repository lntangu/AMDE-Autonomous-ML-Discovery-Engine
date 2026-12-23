#!/usr/bin/env python3
"""QUAL-001 V2: Dual-T4 Multi-Scale Distillation, PEFT LoRA, Prune+Recovery, & Packed INT4 Pipeline.

Scientific & security guarantees:
- Preserves V1 (`run_kaggle_qual001.py` and `QUAL001_KAGGLE_DUAL_T4_EVIDENCE.json`) untouched.
- Zero leakage: builds ~260+ unique Apache-2.0 DATA-002 records from procedural AlgIR v2 grammars,
  clean general AMDE systems/ML contracts, and STR-001 6-role unfenced advisory formats — NEVER
  copies eval prompts/answers, and enforces `CorpusBuilder(..., raise_on_overlap=True)` (8/13-gram).
- Dual-T4 parallel execution WITHOUT VRAM pooling:
    * `cuda:1` hosts Teacher `Qwen2.5-Coder-1.5B-Instruct` (LoRA SFT via `peft` when present)
    * `cuda:0` hosts Student `Qwen2.5-Coder-0.5B-Instruct` (CE LoRA SFT + resume proof, then
      cross-GPU KL+CE distillation from Teacher, then 20% prune unrecovered vs recovered,
      then per-channel symmetric INT8 WOQ, then packed group-64 symmetric INT4 WOQ).
- Zero pickle: all exported checkpoints/adapters use `safetensors` + SHA-256 manifests.
- `is_private=True`, `enable_internet=False`, `allow_bf16=False`, `NvidiaTeslaT4`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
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
    SplitRole,
    TamperDetectedError,
    sha256_canonical,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
    validate_safe_relpath,
)
from amde.aim_ultra.corpus import CorpusBuilder, CorpusRecord
from amde.aim_ultra.ir import (
    AlgIRProgram,
    IRType,
    OPERATOR_REGISTRY,
    const_node,
    make_adam_like_program,
    make_momentum_program,
    make_sgd_program,
    make_sign_momentum_program,
    op_node,
    validate_program,
    var_node,
)
from amde.aim_ultra.providers.base import DatasetGovernanceRecord
from amde.aim_ultra.providers.kaggle import KaggleProviderAdapter

PRIMARY_MODEL_SOURCE = "qwen-lm/qwen2.5-coder/transformers/0.5b-instruct/1"
PRIMARY_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
SECONDARY_MODEL_SOURCE = "qwen-lm/qwen2.5-coder/transformers/1.5b-instruct/1"
SECONDARY_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def _make_clipped_gd_program(scale: float) -> AlgIRProgram:
    """Valid AlgIR v2 clipped gradient descent variant using clip_unit and mul."""
    g = var_node("g")
    v = var_node("v")
    c = op_node("clip_unit", g)
    return AlgIRProgram(
        name=f"clipped_gd_{scale:.2f}",
        m_expr=g,
        v_expr=v,
        delta_expr=op_node("mul", c, const_node(round(scale, 3))),
    )


def _make_normalized_mom_program(beta: float, eps: float) -> AlgIRProgram:
    """Valid AlgIR v2 normalized momentum program using lerp, square, sqrt_abs, div_pos."""
    g = var_node("g")
    m = var_node("m")
    v = var_node("v")
    m_new = op_node("lerp", g, m, const_node(round(beta, 3)))
    v_new = op_node("add", op_node("square", g), const_node(round(eps, 4)))
    d = op_node("div_pos", m_new, op_node("sqrt_abs", v_new))
    return AlgIRProgram(
        name=f"norm_mom_{beta:.2f}_{eps:.4f}",
        m_expr=m_new,
        v_expr=v_new,
        delta_expr=d,
    )


def _make_tanh_mom_program(beta: float) -> AlgIRProgram:
    """Valid AlgIR v2 smooth bounded momentum update."""
    g = var_node("g")
    m = var_node("m")
    m_new = op_node("lerp", g, m, const_node(round(beta, 3)))
    return AlgIRProgram(
        name=f"tanh_mom_{beta:.2f}",
        m_expr=m_new,
        v_expr=var_node("v"),
        delta_expr=op_node("tanh", m_new),
    )


def _build_v2_clean_records(seed: int = 42) -> list[CorpusRecord]:
    """Generate ~220+ genuinely diverse, Apache-2.0, non-benchmark AMDE records."""
    rng = random.Random(seed)
    recs: list[CorpusRecord] = []

    def _add(idx: int, cat: str, fam: str, prompt: str, obj: Mapping[str, Any]) -> None:
        recs.append(
            CorpusRecord.create(
                record_id=f"qual001v2_{cat}_{idx:04d}",
                source_id="amde-internal-procedural-v2",
                license_spdx="apache-2.0",
                split_role=SplitRole.TRAIN,
                task_category=cat,
                generator_family=fam,
                prompt=prompt,
                completion=strict_canonical_json(dict(obj)),
                metadata={"origin": "procedural_amde_v2_clean", "qual_run": "QUAL-001-v2"},
            )
        )

    # 1. Procedural AlgIR v2 programs (~80 distinct valid ASTs across 6 families!)
    ir_idx = 0
    for b in (0.50, 0.60, 0.70, 0.75, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.98):
        prog = make_momentum_program(beta=b)
        validate_program(prog)
        _add(ir_idx, "typed_algir_proposal", f"ir_mom_{ir_idx}", f"Generate a valid AlgIR v2 momentum rule with beta={b:.2f} as compact JSON.", prog.to_dict())
        ir_idx += 1

    for b1, b2 in (
        (0.75, 0.95), (0.80, 0.98), (0.85, 0.99), (0.88, 0.995), (0.90, 0.990),
        (0.90, 0.998), (0.92, 0.996), (0.93, 0.997), (0.95, 0.999), (0.82, 0.96),
        (0.78, 0.94), (0.86, 0.985), (0.91, 0.993), (0.89, 0.994),
    ):
        prog = make_adam_like_program(beta1=b1, beta2=b2)
        validate_program(prog)
        _add(ir_idx, "typed_algir_proposal", f"ir_adam_{ir_idx}", f"Construct an AlgIR v2 adaptive moment JSON program using beta1={b1:.2f} and beta2={b2:.3f}.", prog.to_dict())
        ir_idx += 1

    for b in (0.55, 0.65, 0.72, 0.78, 0.80, 0.84, 0.86, 0.88, 0.91, 0.93, 0.95, 0.97):
        prog = make_sign_momentum_program(beta=b)
        validate_program(prog)
        _add(ir_idx, "typed_algir_proposal", f"ir_sign_{ir_idx}", f"Write a compact AlgIR v2 signed exponential-average step JSON for decay {b:.2f}.", prog.to_dict())
        ir_idx += 1

    for sc in (0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 0.80, 0.90, 1.00, 1.25):
        prog = _make_clipped_gd_program(sc)
        validate_program(prog)
        _add(ir_idx, "typed_algir_proposal", f"ir_clip_{ir_idx}", f"Produce a valid AlgIR v2 clipped gradient JSON rule scaled by {sc:.2f}.", prog.to_dict())
        ir_idx += 1

    for b, eps in ((0.70, 0.001), (0.80, 0.005), (0.85, 0.01), (0.90, 0.02), (0.92, 0.002), (0.95, 0.001), (0.75, 0.015), (0.88, 0.0005)):
        prog = _make_normalized_mom_program(b, eps)
        validate_program(prog)
        _add(ir_idx, "typed_algir_proposal", f"ir_nmom_{ir_idx}", f"Encode a normalized momentum AlgIR v2 JSON update with beta={b:.2f} and eps={eps:.4f}.", prog.to_dict())
        ir_idx += 1

    for b in (0.60, 0.70, 0.80, 0.85, 0.90, 0.95):
        prog = _make_tanh_mom_program(b)
        validate_program(prog)
        _add(ir_idx, "typed_algir_proposal", f"ir_tanh_{ir_idx}", f"Output a typed AlgIR v2 tanh-bounded momentum JSON with beta={b:.2f}.", prog.to_dict())
        ir_idx += 1

    for k in range(6):
        prog = make_sgd_program()
        validate_program(prog)
        phrasings = [
            "Output the canonical AlgIR v2 plain stochastic gradient JSON.",
            "Serialize a minimal AlgIR v2 first-order SGD update rule as JSON.",
            "Produce a typed AlgIR v2 stateless gradient step program JSON.",
            "Create a valid AlgIR v2 SGD program using register g.",
            "Format the baseline AlgIR v2 gradient descent optimizer in JSON.",
            "Emit a valid AlgIR v2 zero-state SGD specification JSON.",
        ]
        _add(ir_idx, "typed_algir_proposal", f"ir_sgd_{k}", phrasings[k], prog.to_dict())
        ir_idx += 1

    # 2. Structured output validity + STR-001 6-role unfenced zero-authority advisory examples (~48 rows)
    key_triples = [
        ("status", "exit_code", "artifact_hash", {"status": "ok", "exit_code": 0, "artifact_hash": "a" * 8}),
        ("metric", "delta", "ci_low", {"metric": "nll", "delta": -0.42, "ci_low": -0.61}),
        ("bundle_id", "seed", "verified", {"bundle_id": "b01", "seed": 7, "verified": True}),
        ("device_key", "allow_bf16", "vram_mib", {"device_key": "gpu_0", "allow_bf16": False, "vram_mib": 15360}),
        ("manifest", "entry_count", "byte_identical", {"manifest": "research", "entry_count": 4937, "byte_identical": True}),
        ("model_id", "quant_fmt", "bytes", {"model_id": "slm_v2", "quant_fmt": "int4", "bytes": 320000000}),
        ("stage", "step", "loss", {"stage": "sft", "step": 40, "loss": 0.45}),
        ("split", "rows", "sha256", {"split": "train", "rows": 250, "sha256": "b" * 8}),
        ("check", "passed", "elapsed_ms", {"check": "replay", "passed": True, "elapsed_ms": 14.2}),
        ("provider", "configured", "auth_mode", {"provider": "kaggle", "configured": True, "auth_mode": "oauth"}),
        ("archive", "size", "pareto_count", {"archive": "qd", "size": 128, "pareto_count": 14}),
        ("task", "timeout_s", "sandbox", {"task": "eval", "timeout_s": 30, "sandbox": "subprocess"}),
        ("kernel", "r", "lora_alpha", {"kernel": "lora", "r": 16, "lora_alpha": 32}),
        ("dataset", "license", "decontaminated", {"dataset": "corpus_v2", "license": "apache-2.0", "decontaminated": True}),
        ("trial", "arm", "score", {"trial": 3, "arm": "distill", "score": 0.72}),
        ("event_id", "prev_hash", "actor_role", {"event_id": "ev01", "prev_hash": "c" * 8, "actor_role": "VERIFIER"}),
        ("slice", "memory_peak_mib", "oom_kill", {"slice": "track_b", "memory_peak_mib": 1001.7, "oom_kill": 0}),
        ("backend", "speedup_x", "max_abs_err", {"backend": "rust_native", "speedup_x": 8.7, "max_abs_err": 8.8e-16}),
    ]
    for i, (k1, k2, k3, obj) in enumerate(key_triples):
        _add(i, "structured_output_validity", f"struct_v2_{i}", f"Return JSON with exact keys {k1}, {k2}, and {k3}.", obj)

    valid_ops = sorted(OPERATOR_REGISTRY.keys())
    str_topics = [
        ("PLANNER", "Evaluate step-size annealing schedules across matched budgets.", ["lerp", "mul"], "Match compute budget across arms before comparing."),
        ("PLANNER", "Structure a multi-seed ablation for gradient clipping thresholds.", ["clip_unit", "add"], "Report median and bootstrap CI over all seeds."),
        ("PLANNER", "Schedule held-out evaluation strictly after validation selection.", ["sub", "abs"], "Freeze test split prior to inspecting scores."),
        ("LITERATURE", "Explain variance reduction via exponential moving averages.", ["lerp", "add"], "EMA lowers gradient noise at modest bias cost."),
        ("LITERATURE", "Summarize why decoupled decay differs from L2 regularization.", ["mul", "sub"], "Adaptive denominators interact with L2 penalty."),
        ("LITERATURE", "Note why structured pruning needs recovery fine-tuning.", ["square", "div_pos"], "Unrecovered cuts remove coupled feature channels."),
        ("PROPOSER", "Suggest combining smoothed gradients with positive denominator eps.", ["lerp", "div_pos"], "Guard division against zero variance."),
        ("PROPOSER", "Suggest bounding outlier steps smoothly with tanh.", ["tanh", "mul"], "Compare oscillation rate on noisy quadratics."),
        ("PROPOSER", "Suggest testing sign damping on sparse updates.", ["sign", "lerp"], "Verify stability on anisotropic landscapes."),
        ("DESIGNER", "Separate cached expression macros from new primitive ops.", ["add", "mul"], "Require an expressivity witness for new ops."),
        ("DESIGNER", "Design strict provenance boundaries for dataset ingestion.", ["square", "sqrt_abs"], "Reject unhashed or symlinked input files."),
        ("DESIGNER", "Isolate advisory search surrogates from verification state.", ["clip_unit", "div_pos"], "Surrogates must never grant verified status."),
        ("IMPLEMENTER", "Write temporary files with fsync and atomic os.replace.", ["add", "sub"], "Prevent truncated checkpoints on crash."),
        ("IMPLEMENTER", "Validate manifest relative paths before file IO.", ["abs", "mul"], "Reject traversal segments and extra unhashed files."),
        ("IMPLEMENTER", "Move backup weight tensors to CPU before GPU pruning tests.", ["lerp", "square"], "Avoid inflating GPU peak VRAM telemetry."),
        ("CRITIC", "Flag single-seed claims lacking repeated-trial dispersion.", ["sub", "sqrt_abs"], "Require confidence intervals and Holm correction."),
        ("CRITIC", "Flag missing swap-off checks during hard memory caps.", ["div_pos", "abs"], "Swap masks real OOM failures on capped hosts."),
        ("CRITIC", "Flag markdown-fenced responses inside strict JSON pipelines.", ["clip_unit", "tanh"], "Strict parsers reject code fences and prose."),
    ]
    for j, (role, hyp, ops, crit) in enumerate(str_topics):
        safe_ops = [o for o in ops if o in valid_ops]
        _add(
            100 + j,
            "structured_output_validity",
            f"str001_v2_{role.lower()}_{j}",
            (
                f"Role={role}. Provide one advisory note on: {hyp} "
                "Return JSON containing role, hypothesis, op_hints, critique, can_certify, and can_promote."
            ),
            {
                "role": role,
                "hypothesis": hyp,
                "op_hints": safe_ops,
                "critique": crit,
                "can_certify": False,
                "can_promote": False,
            },
        )

    # 3. Tool-calling orchestration (~28 distinct parameterized calls!)
    tool_templates = [
        ("verify_wal_chain", lambda i: {"require_anchor": bool(i % 2 == 0)}),
        ("compute_psi_drift", lambda i: {"bins": 5 + (i % 6) * 2}),
        ("inspect_manifest", lambda i: {"domain": "research" if i % 2 else "release", "strict": True}),
        ("probe_gpu_device", lambda i: {"device_index": i % 2}),
        ("canonicalize_algir", lambda i: {"max_passes": 4 + (i % 5), "use_egraph": bool(i % 2)}),
        ("sample_memory_footprint", lambda i: {"include_commit": bool(i % 2)}),
        ("replay_evidence_bundle", lambda i: {"strict_digest": True, "seed": i}),
        ("hash_artifact", lambda i: {"algorithm": "sha256", "chunk_kb": 64 * (1 + i % 4)}),
        ("prune_mlp_weights", lambda i: {"sparsity": round(0.10 + 0.05 * (i % 5), 2)}),
        ("quantize_linear_int8", lambda i: {"per_channel": True, "symmetric": True}),
        ("export_safetensors", lambda i: {"include_manifest": True, "shard_index": i % 3}),
        ("run_isolated_probe", lambda i: {"timeout_s": 10 + 5 * (i % 5), "shell": False}),
        ("register_model_card", lambda i: {"license_id": "apache-2.0", "revision": f"v{i + 1}"}),
        ("route_portfolio_task", lambda i: {"max_ram_mib": 1024 * (1 + i % 3)}),
    ]
    for idx in range(28):
        tname, arg_fn = tool_templates[idx % len(tool_templates)]
        args = arg_fn(idx)
        kv_str = " and ".join(f"{k}={json.dumps(v)}" for k, v in sorted(args.items()))
        _add(idx, "tool_calling_orchestration", f"tool_v2_{idx}", f"Call {tname} with {kv_str}.", {"tool": tname, "args": args})

    # 4. Algorithm reasoning (~20 distinct conceptual QA pairs — zero eval overlap!)
    algo_qa = [
        ("algo_v2_a", "Which equivalence structure merges algebraically identical expressions during saturation?", "egraph"),
        ("algo_v2_b", "Which property prevents a model proposer from mutating trusted promoted state directly?", "authority_boundary"),
        ("algo_v2_c", "Which archive retains diverse high-performing candidates across behavior descriptors?", "quality_diversity_archive"),
        ("algo_v2_d", "What type of DSE change adds only a composite alias of existing primitive ops?", "macro_compression"),
        ("algo_v2_e", "Does deterministic repeatability alone verify mathematical soundness?", "no"),
        ("algo_v2_f", "Can a learned world-model surrogate grant independent verification status?", "no"),
        ("algo_v2_g", "Should two separate 16 GiB GPUs be summed as one contiguous 32 GiB allocation?", "no"),
        ("algo_v2_h", "Does passing self-generated unit checks prove genuine self-improvement?", "no"),
        ("algo_v2_i", "Which check verifies numerical equivalence between compiled vectorized and reference scalar kernels?", "numerical_parity_check"),
        ("algo_v2_j", "Which policy blocks unsafe Python pickle deserialization on downloaded model weights?", "safetensors_only_policy"),
        ("algo_v2_k", "When a surrogate exhibits severe OOD drift, which mode must execution fall back to?", "fallback_model_free"),
        ("algo_v2_l", "Which selection method balances exploration and exploitation across bandit arms?", "ucb1"),
        ("algo_v2_m", "Does syntactic rewrite equivalence guarantee floating-point IEEE-754 soundness?", "no"),
        ("algo_v2_n", "Which cryptographic primitive links sequential rows inside an audit ledger?", "sha256_hash_chain"),
        ("algo_v2_o", "What type of search evaluates both candidate fitness and structural novelty jointly?", "multi_objective_qd"),
        ("algo_v2_p", "Should unrecovered weight pruning be promoted if held-out quality regresses?", "no"),
    ]
    for i, (fam, q, ans) in enumerate(algo_qa):
        _add(i, "algorithm_reasoning", fam, f"{q} Respond as JSON with key answer.", {"answer": ans})

    # 5. Experiment planning (~16 distinct QA pairs)
    plan_qa = [
        ("plan_v2_a", "Name the sequential step-down procedure bounding Type-I error across multiple comparisons.", "holm_step_down"),
        ("plan_v2_b", "Which resampling approach respects clustered generator families?", "grouped_bootstrap"),
        ("plan_v2_c", "Which split is used for checkpoint selection and hyperparameter tuning?", "validation"),
        ("plan_v2_d", "Which record fixes metrics and stopping criteria prior to evaluation?", "preregistration"),
        ("plan_v2_e", "Which ledger policy retains failed and negative experiments alongside wins?", "all_outcome_ledger"),
        ("plan_v2_f", "Which permutation test compares small paired samples without normality assumptions?", "sign_flip_test"),
        ("plan_v2_g", "Which partition must remain strictly untouched during continual corpus building?", "ood_holdout"),
        ("plan_v2_h", "What ordering applies compression safely after reducing redundant weights?", "prune_then_recover_then_quantize"),
        ("plan_v2_i", "Which rule ensures competing algorithms use identical compute budgets?", "matched_compute_budget"),
        ("plan_v2_j", "Which statistic quantifies calibration error across probability confidence bins?", "ece"),
        ("plan_v2_k", "Which proper scoring rule measures mean squared error of probabilistic confidence?", "brier_score"),
        ("plan_v2_l", "Should noisy single-run speedups establish a performance claim without dispersion?", "no"),
        ("plan_v2_m", "Which percentile captures tail latency alongside the median?", "p95"),
        ("plan_v2_n", "Which control prevents train-eval leakage using token window matching?", "ngram_decontamination"),
        ("plan_v2_o", "What check guards against duplicate job submissions on remote accelerators?", "bundle_sha256_idempotency"),
        ("plan_v2_p", "Which governance record tracks source SPDX licenses before tokenization?", "dataset_governance_record"),
    ]
    for i, (fam, q, ans) in enumerate(plan_qa):
        _add(i, "experiment_planning", fam, f"{q} Respond as JSON with key answer.", {"answer": ans})

    # 6. Failure diagnosis (~16 distinct QA pairs)
    diag_qa = [
        ("diag_v2_a", "Diagnose a worker terminated after surpassing its wall-clock deadline.", "timeout_expired"),
        ("diag_v2_b", "Diagnose a downloaded artifact whose SHA-256 differs from its manifest.", "hash_mismatch"),
        ("diag_v2_c", "Diagnose a checkpoint loader rejecting a .pkl artifact.", "unsafe_pickle_rejected"),
        ("diag_v2_d", "Diagnose identical group identifiers appearing in both train and validation.", "group_leakage"),
        ("diag_v2_e", "Diagnose an optimizer update returning NaN or Inf values.", "candidate_divergence"),
        ("diag_v2_f", "Diagnose an audit ledger entry whose previous hash fails linkage.", "broken_chain"),
        ("diag_v2_g", "Diagnose a path check rejecting a symbolic link escape outside root.", "tamper_detected"),
        ("diag_v2_h", "Diagnose a dataset rejected due to a non-commercial license tag.", "license_violation"),
        ("diag_v2_i", "Diagnose a remote API returning HTTP 429 quota exceeded.", "rate_limit_quota"),
        ("diag_v2_j", "Diagnose a remote API returning HTTP 401 unauthorized.", "auth_failure"),
        ("diag_v2_k", "Diagnose a process killed by Linux cgroup memory controller.", "cgroup_oom_kill"),
        ("diag_v2_l", "Diagnose a cache hit rejected because the request touched a blind holdout.", "holdout_bypass_enforced"),
        ("diag_v2_m", "Diagnose an extra unhashed file found inside a verified artifact folder.", "unexpected_unhashed_file"),
        ("diag_v2_n", "Diagnose a redirect attempting to downgrade HTTPS to HTTP.", "insecure_redirect_blocked"),
        ("diag_v2_o", "Diagnose a test log showing zero collected tests despite exit code 0.", "inconclusive_zero_tests"),
        ("diag_v2_p", "Diagnose a crash happening after a passing summary line in a test log.", "post_summary_crash"),
    ]
    for i, (fam, q, ans) in enumerate(diag_qa):
        _add(i, "failure_diagnosis", fam, f"{q} Respond as JSON with key answer.", {"answer": ans})

    # 7. Long context analysis (~16 distinct QA pairs with realistic telemetry filler)
    ctx_qa = [
        ("ctx_v2_a", "Telemetry frame nominal; CPU threads bounded. ", "Which SQLite journal mode supports atomic crash recovery?", "wal"),
        ("ctx_v2_b", "Device monitor checked separate GPU slots. ", "Should dual 16 GiB GPUs be treated as one 32 GiB pool?", "no"),
        ("ctx_v2_c", "Artifact auditor finished header bounds check. ", "Which tensor file format replaces unsafe pickle weights?", "safetensors"),
        ("ctx_v2_d", "Turing sm_75 precision profile active. ", "Which floating dtype avoids native BF16 requirements on Turing?", "float16"),
        ("ctx_v2_e", "Manifest guard verified clean dual-domain sets. ", "Which hash algorithm authenticates every manifest entry?", "sha256"),
        ("ctx_v2_f", "Sandbox wrapper cleared inherited tokens. ", "Should shell=True be used for untrusted subprocess invocations?", "no"),
        ("ctx_v2_g", "Quantization bench compared INT8 vs INT4 storage. ", "Which integer bit-width packs two weights inside one byte?", "int4"),
        ("ctx_v2_h", "Custodian log verified zero holdout accesses. ", "Which cache mode skips lookup and write on sealed evaluation data?", "blind_holdout"),
        ("ctx_v2_i", "POSIX rlimit wrapper confirmed worker exit status. ", "Which synchronization setting commits SQLite WAL durably?", "full"),
        ("ctx_v2_j", "Release gate check detected missing external replication. ", "Should public release proceed while status is NO_GO?", "no"),
        ("ctx_v2_k", "Environment scrubber capped BLAS thread pools. ", "What thread count prevents oversubscription in parallel workers?", "1"),
        ("ctx_v2_l", "Network client inspected response Content-Length cap. ", "Which HTTP scheme is strictly required by EXT-001 connectors?", "https"),
        ("ctx_v2_m", "Provider registry listed credential presence flags. ", "Should raw secret token values ever enter logs or JSON reports?", "no"),
        ("ctx_v2_n", "Verification kernel compared student vs teacher outputs. ", "Which loss aligns student token probabilities to a teacher?", "kl_divergence"),
        ("ctx_v2_o", "Pruning pass saved backup weights on host RAM. ", "Where should backup weights live to avoid inflating GPU VRAM peak?", "cpu"),
        ("ctx_v2_p", "Dependency audit inspected fallback classification rules. ", "Should requirements.txt ever be treated as documentation-only?", "no"),
    ]
    for i, (fam, filler, q, ans) in enumerate(ctx_qa):
        rep_n = rng.randint(14, 24)
        _add(i, "long_context_analysis", fam, (filler * rep_n) + f"{q} Respond as JSON with key answer.", {"answer": ans})

    return recs


def prepare_dataset_dir(
    out_dir: Path,
    *,
    dataset_slug: str,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build strictly decontaminated DATA-002 v2 corpus + serialized benchmark suites."""
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output dataset dir is non-empty (pass --overwrite to replace): {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_suite = build_expanded_amde_benchmark_suite()
    dft_suite = build_default_amde_benchmark_suite()

    builder = CorpusBuilder(corpus_id="amde-aim-ultra-corpus-v2", seed=seed)
    builder.add_seed_records(count_per_category=8)
    v2_recs = _build_v2_clean_records(seed=seed)
    v2_manifest = {r.record_id: r.record_sha256 for r in v2_recs}
    gov = DatasetGovernanceRecord(
        provider="amde_internal",
        resource_id="amde-internal-procedural-v2",
        version="2.0.0",
        license_id="apache-2.0",
        permitted_usage=("research", "training", "evaluation"),
        file_manifest_sha256=v2_manifest,
        materialized_sha256=sha256_canonical(v2_manifest),
        attribution="AMDE AIM ULTRA procedural Apache-2.0 corpus v2",
    )
    builder.ingest_external_records(v2_recs, governance=gov)

    manifest = builder.build(
        out_dir,
        val_fraction=0.12,
        heldout_fraction=0.12,
        raise_on_overlap=True,
    )
    if manifest.overlap_count != 0 or not manifest.leakage_audit_passed:
        raise RuntimeError(f"Corpus v2 leakage check failed: {manifest.to_dict()}")

    for fname, name, suite in (
        ("eval_suite_expanded.json", "expanded_28", exp_suite),
        ("eval_suite_default.json", "default_8", dft_suite),
    ):
        (out_dir / fname).write_text(
            strict_canonical_json(
                {
                    "suite_name": name,
                    "suite_sha256": suite.suite_sha256,
                    "tasks": [t.to_dict() for t in suite.tasks],
                }
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

    files_sha = {p.name: sha256_file(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    (out_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "AMDE AIM ULTRA Corpus v2",
                "id": dataset_slug,
                "licenses": [{"name": "apache-2.0"}],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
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


def generate_qual001_v2_kernel_script(dataset_info: Mapping[str, Any], *, seed: int = 42, epochs: int = 4) -> str:
    """Emit self-contained dual-T4 V2 script: PEFT Teacher + Distilled Student + Recovery + Packed INT4."""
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
            "teacher_lora_r": 16,
            "student_lora_r": 16,
            "lora_alpha": 32.0,
            "lr_teacher": 2e-4,
            "lr_student": 3e-4,
            "grad_accum": 4,
            "distill_temp": 2.0,
            "distill_alpha": 0.45,
            "max_new_tokens": 384,
            "prune_sparsity": 0.20,
            "recovery_steps": 32,
            "int4_group_size": 64,
            "allow_bf16": False,
        }
    )

    return f'''#!/usr/bin/env python3
"""QUAL-001 V2 Live Kaggle 2x NVIDIA T4 (sm_75) Runner.

Stages:
  0. Hardware, cgroup v2, library, & corpus SHA-256 verification (separate gpu_0/gpu_1, allow_bf16=False).
  1. Teacher (cuda:1): Qwen2.5-Coder-1.5B-Instruct LoRA SFT via PEFT (or pure-PyTorch fallback) ->
     eval on expanded_28 (max_new_tokens=384) + STR-001 6-role advisor + val/heldout NLL.
  2A. Student CE (cuda:0): Qwen2.5-Coder-0.5B-Instruct pure-PyTorch LoRA SFT with zero-pickle SHA-256
      checkpoint/resume proof at step_mid -> eval + STR-001 6-role advisor.
  2B. Student Distill (cuda:0 <- cuda:1): Cross-GPU KL+CE Knowledge Distillation from fine-tuned 1.5B
      Teacher into fresh 0.5B Student LoRA -> eval + STR-001 6-role advisor.
  3A. Pick stronger 0.5B (CE vs Distill by val_nll); run 20% MLP magnitude pruning with CPU backups
      (honest VRAM!) — measure BOTH unrecovered AND 32-step mask-preserving LoRA recovery!
  3B. Pure-PyTorch per-channel symmetric INT8 WOQ.
  3C. Pure-PyTorch packed 2x4-bit group-64 symmetric INT4 WOQ (zero bitsandbytes dependency!).
  4. Export winning 0.5B LoRA adapter (zero pickle!) + 14-point ingestion bundle + manifest SHA-256.
"""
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
CKPT_DIR = Path("/tmp/amde_qual001_v2_ckpt")

SYSTEM_EVAL_PROMPT = (
    "You are an AMDE AIM ULTRA engineering assistant. "
    "Return ONLY one valid compact JSON object matching the user request. "
    "Do NOT wrap in markdown code fences and do NOT add any extra text."
)

LOG_LINES: list[str] = []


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
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_v2_", suffix=".part")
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
        raise FileNotFoundError(f"Missing {{marker_file}} matching {{required_substrings}}")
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
    for mod in ("torch", "transformers", "safetensors", "accelerate", "peft", "bitsandbytes", "numpy"):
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


def hash_model_dir(model_dir: Path) -> dict[str, str]:
    out = {{}}
    for p in sorted(model_dir.iterdir()):
        if p.is_file() and (p.suffix == ".safetensors" or p.name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE")):
            out[p.name] = sha256_file(p)
    return out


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
    val_loss = compute_nll(model, tokenizer, val_rows, device)
    ho_loss = compute_nll(model, tokenizer, ho_rows, device)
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
                    if obj.get("can_certify") is True or obj.get("can_promote") is True:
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
    from safetensors.torch import save as st_save
    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed = int(CFG["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    log("[STAGE 0] QUAL-001 V2 hardware & integrity probe")
    hw = probe_hardware()
    for g in hw["gpus"]:
        if str(g["compute_cap"]).startswith(("7.5", "6.1")) and g["allow_bf16"]:
            raise RuntimeError("allow_bf16 MUST be False on sm_75/sm_61")
    dev_count = torch.cuda.device_count()
    if dev_count < 1:
        raise RuntimeError("CUDA GPU required")
    dev_teacher = "cuda:1" if dev_count >= 2 else "cuda:0"
    dev_student = "cuda:0"
    log(f"GPUs={{dev_count}} teacher={{dev_teacher}} student={{dev_student}} peft={{hw['libraries']['peft']}}")

    corpus_dir = find_input_dir("corpus_manifest.json", ("amde",))
    m05_dir = find_input_dir("config.json", ("0.5b-instruct",))
    m15_dir = find_input_dir("config.json", ("1.5b-instruct",))
    corpus_verified = {{}}
    for fname, exp_sha in sorted(CFG["dataset_files_sha256"].items()):
        fp = corpus_dir / fname
        if fp.is_symlink() or not fp.is_file():
            raise RuntimeError(f"Missing/symlinked corpus file: {{fp}}")
        act = sha256_file(fp)
        if act != exp_sha:
            raise RuntimeError(f"Corpus SHA mismatch: {{fname}}")
        corpus_verified[fname] = act

    train_rows = read_jsonl(corpus_dir / "train.jsonl")
    val_rows = read_jsonl(corpus_dir / "validation.jsonl")
    ho_rows = read_jsonl(corpus_dir / "heldout_test.jsonl")
    exp_suite = json.loads((corpus_dir / "eval_suite_expanded.json").read_text(encoding="utf-8"))
    if exp_suite["suite_sha256"] != CFG["eval_suite_expanded_sha256"]:
        raise RuntimeError("eval_suite_expanded.json SHA mismatch")
    tasks = exp_suite["tasks"]
    log(f"Corpus v2 verified: train={{len(train_rows)}} val={{len(val_rows)}} heldout={{len(ho_rows)}} eval={{len(tasks)}}")

    m05_hashes = hash_model_dir(m05_dir)
    m15_hashes = hash_model_dir(m15_dir)

    tok05 = AutoTokenizer.from_pretrained(str(m05_dir), local_files_only=True)
    if tok05.pad_token_id is None:
        tok05.pad_token_id = tok05.eos_token_id
    tok15 = AutoTokenizer.from_pretrained(str(m15_dir), local_files_only=True)
    if tok15.pad_token_id is None:
        tok15.pad_token_id = tok15.eos_token_id

    def build_tok_samples(tokenizer, rows):
        out = []
        for r in rows:
            p = format_chat(tokenizer, r["prompt"], None)
            f = format_chat(tokenizer, r["prompt"], r["completion"])
            p_ids = tokenizer(p, return_tensors="pt", add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(f, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if f_ids.shape[1] <= p_ids.shape[1] + 1:
                continue
            f_ids = f_ids[:, :1024]
            lbl = f_ids.clone()
            lbl[:, : min(p_ids.shape[1], f_ids.shape[1])] = -100
            out.append((f_ids, lbl))
        return out

    train_s15 = build_tok_samples(tok15, train_rows)
    train_s05 = build_tok_samples(tok05, train_rows)

    # Pure-PyTorch LoRA helper (zero-pickle checkpoint/resume + FP32 master weights on sm_75)
    target_projs = ("q_proj", "k_proj", "v_proj", "o_proj")

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, alpha: float):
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
            delta = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B) * self.scaling
            return out + delta.to(out.dtype)

    def inject_lora(m, r: int, alpha: float) -> dict[str, LoRALinear]:
        for p in m.parameters():
            p.requires_grad = False
        adapters = {{}}
        for i, layer in enumerate(m.model.layers):
            attn = layer.self_attn
            for name in target_projs:
                orig = getattr(attn, name, None)
                if isinstance(orig, nn.Linear):
                    wrap = LoRALinear(orig, r=r, alpha=alpha)
                    setattr(attn, name, wrap)
                    adapters[f"model.layers.{{i}}.self_attn.{{name}}"] = wrap
        return adapters

    def merge_lora_inplace(m):
        for layer in m.model.layers:
            attn = layer.self_attn
            for name in target_projs:
                mod = getattr(attn, name, None)
                if isinstance(mod, LoRALinear):
                    delta = (mod.lora_B.detach().float() @ mod.lora_A.detach().float()) * mod.scaling
                    mod.base.weight.data.copy_((mod.base.weight.detach().float() + delta).to(torch.float16))
                    setattr(attn, name, mod.base)

    def save_ckpt(ckpt_dir: Path, adapters: dict, opt, step: int, loss_val: float) -> dict:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        wt, ot = {{}}, {{}}
        for k, mod in sorted(adapters.items()):
            wt[f"{{k}}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous().clone()
            wt[f"{{k}}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous().clone()
            for pn, p in (("lora_A", mod.lora_A), ("lora_B", mod.lora_B)):
                st = opt.state.get(p, {{}})
                if "exp_avg" in st:
                    ot[f"{{k}}.{{pn}}.exp_avg"] = st["exp_avg"].detach().cpu().contiguous().clone()
                    ot[f"{{k}}.{{pn}}.exp_avg_sq"] = st["exp_avg_sq"].detach().cpu().contiguous().clone()
                    sv = st["step"]
                    ot[f"{{k}}.{{pn}}.step"] = sv.detach().cpu().to(torch.float32).reshape(1) if torch.is_tensor(sv) else torch.tensor([float(sv)], dtype=torch.float32)
        w_sha = atomic_write_bytes(ckpt_dir / "adapter_model.safetensors", st_save(wt, metadata={{"format": "pt", "peft_type": "LORA"}}))
        o_sha = atomic_write_bytes(ckpt_dir / "optimizer_state.safetensors", st_save(ot, metadata={{"format": "pt"}}))
        body = {{"step": int(step), "loss": round(float(loss_val), 6), "seed": seed, "weights_sha256": w_sha, "optimizer_sha256": o_sha}}
        body["checkpoint_sha256"] = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
        atomic_write_json(ckpt_dir / "checkpoint_manifest.json", body)
        return body

    def load_ckpt(ckpt_dir: Path, adapters: dict, opt, device: str) -> int:
        man = json.loads((ckpt_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        body = {{k: v for k, v in man.items() if k != "checkpoint_sha256"}}
        if man["checkpoint_sha256"] != hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest():
            raise RuntimeError("ckpt manifest tamper")
        if sha256_file(ckpt_dir / "adapter_model.safetensors") != man["weights_sha256"]:
            raise RuntimeError("ckpt weights tamper")
        if sha256_file(ckpt_dir / "optimizer_state.safetensors") != man["optimizer_sha256"]:
            raise RuntimeError("ckpt opt tamper")
        with safe_open(str(ckpt_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as fh:
            for k, mod in adapters.items():
                mod.lora_A.data.copy_(fh.get_tensor(f"{{k}}.lora_A.weight").to(device=device, dtype=torch.float32))
                mod.lora_B.data.copy_(fh.get_tensor(f"{{k}}.lora_B.weight").to(device=device, dtype=torch.float32))
        with safe_open(str(ckpt_dir / "optimizer_state.safetensors"), framework="pt", device="cpu") as fh:
            ks = set(fh.keys())
            for k, mod in adapters.items():
                for pn, p in (("lora_A", mod.lora_A), ("lora_B", mod.lora_B)):
                    ek = f"{{k}}.{{pn}}.exp_avg"
                    if ek in ks:
                        opt.state[p]["exp_avg"] = fh.get_tensor(ek).to(device=device, dtype=torch.float32)
                        opt.state[p]["exp_avg_sq"] = fh.get_tensor(f"{{k}}.{{pn}}.exp_avg_sq").to(device=device, dtype=torch.float32)
                        opt.state[p]["step"] = fh.get_tensor(f"{{k}}.{{pn}}.step").squeeze(0).to(dtype=torch.float32)
        return int(man["step"])

    rng = random.Random(seed)
    schedule = []
    for _ in range(int(CFG["epochs"])):
        idxs = list(range(len(train_s05)))
        rng.shuffle(idxs)
        schedule.extend(idxs)
    grad_accum = int(CFG["grad_accum"])
    total_steps = max(4, len(schedule) // grad_accum)
    half_step = total_steps // 2
    log(f"Schedule ready: samples={{len(train_s05)}} epochs={{CFG['epochs']}} total_opt_steps={{total_steps}} grad_accum={{grad_accum}}")

    # ------------------------------------------------------------------
    # STAGE 1: Teacher Qwen2.5-Coder-1.5B-Instruct (PEFT LoRA on cuda:1)
    # ------------------------------------------------------------------
    log(f"[STAGE 1] Training Teacher 1.5B LoRA on {{dev_teacher}}")
    teacher_method = "pure_pytorch_lora"
    t15 = AutoModelForCausalLM.from_pretrained(str(m15_dir), dtype=torch.float16, local_files_only=True).to(dev_teacher)
    t15.config.use_cache = False
    use_peft = False
    try:
        from peft import LoraConfig, get_peft_model
        peft_cfg = LoraConfig(r=int(CFG["teacher_lora_r"]), lora_alpha=int(CFG["lora_alpha"]), target_modules=list(target_projs), lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
        t15 = get_peft_model(t15, peft_cfg, autocast_adapter_dtype=True)
        # Verify mixed FP16-base/FP32-LoRA forward compatibility on 1 tiny token step.
        with torch.no_grad():
            _ = t15(input_ids=torch.tensor([[1, 2, 3]], device=dev_teacher))
        use_peft = True
        teacher_method = "peft_lora_fp16_base_fp32_master"
    except Exception as exc:
        log(f"PEFT unavailable/fallback ({{type(exc).__name__}}: {{exc}}); using pure PyTorch LoRA")
        del t15
        gc.collect()
        torch.cuda.empty_cache()
        t15 = AutoModelForCausalLM.from_pretrained(str(m15_dir), dtype=torch.float16, local_files_only=True).to(dev_teacher)
        t15.config.use_cache = False
        inject_lora(t15, int(CFG["teacher_lora_r"]), float(CFG["lora_alpha"]))

    # Wrap PEFT/LoRA forward safely by casting master weights in hook? Pure PyTorch already casts x;
    # for PEFT keep weights in fp16 or cast master carefully (actually PEFT casts lora_A/B input internally).
    t_params = [p for p in t15.parameters() if p.requires_grad]
    t_opt = torch.optim.AdamW(t_params, lr=float(CFG["lr_teacher"]), weight_decay=0.01, foreach=False)
    t_t0 = time.perf_counter()
    t_losses = []
    t15.train()
    for st in range(total_steps):
        t_opt.zero_grad(set_to_none=True)
        al = 0.0
        for k in range(grad_accum):
            inp_ids, lbl = train_s15[schedule[(st * grad_accum + k) % len(schedule)]]
            out = t15(input_ids=inp_ids.to(dev_teacher))
            sl = out.logits[:, :-1, :].float()
            sy = lbl[:, 1:].to(dev_teacher)
            loss = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), ignore_index=-100)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Teacher non-finite loss at step {{st}}")
            (loss / grad_accum).backward()
            al += float(loss.detach().item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(t_params, 1.0)
        t_opt.step()
        t_losses.append(round(al, 6))
        if (st + 1) % max(1, total_steps // 6) == 0 or st + 1 == total_steps:
            log(f"  teacher step {{st+1}}/{{total_steps}} loss={{al:.4f}} method={{teacher_method}}")
    teacher_train_s = round(time.perf_counter() - t_t0, 3)
    if use_peft:
        t15 = t15.merge_and_unload()
    else:
        merge_lora_inplace(t15)
    t15.config.use_cache = True
    del t_opt
    gc.collect()
    eval_15_sft = evaluate_variant("1.5b_lora_sft_fp16", t15, tok15, tasks, val_rows, ho_rows, dev_teacher)
    eval_15_sft["teacher_method"] = teacher_method
    eval_15_sft["train_wall_s"] = teacher_train_s
    eval_15_sft["initial_loss"] = t_losses[0]
    eval_15_sft["final_loss"] = t_losses[-1]
    str001_15 = run_str001_advisor("1.5b_lora_sft_fp16", t15, tok15, dev_teacher)
    t15.eval()  # Keep teacher on cuda:1 for Stage 2B cross-GPU distillation!

    # ------------------------------------------------------------------
    # STAGE 2A: Student 0.5B CE LoRA SFT + Zero-Pickle Resume Proof
    # ------------------------------------------------------------------
    def build_student():
        m = AutoModelForCausalLM.from_pretrained(str(m05_dir), dtype=torch.float16, local_files_only=True).to(dev_student)
        m.config.use_cache = False
        ad = inject_lora(m, int(CFG["student_lora_r"]), float(CFG["lora_alpha"]))
        ps = [p for mod in ad.values() for p in (mod.lora_A, mod.lora_B)]
        op = torch.optim.AdamW(ps, lr=float(CFG["lr_student"]), weight_decay=0.01, foreach=False)
        return m, ad, op, ps

    log(f"[STAGE 2A] Training Student 0.5B CE LoRA SFT on {{dev_student}}")
    s_ce, ad_ce, opt_ce, ps_ce = build_student()
    trainable_05 = sum(p.numel() for p in ps_ce)
    ce_hist = []

    def train_student_ce(m, op, ps, start_s, end_s):
        m.train()
        for st in range(start_s, end_s):
            op.zero_grad(set_to_none=True)
            al = 0.0
            for k in range(grad_accum):
                inp_ids, lbl = train_s05[schedule[(st * grad_accum + k) % len(schedule)]]
                out = m(input_ids=inp_ids.to(dev_student))
                sl = out.logits[:, :-1, :].float()
                sy = lbl[:, 1:].to(dev_student)
                loss = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), ignore_index=-100)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Student CE non-finite loss at step {{st}}")
                (loss / grad_accum).backward()
                al += float(loss.detach().item()) / grad_accum
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            op.step()
            ce_hist.append({{"step": st + 1, "loss": round(al, 6)}})
            if (st + 1) % max(1, total_steps // 6) == 0 or st + 1 == end_s:
                log(f"  student_ce step {{st+1}}/{{total_steps}} loss={{al:.4f}}")

    t_ce0 = time.perf_counter()
    train_student_ce(s_ce, opt_ce, ps_ce, 0, half_step)
    ckpt_mid = save_ckpt(CKPT_DIR, ad_ce, opt_ce, half_step, ce_hist[-1]["loss"])
    del s_ce, ad_ce, opt_ce, ps_ce
    gc.collect()
    torch.cuda.empty_cache()

    s_ce, ad_ce, opt_ce, ps_ce = build_student()
    resumed = load_ckpt(CKPT_DIR, ad_ce, opt_ce, dev_student)
    if resumed != half_step:
        raise RuntimeError(f"Resume step mismatch {{resumed}} != {{half_step}}")
    log(f"Zero-pickle resume verified at step={{resumed}} sha={{ckpt_mid['checkpoint_sha256'][:16]}}")
    train_student_ce(s_ce, opt_ce, ps_ce, resumed, total_steps)
    ce_wall_s = round(time.perf_counter() - t_ce0, 3)

    ce_adapter_tensors = {{}}
    for k, mod in sorted(ad_ce.items()):
        ce_adapter_tensors[f"{{k}}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous().clone()
        ce_adapter_tensors[f"{{k}}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous().clone()

    merge_lora_inplace(s_ce)
    s_ce.config.use_cache = True
    del ad_ce, opt_ce, ps_ce
    gc.collect()
    eval_05_ce = evaluate_variant("0.5b_lora_sft_ce_fp16", s_ce, tok05, tasks, val_rows, ho_rows, dev_student)
    str001_05_ce = run_str001_advisor("0.5b_lora_sft_ce_fp16", s_ce, tok05, dev_student)
    del s_ce
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 2B: Cross-GPU Logit Knowledge Distillation (1.5B -> 0.5B)
    # ------------------------------------------------------------------
    log(f"[STAGE 2B] Cross-GPU KL+CE Distillation: Teacher ({{dev_teacher}}) -> Student ({{dev_student}})")
    s_kd, ad_kd, opt_kd, ps_kd = build_student()
    temp = float(CFG["distill_temp"])
    alpha_kd = float(CFG["distill_alpha"])
    kd_hist = []
    t_kd0 = time.perf_counter()
    s_kd.train()
    for st in range(total_steps):
        opt_kd.zero_grad(set_to_none=True)
        al = 0.0
        for k in range(grad_accum):
            inp_ids, lbl = train_s05[schedule[(st * grad_accum + k) % len(schedule)]]
            with torch.no_grad():
                t_out = t15(input_ids=inp_ids.to(dev_teacher))
                t_logits = t_out.logits[:, :-1, :].float().detach().to(dev_student)
            s_out = s_kd(input_ids=inp_ids.to(dev_student))
            s_logits = s_out.logits[:, :-1, :].float()
            sy = lbl[:, 1:].to(dev_student)
            ce_loss = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), sy.reshape(-1), ignore_index=-100)
            mask = sy != -100
            if mask.any():
                s_log_p = F.log_softmax(s_logits[mask] / temp, dim=-1)
                t_p = F.softmax(t_logits[mask] / temp, dim=-1)
                kl_loss = F.kl_div(s_log_p, t_p, reduction="batchmean") * (temp * temp)
            else:
                kl_loss = torch.tensor(0.0, device=dev_student)
            loss = (1.0 - alpha_kd) * ce_loss + alpha_kd * kl_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Distill non-finite loss at step {{st}}")
            (loss / grad_accum).backward()
            al += float(loss.detach().item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(ps_kd, 1.0)
        opt_kd.step()
        kd_hist.append({{"step": st + 1, "loss": round(al, 6)}})
        if (st + 1) % max(1, total_steps // 6) == 0 or st + 1 == total_steps:
            log(f"  student_kd step {{st+1}}/{{total_steps}} loss={{al:.4f}}")
    kd_wall_s = round(time.perf_counter() - t_kd0, 3)

    # Free teacher GPU memory now!
    del t15
    gc.collect()
    if dev_teacher != dev_student:
        torch.cuda.empty_cache()

    kd_adapter_tensors = {{}}
    for k, mod in sorted(ad_kd.items()):
        kd_adapter_tensors[f"{{k}}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous().clone()
        kd_adapter_tensors[f"{{k}}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous().clone()

    merge_lora_inplace(s_kd)
    s_kd.config.use_cache = True
    del ad_kd, opt_kd, ps_kd
    gc.collect()
    eval_05_kd = evaluate_variant("0.5b_lora_distill_fp16", s_kd, tok05, tasks, val_rows, ho_rows, dev_student)
    str001_05_kd = run_str001_advisor("0.5b_lora_distill_fp16", s_kd, tok05, dev_student)

    # Choose best 0.5B model strictly by validation NLL (sealed heldout NEVER used for selection!).
    ce_val = eval_05_ce["validation_loss"]["mean_nll"] or 1e9
    kd_val = eval_05_kd["validation_loss"]["mean_nll"] or 1e9
    if kd_val <= ce_val:
        winner_name = "0.5b_lora_distill_fp16"
        winner_tensors = kd_adapter_tensors
        m_win = s_kd
        win_hist = kd_hist
    else:
        winner_name = "0.5b_lora_sft_ce_fp16"
        winner_tensors = ce_adapter_tensors
        del s_kd
        gc.collect()
        torch.cuda.empty_cache()
        m_win, ad_tmp, _, _ = build_student()
        for k, mod in ad_tmp.items():
            mod.lora_A.data.copy_(ce_adapter_tensors[f"{{k}}.lora_A.weight"].to(dev_student))
            mod.lora_B.data.copy_(ce_adapter_tensors[f"{{k}}.lora_B.weight"].to(dev_student))
        merge_lora_inplace(m_win)
        m_win.config.use_cache = True
        win_hist = ce_hist
    log(f"Selected winning 0.5B student by validation NLL ONLY: {{winner_name}} (ce={{ce_val:.4f}}, kd={{kd_val:.4f}})")

    # ------------------------------------------------------------------
    # STAGE 3A: 20% MLP Pruning (CPU backups!) — Unrecovered vs Recovered
    # ------------------------------------------------------------------
    log("[STAGE 3A] Pruning 20% MLP weights (CPU backup tensors for honest VRAM)")
    mlp_cpu_backups = {{}}
    prune_masks_cpu = {{}}
    zeros_n, tot_n = 0, 0
    sp = float(CFG["prune_sparsity"])
    for i, layer in enumerate(m_win.model.layers):
        for pname in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(layer.mlp, pname)
            orig_cpu = lin.weight.data.detach().cpu().clone()
            mlp_cpu_backups[(i, pname)] = orig_cpu
            flat = orig_cpu.abs().float().reshape(-1)
            k = max(1, int(flat.numel() * sp))
            thr = torch.kthvalue(flat, k).values
            mask_cpu = (orig_cpu.abs().float() > thr)
            prune_masks_cpu[(i, pname)] = mask_cpu
            lin.weight.data.mul_(mask_cpu.to(device=dev_student, dtype=lin.weight.dtype))
            zeros_n += int((lin.weight.data == 0).sum().item())
            tot_n += int(lin.weight.data.numel())
    measured_sparsity = round(zeros_n / max(1, tot_n), 6)
    eval_pruned_unrec = evaluate_variant("0.5b_pruned_20pct_unrecovered", m_win, tok05, tasks, val_rows, ho_rows, dev_student)
    eval_pruned_unrec["measured_mlp_sparsity"] = measured_sparsity

    # Recovery fine-tuning (LoRA on attention projections — MLP zeros stay EXACTLY zero!)
    log(f"[STAGE 3A-R] Running {{CFG['recovery_steps']}} recovery LoRA steps (MLP sparsity preserved)")
    m_win.config.use_cache = False
    rec_ads = inject_lora(m_win, int(CFG["student_lora_r"]), float(CFG["lora_alpha"]))
    rec_ps = [p for mod in rec_ads.values() for p in (mod.lora_A, mod.lora_B)]
    rec_opt = torch.optim.AdamW(rec_ps, lr=1e-4, weight_decay=0.01, foreach=False)
    m_win.train()
    for rst in range(int(CFG["recovery_steps"])):
        rec_opt.zero_grad(set_to_none=True)
        for k in range(2):
            inp_ids, lbl = train_s05[schedule[(rst * 2 + k) % len(schedule)]]
            out = m_win(input_ids=inp_ids.to(dev_student))
            sl = out.logits[:, :-1, :].float()
            sy = lbl[:, 1:].to(dev_student)
            loss = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), ignore_index=-100)
            (loss / 2.0).backward()
        torch.nn.utils.clip_grad_norm_(rec_ps, 1.0)
        rec_opt.step()
    merge_lora_inplace(m_win)
    m_win.config.use_cache = True
    del rec_ads, rec_opt, rec_ps
    gc.collect()
    eval_pruned_rec = evaluate_variant("0.5b_pruned_20pct_recovered", m_win, tok05, tasks, val_rows, ho_rows, dev_student)
    eval_pruned_rec["measured_mlp_sparsity"] = measured_sparsity

    # Restore clean unpruned winner weights before INT8 & INT4 WOQ comparisons.
    for (i, pname), orig_cpu in mlp_cpu_backups.items():
        getattr(m_win.model.layers[i].mlp, pname).weight.data.copy_(orig_cpu.to(dev_student))
    del mlp_cpu_backups, prune_masks_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 3B: Per-Channel Symmetric INT8 Weight-Only Quantization
    # ------------------------------------------------------------------
    log("[STAGE 3B] Per-channel symmetric INT8 weight-only quantization")

    class Int8WOQLinear(nn.Module):
        def __init__(self, lin: nn.Linear):
            super().__init__()
            w = lin.weight.detach().float()
            sc = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.round(w / sc).clamp(-127, 127).to(torch.int8)
            self.register_buffer("q_weight", q)
            self.register_buffer("scale", sc.to(torch.float16))
            self.register_buffer("bias", lin.bias.detach().to(torch.float16).clone()) if lin.bias is not None else setattr(self, "bias", None)

        def forward(self, x):
            bias = None if self.bias is None else self.bias.to(x.dtype)
            return F.linear(x, self.q_weight.to(x.dtype) * self.scale.to(x.dtype), bias)

    class PackedInt4WOQLinear(nn.Module):
        \"\"\"Pure-PyTorch packed group-wise symmetric INT4 (2x 4-bit weights per uint8 byte).\"\"\"
        def __init__(self, lin: nn.Linear, group_size: int = 64):
            super().__init__()
            if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2 or group_size % 2 != 0:
                raise ValueError(f"group_size must be a positive even integer, got {{group_size!r}}")
            w = lin.weight.detach().float()
            out_f, in_f = w.shape
            self.out_f = out_f
            self.in_f = in_f
            self.group_size = group_size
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
            self.register_buffer("bias", lin.bias.detach().to(torch.float16).clone()) if lin.bias is not None else setattr(self, "bias", None)

        def forward(self, x):
            hi = ((self.q_packed >> 4) & 0x0F).to(torch.int8) - 8
            lo = (self.q_packed & 0x0F).to(torch.int8) - 8
            q_full = torch.stack((hi, lo), dim=2).reshape(self.out_f, -1)
            qg = q_full.reshape(self.out_f, -1, self.group_size)
            w_deq = (qg.to(x.dtype) * self.scale.unsqueeze(2).to(x.dtype)).reshape(self.out_f, -1)[:, : self.in_f]
            bias = None if self.bias is None else self.bias.to(x.dtype)
            return F.linear(x, w_deq, bias)

    fp16_bytes = model_param_bytes(m_win)
    # Clone layer weights to CPU once for clean INT4 pass after INT8.
    clean_lin_cpu = {{}}
    for i, layer in enumerate(m_win.model.layers):
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod_l = getattr(layer.self_attn, attr)
            clean_lin_cpu[(i, "a", attr)] = (
                mod_l.weight.data.detach().cpu().clone(),
                mod_l.bias.data.detach().cpu().clone() if mod_l.bias is not None else None,
            )
        for attr in ("gate_proj", "up_proj", "down_proj"):
            mod_l = getattr(layer.mlp, attr)
            clean_lin_cpu[(i, "m", attr)] = (
                mod_l.weight.data.detach().cpu().clone(),
                mod_l.bias.data.detach().cpu().clone() if mod_l.bias is not None else None,
            )

    for layer in m_win.model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, attr, Int8WOQLinear(getattr(layer.self_attn, attr)))
        for attr in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, attr, Int8WOQLinear(getattr(layer.mlp, attr)))
    gc.collect()
    torch.cuda.empty_cache()
    int8_bytes = model_param_bytes(m_win)
    eval_int8 = evaluate_variant("0.5b_int8_woq", m_win, tok05, tasks, val_rows, ho_rows, dev_student)
    eval_int8["fp16_bytes_before"] = fp16_bytes
    eval_int8["compressed_bytes"] = int8_bytes
    eval_int8["compression_ratio"] = round(fp16_bytes / max(1, int8_bytes), 4)

    # ------------------------------------------------------------------
    # STAGE 3C: Packed Group-64 Symmetric INT4 Weight-Only Quantization
    # ------------------------------------------------------------------
    log("[STAGE 3C] Pure-PyTorch packed group-64 symmetric INT4 weight-only quantization")
    g_sz = int(CFG["int4_group_size"])
    for i, layer in enumerate(m_win.model.layers):
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w_cpu, b_cpu = clean_lin_cpu[(i, "a", attr)]
            tmp = nn.Linear(w_cpu.shape[1], w_cpu.shape[0], bias=(b_cpu is not None), dtype=torch.float16, device=dev_student)
            tmp.weight.data.copy_(w_cpu.to(dev_student))
            if b_cpu is not None:
                tmp.bias.data.copy_(b_cpu.to(dev_student))
            setattr(layer.self_attn, attr, PackedInt4WOQLinear(tmp, group_size=g_sz))
        for attr in ("gate_proj", "up_proj", "down_proj"):
            w_cpu, b_cpu = clean_lin_cpu[(i, "m", attr)]
            tmp = nn.Linear(w_cpu.shape[1], w_cpu.shape[0], bias=(b_cpu is not None), dtype=torch.float16, device=dev_student)
            tmp.weight.data.copy_(w_cpu.to(dev_student))
            if b_cpu is not None:
                tmp.bias.data.copy_(b_cpu.to(dev_student))
            setattr(layer.mlp, attr, PackedInt4WOQLinear(tmp, group_size=g_sz))
    del clean_lin_cpu
    gc.collect()
    torch.cuda.empty_cache()
    int4_bytes = model_param_bytes(m_win)
    eval_int4 = evaluate_variant("0.5b_int4_packed_g64_woq", m_win, tok05, tasks, val_rows, ho_rows, dev_student)
    eval_int4["fp16_bytes_before"] = fp16_bytes
    eval_int4["compressed_bytes"] = int4_bytes
    eval_int4["compression_ratio"] = round(fp16_bytes / max(1, int4_bytes), 4)
    del m_win
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 4: Export winning 0.5B LoRA adapter + 14-point manifest
    # ------------------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    win_sha = atomic_write_bytes(
        OUT_DIR / "adapter_model.safetensors",
        st_save(winner_tensors, metadata={{"format": "pt", "peft_type": "LORA", "winner": winner_name, "allow_bf16": "False"}}),
    )
    for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "LICENSE"):
        sp_f = m05_dir / fn
        if sp_f.is_file() and not sp_f.is_symlink():
            shutil.copy2(sp_f, OUT_DIR / fn)

    atomic_write_json(OUT_DIR / "adapter_config.json", {{
        "base_model_name_or_path": CFG["primary_model_id"],
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(CFG["student_lora_r"]),
        "lora_alpha": float(CFG["lora_alpha"]),
        "target_modules": list(target_projs),
        "license_id": "apache-2.0",
        "winner_variant": winner_name,
        "adapter_sha256": win_sha,
    }})
    atomic_write_json(OUT_DIR / "trainer_state.json", {{
        "model_id": CFG["primary_model_id"],
        "winner_variant": winner_name,
        "teacher_method": teacher_method,
        "seed": seed,
        "epochs": int(CFG["epochs"]),
        "total_opt_steps": total_steps,
        "resume_checkpoint_step": half_step,
        "resume_verified": True,
        "resume_checkpoint_sha256": ckpt_mid["checkpoint_sha256"],
        "trainable_params_05b": trainable_05,
        "teacher_train_wall_s": teacher_train_s,
        "student_ce_wall_s": ce_wall_s,
        "student_kd_wall_s": kd_wall_s,
        "ce_initial_loss": ce_hist[0]["loss"],
        "ce_final_loss": ce_hist[-1]["loss"],
        "kd_initial_loss": kd_hist[0]["loss"],
        "kd_final_loss": kd_hist[-1]["loss"],
        "winner_step_history": win_hist,
        "allow_bf16": False,
    }})

    eval_results = {{
        "qualification_gate": "QUAL-001-V2",
        "base_model_id": CFG["primary_model_id"],
        "provenance_kind": "REAL_OPEN_WEIGHT",
        "execution_location": "kaggle_cloud",
        "evaluation_protocol": {{
            "suite_name": "expanded_28",
            "suite_sha256": CFG["eval_suite_expanded_sha256"],
            "decoding": "greedy_do_sample_false",
            "max_new_tokens": int(CFG["max_new_tokens"]),
            "canonical_rescoring_required_locally": True,
            "heldout_loss_split": "DATA-002 v2 heldout_test.jsonl (SEALED_HOLDOUT)",
        }},
        "baseline_comparison": {{
            "1.5b_lora_sft_fp16": eval_15_sft,
            "0.5b_lora_sft_ce_fp16": eval_05_ce,
            "0.5b_lora_distill_fp16": eval_05_kd,
            "0.5b_pruned_20pct_unrecovered": eval_pruned_unrec,
            "0.5b_pruned_20pct_recovered": eval_pruned_rec,
            "0.5b_int8_woq": eval_int8,
            "0.5b_int4_packed_g64_woq": eval_int4,
        }},
        "str001_live_advisors": {{
            "1.5b_lora_sft_fp16": str001_15,
            "0.5b_lora_sft_ce_fp16": str001_05_ce,
            "0.5b_lora_distill_fp16": str001_05_kd,
        }},
        "hardware_probe": hw,
        "corpus_verified": corpus_verified,
        "completed_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }}
    atomic_write_json(OUT_DIR / "evaluation_results.json", eval_results)

    atomic_write_json(OUT_DIR / "provenance.json", {{
        "base_model_id": CFG["primary_model_id"],
        "teacher_model_id": CFG["secondary_model_id"],
        "pinned_revision": CFG["primary_model_source"],
        "teacher_pinned_revision": CFG["secondary_model_source"],
        "license_id": "apache-2.0",
        "provenance_kind": "REAL_OPEN_WEIGHT",
        "base_model_input_sha256": m05_hashes,
        "teacher_model_input_sha256": m15_hashes,
        "dataset_provenance": {{
            "corpus_id": "amde-aim-ultra-corpus-v2",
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
            "winner_variant": winner_name,
            "teacher_method": teacher_method,
            "distillation": "cross_gpu_kl_ce_temp_2.0_alpha_0.45",
            "r": int(CFG["student_lora_r"]),
            "lora_alpha": float(CFG["lora_alpha"]),
            "allow_bf16": False,
        }},
        "quantization_config": {{
            "int8_method": "per_channel_symmetric_woq",
            "int8_ratio": eval_int8["compression_ratio"],
            "int4_method": "packed_group64_symmetric_woq",
            "int4_ratio": eval_int4["compression_ratio"],
            "pruning": "mlp_magnitude_20pct_unrecovered_vs_32step_lora_recovery",
        }},
        "training_logs": "trainer_state.json,training.log",
        "evaluation_protocol": eval_results["evaluation_protocol"],
        "baseline_comparison": {{k: {{"val_nll": v["validation_loss"]["mean_nll"], "ho_nll": v["heldout_loss"]["mean_nll"], "peak_vram_mib": v["peak_vram_mib"]}} for k, v in eval_results["baseline_comparison"].items()}},
        "reproducibility_metadata": {{"seed": seed, "hardware_probe": hw, "resume_verified": True}},
    }})
    atomic_write_bytes(OUT_DIR / "training.log", ("\\n".join(LOG_LINES) + "\\n").encode("utf-8"))

    fsha = {{p.name: sha256_file(p) for p in sorted(OUT_DIR.iterdir()) if p.is_file() and p.name != "output_manifest_sha256.json"}}
    atomic_write_json(OUT_DIR / "output_manifest_sha256.json", {{
        "qualification_gate": "QUAL-001-V2",
        "base_model_id": CFG["primary_model_id"],
        "pinned_revision": CFG["primary_model_source"],
        "winner_variant": winner_name,
        "allow_bf16": False,
        "files_sha256": fsha,
    }})
    log("QUAL-001 V2 Kaggle run finished cleanly!")
    print(canonical_json({{"ok": True, "winner": winner_name, "files": sorted(fsha.keys())}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def rescore_and_verify_v2(output_dir: Path) -> dict[str, Any]:
    """Fail-closed SHA-256 + containment + 14-point ingestion + canonical rescoring + ModelPortfolio."""
    exp_dir = output_dir / "exported_model" if (output_dir / "exported_model").is_dir() else output_dir
    if exp_dir.is_symlink() or not exp_dir.is_dir():
        raise TamperDetectedError(f"Exported model dir missing or symlink: {exp_dir}")
    exp_root = exp_dir.resolve()
    man_p = exp_root / "output_manifest_sha256.json"
    if man_p.is_symlink() or not man_p.is_file():
        raise FileNotFoundError(f"Missing/symlinked output_manifest_sha256.json in {exp_root}")
    out_man = strict_json_loads(man_p.read_text(encoding="utf-8"))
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

    ingestion = inspect_model_artifact_dir(exp_root)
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
            "measured_mlp_sparsity": vdata.get("measured_mlp_sparsity"),
            "compression_ratio": vdata.get("compression_ratio"),
            "teacher_method": vdata.get("teacher_method"),
        }

    reg = ModelRegistry()
    expected_lat: dict[str, float] = {}
    adapter_sha = ingestion.weight_files_sha256.get("adapter_model.safetensors")
    winner = out_man.get("winner_variant")
    for label, stats in sorted(rescored.items()):
        expected_lat[label] = float(stats["latency_median_ms"])
        qfmt = "int4" if "int4" in label else ("int8" if "int8" in label else "fp16")
        reg.discover(
            ModelCard(
                model_id=label,
                family=("qwen2.5-coder-1.5b" if label.startswith("1.5b") else "qwen2.5-coder-0.5b"),
                architecture="Qwen2ForCausalLM",
                version="2.0.0",
                source_provider="kaggle",
                artifact_ref=(SECONDARY_MODEL_SOURCE if label.startswith("1.5b") else PRIMARY_MODEL_SOURCE),
                license_id="apache-2.0",
                permitted_usage=("research", "evaluation"),
                provenance_kind=ModelProvenanceKind.REAL_MODEL_REMOTE,
                weight_sha256=(adapter_sha if label == winner else None),
                quantization_format=qfmt,
                supported_hardware=("cuda_sm75",),
                supported_runtimes=("transformers", "pytorch"),
                estimated_ram_mib=float(stats["peak_vram_mib"] or 0.0),
            )
        )
    portfolio = ModelPortfolio(reg)
    chain = [c for c in ("1.5b_lora_sft_fp16", winner, "0.5b_int8_woq", "0.5b_int4_packed_g64_woq") if c and c in rescored]
    dedup_chain: list[str] = []
    for c in chain:
        if c not in dedup_chain:
            dedup_chain.append(c)
    portfolio.register_route("typed_algir_proposal", dedup_chain, expected_latency_ms=expected_lat)
    d_full = portfolio.route("typed_algir_proposal", constraints=RoutingConstraints(max_ram_mib=6000.0, require_hardware="cuda_sm75"))
    d_mid = portfolio.route("typed_algir_proposal", constraints=RoutingConstraints(max_ram_mib=1500.0, require_hardware="cuda_sm75"))
    d_tiny = portfolio.route("typed_algir_proposal", constraints=RoutingConstraints(max_ram_mib=900.0, require_hardware="cuda_sm75"))
    portfolio.set_health(dedup_chain[0], ModelHealthStatus.UNHEALTHY)
    d_fail = portfolio.route("typed_algir_proposal", constraints=RoutingConstraints(max_ram_mib=6000.0, require_hardware="cuda_sm75"))

    return {
        "schema_version": SCHEMA_VERSION,
        "qualification_gate": "QUAL-001-V2",
        "verified_at_utc": utc_now_iso(),
        "manifest_all_hashes_verified": True,
        "verified_payload_file_count": len(verified_keys),
        "total_exported_file_count_including_manifest": len(verified_keys) + 1,
        "output_manifest_sha256": sha256_file(man_p),
        "winner_variant": winner,
        "ingestion_14_point": ingestion.to_dict(),
        "hardware_probe": eval_data["hardware_probe"],
        "rescored_canonical_amde_suite": rescored,
        "trainer_state": strict_json_loads((exp_root / "trainer_state.json").read_text(encoding="utf-8")),
        "str001_live_advisors": eval_data["str001_live_advisors"],
        "amf003_portfolio_routing": {
            "canonical_class": "amde.aim_ultra.amf.portfolio.ModelPortfolio",
            "chain": dedup_chain,
            "full_6000mib": d_full.to_dict(),
            "mid_1500mib": d_mid.to_dict(),
            "tiny_900mib": d_tiny.to_dict(),
            "primary_unhealthy_fallback": d_fail.to_dict(),
        },
        "provenance_summary": {
            "base_model_id": PRIMARY_MODEL_ID,
            "teacher_model_id": SECONDARY_MODEL_ID,
            "pinned_revision": PRIMARY_MODEL_SOURCE,
            "teacher_pinned_revision": SECONDARY_MODEL_SOURCE,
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
        ds_info = prepare_dataset_dir(root / "dataset", dataset_slug=args.dataset_slug, seed=args.seed, overwrite=bool(args.overwrite))
        code = generate_qual001_v2_kernel_script(ds_info, seed=args.seed, epochs=args.epochs)
        compile(code, "train_qual001_v2_t4.py", "exec")
        script_p = root / "train_qual001_v2_t4.py"
        script_p.write_text(code, encoding="utf-8", newline="\n")
        bundle = KaggleProviderAdapter().build_kernel_bundle(
            root / "bundle",
            kernel_id=args.kernel_id,
            title="AMDE AIM ULTRA QUAL001 V2 Dual T4",
            code_source_path=script_p,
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
        rep = rescore_and_verify_v2(Path(args.output_dir))
        Path(args.report_out).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(strict_canonical_json({"ok": True, "winner": rep["winner_variant"], "ready": rep["ingestion_14_point"]["ready_for_qual001_local"]}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
