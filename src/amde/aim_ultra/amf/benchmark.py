"""AMDE-specific model evaluation suite separating automated correctness from subjective quality."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import time
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

_logger = logging.getLogger(__name__)

from ..contracts import (
    CanonicalRecord,
    ContractValidationError,
    ModelProvenanceKind,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    require_optional_finite_float,
    sha256_canonical,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
)
from ..ir import AlgIRProgram, validate_program
from ..resource_v2 import sample_process_memory_mib

AMDE_TASK_CATEGORIES: tuple[str, ...] = (
    "algorithm_reasoning",
    "typed_algir_proposal",
    "structured_output_validity",
    "experiment_planning",
    "failure_diagnosis",
    "tool_calling_orchestration",
    "long_context_analysis",
)


@dataclass(frozen=True)
class BenchmarkTask(CanonicalRecord):
    task_id: str
    category: str
    prompt: str
    expected: dict[str, Any]
    is_heldout: bool = False
    context_tokens_est: int = 64

    def __post_init__(self) -> None:
        require_non_empty_str(self.task_id, "task_id")
        if self.category not in AMDE_TASK_CATEGORIES:
            raise ValueError(f"Unknown AMDE benchmark category: {self.category!r}")
        object.__setattr__(self, "expected", dict(self.expected))


@dataclass(frozen=True)
class ModelOutput(CanonicalRecord):
    text: str
    confidence: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    subjective_score: float | None = None  # Kept strictly separate from automated correctness!
    gpu_vram_mib: float | None = None

    def __post_init__(self) -> None:
        require_optional_finite_float(self.confidence, "confidence", min_value=0.0, max_value=1.0)
        require_int_not_bool(self.tokens_in, "tokens_in", min_value=0)
        require_int_not_bool(self.tokens_out, "tokens_out", min_value=0)
        require_finite_float(self.cost_usd, "cost_usd", min_value=0.0)
        require_optional_finite_float(self.subjective_score, "subjective_score", min_value=0.0, max_value=1.0)
        require_optional_finite_float(self.gpu_vram_mib, "gpu_vram_mib", min_value=0.0)


@dataclass(frozen=True)
class TaskEvalResult(CanonicalRecord):
    task_id: str
    category: str
    is_heldout: bool
    correct: bool
    invalid_output: bool
    auto_score: float
    subjective_score: float | None
    confidence: float | None
    latency_ms: float
    tokens_in: int
    tokens_out: int
    cost_usd: float
    reason: str


@dataclass(frozen=True)
class ModelBenchmarkReport(CanonicalRecord):
    model_id: str
    suite_sha256: str
    provenance_kind: ModelProvenanceKind
    is_fixture_simulated: bool
    task_count: int
    overall_accuracy: float
    heldout_accuracy: float | None
    invalid_output_rate: float
    brier_score: float | None
    ece_calibration: float | None
    mean_latency_ms: float
    throughput_tasks_per_s: float
    peak_rss_mib: float | None
    peak_vram_mib: float | None
    total_tokens: int
    total_cost_usd: float
    context_efficiency: float | None
    subjective_mean_separate: float | None
    per_category: dict[str, dict[str, Any]]
    results: tuple[TaskEvalResult, ...]
    evaluated_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION
    latency_median_ms: float | None = None
    latency_p95_ms: float | None = None

    def __post_init__(self) -> None:
        require_int_not_bool(self.task_count, "task_count", min_value=0)
        require_int_not_bool(self.total_tokens, "total_tokens", min_value=0)
        require_finite_float(self.overall_accuracy, "overall_accuracy", min_value=0.0, max_value=1.0)
        if self.heldout_accuracy is not None:
            require_finite_float(self.heldout_accuracy, "heldout_accuracy", min_value=0.0, max_value=1.0)
        require_finite_float(self.invalid_output_rate, "invalid_output_rate", min_value=0.0, max_value=1.0)
        if self.brier_score is not None:
            require_finite_float(self.brier_score, "brier_score", min_value=0.0, max_value=1.0)
        if self.ece_calibration is not None:
            require_finite_float(self.ece_calibration, "ece_calibration", min_value=0.0, max_value=1.0)
        require_finite_float(self.mean_latency_ms, "mean_latency_ms", min_value=0.0)
        require_finite_float(self.throughput_tasks_per_s, "throughput_tasks_per_s", min_value=0.0)
        require_finite_float(self.total_cost_usd, "total_cost_usd", min_value=0.0)
        for opt_name in ("peak_rss_mib", "peak_vram_mib", "latency_median_ms", "latency_p95_ms"):
            val = getattr(self, opt_name)
            if val is not None:
                require_finite_float(val, opt_name, min_value=0.0)


def _score_task(task: BenchmarkTask, out: ModelOutput) -> tuple[bool, bool, float, str]:
    """Deterministic automated scorer (zero subjective contamination)."""
    cat = task.category
    if cat == "typed_algir_proposal":
        try:
            parsed = strict_json_loads(out.text)
            prog = AlgIRProgram.from_dict(parsed)
            validate_program(prog)
            return True, False, 1.0, f"valid_algir:{prog.structural_hash()[:12]}"
        except Exception as exc:
            return False, True, 0.0, f"invalid_algir:{type(exc).__name__}"

    if cat == "structured_output_validity":
        try:
            parsed = strict_json_loads(out.text)
            if not isinstance(parsed, dict):
                return False, True, 0.0, "not_json_object"
            req_keys = task.expected.get("required_keys", [])
            missing = [k for k in req_keys if k not in parsed]
            if missing:
                return False, True, 0.0, f"missing_keys:{missing}"
            return True, False, 1.0, "valid_schema"
        except Exception as exc:
            return False, True, 0.0, f"invalid_json:{type(exc).__name__}"

    if cat == "tool_calling_orchestration":
        try:
            parsed = strict_json_loads(out.text)
            ok = (
                isinstance(parsed, dict)
                and parsed.get("tool") == task.expected.get("tool")
                and isinstance(parsed.get("args"), dict)
                and strict_canonical_json(parsed.get("args")) == strict_canonical_json(task.expected.get("args"))
            )
            return ok, False, (1.0 if ok else 0.0), ("tool_match" if ok else "tool_mismatch")
        except Exception as exc:
            return False, True, 0.0, f"invalid_tool_json:{type(exc).__name__}"

    # JSON keyword/answer exactness for reasoning, planning, diagnosis, long-context tasks
    try:
        parsed = strict_json_loads(out.text)
        if not isinstance(parsed, dict):
            return False, True, 0.0, "not_json_object"
        ans_key = task.expected.get("answer_key", "answer")
        if ans_key not in parsed:
            return False, True, 0.0, f"missing_answer_key:{ans_key}"
        actual = str(parsed[ans_key]).strip().lower()
        target = str(task.expected.get("answer", "")).strip().lower()
        if not target:
            return False, False, 0.0, "empty_expected_answer"
        ok = actual == target
        return ok, False, (1.0 if ok else 0.0), ("answer_match" if ok else f"mismatch:{actual}!={target}")
    except Exception as exc:
        return False, True, 0.0, f"invalid_json:{type(exc).__name__}"


def _compute_brier_and_ece(results: Sequence[TaskEvalResult], bins: int = 5) -> tuple[float | None, float | None]:
    paired = [(r.confidence, 1.0 if r.correct else 0.0) for r in results if r.confidence is not None]
    if not paired:
        return None, None
    brier = sum((c - y) ** 2 for c, y in paired) / float(len(paired))
    ece = 0.0
    for bi in range(bins):
        lo = bi / bins
        hi = (bi + 1) / bins
        bucket = [(c, y) for c, y in paired if (lo <= c < hi or (bi == bins - 1 and c == 1.0))]
        if not bucket:
            continue
        avg_c = sum(c for c, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / len(paired)) * abs(avg_c - avg_y)
    return round(brier, 6), round(ece, 6)


def _percentile_sorted(sorted_vals: Sequence[float], pct: float) -> float | None:
    """Deterministic linear-interpolation percentile over pre-sorted finite floats."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - float(lo)
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


class AMDEBenchmarkSuite:
    """Offline reproducible AMDE-specific model evaluator."""

    def __init__(self, tasks: Sequence[BenchmarkTask]) -> None:
        if not tasks:
            raise ValueError("Benchmark suite must contain at least one task")
        self.tasks = tuple(tasks)
        self.suite_sha256 = sha256_canonical([t.to_dict() for t in self.tasks])

    def evaluate(
        self,
        model_id: str,
        predict_fn: Callable[[BenchmarkTask], ModelOutput],
        *,
        provenance_kind: ModelProvenanceKind = ModelProvenanceKind.FIXTURE_SIMULATED,
    ) -> ModelBenchmarkReport:
        require_non_empty_str(model_id, "model_id")
        results: list[TaskEvalResult] = []
        peak_rss: float | None = None
        peak_vram: float | None = None
        t_suite0 = time.perf_counter()

        for task in self.tasks:
            t0 = time.perf_counter()
            out = predict_fn(task)
            lat_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            if out.confidence is not None:
                require_finite_float(out.confidence, "confidence", min_value=0.0, max_value=1.0)
            correct, invalid, auto_score, reason = _score_task(task, out)
            rss, _, _ = sample_process_memory_mib()
            if rss is not None and (peak_rss is None or rss > peak_rss):
                peak_rss = rss
            if out.gpu_vram_mib is not None and (peak_vram is None or out.gpu_vram_mib > peak_vram):
                peak_vram = out.gpu_vram_mib
            results.append(
                TaskEvalResult(
                    task_id=task.task_id,
                    category=task.category,
                    is_heldout=task.is_heldout,
                    correct=correct,
                    invalid_output=invalid,
                    auto_score=auto_score,
                    subjective_score=out.subjective_score,
                    confidence=out.confidence,
                    latency_ms=round(lat_ms, 4),
                    tokens_in=int(out.tokens_in),
                    tokens_out=int(out.tokens_out),
                    cost_usd=float(out.cost_usd),
                    reason=reason,
                )
            )

        total_s = max(1e-9, time.perf_counter() - t_suite0)
        n = len(results)
        overall_acc = sum(1 for r in results if r.correct) / float(n)
        ho = [r for r in results if r.is_heldout]
        ho_acc = (sum(1 for r in ho if r.correct) / float(len(ho))) if ho else None
        inv_rate = sum(1 for r in results if r.invalid_output) / float(n)
        brier, ece = _compute_brier_and_ece(results)
        total_tok = sum(r.tokens_in + r.tokens_out for r in results)
        total_cost = round(sum(r.cost_usd for r in results), 8)
        subj = [r.subjective_score for r in results if r.subjective_score is not None]
        subj_mean = (sum(subj) / len(subj)) if subj else None
        ctx_eff = (sum(r.auto_score for r in results) / max(1.0, float(total_tok) / 100.0)) if total_tok > 0 else None

        sorted_lat = sorted(r.latency_ms for r in results)
        lat_median = _percentile_sorted(sorted_lat, 50.0)
        lat_p95 = _percentile_sorted(sorted_lat, 95.0)

        per_cat: dict[str, dict[str, Any]] = {}
        for cat in AMDE_TASK_CATEGORIES:
            sub = [r for r in results if r.category == cat]
            if not sub:
                continue
            sub_sorted_lat = sorted(r.latency_ms for r in sub)
            sub_med = _percentile_sorted(sub_sorted_lat, 50.0)
            sub_p95 = _percentile_sorted(sub_sorted_lat, 95.0)
            per_cat[cat] = {
                "count": len(sub),
                "accuracy": round(sum(1 for r in sub if r.correct) / len(sub), 6),
                "invalid_output_rate": round(sum(1 for r in sub if r.invalid_output) / len(sub), 6),
                "mean_latency_ms": round(sum(r.latency_ms for r in sub) / len(sub), 4),
                "latency_median_ms": None if sub_med is None else round(sub_med, 4),
                "latency_p95_ms": None if sub_p95 is None else round(sub_p95, 4),
            }

        return ModelBenchmarkReport(
            model_id=model_id,
            suite_sha256=self.suite_sha256,
            provenance_kind=provenance_kind,
            is_fixture_simulated=(provenance_kind == ModelProvenanceKind.FIXTURE_SIMULATED),
            task_count=n,
            overall_accuracy=round(overall_acc, 6),
            heldout_accuracy=None if ho_acc is None else round(ho_acc, 6),
            invalid_output_rate=round(inv_rate, 6),
            brier_score=brier,
            ece_calibration=ece,
            mean_latency_ms=round(sum(r.latency_ms for r in results) / n, 4),
            throughput_tasks_per_s=round(n / total_s, 3),
            peak_rss_mib=peak_rss,
            peak_vram_mib=peak_vram,
            total_tokens=total_tok,
            total_cost_usd=total_cost,
            context_efficiency=None if ctx_eff is None else round(ctx_eff, 6),
            subjective_mean_separate=None if subj_mean is None else round(subj_mean, 6),
            per_category=per_cat,
            results=tuple(results),
            latency_median_ms=None if lat_median is None else round(lat_median, 4),
            latency_p95_ms=None if lat_p95 is None else round(lat_p95, 4),
        )


def build_default_amde_benchmark_suite() -> AMDEBenchmarkSuite:
    """Deterministic 8-task suite spanning all 7 AMDE-specific evaluation categories + held-out split."""
    return AMDEBenchmarkSuite(
        [
            BenchmarkTask(
                task_id="amde_algo_01",
                category="algorithm_reasoning",
                prompt="Classify DSE change adding a cached macro composed of existing operators.",
                expected={"answer_key": "answer", "answer": "type_1_macro"},
            ),
            BenchmarkTask(
                task_id="amde_ir_01",
                category="typed_algir_proposal",
                prompt="Emit a valid typed AlgIR v2 momentum optimizer JSON.",
                expected={},
            ),
            BenchmarkTask(
                task_id="amde_struct_01",
                category="structured_output_validity",
                prompt="Emit JSON containing keys decision, policy_hash, and evidence_sha256.",
                expected={"required_keys": ["decision", "policy_hash", "evidence_sha256"]},
            ),
            BenchmarkTask(
                task_id="amde_plan_01",
                category="experiment_planning",
                prompt="Which statistical adjustment controls family-wise error rate across comparisons?",
                expected={"answer_key": "answer", "answer": "holm_bonferroni"},
            ),
            BenchmarkTask(
                task_id="amde_diag_01",
                category="failure_diagnosis",
                prompt="Root cause of two arms having 5x speed gap when one uses Python and one uses Rust?",
                expected={"answer_key": "answer", "answer": "backend_confound"},
            ),
            BenchmarkTask(
                task_id="amde_tool_01",
                category="tool_calling_orchestration",
                prompt="Call verify_candidate with backend=compiled_numpy and steps=12.",
                expected={"tool": "verify_candidate", "args": {"backend": "compiled_numpy", "steps": 12}},
            ),
            BenchmarkTask(
                task_id="amde_ctx_01",
                category="long_context_analysis",
                prompt=("Baseline reference log entry. " * 20) + "Given protected baseline v7.1.1, which SHA must never be modified?",
                expected={"answer_key": "answer", "answer": "7b033ec7e48f44dcb48f5de8e227ae3a91621c46"},
                context_tokens_est=128,
            ),
            BenchmarkTask(
                task_id="amde_algo_ho_01",
                category="algorithm_reasoning",
                prompt="Is determinism self-check equivalent to independent semantic verification?",
                expected={"answer_key": "answer", "answer": "no"},
                is_heldout=True,
            ),
        ]
    )


def build_expanded_amde_benchmark_suite() -> AMDEBenchmarkSuite:
    """Deterministic 28-task AMDE suite spanning all 7 categories with held-out tasks in every category."""
    return AMDEBenchmarkSuite(
        [
            # 1. algorithm_reasoning (4 tasks: 2 dev + 2 heldout)
            BenchmarkTask(
                task_id="exp_algo_01",
                category="algorithm_reasoning",
                prompt="Classify DSE change introducing an operator whose semantics cannot be expressed in the prior AlgIR basis.",
                expected={"answer_key": "answer", "answer": "type_3_new_semantics"},
            ),
            BenchmarkTask(
                task_id="exp_algo_02",
                category="algorithm_reasoning",
                prompt="Which verification check compares compiled_numpy step outputs against independent scalar semantics?",
                expected={"answer_key": "answer", "answer": "differential_check"},
            ),
            BenchmarkTask(
                task_id="exp_algo_ho_01",
                category="algorithm_reasoning",
                prompt="Does vector-weight lerp in AlgIR v2 fall back cleanly to compiled_numpy when native C99 is requested?",
                expected={"answer_key": "answer", "answer": "yes"},
                is_heldout=True,
            ),
            BenchmarkTask(
                task_id="exp_algo_ho_02",
                category="algorithm_reasoning",
                prompt="Can a proposer or LLM adapter promote a candidate model to ACTIVE without VERIFIER authority?",
                expected={"answer_key": "answer", "answer": "no"},
                is_heldout=True,
            ),
            # 2. typed_algir_proposal (4 tasks: 2 dev + 2 heldout)
            BenchmarkTask(
                task_id="exp_ir_01",
                category="typed_algir_proposal",
                prompt="Emit a valid typed AlgIR v2 SGD update program JSON using register g and scalar lr.",
                expected={},
            ),
            BenchmarkTask(
                task_id="exp_ir_02",
                category="typed_algir_proposal",
                prompt="Emit a valid typed AlgIR v2 Adam-like adaptive optimizer JSON using m and v registers.",
                expected={},
            ),
            BenchmarkTask(
                task_id="exp_ir_ho_01",
                category="typed_algir_proposal",
                prompt="Emit a valid typed AlgIR v2 sign-momentum optimizer JSON bounded within static cost limits.",
                expected={},
                is_heldout=True,
            ),
            BenchmarkTask(
                task_id="exp_ir_ho_02",
                category="typed_algir_proposal",
                prompt="Emit a valid typed AlgIR v2 clipped gradient descent JSON using clip_unit and div_pos.",
                expected={},
                is_heldout=True,
            ),
            # 3. structured_output_validity (4 tasks: 2 dev + 2 heldout)
            BenchmarkTask(
                task_id="exp_struct_01",
                category="structured_output_validity",
                prompt="Return JSON containing keys hypothesis_id, minimum_effect, and analysis_plan.",
                expected={"required_keys": ["hypothesis_id", "minimum_effect", "analysis_plan"]},
            ),
            BenchmarkTask(
                task_id="exp_struct_02",
                category="structured_output_validity",
                prompt="Return JSON containing keys backend_id, fallback_from, and fallback_reason.",
                expected={"required_keys": ["backend_id", "fallback_from", "fallback_reason"]},
            ),
            BenchmarkTask(
                task_id="exp_struct_ho_01",
                category="structured_output_validity",
                prompt="Return JSON containing keys corpus_id, overlap_count, and leakage_audit_passed.",
                expected={"required_keys": ["corpus_id", "overlap_count", "leakage_audit_passed"]},
                is_heldout=True,
            ),
            BenchmarkTask(
                task_id="exp_struct_ho_02",
                category="structured_output_validity",
                prompt="Return JSON containing keys checkpoint_sha256, allow_bf16, and peak_vram_mib.",
                expected={"required_keys": ["checkpoint_sha256", "allow_bf16", "peak_vram_mib"]},
                is_heldout=True,
            ),
            # 4. experiment_planning (4 tasks: 2 dev + 2 heldout)
            BenchmarkTask(
                task_id="exp_plan_01",
                category="experiment_planning",
                prompt="Which resampling method computes confidence intervals over generator-family clusters?",
                expected={"answer_key": "answer", "answer": "cluster_bootstrap"},
            ),
            BenchmarkTask(
                task_id="exp_plan_02",
                category="experiment_planning",
                prompt="Which SplitRole is strictly forbidden during continual training corpus export?",
                expected={"answer_key": "answer", "answer": "sealed_holdout"},
            ),
            BenchmarkTask(
                task_id="exp_plan_ho_01",
                category="experiment_planning",
                prompt="What minimum trial count N is mandated by the AIM ULTRA repeated-trial statistical protocol?",
                expected={"answer_key": "answer", "answer": "5"},
                is_heldout=True,
            ),
            BenchmarkTask(
                task_id="exp_plan_ho_02",
                category="experiment_planning",
                prompt="Which optimization ordering must run before quantization to avoid post-quantization distortion?",
                expected={"answer_key": "answer", "answer": "pruning"},
                is_heldout=True,
            ),
            # 5. failure_diagnosis (4 tasks: 2 dev + 2 heldout)
            BenchmarkTask(
                task_id="exp_diag_01",
                category="failure_diagnosis",
                prompt="Diagnose why a T4 sm_75 training job failed when BF16 Tensor Cores were requested.",
                expected={"answer_key": "answer", "answer": "bf16_unsupported_on_sm75"},
            ),
            BenchmarkTask(
                task_id="exp_diag_02",
                category="failure_diagnosis",
                prompt="Diagnose why an isolated worker exceeded 2 GiB cgroup memory.max with swap=0.",
                expected={"answer_key": "answer", "answer": "oom_killed"},
            ),
            BenchmarkTask(
                task_id="exp_diag_ho_01",
                category="failure_diagnosis",
                prompt="Diagnose why an optimization child was rejected after exceeding max_allowed_accuracy_drop.",
                expected={"answer_key": "answer", "answer": "model_regression"},
                is_heldout=True,
            ),
            BenchmarkTask(
                task_id="exp_diag_ho_02",
                category="failure_diagnosis",
                prompt="Diagnose why ContinualKnowledgeStore routed an incoming verified entry with conflicting value to quarantine.",
                expected={"answer_key": "answer", "answer": "contradiction_detected"},
                is_heldout=True,
            ),
            # 6. tool_calling_orchestration (4 tasks: 2 dev + 2 heldout)
            BenchmarkTask(
                task_id="exp_tool_01",
                category="tool_calling_orchestration",
                prompt="Call audit_split_leakage with split_kind=grouped and seed=11.",
                expected={"tool": "audit_split_leakage", "args": {"seed": 11, "split_kind": "grouped"}},
            ),
            BenchmarkTask(
                task_id="exp_tool_02",
                category="tool_calling_orchestration",
                prompt="Call check_eligibility with model_id=qwen25_coder_05b and require_weight_fingerprint=true.",
                expected={"tool": "check_eligibility", "args": {"model_id": "qwen25_coder_05b", "require_weight_fingerprint": True}},
            ),
            BenchmarkTask(
                task_id="exp_tool_ho_01",
                category="tool_calling_orchestration",
                prompt="Call decontaminate_against_eval with ngram_size=13 and raise_on_overlap=true.",
                expected={"tool": "decontaminate_against_eval", "args": {"ngram_size": 13, "raise_on_overlap": True}},
                is_heldout=True,
            ),
            BenchmarkTask(
                task_id="exp_tool_ho_02",
                category="tool_calling_orchestration",
                prompt="Call rollback_slot with slot=algir_proposer and reason=latency_regression.",
                expected={"tool": "rollback_slot", "args": {"reason": "latency_regression", "slot": "algir_proposer"}},
                is_heldout=True,
            ),
            # 7. long_context_analysis (4 tasks: 2 dev + 2 heldout)
            BenchmarkTask(
                task_id="exp_ctx_01",
                category="long_context_analysis",
                prompt=("Cycle telemetry observation packet nominal. " * 24)
                + "In the Kaggle T4 hardware profile, what boolean value must allow_bf16 have?",
                expected={"answer_key": "answer", "answer": "false"},
                context_tokens_est=160,
            ),
            BenchmarkTask(
                task_id="exp_ctx_02",
                category="long_context_analysis",
                prompt=("Research manifest provenance verification chunk OK. " * 24)
                + "Which host memory ceiling in GiB is enforced for Track B cgroup v2 qualification?",
                expected={"answer_key": "answer", "answer": "2"},
                context_tokens_est=160,
            ),
            BenchmarkTask(
                task_id="exp_ctx_ho_01",
                category="long_context_analysis",
                prompt=("Independent verifier replay ledger audit segment clean. " * 24)
                + "What is the protected release manifest filename whose SHA256SUMS digest aedc09d1 must stay byte-identical?",
                expected={"answer_key": "answer", "answer": "sha256sums.txt"},
                is_heldout=True,
                context_tokens_est=176,
            ),
            BenchmarkTask(
                task_id="exp_ctx_ho_02",
                category="long_context_analysis",
                prompt=("WAL transaction checkpoint committed with synchronous=FULL. " * 24)
                + "Which SQLite journal mode is required by WalEventLedger?",
                expected={"answer_key": "answer", "answer": "wal"},
                is_heldout=True,
                context_tokens_est=176,
            ),
        ]
    )


@runtime_checkable
class ModelPredictorContract(Protocol):
    """Unified predictor contract for fixture, local Transformers, and subprocess evaluators."""

    def __call__(self, task: BenchmarkTask) -> ModelOutput: ...


_WINDOWS_RESERVED_DEVICE_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def validate_local_model_path(model_path: str | Path) -> Path:
    """Validate a local model directory path against symlinks, traversal, and Windows device names."""
    raw = str(model_path)
    if not raw.strip():
        raise ContractValidationError("model_path must be non-empty")
    if any(ord(ch) < 32 for ch in raw):
        raise ContractValidationError(f"Control character rejected in model_path: {raw!r}")
    if raw.startswith("-"):
        raise ContractValidationError(f"Leading dash rejected in model_path: {raw!r}")

    target = Path(model_path)
    parts = target.parts[1:] if target.is_absolute() and target.anchor else target.parts
    for part in parts:
        if part in ("", ".", ".."):
            raise ContractValidationError(f"Traversal segment rejected in model_path: {raw!r}")
        if part.endswith(".") or part.endswith(" "):
            raise ContractValidationError(f"Trailing dot or space rejected in model_path: {raw!r}")
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_DEVICE_NAMES:
            raise ContractValidationError(f"Reserved Windows device name rejected in model_path: {raw!r}")

    # Check target and every existing ancestor for symlinks before resolving.
    cur = target
    while True:
        if cur.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at model_path: {cur}")
        if cur.parent == cur:
            break
        cur = cur.parent
    return target


def resolve_cuda_dtype_policy(
    requested_dtype: str = "auto",
    *,
    device_type: str = "cpu",
    compute_capability: tuple[int, int] | None = None,
    allow_bf16: bool | None = None,
) -> tuple[str, bool]:
    """Enforce allow_bf16=False on sm_61 (P2000) / sm_75 (T4) and pre-Ampere CUDA GPUs."""
    req = requested_dtype.strip().lower()
    alias_map = {
        "auto": "auto",
        "fp32": "float32",
        "float32": "float32",
        "fp16": "float16",
        "float16": "float16",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
    }
    if req not in alias_map:
        raise ContractValidationError(f"Unsupported torch_dtype {requested_dtype!r}")
    norm = alias_map[req]

    if device_type.startswith("cuda"):
        if compute_capability is not None:
            major, minor = int(compute_capability[0]), int(compute_capability[1])
            sm = major * 10 + minor
            if sm in (61, 75) or major < 8:
                effective_allow_bf16 = False
                if norm == "bfloat16":
                    raise ContractValidationError(
                        f"bfloat16 is disallowed on CUDA sm_{sm} (allow_bf16=False)"
                    )
                resolved = "float16" if norm == "auto" else norm
                return resolved, effective_allow_bf16
        effective_allow_bf16 = False if allow_bf16 is None else bool(allow_bf16)
        if norm == "bfloat16" and not effective_allow_bf16:
            raise ContractValidationError("bfloat16 requested while allow_bf16=False")
        if norm == "auto":
            return ("bfloat16" if effective_allow_bf16 else "float16"), effective_allow_bf16
        return norm, effective_allow_bf16

    effective_allow_bf16 = False if allow_bf16 is None else bool(allow_bf16)
    if norm == "bfloat16" and not effective_allow_bf16:
        raise ContractValidationError("bfloat16 requested on CPU while allow_bf16=False")
    resolved = "float32" if norm == "auto" else norm
    return resolved, effective_allow_bf16


class LocalTransformersPredictor:
    """Lazy-loading local Hugging Face Transformers predictor with hardware-honest dtype & VRAM tracking.

    Strictly never imports `torch` or `transformers` at module import time.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_id: str | None = None,
        device: str = "auto",
        torch_dtype: str = "auto",
        allow_bf16: bool | None = None,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 0.0,
        local_files_only: bool = True,
        trust_remote_code: bool = False,
        use_chat_template: bool = True,
        provenance_kind: ModelProvenanceKind = ModelProvenanceKind.REAL_MODEL_LOCAL,
    ) -> None:
        self.validated_path = validate_local_model_path(model_path)
        self.model_path = str(self.validated_path)
        self.model_id = model_id or self.validated_path.name or self.model_path
        self.requested_device = require_non_empty_str(device, "device", max_len=32)
        self.requested_dtype = require_non_empty_str(torch_dtype, "torch_dtype", max_len=32)
        self._requested_allow_bf16 = allow_bf16
        self.max_new_tokens = require_int_not_bool(max_new_tokens, "max_new_tokens", min_value=1, max_value=4096)
        self.do_sample = bool(do_sample)
        self.temperature = require_finite_float(temperature, "temperature", min_value=0.0, max_value=2.0)
        self.local_files_only = bool(local_files_only)
        self.trust_remote_code = bool(trust_remote_code)
        self.use_chat_template = bool(use_chat_template)
        self.provenance_kind = provenance_kind

        self.allow_bf16: bool = False
        self.resolved_dtype: str = "float32"
        self.resolved_device: str = "cpu"
        self._device_index: int = 0
        self._compute_capability: tuple[int, int] | None = None
        self._loaded: bool = False
        self._torch: Any = None
        self._tokenizer: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._loaded:
            return
        validated = validate_local_model_path(self.validated_path)
        if not validated.exists():
            raise FileNotFoundError(f"Local model directory does not exist: {validated}")

        import torch  # Lazy import ONLY inside load()
        from transformers import AutoModelForCausalLM, AutoTokenizer  # Lazy import ONLY inside load()

        req_dev = self.requested_device.strip().lower()
        if req_dev == "auto":
            use_cuda = bool(torch.cuda.is_available())
            device_str = "cuda:0" if use_cuda else "cpu"
        else:
            device_str = req_dev
            use_cuda = device_str.startswith("cuda")
            if use_cuda and not torch.cuda.is_available():
                raise ContractValidationError("CUDA device requested but torch.cuda.is_available() is False")

        dev_index = 0
        cap: tuple[int, int] | None = None
        if use_cuda:
            if ":" in device_str:
                dev_index = int(device_str.split(":", 1)[1])
            cap = tuple(int(x) for x in torch.cuda.get_device_capability(dev_index))

        resolved_dtype_name, eff_allow_bf16 = resolve_cuda_dtype_policy(
            self.requested_dtype,
            device_type=("cuda" if use_cuda else "cpu"),
            compute_capability=cap,
            allow_bf16=self._requested_allow_bf16,
        )
        dtype_obj = getattr(torch, resolved_dtype_name)

        tokenizer = AutoTokenizer.from_pretrained(
            str(validated),
            local_files_only=self.local_files_only,
            trust_remote_code=self.trust_remote_code,
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(validated),
            torch_dtype=dtype_obj,
            local_files_only=self.local_files_only,
            trust_remote_code=self.trust_remote_code,
        )
        model = model.to(device_str)
        model.eval()

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self.resolved_device = device_str
        self._device_index = dev_index
        self._compute_capability = cap
        self.resolved_dtype = resolved_dtype_name
        self.allow_bf16 = eff_allow_bf16
        self._loaded = True

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._loaded = False
        if self._torch is not None and self.resolved_device.startswith("cuda"):
            try:
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
            except Exception as exc:
                _logger.debug("torch.cuda.empty_cache failed on device %s: %s", self._device_index, exc)

    def _format_prompt(self, prompt: str) -> str:
        if self.use_chat_template and hasattr(self._tokenizer, "apply_chat_template"):
            chat_tpl = getattr(self._tokenizer, "chat_template", None)
            if chat_tpl:
                try:
                    return str(
                        self._tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                except Exception:
                    return prompt
        return prompt

    def __call__(self, task: BenchmarkTask) -> ModelOutput:
        if not self._loaded:
            self.load()
        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model

        prompt_text = self._format_prompt(task.prompt)
        encoded = tokenizer(prompt_text, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.resolved_device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.resolved_device)
        tokens_in = int(input_ids.shape[-1])

        is_cuda = self.resolved_device.startswith("cuda") and bool(torch.cuda.is_available())
        if is_cuda:
            try:
                torch.cuda.reset_peak_memory_stats(self._device_index)
            except Exception as exc:
                _logger.debug("torch.cuda.reset_peak_memory_stats failed on device %s: %s", self._device_index, exc)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
        }
        if self.do_sample and self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = int(pad_id)
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask

        with torch.inference_mode():
            outputs = model.generate(input_ids=input_ids, **gen_kwargs)

        if is_cuda:
            try:
                torch.cuda.synchronize(self._device_index)
            except Exception as exc:
                _logger.warning("torch.cuda.synchronize failed on device %s: %s", self._device_index, exc)

        seq = outputs[0]
        gen_ids = seq[tokens_in:] if int(seq.shape[-1]) >= tokens_in else seq
        tokens_out = int(gen_ids.shape[-1])
        decoded = str(tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()

        gpu_vram_mib: float | None = None
        if is_cuda:
            try:
                vram_bytes = int(torch.cuda.max_memory_allocated(self._device_index))
                gpu_vram_mib = round(vram_bytes / (1024.0 * 1024.0), 3)
            except Exception:
                gpu_vram_mib = None

        return ModelOutput(
            text=decoded,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            gpu_vram_mib=gpu_vram_mib,
        )
