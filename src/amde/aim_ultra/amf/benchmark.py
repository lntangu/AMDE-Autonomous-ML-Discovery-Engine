"""AMDE-specific model evaluation suite separating automated correctness from subjective quality."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Mapping, Sequence

from ..contracts import (
    CanonicalRecord,
    ModelProvenanceKind,
    SCHEMA_VERSION,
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
from ..resources import sample_process_memory_mib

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

        per_cat: dict[str, dict[str, Any]] = {}
        for cat in AMDE_TASK_CATEGORIES:
            sub = [r for r in results if r.category == cat]
            if not sub:
                continue
            per_cat[cat] = {
                "count": len(sub),
                "accuracy": round(sum(1 for r in sub if r.correct) / len(sub), 6),
                "invalid_output_rate": round(sum(1 for r in sub if r.invalid_output) / len(sub), 6),
                "mean_latency_ms": round(sum(r.latency_ms for r in sub) / len(sub), 4),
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
