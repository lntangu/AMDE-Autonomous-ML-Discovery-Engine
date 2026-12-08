"""Unified DiscoveryTask interface and DiscoverySystemAdapter protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence

from amde.v6.benchmarks import OptimizationTask
from amde.v6.ir import AlgIRProgram


@dataclass(frozen=True)
class DiscoveryTask:
    """Framework-agnostic discovery problem specification for Championship 02."""

    task_id: str
    problem_family: str
    tier: str  # discovery | validation | sealed_ood | referee
    dim: int
    steps: int
    seed: int
    valid_candidate_format: str = "algir_program"
    expected_output_schema: str = "amde-arena-algir-v1"
    known_baselines: tuple[str, ...] = ("adam", "adamw", "rmsprop", "lion", "sgd")
    underlying_task: Optional[OptimizationTask] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "problem_family": self.problem_family,
            "tier": self.tier,
            "dim": self.dim,
            "steps": self.steps,
            "seed": self.seed,
            "valid_candidate_format": self.valid_candidate_format,
            "expected_output_schema": self.expected_output_schema,
            "known_baselines": list(self.known_baselines),
            "metadata": dict(self.metadata),
        }


@dataclass
class LLMCostRecord:
    """Mandatory token/call/cost tracking for LLM-assisted discovery entrants."""

    uses_llm: bool = False
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    provider: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    num_calls: int = 0
    retries: int = 0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "uses_llm": self.uses_llm,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "provider": self.provider,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "num_calls": self.num_calls,
            "retries": self.retries,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


@dataclass
class DiscoveryRunResult:
    """Output returned by any DiscoverySystemAdapter."""

    entrant_id: str
    status: str  # ok | failed | not_installed | paper_reference_only | timeout
    best_program: Optional[AlgIRProgram]
    top_programs: list[AlgIRProgram] = field(default_factory=list)
    discovery_fitness: float = 0.0
    selected_lr: float = 0.03
    evals_consumed: int = 0
    generated_candidates: int = 0
    validated_candidates: int = 0
    wall_time_s: float = 0.0
    llm_cost: LLMCostRecord = field(default_factory=LLMCostRecord)
    trajectory: list[float] = field(default_factory=list)
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DiscoverySystemAdapter(Protocol):
    entrant_id: str

    def discover(
        self,
        tasks: Sequence[DiscoveryTask],
        *,
        budget: int,
        seed: int,
        time_budget_s: float,
    ) -> DiscoveryRunResult:
        ...
