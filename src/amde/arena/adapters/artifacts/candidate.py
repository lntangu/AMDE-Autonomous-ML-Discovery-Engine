"""Versioned CandidateArtifact schema supporting AlgIR and extensible representations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from amde.v6.ir import AlgIRProgram, const_node, make_baseline_programs, make_op_node, var_node
from ...artifacts.hashing import canonical_json_sha256


@dataclass(frozen=True)
class CandidateArtifact:
    """Versioned algorithm artifact object for Championship 03 (Novelty & Generalization)."""

    algorithm_id: str
    algorithm_name: str
    representation_format: str  # algir_program | python_callable_ref
    program: Optional[AlgIRProgram]
    source_code: str
    mathematical_description: str
    parent_discovery_system: str
    parent_run_id: str
    source_commit: str
    candidate_structural_hash: str
    generation_history: dict[str, Any] = field(default_factory=dict)
    search_lineage: tuple[str, ...] = ()
    seed: int = 11
    evaluation_budget: int = 0
    known_baseline_comparisons: dict[str, Any] = field(default_factory=dict)
    dependencies: tuple[str, ...] = ("numpy>=1.24",)
    license_spdx: str = "MIT"
    reproduction_instructions: str = ""
    raw_program_payload: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_algir(
        cls,
        *,
        algorithm_id: str,
        algorithm_name: str,
        program: AlgIRProgram,
        parent_discovery_system: str,
        parent_run_id: str,
        source_commit: str = "local-builtin",
        seed: int = 11,
        evaluation_budget: int = 0,
        search_lineage: tuple[str, ...] = (),
        generation_history: Optional[dict[str, Any]] = None,
        known_baseline_comparisons: Optional[dict[str, Any]] = None,
        reproduction_instructions: str = "",
    ) -> "CandidateArtifact":
        pretty = program.describe()
        payload = program.to_dict()
        return cls(
            algorithm_id=algorithm_id,
            algorithm_name=algorithm_name,
            representation_format="algir_program",
            program=program,
            source_code=pretty,
            mathematical_description=pretty,
            parent_discovery_system=parent_discovery_system,
            parent_run_id=parent_run_id,
            source_commit=source_commit,
            candidate_structural_hash=program.structural_hash(),
            generation_history=generation_history or {},
            search_lineage=search_lineage,
            seed=seed,
            evaluation_budget=evaluation_budget,
            known_baseline_comparisons=known_baseline_comparisons or {},
            reproduction_instructions=reproduction_instructions
            or f"amde-arena reproduce --artifact <bundle_or_artifact.json> --seed {seed}",
            raw_program_payload=payload,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "CandidateArtifact":
        fmt = str(raw.get("representation_format", "algir_program"))
        prog_raw = raw.get("raw_program_payload") or raw.get("program")
        prog: Optional[AlgIRProgram] = None
        if fmt == "algir_program" and isinstance(prog_raw, Mapping):
            prog = AlgIRProgram.from_dict(prog_raw)
            shash = prog.structural_hash()
            src_code = str(raw.get("source_code") or prog.describe())
        else:
            shash = str(raw.get("candidate_structural_hash") or canonical_json_sha256(raw))
            src_code = str(raw.get("source_code", ""))
        return cls(
            algorithm_id=str(raw["algorithm_id"]),
            algorithm_name=str(raw["algorithm_name"]),
            representation_format=fmt,
            program=prog,
            source_code=src_code,
            mathematical_description=str(raw.get("mathematical_description", src_code)),
            parent_discovery_system=str(raw.get("parent_discovery_system", "external_submission")),
            parent_run_id=str(raw.get("parent_run_id", "manual")),
            source_commit=str(raw.get("source_commit", "local-builtin")),
            candidate_structural_hash=shash,
            generation_history=dict(raw.get("generation_history", {})),
            search_lineage=tuple(raw.get("search_lineage", ())),
            seed=int(raw.get("seed", 11)),
            evaluation_budget=int(raw.get("evaluation_budget", 0)),
            known_baseline_comparisons=dict(raw.get("known_baseline_comparisons", {})),
            dependencies=tuple(raw.get("dependencies", ("numpy>=1.24",))),
            license_spdx=str(raw.get("license_spdx", "MIT")),
            reproduction_instructions=str(raw.get("reproduction_instructions", "")),
            raw_program_payload=dict(prog_raw) if isinstance(prog_raw, Mapping) else {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "algorithm_name": self.algorithm_name,
            "representation_format": self.representation_format,
            "source_code": self.source_code,
            "mathematical_description": self.mathematical_description,
            "parent_discovery_system": self.parent_discovery_system,
            "parent_run_id": self.parent_run_id,
            "source_commit": self.source_commit,
            "candidate_structural_hash": self.candidate_structural_hash,
            "generation_history": dict(self.generation_history),
            "search_lineage": list(self.search_lineage),
            "seed": self.seed,
            "evaluation_budget": self.evaluation_budget,
            "known_baseline_comparisons": dict(self.known_baseline_comparisons),
            "dependencies": list(self.dependencies),
            "license_spdx": self.license_spdx,
            "reproduction_instructions": self.reproduction_instructions,
            "raw_program_payload": dict(self.raw_program_payload),
        }


def make_sample_candidate_artifacts() -> list[CandidateArtifact]:
    """Build deterministic AlgIR candidate artifacts covering novel-unreviewed, parameter-variant, and rediscovery cases."""
    baselines = make_baseline_programs()
    cand_novel_prog = AlgIRProgram(
        m_expr=make_op_node("lerp", [var_node("m"), make_op_node("softsign", [var_node("g")]), const_node(0.15)]),
        v_expr=make_op_node("lerp", [var_node("v"), make_op_node("square", [var_node("g")]), const_node(0.02)]),
        delta_expr=make_op_node(
            "tanh",
            [
                make_op_node(
                    "div_pos",
                    [
                        var_node("m"),
                        make_op_node("add", [make_op_node("sqrt_abs", [var_node("v")]), const_node(0.01)]),
                    ],
                )
            ],
        ),
        name="smoke_softsign_tanh_momentum",
    )
    cand_param_prog = AlgIRProgram(
        m_expr=make_op_node("add", [make_op_node("mul", [const_node(0.5), var_node("m")]), var_node("g")]),
        v_expr=const_node(0.0),
        delta_expr=var_node("m"),
        name="smoke_momentum_param_tweak",
    )
    return [
        CandidateArtifact.from_algir(
            algorithm_id="cand_softsign_tanh_v1",
            algorithm_name="Softsign-Tanh Preconditioned Momentum (Smoke Candidate)",
            program=cand_novel_prog,
            parent_discovery_system="amde_v6_full",
            parent_run_id="smoke_seed11",
            seed=11,
            evaluation_budget=6,
        ),
        CandidateArtifact.from_algir(
            algorithm_id="cand_sign_momentum_param_v1",
            algorithm_name="Sign-Momentum Parameter Variant (Smoke Candidate)",
            program=cand_param_prog,
            parent_discovery_system="regularized_evolution_discovery",
            parent_run_id="smoke_seed11",
            seed=11,
            evaluation_budget=6,
        ),
        CandidateArtifact.from_algir(
            algorithm_id="cand_rediscovered_adam_v1",
            algorithm_name="Rediscovered Adam Reference (Control Artifact)",
            program=baselines["adam"],
            parent_discovery_system="random_search_discovery",
            parent_run_id="smoke_seed11",
            seed=11,
            evaluation_budget=6,
        ),
    ]
