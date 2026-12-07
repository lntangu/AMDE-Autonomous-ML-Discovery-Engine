"""AMDE v6 Experimental Autonomous Method Discovery Package (`6.0.0b1` Public Beta).

Strictly isolated from AMDE v5.x production tabular AutoML (`amde.wrapper`, `amde.engine`).
"""

from __future__ import annotations

from .benchmarks import (
    OptimizationTask,
    SealedOODSuite,
    build_discovery_tasks,
    build_validation_tasks,
    evaluate_program_on_tasks,
    run_program_on_single_task,
)
from .egraph import BehavioralProbe, EGraph, ProbeResult, canonicalize_ir_node, canonicalize_program
from .engine import (
    SE_QDM_Engine,
    run_random_search_baseline,
    run_regularized_evolution_baseline,
    run_standard_gp_baseline,
)
from .ir import (
    AlgIRProgram,
    CandidateDivergenceError,
    IRNode,
    IRType,
    IRValidationError,
    OptimizerState,
    const_node,
    eval_ir_node,
    make_baseline_programs,
    make_op_node,
    step_program,
    var_node,
)
from .memory import ResearchMemory
from .meta_policy import ControlledMetaDiscovery, MetaDiscoveryResult, SearchPolicyGenome
from .qd_archive import BehavioralMAPElites, MotifLibrary, ScalarEliteArchive
from .sandbox import run_sandboxed_task
from .verifier import (
    independent_pytorch_mlp_verify,
    independent_scalar_step,
    run_adversarial_checks,
    statistical_ood_audit,
    verify_differential_agreement,
)

__all__ = [
    "AlgIRProgram",
    "BehavioralMAPElites",
    "BehavioralProbe",
    "CandidateDivergenceError",
    "ControlledMetaDiscovery",
    "EGraph",
    "IRNode",
    "IRType",
    "IRValidationError",
    "MetaDiscoveryResult",
    "MotifLibrary",
    "OptimizationTask",
    "OptimizerState",
    "ProbeResult",
    "ResearchMemory",
    "SE_QDM_Engine",
    "ScalarEliteArchive",
    "SealedOODSuite",
    "SearchPolicyGenome",
    "build_discovery_tasks",
    "build_validation_tasks",
    "canonicalize_ir_node",
    "canonicalize_program",
    "const_node",
    "eval_ir_node",
    "evaluate_program_on_tasks",
    "independent_pytorch_mlp_verify",
    "independent_scalar_step",
    "make_baseline_programs",
    "make_op_node",
    "run_adversarial_checks",
    "run_program_on_single_task",
    "run_random_search_baseline",
    "run_regularized_evolution_baseline",
    "run_sandboxed_task",
    "run_standard_gp_baseline",
    "statistical_ood_audit",
    "step_program",
    "var_node",
    "verify_differential_agreement",
]
