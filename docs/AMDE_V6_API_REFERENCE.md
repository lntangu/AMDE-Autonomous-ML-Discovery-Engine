# AMDE v6.0.0 API & CLI Reference (`amde.v6`)

> **Release Status (`6.0.0` Stable Package · Experimental `amde.v6` Module):** Distributed as part of `pip install amde-automl==6.0.0`. While the package release is `6.0.0` Stable, the symbolic discovery module `amde.v6` itself remains an experimental research track alongside Production `AMDEClassifier`.

## 1. Python SDK (`amde.v6`)

### Key Classes & Functions
- `SE_QDM_Engine(use_egraph=True, use_qd_archive=True, use_motif_library=True, use_constant_polish=True, use_behavioral_dedup=True, policy=None, method_label="AMDE_V6_Full")`
  - `.run(tasks, budget=120, seed=42, memory=None) -> dict[str, Any]`
  - Returns `"best_program"`, `"top_programs"`, `"best_fitness"`, `"best_lr"`, `"evals_consumed"`, `"algebraic_dups_skipped"`, `"behavioral_dups_skipped"`, `"probe_failures_skipped"`, `"motifs_extracted"`, `"motifs_used"`, `"qd_coverage"`, `"qd_score"`, `"wall_time_s"`, `"trajectory"`.
- `AlgIRProgram(m_expr, v_expr, delta_expr, name="candidate")`
  - `.describe() -> str`, `.structural_hash() -> str`, `.to_dict()`, `.from_dict(raw)`
- `make_baseline_programs() -> dict[str, AlgIRProgram]`
  - Returns native `sgd`, `momentum`, `nesterov`, `sign_sgd`, `adagrad`, `rmsprop`, `adam`, `adamw`, `lion`.
- `build_discovery_tasks()`, `build_validation_tasks()`, `SealedOODSuite()`
- `run_adversarial_checks(program, lr=0.03)`, `independent_pytorch_mlp_verify(program, program_lr=0.03, seeds=(11, 23, 37, 53, 71))`
- `ResearchMemory()` (context-managed SHA-256 hash-chained `EventLedger`)

## 2. CLI (`amde-v6`)

- `amde-v6 --version`: prints `amde-v6 6.0.0`.
- `amde-v6 info [--json]`: prints `amde.v6` research track metadata (`version`, `status`), `AlgIR` operators, and sandbox security notice.
- `amde-v6 baselines [--json]`: prints all 9 native `AlgIR` baselines and structural hashes.
- `amde-v6 verify [--baseline adam|lion|...] [--lr 0.03] [--json]`: runs differential + adversarial checks.
- `amde-v6 demo [--budget 12] [--seed 11] [--json]`: bounded local discovery run (`4 <= budget <= 60`).
