# AMDE v6.0.0b1 Technical Architecture (`src/amde/v6/`)

AMDE v6 sits cleanly beside the stable v5.x tabular AutoML stack (`amde.wrapper`, `amde.engine`) without altering v5 training or inference behavior.

## Module Inventory

| Module | Responsibility |
| :--- | :--- |
| [`src/amde/v6/ir.py`](../src/amde/v6/ir.py) | Typed AST (`SCALAR`, `VEC`), 22 safe vectorized NumPy ops, depth/node bounds, overflow guards, 9 native reference baselines (`sgd`, `momentum`, `nesterov`, `sign_sgd`, `adagrad`, `rmsprop`, `adam`, `adamw`, `lion`). |
| [`src/amde/v6/egraph.py`](../src/amde/v6/egraph.py) | Congruence-closure union-find `EGraph` with typed `(eclass, IRType)` extraction + 3-trajectory `BehavioralProbe` (`InertZeroUpdate`, `NonStationaryAtZeroGrad`, `AsymmetricOrNonDescent`). |
| [`src/amde/v6/qd_archive.py`](../src/amde/v6/qd_archive.py) | 4D behavioral grid (`BehavioralMAPElites`), curiosity tracking, scalar elite ablation (`ScalarEliteArchive`), and wake-sleep `MotifLibrary`. |
| [`src/amde/v6/operators.py`](../src/amde/v6/operators.py) | Typed subtree mutation, point constant/op mutation, crossover, motif graft, and E-Graph rewrite proposals. |
| [`src/amde/v6/meta_policy.py`](../src/amde/v6/meta_policy.py) | Exp3-style `OnlineOperatorBandit` + `ControlledMetaDiscovery` (`PROMOTED` vs `REJECTED_ROLLBACK`). |
| [`src/amde/v6/benchmarks.py`](../src/amde/v6/benchmarks.py) | Deterministic Discovery tier, Validation tier, and token-gated single-use `SealedOODSuite` (8 diverse problem families). |
| [`src/amde/v6/verifier.py`](../src/amde/v6/verifier.py) | Differential scalar-vs-vector agreement, adversarial stability/scaling checks, paired sign-flip + Holm-Bonferroni statistics, optional PyTorch MLP verifier. |
| [`src/amde/v6/sandbox.py`](../src/amde/v6/sandbox.py) | Spawn-isolated subprocess worker with strict wall-clock timeout and forced terminate/kill for candidate verification. |
| [`src/amde/v6/memory.py`](../src/amde/v6/memory.py) | SQLite WAL + SHA-256 hash-chained `EventLedger` persistence with clean explicit close/cleanup. |
| [`src/amde/v6/engine.py`](../src/amde/v6/engine.py) | `SE_QDM_Engine` + budget-accounted constant polishing + matched-budget `Random`, `StandardGP`, and `RegEvo_LionStyle` baselines. |
| [`src/amde/v6/cli.py`](../src/amde/v6/cli.py) | Safe bounded CLI (`amde-v6`: `info`, `baselines`, `verify`, `demo`). |
