# AMDE Championship Arena — FAQ

**Q1: Why are there no official winners shown in the leaderboard yet?**
Because an honest benchmark never fabricates official rankings. Only runs executed inside the sandboxed official runner with `RunOfficiality.OFFICIAL_SANDBOXED` under `results/arena/official/` appear in official standings. Until those tournaments complete, official sections display **`NO OFFICIAL CHAMPIONSHIP RESULTS YET`**.

**Q2: What happens if a competitor is not installed locally (e.g., AutoGluon, TabPFN, OpenEvolve)?**
`amde-arena entrants list --json` and `EntrantRegistry` probe the live environment via `importlib` metadata/imports and honestly report `NOT_INSTALLED`. Unsupported tasks (such as `AMDEClassifier` on regression targets) return `unsupported_task` without fabricating a wrapper score.

**Q3: Why does AutoML separate `complete_automl_system`, `model_only`, and `tabular_foundation_model`?**
Comparing an unfitted foundation model or single GBDT hyperparameter grid directly inside a multi-model stacked ensembler leaderboard confounds search strategy, ensembling, and zero-shot pretraining.

**Q4: Why are local runs under `results/arena/community/` marked non-official?**
Local developer runs (`SMOKE_NON_OFFICIAL` / `UNSANDBOXED_LOCAL_NON_OFFICIAL`) vary across hosts, thread pools, and optional dependencies, so they are displayed only under clearly labeled non-official community/smoke sections.

**Q5: Can Windows users run `amde-arena` directly?**
Yes. All core package code supports Python >=3.10 on Linux and Windows PowerShell (`python -m amde.arena.cli ...`), using pure-Python/NumPy/scikit-learn paths seamlessly when C99 native compilers or CUDA GPUs are absent, while `calibrate-planner` measures each machine cleanly instead of hardcoding Linux or P2000 thresholds.
