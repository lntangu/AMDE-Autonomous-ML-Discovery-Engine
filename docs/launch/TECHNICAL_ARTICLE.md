# Technical Deep Dive: Why We Built an AutoML System Allowed to Lose Its Own Benchmark

**Status:** `PREPARED — FOR OWNER REVIEW (Dev.to / Hashnode / Personal Engineering Blog Draft)`  

---

## 1. The Credibility Problem in AutoML

Benchmark papers and open-source tools almost always win their own leaderboards. When every framework finishes #1 in its own README, practicing ML engineers rightly stop trusting synthetic leaderboards and fall back to simple gradient-boosted trees or established heavyweights.

When building **AMDE (`amde-automl`)**, we asked two different questions:
1. Can a lightweight MIT-licensed Python classifier give engineers **audit-grade traceability** (duplicate-aware splits, training-only preprocessing, non-dominated accuracy-vs-latency Pareto frontiers, and a SHA-256 SQLite WAL `EventLedger`) without requiring Docker, a JVM, or cloud API keys?
2. Can we pair it with a pure-NumPy symbolic optimizer discovery lab (`amde.v6`) **and** a category-separated benchmarking harness (`amde-arena`) where AMDE competes against AutoGluon, FLAML, XGBoost, LightGBM, and CatBoost under identical frozen offline limits — and actually publish the raw losing bundles?

---

## 2. Inside Track A: Production Tabular AutoML (`AMDEClassifier`)

`AMDEClassifier` adheres to scikit-learn's `BaseEstimator` / `ClassifierMixin` contract while enforcing three guardrails inside `fit()`:

1. **Duplicate-Aware Splits & Strict Train-Only Fitting:** `duplicate_aware_train_val_split` groups exact duplicate feature vectors before splitting train/validation folds, preventing inflated validation scores on real-world tables. `TabularPreprocessor` fits imputers, encoders, and scalers strictly on `X_train`.
2. **Multi-Objective Pareto Tracking (`ParetoArchive`) & Super Learner:** Instead of discarding slower or faster models, `AMDE4Engine` keeps the non-dominated frontier across `(-val_score, batch_latency_ms, peak_memory_mb)`. `DynamicStackingEnsemble` selects Top-K diverse model families across LightGBM, XGBoost, CatBoost, RandomForest, HistGradientBoosting, MLP, Linear, and KernelSVC, fits out-of-fold probabilities, and trains an L2 meta-learner.
3. **SHA-256 SQLite WAL `EventLedger`:** An asynchronous background writer thread hashes sequential records (`seq | prev_hash | event_id | experiment_id | event_type | payload_json | timestamp`) from `GENESIS`, providing tamper-evidence against accidental or silent log edits.

### Concrete Engineering Fix: Eliminating 4 Seconds of Wasted Startup

During profiling on Windows (`Core i7-8850H` + `Quadro P2000`) and WSL2 Linux (`Python 3.14`), we measured two stealth bottlenecks:
- `from amde import AMDEClassifier` took `3.7s–4.1s` because `amde/__init__.py` eagerly imported `sklearn`, `engine`, and `wrapper` even when running CLI metadata commands.
- `HardwareProfile.detect()` took **`4.15s` on Windows** and **`2.83s` on Linux** because finding `nvidia-smi` triggered an unconditional cold `import torch`!

Two surgical fixes eliminated the waste with zero behavior regressions:
- **PEP 562 Lazy Root Exports (`src/amde/__init__.py`):** `import amde` dropped from `3.71s -> 0.084s` (Linux) and `3.78s -> 0.122s` (Windows) — **31x–44x faster**.
- **Non-Blocking `nvidia-smi` + `importlib.metadata` Probe (`src/amde/hardware/profile.py`):** Queries GPU name, VRAM, and compute capability (`~0.14s`) without pulling multi-hundred-MB `torch` into RAM on `+cpu` wheels or unless CUDA PyTorch execution is actually needed.

---

## 3. Inside Track B: SE-QDM Symbolic Optimizer Discovery (`amde.v6`)

`amde.v6` explores stateful optimization rules `(m_t, v_t, delta_t)` over 22 bounded vectorized NumPy operators (`AlgIR`):
- **Equality Saturation (`EGraph`):** Merges syntactically distinct but algebraically equivalent graphs (such as `add(a, 0)` vs `a` or commutative swaps) before spending evaluations.
- **3-Trajectory `BehavioralProbe`:** Cheaply rejects inert zero-gradient or non-descent rules before full task evaluation.
- **4D `BehavioralMAPElites` & Wake-Sleep `MotifLibrary`:** Preserves structural/behavioral niches across update magnitudes and momentum ratios, plus `ControlledMetaDiscovery` with strict validation rollback.

---

## 4. Forensic Lessons from Championship Arena V1 -> V2 -> V2.1

Building our own benchmarking platform surfaced three classic benchmarking pitfalls in our very first Docker run (`V1`, workflow `48036091355`), which we repaired openly in `V2` (`48052375157`) and `V2.1` (`48059725331`) while preserving V1 immutably:

1. **Pitfall 1 — Mixing Systems With Single Models:** V1 normalized ranks across `complete_automl_system` and `model_only` together. V2 enforces `cross_category_ranking_prohibited=true`, evaluating AutoGluon / FLAML / AMDE strictly separately from XGBoost / CatBoost / LightGBM.
2. **Pitfall 2 — Task × Seed Pseudoreplication:** Treating `8 tasks × 5 seeds` as 40 independent samples inflates statistical significance. V2 clusters seeds by independent task family (`n_units=8`) and applies exact sign-flip permutation tests with Holm correction — turning artificial ties into honest `INCONCLUSIVE` verdicts.
3. **Pitfall 3 — Overloaded `independent_replication` Labels:** In V2, deterministically re-running candidates locally on the same host set `independent_replication_verified=True`. V2.1 separated `deterministic_repeat_verified` (`105/105`), `independent_process_reproduced` (`3/105`), and `independent_runner_verified` (`0/105` — waiting on third-party reproduction).

### What the Raw V2 / V2.1 Numbers Actually Say
- **AutoML IID (`7` OpenML datasets, 20s CPU Docker sandbox):** `autogluon_tabular` (`1.5714` rank) > `flaml_automl` (`2.1429`) > `amde_v5_classifier` (`2.2857`, `30/40` ok because classification-only `AMDEClassifier` rejected the 2 regression tasks), `INCONCLUSIVE` ($p=0.1406$).
- **Discovery (`budget=32` & `15s` compute) & Fresh Referee OOD:** `random_search_discovery` placed #1 ahead of `amde_v6_full` (`INCONCLUSIVE`, $p=0.8984$ / $p=0.3906$), and tuned `AdamW` (`0.7187`) beat the top discovered candidate (`0.6769`) on `fresh_referee_ood_v2`.

---

## 5. Why Share This Openly?

Because engineers don't need another toy benchmark claiming "+12% SOTA". If you need maximum black-box tabular accuracy across classification and regression today, use **AutoGluon** or **FLAML**. If you want an MIT-licensed Python classifier with built-in split-leakage checks, latency/accuracy Pareto selection, SHA-256 SQLite audit ledgers, and an experimental symbolic discovery + statistical benchmarking playground you can verify line by line, run `python examples/quickstart.py` and tell us what you find.
