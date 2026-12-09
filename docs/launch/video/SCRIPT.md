# AMDE V6 — 1080p Technical Product Demonstration Video Script

**Target Duration:** ~3 minutes 15 seconds (195 seconds)  
**Resolution / FPS:** 1920x1080 (16:9), 30 fps, H.264  
**Compliance Standard:** Strictly grounded in real AMDE executions, real CLI/quickstart terminal output, real static PWA browser capture, and verified Arena V2 / V2.1 standings. Zero fabricated metrics or unverified superiority claims.

---

## Scene-by-Scene Spoken & On-Screen Script

### [0:00 – 0:18] Scene 1 · The AutoML Auditability Gap
- **Visual:** Clean dark title card transitioning into the problem statement: black-box AutoML searches vs. reproducible engineering.
- **Narration / Captions:**  
  "When an AutoML pipeline picks a model, three engineering questions immediately follow: What did it actually try? Were train and validation splits isolated? And what is the latency-versus-accuracy trade-off? AMDE — the Autonomous Machine Learning and Method Discovery Engine — is an MIT-licensed Python toolkit built around those exact guarantees."

### [0:18 – 0:38] Scene 2 · Introducing AMDE & Three Cleanly Separated Subsystems
- **Visual:** Live 1080p capture of the AMDE public website hero, Overview cards, and SVG Architecture Diagram (`web/assets/architecture.svg`).
- **Narration / Captions:**  
  "AMDE ships three modular subsystems in a single lightweight CPU-friendly package for Python 3.10 to 3.14: Production tabular AutoML via `AMDEClassifier`, experimental pure-NumPy symbolic optimizer discovery via `amde.v6`, and an open benchmarking harness called Championship Arena."

### [0:38 – 1:15] Scene 3 · Real 10-Second Local Quickstart Execution
- **Visual:** Real terminal capture running `python examples/quickstart.py` on CPU (`load_breast_cancer`, `AMDEClassifier(time_budget=10, random_state=42)`).
- **Narration / Captions:**  
  "Let's run `examples/quickstart.py` locally with zero GPUs and zero external API keys. First, AMDE probes host hardware without blocking on cold PyTorch imports. Next, `AMDEClassifier` fits diverse LightGBM, XGBoost, CatBoost, tree ensemble, neural, linear, and SVM pipelines with training-only preprocessing and builds a Dynamic Stacking Ensemble."

### [1:15 – 1:45] Scene 4 · Real Metrics, Pareto Frontier & SHA-256 EventLedger
- **Visual:** Real matplotlib Pareto scatter plot generated from the captured quickstart run (`validation score` vs `inference latency ms`) + real terminal printout of `accuracy`, `ROC-AUC`, and `EventLedger.verify_chain()`.
- **Narration / Captions:**  
  "On the held-out Breast Cancer split, the 10-second run reached 96.5% to 97.2% test accuracy and 0.995+ ROC-AUC, preserving a non-dominated Pareto frontier of fast-versus-accurate candidates. Every search transition is logged into a SQLite Write-Ahead Log ledger and hash-chained with SHA-256 so casual tampering is detectable."

### [1:45 – 2:15] Scene 5 · Experimental Symbolic Optimizer Discovery (`amde.v6`)
- **Visual:** Real terminal capture of `SE_QDM_Engine` discovering an `AlgIR` update rule (`m_t`, `v_t`, `delta_t`) + live browser capture switching to the Symbolic Discovery tab on the web portal.
- **Narration / Captions:**  
  "In Track B, `amde.v6` uses Saturation-Guided E-Graphs, behavioral probes, and 4D MAP-Elites to evolve vectorized NumPy optimizer rules over typed `AlgIR` graphs. Each candidate carries a deterministic structural SHA-256 hash and undergoes adversarial scalar-vs-vector agreement checks."

### [2:15 – 2:45] Scene 6 · Championship Arena & Honest Negative Results
- **Visual:** Real matplotlib chart & live browser scroll of Championship Arena V2 & V2.1 standings (`autogluon_tabular`, `flaml_automl`, `amde_v5_classifier`, `random_search_discovery`, `baseline_adamw`).
- **Narration / Captions:**  
  "Credibility means publishing losses too. In our offline Docker Arena V2 qualification, AutoGluon and FLAML ranked ahead of `AMDEClassifier` — partly because AMDE v5 does not yet support regression. And in Discovery V2.1, tuned AdamW and Adam still outperformed every discovered rule on fresh unseen out-of-distribution tasks."

### [2:45 – 3:15] Scene 7 · Install, Verify & Contribute
- **Visual:** Real website Get Started & Documentation cards + closing card with exact CLI & PyPI commands.
- **Narration / Captions:**  
  "You can install `amde-automl` via pip, run `python examples/quickstart.py` in seconds, and independently verify every official Arena bundle with `amde-arena verify`. Star the repo, test it on your own datasets, and tell us what breaks."
