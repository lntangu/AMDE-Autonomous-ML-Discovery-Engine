# AMDE V6 — Voice-Over Recording Script (Clear Spoken Cadence)

**Speaking Pace:** ~135 words per minute (~425 words total for ~3:10 runtime).

---

When an AutoML pipeline returns a winning model, three engineering questions matter immediately: What did it actually try? Were training and validation partitions kept isolated? And how does accuracy trade off against inference latency and memory?

AMDE — the Autonomous Machine Learning and Method Discovery Engine — is an open-source, MIT-licensed Python toolkit built around transparent, reproducible experimentation.

Instead of mixing everything into one black box, AMDE separates three subsystems cleanly. First, `AMDEClassifier`: a scikit-learn-compatible tabular Super Learner supporting LightGBM, XGBoost, CatBoost, tree ensembles, neural networks, linear models, and kernel SVMs on standard CPUs across Python 3.10 through 3.14. Second, `amde.v6`: an experimental pure-NumPy symbolic optimizer discovery engine using Saturation-Guided E-Graphs and 4D MAP-Elites over typed AlgIR computation graphs. Third, `amde-arena`: an offline-containerizable benchmarking platform with strict category separation and Holm-adjusted statistics.

Let's run the five-minute quickstart script locally on CPU with zero external API keys. First, AMDE detects host CPU and memory capabilities in under 0.2 seconds without eagerly importing heavy unused runtimes. Next, it splits the Breast Cancer dataset cleanly, fits preprocessors strictly on training folds, and explores candidates under a 10-second budget.

On the held-out test split, AMDE reaches over 96.5 percent accuracy and 0.995 ROC-AUC, preserving multiple non-dominated models along the accuracy-versus-latency Pareto frontier. Meanwhile, every trial and finalization phase is hashed into a tamper-evident SQLite Write-Ahead Log `EventLedger` verified from genesis to tip.

In Track B, the experimental `amde-v6` CLI discovers vectorized optimizer update rules over typed AlgIR graphs, checking differential agreement and adversarial stability in deterministic seeded runs.

Equally important is scientific honesty. We publish every inconclusive or losing result openly. In our offline Docker Arena V2 qualification, AutoGluon and FLAML ranked ahead of `AMDEClassifier` on IID mean rank — and AMDE failed on two regression datasets because regression is not supported yet. Likewise, on fresh unseen out-of-distribution tasks in V2.1, tuned AdamW and Adam still outperformed every discovered rule.

Install `amde-automl` with pip, run `python examples/quickstart.py` on your own machine, and verify any Championship Arena bundle yourself with `amde-arena verify`. Full code, documentation, and raw SHA-256 manifests are available on GitHub.
