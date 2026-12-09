# Launch Announcement Draft — AMDE V6

**Status:** `PREPARED — FOR OWNER REVIEW BEFORE PUBLISHING`  

---

# Introducing AMDE V6: Reproducible Tabular AutoML, Tamper-Evident Audit Trails, and Open Method Discovery

Most AutoML libraries optimize for one number on a leaderboard — and leave engineers guessing what happened inside the search loop:
- Which pipelines were evaluated, and how long did each phase actually take?
- Were preprocessors and validation splits cleanly isolated?
- Can I trade 0.3% accuracy for 10x lower batch inference latency?
- What happens when an autonomous discovery system *loses* against human baselines?

Today we are releasing **AMDE V6 (`amde-automl`)**, an MIT-licensed Python toolkit designed around reproducible, CPU-friendly tabular machine learning, experimental symbolic optimizer discovery, and honest open benchmarking.

## Three Cleanly Separated Subsystems

1. **Tabular AutoML Classifier (`AMDEClassifier`, `AMDE4Engine`):**  
   A scikit-learn-compatible classifier (`fit`, `predict`, `predict_proba`) that builds a Top-K `DynamicStackingEnsemble` across LightGBM, XGBoost, CatBoost, RandomForest, HistGradientBoosting, MLP, Linear, and KernelSVC pipelines. Every fit enforces training-only preprocessing (`TabularPreprocessor`), duplicate-aware splitting, optional single-use holdout gating (`SealedHoldoutTest`), 3D Pareto tracking `(loss, latency_ms, memory_mb)`, and a SHA-256 hash-chained SQLite WAL `EventLedger`.
2. **Experimental Symbolic Method Discovery (`amde.v6`, `amde-v6`):**  
   A pure-NumPy engine (`SE_QDM_Engine`) that searches typed stateful `AlgIR` optimizer graphs offline with congruence-closure `EGraph` canonicalization, 3-trajectory behavioral probing, 4D `BehavioralMAPElites`, wake-sleep motif extraction, and strict rollback validation (`ControlledMetaDiscovery`).
3. **AMDE Championship Arena (`amde-arena`, Protocol 1.0.0):**  
   An offline-containerizable competition harness separating complete AutoML systems from standalone models and discovery engines, using frozen dataset hashes and dataset-clustered Holm-adjusted statistics.

## Engineering Improvements Highlights

- **30x–44x Faster Cold Startup:** PEP 562 lazy exports (`import amde`: `~3.7s -> ~0.08–0.12s`) and cached `nvidia-smi` fast-path hardware detection (`HardwareProfile.detect()`: `~4.15s -> ~0.15s` on Windows without forcing a cold PyTorch import during short CPU fits).
- **Telescoping Budget Accounting:** Fixed phase-vs-total accounting boundaries including `EventLedger.close()` finalization across Linux and Windows Python 3.10–3.14.
- **10-Second Local Quickstart:** `python examples/quickstart.py` runs end-to-end on CPU without GPUs or API keys.

## Honest Benchmarks & Current Limitations

We publish losing and inconclusive runs openly ([Benchmark Transparency Ledger](BENCHMARK_TRANSPARENCY.md)):
- **`AMDEClassifier` supports classification only:** In Arena V2 (`official_automl_qual_v2`, 20s CPU sandbox), `autogluon_tabular` (rank `1.5714`) and `flaml_automl` (`2.1429`) placed ahead of `amde_v5_classifier` (`2.2857`, `INCONCLUSIVE` $p=0.1406$; AMDE rejected the 2 regression tasks as unsupported).
- **Tuned human optimizers still lead fresh unseen OOD tests:** In Arena V2.1 (`official_novelty_qual_v2_1`), `baseline_adamw` (`0.7187`) and `baseline_adam` (`0.7177`) beat the top discovered candidate (`0.6769`) on `fresh_referee_ood_v2`, and `0/105` candidates have independent third-party runner verification yet.

## Try It in 60 Seconds

```bash
pip install amde-automl
python examples/quickstart.py
```

- **Website & Saved Explorer:** https://amde-autonomous-ml-discovery-engine.pages.dev/
- **Repository & Docs:** https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine
- **Feedback & Independent Reproductions:** Open a GitHub Issue with your Python version, OS, and `amde-arena verify` output — we especially want to hear what fails on real-world tabular datasets or whether adding regression is your top priority.
