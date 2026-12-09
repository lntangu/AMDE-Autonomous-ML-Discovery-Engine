# Contributing to AMDE

Thank you for helping improve AMDE! Contributions across bug fixes, tabular AutoML features (such as regression support), Arena competitor adapters, documentation, and independent benchmark reproductions are welcome.

---

## 1. Local Development Setup

```bash
git clone https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git
cd AMDE-Autonomous-ML-Discovery-Engine
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,tabular,arena]"
```

Run the fast sanity check:

```bash
python examples/quickstart.py
python -m unittest tests.unit.test_startup_and_hardware_profile tests.unit.test_budget_accounting -v
```

---

## 2. Mandatory Verification Before Opening a Pull Request

Every PR must pass the full verification suite without relaxing assertions or suppressing warnings globally:

```bash
# 1. Bytecode compile check
python -m compileall -q src scripts tests

# 2. Regenerate & verify repository SHA-256 manifest
python scripts/generate_manifest.py
python scripts/verify_manifest.py

# 3. Full parallel unit + integration suite
python scripts/run_full_test_suite.py --integration-timeout 240 --total-timeout 1200

# 4. If editing web/ or scripts/v6/export_web_data.py:
python scripts/v6/verify_web_pwa.py
```

---

## 3. Non-Negotiable Engineering & Scientific Standards

1. **Preserve Historical Benchmark Evidence:** Never modify, overwrite, or delete immutable archived artifacts under `results/arena/official/`, `reports/arena/official_*`, `research/v6/artifacts/`, or `benchmarks/`. Create new versioned run IDs for new campaigns.
2. **Honest Benchmark Reporting:** Do not tune hyperparameters on sealed test sets, widen timing tolerances to hide accounting bugs, or label non-official local smoke runs as `OFFICIAL_SANDBOXED`.
3. **Preserve V5 Compatibility:** Changes to `src/amde/v6/` or `src/amde/arena/` must not break `AMDEClassifier`, `AMDE4Engine`, `amde`, or `amde2`.
4. **Zero Secrets or Telemetry:** Never embed tokens, credentials, local `/home/` or `C:\Users\` paths, or opt-out telemetry inside code, web bundles, or tests.

---

## 4. Adding a Competitor to AMDE Championship Arena

1. Check [`docs/championship/SUBMISSION_GUIDE.md`](docs/championship/SUBMISSION_GUIDE.md) and [`docs/championship/MASTER_RULEBOOK.md`](docs/championship/MASTER_RULEBOOK.md).
2. Add your entrant adapter under `src/amde/arena/adapters/` with accurate license, category (`complete_automl_system`, `model_only`, `tabular_foundation_model`, or `discovery_system`), and pinned dependency requirements.
3. Validate your YAML/JSON submission metadata:
   ```bash
   amde-arena submission validate --file submissions/examples/amde_v5_example.yaml --json
   ```

---

## 5. Reporting Security Issues or Bugs

Open a [GitHub Issue](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues/new) with your OS, Python version, AMDE version, exact command/seed, and traceback (never paste private datasets or credentials).
