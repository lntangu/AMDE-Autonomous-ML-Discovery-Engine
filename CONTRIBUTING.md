# Contributing to AMDE

Thank you for helping improve AMDE! Contributions across bug fixes, tabular AutoML features, V8 discovery/domain packs, Arena competitor adapters, documentation, and independent benchmark reproductions are welcome.

> **Current Distribution Channels:**
> - **AMDE V8.0.1** (current release) is live on **PyPI** (`amde-automl==8.0.1`, run `52724228774`, PEP 740 attested), **TestPyPI** (`8.0.1`, run `52722783458`), and **GitHub Releases** (`v8.0.1`, `20` assets, `5/5` keyless Sigstore bundles). See [`docs/product/RELEASE_STATUS.md`](docs/product/RELEASE_STATUS.md), [`docs/security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](docs/security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md), and [`docs/GETTING_STARTED_V8.md`](docs/GETTING_STARTED_V8.md).
> - **`amde-v7-native`** (`7.1.1`) on PyPI is a **V7.1.1-only** CUDA-free Rust package — it is not a V8 runtime package.
> - Repository layout & why historical root files are anchored: [`docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md`](docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md).

---

## 1. Local Development Setup

```bash
git clone https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git
cd AMDE-Autonomous-ML-Discovery-Engine
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# V8 CPU-first development (choose [v8-classic], [v8-aim], or [v8-full]):
python -m pip install -e ".[dev,v8-classic,arena]"
# Or full V7.1.1 compatibility stack (optional GBDTs/plotting):
# python -m pip install -e ".[dev,v7-compat,arena]"
```

Run the fast sanity checks:

```bash
amde-v8 info --human
python examples/quickstart.py
python -m unittest tests.unit.test_startup_and_hardware_profile tests.unit.test_budget_accounting -v
```

---

## 2. Mandatory Verification Before Opening a Pull Request

Every PR must pass verification without relaxing assertions or suppressing warnings globally:

```bash
# 1. Bytecode compile check
python -m compileall -q src scripts tests

# 2. Verify immutable V7.1.1 root manifest + V7.5 dual-anchor provenance delta
#    (DO NOT overwrite SHA256SUMS.txt with generate_manifest.py on V7.5/V8 branches!)
python scripts/aim_ultra/verify_v7_5_provenance.py --historical-tag v7.1.1 --json

# 3. Release candidate gate policy tests
node --test .github/scripts/release-candidate-gate.test.cjs

# 4. Full parallel unit + integration suite (or targeted pytest during iteration)
python scripts/run_full_test_suite.py --integration-timeout 240 --total-timeout 1200

# 5. If editing web/ or scripts/v6/export_web_data.py:
python scripts/v6/verify_web_pwa.py
```

When intentionally editing a file anchored in immutable V7.1.1 `SHA256SUMS.txt`, record its updated SHA-256 and rationale in `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` and update `manifests/research/SHA256SUMS_AIM_ULTRA.txt` so dual-anchor provenance verification stays green.

---

## 3. Non-Negotiable Engineering & Scientific Standards

1. **Preserve Protected Evidence & History:** Never modify, overwrite, or delete immutable release tags (`v6.0.0`, `v7.1.1`, `v7.5.0-foundation-freeze`, `aim-ultra-ga-20261224`, `v8.0.0`, `v8.0.1`), root `SHA256SUMS.txt`, or archived evidence under `results/arena/official/`, `reports/arena/official_*`, `research/v6/artifacts/`, or `benchmarks/`.
2. **Honest Benchmark Reporting:** Do not tune hyperparameters on sealed test sets, widen timing tolerances to hide accounting bugs, or label non-official local smoke runs as `OFFICIAL_SANDBOXED`.
3. **Preserve Compatibility & Isolation:** Maintain `AMDEClassifier`, `AMDERegressor`, `AMDE4Engine`, `amde`, `amde2`, and `amde-v8` compatibility. Keep `src/amde/aim_ultra/*` isolated — `CLASSIC` paths must not eagerly import AIM ULTRA.
4. **Zero Secrets or Telemetry:** Never embed tokens, credentials, local `/home/` or `C:\Users\` paths, or opt-out telemetry inside code, web bundles, or tests.
5. **No Direct Pushes to Protected Branches:** Work on a dedicated branch and open a PR; follow [`SECURITY.md`](SECURITY.md) for supply-chain and vulnerability policies.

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

Follow [`SECURITY.md`](SECURITY.md) for security advisories. For bugs, open a [GitHub Issue](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues/new) with your OS, Python version, AMDE version, exact command/seed, and traceback (never paste private datasets or credentials).
