# AMDE V7.1.1 Independent Comprehensive Benchmark (ICB)

This research suite targets the immutable V7.1.1 release:
`7b033ec7e48f44dcb48f5de8e227ae3a91621c46`.

**Current status: scaffold only. No benchmark has been run and no comparative claim is made.**

## Quick offline smoke

Use a clean virtual environment and install the exact release plus the optional process monitor:

```bash
python -m pip install "amde-automl==7.1.1" "psutil>=5.9"
python benchmarks/independent_v711/run_smoke.py --output artifacts/icb-smoke-001
```

The runner executes seven deterministic synthetic classification/regression cases. It is a functional smoke test only: one seed, one bounded budget, CPU-only, no external datasets, no competitor comparison, no security certification and no statistical superiority inference.

The runner refuses to overwrite `results.jsonl`. Preserve each run directory as an immutable artifact.

## Research protocol

Read [PROTOCOL.md](PROTOCOL.md) before interpreting any output. In particular, the complete benchmark must separately qualify API correctness, model quality, robustness, generalization, efficiency, reliability, native execution, security, and platform support. Do not infer support from roadmap prose.

## Planned next modules

- Dataset registry with pinned OpenML identifiers, versions, licenses and content hashes.
- Independent sklearn API and serialization contract suite.
- Group/time/OOD split generators with leakage sentinels.
- Controlled corruption and data-quality generators.
- Matched-budget baselines (scikit-learn, FLAML, AutoGluon, LightAutoML, H2O where installable).
- Native Python/Rust/C99 parity and ABI matrix.
- Isolated security harness with bounded subprocesses and no network access.
- Statistical analysis with paired intervals, multiplicity correction and power assessment.
- Reproducible HTML/Markdown report and complete raw artifact export.

No module may silently convert unsupported, skipped, timed-out or failed cases into a passing score.
