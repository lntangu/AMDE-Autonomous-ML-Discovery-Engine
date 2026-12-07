# Release Notes — AMDE v6.0.0b1 (Public Beta)

**Release Date:** 2026-12-07  
**Version:** `6.0.0b1` (PEP 440 prerelease; distributed on `amde-automl`)

## Highlights

- **SE-QDM Discovery Engine (`amde.v6`):** Typed stateful vectorized `AlgIR` DSL, bounded congruence-closure `EGraph` with typed `(eclass, IRType)` extraction, 3-trajectory `BehavioralProbe` (including `NonStationaryAtZeroGrad` and `AsymmetricOrNonDescent` checks), 4D `BehavioralMAPElites`, wake-sleep `MotifLibrary`, gated constant polishing, and `ControlledMetaDiscovery` with rollback protection.
- **Bounded `amde-v6` CLI:** `amde-v6 info`, `baselines`, `verify`, and `demo` (`4 <= budget <= 60`).
- **v5.1.1 Windows Task Scheduler Recovery Fix Included:** Incorporated `amde2.py` `schtasks.exe` split `/Query` + `/Run`, startup timeout guardian adoption / `/End` cleanup, campaign-scoped lock verification, and 7 unit regression tests.
- **Free Static Mobile-First PWA (`web/`):** Zero-cost, zero-remote-execution Cloudflare Pages Free PWA displaying audited Campaign 2 metrics, installation guides, and disclosures.
- **v5.x Compatibility Preserved:** `AMDE4Engine`, `AMDEClassifier`, `DynamicStackingEnsemble`, `amde`, and `amde2` remain intact; PEP 440 prerelease tagging ensures `pip install amde-automl` still resolves stable releases unless `--pre` is requested.
