# Release Notes — AMDE v6.0.0 (Stable Release)

**Release Date:** 2026-12-09  
**Version:** `6.0.0` (`Development Status :: 5 - Production/Stable`, distributed on PyPI as `amde-automl`)

## Highlights in `6.0.0`

- **Production Tabular AutoML Preserved & Accelerated (`AMDEClassifier`, `AMDE4Engine`):**
  - PEP 562 lazy root exports (`src/amde/__init__.py`) cutting cold `import amde` from `~3.7s` to `~0.08–0.12s` (`>30x`).
  - Cached non-blocking `nvidia-smi` + `importlib.metadata` GPU probing (`src/amde/hardware/profile.py`) cutting cold `HardwareProfile.detect()` from `~4.15s` on Windows / `~2.83s` on Linux to `~0.14–0.15s` without forcing cold `import torch`.
  - Telescoping wall-clock phase accounting across all 7 phases including `EventLedger.close()`.
- **Unified 10-Second Local Quickstart & Complete Docs:** `examples/quickstart.py`, `docs/GETTING_STARTED.md`, `docs/GETTING_STARTED_VI.md`, `docs/INSTALLATION.md`, `docs/USER_GUIDE.md`, `docs/ARCHITECTURE.md`, `docs/FAQ.md`, `CONTRIBUTING.md`.
- **SE-QDM Symbolic Method Discovery (`amde.v6`, Experimental Track):** Typed `AlgIR`, `EGraph`, `BehavioralProbe`, `BehavioralMAPElites`, wake-sleep motifs, `ControlledMetaDiscovery` rollback gate, and `amde-v6` CLI.
- **AMDE Championship Arena (`amde-arena`, Protocol 1.0.0):** Strictly separated categories, frozen task suites, V1 immutable archive + V2/V2.1 official Docker qualification bundles, and honest transparency audits (`docs/launch/BENCHMARK_TRANSPARENCY.md`).
- **Static Cloudflare Pages PWA (`web/`):** Upgraded navigation, saved tabular + symbolic explorer (`web/data/demo_runs.json`), SVG architecture diagram, SEO/OpenGraph metadata, and strict CSP.

---

# Historical Beta Notes — AMDE v6.0.0b1 (2026-12-07)

**Version:** `6.0.0b1` (PEP 440 prerelease; distributed on `amde-automl`)

- Initial public beta introducing `amde.v6` SE-QDM symbolic discovery engine, `amde-v6` CLI, v5.1.1 Windows Task Scheduler recovery fixes, and initial static PWA (`web/`).
