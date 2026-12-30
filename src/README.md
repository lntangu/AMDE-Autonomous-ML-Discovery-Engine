# `src/` — Active Production & Compatibility Source

| Package | Role | Key Entry Points |
|---|---|---|
| `src/amde/` | V7.1.1-compatible tabular AutoML (`amde.__version__ == "7.1.1"`), `AMDE4Engine`, V6/V7 CLIs | `wrapper.py`, `engine.py`, `cli.py` |
| `src/amde/v6/` | Active SE-QDM symbolic discovery subsystem (`16/16` files active; `14` externally imported across `69` files, `memory.py`/`sandbox.py` imported internally) | `ir.py`, `egraph.py`, `backends.py`, `benchmarks.py`, `cli.py` |
| `src/amde/aim_ultra/` | Independent, isolated AIM ULTRA GA subsystem (do not couple into `CLASSIC` runtime) | `cli.py` |
| `src/amde_v75/` | Canonical frozen foundation reused directly by V8 | `ledger.py` (`WalEventLedger`), `resources.py` (`ResourceControllerV2`), `artifacts.py` (`ArtifactRegistry`), `store.py` (`ExperimentStore`), `adapters/aim_ultra_ga.py` |
| `src/amde_v8/` | Unified V8 platform (`amde_v8.__version__ == "8.0.1"`) | `discovery_engine.py`, `profiles.py`, `capability_registry.py`, `modalities/`, `domain_packs/`, `anmc/`, `cli.py` |

See [`docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md`](../docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md) for full repository placement rules.
