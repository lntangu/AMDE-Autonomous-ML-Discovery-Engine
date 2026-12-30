# `tests/` — Test & Qualification Suites

| Location | Count | Scope |
|---|---:|---|
| `tests/test_*.py` | `64` | V7.5 foundation, V8 discovery/modalities/contracts, release closure, unified bridge |
| `tests/unit/` | `91+` | Unit & regression suites (V4/V5/V6/V7.1.1 compat, V8.0.1 hardening, post-V8.0.1 closure, layout policy) |
| `tests/integration/` | `9` | Multi-process runtime, supervision, and end-to-end acceptance tests |
| `tests/aim_ultra/` | `39` | Isolated AIM ULTRA GA subsystem verification |

Key commands:
- Layout safeguard: `python scripts/validate_repo_layout.py --repo-root .`
- Governance check: `python scripts/validate_governance.py --repo-root . --require-failure-records`
- V7.5/V8 suites: `PYTHONPATH=src python -m pytest tests/test_*.py -q`
