# AMDE V7.5 Foundation — Independent Audit Report

**Date:** `2026-12-25`
**Workspace:** `<V75_BASELINE_ROOT>` (branch `main`, private local Git repository)
**AGKTI Baseline:** `<AGKTI_WORKSPACE_ROOT>` @ `96657d3` (`agkti-eng-pkg/1.0.0`, SHA-256 `5e140af4aedbb402a69f184a0337ca9c1a1b230f70b7a494e6a1cfbdcd0ef8f4`)
**AIM ULTRA GA Anchor (Read-Only):** `aim-ultra-ga-20261224` @ `8122a3351200aab06ead76271b856b61373308eb`
**Overall Verdict:** **`DONE (LOCAL FOUNDATION)` / `NO_GO` for public `RELEASE_CANDIDATE`** (honestly awaiting cross-OS CI, Windows/macOS native wheels, and remote governance before any `RELEASE_CANDIDATE` declaration).

## 1. Subsystem Status Matrix

| Subsystem | Status | Evidence |
|---|---|---|
| Universal Core Runtime (`core.py`) | `DONE` | Lifecycle, config, error taxonomy, monotonic deadline, strict RFC-8259 JSON, env redaction (`pytest` pass) |
| Canonical `WalEventLedger` (`ledger.py`) | `DONE` | `synchronous=FULL`, `BEGIN IMMEDIATE`, symlink rejection, anchor sidecar tamper detection; `100` append+verify in `23.88 ms` |
| Canonical `ResourceControllerV2` (`resources.py`) | `DONE` | Admission control + truthful `memory_limit_enforced=false` (`RUNTIME_MONITORED`) on unprivileged WSL2 |
| Data, CAS & `ExperimentStore` (`data.py`) | `DONE` | Traversal/symlink/corruption safe CAS (`100` put+verify in `26.84 ms`), JSONL export/import, SQLite backup |
| IR & Exact IEEE-754 Engine (`ir.py`, `rust/amde_v75_core`) | `DONE` | `#![forbid(unsafe_code)]`, `float_roundtrip`, `233/233` float boundaries, `500/500` canonical parity, `200/200` zero-ULP bitwise step parity (`5.54x` Rust speedup) |
| Sandbox & Security (`sandbox.py`) | `DONE` | Mandatory `timeout=`, zero `shell=True`, POSIX killpg verified, Windows `taskkill` mocked bounded `2.0s`, anti-SSRF |
| AGKTI Integration (`knowledge.py`) | `DONE` | Cryptographic SHA-256 verification of `agkti-eng-pkg/1.0.0` (`28` rules, `3` refuted, `262` findings) |
| AIM ULTRA GA Adapter (`adapters/aim_ultra_ga.py`) | `DONE` | Verified `aim-ultra-ga-20261224` (`8122a33`), LF replay blob `42ad1edc...`, failure & secret-env isolation |
| Classic AutoML (`classic.py`) | `DONE` | Lazy `sklearn`/`numpy` (`heavy_ml_loaded: false` at CLI startup), duplicate-group CV (`PR-003`), strict schema columns (`PR-013`), `metric_id`-bound cache (`PR-004`), `0.9833` CV accuracy in `1.96s` |
| Developer CLI & SBOM (`cli.py`) | `DONE` | Clean isolated wheel install (`python3 -I`) passed `doctor`, `info`, `agkti verify`, `aim-ultra status`, `sbom` |
| V8 Extension Protocols (`extensions.py`) | `DESIGNED` | `typing.Protocol` interfaces only (`DiscoveryStrategy`, `WorldModel`, `Challenger`, `IndependentVerifier`, `DomainPack`, `BackendCompiler`); V8 features `NOT_IMPLEMENTED` |

## 2. Unfavorable / Honest Findings Recorded

1. **Single-program JSON E-Graph FFI overhead:** `egraph_500_rs_ms = 48.07 ms` vs `egraph_500_py_ms = 46.33 ms` (`0.96x`) due to per-call JSON serialization across PyO3. Add a batch API in V7.5.1 when workload requires it. (Contrast: `step_200_rs_ms = 12.41 ms` vs `68.73 ms` = **`5.54x` speedup**.)
2. **Legacy AGKTI `probes.py` paths:** `agkti check --subsystem all --repo <V75_BASELINE_ROOT>` reported `executable_passed: 0` because legacy probes target V6/V7 paths (`src/amde/v6/egraph.py`, `rust/crates/...`). V7.5-native AST static self-audit passed cleanly inside `evidence/v75_benchmark.json`. Update probe path adapters in AGKTI v2.
3. **Peak RSS after lazy ML import:** Core CLI is `25.38 MiB` RSS; importing `numpy`/`scikit-learn` for Classic AutoML rises to `207.2 MiB` peak RSS.
4. **Cross-OS & release gaps (`BLOCKED` for public `RELEASE_CANDIDATE`):** Native Windows/macOS wheel builds & live Windows `taskkill`, unprivileged WSL2 `cgroup v2` hard RAM capping (`memory_limit_enforced=false`), `ensurepip`/`python3.14-venv` absent on host (tested via `pip --target` + `python3 -I`), and no remote GitHub Actions workflow yet.

## 3. Built Artifacts & Checksums

- `amde_v75_foundation-7.5.0a1-py3-none-any.whl` (`30,984 B`): `f089e98478cf194e36dc59911ee431c64e2225753d3892c83995fe629e82d479`
- `amde_v75_core-7.5.0a1-cp310-abi3-manylinux_2_34_x86_64.whl`: `3ea69a92f86422e87d39cdb0502a39be711a61e908d1ed53cbfc1275ca4b95ec`
- Benchmark JSON: `evidence/v75_benchmark.json`
