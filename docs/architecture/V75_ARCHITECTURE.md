# AMDE V7.5 Foundation — Architecture

**Version:** `7.5.0a1` (Foundation — pre-release engineering workspace, NOT a public release)
**AGKTI Knowledge Baseline:** `<AGKTI_WORKSPACE_ROOT>` @ `96657d3` (`agkti-eng-pkg/1.0.0`, SHA-256 `5e140af4aedbb402a69f184a0337ca9c1a1b230f70b7a494e6a1cfbdcd0ef8f4`)
**AIM ULTRA GA Upstream (Read-Only):** `aim-ultra-ga-20261224` @ `8122a3351200aab06ead76271b856b61373308eb` (`SCHEMA_VERSION = "4.0.0"`)

## Design Principles

1. **Zero eager heavy ML imports (`PR-010`):** `import amde_v75` and `amde-v75 --help`/`doctor`/`info` use stdlib only. `numpy`/`scikit-learn` load lazily only inside `ClassicAutoMLPipeline.fit()`.
2. **CPU-first, zero CUDA requirement:** Runs cleanly on constrained CPU hosts; optional accelerator adapters plug in via `BackendCompiler` protocol.
3. **Single canonical authority per subsystem (`PR-017`):**
   - Event & audit history: `WalEventLedger` (`src/amde_v75/ledger.py`, synchronous SQLite WAL, `synchronous=FULL`, `BEGIN IMMEDIATE`, symlink-safe, O(1) `ledger_meta` head, streaming chain verifier).
   - Resource control: `ResourceControllerV2` (`src/amde_v75/resources.py`, explicit separation of `requested_mb`, `configured_limit_mb`, `os_enforced_limit_mb`, `observed_rss_mb`, `peak_rss_mb`, `memory_limit_enforced: bool`).
   - Numeric & E-Graph core: safe Rust PyO3 crate `rust/amde_v75_core` with Python reference fallback verified by semantic contract version `v75-fp64-exact-v1` (`PR-021`).
4. **Exact IEEE-754 binary64 contract (`PR-019`, `PR-024`, `PR-025`, `PR-027`, `PR-028`):**
   - `COMMUTATIVE_OPS = {"add", "mul", "mean_dot"}` only; `max`/`min` preserve operand order.
   - Non-finite inputs/outputs fail closed identically across Python and Rust (closing `DEF-V75-004g`).
   - Unfused IEEE-754 `x - lr * d` rounding across scalar and batch paths (zero FMA lane/tail asymmetry).
   - State-transition VM snapshots old `(m, v)` before evaluating `m_expr` and `v_expr`, updating `(m, v)` only for `delta_expr` (closing `DEF-V75-004h`).
   - `serde_json` `features = ["float_roundtrip"]` declared directly in `rust/amde_v75_core/Cargo.toml`.
   - Exact union-find only; approximate tolerance merges forbidden (`MAT-0027`).
5. **Bounded execution & security (`PR-002`, `PR-016`, `PR-018`, `PR-023`, `PR-026`):**
   - Zero `shell=True`, zero `pickle.load`/`Unpickler`, zero `os.kill(pid, 0)` on Windows.
   - Finite `timeout=` on every `subprocess.run` and cleanup call; `wait_procs()` on POSIX; minimal sanitized `env`.
   - Anti-SSRF redirect re-validation (HTTPS + host allowlist + public IP check).
6. **AIM ULTRA GA isolation:** Integrated via version-pinned subprocess adapter (`src/amde_v75/adapters/aim_ultra_ga.py`). Upstream `8122a33` is strictly read-only. Failures in AIM ULTRA cannot break Core or Classic AutoML.

## Subsystem Map

| Layer | Module | Status |
|---|---|---|
| Universal Core Runtime | `src/amde_v75/core/` | `IMPLEMENTED` |
| Event Ledger (`WalEventLedger`) | `src/amde_v75/ledger.py` | `IMPLEMENTED` |
| Resource Controller (`ResourceControllerV2`) | `src/amde_v75/resources.py` | `IMPLEMENTED` |
| Data, CAS & Experiment Store | `src/amde_v75/data.py` | `IMPLEMENTED` |
| Multi-Rep Intelligence IR & E-Graph | `src/amde_v75/ir.py` | `IMPLEMENTED` |
| N-D Tensor Compute & Native Loader | `src/amde_v75/compute.py` + `rust/amde_v75_core` | `IMPLEMENTED` |
| Sandbox & Security Boundaries | `src/amde_v75/sandbox.py` | `IMPLEMENTED` |
| AGKTI Knowledge Integration | `src/amde_v75/knowledge.py` | `IMPLEMENTED` |
| AIM ULTRA GA Adapter | `src/amde_v75/adapters/aim_ultra_ga.py` | `IMPLEMENTED` |
| Classic AutoML | `src/amde_v75/classic.py` | `IMPLEMENTED` |
| V8 Extension Protocols | `src/amde_v75/extensions.py` | `DESIGNED` (protocols only; V8 features `NOT_IMPLEMENTED`) |
| Developer CLI & SBOM | `src/amde_v75/cli.py` | `IMPLEMENTED` |
