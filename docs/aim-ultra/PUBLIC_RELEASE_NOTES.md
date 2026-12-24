# AMDE V7.5 / AIM ULTRA — Draft Public Release Notes (NOT PUBLISHED — `NO_GO`)

> **Status Notice:** These notes are an **internal draft** for the `amde/v7.5-foundation` internal research candidate. **No public release, tag, PyPI publish, or merge has been executed.** Public release remains gated on external `QUAL-003 (Q-10)` replication, live R8/R9 SLM qualification, CI release-gate updates, and explicit owner approval.

## Highlights (Verified Scope Only)
- **Advisory-Only AMF Runtime Integration (`src/amde/aim_ultra/amf/runtime_adapter.py`):**
  - Connects verified `safetensors` model directories to `ModelRegistry` and WAL-backed `ModelLifecycleController` slots.
  - Enforces non-verifier authority (`LLM_ADAPTER` / `PROPOSER`), recursive stripping/blocking of embedded authority claims, bounded prompt/output sizes and caller timeouts, strict RFC 8259 JSON parsing, safe abstention, `FailureAtlas` logging, slot rollback, and immutable `verifier_handoff` records (`0.696 ms` median wrapper overhead with `WalEventLedger(synchronous=FULL)`).
  - Verified read-only against real Kaggle dual-T4 V2 `adapter_model.safetensors` (`6a44cfce...`).
- **SLM v4/R9 Reproducibility & Training Fixes (`scripts/aim_ultra/prepare_slm_v4_bundle.py`):**
  - SHA-256-verified Git archive export (eliminates stale fallback to `879f984`), full-file AST mining across `73` `src/amde/aim_ultra/**/*.py` modules (`325` raw -> `322` clean after real 8/13-gram eval decontamination), population-separated empirical records, and R9 helpers replacing `nn.DataParallel` (2.2x VRAM skew) and `batch_size=1` generation eval (`batch_size=8` left-padded greedy).
- **Observability & Provenance-Safe Branding:**
  - Explicit debug/warning logging added at 5 silent fallback sites (`dse_engine.py`, `portfolio_tracks.py`, `ir.py`, `evidence.py`, `providers/kaggle.py`).
  - Integrated approved monochrome AMDE emblem (`assets/branding/amde-symbol.png`, PR #43) and public V7.1.1 technical overview/archive/GC2-001 links (`origin/release-amde-automl`) while keeping protected V7.1.1 `SHA256SUMS.txt` byte-identical (`aedc09d1...`, `1,269/1,274` untouched, `5` explicit deltas).
- **Portable Native Rust Wheel & Dual-T4 V1–V3 Foundation (Inherited from `63095b7`):**
  - `manylinux2014_x86_64` AVX2+FMA wheel (`43b173fd...`, `2.35x` faster than `compiled_numpy` on canonical `bench_native_bridge.py dim=4096`), WSL2 `2 GiB cgroup v2` zero-swap pass (`1,001.711 MiB`, `oom_kill=0`), and V3 INT8/INT4-g64 WOQ quantization verified live on `2x Tesla T4`.

## Known Limitations
- External `QUAL-003 (Q-10)` independent host/operator replay is pending.
- Live Kaggle R8 `Qwen3-1.7B` interactive draft (`lntangu/notebookf35daae924`) is incomplete; R9 has not yet been executed remotely.
- `amde.v6` remains retained (`24` active external callers); `VCFE-003` remains `EXPERIMENTAL`.
- `pyproject.toml` version remains `7.1.1` until `RELEASE_GO`.
