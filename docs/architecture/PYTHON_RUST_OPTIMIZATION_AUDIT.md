# AMDE V8 — Python vs Rust Architecture & Optimization Audit

No arbitrary language-percentage target is used. Decisions are driven strictly by measured runtime, maintenance cost, numerical parity, cross-platform wheel reproducibility, and safety.

## Live Measured Hot Paths (WSL2 Linux, Python `3.14.4`, `6` vCPUs)

| Workload / Hot Path | Measurement | Dominant Cost | Decision | Rationale |
|---|---|---|---|---|
| `LocalPartitionedWalLog.commit_worker_result` (200 commits, `cProfile`) | `1,414 ms` (`N=10,000` steady: `5.129 ms/commit`) | SQLite C `execute` (`388 ms`) + `close` (`125 ms`) + `connect` (`98 ms`) + `posix.lstat` (`171 ms`) + `pathlib` (`166 ms`). Python SHA-256 is outside Top 8. | **`RUST_MIGRATION_NOT_BENEFICIAL`** | `sqlite3` C engine & `synchronous=FULL` `fsync` dominate. Connection reuse / caching `str(path)` in Python captures any remaining CPU overhead with zero new ABI risk. |
| `WalEventLedger.verify_chain_streaming` (`2,000` events, 10 warm trials) | `median=31.537 ms` (`min=25.861`, `max=56.057`, `~15.8 µs/event`) | SQLite cursor iteration + JSON syntax check + SHA-256 | **`DEFER_WITH_EVIDENCE`** | Fast for typical `<20k`-event ledgers; Rust streaming verifier becomes justified only if production ledgers exceed `10^5–10^6` events. |
| `audio.extract_audio_features` (`n=10,000`, 79 frames × 128 samples, 10 warm trials) | `median=63.577 ms` (`min=61.154`, `max=71.432`) | Pure-Python inner DFT loop (zero NumPy dep by design) | **`USE_EXISTING_NATIVE_LIBRARY`** | If audio latency becomes critical, add optional `numpy.fft.rfft` lazy path — far simpler and faster than a custom Rust FFT crate. |
| `AdaptiveDiscoveryEngine` `BC300` (`evidence/v8_round5_hardening_and_profiles.json`) | `median=2,442.59 ms` (`VmHWM=224.22 MB`, `unaccounted=42.08 ms / 2.0%`) | `hist_gbdt` native Cython/OpenMP fit (`~548 ms` × 2 across OOF + fresh replay) | **`USE_EXISTING_NATIVE_LIBRARY`** | `98%` of time sits inside scikit-learn/BLAS/OpenMP native code; rewriting orchestration in Rust cannot beat Amdahl's law. |
| `amde_v75_core` (exact FP64 IR / E-Graph / `-0.0` bitwise parity) | `4/4` Rust unit tests, `0/30` OSV CVEs (`rust/amde_v75_core/Cargo.lock`) | Deterministic FP64 evaluation & canonical rewriting | **`RUST_ACCELERATION_JUSTIFIED`** *(retained)* | Already delivers exact CPython-matched FP64 rounding & ABI3 wheels across Linux/macOS/Windows with clean Python fallback. |
| `ranking` Gram / `batch_ndcg_at_k` / `harrell_c_index` Fenwick / `online_conformal_calibrate` (`evidence/phase_k_ceiling_challenge_v3.json`) | `1.295 ms` (`78.38×`), `1.184 ms` (`18.95×`), `6.845 ms` (`186.52×`), `138.5 ms` (`1.98×`) | Already vectorized NumPy / `O(n log n)` Fenwick | **`KEEP_PYTHON`** *(w/ NumPy/SciPy)* | Sub-10 ms kernels already near native NumPy/C floor. |

## Local Native Core Status
- Local WSL2 Python env reported `_amde_v75_core` not pre-installed (`NOT_INSTALLED_IN_LOCAL_ENV`); cross-platform native ABI3 wheels are built and verified in `AMDE V7.5/V8 Unified Platform CI` (Ubuntu 3.10/3.12/3.14, Windows 3.12, macOS 3.12 — run `52067104514` `5/5 success`).
