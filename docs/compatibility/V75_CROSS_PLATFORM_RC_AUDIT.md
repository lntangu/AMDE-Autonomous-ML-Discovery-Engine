# AMDE V7.5 — Cross-Platform Validation, AGKTI Closure & Release Candidate Audit (C8)

**Date:** `2026-12-25`
**Decision:** **`QUALIFIED_PRIVATE_RELEASE_CANDIDATE`** (`NO_GO` for public GA release / PyPI publication)
**Private Repository:** `https://github.com/lntangu/amde-v75-foundation` (`visibility: PRIVATE`, `isPrivate: true`, default branch `main`)
**Audited Code Commit:** `6c8af595c98fdc5af7010201267a071c92a6820b` (builds on `b20b3ea43434499ae55f48b7895cf4b9971aaed0` and root `35921bf9483a4506d022fec1fefb54ca5e368223`)
**Passing 3-OS CI Run:** `51730851351` (`https://github.com/lntangu/amde-v75-foundation/actions/runs/51730851351`) — **`5/5` SUCCESS**
**Previous Failed Run (Root-Caused & Fixed):** `51730254258` on `b20b3ea` (`macos-latest / py3.12` failed in `cargo test` due to Apple `ld` rejecting undefined `_Py*` symbols without `-undefined dynamic_lookup`)
**AGKTI Baseline:** `<AGKTI_WORKSPACE_ROOT>` (`main` @ `af048c0`, probe/package commit `a5682843ae757ee80fe3ac0323c70700bf61e837`, `agkti-eng-pkg/1.1.0`, `package_sha256: 5fede0a4be8e6c9395bc15a6e65190eee8e4741e2c4870ad3b875af15d39a9bf`)
**AIM ULTRA GA Anchor (Read-Only, Untouched):** `aim-ultra-ga-20261224` @ `8122a3351200aab06ead76271b856b61373308eb` (tag object `822c39ba903f8b6859cb597206dfdc719fecd4ba`)

> Note: Exact protected upstream refs reconfirmed read-only before C8: `HEAD` `05cda2582ca30300db63b6abd3bb2dc3739e3219`, `amde/v7.5-foundation` `8122a3351200aab06ead76271b856b61373308eb`, local `refs/heads/release-amde-automl` `0090757cfcfbc2a883d3acee8a8f8cdb26cb6196` (remote `refs/remotes/origin/release-amde-automl` `1c7b138f55ba0ff1ad39670966c6f999b5e6f06b`), tag `v6.0.0` (`5d399a3c6bc61dd8bf39c32b1c78862f74d2de0d` → `1d983e1`), tag `v7.1.1` (`4ea46e661f33b83a02b93173a3447ea8b40d80e6`).

---

## 1. Cross-Platform CI Matrix (`51730851351` @ `6c8af59`)

Every cell executed: `cargo fmt --check`, `cargo test --locked` (`rustc 1.101.0`, macOS adds `-C link-arg=-undefined -C link-arg=dynamic_lookup`), `ruff check src tests --select F,B,E9`, `maturin build --release --locked` (`maturin 1.17.0`, `abi3-py310`), `pip wheel --no-deps .`, clean `python -m venv`, `--no-deps` wheel install, CLI `info`/`doctor`/`sbom`, zero-heavy-ML startup assertion, `pytest -v` (`pytest 9.2.0`), full uninstall + CLI removal check, and 14-day artifact upload (`permissions: contents: read`).

| Cell | Job ID | Python | Rust Tests | Ruff | Pytest | Heavy ML at Startup | Resource Enforcement Output | Status |
|---|---|---|---|---|---|---|---|---|
| `ubuntu-latest / py3.10` | `159919292615` | `3.10.22` | `4/4 ok` | clean | `10 passed, 1 skipped` (`1.55s`) | `false` | `MONITORED`, `memory_limit_enforced: false`, `NOT_AVAILABLE_IN_RUNNER:cgroup_v2_root_not_writable_unprivileged` | `PASS` |
| `ubuntu-latest / py3.12` | `159919292358` | `3.12.16` | `4/4 ok` | clean | `10 passed, 1 skipped` (`1.76s`) | `false` | `MONITORED`, `memory_limit_enforced: false`, `NOT_AVAILABLE_IN_RUNNER:cgroup_v2_root_not_writable_unprivileged` | `PASS` |
| `ubuntu-latest / py3.14` | `159919292695` | `3.14.11` | `4/4 ok` | clean | `10 passed, 1 skipped` (`1.52s`) | `false` | `MONITORED`, `memory_limit_enforced: false`, `NOT_AVAILABLE_IN_RUNNER:cgroup_v2_root_not_writable_unprivileged` | `PASS` |
| `windows-latest / py3.12` | `159919292628` | `3.12.10` | `4/4 ok` | clean | **`11 passed, 0 skipped`** (`3.72s`) | `false` | `UNSUPPORTED`, `memory_limit_enforced: false`, `win32_job_object_caps_commit_not_physical_rss_and_not_initialized` | `PASS` |
| `macos-latest / py3.12` | `159919292556` | `3.12.10` | `4/4 ok` | clean | `10 passed, 1 skipped` (`3.85s`) | `false` | `UNSUPPORTED`, `memory_limit_enforced: false`, `hard_ram_enforcement_unsupported_on_darwin` | `PASS` |

- **Windows live cleanup verification (`tests/test_windows_process_lifecycle.py`):** Passed live on `windows-latest` (`win32 -- Python 3.12.10`). Spawned real child + grandchild PIDs, hit `timeout_s=1.5`, invoked bounded `taskkill /PID ... /T /F` (`shell=False`, `grace_s=3.0`), asserted `timed_out=True`, `terminated_verified=True`, `cleanup_errors=[]`, and independently verified zero surviving PIDs via `tasklist`.
- **Skipped test on POSIX (4 jobs):** Only `test_windows_live_process_tree_cleanup_and_timeout` (`os.name != 'nt'`).
- **Intel macOS (`x86_64`):** `NOT_TESTED` (CI tests Apple Silicon `macosx_11_0_arm64` only).

---

## 2. Downloaded Wheel Artifacts & Verified SHA-256 Checksums

All 10 wheels downloaded from run `51730851351` and independently re-hashed against each job's `SHA256SUMS.txt` (`verified: true` on 10/10; full JSON in [`evidence/ci_wheel_checksums.json`](../../evidence/ci_wheel_checksums.json)). Every native wheel includes CycloneDX SBOM `amde_v75_core.cyclonedx.json`.

| Platform Target | Native `abi3` Wheel (bytes) | SHA-256 | Pure-Python Wheel (bytes) | SHA-256 |
|---|---|---|---|---|
| Linux `x86_64` (`py3.10`) | `amde_v75_core-7.5.0a1-cp310-abi3-manylinux_2_34_x86_64.whl` (`355,638`) | `60688f319dfd19a429015d3c91a9c6a8a027c006e7faf981ee6f56652d4f8ab6` | `py3-none-any` (`32,078`) | `d68e6ebf893f43738244cc36f9b0e0fb78fbd9502909260e4287054bc49c599f` |
| Linux `x86_64` (`py3.12`) | `amde_v75_core-7.5.0a1-cp310-abi3-manylinux_2_34_x86_64.whl` (`355,640`) | `64d235aee38e15f0a02a2cee67739dddcd3026b147fa6a59d39202a97fb439a5` | `py3-none-any` (`32,078`) | `90310c01b3b15da5da39975f12844d9418ffecd1eac0d35a52edbd1f8ca3bc27` |
| Linux `x86_64` (`py3.14`) | `amde_v75_core-7.5.0a1-cp310-abi3-manylinux_2_34_x86_64.whl` (`355,642`) | `235c460d2502e329ae824c46ff0a02c2eaf341c50c77ce9ced68d73c00657786` | `py3-none-any` (`32,078`) | `84c49a1aec7e2298437ee8bcec31c04f79b354f7e5a617b97b6acbb106fb51a7` |
| Windows `x86_64` (`py3.12`) | `amde_v75_core-7.5.0a1-cp310-abi3-win_amd64.whl` (`215,126`) | `2052b446dad253943c5b9d44dfa5ef3d797cf311ba88d04bffeba2cb178573ee` | `py3-none-any` (`32,088`) | `0c6bd0d049deb2757b3a70378616be2b8bfb4e2d2ff24725ab5d9a9b0b031355` |
| macOS `arm64` (`py3.12`) | `amde_v75_core-7.5.0a1-cp310-abi3-macosx_11_0_arm64.whl` (`313,888`) | `d4293c7e250dacf64bd863649cb7e335d7751836851ed21b47cfc5744d3b7a05` | `py3-none-any` (`32,078`) | `f0723d9466e051b020855a6cbe4f9096e2f44884f9d0e83d4e1d25d5f7e9a816` |

- Local WSL2 reference Linux wheel (`rustc 1.99.1` / `maturin 1.16.0` on `35921bf`): `327,745 B`, SHA-256 `3ea69a92f86422e87d39cdb0502a39be711a61e908d1ed53cbfc1275ca4b95ec` (delta vs CI `355,640 B` reflects newer `rustc 1.101.0` / `maturin 1.17.0` and zip timestamps).

---

## 3. AGKTI Closure & Legacy 3-FAIL Dispositions (`a568284`, `agkti-eng-pkg/1.1.0`)

- **Package integrity:** `exports/agkti_package_v1/manifest.json` (`schema_version: agkti-eng-pkg/1.1.0`, `package_sha256: 5fede0a4be8e6c9395bc15a6e65190eee8e4741e2c4870ad3b875af15d39a9bf`, `262` findings, `28` rules, `48` failure modes, `17` decisions, `11` sources).
- **AGKTI verification:** `71/71` pytest pass, `ruff F,B,E9` clean, `provenance verify` `verified: true` (`107` events, `52` CAS objects, `0` corrupt, `0` missing provenance).
- **Probes on `<V75_BASELINE_ROOT>` (`evidence/c3_probes_v75.json`):** **`9/9 PASS` (`failed: 0`)** using `v7.5_foundation` layout detection (zero false positives after AST/comment fixes in `PROBE-003` and `PROBE-007`).
- **Probes on legacy `<LOCAL_USER_HOME>/amde_c5_ef4_wt` @ `540c6b7` (`evidence/c3_probes_540c6b7.json`):** Correctly flagged **3 real defects** (not probe bugs):
  1. `PR-016` (`PROBE-004`): `src/amde/runtime/supervisor.py:128` genuinely lacks `timeout=` (fixed separately in `7bc1a91`, not branched into `540c6b7`).
  2. `PR-024` (`PROBE-001`): `rust/crates/amde_acr/Cargo.toml` and `rust/crates/amde_algir/Cargo.toml` still lack crate-level `float_roundtrip`.
  3. `PR-025` (`PROBE-006`): `rust/crates/amde_algir/src/lib.rs` `update_x` AVX2+FMA / AVX-512F loops use `fmadd_pd` while scalar tails use unfused `x - lr * d`.

---

## 4. E-Graph Batch Benchmark & Decision (`evidence/c6_egraph_batch_bench.json`)

Warm-up + median of 5 runs on WSL2 (`Python 3.14.4`, cached `_CACHED_NATIVE_MOD` in `src/amde_v75/compute.py:42-57`):

| Batch Size | Python Ref (ms) | Rust Single E2E (ms) | Python `json.dumps` (ms) | Rust Core+FFI (ms) | E2E Speedup | Excl. Py JSON Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.033` | `0.023` | `0.011` | `0.012` | `1.44x` | `2.74x` |
| `8` | `0.558` | `0.247` | `0.122` | `0.126` | `2.25x` | `4.44x` |
| `32` | `2.469` | `1.092` | `0.535` | `0.556` | `2.26x` | `4.44x` |
| `128` | `10.314` | `4.384` | `2.359` | `2.026` | `2.35x` | `5.09x` |
| `500` | `39.733` | `16.992` | `8.963` | `8.029` | `2.34x` | `4.95x` |
| `1000` | `82.369` | `33.628` | `17.531` | `16.097` | `2.45x` | `5.12x` |

- **Decision:** **`DO NOT` add `canonicalize_batch_json` API.** Caching module lookup eliminated the earlier `0.96x` regression; Rust single-call already achieves `2.34x–2.45x` end-to-end (`4.95x–5.12x` excluding Python `json.dumps`, which accounts for >52% of wall time). Revisit only if a real profiler trace shows canonicalization dominating production runtime.

---

## 5. Independent Findings & Unresolved Limitations

Zero **P0** or **P1** defects identified. Recorded **P2** / environmental items:

1. **Hard RAM enforcement (`ENFORCED`) unavailable in unprivileged runners:** Truthfully reported as `MONITORED` (Linux unprivileged cgroup v2) or `UNSUPPORTED` (Windows / macOS); `require_hard_limit=True` fails closed (`src/amde_v75/resources.py:203-208`).
2. **Host-path live integration tests are local-only:** Hosted CI runners lack `<AGKTI_WORKSPACE_ROOT>` and `/mnt/c/...`, so CI verifies AGKTI via synthetic fixtures while live `agkti-eng-pkg/1.1.0` and `aim-ultra-ga-20261224` (`8122a33`) verification runs locally on WSL2.
3. **Python CI/optional deps use range floors, not hash lockfiles** (`ci.yml:59,91`); Rust is strictly locked via `Cargo.lock --locked`.
4. **GitHub Actions Node.js 20 deprecation warning:** `actions/checkout@v4`, `actions/setup-python@v5`, `actions/upload-artifact@v4` forced onto Node 24 by runner (non-failing).
5. **Minor code hygiene notes:**
   - `src/amde_v75/knowledge.py:18` docstring mentions `agkti-eng-pkg/1.0.0` (code validates `1.1.0` dynamically).
   - `src/amde_v75/compute.py:64-66` `_NATIVE_CHECK_CACHE` keys by `id(mod)` (production pins `_amde_v75_core` via `_CACHED_NATIVE_MOD`).
   - `src/amde_v75/sandbox.py:120-121` POSIX timeout branch reads `proc.stdout` directly after `killpg` rather than bounded `communicate(timeout=2.0)`.
   - `src/amde_v75/sandbox.py:132-149` `validate_external_url` resolves DNS at call time (standard DNS-rebinding TOCTOU caveat if caller opens a separate socket later).
   - `exports/agkti_package_v1/manifest.json` records `"agkti_commit": "96657d3"` while the `1.1.0` export was committed at `a568284` (hash `5fede0a4...` verified intact).
6. **Wheel bit-reproducibility:** Pure-Python wheel bytes differ slightly across POSIX (`32,078 B`) vs Windows (`32,088 B`) due to zip timestamps / line endings in generated metadata.
7. **V8 extension protocols (`src/amde_v75/extensions.py`):** `DESIGNED` only (`NOT_IMPLEMENTED`).
8. **Not published publicly:** Private repository only; no public release tag, no PyPI upload, no merge into protected upstream.

---

## 6. Final Verdict

- **`QUALIFIED_PRIVATE_RELEASE_CANDIDATE`:** `PASS` (5/5 3-OS CI @ `6c8af59`, 10/10 wheel checksums verified, live Windows process-tree cleanup verified, AGKTI `9/9` probes pass, truthful OS memory enforcement verified, C6 benchmark completed, zero P0/P1 defects).
- **Public GA Release / PyPI:** **`NO_GO`** (not authorized; remains private pending optional hash-locked Python env, Intel macOS target decision, and explicit owner release authorization).
