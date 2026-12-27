# AMDE V8 — Security & Supply-Chain Report

- **Signing Status:** `UNSIGNED_SHA256_VERIFIED_ONLY` (see [PRODUCTION_SIGNING_CHECKLIST.md](PRODUCTION_SIGNING_CHECKLIST.md); no production signing performed without owner authorization).
- **Automated Audit Command:** `python3 scripts/security_supply_chain_audit.py`

## Verified Controls
- **No unsafe deserialization or shell execution:** Zero `pickle` / `shell=True` in `src/amde_v75/` (`PROBE-008` PASS); strict RFC-8259 JSON-only state/artifact persistence (`PR-026`).
- **Path traversal & symlink boundaries:** CAS `ArtifactRegistry`, `WalEventLedger`, `ContentAddressedCache`, `ChunkedNDArrayStore`, and `DomainPackRegistry` reject symlinks (`O_NOFOLLOW` / `is_symlink()` before `.resolve()`) and enforce `is_relative_to()`.
- **Capped I/O & Linux cgroup v2 hard containment:** `ResourceControllerV2` uses write-once `os.pipe()` trampoline receipts, `4 MiB` capped binary stdio readers, `memory.swap.max` fail-closed, `cpu_quota_pct` verification, and `_stop_systemd_unit` cleanup (live-verified on delegated Linux systemd cgroup v2).
- **Independent Replay & Truthful Verification (`A#3`):** Canonical `TaskReplaySpec` + `VerificationReceipt` (`src/amde_v8/replay_contract.py`) across all 4 orchestrators; `VERIFIED` requires verified receipt integrity matching spec, candidate digest, metric tolerance, and `source_role="VERIFIER"`.
- **Zero secrets & AST safety:** `security_supply_chain_audit.py` reports `secret_findings: []` and `ast_unsafe_findings: []`.
- **Reproducibility & CI:** `cargo --locked`, 44-component SBOM (`evidence/phase_ae_sbom.json`), dual-domain research/release SHA-256 manifests (`verify_v7_5_provenance.py --mode branch`).

## Open Upstream Dependency Advisories (Unfixed Upstream)

| Package | Pinned / Latest PyPI | Advisory | Scope & Exposure | Mitigation |
|---|---|---|---|---|
| `lightgbm` | `4.7.0` (uploaded `2026-07-18`, PyPI latest checked `2026-12-27`) | `CVE-2026-92786` | Base `pyproject.toml:51` dep; lazy in `amde_v8`/`amde_v75`/`aim_ultra`, active in `src/amde/{wrapper,evaluation/pipeline,_native_runtime,v6/benchmarks,v6/verifier,arena/adapters/automl/builtin}.py` | Not imported by default in V8 (`include_optional_gbdt=False`); await upstream fix |
| `pillow` | `13.0.0` (uploaded `2026-10-16`, PyPI latest checked `2026-12-27`) | `CVE-2026-137940` | Absent from `pyproject.toml`; sole caller is lazy `optional_providers.py` | 16 MP pixel cap + `resize` bounds + strict RGB conversion; avoids `PIL.ImageMath` mode-`I` div/mod; await upstream fix |
| `paste` (Rust) | `1.0.15` | `RUSTSEC-2024-0436` (unmaintained) | Transitive solely via legacy `wgpu=24.0` → `metal 0.31.0` in `rust/crates/amde_acr` | Absent from `amde_v75_core` native crate |

*Note:* Local `pip-audit` and `cargo-audit` binaries are not installed in this environment (`TOOL_NOT_INSTALLED_CVE_SCAN_PENDING`); add both to owner-authorized release CI prior to GA signing.

## Platform & Governance Limitations
- **Windows Job Objects:** Opt-in commit-charge containment implemented (`src/amde_v75/_win32_job.py`, `allow_win32_commit_limit=True`, `ENFORCED_COMMIT_ONLY`, `limit_kind="win32_job_commit_bytes"`; pending live Windows CI verification — physical RSS enforcement remains `UNSUPPORTED`). See [WINDOWS_JOB_OBJECT_DESIGN.md](../architecture/WINDOWS_JOB_OBJECT_DESIGN.md).
- **Backup archive hardening:** `src/amde/runtime/amde2.py` is frozen under the immutable V7.1.1 release manifest (`SHA256SUMS.txt` / `V7_5_PROVENANCE_DELTA.json`, `1,259` unchanged entries). Unbounded `BACKUP_MANIFEST.json` reads and manifest-trusted sizes are documented as **`DEFERRED_PROTECTED_BY_V711_RELEASE_MANIFEST`** for the next owner-authorized release-manifest bump (zero `pickle`/`tarfile`/`joblib.load`; `torch.load` uses `weights_only=True`).
- **CI workflow permissions:** `.github/workflows/v7-rust-acr.yml` is similarly frozen under the immutable V7.1.1 release manifest; adding explicit top-level `permissions: contents: read` is deferred to the next owner-authorized release-manifest bump.
- **Distribution size:** Wheel `amde_automl-7.1.1-py3-none-linux_x86_64.whl` is `1.40 MB`; source tarball `amde_automl-7.1.1.tar.gz` is `80.7 MB` (includes full `evidence/`/`vendor/` historical provenance tree).
- **macOS hard RAM cap:** `UNSUPPORTED`.
- **Subprocess boundary:** Process-tree cleanup, Linux cgroup v2 caps, and Win32 Job Objects are **not** a hostile-native-code kernel sandbox.
- **Artifact signing:** Production OIDC/Sigstore signing awaits explicit owner authorization.
