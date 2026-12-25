# AMDE V8.0.0rc1 — Security & Supply-Chain Audit Report

## Verified Controls
- **No unsafe deserialization or shell execution:** Zero `pickle` / `shell=True` in `src/amde_v75/` (`PROBE-008` PASS); JSON-only state/artifact persistence (`PR-026`).
- **Path traversal & symlink boundaries:** CAS `ArtifactRegistry` enforces 64-hex digest + `is_relative_to()` + symlink rejection; `DomainPackRegistry` checks `raw_path.is_symlink()` before `.resolve()`.
- **Bounded subprocesses & network safety:** `taskkill` specifies explicit `timeout=` (`PROBE-004` PASS); POSIX non-blocking drain with `cancel_event`; IP-pinned `safe_https_fetch()` mitigates DNS rebinding / SSRF TOCTOU.
- **Fail-closed evolution & native core guards:** `ControlledSelfEvolution` refuses unapproved modifications (`rc=2`); native core checked via `egraph_contract_version() == "v75-fp64-exact-v1"` (`PROBE-005` PASS).
- **Static prevention probes:** **10/10 AGKTI probes PASS** (`PROBE-001`..`PROBE-010`, including `PR-029` explicit summation order).
- **Zero secrets & dataset redistribution hygiene:** No credentials or OpenML `Public` ARFFs committed to Git; `28/35` OpenML datasets tagged `UNSPECIFIED_NOT_SPDX` / `RESEARCH_REFERENCE_ONLY_DO_NOT_REDISTRIBUTE`.
- **Reproducibility & CI hardening:** SHA-pinned `actions/*` (`v7`, 0 Node 20 warnings), `cargo --locked`, pinned `requirements-ci.txt` / `requirements-classic-ci.txt`, `SOURCE_DATE_EPOCH` bit-identical POSIX pure-Python & Linux native wheels, minimal SBOM (`evidence/phase_ae_sbom.json`).

## Known Security & Governance Limitations
- **Physical RAM enforcement:** `memory_limit_enforced: false` on standard POSIX/Windows without cgroup v2 (`RLIMIT_AS` is virtual address space only).
- **GitHub branch protection:** `HTTP 403` on free private repository plan; manual PR + 5/5 CI gate enforced while keeping repo private.
- **Artifact signing & third-party CVE scan:** SHA-256 checksums published in CI artifacts; Sigstore/cosign signing and automated external CVE database scan (e.g. `pip-audit`/`cargo-audit`) are not yet wired into CI.
- **Subprocess boundary:** Timeout/process-tree cleanup is NOT a hostile-code kernel sandbox.
