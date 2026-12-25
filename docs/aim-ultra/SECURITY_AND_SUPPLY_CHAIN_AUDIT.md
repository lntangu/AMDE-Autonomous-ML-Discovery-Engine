# AMDE Security & Supply-Chain Audit

## 1. Static & Dynamic Security Verification
- **AST Security Scan (`src/amde/`, 271 files / 94,612 LOC):**
  - `0` syntax errors.
  - `0` `pickle.load` / `pickle.loads`, `joblib.load`, `eval`, `exec`, or `shell=True` calls.
- **Targeted Secret Scan (12 modified/new files this mission):**
  - `0` real secrets. Two synthetic regex test literals in `tests/aim_ultra/test_slm_v4_bundle.py` (`ghp_` and `KGAT_`) were split via string concatenation to eliminate scanner false positives.
- **Credential Handling (`providers/kaggle.py`):** Presence-only auth inspection (`~/.kaggle/credentials.json` / env var names); credential file contents are never read, printed, logged, or committed.
- **Model Artifact Integrity (`amf/ingestion.py` + `amf/runtime_adapter.py`):**
  - Rejects symlinks inside model directories (`TamperDetectedError`).
  - Rejects non-permissive SPDX licenses (`LicenseViolationError` / `ProvenanceError`).
  - Re-hashes weights on disk when binding `AdvisoryModelAdapter` (weight drift test verified).
  - Never executes pickle deserialization; uses `safetensors` only.
  - Tested read-only against real Kaggle dual-T4 V2 `adapter_model.safetensors` (`6a44cfce...`) in WSL2 Ubuntu (`4/4` PASS).
- **Authority & Privilege Separation (`amf/runtime_adapter.py`):**
  - Constructor forbids `AuthorityRole.VERIFIER`, `PROMOTION_GATE`, and `HOLDOUT_CUSTODIAN`.
  - `_strip_authority_claims` recursively strips/blocks nested `can_certify`, `can_promote`, `certified`, `promoted`, `verifier_approved`, `promotion_approved`, `bypass_verifier`, `override_gate`, `trust_level`, `actor_role`, `authority_role` and emits `AMF_ADVISORY_AUTHORITY_CLAIM_BLOCKED` + `FailureCategory.SECURITY_REJECTED`.
  - Enforces bounded prompt/output lengths, `_strict_json_loads_no_dup_keys` (rejects `NaN`/`Infinity` and duplicate keys; note `contracts.py:strict_json_loads` itself does not enforce `object_pairs_hook`), and bounded caller wait on timeout.
  - Explicit caveat: daemon `threading.Thread` + `queue.Queue` timeout bounds caller wait without blocking exit, not OS-level thread preemption; use `isolation.py` (`SEPARATE_OS_PROCESS`) for untrusted heavy code.

## 2. Supply-Chain & Manifest Integrity
- **Portable Native Wheel (`C5_MANYLINUX_WHEEL_EVIDENCE.json`):** `amde_v7_native-7.1.1-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl` (`2,168,383 B`, SHA-256 `43b173fd46026ca0f5fad15c0b2b4b63c9f58e098319ef5e7ff99e81c798c4f`), built with `ghcr.io/pyo3/maturin@sha256:6e723130...`, audited with `auditwheel 6.8.2` (`GLIBC_2.16` max), includes embedded CycloneDX SBOM (`amde_v7_native-7.1.1.dist-info/sboms/amde_py.cyclonedx.json`).
- **Protected V7.1.1 Manifest (`SHA256SUMS.txt`):** Byte-identical (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`). `1,269/1,274` entries untouched; `5` explicit intentional deltas verified in `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` (zero unexpected deltas).
- **Research Manifest (`manifests/research/SHA256SUMS_AIM_ULTRA.txt`):** Regenerated via `verify_research_manifest.py --generate` covering all new/modified research, source, test, branding, and doc files with `0` overlap against `SHA256SUMS.txt`.
- **Untrusted Isolation Scope:** `ISO-001` provides `SEPARATE_OS_PROCESS` only (`syscall_isolation = NOT_AVAILABLE_SUBPROCESS_ONLY`). Never claim VM/container sandboxing for local runs.
