# AMF Runtime Integration Report (`src/amde/aim_ultra/amf/runtime_adapter.py`)

## 1. Gap Closed
Previously, `src/amde/aim_ultra/amf/` contained catalog (`registry.py`), lifecycle FSM (`lifecycle.py`), routing (`portfolio.py`), benchmark (`benchmark.py`), ingestion (`ingestion.py`), optimization (`optimization.py`), and training (`training.py`), while live R8 notebook outputs explicitly flagged `amf_runtime_adapter: "NOT_RUN"`.

## 2. Implemented API (Exported from `amde.aim_ultra.amf`)
- **`register_inspected_candidate()`:** Bridges `inspect_model_artifact_dir()` directly into `ModelRegistry` (`discover` + `check_eligibility` + optional `record_weight_acquisition`). Maps `"REAL_OPEN_WEIGHT"` -> `ModelProvenanceKind.REAL_MODEL_LOCAL`, rejects symlinks, incomplete checkpoints, missing hashes, and non-permissive SPDX licenses.
- **`AdvisoryModelBinding`:** Immutable binding pinning `model_id`, `artifact_ref`, `weight_sha256`, `tokenizer_sha256`, `license_id`, `provenance_kind`, active `LicensePolicy` hash, lifecycle slot, and state.
- **`AdvisoryModelAdapter`:**
  - `from_active_slot()` binds strictly to the `ACTIVE` model in a `ModelLifecycleController` slot and re-hashes weights on disk (`TamperDetectedError` on drift).
  - Enforces `role in {AuthorityRole.LLM_ADAPTER, AuthorityRole.PROPOSER}` (rejects `VERIFIER`, `PROMOTION_GATE`, `HOLDOUT_CUSTODIAN`).
  - `propose()` enforces bounded prompt/output character limits, bounded caller wait via daemon `threading.Thread` + `queue.Queue`, `_strict_json_loads_no_dup_keys()` (rejects `NaN`/`Infinity` and duplicate object keys), required-key checks, optional custom validator callback, safe abstention on failure/empty/malformed output, and `FailureAtlas` recording attributed to `self.role`.
  - Recursive `_strip_authority_claims()` removes nested forbidden authority fields (`can_certify`, `can_promote`, `certified`, `promoted`, `verifier_approved`, `promotion_approved`, `bypass_verifier`, `override_gate`, `trust_level`, `actor_role`, `authority_role`), logs `FailureCategory.SECURITY_REJECTED`, and appends `AMF_ADVISORY_AUTHORITY_CLAIM_BLOCKED` to `WalEventLedger` (supports both strip mode and strict `reject_on_authority_claim=True`).
  - Emits immutable `verifier_handoff` record (`advisory_only=True`, `can_certify=False`, `can_promote=False`, `requires_independent_verification=True`, `ledger_seq`, `ledger_event_sha256`).
  - `rollback_bound_slot()` delegates to `ModelLifecycleController.rollback_slot()` and returns a freshly verified adapter bound to the restored model.

## 3. Defects Found & Fixed During Testing
- **Ledger Idempotency Bug:** Initial `ev_sec_id` omitted `reject_on_authority_claim`, triggering `IdempotencyConflictError` when strip mode and strict-reject mode processed the same prompt/output. Fixed to include `rej` in `ev_sec_id` and `b` (`blocked_claims`) in `amf_prop:` event IDs.

## 4. Verification & Overhead Evidence
- **Windows Py3.12.10 (`.venv-aim-ultra`):** `3 passed, 1 skipped in 1.45s` (`tests/aim_ultra/test_amf_runtime_adapter.py`).
- **WSL2 Ubuntu Py3.14.4:** **`4 passed in 4.86s`**, including live read-only inspection of the real Kaggle dual-T4 V2 `exported_model/adapter_model.safetensors` (`6a44cfce...`).
- **Measured Wrapper Overhead (with `WalEventLedger(synchronous=FULL)`, `n=20`):** median **`0.696 ms`**, `p95 = 0.953 ms` (`min = 0.531 ms`, `max = 1.317 ms`).
- **Explicit Limitation:** Python thread timeout bounds caller wait, not OS-level hard preemption of a hung C-extension thread.
