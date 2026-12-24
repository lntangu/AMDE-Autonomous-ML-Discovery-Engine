# AMDE V7.5 / V8 & AIM ULTRA — Architecture Audit

**Baseline:** `amde/v7.5-foundation` @ `63095b7` + this mission's additive integrations  
**Doctrine Preserved:** Architecture A first · Architecture B gated/optional · Immutable verification kernel · Single canonical authority per shared responsibility.

## 1. Subsystem Layering & Authority Boundaries
| Layer | Canonical Module(s) | Authority / Trust | Key Contracts |
|---|---|---|---|
| Core Contracts & Integrity | `src/amde/aim_ultra/contracts.py` | Shared immutable schema | `AuthorityRole`, `ModelProvenanceKind`, `ModelLifecycleState`, `EvidencePointer`, `strict_json_loads`, `validate_safe_relpath` |
| Resource Governance | `src/amde/aim_ultra/resource_v2.py` | Single canonical controller | `ResourceControllerV2` (`resources.py` deprecated pure facade) |
| Event Ledger & Artifacts | `src/amde/aim_ultra/ledger_wal.py`, `artifacts.py` | Immutable append-only audit | `WalEventLedger` (`WAL + synchronous=FULL + BEGIN IMMEDIATE`), `ReplayManifest` (`evidence.py` deprecated compatibility facade) |
| Failure Preservation | `src/amde/aim_ultra/failure_atlas.py` | Negative evidence only | `FailureAtlas` (rejects success tokens) |
| Discovery Substrate | `src/amde/aim_ultra/ir.py`, `dse_engine.py`, `src/amde/v7/native.py` | Bounded data-only IR | AlgIR v2 23-op DSL, E-Graph soundness guard, Rust/PyO3 AVX2+FMA primary + NumPy fallback |
| Verification Kernel | `src/amde/aim_ultra/verification.py` | `AuthorityRole.VERIFIER` only | `IndependentVerificationAuthority`, pure-Python 23-op oracle |
| Self-Evolution | `src/amde/aim_ultra/interfaces.py` | `PROMOTION_GATE` / `VERIFIER` | `ControlledSelfEvolutionController` (pre-mutation WAL commit + rollback) |
| AMF Model Foundry | `src/amde/aim_ultra/amf/*.py` | Registry/FSM + **Advisory runtime** | `ModelRegistry`, `ModelLifecycleController`, `ModelPortfolio`, **`AdvisoryModelAdapter` (new)** |
| External Providers | `src/amde/aim_ultra/providers/{base,connectors,kaggle}.py` | Optional, zero hard deps | Presence-only auth, `shell=False`, `is_private=True`, `enable_internet=False`, double-gated submission |
| Legacy AutoML Core | `src/amde/v6/`, `src/amde/{engine,wrapper}.py` | Retained compatibility | `24` active external callers of `amde.v6` confirmed — DO NOT remove |

## 2. Structural Improvements Completed This Mission
1. **AMF Advisory Runtime Integration (`src/amde/aim_ultra/amf/runtime_adapter.py`):**
   - Closed the gap noted in R8 (`amf_runtime_adapter: "NOT_RUN"`).
   - Enforces `AuthorityRole in {LLM_ADAPTER, PROPOSER}` (rejects `VERIFIER`, `PROMOTION_GATE`, `HOLDOUT_CUSTODIAN`).
   - Recursive `_strip_authority_claims` removes nested forbidden authority keys (`can_certify`, `can_promote`, `certified`, `promoted`, `verifier_approved`, `promotion_approved`, `bypass_verifier`, `override_gate`, `trust_level`, `actor_role`, `authority_role`) and records `FailureCategory.SECURITY_REJECTED` + `AMF_ADVISORY_AUTHORITY_CLAIM_BLOCKED` in `WalEventLedger`.
   - Caught and fixed a real idempotency bug during adversarial testing: `ev_sec_id` initially omitted `reject_on_authority_claim`, triggering `IdempotencyConflictError` when toggling strip vs reject modes on the same prompt/output. Fixed to include `rej` in `ev_sec_id` and `b` (`blocked_claims`) in `amf_prop:` event ID.
2. **Observability Over Silent Fallback Paths:**
   - Added module loggers (`_logger.debug` / `_logger.warning`) at 5 verified silent `except Exception: pass` sites: `dse_engine.py` (L111, L152), `portfolio_tracks.py` (L336), `ir.py` (L1631), `evidence.py` (L228), and `providers/kaggle.py` (L284). Preserved fallback semantics without changing contracts.
3. **Provenance-Safe Public Branding Integration:**
   - Kept protected V7.1.1 `SHA256SUMS.txt` byte-identical (`aedc09d1...`). Recorded `README.md` as the **5th explicit intentional delta** in `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` (`1,269/1,274` V7.1.1 entries untouched; `verify_v7_1_public_surface.py` passes `33` surfaces).

## 3. Known Remaining Architectural Debt (Honest Scope)
- **`amde2.py`** contains `34` silent `except: pass` handlers; left untouched to preserve V7.1.1 `SHA256SUMS.txt` digest stability until a dedicated V8 major release branch.
- **Python thread timeout caveat:** `AdvisoryModelAdapter._run_predictor_bounded` bounds caller wait via a daemon `threading.Thread` + `queue.Queue` (never blocks exit), because Python threads cannot be forcibly preempted; OS-level hard preemption requires `isolation.py` subprocess execution.
- **Per-step `_step_rust_native` trap:** Unbatched Python-loop calls into `_step_rust_native` incur 9 array copies/step (`3,042.73 ms`, `0.05x` vs `CompiledNumpyAlgIR`), whereas canonical `negotiate_backend` / compiled rollout achieves **`87.58 ms`** (`2.35x` faster than `compiled_numpy`). Callers must always route through `negotiate_backend()`.
- **Release CI pinning:** `.github/workflows/publish-pypi.yml` still triggers only on `tags: ['v6.*']`, and `.github/scripts/release-candidate-gate.cjs` pins `v7.1.1`. Intentionally left unchanged while release status is `NO_GO`.
- **Architecture B / V8 prototypes (`5` modules)** remain isolated `PROTOTYPE` implementations excluded from the `N=44` AIM ULTRA denominator.
