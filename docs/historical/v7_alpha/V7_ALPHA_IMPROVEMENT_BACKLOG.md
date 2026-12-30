# V7 Alpha Improvement Backlog

Updated: 2026-12-11
Scope: late-stage feature selection for the existing Alpha implementation.
Status: no speculative feature work started.

## Decisions

| Area | Decision | Basis and next step |
|---|---|---|
| Developer diagnostics | IMPLEMENTED IN ALPHA; no additional feature now | amde-v7 info, devices, and dispatch exist; amde doctor also exists. Validate entry points and improve messages only when a confirmed defect appears. |
| Dataset preflight | DEFER TO BETA | Estimators validate input schemas and preprocessing contracts, but there is no stable, reusable preflight report covering missingness, constants, target validity, and leakage risks. Define API and output contract before implementation. |
| Reproducibility metadata | IMPLEMENTED IN ALPHA; harden after qualification | Source/environment provenance, manifests, fingerprints, and a hash-chain event ledger exist. Broader run-manifest portability and independent evidence storage require a reviewed design. |
| Resource reporting | DEFER EXTENDED REPORTING TO BETA | Resource telemetry and ACR routing exist. memory_limit_mb is advisory, not enforced; avoid presenting estimates as actual usage or limits. |
| AutoML candidate diagnostics | DEFER TO BETA | Search, validation, and failure paths exist, but a unified candidate diagnostic schema is not established. Collect real user-facing failure cases before designing it. |
| Candidate deduplication | EXISTING / REVIEW ONLY | Candidate deduplication components exist. Do not replace them without evidence of a concrete collision or correctness defect. |
| Safe native fallback | IMPLEMENTED IN ALPHA; qualification remains | Rust/PyO3, C99 extension, portable C99 fallback, and Python fallback exist. Current local checks pass; platform matrix and final-commit artifacts remain open. |
| GPU execution | DEFER TO FINAL | wgpu is compiled in the local native artifact and devices enumerate, but GPU execution is not qualified. CUDA remains unused. |
| Hard memory/process sandboxing | DEFER TO FINAL | Current advisory budgets and in-process guards do not provide OS-level containment. Adding a sandbox late would require separate threat modeling and architecture review. |
| Broad rewrite or new research subsystem | REJECT FOR ALPHA | Existing Alpha gates and release artifacts need exact-candidate qualification first. No user value justifies destabilizing validated components now. |

## Alpha implementation decision

No new architecture or optional dependency is justified before the current candidate's CI, native safety, manifest, evidence-integrity, and exact-artifact gates close. Continue only with confirmed release blockers and documentation/evidence reconciliation. Track deferred work in V7_FINAL_ROADMAP.md.
