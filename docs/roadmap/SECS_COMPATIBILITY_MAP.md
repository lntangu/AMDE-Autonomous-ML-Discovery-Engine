# AMDE V8 → SECS Long-Term Strategic Compatibility Map

> **Post-PR#46 Update:** CPU-first baselines now exist for all 9 modalities (`src/amde_v8/modalities/`), AST-free symbolic regression (`src/amde_v8/symbolic_regression.py`), probability calibration/drift (`src/amde_v8/calibration.py`), and explicit backdoor causal refusal contracts (`src/amde_v8/failure_diagnosis.py`). Neural foundation backbones, calibrated VOI, and formal proof-carrying certificates remain future milestones.

AMDE V8 is **NOT** SECS and does **not** claim to implement SECS. This map cleanly separates verified V8 foundations from future SECS research milestones.

| SECS Capability | V8 Implemented Foundation | Missing Components for SECS | Extension Interface | Evidence |
|---|---|---|---|---|
| Scientific knowledge representation | `KnowledgeAtlas` SQLite graph + pinned `agkti-eng-pkg/1.1.0` (`29` rules, `49` failure modes, `262` findings) | Formal ontology, typed logic formulas, automated conflict resolution | `amde_v8.knowledge_atlas`, `amde_v75.knowledge.AgktiKnowledgeClient` | `vendor/AGKTI_PIN.json`, `PROBE-001`..`010` |
| Verified discovery & provenance | `WalEventLedger` (chained SHA-256) + CAS `ArtifactRegistry` + `ReplayIndependentVerifier` | Formal proof-carrying certificates | `amde_v75.ledger`, `amde_v8.verifier` | `tests/test_v8_slice1.py`, `tests/test_v8_slice3.py` |
| Mathematical & computational reasoning | AlgIR VM + E-Graph canonicalizer (`v75-fp64-exact-v1`, 0-ULP Python/Rust parity) | Symbolic theorem proving, SMT/Lean integration, verified rewrite synthesis | `amde_v75.ir`, `rust/amde_v75_core/` | `evidence/phase_ac_artifact_identity.json`, `phase_ae_results.json` |
| Multi-domain knowledge & packs | `DomainPackRegistry` with 3 `VALIDATED` packs (`tabular_ml`, `numerical_optimization`, `scientific_experimentation`) | Field-validated `QUALIFIED` packs across physics/bio/engineering | `amde_v8.domain_packs`, `amde_v75.extensions.DomainPack` | `tests/test_v8_domain_packs.py` |
| N-D & multimodal data | `NDTensorContract` (10 modalities, rank ≠ semantics) + checkpointable `StreamingMeanVariance` | Zero-copy Arrow/Zarr/DLPack I/O, neural modality encoders & fusion | `amde_v8.nd_data` | `tests/test_v8_three_profile_release.py` |
| Reproducible experimentation | `GroupKFold` (`PR-003`), metric-bound cache (`PR-004`), pre-registration JSON bundles (AB–AE) | Automated prospective experiment registry | `amde_v75.classic`, `evidence/phase_a*_preregistration.json` | `evidence/phase_a*_results.json` |
| Compositional algorithm construction | `AlgorithmDiscoveryEngine` + 18-program pool + `RegimeAwareOptimizerRouter` | Open-ended verified operator invention beyond fixed IR primitives | `amde_v8.algo_discovery`, `amde_v8.optimizer_router` | `evidence/phase_ae_results.json` |
| Failure-frontier & anti-cycling memory | `FailureFrontierStore` (6 epistemic states + Jaccard repeat detection + condition-aware reconsideration) | Semantic embedding retrieval & causal root-cause graphs | `amde_v8.failure_frontier` | `tests/test_v8_three_profile_release.py` |
| Controlled self-improvement | `ControlledSelfEvolution` (proposal-only, fail-closed human approval gate) | Formally verified patch synthesis & automated canary rollback | `amde_v8.evolution` | `tests/test_v8_slice4_intel_and_evo.py` |
| Resource-efficient research | `ResourceControllerV2` + `ValueOfInformationEngine` + shadow router (`0.118 ms`) | Calibrated VOI (`n~104` clusters), cgroup v2 hard RAM enforcement, GPU scheduler | `amde_v75.resources`, `amde_v8.voi` | `evidence/phase_ac_results.json`, `phase_ae_results.json` |
| Causal & counterfactual reasoning | None (explicitly deferred to avoid false correlation claims) | Structural causal models, do-calculus, confounding sensitivity | Future Domain Pack / extension | `FINAL_ARCHITECTURE_GAP_MATRIX.md` |

## Proposed Strategic Milestones Toward SECS
1. **Calibrated Research Allocation:** Reach `n >= 42` (`MDE=0.08`) → `n ~ 104` (`ΔBrier=0.05`) independent field-log clusters to move VOI out of `INSUFFICIENT_EVIDENCE_UNCALIBRATED`.
2. **Formal Verification Bridge:** Attach proof obligations/bounds to AlgIR rewrites and evolutionary proposals.
3. **Individual Modality Qualification:** Add optional GPU extras and independently qualify time-series, text, image, audio, video, 3D, and 4D pipelines before attempting fusion.
4. **Causal Extension Layer:** Introduce explicit SCM/intervention contracts before enabling causal discovery claims.
