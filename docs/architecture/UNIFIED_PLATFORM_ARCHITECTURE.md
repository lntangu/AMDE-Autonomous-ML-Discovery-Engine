# AMDE Unified Platform Architecture (One Repository)

`lntangu/AMDE-Autonomous-ML-Discovery-Engine` is the single official AMDE repository uniting:

| Layer / Package | Path | Authority / Role |
|---|---|---|
| **AMDE Core / V6 / V7 / Arena (`amde-automl` `7.1.1`)** | `src/amde/`, `rust/crates/*` | Stable AutoML, async SHA-256 ledger, Arena, C99/Rust ACR, CLIs `amde`, `amde2`, `amde-v6`, `amde-v7`, `amde-arena` |
| **AIM ULTRA GA Research Subsystem** | `src/amde/aim_ultra/`, `tests/aim_ultra/` | Qualified AIM ULTRA GA (`8122a335`, `aim-ultra-ga-20261224`), VCFE v1–v3, CLIs `amde-ultra`, `aim-ultra` |
| **AMDE V7.5 Foundation Layer** | `src/amde_v75/`, `rust/amde_v75_core/` | Lean stdlib-first runtime, `WalEventLedger`, `ResourceControllerV2`, PyO3 `abi3` exact fp64 core, repo-aware read-only `AimUltraGaAdapter` (`AMDE_AIM_ULTRA_GIT_DIR`), `amde-v75` CLI |
| **AMDE V8 Discovery & Profiles** | `src/amde_v8/`, `packaging/profiles/{classic,aim,full}/` | Temporal graph World Model, VOI (uncalibrated), Research Intelligence, Controlled Evolution, N-D contracts, Failure Frontier, `SHADOW_MODE_ONLY` Regime Router, `unified_bridge`, `amde-v8` CLI |
| **AGKTI Engineering Memory (Read-Only Pin)** | `vendor/agkti_eng_pkg_v1.1.0/`, `vendor/AGKTI_PIN.json` | Hash-pinned read-only knowledge package (`c90abbb8`, `PR-029`, `PROBE-001..010`); canonical AGKTI remains separate |
| **Failure Knowledge & Experiments** | `failure-knowledge/`, `experiments/` | 18 verified failure records, 9 linked prevention rules, 7 indexed experiment programs (negative results preserved) |
| **Governance & Audit Trail** | `repository-governance/`, `docs/governance/`, `scripts/validate_governance.py` | Five-branch policy, PR reconciliation, inventory, public disclosure audit, deterministic validator |

## Unified Bridge & Authority Boundaries

`src/amde_v8/unified_bridge.py` (exposed via `amde-v8 unified-status [--human] [--agkti PATH] [--git-dir PATH]`) provides a single stdlib-only, zero-heavy-ML snapshot (`amde-unified-status/1.0.0`) across all four layers without importing `numpy`, `sklearn`, `torch`, `lightgbm`, or `psutil`:

- **Layer discovery:** Inspects top-level `importlib.util.find_spec` `submodule_search_locations` on disk rather than calling `find_spec("a.b.c")` (which would eagerly import parent packages such as `amde.aim_ultra`).
- **Verification boundary:** Keeps AIM components `PROPOSAL_ONLY`, preserves System 3 / `IndependentVerificationAuthority` as `AUTHORITATIVE`, enforces read-only AIM ULTRA GA anchor verification (`aim-ultra-ga-20261224` @ `8122a3351200aab06ead76271b856b61373308eb`), keeps `RegimeAwareOptimizerRouter` in `SHADOW_MODE_ONLY`, and reports VOI calibration truthfully as `INSUFFICIENT_EVIDENCE_UNCALIBRATED`.
- **Resource honesty:** Exposes `amde_v75.resources.ResourceControllerV2` as the zero-dependency enforcement truth source (`memory_limit_enforced: false` unless kernel cgroup v2 hard limits are active and writable).
- **Profile isolation:** `classic` remains strictly decoupled from `amde_v8.unified_bridge` and `aim_ultra_ga`; `unified_bridge` belongs to the `full` profile only.
