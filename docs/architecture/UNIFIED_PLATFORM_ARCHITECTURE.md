# AMDE Unified Platform Architecture (One Repository)

`lntangu/AMDE-Autonomous-ML-Discovery-Engine` is the single official AMDE repository uniting:

| Layer / Package | Path | Authority / Role |
|---|---|---|
| **AMDE Core / V6 / V7 / Arena (`amde-automl` `7.1.1`)** | `src/amde/`, `rust/crates/*` | Stable AutoML, SHA-256 ledger, Arena, C99/Rust ACR, CLIs `amde`, `amde2`, `amde-v6`, `amde-v7`, `amde-arena` |
| **AIM ULTRA GA Research Subsystem** | `src/amde/aim_ultra/`, `tests/aim_ultra/` | Qualified AIM ULTRA GA (`8122a335`, `aim-ultra-ga-20261224`), VCFE v1–v3, CLIs `amde-ultra`, `aim-ultra` |
| **AMDE V7.5 Foundation Layer** | `src/amde_v75/`, `rust/amde_v75_core/` | Lean zero-heavy-ML runtime, `WalEventLedger`, `ResourceControllerV2`, PyO3 `abi3` exact fp64 core, `amde-v75` CLI |
| **AMDE V8 Discovery & Profiles** | `src/amde_v8/`, `packaging/profiles/{classic,aim,full}/` | World Model, VOI (uncalibrated), Research Intelligence, Controlled Evolution, N-D contracts, Failure Frontier, `SHADOW_MODE_ONLY` Regime Router, `amde-v8` CLI |
| **AGKTI Engineering Memory (Read-Only Pin)** | `vendor/agkti_eng_pkg_v1.1.0/`, `vendor/AGKTI_PIN.json` | Hash-pinned read-only knowledge package (`c90abbb8`, `PR-029`, `PROBE-001..010`); canonical AGKTI remains separate |
| **Failure Knowledge & Experiments** | `failure-knowledge/`, `experiments/` | 18 verified failure records, 9 linked prevention rules, 7 indexed experiment programs (negative results preserved) |
| **Governance & Audit Trail** | `repository-governance/`, `docs/governance/`, `scripts/validate_governance.py` | Five-branch policy, inventory, public disclosure audit, deterministic validator |
