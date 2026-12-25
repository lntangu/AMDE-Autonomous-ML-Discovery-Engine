# ADR-0002 — IEEE-754 Binary64, E-Graph & JSON Serialization Contract

- **Status:** `ACCEPTED`
- **AGKTI References:** `AGKTI-LIVE-001/002/003/005/006`, `DEF-V75-004g/004h`, `MAT-0018`, `MAT-0027`, `PR-012`, `PR-019`, `PR-021`, `PR-024`, `PR-025`, `PR-027`, `PR-028`.
- **Decision:**
  - Canonical contract ID: `v75-fp64-exact-v1`.
  - Commutative ops: `{"add", "mul", "mean_dot"}` only (`max`/`min` strictly ordered).
  - Non-finite operands (`NaN`, `±Inf`) and overflows (`|x| > 1e12`) fail closed identically in Python and Rust (fixes `DEF-V75-004g`).
  - State-transition semantics: `m_expr` and `v_expr` both observe **old** `(m, v)`; `delta_expr` observes **new** `(m, v)` (fixes `DEF-V75-004h`).
  - Rounding: unfused binary64 `x - lr * d` across scalar and vector paths (eliminates `AGKTI-LIVE-006` 1-ULP FMA lane/tail asymmetry).
  - JSON float parsing: `serde_json` `features = ["float_roundtrip"]` declared in `rust/amde_v75_core/Cargo.toml` (fixes `58/233` silent corruptions).
  - Canonical float formatting: match CPython `json.dumps` (`0 < |v| < 1e-4` scientific notation with 2-digit zero-padded exponent).
  - E-Graph merges: exact only; non-transitive approximate tolerance merges forbidden (`MAT-0027`).
  - Native wheel loader checks `egraph_contract_version() == "v75-fp64-exact-v1"` and fails closed to Python reference with warning on mismatch.
