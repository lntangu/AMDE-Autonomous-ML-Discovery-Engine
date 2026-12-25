# AMDE V8 — Slice 1 & Slice 2 Audit, Benchmarks & `DEF-V75-005` Erratum

**Date:** `2026-12-25`
**Workspace:** `<UNIFIED_REPO_ROOT>` (branch `v8/main`, push to frozen V7.5 disabled)
**Frozen Base:** `v7.5.0-foundation-freeze` (`980b7d56767ee24c6c7190b6ef0b4a6e98805e7b`)
**AGKTI Package:** `agkti-eng-pkg/1.1.0` (`fed02a4`, exported cleanly from `ee6462b`, `package_sha256: 05c6ba992f09c2d6989cefe3f68eb946af195ac1ad5c8969b2f1c1db55ba2a88`)

## 1. Slice Status

| Slice | Status | Evidence |
|---|---|---|
| Slice 1 — Discovery Pipeline | `VERIFIED` (local WSL2) | `5/5` tests (`tests/test_v8_slice1.py`), live CLI `547.48 ms` (`logreg_c1.0`, CV `0.983333`, dummy `0.5`, margin `+0.483333`, replay `abs_diff: 0.0`, `KnowledgeAtlas` `45` nodes / `9` edges, `WAL` `head_seq=3`, failure isolation + `MAT-0027` blocklist filter) |
| Slice 2 — Algorithm Discovery | `VERIFIED` (local WSL2; **metric claim corrected in Phase H**) | `3/3` tests (`tests/test_v8_slice2.py`), live CLI `137.87 ms` (`rust_native` E-Graph dedup `18→16`, `1` diverging trap rejected, `5/5` top candidates 0-ULP bitwise Python/Rust parity, `3` verified primitives persisted). **ERRATA:** Prior single-run `4.58x` headline retracted — see [V8_SLICE2_METRIC_AUDIT_CORRECTION.md](../benchmarks/V8_SLICE2_METRIC_AUDIT_CORRECTION.md) (`hybrid_blend_a` was `7.38x` worse on `heldout_shifted_quad` and `0/10` on fresh seeds). |
| Slice 3 — Scientific Research | `DESIGNED` | Not yet implemented (next slice after independent V8 remote CI setup) |
| Slice 4 — Advanced Intelligence | `DESIGNED` | World Model, Value of Information, Controlled Self-Evolution remain `DESIGNED` |

Note: Cross-OS CI has not yet been configured for the separate V8 repo (local WSL2 verified only); hence status is `VERIFIED` (local WSL2), NOT `QUALIFIED` across 3 OSes.

## 2. `DEF-V75-005` — P1 Erratum Discovered Against Frozen `v7.5.0-foundation-freeze`

- **Detection:** V8 Slice 2's independent bitwise differential verifier (`assert_bitwise_f64_equal`) caught a `1-ULP` mismatch on `norm_mom_rms` (`rms_norm` reduction) between Python 3.14.4 (`1.4046217324211572`) and Rust `_amde_v75_core` (`1.404621732421157`).
- **Reproduction:** `m=[1.0, -1.0, 0.2, -0.2]`, `g=[1e2, -1e2, 0.001, -0.001]`, `w=0.2` → `nm=[20.8, -20.8, 0.16020000000000004, -0.16020000000000004]`.
  - CPython 3.12+ built-in `sum(x*x for x in nm)` (Neumaier compensated summation): `865.33132808` → `rms = 14.708257273722133`.
  - Explicit left-to-right loop / Python 3.10 / Rust `Iterator::sum`: `865.3313280800002` → `rms = 14.708257273722134`.
- **Root Cause:** `src/amde_v75/ir.py` used built-in `sum()` in `rms_norm` (line 314), `mean_abs` (line 316), `gn` (line 370), and `xn` (line 371), while `mean_dot` already used explicit left-to-right accumulation. CPython 3.12+ changed float `sum()` to Neumaier summation, silently breaking exact parity against both Python 3.10 and Rust!
- **Fix in V8:** Added explicit `_seq_sum()` left-to-right accumulator in `<UNIFIED_REPO_ROOT>/src/amde_v75/ir.py` (matches existing compiled Rust binary AND Python 3.10/3.12/3.14 bit-for-bit). Added regression test `test_def_v75_005_rms_norm_seq_sum_bitwise_parity`.
- **Frozen V7.5 & AGKTI Actions (Recommended):**
  - Tag `v7.5.0-foundation-freeze` (`980b7d5`) remains immutable; recommended P1 patch release `v7.5.1` backports `_seq_sum()` (and optionally `.fold(0.0_f64, |acc, v| acc + v)` in Rust `lib.rs`).
  - Proposed AGKTI rule candidate (`PROPOSED`, not yet ingested into AGKTI DB): `PR-029` — prohibit bare built-in `sum()` in exact IEEE-754 reference evaluators; enforce explicit left-to-right accumulation.

## 3. Verification Summary

- `ruff check src tests --select F,B,E9`: `All checks passed!`
- `PYTHONPATH=src:/tmp/amde_v75_unpack_0xXl7p python3 -m pytest -v`: **`37 passed, 1 skipped (Windows live test) in 6.36s`**
- `agkti probes run --repo <UNIFIED_REPO_ROOT>`: **`9/9 PASS`, `failed: 0`**
- Zero eager heavy-ML imports verified for both `amde_v75` and `amde_v8`.
- Note on Slice 2 E-Graph dedup: `momentum_0.7_dup_add` (`add(0.0, mul(1.0, m))`) is **correctly preserved** (not collapsed to `m`) because `(-0.0) + (+0.0) == (+0.0)` under IEEE-754 signed-zero semantics; the 2 strictly sound commutative duplicates (`rms_comm_a/b`, `hybrid_blend_a/dup`) were eliminated.
