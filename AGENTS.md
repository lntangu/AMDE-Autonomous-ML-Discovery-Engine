# AIM ULTRA Standing Rules

Canonical architecture anchor: `docs/aim-ultra/README.md`.
Canonical live status: `docs/aim-ultra/STATUS.md`.
Forensic baseline & reuse matrix: `docs/aim-ultra/G0_FORENSIC_AUDIT.md`.

## 1. Repository & Baseline Safety
- Protected release baseline: tag `v7.1.1`, commit `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`.
- Work ONLY in the isolated worktree `C:\Users\Admin\Downloads\amde-aim-ultra` on branch `research/aim-ultra-foundation`.
- Never modify `v7.1.1`, its tags, published packages, stable `V7.1.1` public APIs, the original dirty workspace (`AMDE_Autonomous_ML_Discovery_Engine`), or `C:\Users\Admin\Downloads\amde-aim-v3`.
- Never reset, clean, overwrite, force-push, rewrite history, publish packages, or mutate archived benchmark artifacts (`results/arena/official/`, `reports/arena/official_*`, `research/v6/artifacts/`, `benchmarks/`).
- Place all AIM ULTRA code under `src/amde/aim_ultra/` and tests under `tests/aim_ultra/`.

## 2. Trust, Security & Independence
- Candidate programs are strictly typed, bounded, data-only AlgIR ASTs. Never use `eval`, `exec`, arbitrary imports, or `pickle` on candidates or IPC payloads.
- Proposers, LLMs, model trainers, and candidate runners must never control verifier policy, independent reference semantics, sealed holdouts, or promotion thresholds.
- Never treat a determinism self-check as independent semantic verification, or a metadata/ID hash as a materialized-data fingerprint.
- Subprocess + Job Object is resource/crash containment, NOT a hardened sandbox for hostile native code. Document actual OS guarantees honestly.
- Unverified model outputs never silently become ground truth or self-training data.

## 3. Resource Limits (Workstation Defaults)
- CPU-first; cap nested thread pools (`OMP/OPENBLAS/MKL/NUMEXPR/RAYON/VECLIB/BLIS=1` inside workers, `<= 4` logical threads globally).
- Force `CUDA_VISIBLE_DEVICES=""` in CPU-only workers; do not eagerly import `torch`, `sklearn`, or `lightgbm` inside `amde.aim_ultra` core modules.
- Target worker/foundation RSS `<= 2 GiB`; check `>= 6 GiB` free physical RAM before heavy tests.
- Never invent missing resource metrics (use `None` / `"UNAVAILABLE"`).
- No mandatory GPU, CUDA, internet, paid APIs, or large weight downloads for the core foundation.

## 4. Testing, Evidence & Reporting
- Track `passed`, `failed`, `skipped`, `blocked`, `timeout`, and `not_run` separately; never hide denominator changes or weaken assertions.
- Record backend identity explicitly (`reference_scalar`, `compiled_numpy`, `v6_reference_ast`, `rust_native`, etc.) and distinguish `FIXTURE_SIMULATED` from `REAL_MODEL` runs.
- Preserve all failed/timeout/incomplete runs in experiment ledgers (anti-survival-bias).
- Never represent experimental, pilot, or inconclusive results as qualified.
- Every completion claim must cite exact code path, test result, commit SHA, and SHA-256 artifact evidence.
- Keep `docs/aim-ultra/STATUS.md` as the single canonical progress tracker; do not create duplicate status files.
