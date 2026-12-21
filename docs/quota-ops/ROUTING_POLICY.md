# AIM ULTRA — Adaptive Quota-Efficiency & Engineering Value Policy (v1.1)

**Objective:** Maximize verified AIM ULTRA engineering value per unit of quota without weakening correctness, security, test coverage, or reproducibility.

## 1. Tiers A–D (`scripts/quota_ops/core.py route`)
- **Tier A (`Gemini Helium (XHigh)` preferred, alt `Gemini Neon (XHigh)`):** architecture, invariants, complex algorithms, root-cause, security architecture, concurrency, cross-subsystem integration, research decisions, training strategy, critical review, acceptance gates. Never downgrade.
- **Tier B (`Orchestrator (Neon)` multi-file / `Gemini Hydrogen (Medium)` bounded):** well-defined implementation, small edits, adapter migrations, tests, routine debugging, docs updates, structured refactors. `docs_update` is excluded from Swarm.
- **Tier C (`run_workflow` with `flash` / `flash_lite`):** classification, inspection, mechanical checks, summaries, extraction, bulk validation. Escalate only anomalies.
- **Tier D (local scripts, zero LLM):** hashing, git state, manifest verification, affected-test selection, fail-closed test log parsing, safe checkpoint/dataset checks, ledger validation.

## 2. Quota-Source Enforcement
- Live quota is not exposed to agent tools.
- Passing `--quota-mode high|moderate|low` requires `--quota-source ui_observed|cli_usage`.
- When `--quota-mode unknown` or `--quota-source unavailable|reset_expected_unconfirmed`, routing locks conservatively to `concurrency=1` and `swarm_justified=False` (no multi-worker Swarm or Orchestrator).
- Never invent `Orchestrator (Helium)` presets or fabricate quota readings.

## 3. Conservative Test-Selection & Log Verification
- `docs_only` uses a strict allowlist (never `requirements.txt`, `data/*`, `*.csv`, `config/*`, `manifests/*`).
- Unmapped `src/` modules, dynamic imports, native/runtime hubs, `conftest.py`, `tests/support.py`, AST parse errors, configs, and data files escalate conservatively to Level 3 or Level 4 with dual-domain manifest verification (`scripts/aim_ultra/verify_research_manifest.py`).
- `summarize-test-log` fails closed on non-zero exit code, zero tests executed, multiple/conflicting summaries, crashes (`Fatal Python error`, segfault, panic), or unrecognized logs (`INCONCLUSIVE` / `FAILED`).

## 4. Workflow & Data Safety
- All 6 workflows share `scripts/quota_ops/wf_safety.py`: `shell=False`, `sys.executable`, explicit `cwd`, bounded `timeout=` with process-tree cleanup, workspace-contained non-symlink path validation, leading-`-` rejection, and strict arg schemas.
- `ml_ops.py` refuses pickle deserialization (`.pt`, `.pth`, `.pkl`, `.pickle`, `.joblib`, `.bin`, `.ckpt`), validates SafeTensors shapes/dtypes/bounds/non-overlapping offsets, rejects `bool` as numeric, distinguishes exact vs. canonical row overlap (never certifying "leakage-free" without near-dup/group/temporal audits), and requires replicate/CI metadata before marking benchmark improvements as statistically supported.

## 5. Manifest & Ledger Rules
- Keep protected V7.1.1 `SHA256SUMS.txt` byte-identical (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`). Track research additions in `manifests/research/SHA256SUMS_AIM_ULTRA.txt`.
- `ENGINEERING_LEDGER.json` enforces strict ISO-8601 tz-aware timestamps, non-bool nonnegative counters, workspace-contained verified log SHA-256 hashes (when provided), non-null quota only for `ui_observed`/`cli_usage`, and no self-comparisons.
