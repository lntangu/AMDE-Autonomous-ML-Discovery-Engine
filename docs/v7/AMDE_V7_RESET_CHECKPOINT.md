# AMDE 7.0 — Post-Reset AI Agent Continuation Checkpoint

> **MANDATORY FIRST INSTRUCTION FOR RESUMING AGENT:**  
> Read [`docs/v7/AMDE_V7_PRE_RESET_FORENSIC_AUDIT.md`](AMDE_V7_PRE_RESET_FORENSIC_AUDIT.md) in full **before** modifying any code, running benchmarks, or claiming results. Do not repeat Phase 0 profiling or re-implement already-committed Rust crates.

---

## 1. Exact Git & Repository State (Verified 2026-12-09)

| Field | Exact Verified Value |
| :--- | :--- |
| **Repository** | `lntangu/AMDE-Autonomous-ML-Discovery-Engine` |
| **Active Branch** | `research/amde-v7-rust-native-acr` (tracking `origin/research/amde-v7-rust-native-acr`) |
| **Stable Base (`origin/release-amde-automl`)** | `7a56eec699f39df98411dfa1992f1a80899d0e91` (PR #20 already merged) |
| **Immutable Tag (`v6.0.0^{}`)** | `1d983e171d9c0ae370c55b45e099750871221e23` (untouched) |
| **Latest Local & Remote Commit (`HEAD`)** | `2a5f3600eca9b3e344ea29f7a317c2fc1e0a9450` (`feat(v7): add Python V7 ACR package, native fallback parity, and Windows GPU benchmark`) |
| **Prior Branch Commits** | `a704f54` (Phase 0 audit + `.gitignore`), `16e41a5` (4-crate CUDA-free Rust workspace), `2a5f360` (Python `amde.v7` + fallback parity + Windows GPU `acr_bench.exe` JSON) |
| **Existing Draft PR** | `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/21` (Draft, unmerged, base `release-amde-automl`; created prior to pre-reset sprint — do NOT merge or publish) |
| **Installed Local Native Wheel (WSL2 Python 3.14.4)** | `amde-v7-native 0.7.0.dev0` (`/tmp/amde_v7_wheels/amde_v7_native-0.7.0.dev0-cp310-abi3-linux_x86_64.whl`), `import _amde_v7_native` works globally |

### Changed & Untracked Working-Tree Files (Uncommitted — Ready to Verify & Commit After Reset)

| Status | Path | Purpose |
| :--- | :--- | :--- |
| `M` | `src/amde/v7/cli.py` | Added `discover` subcommand (`--protocol eval_budget\|compute_budget`, `--eval-budget`, `--time-budget`, `--seed`, `--workers`, `--with-validation`, `--json`) |
| `??` | `src/amde/v7/discovery.py` | `AMDEV7DiscoveryEngine`, `V7DiscoveryConfig`, `BehavioralUCBSurrogate`, `compute_stability_score`, strict `eval_budget` vs `compute_budget` protocols; smoke-tested (`eval_budget=10`: `0.1013s`, `98.68 evals/s`; `compute_budget=0.8s`: `0.8002s`, `44` full evals + `109` ASHA rung-1 + `208` surrogate-screened, `best_fitness=0.658893`) |
| `??` | `docs/v7/DISCOVERY_PRIOR_ART_AND_DESIGN.md` | Prior-art synthesis, V6 research gap analysis, V7 mechanisms, falsifiable hypotheses |
| `??` | `docs/v7/AMDE_V7_PRE_RESET_FORENSIC_AUDIT.md` | 16-section pre-reset forensic audit & architecture plan |
| `??` | `docs/v7/AMDE_V7_RESET_CHECKPOINT.md` | This continuation checkpoint |

*(Note: A stale local branch `research/amde-v7-rust-acr` also exists at `1fda9bd`; ignore it and continue ONLY on `research/amde-v7-rust-native-acr`.)*

---

## 2. Completed Tasks (Do Not Redo)

- [x] Verified stable base `7a56eec` (PR #20 merged) and immutable `v6.0.0` tag `1d983e1`.
- [x] Completed Phase 0 `cProfile` + `tracemalloc` + C99 vs NumPy/Python/AST baseline + 22-file CUDA audit (`docs/v7/PHASE0_FORENSIC_AUDIT.md`, commit `a704f54`).
- [x] Built & unit-tested 4-crate strictly CUDA-free Rust workspace (`rust/Cargo.toml`, `amde_algir`, `amde_egraph`, `amde_acr`, `amde_py` PyO3 `abi3-py310`; 4/4 `cargo test` passed; `--no-default-features` CPU-only check passed; `cargo tree` confirmed zero CUDA/NVCC/cuDNN/PTX crates; commit `16e41a5`).
- [x] Fixed `SklearnMlp2Layer` off-by-one (`range(steps + 1)`), Rust `behavioral_probe_native` signature formatting (`round_ties_even()`), and pure-Python fallback `max_steps_override` + `per_lr_scores` schema parity (`2a5f360`).
- [x] Verified Python/Rust parity across `adam`, `sgd`, `momentum`, `nesterov`, `adagrad` (`<1e-10` on Discovery/Validation/Sealed OOD), exact E-Graph & BehavioralProbe hash parity, and `OOD4_digits_mlp` 1/5/20-step exact parity (step-100 1-sample argmax drift under `rmsprop` confirmed as non-convex Lyapunov sensitivity to OpenBLAS DGEMM vs FMA order).
- [x] Verified physical Windows GPU execution via `wgpu` (`x86_64-pc-windows-gnu` `acr_bench.exe` -> `reports/v7/windows_physical_gpu_acr_bench.json`, `cuda_used: false`): Quadro P2000 DX12 **135.01x** / Vulkan **104.78x**; Intel UHD 630 DX12 **89.75x** / Vulkan **73.58x** at 2M elems × 60 steps (max f32 diff `<= 6.68e-6`).
- [x] Authored `docs/v7/DISCOVERY_PRIOR_ART_AND_DESIGN.md`, `src/amde/v7/discovery.py`, `src/amde/v7/cli.py` (`discover`), `docs/v7/AMDE_V7_PRE_RESET_FORENSIC_AUDIT.md`, and this checkpoint; ran 2-second smoke tests on `amde.v7 discover`.

---

## 3. Incomplete Tasks & Prioritized Post-Reset Work Queue

Execute strictly in this order after quota reset:

### Milestone 1 — Commit Uncommitted V7 Discovery Implementation (Commit 4)
1. Review `git diff src/amde/v7/cli.py` and verify `src/amde/v7/discovery.py` with a quick `--with-validation` smoke check.
2. Stage and commit `docs/v7/DISCOVERY_PRIOR_ART_AND_DESIGN.md`, `docs/v7/AMDE_V7_PRE_RESET_FORENSIC_AUDIT.md`, `docs/v7/AMDE_V7_RESET_CHECKPOINT.md`, `src/amde/v7/discovery.py`, `src/amde/v7/cli.py` (`feat(v7): implement stability-regularized UCB surrogate discovery engine`).

### Milestone 2 — Confirmatory Execution & Discovery Benchmarks (`scripts/v7/run_v7_benchmarks.py`)
1. Write and run `scripts/v7/run_v7_benchmarks.py` emitting two JSON reports:
   - `reports/v7/execution_benchmark.json`: interleaved multi-trial median/P90 (`reference_ast`, `pure_python`, `compiled_numpy`, `native_c` in `/tmp`, `rust_scalar`, `rust_simd`, `rust_fused_rollout`, `rust_rayon_batch`, `egraph_rust` vs `egraph_python`, `probe_rust` vs `probe_python`, cold import `amde.v7` vs `amde.v6`).
   - `reports/v7/discovery_benchmark.json`:
     - **Eval-budget protocol (`eval_budget=60`, 10 seeds `[11, 23, 37, 53, 71, 89, 101, 127, 149, 173]`):** `AMDE_V7` vs `AMDE_V6_Full`, `Random`, `StandardGP`, `RegEvo_LionStyle` + 6 human baselines on Discovery, Validation, Sealed OOD (fresh unopened `SealedOODSuite` per seed). Compute exact paired sign-flip p-values ($2^{10}=1024$), Holm-Bonferroni correction, 95% bootstrap CIs, Win/Loss/Tie, paired Cohen's $d$.
     - **Compute-budget protocol (`time_budget_s=2.0`, 5 seeds `[11, 23, 37, 53, 71]`):** `AMDE_V7_Compute` (and optional ablation `use_asha_screening=False`) vs `AMDE_V6_Full` and `Random`; measure wall-clock time, full evals/sec, Discovery/Validation/Sealed OOD fitness, and time-to-target-OOD ratio.
2. Report ALL findings honestly — mark statistically non-significant differences as `INCONCLUSIVE / NO_SIGNIFICANT_GAIN`.

### Milestone 3 — Unit Test Suites & Multi-OS Native Wheel CI (Commit 5)
1. Create 3 test suites:
   - `tests/unit/test_v7_rust_parity.py` (single-step `dim=10,64,512,4096`, fused Discovery/Val/OOD parity, `OOD4_digits_mlp` 20-step parity, EGraph & BehavioralProbe hash parity, fail-closed `CandidateDivergenceError`, `_NATIVE_MOD=None` fallback parity incl. `max_steps_override` & `per_lr_scores`).
   - `tests/unit/test_v7_acr_and_cuda_free.py` (ACR thresholds `dim=2048` & `GPU_MIN_ELEMENTS=262_144`, software adapter filtering `llvmpipe`/`Microsoft Basic Render Driver`, static zero-CUDA scan over `rust/` + `src/amde/v7/`, `cuda_used==False` checks).
   - `tests/unit/test_v7_discovery_and_packaging.py` (determinism across seeds, strict `eval_budget` vs `compute_budget` separation, zero `SealedOODSuite` leakage assertion, CLI `info`/`devices`/`dispatch`/`discover`, `amde.__version__ == "6.0.0"` preserved while `amde.v7.__version__ == "7.0.0.dev0"`).
2. Add `.github/workflows/v7-rust-acr.yml` (`cargo test`, `--no-default-features`, zero-CUDA `cargo tree` gate, `maturin build` across `ubuntu-latest`, `windows-latest`, `macos-latest`, Python/Rust parity tests).
3. Run all 3 suites on Linux (native Rust) AND Windows (`python.exe`, pure-Python fallback path). Commit Milestone 2 + 3.

### Milestone 4 — Final Architecture Report, Regression Verification, Manifest & Draft PR Update (Commit 6)
1. Write `docs/v7/AMDE_V7_ARCHITECTURE_AND_RESULTS.md` with exact measured numbers from `reports/v7/*.json`.
2. Run existing V6 regressions (`tests/unit/test_v6_*.py`, `tests/unit/test_web_data_integrity.py`), pure-Python V6 wheel build (`AMDE_DISABLE_NATIVE_BUILD=1 python3 -m build --wheel --outdir /tmp/amde_v6_dist_check`), and native V7 wheel clean-venv smoke test (`/tmp/amde_v7_venv_test`).
3. Stage all tracked files (`git add`), run `python3 scripts/generate_manifest.py`, stage `SHA256SUMS.txt`, verify with `python3 scripts/verify_manifest.py`, `python3 -m unittest tests.unit.test_manifest_completeness -v`, and `git diff --cached --check`.
4. Commit, push `research/amde-v7-rust-native-acr`, update Draft PR #21 description via `gh.exe pr edit 21` (do **NOT** merge PR #21).

---

## 4. Key File Paths

- **Forensic & Research Docs:** `docs/v7/AMDE_V7_PRE_RESET_FORENSIC_AUDIT.md`, `docs/v7/PHASE0_FORENSIC_AUDIT.md`, `docs/v7/DISCOVERY_PRIOR_ART_AND_DESIGN.md`
- **Rust Workspace:** `rust/Cargo.toml`, `rust/crates/amde_algir/src/lib.rs`, `rust/crates/amde_egraph/src/lib.rs`, `rust/crates/amde_acr/src/lib.rs`, `rust/crates/amde_acr/src/bin/acr_bench.rs`, `rust/crates/amde_py/src/lib.rs`, `rust/crates/amde_py/pyproject.toml`
- **Python V7 Package:** `src/amde/v7/__init__.py`, `src/amde/v7/native.py`, `src/amde/v7/runtime.py`, `src/amde/v7/discovery.py`, `src/amde/v7/cli.py`
- **Existing V6 Reference:** `src/amde/v6/{ir,backends,egraph,benchmarks,qd_archive,meta_policy,operators,engine,planner,hardware,scheduler}.py`, `src/amde/v6/_native/algir_core.c`
- **Measured Evidence:** `reports/v7/windows_physical_gpu_acr_bench.json`

---

## 5. Exact Commands for Next Session

```bash
# 1. Re-verify clean branch state and read audit
git status --short --branch && git log -4 --oneline

# 2. Quick validation smoke on uncommitted discovery.py before Commit 4
python3 -m amde.v7 discover --protocol eval_budget --eval-budget 15 --seed 11 --with-validation --json

# 3. Rebuild Linux PyO3 wheel ONLY if rust/ files are modified
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin build --release -m rust/crates/amde_py/Cargo.toml -i python3 -o /tmp/amde_v7_wheels
python3 -m pip install --force-reinstall --no-deps --break-system-packages /tmp/amde_v7_wheels/amde_v7_native-*.whl

# 4. Run Windows fallback unit tests from WSL2
WSLENV=PYTHONPATH/p PYTHONPATH="$PWD/src" timeout 120 python.exe -m unittest tests.unit.test_v7_rust_parity tests.unit.test_v7_acr_and_cuda_free tests.unit.test_v7_discovery_and_packaging -v < /dev/null

# 5. Update and verify manifest BEFORE final commit
git add -A && python3 scripts/generate_manifest.py && git add SHA256SUMS.txt
python3 scripts/verify_manifest.py && python3 -m unittest tests.unit.test_manifest_completeness -v

# 6. Update Draft PR #21 (ALWAYS pass timeout + < /dev/null for Windows gh.exe)
timeout 30 "/mnt/c/Program Files/GitHub CLI/gh.exe" pr edit 21 --body-file /tmp/pr21_body.md < /dev/null
```

---

## 6. Critical Environment Rules, Risks & Hard Constraints

- **DO NOT** merge PR #21, commit/push to `release-amde-automl`, modify `v6.0.0`, publish to PyPI, or change `pyproject.toml` `version = "6.0.0"`.
- **DO NOT** touch `results/arena/official/*` or `research/v6/artifacts/*`.
- **DO NOT** introduce CUDA/NVCC/PTX/`cudarc`/`torch.cuda` anywhere in `rust/` or `src/amde/v7/`.
- **WSL2 / Windows CLI quirks:**
  - Always pass `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` to `maturin` (WSL2 Python 3.14.4 has no `/usr/include/python3.14`) and `--break-system-packages` to Linux `pip`.
  - Always suffix Windows `.exe` invocations (`gh.exe`, `python.exe`, `cmd.exe`) with `< /dev/null` and prefix with `timeout <sec>` so they never hang on stdin.
  - On Windows Rust builds, use `--target x86_64-pc-windows-gnu` with `PATH=C:\msys64\ucrt64\bin;%PATH%` (MSVC `cl.exe` is not installed).
  - Never allow `llvmpipe` or `Microsoft Basic Render Driver` (`device_type == "Cpu"`) to be treated as hardware GPUs.
- **Zero fabrication rule:** Report null or negative discovery outcomes honestly as `INCONCLUSIVE` / `NO_SIGNIFICANT_GAIN`. Never conflate `compute_budget` throughput with `eval_budget` sample efficiency.
