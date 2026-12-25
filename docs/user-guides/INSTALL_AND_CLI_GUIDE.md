# AMDE V8.0.0rc1 — Installation, Profiles & CLI Guide

One coherent repository (`lntangu/amde-v8-foundation`, private), three independently installable profile distributions sharing `amde-v8-foundation` and optional native `amde-v75-core` (`cp310-abi3`).

## Supported Platforms
- **Linux x86_64:** Python 3.10, 3.12, 3.14 (`manylinux_2_34_x86_64`)
- **Windows x86_64:** Python 3.12 (`win_amd64`)
- **macOS ARM64:** Python 3.12 (`macosx_11_0_arm64`)

## Install From Local Wheels (Offline-Capable)
```bash
# Core zero-heavy-ML install (no numpy, sklearn, scipy, torch, LLM, or GPU):
python -m pip install --no-deps dist/py/amde_v8_foundation-8.0.0rc1-py3-none-any.whl dist/native/amde_v75_core-*.whl

# Profile meta-wheels (install with matching extras when online or from wheelhouse):
python -m pip install "amde-v8-foundation[classic]==8.0.0rc1"   # or dist/profiles/amde_v8_classic-8.0.0rc1-py3-none-any.whl
python -m pip install "amde-v8-foundation[aim]==8.0.0rc1"       # or dist/profiles/amde_v8_aim-8.0.0rc1-py3-none-any.whl
python -m pip install "amde-v8-foundation[full]==8.0.0rc1"      # or dist/profiles/amde_v8_full-8.0.0rc1-py3-none-any.whl
```

## Quickstart CLI Commands (`amde`, `amde-v8`, `amde-v75`)
```bash
amde-v8 info --human
amde-v8 doctor
amde-v8 profile list
amde-v8 profile inspect --name classic
amde-v8 modality list
amde-v8 plan --task classification --budget 3 --dry-run
amde-v8 route --minibatch --dim 12 --samples 200
amde-v8 domain validate
amde-v8 failure-frontier list
amde-v8 kaggle checklist
amde-v8 evidence
amde-v8 benchmark-audit
amde-v8 slice1 run --out ./out_s1 --budget 4
amde-v8 slice2 run --out ./out_s2 --budget 18
amde-v8 slice3 run --out ./out_s3 --seeds 10
amde-v8 replay --ws ./out_s1
```

## Troubleshooting
- **Missing native wheel:** V8 cleanly falls back to pure-Python `v75-fp64-exact-v1` reference (`doctor` prints `native_contract: "python_reference"`).
- **Missing SciPy for `L-BFGS-B`:** Optional backend (`[optimize]` or `[full]`); `RegimeAwareOptimizerRouter` routes to `REGIME_D_UNCERTAIN` cleanly if SciPy is absent.
- **`memory_limit_enforced: false`:** Expected on standard POSIX/Windows without cgroup v2 hard limits.
