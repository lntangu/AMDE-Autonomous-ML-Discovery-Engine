#!/usr/bin/env python3
"""Forensic dual-wheel & no-compiler isolated venv validation for AMDE v6.

Verifies three build/install scenarios from fresh isolated temporary directories
outside the repository checkout:
1. Build A: AMDE_DISABLE_NATIVE_BUILD=1 -> pure py3-none-any wheel, zero binaries,
   native_backend_info()['available'] == False, clean fallback execution.
2. Build B: Compiler absent (PATH stripped + CC=/nonexistent_cc_binary) WITHOUT
   AMDE_DISABLE_NATIVE_BUILD -> still produces py3-none-any wheel with Root-Is-Purelib: true,
   zero binaries, runs with torch also blocked.
3. Build C: Default native C99 build -> platform-specific wheel tag, contains _algir_core,
   native_backend_info()['available'] == True, executes native C kernels, passes
   differential parity (<= 1e-10) & adversarial checks inside isolated venv.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import venv
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "benchmarks" / "v6_hardware_matrix" / "results" / "dual_wheel_forensic_audit_v2.json"
BINARY_SUFFIXES = (".so", ".pyd", ".dll", ".dylib")


def _clean_build_dirs() -> None:
    for rel in ("dist", "build", "src/amde_automl.egg-info"):
        target = ROOT / rel
        if target.exists():
            shutil.rmtree(target)


def _create_no_compiler_bin_dir(base: Path) -> Path:
    bin_dir = base / "no_cc_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    allowed_cmds = [
        "python3",
        "python",
        "sh",
        "bash",
        "env",
        "uname",
        "which",
        "ls",
        "cat",
        "rm",
        "cp",
        "mkdir",
    ]
    for cmd in allowed_cmds:
        resolved = shutil.which(cmd)
        if resolved:
            link = bin_dir / cmd
            if not link.exists():
                os.symlink(resolved, link)
    # Include essential coreutils dir binaries except compilers just in case build scripts invoke basic POSIX tools
    sys_python = Path(sys.executable).resolve()
    if not (bin_dir / "python3").exists():
        os.symlink(sys_python, bin_dir / "python3")
    return bin_dir


def _inspect_wheel(whl_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(whl_path, "r") as zf:
        names = zf.namelist()
        wheel_meta_name = next((n for n in names if n.endswith(".dist-info/WHEEL")), None)
        wheel_meta_text = zf.read(wheel_meta_name).decode("utf-8") if wheel_meta_name else ""
    binaries = [n for n in names if n.lower().endswith(BINARY_SUFFIXES)]
    c_sources = [n for n in names if n.endswith(".c")]
    tags = []
    root_is_purelib = None
    for line in wheel_meta_text.splitlines():
        if line.startswith("Tag:"):
            tags.append(line.split(":", 1)[1].strip())
        elif line.startswith("Root-Is-Purelib:"):
            root_is_purelib = line.split(":", 1)[1].strip()
    return {
        "filename": whl_path.name,
        "size_bytes": whl_path.stat().st_size,
        "root_is_purelib": root_is_purelib,
        "tags": tags,
        "compiled_binaries": binaries,
        "c_sources": c_sources,
    }


def _run_probe_in_isolated_venv(
    whl_path: Path,
    *,
    expect_native: bool,
    block_torch: bool = False,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="amde_venv_audit_") as tmp:
        tmp_path = Path(tmp)
        venv_dir = tmp_path / "venv"
        run_cwd = tmp_path / "outside_checkout"
        run_cwd.mkdir(parents=True, exist_ok=True)

        # Inherit preinstalled scientific deps (numpy/scipy/sklearn/psutil), then force-install target wheel into venv site-packages.
        venv.EnvBuilder(system_site_packages=True, with_pip=False).create(venv_dir)
        vpy = venv_dir / ("Scripts/python.exe" if sys.platform.startswith("win") else "bin/python")
        venv_sp = subprocess.check_output(
            [str(vpy), "-c", "import site; print(site.getsitepackages()[0])"],
            cwd=str(run_cwd),
            text=True,
        ).strip()

        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONNOUSERSITE", None)

        inst = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                "--force-reinstall",
                "--ignore-installed",
                "--target",
                venv_sp,
                str(whl_path),
            ],
            cwd=str(run_cwd),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if inst.returncode != 0:
            raise RuntimeError(f"pip install failed for {whl_path.name}:\n{inst.stdout}\n{inst.stderr}")

        probe_code = """
import importlib.util, json, sys, numpy as np
from pathlib import Path
from unittest.mock import patch

venv_root = Path(sys.argv[1]).resolve()
repo_root = Path(sys.argv[2]).resolve()
expect_native = sys.argv[3] == "1"
block_torch = sys.argv[4] == "1"

if block_torch:
    class _BlockTorchLoader:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "torch" or fullname.startswith("torch."):
                raise ModuleNotFoundError("torch intentionally blocked in no-cuda/no-torch probe")
            return None
    sys.modules.pop("torch", None)
    sys.meta_path.insert(0, _BlockTorchLoader())

import amde
import amde.v6 as v6
from amde.v6 import (
    OptimizerState,
    SE_QDM_Engine,
    build_discovery_tasks,
    compile_program,
    detect_hardware_capabilities,
    execute_step,
    make_baseline_programs,
    native_backend_info,
    step_program,
)
from amde.v6.verifier import run_adversarial_checks

amde_file = Path(amde.__file__).resolve()
assert amde_file.is_relative_to(venv_root), f"amde imported from outside venv: {amde_file}"
assert not amde_file.is_relative_to(repo_root), f"amde leaked from repo checkout: {amde_file}"

info = native_backend_info()
assert bool(info["available"]) == expect_native, f"expected native={expect_native}, got {info}"

caps = detect_hardware_capabilities(force_refresh=True)
assert caps.native_c_available == expect_native

progs = make_baseline_programs()
rng = np.random.RandomState(42)
g = rng.randn(32)
x = rng.randn(32)
max_err = 0.0
for name, prog in progs.items():
    st = OptimizerState.zeros_like(x)
    xr, _, dr = step_program(prog, st, g, x, 0.02, backend="reference_ast")
    comp = compile_program(prog)
    if expect_native:
        xn, _, dn = execute_step(prog, st, g, x, 0.02, backend="native_c", compiled=comp)
    else:
        xn, _, dn = execute_step(prog, st, g, x, 0.02, backend="compiled_numpy", compiled=comp)
    err = float(max(np.max(np.abs(xr - xn)), np.max(np.abs(dr - dn))))
    max_err = max(max_err, err)
    assert err <= 1e-10, f"Differential error {err} on {name}"

adv_passed = True
if expect_native:
    import amde.v6.ir as ir_mod
    import amde.v6.backends as b_mod
    orig_step = ir_mod.step_program
    def _forced_native(program, state, g_in, x_in, lr, *, backend=None, compiled=None):
        if backend is None or backend == "reference_ast":
            return b_mod.step_native_c(compile_program(program), state, g_in, x_in, lr)
        return orig_step(program, state, g_in, x_in, lr, backend=backend, compiled=compiled)
    with patch("amde.v6.ir.step_program", side_effect=_forced_native), patch("amde.v6.verifier.step_program", side_effect=_forced_native):
        for bname in ("adam", "lion", "rmsprop"):
            chk = run_adversarial_checks(progs[bname], lr=0.02)
            assert chk["all_passed"], f"Adversarial check failed on native_c for {bname}: {chk}"

res = SE_QDM_Engine(execution_profile="auto").run(build_discovery_tasks()[:2], budget=6, seed=11)
assert res["evals_consumed"] == 6

print(json.dumps({
    "amde_file": str(amde_file),
    "inside_venv": True,
    "native_backend_info": info,
    "gpu_available": caps.gpu_available,
    "torch_installed": caps.torch_installed,
    "native_c_available": caps.native_c_available,
    "max_diff_err": max_err,
    "adversarial_native_passed": adv_passed if expect_native else None,
    "engine_budget6_fitness": round(float(res["best_fitness"]), 6),
    "engine_backend": res["execution_decision"]["backend"],
    "program_hash": res["best_program"].structural_hash(),
}))
"""
        run_res = subprocess.run(
            [
                str(vpy),
                "-c",
                probe_code,
                str(venv_dir),
                str(ROOT),
                "1" if expect_native else "0",
                "1" if block_torch else "0",
            ],
            cwd=str(run_cwd),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if run_res.returncode != 0:
            raise RuntimeError(f"Venv probe failed for {whl_path.name}:\n{run_res.stdout}\n{run_res.stderr}")
        return json.loads(run_res.stdout.strip().splitlines()[-1])


def _build_and_audit(
    case_name: str,
    *,
    env_overrides: dict[str, str],
    unset_vars: list[str],
    expect_native: bool,
    block_torch: bool = False,
) -> dict[str, Any]:
    _clean_build_dirs()
    env = os.environ.copy()
    for k in unset_vars:
        env.pop(k, None)
    env.update(env_overrides)

    build_res = subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if build_res.returncode != 0:
        raise RuntimeError(f"Build failed for {case_name}:\n{build_res.stdout}\n{build_res.stderr}")

    wheels = list((ROOT / "dist").glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected 1 wheel in dist/, found {wheels}")
    whl = wheels[0]

    twine_res = subprocess.run(
        [sys.executable, "-m", "twine", "check", "--strict", str(whl)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if twine_res.returncode != 0:
        raise RuntimeError(f"twine check --strict failed for {whl.name}:\n{twine_res.stdout}\n{twine_res.stderr}")

    wheel_info = _inspect_wheel(whl)
    if expect_native:
        assert wheel_info["root_is_purelib"] == "false", f"Expected Root-Is-Purelib: false, got {wheel_info}"
        assert wheel_info["compiled_binaries"], f"Expected compiled binary inside native wheel: {wheel_info}"
        assert any(t != "py3-none-any" for t in wheel_info["tags"]), f"Native wheel must not be py3-none-any: {wheel_info}"
    else:
        assert wheel_info["root_is_purelib"] == "true", f"Expected Root-Is-Purelib: true, got {wheel_info}"
        assert wheel_info["tags"] == ["py3-none-any"], f"Expected tag py3-none-any, got {wheel_info}"
        assert wheel_info["filename"].endswith("-py3-none-any.whl"), f"Bad pure wheel name: {wheel_info}"
        assert not wheel_info["compiled_binaries"], f"Pure wheel must contain 0 binaries: {wheel_info}"

    venv_probe = _run_probe_in_isolated_venv(whl, expect_native=expect_native, block_torch=block_torch)
    _clean_build_dirs()

    return {
        "case": case_name,
        "twine_strict_passed": True,
        "wheel": wheel_info,
        "isolated_venv_probe": venv_probe,
    }


def main() -> int:
    results: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "python": sys.version.split()[0],
        "cases": [],
    }
    try:
        # Case A: AMDE_DISABLE_NATIVE_BUILD=1
        results["cases"].append(
            _build_and_audit(
                "build_a_disable_native_env",
                env_overrides={"AMDE_DISABLE_NATIVE_BUILD": "1"},
                unset_vars=[],
                expect_native=False,
                block_torch=False,
            )
        )

        # Case B: No compiler on PATH & invalid CC, WITHOUT AMDE_DISABLE_NATIVE_BUILD, torch also blocked
        with tempfile.TemporaryDirectory(prefix="amde_nocc_") as nocc_tmp:
            nocc_bin = _create_no_compiler_bin_dir(Path(nocc_tmp))
            results["cases"].append(
                _build_and_audit(
                    "build_b_no_compiler_no_env_torch_blocked",
                    env_overrides={"PATH": str(nocc_bin), "CC": "/nonexistent_cc_binary"},
                    unset_vars=["AMDE_DISABLE_NATIVE_BUILD", "CXX"],
                    expect_native=False,
                    block_torch=True,
                )
            )

        # Case C: Default native C99 build
        results["cases"].append(
            _build_and_audit(
                "build_c_native_c99_wheel",
                env_overrides={},
                unset_vars=["AMDE_DISABLE_NATIVE_BUILD"],
                expect_native=True,
                block_torch=False,
            )
        )
    finally:
        _clean_build_dirs()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Dual-wheel forensic validation PASSED -> {OUT_JSON}")
    for c in results["cases"]:
        print(
            f"  [{c['case']}] file={c['wheel']['filename']} purelib={c['wheel']['root_is_purelib']} "
            f"tags={c['wheel']['tags']} binaries={c['wheel']['compiled_binaries']} "
            f"native_avail={c['isolated_venv_probe']['native_c_available']} "
            f"fitness={c['isolated_venv_probe']['engine_budget6_fitness']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
