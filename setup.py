#!/usr/bin/env python3
"""AMDE setup script with optional portable C99 kernel compilation.

Builds:
1. Optional `amde.v6._algir_native` CPython buffer extension when `Python.h` exists.
2. Optional `amde/v6/_native/_algir_core{.so,.dll,.dylib}` ABI-independent C99 shared
   library needing zero Python development headers (`Python.h`).

Uses strictly portable flags (no `-march=native`). Falls back cleanly if no C compiler
is available or `AMDE_DISABLE_NATIVE_BUILD=1` is set.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _core_lib_name() -> str:
    if sys.platform.startswith("win"):
        return "_algir_core.dll"
    if sys.platform == "darwin":
        return "_algir_core.dylib"
    return "_algir_core.so"


def _build_portable_c_shared_lib(output_dir: Path) -> bool:
    src = Path(__file__).resolve().parent / "src" / "amde" / "v6" / "_native" / "algir_core.c"
    if not src.is_file():
        return False
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / _core_lib_name()
    if sys.platform.startswith("win"):
        cl_exe = shutil.which("cl")
        if not cl_exe:
            return False
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                tmp_obj = tmp_path / "algir_core.obj"
                tmp_dll = tmp_path / _core_lib_name()
                res = subprocess.run(
                    [cl_exe, "/nologo", "/O2", "/LD", str(src), f"/Fo:{tmp_obj}", f"/Fe:{tmp_dll}"],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
                if res.returncode == 0 and tmp_dll.is_file():
                    shutil.copy2(tmp_dll, out)
                    return out.is_file()
        except Exception:
            return False
        return False

    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if cc:
        cmd = [cc, "-O3", "-std=c99", "-shared", "-fPIC", str(src), "-lm", "-o", str(out)]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
            if res.returncode == 0 and out.is_file():
                return True
        except Exception:
            pass
    return False


class OptionalBuildExt(build_ext):
    """Build native extensions cleanly while allowing pure-Python fallback if absent."""

    def run(self) -> None:
        if os.environ.get("AMDE_DISABLE_NATIVE_BUILD", "").strip().lower() not in {"1", "true", "yes"}:
            target_dir = (
                Path(__file__).resolve().parent / "src" / "amde" / "v6" / "_native"
                if self.inplace
                else Path(self.build_lib) / "amde" / "v6" / "_native"
            )
            _build_portable_c_shared_lib(target_dir)
        try:
            super().run()
        except Exception as exc:
            print(f"[AMDE build notice] CPython C-API extension skipped ({type(exc).__name__}: {exc}); using portable shared library or pure-Python/NumPy backends.")

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except Exception as exc:
            print(f"[AMDE build notice] Skipping {ext.name} ({type(exc).__name__}: {exc}); fallback remains active.")


def _native_extensions() -> list[Extension]:
    if os.environ.get("AMDE_DISABLE_NATIVE_BUILD", "").strip().lower() in {"1", "true", "yes"}:
        return []
    is_msvc = sys.platform.startswith("win")
    compile_args = ["/O2"] if is_msvc else ["-O3", "-std=c99"]
    return [
        Extension(
            "amde.v6._algir_native",
            sources=["src/amde/v6/_native/algir_kernel.c"],
            extra_compile_args=compile_args,
            optional=True,
        )
    ]


if __name__ == "__main__":
    setup(
        ext_modules=_native_extensions(),
        cmdclass={"build_ext": OptionalBuildExt},
    )
