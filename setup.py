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

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _base_bdist_wheel
except ImportError:  # pragma: no cover - fallback for older wheel packages
    from wheel.bdist_wheel import bdist_wheel as _base_bdist_wheel


def _core_lib_name() -> str:
    if sys.platform.startswith("win"):
        return "_algir_core.dll"
    if sys.platform == "darwin":
        return "_algir_core.dylib"
    return "_algir_core.so"


def _build_portable_c_shared_lib(output_dir: Path, compiler=None, object_dir: Path | None = None) -> bool:
    src = Path(__file__).resolve().parent / "src" / "amde" / "v6" / "_native" / "algir_core.c"
    if not src.is_file():
        return False
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / _core_lib_name()
    if sys.platform.startswith("win"):
        # setuptools initializes the MSVC environment/compiler inside build_ext;
        # a child cl.exe launched here lacks that initialized environment in cibw.
        if compiler is None:
            raise RuntimeError("MSVC compiler must be initialized by build_ext before building _algir_core.dll")
        if object_dir is None:
            raise RuntimeError("An isolated intermediate directory is required to build _algir_core.dll")
        object_dir.mkdir(parents=True, exist_ok=True)
        objects = compiler.compile([str(src)], output_dir=str(object_dir), macros=[("AMDE_BUILD_DLL", "1")])
        if not objects:
            raise RuntimeError(f"MSVC produced no object file for {src}")
        compiler.link_shared_object(
            objects,
            str(out),
            export_symbols=[
                "amde_algir_step",
                "amde_algir_instr_bytes",
                "amde_algir_double_align",
                "amde_c99_sanitize_clip_f64",
            ],
        )
        if not out.is_file():
            raise RuntimeError(f"MSVC reported success but did not produce {out}")
        return True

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
        try:
            super().run()
        except Exception as exc:
            print(f"[AMDE build notice] CPython C-API extension skipped ({type(exc).__name__}: {exc}); using portable shared library or pure-Python/NumPy backends.")
        if os.environ.get("AMDE_DISABLE_NATIVE_BUILD", "").strip().lower() not in {"1", "true", "yes"}:
            target_dir = (
                Path(__file__).resolve().parent / "src" / "amde" / "v6" / "_native"
                if self.inplace
                else Path(self.build_lib) / "amde" / "v6" / "_native"
            )
            try:
                if self.compiler is None:
                    raise RuntimeError("setuptools build_ext completed without configuring a compiler")
                with tempfile.TemporaryDirectory(prefix="amde-c99-core-") as temp_dir:
                    _build_portable_c_shared_lib(
                        target_dir,
                        compiler=self.compiler,
                        object_dir=Path(temp_dir),
                    )
            except Exception as exc:
                print(
                    f"[AMDE build notice] Portable C99 shared library skipped "
                    f"({type(exc).__name__}: {exc}); pure-Python/NumPy fallback remains active."
                )

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except Exception as exc:
            print(f"[AMDE build notice] Skipping {ext.name} ({type(exc).__name__}: {exc}); fallback remains active.")


class AdaptiveBdistWheel(_base_bdist_wheel):
    """Set wheel tags and Root-Is-Purelib accurately from actually built artifacts."""

    def run(self) -> None:
        if not self.skip_build:
            self.run_command("build")
            self.skip_build = True

        build_cmd = self.get_finalized_command("build")
        build_lib = Path(build_cmd.build_lib)
        binaries = (
            [
                p
                for p in build_lib.rglob("*")
                if p.is_file() and p.suffix.lower() in {".so", ".pyd", ".dll", ".dylib"}
            ]
            if build_lib.is_dir()
            else []
        )
        self._amde_has_cpython_ext = any(p.name.startswith("_algir_native") for p in binaries)
        self._amde_has_any_binary = bool(binaries)

        if not self._amde_has_any_binary:
            purelib = Path(build_cmd.build_purelib)
            if build_lib.is_dir() and purelib.resolve() != build_lib.resolve():
                shutil.copytree(build_lib, purelib, dirs_exist_ok=True)
                build_cmd.build_lib = str(purelib)
            self.distribution.ext_modules = []
            self.root_is_pure = True
            self.plat_name_supplied = False
            self.plat_name = None
        else:
            self.root_is_pure = False

        super().run()

    def get_tag(self) -> tuple[str, str, str]:
        impl, abi, plat = super().get_tag()
        if getattr(self, "_amde_has_any_binary", False) and not getattr(
            self, "_amde_has_cpython_ext", False
        ):
            # Standalone ctypes shared library (_algir_core.so/.dll/.dylib) has no Python C-API ABI lock.
            return ("py3", "none", plat)
        return (impl, abi, plat)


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
        cmdclass={
            "build_ext": OptionalBuildExt,
            "bdist_wheel": AdaptiveBdistWheel,
        },
    )
