"""Focused regression tests for the standalone C99 Windows DLL build."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("amde_setup_native_build", ROOT / "setup.py")
assert SPEC and SPEC.loader
setup_impl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup_impl)


def test_windows_dll_uses_initialized_setuptools_compiler_and_expected_output(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_impl.sys, "platform", "win32")
    compiler = Mock()
    object_dir = tmp_path / "objects"

    def compile_sources(sources, output_dir, macros):
        assert sources == [str(ROOT / "src/amde/v6/_native/algir_core.c")]
        assert output_dir == str(object_dir)
        assert macros == [("AMDE_BUILD_DLL", "1")]
        object_dir.mkdir(parents=True, exist_ok=True)
        (object_dir / "compiler-selected.obj").write_bytes(b"object")
        return [str(object_dir / "compiler-selected.obj")]

    def link_shared_object(objects, output, export_symbols):
        assert objects == [str(object_dir / "compiler-selected.obj")]
        assert output == str(tmp_path / "_algir_core.dll")
        assert export_symbols == [
            "amde_algir_step",
            "amde_algir_instr_bytes",
            "amde_algir_double_align",
            "amde_c99_sanitize_clip_f64",
        ]
        Path(output).write_bytes(b"dll")

    compiler.compile.side_effect = compile_sources
    compiler.link_shared_object.side_effect = link_shared_object

    assert setup_impl._build_portable_c_shared_lib(tmp_path, compiler=compiler, object_dir=object_dir)
    assert (tmp_path / "_algir_core.dll").read_bytes() == b"dll"
    compiler.compile.assert_called_once()
    compiler.link_shared_object.assert_called_once()


def test_windows_dll_requires_initialized_compiler(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_impl.sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="MSVC compiler must be initialized"):
        setup_impl._build_portable_c_shared_lib(tmp_path)


def test_windows_dll_compilation_failure_is_visible(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_impl.sys, "platform", "win32")
    compiler = Mock()
    compiler.compile.side_effect = RuntimeError("MSVC compile failed")
    with pytest.raises(RuntimeError, match="MSVC compile failed"):
        setup_impl._build_portable_c_shared_lib(tmp_path, compiler=compiler, object_dir=tmp_path / "objects")


def test_windows_dll_missing_output_is_never_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_impl.sys, "platform", "win32")
    compiler = Mock()
    object_dir = tmp_path / "objects"
    object_dir.mkdir()
    object_path = object_dir / "selected.obj"
    object_path.write_bytes(b"object")
    compiler.compile.return_value = [str(object_path)]
    compiler.link_shared_object.return_value = None

    with pytest.raises(RuntimeError, match="did not produce .*_algir_core.dll"):
        setup_impl._build_portable_c_shared_lib(tmp_path, compiler=compiler, object_dir=object_dir)


def test_windows_dll_empty_compiler_objects_fail_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_impl.sys, "platform", "win32")
    compiler = Mock()
    compiler.compile.return_value = []
    with pytest.raises(RuntimeError, match="produced no object file"):
        setup_impl._build_portable_c_shared_lib(tmp_path, compiler=compiler, object_dir=tmp_path / "objects")
