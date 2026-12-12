"""Comprehensive regression tests for C99 _algir_native & _algir_core memory/buffer safety."""

from __future__ import annotations

import array
import ctypes
import importlib
import importlib.machinery
import importlib.util
import math
import os
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_INSTR_STRUCT = struct.Struct("=BBBBiiiiId")

_C_TRACKER_SRC = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    PyObject_HEAD
    double *data;
    Py_ssize_t n_elems;
    Py_ssize_t stride;
    int readonly;
    Py_ssize_t acquire_count;
    Py_ssize_t release_count;
    Py_ssize_t active_exports;
} CTrackedDoubleBuffer;

static void CTracked_dealloc(CTrackedDoubleBuffer *self) {
    free(self->data);
    self->data = NULL;
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *CTracked_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    Py_ssize_t n_elems = 4;
    int readonly = 0;
    static char *kwlist[] = {"n_elems", "readonly", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|np", kwlist, &n_elems, &readonly)) {
        return NULL;
    }
    if (n_elems <= 0) {
        PyErr_SetString(PyExc_ValueError, "n_elems must be positive");
        return NULL;
    }
    if ((uint64_t)n_elems > (uint64_t)(SIZE_MAX / sizeof(double))) {
        PyErr_SetString(PyExc_OverflowError, "n_elems overflows allocation size");
        return NULL;
    }
    CTrackedDoubleBuffer *self = (CTrackedDoubleBuffer *)type->tp_alloc(type, 0);
    if (!self) {
        return NULL;
    }
    self->data = (double *)calloc((size_t)n_elems, sizeof(double));
    if (!self->data) {
        Py_DECREF(self);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n_elems; ++i) {
        self->data[i] = (double)(i + 1) * 0.5;
    }
    self->n_elems = n_elems;
    self->stride = (Py_ssize_t)sizeof(double);
    self->readonly = readonly ? 1 : 0;
    self->acquire_count = 0;
    self->release_count = 0;
    self->active_exports = 0;
    return (PyObject *)self;
}

static int CTracked_getbuffer(PyObject *obj, Py_buffer *view, int flags) {
    CTrackedDoubleBuffer *self = (CTrackedDoubleBuffer *)obj;
    if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE && self->readonly) {
        PyErr_SetString(PyExc_BufferError, "CTrackedDoubleBuffer is read-only");
        return -1;
    }
    view->buf = self->data;
    view->obj = obj;
    Py_INCREF(obj);
    view->len = self->n_elems * (Py_ssize_t)sizeof(double);
    view->readonly = self->readonly;
    view->itemsize = (Py_ssize_t)sizeof(double);
    view->format = (flags & PyBUF_FORMAT) ? "d" : NULL;
    view->ndim = 1;
    view->shape = (flags & PyBUF_ND) ? &self->n_elems : NULL;
    view->strides = (flags & PyBUF_STRIDES) ? &self->stride : NULL;
    view->suboffsets = NULL;
    view->internal = NULL;
    self->acquire_count += 1;
    self->active_exports += 1;
    return 0;
}

static void CTracked_releasebuffer(PyObject *obj, Py_buffer *view) {
    (void)view;
    CTrackedDoubleBuffer *self = (CTrackedDoubleBuffer *)obj;
    self->release_count += 1;
    self->active_exports -= 1;
}

static PyBufferProcs CTracked_as_buffer = {
    CTracked_getbuffer,
    CTracked_releasebuffer
};

static PyObject *CTracked_stats(PyObject *obj, PyObject *Py_UNUSED(ignored)) {
    CTrackedDoubleBuffer *self = (CTrackedDoubleBuffer *)obj;
    return Py_BuildValue(
        "(nnn)",
        self->acquire_count,
        self->release_count,
        self->active_exports
    );
}

static PyMethodDef CTracked_methods[] = {
    {"stats", CTracked_stats, METH_NOARGS, "Return (acquire_count, release_count, active_exports)."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject CTrackedType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_amde_test_buf_tracker.CTrackedDoubleBuffer",
    .tp_basicsize = sizeof(CTrackedDoubleBuffer),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)CTracked_dealloc,
    .tp_as_buffer = &CTracked_as_buffer,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = CTracked_methods,
    .tp_new = CTracked_new,
};

typedef struct {
    PyObject_HEAD
    Py_ssize_t zero_len;
    Py_ssize_t one_stride;
    Py_ssize_t acquire_count;
    Py_ssize_t release_count;
    Py_ssize_t active_exports;
} CNullEmptyByteBuffer;

static void CNullEmpty_dealloc(CNullEmptyByteBuffer *self) {
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *CNullEmpty_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    (void)args;
    (void)kwds;
    CNullEmptyByteBuffer *self = (CNullEmptyByteBuffer *)type->tp_alloc(type, 0);
    if (!self) {
        return NULL;
    }
    self->zero_len = 0;
    self->one_stride = 1;
    self->acquire_count = 0;
    self->release_count = 0;
    self->active_exports = 0;
    return (PyObject *)self;
}

static int CNullEmpty_getbuffer(PyObject *obj, Py_buffer *view, int flags) {
    CNullEmptyByteBuffer *self = (CNullEmptyByteBuffer *)obj;
    if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE) {
        PyErr_SetString(PyExc_BufferError, "CNullEmptyByteBuffer is read-only");
        return -1;
    }
    view->buf = NULL;
    view->obj = obj;
    Py_INCREF(obj);
    view->len = 0;
    view->readonly = 1;
    view->itemsize = 1;
    view->format = (flags & PyBUF_FORMAT) ? "B" : NULL;
    view->ndim = 1;
    view->shape = (flags & PyBUF_ND) ? &self->zero_len : NULL;
    view->strides = (flags & PyBUF_STRIDES) ? &self->one_stride : NULL;
    view->suboffsets = NULL;
    view->internal = NULL;
    self->acquire_count += 1;
    self->active_exports += 1;
    return 0;
}

static void CNullEmpty_releasebuffer(PyObject *obj, Py_buffer *view) {
    (void)view;
    CNullEmptyByteBuffer *self = (CNullEmptyByteBuffer *)obj;
    self->release_count += 1;
    self->active_exports -= 1;
}

static PyBufferProcs CNullEmpty_as_buffer = {
    CNullEmpty_getbuffer,
    CNullEmpty_releasebuffer
};

static PyObject *CNullEmpty_stats(PyObject *obj, PyObject *Py_UNUSED(ignored)) {
    CNullEmptyByteBuffer *self = (CNullEmptyByteBuffer *)obj;
    return Py_BuildValue(
        "(nnn)",
        self->acquire_count,
        self->release_count,
        self->active_exports
    );
}

static PyMethodDef CNullEmpty_methods[] = {
    {"stats", CNullEmpty_stats, METH_NOARGS, "Return (acquire_count, release_count, active_exports)."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject CNullEmptyType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_amde_test_buf_tracker.CNullEmptyByteBuffer",
    .tp_basicsize = sizeof(CNullEmptyByteBuffer),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)CNullEmpty_dealloc,
    .tp_as_buffer = &CNullEmpty_as_buffer,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = CNullEmpty_methods,
    .tp_new = CNullEmpty_new,
};

static struct PyModuleDef tracker_module = {
    PyModuleDef_HEAD_INIT,
    "_amde_test_buf_tracker",
    "Test-only cross-version PyBufferProcs lifecycle tracker.",
    -1,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__amde_test_buf_tracker(void) {
    if (PyType_Ready(&CTrackedType) < 0) {
        return NULL;
    }
    if (PyType_Ready(&CNullEmptyType) < 0) {
        return NULL;
    }
    PyObject *m = PyModule_Create(&tracker_module);
    if (!m) {
        return NULL;
    }
    Py_INCREF(&CTrackedType);
    if (PyModule_AddObject(m, "CTrackedDoubleBuffer", (PyObject *)&CTrackedType) < 0) {
        Py_DECREF(&CTrackedType);
        Py_DECREF(m);
        return NULL;
    }
    Py_INCREF(&CNullEmptyType);
    if (PyModule_AddObject(m, "CNullEmptyByteBuffer", (PyObject *)&CNullEmptyType) < 0) {
        Py_DECREF(&CNullEmptyType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
"""


def _require_c99_native() -> bool:
    return os.environ.get("AMDE_REQUIRE_C99_NATIVE", "").strip().lower() in ("1", "true", "yes")


def _load_algir_native() -> Any:
    require_native = _require_c99_native()
    src_v6_dir = Path(__file__).resolve().parents[2] / "src" / "amde" / "v6"
    has_matching_binary = any(
        (src_v6_dir / f"_algir_native{suffix}").is_file()
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
    )
    last_exc: Exception | None = None
    for mod_name in ("amde.v6._algir_native", "_algir_native"):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name in ("amde.v6._algir_native", "amde.v6", "amde", "_algir_native"):
                last_exc = exc
                continue
            raise
    if require_native or has_matching_binary:
        raise ImportError(
            f"C99 native extension _algir_native failed to load "
            f"(require_native={require_native}, has_matching_binary={has_matching_binary}): {last_exc}"
        ) from last_exc
    return None


def _pack_instr(
    op: int,
    *,
    out_vec: int = 0,
    a_vec: int = 0,
    b_vec: int = 0,
    out_reg: int = 10,
    a_reg: int = 0,
    b_reg: int = 0,
    c_reg: int = 0,
    flags: int = 0,
    imm: float = 0.0,
) -> bytes:
    return _INSTR_STRUCT.pack(op, out_vec, a_vec, b_vec, out_reg, a_reg, b_reg, c_reg, flags, imm)


def _pack_sgd_program() -> tuple[bytes, int, int, int, int, int, int, int, int, int, int]:
    return (b"", 0, 0, 0, 2, 3, 0, 1, 1, 1, 10)


class TrackedBuffer:
    """PEP 688 / Python 3.12+ exporter counting acquire & release calls for leak checks."""

    def __init__(self, data: array.array[Any], fmt: str = "d") -> None:
        self._data = data
        self._fmt = fmt
        self.acquire_count = 0
        self.release_count = 0

    def __buffer__(self, flags: int) -> memoryview:
        self.acquire_count += 1
        mv = memoryview(self._data)
        if mv.format == self._fmt:
            return mv
        return mv.cast("B").cast(self._fmt)

    def __release_buffer__(self, view: memoryview) -> None:
        self.release_count += 1
        view.release()


def _compile_temp_c_tracker(tmpdir: Path, *, required: bool = False) -> Any | None:
    inc_dir = sysconfig.get_path("include")
    if not inc_dir or not (Path(inc_dir) / "Python.h").is_file():
        if required:
            raise RuntimeError(
                f"Python.h unavailable at include path {inc_dir!r} while AMDE_REQUIRE_C99_NATIVE=1"
            )
        return None

    c_path = tmpdir / "_amde_test_buf_tracker.c"
    c_path.write_text(_C_TRACKER_SRC, encoding="utf-8")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if sys.platform.startswith("win") else ".so")
    build_lib = tmpdir / "build_lib"
    build_temp = tmpdir / "build_temp"
    build_lib.mkdir(parents=True, exist_ok=True)
    build_temp.mkdir(parents=True, exist_ok=True)
    expected_path = build_lib / f"_amde_test_buf_tracker{ext_suffix}"

    diag_log: list[str] = []
    built_ok = False

    if importlib.util.find_spec("setuptools") is not None:
        setup_script = tmpdir / "setup_tracker.py"
        setup_script.write_text(
            "import sys\n"
            "from setuptools import Extension, setup\n"
            "compile_args = ['/O2', '/W3'] if sys.platform.startswith('win') else "
            "['-O2', '-std=c99', '-Wall', '-Wextra', '-Werror']\n"
            "setup(\n"
            "    name='_amde_test_buf_tracker',\n"
            "    ext_modules=[Extension('_amde_test_buf_tracker', sources=['_amde_test_buf_tracker.c'], "
            "extra_compile_args=compile_args)],\n"
            ")\n",
            encoding="utf-8",
        )
        cmd = [
            sys.executable,
            "setup_tracker.py",
            "build_ext",
            "--build-lib",
            str(build_lib),
            "--build-temp",
            str(build_temp),
        ]
        res = subprocess.run(cmd, cwd=str(tmpdir), capture_output=True, text=True, check=False)
        if res.returncode == 0 and expected_path.is_file():
            built_ok = True
        else:
            diag_log.append(f"setuptools default rc={res.returncode}: {(res.stderr or res.stdout)[-400:]}")
            if not sys.platform.startswith("win"):
                cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
                if cc:
                    env = dict(os.environ)
                    env["LDSHARED"] = (
                        f"{cc} -bundle -undefined dynamic_lookup"
                        if sys.platform == "darwin"
                        else f"{cc} -shared"
                    )
                    res2 = subprocess.run(cmd, cwd=str(tmpdir), env=env, capture_output=True, text=True, check=False)
                    if res2.returncode == 0 and expected_path.is_file():
                        built_ok = True
                    else:
                        diag_log.append(
                            f"setuptools LDSHARED retry rc={res2.returncode}: {(res2.stderr or res2.stdout)[-400:]}"
                        )
    else:
        diag_log.append("setuptools unavailable")

    if not built_ok:
        if sys.platform.startswith("win"):
            cl_exe = shutil.which("cl")
            if cl_exe:
                lib_dir = str(Path(sys.base_prefix) / "libs")
                res = subprocess.run(
                    [
                        cl_exe,
                        "/nologo",
                        "/O2",
                        "/W3",
                        "/LD",
                        f"/I{inc_dir}",
                        str(c_path),
                        f"/Fe:{expected_path}",
                        "/link",
                        f"/LIBPATH:{lib_dir}",
                    ],
                    cwd=str(tmpdir),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode == 0 and expected_path.is_file():
                    built_ok = True
                else:
                    diag_log.append(f"msvc rc={res.returncode}: {(res.stderr or res.stdout)[-400:]}")
            else:
                diag_log.append("msvc cl.exe unavailable")
        else:
            cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
            if cc:
                link_flags = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
                res = subprocess.run(
                    [cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", *link_flags, f"-I{inc_dir}", str(c_path), "-o", str(expected_path)],
                    cwd=str(tmpdir),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode == 0 and expected_path.is_file():
                    built_ok = True
                else:
                    diag_log.append(f"manual {cc} rc={res.returncode}: {(res.stderr or res.stdout)[-400:]}")
            else:
                diag_log.append("no C compiler found on PATH")

    if not built_ok or not expected_path.is_file():
        if required:
            raise RuntimeError(
                f"Required test C buffer tracker build failed (expected {expected_path}): {' | '.join(diag_log)}"
            )
        return None

    try:
        spec = importlib.util.spec_from_file_location("_amde_test_buf_tracker", expected_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create module spec for {expected_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        loaded_file = Path(getattr(mod, "__file__", "")).resolve()
        if loaded_file != expected_path.resolve():
            raise ImportError(f"Loaded tracker provenance mismatch: {loaded_file} != {expected_path.resolve()}")
        tracked_cls = getattr(mod, "CTrackedDoubleBuffer", None)
        null_cls = getattr(mod, "CNullEmptyByteBuffer", None)
        if tracked_cls is None or not hasattr(tracked_cls, "stats") or null_cls is None or not hasattr(null_cls, "stats"):
            raise ImportError("Tracker extension missing required CTrackedDoubleBuffer/CNullEmptyByteBuffer symbols")
        return mod
    except Exception as exc:
        if required:
            raise RuntimeError(f"Required test C buffer tracker failed to import cleanly: {exc}") from exc
        return None


class TestV7C99BufferSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_algir_native()
        if self.mod is None:
            self.skipTest("_algir_native C99 extension not compiled/available on this Python")

    def _valid_std_args(self, dim: int = 4) -> list[Any]:
        code_b, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr = _pack_sgd_program()
        g = array.array("d", [float(i + 1) * 0.25 for i in range(dim)])
        x = array.array("d", [float(i + 1) * 1.0 for i in range(dim)])
        m = array.array("d", [0.0] * dim)
        v = array.array("d", [0.0] * dim)
        pg = array.array("d", [0.0] * dim)
        px = array.array("d", [0.0] * dim)
        ox = array.array("d", [0.0] * dim)
        om = array.array("d", [0.0] * dim)
        ov = array.array("d", [0.0] * dim)
        od = array.array("d", [0.0] * dim)
        return [
            code_b, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr,
            g, x, m, v, pg, px, 1.0, 0.1, ox, om, ov, od,
        ]

    def _build_provenance_subprocess_env(self) -> tuple[dict[str, str], str]:
        native_path = Path(self.mod.__file__).resolve()
        pkg_root = native_path.parents[2] if self.mod.__name__ == "amde.v6._algir_native" else native_path.parent
        repo_src = (Path(__file__).resolve().parents[2] / "src").resolve()
        repo_root = Path(__file__).resolve().parents[2].resolve()

        env = dict(os.environ)
        env["AMDE_EXPECTED_NATIVE_FILE"] = str(native_path)
        existing_pp = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        filtered_pp: list[str] = []
        for entry in existing_pp:
            try:
                resolved = Path(entry).resolve()
            except OSError:
                continue
            if resolved == repo_root or (resolved == repo_src and pkg_root != repo_src):
                continue
            if str(resolved) not in filtered_pp:
                filtered_pp.append(str(resolved))

        stdlib_sites = {
            Path(p).resolve()
            for p in (sysconfig.get_path("purelib"), sysconfig.get_path("platlib"))
            if p
        }
        if pkg_root not in stdlib_sites:
            if str(pkg_root) not in filtered_pp:
                filtered_pp.insert(0, str(pkg_root))

        if filtered_pp:
            env["PYTHONPATH"] = os.pathsep.join(filtered_pp)
        else:
            env.pop("PYTHONPATH", None)
        return env, str(native_path)

    def test_kernel_info_declares_linear_f64_and_alignment_contract(self) -> None:
        info = self.mod.kernel_info()
        self.assertEqual(info["abi"], "c99-portable-buffer-v1")
        self.assertEqual(info["buffer_contract"], "1d-c-contiguous-native-f64")
        self.assertEqual(info["instr_bytes"], _INSTR_STRUCT.size)
        self.assertEqual(info["double_alignment"], ctypes.alignment(ctypes.c_double))

    def test_valid_native_float64_executes_accurately(self) -> None:
        args = self._valid_std_args(dim=4)
        status = self.mod.step_compiled(*args)
        self.assertEqual(status, 0)
        g, x = args[11], args[12]
        ox, od = args[19], args[22]
        for i in range(4):
            self.assertAlmostEqual(od[i], g[i], places=12)
            self.assertAlmostEqual(ox[i], x[i] - 0.1 * g[i], places=12)

        if np is not None:
            np_args = self._valid_std_args(dim=4)
            for idx in (11, 12, 13, 14, 15, 16, 19, 20, 21, 22):
                np_args[idx] = np.array(np_args[idx], dtype=np.float64)
            self.assertEqual(self.mod.step_compiled(*np_args), 0)
            np.testing.assert_allclose(np_args[19], np.asarray(ox), atol=1e-12)

    def test_rejects_float32_int_and_non_native_endian_buffers(self) -> None:
        args_f32 = self._valid_std_args(dim=4)
        args_f32[11] = array.array("f", [1.0] * 8)
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_f32)

        args_i64 = self._valid_std_args(dim=4)
        args_i64[11] = array.array("q", [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_i64)

        args_u8 = self._valid_std_args(dim=4)
        args_u8[11] = bytes(32)
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_u8)

        be_double_arr = (ctypes.c_double.__ctype_be__ * 4)(1.0, 2.0, 3.0, 4.0)
        args_be = self._valid_std_args(dim=4)
        args_be[11] = be_double_arr
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_be)

        if np is not None:
            args_np_be = self._valid_std_args(dim=4)
            args_np_be[11] = np.array([1.0, 2.0, 3.0, 4.0], dtype=">f8")
            with self.assertRaises(ValueError):
                self.mod.step_compiled(*args_np_be)

    def test_rejects_non_contiguous_negative_strides_and_wrong_ndim(self) -> None:
        args_step2 = self._valid_std_args(dim=4)
        backing = array.array("d", [float(i) for i in range(8)])
        args_step2[11] = memoryview(backing)[::2]
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_step2)

        for dim in (4, 1):
            args_rev = self._valid_std_args(dim=dim)
            args_rev[11] = memoryview(array.array("d", [1.0] * dim))[::-1]
            with self.assertRaises(ValueError):
                self.mod.step_compiled(*args_rev)

        if np is not None:
            args_bcast = self._valid_std_args(dim=4)
            args_bcast[11] = np.broadcast_to(np.array([1.0], dtype=np.float64), (4,))
            with self.assertRaises(ValueError):
                self.mod.step_compiled(*args_bcast)

            for bad_arr in (
                np.array(1.0, dtype=np.float64),
                np.ones((2, 2), dtype=np.float64),
                np.asfortranarray(np.ones((2, 2), dtype=np.float64)),
                np.ones((1, 4), dtype=np.float64),
                np.ones((1, 2, 2), dtype=np.float64),
            ):
                args_nd = self._valid_std_args(dim=4)
                args_nd[11] = bad_arr
                with self.assertRaises(ValueError):
                    self.mod.step_compiled(*args_nd)

    def test_rejects_misaligned_float64_input_and_output_buffers(self) -> None:
        raw_in = bytearray(4 * 8 + 16)
        mv_in_bytes = memoryview(raw_in)
        offset = next(off for off in range(1, 8) if ((ctypes.addressof(ctypes.c_char.from_buffer(raw_in, off)) % 8) != 0))
        mis_in_mv = mv_in_bytes[offset : offset + 32].cast("d")
        args_mis_in = self._valid_std_args(dim=4)
        args_mis_in[11] = mis_in_mv
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_mis_in)

        raw_out = bytearray(4 * 8 + 16)
        mis_out_mv = memoryview(raw_out)[offset : offset + 32].cast("d")
        args_mis_out = self._valid_std_args(dim=4)
        args_mis_out[19] = mis_out_mv
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_mis_out)

        if np is not None:
            args_np_mis = self._valid_std_args(dim=4)
            np_mis = np.frombuffer(mis_in_mv, dtype=np.float64)
            self.assertNotEqual(int(np_mis.ctypes.data) % 8, 0)
            args_np_mis[12] = np_mis
            with self.assertRaises(ValueError):
                self.mod.step_compiled(*args_np_mis)

    def test_rejects_empty_mismatched_readonly_overflow_and_partial_overlaps(self) -> None:
        args_empty = self._valid_std_args(dim=1)
        args_empty[11] = array.array("d")
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_empty)

        args_mm = self._valid_std_args(dim=4)
        args_mm[12] = array.array("d", [1.0] * 3)
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_mm)

        args_neg = self._valid_std_args(dim=4)
        args_neg[1] = -1
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_neg)

        args_ovf = self._valid_std_args(dim=4)
        args_ovf[1] = sys.maxsize
        args_ovf[2] = 1
        with self.assertRaises(OverflowError):
            self.mod.step_compiled(*args_ovf)

        args_code_ovf = self._valid_std_args(dim=4)
        args_code_ovf[1] = sys.maxsize // 16
        with self.assertRaises(OverflowError):
            self.mod.step_compiled(*args_code_ovf)

        args_code = self._valid_std_args(dim=4)
        args_code[1] = 1
        args_code[0] = array.array("d", [0.0] * 4)
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_code)

        args_ro = self._valid_std_args(dim=4)
        args_ro[19] = memoryview(array.array("d", [0.0] * 4)).toreadonly()
        with self.assertRaises((BufferError, TypeError, ValueError)):
            self.mod.step_compiled(*args_ro)

        # Exact output/output & output/input aliasing
        args_alias_out = self._valid_std_args(dim=4)
        args_alias_out[20] = args_alias_out[19]
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_alias_out)

        args_alias_in = self._valid_std_args(dim=4)
        args_alias_in[19] = args_alias_in[12]
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_alias_in)

        # Partial overlaps via sliced memoryviews on shared backing arrays
        shared_oo = array.array("d", [0.0] * 8)
        mv_oo = memoryview(shared_oo)
        args_part_oo = self._valid_std_args(dim=4)
        args_part_oo[19] = mv_oo[0:4]
        args_part_oo[20] = mv_oo[2:6]
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_part_oo)

        shared_io = array.array("d", [1.0] * 8)
        mv_io = memoryview(shared_io)
        args_part_io = self._valid_std_args(dim=4)
        args_part_io[12] = mv_io[0:4]
        args_part_io[19] = mv_io[2:6]
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_part_io)

        # Output buffer overlapping code_obj
        shared_oc = array.array("d", [0.0] * 4)
        mv_oc = memoryview(shared_oc)
        args_part_oc = self._valid_std_args(dim=4)
        args_part_oc[0] = mv_oc.cast("B")[:32]
        args_part_oc[1] = 1
        args_part_oc[19] = mv_oc
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_part_oc)

    def test_register_defined_state_and_scratch_isolation_enforced(self) -> None:
        # 1. Unwritten stack scratch register cannot be copied to out_m (NEW-01 stack reproducer)
        args_stack = self._valid_std_args(dim=4)
        args_stack[4] = 10  # m_reg = scratch 10 (never written)
        args_stack[10] = 11  # n_regs = 11
        sentinel = array.array("d", [12345.0] * 4)
        args_stack[20] = sentinel
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_stack)
        self.assertEqual(list(sentinel), [12345.0] * 4)

        # 2. Unwritten heap scratch (> 4096 doubles) cannot disclose freed heap bytes (NEW-01 heap reproducer)
        junk = bytearray(b"\x41" * (513 * 8 * 8))
        del junk
        args_heap = self._valid_std_args(dim=513)
        args_heap[4] = 10  # unwritten scratch 10
        args_heap[10] = 18  # n_scratch=8, 8*513 = 4104 > 4096 stack threshold
        sentinel_h = array.array("d", [99.0] * 513)
        args_heap[20] = sentinel_h
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_heap)
        self.assertEqual(sentinel_h[0], 99.0)

        # 3. Reading unwritten vector or scalar scratch inside instructions must fail
        args_uvec = self._valid_std_args(dim=4)
        args_uvec[0] = _pack_instr(2, out_vec=1, a_vec=1, out_reg=10, a_reg=11)  # OP_NEG reading unwritten reg 11
        args_uvec[1] = 1
        args_uvec[4] = 10
        args_uvec[10] = 12
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_uvec)

        args_uscalar = self._valid_std_args(dim=4)
        args_uscalar[0] = _pack_instr(2, out_vec=0, a_vec=0, out_reg=10, a_reg=11)  # scalar OP_NEG unwritten reg 11
        args_uscalar[1] = 1
        args_uscalar[4] = 10
        args_uscalar[7] = 0
        args_uscalar[10] = 12
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_uscalar)

        # Unwritten scalar scratch output directly
        args_uout_s = self._valid_std_args(dim=4)
        args_uout_s[4] = 10
        args_uout_s[7] = 0
        args_uout_s[10] = 11
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_uout_s)

        # 4. OP_CONST with out_is_vec=1 must fail
        args_const_vec = self._valid_std_args(dim=4)
        args_const_vec[0] = _pack_instr(1, out_vec=1, out_reg=10, imm=3.14)
        args_const_vec[1] = 1
        args_const_vec[4] = 10
        args_const_vec[10] = 11
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_const_vec)

        # 5. Scalar/vector type mismatch: OP_CONST defines scalar reg 10 -> m_is_vec=1 must fail
        args_type_mix = self._valid_std_args(dim=4)
        args_type_mix[0] = _pack_instr(1, out_vec=0, out_reg=10, imm=2.5)
        args_type_mix[1] = 1
        args_type_mix[4] = 10
        args_type_mix[7] = 1  # m_is_vec=1 mismatches REG_SCALAR!
        args_type_mix[10] = 11
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_type_mix)

        # 6. Fixed register overwrite protection (both vector reg 0 and scalar reg 7 REG_LR)
        for bad_out_reg, out_v in ((0, 1), (6, 1), (7, 0)):
            args_fixed = self._valid_std_args(dim=4)
            args_fixed[0] = _pack_instr(1 if out_v == 0 else 2, out_vec=out_v, a_vec=out_v, out_reg=bad_out_reg, a_reg=0, imm=999.0)
            args_fixed[1] = 1
            with self.assertRaises(ValueError):
                self.mod.step_compiled(*args_fixed)

        # 7. Invalid register indices, invalid n_regs, invalid opcode
        for bad_kw in (
            {"code": _pack_instr(2, out_vec=1, a_vec=1, out_reg=10, a_reg=6), "nm": 1, "nr": 11},
            {"code": _pack_instr(2, out_vec=1, a_vec=1, out_reg=10, a_reg=10), "nm": 1, "nr": 10},
            {"code": _pack_instr(2, out_vec=1, a_vec=1, out_reg=10, a_reg=50), "nm": 1, "nr": 11},
            {"code": _pack_instr(255, out_vec=1, a_vec=1, out_reg=10, a_reg=0), "nm": 1, "nr": 11},
            {"mr": 6, "mv": 1, "nr": 10},
            {"mr": 10, "mv": 1, "nr": 10},
            {"vr": -1, "vv": 1, "nr": 10},
            {"dr": 96, "dv": 1, "nr": 10},
            {"mv": 2, "nr": 10},
            {"nr": 9},
            {"nr": 97},
        ):
            args_bad = self._valid_std_args(dim=4)
            if "code" in bad_kw:
                args_bad[0] = bad_kw["code"]
            if "nm" in bad_kw:
                args_bad[1] = bad_kw["nm"]
            if "mr" in bad_kw:
                args_bad[4] = bad_kw["mr"]
            if "vr" in bad_kw:
                args_bad[5] = bad_kw["vr"]
            if "dr" in bad_kw:
                args_bad[6] = bad_kw["dr"]
            if "mv" in bad_kw:
                args_bad[7] = bad_kw["mv"]
            if "nr" in bad_kw:
                args_bad[10] = bad_kw["nr"]
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_kw}"):
                self.mod.step_compiled(*args_bad)

    def test_valid_stack_and_heap_scratch_boundaries_and_finiteness(self) -> None:
        # Exact stack boundary: n_scratch=1, dim=4096 => 4096 doubles; heap boundary: dim=4097 => 4097 doubles (calloc)
        code = _pack_instr(2, out_vec=1, a_vec=1, out_reg=10, a_reg=0)  # reg10 = -g
        for dim in (4096, 4097):
            args = self._valid_std_args(dim=dim)
            args[0] = code
            args[1] = 1
            args[4] = 10  # m_reg = scratch 10
            args[10] = 11
            rc = self.mod.step_compiled(*args)
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(args[20][0], -args[11][0], places=12)

        # Non-finite input m and lr_val must return status == -2 (never 0)
        args_nan_m = self._valid_std_args(dim=4)
        args_nan_m[13][0] = float("nan")
        self.assertEqual(self.mod.step_compiled(*args_nan_m), -2)

        args_nan_lr = self._valid_std_args(dim=4)
        args_nan_lr[18] = float("nan")
        self.assertEqual(self.mod.step_compiled(*args_nan_lr), -2)

    def test_subprocess_crash_containment_for_c99_reproducers(self) -> None:
        script = r"""
import array, ctypes, os, struct, sys
from pathlib import Path
import amde.v6._algir_native as nat
actual = str(Path(nat.__file__).resolve())
expected = os.environ["AMDE_EXPECTED_NATIVE_FILE"]
if actual != expected:
    raise SystemExit(f"PROVENANCE_MISMATCH: {actual!r} != {expected!r}")
print(f"PROVENANCE_OK:{actual}")
ALIGN = ctypes.alignment(ctypes.c_double)
INSTR = struct.Struct("=BBBBiiiiId")
def pack(op, ov, av, bv, or_, ar=0, br=0, cr=0, fl=0, imm=0.0):
    return INSTR.pack(op, ov, av, bv, or_, ar, br, cr, fl, imm)
def mk(dim=4, code=b"", nm=0, nv=0, nd=0, mr=2, vr=3, dr=0, mv=1, vv=1, dv=1, nr=10):
    return [code, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr] + [array.array("d", [1.0]*dim) for _ in range(6)] + [1.0, 0.1] + [array.array("d", [0.0]*dim) for _ in range(4)]

raw = bytearray(4 * 8 + 16)
off = next(o for o in range(1, 16) if (ctypes.addressof(ctypes.c_char.from_buffer(raw, o)) % ALIGN) != 0)
mis_args = mk()
mis_args[11] = memoryview(raw)[off:off+32].cast("d")

cases = [
    mk(mr=10, nr=11),
    mk(dim=513, mr=10, nr=18),
    mk(code=pack(1, 1, 0, 0, 10, imm=1.0), nm=1, mr=10, nr=11),
    mk(code=pack(2, 1, 1, 0, 10, ar=6), nm=1, nr=11),
    mk(code=pack(2, 1, 1, 0, 6, ar=0), nm=1, nr=11),
    mk(code=pack(1, 0, 0, 0, 7, imm=9.0), nm=1, nr=10),
    mk(nm=-1, nv=1),
    mk(nm=sys.maxsize, nv=1),
    mis_args,
]
for idx, args in enumerate(cases):
    try:
        nat.step_compiled(*args)
        raise SystemExit(f"UNEXPECTED_OK_{idx}")
    except (ValueError, OverflowError):
        pass
print("SUBPROCESS_SAFE_OK")
"""
        env, expected_native = self._build_provenance_subprocess_env()
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Subprocess crashed or failed: stdout={proc.stdout!r} stderr={proc.stderr!r}")
        self.assertIn(f"PROVENANCE_OK:{expected_native}", proc.stdout)
        self.assertIn("SUBPROCESS_SAFE_OK", proc.stdout)

    def test_cross_version_c_buffer_release_symmetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Windows keeps imported .pyd files locked until their interpreter exits.
            # Run the temporary tracker module in a child process so the parent can
            # remove the complete temp tree immediately after that process exits.
            worker = r"""
import importlib.util, pathlib, sys
test_path, native_path, tracker_dir = map(pathlib.Path, sys.argv[1:])
test_spec = importlib.util.spec_from_file_location("_amde_c99_buffer_safety", test_path)
test_module = importlib.util.module_from_spec(test_spec)
test_spec.loader.exec_module(test_module)
native_spec = importlib.util.spec_from_file_location("_algir_native", native_path)
native_module = importlib.util.module_from_spec(native_spec)
native_spec.loader.exec_module(native_module)
case = test_module.TestV7C99BufferSafety("test_cross_version_c_buffer_release_symmetry")
case.mod = native_module
case._assert_c_buffer_release_symmetry(tracker_dir)
print("C_BUFFER_RELEASE_SYMMETRY_OK")
"""
            proc = subprocess.run(
                [sys.executable, "-c", worker, str(Path(__file__).resolve()), str(self.mod.__file__), td],
                cwd=tempfile.gettempdir(),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"Temporary buffer tracker worker failed: stdout={proc.stdout!r} stderr={proc.stderr!r}",
            )
            self.assertIn("C_BUFFER_RELEASE_SYMMETRY_OK", proc.stdout)

    def _assert_c_buffer_release_symmetry(self, tracker_dir: Path) -> None:
        # Keep extension and buffer objects in a helper frame so Windows can
        # release the temporary .pyd before TemporaryDirectory removes it.
        tracker_mod = _compile_temp_c_tracker(tracker_dir, required=_require_c99_native())
        if tracker_mod is None:
            self.skipTest("Compiler or Python.h unavailable (non-required environment) to build C PyBufferProcs tracker")
        self.assertTrue(Path(tracker_mod.__file__).resolve().is_relative_to(tracker_dir.resolve()))
        CTracked = tracker_mod.CTrackedDoubleBuffer
        CNullEmpty = tracker_mod.CNullEmptyByteBuffer

        # 1. Partial acquisition failure at BUF_OD
        tg1 = CTracked(4)
        tx1 = CTracked(4)
        tox1 = CTracked(4)
        args1 = self._valid_std_args(dim=4)
        args1[11], args1[12], args1[19], args1[22] = tg1, tx1, tox1, object()
        with self.assertRaises(TypeError):
            self.mod.step_compiled(*args1)
        for buf in (tg1, tx1, tox1):
            self.assertEqual(buf.stats(), (1, 1, 0))

        # 2. All 11 acquired, then validation failure (float32 in x)
        tg2 = CTracked(4)
        tox2 = CTracked(4)
        args2 = self._valid_std_args(dim=4)
        args2[11], args2[12], args2[19] = tg2, array.array("f", [1.0] * 8), tox2
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args2)
        for buf in (tg2, tox2):
            self.assertEqual(buf.stats(), (1, 1, 0))

        # 3. Successful execution releases all acquired buffers
        tg3 = CTracked(4)
        tox3 = CTracked(4)
        args3 = self._valid_std_args(dim=4)
        args3[11], args3[19] = tg3, tox3
        self.assertEqual(self.mod.step_compiled(*args3), 0)
        for buf in (tg3, tox3):
            self.assertEqual(buf.stats(), (1, 1, 0))

        # 4. Zero-instruction code buffer exporting buf=NULL, len=0 succeeds with no NULL pointer arithmetic
        null_code = CNullEmpty()
        args_null_code = self._valid_std_args(dim=4)
        args_null_code[0] = null_code
        self.assertEqual(self.mod.step_compiled(*args_null_code), 0)
        self.assertEqual(null_code.stats(), (1, 1, 0))

    def test_array_export_lock_released_on_all_python_versions(self) -> None:
        arr_x = array.array("d", [1.0, 2.0, 3.0, 4.0])
        args_rc = self._valid_std_args(dim=4)
        args_rc[11] = arr_x
        args_rc[12] = array.array("f", [1.0] * 8)
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_rc)
        arr_x.append(5.0)
        self.assertEqual(len(arr_x), 5)
        self.assertTrue(math.isfinite(arr_x[0]))

    @unittest.skipUnless(sys.version_info >= (3, 12), "PEP 688 __buffer__ requires Python 3.12+")
    def test_pep688_tracked_buffer_release_symmetry(self) -> None:
        t_g = TrackedBuffer(array.array("d", [1.0, 2.0, 3.0, 4.0]), "d")
        t_x = TrackedBuffer(array.array("d", [1.0, 2.0, 3.0, 4.0]), "d")
        t_ox = TrackedBuffer(array.array("d", [0.0, 0.0, 0.0, 0.0]), "d")
        args_fail_acq = self._valid_std_args(dim=4)
        args_fail_acq[11], args_fail_acq[12], args_fail_acq[19], args_fail_acq[22] = t_g, t_x, t_ox, object()
        with self.assertRaises(TypeError):
            self.mod.step_compiled(*args_fail_acq)
        self.assertEqual((t_g.acquire_count, t_g.release_count), (1, 1))
        self.assertEqual((t_x.acquire_count, t_x.release_count), (1, 1))
        self.assertEqual((t_ox.acquire_count, t_ox.release_count), (1, 1))

        t_bad_f32 = TrackedBuffer(array.array("f", [1.0] * 8), "f")
        t_x2 = TrackedBuffer(array.array("d", [1.0, 2.0, 3.0, 4.0]), "d")
        t_ox2 = TrackedBuffer(array.array("d", [0.0] * 4), "d")
        args_fail_fmt = self._valid_std_args(dim=4)
        args_fail_fmt[11], args_fail_fmt[12], args_fail_fmt[19] = t_x2, t_bad_f32, t_ox2
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_fail_fmt)
        self.assertEqual((t_x2.acquire_count, t_x2.release_count), (1, 1))
        self.assertEqual((t_bad_f32.acquire_count, t_bad_f32.release_count), (1, 1))
        self.assertEqual((t_ox2.acquire_count, t_ox2.release_count), (1, 1))

    def test_v6_1d_and_2d_c_contiguous_provider_parity_and_rejections(self) -> None:
        if np is None:
            self.skipTest("NumPy required for V6 provider compatibility checks")
        from amde.v6 import backends
        from amde.v6.ir import OptimizerState, make_baseline_programs

        info = backends.native_backend_info()
        self.assertTrue(info["available"])
        self.assertEqual(info["provider"], "cpython_ext")

        baselines = make_baseline_programs()
        rng = np.random.RandomState(2026)
        align = ctypes.alignment(ctypes.c_double)
        shapes = [(1,), (7,), (64,), (513,), (4, 4), (1, 4)]

        for name, prog in sorted(baselines.items()):
            comp = backends.compile_program(prog)
            for shp in shapes:
                x = np.ascontiguousarray(rng.randn(*shp), dtype=np.float64)
                g = np.ascontiguousarray(rng.randn(*shp) * 0.1, dtype=np.float64)
                st = OptimizerState(
                    m=np.zeros(shp, dtype=np.float64),
                    v=np.zeros(shp, dtype=np.float64),
                    prev_g=g.copy(),
                    prev_x=x.copy(),
                    t=2,
                )
                ax, ast, ad = backends.step_reference_ast(prog, st, g, x, 0.02)
                rx, rst, rd = backends.step_compiled_numpy(comp, st, g, x, 0.02)
                cx, cst, cd = backends.step_native_c(comp, st, g, x, 0.02)
                self.assertEqual(cx.shape, shp, msg=name)
                self.assertEqual(cst.m.shape, shp, msg=name)
                self.assertEqual(cst.v.shape, shp, msg=name)
                self.assertEqual(cd.shape, shp, msg=name)
                np.testing.assert_allclose(cx, rx, atol=1e-12, err_msg=f"cpython_ext vs numpy {name} {shp}")
                np.testing.assert_allclose(cst.m, rst.m, atol=1e-12)
                np.testing.assert_allclose(cst.v, rst.v, atol=1e-12)
                np.testing.assert_allclose(cd, rd, atol=1e-12)
                np.testing.assert_allclose(cx, ax, atol=1e-12, err_msg=f"cpython_ext vs ast {name} {shp}")

        # Unsupported layout/dtype/alignment rejections on cpython_ext
        comp_adam = backends.compile_program(baselines["adam"])
        x2d = np.ascontiguousarray(rng.randn(4, 4), dtype=np.float64)
        g2d = np.ascontiguousarray(rng.randn(4, 4) * 0.1, dtype=np.float64)
        st2d = OptimizerState.zeros_like(x2d)
        raw = bytearray(4 * 8 + 16)
        off = next(o for o in range(1, 16) if (ctypes.addressof(ctypes.c_char.from_buffer(raw, o)) % align) != 0)
        mis_arr = np.frombuffer(memoryview(raw)[off : off + 32], dtype=np.float64)
        x1d = np.ones(4, dtype=np.float64)
        st1d = OptimizerState.zeros_like(x1d)
        for bad_st, bad_g, bad_x in (
            (st2d, np.asfortranarray(g2d), x2d),
            (OptimizerState.zeros_like(np.ones((2, 2, 2))), np.ones((2, 2, 2)), np.ones((2, 2, 2))),
            (OptimizerState(m=np.array(0.0), v=np.array(0.0), prev_g=np.array(0.0), prev_x=np.array(0.0), t=1), np.array(0.5), np.array(1.0)),
            (st2d, g2d.astype(np.float32), x2d),
            (st2d, g2d.astype(">f8"), x2d),
            (st1d, mis_arr, x1d),
            (st1d, np.ones(3, dtype=np.float64), x1d),
            (OptimizerState.zeros_like(np.empty(0)), np.empty(0), np.empty(0)),
        ):
            with self.assertRaises(ValueError):
                backends.step_native_c(comp_adam, bad_st, bad_g, bad_x, 0.02)

        # Force ctypes_cdll provider in an isolated subprocess (block _algir_native import)
        core_dir = Path(self.mod.__file__).resolve().parent / "_native"
        has_core = any((core_dir / n).is_file() for n in ("_algir_core.so", "_algir_core.dll", "_algir_core.dylib"))
        if not has_core and not _require_c99_native():
            return
        self.assertTrue(has_core, f"Missing portable _algir_core shared library in {core_dir}")

        env, _ = self._build_provenance_subprocess_env()
        env["AMDE_EXPECTED_CORE_DIR"] = str(core_dir.resolve())
        ctypes_script = r"""
import ctypes, importlib.abc, os, sys
from pathlib import Path
import numpy as np

class _BlockCExt(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("amde.v6._algir_native", "_algir_native"):
            raise ModuleNotFoundError(f"blocked {fullname}", name=fullname)
        return None

sys.meta_path.insert(0, _BlockCExt())
from amde.v6 import backends
from amde.v6.ir import OptimizerState, make_baseline_programs

info = backends.native_backend_info()
assert info["available"] and info["provider"] == "ctypes_cdll", f"Expected ctypes_cdll, got {info}"
lib_path = Path(backends._CTYPES_CORE_LIB._name).resolve()
expected_dir = Path(os.environ["AMDE_EXPECTED_CORE_DIR"]).resolve()
assert lib_path.parent == expected_dir, f"Unexpected _algir_core provenance: {lib_path}"

baselines = make_baseline_programs()
rng = np.random.RandomState(2026)
shapes = [(1,), (7,), (64,), (513,), (4, 4), (1, 4)]
for name, prog in sorted(baselines.items()):
    comp = backends.compile_program(prog)
    for shp in shapes:
        x = np.ascontiguousarray(rng.randn(*shp), dtype=np.float64)
        g = np.ascontiguousarray(rng.randn(*shp) * 0.1, dtype=np.float64)
        st = OptimizerState(
            m=np.zeros(shp, dtype=np.float64),
            v=np.zeros(shp, dtype=np.float64),
            prev_g=g.copy(),
            prev_x=x.copy(),
            t=2,
        )
        ax, _, _ = backends.step_reference_ast(prog, st, g, x, 0.02)
        rx, rst, rd = backends.step_compiled_numpy(comp, st, g, x, 0.02)
        cx, cst, cd = backends.step_native_c(comp, st, g, x, 0.02)
        assert cx.shape == shp and cst.m.shape == shp and cd.shape == shp
        np.testing.assert_allclose(cx, rx, atol=1e-12)
        np.testing.assert_allclose(cst.m, rst.m, atol=1e-12)
        np.testing.assert_allclose(cst.v, rst.v, atol=1e-12)
        np.testing.assert_allclose(cd, rd, atol=1e-12)
        np.testing.assert_allclose(cx, ax, atol=1e-12)

comp_adam = backends.compile_program(baselines["adam"])
x2d = np.ascontiguousarray(rng.randn(4, 4), dtype=np.float64)
g2d = np.ascontiguousarray(rng.randn(4, 4) * 0.1, dtype=np.float64)
st2d = OptimizerState.zeros_like(x2d)
align = ctypes.alignment(ctypes.c_double)
raw = bytearray(4 * 8 + 16)
off = next(o for o in range(1, 16) if (ctypes.addressof(ctypes.c_char.from_buffer(raw, o)) % align) != 0)
mis_arr = np.frombuffer(memoryview(raw)[off : off + 32], dtype=np.float64)
x1d = np.ones(4, dtype=np.float64)
st1d = OptimizerState.zeros_like(x1d)
for bad_st, bad_g, bad_x in (
    (st2d, np.asfortranarray(g2d), x2d),
    (OptimizerState.zeros_like(np.ones((2, 2, 2))), np.ones((2, 2, 2)), np.ones((2, 2, 2))),
    (OptimizerState(m=np.array(0.0), v=np.array(0.0), prev_g=np.array(0.0), prev_x=np.array(0.0), t=1), np.array(0.5), np.array(1.0)),
    (st2d, g2d.astype(np.float32), x2d),
    (st2d, g2d.astype(">f8"), x2d),
    (st1d, mis_arr, x1d),
    (st1d, np.ones(3, dtype=np.float64), x1d),
    (OptimizerState.zeros_like(np.empty(0)), np.empty(0), np.empty(0)),
):
    try:
        backends.step_native_c(comp_adam, bad_st, bad_g, bad_x, 0.02)
        raise SystemExit("EXPECTED_VALUE_ERROR")
    except ValueError:
        pass
print(f"CTYPES_CDLL_PARITY_OK:{lib_path}")
"""
        proc = subprocess.run(
            [sys.executable, "-c", ctypes_script],
            env=env,
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"ctypes_cdll parity failed: stdout={proc.stdout!r} stderr={proc.stderr!r}")
        self.assertIn("CTYPES_CDLL_PARITY_OK:", proc.stdout)

    def test_direct_algir_core_ctypes_alignment_overlap_and_null_code_contract(self) -> None:
        core_dir = Path(self.mod.__file__).resolve().parent / "_native"
        core_path = next(
            (core_dir / n for n in ("_algir_core.so", "_algir_core.dll", "_algir_core.dylib") if (core_dir / n).is_file()),
            None,
        )
        if core_path is None:
            if _require_c99_native():
                self.fail(f"Required portable _algir_core shared library missing from {core_dir}")
            self.skipTest(f"_algir_core shared library not built in {core_dir}")

        lib = ctypes.CDLL(str(core_path))
        lib.amde_algir_instr_bytes.restype = ctypes.c_int
        lib.amde_algir_instr_bytes.argtypes = []
        lib.amde_algir_double_align.restype = ctypes.c_int
        lib.amde_algir_double_align.argtypes = []
        self.assertEqual(lib.amde_algir_instr_bytes(), _INSTR_STRUCT.size)
        align = ctypes.alignment(ctypes.c_double)
        self.assertEqual(lib.amde_algir_double_align(), align)

        fn = lib.amde_algir_step
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]

        def make_buf(vals: list[float]) -> tuple[Any, int]:
            arr = (ctypes.c_double * len(vals))(*vals)
            return arr, ctypes.addressof(arr)

        g_b, g_p = make_buf([0.5, 1.0, 1.5, 2.0])
        x_b, x_p = make_buf([1.0, 2.0, 3.0, 4.0])
        m_b, m_p = make_buf([0.0] * 4)
        v_b, v_p = make_buf([0.0] * 4)
        pg_b, pg_p = make_buf([0.0] * 4)
        px_b, px_p = make_buf([0.0] * 4)
        ox_b, ox_p = make_buf([0.0] * 4)
        om_b, om_p = make_buf([0.0] * 4)
        ov_b, ov_p = make_buf([0.0] * 4)
        od_b, od_p = make_buf([0.0] * 4)
        keepalive = (g_b, x_b, m_b, v_b, pg_b, px_b, ox_b, om_b, ov_b, od_b)
        self.assertEqual(len(keepalive), 10)

        # 1. Valid call with NULL code_ptr and n_m=n_v=n_d=0 (NEW-2ND-04)
        rc_null = fn(
            None, 0, 0, 0, 2, 3, 0, 1, 1, 1, 10, 4,
            g_p, x_p, m_p, v_p, pg_p, px_p, 1.0, 0.1,
            ox_p, om_p, ov_p, od_p,
        )
        self.assertEqual(rc_null, 0)
        self.assertAlmostEqual(ox_b[0], 1.0 - 0.1 * 0.5, places=12)

        # 2. Direct misaligned input pointer (g at addr % align == 1) -> -1
        raw = (ctypes.c_ubyte * 64)()
        base = ctypes.addressof(raw)
        mis_off = next(o for o in range(1, 16) if ((base + o) % align) == 1)
        mis_ptr = base + mis_off
        ox_b[0] = 777.0
        rc_mis_in = fn(
            None, 0, 0, 0, 2, 3, 0, 1, 1, 1, 10, 4,
            mis_ptr, x_p, m_p, v_p, pg_p, px_p, 1.0, 0.1,
            ox_p, om_p, ov_p, od_p,
        )
        self.assertEqual(rc_mis_in, -1)
        self.assertEqual(ox_b[0], 777.0)

        # 3. Direct misaligned output pointer (ox at addr % align == 1) -> -1
        rc_mis_out = fn(
            None, 0, 0, 0, 2, 3, 0, 1, 1, 1, 10, 4,
            g_p, x_p, m_p, v_p, pg_p, px_p, 1.0, 0.1,
            mis_ptr, om_p, ov_p, od_p,
        )
        self.assertEqual(rc_mis_out, -1)

        # 4. Partial overlap on raw C ABI (ox_span[0..4) vs ox_span[2..6)) -> -1
        span = (ctypes.c_double * 8)(*([0.0] * 8))
        span_p = ctypes.addressof(span)
        rc_ov = fn(
            None, 0, 0, 0, 2, 3, 0, 1, 1, 1, 10, 4,
            g_p, x_p, m_p, v_p, pg_p, px_p, 1.0, 0.1,
            span_p, span_p + 2 * ctypes.sizeof(ctypes.c_double), ov_p, od_p,
        )
        self.assertEqual(rc_ov, -1)


if __name__ == "__main__":
    unittest.main()
