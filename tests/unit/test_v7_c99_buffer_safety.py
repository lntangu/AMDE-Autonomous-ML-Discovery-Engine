"""Regression tests for C99 _algir_native PEP 3118 Python buffer safety."""

from __future__ import annotations

import array
import ctypes
import importlib
import math
import struct
import unittest
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_INSTR_STRUCT = struct.Struct("<BBBBiiiiId")


def _load_algir_native() -> Any:
    for mod_name in ("_algir_native", "amde.v6._algir_native"):
        try:
            return importlib.import_module(mod_name)
        except Exception:
            continue
    return None


def _pack_sgd_program() -> tuple[bytes, int, int, int, int, int, int, int, int, int, int]:
    # delta_expr = g (reg 0), zero extra instructions so code_bytes is empty.
    return (b"", 0, 0, 0, 2, 3, 0, 1, 1, 1, 10)


class TrackedBuffer:
    """PEP 688 / Python 3.12+ exporter counting acquire & release calls for leak checks."""

    def __init__(self, data: array.array[Any], fmt: str = "d", *, itemsize: int = 8) -> None:
        self._data = data
        self._fmt = fmt
        self._itemsize = itemsize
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

    def test_kernel_info_declares_linear_f64_contract(self) -> None:
        info = self.mod.kernel_info()
        self.assertEqual(info["abi"], "c99-portable-buffer-v1")
        self.assertEqual(info["buffer_contract"], "1d-c-contiguous-native-f64")
        self.assertEqual(info["instr_bytes"], _INSTR_STRUCT.size)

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
            np_args[11] = np.array(np_args[11], dtype=np.float64)
            np_args[12] = np.array(np_args[12], dtype=np.float64)
            for idx in (13, 14, 15, 16, 19, 20, 21, 22):
                np_args[idx] = np.array(np_args[idx], dtype=np.float64)
            self.assertEqual(self.mod.step_compiled(*np_args), 0)
            np.testing.assert_allclose(np_args[19], np.asarray(ox), atol=1e-12)

    def test_rejects_float32_int_and_non_native_endian_buffers(self) -> None:
        # float32 same length (8 elements * 4 bytes == 32 bytes == 4 doubles * 8 bytes)
        args_f32 = self._valid_std_args(dim=4)
        args_f32[11] = array.array("f", [1.0] * 8)
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_f32)

        # int64 exact itemsize=8 bytes (same byte length AND itemsize=8, non-float64 format)
        args_i64 = self._valid_std_args(dim=4)
        args_i64[11] = array.array("q", [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_i64)

        # uint8 raw bytes
        args_u8 = self._valid_std_args(dim=4)
        args_u8[11] = bytes(32)
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_u8)

        # Non-native big-endian float64 ('>d')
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
        # Strided view via memoryview[::2]
        args_step2 = self._valid_std_args(dim=4)
        backing = array.array("d", [float(i) for i in range(8)])
        args_step2[11] = memoryview(backing)[::2]
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_step2)

        # Negative stride via memoryview[::-1] (and dim=1 negative stride!)
        for dim in (4, 1):
            args_rev = self._valid_std_args(dim=dim)
            args_rev[11] = memoryview(array.array("d", [1.0] * dim))[::-1]
            with self.assertRaises(ValueError):
                self.mod.step_compiled(*args_rev)

        if np is not None:
            # Broadcast zero-stride view
            args_bcast = self._valid_std_args(dim=4)
            args_bcast[11] = np.broadcast_to(np.array([1.0], dtype=np.float64), (4,))
            with self.assertRaises(ValueError):
                self.mod.step_compiled(*args_bcast)

            # Wrong dimensionality: 0D, 2D (even single-row!), 2D Fortran, 3D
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

    def test_rejects_empty_mismatched_readonly_and_aliased_buffers(self) -> None:
        # Empty buffer
        args_empty = self._valid_std_args(dim=1)
        args_empty[11] = array.array("d")
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_empty)

        # Mismatched buffer dimension
        args_mm = self._valid_std_args(dim=4)
        args_mm[12] = array.array("d", [1.0] * 3)
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_mm)

        # Negative instruction count
        args_neg = self._valid_std_args(dim=4)
        args_neg[1] = -1
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_neg)

        # Wrong code buffer format (float64 instead of bytes when expected length matches)
        args_code = self._valid_std_args(dim=4)
        args_code[1] = 1
        args_code[0] = array.array("d", [0.0] * 4)  # 32 bytes, wrong format/itemsize
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_code)

        # Read-only output buffer
        args_ro = self._valid_std_args(dim=4)
        args_ro[19] = memoryview(array.array("d", [0.0] * 4)).toreadonly()
        with self.assertRaises((BufferError, TypeError, ValueError)):
            self.mod.step_compiled(*args_ro)

        # Aliased output buffer (out_x is same array as out_m or x)
        args_alias_out = self._valid_std_args(dim=4)
        args_alias_out[20] = args_alias_out[19]
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_alias_out)

        args_alias_in = self._valid_std_args(dim=4)
        args_alias_in[19] = args_alias_in[12]
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_alias_in)

    def test_error_path_releases_every_acquired_buffer_exact_once(self) -> None:
        if not hasattr(memoryview, "__class__"):
            self.skipTest("Unexpected runtime")

        # Test PEP 688 release tracking when buffer acquisition fails on the 11th arg (out_d)
        t_g = TrackedBuffer(array.array("d", [1.0, 2.0, 3.0, 4.0]), "d")
        t_x = TrackedBuffer(array.array("d", [1.0, 2.0, 3.0, 4.0]), "d")
        t_ox = TrackedBuffer(array.array("d", [0.0, 0.0, 0.0, 0.0]), "d")
        args_fail_acq = self._valid_std_args(dim=4)
        args_fail_acq[11] = t_g
        args_fail_acq[12] = t_x
        args_fail_acq[19] = t_ox
        args_fail_acq[22] = object()  # fails PyObject_GetBuffer at BUF_OD
        with self.assertRaises(TypeError):
            self.mod.step_compiled(*args_fail_acq)
        self.assertGreater(t_g.acquire_count, 0)
        self.assertEqual(t_g.acquire_count, 1)
        self.assertEqual(t_g.release_count, 1)
        self.assertEqual(t_x.acquire_count, 1)
        self.assertEqual(t_x.release_count, 1)
        self.assertEqual(t_ox.acquire_count, 1)
        self.assertEqual(t_ox.release_count, 1)

        # Test release tracking when ALL 11 buffers succeed acquisition, then format check fails
        t_bad_f32 = TrackedBuffer(array.array("f", [1.0] * 8), "f")
        t_x2 = TrackedBuffer(array.array("d", [1.0, 2.0, 3.0, 4.0]), "d")
        t_ox2 = TrackedBuffer(array.array("d", [0.0] * 4), "d")
        args_fail_fmt = self._valid_std_args(dim=4)
        args_fail_fmt[11] = t_x2
        args_fail_fmt[12] = t_bad_f32
        args_fail_fmt[19] = t_ox2
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_fail_fmt)
        self.assertEqual(t_x2.acquire_count, 1)
        self.assertEqual(t_x2.release_count, 1)
        self.assertEqual(t_bad_f32.acquire_count, 1)
        self.assertEqual(t_bad_f32.release_count, 1)
        self.assertEqual(t_ox2.acquire_count, 1)
        self.assertEqual(t_ox2.release_count, 1)

        # Extra non-PEP-688 refcount check so Python < 3.12 also proves buffer release
        arr_x = array.array("d", [1.0, 2.0, 3.0, 4.0])
        before_exports = True
        args_rc = self._valid_std_args(dim=4)
        args_rc[11] = arr_x
        args_rc[12] = array.array("f", [1.0] * 8)
        with self.assertRaises(ValueError):
            self.mod.step_compiled(*args_rc)
        # array.array forbids resizing while Py_buffer exports > 0 -> ValueError only if BufferError!
        arr_x.append(5.0)
        self.assertTrue(before_exports and len(arr_x) == 5)
        self.assertTrue(math.isfinite(arr_x[0]))


if __name__ == "__main__":
    unittest.main()
