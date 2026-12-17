/*
 * CPython Buffer-Protocol Wrapper for AMDE v6 Portable ISO C99 AlgIR Core.
 *
 * Legacy Linear Buffer Contract (`1d-c-contiguous-native-f64`):
 * - All 10 math buffers (`g`, `x`, `m`, `v`, `pg`, `px`, `out_x`, `out_m`, `out_v`, `out_d`)
 *   MUST expose a PEP 3118 `Py_buffer` with:
 *   - `ndim == 1` (N-D or 0-D tensors are explicitly rejected; no silent flattening),
 *   - `shape[0] > 0` with identical `dim` across all 10 buffers,
 *   - `itemsize == sizeof(double)` (`8` bytes) and native-endian IEEE-754 `double` PEP 3118 format,
 *   - exact C-contiguous unit stride (`strides[0] == sizeof(double)`) and `suboffsets == NULL`,
 *   - writable (`!readonly`) and pairwise non-overlapping storage for all 4 outputs vs all inputs/outputs.
 * - `code_obj` MUST expose a 1-D C-contiguous single-byte buffer of exact length `(n_m+n_v+n_d)*32`.
 * - Every acquired `Py_buffer` is released exactly once on every success or error exit path.
 *
 * Future N-D `TensorViewSpec` kernels will introduce a separate shape-aware and stride-aware
 * entrypoint rather than relaxing this linear contract silently.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include "algir_core.c"

enum AlgirBufSlot {
    BUF_CODE = 0,
    BUF_G,
    BUF_X,
    BUF_M,
    BUF_V,
    BUF_PG,
    BUF_PX,
    BUF_OX,
    BUF_OM,
    BUF_OV,
    BUF_OD,
    BUF_COUNT
};

static int amde_checked_add_ssize(Py_ssize_t a, Py_ssize_t b, Py_ssize_t *out) {
    if (a < 0 || b < 0 || a > PY_SSIZE_T_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int amde_checked_mul_ssize(Py_ssize_t a, Py_ssize_t b, Py_ssize_t *out) {
    if (a < 0 || b < 0) {
        return 0;
    }
    if (a == 0 || b == 0) {
        *out = 0;
        return 1;
    }
    if (a > PY_SSIZE_T_MAX / b) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int amde_host_is_little_endian(void) {
    const uint16_t probe = 0x0001u;
    const uint8_t *bytes = (const uint8_t *)&probe;
    return bytes[0] == 0x01u;
}

static const char *amde_skip_ascii_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
        ++p;
    }
    return p;
}

static int amde_parse_pep3118_endian(const char **cursor) {
    char c = **cursor;
    if (c == '@' || c == '=') {
        (*cursor)++;
        return 1;
    }
    if (c == '<') {
        (*cursor)++;
        return amde_host_is_little_endian();
    }
    if (c == '>' || c == '!') {
        (*cursor)++;
        return !amde_host_is_little_endian();
    }
    return 1;
}

/*
 * Strict PEP 3118 format validator for native-endian scalar `double` (`f64`).
 * Accepts optional leading/trailing ASCII whitespace, optional native byte-order prefix
 * (`@`, `=`, or host-matching `<`/`>`/`!`), optional exact repeat `'1'`, and required `'d'`.
 */
static int amde_is_native_f64_format(const char *fmt) {
    if (!fmt) {
        return 0;
    }
    const char *p = amde_skip_ascii_ws(fmt);
    if (!amde_parse_pep3118_endian(&p)) {
        return 0;
    }
    if (*p == '1') {
        ++p;
    }
    if (*p != 'd') {
        return 0;
    }
    ++p;
    p = amde_skip_ascii_ws(p);
    return *p == '\0';
}

/* Strict PEP 3118 format validator for 1-byte raw instruction buffers (`B`, `b`, `c`). */
static int amde_is_byte_format(const char *fmt) {
    if (!fmt) {
        return 0;
    }
    const char *p = amde_skip_ascii_ws(fmt);
    if (*p == '@' || *p == '=' || *p == '<' || *p == '>' || *p == '!') {
        ++p;
    }
    if (*p == '1') {
        ++p;
    }
    if (*p != 'B' && *p != 'b' && *p != 'c') {
        return 0;
    }
    ++p;
    p = amde_skip_ascii_ws(p);
    return *p == '\0';
}

static int amde_validate_code_buffer(
    const Py_buffer *buf,
    Py_ssize_t total_instrs,
    Py_ssize_t *out_expected_bytes
) {
    Py_ssize_t expected_bytes = 0;
    if (!amde_checked_mul_ssize(total_instrs, (Py_ssize_t)sizeof(AlgInstr), &expected_bytes)) {
        PyErr_SetString(PyExc_OverflowError, "Bytecode buffer size overflows Py_ssize_t");
        return 0;
    }
    if (buf->suboffsets != NULL) {
        PyErr_SetString(PyExc_ValueError, "code_obj indirect suboffsets buffers are unsupported");
        return 0;
    }
    if (buf->ndim != 1 || buf->shape == NULL || buf->strides == NULL) {
        PyErr_SetString(PyExc_ValueError, "code_obj must be a 1-D byte buffer");
        return 0;
    }
    if (buf->itemsize != 1 || !amde_is_byte_format(buf->format)) {
        PyErr_Format(
            PyExc_ValueError,
            "code_obj must have 1-byte format ('B'/'b'/'c'), got itemsize=%zd format=%s",
            buf->itemsize,
            buf->format ? buf->format : "<null>"
        );
        return 0;
    }
    if (buf->shape[0] < 0 || buf->shape[0] != buf->len || buf->len != expected_bytes) {
        PyErr_Format(
            PyExc_ValueError,
            "code_obj byte length mismatch: expected %zd bytes, got len=%zd shape0=%zd",
            expected_bytes,
            buf->len,
            buf->shape[0]
        );
        return 0;
    }
    if (buf->shape[0] > 0 && (buf->strides[0] != 1 || buf->buf == NULL)) {
        PyErr_SetString(PyExc_ValueError, "code_obj must be C-contiguous with unit stride");
        return 0;
    }
    if (PyBuffer_IsContiguous(buf, 'C') != 1) {
        PyErr_SetString(PyExc_ValueError, "code_obj buffer is not C-contiguous");
        return 0;
    }
    *out_expected_bytes = expected_bytes;
    return 1;
}

static int amde_validate_linear_f64_buffer(
    const char *name,
    const Py_buffer *buf,
    int require_writable,
    Py_ssize_t *out_dim
) {
    if (sizeof(double) != 8 || buf->itemsize != (Py_ssize_t)sizeof(double)) {
        PyErr_Format(
            PyExc_ValueError,
            "Buffer '%s' must have itemsize=%zu (float64), got %zd",
            name,
            sizeof(double),
            buf->itemsize
        );
        return 0;
    }
    if (buf->suboffsets != NULL) {
        PyErr_Format(PyExc_ValueError, "Buffer '%s' suboffsets are unsupported", name);
        return 0;
    }
    if (require_writable && buf->readonly) {
        PyErr_Format(PyExc_ValueError, "Output buffer '%s' must be writable", name);
        return 0;
    }
    if (!amde_is_native_f64_format(buf->format)) {
        PyErr_Format(
            PyExc_ValueError,
            "Buffer '%s' requires native-endian float64 PEP 3118 format, got '%s'",
            name,
            buf->format ? buf->format : "<null>"
        );
        return 0;
    }
    if (buf->ndim != 1 || buf->shape == NULL || buf->strides == NULL) {
        PyErr_Format(
            PyExc_ValueError,
            "Buffer '%s' requires ndim == 1 (legacy linear kernel contract), got ndim=%d",
            name,
            buf->ndim
        );
        return 0;
    }

    Py_ssize_t elem_count = 1;
    for (Py_ssize_t axis = 0; axis < (Py_ssize_t)buf->ndim; ++axis) {
        Py_ssize_t s = buf->shape[axis];
        if (s <= 0) {
            PyErr_Format(
                PyExc_ValueError,
                "Buffer '%s' requires positive shape along axis %zd, got %zd",
                name,
                axis,
                s
            );
            return 0;
        }
        if (!amde_checked_mul_ssize(elem_count, s, &elem_count)) {
            PyErr_Format(
                PyExc_OverflowError,
                "Buffer '%s' shape product overflows Py_ssize_t",
                name
            );
            return 0;
        }
    }

    Py_ssize_t expected_bytes = 0;
    if (!amde_checked_mul_ssize(elem_count, buf->itemsize, &expected_bytes)) {
        PyErr_Format(
            PyExc_OverflowError,
            "Buffer '%s' byte length overflows Py_ssize_t",
            name
        );
        return 0;
    }
    if (buf->len != expected_bytes || buf->buf == NULL) {
        PyErr_Format(
            PyExc_ValueError,
            "Buffer '%s' byte length %zd does not match expected %zd",
            name,
            buf->len,
            expected_bytes
        );
        return 0;
    }
    if ((((uintptr_t)buf->buf) % (uintptr_t)AMDE_DOUBLE_ALIGN) != 0) {
        PyErr_Format(
            PyExc_ValueError,
            "Buffer '%s' base address %p is not aligned to %zu-byte double alignment",
            name,
            buf->buf,
            (size_t)AMDE_DOUBLE_ALIGN
        );
        return 0;
    }

    Py_ssize_t expected_stride = buf->itemsize;
    for (Py_ssize_t axis = (Py_ssize_t)buf->ndim - 1; axis >= 0; --axis) {
        if (buf->strides[axis] != expected_stride) {
            PyErr_Format(
                PyExc_ValueError,
                "Buffer '%s' must be contiguous with positive unit-element stride=%zd, got stride[%zd]=%zd",
                name,
                expected_stride,
                axis,
                buf->strides[axis]
            );
            return 0;
        }
        if (!amde_checked_mul_ssize(expected_stride, buf->shape[axis], &expected_stride)) {
            PyErr_Format(
                PyExc_OverflowError,
                "Buffer '%s' stride product overflows Py_ssize_t",
                name
            );
            return 0;
        }
    }
    if (PyBuffer_IsContiguous(buf, 'C') != 1) {
        PyErr_Format(PyExc_ValueError, "Buffer '%s' failed PyBuffer_IsContiguous('C')", name);
        return 0;
    }

    *out_dim = elem_count;
    return 1;
}

static int amde_buffers_overlap(const Py_buffer *a, const Py_buffer *b) {
    uintptr_t a_start = (uintptr_t)a->buf;
    uintptr_t a_len = (uintptr_t)a->len;
    uintptr_t b_start = (uintptr_t)b->buf;
    uintptr_t b_len = (uintptr_t)b->len;
    if (a_len == 0 || b_len == 0) {
        return 0;
    }
    if (a_start <= b_start) {
        return (b_start - a_start) < a_len;
    }
    return (a_start - b_start) < b_len;
}

static PyObject *py_step_compiled(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *code_obj = NULL;
    Py_ssize_t n_m = 0, n_v = 0, n_d = 0;
    int m_reg_i = 0, v_reg_i = 0, d_reg_i = 0;
    int m_is_vec = 0, v_is_vec = 0, d_is_vec = 0;
    int n_regs = 0;
    PyObject *g_obj = NULL, *x_obj = NULL, *m_obj = NULL, *v_obj = NULL;
    PyObject *pg_obj = NULL, *px_obj = NULL;
    double t_val = 1.0, lr_val = 0.01;
    PyObject *out_x_obj = NULL, *out_m_obj = NULL, *out_v_obj = NULL, *out_d_obj = NULL;

    if (!PyArg_ParseTuple(
            args,
            "OnnniiiiiiiOOOOOOddOOOO",
            &code_obj,
            &n_m,
            &n_v,
            &n_d,
            &m_reg_i,
            &v_reg_i,
            &d_reg_i,
            &m_is_vec,
            &v_is_vec,
            &d_is_vec,
            &n_regs,
            &g_obj,
            &x_obj,
            &m_obj,
            &v_obj,
            &pg_obj,
            &px_obj,
            &t_val,
            &lr_val,
            &out_x_obj,
            &out_m_obj,
            &out_v_obj,
            &out_d_obj)) {
        return NULL;
    }

    if (m_reg_i < INT32_MIN || m_reg_i > INT32_MAX ||
        v_reg_i < INT32_MIN || v_reg_i > INT32_MAX ||
        d_reg_i < INT32_MIN || d_reg_i > INT32_MAX ||
        m_is_vec < INT32_MIN || m_is_vec > INT32_MAX ||
        v_is_vec < INT32_MIN || v_is_vec > INT32_MAX ||
        d_is_vec < INT32_MIN || d_is_vec > INT32_MAX ||
        n_regs < INT32_MIN || n_regs > INT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "Register or flag integer argument exceeds int32 range");
        return NULL;
    }
    int32_t m_reg = (int32_t)m_reg_i;
    int32_t v_reg = (int32_t)v_reg_i;
    int32_t d_reg = (int32_t)d_reg_i;

    Py_buffer bufs[BUF_COUNT];
    int acquired[BUF_COUNT];
    memset(bufs, 0, sizeof(bufs));
    memset(acquired, 0, sizeof(acquired));

    PyObject *objs[BUF_COUNT] = {
        code_obj, g_obj, x_obj, m_obj, v_obj, pg_obj, px_obj,
        out_x_obj, out_m_obj, out_v_obj, out_d_obj
    };
    const char *names[BUF_COUNT] = {
        "code_obj", "g", "x", "m", "v", "pg", "px",
        "out_x", "out_m", "out_v", "out_d"
    };
    const int ro_flags = PyBUF_STRIDES | PyBUF_FORMAT;
    const int rw_flags = PyBUF_WRITABLE | PyBUF_STRIDES | PyBUF_FORMAT;

    Py_ssize_t tmp_nm_nv = 0;
    Py_ssize_t total_instrs = 0;
    Py_ssize_t expected_code_bytes = 0;
    Py_ssize_t dim = 0;
    int status = 0;
    int err_raised = 0;
    int idx = 0;

    if (n_m < 0 || n_v < 0 || n_d < 0) {
        PyErr_SetString(PyExc_ValueError, "n_m, n_v, and n_d must be non-negative");
        return NULL;
    }
    if (!amde_checked_add_ssize(n_m, n_v, &tmp_nm_nv) ||
        !amde_checked_add_ssize(tmp_nm_nv, n_d, &total_instrs)) {
        PyErr_SetString(PyExc_OverflowError, "Instruction count sum (n_m + n_v + n_d) overflows Py_ssize_t");
        return NULL;
    }
    if ((uint64_t)n_m > (uint64_t)INT64_MAX ||
        (uint64_t)n_v > (uint64_t)INT64_MAX ||
        (uint64_t)n_d > (uint64_t)INT64_MAX) {
        PyErr_SetString(PyExc_OverflowError, "Instruction count exceeds int64 range");
        return NULL;
    }

    for (idx = 0; idx < BUF_COUNT; ++idx) {
        int flags = (idx >= BUF_OX) ? rw_flags : ro_flags;
        if (PyObject_GetBuffer(objs[idx], &bufs[idx], flags) != 0) {
            err_raised = 1;
            goto cleanup;
        }
        acquired[idx] = 1;
    }

    if (!amde_validate_code_buffer(&bufs[BUF_CODE], total_instrs, &expected_code_bytes)) {
        err_raised = 1;
        goto cleanup;
    }

    for (idx = BUF_G; idx < BUF_COUNT; ++idx) {
        Py_ssize_t buf_dim = 0;
        int req_w = (idx >= BUF_OX) ? 1 : 0;
        if (!amde_validate_linear_f64_buffer(names[idx], &bufs[idx], req_w, &buf_dim)) {
            err_raised = 1;
            goto cleanup;
        }
        if (idx == BUF_G) {
            dim = buf_dim;
        } else if (buf_dim != dim) {
            PyErr_Format(
                PyExc_ValueError,
                "Buffer '%s' element count %zd does not match 'g' dim %zd",
                names[idx],
                buf_dim,
                dim
            );
            err_raised = 1;
            goto cleanup;
        }
    }

    for (int out_idx = BUF_OX; out_idx < BUF_COUNT; ++out_idx) {
        for (int other_idx = BUF_CODE; other_idx < BUF_COUNT; ++other_idx) {
            if (out_idx == other_idx) {
                continue;
            }
            if (amde_buffers_overlap(&bufs[out_idx], &bufs[other_idx])) {
                PyErr_Format(
                    PyExc_ValueError,
                    "Output buffer '%s' overlaps buffer '%s'",
                    names[out_idx],
                    names[other_idx]
                );
                err_raised = 1;
                goto cleanup;
            }
        }
    }

    Py_BEGIN_ALLOW_THREADS
    status = amde_algir_step(
        bufs[BUF_CODE].buf,
        (int64_t)n_m,
        (int64_t)n_v,
        (int64_t)n_d,
        m_reg,
        v_reg,
        d_reg,
        (int32_t)m_is_vec,
        (int32_t)v_is_vec,
        (int32_t)d_is_vec,
        (int32_t)n_regs,
        (int64_t)dim,
        bufs[BUF_G].buf,
        bufs[BUF_X].buf,
        bufs[BUF_M].buf,
        bufs[BUF_V].buf,
        bufs[BUF_PG].buf,
        bufs[BUF_PX].buf,
        t_val,
        lr_val,
        bufs[BUF_OX].buf,
        bufs[BUF_OM].buf,
        bufs[BUF_OV].buf,
        bufs[BUF_OD].buf
    );
    Py_END_ALLOW_THREADS

cleanup:
    for (idx = BUF_COUNT - 1; idx >= 0; --idx) {
        if (acquired[idx]) {
            PyBuffer_Release(&bufs[idx]);
            acquired[idx] = 0;
        }
    }

    if (err_raised) {
        return NULL;
    }
    if (status == -1) {
        PyErr_SetString(PyExc_ValueError, "Invalid bytecode register or buffer size in algir_kernel");
        return NULL;
    }
    if (status == -3) {
        return PyErr_NoMemory();
    }
    return PyLong_FromLong(status);
}

static PyObject *py_sanitize_clip_f64(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *in_obj = NULL;
    PyObject *out_obj = NULL;
    double abs_limit = 3.4e38;
    double clip_lo = -1e15;
    double clip_hi = 1e15;

    if (!PyArg_ParseTuple(args, "OOddd", &in_obj, &out_obj, &abs_limit, &clip_lo, &clip_hi)) {
        return NULL;
    }

    if (!isfinite(abs_limit) || !(abs_limit > 0.0) ||
        !isfinite(clip_lo) || !isfinite(clip_hi) || !(clip_lo <= clip_hi)) {
        PyErr_SetString(PyExc_ValueError, "Invalid abs_limit or clip_lo/clip_hi bounds");
        return NULL;
    }

    Py_buffer in_buf;
    Py_buffer out_buf;
    int in_acquired = 0;
    int out_acquired = 0;
    memset(&in_buf, 0, sizeof(in_buf));
    memset(&out_buf, 0, sizeof(out_buf));

    const int ro_flags = PyBUF_STRIDES | PyBUF_FORMAT;
    const int rw_flags = PyBUF_WRITABLE | PyBUF_STRIDES | PyBUF_FORMAT;
    int err_raised = 0;
    Py_ssize_t in_dim = 0;
    Py_ssize_t out_dim = 0;
    size_t nan_count = 0;
    size_t inf_count = 0;
    size_t clipped_count = 0;
    int status = 0;

    if (PyObject_GetBuffer(in_obj, &in_buf, ro_flags) != 0) {
        err_raised = 1;
        goto cleanup;
    }
    in_acquired = 1;

    if (PyObject_GetBuffer(out_obj, &out_buf, rw_flags) != 0) {
        err_raised = 1;
        goto cleanup;
    }
    out_acquired = 1;

    if (!amde_validate_linear_f64_buffer("in_buf", &in_buf, 0, &in_dim) ||
        !amde_validate_linear_f64_buffer("out_buf", &out_buf, 1, &out_dim)) {
        err_raised = 1;
        goto cleanup;
    }
    if (in_dim != out_dim) {
        PyErr_Format(
            PyExc_ValueError,
            "Buffer 'out_buf' element count %zd does not match 'in_buf' dim %zd",
            out_dim,
            in_dim
        );
        err_raised = 1;
        goto cleanup;
    }
    if (in_buf.buf != out_buf.buf && amde_buffers_overlap(&in_buf, &out_buf)) {
        PyErr_SetString(PyExc_ValueError, "Output buffer 'out_buf' partially overlaps 'in_buf'");
        err_raised = 1;
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    status = amde_c99_sanitize_clip_f64(
        (const double *)in_buf.buf,
        (double *)out_buf.buf,
        (size_t)in_dim,
        abs_limit,
        clip_lo,
        clip_hi,
        &nan_count,
        &inf_count,
        &clipped_count
    );
    Py_END_ALLOW_THREADS

cleanup:
    if (out_acquired) {
        PyBuffer_Release(&out_buf);
    }
    if (in_acquired) {
        PyBuffer_Release(&in_buf);
    }

    if (err_raised) {
        return NULL;
    }
    if (status != 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid arguments or buffer overlap in sanitize_clip_f64");
        return NULL;
    }
    return Py_BuildValue("(KKK)", (unsigned long long)nan_count, (unsigned long long)inf_count, (unsigned long long)clipped_count);
}

static PyObject *py_kernel_info(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    (void)self;
    return Py_BuildValue(
        "{s:s,s:s,s:i,s:i,s:i,s:O}",
        "abi", "c99-portable-buffer-v1",
        "buffer_contract", "1d-c-contiguous-native-f64",
        "double_alignment", (int)AMDE_DOUBLE_ALIGN,
        "instr_bytes", amde_algir_instr_bytes(),
        "stack_scratch_doubles", (int)ALG_STACK_SCRATCH_DOUBLES,
        "gil_released", Py_True
    );
}

static PyMethodDef AlgIRNativeMethods[] = {
    {"step_compiled", py_step_compiled, METH_VARARGS, "Execute compiled AlgIR registers in portable C99."},
    {"sanitize_clip_f64", py_sanitize_clip_f64, METH_VARARGS, "Single-pass C99 sanitize and clip on 1D contiguous float64 buffers."},
    {"kernel_info", py_kernel_info, METH_NOARGS, "Return kernel ABI and build metadata."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef algir_native_module = {
    PyModuleDef_HEAD_INIT,
    "_algir_native",
    "Portable optional C99 AlgIR register-machine accelerator for AMDE v6.",
    -1,
    AlgIRNativeMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__algir_native(void) {
    return PyModule_Create(&algir_native_module);
}
