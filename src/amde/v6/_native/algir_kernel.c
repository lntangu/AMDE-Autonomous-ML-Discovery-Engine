/*
 * CPython Buffer-Protocol Wrapper for AMDE v6 Portable ISO C99 AlgIR Core.
 * Delegates all math/VM execution to algir_core.c with GIL released.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "algir_core.c"

static PyObject *py_step_compiled(PyObject *self, PyObject *args) {
    PyObject *code_obj = NULL;
    Py_ssize_t n_m = 0, n_v = 0, n_d = 0;
    int32_t m_reg = 0, v_reg = 0, d_reg = 0;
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
            &m_reg,
            &v_reg,
            &d_reg,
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

    Py_buffer code_buf, g_buf, x_buf, m_buf, v_buf, pg_buf, px_buf;
    Py_buffer ox_buf, om_buf, ov_buf, od_buf;
    if (PyObject_GetBuffer(code_obj, &code_buf, PyBUF_SIMPLE) != 0) return NULL;
    if (PyObject_GetBuffer(g_obj, &g_buf, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&code_buf); return NULL; }
    if (PyObject_GetBuffer(x_obj, &x_buf, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&code_buf); PyBuffer_Release(&g_buf); return NULL; }
    if (PyObject_GetBuffer(m_obj, &m_buf, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&code_buf); PyBuffer_Release(&g_buf); PyBuffer_Release(&x_buf); return NULL; }
    if (PyObject_GetBuffer(v_obj, &v_buf, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&code_buf); PyBuffer_Release(&g_buf); PyBuffer_Release(&x_buf); PyBuffer_Release(&m_buf); return NULL; }
    if (PyObject_GetBuffer(pg_obj, &pg_buf, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&code_buf); PyBuffer_Release(&g_buf); PyBuffer_Release(&x_buf); PyBuffer_Release(&m_buf); PyBuffer_Release(&v_buf); return NULL; }
    if (PyObject_GetBuffer(px_obj, &px_buf, PyBUF_SIMPLE) != 0) { PyBuffer_Release(&code_buf); PyBuffer_Release(&g_buf); PyBuffer_Release(&x_buf); PyBuffer_Release(&m_buf); PyBuffer_Release(&v_buf); PyBuffer_Release(&pg_buf); return NULL; }
    if (PyObject_GetBuffer(out_x_obj, &ox_buf, PyBUF_WRITABLE) != 0) { PyBuffer_Release(&code_buf); PyBuffer_Release(&g_buf); PyBuffer_Release(&x_buf); PyBuffer_Release(&m_buf); PyBuffer_Release(&v_buf); PyBuffer_Release(&pg_buf); PyBuffer_Release(&px_buf); return NULL; }
    if (PyObject_GetBuffer(out_m_obj, &om_buf, PyBUF_WRITABLE) != 0) { PyBuffer_Release(&code_buf); PyBuffer_Release(&g_buf); PyBuffer_Release(&x_buf); PyBuffer_Release(&m_buf); PyBuffer_Release(&v_buf); PyBuffer_Release(&pg_buf); PyBuffer_Release(&px_buf); PyBuffer_Release(&ox_buf); return NULL; }
    if (PyObject_GetBuffer(out_v_obj, &ov_buf, PyBUF_WRITABLE) != 0) { PyBuffer_Release(&code_buf); PyBuffer_Release(&g_buf); PyBuffer_Release(&x_buf); PyBuffer_Release(&m_buf); PyBuffer_Release(&v_buf); PyBuffer_Release(&pg_buf); PyBuffer_Release(&px_buf); PyBuffer_Release(&ox_buf); PyBuffer_Release(&om_buf); return NULL; }
    if (PyObject_GetBuffer(out_d_obj, &od_buf, PyBUF_WRITABLE) != 0) { PyBuffer_Release(&code_buf); PyBuffer_Release(&g_buf); PyBuffer_Release(&x_buf); PyBuffer_Release(&m_buf); PyBuffer_Release(&v_buf); PyBuffer_Release(&pg_buf); PyBuffer_Release(&px_buf); PyBuffer_Release(&ox_buf); PyBuffer_Release(&om_buf); PyBuffer_Release(&ov_buf); return NULL; }

    Py_ssize_t total_instrs = n_m + n_v + n_d;
    Py_ssize_t dim = g_buf.len / (Py_ssize_t)sizeof(double);
    Py_ssize_t need_bytes = dim * (Py_ssize_t)sizeof(double);
    int status = 0;

    if (dim <= 0 || code_buf.len != total_instrs * (Py_ssize_t)sizeof(AlgInstr) ||
        x_buf.len != need_bytes || m_buf.len != need_bytes || v_buf.len != need_bytes ||
        pg_buf.len != need_bytes || px_buf.len != need_bytes ||
        ox_buf.len != need_bytes || om_buf.len != need_bytes ||
        ov_buf.len != need_bytes || od_buf.len != need_bytes) {
        status = -1;
    } else {
        Py_BEGIN_ALLOW_THREADS
        status = amde_algir_step(
            code_buf.buf,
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
            (double *)g_buf.buf,
            (double *)x_buf.buf,
            (double *)m_buf.buf,
            (double *)v_buf.buf,
            (double *)pg_buf.buf,
            (double *)px_buf.buf,
            t_val,
            lr_val,
            (double *)ox_buf.buf,
            (double *)om_buf.buf,
            (double *)ov_buf.buf,
            (double *)od_buf.buf
        );
        Py_END_ALLOW_THREADS
    }

    PyBuffer_Release(&code_buf);
    PyBuffer_Release(&g_buf);
    PyBuffer_Release(&x_buf);
    PyBuffer_Release(&m_buf);
    PyBuffer_Release(&v_buf);
    PyBuffer_Release(&pg_buf);
    PyBuffer_Release(&px_buf);
    PyBuffer_Release(&ox_buf);
    PyBuffer_Release(&om_buf);
    PyBuffer_Release(&ov_buf);
    PyBuffer_Release(&od_buf);

    if (status == -1) {
        PyErr_SetString(PyExc_ValueError, "Invalid bytecode register or buffer size in algir_kernel");
        return NULL;
    }
    if (status == -3) {
        return PyErr_NoMemory();
    }
    return PyLong_FromLong(status);
}

static PyObject *py_kernel_info(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    return Py_BuildValue(
        "{s:s,s:i,s:i,s:O}",
        "abi", "c99-portable-buffer-v1",
        "instr_bytes", amde_algir_instr_bytes(),
        "stack_scratch_doubles", (int)ALG_STACK_SCRATCH_DOUBLES,
        "gil_released", Py_True
    );
}

static PyMethodDef AlgIRNativeMethods[] = {
    {"step_compiled", py_step_compiled, METH_VARARGS, "Execute compiled AlgIR registers in portable C99."},
    {"kernel_info", py_kernel_info, METH_NOARGS, "Return kernel ABI and build metadata."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef algir_native_module = {
    PyModuleDef_HEAD_INIT,
    "_algir_native",
    "Portable optional C99 AlgIR register-machine accelerator for AMDE v6.",
    -1,
    AlgIRNativeMethods
};

PyMODINIT_FUNC PyInit__algir_native(void) {
    return PyModule_Create(&algir_native_module);
}
