"""Physical Hardware GPU Comparison: CUDA 12.6 NVRTC vs OpenCL vs wgpu (DX12/Vulkan) vs CPU.

Executed on Windows host where Quadro P2000 (SM 6.1, 4 GiB) + Intel UHD 630 + CUDA 12.6
+ OpenCL.dll + wgpu Vulkan/DX12 drivers are physically present.
Strictly standalone benchmark harness; NEVER imported by `amde.v7` shipping runtime.
"""

from __future__ import annotations

import ctypes
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

CUDA_KERNEL_SRC = r"""
extern "C" __global__ void adam_rollout_f32(
    int n,
    int steps,
    float lr,
    float beta1,
    float beta2,
    float eps,
    const float* __restrict__ x_init,
    const float* __restrict__ g_in,
    float* __restrict__ x_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = x_init[idx];
    float g = g_in[idx];
    float m = 0.0f;
    float v = 0.0f;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    for (int s = 0; s < steps; ++s) {
        float grad = g + 0.01f * x;
        m = beta1 * m + one_m_b1 * grad;
        v = beta2 * v + one_m_b2 * (grad * grad);
        float denom = sqrtf(fabsf(v) + eps) + eps;
        float d = m / denom;
        if (d < -10.0f) d = -10.0f;
        if (d > 10.0f) d = 10.0f;
        x -= lr * d;
    }
    x_out[idx] = x;
}
"""

OPENCL_KERNEL_SRC = r"""
__kernel void adam_rollout_f32(
    const int n,
    const int steps,
    const float lr,
    const float beta1,
    const float beta2,
    const float eps,
    __global const float* x_init,
    __global const float* g_in,
    __global float* x_out
) {
    int idx = get_global_id(0);
    if (idx >= n) return;
    float x = x_init[idx];
    float g = g_in[idx];
    float m = 0.0f;
    float v = 0.0f;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    for (int s = 0; s < steps; ++s) {
        float grad = g + 0.01f * x;
        m = beta1 * m + one_m_b1 * grad;
        v = beta2 * v + one_m_b2 * (grad * grad);
        float denom = sqrt(fabs(v) + eps) + eps;
        float d = clamp(m / denom, -10.0f, 10.0f);
        x -= lr * d;
    }
    x_out[idx] = x;
}
"""


def _cpu_ref_f32(x_init: np.ndarray, g_in: np.ndarray, steps: int = 60) -> tuple[float, np.ndarray]:
    t0 = time.perf_counter()
    x = x_init.copy()
    g = g_in
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    lr = np.float32(0.03)
    b1 = np.float32(0.9)
    b2 = np.float32(0.999)
    om1 = np.float32(1.0 - 0.9)
    om2 = np.float32(1.0 - 0.999)
    eps = np.float32(1e-8)
    for _ in range(steps):
        grad = g + np.float32(0.01) * x
        m = b1 * m + om1 * grad
        v = b2 * v + om2 * (grad * grad)
        d = np.clip(m / (np.sqrt(np.abs(v) + eps) + eps), -10.0, 10.0)
        x = x - lr * d
    return (time.perf_counter() - t0) * 1000.0, x


def benchmark_cuda_nvrtc(sizes_steps: list[tuple[int, int]], x_all: np.ndarray, g_all: np.ndarray, refs: dict[int, np.ndarray]) -> dict[str, Any]:
    nvrtc_path = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvrtc64_120_0.dll")
    nvcuda_path = Path(r"C:\Windows\System32\nvcuda.dll")
    if not nvrtc_path.exists() or not nvcuda_path.exists():
        return {"available": False, "error": f"Missing DLLs ({nvrtc_path}, {nvcuda_path})", "runs": []}

    nvrtc = ctypes.CDLL(str(nvrtc_path))
    cu = ctypes.CDLL(str(nvcuda_path))

    # Explicit 64-bit argtypes/restypes (critical on 64-bit Windows ctypes!)
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTX.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

    CUdeviceptr = ctypes.c_uint64
    cu.cuInit.argtypes = [ctypes.c_uint]
    cu.cuInit.restype = ctypes.c_int
    cu.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cu.cuDeviceGetCount.restype = ctypes.c_int
    cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cu.cuDeviceGet.restype = ctypes.c_int
    cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    cu.cuDeviceGetName.restype = ctypes.c_int
    cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    cu.cuCtxCreate_v2.restype = ctypes.c_int
    cu.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
    cu.cuCtxDestroy_v2.restype = ctypes.c_int
    cu.cuCtxSynchronize.argtypes = []
    cu.cuCtxSynchronize.restype = ctypes.c_int
    cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    cu.cuModuleLoadData.restype = ctypes.c_int
    cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    cu.cuModuleGetFunction.restype = ctypes.c_int
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(CUdeviceptr), ctypes.c_size_t]
    cu.cuMemAlloc_v2.restype = ctypes.c_int
    cu.cuMemFree_v2.argtypes = [CUdeviceptr]
    cu.cuMemFree_v2.restype = ctypes.c_int
    cu.cuMemcpyHtoD_v2.argtypes = [CUdeviceptr, ctypes.c_void_p, ctypes.c_size_t]
    cu.cuMemcpyHtoD_v2.restype = ctypes.c_int
    cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, CUdeviceptr, ctypes.c_size_t]
    cu.cuMemcpyDtoH_v2.restype = ctypes.c_int
    cu.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    cu.cuLaunchKernel.restype = ctypes.c_int

    try:
        rc = cu.cuInit(0)
        if rc != 0:
            return {"available": False, "error": f"cuInit failed rc={rc}", "runs": []}
        cnt = ctypes.c_int(0)
        cu.cuDeviceGetCount(ctypes.byref(cnt))
        if cnt.value <= 0:
            return {"available": False, "error": "No CUDA device detected", "runs": []}
        dev = ctypes.c_int(0)
        cu.cuDeviceGet(ctypes.byref(dev), 0)
        dname_buf = ctypes.create_string_buffer(256)
        cu.cuDeviceGetName(dname_buf, 256, dev)
        dev_name = dname_buf.value.decode("utf-8", errors="replace")

        ctx = ctypes.c_void_p()
        rc = cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
        if rc != 0:
            return {"available": False, "error": f"cuCtxCreate failed rc={rc}", "runs": []}

        # Compile CUDA C -> PTX for SM 6.1 (Pascal Quadro P2000)
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), CUDA_KERNEL_SRC.encode("utf-8"), b"adam_rollout.cu", 0, None, None)
        if rc != 0:
            cu.cuCtxDestroy_v2(ctx)
            return {"available": False, "error": f"nvrtcCreateProgram failed rc={rc}", "runs": []}
        opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_61")
        rc_comp = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if rc_comp != 0:
            log_sz = ctypes.c_size_t(0)
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            cu.cuCtxDestroy_v2(ctx)
            return {"available": False, "error": f"nvrtcCompileProgram rc={rc_comp}: {log_buf.value.decode()}", "runs": []}

        ptx_sz = ctypes.c_size_t(0)
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        mod = ctypes.c_void_p()
        rc = cu.cuModuleLoadData(ctypes.byref(mod), ptx_buf)
        if rc != 0:
            cu.cuCtxDestroy_v2(ctx)
            return {"available": False, "error": f"cuModuleLoadData failed rc={rc}", "runs": []}
        kern = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(kern), mod, b"adam_rollout_f32")
        if rc != 0:
            cu.cuCtxDestroy_v2(ctx)
            return {"available": False, "error": f"cuModuleGetFunction failed rc={rc}", "runs": []}

        runs: list[dict[str, Any]] = []
        for n, steps in sizes_steps:
            xi = np.ascontiguousarray(x_all[:n], dtype=np.float32)
            gi = np.ascontiguousarray(g_all[:n], dtype=np.float32)
            out = np.empty(n, dtype=np.float32)
            nbytes = n * 4

            d_x, d_g, d_o = CUdeviceptr(), CUdeviceptr(), CUdeviceptr()
            cu.cuMemAlloc_v2(ctypes.byref(d_x), nbytes)
            cu.cuMemAlloc_v2(ctypes.byref(d_g), nbytes)
            cu.cuMemAlloc_v2(ctypes.byref(d_o), nbytes)

            def _launch():
                cn = ctypes.c_int(n)
                csteps = ctypes.c_int(steps)
                clr = ctypes.c_float(0.03)
                cb1 = ctypes.c_float(0.9)
                cb2 = ctypes.c_float(0.999)
                ceps = ctypes.c_float(1e-8)
                cdx = CUdeviceptr(d_x.value)
                cdg = CUdeviceptr(d_g.value)
                cdo = CUdeviceptr(d_o.value)
                params = (ctypes.c_void_p * 9)(
                    ctypes.addressof(cn), ctypes.addressof(csteps),
                    ctypes.addressof(clr), ctypes.addressof(cb1), ctypes.addressof(cb2), ctypes.addressof(ceps),
                    ctypes.addressof(cdx), ctypes.addressof(cdg), ctypes.addressof(cdo),
                )
                grid = (n + 255) // 256
                rc_l = cu.cuLaunchKernel(kern, grid, 1, 1, 256, 1, 1, 0, None, params, None)
                if rc_l != 0:
                    raise RuntimeError(f"cuLaunchKernel rc={rc_l}")
                cu.cuCtxSynchronize()

            # Warmup once
            cu.cuMemcpyHtoD_v2(d_x, xi.ctypes.data_as(ctypes.c_void_p), nbytes)
            cu.cuMemcpyHtoD_v2(d_g, gi.ctypes.data_as(ctypes.c_void_p), nbytes)
            _launch()

            h2d_ms_l, kern_ms_l, d2h_ms_l, tot_ms_l = [], [], [], []
            for _ in range(5):
                t0 = time.perf_counter()
                cu.cuMemcpyHtoD_v2(d_x, xi.ctypes.data_as(ctypes.c_void_p), nbytes)
                cu.cuMemcpyHtoD_v2(d_g, gi.ctypes.data_as(ctypes.c_void_p), nbytes)
                t1 = time.perf_counter()
                _launch()
                t2 = time.perf_counter()
                cu.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), d_o, nbytes)
                t3 = time.perf_counter()
                h2d_ms_l.append((t1 - t0) * 1000.0)
                kern_ms_l.append((t2 - t1) * 1000.0)
                d2h_ms_l.append((t3 - t2) * 1000.0)
                tot_ms_l.append((t3 - t0) * 1000.0)

            max_diff = float(np.max(np.abs(out - refs[n])))
            cu.cuMemFree_v2(d_x)
            cu.cuMemFree_v2(d_g)
            cu.cuMemFree_v2(d_o)
            runs.append(
                {
                    "backend": "CUDA_12.6_NVRTC_DriverAPI",
                    "device": dev_name,
                    "elements": n,
                    "steps": steps,
                    "h2d_ms": round(float(statistics.median(h2d_ms_l)), 3),
                    "kernel_sync_ms": round(float(statistics.median(kern_ms_l)), 3),
                    "d2h_ms": round(float(statistics.median(d2h_ms_l)), 3),
                    "total_e2e_ms": round(float(statistics.median(tot_ms_l)), 3),
                    "max_abs_diff_vs_cpu_ref": max_diff,
                }
            )

        cu.cuCtxDestroy_v2(ctx)
        return {"available": True, "device": dev_name, "error": None, "runs": runs}
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}", "runs": []}


def benchmark_opencl(sizes_steps: list[tuple[int, int]], x_all: np.ndarray, g_all: np.ndarray, refs: dict[int, np.ndarray]) -> dict[str, Any]:
    ocl_path = Path(r"C:\Windows\System32\OpenCL.dll")
    if not ocl_path.exists():
        return {"available": False, "error": "OpenCL.dll missing", "runs": []}

    ocl = ctypes.CDLL(str(ocl_path))
    cl_int = ctypes.c_int
    cl_uint = ctypes.c_uint
    cl_ulong = ctypes.c_ulonglong
    cl_vp = ctypes.c_void_p

    ocl.clGetPlatformIDs.argtypes = [cl_uint, ctypes.POINTER(cl_vp), ctypes.POINTER(cl_uint)]
    ocl.clGetPlatformIDs.restype = cl_int
    ocl.clGetPlatformInfo.argtypes = [cl_vp, cl_uint, ctypes.c_size_t, cl_vp, ctypes.POINTER(ctypes.c_size_t)]
    ocl.clGetPlatformInfo.restype = cl_int
    ocl.clGetDeviceIDs.argtypes = [cl_vp, cl_ulong, cl_uint, ctypes.POINTER(cl_vp), ctypes.POINTER(cl_uint)]
    ocl.clGetDeviceIDs.restype = cl_int
    ocl.clGetDeviceInfo.argtypes = [cl_vp, cl_uint, ctypes.c_size_t, cl_vp, ctypes.POINTER(ctypes.c_size_t)]
    ocl.clGetDeviceInfo.restype = cl_int
    ocl.clCreateContext.argtypes = [cl_vp, cl_uint, ctypes.POINTER(cl_vp), cl_vp, cl_vp, ctypes.POINTER(cl_int)]
    ocl.clCreateContext.restype = cl_vp
    ocl.clCreateCommandQueue.argtypes = [cl_vp, cl_vp, cl_ulong, ctypes.POINTER(cl_int)]
    ocl.clCreateCommandQueue.restype = cl_vp
    ocl.clCreateProgramWithSource.argtypes = [cl_vp, cl_uint, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(cl_int)]
    ocl.clCreateProgramWithSource.restype = cl_vp
    ocl.clBuildProgram.argtypes = [cl_vp, cl_uint, ctypes.POINTER(cl_vp), ctypes.c_char_p, cl_vp, cl_vp]
    ocl.clBuildProgram.restype = cl_int
    ocl.clCreateKernel.argtypes = [cl_vp, ctypes.c_char_p, ctypes.POINTER(cl_int)]
    ocl.clCreateKernel.restype = cl_vp
    ocl.clCreateBuffer.argtypes = [cl_vp, cl_ulong, ctypes.c_size_t, cl_vp, ctypes.POINTER(cl_int)]
    ocl.clCreateBuffer.restype = cl_vp
    ocl.clEnqueueWriteBuffer.argtypes = [cl_vp, cl_vp, cl_uint, ctypes.c_size_t, ctypes.c_size_t, cl_vp, cl_uint, cl_vp, cl_vp]
    ocl.clEnqueueWriteBuffer.restype = cl_int
    ocl.clEnqueueReadBuffer.argtypes = [cl_vp, cl_vp, cl_uint, ctypes.c_size_t, ctypes.c_size_t, cl_vp, cl_uint, cl_vp, cl_vp]
    ocl.clEnqueueReadBuffer.restype = cl_int
    ocl.clSetKernelArg.argtypes = [cl_vp, cl_uint, ctypes.c_size_t, cl_vp]
    ocl.clSetKernelArg.restype = cl_int
    ocl.clEnqueueNDRangeKernel.argtypes = [cl_vp, cl_vp, cl_uint, cl_vp, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), cl_uint, cl_vp, cl_vp]
    ocl.clEnqueueNDRangeKernel.restype = cl_int
    ocl.clFinish.argtypes = [cl_vp]
    ocl.clFinish.restype = cl_int
    ocl.clReleaseMemObject.argtypes = [cl_vp]
    ocl.clReleaseMemObject.restype = cl_int
    ocl.clReleaseKernel.argtypes = [cl_vp]
    ocl.clReleaseKernel.restype = cl_int
    ocl.clReleaseProgram.argtypes = [cl_vp]
    ocl.clReleaseProgram.restype = cl_int
    ocl.clReleaseCommandQueue.argtypes = [cl_vp]
    ocl.clReleaseCommandQueue.restype = cl_int
    ocl.clReleaseContext.argtypes = [cl_vp]
    ocl.clReleaseContext.restype = cl_int

    try:
        nplat = cl_uint(0)
        ocl.clGetPlatformIDs(0, None, ctypes.byref(nplat))
        plats = (cl_vp * nplat.value)()
        ocl.clGetPlatformIDs(nplat.value, plats, None)
        buf = ctypes.create_string_buffer(256)
        runs: list[dict[str, Any]] = []
        src_bytes = OPENCL_KERNEL_SRC.encode("utf-8")

        for pidx in range(nplat.value):
            ocl.clGetPlatformInfo(plats[pidx], 0x0902, 256, buf, None)
            pname = buf.value.decode("utf-8", errors="replace")
            ndev = cl_uint(0)
            ocl.clGetDeviceIDs(plats[pidx], 0xFFFFFFFF, 0, None, ctypes.byref(ndev))
            if ndev.value == 0:
                continue
            devs = (cl_vp * ndev.value)()
            ocl.clGetDeviceIDs(plats[pidx], 0xFFFFFFFF, ndev.value, devs, None)
            dev = cl_vp(devs[0])
            ocl.clGetDeviceInfo(dev, 0x102B, 256, buf, None)
            dname = buf.value.decode("utf-8", errors="replace")

            err = cl_int(0)
            ctx = ocl.clCreateContext(None, 1, ctypes.byref(dev), None, None, ctypes.byref(err))
            queue = ocl.clCreateCommandQueue(ctx, dev, 0, ctypes.byref(err))
            c_src = (ctypes.c_char_p * 1)(src_bytes)
            c_len = (ctypes.c_size_t * 1)(len(src_bytes))
            prog = ocl.clCreateProgramWithSource(ctx, 1, c_src, c_len, ctypes.byref(err))
            rc_b = ocl.clBuildProgram(prog, 1, ctypes.byref(dev), b"", None, None)
            if rc_b != 0:
                runs.append({"backend": "OpenCL", "platform": pname, "device": dname, "error": f"clBuildProgram rc={rc_b}"})
                continue
            kern = ocl.clCreateKernel(prog, b"adam_rollout_f32", ctypes.byref(err))

            for n, steps in sizes_steps:
                xi = np.ascontiguousarray(x_all[:n], dtype=np.float32)
                gi = np.ascontiguousarray(g_all[:n], dtype=np.float32)
                out = np.empty(n, dtype=np.float32)
                nbytes = n * 4

                # CL_MEM_READ_ONLY = 4, CL_MEM_WRITE_ONLY = 2
                bx = cl_vp(ocl.clCreateBuffer(ctx, 4, nbytes, None, ctypes.byref(err)))
                bg = cl_vp(ocl.clCreateBuffer(ctx, 4, nbytes, None, ctypes.byref(err)))
                bo = cl_vp(ocl.clCreateBuffer(ctx, 2, nbytes, None, ctypes.byref(err)))

                def _launch_cl():
                    an = cl_int(n)
                    ast = cl_int(steps)
                    alr = ctypes.c_float(0.03)
                    ab1 = ctypes.c_float(0.9)
                    ab2 = ctypes.c_float(0.999)
                    aeps = ctypes.c_float(1e-8)
                    ocl.clSetKernelArg(kern, 0, ctypes.sizeof(cl_int), ctypes.byref(an))
                    ocl.clSetKernelArg(kern, 1, ctypes.sizeof(cl_int), ctypes.byref(ast))
                    ocl.clSetKernelArg(kern, 2, ctypes.sizeof(ctypes.c_float), ctypes.byref(alr))
                    ocl.clSetKernelArg(kern, 3, ctypes.sizeof(ctypes.c_float), ctypes.byref(ab1))
                    ocl.clSetKernelArg(kern, 4, ctypes.sizeof(ctypes.c_float), ctypes.byref(ab2))
                    ocl.clSetKernelArg(kern, 5, ctypes.sizeof(ctypes.c_float), ctypes.byref(aeps))
                    ocl.clSetKernelArg(kern, 6, ctypes.sizeof(cl_vp), ctypes.byref(bx))
                    ocl.clSetKernelArg(kern, 7, ctypes.sizeof(cl_vp), ctypes.byref(bg))
                    ocl.clSetKernelArg(kern, 8, ctypes.sizeof(cl_vp), ctypes.byref(bo))
                    gws = ctypes.c_size_t(((n + 255) // 256) * 256)
                    lws = ctypes.c_size_t(256)
                    rc_k = ocl.clEnqueueNDRangeKernel(queue, kern, 1, None, ctypes.byref(gws), ctypes.byref(lws), 0, None, None)
                    if rc_k != 0:
                        raise RuntimeError(f"clEnqueueNDRangeKernel rc={rc_k}")
                    ocl.clFinish(queue)

                # Warmup
                ocl.clEnqueueWriteBuffer(queue, bx, 1, 0, nbytes, xi.ctypes.data_as(cl_vp), 0, None, None)
                ocl.clEnqueueWriteBuffer(queue, bg, 1, 0, nbytes, gi.ctypes.data_as(cl_vp), 0, None, None)
                _launch_cl()

                h2d_l, k_l, d2h_l, tot_l = [], [], [], []
                for _ in range(5):
                    t0 = time.perf_counter()
                    ocl.clEnqueueWriteBuffer(queue, bx, 1, 0, nbytes, xi.ctypes.data_as(cl_vp), 0, None, None)
                    ocl.clEnqueueWriteBuffer(queue, bg, 1, 0, nbytes, gi.ctypes.data_as(cl_vp), 0, None, None)
                    ocl.clFinish(queue)
                    t1 = time.perf_counter()
                    _launch_cl()
                    t2 = time.perf_counter()
                    ocl.clEnqueueReadBuffer(queue, bo, 1, 0, nbytes, out.ctypes.data_as(cl_vp), 0, None, None)
                    t3 = time.perf_counter()
                    h2d_l.append((t1 - t0) * 1000.0)
                    k_l.append((t2 - t1) * 1000.0)
                    d2h_l.append((t3 - t2) * 1000.0)
                    tot_l.append((t3 - t0) * 1000.0)

                max_diff = float(np.max(np.abs(out - refs[n])))
                ocl.clReleaseMemObject(bx)
                ocl.clReleaseMemObject(bg)
                ocl.clReleaseMemObject(bo)
                runs.append(
                    {
                        "backend": "OpenCL",
                        "platform": pname,
                        "device": dname,
                        "elements": n,
                        "steps": steps,
                        "h2d_ms": round(float(statistics.median(h2d_l)), 3),
                        "kernel_sync_ms": round(float(statistics.median(k_l)), 3),
                        "d2h_ms": round(float(statistics.median(d2h_l)), 3),
                        "total_e2e_ms": round(float(statistics.median(tot_l)), 3),
                        "max_abs_diff_vs_cpu_ref": max_diff,
                    }
                )

            ocl.clReleaseKernel(kern)
            ocl.clReleaseProgram(prog)
            ocl.clReleaseCommandQueue(queue)
            ocl.clReleaseContext(ctx)

        return {"available": True, "error": None, "runs": runs}
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}", "runs": []}


def main() -> int:
    sizes_steps = [(65_536, 40), (524_288, 60), (2_097_152, 60)]
    max_n = 2_097_152
    x_all = np.array([((i % 251) - 125.0) * 0.01 for i in range(max_n)], dtype=np.float32)
    g_all = np.array([((i % 193) - 96.0) * 0.02 for i in range(max_n)], dtype=np.float32)

    refs: dict[int, np.ndarray] = {}
    numpy_cpu_f32: list[dict[str, Any]] = []
    for n, steps in sizes_steps:
        ms, ref = _cpu_ref_f32(x_all[:n], g_all[:n], steps=steps)
        refs[n] = ref
        numpy_cpu_f32.append({"elements": n, "steps": steps, "numpy_f32_ms": round(ms, 3)})

    cuda_rep = benchmark_cuda_nvrtc(sizes_steps, x_all, g_all, refs)
    ocl_rep = benchmark_opencl(sizes_steps, x_all, g_all, refs)

    wgpu_path = ROOT / "reports" / "v7" / "windows_concurrent_cpu_gpu_bench.json"
    wgpu_summary: dict[str, Any] = {}
    if wgpu_path.exists():
        wgpu_summary = json.loads(wgpu_path.read_text(encoding="utf-8"))

    report = {
        "schema_version": "amde.v7.gpu_cuda_vs_portable_v1",
        "workload": "f32_adam_rollout (grad = g + 0.01*x, clamp [-10,10], steps=40/60)",
        "numpy_cpu_f32_reference": numpy_cpu_f32,
        "cuda_12_6_nvrtc": cuda_rep,
        "opencl_physical": ocl_rep,
        "wgpu_dx12_vulkan_and_concurrent": wgpu_summary,
    }
    out = ROOT / "reports" / "v7" / "gpu_cuda_vs_portable_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print("CUDA runs:", len(cuda_rep.get("runs", [])), "err:", cuda_rep.get("error"))
    for r in cuda_rep.get("runs", []):
        print(" ", r)
    print("OpenCL runs:", len(ocl_rep.get("runs", [])), "err:", ocl_rep.get("error"))
    for r in ocl_rep.get("runs", []):
        print(" ", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
