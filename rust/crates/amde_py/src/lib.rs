//! Panic-isolated PyO3 ABI3 bindings for `amde.v7._amde_v7_native`.
//!
//! Strictly CUDA-free. Releases the Python GIL via `py.detach` on all native
//! compute paths and catches any Rust panic before crossing FFI back to CPython.

use amde_acr::{
    benchmark_concurrent_cpu_gpu, benchmark_gpu_adapter, detect_cpu_features, dispatch,
    enumerate_devices, AcrWorkloadSpec,
};
use amde_algir::{
    active_simd_isa, behavioral_probe_native, cpu_simd_available, evaluate_batch_rayon,
    evaluate_program_suite, extract_features_from_ir, get_or_create_rayon_pool,
    is_simd_isa_supported, rollout_single_task, step_vm_into, step_vm_into_isa, AlgIRError,
    CompiledProgram, IrProgramSpec, NativeTaskError, NativeTaskSpec, SimdIsa, VmWorkspace,
};
use amde_egraph::{
    canonicalize_batch_rayon, canonicalize_program, AlgIRProgramJson, MAX_BATCH_PROGRAMS,
};
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};

const MAX_PROGRAM_JSON_BYTES: usize = 64 * 1024;
const MAX_BATCH_JSON_BYTES: usize = 8 * 1024 * 1024;

fn check_json_size(json: &str, limit: usize, label: &str) -> PyResult<()> {
    if json.len() > limit {
        return Err(PyValueError::new_err(format!(
            "{label} JSON size {} exceeds {limit} bytes",
            json.len()
        )));
    }
    Ok(())
}

fn native_task_err_to_py(e: NativeTaskError) -> PyErr {
    match e {
        NativeTaskError::InvalidShape(_)
        | NativeTaskError::DimensionMismatch(_)
        | NativeTaskError::BufferLengthMismatch(_) => PyValueError::new_err(e.to_string()),
        NativeTaskError::SizeOverflow(_) => PyOverflowError::new_err(e.to_string()),
        NativeTaskError::UnsupportedLayout(_) => PyNotImplementedError::new_err(e.to_string()),
        NativeTaskError::InternalInvariant(_) => PyRuntimeError::new_err(e.to_string()),
    }
}

fn algir_err_to_py(e: AlgIRError) -> PyErr {
    match e {
        AlgIRError::Task(te) => native_task_err_to_py(te),
        AlgIRError::InvalidBytecode(_) | AlgIRError::Divergence(_) => {
            PyValueError::new_err(e.to_string())
        }
    }
}

fn guard_panic<T, F>(f: F) -> PyResult<T>
where
    F: FnOnce() -> PyResult<T>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(_) => Err(PyRuntimeError::new_err(
            "Native Rust kernel caught panic safely",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_compiled(
    code_bytes: &[u8],
    n_m: usize,
    n_v: usize,
    n_d: usize,
    m_reg: usize,
    v_reg: usize,
    d_reg: usize,
    m_is_vec: bool,
    v_is_vec: bool,
    d_is_vec: bool,
    n_regs: usize,
) -> PyResult<CompiledProgram> {
    CompiledProgram::from_code_bytes(
        code_bytes, n_m, n_v, n_d, m_reg, v_reg, d_reg, m_is_vec, v_is_vec, d_is_vec, n_regs,
    )
    .map_err(algir_err_to_py)
}

#[pyfunction]
fn runtime_info_json(py: Python<'_>) -> PyResult<String> {
    guard_panic(|| {
        let (cpu, devices, supported_simd, active_isa, simd_avail) = py.detach(|| {
            let cpu = detect_cpu_features();
            let devices = enumerate_devices();
            let supported_simd: Vec<&'static str> = [
                if is_simd_isa_supported(SimdIsa::Scalar) {
                    Some("scalar")
                } else {
                    None
                },
                if is_simd_isa_supported(SimdIsa::Sse42) {
                    Some("sse4.2")
                } else {
                    None
                },
                if is_simd_isa_supported(SimdIsa::Avx2Fma) {
                    Some("avx2+fma")
                } else {
                    None
                },
                if is_simd_isa_supported(SimdIsa::Avx512f) {
                    Some("avx512f")
                } else {
                    None
                },
                if is_simd_isa_supported(SimdIsa::Neon) {
                    Some("neon")
                } else {
                    None
                },
            ]
            .into_iter()
            .flatten()
            .collect();
            (
                cpu,
                devices,
                supported_simd,
                active_simd_isa().as_str(),
                cpu_simd_available(),
            )
        });
        let payload = serde_json::json!({
            "native_rust": true,
            "cuda_used": false,
            "cpu_simd_avx2": simd_avail,
            "active_simd_isa": active_isa,
            "supported_simd_isas": supported_simd,
            "cpu_features": cpu,
            "wgpu_devices": devices,
            "gpu_feature_compiled": cfg!(feature = "gpu-wgpu"),
        });
        serde_json::to_string(&payload).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn acr_dispatch_json(py: Python<'_>, spec_json: &str) -> PyResult<String> {
    guard_panic(|| {
        let spec: AcrWorkloadSpec =
            serde_json::from_str(spec_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dec = py.detach(move || dispatch(&spec));
        serde_json::to_string(&dec).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn acr_gpu_benchmark_json(
    py: Python<'_>,
    adapter_index: Option<usize>,
    elements: usize,
    steps: usize,
) -> PyResult<String> {
    guard_panic(|| {
        let rep = py.detach(move || benchmark_gpu_adapter(adapter_index, elements, steps));
        serde_json::to_string(&rep).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn acr_concurrent_benchmark_json(
    py: Python<'_>,
    adapter_index: Option<usize>,
    elements: usize,
    steps: usize,
    gpu_fraction: f64,
    cpu_threads: usize,
) -> PyResult<String> {
    guard_panic(|| {
        let rep = py.detach(move || {
            benchmark_concurrent_cpu_gpu(adapter_index, elements, steps, gpu_fraction, cpu_threads)
        });
        serde_json::to_string(&rep).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

fn parse_simd_isa(name: &str) -> PyResult<SimdIsa> {
    match name.to_ascii_lowercase().as_str() {
        "scalar" => Ok(SimdIsa::Scalar),
        "sse4.2" | "sse42" => Ok(SimdIsa::Sse42),
        "avx2" | "avx2+fma" | "avx2_fma" => Ok(SimdIsa::Avx2Fma),
        "avx512" | "avx512f" => Ok(SimdIsa::Avx512f),
        "neon" => Ok(SimdIsa::Neon),
        other => Err(PyValueError::new_err(format!("Unknown SIMD ISA: {other}"))),
    }
}

/// Pre-compiled reusable AlgIR executor holding cached bytecode and workspace buffers.
/// Enables allocation-free, memory-safe PyByteArray zero-copy stepping under abi3-py310.
#[pyclass]
pub struct NativeAlgirProgram {
    prog: CompiledProgram,
    ws: VmWorkspace,
    scratch_in: Vec<Vec<f64>>,
    scratch_out: [Vec<f64>; 4],
}

#[pymethods]
impl NativeAlgirProgram {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        code_bytes: &[u8],
        n_m: usize,
        n_v: usize,
        n_d: usize,
        m_reg: usize,
        v_reg: usize,
        d_reg: usize,
        m_is_vec: bool,
        v_is_vec: bool,
        d_is_vec: bool,
        n_regs: usize,
        initial_dim: usize,
    ) -> PyResult<Self> {
        let prog = build_compiled(
            code_bytes, n_m, n_v, n_d, m_reg, v_reg, d_reg, m_is_vec, v_is_vec, d_is_vec, n_regs,
        )?;
        let ws =
            VmWorkspace::try_new(initial_dim.max(1), prog.n_regs).map_err(native_task_err_to_py)?;
        Ok(Self {
            prog,
            ws,
            scratch_in: vec![Vec::new(); 6],
            scratch_out: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_bytearray_into(
        &mut self,
        g_ba: &Bound<'_, PyByteArray>,
        x_ba: &Bound<'_, PyByteArray>,
        m_ba: &Bound<'_, PyByteArray>,
        v_ba: &Bound<'_, PyByteArray>,
        pg_ba: &Bound<'_, PyByteArray>,
        px_ba: &Bound<'_, PyByteArray>,
        ox_ba: &Bound<'_, PyByteArray>,
        om_ba: &Bound<'_, PyByteArray>,
        ov_ba: &Bound<'_, PyByteArray>,
        od_ba: &Bound<'_, PyByteArray>,
        t_val: f64,
        lr: f64,
        use_simd: bool,
        forced_isa: Option<&str>,
    ) -> PyResult<()> {
        // Note: PyO3 enforces exclusive `&mut self` borrowing via PyRefMut (preventing
        // concurrent re-entry on the same instance across Python threads), and the GIL is
        // intentionally held continuously across zero-copy PyByteArray borrows with zero
        // Python callbacks or buffer resizing. Wrap in `guard_panic` strictly as a last-resort
        // FFI abort guard (all validation errors are returned as typed PyResult errors).
        guard_panic(|| {
            let isa = if let Some(name) = forced_isa {
                Some(parse_simd_isa(name)?)
            } else {
                Some(if use_simd {
                    active_simd_isa()
                } else {
                    SimdIsa::Scalar
                })
            };

            // Check distinct PyObject* identity for output buffers vs each other and all inputs (zero aliasing UB).
            let in_ptrs = [
                g_ba.as_ptr(),
                x_ba.as_ptr(),
                m_ba.as_ptr(),
                v_ba.as_ptr(),
                pg_ba.as_ptr(),
                px_ba.as_ptr(),
            ];
            let out_ptrs = [
                ox_ba.as_ptr(),
                om_ba.as_ptr(),
                ov_ba.as_ptr(),
                od_ba.as_ptr(),
            ];
            for (i, &optr) in out_ptrs.iter().enumerate() {
                for (j, &optr2) in out_ptrs.iter().enumerate() {
                    if i != j && optr == optr2 {
                        return Err(PyValueError::new_err(
                            "Output bytearrays must be distinct objects",
                        ));
                    }
                }
                if in_ptrs.contains(&optr) {
                    return Err(PyValueError::new_err(
                        "Output bytearrays must not alias input bytearrays",
                    ));
                }
            }

            // GIL is held continuously across these slice borrows with zero Python callbacks or resizing.
            let (gb, xb, mb, vb, pgb, pxb) = unsafe {
                (
                    g_ba.as_bytes(),
                    x_ba.as_bytes(),
                    m_ba.as_bytes(),
                    v_ba.as_bytes(),
                    pg_ba.as_bytes(),
                    px_ba.as_bytes(),
                )
            };
            let n_bytes = xb.len();
            if n_bytes == 0 || n_bytes % 8 != 0 {
                return Err(PyValueError::new_err(
                    "bytearray byte length must be positive multiple of 8",
                ));
            }
            let dim = n_bytes / 8;
            if gb.len() != n_bytes
                || mb.len() != n_bytes
                || vb.len() != n_bytes
                || pgb.len() != n_bytes
                || pxb.len() != n_bytes
            {
                return Err(PyValueError::new_err(
                    "Input bytearray lengths do not match",
                ));
            }

            let (oxb, omb, ovb, odb) = unsafe {
                (
                    ox_ba.as_bytes_mut(),
                    om_ba.as_bytes_mut(),
                    ov_ba.as_bytes_mut(),
                    od_ba.as_bytes_mut(),
                )
            };
            if oxb.len() != n_bytes
                || omb.len() != n_bytes
                || ovb.len() != n_bytes
                || odb.len() != n_bytes
            {
                return Err(PyValueError::new_err(
                    "Output bytearray lengths do not match",
                ));
            }

            let in_bytes = [gb, xb, mb, vb, pgb, pxb];
            let all_aligned_in = in_bytes
                .iter()
                .all(|s| (s.as_ptr() as usize) % std::mem::align_of::<f64>() == 0);
            let out_aligned = (oxb.as_ptr() as usize) % std::mem::align_of::<f64>() == 0
                && (omb.as_ptr() as usize) % std::mem::align_of::<f64>() == 0
                && (ovb.as_ptr() as usize) % std::mem::align_of::<f64>() == 0
                && (odb.as_ptr() as usize) % std::mem::align_of::<f64>() == 0;

            let copy_bytes_to_f64 = |src: &[u8], dst: &mut Vec<f64>| {
                if dst.len() != dim {
                    dst.resize(dim, 0.0);
                }
                for (d_elem, chunk) in dst.iter_mut().zip(src.chunks_exact(8)) {
                    *d_elem = f64::from_le_bytes(chunk.try_into().unwrap());
                }
            };

            let (gs, xs, ms, vs, pgs, pxs): (&[f64], &[f64], &[f64], &[f64], &[f64], &[f64]) =
                if all_aligned_in {
                    unsafe {
                        (
                            std::slice::from_raw_parts(gb.as_ptr().cast::<f64>(), dim),
                            std::slice::from_raw_parts(xb.as_ptr().cast::<f64>(), dim),
                            std::slice::from_raw_parts(mb.as_ptr().cast::<f64>(), dim),
                            std::slice::from_raw_parts(vb.as_ptr().cast::<f64>(), dim),
                            std::slice::from_raw_parts(pgb.as_ptr().cast::<f64>(), dim),
                            std::slice::from_raw_parts(pxb.as_ptr().cast::<f64>(), dim),
                        )
                    }
                } else {
                    for (slot, src) in self.scratch_in.iter_mut().zip(in_bytes.iter()) {
                        copy_bytes_to_f64(src, slot);
                    }
                    (
                        &self.scratch_in[0],
                        &self.scratch_in[1],
                        &self.scratch_in[2],
                        &self.scratch_in[3],
                        &self.scratch_in[4],
                        &self.scratch_in[5],
                    )
                };

            if out_aligned {
                let (oxs, oms, ovs, ods) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(oxb.as_mut_ptr().cast::<f64>(), dim),
                        std::slice::from_raw_parts_mut(omb.as_mut_ptr().cast::<f64>(), dim),
                        std::slice::from_raw_parts_mut(ovb.as_mut_ptr().cast::<f64>(), dim),
                        std::slice::from_raw_parts_mut(odb.as_mut_ptr().cast::<f64>(), dim),
                    )
                };
                step_vm_into_isa(
                    &self.prog,
                    &mut self.ws,
                    gs,
                    xs,
                    ms,
                    vs,
                    pgs,
                    pxs,
                    t_val,
                    lr,
                    oxs,
                    oms,
                    ovs,
                    ods,
                    isa,
                )
                .map_err(algir_err_to_py)
            } else {
                for slot in self.scratch_out.iter_mut() {
                    if slot.len() != dim {
                        slot.resize(dim, 0.0);
                    }
                }
                let [ref mut s0, ref mut s1, ref mut s2, ref mut s3] = self.scratch_out;
                step_vm_into_isa(
                    &self.prog,
                    &mut self.ws,
                    gs,
                    xs,
                    ms,
                    vs,
                    pgs,
                    pxs,
                    t_val,
                    lr,
                    s0,
                    s1,
                    s2,
                    s3,
                    isa,
                )
                .map_err(algir_err_to_py)?;
                for (dst_b, src_f) in [oxb, omb, ovb, odb]
                    .into_iter()
                    .zip(self.scratch_out.iter())
                {
                    for (chunk, &val) in dst_b.chunks_exact_mut(8).zip(src_f.iter()) {
                        chunk.copy_from_slice(&val.to_le_bytes());
                    }
                }
                Ok(())
            }
        })
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn algir_step(
    py: Python<'_>,
    code_bytes: &[u8],
    n_m: usize,
    n_v: usize,
    n_d: usize,
    m_reg: usize,
    v_reg: usize,
    d_reg: usize,
    m_is_vec: bool,
    v_is_vec: bool,
    d_is_vec: bool,
    n_regs: usize,
    g: Vec<f64>,
    x: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
    pg: Vec<f64>,
    px: Vec<f64>,
    t_val: f64,
    lr: f64,
    use_simd: bool,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    guard_panic(|| {
        let prog = build_compiled(
            code_bytes, n_m, n_v, n_d, m_reg, v_reg, d_reg, m_is_vec, v_is_vec, d_is_vec, n_regs,
        )?;
        let dim = x.len();
        let res = py.detach(move || {
            let mut ws = VmWorkspace::try_new(dim, prog.n_regs).map_err(AlgIRError::Task)?;
            let mut ox = vec![0.0f64; dim];
            let mut om = vec![0.0f64; dim];
            let mut ov = vec![0.0f64; dim];
            let mut od = vec![0.0f64; dim];
            step_vm_into(
                &prog, &mut ws, &g, &x, &m, &v, &pg, &px, t_val, lr, &mut ox, &mut om, &mut ov,
                &mut od, use_simd,
            )?;
            Ok::<_, amde_algir::AlgIRError>((ox, om, ov, od))
        });
        res.map_err(algir_err_to_py)
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn eval_task_suite_json(
    py: Python<'_>,
    code_bytes: &[u8],
    n_m: usize,
    n_v: usize,
    n_d: usize,
    m_reg: usize,
    v_reg: usize,
    d_reg: usize,
    m_is_vec: bool,
    v_is_vec: bool,
    d_is_vec: bool,
    n_regs: usize,
    tasks_json: &str,
    lrs: Vec<f64>,
    max_steps_override: Option<usize>,
    use_simd: bool,
) -> PyResult<String> {
    guard_panic(|| {
        let prog = build_compiled(
            code_bytes, n_m, n_v, n_d, m_reg, v_reg, d_reg, m_is_vec, v_is_vec, d_is_vec, n_regs,
        )?;
        let tasks: Vec<NativeTaskSpec> =
            serde_json::from_str(tasks_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out = py
            .detach(move || {
                evaluate_program_suite(&prog, &tasks, &lrs, max_steps_override, use_simd)
            })
            .map_err(native_task_err_to_py)?;
        serde_json::to_string(&out).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn eval_batch_rayon_json(
    py: Python<'_>,
    programs: Vec<(
        Vec<u8>,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        bool,
        bool,
        bool,
        usize,
    )>,
    tasks_json: &str,
    lrs: Vec<f64>,
    max_steps_override: Option<usize>,
    workers: usize,
    use_simd: bool,
) -> PyResult<String> {
    guard_panic(|| {
        let mut compiled = Vec::with_capacity(programs.len());
        for (cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr) in programs {
            compiled.push(build_compiled(&cb, nm, nv, nd, mr, vr, dr, mv, vv, dv, nr)?);
        }
        let tasks: Vec<NativeTaskSpec> =
            serde_json::from_str(tasks_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let res = py
            .detach(move || {
                evaluate_batch_rayon(
                    &compiled,
                    &tasks,
                    &lrs,
                    max_steps_override,
                    workers,
                    use_simd,
                )
            })
            .map_err(algir_err_to_py)?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rollout_single_task_json(
    py: Python<'_>,
    code_bytes: &[u8],
    n_m: usize,
    n_v: usize,
    n_d: usize,
    m_reg: usize,
    v_reg: usize,
    d_reg: usize,
    m_is_vec: bool,
    v_is_vec: bool,
    d_is_vec: bool,
    n_regs: usize,
    task_json: &str,
    lr: f64,
    max_steps_override: Option<usize>,
    use_simd: bool,
) -> PyResult<String> {
    guard_panic(|| {
        let prog = build_compiled(
            code_bytes, n_m, n_v, n_d, m_reg, v_reg, d_reg, m_is_vec, v_is_vec, d_is_vec, n_regs,
        )?;
        let task: NativeTaskSpec =
            serde_json::from_str(task_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out = py
            .detach(move || rollout_single_task(&prog, &task, lr, max_steps_override, use_simd))
            .map_err(native_task_err_to_py)?;
        serde_json::to_string(&out).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn behavioral_probe_json(
    py: Python<'_>,
    code_bytes: &[u8],
    n_m: usize,
    n_v: usize,
    n_d: usize,
    m_reg: usize,
    v_reg: usize,
    d_reg: usize,
    m_is_vec: bool,
    v_is_vec: bool,
    d_is_vec: bool,
    n_regs: usize,
    total_nodes: usize,
    init_x: Vec<f64>,
    small_grads: Vec<Vec<f64>>,
    aniso_grads: Vec<Vec<f64>>,
    osc_grads: Vec<Vec<f64>>,
    sym_grad: Vec<f64>,
    check_scale_invariance: bool,
) -> PyResult<String> {
    guard_panic(|| {
        let prog = build_compiled(
            code_bytes, n_m, n_v, n_d, m_reg, v_reg, d_reg, m_is_vec, v_is_vec, d_is_vec, n_regs,
        )?;
        let out = py.detach(move || {
            behavioral_probe_native(
                &prog,
                total_nodes,
                &init_x,
                &small_grads,
                &aniso_grads,
                &osc_grads,
                &sym_grad,
                check_scale_invariance,
            )
        });
        serde_json::to_string(&out).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn egraph_canonicalize_program_json(
    py: Python<'_>,
    prog_json: &str,
    max_iters: usize,
    max_eclasses: usize,
) -> PyResult<(String, String)> {
    guard_panic(|| {
        check_json_size(prog_json, MAX_PROGRAM_JSON_BYTES, "program")?;
        let prog: AlgIRProgramJson =
            serde_json::from_str(prog_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (canon, hash) = py
            .detach(move || canonicalize_program(&prog, max_iters, max_eclasses))
            .map_err(PyValueError::new_err)?;
        let canon_str =
            serde_json::to_string(&canon).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((canon_str, hash))
    })
}

#[pyfunction]
fn egraph_canonicalize_batch_json(
    py: Python<'_>,
    progs_json: &str,
    max_iters: usize,
    max_eclasses: usize,
) -> PyResult<Vec<(String, String)>> {
    guard_panic(|| {
        check_json_size(progs_json, MAX_BATCH_JSON_BYTES, "program batch")?;
        let progs: Vec<AlgIRProgramJson> =
            serde_json::from_str(progs_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if progs.len() > MAX_BATCH_PROGRAMS {
            return Err(PyValueError::new_err(format!(
                "program batch size {} exceeds {MAX_BATCH_PROGRAMS}",
                progs.len()
            )));
        }
        let results = py
            .detach(move || canonicalize_batch_rayon(&progs, max_iters, max_eclasses))
            .map_err(PyValueError::new_err)?;
        results
            .into_iter()
            .map(|(p, h)| {
                serde_json::to_string(&p)
                    .map(|s| (s, h))
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            })
            .collect()
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn algir_step_raw<'py>(
    py: Python<'py>,
    code_bytes: &[u8],
    n_m: usize,
    n_v: usize,
    n_d: usize,
    m_reg: usize,
    v_reg: usize,
    d_reg: usize,
    m_is_vec: bool,
    v_is_vec: bool,
    d_is_vec: bool,
    n_regs: usize,
    g_raw: &[u8],
    x_raw: &[u8],
    m_raw: &[u8],
    v_raw: &[u8],
    pg_raw: &[u8],
    px_raw: &[u8],
    t_val: f64,
    lr: f64,
    use_simd: bool,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
)> {
    guard_panic(|| {
        if x_raw.is_empty() || x_raw.len() % 8 != 0 {
            return Err(PyValueError::new_err(
                "x_raw must be non-empty multiple of 8 bytes",
            ));
        }
        let dim = x_raw.len() / 8;
        let to_f64 = |b: &[u8]| -> PyResult<Vec<f64>> {
            if b.len() != dim * 8 {
                return Err(PyValueError::new_err("mismatched f64 buffer byte lengths"));
            }
            Ok(b.chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        let g = to_f64(g_raw)?;
        let x = to_f64(x_raw)?;
        let m = to_f64(m_raw)?;
        let v = to_f64(v_raw)?;
        let pg = to_f64(pg_raw)?;
        let px = to_f64(px_raw)?;
        let prog = build_compiled(
            code_bytes, n_m, n_v, n_d, m_reg, v_reg, d_reg, m_is_vec, v_is_vec, d_is_vec, n_regs,
        )?;
        let (ox, om, ov, od) = py
            .detach(move || {
                let mut ws = VmWorkspace::try_new(dim, prog.n_regs).map_err(AlgIRError::Task)?;
                let mut ox = vec![0.0f64; dim];
                let mut om = vec![0.0f64; dim];
                let mut ov = vec![0.0f64; dim];
                let mut od = vec![0.0f64; dim];
                step_vm_into(
                    &prog, &mut ws, &g, &x, &m, &v, &pg, &px, t_val, lr, &mut ox, &mut om, &mut ov,
                    &mut od, use_simd,
                )?;
                Ok::<_, amde_algir::AlgIRError>((ox, om, ov, od))
            })
            .map_err(algir_err_to_py)?;
        let to_bytes = |vec_val: Vec<f64>| -> Bound<'py, PyBytes> {
            let mut buf = Vec::with_capacity(vec_val.len() * 8);
            for val in vec_val {
                buf.extend_from_slice(&val.to_le_bytes());
            }
            PyBytes::new(py, &buf)
        };
        Ok((to_bytes(ox), to_bytes(om), to_bytes(ov), to_bytes(od)))
    })
}

#[derive(serde::Serialize)]
struct ScreenedCandidate {
    orig_idx: usize,
    canonical_json: String,
    egraph_hash: String,
    behavioral_hash: String,
    descriptor: [f64; 4],
    scale_stability: f64,
    horizon_stability: f64,
    aniso_equalization: f64,
    features: [f64; 18],
    total_nodes: usize,
}

#[derive(serde::Serialize)]
struct ScreenBatchReport {
    survivors: Vec<ScreenedCandidate>,
    algebraic_dups: usize,
    probe_failures: usize,
    scale_probe_rejections: usize,
    behavioral_dups: usize,
}

enum ScreenOutcome {
    AlgebraicDup,
    ProbeFail(bool), // true if Scale100x*
    BehavioralDup,
    Valid(ScreenedCandidate),
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn screen_candidates_batch_json(
    py: Python<'_>,
    progs_json: &str,
    init_x: Vec<f64>,
    small_grads: Vec<Vec<f64>>,
    aniso_grads: Vec<Vec<f64>>,
    osc_grads: Vec<Vec<f64>>,
    sym_grad: Vec<f64>,
    seen_egraph: Vec<String>,
    seen_behavioral: Vec<String>,
    check_scale_invariance: bool,
    max_iters: usize,
    max_eclasses: usize,
    workers: usize,
) -> PyResult<String> {
    guard_panic(|| {
        check_json_size(progs_json, MAX_BATCH_JSON_BYTES, "screening batch")?;
        let progs: Vec<AlgIRProgramJson> =
            serde_json::from_str(progs_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if progs.len() > MAX_BATCH_PROGRAMS {
            return Err(PyValueError::new_err(format!(
                "program batch size {} exceeds {MAX_BATCH_PROGRAMS}",
                progs.len()
            )));
        }
        let seen_eh: HashSet<String> = seen_egraph.into_iter().collect();
        let seen_bh: HashSet<String> = seen_behavioral.into_iter().collect();
        let report = py
            .detach(move || -> Result<ScreenBatchReport, String> {
                let pool = get_or_create_rayon_pool(workers.max(1).min(progs.len().max(1)))
                    .map_err(|e| format!("Rayon pool init failed: {e}"))?;
                let outcomes: Vec<ScreenOutcome> = pool.install(|| {
                    progs
                        .par_iter()
                        .enumerate()
                        .map(|(idx, p)| {
                            let (canon, e_hash) =
                                match canonicalize_program(p, max_iters, max_eclasses) {
                                    Ok(canonical) => canonical,
                                    Err(_) => return ScreenOutcome::ProbeFail(false),
                                };
                            if seen_eh.contains(&e_hash) {
                                return ScreenOutcome::AlgebraicDup;
                            }
                            let canon_json = match serde_json::to_string(&canon) {
                                Ok(s) => s,
                                Err(_) => return ScreenOutcome::ProbeFail(false),
                            };
                            let spec: IrProgramSpec = match serde_json::from_str(&canon_json) {
                                Ok(s) => s,
                                Err(_) => return ScreenOutcome::ProbeFail(false),
                            };
                            let compiled = match CompiledProgram::from_ir_program(&spec) {
                                Ok(c) => c,
                                Err(_) => return ScreenOutcome::ProbeFail(false),
                            };
                            let total_nodes = spec.total_nodes();
                            let pr = behavioral_probe_native(
                                &compiled,
                                total_nodes,
                                &init_x,
                                &small_grads,
                                &aniso_grads,
                                &osc_grads,
                                &sym_grad,
                                check_scale_invariance,
                            );
                            if !pr.valid {
                                let is_scale = pr
                                    .failure_reason
                                    .as_deref()
                                    .map(|r| r.starts_with("Scale100x"))
                                    .unwrap_or(false);
                                return ScreenOutcome::ProbeFail(is_scale);
                            }
                            if seen_bh.contains(&pr.behavioral_hash) {
                                return ScreenOutcome::BehavioralDup;
                            }
                            let features = extract_features_from_ir(&spec, &pr);
                            ScreenOutcome::Valid(ScreenedCandidate {
                                orig_idx: idx,
                                canonical_json: canon_json,
                                egraph_hash: e_hash,
                                behavioral_hash: pr.behavioral_hash,
                                descriptor: pr.descriptor,
                                scale_stability: pr.scale_stability,
                                horizon_stability: pr.horizon_stability,
                                aniso_equalization: pr.aniso_equalization,
                                features,
                                total_nodes,
                            })
                        })
                        .collect()
                });

                // Deterministic in-order deduplication across the batch
                let mut batch_eh: HashSet<String> = HashSet::new();
                let mut batch_bh: HashSet<String> = HashSet::new();
                let mut survivors = Vec::new();
                let mut algebraic_dups = 0usize;
                let mut probe_failures = 0usize;
                let mut scale_probe_rejections = 0usize;
                let mut behavioral_dups = 0usize;

                for out in outcomes {
                    match out {
                        ScreenOutcome::AlgebraicDup => algebraic_dups += 1,
                        ScreenOutcome::ProbeFail(is_scale) => {
                            probe_failures += 1;
                            if is_scale {
                                scale_probe_rejections += 1;
                            }
                        }
                        ScreenOutcome::BehavioralDup => behavioral_dups += 1,
                        ScreenOutcome::Valid(cand) => {
                            if !batch_eh.insert(cand.egraph_hash.clone()) {
                                algebraic_dups += 1;
                                continue;
                            }
                            if !batch_bh.insert(cand.behavioral_hash.clone()) {
                                behavioral_dups += 1;
                                continue;
                            }
                            survivors.push(cand);
                        }
                    }
                }

                Ok(ScreenBatchReport {
                    survivors,
                    algebraic_dups,
                    probe_failures,
                    scale_probe_rejections,
                    behavioral_dups,
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        serde_json::to_string(&report).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn eval_programs_json_batch(
    py: Python<'_>,
    canon_progs_json: Vec<String>,
    tasks_json: &str,
    lrs: Vec<f64>,
    max_steps_override: Option<usize>,
    workers: usize,
    use_simd: bool,
) -> PyResult<String> {
    guard_panic(|| {
        let mut compiled = Vec::with_capacity(canon_progs_json.len());
        for s in &canon_progs_json {
            let spec: IrProgramSpec =
                serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?;
            compiled.push(
                CompiledProgram::from_ir_program(&spec)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            );
        }
        let tasks: Vec<NativeTaskSpec> =
            serde_json::from_str(tasks_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let res = py
            .detach(move || {
                evaluate_batch_rayon(
                    &compiled,
                    &tasks,
                    &lrs,
                    max_steps_override,
                    workers,
                    use_simd,
                )
            })
            .map_err(algir_err_to_py)?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

struct SyncSlicePtr<T>(*const T, usize);
unsafe impl<T: Sync> Send for SyncSlicePtr<T> {}
impl<T> SyncSlicePtr<T> {
    #[inline]
    unsafe fn as_slice(&self) -> &[T] {
        std::slice::from_raw_parts(self.0, self.1)
    }
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn canon_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else if v.is_nan() {
        0x7ff8_0000_0000_0000_u64
    } else {
        v.to_bits()
    }
}

#[inline(always)]
fn hash_row_f64(row: &[f64]) -> u128 {
    let mut h1: u64 = 0x243f_6a88_85a3_08d3 ^ (row.len() as u64);
    let mut h2: u64 = 0x1319_8a2e_0370_7344 ^ ((row.len() as u64).rotate_left(32));
    for &v in row {
        let bits = canon_f64_bits(v);
        h1 = h1.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bits;
        h2 = h2.rotate_left(29).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ mix64(bits);
    }
    ((mix64(h1) as u128) << 64) | (mix64(h2) as u128)
}

#[inline(always)]
fn hash_row_u64(row: &[u64]) -> u128 {
    let mut h1: u64 = 0x243f_6a88_85a3_08d3 ^ (row.len() as u64);
    let mut h2: u64 = 0x1319_8a2e_0370_7344 ^ ((row.len() as u64).rotate_left(32));
    for &bits in row {
        h1 = h1.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bits;
        h2 = h2.rotate_left(29).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ mix64(bits);
    }
    ((mix64(h1) as u128) << 64) | (mix64(h2) as u128)
}

#[inline]
fn rows_equal_f64(a: &[f64], b: &[f64]) -> bool {
    a.iter()
        .zip(b.iter())
        .all(|(&x, &y)| canon_f64_bits(x) == canon_f64_bits(y))
}

fn prepare_2d_numpy<'py, T>(
    py: Python<'py>,
    arr: &Bound<'py, PyAny>,
    expected_dtype: &str,
) -> PyResult<(Bound<'py, PyModule>, Bound<'py, PyAny>, usize, usize, usize)> {
    let np = py.import("numpy")?;
    let ndim: usize = arr
        .getattr("ndim")
        .map_err(|_| PyValueError::new_err("Input must be a 2D numpy.ndarray"))?
        .extract()?;
    if ndim != 2 {
        return Err(PyValueError::new_err(format!(
            "Expected 2D array, got ndim={ndim}"
        )));
    }
    let dtype_obj = arr.getattr("dtype")?;
    let dtype_name: String = dtype_obj.getattr("name")?.extract()?;
    if dtype_name != expected_dtype {
        return Err(PyValueError::new_err(format!(
            "Expected dtype={expected_dtype}, got {dtype_name}"
        )));
    }
    let shape: (usize, usize) = arr.getattr("shape")?.extract()?;
    let (n_samples, n_cols) = shape;
    if n_samples == 0 || n_cols == 0 {
        return Ok((np, arr.clone(), n_samples, n_cols, 0));
    }

    let c_contig: bool = arr.getattr("flags")?.getattr("c_contiguous")?.extract()?;
    let byteorder: String = dtype_obj.getattr("byteorder")?.extract()?;
    let native_order = byteorder == "=" || byteorder == "|";

    let mut owner = if c_contig && native_order {
        arr.clone()
    } else {
        np.call_method1("ascontiguousarray", (arr, expected_dtype))?
    };

    let iface = owner.getattr("__array_interface__")?;
    let (mut data_ptr, _ro): (usize, bool) = iface.get_item("data")?.extract()?;
    if data_ptr == 0 || data_ptr % std::mem::align_of::<T>() != 0 {
        owner = owner.call_method0("copy")?;
        let iface2 = owner.getattr("__array_interface__")?;
        let (ptr2, _): (usize, bool) = iface2.get_item("data")?.extract()?;
        if ptr2 == 0 || ptr2 % std::mem::align_of::<T>() != 0 {
            return Err(PyRuntimeError::new_err(
                "Failed to obtain aligned contiguous numpy buffer",
            ));
        }
        data_ptr = ptr2;
    }

    let total_elems = n_samples
        .checked_mul(n_cols)
        .ok_or_else(|| PyOverflowError::new_err("Array element count overflows usize"))?;
    let total_bytes = total_elems
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| PyOverflowError::new_err("Array byte size overflows usize"))?;
    if total_bytes > isize::MAX as usize {
        return Err(PyOverflowError::new_err("Array byte size exceeds isize::MAX"));
    }

    Ok((np, owner, n_samples, n_cols, data_ptr))
}

#[pyfunction]
fn compute_duplicate_groups_f64<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    guard_panic(|| {
        let (np, owner, n_samples, n_cols, data_ptr) =
            prepare_2d_numpy::<f64>(py, arr, "float64")?;
        if n_samples == 0 {
            return np.call_method1("empty", (0usize, "int64"));
        }
        if n_cols == 0 {
            return np.call_method1("zeros", (n_samples, "int64"));
        }

        let total_elems = n_samples * n_cols;
        let sync_ptr = SyncSlicePtr(data_ptr as *const f64, total_elems);
        let groups = py.detach(move || {
            let slice = unsafe { sync_ptr.as_slice() };
            let row_hashes: Vec<u128> = slice.par_chunks_exact(n_cols).map(hash_row_f64).collect();
            let mut buckets: HashMap<u128, Vec<(usize, i64)>> =
                HashMap::with_capacity(n_samples.min(4096));
            let mut groups = vec![0i64; n_samples];
            let mut next_gid: i64 = 0;
            for (row_idx, &h) in row_hashes.iter().enumerate() {
                let row_a = &slice[row_idx * n_cols..(row_idx + 1) * n_cols];
                let entry = buckets.entry(h).or_default();
                let mut found: Option<i64> = None;
                for &(rep_idx, gid) in entry.iter() {
                    let row_b = &slice[rep_idx * n_cols..(rep_idx + 1) * n_cols];
                    if rows_equal_f64(row_a, row_b) {
                        found = Some(gid);
                        break;
                    }
                }
                let gid = match found {
                    Some(g) => g,
                    None => {
                        let g = next_gid;
                        next_gid += 1;
                        entry.push((row_idx, g));
                        g
                    }
                };
                groups[row_idx] = gid;
            }
            groups
        });
        drop(owner);

        let byte_len = groups.len() * std::mem::size_of::<i64>();
        let bytes_slice =
            unsafe { std::slice::from_raw_parts(groups.as_ptr().cast::<u8>(), byte_len) };
        let ba = PyByteArray::new(py, bytes_slice);
        np.call_method1("frombuffer", (ba, "int64"))
    })
}

#[pyfunction]
fn compute_duplicate_groups_u64<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    guard_panic(|| {
        let (np, owner, n_samples, n_cols, data_ptr) =
            prepare_2d_numpy::<u64>(py, arr, "uint64")?;
        if n_samples == 0 {
            return np.call_method1("empty", (0usize, "int64"));
        }
        if n_cols == 0 {
            return np.call_method1("zeros", (n_samples, "int64"));
        }

        let total_elems = n_samples * n_cols;
        let sync_ptr = SyncSlicePtr(data_ptr as *const u64, total_elems);
        let groups = py.detach(move || {
            let slice = unsafe { sync_ptr.as_slice() };
            let row_hashes: Vec<u128> = slice.par_chunks_exact(n_cols).map(hash_row_u64).collect();
            let mut buckets: HashMap<u128, Vec<(usize, i64)>> =
                HashMap::with_capacity(n_samples.min(4096));
            let mut groups = vec![0i64; n_samples];
            let mut next_gid: i64 = 0;
            for (row_idx, &h) in row_hashes.iter().enumerate() {
                let row_a = &slice[row_idx * n_cols..(row_idx + 1) * n_cols];
                let entry = buckets.entry(h).or_default();
                let mut found: Option<i64> = None;
                for &(rep_idx, gid) in entry.iter() {
                    let row_b = &slice[rep_idx * n_cols..(rep_idx + 1) * n_cols];
                    if row_a == row_b {
                        found = Some(gid);
                        break;
                    }
                }
                let gid = match found {
                    Some(g) => g,
                    None => {
                        let g = next_gid;
                        next_gid += 1;
                        entry.push((row_idx, g));
                        g
                    }
                };
                groups[row_idx] = gid;
            }
            groups
        });
        drop(owner);

        let byte_len = groups.len() * std::mem::size_of::<i64>();
        let bytes_slice =
            unsafe { std::slice::from_raw_parts(groups.as_ptr().cast::<u8>(), byte_len) };
        let ba = PyByteArray::new(py, bytes_slice);
        np.call_method1("frombuffer", (ba, "int64"))
    })
}

#[pymodule]
fn _amde_v7_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeAlgirProgram>()?;
    m.add_function(wrap_pyfunction!(runtime_info_json, m)?)?;
    m.add_function(wrap_pyfunction!(acr_dispatch_json, m)?)?;
    m.add_function(wrap_pyfunction!(acr_gpu_benchmark_json, m)?)?;
    m.add_function(wrap_pyfunction!(acr_concurrent_benchmark_json, m)?)?;
    m.add_function(wrap_pyfunction!(algir_step, m)?)?;
    m.add_function(wrap_pyfunction!(algir_step_raw, m)?)?;
    m.add_function(wrap_pyfunction!(eval_task_suite_json, m)?)?;
    m.add_function(wrap_pyfunction!(eval_batch_rayon_json, m)?)?;
    m.add_function(wrap_pyfunction!(rollout_single_task_json, m)?)?;
    m.add_function(wrap_pyfunction!(behavioral_probe_json, m)?)?;
    m.add_function(wrap_pyfunction!(egraph_canonicalize_program_json, m)?)?;
    m.add_function(wrap_pyfunction!(egraph_canonicalize_batch_json, m)?)?;
    m.add_function(wrap_pyfunction!(screen_candidates_batch_json, m)?)?;
    m.add_function(wrap_pyfunction!(eval_programs_json_batch, m)?)?;
    m.add_function(wrap_pyfunction!(compute_duplicate_groups_f64, m)?)?;
    m.add_function(wrap_pyfunction!(compute_duplicate_groups_u64, m)?)?;
    Ok(())
}
