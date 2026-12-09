//! Panic-isolated PyO3 ABI3 bindings for `amde.v7._amde_v7_native`.
//!
//! Strictly CUDA-free. Releases the Python GIL via `py.detach` on all native
//! compute paths and catches any Rust panic before crossing FFI back to CPython.

use amde_acr::{benchmark_gpu_adapter, detect_cpu_features, dispatch, enumerate_devices, AcrWorkloadSpec};
use amde_algir::{
    behavioral_probe_native, cpu_simd_available, evaluate_batch_rayon, evaluate_program_suite,
    extract_features_from_ir, rollout_single_task, step_vm_into, CompiledProgram, IrProgramSpec,
    NativeTaskSpec, VmWorkspace,
};
use amde_egraph::{canonicalize_batch_rayon, canonicalize_program, AlgIRProgramJson};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::collections::HashSet;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn guard_panic<T, F>(f: F) -> PyResult<T>
where
    F: FnOnce() -> PyResult<T>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(_) => Err(PyRuntimeError::new_err("Native Rust kernel caught panic safely")),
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
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn runtime_info_json() -> PyResult<String> {
    guard_panic(|| {
        let cpu = detect_cpu_features();
        let devices = enumerate_devices();
        let payload = serde_json::json!({
            "native_rust": true,
            "cuda_used": false,
            "cpu_simd_avx2": cpu_simd_available(),
            "cpu_features": cpu,
            "wgpu_devices": devices,
            "gpu_feature_compiled": cfg!(feature = "gpu-wgpu"),
        });
        serde_json::to_string(&payload).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn acr_dispatch_json(spec_json: &str) -> PyResult<String> {
    guard_panic(|| {
        let spec: AcrWorkloadSpec =
            serde_json::from_str(spec_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dec = dispatch(&spec);
        serde_json::to_string(&dec).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn acr_gpu_benchmark_json(adapter_index: Option<usize>, elements: usize, steps: usize) -> PyResult<String> {
    guard_panic(|| {
        let rep = benchmark_gpu_adapter(adapter_index, elements, steps);
        serde_json::to_string(&rep).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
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
            let mut ws = VmWorkspace::new(dim, prog.n_regs);
            let mut ox = vec![0.0f64; dim];
            let mut om = vec![0.0f64; dim];
            let mut ov = vec![0.0f64; dim];
            let mut od = vec![0.0f64; dim];
            step_vm_into(
                &prog, &mut ws, &g, &x, &m, &v, &pg, &px, t_val, lr, &mut ox, &mut om, &mut ov, &mut od,
                use_simd,
            )?;
            Ok::<_, amde_algir::AlgIRError>((ox, om, ov, od))
        });
        res.map_err(|e| PyValueError::new_err(e.to_string()))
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
        let out = py.detach(move || evaluate_program_suite(&prog, &tasks, &lrs, max_steps_override, use_simd));
        serde_json::to_string(&out).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn eval_batch_rayon_json(
    py: Python<'_>,
    programs: Vec<(Vec<u8>, usize, usize, usize, usize, usize, usize, bool, bool, bool, usize)>,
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
            .detach(move || evaluate_batch_rayon(&compiled, &tasks, &lrs, max_steps_override, workers, use_simd))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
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
        let out = py.detach(move || rollout_single_task(&prog, &task, lr, max_steps_override, use_simd));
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
        let prog: AlgIRProgramJson =
            serde_json::from_str(prog_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (canon, hash) = py.detach(move || canonicalize_program(&prog, max_iters, max_eclasses));
        let canon_str = serde_json::to_string(&canon).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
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
        let progs: Vec<AlgIRProgramJson> =
            serde_json::from_str(progs_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let results = py.detach(move || canonicalize_batch_rayon(&progs, max_iters, max_eclasses));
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
            return Err(PyValueError::new_err("x_raw must be non-empty multiple of 8 bytes"));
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
                let mut ws = VmWorkspace::new(dim, prog.n_regs);
                let mut ox = vec![0.0f64; dim];
                let mut om = vec![0.0f64; dim];
                let mut ov = vec![0.0f64; dim];
                let mut od = vec![0.0f64; dim];
                step_vm_into(
                    &prog, &mut ws, &g, &x, &m, &v, &pg, &px, t_val, lr, &mut ox, &mut om, &mut ov, &mut od,
                    use_simd,
                )?;
                Ok::<_, amde_algir::AlgIRError>((ox, om, ov, od))
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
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
        let progs: Vec<AlgIRProgramJson> =
            serde_json::from_str(progs_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let seen_eh: HashSet<String> = seen_egraph.into_iter().collect();
        let seen_bh: HashSet<String> = seen_behavioral.into_iter().collect();
        let report = py
            .detach(move || -> Result<ScreenBatchReport, String> {
                let n_threads = workers.max(1).min(progs.len().max(1));
                let pool = ThreadPoolBuilder::new()
                    .num_threads(n_threads)
                    .build()
                    .map_err(|e| format!("Rayon pool build failed: {e}"))?;
                let outcomes: Vec<ScreenOutcome> = pool.install(|| {
                    progs
                        .par_iter()
                        .enumerate()
                        .map(|(idx, p)| {
                            let (canon, e_hash) = canonicalize_program(p, max_iters, max_eclasses);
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
            .detach(move || evaluate_batch_rayon(&compiled, &tasks, &lrs, max_steps_override, workers, use_simd))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        serde_json::to_string(&res).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

#[pymodule]
fn _amde_v7_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(runtime_info_json, m)?)?;
    m.add_function(wrap_pyfunction!(acr_dispatch_json, m)?)?;
    m.add_function(wrap_pyfunction!(acr_gpu_benchmark_json, m)?)?;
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
    Ok(())
}
