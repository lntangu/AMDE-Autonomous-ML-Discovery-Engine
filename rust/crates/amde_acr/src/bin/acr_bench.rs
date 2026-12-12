//! CLI benchmark runner for AMDE Compute Runtime (ACR):
//! probes real Vulkan/DX12/Metal adapters, measures CPU vs GPU timing,
//! and sweeps genuine concurrent CPU+GPU partition fractions.

use amde_acr::{
    benchmark_concurrent_cpu_gpu, benchmark_gpu_adapter, detect_cpu_features, enumerate_devices,
};
use serde::Serialize;

#[derive(Serialize)]
struct CliReport {
    cpu: amde_acr::CpuFeaturesInfo,
    cuda_used: bool,
    adapters: Vec<amde_acr::AcrDeviceInfo>,
    benchmarks: Vec<amde_acr::GpuBenchmarkReport>,
    concurrent_benchmarks: Vec<amde_acr::ConcurrentBenchmarkReport>,
}

fn main() {
    let cpu = detect_cpu_features();
    let adapters = enumerate_devices();
    let mut benchmarks = Vec::new();
    let mut concurrent_benchmarks = Vec::new();
    let hw_indices: Vec<usize> = adapters
        .iter()
        .enumerate()
        .filter(|(_, d)| d.device_type == "DiscreteGpu" || d.device_type == "IntegratedGpu")
        .map(|(i, _)| i)
        .collect();

    for idx in 0..adapters.len() {
        for &(elems, steps) in &[
            (65_536usize, 40usize),
            (524_288usize, 60usize),
            (2_097_152usize, 60usize),
        ] {
            benchmarks.push(benchmark_gpu_adapter(Some(idx), elems, steps));
        }
    }
    if adapters.is_empty() {
        benchmarks.push(benchmark_gpu_adapter(None, 65_536, 40));
    }

    let conc_threads = cpu.logical_cores.clamp(1, 6);
    if hw_indices.is_empty() {
        concurrent_benchmarks.push(benchmark_concurrent_cpu_gpu(
            None,
            262_144,
            40,
            0.5,
            conc_threads,
        ));
    } else {
        for &idx in &hw_indices {
            for &frac in &[0.0f64, 0.50, 0.70, 0.85, 0.95, 1.0] {
                concurrent_benchmarks.push(benchmark_concurrent_cpu_gpu(
                    Some(idx),
                    2_097_152,
                    60,
                    frac,
                    conc_threads,
                ));
            }
        }
    }

    let report = CliReport {
        cpu,
        cuda_used: false,
        adapters,
        benchmarks,
        concurrent_benchmarks,
    };
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
