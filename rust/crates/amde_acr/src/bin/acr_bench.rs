//! CLI benchmark runner for AMDE Compute Runtime (ACR):
//! probes real Vulkan/DX12/Metal adapters and measures CPU vs GPU timing.

use amde_acr::{benchmark_gpu_adapter, detect_cpu_features, enumerate_devices};
use serde::Serialize;

#[derive(Serialize)]
struct CliReport {
    cpu: amde_acr::CpuFeaturesInfo,
    cuda_used: bool,
    adapters: Vec<amde_acr::AcrDeviceInfo>,
    benchmarks: Vec<amde_acr::GpuBenchmarkReport>,
}

fn main() {
    let cpu = detect_cpu_features();
    let adapters = enumerate_devices();
    let mut benchmarks = Vec::new();
    for idx in 0..adapters.len() {
        for &(elems, steps) in &[(65_536usize, 40usize), (524_288usize, 60usize), (2_097_152usize, 60usize)] {
            benchmarks.push(benchmark_gpu_adapter(Some(idx), elems, steps));
        }
    }
    if adapters.is_empty() {
        benchmarks.push(benchmark_gpu_adapter(None, 65_536, 40));
    }
    let report = CliReport {
        cpu,
        cuda_used: false,
        adapters,
        benchmarks,
    };
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
