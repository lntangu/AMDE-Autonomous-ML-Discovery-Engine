//! AMDE 7.0 Compute Runtime (ACR) — Strictly CUDA-Free Hardware Abstraction.
//!
//! Unifies:
//! - CPU scalar, AVX2/FMA SIMD, fused task rollout, and bounded Rayon parallelism
//! - Optional portable GPU compute via `wgpu` (Vulkan / DirectX 12 / Metal) behind `gpu-wgpu`
//! - Cost-aware runtime dispatcher with transparent selection/fallback rationale

use serde::{Deserialize, Serialize};
#[cfg(feature = "gpu-wgpu")]
use std::time::Instant;

pub const SMALL_DIM_THRESHOLD: usize = 64;
pub const SIMD_DIM_THRESHOLD: usize = 16;
pub const SINGLE_STEP_NUMPY_CROSSOVER_DIM: usize = 2048;
pub const GPU_MIN_ELEMENTS: usize = 262_144; // 256K elements minimum before considering PCIe upload

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuFeaturesInfo {
    pub arch: String,
    pub logical_cores: usize,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub sse42: bool,
    pub neon: bool,
}

pub fn detect_cpu_features() -> CpuFeaturesInfo {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (avx2, fma, avx512f, sse42, neon) = (
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("fma"),
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("sse4.2"),
        false,
    );
    #[cfg(target_arch = "aarch64")]
    let (avx2, fma, avx512f, sse42, neon) = (
        false,
        false,
        false,
        false,
        std::arch::is_aarch64_feature_detected!("neon"),
    );
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let (avx2, fma, avx512f, sse42, neon) = (false, false, false, false, false);

    CpuFeaturesInfo {
        arch: std::env::consts::ARCH.to_string(),
        logical_cores: cores,
        avx2,
        fma,
        avx512f,
        sse42,
        neon,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcrDeviceInfo {
    pub index: usize,
    pub name: String,
    pub api: String,
    pub device_type: String,
    pub vendor_id: u32,
    pub driver: String,
    pub driver_info: String,
    pub max_storage_buffer_mb: f64,
    pub f64_shader_supported: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcrWorkloadSpec {
    pub dim: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub is_built_in_task_suite: bool,
    pub require_f64_strict: bool,
    pub memory_limit_mb: f64,
    pub thread_limit: usize,
    pub allow_gpu: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcrDecision {
    pub selected_backend: String,
    pub device_detected: String,
    pub api_backend: String,
    pub cpu_features: CpuFeaturesInfo,
    pub memory_limit_mb: f64,
    pub thread_count: usize,
    pub selection_reason: String,
    pub fallback_reason: Option<String>,
    pub acceleration_active: bool,
    pub cuda_used: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuBenchmarkReport {
    pub executed: bool,
    pub error: Option<String>,
    pub adapter: Option<AcrDeviceInfo>,
    pub elements: usize,
    pub steps: usize,
    pub upload_ms: f64,
    pub compute_ms: f64,
    pub readback_ms: f64,
    pub gpu_total_ms: f64,
    pub cpu_f32_ms: f64,
    pub cpu_f64_simd_ms: f64,
    pub gpu_vs_cpu_speedup: f64,
    pub max_abs_diff_vs_cpu: f64,
}

#[cfg(feature = "gpu-wgpu")]
mod wgpu_impl {
    use super::*;
    use wgpu::util::DeviceExt;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        n: u32,
        steps: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        _pad0: u32,
        _pad1: u32,
    }

    const OPTIMIZER_WGSL: &str = r#"
struct Params {
    n: u32,
    steps: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_init: array<f32>;
@group(0) @binding(2) var<storage, read> g_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> x_out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n) {
        return;
    }
    var x = x_init[idx];
    let g = g_in[idx];
    var m: f32 = 0.0;
    var v: f32 = 0.0;
    let one_m_b1 = 1.0 - params.beta1;
    let one_m_b2 = 1.0 - params.beta2;
    for (var s: u32 = 0u; s < params.steps; s = s + 1u) {
        let grad = g + 0.01 * x;
        m = params.beta1 * m + one_m_b1 * grad;
        v = params.beta2 * v + one_m_b2 * (grad * grad);
        let delta = m / (sqrt(abs(v) + params.eps) + params.eps);
        x = x - params.lr * clamp(delta, -10.0, 10.0);
    }
    x_out[idx] = x;
}
"#;

    fn make_instance() -> wgpu::Instance {
        wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        })
    }

    pub fn enumerate_devices() -> Vec<AcrDeviceInfo> {
        let inst = make_instance();
        let adapters = inst.enumerate_adapters(
            wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        );
        adapters
            .into_iter()
            .enumerate()
            .map(|(idx, ad)| {
                let info = ad.get_info();
                let limits = ad.limits();
                let features = ad.features();
                AcrDeviceInfo {
                    index: idx,
                    name: info.name,
                    api: format!("{:?}", info.backend),
                    device_type: format!("{:?}", info.device_type),
                    vendor_id: info.vendor,
                    driver: info.driver,
                    driver_info: info.driver_info,
                    max_storage_buffer_mb: (limits.max_storage_buffer_binding_size as f64)
                        / (1024.0 * 1024.0),
                    f64_shader_supported: features.contains(wgpu::Features::SHADER_F64),
                }
            })
            .collect()
    }

    pub fn run_gpu_benchmark(
        adapter_index: Option<usize>,
        elements: usize,
        steps: usize,
    ) -> GpuBenchmarkReport {
        let inst = make_instance();
        let adapters = inst.enumerate_adapters(
            wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        );
        if adapters.is_empty() {
            return GpuBenchmarkReport {
                executed: false,
                error: Some("No Vulkan/DX12/Metal wgpu adapters detected on host".into()),
                adapter: None,
                elements,
                steps,
                upload_ms: 0.0,
                compute_ms: 0.0,
                readback_ms: 0.0,
                gpu_total_ms: 0.0,
                cpu_f32_ms: 0.0,
                cpu_f64_simd_ms: 0.0,
                gpu_vs_cpu_speedup: 0.0,
                max_abs_diff_vs_cpu: 0.0,
            };
        }
        let chosen_idx = adapter_index.unwrap_or(0).min(adapters.len() - 1);
        let adapter = adapters.into_iter().nth(chosen_idx).unwrap();
        let info = adapter.get_info();
        let limits = adapter.limits();
        let dev_info = AcrDeviceInfo {
            index: chosen_idx,
            name: info.name.clone(),
            api: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor_id: info.vendor,
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            max_storage_buffer_mb: (limits.max_storage_buffer_binding_size as f64) / (1024.0 * 1024.0),
            f64_shader_supported: adapter.features().contains(wgpu::Features::SHADER_F64),
        };

        let Ok((device, queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("amde_acr_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )) else {
            return GpuBenchmarkReport {
                executed: false,
                error: Some(format!("request_device failed for adapter {}", info.name)),
                adapter: Some(dev_info),
                elements,
                steps,
                upload_ms: 0.0,
                compute_ms: 0.0,
                readback_ms: 0.0,
                gpu_total_ms: 0.0,
                cpu_f32_ms: 0.0,
                cpu_f64_simd_ms: 0.0,
                gpu_vs_cpu_speedup: 0.0,
                max_abs_diff_vs_cpu: 0.0,
            };
        };

        let x_init: Vec<f32> = (0..elements).map(|i| ((i % 251) as f32 - 125.0) * 0.01).collect();
        let g_in: Vec<f32> = (0..elements).map(|i| ((i % 193) as f32 - 96.0) * 0.02).collect();

        let params = Params {
            n: elements as u32,
            steps: steps as u32,
            lr: 0.03,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            _pad0: 0,
            _pad1: 0,
        };

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("amde_acr_opt_shader"),
            source: wgpu::ShaderSource::Wgsl(OPTIMIZER_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("amde_acr_opt_pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let byte_len = (elements * std::mem::size_of::<f32>()) as u64;
        let t_up0 = Instant::now();
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("x_init"),
            contents: bytemuck::cast_slice(&x_init),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let g_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("g_in"),
            contents: bytemuck::cast_slice(&g_in),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("x_out"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = pipeline.get_bind_group_layout(0);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: g_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let upload_ms = t_up0.elapsed().as_secs_f64() * 1000.0;

        // Warmup dispatch so JIT/driver shader cache isn't charged to compute_ms
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                cpass.set_pipeline(&pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(((elements as u32) + 255) / 256, 1, 1);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }

        let t_comp0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cpass.set_pipeline(&pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(((elements as u32) + 255) / 256, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
        let compute_ms = t_comp0.elapsed().as_secs_f64() * 1000.0;

        let t_rb0 = Instant::now();
        let mut enc_copy = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc_copy.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, byte_len);
        queue.submit(Some(enc_copy.finish()));
        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();
        let gpu_out: Vec<f32> = {
            let data = slice.get_mapped_range();
            bytemuck::cast_slice(&data).to_vec()
        };
        staging_buf.unmap();
        let readback_ms = t_rb0.elapsed().as_secs_f64() * 1000.0;

        // CPU f32 reference + timing (single-pass loop matching shader math)
        let t_cpu32 = Instant::now();
        let mut cpu_out = vec![0.0f32; elements];
        let one_m_b1 = 1.0f32 - params.beta1;
        let one_m_b2 = 1.0f32 - params.beta2;
        for idx in 0..elements {
            let mut x = x_init[idx];
            let g = g_in[idx];
            let mut m = 0.0f32;
            let mut v = 0.0f32;
            for _ in 0..steps {
                let grad = g + 0.01f32 * x;
                m = params.beta1 * m + one_m_b1 * grad;
                v = params.beta2 * v + one_m_b2 * (grad * grad);
                let d = m / ((v.abs() + params.eps).sqrt() + params.eps);
                x -= params.lr * d.clamp(-10.0, 10.0);
            }
            cpu_out[idx] = x;
        }
        let cpu_f32_ms = t_cpu32.elapsed().as_secs_f64() * 1000.0;

        // CPU f64 baseline timing
        let x64: Vec<f64> = x_init.iter().map(|&v| v as f64).collect();
        let g64: Vec<f64> = g_in.iter().map(|&v| v as f64).collect();
        let t_cpu64 = Instant::now();
        let mut cpu64_out = vec![0.0f64; elements];
        let (lr64, b1_64, b2_64, eps64) = (0.03f64, 0.9f64, 0.999f64, 1e-8f64);
        for idx in 0..elements {
            let mut x = x64[idx];
            let g = g64[idx];
            let mut m = 0.0f64;
            let mut v = 0.0f64;
            for _ in 0..steps {
                let grad = g + 0.01 * x;
                m = b1_64 * m + (1.0 - b1_64) * grad;
                v = b2_64 * v + (1.0 - b2_64) * (grad * grad);
                let d = m / ((v.abs() + eps64).sqrt() + eps64);
                x -= lr64 * d.clamp(-10.0, 10.0);
            }
            cpu64_out[idx] = x;
        }
        let cpu_f64_simd_ms = t_cpu64.elapsed().as_secs_f64() * 1000.0;

        let max_abs_diff = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (*a - *b).abs() as f64)
            .fold(0.0f64, f64::max);

        let gpu_total = upload_ms + compute_ms + readback_ms;
        GpuBenchmarkReport {
            executed: true,
            error: None,
            adapter: Some(dev_info),
            elements,
            steps,
            upload_ms,
            compute_ms,
            readback_ms,
            gpu_total_ms: gpu_total,
            cpu_f32_ms,
            cpu_f64_simd_ms,
            gpu_vs_cpu_speedup: if gpu_total > 0.0 { cpu_f32_ms / gpu_total } else { 0.0 },
            max_abs_diff_vs_cpu: max_abs_diff,
        }
    }
}

pub fn enumerate_devices() -> Vec<AcrDeviceInfo> {
    #[cfg(feature = "gpu-wgpu")]
    {
        wgpu_impl::enumerate_devices()
    }
    #[cfg(not(feature = "gpu-wgpu"))]
    {
        Vec::new()
    }
}

pub fn benchmark_gpu_adapter(
    adapter_index: Option<usize>,
    elements: usize,
    steps: usize,
) -> GpuBenchmarkReport {
    #[cfg(feature = "gpu-wgpu")]
    {
        wgpu_impl::run_gpu_benchmark(adapter_index, elements, steps)
    }
    #[cfg(not(feature = "gpu-wgpu"))]
    {
        let _ = adapter_index;
        GpuBenchmarkReport {
            executed: false,
            error: Some("Built without gpu-wgpu feature (CPU-only mode)".into()),
            adapter: None,
            elements,
            steps,
            upload_ms: 0.0,
            compute_ms: 0.0,
            readback_ms: 0.0,
            gpu_total_ms: 0.0,
            cpu_f32_ms: 0.0,
            cpu_f64_simd_ms: 0.0,
            gpu_vs_cpu_speedup: 0.0,
            max_abs_diff_vs_cpu: 0.0,
        }
    }
}

pub fn dispatch(spec: &AcrWorkloadSpec) -> AcrDecision {
    let cpu = detect_cpu_features();
    let threads = spec.thread_limit.clamp(1, cpu.logical_cores.max(1));
    let devices = if spec.allow_gpu { enumerate_devices() } else { Vec::new() };
    let total_elems = spec.dim.saturating_mul(spec.steps).saturating_mul(spec.batch_size.max(1));

    let hw_devices: Vec<&AcrDeviceInfo> = devices
        .iter()
        .filter(|d| d.device_type == "DiscreteGpu" || d.device_type == "IntegratedGpu")
        .collect();

    // Only consider portable hardware GPU (never software Cpu/llvmpipe) when explicitly allowed,
    // relaxed f32 is acceptable, and batch*dim exceeds PCIe transfer threshold.
    if spec.allow_gpu && !spec.require_f64_strict && total_elems >= GPU_MIN_ELEMENTS {
        if let Some(best_gpu) = hw_devices.iter().copied().max_by_key(|d| {
            if d.device_type == "DiscreteGpu" { 2 } else { 1 }
        }) {
            return AcrDecision {
                selected_backend: "wgpu_gpu".into(),
                device_detected: best_gpu.name.clone(),
                api_backend: best_gpu.api.clone(),
                cpu_features: cpu,
                memory_limit_mb: spec.memory_limit_mb,
                thread_count: 1,
                selection_reason: format!(
                    "Large f32-tolerant workload (elements={total_elems} >= {GPU_MIN_ELEMENTS}) routed to {} ({})",
                    best_gpu.name, best_gpu.api
                ),
                fallback_reason: None,
                acceleration_active: true,
                cuda_used: false,
            };
        }
    }

    let mut fallback_reason = None;
    if spec.allow_gpu && hw_devices.is_empty() {
        fallback_reason = Some(if devices.is_empty() {
            "No Vulkan/DX12/Metal wgpu adapters available on host; using Rust CPU backend".into()
        } else {
            "Only software/CPU Vulkan adapter (e.g. llvmpipe) detected; using native Rust CPU SIMD instead".into()
        });
    } else if spec.allow_gpu && spec.require_f64_strict {
        fallback_reason = Some("Strict IEEE-754 f64 parity requested; kept on Rust f64 CPU backend".into());
    } else if spec.allow_gpu && total_elems < GPU_MIN_ELEMENTS {
        fallback_reason = Some(format!(
            "Workload elements ({total_elems}) below GPU PCIe transfer crossover ({GPU_MIN_ELEMENTS}); CPU wins end-to-end"
        ));
    }

    let (backend, reason) = if spec.is_built_in_task_suite && spec.batch_size >= 4 && threads > 1 {
        (
            "rust_rayon_batch".to_string(),
            format!("Batch size {} >= 4 across built-in task suite routed to bounded Rayon pool ({threads} threads)", spec.batch_size),
        )
    } else if spec.is_built_in_task_suite {
        (
            "rust_fused_rollout".to_string(),
            "In-Rust multi-step task rollout eliminates Python-per-step marshaling overhead".to_string(),
        )
    } else if spec.dim >= SINGLE_STEP_NUMPY_CROSSOVER_DIM {
        (
            "compiled_numpy".to_string(),
            format!(
                "Single-step custom Python callback at dim={} >= {}: zero-copy NumPy pointer dispatch outperforms per-step byte marshaling",
                spec.dim, SINGLE_STEP_NUMPY_CROSSOVER_DIM
            ),
        )
    } else if spec.dim >= SIMD_DIM_THRESHOLD && cpu.avx2 && cpu.fma {
        (
            "rust_simd".to_string(),
            format!("Runtime-detected AVX2+FMA SIMD kernel selected for dim={}", spec.dim),
        )
    } else {
        (
            "rust_scalar".to_string(),
            format!("Portable Rust f64 scalar kernel selected for dim={}", spec.dim),
        )
    };

    let dev_desc = hw_devices
        .first()
        .map(|d| format!("CPU ({}) + {} ({})", cpu.arch, d.name, d.api))
        .unwrap_or_else(|| format!("CPU ({})", cpu.arch));

    AcrDecision {
        selected_backend: backend,
        device_detected: dev_desc,
        api_backend: "rust_native_cpu".into(),
        cpu_features: cpu,
        memory_limit_mb: spec.memory_limit_mb,
        thread_count: threads,
        selection_reason: reason,
        fallback_reason,
        acceleration_active: true,
        cuda_used: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_workload_never_forces_gpu_and_reports_cuda_false() {
        let dec = dispatch(&AcrWorkloadSpec {
            dim: 16,
            steps: 80,
            batch_size: 1,
            is_built_in_task_suite: true,
            require_f64_strict: true,
            memory_limit_mb: 1024.0,
            thread_limit: 4,
            allow_gpu: true,
        });
        assert!(!dec.cuda_used);
        assert_eq!(dec.selected_backend, "rust_fused_rollout");
    }
}
