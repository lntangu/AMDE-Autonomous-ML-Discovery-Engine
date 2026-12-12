//! AMDE 7.0 Compute Runtime (ACR) — Strictly CUDA-Free Hardware Abstraction.
//!
//! Unifies:
//! - CPU scalar, AVX2/FMA SIMD, fused task rollout, and bounded Rayon parallelism
//! - Optional portable GPU compute via `wgpu` (Vulkan / DirectX 12 / Metal) behind `gpu-wgpu`
//! - Cost-aware runtime dispatcher with transparent selection/fallback rationale

use amde_algir::{active_simd_isa, run_adam_partition_f32};
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub const SMALL_DIM_THRESHOLD: usize = 64;
pub const SIMD_DIM_THRESHOLD: usize = 16;
pub const SINGLE_STEP_NUMPY_CROSSOVER_DIM: usize = 2048;
pub const GPU_MIN_ELEMENTS: usize = 262_144; // 256K elements minimum before considering PCIe upload

#[cfg(feature = "gpu-wgpu")]
fn adapter_index_error(adapter_index: Option<usize>, adapter_count: usize) -> Option<String> {
    match adapter_index {
        Some(index) if index >= adapter_count => Some(format!(
            "adapter_index {index} is out of range ({adapter_count} adapters detected)"
        )),
        _ => None,
    }
}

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
    /// Advisory planning metadata only; dispatch does not enforce an allocation cap.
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
    pub memory_limit_enforced: bool,
    pub thread_count: usize,
    pub selection_reason: String,
    pub fallback_reason: Option<String>,
    pub acceleration_active: bool,
    pub cuda_used: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConcurrentBenchmarkReport {
    pub executed: bool,
    pub fallback_used: bool,
    pub error: Option<String>,
    pub adapter: Option<AcrDeviceInfo>,
    pub elements: usize,
    pub steps: usize,
    pub gpu_fraction: f64,
    pub gpu_elements: usize,
    pub cpu_elements: usize,
    pub cpu_threads: usize,
    pub cpu_isa: String,
    pub gpu_upload_and_submit_ms: f64,
    pub cpu_overlap_compute_ms: f64,
    pub gpu_wait_and_readback_ms: f64,
    pub concurrent_wall_ms: f64,
    pub cpu_only_ms: f64,
    pub gpu_only_ms: f64,
    pub speedup_vs_cpu_only: f64,
    pub speedup_vs_gpu_only: f64,
    pub max_abs_diff_vs_cpu: f64,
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

    /// Software rasterizers (llvmpipe, Microsoft Basic Render Driver, WARP) are not
    /// physical GPUs and must never be selected implicitly for a hardware speedup claim.
    fn is_software_adapter(info: &wgpu::AdapterInfo) -> bool {
        let name = info.name.to_ascii_lowercase();
        !matches!(
            info.device_type,
            wgpu::DeviceType::DiscreteGpu
                | wgpu::DeviceType::IntegratedGpu
                | wgpu::DeviceType::VirtualGpu
        ) || name.contains("llvmpipe")
            || name.contains("basic render")
            || name.contains("software")
            || name.contains("warp")
    }

    fn workgroup_count(elements: usize) -> usize {
        elements / 256 + usize::from(elements % 256 != 0)
    }

    fn benchmark_arg_error(elements: usize, steps: usize) -> Option<String> {
        if elements == 0 {
            return Some("elements must be > 0".into());
        }
        if steps == 0 {
            return Some("steps must be > 0".into());
        }
        if elements > u32::MAX as usize {
            return Some(format!(
                "elements ({elements}) exceeds the WGSL u32 index limit"
            ));
        }
        if steps > u32::MAX as usize {
            return Some(format!("steps ({steps}) exceeds the WGSL u32 loop limit"));
        }
        if elements.checked_mul(std::mem::size_of::<f32>()).is_none() {
            return Some(format!(
                "elements ({elements}) overflows the f32 byte length"
            ));
        }
        None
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
        if let Some(error) = benchmark_arg_error(elements, steps) {
            return GpuBenchmarkReport {
                executed: false,
                error: Some(error),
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

        let inst = make_instance();
        let adapters = inst.enumerate_adapters(
            wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        );
        if let Some(error) = adapter_index_error(adapter_index, adapters.len()) {
            return GpuBenchmarkReport {
                executed: false,
                error: Some(error),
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
        let chosen_idx = match adapter_index {
            Some(index) => index,
            None => match adapters
                .iter()
                .position(|adapter| !is_software_adapter(&adapter.get_info()))
            {
                Some(index) => index,
                None => {
                    return GpuBenchmarkReport {
                        executed: false,
                        error: Some(
                            "No physical GPU adapter detected; software adapters are never benchmarked implicitly"
                                .into(),
                        ),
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
            },
        };
        let adapter = adapters.into_iter().nth(chosen_idx).unwrap();
        let info = adapter.get_info();
        let limits = adapter.limits();
        let requested_limits = wgpu::Limits::default();
        let byte_len = match (elements).checked_mul(std::mem::size_of::<f32>()) {
            Some(len) => len as u64,
            None => {
                return GpuBenchmarkReport {
                    executed: false,
                    error: Some(format!(
                        "elements ({elements}) overflows the f32 byte length"
                    )),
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
        };
        if workgroup_count(elements)
            > requested_limits.max_compute_workgroups_per_dimension as usize
        {
            return GpuBenchmarkReport {
                executed: false,
                error: Some(format!(
                    "elements ({elements}) requires {} workgroups, exceeding the wgpu limit of {}",
                    workgroup_count(elements),
                    requested_limits.max_compute_workgroups_per_dimension
                )),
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
        if byte_len > requested_limits.max_storage_buffer_binding_size as u64 {
            return GpuBenchmarkReport {
                executed: false,
                error: Some(format!(
                    "elements ({elements}) requires {byte_len} bytes per buffer, exceeding the wgpu limit of {}",
                    requested_limits.max_storage_buffer_binding_size
                )),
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
        let dev_info = AcrDeviceInfo {
            index: chosen_idx,
            name: info.name.clone(),
            api: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor_id: info.vendor,
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            max_storage_buffer_mb: (limits.max_storage_buffer_binding_size as f64)
                / (1024.0 * 1024.0),
            f64_shader_supported: adapter.features().contains(wgpu::Features::SHADER_F64),
        };

        let Ok((device, queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("amde_acr_device"),
                required_features: wgpu::Features::empty(),
                required_limits: requested_limits,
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

        let x_init: Vec<f32> = (0..elements)
            .map(|i| ((i % 251) as f32 - 125.0) * 0.01)
            .collect();
        let g_in: Vec<f32> = (0..elements)
            .map(|i| ((i % 193) as f32 - 96.0) * 0.02)
            .collect();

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
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let upload_ms = t_up0.elapsed().as_secs_f64() * 1000.0;

        // Warmup dispatch so JIT/driver shader cache isn't charged to compute_ms
        {
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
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
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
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
        let mut enc_copy =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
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
            gpu_vs_cpu_speedup: if gpu_total > 0.0 {
                cpu_f32_ms / gpu_total
            } else {
                0.0
            },
            max_abs_diff_vs_cpu: max_abs_diff,
        }
    }

    fn run_gpu_slice_on_device(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &wgpu::ComputePipeline,
        bgl: &wgpu::BindGroupLayout,
        x_slice: &[f32],
        g_slice: &[f32],
        steps: usize,
    ) -> (f64, Vec<f32>) {
        let gpu_n = x_slice.len();
        if gpu_n == 0 {
            return (0.0, Vec::new());
        }
        let params = Params {
            n: gpu_n as u32,
            steps: steps as u32,
            lr: 0.03,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            _pad0: 0,
            _pad1: 0,
        };
        let byte_len = (gpu_n * std::mem::size_of::<f32>()) as u64;
        let t0 = Instant::now();
        let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("c_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("c_x_init"),
            contents: bytemuck::cast_slice(x_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let g_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("c_g_in"),
            contents: bytemuck::cast_slice(g_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c_x_out"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(((gpu_n as u32) + 255) / 256, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, byte_len);
        queue.submit(Some(enc.finish()));
        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();
        let out = {
            let data = slice.get_mapped_range();
            bytemuck::cast_slice(&data).to_vec()
        };
        staging_buf.unmap();
        (t0.elapsed().as_secs_f64() * 1000.0, out)
    }

    pub fn run_concurrent_cpu_gpu(
        adapter_index: Option<usize>,
        elements: usize,
        steps: usize,
        gpu_fraction: f64,
        cpu_threads: usize,
    ) -> ConcurrentBenchmarkReport {
        let cpu_isa = active_simd_isa().as_str().to_string();
        let threads = cpu_threads.max(1);
        let frac = if gpu_fraction.is_finite() {
            gpu_fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let arg_error = if let Some(error) = benchmark_arg_error(elements, steps) {
            Some(error)
        } else if !gpu_fraction.is_finite() {
            Some("gpu_fraction must be finite".into())
        } else if workgroup_count(elements)
            > wgpu::Limits::default().max_compute_workgroups_per_dimension as usize
        {
            Some(format!(
                "elements ({elements}) requires {} workgroups, exceeding the wgpu limit of {}",
                workgroup_count(elements),
                wgpu::Limits::default().max_compute_workgroups_per_dimension
            ))
        } else {
            None
        };
        if let Some(error) = arg_error {
            return ConcurrentBenchmarkReport {
                executed: false,
                fallback_used: false,
                error: Some(error),
                adapter: None,
                elements,
                steps,
                gpu_fraction: frac,
                gpu_elements: 0,
                cpu_elements: 0,
                cpu_threads: threads,
                cpu_isa,
                gpu_upload_and_submit_ms: 0.0,
                cpu_overlap_compute_ms: 0.0,
                gpu_wait_and_readback_ms: 0.0,
                concurrent_wall_ms: 0.0,
                cpu_only_ms: 0.0,
                gpu_only_ms: 0.0,
                speedup_vs_cpu_only: 1.0,
                speedup_vs_gpu_only: 1.0,
                max_abs_diff_vs_cpu: 0.0,
                cuda_used: false,
            };
        }

        let x_init: Vec<f32> = (0..elements)
            .map(|i| ((i % 251) as f32 - 125.0) * 0.01)
            .collect();
        let g_in: Vec<f32> = (0..elements)
            .map(|i| ((i % 193) as f32 - 96.0) * 0.02)
            .collect();

        // Warmup + measure CPU-only SIMD/Rayon baseline
        let mut cpu_ref = vec![0.0f32; elements];
        let _ = run_adam_partition_f32(
            &x_init,
            &g_in,
            steps,
            0.03,
            0.9,
            0.999,
            1e-8,
            &mut cpu_ref,
            threads,
        );
        let t_cpu = Instant::now();
        let _ = run_adam_partition_f32(
            &x_init,
            &g_in,
            steps,
            0.03,
            0.9,
            0.999,
            1e-8,
            &mut cpu_ref,
            threads,
        );
        let cpu_only_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

        let inst = make_instance();
        let adapters = inst.enumerate_adapters(
            wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        );
        let hw_indices: Vec<usize> = adapters
            .iter()
            .enumerate()
            .filter(|(_, a)| !is_software_adapter(&a.get_info()))
            .map(|(i, _)| i)
            .collect();

        let chosen_idx = match adapter_index {
            Some(index) if index >= adapters.len() => {
                return ConcurrentBenchmarkReport {
                    executed: false,
                    fallback_used: false,
                    error: Some(format!(
                        "adapter_index {index} is out of range ({} adapters detected)",
                        adapters.len()
                    )),
                    adapter: None,
                    elements,
                    steps,
                    gpu_fraction: frac,
                    gpu_elements: 0,
                    cpu_elements: 0,
                    cpu_threads: threads,
                    cpu_isa,
                    gpu_upload_and_submit_ms: 0.0,
                    cpu_overlap_compute_ms: 0.0,
                    gpu_wait_and_readback_ms: 0.0,
                    concurrent_wall_ms: 0.0,
                    cpu_only_ms: 0.0,
                    gpu_only_ms: 0.0,
                    speedup_vs_cpu_only: 1.0,
                    speedup_vs_gpu_only: 1.0,
                    max_abs_diff_vs_cpu: 0.0,
                    cuda_used: false,
                };
            }
            Some(i) => Some(i),
            None => hw_indices.first().copied(),
        };

        let Some(ad_idx) = chosen_idx else {
            return ConcurrentBenchmarkReport {
                executed: true,
                fallback_used: true,
                error: Some(
                    "No hardware GPU adapter detected; executed CPU-only fallback cleanly".into(),
                ),
                adapter: None,
                elements,
                steps,
                gpu_fraction: 0.0,
                gpu_elements: 0,
                cpu_elements: elements,
                cpu_threads: threads,
                cpu_isa,
                gpu_upload_and_submit_ms: 0.0,
                cpu_overlap_compute_ms: cpu_only_ms,
                gpu_wait_and_readback_ms: 0.0,
                concurrent_wall_ms: cpu_only_ms,
                cpu_only_ms,
                gpu_only_ms: 0.0,
                speedup_vs_cpu_only: 1.0,
                speedup_vs_gpu_only: 0.0,
                max_abs_diff_vs_cpu: 0.0,
                cuda_used: false,
            };
        };

        let adapter = adapters.into_iter().nth(ad_idx).unwrap();
        let info = adapter.get_info();
        let limits = adapter.limits();
        let dev_info = AcrDeviceInfo {
            index: ad_idx,
            name: info.name.clone(),
            api: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor_id: info.vendor,
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            max_storage_buffer_mb: (limits.max_storage_buffer_binding_size as f64)
                / (1024.0 * 1024.0),
            f64_shader_supported: adapter.features().contains(wgpu::Features::SHADER_F64),
        };

        let Ok((device, queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("amde_acr_concurrent_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )) else {
            return ConcurrentBenchmarkReport {
                executed: true,
                fallback_used: true,
                error: Some(format!(
                    "request_device failed for {}; fell back to CPU-only",
                    info.name
                )),
                adapter: Some(dev_info),
                elements,
                steps,
                gpu_fraction: 0.0,
                gpu_elements: 0,
                cpu_elements: elements,
                cpu_threads: threads,
                cpu_isa,
                gpu_upload_and_submit_ms: 0.0,
                cpu_overlap_compute_ms: cpu_only_ms,
                gpu_wait_and_readback_ms: 0.0,
                concurrent_wall_ms: cpu_only_ms,
                cpu_only_ms,
                gpu_only_ms: 0.0,
                speedup_vs_cpu_only: 1.0,
                speedup_vs_gpu_only: 0.0,
                max_abs_diff_vs_cpu: 0.0,
                cuda_used: false,
            };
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
        let bgl = pipeline.get_bind_group_layout(0);

        // Warmup pipeline + measure GPU-only reference for full `elements`
        let _ = run_gpu_slice_on_device(
            &device,
            &queue,
            &pipeline,
            &bgl,
            &x_init[..elements.min(1024)],
            &g_in[..elements.min(1024)],
            2,
        );
        let (gpu_only_ms, _gpu_only_out) =
            run_gpu_slice_on_device(&device, &queue, &pipeline, &bgl, &x_init, &g_in, steps);

        let gpu_n = ((elements as f64) * frac).round() as usize;
        let gpu_n = gpu_n.min(elements);
        let cpu_n = elements - gpu_n;

        let mut combined_out = vec![0.0f32; elements];
        let (
            gpu_upload_and_submit_ms,
            cpu_overlap_compute_ms,
            gpu_wait_and_readback_ms,
            concurrent_wall_ms,
        ) = if gpu_n == 0 {
            let t0 = Instant::now();
            let _ = run_adam_partition_f32(
                &x_init,
                &g_in,
                steps,
                0.03,
                0.9,
                0.999,
                1e-8,
                &mut combined_out,
                threads,
            );
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            (0.0, dt, 0.0, dt)
        } else if cpu_n == 0 {
            let (dt, g_out) =
                run_gpu_slice_on_device(&device, &queue, &pipeline, &bgl, &x_init, &g_in, steps);
            combined_out.copy_from_slice(&g_out);
            (dt, 0.0, 0.0, dt)
        } else {
            let t_wall = Instant::now();
            let t_sub = Instant::now();
            let params = Params {
                n: gpu_n as u32,
                steps: steps as u32,
                lr: 0.03,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                _pad0: 0,
                _pad1: 0,
            };
            let byte_len = (gpu_n * std::mem::size_of::<f32>()) as u64;
            let param_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("conc_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("conc_x_init"),
                contents: bytemuck::cast_slice(&x_init[..gpu_n]),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let g_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("conc_g_in"),
                contents: bytemuck::cast_slice(&g_in[..gpu_n]),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conc_x_out"),
                size: byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("conc_staging"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("conc_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: g_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                cpass.set_pipeline(&pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(((gpu_n as u32) + 255) / 256, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, byte_len);
            // Non-blocking submit so GPU runs asynchronously while CPU computes [gpu_n..elements)
            queue.submit(Some(enc.finish()));
            let slice = staging_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let sub_ms = t_sub.elapsed().as_secs_f64() * 1000.0;

            // Simultaneous CPU partition computation on AVX2+FMA + Rayon while GPU executes
            let t_c = Instant::now();
            let _ = run_adam_partition_f32(
                &x_init[gpu_n..],
                &g_in[gpu_n..],
                steps,
                0.03,
                0.9,
                0.999,
                1e-8,
                &mut combined_out[gpu_n..],
                threads,
            );
            let c_ms = t_c.elapsed().as_secs_f64() * 1000.0;

            // Synchronize GPU completion + readback GPU half
            let t_wait = Instant::now();
            device.poll(wgpu::Maintain::Wait);
            let _ = rx.recv();
            {
                let data = slice.get_mapped_range();
                let g_res: &[f32] = bytemuck::cast_slice(&data);
                combined_out[..gpu_n].copy_from_slice(g_res);
            }
            staging_buf.unmap();
            let w_ms = t_wait.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            (sub_ms, c_ms, w_ms, total_ms)
        };

        let max_abs_diff_vs_cpu = combined_out
            .iter()
            .zip(cpu_ref.iter())
            .map(|(a, b)| (*a - *b).abs() as f64)
            .fold(0.0f64, f64::max);

        ConcurrentBenchmarkReport {
            executed: true,
            fallback_used: false,
            error: None,
            adapter: Some(dev_info),
            elements,
            steps,
            gpu_fraction: frac,
            gpu_elements: gpu_n,
            cpu_elements: cpu_n,
            cpu_threads: threads,
            cpu_isa,
            gpu_upload_and_submit_ms,
            cpu_overlap_compute_ms,
            gpu_wait_and_readback_ms,
            concurrent_wall_ms,
            cpu_only_ms,
            gpu_only_ms,
            speedup_vs_cpu_only: if concurrent_wall_ms > 0.0 {
                cpu_only_ms / concurrent_wall_ms
            } else {
                0.0
            },
            speedup_vs_gpu_only: if concurrent_wall_ms > 0.0 {
                gpu_only_ms / concurrent_wall_ms
            } else {
                0.0
            },
            max_abs_diff_vs_cpu,
            cuda_used: false,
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

pub fn benchmark_concurrent_cpu_gpu(
    adapter_index: Option<usize>,
    elements: usize,
    steps: usize,
    gpu_fraction: f64,
    cpu_threads: usize,
) -> ConcurrentBenchmarkReport {
    #[cfg(feature = "gpu-wgpu")]
    {
        wgpu_impl::run_concurrent_cpu_gpu(adapter_index, elements, steps, gpu_fraction, cpu_threads)
    }
    #[cfg(not(feature = "gpu-wgpu"))]
    {
        let _ = (adapter_index, gpu_fraction);
        let cpu_isa = active_simd_isa().as_str().to_string();
        let threads = cpu_threads.max(1);
        let x_init: Vec<f32> = (0..elements)
            .map(|i| ((i % 251) as f32 - 125.0) * 0.01)
            .collect();
        let g_in: Vec<f32> = (0..elements)
            .map(|i| ((i % 193) as f32 - 96.0) * 0.02)
            .collect();
        let mut out = vec![0.0f32; elements];
        let t0 = Instant::now();
        let _ = run_adam_partition_f32(
            &x_init, &g_in, steps, 0.03, 0.9, 0.999, 1e-8, &mut out, threads,
        );
        let cpu_only_ms = t0.elapsed().as_secs_f64() * 1000.0;
        ConcurrentBenchmarkReport {
            executed: elements > 0,
            fallback_used: true,
            error: Some("Built without gpu-wgpu feature; executed CPU-only fallback".into()),
            adapter: None,
            elements,
            steps,
            gpu_fraction: 0.0,
            gpu_elements: 0,
            cpu_elements: elements,
            cpu_threads: threads,
            cpu_isa,
            gpu_upload_and_submit_ms: 0.0,
            cpu_overlap_compute_ms: cpu_only_ms,
            gpu_wait_and_readback_ms: 0.0,
            concurrent_wall_ms: cpu_only_ms,
            cpu_only_ms,
            gpu_only_ms: 0.0,
            speedup_vs_cpu_only: 1.0,
            speedup_vs_gpu_only: 0.0,
            max_abs_diff_vs_cpu: 0.0,
            cuda_used: false,
        }
    }
}

pub fn dispatch(spec: &AcrWorkloadSpec) -> AcrDecision {
    let cpu = detect_cpu_features();
    let threads = spec.thread_limit.clamp(1, cpu.logical_cores.max(1));
    let devices = if spec.allow_gpu {
        enumerate_devices()
    } else {
        Vec::new()
    };
    let total_elems = spec
        .dim
        .saturating_mul(spec.steps)
        .saturating_mul(spec.batch_size.max(1));

    let hw_devices: Vec<&AcrDeviceInfo> = devices
        .iter()
        .filter(|d| d.device_type == "DiscreteGpu" || d.device_type == "IntegratedGpu")
        .collect();

    // Only consider portable hardware GPU (never software Cpu/llvmpipe) when explicitly allowed,
    // relaxed f32 is acceptable, and batch*dim exceeds PCIe transfer threshold.
    if spec.allow_gpu && !spec.require_f64_strict && total_elems >= GPU_MIN_ELEMENTS {
        if let Some(best_gpu) = hw_devices.iter().copied().max_by_key(|d| {
            if d.device_type == "DiscreteGpu" {
                2
            } else {
                1
            }
        }) {
            if total_elems >= GPU_MIN_ELEMENTS * 2 && threads >= 2 {
                let rec_gpu_frac = if best_gpu.device_type == "DiscreteGpu" {
                    0.85
                } else {
                    0.65
                };
                return AcrDecision {
                    selected_backend: "wgpu_cpu_gpu_concurrent".into(),
                    device_detected: format!("CPU ({}) + {} ({})", cpu.arch, best_gpu.name, best_gpu.api),
                    api_backend: best_gpu.api.clone(),
                    cpu_features: cpu,
                    memory_limit_mb: spec.memory_limit_mb,
                    memory_limit_enforced: false,
                    thread_count: threads,
                    selection_reason: format!(
                        "Large f32-tolerant workload (elements={total_elems}) partitioned concurrently (~{:.0}% GPU on {} {}, ~{:.0}% CPU AVX2/Rayon across {threads} threads)",
                        rec_gpu_frac * 100.0, best_gpu.name, best_gpu.api, (1.0 - rec_gpu_frac) * 100.0
                    ),
                    fallback_reason: None,
                    acceleration_active: true,
                    cuda_used: false,
                };
            }
            return AcrDecision {
                selected_backend: "wgpu_gpu".into(),
                device_detected: best_gpu.name.clone(),
                api_backend: best_gpu.api.clone(),
                cpu_features: cpu,
                memory_limit_mb: spec.memory_limit_mb,
                memory_limit_enforced: false,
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
        fallback_reason =
            Some("Strict IEEE-754 f64 parity requested; kept on Rust f64 CPU backend".into());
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
            "In-Rust multi-step task rollout eliminates Python-per-step marshaling overhead"
                .to_string(),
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
            format!(
                "Runtime-detected AVX2+FMA SIMD kernel selected for dim={}",
                spec.dim
            ),
        )
    } else {
        (
            "rust_scalar".to_string(),
            format!(
                "Portable Rust f64 scalar kernel selected for dim={}",
                spec.dim
            ),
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
        memory_limit_enforced: false,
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
        assert_eq!(dec.memory_limit_mb, 1024.0);
        assert!(!dec.memory_limit_enforced);
        assert_eq!(dec.selected_backend, "rust_fused_rollout");
    }

    #[test]
    fn concurrent_cpu_gpu_executes_or_falls_back_cleanly() {
        let rep = benchmark_concurrent_cpu_gpu(None, 4096, 10, 0.5, 2);
        assert!(rep.executed);
        assert!(!rep.cuda_used);
        assert!(rep.max_abs_diff_vs_cpu < 1e-4);
    }

    #[cfg(feature = "gpu-wgpu")]
    #[test]
    fn explicit_adapter_index_is_rejected_when_host_has_no_adapters() {
        let error = adapter_index_error(Some(10_000), 0)
            .expect("an explicit index cannot select from an empty adapter list");
        assert!(error.contains("adapter_index 10000"));
        assert!(error.contains("0 adapters detected"));
        assert_eq!(adapter_index_error(None, 0), None);
        assert_eq!(adapter_index_error(Some(0), 1), None);
    }
}
