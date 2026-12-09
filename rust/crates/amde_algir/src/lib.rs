//! AMDE 7.0 Rust-Native AlgIR Register VM, AVX2/FMA SIMD Kernels,
//! Fused Optimization Task Rollout Engine, and Behavioral Probe.
//!
//! Strictly CUDA-free (`f64` IEEE-754 parity with Python/NumPy/C99).

use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const ALG_EPS: f64 = 1e-8;
pub const MAX_ABS_VALUE: f64 = 1e12;
pub const INSTR_BYTES: usize = 32;

pub const REG_G: usize = 0;
pub const REG_X: usize = 1;
pub const REG_M: usize = 2;
pub const REG_V: usize = 3;
pub const REG_PREV_G: usize = 4;
pub const REG_PREV_X: usize = 5;
pub const REG_T: usize = 6;
pub const REG_LR: usize = 7;
pub const REG_GN: usize = 8;
pub const REG_XN: usize = 9;
pub const NUM_FIXED_REGS: usize = 10;
pub const MAX_TOTAL_REGS: usize = 96;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AlgIRError {
    InvalidBytecode(String),
    Divergence(String),
}

impl std::fmt::Display for AlgIRError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AlgIRError::InvalidBytecode(s) => write!(f, "InvalidBytecode: {s}"),
            AlgIRError::Divergence(s) => write!(f, "CandidateDivergence: {s}"),
        }
    }
}

impl std::error::Error for AlgIRError {}

#[derive(Clone, Debug)]
pub struct AlgInstr {
    pub op: u8,
    pub out_is_vec: bool,
    pub a_is_vec: bool,
    pub b_is_vec: bool,
    pub out_reg: usize,
    pub a_reg: usize,
    pub b_reg: usize,
    pub c_reg: usize,
    pub imm: f64,
}

#[derive(Clone, Debug)]
pub struct CompiledProgram {
    pub instrs: Vec<AlgInstr>,
    pub n_m: usize,
    pub n_v: usize,
    pub n_d: usize,
    pub m_reg: usize,
    pub v_reg: usize,
    pub d_reg: usize,
    pub m_is_vec: bool,
    pub v_is_vec: bool,
    pub d_is_vec: bool,
    pub n_regs: usize,
}

impl CompiledProgram {
    pub fn from_code_bytes(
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
    ) -> Result<Self, AlgIRError> {
        if code_bytes.len() % INSTR_BYTES != 0 {
            return Err(AlgIRError::InvalidBytecode(format!(
                "code_bytes length {} not multiple of {INSTR_BYTES}",
                code_bytes.len()
            )));
        }
        let total = code_bytes.len() / INSTR_BYTES;
        if n_m + n_v + n_d != total {
            return Err(AlgIRError::InvalidBytecode(format!(
                "instruction counts {n_m}+{n_v}+{n_d} != {total}"
            )));
        }
        if !(NUM_FIXED_REGS..=MAX_TOTAL_REGS).contains(&n_regs) {
            return Err(AlgIRError::InvalidBytecode(format!(
                "n_regs={n_regs} out of range [{NUM_FIXED_REGS}, {MAX_TOTAL_REGS}]"
            )));
        }

        let mut instrs = Vec::with_capacity(total);
        for chunk in code_bytes.chunks_exact(INSTR_BYTES) {
            let op = chunk[0];
            let out_is_vec = chunk[1] != 0;
            let a_is_vec = chunk[2] != 0;
            let b_is_vec = chunk[3] != 0;
            let out_reg_i = i32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let a_reg_i = i32::from_le_bytes(chunk[8..12].try_into().unwrap());
            let b_reg_i = i32::from_le_bytes(chunk[12..16].try_into().unwrap());
            let c_reg_i = i32::from_le_bytes(chunk[16..20].try_into().unwrap());
            let imm = f64::from_le_bytes(chunk[24..32].try_into().unwrap());

            if out_reg_i < 0 || (out_reg_i as usize) >= n_regs {
                return Err(AlgIRError::InvalidBytecode(format!("out_reg={out_reg_i}")));
            }
            let a_reg = if a_reg_i < 0 { 0 } else { a_reg_i as usize };
            let b_reg = if b_reg_i < 0 { 0 } else { b_reg_i as usize };
            let c_reg = if c_reg_i < 0 { 0 } else { c_reg_i as usize };
            if (op != 1 && a_reg >= n_regs) || b_reg >= n_regs || c_reg >= n_regs {
                return Err(AlgIRError::InvalidBytecode("register index out of bounds".into()));
            }
            instrs.push(AlgInstr {
                op,
                out_is_vec,
                a_is_vec,
                b_is_vec,
                out_reg: out_reg_i as usize,
                a_reg,
                b_reg,
                c_reg,
                imm,
            });
        }
        if m_reg >= n_regs || v_reg >= n_regs || d_reg >= n_regs {
            return Err(AlgIRError::InvalidBytecode("output register out of range".into()));
        }
        Ok(Self {
            instrs,
            n_m,
            n_v,
            n_d,
            m_reg,
            v_reg,
            d_reg,
            m_is_vec,
            v_is_vec,
            d_is_vec,
            n_regs,
        })
    }
}

#[inline(always)]
fn check_val(v: f64) -> Result<f64, AlgIRError> {
    if v.is_finite() && v.abs() <= MAX_ABS_VALUE {
        Ok(v)
    } else {
        Err(AlgIRError::Divergence("non-finite or overflowing value".into()))
    }
}

#[inline(always)]
fn check_slice(xs: &[f64]) -> Result<(), AlgIRError> {
    for &v in xs {
        if !v.is_finite() || v.abs() > MAX_ABS_VALUE {
            return Err(AlgIRError::Divergence("non-finite or overflowing vector element".into()));
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct VmWorkspace {
    pub scalars: [f64; MAX_TOTAL_REGS],
    pub scratch: Vec<f64>,
    pub dim: usize,
}

impl VmWorkspace {
    pub fn new(dim: usize, n_regs: usize) -> Self {
        let n_scratch = n_regs.saturating_sub(NUM_FIXED_REGS);
        Self {
            scalars: [0.0; MAX_TOTAL_REGS],
            scratch: vec![0.0; n_scratch * dim],
            dim,
        }
    }

    pub fn ensure(&mut self, dim: usize, n_regs: usize) {
        let needed = n_regs.saturating_sub(NUM_FIXED_REGS) * dim;
        self.dim = dim;
        if self.scratch.len() < needed {
            self.scratch.resize(needed, 0.0);
        }
    }
}

#[inline]
pub fn cpu_simd_available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        return std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

// Runtime-checked x86_64 AVX2/FMA SIMD microkernels for dense f64 register loops.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2_kernels {
    use super::MAX_ABS_VALUE;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sum_sq(u: &[f64]) -> f64 {
        let n = u.len();
        let mut i = 0usize;
        let mut acc = _mm256_setzero_pd();
        while i + 4 <= n {
            let v = _mm256_loadu_pd(u.as_ptr().add(i));
            acc = _mm256_fmadd_pd(v, v, acc);
            i += 4;
        }
        let mut tmp = [0.0f64; 4];
        _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
        let mut s = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        while i < n {
            let v = *u.get_unchecked(i);
            s += v * v;
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sum_dot(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        let mut acc = _mm256_setzero_pd();
        while i + 4 <= n {
            let va = _mm256_loadu_pd(a.as_ptr().add(i));
            let vb = _mm256_loadu_pd(b.as_ptr().add(i));
            acc = _mm256_fmadd_pd(va, vb, acc);
            i += 4;
        }
        let mut tmp = [0.0f64; 4];
        _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
        let mut s = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        while i < n {
            s += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bin_vv(op: u8, a: &[f64], b: &[f64], out: &mut [f64], eps: f64) -> bool {
        let n = out.len();
        let mut i = 0usize;
        let sign_mask = _mm256_set1_pd(-0.0f64);
        let eps_v = _mm256_set1_pd(eps);
        let max_v = _mm256_set1_pd(MAX_ABS_VALUE);
        let neg_max_v = _mm256_set1_pd(-MAX_ABS_VALUE);
        while i + 4 <= n {
            let va = _mm256_loadu_pd(a.as_ptr().add(i));
            let vb = _mm256_loadu_pd(b.as_ptr().add(i));
            let res = match op {
                17 => _mm256_add_pd(va, vb),
                18 => _mm256_sub_pd(va, vb),
                19 => _mm256_mul_pd(va, vb),
                20 => {
                    let abs_b = _mm256_andnot_pd(sign_mask, vb);
                    _mm256_div_pd(va, _mm256_add_pd(abs_b, eps_v))
                }
                21 => _mm256_max_pd(va, vb),
                22 => _mm256_min_pd(va, vb),
                _ => {
                    let abs_b = _mm256_andnot_pd(sign_mask, vb);
                    let bound = _mm256_add_pd(abs_b, eps_v);
                    let neg_bound = _mm256_sub_pd(_mm256_setzero_pd(), bound);
                    _mm256_min_pd(bound, _mm256_max_pd(neg_bound, va))
                }
            };
            // Fast finiteness/overflow check via packed comparison: NaN returns false on <= & >=.
            let ok_hi = _mm256_cmp_pd::<_CMP_LE_OQ>(res, max_v);
            let ok_lo = _mm256_cmp_pd::<_CMP_GE_OQ>(res, neg_max_v);
            let ok = _mm256_movemask_pd(_mm256_and_pd(ok_hi, ok_lo));
            if ok != 0b1111 {
                return false;
            }
            _mm256_storeu_pd(out.as_mut_ptr().add(i), res);
            i += 4;
        }
        while i < n {
            let av = *a.get_unchecked(i);
            let bv = *b.get_unchecked(i);
            let r = match op {
                17 => av + bv,
                18 => av - bv,
                19 => av * bv,
                20 => av / (bv.abs() + eps),
                21 => {
                    if !av.is_finite() || !bv.is_finite() {
                        return false;
                    }
                    av.max(bv)
                }
                22 => {
                    if !av.is_finite() || !bv.is_finite() {
                        return false;
                    }
                    av.min(bv)
                }
                _ => {
                    let bound = bv.abs() + eps;
                    if !av.is_finite() || !bound.is_finite() {
                        return false;
                    }
                    av.clamp(-bound, bound)
                }
            };
            if !r.is_finite() || r.abs() > MAX_ABS_VALUE {
                return false;
            }
            *out.get_unchecked_mut(i) = r;
            i += 1;
        }
        true
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn update_x(x: &[f64], d: &[f64], lr: f64, out_x: &mut [f64]) -> bool {
        let n = out_x.len();
        let mut i = 0usize;
        let neg_lr = _mm256_set1_pd(-lr);
        let max_v = _mm256_set1_pd(MAX_ABS_VALUE);
        let neg_max_v = _mm256_set1_pd(-MAX_ABS_VALUE);
        while i + 4 <= n {
            let vx = _mm256_loadu_pd(x.as_ptr().add(i));
            let vd = _mm256_loadu_pd(d.as_ptr().add(i));
            let nx = _mm256_fmadd_pd(vd, neg_lr, vx);
            let ok_hi = _mm256_cmp_pd::<_CMP_LE_OQ>(nx, max_v);
            let ok_lo = _mm256_cmp_pd::<_CMP_GE_OQ>(nx, neg_max_v);
            if _mm256_movemask_pd(_mm256_and_pd(ok_hi, ok_lo)) != 0b1111 {
                return false;
            }
            _mm256_storeu_pd(out_x.as_mut_ptr().add(i), nx);
            i += 4;
        }
        while i < n {
            let nx = *x.get_unchecked(i) - lr * *d.get_unchecked(i);
            if !nx.is_finite() || nx.abs() > MAX_ABS_VALUE {
                return false;
            }
            *out_x.get_unchecked_mut(i) = nx;
            i += 1;
        }
        true
    }
}

fn read_vec_reg<'a>(
    reg: usize,
    dim: usize,
    g: &'a [f64],
    x: &'a [f64],
    m: &'a [f64],
    v: &'a [f64],
    pg: &'a [f64],
    px: &'a [f64],
    scratch: &'a [f64],
) -> &'a [f64] {
    match reg {
        REG_G => g,
        REG_X => x,
        REG_M => m,
        REG_V => v,
        REG_PREV_G => pg,
        REG_PREV_X => px,
        r => {
            let idx = (r - NUM_FIXED_REGS) * dim;
            &scratch[idx..idx + dim]
        }
    }
}

fn exec_slice(
    instrs: &[AlgInstr],
    dim: usize,
    g: &[f64],
    x: &[f64],
    m: &[f64],
    v: &[f64],
    pg: &[f64],
    px: &[f64],
    scalars: &mut [f64; MAX_TOTAL_REGS],
    scratch: &mut [f64],
    use_simd: bool,
) -> Result<(), AlgIRError> {
    let simd = use_simd && dim >= 8;
    for ins in instrs {
        if ins.op == 1 {
            scalars[ins.out_reg] = check_val(ins.imm)?;
            continue;
        }
        match ins.op {
            13 => {
                // rms_norm
                let u = read_vec_reg(ins.a_reg, dim, g, x, m, v, pg, px, scratch);
                let acc = if simd {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    unsafe {
                        avx2_kernels::sum_sq(u)
                    }
                    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                    {
                        u.iter().map(|v| v * v).sum()
                    }
                } else {
                    u.iter().map(|v| v * v).sum()
                };
                let val = check_val(((acc / dim as f64) + ALG_EPS).sqrt())?;
                scalars[ins.out_reg] = val;
                continue;
            }
            14 => {
                // mean_abs
                let u = read_vec_reg(ins.a_reg, dim, g, x, m, v, pg, px, scratch);
                let acc: f64 = u.iter().map(|z| z.abs()).sum();
                scalars[ins.out_reg] = check_val(acc / dim as f64)?;
                continue;
            }
            15 => {
                // max_abs
                let u = read_vec_reg(ins.a_reg, dim, g, x, m, v, pg, px, scratch);
                let mut mx = 0.0f64;
                for &z in u {
                    let az = z.abs();
                    if !az.is_finite() {
                        return Err(AlgIRError::Divergence("non-finite max_abs".into()));
                    }
                    if az > mx {
                        mx = az;
                    }
                }
                scalars[ins.out_reg] = check_val(mx)?;
                continue;
            }
            16 => {
                // mean_dot
                let a = read_vec_reg(ins.a_reg, dim, g, x, m, v, pg, px, scratch);
                let b = read_vec_reg(ins.b_reg, dim, g, x, m, v, pg, px, scratch);
                let acc = if simd {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    unsafe {
                        avx2_kernels::sum_dot(a, b)
                    }
                    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                    {
                        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
                    }
                } else {
                    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
                };
                scalars[ins.out_reg] = check_val(acc / dim as f64)?;
                continue;
            }
            2..=12 => {
                if !ins.out_is_vec {
                    let uv = scalars[ins.a_reg];
                    let r = match ins.op {
                        2 => -uv,
                        3 => uv.abs(),
                        4 => {
                            if !uv.is_finite() {
                                return Err(AlgIRError::Divergence("sign".into()));
                            }
                            if uv > 0.0 {
                                1.0
                            } else if uv < 0.0 {
                                -1.0
                            } else {
                                0.0
                            }
                        }
                        5 => uv.abs().sqrt(),
                        6 => 1.0 / (uv.abs() + ALG_EPS).sqrt(),
                        7 => {
                            let uc = uv.clamp(-1e6, 1e6);
                            uc * uc
                        }
                        8 => uv.tanh(),
                        9 => uv / (1.0 + uv.abs()),
                        10 => uv.abs().ln_1p(),
                        11 => {
                            if !uv.is_finite() {
                                return Err(AlgIRError::Divergence("clip_unit".into()));
                            }
                            uv.clamp(-1.0, 1.0)
                        }
                        12 => {
                            let au = uv.abs();
                            if !au.is_finite() {
                                return Err(AlgIRError::Divergence("exp_neg".into()));
                            }
                            (-au.min(80.0)).exp()
                        }
                        _ => return Err(AlgIRError::InvalidBytecode("unary op".into())),
                    };
                    scalars[ins.out_reg] = check_val(r)?;
                } else {
                    let out_off = (ins.out_reg - NUM_FIXED_REGS) * dim;
                    // Copy input or read disjoint slice safely via split or index arithmetic
                    if ins.a_reg < NUM_FIXED_REGS {
                        let u: &[f64] = match ins.a_reg {
                            REG_G => g,
                            REG_X => x,
                            REG_M => m,
                            REG_V => v,
                            REG_PREV_G => pg,
                            _ => px,
                        };
                        let out = &mut scratch[out_off..out_off + dim];
                        eval_unary_vec(ins.op, u, out)?;
                    } else {
                        let a_off = (ins.a_reg - NUM_FIXED_REGS) * dim;
                        if a_off < out_off {
                            let (left, right) = scratch.split_at_mut(out_off);
                            eval_unary_vec(ins.op, &left[a_off..a_off + dim], &mut right[..dim])?;
                        } else if out_off < a_off {
                            let (left, right) = scratch.split_at_mut(a_off);
                            eval_unary_vec(ins.op, &right[..dim], &mut left[out_off..out_off + dim])?;
                        } else {
                            return Err(AlgIRError::InvalidBytecode("aliasing unary output".into()));
                        }
                    }
                }
                continue;
            }
            24 => {
                // lerp
                let w_raw = scalars[ins.c_reg];
                if !w_raw.is_finite() {
                    return Err(AlgIRError::Divergence("lerp weight".into()));
                }
                let w = w_raw.clamp(0.0, 1.0);
                let omw = 1.0 - w;
                if !ins.out_is_vec {
                    let r = omw * scalars[ins.a_reg] + w * scalars[ins.b_reg];
                    scalars[ins.out_reg] = check_val(r)?;
                } else {
                    let out_off = (ins.out_reg - NUM_FIXED_REGS) * dim;
                    for i in 0..dim {
                        let av = if ins.a_is_vec {
                            read_vec_reg(ins.a_reg, dim, g, x, m, v, pg, px, scratch)[i]
                        } else {
                            scalars[ins.a_reg]
                        };
                        let bv = if ins.b_is_vec {
                            read_vec_reg(ins.b_reg, dim, g, x, m, v, pg, px, scratch)[i]
                        } else {
                            scalars[ins.b_reg]
                        };
                        scratch[out_off + i] = check_val(omw * av + w * bv)?;
                    }
                }
                continue;
            }
            17..=23 => {
                if !ins.out_is_vec {
                    let av = scalars[ins.a_reg];
                    let bv = scalars[ins.b_reg];
                    let r = eval_bin_scalar(ins.op, av, bv)?;
                    scalars[ins.out_reg] = check_val(r)?;
                } else {
                    let out_off = (ins.out_reg - NUM_FIXED_REGS) * dim;
                    if simd && ins.a_is_vec && ins.b_is_vec && ins.a_reg != ins.out_reg && ins.b_reg != ins.out_reg {
                        // Fast path: vector-vector binary op with SIMD when neither input aliases output.
                        let (a_ptr, b_ptr, out_ptr) = {
                            let a_sl = read_vec_reg(ins.a_reg, dim, g, x, m, v, pg, px, scratch);
                            let b_sl = read_vec_reg(ins.b_reg, dim, g, x, m, v, pg, px, scratch);
                            (a_sl.as_ptr(), b_sl.as_ptr(), scratch[out_off..out_off + dim].as_mut_ptr())
                        };
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        let ok = unsafe {
                            let a_sl = std::slice::from_raw_parts(a_ptr, dim);
                            let b_sl = std::slice::from_raw_parts(b_ptr, dim);
                            let out_sl = std::slice::from_raw_parts_mut(out_ptr, dim);
                            avx2_kernels::bin_vv(ins.op, a_sl, b_sl, out_sl, ALG_EPS)
                        };
                        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                        let ok = {
                            let _ = (a_ptr, b_ptr, out_ptr);
                            false
                        };
                        if !ok {
                            return Err(AlgIRError::Divergence("overflow or non-finite in bin_vv".into()));
                        }
                    } else {
                        for i in 0..dim {
                            let av = if ins.a_is_vec {
                                read_vec_reg(ins.a_reg, dim, g, x, m, v, pg, px, scratch)[i]
                            } else {
                                scalars[ins.a_reg]
                            };
                            let bv = if ins.b_is_vec {
                                read_vec_reg(ins.b_reg, dim, g, x, m, v, pg, px, scratch)[i]
                            } else {
                                scalars[ins.b_reg]
                            };
                            let r = eval_bin_scalar(ins.op, av, bv)?;
                            scratch[out_off + i] = check_val(r)?;
                        }
                    }
                }
                continue;
            }
            other => return Err(AlgIRError::InvalidBytecode(format!("unsupported opcode {other}"))),
        }
    }
    Ok(())
}

#[inline(always)]
fn eval_bin_scalar(op: u8, av: f64, bv: f64) -> Result<f64, AlgIRError> {
    let r = match op {
        17 => av + bv,
        18 => av - bv,
        19 => av * bv,
        20 => av / (bv.abs() + ALG_EPS),
        21 => {
            if !av.is_finite() || !bv.is_finite() {
                return Err(AlgIRError::Divergence("non-finite max".into()));
            }
            av.max(bv)
        }
        22 => {
            if !av.is_finite() || !bv.is_finite() {
                return Err(AlgIRError::Divergence("non-finite min".into()));
            }
            av.min(bv)
        }
        23 => {
            let bound = bv.abs() + ALG_EPS;
            if !av.is_finite() || !bound.is_finite() {
                return Err(AlgIRError::Divergence("non-finite clip_sym".into()));
            }
            av.clamp(-bound, bound)
        }
        _ => return Err(AlgIRError::InvalidBytecode(format!("bad binary op {op}"))),
    };
    Ok(r)
}

fn eval_unary_vec(op: u8, u: &[f64], out: &mut [f64]) -> Result<(), AlgIRError> {
    match op {
        2 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                *o = check_val(-uv)?;
            }
        }
        3 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                *o = check_val(uv.abs())?;
            }
        }
        4 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                if !uv.is_finite() {
                    return Err(AlgIRError::Divergence("sign".into()));
                }
                *o = if uv > 0.0 { 1.0 } else if uv < 0.0 { -1.0 } else { 0.0 };
            }
        }
        5 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                *o = check_val(uv.abs().sqrt())?;
            }
        }
        6 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                *o = check_val(1.0 / (uv.abs() + ALG_EPS).sqrt())?;
            }
        }
        7 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                let uc = uv.clamp(-1e6, 1e6);
                *o = check_val(uc * uc)?;
            }
        }
        8 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                *o = check_val(uv.tanh())?;
            }
        }
        9 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                *o = check_val(uv / (1.0 + uv.abs()))?;
            }
        }
        10 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                *o = check_val(uv.abs().ln_1p())?;
            }
        }
        11 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                if !uv.is_finite() {
                    return Err(AlgIRError::Divergence("clip_unit".into()));
                }
                *o = uv.clamp(-1.0, 1.0);
            }
        }
        12 => {
            for (o, &uv) in out.iter_mut().zip(u.iter()) {
                let au = uv.abs();
                if !au.is_finite() {
                    return Err(AlgIRError::Divergence("exp_neg".into()));
                }
                *o = check_val((-au.min(80.0)).exp())?;
            }
        }
        _ => return Err(AlgIRError::InvalidBytecode(format!("unary op {op}"))),
    }
    Ok(())
}

fn assign_out(
    reg: usize,
    is_vec: bool,
    dim: usize,
    g: &[f64],
    x: &[f64],
    m: &[f64],
    v: &[f64],
    pg: &[f64],
    px: &[f64],
    scalars: &[f64; MAX_TOTAL_REGS],
    scratch: &[f64],
    dst: &mut [f64],
) {
    if is_vec {
        let src = read_vec_reg(reg, dim, g, x, m, v, pg, px, scratch);
        dst.copy_from_slice(src);
    } else {
        dst.fill(scalars[reg]);
    }
}

pub fn step_vm_into(
    prog: &CompiledProgram,
    ws: &mut VmWorkspace,
    g: &[f64],
    x: &[f64],
    m: &[f64],
    v: &[f64],
    pg: &[f64],
    px: &[f64],
    t_val: f64,
    lr: f64,
    out_x: &mut [f64],
    out_m: &mut [f64],
    out_v: &mut [f64],
    out_d: &mut [f64],
    use_simd: bool,
) -> Result<(), AlgIRError> {
    let dim = x.len();
    if dim == 0
        || g.len() != dim
        || m.len() != dim
        || v.len() != dim
        || pg.len() != dim
        || px.len() != dim
        || out_x.len() != dim
    {
        return Err(AlgIRError::InvalidBytecode("mismatched vector lengths".into()));
    }
    check_slice(g)?;
    check_slice(x)?;
    ws.ensure(dim, prog.n_regs);

    let simd = use_simd && dim >= 8 && cpu_simd_available();
    let (sum_gg, sum_xx) = if simd {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            (avx2_kernels::sum_sq(g), avx2_kernels::sum_sq(x))
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            (g.iter().map(|z| z * z).sum(), x.iter().map(|z| z * z).sum())
        }
    } else {
        (g.iter().map(|z| z * z).sum(), x.iter().map(|z| z * z).sum())
    };
    ws.scalars[REG_T] = t_val;
    ws.scalars[REG_LR] = lr;
    ws.scalars[REG_GN] = ((sum_gg / dim as f64) + ALG_EPS).sqrt();
    ws.scalars[REG_XN] = ((sum_xx / dim as f64) + ALG_EPS).sqrt();

    let n_m = prog.n_m;
    let n_v = prog.n_v;
    exec_slice(
        &prog.instrs[..n_m],
        dim,
        g,
        x,
        m,
        v,
        pg,
        px,
        &mut ws.scalars,
        &mut ws.scratch,
        simd,
    )?;
    assign_out(
        prog.m_reg,
        prog.m_is_vec,
        dim,
        g,
        x,
        m,
        v,
        pg,
        px,
        &ws.scalars,
        &ws.scratch,
        out_m,
    );

    exec_slice(
        &prog.instrs[n_m..n_m + n_v],
        dim,
        g,
        x,
        m,
        v,
        pg,
        px,
        &mut ws.scalars,
        &mut ws.scratch,
        simd,
    )?;
    assign_out(
        prog.v_reg,
        prog.v_is_vec,
        dim,
        g,
        x,
        out_m,
        v,
        pg,
        px,
        &ws.scalars,
        &ws.scratch,
        out_v,
    );

    exec_slice(
        &prog.instrs[n_m + n_v..],
        dim,
        g,
        x,
        out_m,
        out_v,
        pg,
        px,
        &mut ws.scalars,
        &mut ws.scratch,
        simd,
    )?;
    assign_out(
        prog.d_reg,
        prog.d_is_vec,
        dim,
        g,
        x,
        out_m,
        out_v,
        pg,
        px,
        &ws.scalars,
        &ws.scratch,
        out_d,
    );

    if simd {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let ok = unsafe { avx2_kernels::update_x(x, out_d, lr, out_x) };
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let ok = false;
        if !ok {
            return Err(AlgIRError::Divergence("overflow/non-finite new_x".into()));
        }
    } else {
        for i in 0..dim {
            let nx = x[i] - lr * out_d[i];
            check_val(nx)?;
            out_x[i] = nx;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Fused Native Optimization Task Specs & Single-Pass Multi-Step Rollout Engine
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum NativeTaskSpec {
    Quadratic {
        task_id: String,
        dim: usize,
        steps: usize,
        init_x: Vec<f64>,
        hess_row_major: Vec<f64>,
        x_star: Vec<f64>,
        drift_rate: f64,
        /// Optional pre-generated gradient noise vector (length (steps + 1) * dim).
        noise_flat: Vec<f64>,
    },
    Rosenbrock {
        task_id: String,
        dim: usize,
        steps: usize,
        init_x: Vec<f64>,
    },
    Rastrigin {
        task_id: String,
        dim: usize,
        steps: usize,
        init_x: Vec<f64>,
        shift: Vec<f64>,
    },
    AnisoQuartic {
        task_id: String,
        dim: usize,
        steps: usize,
        init_x: Vec<f64>,
        scales: Vec<f64>,
        x_star: Vec<f64>,
    },
    SaddleChain {
        task_id: String,
        dim: usize,
        steps: usize,
        init_x: Vec<f64>,
    },
    ShiftedGriewank {
        task_id: String,
        dim: usize,
        steps: usize,
        init_x: Vec<f64>,
        shift: Vec<f64>,
        inv_sqrt: Vec<f64>,
    },
    BinaryLogReg {
        task_id: String,
        n_samples: usize,
        dim_w: usize,
        steps: usize,
        init_x: Vec<f64>,
        x_mat: Vec<f64>,
        y_vec: Vec<f64>,
    },
    HuberSparse {
        task_id: String,
        n_samples: usize,
        dim: usize,
        steps: usize,
        init_x: Vec<f64>,
        x_mat: Vec<f64>,
        y_vec: Vec<f64>,
        delta: f64,
    },
    Softmax4Class {
        task_id: String,
        n_samples: usize,
        dim_in: usize,
        n_cls: usize,
        steps: usize,
        init_x: Vec<f64>,
        x_mat: Vec<f64>,
        y_idx: Vec<usize>,
    },
    MatrixFactorization {
        task_id: String,
        m_rows: usize,
        rank: usize,
        steps: usize,
        init_x: Vec<f64>,
        m_target: Vec<f64>,
    },
    SklearnMlp2Layer {
        task_id: String,
        d_in: usize,
        hidden: usize,
        n_out: usize,
        is_reg: bool,
        batch_size: usize,
        n_train: usize,
        n_test: usize,
        steps: usize,
        init_x: Vec<f64>,
        x_train: Vec<f64>,
        y_train_reg: Vec<f64>,
        y_train_cls: Vec<i64>,
        x_test: Vec<f64>,
        y_test_reg: Vec<f64>,
        y_test_cls: Vec<i64>,
        /// Pre-drawn batch indices flattened (steps * batch_size).
        batch_indices: Vec<usize>,
    },
}

impl NativeTaskSpec {
    pub fn task_id(&self) -> &str {
        match self {
            NativeTaskSpec::Quadratic { task_id, .. }
            | NativeTaskSpec::Rosenbrock { task_id, .. }
            | NativeTaskSpec::Rastrigin { task_id, .. }
            | NativeTaskSpec::AnisoQuartic { task_id, .. }
            | NativeTaskSpec::SaddleChain { task_id, .. }
            | NativeTaskSpec::ShiftedGriewank { task_id, .. }
            | NativeTaskSpec::BinaryLogReg { task_id, .. }
            | NativeTaskSpec::HuberSparse { task_id, .. }
            | NativeTaskSpec::Softmax4Class { task_id, .. }
            | NativeTaskSpec::MatrixFactorization { task_id, .. }
            | NativeTaskSpec::SklearnMlp2Layer { task_id, .. } => task_id,
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            NativeTaskSpec::Quadratic { dim, .. }
            | NativeTaskSpec::Rosenbrock { dim, .. }
            | NativeTaskSpec::Rastrigin { dim, .. }
            | NativeTaskSpec::AnisoQuartic { dim, .. }
            | NativeTaskSpec::SaddleChain { dim, .. }
            | NativeTaskSpec::ShiftedGriewank { dim, .. }
            | NativeTaskSpec::HuberSparse { dim, .. } => *dim,
            NativeTaskSpec::BinaryLogReg { dim_w, .. } => *dim_w + 1,
            NativeTaskSpec::Softmax4Class { dim_in, n_cls, .. } => dim_in * n_cls + n_cls,
            NativeTaskSpec::MatrixFactorization { m_rows, rank, .. } => 2 * m_rows * rank,
            NativeTaskSpec::SklearnMlp2Layer { d_in, hidden, n_out, .. } => {
                d_in * hidden + hidden + hidden * n_out + n_out
            }
        }
    }

    pub fn steps(&self) -> usize {
        match self {
            NativeTaskSpec::Quadratic { steps, .. }
            | NativeTaskSpec::Rosenbrock { steps, .. }
            | NativeTaskSpec::Rastrigin { steps, .. }
            | NativeTaskSpec::AnisoQuartic { steps, .. }
            | NativeTaskSpec::SaddleChain { steps, .. }
            | NativeTaskSpec::ShiftedGriewank { steps, .. }
            | NativeTaskSpec::BinaryLogReg { steps, .. }
            | NativeTaskSpec::HuberSparse { steps, .. }
            | NativeTaskSpec::Softmax4Class { steps, .. }
            | NativeTaskSpec::MatrixFactorization { steps, .. }
            | NativeTaskSpec::SklearnMlp2Layer { steps, .. } => *steps,
        }
    }

    pub fn init_x(&self) -> &[f64] {
        match self {
            NativeTaskSpec::Quadratic { init_x, .. }
            | NativeTaskSpec::Rosenbrock { init_x, .. }
            | NativeTaskSpec::Rastrigin { init_x, .. }
            | NativeTaskSpec::AnisoQuartic { init_x, .. }
            | NativeTaskSpec::SaddleChain { init_x, .. }
            | NativeTaskSpec::ShiftedGriewank { init_x, .. }
            | NativeTaskSpec::BinaryLogReg { init_x, .. }
            | NativeTaskSpec::HuberSparse { init_x, .. }
            | NativeTaskSpec::Softmax4Class { init_x, .. }
            | NativeTaskSpec::MatrixFactorization { init_x, .. }
            | NativeTaskSpec::SklearnMlp2Layer { init_x, .. } => init_x,
        }
    }
}

fn task_loss_and_grad(task: &NativeTaskSpec, x: &[f64], step: usize, grad: &mut [f64]) -> f64 {
    match task {
        NativeTaskSpec::Quadratic {
            dim,
            hess_row_major,
            x_star,
            drift_rate,
            noise_flat,
            ..
        } => {
            let d = *dim;
            let shift = *drift_rate * step as f64;
            let mut loss = 0.0f64;
            for i in 0..d {
                let row = &hess_row_major[i * d..(i + 1) * d];
                let mut gi = 0.0f64;
                for j in 0..d {
                    let diff_j = x[j] - (x_star[j] + shift);
                    gi += row[j] * diff_j;
                }
                let diff_i = x[i] - (x_star[i] + shift);
                loss += diff_i * gi;
                grad[i] = gi;
            }
            loss *= 0.5;
            if !noise_flat.is_empty() && step > 0 {
                // Step 0 uses un-noised? In Python benchmarks.py: step 0 uses rng(task.seed),
                // steps >= 1 use srng. Both are stored consecutively in noise_flat[step * d..].
                let off = step * d;
                if off + d <= noise_flat.len() {
                    for i in 0..d {
                        grad[i] += noise_flat[off + i];
                    }
                }
            } else if !noise_flat.is_empty() && step == 0 && d <= noise_flat.len() {
                for i in 0..d {
                    grad[i] += noise_flat[i];
                }
            }
            loss
        }
        NativeTaskSpec::Rosenbrock { dim, .. } => {
            let d = *dim;
            let denom = (d.saturating_sub(1)).max(1) as f64;
            grad.fill(0.0);
            let mut sum_loss = 0.0;
            for i in 0..d.saturating_sub(1) {
                let x0 = x[i].clamp(-50.0, 50.0);
                let x1 = x[i + 1].clamp(-50.0, 50.0);
                let t1 = x1 - x0 * x0;
                let t2 = 1.0 - x0;
                sum_loss += 100.0 * t1 * t1 + t2 * t2;
                grad[i] += (-400.0 * x0 * t1 - 2.0 * t2) / denom;
                grad[i + 1] += (200.0 * t1) / denom;
            }
            sum_loss / denom
        }
        NativeTaskSpec::Rastrigin { dim, shift, .. } => {
            let d = *dim as f64;
            let two_pi = 2.0 * std::f64::consts::PI;
            let mut acc = 0.0;
            for i in 0..*dim {
                let z = x[i] - shift[i];
                acc += z * z + 0.4 * (1.0 - (two_pi * z).cos());
                grad[i] = (2.0 * z + 0.8 * std::f64::consts::PI * (two_pi * z).sin()) / d;
            }
            acc / d
        }
        NativeTaskSpec::AnisoQuartic { dim, scales, x_star, .. } => {
            let d = *dim as f64;
            let mut s2 = 0.0;
            let mut s4 = 0.0;
            for i in 0..*dim {
                let z = x[i] - x_star[i];
                let z2 = z * z;
                s2 += scales[i] * z2;
                s4 += z2 * z2;
                grad[i] = (scales[i] * z + 0.4 * z2 * z) / d;
            }
            0.5 * (s2 / d) + 0.1 * (s4 / d)
        }
        NativeTaskSpec::SaddleChain { dim, .. } => {
            let d = *dim;
            let pairs = (d / 2).max(1) as f64;
            grad.fill(0.0);
            let mut s_loss = 0.0;
            let mut i = 0usize;
            while i + 1 < d {
                let u = x[i].clamp(-20.0, 20.0);
                let v = x[i + 1].clamp(-20.0, 20.0);
                let diff = u - v - 0.8;
                s_loss += 0.25 * (u.powi(4) + v.powi(4))
                    + 0.5 * (u * u - 1.5 * v * v)
                    + 0.2 * diff * diff;
                grad[i] += (u.powi(3) + u + 0.4 * diff) / pairs;
                grad[i + 1] += (v.powi(3) - 1.5 * v - 0.4 * diff) / pairs;
                i += 2;
            }
            let loss = (s_loss / pairs) + 0.65;
            loss.max(1e-6)
        }
        NativeTaskSpec::ShiftedGriewank { dim, shift, inv_sqrt, .. } => {
            let d = *dim;
            let mut z = vec![0.0f64; d];
            let mut cos_vec = vec![0.0f64; d];
            let mut sum_z2 = 0.0;
            let mut prod_cos = 1.0;
            for i in 0..d {
                z[i] = x[i] - shift[i];
                sum_z2 += z[i] * z[i];
                cos_vec[i] = (z[i] * inv_sqrt[i]).cos();
                prod_cos *= cos_vec[i];
            }
            let loss = (sum_z2 / 200.0 - prod_cos + 1.0).max(1e-6);
            for i in 0..d {
                let others = if cos_vec[i].abs() > 1e-12 {
                    prod_cos / cos_vec[i]
                } else {
                    let mut p = 1.0;
                    for (j, &c) in cos_vec.iter().enumerate() {
                        if j != i {
                            p *= c;
                        }
                    }
                    p
                };
                grad[i] = z[i] / 100.0 + others * (z[i] * inv_sqrt[i]).sin() * inv_sqrt[i];
            }
            loss
        }
        NativeTaskSpec::BinaryLogReg {
            n_samples,
            dim_w,
            x_mat,
            y_vec,
            ..
        } => {
            let n = *n_samples;
            let dw = *dim_w;
            let w = &x[..dw];
            let b = x[dw];
            grad.fill(0.0);
            let mut loss_acc = 0.0;
            let mut err_sum = 0.0;
            for r in 0..n {
                let row = &x_mat[r * dw..(r + 1) * dw];
                let mut z = b;
                for j in 0..dw {
                    z += row[j] * w[j];
                }
                z = z.clamp(-25.0, 25.0);
                let p = 1.0 / (1.0 + (-z).exp());
                let yi = y_vec[r];
                loss_acc += -(yi * (p + 1e-12).ln() + (1.0 - yi) * (1.0 - p + 1e-12).ln());
                let err = (p - yi) / n as f64;
                err_sum += err;
                for j in 0..dw {
                    grad[j] += row[j] * err;
                }
            }
            let mut w_sq = 0.0;
            for j in 0..dw {
                w_sq += w[j] * w[j];
                grad[j] += 0.01 * w[j] / dw as f64;
            }
            grad[dw] = err_sum;
            (loss_acc / n as f64) + 0.005 * (w_sq / dw as f64)
        }
        NativeTaskSpec::HuberSparse {
            n_samples,
            dim,
            x_mat,
            y_vec,
            delta,
            ..
        } => {
            let n = *n_samples;
            let d = *dim;
            let del = *delta;
            grad.fill(0.0);
            let mut loss_acc = 0.0;
            for r in 0..n {
                let row = &x_mat[r * d..(r + 1) * d];
                let mut pred = 0.0;
                for j in 0..d {
                    pred += row[j] * x[j];
                }
                let resid = pred - y_vec[r];
                let ar = resid.abs();
                let dr = if ar <= del {
                    loss_acc += 0.5 * resid * resid;
                    resid / n as f64
                } else {
                    loss_acc += del * (ar - 0.5 * del);
                    (del * if resid > 0.0 { 1.0 } else if resid < 0.0 { -1.0 } else { 0.0 })
                        / n as f64
                };
                for j in 0..d {
                    grad[j] += row[j] * dr;
                }
            }
            let mut l1 = 0.0;
            for j in 0..d {
                let s = (x[j] * x[j] + 1e-4).sqrt();
                l1 += s;
                grad[j] += 0.05 * x[j] / s;
            }
            (loss_acc / n as f64) + 0.05 * l1
        }
        NativeTaskSpec::Softmax4Class {
            n_samples,
            dim_in,
            n_cls,
            x_mat,
            y_idx,
            ..
        } => {
            let n = *n_samples;
            let d = *dim_in;
            let c = *n_cls;
            let w = &x[..d * c];
            let b = &x[d * c..d * c + c];
            grad.fill(0.0);
            let mut ce = 0.0;
            let mut p_row = [0.0f64; 16];
            for r in 0..n {
                let x_row = &x_mat[r * d..(r + 1) * d];
                let mut mx = f64::NEG_INFINITY;
                for k in 0..c {
                    let mut z = b[k];
                    for j in 0..d {
                        z += x_row[j] * w[j * c + k];
                    }
                    z = z.clamp(-25.0, 25.0);
                    p_row[k] = z;
                    if z > mx {
                        mx = z;
                    }
                }
                let mut esum = 0.0;
                for k in 0..c {
                    let e = (p_row[k] - mx).exp();
                    p_row[k] = e;
                    esum += e;
                }
                for k in 0..c {
                    p_row[k] /= esum;
                }
                let yi = y_idx[r];
                ce += -(p_row[yi] + 1e-12).ln();
                p_row[yi] -= 1.0;
                for k in 0..c {
                    let pd = p_row[k] / n as f64;
                    grad[d * c + k] += pd;
                    for j in 0..d {
                        grad[j * c + k] += x_row[j] * pd;
                    }
                }
            }
            let mut w_sq = 0.0;
            let wc = (d * c) as f64;
            for i in 0..(d * c) {
                w_sq += w[i] * w[i];
                grad[i] += 0.01 * w[i] / wc;
            }
            (ce / n as f64) + 0.005 * (w_sq / wc)
        }
        NativeTaskSpec::MatrixFactorization {
            m_rows,
            rank,
            m_target,
            ..
        } => {
            let m = *m_rows;
            let r = *rank;
            let half = m * r;
            let u = &x[..half];
            let v = &x[half..2 * half];
            grad.fill(0.0);
            let n_err = (m * m) as f64;
            let mut err_sq = 0.0;
            let mut err = vec![0.0f64; m * m];
            for i in 0..m {
                for j in 0..m {
                    let mut dot = 0.0;
                    for k in 0..r {
                        dot += u[i * r + k] * v[j * r + k];
                    }
                    let e = dot - m_target[i * m + j];
                    err[i * m + j] = e;
                    err_sq += e * e;
                }
            }
            for i in 0..m {
                for k in 0..r {
                    let mut acc = 0.0;
                    for j in 0..m {
                        acc += err[i * m + j] * v[j * r + k];
                    }
                    grad[i * r + k] = (acc / n_err) + 2e-4 * u[i * r + k] / half as f64;
                }
            }
            for j in 0..m {
                for k in 0..r {
                    let mut acc = 0.0;
                    for i in 0..m {
                        acc += err[i * m + j] * u[i * r + k];
                    }
                    grad[half + j * r + k] = (acc / n_err) + 2e-4 * v[j * r + k] / half as f64;
                }
            }
            let u_sq: f64 = u.iter().map(|z| z * z).sum::<f64>() / half as f64;
            let v_sq: f64 = v.iter().map(|z| z * z).sum::<f64>() / half as f64;
            0.5 * (err_sq / n_err) + 1e-4 * (u_sq + v_sq)
        }
        NativeTaskSpec::SklearnMlp2Layer {
            d_in,
            hidden,
            n_out,
            is_reg,
            batch_size,
            x_train,
            y_train_reg,
            y_train_cls,
            batch_indices,
            ..
        } => {
            let di = *d_in;
            let hd = *hidden;
            let no = *n_out;
            let bs = *batch_size;
            let i1 = di * hd;
            let i2 = i1 + hd;
            let i3 = i2 + hd * no;
            let w1 = &x[..i1];
            let b1 = &x[i1..i2];
            let w2 = &x[i2..i3];
            let b2 = &x[i3..];

            grad.fill(0.0);
            let b_off = step * bs;
            let mut h_row = vec![0.0f64; hd];
            let mut out_row = vec![0.0f64; no];
            let mut dout = vec![0.0f64; no];
            let mut loss_acc = 0.0;

            for bi in 0..bs {
                let row_idx = batch_indices[b_off + bi];
                let xb = &x_train[row_idx * di..(row_idx + 1) * di];
                for k in 0..hd {
                    let mut z = b1[k];
                    for j in 0..di {
                        z += xb[j] * w1[j * hd + k];
                    }
                    h_row[k] = z.clamp(-20.0, 20.0).tanh();
                }
                for o in 0..no {
                    let mut z = b2[o];
                    for k in 0..hd {
                        z += h_row[k] * w2[k * no + o];
                    }
                    out_row[o] = z.clamp(-20.0, 20.0);
                }
                if *is_reg {
                    let d_y = out_row[0] - y_train_reg[row_idx];
                    loss_acc += d_y * d_y;
                    dout[0] = d_y / bs as f64;
                } else if no == 1 {
                    let p = 1.0 / (1.0 + (-out_row[0]).exp());
                    let yb = y_train_cls[row_idx] as f64;
                    loss_acc += -(yb * (p + 1e-12).ln() + (1.0 - yb) * (1.0 - p + 1e-12).ln());
                    dout[0] = (p - yb) / bs as f64;
                } else {
                    let mut mx = f64::NEG_INFINITY;
                    for o in 0..no {
                        if out_row[o] > mx {
                            mx = out_row[o];
                        }
                    }
                    let mut esum = 0.0;
                    for o in 0..no {
                        let e = (out_row[o] - mx).exp();
                        out_row[o] = e;
                        esum += e;
                    }
                    for o in 0..no {
                        out_row[o] /= esum;
                    }
                    let yi = y_train_cls[row_idx] as usize;
                    loss_acc += -(out_row[yi] + 1e-12).ln();
                    out_row[yi] -= 1.0;
                    for o in 0..no {
                        dout[o] = out_row[o] / bs as f64;
                    }
                }

                for k in 0..hd {
                    let mut dhk = 0.0;
                    for o in 0..no {
                        let do_val = dout[o];
                        grad[i2 + k * no + o] += h_row[k] * do_val;
                        dhk += do_val * w2[k * no + o];
                    }
                    let dh_act = dhk * (1.0 - h_row[k] * h_row[k]);
                    grad[i1 + k] += dh_act;
                    for j in 0..di {
                        grad[j * hd + k] += xb[j] * dh_act;
                    }
                }
                for o in 0..no {
                    grad[i3 + o] += dout[o];
                }
            }
            let w1_sq: f64 = w1.iter().map(|z| z * z).sum::<f64>() / i1 as f64;
            let w2_sq: f64 = w2.iter().map(|z| z * z).sum::<f64>() / (hd * no) as f64;
            for idx in 0..i1 {
                grad[idx] += 2e-4 * w1[idx] / i1 as f64;
            }
            for idx in i2..i3 {
                grad[idx] += 2e-4 * x[idx] / (hd * no) as f64;
            }
            let mean_loss = if *is_reg {
                0.5 * (loss_acc / bs as f64)
            } else {
                loss_acc / bs as f64
            };
            mean_loss + 1e-4 * (w1_sq + w2_sq)
        }
    }
}

fn eval_task_test_metric(task: &NativeTaskSpec, x: &[f64]) -> Option<f64> {
    match task {
        NativeTaskSpec::SklearnMlp2Layer {
            d_in,
            hidden,
            n_out,
            is_reg,
            n_test,
            x_test,
            y_test_reg,
            y_test_cls,
            ..
        } => {
            let di = *d_in;
            let hd = *hidden;
            let no = *n_out;
            let i1 = di * hd;
            let i2 = i1 + hd;
            let i3 = i2 + hd * no;
            let w1 = &x[..i1];
            let b1 = &x[i1..i2];
            let w2 = &x[i2..i3];
            let b2 = &x[i3..];
            let mut h_row = vec![0.0f64; hd];
            let mut out_row = vec![0.0f64; no];
            let mut sq_err = 0.0;
            let mut correct = 0usize;
            for r in 0..*n_test {
                let xt = &x_test[r * di..(r + 1) * di];
                for k in 0..hd {
                    let mut z = b1[k];
                    for j in 0..di {
                        z += xt[j] * w1[j * hd + k];
                    }
                    h_row[k] = z.clamp(-20.0, 20.0).tanh();
                }
                for o in 0..no {
                    let mut z = b2[o];
                    for k in 0..hd {
                        z += h_row[k] * w2[k * no + o];
                    }
                    out_row[o] = z.clamp(-20.0, 20.0);
                }
                if *is_reg {
                    let dy = out_row[0] - y_test_reg[r];
                    sq_err += dy * dy;
                } else if no == 1 {
                    let pred = if out_row[0] >= 0.0 { 1i64 } else { 0i64 };
                    if pred == y_test_cls[r] {
                        correct += 1;
                    }
                } else {
                    let mut best_o = 0;
                    let mut best_v = out_row[0];
                    for o in 1..no {
                        if out_row[o] > best_v {
                            best_v = out_row[o];
                            best_o = o;
                        }
                    }
                    if best_o as i64 == y_test_cls[r] {
                        correct += 1;
                    }
                }
            }
            if *is_reg {
                let mse = sq_err / (*n_test).max(1) as f64;
                if !mse.is_finite() {
                    return Some(f64::NAN);
                }
                Some((1.0 - mse).max(0.0))
            } else {
                Some(correct as f64 / (*n_test).max(1) as f64)
            }
        }
        _ => None,
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SingleTaskOutcome {
    pub score: f64,
    pub final_loss: f64,
    pub init_loss: f64,
    pub diverged: bool,
    pub test_metric: Option<f64>,
}

pub fn rollout_single_task(
    prog: &CompiledProgram,
    task: &NativeTaskSpec,
    lr: f64,
    max_steps_override: Option<usize>,
    use_simd: bool,
) -> SingleTaskOutcome {
    let dim = task.dim();
    let total_steps = max_steps_override.map_or(task.steps(), |s| s.min(task.steps()));
    let mut x = task.init_x().to_vec();
    let mut m = vec![0.0f64; dim];
    let mut v = vec![0.0f64; dim];
    let mut pg = vec![0.0f64; dim];
    let mut px = x.clone();
    let mut g = vec![0.0f64; dim];

    let mut nx = vec![0.0f64; dim];
    let mut nm = vec![0.0f64; dim];
    let mut nv = vec![0.0f64; dim];
    let mut delta = vec![0.0f64; dim];
    let mut ws = VmWorkspace::new(dim, prog.n_regs);

    let init_loss = task_loss_and_grad(task, &x, 0, &mut g);
    if !init_loss.is_finite() || g.iter().any(|z| !z.is_finite()) {
        return SingleTaskOutcome {
            score: 0.0,
            final_loss: f64::INFINITY,
            init_loss,
            diverged: true,
            test_metric: None,
        };
    }

    let mut losses = Vec::with_capacity(total_steps + 1);
    losses.push(init_loss);

    let step0 = step_vm_into(
        prog, &mut ws, &g, &x, &m, &v, &pg, &px, 1.0, lr, &mut nx, &mut nm, &mut nv, &mut delta,
        use_simd,
    );
    if step0.is_err() {
        return SingleTaskOutcome {
            score: 0.0,
            final_loss: f64::INFINITY,
            init_loss,
            diverged: true,
            test_metric: None,
        };
    }
    pg.copy_from_slice(&g);
    px.copy_from_slice(&x);
    x.copy_from_slice(&nx);
    m.copy_from_slice(&nm);
    v.copy_from_slice(&nv);

    let blowup_limit = 100.0f64.max(init_loss * 50.0 + 25.0);
    for step_idx in 1..total_steps {
        let loss_val = task_loss_and_grad(task, &x, step_idx, &mut g);
        if !loss_val.is_finite() || g.iter().any(|z| !z.is_finite()) || loss_val > blowup_limit {
            return SingleTaskOutcome {
                score: 0.0,
                final_loss: f64::INFINITY,
                init_loss,
                diverged: true,
                test_metric: None,
            };
        }
        losses.push(loss_val);
        let st_res = step_vm_into(
            prog,
            &mut ws,
            &g,
            &x,
            &m,
            &v,
            &pg,
            &px,
            (step_idx + 1) as f64,
            lr,
            &mut nx,
            &mut nm,
            &mut nv,
            &mut delta,
            use_simd,
        );
        if st_res.is_err() {
            return SingleTaskOutcome {
                score: 0.0,
                final_loss: f64::INFINITY,
                init_loss,
                diverged: true,
                test_metric: None,
            };
        }
        pg.copy_from_slice(&g);
        px.copy_from_slice(&x);
        x.copy_from_slice(&nx);
        m.copy_from_slice(&nm);
        v.copy_from_slice(&nv);
    }

    let final_l = task_loss_and_grad(task, &x, total_steps, &mut g);
    if !final_l.is_finite() {
        return SingleTaskOutcome {
            score: 0.0,
            final_loss: f64::INFINITY,
            init_loss,
            diverged: true,
            test_metric: None,
        };
    }
    losses.push(final_l);

    let tail_start = losses.len().saturating_sub(5);
    let tail = &losses[tail_start..];
    let final_loss = tail.iter().sum::<f64>() / tail.len() as f64;
    if final_loss > init_loss * 2.0 + 1.0 {
        return SingleTaskOutcome {
            score: 0.0,
            final_loss,
            init_loss,
            diverged: true,
            test_metric: None,
        };
    }

    let eps = 1e-6;
    let log_init = (init_loss.max(0.0) + eps).ln_1p();
    let log_final = (final_loss.max(0.0) + eps).ln_1p();
    let loss_progress = ((log_init - log_final) / log_init.max(1e-6)).clamp(0.0, 1.0);

    let (score, test_metric) = match eval_task_test_metric(task, &x) {
        Some(tm) => {
            if !tm.is_finite() {
                return SingleTaskOutcome {
                    score: 0.0,
                    final_loss,
                    init_loss,
                    diverged: true,
                    test_metric: None,
                };
            }
            let s = 0.5 * loss_progress + 0.5 * tm.clamp(0.0, 1.0);
            (s, Some((tm * 1e6).round() / 1e6))
        }
        None => (loss_progress, None),
    };

    SingleTaskOutcome {
        score: (score * 1e6).round() / 1e6,
        final_loss: (final_loss * 1e6).round() / 1e6,
        init_loss: (init_loss * 1e6).round() / 1e6,
        diverged: false,
        test_metric,
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TaskSuiteEvalOutcome {
    pub fitness: f64,
    pub best_lr: f64,
    pub diverged_all: bool,
    pub per_task: Vec<(String, SingleTaskOutcome)>,
    pub per_lr_scores: Vec<(f64, f64)>,
}

pub fn evaluate_program_suite(
    prog: &CompiledProgram,
    tasks: &[NativeTaskSpec],
    lrs: &[f64],
    max_steps_override: Option<usize>,
    use_simd: bool,
) -> TaskSuiteEvalOutcome {
    let mut best_fitness = -1.0f64;
    let mut best_lr = *lrs.first().unwrap_or(&0.03);
    let mut best_details: Vec<(String, SingleTaskOutcome)> = Vec::new();
    let mut any_non_div = false;
    let mut per_lr_scores = Vec::with_capacity(lrs.len());

    for &lr in lrs {
        let mut per_task = Vec::with_capacity(tasks.len());
        let mut score_sum = 0.0;
        let mut div_count = 0usize;
        for task in tasks {
            let out = rollout_single_task(prog, task, lr, max_steps_override, use_simd);
            score_sum += out.score;
            if out.diverged {
                div_count += 1;
            }
            per_task.push((task.task_id().to_string(), out));
        }
        let mut mean_score = score_sum / tasks.len().max(1) as f64;
        if div_count > 0 {
            mean_score *= (1.0 - 0.15 * div_count as f64).max(0.0);
        }
        if div_count < tasks.len() {
            any_non_div = true;
        }
        per_lr_scores.push((lr, (mean_score * 1e6).round() / 1e6));
        if mean_score > best_fitness {
            best_fitness = mean_score;
            best_lr = lr;
            best_details = per_task;
        }
    }

    TaskSuiteEvalOutcome {
        fitness: ((best_fitness.max(0.0)) * 1e6).round() / 1e6,
        best_lr,
        diverged_all: !any_non_div,
        per_task: best_details,
        per_lr_scores,
    }
}

pub fn evaluate_batch_rayon(
    progs: &[CompiledProgram],
    tasks: &[NativeTaskSpec],
    lrs: &[f64],
    max_steps_override: Option<usize>,
    workers: usize,
    use_simd: bool,
) -> Result<Vec<TaskSuiteEvalOutcome>, AlgIRError> {
    let n_threads = workers.max(1);
    let pool = ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .map_err(|e| AlgIRError::InvalidBytecode(format!("Rayon pool init failed: {e}")))?;
    Ok(pool.install(|| {
        progs
            .par_iter()
            .map(|p| evaluate_program_suite(p, tasks, lrs, max_steps_override, use_simd))
            .collect()
    }))
}

// ---------------------------------------------------------------------------
// Fused Native Behavioral Probe (+ V7 Scale-Invariance Check)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct NativeProbeResult {
    pub valid: bool,
    pub behavioral_hash: String,
    pub descriptor: [f64; 4],
    pub scale_stability: f64,
    pub failure_reason: Option<String>,
}

pub fn behavioral_probe_native(
    prog: &CompiledProgram,
    total_nodes: usize,
    init_x: &[f64],
    small_grads: &[Vec<f64>],
    aniso_grads: &[Vec<f64>],
    osc_grads: &[Vec<f64>],
    sym_grad: &[f64],
    check_scale_invariance: bool,
) -> NativeProbeResult {
    let dim = init_x.len();
    let mut ws = VmWorkspace::new(dim, prog.n_regs);
    let mut signatures: Vec<String> = Vec::with_capacity(15);
    let mut deltas_small: Vec<Vec<f64>> = Vec::with_capacity(small_grads.len());
    let mut deltas_large: Vec<Vec<f64>> = Vec::with_capacity(aniso_grads.len());
    let mut sign_match_scores: Vec<f64> = Vec::with_capacity(15);
    let mut m_ratios: Vec<f64> = Vec::with_capacity(15);

    let trajectories = [
        ("small", small_grads),
        ("aniso", aniso_grads),
        ("osc", osc_grads),
    ];

    let mut nx = vec![0.0f64; dim];
    let mut nm = vec![0.0f64; dim];
    let mut nv = vec![0.0f64; dim];
    let mut delta = vec![0.0f64; dim];

    for (label, grads) in trajectories {
        let mut x = init_x.to_vec();
        let mut m = vec![0.0f64; dim];
        let mut v = vec![0.0f64; dim];
        let mut pg = vec![0.0f64; dim];
        let mut px = x.clone();
        for (step_i, g) in grads.iter().enumerate() {
            if let Err(e) = step_vm_into(
                prog,
                &mut ws,
                g,
                &x,
                &m,
                &v,
                &pg,
                &px,
                (step_i + 1) as f64,
                0.03,
                &mut nx,
                &mut nm,
                &mut nv,
                &mut delta,
                false,
            ) {
                return NativeProbeResult {
                    valid: false,
                    behavioral_hash: String::new(),
                    descriptor: [0.0; 4],
                    scale_stability: 0.0,
                    failure_reason: Some(format!("{e}")),
                };
            }
            pg.copy_from_slice(g);
            px.copy_from_slice(&x);
            x.copy_from_slice(&nx);
            m.copy_from_slice(&nm);
            v.copy_from_slice(&nv);

            let mags_str = delta
                .iter()
                .map(|&d| {
                    let s = if d > 0.0 { 1.0 } else if d < 0.0 { -1.0 } else { 0.0 };
                    let raw = s * d.abs().ln_1p();
                    let r = (raw * 1000.0).round_ties_even() / 1000.0;
                    if r == 0.0 {
                        if r.is_sign_negative() { "-0.0".to_string() } else { "0.0".to_string() }
                    } else {
                        let txt = format!("{r}");
                        if txt.contains('.') || txt.contains('e') || txt.contains('E') {
                            txt
                        } else {
                            format!("{txt}.0")
                        }
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            signatures.push(format!("{label}:{step_i}:[{mags_str}]"));

            if label == "small" {
                deltas_small.push(delta.clone());
            } else if label == "aniso" {
                deltas_large.push(delta.clone());
            }

            let mut uniq: Vec<i64> = delta.iter().map(|d| (d.abs() * 1000.0).round() as i64).collect();
            uniq.sort_unstable();
            uniq.dedup();
            let sign_dom = 1.0 - (((uniq.len().saturating_sub(1)) as f64) / dim.saturating_sub(1).max(1) as f64).min(1.0);
            sign_match_scores.push(sign_dom);

            let m_norm = (m.iter().map(|z| z * z).sum::<f64>() / dim as f64).sqrt();
            let g_norm = (g.iter().map(|z| z * z).sum::<f64>() / dim as f64).sqrt();
            m_ratios.push(((m_norm - g_norm).abs() / (g_norm + 1e-6)).min(1.0));
        }
    }

    let mean_small = deltas_small
        .iter()
        .map(|d| d.iter().map(|z| z.abs()).sum::<f64>() / dim as f64)
        .sum::<f64>()
        / deltas_small.len().max(1) as f64;
    let mean_large = deltas_large
        .iter()
        .map(|d| d.iter().map(|z| z.abs()).sum::<f64>() / dim as f64)
        .sum::<f64>()
        / deltas_large.len().max(1) as f64;
    if mean_small < 1e-9 && mean_large < 1e-9 {
        return NativeProbeResult {
            valid: false,
            behavioral_hash: String::new(),
            descriptor: [0.0; 4],
            scale_stability: 0.0,
            failure_reason: Some("InertZeroUpdate".into()),
        };
    }

    // Origin zero-grad stationarity check
    let zeros = vec![0.0f64; dim];
    if step_vm_into(
        prog,
        &mut ws,
        &zeros,
        &zeros,
        &zeros,
        &zeros,
        &zeros,
        &zeros,
        1.0,
        0.03,
        &mut nx,
        &mut nm,
        &mut nv,
        &mut delta,
        false,
    )
    .is_err()
    {
        return NativeProbeResult {
            valid: false,
            behavioral_hash: String::new(),
            descriptor: [0.0; 4],
            scale_stability: 0.0,
            failure_reason: Some("ZeroGradDiverged".into()),
        };
    }
    let max_d0 = delta.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
    if max_d0 > 1e-3 {
        return NativeProbeResult {
            valid: false,
            behavioral_hash: String::new(),
            descriptor: [0.0; 4],
            scale_stability: 0.0,
            failure_reason: Some("NonStationaryAtZeroGrad".into()),
        };
    }

    // Two-step symmetric alignment (+g and -g)
    let neg_sym: Vec<f64> = sym_grad.iter().map(|z| -z).collect();
    let align_ok = (|| -> Option<(f64, f64)> {
        let mut x = zeros.clone();
        let mut m = zeros.clone();
        let mut v = zeros.clone();
        let mut pg = zeros.clone();
        let mut px = zeros.clone();
        step_vm_into(prog, &mut ws, sym_grad, &x, &m, &v, &pg, &px, 1.0, 0.03, &mut nx, &mut nm, &mut nv, &mut delta, false).ok()?;
        let dp1 = delta.clone();
        pg.copy_from_slice(sym_grad);
        px.copy_from_slice(&x);
        x.copy_from_slice(&nx);
        m.copy_from_slice(&nm);
        v.copy_from_slice(&nv);
        step_vm_into(prog, &mut ws, sym_grad, &x, &m, &v, &pg, &px, 2.0, 0.03, &mut nx, &mut nm, &mut nv, &mut delta, false).ok()?;
        let dp_sum: Vec<f64> = dp1.iter().zip(delta.iter()).map(|(a, b)| a + b).collect();

        let mut x2 = zeros.clone();
        let mut m2 = zeros.clone();
        let mut v2 = zeros.clone();
        let mut pg2 = zeros.clone();
        let mut px2 = zeros.clone();
        step_vm_into(prog, &mut ws, &neg_sym, &x2, &m2, &v2, &pg2, &px2, 1.0, 0.03, &mut nx, &mut nm, &mut nv, &mut delta, false).ok()?;
        let dn1 = delta.clone();
        pg2.copy_from_slice(&neg_sym);
        px2.copy_from_slice(&x2);
        x2.copy_from_slice(&nx);
        m2.copy_from_slice(&nm);
        v2.copy_from_slice(&nv);
        step_vm_into(prog, &mut ws, &neg_sym, &x2, &m2, &v2, &pg2, &px2, 2.0, 0.03, &mut nx, &mut nm, &mut nv, &mut delta, false).ok()?;
        let dn_sum: Vec<f64> = dn1.iter().zip(delta.iter()).map(|(a, b)| a + b).collect();

        let norm_g = sym_grad.iter().map(|z| z * z).sum::<f64>().sqrt();
        let norm_p = dp_sum.iter().map(|z| z * z).sum::<f64>().sqrt();
        let norm_n = dn_sum.iter().map(|z| z * z).sum::<f64>().sqrt();
        let dot_p: f64 = dp_sum.iter().zip(sym_grad.iter()).map(|(a, b)| a * b).sum();
        let dot_n: f64 = dn_sum.iter().zip(neg_sym.iter()).map(|(a, b)| a * b).sum();
        Some((dot_p / (norm_p * norm_g + 1e-12), dot_n / (norm_n * norm_g + 1e-12)))
    })();

    match align_ok {
        Some((ap, an)) if ap > 1e-3 && an > 1e-3 => {}
        _ => {
            return NativeProbeResult {
                valid: false,
                behavioral_hash: String::new(),
                descriptor: [0.0; 4],
                scale_stability: 0.0,
                failure_reason: Some("AsymmetricOrNonDescent".into()),
            };
        }
    }

    // V7 scale-invariance probe: test step magnitude explosion at 100x gradient scaling
    let mut scale_stability = 1.0;
    if check_scale_invariance {
        let high_g: Vec<f64> = sym_grad.iter().map(|z| z * 100.0).collect();
        let mut xh = init_x.to_vec();
        let mut mh = zeros.clone();
        let mut vh = zeros.clone();
        let mut pgh = zeros.clone();
        let mut pxh = xh.clone();
        let ok_scale = step_vm_into(
            prog,
            &mut ws,
            &high_g,
            &xh,
            &mh,
            &vh,
            &pgh,
            &pxh,
            1.0,
            0.1,
            &mut nx,
            &mut nm,
            &mut nv,
            &mut delta,
            false,
        );
        match ok_scale {
            Err(_) => {
                return NativeProbeResult {
                    valid: false,
                    behavioral_hash: String::new(),
                    descriptor: [0.0; 4],
                    scale_stability: 0.0,
                    failure_reason: Some("Scale100xDivergence".into()),
                };
            }
            Ok(()) => {
                let rms_d = (delta.iter().map(|z| z * z).sum::<f64>() / dim as f64).sqrt();
                let rms_g1 = (sym_grad.iter().map(|z| z * z).sum::<f64>() / dim as f64).sqrt();
                let overshoot = (rms_d / (rms_g1 * 10.0 + 1e-8)).min(100.0);
                // Penalize unnormalized giant steps at 100x gradients
                scale_stability = 1.0 / (1.0 + 0.15 * overshoot);
                pgh.copy_from_slice(&high_g);
                pxh.copy_from_slice(&xh);
                xh.copy_from_slice(&nx);
                mh.copy_from_slice(&nm);
                vh.copy_from_slice(&nv);
                if step_vm_into(
                    prog, &mut ws, &high_g, &xh, &mh, &vh, &pgh, &pxh, 2.0, 0.1, &mut nx, &mut nm,
                    &mut nv, &mut delta, false,
                )
                .is_err()
                {
                    return NativeProbeResult {
                        valid: false,
                        behavioral_hash: String::new(),
                        descriptor: [0.0; 4],
                        scale_stability: 0.0,
                        failure_reason: Some("Scale100xStep2Divergence".into()),
                    };
                }
            }
        }
    }

    let joined = signatures.join("|");
    let mut hasher = Sha256::new();
    hasher.update(joined.as_bytes());
    let b_hash = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();

    let complexity_norm = (((total_nodes as f64) - 3.0) / 45.0).clamp(0.0, 1.0);
    let sign_dominance = sign_match_scores.iter().sum::<f64>() / sign_match_scores.len().max(1) as f64;
    let ratio = mean_large / (mean_small + 1e-8);
    let scale_adaptivity = 1.0 - ((1.0 + ratio.min(200.0)).ln() / 201.0f64.ln()).min(1.0);
    let memory_persistence = m_ratios.iter().sum::<f64>() / m_ratios.len().max(1) as f64;

    let round4 = |v: f64| (v * 10000.0).round() / 10000.0;
    NativeProbeResult {
        valid: true,
        behavioral_hash: b_hash,
        descriptor: [
            round4(complexity_norm),
            round4(sign_dominance),
            round4(scale_adaptivity),
            round4(memory_persistence),
        ],
        scale_stability: round4(scale_stability),
        failure_reason: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_instr(op: u8, out_v: bool, a_v: bool, b_v: bool, out_r: i32, a_r: i32, b_r: i32, c_r: i32, imm: f64) -> [u8; 32] {
        let mut buf = [0u8; 32];
        buf[0] = op;
        buf[1] = out_v as u8;
        buf[2] = a_v as u8;
        buf[3] = b_v as u8;
        buf[4..8].copy_from_slice(&out_r.to_le_bytes());
        buf[8..12].copy_from_slice(&a_r.to_le_bytes());
        buf[12..16].copy_from_slice(&b_r.to_le_bytes());
        buf[16..20].copy_from_slice(&c_r.to_le_bytes());
        buf[24..32].copy_from_slice(&imm.to_le_bytes());
        buf
    }

    #[test]
    fn scalar_and_simd_parity_sgd_div_pos() {
        // delta = div_pos(g, rms_norm(g))
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&pack_instr(1, false, false, false, 10, -1, -1, -1, 0.0)); // v = 0
        bytes.extend_from_slice(&pack_instr(13, false, true, false, 11, REG_G as i32, -1, -1, 0.0)); // rms_norm(g)
        bytes.extend_from_slice(&pack_instr(20, true, true, false, 12, REG_G as i32, 11, -1, 0.0)); // div_pos(g, r11)
        let prog = CompiledProgram::from_code_bytes(
            &bytes, 0, 1, 2, REG_G, 10, 12, true, false, true, 13,
        )
        .unwrap();

        let dim = 64;
        let g: Vec<f64> = (0..dim).map(|i| ((i as f64) - 31.5) * 0.1).collect();
        let x: Vec<f64> = (0..dim).map(|i| (i as f64) * 0.05).collect();
        let zeros = vec![0.0; dim];

        let mut ws1 = VmWorkspace::new(dim, prog.n_regs);
        let mut ws2 = VmWorkspace::new(dim, prog.n_regs);
        let (mut ox1, mut om1, mut ov1, mut od1) = (zeros.clone(), zeros.clone(), zeros.clone(), zeros.clone());
        let (mut ox2, mut om2, mut ov2, mut od2) = (zeros.clone(), zeros.clone(), zeros.clone(), zeros.clone());

        step_vm_into(&prog, &mut ws1, &g, &x, &zeros, &zeros, &zeros, &zeros, 1.0, 0.03, &mut ox1, &mut om1, &mut ov1, &mut od1, false).unwrap();
        step_vm_into(&prog, &mut ws2, &g, &x, &zeros, &zeros, &zeros, &zeros, 1.0, 0.03, &mut ox2, &mut om2, &mut ov2, &mut od2, true).unwrap();

        for i in 0..dim {
            assert!((ox1[i] - ox2[i]).abs() < 1e-12);
            assert!((od1[i] - od2[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn divergence_fails_closed_cleanly() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&pack_instr(1, false, false, false, 10, -1, -1, -1, 0.0));
        let prog = CompiledProgram::from_code_bytes(
            &bytes, 0, 1, 0, REG_G, 10, REG_G, true, false, true, 11,
        )
        .unwrap();
        let mut ws = VmWorkspace::new(4, prog.n_regs);
        let g = [f64::NAN, 1.0, 2.0, 3.0];
        let x = [0.0; 4];
        let mut out = [0.0; 4];
        let mut om = [0.0; 4];
        let mut ov = [0.0; 4];
        let mut od = [0.0; 4];
        assert!(step_vm_into(&prog, &mut ws, &g, &x, &x, &x, &x, &x, 1.0, 0.1, &mut out, &mut om, &mut ov, &mut od, false).is_err());
    }
}
